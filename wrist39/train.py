"""Bounded single-device training. Export plain tensor states, never patched model objects."""
import math
import os
import time

import torch
from torch import nn
from ultralytics.utils.torch_utils import ModelEMA

from .blocks import STAT_NAMES, WristBlock
from .balance import attach, audit, census
from .data import WristData, evaluate, loader
from .model import MODES, build, transfer
from .run import check, key_hash, new_run, parser, positive, record, seed_all, setup


def arguments(argv=None):
    p = parser(__doc__)
    p.add_argument("--variant", choices=MODES, default="full")
    p.add_argument("--layers", choices=("15", "18", "15,18"), default="15,18")
    p.add_argument("--gamma", type=float, default=.06)
    p.add_argument("--center-residual", action="store_true", help="remove channel-wise spatial DC before scaling")
    p.add_argument("--links", choices=("legacy","bounded"), default="legacy")
    p.add_argument("--balance", action="store_true", help="patient and assignment-quality weighting")
    p.add_argument("--rapid", action="store_true", help="one pass fine-tuning from wrist, fixed BN statistics")
    p.add_argument("--epochs", type=positive, required=True)
    p.add_argument("--train-limit", type=positive)
    p.add_argument("--init", choices=("coco", "wrist"), default="coco")
    p.add_argument("--blocks-only", action="store_true", help="freeze historical detector and BN statistics")
    p.add_argument("--lr", type=float, help="peak learning rate, AdamW")
    a = check(p, p.parse_args(argv))
    if a.rapid and (a.init != "wrist" or a.blocks_only or a.epochs != 1):
        p.error("--rapid requires --init wrist --epochs 1 without --blocks-only")
    if a.variant == "plain" and a.links != "legacy":
        p.error("plain has no cross-branch links")
    if a.blocks_only and (a.init != "wrist" or a.variant == "plain"):
        p.error("--blocks-only needs --init wrist and an enhanced variant")
    if not 0 < a.gamma < .5:
        p.error("expected 0 < --gamma < 0.5")
    if a.variant == "plain" and (a.center_residual or a.gamma != .06 or a.layers != "15,18"):
        p.error("plain has no enhancement layers or residual controls")
    if a.lr is None:
        a.lr = .00001 if a.rapid else (.001 if a.blocks_only or a.init == "coco" else .00005)
    if not 0 < a.lr <= .1:
        p.error("expected 0 < --lr <= 0.1")
    return p, a


def configure(net, blocks_only, rapid=False):
    if blocks_only:
        net.eval().requires_grad_(False)
        # Only the final Detect dispatch must return raw training features.
        net.model[-1].training = True
        for m in net.modules():
            if isinstance(m, WristBlock):
                m.train().requires_grad_(True)
    else:
        net.train()
        net.model[-1].dfl.requires_grad_(False)
        if rapid:
            for m in net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


def train(a, prepared=None):
    if prepared is None:
        manifest, val, device, amp = setup(a)
        ds = WristData("train", manifest, a.size, a.batch, a.train_limit or 0,
                       augment=not (a.blocks_only or a.rapid))
    else:
        ds, val, device, amp = prepared
        seed_all(a.seed)
    arch = dict(mode=a.variant, layers=tuple(map(int, a.layers.split(","))), gamma=a.gamma,
                center_residual=a.center_residual, links=a.links)
    net = build(**arch)
    report = transfer(net, a.init)
    net.to(device)
    configure(net, a.blocks_only, a.rapid)
    learned = [p for p in net.parameters() if p.requires_grad]
    buckets = {}
    for name,param in net.named_parameters():
        if param.requires_grad:
            peak = a.lr
            if a.rapid and ".enhancement." in name:
                peak = .0005
            if name.endswith("link_logits"):
                peak = .005
            key = (peak,.0005 if param.ndim > 1 else 0.)
            buckets.setdefault(key,[]).append(param)
    groups = [dict(params=params,weight_decay=decay,peak=peak) for (peak,decay),params in buckets.items()]
    opt = torch.optim.AdamW(groups, lr=a.lr)
    ema = None if a.blocks_only else ModelEMA(net)
    data_stats = census(ds)
    criterion = attach(net,data_stats,a.balance) if a.balance or a.rapid else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=512.)
    seed_all(a.seed)
    folder = new_run(a.variant, a, val)
    blocks = {i:m.enhancement for i,m in enumerate(net.model) if hasattr(m, "enhancement")}
    for m in blocks.values():
        m.freq.collect = True
    report.update(architecture=arch, images=len(ds), train_keys_sha256=key_hash(ds.keys),
                  census=data_stats, peaks=sorted({g["peak"] for g in groups}),
                  trainable=sum(p.numel() for p in learned),
                  total=sum(p.numel() for p in net.parameters()),
                  gamma={i: float(m.gamma.detach()) for i,m in blocks.items()})
    record(folder / "transfer.json", report)
    print("Loaded", report["loaded"], "trainable", report["trainable"], flush=True)
    best = -1
    start = time.monotonic()
    updates = 0
    for epoch in range(a.epochs):
        configure(net, a.blocks_only, a.rapid)
        if not (a.blocks_only or a.rapid) and epoch == max(0, a.epochs-10):
            ds.close_mosaic(ds.hyp)
        batches = loader(ds, a.batch, a.workers, True, a.seed+epoch)
        costs = torch.zeros(3, device=device)
        stats = {i: torch.zeros(len(STAT_NAMES), device=device) for i in blocks}
        successful = 0
        for step, batch in enumerate(batches):
            progress = (epoch+step/len(batches))/a.epochs
            warm = min(1., (step+1+epoch*len(batches))/min(200, max(1, a.epochs*len(batches)//10)))
            factor = warm * (.05 + .95 * (1+math.cos(math.pi*progress))/2)
            for group in opt.param_groups:
                group["lr"] = group["peak"] * factor
            opt.zero_grad(set_to_none=True)
            for key in ("img", "batch_idx", "cls", "bboxes"):
                batch[key] = batch[key].to(device, non_blocking=True)
            batch["img"] = batch["img"].float()/255
            with torch.autocast(device.type, enabled=amp):
                loss, terms = net.loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch+1} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(learned, 10., error_if_nonfinite=not amp)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                if not torch.isfinite(norm):
                    raise FloatingPointError("Gradient norm overflow")
                successful += 1
                updates += 1
                if ema:
                    ema.update(net)
            costs += terms
            for i, m in blocks.items():
                stats[i] += m.stats
            if (step+1) % 100 == 0 or step in (0,24,len(batches)-1):
                elapsed = time.monotonic()-start
                record(folder/"progress.json",dict(epoch=epoch+1,batch=step+1,batches=len(batches),
                       updates=updates,seconds=elapsed))
                print(f"epoch={epoch+1} batch={step+1}/{len(batches)} updates={updates} elapsed={elapsed:.1f}", flush=True)
        if successful == 0:
            raise FloatingPointError("No optimizer step succeeded")
        target = ema.ema if ema else net
        log = dict(epoch=epoch+1, updates=updates, skipped=len(batches)-successful,
                   mean_box_cls_dfl=(costs/len(batches)).tolist(),
                   blocks={i:dict(zip(STAT_NAMES,(v/len(batches)).tolist())) for i,v in stats.items()})
        if criterion is not None:
            log["loss_mass"] = audit(criterion)
        log["link_coefficients"] = {i:(m.enhancement.link_logits.detach().tanh().cpu() *
            torch.tensor([.25,.5])).tolist() for i,m in enumerate(target.model)
            if hasattr(m,"enhancement") and m.enhancement.link_logits is not None}
        if device.type == "cuda":
            log["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
        print(log, flush=True)
        state = dict(format="wrist39-v1", architecture=arch, epoch=epoch+1, state=target.state_dict())
        torch.save(state, folder / "last.tmp")
        os.replace(folder / "last.tmp", folder / "last.pt")
        result = evaluate(target, val, folder, device, amp)
        log.update(metrics=result, elapsed_seconds=time.monotonic()-start)
        record(folder / f"epoch-{epoch+1:03}.json", log)
        print(result, flush=True)
        if result["map50_95"] > best:
            best = result["map50_95"]
            torch.save(state, folder / "best.tmp")
            os.replace(folder / "best.tmp", folder / "best.pt")
            record(folder / "best.json", log)
    record(folder / "completed.json", dict(epochs=a.epochs, updates=updates, best_map=best))
    return folder


def main():
    p, a = arguments()
    try:
        train(a)
    except (OSError, ValueError, FloatingPointError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
