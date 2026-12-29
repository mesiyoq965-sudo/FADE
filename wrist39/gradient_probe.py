"""Separate direct and cross-branch gradient components in a fixed legacy network."""
import argparse
import hashlib
import random
import statistics
import time
from pathlib import Path

import torch

from .blocks import rms
from .data import ROOT, WristData, read_manifest
from .model import read_checkpoint
from .run import key_hash, positive, record, seed_all
from .train import configure


def geometry_sample(ds,count,seed):
    rng = random.Random(seed)
    order = list(range(len(ds)))
    rng.shuffle(order)
    groups = {"lesion": [], "other": []}
    seen = set()
    # All lesion patients are excluded from the reference cohort.
    patients = {int(k.split("_")[0]) for k,b in zip(ds.keys,ds.labels) if 1 in b["cls"]}
    for i in order:
        pid = int(ds.keys[i].split("_")[0])
        if pid in seen or (pid in patients and 1 not in ds.labels[i]["cls"]):
            continue
        name = "lesion" if pid in patients else "other"
        if len(groups[name]) < count:
            groups[name].append(i)
            seen.add(pid)
    if any(len(group)!=count for group in groups.values()):
        raise ValueError("Not enough independent train patients")
    return groups


def projection(direct, cross, total):
    direct, cross, total = (v.detach().float().flatten() for v in (direct,cross,total))
    diff = float((direct+cross-total).norm()/(total.norm()+1e-12))
    if diff>1e-3 or not torch.isfinite(total).all():
        raise ValueError("Gradient decomposition mismatch")
    return dict(cosine=float(direct.dot(cross)/(direct.norm()*cross.norm()+1e-25)),
                norm_ratio=float(cross.norm()/(direct.norm()+1e-20)),relative_error=diff)


def probe(net,batch):
    cache, handles, metrics = {}, [], {}
    for layer in (15,18):
        block = net.model[layer].enhancement
        for name in ("geo","freq","ctx"):
            def capture(module, inputs, out, key=(layer,name)):
                cache[key] = out
            handles.append(getattr(block,name).register_forward_hook(capture))
    try:
        batch["img"] = batch["img"].float()/255.
        loss,_ = net.loss(batch)
        for layer in (15,18):
            block = net.model[layer].enhancement
            geo,prompt = cache[layer,"geo"]
            freq,ctx = cache[layer,"freq"],cache[layer,"ctx"]
            wg, wf = block.geo.flow.weight, block.freq.out.weight
            def grad(y,x,v=None):
                return torch.autograd.grad(y,x,grad_outputs=v,retain_graph=True)
            gg,gp,gf,gc,tg,tf = grad(loss,(geo,prompt,freq,ctx,wg,wf))
            gcross = grad(ctx,freq,gc)[0]
            geom = projection(grad(geo,wg,gg)[0],grad(prompt,wg,gp)[0],tg)
            context = projection(grad(freq,wf,gf-gcross)[0],grad(freq,wf,gcross)[0],tf)
            energy = rms(freq.detach(),(1,))
            context["mean_logit_shift"] = float((energy/energy.mean()-1).tanh().mean())
            mag = torch.fft.rfft2(prompt.detach()-prompt.detach().mean(),norm="ortho").abs()
            geom["mean_gain"] = float((1+.5*mag/(mag+mag.mean()+1e-5)).mean())
            metrics[str(layer)] = dict(geometry=geom,context=context)
    finally:
        for h in handles:
            h.remove()
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--per-group",type=positive,default=18)
    p.add_argument("--seed",type=int,default=39)
    a = p.parse_args()
    if not 0<=a.seed<2**32:
        p.error("Expected an unsigned 32-bit seed")
    torch.set_num_threads(3)
    seed_all(a.seed)
    try:
        net,arch = read_checkpoint(a.weights)
        if (arch["mode"]!="full" or tuple(arch["layers"])!=(15,18)
                or arch.get("links","legacy")!="legacy"):
            raise ValueError("Expected a two-layer legacy full checkpoint")
        configure(net,True)
        ds = WristData("train",read_manifest(),1024,1)
        groups = geometry_sample(ds,a.per_group,a.seed)
        result = dict(sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                      seed=a.seed, per_group=a.per_group, device="cpu", size=1024, samples={},summary={})
        for name,indices in groups.items():
            rows = [probe(net,ds.collate_fn([ds[i]])) for i in indices]
            result["samples"][name] = dict(keys=key_hash([ds.keys[i] for i in indices]),rows=rows)
            summary = {}
            for layer in ("15","18"):
                for edge in ("geometry","context"):
                    values = [item[layer][edge] for item in rows]
                    summary[layer+"_"+edge] = dict(negative=sum(x["cosine"]<0 for x in values),
                        **{k:statistics.median(x[k] for x in values) for k in values[0]})
            print(name,summary,flush=True)
            result["summary"][name] = summary
        dest = ROOT / "outputs/wrist39" / f"gradients-{time.time_ns()}.json"
        record(dest,result)
        print(dest)
    except (OSError,ValueError,RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
