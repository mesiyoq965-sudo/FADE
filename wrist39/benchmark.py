"""CUDA forward timing at batch one. No input loading, NMS or saving in the timed region."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .model import ROOT, build, transfer
from .run import positive, record, seed_all


@torch.inference_mode()
def profile(model, x, steps):
    with torch.autocast("cuda", enabled=True, cache_enabled=False):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(steps):
            model(x)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000/steps
    return dict(ms_per_image=elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated()/(1024**2))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--steps", type=positive, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    p.add_argument("--localize",type=Path,help="compare a trained three-scale box adapter to the fixed baseline")
    a = p.parse_args()
    if not torch.cuda.is_available():
        p.error("CUDA is required for this benchmark")
    if (len(set(a.seeds)) != len(a.seeds) or not 2 <= len(a.seeds) <= 20
            or not all(0 <= n < 2**32 for n in a.seeds) or a.steps > 1000):
        p.error("Use 2 to 20 distinct seeds in [0,2^32) and at most 1000 steps")
    torch.set_num_threads(4)
    variants = {"plain": dict(mode="plain"), "P3":dict(layers=(15,)), "P4":dict(layers=(18,)),
                "both":dict(), "centered":dict(center_residual=True)}
    if a.localize:
        from .localize import read_local
        try:
            read_local(a.localize)
        except (OSError,ValueError,RuntimeError,KeyError) as e:
            p.error(str(e))
        variants = {"plain":dict(mode="plain"),"localize":{}}
    rows = {k:[] for k in variants}
    for i, seed in enumerate(a.seeds):
        seed_all(seed)
        x = torch.rand(1,3,1024,1024,device="cuda")
        order = list(variants)
        offset=i%len(order)
        for name in order[offset:]+order[:offset]:
            seed_all(seed)
            if name=="localize":
                net=read_local(a.localize)
            else:
                net = build(**variants[name])
                transfer(net,"wrist")
            net.eval().cuda()
            rows[name].append(dict(seed=seed, parameters=sum(p.numel() for p in net.parameters()),
                                   **profile(net,x,a.steps)))
            del net
    stats = {}
    for name,runs in rows.items():
        times = [r["ms_per_image"] for r in runs]
        stats[name] = dict(mean_ms=statistics.mean(times), sd_ms=statistics.stdev(times),
                           peak_mib=max(r["peak_allocated_mib"] for r in runs), params=runs[0]["parameters"])
    folder = ROOT / "outputs/wrist39"
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f"timing-{time.time_ns()}.json"
    record(dest,dict(device=torch.cuda.get_device_name(), torch=torch.__version__, shape=list(x.shape),
                     warmup=10, amp=True, steps=a.steps, weights=a.localize, summary=stats, raw=rows))
    print(dest)
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
