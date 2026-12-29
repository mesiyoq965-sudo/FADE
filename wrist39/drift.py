"""Measure feature shift on a fixed validation subset, without updating any weights."""
from pathlib import Path

import torch

from .model import read_checkpoint
from .run import check, new_run, parser, record, setup


@torch.inference_mode()
def measure(net, batches, device, amp):
    stats = {}
    def observe(i):
        def hook(module, inputs, y):
            x, y = inputs[0].float(), y.float()
            d = y-x
            mean = d.mean((2,3),keepdim=True)
            xc = x-x.mean((2,3),keepdim=True)
            dc = d-mean
            inner = (xc*dc).sum((2,3))
            proj = (inner.square()/(xc.square().sum((2,3))+1e-12)).sum()
            # Aggregate energies. The first two projections are orthogonal.
            stats[i] += torch.stack((x.square().sum(), d.square().sum(),
                                     mean.square().sum()*x.size(2)*x.size(3), proj))
        return hook
    hooks = []
    for i,m in enumerate(net.model):
        if hasattr(m, "enhancement"):
            stats[i] = torch.zeros(4, device=device, dtype=torch.float64)
            hooks.append(m.enhancement.register_forward_hook(observe(i)))
    if not hooks:
        raise ValueError("Use a checkpoint with at least one enhancement layer")
    try:
        net.eval()
        for batch in batches:
            images = batch["img"].to(device).float()/255.
            with torch.autocast(device.type, enabled=amp):
                net(images)
    finally:
        for h in hooks:
            h.remove()
    result = {}
    for i, values in stats.items():
        power, change, offset, parallel = values.tolist()
        result[i] = dict(relative_rms=(change/max(power,1e-12))**.5,
                         offset_energy_fraction=offset/max(change,1e-12),
                         parallel_energy_fraction=parallel/max(change,1e-12))
    return result


def main():
    p = parser(__doc__)
    p.set_defaults(val_limit=64)
    p.add_argument("--weights", type=Path, required=True)
    a = check(p, p.parse_args())
    try:
        net, _ = read_checkpoint(a.weights)
        _, batches, device, amp = setup(a)
        folder = new_run("drift", a, batches)
        result = measure(net.to(device), batches, device, amp)
        record(folder/"drift.json", result)
        print(result)
    except (OSError, ValueError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
