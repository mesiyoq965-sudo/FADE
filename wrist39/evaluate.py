"""Evaluate an existing 8-class baseline or an exported wrist39 state on validation only."""
from pathlib import Path

from .data import evaluate
from .model import build, read_checkpoint, transfer
from .run import check, new_run, parser, record, setup


def main():
    p = parser(__doc__)
    p.add_argument("--weights", type=Path, help="wrist39 export, omit to use the historical 8-class baseline")
    a = check(p, p.parse_args())
    try:
        if a.weights:
            net, arch = read_checkpoint(a.weights)
        _, val, device, amp = setup(a)
        if not a.weights:
            net = build("plain")
            arch = transfer(net, "wrist")
        folder = new_run("eval", a, val)
        stats = evaluate(net.to(device), val, folder, device, amp)
        record(folder / "metrics.json", dict(model=arch, metrics=stats))
        print(stats)
    except (ValueError, OSError, RuntimeError, FloatingPointError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
