"""Compare the independent checkpoint against a local seed-0 prediction archive."""
import argparse
import hashlib
import json
from pathlib import Path
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path, help="root with data, data1 and outputs")
    parser.add_argument("--minutes", type=int, default=12, choices=range(1, 61), metavar="N")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    archive = args.root / "outputs/wrist39/transport-study-1798117765544342500/weighted-0.npz"
    if not archive.is_file():
        parser.error("Original prediction archive is missing")
    reference = json.loads((here / "evidence/replay.json").read_text(encoding="utf8"))
    params = here / "weights"
    for file, expected in [(archive, reference["archive_sha256"]),
                           *((params / k, v) for k, v in reference["weights"].items())]:
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            parser.error("Missing or different file: " + file.name)
    import numpy as np
    import torch
    from wrist39.data import read_manifest, WristData, loader
    from wrist39.localize import read_local
    from wrist39.neighbor_live import predict
    from wrist39.task_study import unpack
    if not torch.cuda.is_available():
        parser.error("A matching CUDA environment is needed for exact replay")
    torch.set_num_threads(3)
    manifest = read_manifest(args.root)
    data = WristData("val", manifest, 1024, 4, root=args.root)
    coeffs = [unpack(json.loads((params / f"{k}.json").read_text())) for k in ("axis", "phase")]
    net = read_local(params / "detector.pt").cuda().eval()
    deadline = time.monotonic() + args.minutes * 60
    with np.load(archive, allow_pickle=False) as f:
        target, offsets = f["rows"], f["offsets"]
        n = count = 0
        for batch in loader(data, 4, 0):
            if time.monotonic() >= deadline:
                parser.error("Time limit reached at batch boundary")
            for boxes in predict(net, coeffs, batch["img"].cuda().float() / 255.):
                if not np.array_equal(boxes.cpu().numpy(), target[offsets[n]:offsets[n+1]]):
                    parser.error(f"Candidate mismatch at validation index {n}")
                n += 1
                count += len(boxes)
        if n != reference["images"] or count != reference["boxes"] or count != len(target):
            parser.error("Unexpected number of images or candidates")
        print("matched", n, count)

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        raise SystemExit(f"Cannot replay: {exc}")
