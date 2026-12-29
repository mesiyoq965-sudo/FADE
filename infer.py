"""Offline weighted-neighbor inference on a synthetic target or a square PNG."""
import argparse
from contextlib import redirect_stdout
import sys
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--image", type=Path, help="1024 x 1024 grayscale or RGB 8-bit PNG")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights")
    args = parser.parse_args()
    if args.image is not None and not args.image.is_file():
        parser.error("Input image not found")
    files = [args.weights / f for f in ("detector.pt", "axis.json", "phase.json")]
    if not all(f.is_file() for f in files):
        parser.error("Missing parameters. See docs/RUN.md for the offline bundle.")
    with redirect_stdout(sys.stderr):
        result = run(args, files)
    print(json.dumps(result, allow_nan=False))


def run(args, files):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from wrist39.data import NAMES
    from wrist39.localize import read_local
    from wrist39.neighbor_live import predict
    from wrist39.task_study import unpack

    torch.set_num_threads(3)
    if args.image is None:
        img = Image.new("L", (1024, 1024), 24)
        pen = ImageDraw.Draw(img)
        for x in (320, 565):
            pen.rounded_rectangle((x, 160, x+136, 904), radius=67, fill=128, outline=217, width=12)
        pen.line((309, 477, 471, 539), fill=30, width=14)
    else:
        with Image.open(args.image) as src:
            if src.format != "PNG" or src.size != (1024, 1024) or src.mode not in ("L", "RGB"):
                raise ValueError("Expected a 1024 x 1024 8-bit RGB or grayscale PNG")
            img = src.convert("RGB")
    x = torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)[None].float() / 255.
    model = read_local(files[0])
    coeffs = [unpack(json.loads(f.read_text(encoding="utf-8-sig"))) for f in files[1:]]
    boxes = predict(model, coeffs, x)[0]
    if boxes.ndim != 2 or boxes.shape[1] != 6 or not torch.isfinite(boxes).all():
        raise ValueError("Invalid candidate tensor")
    output = {"synthetic": args.image is None, "shape": list(boxes.shape),
              "unit": "pixel", "detections": []}
    if args.image:
        output["detections"] = [{"xyxy": row[:4], "score": row[4], "label": NAMES[int(row[5])]}
                                for row in boxes.tolist()]
    return output


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, ImportError, EOFError) as err:
        raise SystemExit(f"Cannot run detector: {err}")
