"""Run model tests with disposable, untrained weights unless explicitly requested."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--real", action="store_true", help="require both local checkpoints")
    args = parser.parse_args()
    from wrist39 import model
    import torch
    torch.set_num_threads(3)
    root = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        paths = {"BASELINE": model.BASELINE, "COCO": model.COCO}
        if args.real:
            if not all(p.is_file() for p in paths.values()):
                parser.error("Missing baseline or COCO weights. See docs/RUN.md.")
        else:
            print("Synthetic checkpoints for architecture tests only.", flush=True)
            for key, nc in (("BASELINE", 8), ("COCO", 80)):
                torch.manual_seed(39)
                net = model.tasks.DetectionModel("yolov8n.yaml", nc=nc, verbose=False)
                # Calibrate frozen batch norm on noise to avoid vanishing activations.
                if nc == 8:
                    net.train()
                    for m in net.modules():
                        if isinstance(m, torch.nn.BatchNorm2d):
                            m.momentum = None
                            m.reset_running_stats()
                    with torch.no_grad():
                        for _ in range(5):
                            net(torch.rand(4, 3, 256, 256))
                    net.eval()
                paths[key] = Path(tmp) / (key + ".pt")
                torch.save({"model": net}, paths[key])
        with patch.multiple(model, **paths):
            tests = unittest.defaultTestLoader.discover(str(root / "wrist39"), top_level_dir=str(root))
            return not unittest.TextTestRunner().run(tests).wasSuccessful()

if __name__ == "__main__":
    raise SystemExit(main())
