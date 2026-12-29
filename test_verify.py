"""No weights, network, images, accelerator or third-party packages needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import verify

class Evidence(unittest.TestCase):
    def setUp(self):
        self.path = verify.DIR / "scores.csv"
        self.lines = self.path.read_text(encoding="ascii").splitlines()

    def test_aggregate(self):
        r = verify.read_scores(self.path)
        self.assertEqual(len(r), 118)
        s = verify.summary(r)
        self.assertAlmostEqual(s["weighted"]["fracture"]["mean_pct"], 56.448271, places=5)
        self.assertAlmostEqual(s["weighted"]["map50_95"]["sd_pp"], 0.00720, places=5)
        for seed in "012":
            for order in ("stable", "original"):
                prior, weighted = (r[a, seed, order] for a in ("prior", "weighted"))
                for key in ("map50_95", "fracture"):
                    self.assertGreater(weighted[key], prior[key])
                for key in set(verify.CLASSES) - {"fracture", "text"}:
                    self.assertEqual(weighted[key], prior[key])

    def test_bom_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "scores.csv"
            dest.write_text("\n".join(self.lines), encoding="utf-8-sig")
            self.assertEqual(verify.read_scores(dest), verify.read_scores(self.path))
            for lines in ([], self.lines[:-1], self.lines + self.lines[1:2], ["no,header"]):
                dest.write_text("\n".join(lines), encoding="utf8")
                with self.assertRaises(ValueError):
                    verify.read_scores(dest)
            for value in ("nan", "-0.1", "1.1", "0.5", "bad"):
                cols = self.lines[1].split(",")
                cols[3] = value
                dest.write_text("\n".join([self.lines[0], ",".join(cols), *self.lines[2:]]), encoding="ascii")
                with self.assertRaises(ValueError):
                    verify.read_scores(dest)

    def test_cli(self):
        def run(*args):
            return subprocess.run([sys.executable, verify.__file__, *args], capture_output=True, text=True, timeout=15)
        out = run("--json")
        self.assertEqual(out.returncode, 0)
        self.assertIn("weighted", json.loads(out.stdout))
        for args in (("--unknown",), ("extra",), ("--csv", "missing-file.csv")):
            err = run(*args)
            self.assertEqual(err.returncode, 2)
            self.assertEqual(err.stdout, "")
            self.assertNotIn("Traceback", err.stderr)

if __name__ == "__main__":
    unittest.main()
