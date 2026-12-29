"""Rebuild the published summaries from aggregate validation scores."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

DIR = Path(__file__).resolve().parent / "evidence"
CLASSES = "bone_anomaly bone_lesion fracture metal periosteal_reaction pronator_sign soft_tissue text".split()
ARMS = "single contrast prior uniform weighted vote fft context additive joint separate neutral amplitude difference sum synthetic shared lr tb".split()
METRICS = ["map50_95", *CLASSES]
HEADER = ["arm", "seed", "order", *METRICS]


def read_scores(path):
    wanted = {(a, str(s), o) for a in ARMS for s in range(3) for o in ("original", "stable")}
    wanted.update(("localize", str(s), "original") for s in range(3))
    wanted.add(("baseline", "fixed", "original"))
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != HEADER:
            raise ValueError("missing or invalid CSV header")
        for r in reader:
            key = tuple(r[k] for k in HEADER[:3])
            if None in r or None in r.values() or key not in wanted:
                raise ValueError(f"unexpected or duplicate score at row {reader.line_num}")
            wanted.remove(key)
            v = {k: float(r[k]) for k in METRICS}
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in v.values()):
                raise ValueError("AP outside [0,1]")
            if abs(v["map50_95"] - mean(v[c] for c in CLASSES)) > 1e-10:
                raise ValueError("eight-class mean disagrees with mAP")
            rows[key] = v
    if wanted:
        raise ValueError(f"incomplete set: missing {len(wanted)} records")
    return rows


def summary(rows):
    out = {}
    for arm in ["baseline", "localize", *ARMS]:
        scores = [v for (a, _, o), v in rows.items() if a == arm and o == "original"]
        out[arm] = {}
        for m in ("map50_95", "fracture"):
            vals = [100 * v[m] for v in scores]
            out[arm][m] = {"mean_pct": mean(vals), "sd_pp": stdev(vals) if len(vals)>1 else None}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--csv", type=Path, default=DIR / "scores.csv")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = summary(read_scores(args.csv))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    print("Original order. Mean percent (sample SD in percentage points)")
    print(f"{'arm':<16} {'mAP50-95':>18} {'fracture AP50-95':>20}")
    for name, data in result.items():
        fields = []
        for stat in data.values():
            sd = stat["sd_pp"]
            fields.append(f"{stat['mean_pct']:.5f}" + (" (fixed)" if sd is None else f" ({sd:.5f})"))
        print(f"{name:<16} {fields[0]:>18} {fields[1]:>20}")


if __name__ == "__main__":
    main()
