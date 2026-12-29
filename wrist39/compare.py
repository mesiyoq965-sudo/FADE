"""Compare completed, matched one-epoch adaptation runs against a fixed detector."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path


def read(folder, filename):
    obj = json.loads((folder / filename).read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid record in {folder / filename}")
    return obj


def describe(values):
    return dict(mean=statistics.mean(values), sd=statistics.stdev(values) if len(values)>1 else None)


def protocol(row):
    return (row.get("manifest_sha256"),
            [row[k] for k in ("version", "torch", "numpy", "image_count", "val_keys_sha256", "metrics")],
            [row["args"][k] for k in ("size", "batch", "device", "fp32", "val_limit")],
            [row["code"][k] for k in ("data.py", "model.py", "run.py")])


def metrics(record, counts):
    m = record["metrics"]
    pc = m["per_class"]
    if ({k:v["count"] for k,v in pc.items()} != counts or m["images"] != 3986
            or any(not isinstance(n,int) or n<1 for n in counts.values())
            or len(pc) != 8 or m["classes"] != 8):
        raise ValueError("Expected the same complete eight-class validation set")
    result = dict(map50=m["map50"], map50_95=m["map50_95"], fracture_ap50=pc["fracture"]["ap50"])
    result.update({k+"_ap50_95": v["ap50_95"] for k,v in pc.items()})
    if any(not 0 <= x <= 1 for x in result.values()):
        raise ValueError("Invalid AP")
    for metric, key in (("map50","ap50"), ("map50_95","ap50_95")):
        if not math.isclose(m[metric], statistics.mean(c[key] for c in pc.values()), abs_tol=1e-8):
            raise ValueError("Macro average mismatch")
    return result


def compare(baseline, runs):
    base = read(baseline, "run.json")
    ref = read(baseline, "metrics.json")
    if (ref["model"]["source"] != "wrist" or base["args"]["weights"] is not None
            or base["args"]["val_limit"] is not None or base["metrics"]["split"] != "val"):
        raise ValueError("Expected the fixed historical wrist baseline on validation")
    counts = {k:v["count"] for k,v in ref["metrics"]["per_class"].items()}
    reference = metrics(ref, counts)
    records, groups = [], {}
    shared = None
    for folder in runs:
        meta = read(folder,"run.json")
        args = meta["args"]
        mode, seed = args["variant"], args["seed"]
        if protocol(meta) != protocol(base) or not args["blocks_only"] or args["init"] != "wrist" or args["epochs"] != 1:
            raise ValueError(f"Incompatible evaluation or adaptation protocol in {folder}")
        done = read(folder,"completed.json")
        log = read(folder,"epoch-001.json")
        transfer = read(folder,"transfer.json")
        if (done["epochs"] != 1 or done["updates"] != log["updates"] or log["epoch"] != 1
                or log["updates"] != math.ceil(transfer["images"]/args["batch"])
                or log["skipped"] or done["best_map"] != log["metrics"]["map50_95"]
                or transfer["source"] != "wrist" or transfer["skipped"]
                or transfer.get("weights_sha256") != ref["model"].get("weights_sha256")
                or (args["train_limit"] and transfer["images"] != args["train_limit"])
                or transfer["architecture"]["mode"] != mode or not (folder/"best.pt").is_file()):
            raise ValueError(f"Incomplete run or failed updates in {folder}")
        contract = ({k:v for k,v in args.items() if k not in ("seed","variant")},
                    tuple(meta["code"][k] for k in ("blocks.py","train.py")),
                    transfer["trainable"], transfer["images"], transfer.get("train_keys_sha256"))
        if shared is None:
            shared = contract
        if shared != contract:
            raise ValueError(f"Unmatched training configuration in {folder}")
        by_seed = groups.setdefault(mode,{})
        if seed in by_seed:
            raise ValueError(f"Duplicate {mode} seed {seed}")
        by_seed[seed] = metrics(log,counts)
        records.append(dict(folder=folder.name, seed=seed, mode=mode, updates=log["updates"],
                            metrics=by_seed[seed]))
    if not groups:
        raise ValueError("Need at least one run")
    seeds = sorted(next(iter(groups.values())))
    if any(sorted(group) != seeds for group in groups.values()):
        raise ValueError("Unpaired seeds")
    summary = {}
    for mode, group in groups.items():
        stats = {}
        for k,v in reference.items():
            values = [group[s][k] for s in seeds]
            stats[k] = {**describe(values), "delta_pp": 100*(statistics.mean(values)-v)}
        summary[mode] = stats
    paired = {}
    if "independent" in groups:
        for mode, group in groups.items():
            if mode != "independent":
                paired[mode] = {k:describe([100*(group[s][k]-groups["independent"][s][k])
                                          for s in seeds]) for k in reference}
    return dict(baseline=baseline.name, reference=reference, counts=counts, seeds=seeds,
                val_keys_sha256=base["val_keys_sha256"], evaluation=base["metrics"],
                training=shared[0], raw=records, summary=summary, paired_vs_independent_pp=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    a = p.parse_args()
    try:
        table = compare(a.baseline, a.runs)
        dest = a.baseline.parent / f"comparison-{time.time_ns()}.json"
        text = json.dumps(table, indent=2, allow_nan=False)
        with dest.open("x", encoding="utf8") as f:
            f.write(text)
        print(dest)
        for name, row in table["summary"].items():
            for key in ("map50", "map50_95", "fracture_ap50","fracture_ap50_95"):
                print(name, key, row[key])
    except (KeyError, TypeError, OSError, ValueError) as e:
        p.error(f"Cannot compare records: {e}")


if __name__ == "__main__":
    main()
