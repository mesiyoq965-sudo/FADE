"""Matched one-pass study, one GPU at a time. Reuse only validated completed arms."""
import argparse
import gc
import hashlib
import math
import os
from pathlib import Path

import torch

from .compare import metrics, read
from .data import ROOT, WristData
from .intervene import effects, scores
from .model import BASELINE
from .run import record, setup
from .train import arguments, train

ARMS = {
    "full": ("full", "bounded", True),
    "no_balance": ("full", "bounded", False),
    "independent": ("independent", "bounded", True),
    "geometry": ("geometry", "bounded", True),
    "context": ("context", "bounded", True),
    "legacy": ("full", "legacy", True),
    "plain": ("plain", "legacy", False),
}
FILES = ("__init__.py","train.py","balance.py","data.py","model.py","blocks.py","run.py")
OUT = ROOT/"outputs/wrist39"


def config(name, seed):
    mode,links,balance = ARMS[name]
    cmd = ["--init","wrist","--rapid","--epochs","1","--variant",mode,"--links",links,
           "--batch","8","--workers","2","--seed",str(seed)]
    return arguments(cmd+(["--balance"] if balance else []))[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contract(folder, arm, reference, seed):
    run = read(folder,"run.json")
    meta = read(folder,"transfer.json")
    flags = vars(config(arm,seed))
    expected = dict(mode=flags["variant"],layers=[15,18],gamma=.06,center_residual=False,links=flags["links"])
    if (run["args"] != flags or meta["architecture"] != expected or meta["skipped"]
            or meta["images"]!=14403 or run["image_count"]!=3986 or meta["source"]!="wrist"
            or meta["weights_sha256"] != digest(BASELINE)
            or run["manifest_sha256"] != digest(ROOT/"data1/dataset_split_patientwise_70_20_10.csv")
            or any(run["code"][k]!=digest(Path(__file__).with_name(k)) for k in FILES)):
        raise ValueError(f"Source, data or run configuration mismatch for {arm}")
    protocol = [run[k] for k in ("val_keys_sha256","manifest_sha256","metrics","torch","numpy")]
    protocol += [meta[k] for k in ("train_keys_sha256","census","weights_sha256")]
    if reference is not None and protocol != reference:
        raise ValueError(f"Unmatched data or metric protocol in {folder}")
    return protocol


def validate(folder, arm, ref, seed, counts):
    contract(folder,arm,ref,seed)
    done = read(folder,"completed.json")
    row = read(folder,"epoch-001.json")
    m = row["metrics"]
    updates = math.ceil(14403/8)
    if (done["epochs"] != 1 or row["epoch"]!=1 or row["updates"]+row["skipped"]!=updates
            or row["updates"]!=done["updates"] or row["updates"]<=0
            or done["best_map"]!=m["map50_95"] or not (folder/"best.pt").is_file()):
        raise ValueError(f"Incomplete training record in {folder}")
    here = {k:v["count"] for k,v in m["per_class"].items()}
    metrics(row,counts if counts else here)
    return row,here


def summarize(folders, seed, output):
    ref = contract(folders["full"],"full",None,seed)
    tail = read(folders["full"],"transfer.json")["census"]["tail"]
    rows,raw = {},{}
    counts = None
    for arm,folder in folders.items():
        row,counts = validate(folder,arm,ref,seed,counts)
        raw[arm] = row["metrics"]
        rows[arm] = dict(folder=folder.name, elapsed=row["elapsed_seconds"],updates=row["updates"],
                         skipped=row["skipped"], links=row["link_coefficients"],
                         scores=scores(row["metrics"],tail))
    diff = {}
    for control in ("no_balance","legacy","plain","independent"):
        if control in rows:
            diff["full_minus_"+control] = {k:100*(v-rows[control]["scores"][k])
                for k,v in rows["full"]["scores"].items()}
    factorial = {}
    if {"geometry","context","independent"} <= set(rows):
        factorial = effects(raw,tail)
    complete = set(ARMS)==set(rows)
    record(output/"summary.json",dict(seed=seed,tail=tail,validation_boxes=counts,
            complete=complete, all_updates=all(r["skipped"]==0 for r in rows.values()),
            arms=rows,differences_pp=diff,factorial_pp=factorial))
    lines = ["# Matched one-pass study", "", f"Seed {seed}, 14403 train, 3986 validation.",
             "AP50-95 in percent. Single seed, exploratory results.", "",
             "| Arm | mAP | Tail macro | Fracture | Bone anomaly | Bone lesion | Skips |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,r in rows.items():
        vals = [r["scores"][k]*100 for k in ("map50_95","tail_macro","fracture","bone_anomaly","bone_lesion")]
        lines.append(f"| [{arm}](../{r['folder']}/epoch-001.json) | " +
                     " | ".join(f"{v:.4f}" for v in vals)+f" | {r['skipped']} |")
    lines.extend(["", "Completed all arms." if complete else "Partial results. Training in progress or interrupted."])
    tmp = output/"table.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    os.replace(tmp,output/"table.md")
    print(lines[-3],flush=True)


def run(first, report_only):
    first = first.resolve()
    if first.parent!=OUT.resolve() or not first.name.startswith("full-"):
        raise ValueError("Supply the completed full run folder inside outputs/wrist39")
    seed = read(first,"run.json")["args"]["seed"]
    contract(first,"full",None,seed)
    output = OUT/("study-"+first.name)
    output.mkdir(exist_ok=True)
    print("Study",output,flush=True)
    folders = {"full":first}
    index = output/"arms.json"
    if index.exists():
        previous = read(output,index.name)
        if previous.get("full")!=first.name or not set(previous)<=set(ARMS):
            raise ValueError("Invalid arm history")
        for arm,name in previous.items():
            if not isinstance(name,str) or (OUT/name).resolve().parent!=OUT.resolve():
                raise ValueError("Invalid run directory")
            folders[arm] = OUT/name
    summarize(folders,seed,output)
    if report_only or len(folders)==len(ARMS):
        return
    manifest,val,device,amp = setup(config("full",seed))
    ds = WristData("train",manifest,1024,8,augment=False)
    for name in ARMS:
        if name in folders:
            continue
        if (output/"STOP").exists():
            print("Stopped between arms",flush=True)
            return
        gc.collect()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print("Starting",name,flush=True)
        folder = train(config(name,seed),prepared=(ds,val,device,amp))
        folders[name] = folder
        summarize(folders,seed,output)
        record(index,{k:v.name for k,v in folders.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--first",type=Path,required=True)
    p.add_argument("--report-only",action="store_true")
    a = p.parse_args()
    try:
        run(a.first,a.report_only)
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,FloatingPointError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
