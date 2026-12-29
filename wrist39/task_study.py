"""Fit, reload and compare class-disjoint second-link heads with locked ranks."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES,read_manifest
from .edge_report import summarize,checked_cache,ORDERS
from .module_report import compare,sha
from .run import key_hash,positive,record
from .task_eval import Matcher,pairs,predict_rows
from .task_features import HEAD,TAIL,MAPS,WIDTH,partitions,reference,AUDIT,RHO
from .task_fit import fit,ARMS

PAIRS=[(a,"single") for a in ARMS if a!="single"]+[
    ("task","geometry"),("task","neutral"),("task","half"),("task","pooled"),
    ("task","raw"),("half","pooled_half"),("quality","task"),("quality","neutral"),
    ("quality","geometry"),("task","baseline"),("single","baseline"),("geometry","baseline")]


def pack(obj):
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,dict):
        return {k:pack(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [pack(v) for v in obj]
    return obj


def unpack(obj):
    if isinstance(obj,list):
        return np.array(obj,float)
    if isinstance(obj,dict):
        return {int(k) if str(k).lstrip("-").isdigit() else k:unpack(v) for k,v in obj.items()}
    return obj


def dataset(folder,phase):
    meta=read(folder,"completed.json")[phase]
    path=folder/(phase+".npz")
    n={"train":7209,"val":3986}[phase]
    if meta["images"]!=n or sha(path)!=meta["archive"]:
        raise ValueError("Incomplete or stale extraction")
    with np.load(path,allow_pickle=False) as d:
        data=dict(d)
    r,o,g,i=(data[k] for k in ("rows","offsets","gt","info"))
    if (r.shape!=(meta["rows"],WIDTH) or o.shape!=(n+1,) or o[0]!=0 or o[-1]!=len(r)
            or np.any(np.diff(o)<0) or np.any(np.diff(o)>100) or i.shape!=(n,6)
            or g.ndim!=2 or g.shape[1]!=6 or not len(g) or (i[:,2]<=0).any()
            or not np.isin(g[:,1],range(8)).all() or not np.isin(r[:,5],range(8)).all()
            or (g[:,0]<0).any() or (g[:,0]>=n).any() or (np.diff(g[:,0])<0).any()
            or not np.isin(r[:,10],[3,4,5]).all() or not all(np.isfinite(a).all() for a in data.values())):
        raise ValueError("Invalid measurement archive")
    return data


def check_inputs(paths):
    manifest=read_manifest()
    original,train,folds=partitions(manifest["train"])
    result={}
    for f in paths:
        meta=read(f,"run.json")
        seed=meta["args"]["seed"]
        path,digest=reference(seed)
        saved=read(f,"input.json")
        if (seed in result or meta["val_keys_sha256"]!=key_hash(sorted(manifest["val"]))
                or meta["image_count"]!=3986 or saved["source"]!=path.parent.name
                or saved["sha256"]!=sha(path) or key_hash(original)!=digest or saved["rho"]!=RHO
                or saved["maps"]!=list(MAPS) or saved["train"]!=key_hash(train)
                or saved["fold_counts"]!=np.bincount(folds).tolist()
                or any(meta["code"][name]!=sha(Path(__file__).with_name(name)) for name in
                       ("task_features.py","adaptive.py","data.py","localize.py","blocks.py","tail_audit.py"))):
            raise ValueError("Duplicate seed, changed code or incompatible detector or dataset")
        result[seed]=f
    if set(result)!={0,1,2}:
        raise ValueError("All three geometry seeds are required")
    return result,folds


def scores(pred,tp,raw,expected):
    if any(raw["details"][NAMES[t]]!=expected["details"][NAMES[t]] or
           any(raw[o][NAMES[t]]!=expected[o][NAMES[t]] for o in ORDERS) for t in TAIL):
        raise ValueError("Long-tail output, matching or AP changed")
    if not np.isfinite(pred).all() or tp.shape!=(len(pred),10):
        raise ValueError("Bad prediction")
    return {order:summarize(raw[order],[NAMES[t] for t in TAIL]) for order in ORDERS}


def render(result):
    lines=["# Conditional localization study","",
           "Mean paired change +/- sample SD (percentage points) and strict wins across seeds 0,1,2.",
           "All five tail classes match the original detector in both sort orders.","",
           "| Pair | Order | mAP50-95 | Fracture | Periosteal reaction | Text | No text |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for key,d in result["comparisons"].items():
        for order,entry in d.items():
            row=[key,order]
            for k in ("map50_95","fracture","periosteal_reaction","text","without_text"):
                v=entry[k]
                row.append(f"{v['mean_pp']:+.5f} +/- {v['sd_pp']:.5f} ({v['wins']}/3)")
            lines.append("| "+" | ".join(row)+" |")
    lines.extend(["","| Arm | Seed | Original mAP (%) | Stable mAP (%) | Changed boxes | Images changed | Attenuated boxes | Restored boxes | Images losing all proposed changes |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        for s in range(3):
            v=result["scores"][arm][s]
            r=result["diagnostics"][arm][s]
            row=[arm,str(s),*[f"{100*v[o]['map50_95']:.6f}" for o in ORDERS]]
            row.extend(str(r[k]) for k in ("changed","images_changed","attenuated","restored","fully_reverted"))
            lines.append("| "+" | ".join(row)+" |")
    lines.extend(["","Training-only policy, normalized loss and IoU options. Gains scale the extra box refinement.",
                  "","| Seed | Class | Direction | Gain | OOF loss decrease | Quality direction | Gain | OOF quality increase |",
                  "|---|---|---|---:|---:|---|---:|---:|"])
    for s in range(3):
        for k in HEAD:
            rec=result["training"][s]["choices"][k]
            row=[str(s),NAMES[k]]
            for mode in ("task","quality"):
                p=rec[mode]
                row.extend([p["key"],f"{p['gain']:.5g}",f"{p['improvement']:.5g}"])
            lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)+"\n"


def study(paths,root,deadline):
    def check():
        if time.monotonic()>deadline or (root/"STOP").exists():
            raise RuntimeError("Study stopped at a stage boundary")
    directories,folds=check_inputs(paths)
    fixed,_=checked_cache(AUDIT,"baseline")
    result=dict(inputs=directories,training={},scores={},diagnostics={},archives={},evidence={})
    for seed,folder in sorted(directories.items()):
        check()
        model,policy,training=fit(dataset(folder,"train"),folds)
        path=root/f"model-{seed}.json"
        record(path,dict(format="wrist39-task-v1",seed=seed,source=read(folder,"input.json"),model=pack(model)))
        model=unpack(read(root,path.name)["model"])
        np.savez_compressed(root/f"oof-{seed}.npz",**training)
        result["training"][seed]=pack(policy)
        print("fit",seed,policy["counts"],flush=True)
    for seed,folder in sorted(directories.items()):
        check()
        model=unpack(read(root,f"model-{seed}.json")["model"])
        data=dataset(folder,"val")
        rows,off=data["rows"],data["offsets"]
        match=Matcher(data)
        base=rows[:,:6].copy()
        with np.load(AUDIT/"baseline.npz",allow_pickle=False) as original:
            if not all(np.array_equal(original[k],a) for k,a in
                        (("rows",base),("offsets",off),("gt",match.gt))):
                raise ValueError("NMS order, image offsets or target classes changed")
        raw,hits=match.score(base)
        if raw!=fixed:
            raise ValueError("Vectorized reference matching disagrees with GPU reference")
        result["scores"].setdefault("baseline",{})[seed]=scores(base,hits,raw,fixed)
        ij=pairs(rows,off)
        for arm in ARMS:
            check()
            pred,diag=predict_rows(rows,off,model,arm,ij)
            raw,hits=match.score(pred)
            metric=scores(pred,hits,raw,fixed)
            result["scores"].setdefault(arm,{})[seed]=metric
            result["diagnostics"].setdefault(arm,{})[seed]=diag
            result["evidence"].setdefault(arm,{})[seed]=raw["details"]
            np.savez_compressed(root/f"{arm}-{seed}.npz",rows=pred,tp=hits,gt=match.gt,offsets=off)
            print(seed,arm,metric["original"]["map50_95"],diag["restored"],flush=True)
    scores_by_arm=result["scores"]
    result["comparisons"]={a+"_minus_"+b:{o:compare({s:r[o] for s,r in scores_by_arm[a].items()},
                                                      {s:r[o] for s,r in scores_by_arm[b].items()})
                                          for o in ORDERS} for a,b in PAIRS}
    result["accepted"]=all(result["comparisons"]["task_minus_single"][o]["map50_95"]["wins"]==3 for o in ORDERS)
    result["archives"]={f.name:sha(f) for f in sorted(root.iterdir()) if f.suffix in (".npz",".json")}
    record(root/"report.json",result)
    (root/"table.md").write_text(render(result),encoding="utf8")
    record(root/"completed.json",{name:sha(root/name) for name in ("table.md","report.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--features",type=Path,nargs=3,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60 or len(set(a.features))!=3:
        p.error("Three distinct directories, <=60 minutes")
    try:
        torch.set_num_threads(2)
        root=ROOT/"outputs/wrist39"/f"task-study-{time.time_ns()}"
        root.mkdir()
        print("Output",root,flush=True)
        record(root/"run.json",dict(args=vars(a),code={k:sha(Path(__file__).with_name(k)) for k in
              ("task_features.py","task_fit.py","task_eval.py","task_study.py")}))
        with threadpool_limits(limits=2):
            study(a.features,root,time.monotonic()+a.minutes*60)
    except (OSError,ValueError,IndexError,KeyError,RuntimeError,TypeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
