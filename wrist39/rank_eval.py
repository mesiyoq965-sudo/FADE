"""Evaluate the fixed, fold-selected policies without fitting anything on validation."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .edge_report import checked_cache,ORDERS,summarize
from .module_report import compare,sha
from .rank_model import ARMS,HEAD,apply_policy,predict_parts
from .rank_train import load_signals,policy
from .run import positive,record
from .task_eval import Matcher,pairs,enforce
from .task_features import AUDIT,reference
from .task_study import check_inputs,unpack,scores

PRIOR=ROOT/"outputs/wrist39/task-study-1798110911340536000"
PAIRS=[(a,"single") for a in ARMS if a!="single"]+[
    ("joint",b) for b in ("baseline","neutral","plain","rank","uncertainty","half","prior")]+[
    ("single","baseline"),("single","prior"),("peri_joint","peri_single"),
    ("peri_joint","baseline"),("peri_force","joint"),("peri_joint","joint")]


def verify_fit(folder):
    inputs=read(folder,"inputs.json")
    saved=read(folder,"completed.json")
    for f in ["inputs.json","policy.json",*(f"{k}-{s}.{ext}" for s in range(3) for k,ext in
              (("model","json"),("trials","json"),("oof","npz")))]:
        if saved[f]!=sha(folder/f):
            raise ValueError("Incomplete fit or modified artifact")
    for name,h in inputs["code"].items():
        if sha(Path(__file__).with_name(name))!=h:
            raise ValueError("Changed fitting source")
    plan=unpack_plan(read(folder,"policy.json"))
    trials={s:read(folder,f"trials-{s}.json") for s in range(3)}
    for group in trials.values():
        if len(group)!=23:
            raise ValueError("Missing candidate scores")
        for entry in group.values():
            for name in ("loss","ap"):
                entry[name]={int(k):v for k,v in entry[name].items()}
    if policy(trials)!=plan:
        raise ValueError("Policy inconsistent with train-only trials")
    return inputs,plan


def unpack_plan(x):
    return {a:{int(k):v for k,v in part.items()} for a,part in x.items()}


def weights(folder,s):
    state=read(folder,f"model-{s}.json")
    detector,_=reference(s)
    if (state["format"]!="wrist39-rank-v1" or state["seed"]!=s or state["detector"]!=sha(detector)):
        raise ValueError("Geometry weights changed")
    return unpack(state["model"])


def refine(rows,off,parts,plan,arm,ij=None):
    xy=apply_policy(rows,parts,plan,arm)
    pred,diag=enforce(rows,xy,pairs(rows,off) if ij is None else ij)
    img=np.repeat(np.arange(len(off)-1),np.diff(off))
    wanted=(xy!=rows[:,:4]).any(1)
    changed=(pred[:,:4]!=rows[:,:4]).any(1)
    diag.update(changed_images=int(len(np.unique(img[changed]))),
                reverted_images=int(len(np.setdiff1d(img[wanted],img[changed]))),
                moved_by_class={NAMES[k]:int((changed&(rows[:,5]==k)).sum()) for k in HEAD})
    return pred,diag


def table(d):
    lines=["# Rank and distribution study","","Three paired seeds. Units are percentage points.",
           "","| Arm | Original mAP (%) | Stable mAP (%) | Fracture (%) | Periosteal reaction (%) | Text (%) | Tail (%) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,rows in d["scores"].items():
        keys=[("original","map50_95"),("stable","map50_95")]+[("original",k) for k in
              ("fracture","periosteal_reaction","text","tail_macro")]
        row=[name]+[f"{100*np.mean([v[o][k] for v in rows.values()]):.6f}" for o,k in keys]
        lines.append("| "+" | ".join(row)+" |")
    lines+=["","| Pair | Order | Mean | Sample SD | Wins | Seed 0 | Seed 1 | Seed 2 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,pair in d["comparisons"].items():
        for o,v in pair.items():
            q=v["map50_95"]
            row=[key,o,f"{q['mean_pp']:+.6f}",f"{q['sd_pp']:.6f}",str(q["wins"]),
                 *[f"{x:+.6f}" for x in q["by_seed_pp"].values()]]
            lines.append("| "+" | ".join(row)+" |")
    lines+=["","Selection from patient folds only. Gains apply to the conditional residual.",
            "","| Arm | Fracture | Periosteal reaction | Text |","|---|---|---|---|"]
    for arm,choices in d["plan"].items():
        row=[arm]+[f"{choices[k]['key']} ({choices[k]['gain']:g})" for k in HEAD]
        lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)+"\n"


def run(folder,deadline):
    inputs,plan=verify_fit(folder)
    paths,_=check_inputs([Path(s) for s in inputs["features"].values()])
    dfl=Path(inputs["dfl"])
    if sha(dfl/"completed.json")!=inputs["digest"] or sha(PRIOR/"report.json")!=read(PRIOR,"completed.json")["report.json"]:
        raise ValueError("Detector or previous report changed")
    previous=read(PRIOR,"report.json")
    fixed,_=checked_cache(AUDIT,"baseline")
    root=ROOT/"outputs/wrist39"/f"rank-study-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    out=dict(fit=folder,fit_sha=sha(folder/"completed.json"),source=sha(Path(__file__)),plan=plan,
             scores={},diagnostics={},details={},checks={},archives={})
    for s,path in sorted(paths.items()):
        data,u=load_signals(dfl,path,"val")
        rows,off=data["rows"],data["offsets"]
        model=weights(folder,s)
        parts=predict_parts(rows,u,model)
        matcher=Matcher(data)
        ij=pairs(rows,off)
        base=rows[:,:6].copy()
        expected,hits=matcher.score(base)
        if expected!=fixed:
            raise ValueError("Original AP or labels changed")
        out["scores"].setdefault("baseline",{})[s]=scores(base,hits,expected,fixed)
        out["scores"].setdefault("prior",{})[s]=previous["scores"]["single"][str(s)]
        fn=f"single-{s}.npz"
        if sha(PRIOR/fn)!=previous["archives"][fn]:
            raise ValueError("Stale prior")
        with np.load(PRIOR/fn,allow_pickle=False) as past:
            prior=past["rows"]
        if not np.array_equal(prior[:,4:],rows[:,4:6]):
            raise ValueError("Different candidate ranks")
        peri=rows[:,5]==4
        for arm in ARMS:
            if time.monotonic()>=deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped between arms")
            pred,diag=refine(rows,off,parts,plan,arm,ij)
            raw,hits=matcher.score(pred)
            if arm=="single" and not np.array_equal(pred[~peri],prior[~peri]):
                raise ValueError("Single-head control changed outside class 4")
            if arm=="single":
                control=pred
            if arm=="joint":
                joint=pred
            if arm.startswith("peri_") and not np.array_equal(pred[~peri],(control if arm=="peri_single" else joint)[~peri]):
                raise ValueError("Non-periosteal changes in a class-4 switch")
            name=NAMES[4]
            if not arm.startswith("peri_") and (raw["details"][name]!=fixed["details"][name] or any(
                    raw[o][name]!=fixed[o][name] for o in ORDERS)):
                raise ValueError("Periosteal protection failed")
            out["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            out["diagnostics"].setdefault(arm,{})[s]=diag
            out["details"].setdefault(arm,{})[s]=raw["details"]
            name=f"{arm}-{s}.npz"
            np.savez_compressed(root/name,rows=pred,tp=hits,gt=matcher.gt,offsets=off)
            out["archives"][name]=sha(root/name)
            print(s,arm,out["scores"][arm][s]["original"]["map50_95"],flush=True)
        out["checks"][s]=read(folder,f"model-{s}.json")["scale_check"]
    groups=out["scores"]
    out["comparisons"]={a+"_minus_"+b:{o:compare({s:v[o] for s,v in groups[a].items()},
                                    {s:v[o] for s,v in groups[b].items()}) for o in ORDERS} for a,b in PAIRS}
    out["accepted"]=all(out["comparisons"]["joint_minus_"+a][o]["map50_95"]["wins"]==3
                        for a in ("single","neutral") for o in ORDERS)
    record(root/"report.json",out)
    (root/"table.md").write_text(table(out),encoding="utf8")
    record(root/"completed.json",{n:sha(root/n) for n in ("report.json","table.md")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Limit runtime to <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a.fit,time.monotonic()+a.minutes*60)
    except (KeyError,RuntimeError,ValueError,OSError,IndexError,TypeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
