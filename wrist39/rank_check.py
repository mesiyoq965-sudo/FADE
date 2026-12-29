"""Paired active controls at the same amplitude plus independent live/archive checks."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .edge_report import ORDERS,checked_cache
from .module_report import sha,compare
from .rank_train import load_signals
from .rank_eval import verify_fit,weights
from .rank_model import compose,predict_parts
from .run import record,positive
from .task_eval import Matcher,enforce,pairs
from .task_features import AUDIT,TAIL
from .task_study import scores
from .task_audit import curves

FORCE=("n_none","n_half","n_all","u_none","u_half","u_all","u_neutral")


def verified(folder):
    if read(folder,"completed.json")["report.json"]!=sha(folder/"report.json"):
        raise ValueError("Incomplete report or wrong digest")
    return read(folder,"report.json")


def check_live(lives,study,report):
    result={}
    for root in lives:
        run=read(root,"run.json")["args"]
        s=run["seed"]
        original=Path(run["study"])
        source=verified(original)
        done=read(root,"completed.json")
        if set(done)!={"single","joint","peri_force"} or s in result:
            raise ValueError("Duplicate or incomplete live validation")
        for arm,item in done.items():
            name=f"{arm}-{s}.npz"
            if (not item["identical"] or sha(original/name)!=source["archives"][name]
                    or sha(study/name)!=report["archives"][name]):
                raise ValueError("Stale prediction archive")
            with np.load(original/name,allow_pickle=False) as a,np.load(study/name,allow_pickle=False) as b, \
                    np.load(root/(arm+".npz"),allow_pickle=False) as c:
                if any(not np.array_equal(a[k],b[k]) or not np.array_equal(b[k],c[k]) for k in
                       ("rows","gt","tp","offsets")):
                    raise ValueError("Rerun differs from observed GPU outputs")
        result[s]=dict(folder=root,verified=sorted(done))
    if set(result)!={0,1,2}:
        raise ValueError("Three live seeds required")
    return result


def audit_all(root,report,base):
    checked=0
    for mode,group in report["scores"].items():
        if mode in ("baseline","prior"):
            continue
        for s,entry in group.items():
            path=root/f"{mode}-{s}.npz"
            if sha(path)!=report["archives"][path.name]:
                raise ValueError("Changed metrics archive")
            with np.load(path,allow_pickle=False) as f:
                a=dict(f)
            protected=list(TAIL)
            if mode not in ("peri_force","peri_single","peri_joint","free"):
                protected.append(4)
            mask=np.isin(base["rows"][:,5],protected)
            if (not np.array_equal(a["rows"][:,4:],base["rows"][:,4:])
                    or any(not np.array_equal(a[k],base[k]) for k in ("gt","offsets"))
                    or any(not np.array_equal(a[k][mask],base[k][mask]) for k in ("rows","tp"))
                    or any(abs(curves(a,k).mean()-entry["original"][NAMES[k]])>1e-12 for k in NAMES)):
                raise ValueError("Changed ranks, protected outputs or AP")
            checked+=1
    return checked


def run(a):
    deadline=time.monotonic()+a.minutes*60
    d=verified(a.study)
    extra=verified(a.extra)
    if sha(a.study/"report.json")!=extra["source_sha"]:
        raise ValueError("Wrong study paired with follow-up")
    fit=Path(d["fit"])
    inputs,_=verify_fit(fit)
    root=ROOT/"outputs/wrist39"/f"rank-controls-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    def check():
        if (root/"STOP").exists() or time.monotonic()>deadline:
            raise RuntimeError("Stopped between controls")
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as f:
        base=dict(f)
    out=dict(study=a.study,extra=a.extra,live=check_live(a.live,a.study,d),
             main_checked=audit_all(a.study,d,base),extra_checked=audit_all(a.extra,extra,base),
             scores={},changes={},archives={})
    for s in range(3):
        check()
        data,u=load_signals(Path(inputs["dfl"]),Path(inputs["features"][str(s)]),"val")
        rows,off=data["rows"],data["offsets"]
        parts=predict_parts(rows,u,weights(fit,s))
        mask=(rows[:,5]==2)&(rows[:,10]<5)
        matcher=Matcher(data)
        ij=pairs(rows,off)
        with np.load(a.study/f"single-{s}.npz",allow_pickle=False) as f:
            ref=dict(f)
        for key in FORCE:
            check()
            xy=compose(rows,parts,"single",0.)
            xy[rows[:,5]==4]=rows[rows[:,5]==4,:4]
            xy[mask]=compose(rows,parts,key,.25)[mask]
            pred,_=enforce(rows,xy,ij)
            raw,tp=matcher.score(pred)
            if (not np.array_equal(pred[~mask],ref["rows"][~mask]) or
                    not np.array_equal(tp[rows[:,5]!=2],ref["tp"][rows[:,5]!=2])):
                raise ValueError("Changes outside the targeted class")
            with np.load(a.study/f"joint-{s}.npz",allow_pickle=False) as joint:
                if key=="u_all" and not np.array_equal(pred,joint["rows"]):
                    raise ValueError("Mismatched active primary treatment")
            out["scores"].setdefault(key,{})[s]=scores(pred,tp,raw,fixed)
            out["changes"].setdefault(key,{})[s]=dict(
                boxes=int((pred!=ref["rows"]).any(1).sum()),
                gained=(tp&~ref["tp"]).sum(0).tolist(),lost=(~tp&ref["tp"]).sum(0).tolist(),
                fracture_ap_pp=((curves(dict(rows=pred,tp=tp,gt=matcher.gt),2)-curves(ref,2))*100).tolist())
            path=root/f"{key}-{s}.npz"
            np.savez_compressed(path,rows=pred,tp=tp,gt=matcher.gt,offsets=off)
            out["archives"][path.name]=sha(path)
    groups={**out["scores"],"single":{int(s):x for s,x in d["scores"]["single"].items()}}
    contrasts=[(k,"single") for k in FORCE]+[("u_all",k) for k in ("n_all","u_neutral","u_half","u_none")]
    out["comparisons"]={x+"_minus_"+y:{o:compare({s:r[o] for s,r in groups[x].items()},
                 {s:r[o] for s,r in groups[y].items()}) for o in ORDERS} for x,y in contrasts}
    lines=["# Active fracture-only ablations","","All controls use gain 0.25. Other classes match single.",
           "Exploratory, after validation. Differences in percentage points.","",
           "| Contrast | Order | Mean | Sample SD | Wins | Seed 0 | Seed 1 | Seed 2 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,item in out["comparisons"].items():
        for o,values in item.items():
            v=values["map50_95"]
            row=[key,o,f"{v['mean_pp']:+.6f}",f"{v['sd_pp']:.6f}",str(v["wins"]),
                 *[f"{q:+.6f}" for q in v["by_seed_pp"].values()]]
            lines.append("| "+" | ".join(row)+" |")
    record(root/"report.json",out)
    (root/"table.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    record(root/"completed.json",{k:sha(root/k) for k in ("table.md","report.json")})
    print("Checked",out["main_checked"],out["extra_checked"],len(out["archives"]))


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--extra",type=Path,required=True)
    p.add_argument("--live",type=Path,nargs=3,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if len(set(a.live))!=3 or a.minutes>60:
        p.error("Three different live folders, at most 60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a)
    except (KeyError,ValueError,RuntimeError,TypeError,IndexError,OSError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
