"""Replay fixed side refinement policies on the complete validation set."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .edge_report import ORDERS,checked_cache
from .module_report import compare,sha
from .phase_model import ACTIVE,PRIMARY,CHANNELS,FIXED,predict,refine,diagnostic
from .phase_train import sources,select,load_profiles,CODE
from .rank_eval import table
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import AUDIT,TAIL
from .task_fit import iou
from .task_study import scores,unpack

ARMS=("single",*PRIMARY,*("fixed_"+k for k in CHANNELS))
PRIOR=ROOT/"outputs/wrist39/rank-study-1798112049713462300"


def verify(folder):
    meta=read(folder,"inputs.json")
    saved=read(folder,"completed.json")
    for f in ["inputs.json","policy.json",*(f"{k}-{s}.{ext}" for s in range(3) for k,ext in
              (("model","json"),("trials","json"),("oof","npz")))]:
        if saved[f]!=sha(folder/f):
            raise ValueError("Incomplete fit or modified artifact")
    if (meta["code"]!={f:sha(Path(__file__).with_name(f)) for f in CODE}
            or sha(Path(meta["rank_fit"])/"completed.json")!=meta["rank_sha"]):
        raise ValueError("Changed training code or single-link reference")
    plan=select({s:read(folder,f"trials-{s}.json") for s in range(3)})
    if plan!=read(folder,"policy.json"):
        raise ValueError("Different patient-fold policy")
    return meta,plan


def weights(folder,s):
    d=read(folder,f"model-{s}.json")
    if d["format"]!="phase-v1" or d["seed"]!=s:
        raise ValueError("Different seed or model type")
    return unpack(d["model"])


def policy(plan,arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if arm.startswith("fixed_"):
        return arm[6:],{k:FIXED for k in ACTIVE}
    return arm,{k:plan[arm][str(k)]["gain"] for k in ACTIVE}


def validation_targets(data,matcher):
    # Diagnostic only, fixed before applying any arm. Each GT nominates one survivor.
    rows=data["rows"]
    a,b=matcher.tgt,matcher.pred
    gt=data["gt"][:,2:]
    ok=(rows[b,10]<5)&np.isin(rows[b,5],ACTIVE)&(iou(rows[b,6:10],gt[a])>=.3)
    a,b=a[ok],b[ok]
    order=np.argsort(-rows[b,4],kind="stable")
    _,first=np.unique(a[order],return_index=True)
    take=order[first]
    _,first=np.unique(b[take],return_index=True)
    take=take[first]
    return dict(ix=b[take],truth=gt[a[take]])


def verify_locked(rows,raw,fixed,hits,original):
    lock=~np.isin(rows[:,5],ACTIVE)
    if not np.array_equal(hits[lock],original[lock]):
        raise ValueError("Protected matches changed")
    for k in (*TAIL,4):
        name=NAMES[k]
        if raw["details"][name]!=fixed["details"][name] or any(
                raw[o][name]!=fixed[o][name] for o in ORDERS):
            raise ValueError("Protected class changed")


def summary(report):
    groups=report["scores"]
    tests=[(a,"single") for a in ARMS if a!="single"]+[("joint",a) for a in PRIMARY[1:]]
    tests+=[("fixed_joint","fixed_"+k) for k in CHANNELS if k!="joint"]
    tests+=[("joint","baseline"),("single","baseline")]
    report["comparisons"]={a+"_minus_"+b:{o:compare({s:v[o] for s,v in groups[a].items()},
                      {s:v[o] for s,v in groups[b].items()}) for o in ORDERS} for a,b in tests}
    passed={a:all(report["comparisons"]["joint_minus_"+a][o]["map50_95"]["wins"]==3
                  for o in ORDERS) for a in ("single",*PRIMARY[1:])}
    report["beats"]=passed
    report["accepted"]=all(passed.values())


def run(folder,deadline):
    meta,plan=verify(folder)
    dirs,dfl,_,roots=sources(Path(meta["rank_fit"]),[Path(v) for v in meta["profiles"].values()])
    prior=read(PRIOR,"report.json")
    if (read(PRIOR,"completed.json")["report.json"]!=sha(PRIOR/"report.json")
            or prior["fit_sha"]!=meta["rank_sha"]):
        raise ValueError("Different archived single")
    fixed,_=checked_cache(AUDIT,"baseline")
    root=ROOT/"outputs/wrist39"/f"phase-study-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    result=dict(scores={},diagnostics={},details={},archives={},validation={},plan=plan,fit=folder,
                fit_sha=sha(folder/"completed.json"),source=sha(Path(__file__)))
    for s in range(3):
        if sha(roots[s]/"train.npz")!=meta["train"][str(s)]:
            raise ValueError("Changed profile capture")
        data,u,profiles=load_profiles(dfl,dirs[s],roots[s],"val")
        result["validation"][s]=sha(roots[s]/"val.npz")
        rows,off=data["rows"],data["offsets"]
        out=predict(rows,profiles,u,weights(folder,s))
        matcher=Matcher(data)
        target=validation_targets(data,matcher)
        np.savez(root/f"diagnostic-{s}.npz",**target,**out)
        result["archives"][f"diagnostic-{s}.npz"]=sha(root/f"diagnostic-{s}.npz")
        ij=pairs(rows,off)
        raw,h0=matcher.score(rows[:,:6].copy())
        if raw!=fixed:
            raise ValueError("Changed original validator")
        result["scores"].setdefault("baseline",{})[s]=scores(rows[:,:6],h0,raw,fixed)
        for arm in ARMS:
            if time.monotonic()>=deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped between arms")
            key,gains=policy(plan,arm)
            pred,diag=refine(rows,off,out,key,gains,ij)
            raw,hits=matcher.score(pred)
            verify_locked(rows,raw,fixed,hits,h0)
            name=f"{arm}-{s}.npz"
            values=dict(rows=pred,tp=hits,gt=matcher.gt,offsets=off)
            if arm=="single":
                if sha(PRIOR/name)!=prior["archives"][name]:
                    raise ValueError("Stale paired reference")
                with np.load(PRIOR/name,allow_pickle=False) as r:
                    if any(not np.array_equal(v,r[k]) for k,v in values.items()):
                        raise ValueError("Different predictions from protected single")
                single=pred
                h1=hits
            diag["sides"]=diagnostic(rows,target,single,pred)
            diff=hits.astype(int)-h1.astype(int)
            diag["changes"]={k:dict(changed=int(((pred[:,:4]!=single[:,:4]).any(1)&(rows[:,5]==k)).sum()),
                gained=(diff[rows[:,5]==k]>0).sum(0).tolist(),
                lost=(diff[rows[:,5]==k]<0).sum(0).tolist()) for k in ACTIVE}
            result["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            result["diagnostics"].setdefault(arm,{})[s]=diag
            result["details"].setdefault(arm,{})[s]=raw["details"]
            np.savez_compressed(root/name,**values)
            result["archives"][name]=sha(root/name)
            print(s,arm,result["scores"][arm][s]["original"]["map50_95"],flush=True)
    summary(result)
    record(root/"report.json",result)
    # Reuse the paired score renderer, with the six-class lock made explicit.
    display={}
    for arm in ARMS:
        key,steps=policy(plan,arm)
        display[arm]={k:dict(key=key,gain=g) for k,g in steps.items()}
        display[arm][4]=dict(key="anchor",gain=0.)
    text=table(dict(result,plan=display)).replace("Rank and distribution study","Outward boundary profiles")
    (root/"table.md").write_text(text,encoding="utf8")
    record(root/"completed.json",{n:sha(root/n) for n in ("report.json","table.md")})
    print("beats",result["beats"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Expected <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a.fit,time.monotonic()+60*a.minutes)
    except (KeyError,TypeError,ValueError,RuntimeError,IndexError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
