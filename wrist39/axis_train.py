"""Nested patient cross-fitting for signed edge prediction, with held-out AP step selection."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_model import ACTIVE,ARMS,STEPS,crossfit,replay
from .compare import read
from .data import ROOT,NAMES
from .module_report import sha
from .phase_eval import verify as phase_verify
from .phase_model import diagnostic
from .phase_train import load_profiles,sources
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import pack

CODE=("axis_model.py","axis_train.py","phase_eval.py","phase_gate.py","phase_model.py",
      "phase_train.py","phase_features.py","task_eval.py","rank_model.py","task_fit.py")
TRIALS=[(k,.5) for k in ARMS]+[("joint",a) for a in STEPS if a!=.5]


def data_sources(parent):
    meta,_=phase_verify(parent)
    dirs,dfl,folds,roots=sources(Path(meta["rank_fit"]),[Path(p) for p in meta["profiles"].values()])
    for s in range(3):
        if meta["train"][str(s)]!=sha(roots[s]/"train.npz"):
            raise ValueError("Different phase profiles")
    return dirs,dfl,folds,roots


def direction(rows,target,single,pred):
    """Count abstentions as misses in fixed support accuracy. Also report balanced recall."""
    result=diagnostic(rows,target,single,pred)
    for k in ACTIVE:
        keep=rows[target["ix"],5]==k
        ix=target["ix"][keep]
        err=target["truth"][keep].astype(float)-single[ix,:4]
        move=pred[ix,:4].astype(float)-single[ix,:4]
        for j,stat in enumerate(result[k]):
            t=err[:,j]
            hit=move[:,j]*t>0
            valid=abs(t)>=1.
            m=(t>=1.)
            n=(t<=-1.)
            if not m.any() or not n.any():
                raise ValueError("Need both error directions")
            stat.update(fixed_accuracy=float(hit[valid].mean()),
                balanced=float(.5*(hit[m].mean()+hit[n].mean())),correct=int(hit[valid].sum()),
                majority=float(max(m.sum(),n.sum())/valid.sum()))
    return result


def trials(data,out,prior,target,check):
    r,o=data["rows"],data["offsets"]
    ij=pairs(r,o)
    matcher=Matcher(data)
    stats={}
    for arm,step in TRIALS:
        check()
        pred,diag=replay(r,o,out,prior,arm,{k:step for k in ACTIVE},ij)
        if arm=="single":
            single=pred
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        stats[f"{arm}:{step}"]=dict(ap={str(k):ap[NAMES[k]] for k in ACTIVE},
                sides=direction(r,target,single,pred),diag=diag)
    return stats


def choose(results):
    if set(results)!={0,1,2} or any(set(t)!={f"{a}:{s}" for a,s in TRIALS} for t in results.values()):
        raise ValueError("Missing complete training fold data")
    plan={}
    for k in ("2","7"):
        options=[]
        for step in STEPS:
            x=np.array([v[f"joint:{step}"]["ap"][k]-v["single:0.5"]["ap"][k] for v in results.values()])
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite AP")
            options.append(dict(gain=step,delta_pp=(100*x).tolist(),score=float(x.mean()-.5*x.std(ddof=1))))
        plan[k]=max(options,key=lambda q:(q["score"],-q["gain"]))
    return plan


def verify(folder):
    hashes=read(folder,"completed.json")
    for f in ["inputs.json","policy.json",*(f"{k}-{s}.{ext}" for s in range(3) for k,ext in
              (("model","json"),("trials","json"),("oof","npz")))]:
        if hashes[f]!=sha(folder/f):
            raise ValueError("Changed or incomplete axis fit")
    inputs=read(folder,"inputs.json")
    parent=Path(inputs["parent"])
    if (sha(parent/"completed.json")!=inputs["parent_digest"]
            or inputs["code"]!={k:sha(Path(__file__).with_name(k)) for k in CODE}):
        raise ValueError("Training source changed")
    plan=read(folder,"policy.json")
    if plan!=choose({s:read(folder,f"trials-{s}.json") for s in range(3)}):
        raise ValueError("Training policy mismatch")
    return parent,{int(k):v["gain"] for k,v in plan.items()}


def run(a,deadline):
    dirs,dfl,folds,roots=data_sources(a.parent)
    folder=ROOT/"outputs/wrist39"/f"axis-fit-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped at training boundary")
    record(folder/"inputs.json",dict(parent=a.parent,parent_digest=sha(a.parent/"completed.json"),
               code={k:sha(Path(__file__).with_name(k)) for k in CODE}))
    results={}
    for s in range(3):
        check()
        data,u,profiles=load_profiles(dfl,dirs[s],roots[s],"train")
        state,out,target=crossfit(data,profiles,u,folds,check)
        with np.load(a.parent/f"oof-{s}.npz",allow_pickle=False) as z:
            active=np.isin(data["rows"][:,5],ACTIVE)
            if not np.allclose(z["single"][active],out["single"][active],rtol=0,atol=1.e-9) or any(
                    not np.array_equal(z[q],target[q]) for q in ("ix","truth","fold")):
                raise ValueError("Misaligned first stage")
            old={k:z[k] for k in ("contrast","joint")}
        record(folder/f"model-{s}.json",dict(seed=s,format="axis-v1",model=pack(state)))
        np.savez(folder/f"oof-{s}.npz",**out,**target)
        print("fit",s,flush=True)
        results[s]=trials(data,out,old,target,check)
        record(folder/f"trials-{s}.json",results[s])
        print("scored",s,len(results[s]),flush=True)
    plan=choose(results)
    record(folder/"policy.json",plan)
    record(folder/"completed.json",{f.name:sha(f) for f in folder.iterdir() if f.is_file()})
    print("selected",plan,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use at most 60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,TypeError,OSError,KeyError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
