"""Train-fold screening of a phase tie-breaker constrained to the two branch estimates."""
from pathlib import Path
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import direction,data_sources,verify as verify_axis
from .carrier_model import prior_shift
from .carrier_train import train_priors,verify
from .data import ROOT,NAMES
from .module_report import sha
from .phase_model import refine
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import dataset

ARMS=("prior","additive","joint","separate","amplitude","neutral","reverse","disagree")


def blend(a,b,c):
    if a.shape!=b.shape or a.shape!=c.shape or not all(np.isfinite(v).all() for v in (a,b,c)):
        raise ValueError("Invalid voting inputs")
    pref=c/np.hypot(c,.005)
    return .25*(a+b+abs(a-b)*pref)


def vote(out,name):
    if name not in ARMS:
        raise ValueError("Unknown phase vote")
    a,b=out["fft"],out["context"]
    if name=="prior":
        return np.zeros_like(a)
    if name=="additive":
        return .25*(a+b)
    if name=="neutral":
        return blend(out["input"],b,out["raw_cross"])
    c=out[{"amplitude":"modulus","separate":"harmonic"}.get(name,"cross")]
    if name=="disagree":
        c=np.where(a*b<0.,c,0.)
    return blend(a,b,-c if name=="reverse" else c)


def evaluate(data,axis,old,out,target,check):
    r,o=data["rows"],data["offsets"]
    ij=pairs(r,o)
    matcher=Matcher(data)
    base=prior_shift(r,old,axis)
    stats={}
    for name in ARMS:
        check()
        step=vote(out,name)
        pred,diag=refine(r,o,dict(single=base+step),"single",{2:0.,7:0.},ij)
        if name=="prior":
            prior=pred
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        metric=direction(r,target,prior,pred)
        per={}
        for k in (2,7):
            ix=target["ix"][r[target["ix"],5]==k]
            # Raw vote at the matched proposal before clipping and local collision handling.
            conflict=out["fft"][ix]*out["context"][ix]<0.
            per[k]=dict(ap=ap[NAMES[k]],sides=metric[k],conflict=float(conflict.mean()),
                        switched=float(np.mean(step[ix]*vote(out,"additive")[ix]<0.)))
        stats[name]=dict(classes=per,diagnostics=diag)
    return stats


def screening(values):
    """Screen before further validation. Meta choices never use a validation ranking."""
    result={}
    for name in ("joint","disagree"):
        result[name]={}
        for alt in ("prior","additive","separate","neutral","amplitude","reverse"):
            delta=np.array([[v[name]["classes"][k]["ap"]-v[alt]["classes"][k]["ap"]
                             for k in (2,7)] for v in values])
            result[name][alt]=dict(fracture_pp=(100*delta[:,0]).tolist(),map_pp=(100*delta.sum(1)/8).tolist(),
                                  passed=bool((delta[:,0]>0).all() and (delta.sum(1)>0).all()))
    return result


def run(a):
    deadline=time.monotonic()+a.minutes*60
    meta=verify(a.fit)
    parent=Path(meta["parent"])
    phase,_=verify_axis(parent)
    # Only training inputs. No validation predictions, subjects or labels.
    dirs,_,folds,_=data_sources(phase)
    root=ROOT/"outputs/wrist39"/f"phase-vote-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    def check():
        if (root/"STOP").exists() or time.monotonic()>deadline:
            raise RuntimeError("Stopped at seed or arm boundary")
    all_stats=[]
    for s in range(3):
        check()
        data=dataset(dirs[s],"train")
        axis,old,target=train_priors(parent,phase,s)
        with np.load(a.fit/f"oof-{s}.npz",allow_pickle=False) as z:
            if (not all(np.array_equal(z[k],v) for k,v in target.items())
                    or not np.array_equal(np.repeat(folds,np.diff(data["offsets"]))[z["ix"]],z["fold"])):
                raise ValueError("Training fold mismatch")
            out={k:z[k] for k in ("fft","context","cross","input","raw_cross","harmonic","modulus")}
        stats=evaluate(data,axis,old,out,target,check)
        all_stats.append(stats)
        record(root/f"score-{s}.json",stats)
        print("train",s,"arms",len(stats),flush=True)
    tests=screening(all_stats)
    accepted=[k for k,v in tests.items() if all(t["passed"] for t in v.values())]
    record(root/"report.json",dict(args=vars(a),fit_digest=sha(a.fit/"completed.json"),tests=tests,
        code=sha(Path(__file__)),accepted=accepted,split="train_oof"))
    record(root/"completed.json",{v.name:sha(v) for v in root.iterdir() if v.is_file()})
    print("Eligible for validation",accepted,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,RuntimeError,KeyError,IndexError,TypeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
