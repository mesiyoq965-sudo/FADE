"""Exact three-factor ablation for weighted local votes, with matched total neighbor weight."""
import argparse
from itertools import permutations
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .carrier_eval import check_prior,old_predictions
from .carrier_model import prior_shift
from .compare import read
from .data import ROOT
from .edge_report import checked_cache,ORDERS
from .module_report import sha,compare
from .phase_eval import verify_locked
from .phase_model import refine,SIGN
from .run import positive,record
from .task_eval import pairs,Matcher
from .task_features import AUDIT
from .task_study import scores,dataset
from .transport_eval import directories
from .transport_features import K
from .transport_train import verify

BITS={1:"score",2:"iou",4:"spread"}


def name(mask):
    if mask not in range(8):
        raise ValueError("Invalid factor set")
    return "uniform" if not mask else "weighted" if mask==7 else "_".join(k for b,k in BITS.items() if mask&b)


def votes(r,fields):
    if (fields.shape!=(len(r),4,K,5) or not np.isfinite(fields).all() or
            (fields[...,2:]<0).any() or (fields[...,3:]>1).any() or
            not np.isfinite(r[:,4]).all() or (r[:,4]<=0).any()):
        raise ValueError("Malformed proposal evidence")
    d,_,s,p,iou=fields.astype(float).transpose(3,0,1,2)
    d=d.clip(-.2,.2)
    valid=p>0.
    def aggregate(mask):
        w=p.copy() if mask&1 else valid.astype(float)
        center=r[:,None,4:5].astype(float) if mask&1 else 1.
        if mask&2:
            w*=np.exp(-((1.-iou)/.25)**2)
        if mask&4:
            w/=np.sqrt(.25+s*s)
        total=w.sum(2,keepdims=True)
        return (w/(center+total)*d).sum(2), (total/(center+total))[...,0]
    values={}
    mass={}
    for mask in range(8):
        values[mask],mass[mask]=aggregate(mask)
    result={name(m):v.clip(-.04,.04)*SIGN for m,v in values.items()}
    for bit,k in BITS.items():
        m=7-bit
        multiplier=np.divide(mass[7],mass[m],out=np.zeros_like(mass[7]),where=mass[m]>0)
        result["match_no_"+k]=(values[m]*multiplier).clip(-.04,.04)*SIGN
    return result


def shapley(t):
    if set(t)!=set(range(8)):
        raise ValueError("Incomplete factor table")
    result={k:0. for k in BITS.values()}
    for order in permutations(BITS):
        v=0
        for b in order:
            result[BITS[b]]+=(t[v+b]-t[v])/6.
            v+=b
    if not np.allclose(sum(result.values()),t[7]-t[0],rtol=0.,atol=1.e-10):
        raise ValueError("Additive allocation failed")
    return result


def summary(values):
    out={}
    for order in ORDERS:
        table={k:{s:t[order] for s,t in v.items()} for k,v in values.items()}
        comparisons={k:compare(table["weighted"],v) for k,v in table.items() if k!="weighted"}
        attribution={}
        for key in ("map50_95","fracture","text"):
            raw=shapley({m:100*np.array([table[name(m)][s][key] for s in range(3)]) for m in range(8)})
            attribution[key]={k:dict(pp=v.tolist(),mean_pp=float(v.mean()),sd_pp=float(v.std(ddof=1)),
                                    wins=int((v>0).sum())) for k,v in raw.items()}
        out[order]=dict(comparisons=comparisons,attribution=attribution)
    return out


def run(a):
    deadline=time.monotonic()+a.minutes*60
    study=read(a.study,"report.json")
    fit=Path(study["fit"])
    if (sha(a.study/"report.json")!=read(a.study,"completed.json")["report.json"] or
        sha(fit/"completed.json")!=study["fit_sha"] or
        sha(Path(__file__).with_name("transport_eval.py"))!=study["source"]):
        raise ValueError("Changed transport study")
    meta=verify(fit)
    dirs,_,_,roots=directories(meta)
    _,folder,ref,phase,pref=check_prior(Path(study["previous"]),meta)
    fixed,_=checked_cache(AUDIT,"baseline")
    root=ROOT/"outputs/wrist39"/f"neighbor-factors-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    report=dict(args=vars(a),study=sha(a.study/"report.json"),code=sha(Path(__file__)),scores={},archives={})
    for s in range(3):
        key=f"val.npz"
        if sha(roots[s]/key)!=study["val_sha"][str(s)]:
            raise ValueError("Probe hash mismatch")
        data=dataset(dirs[s],"val")
        r,o=data["rows"],data["offsets"]
        with np.load(roots[s]/key,allow_pickle=False) as v:
            if not np.array_equal(v["identity"],r[:,:12]) or not np.array_equal(v["offsets"],o):
                raise ValueError("Unpaired geometry")
            delta=votes(r,v["vectors"][:,:,:K,:5])
        axis,old,_=old_predictions(folder,ref,phase,pref,s)
        prior=prior_shift(r,old,axis)
        ij=pairs(r,o)
        matcher=Matcher(data)
        _,original=matcher.score(r[:,:6].copy())
        for arm,step in delta.items():
            if time.monotonic()>deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped at factor boundary")
            pred,_=refine(r,o,dict(single=prior+.5*step),"single",{2:0.,7:0.},ij)
            raw,hits=matcher.score(pred)
            verify_locked(r,raw,fixed,hits,original)
            vals=dict(rows=pred,tp=hits,gt=matcher.gt,offsets=o)
            fname=f"{arm}-{s}.npz"
            if arm in ("weighted","uniform"):
                if study["archives"][fname]!=sha(a.study/fname):
                    raise ValueError("Changed reference")
                with np.load(a.study/fname,allow_pickle=False) as z:
                    if not all(np.array_equal(v,z[k]) for k,v in vals.items()):
                        raise ValueError("Endpoint mismatch: "+arm)
            report["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            np.savez_compressed(root/fname,**vals)
            report["archives"][fname]=sha(root/fname)
        print("seed",s,"arms",len(delta),flush=True)
    report["summary"]=summary(report["scores"])
    record(root/"report.json",report)
    record(root/"completed.json",{"report.json":sha(root/"report.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,KeyError,IndexError,TypeError,OSError,RuntimeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
