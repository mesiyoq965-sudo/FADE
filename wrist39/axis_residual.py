"""Exploratory phase increments relative to the matched image regressor."""
from pathlib import Path
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_eval import axis_stats,table
from .axis_train import direction,verify
from .compare import read
from .data import ROOT
from .edge_report import checked_cache,ORDERS
from .module_report import sha,compare
from .phase_eval import verify_locked
from .phase_model import ACTIVE,refine
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import AUDIT
from .task_fit import scale
from .task_study import dataset,scores

TYPES=("joint","neutral","separate","difference")
ARMS=("single","contrast",*TYPES,"bound","signed","routed","routed_image","routed_separate","routed_neutral")


def gain(error,anchor,delta):
    """Minimize L1 on held-out train predictions, bounded by the anchor displacement RMS."""
    if (error.shape!=anchor.shape or error.shape!=delta.shape or not error.size or
            not all(np.isfinite(q).all() for q in (error,anchor,delta))):
        raise ValueError("Expected finite aligned residuals")
    mask=abs(delta)>1.e-10
    if not mask.any():
        return dict(median=0.,cap=0.,step=0.,signed=0.,vote=0.)
    v=delta[mask]
    y=(error-anchor)[mask]
    t=y/v
    w=abs(v)
    order=np.argsort(t,kind="stable")
    mid=float(t[order[np.searchsorted(w[order].cumsum(),w.sum()*.5)]])
    cap=min(1.,float(np.linalg.norm(anchor)/np.linalg.norm(delta)))
    return dict(median=mid,cap=cap,step=float(np.clip(mid,0,cap)),signed=float(np.clip(mid,-cap,cap)),
                vote=float(np.mean(np.sign(y)*v)/np.mean(w)))


def train(rows,old,out):
    ix=out["ix"]
    r=rows[ix]
    e=(out["truth"]-r[:,6:10].astype(float))/scale(r[:,6:10].astype(float))-out["single"][ix]
    c=old["contrast"][ix]*.5
    result={}
    for k in ACTIVE:
        keep=r[:,5]==k
        risk=[float(abs(e[keep,j::2]).mean()) for j in range(2)]
        stats={}
        for a in TYPES:
            d=out[a][ix]-out["image"][ix]
            stats[a]=[gain(e[keep,j::2],c[keep,j::2],d[keep,j::2]) for j in range(2)]
        result[str(k)]=dict(mae=risk,anisotropic=max(risk)>2*min(risk),stats=stats)
    return result


def apply(rows,off,out,old,arm,plan,ij):
    if arm not in ARMS:
        raise ValueError("Invalid axis residual arm")
    d=.5*old["contrast"]
    if arm=="single":
        d=np.zeros_like(d)
    elif arm!="contrast":
        key=arm if arm in TYPES else arm[7:] if arm.startswith("routed_") else "joint"
        field={"bound":"cap","signed":"signed"}.get(arm,"step")
        for k in ACTIVE:
            p=plan[str(k)]
            ix=(rows[:,5]==k)&(rows[:,10]<5)
            if arm.startswith("routed") and not p["anisotropic"]:
                d[ix]=out[key][ix]
            elif key!="image":
                for j in range(2):
                    m=p["stats"][key][j][field]
                    delta=out[key][ix,j::2]-out["image"][ix,j::2]
                    d[ix,j::2]+=m*delta
    return refine(rows,off,dict(single=out["single"],joint=d),"joint",{2:1.,7:1.},ij)


def resolve(study):
    main=read(study,"report.json")
    folder=Path(main["fit"])
    if (sha(study/"report.json")!=read(study,"completed.json")["report.json"]
            or main["fit_sha"]!=sha(folder/"completed.json")
            or main["source"]!=sha(Path(__file__).with_name("axis_eval.py"))):
        raise ValueError("Different main study")
    parent,_=verify(folder)
    dirs={int(k):Path(v) for k,v in read(Path(read(parent,"inputs.json")["rank_fit"]),"inputs.json")["features"].items()}
    phase=Path(read(Path(main["previous"]),"report.json")["study"])
    if main["previous_sha"]!=sha(Path(main["previous"])/"report.json") or sha(phase/"report.json")!=read(
            Path(main["previous"]),"report.json")["digest"]:
        raise ValueError("Stale phase study")
    return main,folder,parent,dirs,phase


def run(a,deadline):
    main,folder,parent,dirs,phase=resolve(a.study)
    root=ROOT/"outputs/wrist39"/f"axis-residual-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    result=dict(study=a.study,study_sha=sha(a.study/"report.json"),source=sha(Path(__file__)),
                scores={},diagnostics={},details={},archives={},plan={})
    def check():
        if (root/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Interrupted at arm boundary")
    for s in range(3):
        check()
        with np.load(folder/f"oof-{s}.npz",allow_pickle=False) as out,np.load(
                parent/f"oof-{s}.npz",allow_pickle=False) as old:
            plan=train(dataset(dirs[s],"train")["rows"],old,dict(out))
        result["plan"][s]=plan
        print("gains",s,[[v["step"] for v in p["stats"]["joint"]] for p in plan.values()],flush=True)
    record(root/"policy.json",result["plan"])
    fixed,_=checked_cache(AUDIT,"baseline")
    for s in range(3):
        name=f"diagnostic-{s}.npz"
        for base,h in ((a.study,main),(phase,read(phase,"report.json"))):
            if sha(base/name)!=h["archives"][name]:
                raise ValueError("Stale side offsets")
        with np.load(a.study/name,allow_pickle=False) as src,np.load(phase/name,allow_pickle=False) as raw:
            out=dict(src)
            old=dict(contrast=raw["contrast"])
        data=dataset(dirs[s],"val")
        r,o=data["rows"],data["offsets"]
        matcher=Matcher(data)
        ij=pairs(r,o)
        raw,h0=matcher.score(r[:,:6].copy())
        if raw!=fixed:
            raise ValueError("Baseline mismatch")
        for arm in ARMS:
            check()
            pred,diag=apply(r,o,out,old,arm,result["plan"][s],ij)
            raw,hits=matcher.score(pred)
            verify_locked(r,raw,fixed,hits,h0)
            values=dict(rows=pred,tp=hits,gt=matcher.gt,offsets=o)
            archive=f"{arm}-{s}.npz"
            if arm in ("single","contrast"):
                if sha(a.study/archive)!=main["archives"][archive]:
                    raise ValueError("Stale baseline")
                with np.load(a.study/archive,allow_pickle=False) as ref:
                    if any(not np.array_equal(ref[k],v) for k,v in values.items()):
                        raise ValueError("Paired control mismatch")
                if arm=="single":
                    single=pred
                else:
                    contrast=pred
            diag["sides"]=direction(r,out,single,pred)
            diag["axis"]=axis_stats(diag["sides"])
            if arm not in ("single","contrast"):
                diag["from_contrast"]={k:int(((r[:,5]==k)&(contrast[:,:4]!=pred[:,:4]).any(1)).sum())
                                        for k in ACTIVE}
            result["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            result["details"].setdefault(arm,{})[s]=raw["details"]
            result["diagnostics"].setdefault(arm,{})[s]=diag
            np.savez_compressed(root/archive,**values)
            result["archives"][archive]=sha(root/archive)
            print(s,arm,result["scores"][arm][s]["original"]["map50_95"],flush=True)
    g=result["scores"]
    tests=[(x,b) for x in ARMS for b in ("single","contrast") if x!=b and x!="single"]
    tests+=[("joint",b) for b in TYPES[1:]]+[("routed","routed_"+b) for b in ("separate","neutral","image")]
    result["comparisons"]={x+"_minus_"+y:{o:compare({s:v[o] for s,v in g[x].items()},
                   {s:v[o] for s,v in g[y].items()}) for o in ORDERS} for x,y in tests}
    record(root/"report.json",result)
    (root/"table.md").write_text(table(result).replace("# Axis study","# Exploratory residual study"),encoding="utf8")
    record(root/"completed.json",{n:sha(root/n) for n in ("policy.json","table.md","report.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use at most 60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,TypeError,OSError,IndexError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
