"""Recompute matching, AP, directional errors and protected outputs for the in-head connection."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_eval import axis_stats,table
from .axis_train import direction
from .compare import read
from .data import ROOT
from .edge_report import checked_cache,ORDERS
from .inner_live import LIVE,OFF,verify
from .inner_model import ARMS
from .module_report import compare,sha
from .phase_eval import verify_locked
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_fit import iou
from .task_features import AUDIT,TAIL
from .task_study import dataset,scores
from .transport_eval import directories
from .transport_train import verify as transport

COMBINED=("single","contrast",*LIVE)
CONTROLS=("single","contrast","weighted",*ARMS[1:])
TESTS=tuple(("joint",a) for a in COMBINED if a!="joint")+tuple(
       (a,"weighted") for a in (*ARMS[1:],"lr","tb"))+(
       ("joint_novote","prior"),("weighted","single"),("weighted","contrast"),("weighted","prior"))


def review(d):
    g=d["scores"]
    d["comparisons"]={x+"_minus_"+y:{o:compare({s:v[o] for s,v in g[x].items()},
                        {s:v[o] for s,v in g[y].items()}) for o in ORDERS} for x,y in TESTS}
    d["joint_wins"]={b:{key:all(d["comparisons"]["joint_minus_"+b][o][key]["wins"]==3 for o in ORDERS)
                     for key in ("map50_95","fracture")} for b in CONTROLS}
    d["phase_pass"]=all(all(v.values()) for v in d["joint_wins"].values())


def source(name):
    return sha(Path(__file__).with_name(name))


def locate(study,live,parent):
    by_seed={}
    for folder in live:
        done=read(folder,"completed.json")
        s=done["seed"]
        args=read(folder,"run.json")["args"]
        fit=Path(args["fit"])
        info=verify(fit)
        if (s in by_seed or s!=args["seed"] or s!=info["seed"] or done["images"]!=3986
                or done["direct_checked_batches"]!=6 or done["run"]!=sha(folder/"run.json")
                or done["source"]!=source("inner_live.py") or done["fit"]!=sha(fit/"completed.json")
                or info["fit_digest"]!=parent["fit_sha"] or Path(args["study"]).resolve()!=study.resolve()
                or done["study"]!=sha(study/"report.json")
                or set(done["archives"])!={k+ext for k in LIVE for ext in (".json",".npz")}):
            raise ValueError("Incomplete or unpaired live run")
        if any(sha(folder/k)!=v for k,v in done["archives"].items()):
            raise ValueError("Live artifact changed")
        by_seed[s]=dict(live=folder.resolve(),trained=fit.resolve(),run=sha(folder/"completed.json"),
                        training=done["fit"],images=done["images"],direct=done["direct_checked_batches"])
    if set(by_seed)!={0,1,2}:
        raise ValueError("Expected paired seeds 0,1,2")
    return by_seed


def changes(r,x,y,hits,baseline):
    rows={}
    for k in (2,7):
        m=r[:,5]==k
        move=np.abs(y[m,:4].astype(float)-x[m,:4])
        tp=hits[m].astype(int)-baseline[m].astype(int)
        rows[k]=dict(count=int(m.sum()),moved=int((move>0).any(1).sum()),
                     abs_px=move.mean(0).tolist(),p95_px=np.quantile(move,.95,axis=0).tolist(),
                     gained=(tp>0).sum(0).tolist(),lost=(tp<0).sum(0).tolist(),net=tp.sum(0).tolist())
    return rows


def isolate(r,start,joint,ij,axis):
    """Post-constraint attribution: keep the other coordinate pair exactly fixed."""
    if axis not in (0,1) or start.shape!=joint.shape or start.shape!=(len(r),6):
        raise ValueError("Invalid axis or frame")
    x=start.copy()
    x[:,axis:4:2]=joint[:,axis:4:2]
    a,b=ij
    limit=np.maximum(iou(r[a,:4],r[b,:4]),.7)+1.e-5
    if (iou(start[a,:4],start[b,:4])>limit).any():
        raise ValueError("Infeasible starting point")
    restored=0
    while True:
        bad=iou(x[a,:4],x[b,:4])>limit
        if not bad.any():
            break
        affected=np.unique(np.r_[a[bad],b[bad]])
        ids=affected[np.any(x[affected]!=start[affected],axis=1)]
        if not len(ids):
            raise ValueError("Unsatisfied axis constraint")
        x[ids]=start[ids]
        restored+=len(ids)
    if not np.array_equal(x[:,1-axis:4:2],start[:,1-axis:4:2]):
        raise ValueError("Orthogonal output moved")
    return x,restored


def run(a,root):
    deadline=time.monotonic()+60*a.minutes
    parent=read(a.study,"report.json")
    fit=Path(parent["fit"])
    if (sha(a.study/"report.json")!=read(a.study,"completed.json")["report.json"]
            or parent["fit_sha"]!=sha(fit/"completed.json") or parent["source"]!=source("transport_eval.py")):
        raise ValueError("Changed control experiment")
    dirs,_,_,roots=directories(transport(fit))
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        base=dict(z)
    by_seed=locate(a.study,a.live,parent)
    d=dict(fit=fit,fit_sha=parent["fit_sha"],study=a.study.resolve(),study_sha=sha(a.study/"report.json"),
           source=sha(Path(__file__)),runs=by_seed,scores={},diagnostics={},archives={},protected={},strict_axis={})
    for s in range(3):
        folder=by_seed[s]["live"]
        data=dataset(dirs[s],"val")
        r=data["rows"]
        diagnostic=a.study/f"diagnostic-{s}.npz"
        if (sha(diagnostic)!=parent["archives"][diagnostic.name]
                or sha(roots[s]/"val.npz")!=parent["val_sha"][str(s)]):
            raise ValueError("Different directional evaluation samples")
        with np.load(diagnostic,allow_pickle=False) as z:
            target=dict(ix=z["ix"],truth=z["truth"])
        matcher=Matcher(data)
        static=np.isin(r[:,5],(*TAIL,4))
        lock=static|(r[:,10]==5)
        d["protected"][s]=dict(six=int(static.sum()),p5=int((r[:,10]==5).sum()),
                               union=int(lock.sum()),total=len(r))
        refs={}
        for arm in COMBINED:
            if time.monotonic()>=deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped at ablation boundary")
            name=f"{arm}-{s}.npz"
            path=folder/(arm+".npz") if arm in LIVE else a.study/name
            digest=sha(path)
            if arm not in LIVE and digest!=parent["archives"][name]:
                raise ValueError("Changed single or contrast control")
            with np.load(path,allow_pickle=False) as z:
                val=dict(z)
            pred=val["rows"]
            if (not np.array_equal(pred[lock],base["rows"][lock]) or
                    not np.array_equal(pred[:,4:],base["rows"][:,4:]) or
                    any(not np.array_equal(val[k],base[k]) for k in ("gt","offsets"))):
                raise ValueError("Protection, rank or candidate order changed")
            raw,hits=matcher.score(pred)
            if not np.array_equal(hits,val["tp"]):
                raise ValueError("Stored and recomputed matches disagree")
            if arm in LIVE and read(folder,arm+".json")!=dict(**raw,cache_sha256=digest):
                raise ValueError("Independent AP check disagrees with live report")
            if arm in OFF:
                if sha(a.study/name)!=parent["archives"][name]:
                    raise ValueError("Changed zero-gate archive")
                with np.load(a.study/name,allow_pickle=False) as z:
                    if any(not np.array_equal(z[k],v) for k,v in val.items()):
                        raise ValueError("Zero-gate control changed")
            verify_locked(r,raw,fixed,hits,base["tp"])
            if arm in ("single","prior","weighted","joint","lr","tb"):
                refs[arm]=(pred,hits)
            diag=dict(sides=direction(r,target,refs["single"][0],pred))
            diag["axis"]=axis_stats(diag["sides"])
            if arm in LIVE and arm not in OFF:
                ref="prior" if arm=="joint_novote" else "weighted"
                anchor,tp=refs[ref]
                diag.update(origin=ref,increment=direction(r,target,anchor,pred),
                            changes=changes(r,anchor,pred,hits,tp))
            d["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            d["diagnostics"].setdefault(arm,{})[s]=diag
            d["archives"][name]=dict(path=path.resolve(),digest=digest)
            print(s,arm,d["scores"][arm][s]["original"]["map50_95"],flush=True)
        ij=pairs(r,data["offsets"])
        start,old_hits=refs["weighted"]
        for axis,arm in enumerate(("lr","tb")):
            x,restored=isolate(r,start,refs["joint"][0],ij,axis)
            raw,hits=matcher.score(x)
            verify_locked(r,raw,fixed,hits,base["tp"])
            other=slice(1-axis,4,2)
            indirect=np.any(start[:,other]!=refs[arm][0][:,other],1)
            d["strict_axis"].setdefault(arm,{})[s]=dict(restored=restored,
                indirect_in_live=int(indirect.sum()),scores=scores(x,hits,raw,fixed),
                changes=changes(r,start,x,hits,old_hits),increment=direction(r,target,start,x))
    review(d)
    doc=table(d).replace("# Axis study","# In-head connection")
    if a.audit:
        if (json.loads(json.dumps(d,default=str,allow_nan=False))!=read(root,"report.json")
                or (root/"table.md").read_text(encoding="utf8")!=doc
                or read(root,"completed.json")!={f:sha(root/f) for f in ("report.json","table.md")}):
            raise ValueError("Study does not match replay")
        print("verified",len(d["archives"]),"outputs, locks",d["protected"],flush=True)
    else:
        record(root/"report.json",d)
        (root/"table.md").write_text(doc,encoding="utf8")
        record(root/"completed.json",{f:sha(root/f) for f in ("report.json","table.md")})
    print("phase_pass",d["phase_pass"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--live",type=Path,nargs=3,required=True)
    p.add_argument("--audit",type=Path)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if len({x.resolve() for x in a.live})!=3 or a.minutes>60:
        p.error("Use three distinct validation runs and <=60 minutes")
    try:
        root=a.audit or ROOT/"outputs/wrist39"/f"inner-study-{time.time_ns()}"
        if not a.audit:
            root.mkdir()
        print("Output",root,flush=True)
        with threadpool_limits(limits=2):
            torch.set_num_threads(2)
            run(a,root)
    except (ValueError,KeyError,RuntimeError,OSError,IndexError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
