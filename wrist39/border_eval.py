"""Fixed location-ranking ablations with unchanged class, confidence and NMS."""
from pathlib import Path
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_eval import axis_stats,table
from .axis_train import direction,verify as axis_verify,data_sources
from .border_rank import ACTIVE,ARMS,BASE,predict,replay
from .border_train import verify,weights
from .carrier_eval import check_prior,old_predictions
from .carrier_model import prior_shift
from .compare import read
from .data import ROOT
from .edge_report import checked_cache,ORDERS
from .module_report import compare,sha
from .phase_train import load_profiles
from .phase_eval import verify_locked
from .run import positive,record
from .task_features import AUDIT
from .task_eval import Matcher,pairs
from .task_study import scores

CONTROLS=(*BASE,"image","additive","separate","neutral","amplitude","shared")
TESTS=[(x,"prior") for x in ARMS if x!="prior"]
TESTS.extend(("joint",y) for y in ARMS if y not in ("prior","joint"))


def review(d):
    g=d["scores"]
    d["comparisons"]={x+"_minus_"+y:{o:compare({s:v[o] for s,v in g[x].items()},
                        {s:v[o] for s,v in g[y].items()}) for o in ORDERS} for x,y in TESTS}
    def ahead(x,y,key):
        return all(d["comparisons"][x+"_minus_"+y][o][key]["wins"]==3 for o in ORDERS)
    d["joint_wins"]={b:{key:ahead("joint",b,key) for key in ("map50_95","fracture")}
                     for b in CONTROLS}
    d["phase_pass"]=all(all(v.values()) for v in d["joint_wins"].values())


def directories(meta):
    phase,_=axis_verify(Path(meta["parent"]))
    dirs,dfl,_,profiles=data_sources(phase)
    if meta["train"]!={str(s):sha(profiles[s]/"train.npz") for s in range(3)}:
        raise ValueError("Different training profiles")
    return dirs,dfl,profiles


def run(a,deadline):
    meta=verify(a.fit)
    dirs,dfl,profiles=directories(meta)
    saved,study,reference,phase,phase_report=check_prior(a.previous,meta)
    fixed,_=checked_cache(AUDIT,"baseline")
    root=ROOT/"outputs/wrist39"/f"border-study-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    d=dict(fit=a.fit,fit_sha=sha(a.fit/"completed.json"),previous=a.previous,
           previous_sha=sha(a.previous/"report.json"),source=sha(Path(__file__)),
           scores={},diagnostics={},details={},archives={},val_sha={})
    for s in range(3):
        data,_,prof=load_profiles(dfl,dirs[s],profiles[s],"val")
        d["val_sha"][s]=sha(profiles[s]/"val.npz")
        r,o=data["rows"],data["offsets"]
        axis,old,target=old_predictions(study,reference,phase,phase_report,s)
        model=weights(a.fit,s)
        out=predict(r,prof,prior_shift(r,old,axis),model)
        del prof
        name=f"diagnostic-{s}.npz"
        np.savez(root/name,**out,**target)
        d["archives"][name]=sha(root/name)
        matcher=Matcher(data)
        ij=pairs(r,o)
        raw,h0=matcher.score(r[:,:6].copy())
        if raw!=fixed:
            raise ValueError("Baseline mismatch")
        for arm in ARMS:
            if time.monotonic()>=deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped at ablation boundary")
            pred,diag=replay(r,o,axis,old,out,arm,ij)
            raw,hits=matcher.score(pred)
            verify_locked(r,raw,fixed,hits,h0)
            values=dict(rows=pred,tp=hits,gt=matcher.gt,offsets=o)
            if arm in BASE:
                name=("routed_image" if arm=="prior" else arm)+f"-{s}.npz"
                if sha(a.previous/name)!=saved["archives"][name]:
                    raise ValueError("Stale prior boxes")
                with np.load(a.previous/name,allow_pickle=False) as ref:
                    if any(not np.array_equal(v,ref[k]) for k,v in values.items()):
                        raise ValueError("Paired reference changed "+arm)
                if arm=="single":
                    single=pred
                if arm=="prior":
                    prior=pred
                    prior_hits=hits
            diag["sides"]=direction(r,target,single,pred)
            diag["axis"]=axis_stats(diag["sides"])
            if arm not in BASE:
                diag["increment"]=direction(r,target,prior,pred)
                diag["changes"]={k:dict(moved=int(((pred[:,:4]!=prior[:,:4]).any(1)&(r[:,5]==k)).sum()),
                    net_tp=(hits[r[:,5]==k].astype(int)-prior_hits[r[:,5]==k].astype(int)).sum(0).tolist())
                    for k in ACTIVE}
            d["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            d["diagnostics"].setdefault(arm,{})[s]=diag
            d["details"].setdefault(arm,{})[s]=raw["details"]
            name=f"{arm}-{s}.npz"
            np.savez_compressed(root/name,**values)
            d["archives"][name]=sha(root/name)
            print(s,arm,d["scores"][arm][s]["original"]["map50_95"],flush=True)
    review(d)
    record(root/"report.json",d)
    (root/"table.md").write_text(table(d).replace("# Axis study","# Location ranking"),encoding="utf8")
    record(root/"completed.json",{f:sha(root/f) for f in ("report.json","table.md")})
    print("phase_pass",d["phase_pass"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--previous",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            torch.set_num_threads(2)
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,KeyError,RuntimeError,OSError,IndexError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
