"""Fit rank and uncertainty policies strictly on patient-disjoint training folds."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .module_report import sha
from .rank_model import ARMS,EXTRA,HEAD,GRID,compose,crossfit,spread
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs,enforce
from .task_fit import scale
from .task_features import OLD
from .task_study import pack,dataset,check_inputs


def load_signals(root,folder,phase):
    state=read(root,"completed.json")
    meta=read(root,"run.json")
    ref=read(folder,"run.json")
    path=root/(phase+".npz")
    if (state!=read(root,"progress.json") or state["source"]!=read(OLD,"report.json")["training"]["weights_sha256"]
            or state["calibration"]!=read(folder,"input.json")["train"]
            or meta["val_keys_sha256"]!=ref["val_keys_sha256"]
            or meta["code"]["rank_dfl.py"]!=sha(Path(__file__).with_name("rank_dfl.py"))
            or state[phase]["digest"]!=sha(path)):
        raise ValueError("Different DFL source, split or archive")
    data=dataset(folder,phase)
    r=data["rows"]
    with np.load(path,allow_pickle=False) as z:
        if (not np.array_equal(z["identity"],r[:,[0,1,2,3,4,5,10,11]])
                or not np.array_equal(z["offsets"],data["offsets"])):
            raise ValueError("DFL anchor alignment mismatch")
        return data,spread(r,z["logits"])


def assess(data,outputs,targets,check):
    rows,off=data["rows"],data["offsets"]
    matcher=Matcher(data)
    ij=pairs(rows,off)
    ix=targets["ix"]
    target=targets["target"]
    w=targets["weight"]
    origin=rows[ix,6:10].astype(float)
    mask=rows[ix,5]==4
    origin[mask]=rows[ix[mask],:4]
    sizes=scale(origin)
    results={}
    for key,gain in [("anchor",0.),("single",0.),*((z,a) for z in EXTRA for a in GRID)]:
        check()
        pos=rows[:,:4] if key=="anchor" else compose(rows,outputs,key,gain)
        pred,diagnostic=enforce(rows,pos,ij)
        hits=matcher.match(pred)
        ap=ordered_ap(pred,hits,matcher.gt,True)
        squared=np.square((pred[ix,:4]-origin)/sizes-target).sum(1)
        results[f"{key}:{gain}"]=dict(key=key,gain=gain,ap={k:ap[NAMES[k]] for k in HEAD},
              loss={k:float(np.average(squared[rows[ix,5]==k],weights=w[rows[ix,5]==k])) for k in HEAD},
              restored=diagnostic["restored"])
    return results


def policy(trials):
    if set(trials)!={0,1,2} or any(set(t)!=set(trials[0]) for t in trials.values()):
        raise ValueError("Need three complete paired training score tables")
    plan={a:{} for a in ARMS}
    def choose(k,methods,metric,ref):
        candidates=[]
        for ident,v in trials[0].items():
            if v["key"] not in methods:
                continue
            diff=np.array([trials[s][ident][metric][k]-trials[s][ref][metric][k] for s in range(3)])
            if metric=="loss":
                diff=-diff
            candidates.append(dict(key=v["key"],gain=v["gain"],delta=diff.tolist(),
                    score=float(diff.mean()-.5*diff.std(ddof=1)),criterion=metric))
        # Resolve exact ties independently of JSON key order. Preserve original
        # boxes when even the base refinement has no measured advantage.
        return max(candidates,key=lambda v:(v["score"],-v["gain"],v["key"]=="anchor",v["key"]))
    for k in HEAD:
        lock=dict(key="anchor",gain=0.)
        base=dict(key="single",gain=0.)
        for arm in ARMS:
            if k==4:
                if arm=="peri_single":
                    pick=choose(4,("anchor","single"),"ap","anchor:0.0")
                elif arm in ("peri_joint","peri_force"):
                    allowed=("u_none","u_half","u_all")
                    if arm=="peri_joint":
                        allowed+=("anchor","single")
                    pick=choose(4,allowed,"ap","anchor:0.0")
                else:
                    pick=lock
            elif arm in ("single","peri_single"):
                pick=base
            else:
                prefix="n_" if arm in ("rank","plain") else "u_"
                names=("neutral",) if arm=="neutral" else ("half",) if arm=="half" else ("none","half","all")
                metric="loss" if arm in ("plain","uncertainty") else "ap"
                pick=choose(k,("single",*(prefix+v for v in names)),metric,"single:0.0")
            plan[arm][k]=pick
    return plan


def fit_all(a,deadline):
    dirs,folds=check_inputs(a.features)
    folder=ROOT/"outputs/wrist39"/f"rank-fit-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped at candidate boundary")
    inputs=dict(features=dirs,dfl=a.dfl,digest=sha(a.dfl/"completed.json"),
                code={n:sha(Path(__file__).with_name(n)) for n in
                      ("rank_model.py","rank_train.py","rank_dfl.py","task_fit.py","task_eval.py",
                       "task_study.py","task_features.py","tail_audit.py")})
    record(folder/"inputs.json",inputs)
    trials={}
    for seed,directory in sorted(dirs.items()):
        check()
        data,u=load_signals(a.dfl,directory,"train")
        model,out,targets,stats=crossfit(data,u,folds,check)
        record(folder/f"model-{seed}.json",dict(format="wrist39-rank-v1",seed=seed,
               detector=read(directory,"input.json")["sha256"],model=pack(model),scale_check=pack(stats)))
        np.savez_compressed(folder/f"oof-{seed}.npz",**targets,**out)
        print("folds",seed,flush=True)
        trials[seed]=assess(data,out,targets,check)
        record(folder/f"trials-{seed}.json",trials[seed])
        print("scored",seed,len(trials[seed]),flush=True)
    plan=policy(trials)
    record(folder/"policy.json",plan)
    record(folder/"completed.json",{f.name:sha(f) for f in sorted(folder.iterdir())})
    print("joint",plan["joint"],"peri",plan["peri_joint"][4],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--features",type=Path,nargs=3,required=True)
    p.add_argument("--dfl",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60 or len(set(a.features))!=3:
        p.error("Three distinct feature directories and <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            fit_all(a,time.monotonic()+a.minutes*60)
    except (ValueError,IndexError,OSError,KeyError,TypeError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
