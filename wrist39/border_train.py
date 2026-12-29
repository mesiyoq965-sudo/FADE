"""Fit boundary-location scores using training patients only, evaluate four held-out folds."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import verify as axis_verify,data_sources,direction
from .border_rank import ACTIVE,ARMS,crossfit,replay
from .carrier_train import train_priors
from .compare import read
from .data import NAMES,ROOT
from .module_report import sha
from .phase_train import load_profiles
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import pack,unpack

CODE=("border_rank.py","border_train.py","carrier_model.py","carrier_train.py","axis_train.py",
      "axis_model.py","task_study.py","task_eval.py","task_features.py","phase_features.py","blocks.py","tail_audit.py")


def assess(data,axis,old,out,target,check):
    r,o=data["rows"],data["offsets"]
    ij=pairs(r,o)
    matcher=Matcher(data)
    trials={}
    for arm in ARMS:
        check()
        pred,diag=replay(r,o,axis,old,out,arm,ij)
        if arm=="single":
            single=pred
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        trials[arm]=dict(ap={k:ap[NAMES[k]] for k in ACTIVE},diag=diag,
                         sides=direction(r,target,single,pred))
    return trials


def verify(folder):
    checks=read(folder,"completed.json")
    for name in ["inputs.json",*(f"{k}-{s}.{ext}" for s in range(3)
                  for k,ext in (("trials","json"),("model","json"),("oof","npz")))]:
        if checks[name]!=sha(folder/name):
            raise ValueError("Partial or stale border fit")
    meta=read(folder,"inputs.json")
    if (meta["code"]!={f:sha(Path(__file__).with_name(f)) for f in CODE}
            or meta["parent_digest"]!=sha(Path(meta["parent"])/"completed.json")):
        raise ValueError("Changed model source")
    return meta


def weights(folder,s):
    v=read(folder,f"model-{s}.json")
    if v["format"]!="border-v1" or v["seed"]!=s:
        raise ValueError("Different training weights")
    return unpack(v["model"])


def run(a,deadline):
    phase,_=axis_verify(a.parent)
    dirs,dfl,folds,profiles=data_sources(phase)
    folder=ROOT/"outputs/wrist39"/f"border-fit-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at seed, fold or assessment boundary")
    meta=dict(parent=a.parent,parent_digest=sha(a.parent/"completed.json"),
              train={s:sha(profiles[s]/'train.npz') for s in range(3)},
              code={f:sha(Path(__file__).with_name(f)) for f in CODE})
    record(folder/"inputs.json",meta)
    for s in range(3):
        check()
        data,_,prof=load_profiles(dfl,dirs[s],profiles[s],"train")
        r,o=data["rows"],data["offsets"]
        axis,old,prior_target=train_priors(a.parent,phase,s)
        print("loaded",s,len(r),flush=True)
        state,out,target=crossfit(data,prof,axis,old,folds,check)
        del prof
        if any(not np.array_equal(v,prior_target[k]) for k,v in target.items()):
            raise ValueError("Prior patient folds differ")
        record(folder/f"model-{s}.json",dict(format="border-v1",seed=s,model=pack(state)))
        np.savez(folder/f"oof-{s}.npz",**target,**out)
        stats=assess(data,axis,old,out,target,check)
        record(folder/f"trials-{s}.json",stats)
        print("scored",s,len(stats),flush=True)
    record(folder/"completed.json",{f.name:sha(f) for f in folder.iterdir() if f.is_file()})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=20)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            torch.set_num_threads(2)
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,OSError,IndexError,KeyError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
