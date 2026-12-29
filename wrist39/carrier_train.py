"""Fit per-channel projection heads and their nonnegative stack using only training patients."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import verify as axis_verify,data_sources,direction
from .carrier_features import D,WIDTH
from .carrier_model import BASE,PROBES,ACTIVE,FULL,crossfit,replay,stack
from .compare import read
from .data import NAMES,ROOT
from .module_report import sha
from .phase_train import load_profiles
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import pack,unpack

CODE=("carrier_features.py","carrier_model.py","carrier_train.py","axis_train.py","axis_model.py",
      "task_study.py","task_eval.py","task_features.py","phase_features.py","blocks.py","tail_audit.py")
TRIALS=(*BASE,*PROBES,"stack")


def sources(parent,paths):
    phase,_=axis_verify(parent)
    dirs,dfl,folds,profile_roots=data_sources(phase)
    roots={}
    for path in paths:
        m=read(path,"run.json")
        s=m["args"]["seed"]
        orig=read(dirs[s],"run.json")
        if (s in roots or any(m[k]!=orig[k] for k in ("manifest_sha256","val_keys_sha256","image_count","metrics"))
                or Path(m["args"]["features"]).resolve()!=dirs[s].resolve()
                or any(m["code"][f]!=sha(Path(__file__).with_name(f)) for f in
                       ("carrier_features.py","blocks.py","phase_features.py","localize.py","data.py"))):
            raise ValueError("Mismatched seed, code or feature source")
        roots[s]=path
    if set(roots)!={0,1,2}:
        raise ValueError("Expect all three seeds")
    return phase,dirs,dfl,folds,profile_roots,roots


def load_data(dfl,directory,phase_root,root,split):
    status=read(root,"progress.json")
    if split=="val" and status!=read(root,"completed.json"):
        raise ValueError("Unfinished feature extraction")
    meta=status[split]
    p=root/(split+".npz")
    if meta["source"]!=sha(directory/p.name) or meta["digest"]!=sha(p):
        raise ValueError("Corrupt carrier archive or source")
    data,u,profiles=load_profiles(dfl,directory,phase_root,split)
    rows=data["rows"]
    with np.load(p,allow_pickle=False) as z:
        carriers=z["carriers"]
        if (not np.array_equal(z["offsets"],data["offsets"]) or not np.array_equal(z["identity"],rows[:,:12])
                or meta["images"]!=len(data["offsets"])-1 or carriers.dtype!=np.float16
                or carriers.shape!=(len(rows),4,D,WIDTH,2)):
            raise ValueError("Misaligned probes")
    for start in range(0,len(rows),4096):
        v=carriers[start:start+4096]
        r=rows[start:start+4096]
        active=np.isin(r[:,5],ACTIVE)&(r[:,10]<5)
        if (not np.isfinite(v).all() or np.any(v[~active]) or np.any(v[r[:,10]==3,:,:,16:])):
            raise ValueError("Bad channel, inactive or padding data")
    return data,u,profiles,carriers


def train_priors(folder,phase,s):
    with np.load(folder/f"oof-{s}.npz",allow_pickle=False) as a,np.load(phase/f"oof-{s}.npz",allow_pickle=False) as b:
        return ({k:a[k] for k in ("single","image")},dict(contrast=b["contrast"]),
                {k:a[k] for k in ("ix","truth","fold")})


def assess(data,axis,old,out,model,target,check):
    r,o=data["rows"],data["offsets"]
    ij=pairs(r,o)
    matcher=Matcher(data)
    trials={}
    for arm in TRIALS:
        check()
        pred,diag=replay(r,o,axis,old,out,model,arm,ij)
        if arm=="single":
            single=pred
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        trials[arm]=dict(ap={k:ap[NAMES[k]] for k in ACTIVE},diag=diag,
                         sides=direction(r,target,single,pred),meta_fit=arm=="stack")
    return trials


def verify(folder):
    checks=read(folder,"completed.json")
    for name in ["inputs.json",*(f"{k}-{s}.{ext}" for s in range(3)
                  for k,ext in (("trials","json"),("model","json"),("oof","npz")))]:
        if checks[name]!=sha(folder/name):
            raise ValueError("Partial or stale signed-carrier fit")
    meta=read(folder,"inputs.json")
    if (meta["code"]!={f:sha(Path(__file__).with_name(f)) for f in CODE}
            or meta["parent_digest"]!=sha(Path(meta["parent"])/"completed.json")):
        raise ValueError("Changed model source")
    return meta


def weights(folder,s):
    v=read(folder,f"model-{s}.json")
    if v["format"]!="carrier-v1" or v["seed"]!=s or v["order"]!=list(FULL):
        raise ValueError("Changed stacking order or weights")
    return unpack(v["model"]),unpack(v["stack"])


def run(a,deadline):
    phase,dirs,dfl,folds,profiles,roots=sources(a.parent,a.features)
    folder=ROOT/"outputs/wrist39"/f"carrier-fit-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at seed, fold or assessment boundary")
    meta=dict(parent=a.parent,parent_digest=sha(a.parent/"completed.json"),roots=roots,
              train={s:read(f,"progress.json")["train"]["digest"] for s,f in roots.items()},
              code={f:sha(Path(__file__).with_name(f)) for f in CODE})
    record(folder/"inputs.json",meta)
    for s in range(3):
        check()
        data,u,prof,z=load_data(dfl,dirs[s],profiles[s],roots[s],"train")
        r,o=data["rows"],data["offsets"]
        axis,old,prior_target=train_priors(a.parent,phase,s)
        print("loaded",s,len(r),flush=True)
        state,out,target=crossfit(data,prof,u,z,folds,check)
        del prof,z
        if any(not np.array_equal(v,prior_target[k]) for k,v in target.items()):
            raise ValueError("Prior patient folds differ")
        prior,_=replay(r,o,axis,old,out,None,"prior")
        coef=stack(r,prior,out,target)
        record(folder/f"model-{s}.json",dict(format="carrier-v1",seed=s,model=pack(state),
               stack=pack(coef),order=FULL))
        np.savez(folder/f"oof-{s}.npz",**target,**out)
        print("fit",s,{k:np.round(v["weights"],3).tolist() for k,v in coef.items()},flush=True)
        stats=assess(data,axis,old,out,coef,target,check)
        record(folder/f"trials-{s}.json",stats)
        print("scored",s,len(stats),flush=True)
    record(folder/"completed.json",{f.name:sha(f) for f in folder.iterdir() if f.is_file()})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--features",type=Path,nargs=3,required=True)
    p.add_argument("--minutes",type=positive,default=20)
    a=p.parse_args()
    if a.minutes>60 or len(set(a.features))!=3:
        p.error("Use three distinct captures and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            torch.set_num_threads(2)
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,OSError,IndexError,KeyError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
