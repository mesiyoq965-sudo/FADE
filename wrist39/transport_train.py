"""Fit spatial displacement models using training patients only, evaluate four held-out folds."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import verify as axis_verify,data_sources,direction
from .transport_model import ACTIVE,ARMS,crossfit,replay,known_shift
from .transport_features import D,K,SUPPORT
from .carrier_train import train_priors
from .compare import read
from .data import NAMES,ROOT
from .module_report import sha
from .phase_train import load_profiles
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import pack,unpack

CODE=("transport_model.py","transport_train.py","transport_features.py","carrier_features.py","carrier_model.py","carrier_train.py","axis_train.py",
      "axis_model.py","task_study.py","task_eval.py","task_features.py","phase_features.py","blocks.py","tail_audit.py")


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
                       ("transport_features.py","carrier_features.py","blocks.py","phase_features.py","localize.py","data.py"))):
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
        raise ValueError("Corrupt spatial archive or source")
    data,u,profiles=load_profiles(dfl,directory,phase_root,split)
    rows=data["rows"]
    with np.load(p,allow_pickle=False) as z:
        vectors=z["vectors"]
        if (not np.array_equal(z["offsets"],data["offsets"]) or not np.array_equal(z["identity"],rows[:,:12])
                or meta["images"]!=len(data["offsets"])-1 or vectors.dtype!=np.float16
                or vectors.shape!=(len(rows),4,SUPPORT,D)):
            raise ValueError("Misaligned probes")
    for start in range(0,len(rows),4096):
        v=vectors[start:start+4096]
        r=rows[start:start+4096]
        active=np.isin(r[:,5],ACTIVE)&(r[:,10]<5)
        if (not np.isfinite(v).all() or np.any(v[~active]) or np.any(v[:,:,K:,:7])
                or np.any(v[:,:,:K][v[:,:,:K,3]==0]) or (v[:,:,:K,3:5]>1).any()
                or (v[:,:,:K,2:5]<0).any() or (abs(v[...,7:])>1.001).any()):
            raise ValueError("Invalid votes, phases, probe or protected class data")
    return data,u,profiles,vectors


def assess(data,axis,old,out,target,check):
    r,o=data["rows"],data["offsets"]
    ij=pairs(r,o)
    matcher=Matcher(data)
    trials={}
    for arm in ARMS:
        check()
        pred,diag=replay(r,o,axis,old,out,arm,ij)
        if arm=="prior":
            prior=pred
        if arm=="single":
            single=pred
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        trials[arm]=dict(ap={k:ap[NAMES[k]] for k in ACTIVE},diag=diag,
                         sides=direction(r,target,single,pred),
                         increment=direction(r,target,prior,pred) if arm not in ("single","contrast") else None)
    return trials


def verify(folder):
    checks=read(folder,"completed.json")
    for name in ["inputs.json",*(f"{k}-{s}.{ext}" for s in range(3)
                  for k,ext in (("trials","json"),("model","json"),("oof","npz")))]:
        if checks[name]!=sha(folder/name):
            raise ValueError("Partial or stale transport fit")
    meta=read(folder,"inputs.json")
    if (meta["code"]!={f:sha(Path(__file__).with_name(f)) for f in CODE}
            or meta["parent_digest"]!=sha(Path(meta["parent"])/"completed.json")):
        raise ValueError("Changed model source")
    return meta


def weights(folder,s):
    v=read(folder,f"model-{s}.json")
    if v["format"]!="transport-v1" or v["seed"]!=s:
        raise ValueError("Different training weights")
    return unpack(v["model"])


def run(a,deadline):
    phase,dirs,dfl,folds,profiles,roots=sources(a.parent,a.features)
    folder=ROOT/"outputs/wrist39"/f"transport-fit-{time.time_ns()}"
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
        probe=known_shift(z,r,target)
        del prof,z
        if any(not np.array_equal(v,prior_target[k]) for k,v in target.items()):
            raise ValueError("Prior patient folds differ")
        record(folder/f"model-{s}.json",dict(format="transport-v1",seed=s,model=pack(state),probe=probe))
        np.savez(folder/f"oof-{s}.npz",**target,**out)
        print("shift",s,{k:[round(v["fixed_accuracy"],4) for v in t["results"].values()]
                         for k,t in probe.items()},flush=True)
        stats=assess(data,axis,old,out,target,check)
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
