"""Learn and choose outward displacement policies on training patients only."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .module_report import sha
from .phase_features import BINS,D
from .phase_model import ACTIVE,CHANNELS,PRIMARY,STEPS,FIXED,crossfit,refine,diagnostic
from .rank_eval import verify_fit,weights
from .rank_train import load_signals
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import pack,check_inputs

CODE=("phase_features.py","phase_model.py","phase_train.py","rank_model.py","rank_eval.py",
      "rank_train.py","task_features.py","task_fit.py","task_eval.py","task_study.py","tail_audit.py")
TRIALS=[("single",0.)]+[(k,a) for k in CHANNELS for a in (STEPS if k in PRIMARY else (FIXED,))]


def sources(folder,profiles):
    inputs,_=verify_fit(folder)
    dirs,folds=check_inputs([Path(x) for x in inputs["features"].values()])
    dfl=Path(inputs["dfl"])
    if sha(dfl/"completed.json")!=inputs["digest"]:
        raise ValueError("Changed DFL source")
    roots={}
    for path in profiles:
        meta=read(path,"run.json")
        s=meta["args"]["seed"]
        old=read(dirs[s],"run.json")
        if (s in roots or meta["code"]["phase_features.py"]!=sha(Path(__file__).with_name("phase_features.py"))
                or any(meta[k]!=old[k] for k in ("manifest_sha256","val_keys_sha256","image_count","metrics"))
                or Path(meta["args"]["features"]).resolve()!=dirs[s].resolve()):
            raise ValueError("Different seed, features, code or manifest")
        roots[s]=path
    if set(roots)!={0,1,2}:
        raise ValueError("Expected three independent profile archives")
    return dirs,dfl,folds,roots


def load_profiles(dfl,directory,folder,split):
    data,u=load_signals(dfl,directory,split)
    path=folder/(split+".npz")
    state=read(folder,"progress.json")
    if split=="val" and state!=read(folder,"completed.json"):
        raise ValueError("Incomplete feature capture")
    meta=state[split]
    if (meta["source"]!=sha(directory/(split+".npz")) or meta["digest"]!=sha(path)
            or meta["images"]!=len(data["offsets"])-1):
        raise ValueError("Changed profile archive")
    with np.load(path,allow_pickle=False) as pack:
        profiles=pack["profiles"]
        if (not np.array_equal(pack["identity"],data["rows"][:,:12])
                or not np.array_equal(pack["offsets"],data["offsets"])
                or profiles.shape!=(len(data["rows"]),4,BINS,D) or not np.isfinite(profiles).all()):
            raise ValueError("Mismatched boundary profiles")
    return data,u,profiles


def assess(data,out,target,check):
    rows,off=data["rows"],data["offsets"]
    ij=pairs(rows,off)
    matcher=Matcher(data)
    trials={}
    for key,gain in TRIALS:
        check()
        pred,diag=refine(rows,off,out,key,{k:gain for k in ACTIVE},ij)
        if key=="single":
            single=pred
        tp=matcher.match(pred)
        ap=ordered_ap(pred,tp,matcher.gt,True)
        trials[f"{key}:{gain}"]=dict(key=key,gain=gain,ap={str(k):ap[NAMES[k]] for k in ACTIVE},
                diag=diag,sides=diagnostic(rows,target,single,pred))
    return trials


def select(trials):
    if set(trials)!={0,1,2} or any(set(v)!={f"{k}:{g}" for k,g in TRIALS} for v in trials.values()):
        raise ValueError("Expected all paired patient-fold results")
    policy={}
    for name in ("single",*PRIMARY):
        options={}
        for k in ACTIVE:
            candidates=[]
            for key,g in TRIALS:
                if key not in ("single",name):
                    continue
                diffs=np.array([run[f"{key}:{g}"]["ap"][str(k)]-run["single:0.0"]["ap"][str(k)]
                                for run in trials.values()])
                if not np.isfinite(diffs).all():
                    raise ValueError("Non-finite held-out AP")
                candidates.append(dict(gain=g,score=float(diffs.mean()-.5*diffs.std(ddof=1)),
                                       delta_pp=(100*diffs).tolist()))
            options[str(k)]=max(candidates,key=lambda v:(v["score"],-v["gain"]))
        policy[name]=options
    return policy


def run(a,deadline):
    dirs,dfl,folds,roots=sources(a.rank_fit,a.profiles)
    folder=ROOT/"outputs/wrist39"/f"phase-fit-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped at fit or assessment boundary")
    meta=dict(rank_fit=a.rank_fit,rank_sha=sha(a.rank_fit/"completed.json"),profiles=roots,
              train={s:sha(x/"train.npz") for s,x in roots.items()},
              code={f:sha(Path(__file__).with_name(f)) for f in CODE})
    record(folder/"inputs.json",meta)
    trials={}
    for s in range(3):
        check()
        data,u,profiles=load_profiles(dfl,dirs[s],roots[s],"train")
        model,out,targets=crossfit(data,profiles,u,folds,check)
        active=np.isin(data["rows"][:,5],ACTIVE)
        with np.load(a.rank_fit/f"oof-{s}.npz",allow_pickle=False) as ref:
            if (not np.allclose(out["single"][active],ref["single"][active],rtol=0,atol=1e-9)
                    or not np.array_equal(ref["ix"],targets["ix"])):
                raise ValueError("Different out-of-fold reference")
        ref=weights(a.rank_fit,s)
        for k in ACTIVE:
            for t in ("beta","stats"):
                if not np.allclose(model["base"][k][t],ref["base"][k][t],rtol=0,atol=1.e-9):
                    raise ValueError("Different first-link weights")
        record(folder/f"model-{s}.json",dict(seed=s,format="phase-v1",model=pack(model)))
        np.savez(folder/f"oof-{s}.npz",**targets,**out)
        print("fit",s,flush=True)
        trials[s]=assess(data,out,targets,check)
        record(folder/f"trials-{s}.json",trials[s])
        print("scored",s,len(trials[s]),flush=True)
    policy=select(trials)
    record(folder/"policy.json",policy)
    record(folder/"completed.json",{f.name:sha(f) for f in folder.iterdir() if f.is_file()})
    print("joint",policy["joint"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--rank-fit",required=True,type=Path)
    p.add_argument("--profiles",required=True,type=Path,nargs=3)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if len(set(a.profiles))!=3 or a.minutes>60:
        p.error("Three distinct captures and <=60 minutes required")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,IndexError,KeyError,OSError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
