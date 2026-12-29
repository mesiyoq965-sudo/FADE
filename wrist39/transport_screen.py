"""Fit bounded phase-dependent precision on training folds. No validation labels or score selection."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .carrier_model import prior_shift
from .carrier_train import train_priors
from .compare import read
from .data import NAMES,ROOT
from .module_report import sha
from .phase_model import refine
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_study import pack
from .transport_confidence import fit,predict,EXTRAS
from .transport_train import verify,sources,load_data

ARMS=("weighted",*EXTRAS)


def judge(stats):
    tests={}
    for alt in ARMS:
        if alt=="joint":
            continue
        changes=np.array([[s["joint"][k]-s[alt][k] for k in (2,7)] for s in stats])
        tests[alt]=dict(fracture_pp=(100*changes[:,0]).tolist(),map_pp=(100*changes.sum(1)/8).tolist(),
                         passed=bool((changes[:,0]>0).all() and (changes.sum(1)>0).all()))
    return tests


def run(a):
    deadline=time.monotonic()+a.minutes*60
    meta=verify(a.fit)
    parent=Path(meta["parent"])
    phase,dirs,dfl,folds,profiles,roots=sources(parent,[Path(p) for p in meta["roots"].values()])
    folder=ROOT/"outputs/wrist39"/f"transport-screen-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at fold, seed or ablation boundary")
    results=[]
    for s in range(3):
        check()
        if read(roots[s],"progress.json")["train"]["digest"]!=meta["train"][str(s)]:
            raise ValueError("Mismatched training probes")
        data,_,prof,z=load_data(dfl,dirs[s],profiles[s],roots[s],"train")
        del prof
        r,o=data["rows"],data["offsets"]
        axis,old,target=train_priors(parent,phase,s)
        assignment=np.repeat(folds,np.diff(o))
        if not np.array_equal(assignment[target["ix"]],target["fold"]) or set(target["fold"])!={0,1,2,3}:
            raise ValueError("Training fold alignment changed")
        out={key:np.zeros((len(r),4)) for key in ARMS}
        for j in range(4):
            check()
            model=fit(r,z,target,target["fold"]!=j)
            take=assignment==j
            values=predict(r[take],z[take],model)
            for k,v in values.items():
                out[k][take]=v
        model=fit(r,z,target,np.ones(len(target["ix"]),bool))
        del z
        with np.load(a.fit/f"oof-{s}.npz",allow_pickle=False) as archive:
            if not np.allclose(out["weighted"],archive["weighted"],rtol=0.,atol=1.e-10):
                raise ValueError("DFL weighted control mismatch")
        record(folder/f"model-{s}.json",pack(model))
        np.savez_compressed(folder/f"oof-{s}.npz",**out,**target)
        ij=pairs(r,o)
        matcher=Matcher(data)
        prior=prior_shift(r,old,axis)
        scores={}
        for arm in ARMS:
            check()
            pred,_=refine(r,o,dict(single=prior+.5*out[arm]),"single",{2:0.,7:0.},ij)
            ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
            scores[arm]={k:ap[NAMES[k]] for k in (2,7)}
        control=read(a.fit,f"trials-{s}.json")["weighted"]["ap"]
        if any(scores["weighted"][k]!=control[str(k)] for k in (2,7)):
            raise ValueError("Weighted baseline changed")
        results.append(scores)
        print("seed",s,"arms",len(scores),flush=True)
    tests=judge(results)
    eligible=all(v["passed"] for v in tests.values())
    record(folder/"report.json",dict(split="train_oof",args=vars(a),fit_digest=sha(a.fit/"completed.json"),
       code={k:sha(Path(__file__).with_name(k)) for k in ("transport_confidence.py","transport_screen.py")},
       scores=results,tests=tests,eligible=eligible))
    record(folder/"completed.json",{p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    print("Eligible for further validation",eligible,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,RuntimeError,OSError,IndexError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
