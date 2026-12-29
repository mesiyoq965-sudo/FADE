"""Independently replay all out-of-fold outputs and check restored CUDA weights on each fold."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .inner_study import isolate
from .localize import read_local
from .model import _load
from .module_report import sha
from .patch_train import BS,project,source
from .patch_eval import verify_fit,review,ALL,CUT,BASE
from .patch_features import selection
from .patch_model import AxisGates,ARMS
from .phase_model import refine
from .phase_eval import verify_locked
from .run import positive
from .task_eval import Matcher,pairs
from .task_features import reference,TAIL
from .task_fit import scale
from .task_study import scores


@torch.inference_mode()
def check(a):
    deadline=time.monotonic()+60*a.minutes
    def stop():
        if time.monotonic()>=deadline:
            raise RuntimeError("Deadline exceeded")
    d=read(a.report,"report.json")
    if (sha(Path(__file__).with_name("patch_eval.py"))!=d["source"] or
            read(a.report,"completed.json")!={k:sha(a.report/k) for k in ("report.json","table.md")}):
        raise ValueError("Different paired report")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    count=0
    probes=0
    for s in range(3):
        path=Path(d["runs"][str(s)])
        if d["reports"][str(s)]!=sha(path/"report.json"):
            raise ValueError("Stale paired run")
        out=read(path,"report.json")
        fit=Path(out["fit"])
        seed,cache=verify_fit(fit)
        if seed!=s or out["fit_sha"]!=sha(fit/"completed.json"):
            raise ValueError("Stale checkpoint")
        data,target,folds,_,_,coord=source(cache,s)
        r,o=data["rows"],data["offsets"]
        size=scale(r[:,6:10].astype(float))
        with np.load(fit/"oof.npz",allow_pickle=False) as z:
            delta=z["delta"]
            if not np.array_equal(z["folds"],folds) or not np.array_equal(z["ix"],target["ix"]):
                raise ValueError("Different held-out positives")
        saved=_load(fit/"gates.pt")
        if saved["arms"]!=ARMS or saved["seed"]!=s or len(saved["models"])!=4:
            raise ValueError("Wrong head ordering")
        head=read_local(reference(s)[0]).to("cuda").eval().model[-1]
        gate=AxisGates().to("cuda").eval()
        for j in (0,1):
            ids=selection(r,j)
            arr=np.load(cache/f"p{3+j}.npy",mmap_mode="r",allow_pickle=False)
            for fold in range(4):
                stop()
                gate.load_state_dict(saved["models"][fold],strict=True)
                use=np.flatnonzero(folds[ids]==fold)
                for loc in (use[:BS],use[(len(use)-1)//BS*BS:]):
                    replay=project(gate,head,j,arr,loc,scale(r[ids[loc],6:10]),"cuda",stop)
                    if not np.array_equal(replay,delta[:,ids[loc]]):
                        raise ValueError("Reloaded FP32 prediction mismatch")
                    probes+=1
        matcher=Matcher(data)
        fixed,tp0=matcher.score(r[:,:6].copy())
        ij=pairs(r,o)
        origin,_=refine(r,o,dict(single=coord["weighted"]),"single",{2:0.,7:0.},ij)
        lock=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
        joint=None
        for k in ALL:
            stop()
            if k in CUT:
                pred,_=isolate(r,origin,joint,ij,int(k=="tb"))
            else:
                offset=coord[k] if k in BASE else coord["weighted"]+delta[ARMS.index(k)]/size
                pred,_=refine(r,o,dict(single=offset),"single",{2:0.,7:0.},ij)
            if k=="joint":
                joint=pred
            if not np.array_equal(pred[lock],r[lock,:6]) or not np.array_equal(pred[:,4:],r[:,4:6]):
                raise ValueError("Protected boxes or ranking changed")
            raw,hits=matcher.score(pred)
            verify_locked(r,raw,fixed,hits,tp0)
            if scores(pred,hits,raw,fixed)!=d["scores"][k][str(s)]:
                raise ValueError("Different recomputed AP")
            archive=path/(k+".npz")
            if sha(archive)!=out["archives"][k]:
                raise ValueError("Archive hash mismatch")
            with np.load(archive,allow_pickle=False) as z:
                if any(not np.array_equal(z[name],v) for name,v in
                       (("rows",pred),("tp",hits),("gt",matcher.gt),("offsets",o))):
                    raise ValueError("Inconsistent archive")
            count+=1
        print(s,"checked",len(r),"candidates,",int(lock.sum()),"locked",flush=True)
    fresh=dict(scores=d["scores"])
    review(fresh)
    if any(fresh[k]!=d[k] for k in fresh):
        raise ValueError("Screening decision changed")
    print("verified",count,"fold-pooled outputs,",probes,"CUDA replay batches, eligible",d["eligible"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60 or not torch.cuda.is_available():
        p.error("Use local CUDA and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            check(a)
    except (ValueError,KeyError,RuntimeError,OSError,TypeError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
