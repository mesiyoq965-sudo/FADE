"""Recompute the axis-specific refinements from image batches on the local GPU."""
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_eval import ALL,policy,weights
from .axis_model import HEADS,predict as offsets,replay
from .axis_train import verify
from . import axis_residual
from .compare import read
from .localize import read_local
from .module_report import sha
from .phase_eval import weights as prior_weights,verify as verify_parent
from .phase_features import capture,describe
from .phase_model import predict as previous
from .rank_live import extract
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter
from .task_eval import pairs
from .task_features import reference

EXTRA=tuple("res_"+k for k in axis_residual.ARMS if k not in ("single","contrast"))


def load(study,seed,device):
    report=read(study,"report.json")
    fit=Path(report["fit"])
    if (sha(study/"report.json")!=read(study,"completed.json")["report.json"]
            or sha(fit/"completed.json")!=report["fit_sha"]
            or sha(Path(__file__).with_name("axis_eval.py"))!=report["source"]):
        raise ValueError("Changed axis evaluation or weights")
    parent,plan=verify(fit)
    verify_parent(parent)
    if {str(k):g for k,g in plan.items()}!=report["plan"]:
        raise ValueError("Different policy")
    return read_local(reference(seed)[0]).to(device).eval(),weights(fit,seed),prior_weights(parent,seed),plan


@torch.inference_mode()
def predict(net,state,prior,plan,images,arms=("joint",),residual=None):
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(ALL+EXTRA):
        raise ValueError("Expect valid, distinct arms")
    if set(arms)&set(EXTRA) and residual is None:
        raise ValueError("Missing residual policy")
    states,hooks=capture(net)
    try:
        r,o,u=extract(net,images)
        parts=torch.as_tensor(r,device=images.device).split(np.diff(o).tolist())
        z=describe(images,states,parts).cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
    prev=previous(r,z,u,prior,("contrast","joint")) if set(arms)&{"contrast","previous",*EXTRA} else {}
    keys={policy(k,plan)[0] for k in arms if k in ALL}
    for arm in set(arms)&set(EXTRA):
        key=arm[4:].replace("routed_","")
        keys.update(("image",key if key in HEADS else "joint"))
    if keys&{"lr","tb"}:
        keys.add("joint")
    out=offsets(r,z,u,state,tuple(k for k in HEADS if k in keys) or ("joint",))
    ij=pairs(r,o)
    result={}
    for a in arms:
        if a in EXTRA:
            pred,_=axis_residual.apply(r,o,out,prev,a[4:],residual,ij)
        else:
            pred,_=replay(r,o,out,prev,*policy(a,plan),ij)
        result[a]=list(torch.from_numpy(pred).to(images.device).split(np.diff(o).tolist()))
    return result


@torch.inference_mode()
def run(a,deadline):
    _,val,device,_=setup(a)
    net,state,prior,plan=load(a.study,a.seed,device)
    report=read(a.study,"report.json")
    residual=None
    if a.residual:
        extra=read(a.residual,"report.json")
        if (extra["study_sha"]!=sha(a.study/"report.json") or extra["source"]!=sha(Path(axis_residual.__file__))
                or sha(a.residual/"report.json")!=read(a.residual,"completed.json")["report.json"]):
            raise ValueError("Different supplemental experiment")
        residual=extra["plan"][str(a.seed)]
    folder=new_run("axis-live",a,val)
    meters={k:Meter(net,folder,device) for k in a.arms}
    for j,batch in enumerate(val):
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at batch boundary")
        batch=meters[a.arms[0]].v.preprocess(batch)
        for k,pred in predict(net,state,prior,plan,batch["img"],a.arms,residual).items():
            m=meters[k]
            m.v.update_metrics(pred,batch)
            m.rows.append(torch.cat(pred).cpu())
            m.sizes.extend(map(len,pred))
        if not j or not (j+1)%200:
            print("val",len(m.sizes),flush=True)
    done={}
    for k,m in meters.items():
        result=m.save(folder,k)
        ref=f"{k[4:] if k in EXTRA else k}-{a.seed}.npz"
        path,recorded=(a.residual,extra) if k in EXTRA else (a.study,report)
        if sha(path/ref)!=recorded["archives"][ref]:
            raise ValueError("Stale replay")
        with np.load(path/ref,allow_pickle=False) as old,np.load(folder/(k+".npz"),allow_pickle=False) as live:
            if any(not np.array_equal(old[n],live[n]) for n in ("rows","tp","gt","offsets")):
                raise ValueError("Axis deployment differs for "+k)
        done[k]=dict(identical=True,map50_95=result["map50_95"])
    record(folder/"completed.json",done)
    print(done,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=20)
    p.add_argument("--residual",type=Path)
    p.add_argument("--arms",nargs="+",choices=ALL+EXTRA,default=["single","contrast","joint","separate"])
    a=check(p,p.parse_args())
    if set(a.arms)&set(EXTRA) and not a.residual:
        p.error("Supplemental arms require --residual")
    if (a.seed not in range(3) or a.val_limit or a.fp32 or a.device!="cuda" or a.size!=1024
            or a.batch!=4 or a.minutes>60 or len(set(a.arms))!=len(a.arms)):
        p.error("Use 0-2, full 1024 AMP CUDA batch 4, distinct arms and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a,time.monotonic()+a.minutes*60)
    except (ValueError,IndexError,OSError,RuntimeError,KeyError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
