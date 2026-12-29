"""Run the frozen detector and saved four-side heads directly from GPU image batches."""
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .localize import read_local
from .module_report import sha
from .phase_eval import ARMS,verify,weights,policy
from . import phase_gate
from .phase_features import capture,describe
from .phase_model import predict as predict_offsets,refine
from .rank_live import extract
from .run import parser,check,setup,new_run,record,positive
from .tail_audit import Meter
from .task_eval import pairs
from .task_features import reference


def load(study,seed,device):
    report=read(study,"report.json")
    folder=Path(report["fit"])
    if (read(study,"completed.json")["report.json"]!=sha(study/"report.json")
            or sha(folder/"completed.json")!=report["fit_sha"]
            or sha(Path(__file__).with_name("phase_eval.py"))!=report["source"]):
        raise ValueError("Changed evaluation or weights")
    _,plan=verify(folder)
    if plan!=report["plan"]:
        raise ValueError("Different stored policy")
    return read_local(reference(seed)[0]).to(device).eval(),weights(folder,seed),plan


@torch.inference_mode()
def predict(net,state,plan,images,arms=("joint",),ratios=None):
    available=ARMS if ratios is None else phase_gate.ARMS
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(available):
        raise ValueError("Expected distinct, known arms")
    states,hooks=capture(net)
    try:
        rows,off,u=extract(net,images)
        parts=torch.as_tensor(rows,device=images.device).split(np.diff(off).tolist())
        profiles=describe(images,states,parts).cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()
    if ratios is None:
        keys=tuple(dict.fromkeys(policy(plan,a)[0] for a in arms if a!="single"))
    else:
        keys=("contrast",*(a for a in arms if a in phase_gate.VERIFY))
    out=predict_offsets(rows,profiles,u,state,keys or ("joint",))
    ij=pairs(rows,off)
    result={}
    for arm in arms:
        if ratios is None:
            pred,_=refine(rows,off,out,*policy(plan,arm),ij)
        else:
            pred,_=phase_gate.apply(rows,off,out,arm,ratios,ij)
        result[arm]=list(torch.from_numpy(pred).to(images.device).split(np.diff(off).tolist()))
    return result


@torch.inference_mode()
def run(a,deadline):
    _,val,device,_=setup(a)
    net,state,plan=load(a.study,a.seed,device)
    report=read(a.study,"report.json")
    directory=a.study
    ratios=None
    if a.gate:
        directory=a.gate
        report=read(directory,"report.json")
        if (sha(directory/"report.json")!=read(directory,"completed.json")["report.json"]
                or report["digest"]!=sha(a.study/"report.json")
                or report["source"]!=sha(Path(phase_gate.__file__))):
            raise ValueError("Different bounded refinement study")
        ratios=report["ratios"][str(a.seed)]
    root=new_run("phase-live",a,val)
    meters={arm:Meter(net,root,device) for arm in a.arms}
    for i,batch in enumerate(val):
        if time.monotonic()>deadline or (root/"STOP").exists():
            raise RuntimeError("Stopped before next batch")
        batch=meters[a.arms[0]].v.preprocess(batch)
        preds=predict(net,state,plan,batch["img"],a.arms,ratios)
        for arm,p in preds.items():
            m=meters[arm]
            m.v.update_metrics(p,batch)
            m.rows.append(torch.cat(p).cpu())
            m.sizes.extend(map(len,p))
        if not i or not (i+1)%200:
            print("val",len(m.sizes),flush=True)
    summary={}
    for arm,m in meters.items():
        metric=m.save(root,arm)
        name=f"{arm}-{a.seed}.npz"
        if sha(directory/name)!=report["archives"][name]:
            raise ValueError("Corrupt reference")
        with np.load(directory/name,allow_pickle=False) as ref,np.load(root/(arm+".npz"),allow_pickle=False) as live:
            if any(not np.array_equal(ref[k],live[k]) for k in ("rows","tp","gt","offsets")):
                raise ValueError("Deployment and stored evaluation differ for "+arm)
        summary[arm]=dict(identical=True,map50_95=metric["map50_95"])
    record(root/"completed.json",summary)
    print(summary,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--gate",type=Path)
    p.add_argument("--arms",choices=sorted(set(ARMS+phase_gate.ARMS)),nargs="+")
    p.add_argument("--minutes",type=positive,default=20)
    a=check(p,p.parse_args())
    a.arms=a.arms or ["single","joint","contrast" if a.gate else "fixed_joint"]
    if not set(a.arms)<=set(phase_gate.ARMS if a.gate else ARMS):
        p.error("Arms do not match study type")
    if (a.seed not in range(3) or a.val_limit or a.fp32 or a.device!="cuda" or a.size!=1024 or
            a.batch!=4 or a.minutes>60 or len(a.arms)!=len(set(a.arms))):
        p.error("Use seed 0-2, full 1024 CUDA AMP, batch 4, distinct arms and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,KeyError,IndexError,TypeError,OSError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
