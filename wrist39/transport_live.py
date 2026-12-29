"""Verify local spatial consensus offsets and paired ablations directly from image batches."""
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import axis_eval,axis_model,axis_train,transport_model,transport_train,transport_features
from . import phase_eval,phase_features,phase_model
from .compare import read
from .localize import read_local
from .module_report import sha
from .rank_live import extract
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter
from .task_eval import pairs
from .task_features import reference

DEFAULT=["prior","vote","weighted","additive","joint","separate","synthetic"]


def load(study,seed,device):
    report=read(study,"report.json")
    fit=Path(report["fit"])
    if (sha(study/"report.json")!=read(study,"completed.json")["report.json"]
            or sha(fit/"completed.json")!=report["fit_sha"]
            or sha(Path(__file__).with_name("transport_eval.py"))!=report["source"]):
        raise ValueError("Changed study or weights")
    parent=Path(transport_train.verify(fit)["parent"])
    phase,_=axis_train.verify(parent)
    phase_eval.verify(phase)
    state=(axis_eval.weights(parent,seed),phase_eval.weights(phase,seed),transport_train.weights(fit,seed))
    return read_local(reference(seed)[0]).to(device).eval(),state


@torch.inference_mode()
def predict(net,state,images,arms=("joint",)):
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(transport_model.ARMS):
        raise ValueError("Expect valid, distinct arms")
    ax,ph,heads=state
    states,hooks=transport_features.capture(net)
    def capture_output(module,args,output):
        states["decoded"]=output
    hooks.append(net.model[-1].register_forward_hook(capture_output))
    try:
        r,o,u=extract(net,images)
        sizes=np.diff(o).tolist()
        parts=torch.as_tensor(r,device=images.device).split(sizes)
        profiles=phase_features.describe(images,states,parts).cpu().numpy()
        vectors=transport_features.describe(net,states,parts,*states["decoded"]).half().cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()
    axis=axis_model.predict(r,profiles,u,ax,("image",))
    old=phase_model.predict(r,profiles,u,ph,("contrast",))
    keys={"joint" if a in ("lr","tb") else a for a in arms if a not in transport_model.BASE}
    out=transport_model.predict(r,profiles,u,vectors,heads,tuple(sorted(keys))) if keys else {}
    ij=pairs(r,o)
    result={}
    for a in arms:
        pred,_=transport_model.replay(r,o,axis,old,out,a,ij)
        result[a]=list(torch.from_numpy(pred).to(images.device).split(sizes))
    return result


@torch.inference_mode()
def run(a,deadline):
    _,val,device,_=setup(a)
    net,state=load(a.study,a.seed,device)
    report=read(a.study,"report.json")
    folder=new_run("transport-live",a,val)
    meters={k:Meter(net,folder,device) for k in a.arms}
    for j,batch in enumerate(val):
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at batch boundary")
        batch=meters[a.arms[0]].v.preprocess(batch)
        for k,pred in predict(net,state,batch["img"],a.arms).items():
            m=meters[k]
            m.v.update_metrics(pred,batch)
            m.rows.append(torch.cat(pred).cpu())
            m.sizes.extend(map(len,pred))
        if not j or not (j+1)%200:
            print("val",len(m.sizes),flush=True)
    done={}
    for k,m in meters.items():
        result=m.save(folder,k)
        ref=f"{k}-{a.seed}.npz"
        path,recorded=a.study,report
        if sha(path/ref)!=recorded["archives"][ref]:
            raise ValueError("Stale replay")
        with np.load(path/ref,allow_pickle=False) as old,np.load(folder/(k+".npz"),allow_pickle=False) as live:
            if any(not np.array_equal(old[n],live[n]) for n in ("rows","tp","gt","offsets")):
                raise ValueError("Spatial consensus replay differs for "+k)
        done[k]=dict(identical=True,map50_95=result["map50_95"])
    record(folder/"completed.json",done)
    print(done,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=20)
    p.add_argument("--arms",nargs="+",choices=transport_model.ARMS,default=DEFAULT)
    a=check(p,p.parse_args())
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
