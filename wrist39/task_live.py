"""Verify the deployable two-stage prediction on the original GPU validator."""
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .localize import read_local
from .module_report import sha
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter
from .task_features import features,reference
from .task_fit import ARMS
from .task_eval import predict_rows
from .task_study import unpack


def load(study,seed,device):
    done=read(study,"completed.json")
    if done.get("report.json")!=sha(study/"report.json"):
        raise ValueError("Incomplete study")
    report=read(study,"report.json")
    path=f"model-{seed}.json"
    if report["archives"][path]!=sha(study/path):
        raise ValueError("Changed fitted model")
    model=read(study,path)
    weight,_=reference(seed)
    if (model["format"]!="wrist39-task-v1" or model["source"]["sha256"]!=sha(weight)
            or model["seed"]!=seed):
        raise ValueError("Mismatched localizer")
    return read_local(weight).to(device).eval(),unpack(model["model"])


@torch.inference_mode()
def predict(net,model,images,arms=("task",)):
    if not arms or len(set(arms))!=len(arms) or any(m not in ARMS for m in arms):
        raise ValueError("Expected distinct valid modes")
    batch=features(net,images)
    off=np.cumsum([0,*map(len,batch)])
    rows=torch.cat(batch).cpu().numpy()
    result={}
    for name in arms:
        pred,_=predict_rows(rows,off,model,name)
        result[name]=list(torch.from_numpy(pred).to(images.device).split(np.diff(off).tolist()))
    return result


@torch.inference_mode()
def verify(a,deadline):
    _,val,device,_=setup(a)
    net,model=load(a.study,a.seed,device)
    folder=new_run("task-live",a,val)
    meters={name:Meter(net,folder,device) for name in a.arms}
    report=read(a.study,"report.json")
    for j,batch in enumerate(val):
        if (folder/"STOP").exists() or time.monotonic()>deadline:
            raise RuntimeError("Stopped between validation batches")
        batch=meters[a.arms[0]].v.preprocess(batch)
        results=predict(net,model,batch["img"],a.arms)
        for name,p in results.items():
            m=meters[name]
            m.v.update_metrics(p,batch)
            m.rows.append(torch.cat(p).cpu())
            m.sizes.extend(map(len,p))
        if (j+1)%100==0:
            print("validation",len(m.sizes),flush=True)
    summary={}
    for name,meter in meters.items():
        scores=meter.save(folder,name)
        file=f"{name}-{a.seed}.npz"
        if report["archives"][file]!=sha(a.study/file):
            raise ValueError("Stale comparison archive")
        with np.load(a.study/file,allow_pickle=False) as cached,np.load(folder/(name+".npz"),allow_pickle=False) as live:
            if any(not np.array_equal(cached[k],live[k]) for k in ("gt","offsets","rows","tp")):
                raise ValueError(f"GPU and vectorized outputs differ for {name}")
        summary[name]=dict(map50_95=scores["map50_95"],identical=True)
    record(folder/"completed.json",summary)
    print(summary)


def main():
    p=parser(__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["single","task","quality"])
    p.add_argument("--minutes",type=positive,default=20)
    a=check(p,p.parse_args())
    if (a.seed not in range(3) or a.val_limit or a.device!="cuda" or a.fp32 or a.size!=1024
            or a.batch!=4 or a.minutes>60 or len(set(a.arms))!=len(a.arms)):
        p.error("Expected seed 0-2, full 1024 AMP CUDA validation, batch 4 and distinct arms")
    try:
        with threadpool_limits(limits=2):
            verify(a,time.monotonic()+a.minutes*60)
    except (ValueError,RuntimeError,KeyError,OSError,TypeError,IndexError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
