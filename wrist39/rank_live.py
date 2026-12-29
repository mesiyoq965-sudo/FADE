"""Re-evaluate the selected policies through original GPU inference and matching."""
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .localize import read_local
from .module_report import sha
from .rank_dfl import gather
from .rank_eval import verify_fit,weights,refine
from .rank_model import ARMS,spread,predict_parts
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter
from .task_eval import pairs
from .task_features import features,reference


def load(study,seed,device):
    if read(study,"completed.json")["report.json"]!=sha(study/"report.json"):
        raise ValueError("Changed validation report")
    report=read(study,"report.json")
    folder=Path(report["fit"])
    if report["fit_sha"]!=sha(folder/"completed.json"):
        raise ValueError("Changed fit")
    _,plan=verify_fit(folder)
    return read_local(reference(seed)[0]).to(device).eval(),weights(folder,seed),plan


@torch.inference_mode()
def extract(net,images):
    head=net.model[-1]
    boxes={}
    raw=[]
    def hook(i):
        def first(m,args,y):
            if i not in boxes:
                boxes[i]=y
        return first
    hooks=[layer.register_forward_hook(hook(i)) for i,layer in enumerate(head.cv2)]
    try:
        hooks.append(head.register_forward_hook(lambda m,args,y:raw.extend(y[1])))
        batch=features(net,images)
    finally:
        for handle in hooks:
            handle.remove()
    levels=[torch.cat([boxes[i],t[:,64:]],1) for i,t in enumerate(raw)]
    logits=gather(levels,[v[:,11] for v in batch])
    offsets=np.cumsum([0,*map(len,batch)])
    rows=torch.cat(batch).cpu().numpy()
    return rows,offsets,spread(rows,logits.cpu().numpy())


@torch.inference_mode()
def predict(net,state,plan,images,arms=("joint",)):
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(ARMS):
        raise ValueError("Expected valid distinct arms")
    rows,offsets,u=extract(net,images)
    parts=predict_parts(rows,u,state)
    ij=pairs(rows,offsets)
    result={}
    for arm in arms:
        pred,_=refine(rows,offsets,parts,plan,arm,ij)
        result[arm]=list(torch.from_numpy(pred).to(images.device).split(np.diff(offsets).tolist()))
    return result


@torch.inference_mode()
def validate(a,deadline):
    _,val,device,_=setup(a)
    net,state,plan=load(a.study,a.seed,device)
    report=read(a.study,"report.json")
    root=new_run("rank-live",a,val)
    meters={arm:Meter(net,root,device) for arm in a.arms}
    for i,batch in enumerate(val):
        if time.monotonic()>deadline or (root/"STOP").exists():
            raise RuntimeError("Interrupted at a batch boundary")
        batch=meters[a.arms[0]].v.preprocess(batch)
        preds=predict(net,state,plan,batch["img"],a.arms)
        for arm,p in preds.items():
            m=meters[arm]
            m.v.update_metrics(p,batch)
            m.rows.append(torch.cat(p).cpu())
            m.sizes.extend(map(len,p))
        if (i+1)%200==0:
            print("validation",len(m.sizes),flush=True)
    summary={}
    for arm,m in meters.items():
        metric=m.save(root,arm)
        name=f"{arm}-{a.seed}.npz"
        if sha(a.study/name)!=report["archives"][name]:
            raise ValueError("Corrupt reference")
        with np.load(a.study/name,allow_pickle=False) as ref,np.load(root/(arm+".npz"),allow_pickle=False) as live:
            if any(not np.array_equal(ref[k],live[k]) for k in ("rows","tp","gt","offsets")):
                raise ValueError("Deployment and stored evaluation differ for "+arm)
        summary[arm]=dict(identical=True,map50_95=metric["map50_95"])
    record(root/"completed.json",summary)
    print(summary,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--arms",choices=ARMS,nargs="+",default=["single","joint","peri_force"])
    p.add_argument("--minutes",type=positive,default=20)
    a=check(p,p.parse_args())
    if (a.seed not in range(3) or a.val_limit or a.fp32 or a.device!="cuda" or a.size!=1024 or
            a.batch!=4 or a.minutes>60 or len(a.arms)!=len(set(a.arms))):
        p.error("Use seed 0-2, full 1024 CUDA AMP, batch 4, distinct arms and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            validate(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,KeyError,IndexError,TypeError,OSError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
