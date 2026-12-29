"""Run the weighted spatial control without learned transport weights, Riesz fields or phase probes."""
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import axis_eval,axis_model,axis_train,phase_eval,phase_features,phase_model
from .carrier_model import prior_shift
from .compare import read
from .localize import read_local
from .module_report import sha
from .rank_live import extract
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter
from .task_features import reference
from .transport_features import K,neighbors


def load(parent,seed,device):
    if seed not in (0,1,2):
        raise ValueError("Expected a known geometry seed")
    phase,_=axis_train.verify(parent)
    phase_eval.verify(phase)
    weights=(axis_eval.weights(parent,seed),phase_eval.weights(phase,seed))
    return read_local(reference(seed)[0]).to(device).eval(),weights


def average(rows,fields):
    if (fields.shape!=(len(rows),4,K,5) or not np.isfinite(fields).all() or
            (fields[...,2:]<0.).any() or (fields[...,3:]>1.).any() or
            (rows[:,4]<=0).any() or not np.isfinite(rows).all()):
        raise ValueError("Malformed anchor votes or scores")
    d,_,spread,conf,iou=fields.astype(float).transpose(3,0,1,2)
    raw=conf*np.exp(-((1.-iou)/.25)**2)/np.sqrt(.25+spread**2)
    w=raw/(rows[:,None,4:5].astype(float)+raw.sum(2,keepdims=True))
    return phase_model.SIGN*(w*d.clip(-.2,.2)).sum(2).clip(-.04,.04)


def measure(images,parts,tuned,raw):
    gray=images.mean(1,keepdim=True)
    profiles,votes=[],[]
    for i,r in enumerate(parts):
        prof=r.new_zeros(len(r),4,9,16)
        geo=r.new_zeros(len(r),4,K,5)
        select=(r[:,5]==2)|(r[:,5]==7)
        active=select&(r[:,10]<5)
        _,sides=phase_features.grid(r[active,6:10])
        samples=phase_features.sample(gray[i],sides).squeeze(-1)
        prof[active,:,:,:6]=phase_features.edges(samples)
        for j in (0,1):
            take=select&(r[:,10]==3+j)
            if take.any():
                geo[take]=neighbors(r[take],tuned[i].T.float(),raw[j][i],j)[...,:5]
        profiles.append(prof)
        votes.append(geo)
    return torch.cat(profiles).cpu().numpy(),torch.cat(votes).half().cpu().numpy()


@torch.inference_mode()
def predict(net,weights,images):
    """BCHW 1024 RGB floats in [0,1] to per-image 6-column detections in input pixels."""
    if (images.ndim!=4 or images.shape[1:]!=(3,1024,1024) or not len(images)
            or images.dtype!=torch.float32 or not torch.isfinite(images).all()
            or images.min()<0 or images.max()>1):
        raise ValueError("Expected normalized nonempty RGB float32 BCHW 1024 images")
    captured=[]
    handle=net.model[-1].register_forward_hook(lambda module,args,output:captured.append(output))
    try:
        rows,off,u=extract(net,images)
    finally:
        handle.remove()
    sizes=np.diff(off).tolist()
    parts=torch.as_tensor(rows,device=images.device).split(sizes)
    if len(captured)!=1:
        raise ValueError("Expected a single detection head call")
    profiles,fields=measure(images,parts,*captured[0])
    ax,ph=weights
    axis=axis_model.predict(rows,profiles,u,ax,("image",))
    old=phase_model.predict(rows,profiles,u,ph,("contrast",))
    step=prior_shift(rows,old,axis)+.5*average(rows,fields)
    pred,_=phase_model.refine(rows,off,dict(single=step),"single",{2:0.,7:0.})
    return list(torch.from_numpy(pred).to(images.device).split(sizes))


def verify_output(folder,study,seed):
    ref=f"weighted-{seed}.npz"
    if (sha(study/"report.json")!=read(study,"completed.json")["report.json"]
            or sha(study/ref)!=read(study,"report.json")["archives"][ref]
            or sha(folder/"weighted.npz")!=read(folder,"weighted.json")["cache_sha256"]):
        raise ValueError("Unverified neighbor results")
    with np.load(study/ref,allow_pickle=False) as base,np.load(folder/"weighted.npz",allow_pickle=False) as out:
        for key in ("rows","tp","gt","offsets"):
            if not np.array_equal(base[key],out[key]):
                raise ValueError("Slim replay differs: "+key)


@torch.inference_mode()
def run(a):
    deadline=time.monotonic()+a.minutes*60
    _,val,device,_=setup(a)
    net,weights=load(a.parent,a.seed,device)
    report=read(a.study,"report.json")
    if (sha(a.parent/"completed.json")!=read(Path(report["fit"]),"inputs.json")["parent_digest"] or
            sha(a.study/"report.json")!=read(a.study,"completed.json")["report.json"]):
        raise ValueError("Incompatible paired study")
    # Seed-specific prefixes prevent concurrent Windows runs from sharing a timestamp directory.
    folder=new_run(f"neighbor-live-s{a.seed}",a,val)
    meter=Meter(net,folder,device)
    for j,batch in enumerate(val):
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at batch boundary")
        batch=meter.v.preprocess(batch)
        boxes=predict(net,weights,batch["img"])
        meter.v.update_metrics(boxes,batch)
        meter.rows.append(torch.cat(boxes).cpu())
        meter.sizes.extend(map(len,boxes))
        if not j or not (j+1)%200:
            print("val",len(meter.sizes),flush=True)
    result=meter.save(folder,"weighted")
    verify_output(folder,a.study,a.seed)
    done=dict(identical=True,seed=a.seed,map50_95=result["map50_95"],digest=sha(folder/"weighted.npz"),
              source=sha(Path(__file__)),study_sha=sha(a.study/"report.json"))
    record(folder/"completed.json",done)
    print(done,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=25)
    a=check(p,p.parse_args())
    if a.seed not in (0,1,2) or a.batch!=4 or a.size!=1024 or a.device!="cuda" or a.fp32 or a.val_limit or a.minutes>60:
        p.error("Fixed full 1024 CUDA AMP batch 4, seed 0/1/2, <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,TypeError,IndexError,RuntimeError,OSError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
