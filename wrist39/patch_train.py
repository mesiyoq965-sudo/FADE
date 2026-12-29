"""Fit axis-specific context gates on disjoint training patients with a paired FP32 box loss."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .carrier_train import train_priors
from .carrier_model import prior_shift
from .compare import read
from .data import ROOT,read_manifest
from .localize import read_local
from .module_report import sha
from .patch_features import selection,verify,width
from .patch_model import ARMS,AxisGates,MAX_FRACTION,loss
from .phase_model import proposal,refine
from .rank_influence import rank_weights
from .run import key_hash,positive,record,seed_all
from .task_eval import Matcher
from .task_features import partitions,reference
from .task_fit import scale
from .task_study import dataset
from .transport_train import verify as verify_parent
from .transport_eval import directories

BS=96
EPOCHS=2
CODE=("patch_features.py","patch_model.py","patch_train.py","rank_influence.py","task_eval.py","phase_model.py")


def code():
    return {k:sha(Path(__file__).with_name(k)) for k in CODE}


def source(folder,s):
    meta=verify(folder)
    if meta["seed"]!=s or meta["split"]!="train" or meta["images"]!=7209:
        raise ValueError("Expected matching training split")
    fit=Path(meta["fit"])
    old=verify_parent(fit)
    parent=Path(old["parent"])
    dirs,_,_,_=directories(old)
    if Path(meta["source"]).resolve()!=dirs[s].resolve() or meta["archive"]!=sha(dirs[s]/"train.npz"):
        raise ValueError("Mismatched archive")
    data=dataset(dirs[s],"train")
    original,keys,folds=partitions(read_manifest()["train"])
    if key_hash(keys)!=meta["keys"] or reference(s)[1]!=key_hash(original):
        raise ValueError("Stale patient split")
    phase=Path(read(parent,"inputs.json")["parent"])
    axis,other,target=train_priors(parent,phase,s)
    r=data["rows"]
    with np.load(fit/f"oof-{s}.npz",allow_pickle=False) as z:
        if any(not np.array_equal(z[k],v) for k,v in target.items()):
            raise ValueError("Changed four-fold target")
        vote=.5*z["weighted"]
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if not np.array_equal(assignment[target["ix"]],target["fold"]):
        raise ValueError("Crossed patient folds")
    # Labels from the omitted patients cannot enter the new training origin via a prior.
    raw=proposal(r,dict(single=vote),"single",{2:0.,7:0.})
    anchor,_=refine(r,data["offsets"],dict(single=vote),"single",{2:0.,7:0.})
    coord=dict(single=axis["single"].clip(-.15,.15),prior=prior_shift(r,other,axis))
    coord["contrast"]=coord["single"]+.5*other["contrast"]
    coord["weighted"]=coord["prior"]+vote
    return data,target,assignment,raw,anchor,coord


def calibration_weights(r,hits,allowed,index):
    if (not len(index) or (index<0).any() or (index>=len(r)).any() or not allowed[index].all()
            or not np.isin(r[index,5],(2,7)).all()
            or len(set(index))!=len(index) or not (r[index,4]>0).all()):
        raise ValueError("Invalid training support or held-out patient included")
    leverage=rank_weights(r,hits,allowed)[index]
    weights=np.column_stack([np.sqrt(r[index,4].astype(float)),leverage])
    for k in (2,7):
        m=r[index,5]==k
        mass=weights[m].sum(0)
        if not m.any() or not np.isfinite(mass).all() or not (mass>0).all():
            raise ValueError("Insufficient rank support")
        weights[m]*=(len(index)/2)/mass
    return weights


def inputs_for_fold(r,assignment,target,origin,hits,fold,device):
    allowed=assignment!=fold
    ok=(target["fold"]!=fold)&np.isin(r[target["ix"],5],(2,7))
    ix=target["ix"][ok]
    w=calibration_weights(r,hits,allowed,ix)
    evidence=np.column_stack((origin[ix],target["truth"][ok],scale(r[ix,6:10]),w))
    if not np.isfinite(evidence).all() or not np.isin(r[ix,10],(3,4)).all():
        raise ValueError("Invalid target frame")
    values=torch.as_tensor(evidence,device=device,dtype=torch.float32)
    return ix,values


def batch_order(length,seed):
    if length<64:
        raise ValueError("Insufficient positives")
    steps=(length+BS-1)//BS
    return np.array_split(np.random.default_rng(seed).permutation(length),steps)


def train_level(model,head,j,z,evidence,s,fold,stop):
    param=model.weights[j]
    opt=torch.optim.AdamW([param],lr=.006,weight_decay=1.e-3)
    stats=[]
    n=len(z)
    history=[]
    for epoch in range(EPOCHS):
        order=batch_order(n,39000+100*s+10*fold+epoch)
        for b,take in enumerate(order):
            if not b%20:
                stop()
            step=epoch*len(order)+b
            lr=.006*min(1.,(step+1)/8.)*(.1+.45*(1.+np.cos(np.pi*step/(EPOCHS*len(order)))))
            opt.param_groups[0]["lr"]=float(lr)
            loc=torch.as_tensor(take,device=z.device)
            batch=z[loc]
            anchor,truth,sz,ranks=evidence[loc].split([4,4,4,11],dim=1)
            opt.zero_grad(set_to_none=True)
            pred=model(head,j,batch,sz)
            if step==0:
                zero_max=float(pred.detach().abs().max())
                if zero_max!=0.:
                    raise ValueError("Nonzero initial intervention")
            score=loss(pred,anchor,truth,sz,ranks,ARMS)
            score.sum().backward()
            # Adam handles parameter elements separately. Clip per arm to avoid cross-arm scaling.
            with torch.no_grad():
                grad=param.grad
                gn=grad.flatten(1).norm(dim=1)
                grad.mul_((1./gn.clamp_min(1.)).reshape(-1,1,1,1,1))
                axes=grad.square().sum((1,3,4)).sqrt()
                ref=loss(torch.zeros_like(pred),anchor,truth,sz,ranks,ARMS)
                stats.append(torch.cat((score.detach()[:,None],ref[:,None],axes,
                             pred.detach().abs().mean((1,2))[:,None]),1)*len(take))
            opt.step()
        with torch.no_grad():
            summary=torch.stack(stats).sum(0)/n
            if not torch.isfinite(summary).all() or not torch.isfinite(param).all() or (summary[:,2:5]<=0).any():
                raise ValueError("Nonfinite gradients or inactive gate")
            history.append(dict(epoch=epoch+1,steps=len(order),support=n,zero_max=zero_max,statistics=summary.tolist(),
                           norms=param.flatten(1).norm(dim=1).tolist()))
            stats.clear()
    return history


@torch.inference_mode()
def project(model,head,j,array,loc,sizes,device,stop):
    result=[]
    for t in range(0,len(loc),BS):
        if not t%(20*BS):
            stop()
        index=loc[t:t+BS]
        z=torch.as_tensor(array[index],device=device)
        size=torch.as_tensor(sizes[t:t+BS],device=device,dtype=torch.float32)
        delta=model(head,j,z,size)
        if not torch.isfinite(delta).all() or (delta.abs()>size*MAX_FRACTION+1.e-6).any():
            raise ValueError("Invalid held-out displacement")
        if (delta[:,z[:,-1]>0]!=0.).any():
            raise ValueError("Locked DFL response changed")
        result.append(delta.cpu().numpy())
    return np.concatenate(result,axis=1)


def run(a):
    start=time.monotonic()
    seed_all(a.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    s=a.seed
    data,target,folds,origin,anchor,_=source(a.cache,s)
    r=data["rows"]
    hits=Matcher(data).match(anchor)
    net=read_local(reference(s)[0]).to(device).eval().requires_grad_(False)
    head=net.model[-1]
    folder=ROOT/"outputs/wrist39"/f"patch-fit-s{s}-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def stop():
        if (folder/"STOP").exists() or time.monotonic()-start>a.minutes*60:
            raise RuntimeError("Stopped at training or projection boundary")
    record(folder/"inputs.json",dict(args=vars(a),seed=s,code=code(),cache=sha(a.cache/"completed.json"),
        arms=ARMS,batch=BS,epochs=EPOCHS,geometry=sha(reference(s)[0]),torch=torch.__version__,numpy=np.__version__))
    models=[AxisGates().to(device) for _ in range(4)]
    values=[inputs_for_fold(r,folds,target,origin,hits,f,device) for f in range(4)]
    delta=np.zeros((len(ARMS),len(r),4),np.float32)
    seen=np.zeros(len(r),np.int8)
    telemetry={}
    for j in range(2):
        mapped=np.load(a.cache/f"p{j+3}.npy",mmap_mode="r",allow_pickle=False)
        ids=selection(r,j)
        if mapped.shape!=(len(ids),width(j)) or mapped.dtype!=np.float32:
            raise ValueError("Missing proposal context")
        # Keep every nominated positive on the GPU once. Inference reads the remaining patches in blocks.
        pos=np.unique(np.concatenate([ix[r[ix,10]==j+3] for ix,_ in values]))
        aindex=np.searchsorted(ids,pos)
        if not np.array_equal(ids[aindex],pos):
            raise ValueError("Training index alignment failed")
        pool=torch.as_tensor(mapped[aindex],device=device)
        for f,model in enumerate(models):
            stop()
            ix,evidence=values[f]
            chosen=np.flatnonzero(r[ix,10]==j+3)
            pick=np.searchsorted(pos,ix[chosen])
            train=pool[torch.as_tensor(pick,device=device)]
            target0=evidence[torch.as_tensor(chosen,device=device)]
            if not np.array_equal(pos[pick],ix[chosen]) or (folds[ix[chosen]]==f).any():
                raise ValueError("Fold contamination")
            telemetry[f"{j+3}_{f}"]=train_level(model,head,j,train,target0,s,f,stop)
            del train,target0
            print("trained P",j+3,"fold",f,len(chosen),"positives",
                  round(time.monotonic()-start,1),"sec",flush=True)
        del pool
        for f,model in enumerate(models):
            keep=np.flatnonzero(folds[ids]==f)
            pick=ids[keep]
            delta[:,pick]=project(model,head,j,mapped,keep,scale(r[pick,6:10]),device,stop)
            seen[pick]+=1
        del mapped
        print("held out P",j+3,len(ids),"rows",round(time.monotonic()-start,1),"sec",flush=True)
    active=np.isin(r[:,5],(2,7))&(r[:,10]<5)
    if (not np.array_equal(seen,active.astype(np.int8)) or np.any(delta[:,~active])
            or any(p.grad is not None for p in net.parameters()) or not (np.abs(delta).sum((1,2))>0).all()):
        raise ValueError("Invalid out-of-fold coverage or changed backbone")
    np.savez_compressed(folder/"oof.npz",delta=delta,folds=folds,ix=target["ix"],truth=target["truth"])
    record(folder/"telemetry.json",dict(training=telemetry,parameters=sum(p.numel() for p in models[0].parameters())//len(ARMS),
              peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-start))
    torch.save(dict(seed=s,arms=ARMS,models=[m.cpu().state_dict() for m in models]),folder/"gates.tmp")
    os.replace(folder/"gates.tmp",folder/"gates.pt")
    record(folder/"completed.json",{k:sha(folder/k) for k in ("inputs.json","oof.npz","gates.pt","telemetry.json")})
    print("complete",s,"active",int(active.sum()),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--minutes",type=positive,default=20)
    a=p.parse_args()
    if not torch.cuda.is_available() or a.seed not in range(3) or a.minutes>60:
        p.error("Use local CUDA, a matching seed 0-2 and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a)
    except (OSError,RuntimeError,IndexError,KeyError,TypeError,ValueError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
