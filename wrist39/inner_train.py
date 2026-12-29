"""Paired GPU fine-tuning through the real P3/P4 fusion and DFL towers, with fixed proposals."""
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .carrier_model import prior_shift
from .carrier_train import train_priors
from .compare import read
from .data import WristData
from .inner_model import ARMS,Gate,frontal,level,displacement,loss_per_box
from .localize import read_local
from .module_report import sha
from .phase_model import proposal
from .run import parser,check,record,setup,positive,new_run,key_hash
from .task_features import reference,partitions
from .task_fit import scale
from .task_study import dataset
from .transport_train import verify,sources

N=2048
CODE=("inner_model.py","inner_train.py","carrier_features.py","phase_features.py","blocks.py",
      "localize.py","task_features.py","carrier_model.py","phase_model.py","transport_train.py")


def subset(n):
    if n!=7209:
        raise ValueError("Unexpected calibration set")
    groups=random.Random(3911).sample(range(n//4),N//4)
    return np.array([4*g+i for g in groups for i in range(4)])


def inputs(fit,s):
    meta=verify(fit)
    parent=Path(meta["parent"])
    phase,dirs,_,_,_,roots=sources(parent,[Path(f) for f in meta["roots"].values()])
    if read(roots[s],"completed.json")["train"]["digest"]!=meta["train"][str(s)]:
        raise ValueError("Inconsistent training source")
    data=dataset(dirs[s],"train")
    axis,old,target=train_priors(parent,phase,s)
    r=data["rows"]
    with np.load(fit/f"oof-{s}.npz",allow_pickle=False) as f:
        if not all(np.array_equal(f[k],v) for k,v in target.items()):
            raise ValueError("Paired target mismatch")
        shift=prior_shift(r,old,axis)+.5*f["weighted"]
    xy=proposal(r,dict(single=shift),"single",{2:0.,7:0.})
    return data,target,xy


def group_weights(rows):
    weights=np.zeros(len(rows),np.float32)
    if not np.isin(rows[:,5],(2,7)).all():
        raise ValueError("Only the two unlocked classes are supervised")
    for k in (2,7):
        mask=rows[:,5]==k
        if not mask.any():
            raise ValueError("Missing class support")
        w=np.sqrt(rows[mask,4])
        weights[mask]=w*(N/2)/w.sum()
    return weights


def check_coords(r,image,decoded):
    v=decoded[image,:,r[:,11].long()].float()
    lo=v[:,:2]-v[:,2:4]/2
    hi=v[:,:2]+v[:,2:4]/2
    return ((torch.cat([lo,hi],1)==r[:,6:10]).all()&
            (v.gather(1,r[:,5:6].long()+4)==r[:,4:5]).all())


def batch_ids(index,im):
    # Same four-image groups as the original geometry archive preserve AMP numerics.
    return np.flatnonzero((im>=index)&(im<index+4))


def run(a):
    start=time.monotonic()
    manifest,val,device,_=setup(a)
    original,keys,_=partitions(manifest["train"])
    ids=subset(len(keys))
    weight,digest=reference(a.seed)
    if digest!=key_hash(original):
        raise ValueError("Geometry training set changed")
    data,target,xy=inputs(a.fit,a.seed)
    sel=target["ix"]
    images=np.repeat(np.arange(len(keys)),np.diff(data["offsets"]))[sel]
    use=np.isin(images,ids)&np.isin(data["rows"][sel,5],(2,7))
    im=images[use]
    r=data["rows"][sel[use],:12]
    w=group_weights(r)
    evidence=np.column_stack([r,xy[sel[use]],target["truth"][use],scale(r[:,6:10]),w])
    values=torch.as_tensor(evidence,dtype=torch.float32,device=device)
    net=read_local(weight).to(device).eval().requires_grad_(False)
    head=net.model[-1]
    models={k:Gate().to(device) for k in ARMS}
    opts={k:torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=1.e-4) for k,model in models.items()}
    ds=WristData("train",manifest,1024,4,augment=False)
    loc={k:i for i,k in enumerate(ds.keys)}
    batches=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[loc[keys[i]] for i in ids]),
            batch_size=4,num_workers=a.workers,pin_memory=True,collate_fn=ds.collate_fn)
    folder=new_run(f"inner-fit-s{a.seed}",a,val)
    record(folder/"inputs.json",dict(seed=a.seed,fit=a.fit,fit_digest=sha(a.fit/"completed.json"),
            geometry=sha(weight),training_sha=key_hash([keys[i] for i in ids]),samples=len(r),frames=N,
            class_count={k:int((r[:,5]==k).sum()) for k in (2,7)},arms=ARMS,
            code={name:sha(Path(__file__).with_name(name)) for name in CODE}))
    counts={k:0 for k in ARMS}
    history=[]
    # by arm, level, quantity: loss sum, |grad|_1, number of sides moved, |pixel change|_1
    totals=torch.zeros(len(ARMS),2,4,device=device,dtype=torch.float64)
    supported=torch.zeros(2,2,device=device,dtype=torch.long)
    aligned=torch.ones((),device=device,dtype=torch.bool)
    zero=torch.zeros(len(ARMS),2,device=device)
    first=[True,True]
    seen=0
    baseline=0.
    for step,batch in enumerate(batches):
        if time.monotonic()-start>a.minutes*60 or (folder/"STOP").exists():
            raise RuntimeError("Interrupted at batch boundary")
        ix=ids[step*4]
        choose=batch_ids(ix,im)
        seen+=len(choose)
        if not len(choose):
            continue
        v=values[torch.as_tensor(choose,device=device)]
        image=torch.as_tensor(im[choose]-ix,device=device)
        x=batch["img"].to(device,non_blocking=True).float()/255.
        state,decoded,raw=frontal(net,x)
        aligned&=check_coords(v,image,decoded)
        active=False
        rate=.008*min(1.,(step+1)/20)*(.05+.95*.5*(1.+np.cos(np.pi*step/len(batches))))
        for opt in opts.values():
            opt.param_groups[0]["lr"]=float(rate)
            opt.zero_grad(set_to_none=True)
        for j in (0,1):
            info=level(head,state,raw,j,v,image,first[j])
            if info is None:
                continue
            active=True
            i=info[0]
            supported[j,0]+=len(i)
            supported[j,1]+=info[3].sum()
            anchor,truth,size,weighting=v[i,12:16],v[i,16:20],v[i,20:24],v[i,24]
            baseline=baseline+(loss_per_box(anchor,truth,size)*weighting).sum().detach()
            for k,arm in enumerate(ARMS):
                gate=models[arm]
                d=displacement(head,state,j,info,gate,arm)
                if first[j]:
                    zero[k,j]=d.detach().abs().max()
                # Keep the derivative in pixel units and reduce per image, not per positive.
                loss=(loss_per_box(anchor+d,truth,size)*weighting).sum()/4.
                (loss*256.).backward()
                grad=gate.layers[j].weight.grad
                grad.div_(256.)
                t=d.detach()
                totals[k,j]+=torch.stack([4.*loss.detach(),grad.abs().sum(),(t!=0).sum().float(),t.abs().sum()])
            first[j]=False
            del info
        if active:
            for arm in ARMS:
                torch.nn.utils.clip_grad_norm_(models[arm].parameters(),2.)
                opts[arm].step()
                counts[arm]+=1
        del state,decoded,raw
        if not step or not (step+1)%64 or step+1==len(batches):
            if not aligned or not torch.isfinite(totals).all() or zero.any():
                raise ValueError("Alignment, finite-gradient or initial identity check failed")
            norms={k:[float(p.detach().norm()) for p in net0.parameters()] for k,net0 in models.items()}
            history.append(dict(step=step+1,norms=norms,seconds=time.monotonic()-start))
            print("step",step+1,"of",len(batches),"sec",round(time.monotonic()-start,1),
                  "MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    if (seen!=len(r) or any(first) or not torch.isfinite(totals).all()
            or not torch.all(totals[:,:,1:]>0) or len(set(counts.values()))!=1 or not aligned
            or zero.any() or any(p.grad is not None for p in net.parameters())
            or not all(torch.isfinite(p).all() and p.norm()>0 for m in models.values() for p in m.parameters())):
        raise ValueError("Incomplete paired training or inactive connection")
    telemetry=dict(updates=counts,support_and_locked=supported.tolist(),zero_max=zero.tolist(),
         baseline_mean=float(baseline/N),history=history,parameters=sum(p.numel() for p in models["joint"].parameters()),
         statistics={k:t.tolist() for k,t in zip(ARMS,totals,strict=True)})
    record(folder/"telemetry.json",telemetry)
    torch.save(dict(format="inner-v1",seed=a.seed,arms={k:v.cpu().state_dict() for k,v in models.items()}),
               folder/"gates.tmp")
    os.replace(folder/"gates.tmp",folder/"gates.pt")
    record(folder/"completed.json",{f:sha(folder/f) for f in ("inputs.json","telemetry.json","gates.pt","run.json")})
    print("paired updates",counts,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=30)
    a=check(p,p.parse_args())
    if (a.seed not in range(3) or a.batch!=4 or a.size!=1024 or a.fp32 or a.val_limit or
            a.minutes>60 or a.device!="cuda"):
        p.error("Expected seed 0/1/2, full 1024 CUDA AMP, batch 4 and <=60 minutes")
    try:
        run(a)
    except (OSError,ValueError,RuntimeError,IndexError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
