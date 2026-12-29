"""Matched-gain, matched-capacity phase controls with patient-disjoint early stopping."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .data import ROOT,read_manifest
from .inner_model import code as encode
from .localize import read_local
from .module_report import sha
from .patch_curves import EPOCHS,SPLITS,evidence,metrics,grouped_summary,choose
from .patch_features import unpack,local,tower,selection
from .patch_model import modulate,repeat,bounded
from .patch_train import code,source,batch_order,BS
from .run import seed_all,positive,record
from .task_eval import Matcher
from .task_features import reference,partitions
from .task_fit import scale

ARMS=("joint","separate","self","amplitude","lag","auto","magnitude")
POLICIES=("eight","selected")


def version():
    return {**code(),**{f:sha(Path(__file__).with_name(f))
                        for f in ("patch_lag.py","patch_curves.py","inner_model.py")}}


def shifts(z):
    """R and L samples on each axis. The endpoints will be masked by support."""
    x,y=z.unbind(2)
    return tuple(torch.stack([x.roll(v,-1),y.roll(v,-2)],2) for v in (-1,1))


def derivative(a,b,neighbors,mask):
    def dot(x):
        return (a.conj()*x).real
    pos,neg=map(dot,neighbors)
    return mask*(pos-neg)*.5,mask*(dot(b)-.5*(pos+neg))


def bank(ph,valid):
    if (ph.ndim!=7 or ph.shape[1]!=5 or ph.shape[3:]!=(2,2,5,5)
            or valid.shape!=(len(ph),1,5,5)):
        raise ValueError("Expected paired phase fields and valid crop mask")
    f,c=[torch.complex(z[:,:,:,0],z[:,:,:,1]) for z in (ph[:,0],ph[:,1])]
    out={k:torch.stack(encode(f,c,k),3) for k in ARMS[:4]}
    center=(f.real,f.imag,c.real,c.imag)
    nx,ny=shifts(f),shifts(c)
    v=valid.unsqueeze(2).expand(-1,-1,2,-1,-1)
    pos,neg=shifts(v)
    support=v*pos*neg
    support[:,:,0,:,(0,-1)]=0.
    support[:,:,1,(0,-1),:]=0.
    def dk(a,b,pair):
        return derivative(a,b,pair,support)
    out["lag"]=torch.stack((*center,*dk(f,c,ny),*dk(c,f,nx)),3)
    out["auto"]=torch.stack((*center,*dk(f,f,nx),*dk(c,c,ny)),3)
    u,w=f.abs(),c.abs()
    out["magnitude"]=torch.stack((*center,*dk(u,w,shifts(w)),*dk(w,u,shifts(u))),3)
    return out


class LagGate(nn.Module):
    def __init__(self,j):
        super().__init__()
        if j not in (0,1):
            raise ValueError("Expected P3 or P4")
        self.weight=nn.Parameter(torch.zeros(len(ARMS),(64<<j)//4,2,4,8))

    def forward(self,head,j,z,sz):
        block=head.adapters[j]
        core,norm,ph,valid,lock=unpack(z,j)
        a,n=len(ARMS),len(z)
        m=modulate(bank(ph,valid),self.weight,ARMS).flatten(0,1)
        ctx=core[2]
        changed=ctx*(1.+m)
        same=(ctx==changed).flatten(2).all(2).reshape(a,2,n).permute(0,2,1).repeat(1,1,2)
        count=1+2*a
        mask=repeat(valid,count)
        fixed=[repeat(x,count) if k!=2 else None for k,x in enumerate(core)]
        c=torch.cat((ctx[None],changed),0).flatten(0,1)
        y=local(block,fixed,[repeat(x,count) for x in norm],mask,c)
        logits=tower(head.cv2[j],y,mask).reshape(count,n,4,16)
        pair=logits[1:].reshape(a,2,n,4,16)
        mixed=torch.stack((pair[:,0,:,::2],pair[:,1,:,1::2]),3).flatten(2,3)
        d=bounded(logits[0],mixed,block.gamma.reshape(1,1,1,1),8<<j,sz,ARMS)
        return torch.where(lock,0.,d-torch.where(same,d.detach(),0.))

def train(head,j,z,e,fit,seed,stop):
    model=LagGate(j).to(z.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=1.e-3)
    state={}
    curve=[]
    history=[]
    for epoch in range(max(EPOCHS)+1):
        stop()
        if epoch:
            order=batch_order(len(fit),seed+epoch)
            for b,sub in enumerate(order):
                if not b%40:
                    stop()
                step=(epoch-1)*len(order)+b
                opt.param_groups[0]["lr"]=.006*min(1.,(step+1)/8.)*(.1+.45*(1.+np.cos(np.pi*step/(8*len(order)))))
                loc=torch.as_tensor(fit[sub],device=z.device)
                v=e[loc]
                opt.zero_grad(set_to_none=True)
                d=model(head,j,z[loc],v[:,8:12])
                loss=metrics(d,v)[:,:,0].mean(1)
                loss.sum().backward()
                with torch.no_grad():
                    for p in model.parameters():
                        norms=p.grad.flatten(1).norm(dim=1)
                        p.grad.mul_((1./norms.clamp_min(1.)).view(-1,1,1,1,1))
                opt.step()
        if epoch in EPOCHS:
            with torch.no_grad():
                raw=[]
                for start in range(0,len(z),BS):
                    v=e[start:start+BS]
                    d=model(head,j,z[start:start+BS],v[:,8:12])
                    raw.append(metrics(d,v).transpose(0,1))
                one=torch.cat(raw)
                if not torch.isfinite(one).all() or (not epoch and one[:,:,3].any()):
                    raise ValueError("Nonfinite curve or nonzero origin")
                curve.append(one.cpu().numpy())
                state[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                history.append(dict(epoch=epoch,norm=model.weight.flatten(1).norm(dim=1).tolist()))
    return np.stack(curve,1),state,history


def selected_state(states,epochs):
    if len(epochs)!=len(ARMS) or not set(epochs)<=set(EPOCHS[1:]):
        raise ValueError("Invalid checkpoint policy")
    return {"weight":torch.stack([states[e]["weight"][i] for i,e in enumerate(epochs)])}


@torch.inference_mode()
def infer(head,j,array,positions,sz,states,chosen,device,stop):
    model=LagGate(j).to(device).eval()
    outputs=[]
    for entry in (states[8],selected_state(states,chosen)):
        model.load_state_dict(entry,strict=True)
        values=[]
        for t in range(0,len(positions),BS):
            if not t%(40*BS):
                stop()
            z=torch.as_tensor(array[positions[t:t+BS]],device=device)
            size=torch.as_tensor(sz[t:t+BS],device=device,dtype=torch.float32)
            d=model(head,j,z,size)
            if not torch.isfinite(d).all() or (d[:,z[:,-1]!=0]!=0.).any() or (d.abs()>.02*size+1.e-6).any():
                raise ValueError("Unbounded held-out output")
            values.append(d.cpu().numpy())
        outputs.append(np.concatenate(values,1))
    return np.stack(outputs)


def run(a):
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    s=a.seed
    seed_all(s)
    data,target,folds,origin,anchor,_=source(a.cache,s)
    r,o=data["rows"],data["offsets"]
    _,keys,_=partitions(read_manifest()["train"])
    _,people=np.unique([k.split("_")[0] for k in keys],return_inverse=True)
    patient=np.repeat(people,np.diff(o))
    hits=Matcher(data).match(anchor)
    head=read_local(reference(s)[0]).eval().requires_grad_(False).to(device).model[-1]
    root=ROOT/"outputs/wrist39"/f"lag-fit-s{s}-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    def stop():
        if time.monotonic()-start>a.minutes*60 or (root/"STOP").exists():
            raise RuntimeError("Stopped at curve boundary")
    d=dict(args=vars(a),code=version(),cache=sha(a.cache/"completed.json"),
           arms=ARMS,policies=POLICIES,epochs=EPOCHS,seed=s,splits=SPLITS,folds={},metrics=["loss","mae","iou","pixels"])
    n=len(r)
    delta=np.zeros((len(POLICIES),len(ARMS),n,4),np.float32)
    seen=np.zeros(n,int)
    pair=[np.load(a.cache/f"p{j+3}.npy",mmap_mode="r",allow_pickle=False) for j in (0,1)]
    for k in range(4):
        stop()
        ix,v,group=evidence(r,folds,target,patient,origin,hits,k)
        curves=np.empty((len(ix),len(EPOCHS),len(ARMS),4),np.float32)
        checkpoints={}
        norms={}
        for j in (0,1):
            ids=selection(r,j)
            i=np.flatnonzero(r[ix,10]==j+3)
            pos=np.searchsorted(ids,ix[i])
            if not np.array_equal(ids[pos],ix[i]):
                raise ValueError("Different screening proposals")
            z=torch.as_tensor(pair[j][pos],device=device)
            e=torch.as_tensor(v[i],device=device,dtype=torch.float32)
            train_index=np.flatnonzero(group[i]==0)
            curves[i],checkpoints[j],norms[j]=train(head,j,z,e,train_index,39000+100*s+10*k,stop)
            print("fold",k,"P",j+3,"trained on",len(train_index),"sec",round(time.monotonic()-start,1),flush=True)
            del z,e
        means={}
        per={}
        for b,name in enumerate(SPLITS):
            take=group==b
            per[name]=grouped_summary(curves[take],patient[ix[take]])
            means[name]=per[name].mean(0).tolist()
        chosen=choose(per["select"][:,:,:,0])
        d["folds"][k]=dict(selection=chosen,means=means,norms=norms,
                     patients={name:len(t) for name,t in per.items()},samples=np.bincount(group).tolist())
        np.savez_compressed(root/f"curves-{k}.npz",**per)
        torch.save(checkpoints,root/f"gates-{k}.tmp")
        os.replace(root/f"gates-{k}.tmp",root/f"gates-{k}.pt")
        for j in (0,1):
            ids=selection(r,j)
            loc=np.flatnonzero(folds[ids]==k)
            pos=ids[loc]
            delta[:,:,pos]=infer(head,j,pair[j],loc,scale(r[pos,6:10]),checkpoints[j],chosen["epoch"],device,stop)
            seen[pos]+=1
        print("outer",k,"epochs",chosen["epoch"],"seconds",round(time.monotonic()-start,1),flush=True)
    active=np.isin(r[:,5],(2,7))&(r[:,10]<5)
    if not np.array_equal(seen,active.astype(int)) or delta[:,:,~active].any():
        raise ValueError("Incomplete lag coverage")
    np.savez_compressed(root/"oof.npz",delta=delta,folds=folds)
    d.update(peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start)
    record(root/"report.json",d)
    record(root/"completed.json",{p.name:sha(p) for p in root.iterdir() if p.is_file()})
    print("complete",s,"predictions",int(active.sum()),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--minutes",type=positive,default=20)
    a=p.parse_args()
    if not torch.cuda.is_available() or a.minutes>60 or a.seed not in range(3):
        p.error("Expected local CUDA, seed 0-2 and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a)
    except (KeyError,ValueError,IndexError,RuntimeError,TypeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
