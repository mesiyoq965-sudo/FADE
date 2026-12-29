"""Same-pass local anchor votes and matched, two-position complex phase transport."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.utils.ops import xywh2xyxy

from .compare import read
from .data import WristData
from .localize import read_local
from .module_report import sha
from .phase_features import grid,sample,NORMAL,riesz
from .carrier_features import capture
from .run import check,key_hash,new_run,parser,positive,record,setup
from .task_features import partitions,reference
from .task_study import dataset

K=8
OFF=(-1.,-.5,.5,1.)
# geometry (7), branch increments (6), joint, independent, raw, magnitudes (4 each)
D=29
SUPPORT=K+len(OFF)


def neighbors(rows,decoded,raw,j):
    """8 best distinct same-class neighbors from the local 5x5 cells on P3 or P4."""
    h=128>>j
    base=0 if j==0 else 128**2
    stride=8<<j
    idx=rows[:,11].long()-base
    offset=torch.arange(-2,3,device=idx.device)
    dy,dx=torch.meshgrid(offset,offset,indexing="ij")
    x=idx[:,None]%h+dx.flatten()
    y=idx[:,None]//h+dy.flatten()
    loc=x+y*h
    ok=(x>=0)&(x<h)&(y>=0)&(y<h)&(loc!=idx[:,None])
    ids=loc.clamp(0,h*h-1)
    values=decoded[ids+base]
    score=values.gather(2,(4+rows[:,5].long())[:,None,None].expand(-1,25,1)).squeeze(-1)
    box=xywh2xyxy(values[...,:4])
    a,b=box[...,:2],box[...,2:]
    r=rows[:,None,6:10]
    lo,hi=r[...,:2],r[...,2:]
    overlap=(torch.minimum(hi,b)-torch.maximum(lo,a)).clamp(min=0).prod(-1)
    iou=overlap/((b-a).prod(-1)+(hi-lo).prod(-1)-overlap).clamp(min=1.e-8)
    ok=ok&(iou>=.5)&(score>=.001)
    weight=torch.where(ok,score*iou,0.)
    ix=weight.argsort(dim=-1,descending=True,stable=True)[:,:K]
    n=torch.arange(len(rows),device=idx.device)[:,None]
    valid=ok[n,ix]
    logits=raw[:64].flatten(1).T[ids[n,ix]].float().unflatten(-1,(4,16))
    p=logits.softmax(-1)
    bins=torch.arange(16,device=rows.device,dtype=rows.dtype)
    m=(p*bins).sum(-1,keepdim=True).floor()
    spread=(p*(bins-m)*(bins-m-1.)).sum(-1).clamp_min(0).sqrt()
    normal=rows.new_tensor(NORMAL)
    sign=normal.sum(-1)
    diff=(box[n,ix]-r)*sign
    local=diff/stride
    size=(hi-lo).clamp_min(1.).repeat(1,1,2)
    grid_delta=torch.stack((dx.flatten()[ix],dy.flatten()[ix]),-1).float()
    proj=(grid_delta[:,:,None]*normal).sum(-1)
    tang=(grid_delta[:,:,None]*normal.flip(-1)).sum(-1)
    z=torch.stack((diff/size,local,spread,score[n,ix,None].expand_as(diff),
                iou[n,ix,None].expand_as(diff),proj,tang.abs()),-1)
    return torch.where(valid[:,:,None,None],z,0.).transpose(1,2)


def transport(z):
    """[proposal,side,position,tangent,branch,channel] -> signed local phase increments."""
    q=z/torch.sqrt(z.real.square()+z.imag.square()+.04)
    inc=q[:,:,1:]*q[:,:,:1].conj()
    v,f,c=inc.unbind(-2)
    def pool(a):
        return a.mean((-1,-2))
    def cols(a):
        u=pool(a)
        return (u.real,u.imag)
    ma,mb=f.abs(),c.abs()
    return torch.stack((*cols(v),*cols(f),*cols(c),*cols(f*c.conj()),*cols(f*c),
            *cols(f*f),*cols(c*c),*cols(v*c.conj()),*cols(v*c),
            pool(ma*mb),pool(ma.square()*mb),pool(ma*mb.square()),pool((ma*mb).square())),-1)


def sample_phase(maps,boxes,motion,stride):
    coords=grid(boxes)[0][:,:,4]
    normal=maps.new_tensor(NORMAL)
    d=torch.cat((motion.new_zeros(len(boxes),4,1),motion),2)
    g=coords[:,:,None]+(stride*2./1024)*d[...,None,None]*normal[None,:,None,None,:]
    a=sample(maps,g).reshape(*g.shape[:-1],3,-1,3)
    even=a[...,0]
    odd=(a[...,1:]*normal[None,:,None,None,None,None,:]).sum(-1)
    return transport(torch.complex(even,odd))


def describe(net,states,parts,tuned,raw):
    sizes=list(map(len,parts))
    all_rows=tuned.new_zeros(sum(sizes),4,SUPPORT,D,dtype=torch.float32)
    for j,block in enumerate(net.model[-1].adapters):
        x,_,c=states[j]
        # All three branches are expressed in the very same V channel basis.
        v=states[j,"qkv"].chunk(3,1)[2]
        f=states[j,"field"]
        w=block.freq.qkv.weight.chunk(3,0)[2]
        maps=riesz(torch.cat((v,f,F.conv2d(c,w)),1)).flatten(1,2)
        start=0
        for i,row in enumerate(parts):
            use=(row[:,10]==3+j)&((row[:,5]==2)|(row[:,5]==7))
            ids=torch.where(use)[0]
            for b in range(0,len(ids),24):
                k=ids[b:b+24]
                r=row[k]
                other=neighbors(r,tuned[i].T.float(),raw[j][i],j)
                d=torch.cat([other[...,1],r.new_tensor(OFF).expand(len(k),4,-1)],2)
                phase=sample_phase(maps[i],r[:,6:10],d,8<<j)
                all_rows[start+k,:,:K,:7]=other
                all_rows[start+k,:,:,7:]=phase
            start+=len(row)
    # Invalid candidates are all-zero. Known shifts are diagnostics, never regressors.
    active=all_rows[:,:,:K,3]>0
    all_rows[:,:,:K]*=active[...,None]
    return all_rows


@torch.inference_mode()
def extract(net,batches,folder,source,split,device,deadline):
    data=dataset(source,split)
    rows,off=data["rows"],data["offsets"]
    start=0
    saved=np.empty((len(rows),4,SUPPORT,D),np.float16)
    head=net.model[-1]
    states,hooks=capture(net)
    try:
        for step,batch in enumerate(batches):
            if time.monotonic()>deadline or (folder/"STOP").exists():
                raise RuntimeError("Interrupted before next batch")
            states.clear()
            x=batch["img"].to(device,non_blocking=True).float()/255.
            with torch.autocast(device.type):
                tuned,raw=net(x)
                orig=head._inference([torch.cat([states["box",j],v[:,64:]],1) for j,v in enumerate(raw)])
            end=start+len(x)
            points=torch.as_tensor(rows[off[start]:off[end],:12],device=device)
            parts=points.split(np.diff(off[start:end+1]).tolist())
            ids=[u[:,11].long() for u in parts]
            def gather(y):
                return torch.cat([v.T[i] for v,i in zip(y,ids,strict=True)]).float()
            z=gather(orig)
            b=xywh2xyxy(gather(tuned)[:,:4])
            keep=(points[:,10]<5)&((points[:,5]==2)|(points[:,5]==7))
            matched=((xywh2xyxy(z[:,:4])==points[:,:4]).all() &
                     (z.gather(1,4+points[:,5:6].long())==points[:,4:5]).all() &
                     ((b==points[:,6:10])|~keep[:,None]).all())
            saved[off[start]:off[end]]=describe(net,states,parts,tuned,raw).half().cpu().numpy()
            if not matched:
                raise ValueError("Anchor, score or geometry mismatch")
            start=end
            if not step or not (step+1)%200:
                print(split,start,flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    out=saved
    if start+1!=len(off) or out.shape!=(len(rows),4,SUPPORT,D) or not np.isfinite(out).all():
        raise ValueError("Invalid profile archive")
    path=folder/(split+".npz")
    np.savez(path,vectors=out,offsets=off,identity=rows[:,:12])
    print("saved",split,start,len(rows),flush=True)
    return dict(images=start,digest=sha(path),source=sha(source/(split+".npz")))


def main():
    p=parser(__doc__)
    p.add_argument("--features",required=True,type=Path)
    p.add_argument("--minutes",default=45,type=positive)
    a=check(p,p.parse_args())
    if (a.seed not in range(3) or a.batch!=4 or a.size!=1024 or a.fp32 or a.val_limit or
            a.minutes>60 or a.device!="cuda"):
        p.error("Expected seed 0/1/2, full 1024 CUDA AMP, batch 4 and <=60 minutes")
    try:
        deadline=time.monotonic()+60*a.minutes
        manifest,val,device,_=setup(a)
        path,digest=reference(a.seed)
        original,keys,_=partitions(manifest["train"])
        meta=read(a.features,"input.json")
        if (key_hash(original)!=digest or meta["sha256"]!=sha(path) or meta["train"]!=key_hash(keys)
                or read(a.features,"run.json")["val_keys_sha256"]!=key_hash(val.dataset.keys)):
            raise ValueError("Source checkpoint or patient split mismatch")
        ds=WristData("train",manifest,1024,4,augment=False)
        index={k:i for i,k in enumerate(ds.keys)}
        train=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[index[k] for k in keys]),
                batch_size=4,num_workers=a.workers,pin_memory=True,collate_fn=ds.collate_fn)
        net=read_local(path).to(device).eval()
        folder=new_run("transport-features",a,val)
        state={}
        for split,batches in (("train",train),("val",val)):
            state[split]=extract(net,batches,folder,a.features,split,device,deadline)
            record(folder/"progress.json",state)
        record(folder/"completed.json",state)
    except (OSError,ValueError,RuntimeError,IndexError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
