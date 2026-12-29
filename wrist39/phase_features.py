"""Read normal profiles of image edges and local spectral/context phase at locked proposals."""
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
from .run import check,key_hash,new_run,parser,positive,record,setup
from .task_features import partitions,reference,TAIL
from .task_study import dataset

BINS=9
ALONG=13
D=16
NORMAL=((-1.,0.),(0.,-1.),(1.,0.),(0.,1.))


def riesz(z):
    """Even and two odd components. Eliminate each ambiguous Nyquist axis."""
    h,w=z.shape[-2:]
    fy=torch.fft.fftfreq(h,device=z.device)[:,None]
    fx=torch.fft.rfftfreq(w,device=z.device)[None,:]
    r=(fx.square()+fy.square()).sqrt()
    band=(r/.18)*(-.5*(r/.18).square()).exp()
    kernel=torch.stack([band,(-1j*fx/r.clamp_min(1.e-6)*band).masked_fill(fx==.5,0),
                             (-1j*fy/r.clamp_min(1.e-6)*band).masked_fill(fy.abs()==.5,0)])
    spectrum=torch.fft.rfft2(z-z.mean((-2,-1),keepdim=True))
    t=torch.fft.irfft2(spectrum.unsqueeze(-3)*kernel,s=(h,w))
    scale=t.square().sum(-3,keepdim=True).mean((-2,-1),keepdim=True)
    return t/(scale+1.e-10).sqrt()


def fields(x,f,c):
    # Spatial phase of branch RMS envelopes, not the phase of a raw radiograph.
    z=torch.stack([v.float().square().mean(1).sqrt() for v in (x,f,c)],1)
    return riesz(z).flatten(1,2)


def grid(boxes,side=1024):
    n=boxes.new_tensor(NORMAL)
    t=n.abs().flip(-1)
    lengths=(boxes[:,2:]-boxes[:,:2]).clamp_min(1)[:,None]
    mid=.5*(boxes[:,:2]+boxes[:,2:])[:,None]+.5*lengths*n
    tang=torch.linspace(-.44,.44,ALONG,device=boxes.device)
    edge=mid[:,:,None]+t[None,:,None]*lengths[:,:,None]*tang[None,None,:,None]
    step=(lengths*n.abs()).sum(-1).mul(.035).clamp_min(1.)
    off=torch.arange(-4,5,device=boxes.device)
    coords=edge[:,:,None]+n[None,:,None,None]*(step[:,:,None,None,None]*off[None,None,:,None,None])
    # Local derivative at +/- 1 px. Two interior and two exterior samples farther out.
    shifts=torch.stack([-torch.ones_like(step),torch.ones_like(step),-1.5*step,-3*step,1.5*step,3*step],-1)
    sides=coords[:,:,:,:,None]+shifts[:,:,None,None,:,None]*n[None,:,None,None,None]
    return coords*(2./side)-1,sides*(2./side)-1


def sample(im,g):
    n=len(g)
    if not n:
        return im.new_empty((*g.shape[:-1],len(im)))
    v=F.grid_sample(im[None],g.reshape(1,n,-1,2),align_corners=False,padding_mode="border")
    return v[0].permute(1,2,0).reshape(*g.shape[:-1],len(im))


def edges(v):
    grad=(v[...,1]-v[...,0])*.5
    contrast=(v[...,2]+v[...,3]-v[...,4]-v[...,5])*.5
    return torch.stack([z for a in (grad,contrast) for z in
                        (a.mean(-1),a.abs().mean(-1),a.abs().amax(-1))],-1)


def relative(v):
    n=v.new_tensor(NORMAL)
    a=v.unflatten(-1,(3,3))
    e=a[...,0]
    o=(a[...,1:]*n[None,:,None,None,None,:]).sum(-1)
    norm=(e.square()+o.square()+.04).sqrt()
    x,f,c=(e/norm).unbind(-1)
    u,g,d=(o/norm).unbind(-1)
    # Real and imaginary parts of F * conjugate(C) and a capacity-matched X * conjugate(C).
    return torch.stack([f,g,c,d,f*c+g*d,g*c-f*d,x,u,x*c+u*d,u*c-x*d],-1).mean(-2)


def describe(images,states,parts):
    maps=[fields(*states[j]) for j in (0,1)]
    gray=images.mean(1,keepdim=True)
    result=[]
    for i,row in enumerate(parts):
        core,sides=grid(row[:,6:10])
        gc=edges(sample(gray[i],sides).squeeze(-1))
        vals=[sample(m[i],core) for m in maps]
        phase=relative(torch.where((row[:,10]==3)[:,None,None,None,None],*vals))
        active=((row[:,5]==2)|(row[:,5]==7))&(row[:,10]<5)
        result.append(torch.cat([gc,phase],-1)*active[:,None,None,None])
    return torch.cat(result)


def capture(net):
    head=net.model[-1]
    if (net.training or not head.protect or tuple(head.tail.tolist())!=TAIL or
            any(not a.use_geo or a.use_context for a in head.adapters)):
        raise ValueError("Expected frozen protected first link")
    states={}
    def save(j,what):
        def hook(m,args,out):
            if what=="freq":
                states[j]=out
            elif what=="ctx":
                states[j]=(args[0],states[j],out)
            else:
                states.setdefault(("box",j),out)
        return hook
    hooks=[layer.register_forward_hook(save(j,"box")) for j,layer in enumerate(head.cv2)]
    for j,block in enumerate(head.adapters):
        hooks.extend([block.freq.register_forward_hook(save(j,"freq")),
                      block.ctx.register_forward_hook(save(j,"ctx"))])
    return states,hooks


@torch.inference_mode()
def extract(net,batches,folder,source,split,device,deadline):
    data=dataset(source,split)
    rows,off=data["rows"],data["offsets"]
    start=0
    saved=[]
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
            saved.append(describe(x,states,parts).cpu())
            if not matched:
                raise ValueError("Anchor, score or geometry mismatch")
            start=end
            if not step or not (step+1)%200:
                print(split,start,flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    out=torch.cat(saved).numpy()
    if start+1!=len(off) or out.shape!=(len(rows),4,BINS,D) or not np.isfinite(out).all():
        raise ValueError("Invalid profile archive")
    path=folder/(split+".npz")
    np.savez(path,profiles=out,offsets=off,identity=rows[:,:12])
    print("saved",split,start,len(rows),flush=True)
    return dict(images=start,digest=sha(path),source=sha(source/(split+".npz")))


def main():
    p=parser(__doc__)
    p.add_argument("--features",required=True,type=Path)
    p.add_argument("--minutes",default=40,type=positive)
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
        folder=new_run("phase-features",a,val)
        state={}
        for split,batches in (("train",train),("val",val)):
            state[split]=extract(net,batches,folder,a.features,split,device,deadline)
            record(folder/"progress.json",state)
        record(folder/"completed.json",state)
    except (OSError,ValueError,RuntimeError,IndexError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
