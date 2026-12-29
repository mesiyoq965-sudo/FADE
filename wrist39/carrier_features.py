"""Signed channel quadratures of the actual V spectrum and matched branch readouts."""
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
from .phase_features import capture as capture_base,grid,sample,NORMAL,riesz
from .run import check,key_hash,new_run,parser,positive,record,setup
from .task_features import partitions,reference
from .task_study import dataset

NAMES=("input","fft","context","haar","geometry","prompt","pyramid","fusion","energy")
D=len(NAMES)
WIDTH=32


def capture(net):
    state,hooks=capture_base(net)
    def save(j,name):
        def keep(mod,args,out):
            state[j,name]=args[0] if name=="field" else out
        return keep
    for j,block in enumerate(net.model[-1].adapters):
        if block.link_logits is None or block.center_residual:
            raise ValueError("Expected bounded geometry adapters")
        for key,layer in (("qkv",block.freq.qkv),("field",block.freq.out),("wave",block.freq.wave),
                          ("geometry",block.geo),("pyramid",block.pyramid),("weights",block.fuse)):
            hooks.append(layer.register_forward_hook(save(j,key)))
    return state,hooks


def raw_filters(block,states,j):
    # Use the exact QKV activation. Unprompted and prompted FFT differ only by the first link.
    x,_,_=states[j]
    values=states[j,"qkv"]
    s=block.freq
    q,k,v=torch.fft.rfft2(values,norm="ortho").chunk(3,1)
    mask,temp=s.mask(x)
    corr=(q*k.conj()).real/((q.abs().square()+1.e-5)*(k.abs().square()+1.e-5)).sqrt()
    gain=(corr/temp).sigmoid()*mask
    unprompted=torch.fft.irfft2(v*gain,s=x.shape[-2:],norm="ortho")
    return values.chunk(3,1)[2],unprompted,states[j,"field"]-unprompted


def readouts(block,states,j):
    x,f,c=states[j]
    g,_=states[j,"geometry"]
    w=states[j,"weights"].softmax(1)
    combined=w[:,:1]*g+w[:,1:2]*f+w[:,2:]*c
    pyramid=.25*states[j,"pyramid"]
    y=combined+pyramid
    dist=(y-y.mean((2,3),keepdim=True)).square()
    energy=y*((.5+dist/(4*(dist.mean((2,3),keepdim=True)+1.e-5))).sigmoid()-.5)
    signals=(c,states[j,"wave"]-x,g-x,pyramid,combined-(g+f+c)/3.,energy)
    # Use the same V projection on all spatial measurements; do not mix P3/P4 channels.
    wv=block.freq.qkv.weight.chunk(3,0)[2]
    projected=F.conv2d(torch.cat(signals,0),wv).chunk(len(signals),0)
    raw,spectral,prompt=raw_filters(block,states,j)
    c,wave,geo,pyramid,fusion,energy=projected
    return torch.stack((raw,spectral,c,wave,geo,prompt,pyramid,fusion,energy),1)


def measure(maps,boxes,side=1024):
    # Signed even/odd responses before channel magnitude pooling.
    channels=maps.shape[0]//(3*D)
    if channels not in (16,32) or maps.shape[0]!=3*D*channels:
        raise ValueError("Wrong carrier dimensions")
    if not len(boxes):
        return maps.new_zeros(0,4,D,WIDTH,2)
    coords=grid(boxes,side)[0][:,:,4]
    v=sample(maps,coords).mean(2).reshape(len(boxes),4,D,channels,3)
    normal=maps.new_tensor(NORMAL)
    odd=(v[...,1:]*normal[None,:,None,None]).sum(-1)
    z=torch.stack([v[...,0],odd],-1)
    return F.pad(z,(0,0,0,WIDTH-channels))


def describe(net,states,parts):
    sizes=list(map(len,parts))
    points=torch.cat(parts)
    z=points.new_zeros(len(points),4,D,WIDTH,2)
    for j,block in enumerate(net.model[-1].adapters):
        fields=readouts(block,states,j)
        maps=riesz(fields.flatten(1,2)).flatten(1,2)
        start=0
        for i,row in enumerate(parts):
            ok=(row[:,10]==j+3)&((row[:,5]==2)|(row[:,5]==7))
            idx=torch.where(ok)[0]
            z[start+idx]=measure(maps[i],row[idx,6:10])
            start+=sizes[i]
    return z


@torch.inference_mode()
def extract(net,batches,folder,source,split,device,deadline):
    data=dataset(source,split)
    rows,off=data["rows"],data["offsets"]
    start=0
    saved=np.empty((len(rows),4,D,WIDTH,2),np.float16)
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
            saved[off[start]:off[end]]=describe(net,states,parts).half().cpu().numpy()
            if not matched:
                raise ValueError("Anchor, score or geometry mismatch")
            start=end
            if not step or not (step+1)%200:
                print(split,start,flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    out=saved
    if start+1!=len(off) or out.shape!=(len(rows),4,D,WIDTH,2) or not np.isfinite(out).all():
        raise ValueError("Invalid profile archive")
    path=folder/(split+".npz")
    np.savez(path,carriers=out,offsets=off,identity=rows[:,:12])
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
        folder=new_run("carrier-features",a,val)
        state={}
        for split,batches in (("train",train),("val",val)):
            state[split]=extract(net,batches,folder,a.features,split,device,deadline)
            record(folder/"progress.json",state)
        record(folder/"completed.json",state)
    except (OSError,ValueError,RuntimeError,IndexError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
