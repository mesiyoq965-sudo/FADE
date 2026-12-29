"""Measure branch scale and cross-link influence on frozen three-scale checkpoints."""
import argparse
import hashlib
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .blocks import pixel_grid,rms
from .data import ROOT,WristData,loader,read_manifest
from .localize import read_local
from .model import _load
from .run import key_hash,positive,record


def norm(x):
    return x.flatten(1).norm(dim=1)


def ratio(x,y):
    return norm(x)/norm(y).clamp_min(1e-12)


def cosine(a,b):
    return (a*b).flatten(1).sum(1)/(norm(a)*norm(b)).clamp_min(1e-12)


def measure(m,x):
    grid=pixel_grid(x)
    geo,p=m.geo(x,grid)
    a,b=m.link_logits.tanh().unbind()
    t=m.freq.mix.sigmoid()
    f=m.freq.fourier(x,p,.25*a)
    f0=m.freq.fourier(x,None,.25*a)
    w=m.freq.wave(x)
    z=t*f+(1-t)*w
    c=m.ctx(x,z,grid,.5*b)
    c0=m.ctx(x,None,grid,.5*b)
    coeff=F.conv2d(x,m.freq.wave.bank,stride=2,groups=x.shape[1])
    power=coeff.square().reshape(len(x),x.shape[1],4,-1).sum((1,3))
    diff=F.conv2d(w-x,m.freq.wave.bank,stride=2,groups=x.shape[1])
    change=diff.square().reshape(len(x),x.shape[1],4,-1).sum((1,3))
    q,k,_=torch.fft.rfft2(m.freq.qkv(x),norm="ortho").chunk(3,1)
    small=((q.abs().square()<1e-5)|(k.abs().square()<1e-5)).float()
    signal=rms(z,(1,))
    ref=rms(x,(1,))
    centered_signal=signal-signal.mean((2,3),keepdim=True)
    centered_ref=ref-ref.mean((2,3),keepdim=True)
    return dict(fft_to_haar=ratio(t*f,(1-t)*w),fft_to_input=ratio(f,x),
                fft_dc_fraction=ratio(f.mean((2,3),keepdim=True).expand_as(f),f).square(),
                wave_to_input_cosine=cosine(w,x),wave_ll_power=power[:,0]/power.sum(1).clamp_min(1e-12),
                wave_ll_change=change[:,0]/change.sum(1).clamp_min(1e-12),
                weak_qk_fraction=small.flatten(1).mean(1),
                geo_change=ratio(geo-x,x),g_to_f_effect=ratio(f-f0,f0),
                g_to_mix_effect=ratio(t*(f-f0),z),f_to_c_effect=ratio(c-c0,c0),
                freq_to_input_cosine=cosine(z,x),hint_input_cosine=cosine(signal,ref),
                centered_energy_cosine=cosine(centered_signal,centered_ref))


@torch.inference_mode()
def inspect(net,batches):
    head=net.model[-1]
    rows={"P3":{},"P4":{}}
    def capture(module,args,out):
        for name,m,x in zip(rows,head.adapters,args[0][:2]):
            for k,v in measure(m,x).items():
                if not torch.isfinite(v).all():
                    raise ValueError("Invalid probe value")
                rows[name].setdefault(k,[]).extend(v.tolist())
    hook=head.register_forward_hook(capture)
    try:
        for batch in batches:
            net(batch["img"].float()/255.)
    finally:
        hook.remove()
    if any(not row or any(len(v)!=len(batches.dataset) for v in row.values()) for row in rows.values()):
        raise ValueError("Incomplete feature capture")
    return dict(medians={name:{k:statistics.median(v) for k,v in d.items()} for name,d in rows.items()},
                raw=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--weights",type=Path,nargs="+",required=True)
    p.add_argument("--images",type=positive,default=32)
    a=p.parse_args()
    if a.images>128 or len(a.weights)>12:
        p.error("Use 1-128 training images and at most 12 checkpoints")
    try:
        torch.set_num_threads(3)
        ds=WristData("train",read_manifest(),1024,2,a.images,augment=False)
        result=dict(device="cpu",split="train",images=a.images,keys=key_hash(ds.keys),runs={})
        for path in a.weights:
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in result["runs"]:
                raise ValueError("Repeated checkpoint")
            if _load(path).get("format")=="wrist39-signal-v1":
                from .signal_study import load_signal
                model=load_signal(path)
            else:
                model=read_local(path)
            if getattr(model.model[-1].adapters[0].freq,"arm",None) in ("no_fft","no_haar"):
                raise ValueError("Use models with both branches to measure branch ratios")
            val=inspect(model,loader(ds,2,0))
            result["runs"][sha]=dict(path=str(path),**val)
            print(path,val["medians"],flush=True)
        dest=ROOT/"outputs/wrist39"/f"signal-probe-{time.time_ns()}.json"
        record(dest,result)
        print(dest)
    except (KeyError,OSError,RuntimeError,ValueError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
