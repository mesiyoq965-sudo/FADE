"""CPU, fixed-weight measurements of component behavior on training features."""
import argparse
import hashlib
import statistics
import time
from pathlib import Path

import torch

from .blocks import Haar, _frequencies, pixel_grid
from .data import ROOT, WristData, loader, read_manifest
from .localize import read_local
from .refine import AxialSpectrum, innovation, multiplicity, redistribute
from .run import key_hash, positive, record


def ratio(a,b):
    return a.flatten(1).sum(1)/b.flatten(1).sum(1).clamp_min(1e-12)


def measure(m,x,old):
    flow,gate=m.geo.offsets(x)
    _,p=m.geo(x,pixel_grid(x))
    e=flow.square().sum(1,keepdim=True)
    old_p=e/(e+e.mean((2,3),keepdim=True)+1e-4)
    ans={"prompt_mae":(p-old_p).abs().flatten(1).mean(1)}
    for label,layer in (("stride2",old),("sliding",m.freq.wave)):
        y=layer(x)
        shifted=layer(x.roll(1,-1)).roll(-1,-1)
        ans[label+"_relative_shift_error"]=ratio((y-shifted)[...,2:-2,2:-2].square(),
                                                 y[...,2:-2,2:-2].square()).sqrt()
    a,b=m.link_logits.tanh().unbind()
    freq=m.freq(x,p,.25*a)
    r=innovation(x,freq)
    ans["collinear_energy_fraction"]=ratio((freq-r).square(),freq.square())
    ans["remaining_cosine_abs"]=((x*r).sum(1).abs()/
        (x.norm(dim=1)*r.norm(dim=1)).clamp_min(1e-8)).flatten(1).mean(1)
    q,k,v=torch.fft.rfft2(m.freq.qkv(x),norm="ortho").chunk(3,1)
    mask,temp=m.freq.mask(x)
    corr=(q*k.conj()).real/((q.abs().square()+1e-5)*(k.abs().square()+1e-5)).sqrt()
    z=v*((corr/temp).sigmoid()*mask)
    mag=torch.fft.rfft2(p-p.mean((2,3),keepdim=True),norm="ortho").abs()
    active=(_frequencies(*x.shape[-2:],x.device)[0]>0).float()
    weight=multiplicity(x)*active
    unit=mag/(mag+mag.mean((2,3),keepdim=True)+1e-5)
    mu=(unit*active).sum((2,3),keepdim=True)/active.sum()
    original=z*(1+.25*a*(unit-mu)*active)
    avg=(mag*weight).sum((2,3),keepdim=True)/weight.sum()
    changed=redistribute(z,mag/(mag+avg+1e-5),.25*a,weight)
    power=(z.abs().square()*weight).sum((2,3))
    for label,t in (("centered",original),("corrected",changed)):
        after=(t.abs().square()*weight).sum((2,3))
        ans[label+"_relative_ac_energy_error"]=((power-after).abs()/power.clamp_min(1e-12)).mean(1)
    return ans


@torch.inference_mode()
def probe(path,n):
    torch.set_num_threads(3)
    net=read_local(path)
    head=net.model[-1]
    if not all(isinstance(m.freq,AxialSpectrum) and m.freq.mode=="corrected" for m in head.adapters):
        raise ValueError("Expected the corrected adapter")
    data=WristData("train",read_manifest(),1024,2,n,augment=False)
    results={"P3":{},"P4":{}}
    old=[Haar(c) for c in (64,128)]
    for wave,m in zip(old,head.adapters):
        wave.load_state_dict(m.freq.wave.state_dict())
    def capture(module,args,output):
        for key,m,x,w in zip(results,head.adapters,args[0][:2],old):
            for name,t in measure(m,x,w).items():
                if not torch.isfinite(t).all():
                    raise ValueError("Nonfinite probe result")
                results[key].setdefault(name,[]).extend(t.tolist())
    hook=head.register_forward_hook(capture)
    try:
        for batch in loader(data,2,0):
            net(batch["img"].float()/255.)
    finally:
        hook.remove()
    if any(len(d)!=7 or any(len(v)!=n for v in d.values()) for d in results.values()):
        raise ValueError("Incomplete measurements")
    summary={k:{j:statistics.median(v) for j,v in d.items()} for k,d in results.items()}
    return dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                images=n,keys_sha256=key_hash(data.keys),split="train",precision="CPU FP32",
                median=summary,raw=results)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--images",type=positive,default=32)
    a=p.parse_args()
    if a.images>256:
        p.error("Use at most 256 images for this CPU probe")
    try:
        result=probe(a.weights,a.images)
        out=ROOT/"outputs/wrist39"/f"module-probe-{time.time_ns()}.json"
        record(out,result)
        print(out)
        print(result["median"])
    except (ValueError,RuntimeError,OSError,KeyError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
