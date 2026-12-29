"""Controlled corrections to the original geometry, spectrum and context paths."""
import time

import torch
from torch.nn import functional as F

from .balance import census
from .blocks import Geometry, Haar, Spectral, Context, _frequencies, rms, resample
from .data import WristData
from .localize import make_model, train_one
from .run import parser, check, positive, setup

MODES=("corrected","old_geometry","old_haar","old_mask","old_gain","old_context")


class GatedGeometry(Geometry):
    def forward(self,x,grid):
        flow,gate=self.offsets(x)
        # First spatial moment of (1-gate) at the origin and gate at flow.
        e=(flow*gate).square().sum(1,keepdim=True)
        prompt=e/(e+e.mean((2,3),keepdim=True)+1e-4)
        return x+gate*(resample(x,flow,grid)-x),prompt


class SlidingHaar(Haar):
    def forward(self,x,neutral=False):
        # Four overlapping windows per pixel, including the boundary.
        z=F.pad(x,(1,1,1,1),mode="replicate")
        c=F.conv2d(z,self.bank,groups=x.size(1))
        if not neutral:
            gains=1+.5*self.gate(rms(c).log1p()).tanh()
            c=c*gains
            if self.collect:
                self.gains=gains.detach().reshape(-1,4).mean(0)
        return F.conv_transpose2d(c,self.bank,groups=x.size(1))[...,1:-1,1:-1]*.25


def axial_basis(axes,cos2,sin2):
    # Bounded first three axial harmonics. DC and ambiguous Nyquist signs stay neutral.
    d=axes[0,:,None,None]*cos2+axes[1,:,None,None]*sin2
    r2=cos2.square()+sin2.square()
    return (d+.5*(2*d.square()-r2)+.25*(4*d.pow(3)-3*r2*d))/1.75


def multiplicity(x):
    width=x.shape[-1]
    k=torch.arange(width//2+1,device=x.device)
    return 1.+((k>0)&(2*k!=width)).float()


def redistribute(signal,unit,strength,weight):
    # Explicit signal-energy normalization. The floors keep flat regions finite.
    power=signal.abs().square()*weight
    total=power.sum((2,3),keepdim=True).clamp_min(1e-12)
    mu=(unit*power).sum((2,3),keepdim=True)/total
    gain=1+strength*(unit-mu)
    after=(gain.square()*power).sum((2,3),keepdim=True).clamp_min(1e-12)
    corrected=signal*gain*(total/after).sqrt()
    return torch.where(weight>0,corrected,signal)


class AxialSpectrum(Spectral):
    def __init__(self,c,mode):
        super().__init__(c)
        self.mode=mode
        if mode!="old_haar":
            self.wave=SlidingHaar(c)

    def mask(self,x):
        if self.mode=="old_mask":
            return super().mask(x)
        r,cs,sn=_frequencies(*x.shape[-2:],x.device)
        params=self.bands(x)
        center,width,temp=params[:,:3].sigmoid().chunk(3,1)
        center,width,temp=.02+.58*center,.04+.36*width,.3+1.2*temp
        basis=axial_basis(self.axes,cs,sn)
        # DC-only descriptors cannot tell a horizontal grating from a vertical one.
        mean=x.mean(1,keepdim=True)
        power=torch.fft.rfft2(mean, norm="ortho").abs().square()*multiplicity(x)*(r>0)
        desc=(power*basis).sum((2,3))/power.sum((2,3)).clamp_min(1e-6)
        w=(params[:,3:,0,0]+desc).softmax(1)
        angular=1+.75*(w[:,:,None,None]*basis).sum(1,keepdim=True)
        radial=(-.5*((r-center)/width).square()).exp()
        if self.collect:
            self.stats=torch.cat((center,width,temp),1).detach().mean((0,2,3))
            self.angular_weights=w.detach().mean(0)
        return (.1+.9*radial)*angular,temp

    def fourier(self,x,prompt,strength=None):
        if self.mode=="old_gain":
            return super().fourier(x,prompt,strength)
        shape=x.shape[-2:]
        q,k,v=torch.fft.rfft2(self.qkv(x),norm="ortho").chunk(3,1)
        mask,temp=self.mask(x)
        corr=(q*k.conj()).real/((q.abs().square()+1e-5)*(k.abs().square()+1e-5)).sqrt()
        z=v*((corr/temp).sigmoid()*mask)
        if prompt is not None:
            hint=prompt.detach()
            mag=torch.fft.rfft2(hint-hint.mean((2,3),keepdim=True),norm="ortho").abs()
            weight=multiplicity(x)*(_frequencies(*shape,x.device)[0]>0)
            avg=(mag*weight).sum((2,3),keepdim=True)/max(1,shape[0]*shape[1]-1)
            z=redistribute(z,mag/(mag+avg+1e-5),strength,weight)
        y=torch.fft.irfft2(z,s=shape,norm="ortho")
        if prompt is not None:
            y=redistribute(y,hint,strength,torch.ones_like(hint))
        return self.out(y)


def innovation(x,freq):
    # Remove the part already predicted by the input at this spatial position.
    dot=(x*freq).sum(1,keepdim=True)
    return freq-x*dot/x.square().sum(1,keepdim=True).clamp_min(1e-8)


class ComplementContext(Context):
    def forward(self,x,freq,grid,strength=None):
        hint=None if freq is None else innovation(x.detach(),freq.detach())
        return super().forward(x,hint,grid,strength)


def make_refined(tail,mode="corrected",init=True):
    if mode not in MODES:
        raise ValueError("Unknown component revision")
    net,info=make_model(tail,"full",init)
    for block,c in zip(net.model[-1].adapters,(64,128)):
        # Transfer exactly the same tensors as the earlier box-only experiment.
        for key,module in (("geo",GatedGeometry(c) if mode!="old_geometry" else Geometry(c)),
                           ("freq",AxialSpectrum(c,mode)),
                           ("ctx",ComplementContext(c) if mode!="old_context" else Context(c))):
            module.load_state_dict(getattr(block,key).state_dict(),strict=True)
            setattr(block,key,module)
    return net.eval(),info


def main():
    p=parser(__doc__)
    p.add_argument("--mode",choices=MODES,default="corrected")
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--minutes",type=positive,default=45)
    p.add_argument("--train-limit",type=positive,default=2048)
    a=check(p,p.parse_args())
    seeds=a.seeds or [a.seed]
    if len(set(seeds))!=len(seeds) or not all(0<=s<2**32 for s in seeds) or a.minutes>120:
        p.error("Use distinct unsigned 32-bit seeds and at most 120 minutes")
    try:
        deadline=time.monotonic()+a.minutes*60
        manifest,val,device,amp=setup(a)
        ds=WristData("train",manifest,a.size,a.batch,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,a.size,a.batch,augment=False))
        for s in seeds:
            a.seed=s
            train_one(a,ds,val,device,amp,stats,factory=make_refined,prefix="refine",deadline=deadline)
    except (OSError,RuntimeError,ValueError,FloatingPointError,KeyError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
