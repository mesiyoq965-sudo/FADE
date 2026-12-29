"""One-factor spectral alternatives on the existing protected P3/P4 box adapter."""
import time

import torch
from torch import nn
from torch.nn import functional as F

from .balance import census
from .blocks import Context, Geometry, Haar, Spectral, resample, rms
from .data import WristData
from .localize import make_model, train_one
from .model import _load
from .run import parser,check,positive,setup,new_run,record

ARMS=("fft","haar","g2f","f2c","no_fft","no_haar")
DIMS=(2,3)


def detail(x):
    return x-F.avg_pool2d(x,3,1,1,count_include_pad=False)


def calibrated_ac(x,y):
    # Zero DC and bound each output channel's AC norm by half the input AC norm.
    a=x-x.mean(DIMS,keepdim=True)
    b=y-y.mean(DIMS,keepdim=True)
    px=a.square().mean(DIMS,keepdim=True)
    py=b.square().mean(DIMS,keepdim=True)
    return b*(3*px/((px+1e-8)*(px+36*py+1e-8)).sqrt())


class DetailHaar(Haar):
    """Keep each LL coefficient exactly. Learn only relative detail gains."""
    def forward(self,x,neutral=False):
        b,c,h,w=x.shape
        z=F.pad(x,(0,w%2,0,h%2),mode="replicate")
        coeff=F.conv2d(z,self.bank,stride=2,groups=c)
        if not neutral:
            logits=self.gate(rms(coeff).log1p()).reshape(b,c,4,1,1)
            diff=logits-logits[:,:,:1]
            power=coeff.square()
            trust=power/(power+power.mean(DIMS,keepdim=True)+1e-6)
            gain=1+.5*diff.tanh().reshape(b,4*c,1,1)*trust
            if self.collect:
                self.gains=gain.detach().reshape(b,c,4,-1).mean((0,1,3))
            coeff=coeff*gain
        return F.conv_transpose2d(coeff,self.bank,stride=2,groups=c)[...,:h,:w]


class ResponseGeometry(Geometry):
    """Gate by the actual sampled response, including its interpolation and gate."""
    def forward(self,x,grid):
        flow,gate=self.offsets(x)
        change=gate*(resample(x,flow,grid)-x)
        e=change.square().mean(1,keepdim=True)
        ref=x.square().mean(1,keepdim=True)
        prompt=e/(e+ref*.04+1e-6)
        return x+change,prompt


def effective(strength,bound):
    # Preserve the zero start and the bound, but increase sensitivity near zero.
    return bound*torch.tanh(16*strength/bound)


class SignalSpectrum(Spectral):
    def __init__(self,c,arm):
        super().__init__(c)
        self.arm=arm
        if arm=="haar":
            self.wave=DetailHaar(c)

    def fourier(self,x,prompt,strength=None):
        if self.arm=="no_fft":
            return torch.zeros_like(x)
        if self.arm=="g2f":
            y=super().fourier(x,None,strength)
            if prompt is None:
                return y
            return y+effective(strength,.25)*prompt.detach()*detail(y)
        y=super().fourier(x,prompt,strength)
        return calibrated_ac(x,y) if self.arm=="fft" else y


def contrast(x,z):
    """Bounded local change in high-to-low ratio, zero for identical inputs."""
    hx,hz=detail(x),detail(z)
    a=rms(hz,(1,))*rms(x-hx,(1,))
    b=rms(hx,(1,))*rms(z-hz,(1,))
    change=(a-b)/(a+b+1e-6)
    t=.5*change/(change.abs()+.125)
    return t-t.mean(DIMS,keepdim=True)


class ContrastContext(Context):
    def forward(self,x,freq,grid,strength=None):
        v,g=self.split(x).chunk(2,1)
        if freq is not None:
            delta=contrast(x.detach(),freq.detach())
            g=g+effective(strength,.5)*delta
        pos=grid.square().sum(-1).unsqueeze(1)
        return (F.silu(self.h(v)+self.v(v))+self.coord*pos)*g.sigmoid()


def make_signal(tail,mode,init=True):
    if mode not in ARMS:
        raise ValueError("Unknown spectral arm")
    net,info=make_model(tail,"full",init)
    for block,c in zip(net.model[-1].adapters,(64,128)):
        spectral=SignalSpectrum(c,mode)
        spectral.load_state_dict(block.freq.state_dict(),strict=True)
        block.freq=spectral
        if mode=="no_fft":
            del spectral.qkv, spectral.out, spectral.bands
            block.use_geo=False
        if mode=="no_haar":
            spectral.wave=nn.Identity()
        if mode=="g2f":
            geo=ResponseGeometry(c)
            geo.load_state_dict(block.geo.state_dict())
            block.geo=geo
        if mode=="f2c":
            ctx=ContrastContext(c)
            ctx.load_state_dict(block.ctx.state_dict())
            block.ctx=ctx
    return net.eval(),info


def load_signal(path):
    obj=_load(path)
    if not isinstance(obj,dict) or obj.get("format")!="wrist39-signal-v1":
        raise ValueError("Expected a wrist39-signal-v1 checkpoint")
    net,_=make_signal(obj["tail"],obj["mode"],False)
    net.load_state_dict(obj["state"],strict=True)
    if net.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Changed protected classes")
    return net.eval()


def coefficients(block):
    a,b=block.link_logits.detach().cpu().tanh().unbind()
    a,b=.25*a,.5*b
    if block.freq.arm=="g2f":
        a=effective(a,.25)
    if block.freq.arm=="f2c":
        b=effective(b,.5)
    return [float(a),float(b)]


def main():
    p=parser(__doc__)
    p.add_argument("--arms",choices=ARMS,nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--train-limit",type=positive,default=2048)
    p.add_argument("--minutes",type=positive,default=65)
    a=check(p,p.parse_args())
    if (len(set(a.arms))!=len(a.arms) or len(set(a.seeds))!=len(a.seeds)
            or not all(0<=s<2**32 for s in a.seeds) or a.minutes>120 or a.train_limit>14403
            or a.val_limit or a.size!=1024 or a.batch!=4 or a.fp32 or a.device!="cuda"):
        p.error("Distinct arms and seeds, CUDA AMP, 1024, batch 4, full validation, <=120 minutes")
    deadline=time.monotonic()+60*a.minutes
    try:
        manifest,val,device,amp=setup(a)
        train=WristData("train",manifest,1024,4,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("signals",a,val)
        runs=[]
        for seed in a.seeds:
            for arm in a.arms:
                if (root/"STOP").exists() or time.monotonic()>=deadline:
                    raise RuntimeError("Stopped between runs")
                a.seed,a.mode=seed,arm
                print("arm",arm,seed,flush=True)
                folder=train_one(a,train,val,device,amp,stats,factory=make_signal,
                                 prefix="signal",deadline=deadline)
                model=load_signal(folder/"last.pt")
                record(folder/"effective.json",dict(arm=arm,seed=seed,
                       coefficients=[coefficients(m) for m in model.model[-1].adapters]))
                runs.append(folder.name)
                record(root/"index.json",dict(runs=runs))
        record(root/"completed.json",dict(runs=runs))
    except (ValueError,RuntimeError,FloatingPointError,OSError,KeyError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
