"""Residualized frequency-to-context gating. The geometry path and P5 stay intact."""
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .balance import census
from .blocks import Context,rms
from .data import WristData
from .localize import make_model,train_one
from .model import _load
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter

MODES=("partial","channel","scalar")
SPATIAL=(2,3)


def centered(z,w,mass):
    return z-(w*z).sum(SPATIAL,keepdim=True)/mass


def reject(z,q,w):
    den=(w*q.square()).sum(SPATIAL,keepdim=True)
    dot=(w*q*z).sum(SPATIAL,keepdim=True)
    return z-q*torch.where(den>1e-10,dot/den.clamp_min(1e-10),0.)


@torch.no_grad()
def hint(x,freq,gate,project=True):
    # The metric w makes w*residual orthogonal to the nuisance directions.
    w=gate*(1-gate)
    mass=w.sum(SPATIAL,keepdim=True).clamp_min(1e-12)
    r=centered(freq,w,mass)
    if project:
        a=centered(rms(x,(1,)),w,mass)
        u=reject(centered(x,w,mass),a,w)
        v=reject(reject(centered(gate,w,mass),a,w),u,w)
        for direction in (a,u,v):
            r=reject(r,direction,w)
        r=centered(r,w,mass)
    # Bound the update and shrink nearly redundant or flat signals.
    denom=r.abs().amax(SPATIAL,keepdim=True)+.1*rms(freq)+1e-6
    return w*r/denom


class ResidualContext(Context):
    def __init__(self,c,mode):
        super().__init__(c)
        self.mode=mode
        if mode!="scalar":
            self.delta=nn.Parameter(torch.zeros(1,c,1,1))

    def coefficient(self,strength):
        shift=0. if self.mode=="scalar" else self.delta-self.delta.mean()
        return .5*torch.tanh(2*strength+shift)

    def forward(self,x,freq,grid,strength=None):
        v,g=self.split(x).chunk(2,1)
        p=g.sigmoid()
        if freq is not None:
            if strength is None:
                raise ValueError("Expected a learnable link strength")
            p=p+self.coefficient(strength)*hint(x,freq,p,self.mode!="channel")
        pos=grid.square().sum(-1).unsqueeze(1)
        return (F.silu(self.h(v)+self.v(v))+self.coord*pos)*p


def make_edge(tail,mode,init=True):
    if mode not in MODES:
        raise ValueError("Unknown context experiment")
    net,info=make_model(tail,"full",init)
    for m,c in zip(net.model[-1].adapters,(64,128)):
        ctx=ResidualContext(c,mode)
        # Do not randomize the existing projection and directional kernels again.
        state=ctx.state_dict()
        state.update(m.ctx.state_dict())
        ctx.load_state_dict(state,strict=True)
        m.ctx=ctx
    return net.eval(),info


def read_edge(path):
    obj=_load(path)
    if not isinstance(obj,dict) or obj.get("format")!="wrist39-edge-v1":
        raise ValueError("Expected a wrist39-edge-v1 model")
    model,_=make_edge(obj["tail"],obj["mode"],False)
    model.load_state_dict(obj["state"],strict=True)
    if model.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Corrupt class guard")
    return model.eval()


@torch.inference_mode()
def evaluate_edge(model,batches,folder,device,amp,deadline=None):
    model.eval()
    meter=Meter(model,folder,device)
    for step,batch in enumerate(batches):
        if (folder/"STOP").exists() or deadline is not None and time.monotonic()>=deadline:
            raise RuntimeError("Stopped before completing validation")
        batch=meter.v.preprocess(batch)
        with torch.autocast(device.type,enabled=amp):
            pred=model(batch["img"])[0]
        meter.update(pred,batch)
        if (step+1)%100==0:
            print("validation",meter.v.seen,flush=True)
    return meter.save(folder,"ranks")


def main():
    p=parser(__doc__)
    p.add_argument("--arms",choices=MODES,nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=40)
    a=check(p,p.parse_args())
    if (len(set(a.arms))!=len(a.arms) or len(set(a.seeds))!=len(a.seeds)
            or not all(0<=s<2**32 for s in a.seeds) or a.minutes>120
            or a.val_limit or a.size!=1024 or a.batch!=4 or a.fp32 or a.device!="cuda"):
        p.error("Distinct arms and seeds, CUDA AMP, 1024, batch 4, full validation, <=120 minutes")
    a.train_limit=2048
    deadline=time.monotonic()+60*a.minutes
    try:
        manifest,val,device,amp=setup(a)
        ds=WristData("train",manifest,1024,4,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("edge-queue",a,val)
        def evaluate(*args):
            return evaluate_edge(*args,deadline=deadline)
        runs=[]
        for seed in a.seeds:
            for mode in a.arms:
                if (root/"STOP").exists() or time.monotonic()>=deadline:
                    raise RuntimeError("Stopped between runs")
                a.seed,a.mode=seed,mode
                print("arm",mode,seed,flush=True)
                path=train_one(a,ds,val,device,amp,stats,factory=make_edge,prefix="edge",
                               deadline=deadline,evaluator=evaluate)
                reloaded=read_edge(path/"last.pt")
                strengths=[]
                for m in reloaded.model[-1].adapters:
                    b=m.ctx.coefficient(.5*m.link_logits[1].tanh()).detach().flatten().tolist()
                    if not all(math.isfinite(t) and abs(t)<=.5 for t in b):
                        raise ValueError("Invalid bounded coefficients")
                    strengths.append(b)
                record(path/"coefficients.json",dict(strengths=strengths))
                runs.append(path.name)
                record(root/"index.json",dict(runs=runs))
        record(root/"completed.json",dict(runs=runs))
    except (KeyError,ValueError,RuntimeError,FloatingPointError,OSError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
