"""Exploratory follow-up: residualize the actual context output, not just its gate."""
import time

import torch
from torch.nn import functional as F

from .balance import census
from .blocks import rms
from .data import WristData
from .edge import ResidualContext,SPATIAL,reject,evaluate_edge,make_edge
from .localize import train_one
from .model import _load
from .run import check,new_run,parser,positive,record,setup


@torch.no_grad()
def orthogonal(x,freq,context):
    def center(t):
        return t-t.mean(SPATIAL,keepdim=True)
    a=center(rms(x,(1,)))
    u=reject(center(x),a,1.)
    v=reject(reject(center(context),a,1.),u,1.)
    r=center(freq)
    for q in (a,u,v):
        r=reject(r,q,1.)
    r=center(r)
    p=context.square().mean(SPATIAL,keepdim=True)
    q=r.square().mean(SPATIAL,keepdim=True)
    noise=.01*freq.square().mean(SPATIAL,keepdim=True)+1e-8
    return r*(p/(q+noise)).sqrt()


class OutputContext(ResidualContext):
    def coefficient(self,strength):
        return .25*torch.tanh(4*strength+2*(self.delta-self.delta.mean()))

    def forward(self,x,freq,grid,strength=None):
        v,g=self.split(x).chunk(2,1)
        pos=grid.square().sum(-1).unsqueeze(1)
        c=(F.silu(self.h(v)+self.v(v))+self.coord*pos)*g.sigmoid()
        if freq is None:
            return c
        return c+self.coefficient(strength)*orthogonal(x,freq,c)


def make_output(tail,mode="output",init=True):
    if mode!="output":
        raise ValueError("Expected output mode")
    model,info=make_edge(tail,"partial",init)
    for m,c in zip(model.model[-1].adapters,(64,128)):
        ctx=OutputContext(c,mode)
        ctx.load_state_dict(m.ctx.state_dict(),strict=True)
        m.ctx=ctx
    return model.eval(),info


def read_output(path):
    obj=_load(path)
    if not isinstance(obj,dict) or obj.get("format")!="wrist39-output-v1":
        raise ValueError("Expected a wrist39-output-v1 model")
    net,_=make_output(obj["tail"],obj["mode"],False)
    net.load_state_dict(obj["state"],strict=True)
    if net.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Corrupt class guard")
    return net.eval()


def main():
    p=parser(__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=35)
    a=check(p,p.parse_args())
    if (len(set(a.seeds))!=len(a.seeds) or not all(0<=s<2**32 for s in a.seeds)
            or a.minutes>90 or a.val_limit or a.size!=1024 or a.batch!=4 or a.fp32 or a.device!="cuda"):
        p.error("Distinct seeds, CUDA AMP, 1024, batch 4, full validation, <=90 minutes")
    a.train_limit,a.mode,a.arms=2048,"output",["output"]
    deadline=time.monotonic()+60*a.minutes
    try:
        manifest,val,device,amp=setup(a)
        ds=WristData("train",manifest,1024,4,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("output-queue",a,val)
        runs=[]
        def evaluate(*args):
            return evaluate_edge(*args,deadline=deadline)
        for seed in a.seeds:
            if (root/"STOP").exists() or time.monotonic()>=deadline:
                raise RuntimeError("Stopped between runs")
            a.seed=seed
            path=train_one(a,ds,val,device,amp,stats,factory=make_output,prefix="output",
                           deadline=deadline,evaluator=evaluate)
            model=read_output(path/"last.pt")
            coeff=[m.ctx.coefficient(.5*m.link_logits[1].tanh()).detach().flatten().tolist()
                   for m in model.model[-1].adapters]
            record(path/"coefficients.json",dict(strengths=coeff))
            runs.append(path.name)
            record(root/"index.json",dict(runs=runs))
        record(root/"completed.json",dict(runs=runs))
    except (ValueError,KeyError,RuntimeError,OSError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
