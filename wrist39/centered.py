"""Train-only, per-channel historical moments for the fixed-strength policy."""
import time

import numpy as np
import torch

from .adaptive import AdaptiveContext,FIELDS,RHO,describe
from .balance import census
from .data import WristData
from .edge import evaluate_edge
from .localize import make_model,train_one
from .model import _load
from .module_report import sha
from .run import check,new_run,parser,positive,record,setup


class CenteredContext(AdaptiveContext):
    def __init__(self,c):
        super().__init__(c,"adaptive")
        self.mode="centered"
        self.register_buffer("history",torch.zeros(2,c,1,3))
        self.register_buffer("seen",torch.zeros((),dtype=torch.long))

    @torch.no_grad()
    def normalize(self,features):
        if self.training:
            batch=torch.stack([features.mean(0),features.square().mean(0)])
            moments=torch.where(self.seen>0,self.history,batch)
            self.history.copy_(torch.lerp(moments,batch,.03))
            self.seen.add_(1)
        else:
            moments=self.history
        d=features-moments[0]
        variance=(moments[1]-moments[0].square()).clamp_min(0)
        return d/(d.square()+variance+.02**2).sqrt()

    def fraction(self,features,strength):
        normalized=self.normalize(features)
        z=2*strength+(normalized*self.routing).sum(3,keepdim=True)
        return (8*z).sigmoid()


def make_centered(tail,mode="centered",init=True):
    if mode!="centered":
        raise ValueError("Expected the centered policy")
    net,info=make_model(tail,"full",init)
    for m,c in zip(net.model[-1].adapters,(64,128)):
        ctx=CenteredContext(c)
        state=ctx.state_dict()
        state.update(m.ctx.state_dict())
        ctx.load_state_dict(state,strict=True)
        m.ctx=ctx
    return net.eval(),info


def read_centered(path):
    obj=_load(path)
    if not isinstance(obj,dict) or obj.get("format")!="wrist39-centered-v1":
        raise ValueError("Expected a wrist39-centered-v1 checkpoint")
    model,_=make_centered(obj["tail"],obj["mode"],False)
    model.load_state_dict(obj["state"],strict=True)
    if model.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Changed tail")
    return model.eval()


def train_centered(a,ds,val,device,amp,stats,deadline):
    traces={}
    def build(tail,mode):
        net,info=make_centered(tail,mode)
        for i,m in enumerate(net.model[-1].adapters):
            m.ctx.trace=traces[f"P{i+3}"]={"train":[],"val":[]}
        return net,info
    def evaluate(net,*args):
        layers=net.model[-1].adapters
        initial=[m.ctx.history.clone() for m in layers]
        result=evaluate_edge(net,*args,deadline=deadline)
        if not all(m.ctx.seen.item()==512 and torch.equal(v,m.ctx.history)
                   for m,v in zip(layers,initial,strict=True)):
            raise ValueError("Calibration changed on validation data")
        return result
    f=train_one(a,ds,val,device,amp,stats,factory=build,prefix="centered",
                evaluator=evaluate,deadline=deadline)
    restored=read_centered(f/"last.pt")
    params=[dict(bias=float(m.link_logits[1].detach().tanh()),weights=m.ctx.routing.detach().tolist())
            for m in restored.model[-1].adapters]
    arrays={level+"_"+split:torch.cat(rows).cpu().numpy() for level,groups in traces.items()
            for split,rows in groups.items()}
    summary={k:describe(v) for k,v in arrays.items()}
    np.savez_compressed(f/"policy.npz",**arrays)
    record(f/"policy.json",dict(rho=RHO,fields=FIELDS,params=params,summary=summary,
        archive=sha(f/"policy.npz"),checkpoint=sha(f/"last.pt"),fixed_validation_history=True))
    return f


def main():
    p=parser(__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=35)
    a=check(p,p.parse_args())
    if (len(set(a.seeds))!=len(a.seeds) or not all(0<=s<2**32 for s in a.seeds)
            or a.minutes>90 or a.val_limit or a.size!=1024 or a.batch!=4 or a.fp32 or a.device!="cuda"):
        p.error("Unique seeds, full CUDA AMP validation, batch 4, 1024, <=90 minutes")
    a.arms,a.mode,a.train_limit=["centered"],"centered",2048
    deadline=time.monotonic()+60*a.minutes
    try:
        manifest,val,device,amp=setup(a)
        ds=WristData("train",manifest,1024,4,2048,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("centered-queue",a,val)
        names=[]
        for seed in a.seeds:
            if time.monotonic()>=deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped between runs")
            a.seed=seed
            f=train_centered(a,ds,val,device,amp,stats,deadline)
            names.append(f.name)
            record(root/"index.json",dict(runs=names))
        record(root/"completed.json",dict(runs=names))
    except (KeyError,RuntimeError,OSError,ValueError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
