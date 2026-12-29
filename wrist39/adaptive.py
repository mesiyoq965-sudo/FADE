"""Compare fixed and input-dependent removal at constant context-relative norm."""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .balance import census
from .blocks import Context,rms
from .data import WristData
from .edge import SPATIAL,reject,evaluate_edge
from .localize import make_model,train_one
from .model import _load
from .module_report import sha
from .run import check,new_run,parser,positive,record,setup

FIXED={"none":0.,"half":.5,"all":1.}
MODES=(*FIXED,"learned","adaptive")
RHO=.005
FIELDS=("lambda","relative_norm","active","shared_before","shared_after")


def center(z):
    return z-z.mean(SPATIAL,keepdim=True)


def power(z):
    return z.square().sum(SPATIAL,keepdim=True)


def correlation(a,b):
    norm=(power(a)*power(b)).clamp_min(1e-24).sqrt()
    return ((a*b).sum(SPATIAL,keepdim=True)/norm).clamp(-1,1)


@torch.no_grad()
def split_signal(x,freq,c):
    f=center(freq)
    a=center(rms(x,(1,)))
    xc,cc=center(x),center(c)
    u=reject(xc,a,1.)
    v=reject(reject(cc,a,1.),u,1.)
    r=f
    for q in (a,u,v):
        r=reject(r,q,1.)
    r=center(r)
    s=f-r
    sf,rf,cf=power(s),power(r),power(c)
    total=sf+rf
    active=(cf>1e-12)&(rf>1e-12)&(rf>1e-8*total)
    shared=sf/total.clamp_min(1e-24)
    features=torch.cat((2*shared-1,correlation(f,xc),correlation(f,cc)),dim=3)
    return r,s,features,cf,active


def inject(c,r,s,cf,active,alpha):
    d=r+(1-alpha)*s
    scale=RHO*cf.sqrt()/power(d).clamp_min(1e-24).sqrt()
    return c+d*torch.where(active,scale,0.)


class AdaptiveContext(Context):
    def __init__(self,c,mode):
        super().__init__(c)
        self.mode=mode
        if mode=="adaptive":
            self.routing=nn.Parameter(torch.zeros(3))
        self.trace=None

    def fraction(self,features,strength):
        if self.mode in FIXED:
            return torch.full_like(features[...,:1],FIXED[self.mode])
        z=2*strength
        if self.mode=="adaptive":
            z=z+(features*self.routing).sum(3,keepdim=True)
        return torch.sigmoid(8*z).expand_as(features[...,:1])

    def forward(self,x,freq,grid,strength=None):
        v,g=self.split(x).chunk(2,1)
        pos=grid.square().sum(-1).unsqueeze(1)
        c=(F.silu(self.h(v)+self.v(v))+self.coord*pos)*g.sigmoid()
        if freq is None:
            return c
        r,s,features,cf,active=split_signal(x,freq,c)
        alpha=self.fraction(features,strength)
        out=inject(c,r,s,cf,active,alpha)
        if self.trace is not None:
            with torch.no_grad():
                delta=out-c
                ratio=(power(delta)/cf.clamp_min(1e-24)).sqrt()
                q=correlation(delta,s).square()
                row=torch.cat((alpha,ratio,active.float(),(features[...,:1]+1)*.5,q),3)
                self.trace["train" if self.training else "val"].append(row.squeeze(2))
        return out


def make_adaptive(tail,mode,init=True):
    if mode not in MODES:
        raise ValueError("Unknown removal policy")
    net,info=make_model(tail,"full",init)
    for m,c in zip(net.model[-1].adapters,(64,128)):
        ctx=AdaptiveContext(c,mode)
        state=ctx.state_dict()
        state.update(m.ctx.state_dict())
        ctx.load_state_dict(state,strict=True)
        m.ctx=ctx
    return net.eval(),info


def read_adaptive(path):
    obj=_load(path)
    if not isinstance(obj,dict) or obj.get("format")!="wrist39-adaptive-v1":
        raise ValueError("Expected a wrist39-adaptive-v1 checkpoint")
    net,_=make_adaptive(obj["tail"],obj["mode"],False)
    net.load_state_dict(obj["state"],strict=True)
    if net.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Inconsistent protected classes")
    return net.eval()


def describe(rows):
    if rows.ndim!=3 or rows.shape[2]!=len(FIELDS) or not np.isfinite(rows).all():
        raise ValueError("Malformed or nonfinite context measurements")
    a,ratio,valid,before,after=rows.transpose(2,0,1)
    mask=valid==1
    if (not mask.any() or not np.isin(valid,[0,1]).all() or (ratio[~mask]!=0).any()
            or (a<0).any() or (a>1).any() or (before<0).any() or (before>1).any()
            or (after<0).any() or (after>1).any()):
        raise ValueError("Invalid conditional channel mask or removal fraction")
    error=float(np.max(np.abs(ratio[mask]-RHO)))
    if error>2e-6:
        raise ValueError(f"Injection energy drift: {error}")
    # Image-to-image variation within each channel, separate from variations across channels.
    std=a.astype(np.float64).std(axis=0)
    return dict(active=int(mask.sum()),total=int(mask.size),max_error=error,
                mean_ratio=float(ratio[mask].mean(dtype=np.float64)),
                lambda_mean=float(a[mask].mean(dtype=np.float64)),
                lambda_sd=float(a[mask].std(dtype=np.float64)),
                p05_p95=np.quantile(a[mask],[.05,.95]).tolist(),within_channel_image_sd=float(std.mean()),
                shared_before=float(before[mask].mean(dtype=np.float64)),
                shared_after=float(after[mask].mean(dtype=np.float64)))


def run_one(a,ds,val,device,amp,stats,deadline):
    traces={}
    def build(tail,mode):
        net,info=make_adaptive(tail,mode)
        for i,m in enumerate(net.model[-1].adapters):
            m.ctx.trace=traces[f"P{i+3}"]={"train":[],"val":[]}
        return net,info
    def evaluate(*args):
        return evaluate_edge(*args,deadline=deadline)
    path=train_one(a,ds,val,device,amp,stats,factory=build,prefix="adaptive",
                   deadline=deadline,evaluator=evaluate)
    model=read_adaptive(path/"last.pt")
    arrays={}
    for level,f in traces.items():
        for kind,samples in f.items():
            rows=torch.cat(samples).cpu().numpy()
            if rows.shape[:2]!=(2048 if kind=="train" else 3986,64 if level=="P3" else 128):
                raise ValueError("Missing train or validation measurements")
            arrays[level+"_"+kind]=rows
    summary={k:describe(rows) for k,rows in arrays.items()}
    archive=path/"policy.npz"
    np.savez_compressed(archive,**arrays)
    params=[]
    for m in model.model[-1].adapters:
        params.append(dict(bias=float(m.link_logits[1].detach().tanh()),
                    weights=m.ctx.routing.detach().tolist() if a.mode=="adaptive" else []))
    record(path/"policy.json",dict(fields=FIELDS,rho=RHO,params=params,summary=summary,
           archive=sha(archive),checkpoint=sha(path/"last.pt")))
    return path


def main():
    p=parser(__doc__)
    p.add_argument("--arms",choices=MODES,nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=55)
    a=check(p,p.parse_args())
    if (len(set(a.arms))!=len(a.arms) or len(set(a.seeds))!=len(a.seeds)
            or not all(0<=s<2**32 for s in a.seeds) or a.minutes>120 or a.val_limit
            or a.size!=1024 or a.batch!=4 or a.fp32 or a.device!="cuda"):
        p.error("Distinct arms and seeds, full CUDA AMP validation, batch 4, 1024, <=120 minutes")
    a.train_limit=2048
    deadline=time.monotonic()+60*a.minutes
    try:
        manifest,val,device,amp=setup(a)
        ds=WristData("train",manifest,1024,4,2048,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("policy-queue",a,val)
        runs=[]
        for seed in a.seeds:
            for mode in a.arms:
                if (root/"STOP").exists() or time.monotonic()>=deadline:
                    raise RuntimeError("Stopped between runs")
                a.seed,a.mode=seed,mode
                print("arm",mode,seed,flush=True)
                path=run_one(a,ds,val,device,amp,stats,deadline)
                runs.append(path.name)
                record(root/"index.json",dict(runs=runs))
        record(root/"completed.json",dict(runs=runs))
    except (ValueError,RuntimeError,FloatingPointError,OSError,KeyError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
