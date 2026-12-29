"""Matched retraining controls for the two consistent fixed-weight effects."""
import time

import torch
from torch import nn

from .balance import census
from .data import WristData
from .localize import make_model, train_one
from .run import check, new_run, parser, positive, record, setup


class NeutralConv(nn.Module):
    """A fixed zero convolution. Its buffers load as the same zero weights in v1."""
    def __init__(self,conv):
        super().__init__()
        self.register_buffer("weight",torch.zeros_like(conv.weight))
        self.register_buffer("bias",None if conv.bias is None else torch.zeros_like(conv.bias))

    def forward(self,x):
        return nn.functional.conv2d(x,self.weight,self.bias)


def ablated(tail,mode,arm,init=True):
    if arm not in ("pyramid","routing") or mode!="full":
        raise ValueError("Expected a full adapter with one disabled module")
    model,info=make_model(tail,mode,init)
    for m in model.model[-1].adapters:
        if arm=="pyramid":
            m.pyramid=NeutralConv(m.pyramid)
        else:
            m.fuse=NeutralConv(m.fuse)
    return model.eval(),info


def main():
    p=parser(__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=40)
    a=check(p,p.parse_args())
    if (len(set(a.seeds))!=len(a.seeds) or not all(0<=s<2**32 for s in a.seeds)
            or a.minutes>90 or a.val_limit or a.batch!=4 or a.size!=1024 or a.fp32 or a.device!="cuda"):
        p.error("Use distinct seeds, full validation, CUDA AMP, batch 4, 1024, <=90 minutes")
    try:
        deadline=time.monotonic()+60*a.minutes
        a.train_limit=2048
        a.mode="full"
        a.weights=None
        a.unguarded=False
        manifest,val,device,amp=setup(a)
        train=WristData("train",manifest,a.size,a.batch,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,a.size,a.batch,augment=False))
        root=new_run("core-controls",a,val)
        completed=[]
        for seed in a.seeds:
            for arm in ("pyramid","routing"):
                if (root/"STOP").exists() or time.monotonic()>=deadline:
                    raise RuntimeError("Stopped at run boundary")
                print("disabled",seed,arm,flush=True)
                a.seed,a.disabled=seed,arm
                folder=train_one(a,train,val,device,amp,stats,
                    factory=lambda tail,mode:ablated(tail,mode,arm),deadline=deadline)
                completed.append(folder.name)
                record(root/"index.json",dict(runs=completed))
        record(root/"completed.json",dict(runs=completed))
    except (ValueError,RuntimeError,OSError,KeyError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
