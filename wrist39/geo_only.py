"""Isolate the displacement-prompt correction on the previous three-scale model."""
import time

from .balance import census
from .data import WristData
from .localize import make_model, train_one
from .model import _load
from .refine import GatedGeometry
from .run import check, new_run, parser, positive, record, setup


def make_geometry(tail,mode="full",init=True):
    if mode!="full":
        raise ValueError("Both links must be available for this experiment")
    model,info=make_model(tail,mode,init)
    for b,c in zip(model.model[-1].adapters,(64,128)):
        geo=GatedGeometry(c)
        geo.load_state_dict(b.geo.state_dict(),strict=True)
        b.geo=geo
    return model.eval(),info


def read_geometry(path):
    obj=_load(path)
    if not isinstance(obj,dict) or obj.get("format")!="wrist39-geo-only-v1":
        raise ValueError("Expected a geometry-only correction checkpoint")
    model,_=make_geometry(obj["tail"],obj["mode"],False)
    model.load_state_dict(obj["state"],strict=True)
    if model.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Changed protected classes")
    return model.eval()


def main():
    p=parser(__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=30)
    a=check(p,p.parse_args())
    if (len(set(a.seeds))!=len(a.seeds) or not all(0<=s<2**32 for s in a.seeds)
            or a.minutes>60 or a.val_limit or a.batch!=4 or a.size!=1024 or a.fp32 or a.device!="cuda"):
        p.error("Use distinct seeds, CUDA AMP, full validation, batch 4, 1024, <=60 minutes")
    try:
        deadline=time.monotonic()+60*a.minutes
        a.train_limit=2048
        a.mode="full"
        manifest,val,device,amp=setup(a)
        ds=WristData("train",manifest,1024,4,2048,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("prompt-study",a,val)
        folders=[]
        for seed in a.seeds:
            if (root/"STOP").exists() or time.monotonic()>=deadline:
                raise RuntimeError("Stopped at run boundary")
            a.seed=seed
            folder=train_one(a,ds,val,device,amp,stats,factory=make_geometry,
                             prefix="geo-only",deadline=deadline)
            folders.append(folder.name)
            record(root/"index.json",dict(runs=folders))
        record(root/"completed.json",dict(runs=folders))
    except (ValueError,RuntimeError,OSError,KeyError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
