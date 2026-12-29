"""Retrain one-revision reversions on the same 2048 images, without selecting winners."""
import time

from .balance import census
from .data import WristData
from .localize import train_one
from .refine import MODES, make_refined
from .run import check, new_run, parser, positive, record, setup


def main():
    p=parser(__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--modes",nargs="+",choices=MODES[1:],default=list(MODES[1:]))
    p.add_argument("--minutes",type=positive,default=80)
    a=check(p,p.parse_args())
    if (len(a.seeds)!=len(set(a.seeds)) or len(a.modes)!=len(set(a.modes))
            or not all(0<=s<2**32 for s in a.seeds) or a.minutes>120
            or a.batch!=4 or a.size!=1024 or a.val_limit or a.fp32 or a.device!="cuda"):
        p.error("Use distinct seeds and modes, full validation, CUDA AMP, batch 4, 1024, <=120 minutes")
    try:
        deadline=time.monotonic()+60*a.minutes
        a.train_limit=2048
        manifest,val,device,amp=setup(a)
        train=WristData("train",manifest,a.size,a.batch,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,a.size,a.batch,augment=False))
        root=new_run("reversions",a,val)
        completed=[]
        for seed in a.seeds:
            for mode in a.modes:
                if (root/"STOP").exists() or time.monotonic()>=deadline:
                    raise RuntimeError("Stopped between runs. Only completed runs are indexed.")
                print("training",seed,mode,flush=True)
                a.seed,a.mode=seed,mode
                folder=train_one(a,train,val,device,amp,stats,factory=make_refined,
                                 prefix="refine",deadline=deadline)
                completed.append(folder.name)
                record(root/"index.json",dict(runs=completed))
        record(root/"completed.json",dict(runs=completed))
    except (OSError,ValueError,KeyError,RuntimeError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
