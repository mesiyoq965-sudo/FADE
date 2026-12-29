"""Paired patient intervals for the post-hoc axis and FP32 controls, including a replay audit."""
import argparse
from pathlib import Path
import time

import numpy as np

from .compare import read
from .data import ROOT,NAMES,read_manifest
from .inner_attribution import PREC,AXES,label,checked
from .inner_study import source
from .module_report import sha
from .phase_bootstrap import integral,group_copy
from .run import positive,record,key_hash
from .task_study import dataset
from .transport_eval import directories
from .transport_train import verify

ARMS=("weighted",*(label(p,x,k) for p in PREC for x in AXES for k in ("joint","self","separate")))
PAIRS=tuple((label(p,x,"joint"),ref) for p in PREC for x in AXES
            for ref in ("weighted",label(p,x,"self"),label(p,x,"separate")))+tuple(
            (label("fp32",x,"joint"),label("amp",x,"joint")) for x in AXES)+tuple(
            (label(p,x,k),"weighted") for p in PREC for x in AXES for k in ("self","separate"))


def prepare(study):
    d=checked(study)
    fit=Path(d["fit"])
    if (d["source"]!=source("inner_attribution.py") or d["fit_sha"]!=sha(fit/"completed.json")
            or d["study_sha"]!=sha(Path(d["study"])/"report.json")):
        raise ValueError("Stale source study")
    dirs,_,_,_=directories(verify(fit))
    keys=sorted(read_manifest()["val"])
    if key_hash(keys)!=read(dirs[0],"run.json")["val_keys_sha256"]:
        raise ValueError("Misaligned patients")
    people,patient=np.unique([int(k.split("_")[0]) for k in keys],return_inverse=True)
    data=dataset(dirs[0],"val")
    r,o,gt=(data[k] for k in ("rows","offsets","gt"))
    ids=np.repeat(patient,np.diff(o))
    sort=np.argsort(ids,kind="stable")
    hits=[]
    expected=[]
    for arm in ARMS:
        for s in range(3):
            entry=d["archives"][f"{arm}-{s}.npz"]
            path=Path(entry["path"])
            if sha(path)!=entry["digest"]:
                raise ValueError("Different output archive")
            with np.load(path,allow_pickle=False) as z:
                if (not np.array_equal(z["rows"][:,4:],r[:,4:6]) or not np.array_equal(z["offsets"],o)
                        or not np.array_equal(z["gt"],gt[:,1])):
                    raise ValueError("Changed fixed order")
                hits.append(z["tp"].T.copy())
            expected.append([d["scores"][arm][str(s)]["stable"][NAMES[k]] for k in (2,7)])
    cache=[]
    for k in (2,7):
        ix=sort[r[sort,5]==k]
        count=np.bincount(patient[gt[gt[:,1]==k,0].astype(int)],minlength=len(people))
        bits=np.concatenate([t[:,ix] for t in hits])
        _,first,index=np.unique(np.packbits(bits,axis=1),axis=0,return_index=True,return_inverse=True)
        cache.append((ids[ix],r[ix,4],count,bits[first],index.ravel()))
    identity=evaluate(cache,np.ones(len(people),int))
    if not np.allclose(identity,np.array(expected).reshape(identity.shape),rtol=0,atol=1.e-12):
        raise ValueError("Identity draw did not restore stable AP")
    return len(people),cache,identity


def evaluate(cache,w):
    classes=[]
    for ids,conf,count,patterns,code in cache:
        ix=group_copy(ids,w)
        rank=ix[np.argsort(-conf[ix],kind="stable")]
        n=int(count@w)
        ap=np.array([integral(t[rank],n) for t in patterns])
        classes.append(ap[code].reshape(len(ARMS),3,10).mean(2))
    return np.stack(classes,-1)


def summarize(ap):
    result={}
    for x,y in PAIRS:
        diff=(ap[:,ARMS.index(x)]-ap[:,ARMS.index(y)]).mean(1)*100.
        result[x+"_minus_"+y]={k:np.quantile(z,[.025,.5,.975]).tolist() for k,z in
            (("fracture",diff[:,0]),("text",diff[:,1]),("map50_95",diff.sum(1)/8))}
    return result


def check_draws(ap,main,a):
    t=checked(main)
    if (t["digest"]!=sha(Path(read(a.study,"report.json")["study"])/"report.json")
            or t["code"]!=source("inner_bootstrap.py") or t["archive"]!=sha(main/"paired.npz")
            or t["args"]["seed"]!=a.seed or t["args"]["repeats"]!=a.repeats):
        raise ValueError("Different patient bootstrap")
    with np.load(main/"paired.npz",allow_pickle=False) as z:
        ref=z["ap"]
    for k in ("weighted","joint","self","separate"):
        ix=ARMS.index(k if k=="weighted" else label("amp","full",k))
        if not np.array_equal(ap[:,ix],ref[:,t["arms"].index(k)]):
            raise ValueError("Different pooled patient draws")


def run(a):
    deadline=time.monotonic()+60*a.minutes
    n,cache,identity=prepare(a.study)
    draws=np.random.default_rng(a.seed).multinomial(n,np.full(n,1./n),size=a.repeats)
    if a.audit:
        d=checked(a.audit)
        if (d["code"]!=sha(Path(__file__)) or d["digest"]!=sha(a.study/"report.json")
                or d["archive"]!=sha(a.audit/"paired.npz") or d["patients"]!=n or d["arms"]!=list(ARMS)
                or d["args"]["seed"]!=a.seed or d["args"]["repeats"]!=a.repeats):
            raise ValueError("Changed interval report")
        with np.load(a.audit/"paired.npz",allow_pickle=False) as z:
            ap=z["ap"]
            if not np.array_equal(z["identity"],identity) or d["comparisons"]!=summarize(ap):
                raise ValueError("Inconsistent intervals")
        check_draws(ap,a.main,a)
        for j in (0,len(ap)//2,len(ap)-1):
            if not np.array_equal(evaluate(cache,draws[j]),ap[j]):
                raise ValueError("Patient replay failed")
        print("verified",len(ap),"draws,",len(PAIRS),"contrasts, four overlapping arms identical for all draws")
        return
    folder=ROOT/"outputs/wrist39"/f"inner-interval-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    ap=[]
    for j,w in enumerate(draws):
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped at replicate boundary")
        ap.append(evaluate(cache,w))
        if not j or not (j+1)%200:
            print(n,"patients",j+1,"draws",flush=True)
    ap=np.array(ap)
    check_draws(ap,a.main,a)
    np.savez_compressed(folder/"paired.npz",ap=ap,identity=identity)
    record(folder/"report.json",dict(args=vars(a),digest=sha(a.study/"report.json"),patients=n,arms=ARMS,
           archive=sha(folder/"paired.npz"),code=sha(Path(__file__)),comparisons=summarize(ap)))
    record(folder/"completed.json",{"report.json":sha(folder/"report.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--main",type=Path,required=True)
    p.add_argument("--audit",type=Path)
    p.add_argument("--minutes",type=positive,default=15)
    p.add_argument("--seed",type=int,default=39)
    p.add_argument("--repeats",type=positive,default=2000)
    a=p.parse_args()
    if a.minutes>60 or not 0<=a.seed<2**32 or not 100<=a.repeats<=5000:
        p.error("Use a uint32 seed, 100-5000 draws and <=60 minutes")
    try:
        run(a)
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
