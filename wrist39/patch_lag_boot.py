"""Conditional patient resampling for the matched-gain screen. No checkpoint refitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from .compare import read
from .data import ROOT,NAMES,read_manifest
from .module_report import sha
from .patch_curve_eval import checked
from .patch_lag import ARMS as HEADS,version
from .patch_lag_eval import CONTROLS,BASE
from .phase_bootstrap import integral,group_copy
from .run import positive,record,key_hash
from .task_features import partitions
from .task_study import dataset

ARMS=(*BASE,*HEADS)
TESTS=tuple((k,t) for k,controls in CONTROLS.items() for t in (*BASE,*controls))


def prepare(folder):
    report=checked(folder)
    _,keys,_=partitions(read_manifest()["train"])
    _,patient=np.unique([k.split("_")[0] for k in keys],return_inverse=True)
    n=int(patient.max())+1
    archive=[]
    expected=[]
    if set(report["runs"])!={"0","1","2"}:
        raise ValueError("Need all three seeds")
    ordered={}
    for k in ("0","1","2"):
        path=Path(report["runs"][k])
        src=checked(path)
        fit=Path(src["fit"])
        m=checked(fit)
        f=Path(m["args"]["cache"])
        meta=read(f,"inputs.json")
        directory=Path(meta["source"])
        if (sha(path/"completed.json")!=report["hashes"][k] or src["seed"]!=int(k)
                or src["fit_sha"]!=sha(fit/"completed.json") or m["code"]!=version()
                or m["cache"]!=sha(f/"completed.json") or meta["keys"]!=key_hash(keys)
                or sha(f/"inputs.json")!=read(f,"completed.json")["inputs.json"]
                or meta["archive"]!=sha(directory/"train.npz")):
            raise ValueError("Unpaired or stale archive")
        data=dataset(directory,"train")
        if k=="0":
            rows,off,gt=data["rows"],data["offsets"],data["gt"]
            ids=np.repeat(patient,np.diff(off))
            if (np.diff(ids)<0).any():
                raise ValueError("Patients must be contiguous and sorted")
        elif (not np.array_equal(rows[:,4:6],data["rows"][:,4:6]) or not np.array_equal(off,data["offsets"])
                or not np.array_equal(gt,data["gt"])):
            raise ValueError("Confidence, targets or candidate order changed")
        with np.load(path/"matches.npz",allow_pickle=False) as z:
            if int(z["length"])!=len(rows):
                raise ValueError("Missing match bits")
            for arm in ARMS:
                name=arm if arm in BASE else "voted_selected_"+arm
                hit=np.unpackbits(z[name],axis=0,count=len(rows)).astype(bool)
                if hit.shape!=(len(rows),10):
                    raise ValueError("Invalid match bits")
                ordered[arm,k]=(hit,[report["scores"][name][k]["stable"][NAMES[j]] for j in (2,7)])
    for arm in ARMS:
        for k in ("0","1","2"):
            hits,ref=ordered[arm,k]
            archive.append(hits)
            expected.append(ref)
    sort=np.argsort(ids,kind="stable")
    cache=[]
    for k in (2,7):
        pick=sort[rows[sort,5]==k]
        labels=np.bincount(patient[gt[gt[:,1]==k,0].astype(int)],minlength=n)
        # Share identical threshold hit vectors, including repeated class controls.
        indices={}
        code=[]
        patterns=[]
        for h in archive:
            ck=[]
            for v in h[pick].T:
                b=v.tobytes()
                if b not in indices:
                    indices[b]=len(patterns)
                    patterns.append(v.copy())
                ck.append(indices[b])
            code.append(ck)
        cache.append((ids[pick],rows[pick,4],labels,patterns,np.array(code)))
    val=score(cache,np.ones(n,dtype=int))
    if not np.allclose(val,np.array(expected).reshape(len(ARMS),3,2),rtol=0,atol=1.e-12):
        raise ValueError("Original stable AP not reproduced")
    return n,cache,val


def score(cache,w):
    out=[]
    for p,conf,labels,patterns,code in cache:
        ix=group_copy(p,w)
        ix=ix[np.argsort(-conf[ix],kind="stable")]
        n=int(labels@w)
        ap=np.array([integral(z[ix],n) for z in patterns])
        out.append(ap[code].mean(1).reshape(len(ARMS),3))
    return np.stack(out,-1)


def summarize(ap):
    out={}
    for a,b in TESTS:
        diff=(ap[:,ARMS.index(a)]-ap[:,ARMS.index(b)]).mean(1)*100.
        series=dict(fracture=diff[:,0],text=diff[:,1],map50_95=diff.sum(1)/8)
        out[a+"_minus_"+b]={k:dict(percentiles_pp=np.quantile(v,[.025,.5,.975]).tolist(),
                                positive=float((v>0).mean())) for k,v in series.items()}
    return out


def block(cache,draws,root,deadline):
    result=[]
    for w in draws:
        if (root/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at replicate boundary")
        result.append(score(cache,w))
    return np.stack(result)


def run(a):
    deadline=time.monotonic()+60*a.minutes
    n,cache,val=prepare(a.study)
    root=ROOT/"outputs/wrist39"/f"lag-boot-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    rng=np.random.default_rng(a.seed)
    draws=rng.multinomial(n,np.full(n,1./n),size=a.repeats)
    batches=np.array_split(draws,a.workers)
    if a.workers==1:
        ap=block(cache,draws,root,deadline)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            jobs=[pool.submit(block,cache,b,root,deadline) for b in batches]
            try:
                ap=np.concatenate([j.result() for j in jobs])
            except BaseException:
                (root/"STOP").touch()
                raise
    if len(ap)!=a.repeats or not np.isfinite(ap).all():
        raise ValueError("Incomplete resampling")
    np.savez_compressed(root/"paired.npz",ap=ap,identity=val)
    result=dict(args=vars(a),patients=n,arms=ARMS,classes=["fracture","text"],seeds=[0,1,2],
         digest=sha(a.study/"report.json"),archive=sha(root/"paired.npz"),code=sha(Path(__file__)),
         comparisons=summarize(ap))
    record(root/"report.json",result)
    record(root/"completed.json",{k:sha(root/k) for k in ("report.json","paired.npz")})
    print("complete",a.repeats,n,"patients",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--repeats",type=positive,default=2000)
    p.add_argument("--minutes",type=positive,default=15)
    p.add_argument("--seed",type=int,default=39)
    p.add_argument("--workers",type=int,choices=range(1,5),default=1)
    a=p.parse_args()
    if a.minutes>60 or not 100<=a.repeats<=5000 or not 0<=a.seed<2**32:
        p.error("Use 100-5000 draws, uint32 seed and <=60 minutes")
    try:
        run(a)
    except (ValueError,RuntimeError,TypeError,OSError,IndexError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
