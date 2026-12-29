"""Paired validation patient bootstrap. Stable rank, shared patient draws across arms and seeds."""
import argparse
from pathlib import Path
import time

import numpy as np

from .compare import read
from .data import ROOT,NAMES,read_manifest
from .module_report import sha
from .run import key_hash,positive,record
from .task_study import dataset

ARMS=("single","joint","contrast")
GRID=np.linspace(0.,1.,101)


def integral(bits,n):
    # Keep both ends of each constant-recall run. This preserves np.interp's tie rule.
    if n<=0:
        raise ValueError("No positive labels in replicate")
    if not len(bits):
        return 0.
    pos=np.flatnonzero(bits)+1
    counts=np.arange(1,len(pos)+1,dtype=float)
    if len(pos)>n:
        raise ValueError("More true positives than labels")
    start=np.r_[0,pos]
    end=np.r_[pos-1,len(bits)]
    first=np.r_[1.,counts/pos]
    last=np.arange(len(start),dtype=float)/np.maximum(end,1)
    last[end==0]=1.
    prec=np.r_[np.column_stack((first,last)).ravel(),0.]
    rec=np.r_[np.repeat(np.arange(len(start),dtype=float)/n,2),1.]
    env=np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.trapezoid(np.interp(GRID,rec,env),GRID))


def group_copy(index,count):
    # Preserve original within-patient order and keep identical copies adjacent.
    size=np.bincount(index,minlength=len(count))
    if (np.diff(index)<0).any() or len(size)!=len(count) or (count<0).any():
        raise ValueError("Expected patient-grouped detections")
    starts=np.cumsum(size)-size
    keys=np.repeat(np.arange(len(count)),count)
    lengths=size[keys]
    base=np.cumsum(lengths)-lengths
    return np.arange(lengths.sum())+np.repeat(starts[keys]-base,lengths)


def compute(cache,count):
    result=[]
    for patient,labels,score,tp in cache:
        idx=group_copy(patient,count)
        idx=idx[np.argsort(-score[idx],kind="stable")]
        n=int(labels@count)
        values=np.array([sum(integral(t[idx],n) for t in model.T)*.1 for model in tp])
        result.append(values.reshape(3,3))
    return np.stack(result,axis=-1)


def prepare(folder):
    report=read(folder,"report.json")
    if sha(folder/"report.json")!=read(folder,"completed.json")["report.json"]:
        raise ValueError("Changed bounded study")
    study=Path(report["study"])
    if sha(study/"report.json")!=report["digest"]:
        raise ValueError("Changed main study")
    fit=Path(read(study,"report.json")["fit"])
    source=Path(read(Path(read(fit,"inputs.json")["rank_fit"]),"inputs.json")["features"]["0"])
    keys=sorted(read_manifest()["val"])
    if read(source,"run.json")["val_keys_sha256"]!=key_hash(keys):
        raise ValueError("Different patient order")
    people,group=np.unique([int(k.split("_")[0]) for k in keys],return_inverse=True)
    data=dataset(source,"val")
    ref=data["rows"][:,4:6]
    off=data["offsets"]
    img=np.repeat(group,np.diff(off))
    # Filenames need not have fixed-width patient ids.
    sort=np.argsort(img,kind="stable")
    cache=[]
    hits=[]
    expected=[]
    for arm in ARMS:
        for s in range(3):
            name=f"{arm}-{s}.npz"
            if sha(folder/name)!=report["archives"][name]:
                raise ValueError("Modified predictions")
            with np.load(folder/name,allow_pickle=False) as raw:
                if (not np.array_equal(off,raw["offsets"]) or not np.array_equal(raw["rows"][:,4:],ref)
                        or not np.array_equal(data["gt"][:,1],raw["gt"])):
                    raise ValueError("Mismatched images, scores or classes")
                hits.append(raw["tp"])
            expected.append([report["scores"][arm][str(s)]["stable"][NAMES[k]] for k in (2,7)])
    for k in (2,7):
        gt=data["gt"]
        labels=np.bincount(group[gt[gt[:,1]==k,0].astype(int)],minlength=len(people))
        pick=sort[ref[sort,1]==k]
        cache.append((img[pick],labels,ref[pick,0],[h[pick] for h in hits]))
    check=compute(cache,np.ones(len(people),dtype=int))
    if not np.allclose(check,np.array(expected).reshape(3,3,2),rtol=0,atol=1e-12):
        raise ValueError("Identity sample does not match stored stable AP")
    return cache,len(people),check


def run(a):
    deadline=time.monotonic()+a.minutes*60
    cache,n,check=prepare(a.gate)
    root=ROOT/"outputs/wrist39"/f"phase-bootstrap-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    rng=np.random.default_rng(a.seed)
    draws=rng.multinomial(n,np.full(n,1./n),size=a.repeats)
    ap=[]
    for j,w in enumerate(draws):
        if time.monotonic()>=deadline or (root/"STOP").exists():
            raise RuntimeError("Stopped between replicates")
        ap.append(compute(cache,w))
        if not j or not (j+1)%100:
            print("patients",n,"replicates",j+1,flush=True)
    ap=np.array(ap)
    np.savez_compressed(root/"paired.npz",ap=ap,identity=check)
    out=dict(args=vars(a),patients=n,arms=ARMS,classes=["fracture","text"],seed_order=[0,1,2],
             sha=sha(root/"paired.npz"),source=sha(Path(__file__)),gate_sha=sha(a.gate/"report.json"))
    for i,j in ((1,0),(2,0),(1,2)):
        diff=100*(ap[:,i]-ap[:,j]).mean(1)
        measures=dict(fracture=diff[:,0],text=diff[:,1],map50_95=diff.sum(1)/8)
        out[ARMS[i]+"_minus_"+ARMS[j]]={k:dict(percentiles_pp=np.quantile(y,[.025,.5,.975]).tolist(),
                                       positive=float((y>0).mean())) for k,y in measures.items()}
    record(root/"report.json",out)
    record(root/"completed.json",{"report.json":sha(root/"report.json")})
    print(out["joint_minus_single"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--gate",required=True,type=Path)
    p.add_argument("--repeats",type=positive,default=500)
    p.add_argument("--minutes",type=positive,default=10)
    p.add_argument("--seed",type=int,default=39)
    a=p.parse_args()
    if a.minutes>60 or not 100<=a.repeats<=5000 or not 0<=a.seed<2**32:
        p.error("Use 100-5000 replicates, uint32 seed and <=60 minutes")
    try:
        run(a)
    except (ValueError,RuntimeError,IndexError,KeyError,TypeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
