"""Paired patient bootstrap for edge ranking, plus a post-hoc FFT readout check."""
import argparse
from pathlib import Path
import time

import numpy as np

from .border_train import verify
from .border_eval import directories
from .compare import read
from .data import ROOT,NAMES,read_manifest
from .module_report import sha
from .phase_bootstrap import integral,group_copy
from .run import positive,record,key_hash
from .task_study import dataset

ARMS=("joint","single","contrast","prior","image","additive","separate","neutral","amplitude","shared",
      "lr","tb","stack","stack_drop_fft","stack_drop_prompt")
TESTS=tuple(("joint",a) for a in ARMS[1:10])+(
      ("lr","prior"),("tb","prior"),("stack","stack_drop_fft"),("stack","stack_drop_prompt"))


def prepare(folder,carrier):
    old=read(carrier,"report.json")
    if sha(carrier/"report.json")!=read(carrier,"completed.json")["report.json"]:
        raise ValueError("Stale carrier report")
    report=read(folder,"report.json")
    fit=Path(report["fit"])
    if (sha(folder/"report.json")!=read(folder,"completed.json")["report.json"]
            or sha(fit/"completed.json")!=report["fit_sha"]):
        raise ValueError("Mismatched ranking report")
    m=verify(fit)
    dirs,_,_=directories(m)
    main=report
    keys=sorted(read_manifest()["val"])
    if key_hash(keys)!=read(dirs[0],"run.json")["val_keys_sha256"]:
        raise ValueError("Different patient order")
    _,patient=np.unique([int(k.split("_")[0]) for k in keys],return_inverse=True)
    n=int(patient.max())+1
    data=dataset(dirs[0],"val")
    rows,off,gt=data["rows"],data["offsets"],data["gt"]
    ids=np.repeat(patient,np.diff(off))
    sort=np.argsort(ids,kind="stable")
    archive=[]
    expected=[]
    for arm in ARMS:
        root,report=(carrier,old) if arm.startswith("stack") else (folder,main)
        key=arm
        for s in range(3):
            name=f"{key}-{s}.npz"
            if sha(root/name)!=report["archives"][name]:
                raise ValueError("Different predictions")
            with np.load(root/name,allow_pickle=False) as z:
                if (not np.array_equal(z["rows"][:,4:],rows[:,4:6]) or
                    not np.array_equal(z["offsets"],off) or not np.array_equal(z["gt"],gt[:,1])):
                    raise ValueError("Unpaired inputs")
                archive.append(z["tp"])
            expected.append([report["scores"][key][str(s)]["stable"][NAMES[k]] for k in (2,7)])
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


def run(a):
    deadline=time.monotonic()+60*a.minutes
    n,cache,val=prepare(a.study,a.carrier)
    root=ROOT/"outputs/wrist39"/f"border-bootstrap-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    rng=np.random.default_rng(a.seed)
    draws=rng.multinomial(n,np.full(n,1./n),size=a.repeats)
    ap=[]
    for j,w in enumerate(draws):
        if (root/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped at replicate boundary")
        ap.append(score(cache,w))
        if not j or not (j+1)%100:
            print(n,"patients",j+1,"replicates",flush=True)
    ap=np.array(ap)
    np.savez_compressed(root/"paired.npz",ap=ap,identity=val)
    result=dict(args=vars(a),patients=n,arms=ARMS,classes=["fracture","text"],seeds=[0,1,2],
         carrier_digest=sha(a.carrier/"report.json"),digest=sha(a.study/"report.json"),archive=sha(root/"paired.npz"),code=sha(Path(__file__)),
         comparisons=summarize(ap))
    record(root/"report.json",result)
    record(root/"completed.json",{"report.json":sha(root/"report.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--carrier",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--repeats",type=positive,default=2000)
    p.add_argument("--minutes",type=positive,default=15)
    p.add_argument("--seed",type=int,default=39)
    a=p.parse_args()
    if a.minutes>60 or not 100<=a.repeats<=5000 or not 0<=a.seed<2**32:
        p.error("Use 100-5000 draws, uint32 seed and <=60 minutes")
    try:
        run(a)
    except (ValueError,RuntimeError,TypeError,OSError,IndexError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
