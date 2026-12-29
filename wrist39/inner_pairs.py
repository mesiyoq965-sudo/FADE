"""A training-only falsification test for cross-channel phase products at the four box edges."""
import argparse
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from . import carrier_train,transport_train
from .axis_train import direction
from .axis_eval import axis_stats
from .carrier_model import GROUPS,indices,prior_shift
from .compare import read
from .data import NAMES,ROOT
from .module_report import sha
from .phase_model import refine,SIGN
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_fit import design,scale,standard,ones,ridge
from .task_study import pack

HEADS=("joint","diagonal","intra","neutral","amplitude","sum","difference")
CONTROLS=("weighted",*HEADS[1:])
TRIALS=("weighted",*HEADS,"lr","tb")


def components(z,w,k=6):
    """A common real rotation of even and odd quadratures, fit without held-out patients."""
    if (z.ndim!=2 or z.shape[1]<k or w.shape!=(len(z),) or not np.isfinite(z).all()
            or not np.isfinite(w).all() or (w<=0.).any() or k<1):
        raise ValueError("Invalid phase matrix")
    w=w/w.sum()
    a=z-w@z
    cov=(a.conj().T*w)@a
    _,v=np.linalg.eigh(cov.real)
    return v[:,::-1][:,:k].copy()


def real(z):
    return np.column_stack((z.real,z.imag))


def bilinear(f,c):
    if f.ndim!=2 or c.ndim!=2 or len(f)!=len(c):
        raise ValueError("Expected aligned channel arrays")
    a=f[:,:,None]
    b=c[:,None,:]
    return real((a*b).reshape(len(f),-1)),real((a*b.conj()).reshape(len(f),-1))


def features(z,model):
    v,f,c=[a@b for a,b in zip(z,model["axes"],strict=True)]
    F,C=f[:,:4],c[:,:4]
    s,d=bilinear(F,C)
    a,b=abs(F[:,:,None]),abs(C[:,None,:])
    diag=np.asarray(model["diagonal"],dtype=int)
    raw_f,raw_c=[y[:,diag] for y in z[1:]]
    return (np.column_stack([real(y) for y in (v,f,c)]),
            dict(joint=np.column_stack((s,d)),sum=s,difference=d,
                 diagonal=np.column_stack((real(raw_f*raw_c),real(raw_f*raw_c.conj()))),
                 intra=np.column_stack((*bilinear(F,f[:,4:6]),*bilinear(C,c[:,4:6]))),
                 neutral=np.column_stack(bilinear(v[:,:4],C)),
                 amplitude=np.stack([a*b,a*a*b,a*b*b,a*a*b*b],-1).reshape(len(f),64)))


def inputs(rows,carriers,unc,delta,k,level,axis):
    ix,s=indices(rows,k,level,axis)
    if not len(ix):
        return ix,s,None,None
    a=carriers[ix,s,:3,:16 if level==3 else 32].astype(float)
    t=a[...,0]+1j*a[...,1]
    q=t/np.sqrt(abs(t)**2+.04)
    x=design(rows[ix].astype(float))[0]
    g=np.column_stack((x,SIGN[s],np.log1p(10*unc[ix,s]),SIGN[s]*delta[ix,s]))
    return ix,s,g,[q[:,j] for j in range(3)]


def train_group(x,z,e,w):
    if (len(e)<60 or len(e)!=len(x) or w.shape!=e.shape or (w<=0.).any()
            or not np.isfinite(e).all() or not np.isfinite(x).all() or not np.isfinite(w).all()):
        raise ValueError("Missing paired support")
    p=w/w.sum()
    order=np.argsort(-(p@(abs(z[1])*abs(z[2]))),kind="stable")
    model=dict(axes=[components(t,p) for t in z],diagonal=order[:16],n=len(e),heads={})
    main,parts=features(z,model)
    nuisance,model["xs"]=standard(np.column_stack((x,main)),p)
    base=ones(nuisance)
    tau=max(.005,float(np.median(abs(e))))
    length=np.hypot(tau,e)
    grad=e/length
    curvature=float(p@(tau*tau/length**3))
    model.update(tau=tau,curvature=curvature)
    for key in HEADS:
        h,stats=standard(parts[key],p)
        proj=ridge(base,h,p,.03)
        v=h-base@proj
        wt=v.T*p
        lam=.25+2.*v.shape[1]*float(p@p)
        beta=np.linalg.solve(wt@v+lam*np.eye(v.shape[1]),wt@grad)/curvature
        model["heads"][key]=dict(stats=stats,beta=beta,adjust=proj@beta,penalty=lam)
    return model


def predict_group(x,z,model):
    main,parts=features(z,model)
    base=ones(standard(np.column_stack((x,main)),None,model["xs"])[0])
    out={}
    for key,h in model["heads"].items():
        v=standard(parts[key],None,h["stats"])[0]
        out[key]=np.clip(v@h["beta"]-base@h["adjust"],-.02,.02)
    return out


def crossfit(r,car,u,weighted,target,folds,check):
    out={k:np.zeros((len(r),4)) for k in HEADS}
    ix=target["ix"]
    if (not np.array_equal(folds[ix],target["fold"]) or set(target["fold"])!={0,1,2,3}
            or weighted.shape!=(len(r),4) or not np.isfinite(weighted).all()):
        raise ValueError("Unpaired patient folds")
    origin=r[ix,6:10].astype(float)
    y=SIGN*((target["truth"]-origin)/scale(origin)-.5*weighted[ix])
    models={}
    for g in GROUPS:
        check()
        i,s,x,z=inputs(r[ix],car[ix],u[ix],weighted[ix],*g)
        if len(i)<60:
            raise ValueError("Missing axis")
        ids,sides,xa,za=inputs(r,car,u,weighted,*g)
        held=folds[ids]
        for fold in range(4):
            train=target["fold"][i]!=fold
            v=i[train]
            take=held==fold
            if not take.any():
                raise ValueError("Missing holdout group")
            m=train_group(x[train],[a[train] for a in z],y[v,s[train]],np.sqrt(r[ix[v],4].astype(float)))
            models["_".join(map(str,(*g,fold)))]=m
            pred=predict_group(xa[take],[a[take] for a in za],m)
            for k in HEADS:
                out[k][ids[take],sides[take]]=pred[k]*SIGN[sides[take]]
    return out,models


def judge(results):
    tests={}
    for key in CONTROLS:
        diff=np.array([[r["joint"]["ap"][k]-r[key]["ap"][k] for k in (2,7)] for r in results])
        tests[key]=dict(fracture_pp=(100*diff[:,0]).tolist(),map_pp=(100*diff.sum(1)/8).tolist(),
                        passed=bool((diff[:,0]>0.).all() and (diff.sum(1)>0.).all()))
    mae={a:[r["joint"]["axis"][2][a]["mae_after"]-r["joint"]["axis"][2][a]["mae_before"]
            for r in results] for a in ("lr","tb")}
    return tests,mae,all(v["passed"] for v in tests.values()) and max(map(max,mae.values()))<=0.


def run(a):
    deadline=time.monotonic()+a.minutes*60
    m=carrier_train.verify(a.carrier)
    meta=transport_train.verify(a.fit)
    if m["parent_digest"]!=meta["parent_digest"]:
        raise ValueError("Inconsistent prior")
    parent=Path(m["parent"])
    phase,dirs,dfl,folds,profiles,roots=carrier_train.sources(parent,[Path(x) for x in m["roots"].values()])
    folder=ROOT/"outputs/wrist39"/f"inner-pairs-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    def check():
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Interrupted at axis or trial boundary")
    results=[]
    for s in range(3):
        check()
        if read(roots[s],"progress.json")["train"]["digest"]!=m["train"][str(s)]:
            raise ValueError("Changed carrier input")
        data,u,prof,car=carrier_train.load_data(dfl,dirs[s],profiles[s],roots[s],"train")
        del prof
        r,o=data["rows"],data["offsets"]
        axis,old,target=carrier_train.train_priors(parent,phase,s)
        with np.load(a.fit/f"oof-{s}.npz",allow_pickle=False) as z:
            if not all(np.array_equal(t,z[k]) for k,t in target.items()):
                raise ValueError("Unpaired calibration labels")
            weighted=z["weighted"]
        changes,models=crossfit(r,car,u,weighted,target,np.repeat(folds,np.diff(o)),check)
        del car
        record(folder/f"models-{s}.json",pack(models))
        np.savez_compressed(folder/f"changes-{s}.npz",**changes,**target)
        prior=prior_shift(r,old,axis)+.5*weighted
        changes["weighted"]=np.zeros_like(weighted)
        changes["lr"]=changes["joint"]*[1,0,1,0]
        changes["tb"]=changes["joint"]*[0,1,0,1]
        ij=pairs(r,o)
        matcher=Matcher(data)
        scores={}
        for arm in TRIALS:
            check()
            pred,_=refine(r,o,dict(single=prior+.5*changes[arm]),"single",{2:0.,7:0.},ij)
            ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
            if arm=="weighted":
                control=read(a.fit,f"trials-{s}.json")["weighted"]["ap"]
                if any(ap[NAMES[k]]!=control[str(k)] for k in (2,7)):
                    raise ValueError("Prior changed")
                start=pred
            sides=direction(r,target,start,pred)
            scores[arm]=dict(ap={k:ap[NAMES[k]] for k in (2,7)},sides=sides,axis=axis_stats(sides))
        results.append(scores)
        print("seed",s,len(scores),"arms",len(models),"fold heads",flush=True)
    tests,mae,eligible=judge(results)
    record(folder/"report.json",dict(split="train_oof",args=vars(a),code=sha(Path(__file__)),
           fit_sha=sha(a.fit/"completed.json"),carrier_sha=sha(a.carrier/"completed.json"),
           scores=results,tests=tests,mae=mae,eligible=eligible))
    record(folder/"completed.json",{p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    print("eligible",eligible,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--carrier",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,TypeError,IndexError,RuntimeError,OSError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
