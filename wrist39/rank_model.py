"""Four-fold scale calibration and conditional residuals. No validation labels here."""
import numpy as np
from .task_features import HEAD,TAIL
from .task_fit import (samples,scale,design,fit_base,base_predict,fit_extra,extra_features,
                       CHOICES)

GRID=(.25,.5,1.)
EXTRA=tuple("u_"+v for v in (*CHOICES,"neutral"))+tuple("n_"+v for v in CHOICES)
ARMS=("single","plain","uncertainty","rank","neutral","half","joint",
      "peri_single","peri_joint","peri_force")
ACTIVE=(2,7)


def spread(rows,logits):
    if (logits.shape!=(len(rows),4,16) or not np.isfinite(logits).all()
            or not np.isin(rows[:,10],[3,4,5]).all()):
        raise ValueError("Invalid raw boundary distributions")
    z=logits.astype(np.float64)
    p=np.exp(z-z.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)
    j=np.arange(16)
    mu=p@j
    b=np.floor(mu)
    # Compute the excess directly to avoid cancellation at sharp peaks.
    delta=j-b[...,None]
    v=(p*delta*(delta-1.)).sum(-1)
    return (np.sqrt(np.maximum(v,0))*np.exp2(rows[:,10:11]))/scale(rows[:,:4].astype(float))


def calibrate(u,error):
    if u.shape!=error.shape or u.ndim!=2 or u.shape[1]!=4 or len(u)<30:
        raise ValueError("Insufficient calibration examples")
    if not np.isfinite(u).all() or not np.isfinite(error).all() or (u<0).any():
        raise ValueError("Non-finite or negative uncertainty")
    cuts=np.quantile(u,[.2,.4,.6,.8])
    groups=np.searchsorted(cuts,u,side="right")
    avg=float(abs(error).mean())
    counts=np.bincount(groups.ravel(),minlength=5)
    sums=np.bincount(groups.ravel(),weights=abs(error).ravel(),minlength=5)
    values=(sums+100.*avg)/(counts+100)
    ratios=(values/avg).clip(.5,2) if avg>1e-12 else np.ones(5)
    return dict(cuts=cuts,values=ratios,avg=avg,counts=counts)


def lookup(model,u):
    return model["values"][np.searchsorted(model["cuts"],u,side="right")]


def target_data(data,folds):
    r,y,w,f,truth,ix=samples(data,folds)
    anchor=r[:,:4]
    original=(truth-anchor)/scale(anchor)
    k=r[:,5]==4
    y[k]=original[k].clip(-.25,.25)
    return r,y,w,f,truth,ix,original


def predict_parts(rows,u,state):
    """All proposal rows, in original order, including false positives."""
    ok=np.isin(rows[:,5],HEAD)&(rows[:,10]<5)
    output={k:np.zeros((len(rows),4),float) for k in ("single",*EXTRA)}
    x,z=design(rows[ok].astype(float))
    ids=rows[ok,5]
    output["single"][ok]=base_predict(state["base"],x,ids)
    for k in HEAD:
        subset=ids==k
        pick=ok&(rows[:,5]==k)
        factor=lookup(state["cal"][k],u[pick])
        for name in EXTRA:
            kind,feature=name.split("_")
            model=state["heads"][k][name]
            h=extra_features(model,x[subset],z[feature][subset])
            d=h@model["beta"]
            output[name][pick]=d*factor if kind=="u" else d
    return output


def fit_split(data,u,sample,train):
    r,y,w,_,_,ix,original=sample
    x,z=design(r)
    ids=r[:,5]
    base,b=fit_base(x[train],y[train],w[train],ids[train])
    state=dict(base=base,cal={},heads={})
    for k in HEAD:
        keep=train&(ids==k)
        raw=u[ix[keep]]
        cal=state["cal"][k]=calibrate(raw,original[keep])
        factor=lookup(cal,raw)
        residual=y[keep]-b[ids[train]==k]
        heads=state["heads"][k]={}
        for key in EXTRA:
            kind,name=key.split("_")
            e=residual/factor if kind=="u" else residual
            heads[key]=fit_extra(x[keep],z[name][keep],e,w[keep],True)
    return state


def crossfit(data,u,folds,check):
    rows=data["rows"]
    sample=target_data(data,folds)
    r,y,w,f,truth,ix,original=sample
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if set(f)!={0,1,2,3} or not np.array_equal(assignment[ix],f):
        raise ValueError("Invalid patient fold assignment")
    out={k:np.zeros((len(rows),4),float) for k in ("single",*EXTRA)}
    estimates=np.zeros_like(original)
    for j in range(4):
        check()
        state=fit_split(data,u,sample,f!=j)
        keep=assignment==j
        for name,val in predict_parts(rows[keep],u[keep],state).items():
            out[name][keep]=val
        for k in HEAD:
            v=(r[:,5]==k)&(f==j)
            model=state["cal"][k]
            estimates[v]=lookup(model,u[ix[v]])*model["avg"]
    state=fit_split(data,u,sample,np.ones(len(ix),bool))
    summary={}
    for k in HEAD:
        valid=r[:,5]==k
        actual=abs(original[valid]).ravel()
        pred=estimates[valid].ravel()
        raw=u[ix[valid]].ravel()
        idx=np.argsort(raw)
        bins=np.array_split(idx,5)
        summary[k]=dict(n=int(valid.sum()),by_fold=np.bincount(f[valid],minlength=4),
                        mean_abs=[float(actual[t].mean()) for t in bins],
                        mean_scale=[float(pred[t].mean()) for t in bins],
                        corr=float(np.corrcoef(pred,actual)[0,1]) if pred.std()*actual.std()>1e-16 else 0.)
    return state,out,dict(ix=ix,fold=f,target=y,weight=w,estimates=estimates,
                          raw_u=u[ix],observed=original),summary


def compose(rows,out,key,gain):
    # Corrections for class 4 are based on the original box, not the degraded geometry.
    b=rows[:,6:10].astype(float)
    peri=rows[:,5]==4
    b[peri]=rows[peri,:4]
    shift=out["single"]
    if key!="single":
        shift=shift+gain*out[key]
    pos=b+scale(b)*shift.clip(-.15,.15)
    if not np.isfinite(pos).all() or np.any(pos[:,2:]<=pos[:,:2]):
        raise ValueError("Invalid correction")
    return pos.astype(np.float32)


def apply_policy(rows,out,plan,arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    pos=rows[:,:4].copy()
    for k in HEAD:
        entry=plan[arm][k]
        if entry["key"]=="anchor":
            continue
        valid=(rows[:,5]==k)&(rows[:,10]<5)
        q=compose(rows,out,entry["key"],entry["gain"])
        pos[valid]=q[valid]
    if not np.array_equal(pos[np.isin(rows[:,5],TAIL)],rows[np.isin(rows[:,5],TAIL),:4]):
        raise ValueError("Tail change")
    return pos
