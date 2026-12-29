"""Rank-preserving, same-pass edge consensus with conditional spatial-phase regressors."""
import numpy as np

from .carrier_model import BASE,prior_shift
from .phase_model import SIGN,refine
from .rank_model import ACTIVE,target_data
from .task_fit import design,ones,ridge,scale,standard
from .transport_features import K,D,OFF,SUPPORT

# Offsets in the vector following the seven geometric channels.
SLICES={"input":(0,2),"fft":(2,4),"context":(4,6),"difference":(6,8),"sum":(8,10),
        "harmonic":(10,14),"raw":(14,18),"magnitude":(18,22)}
SPECS={"vote":(),"fft":("fft",),"context":("context",),"additive":("fft","context"),
       "joint":("fft","context","difference","sum"),"separate":("fft","context","harmonic"),
       "neutral":("input","context","raw"),"amplitude":("fft","context","magnitude"),
       "difference":("fft","context","difference"),"sum":("fft","context","sum"),
       "synthetic":("fft","context","analytic")}
MODES=("uniform","weighted",*SPECS,"shared")
ARMS=(*BASE,*MODES,"lr","tb")
CONTROL=(*BASE,"weighted","vote","additive","separate","neutral","amplitude","synthetic","shared")


def positions(rows,k,axis):
    if k not in ACTIVE or axis not in (0,1,2):
        raise ValueError("Unknown class or axis")
    ids=np.flatnonzero((rows[:,5]==k)&(rows[:,10]<5))
    sides=(0,1,2,3) if axis==2 else (axis,axis+2)
    return np.repeat(ids,len(sides)),np.tile(sides,len(ids))


def moments(z,score):
    """Signed first moments: odd features reverse under reflected local displacement."""
    if (z.shape!=(len(score),K,D) or not np.isfinite(z).all() or not np.isfinite(score).all()
            or (score<=0).any() or (z[...,2:5]<0).any() or (z[...,3:5]>1).any()
            or np.any(z[z[...,3]==0])):
        raise ValueError("Invalid local neighbor fields")
    z=z.astype(float,copy=False)
    d,t,spread,conf,iou,normal,tangent=z[:,:,:7].transpose(2,0,1)
    valid=conf>0.
    d=d.clip(-.2,.2)
    # Per-cell DFL excess is a dispersion proxy, not a calibrated posterior variance.
    raw=conf*np.exp(-((1.-iou)/.25)**2)/np.sqrt(.25+spread**2)
    w=raw/(score[:,None]+raw.sum(1,keepdims=True))
    uniform=d.sum(1)/(1.+valid.sum(1))
    avg=(d*w).sum(1)
    radius=np.minimum(.04,(w*abs(d)).sum(1))
    features=np.stack((d,d**3,d*abs(d),d*spread,d*iou,d*conf,
                     d*tangent,d*abs(normal),normal*abs(d),t.clip(-2.,2.)*abs(d)),2)
    parts={"vote":np.einsum("nk,nkd->nd",w,features)}
    phase=z[...,7:]
    for name,(lo,hi) in SLICES.items():
        v=phase[...,lo:hi]
        parity=np.arange(hi-lo)%2==1
        if name=="magnitude":
            parity[:]=False
        coeff=np.where(parity,abs(d[...,None]),d[...,None])
        parts[name]=np.einsum("nk,nkm->nm",w,coeff*v)
    # A non-image null must also be allowed to encode the already known distance.
    angle=2.*np.pi*.18*t
    analytic=np.stack([d*np.cos(angle),abs(d)*np.sin(angle),
                       d*np.cos(2.*angle),abs(d)*np.sin(2.*angle)],2)
    parts["analytic"]=np.einsum("nk,nkm->nm",w,analytic)
    return parts,radius,uniform,avg


def matrix(parts,key):
    return np.column_stack([parts[name] for name in ("vote",*SPECS[key])])


def basis(r,prof,u,ix,s):
    x=design(r[ix].astype(float))[0]
    return np.column_stack([x,prof[ix,s,4,:6],np.log1p(10.*u[ix,s]),SIGN[s]])


def fit_group(x,parts,radius,error,w,keys):
    if (len(error)<60 or w.shape!=error.shape or radius.shape!=error.shape or (w<=0.).any()
            or not all(np.isfinite(a).all() for a in (x,radius,error,w))):
        raise ValueError("Insufficient or malformed displacement training inputs")
    # No geometric support gives an identically zero prediction at inference.
    ok=radius>0.
    if ok.sum()<60:
        raise ValueError("Too few independently supported sides")
    p=w[ok]/w[ok].sum()
    e=error[ok]
    tau=max(.005,float(np.median(abs(e))))
    den=np.hypot(tau,e)
    curvature=float(p@(tau*tau/den**3))
    target=e/den
    x,xs=standard(x[ok],p)
    x=ones(x)
    result={}
    for key in keys:
        z,zs=standard(matrix(parts,key)[ok],p)
        proj=ridge(x,z,p,.03)
        h=z-x@proj
        wt=h.T*p
        lam=.25+2.*h.shape[1]*float(p@p)
        beta=np.linalg.solve(wt@h+lam*np.eye(h.shape[1]),wt@target)/curvature
        result[key]=dict(zs=zs,beta=beta,adjust=proj@beta,penalty=lam,norm=float(np.linalg.norm(beta)))
    return dict(xs=xs,tau=tau,curvature=curvature,heads=result,n=len(error),support=int(ok.sum()))


def estimate(state,x,parts,radius,key):
    h=state["heads"][key]
    z=standard(matrix(parts,key),None,h["zs"])[0]
    v=ones(standard(x,None,state["xs"])[0])
    return np.clip(z@h["beta"]-v@h["adjust"],-radius,radius)


def fit(rows,profiles,u,vectors,target,mask):
    ix=target["ix"][mask]
    r=rows[ix]
    y=SIGN*(target["truth"][mask].astype(float)-r[:,6:10])/scale(r[:,6:10].astype(float))
    state={}
    for k in ACTIVE:
        for a in (0,1,2):
            j,s=positions(r,k,a)
            i=ix[j]
            x=basis(rows,profiles,u,i,s)
            parts,radius,_,_=moments(vectors[i,s,:K],rows[i,4].astype(float))
            state[f"{k}_{a}"]=fit_group(x,parts,radius,y[j,s],np.sqrt(rows[i,4].astype(float)),
                                       ("joint",) if a==2 else tuple(SPECS))
    return state


def predict(rows,profiles,u,vectors,state,keys=MODES):
    if (not keys or not set(keys)<=set(MODES) or len(keys)!=len(set(keys))
            or vectors.shape!=(len(rows),4,SUPPORT,D) or u.shape!=(len(rows),4)
            or profiles.shape!=(len(rows),4,9,16)):
        raise ValueError("Misaligned spatial evidence or invalid heads")
    result={k:np.zeros((len(rows),4)) for k in keys}
    for k in ACTIVE:
        for a in (0,1,2):
            take=[v for v in keys if (a==2)==(v=="shared")]
            if not take:
                continue
            ids,sides=positions(rows,k,a)
            for start in range(0,len(ids),4096):
                i=ids[start:start+4096]
                s=sides[start:start+4096]
                x=basis(rows,profiles,u,i,s)
                parts,radius,mean,weighted=moments(vectors[i,s,:K],rows[i,4].astype(float))
                for key in take:
                    if key in ("uniform","weighted"):
                        value=np.clip(mean if key=="uniform" else weighted,-.04,.04)
                    else:
                        value=estimate(state[f"{k}_{a}"],x,parts,radius,"joint" if a==2 else key)
                    result[key][i,s]=value*SIGN[s]
    return result


def crossfit(data,profiles,u,vectors,folds,check):
    rows=data["rows"]
    _,_,_,f,truth,ix,_=target_data(data,folds)
    target=dict(ix=ix,truth=truth,fold=f)
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if set(f)!={0,1,2,3} or not np.array_equal(assignment[ix],f):
        raise ValueError("Different training patients")
    out={k:np.zeros((len(rows),4)) for k in MODES}
    for j in range(4):
        check()
        state=fit(rows,profiles,u,vectors,target,f!=j)
        take=assignment==j
        val=predict(rows[take],profiles[take],u[take],vectors[take],state)
        for k,v in val.items():
            out[k][take]=v
    check()
    return fit(rows,profiles,u,vectors,target,np.ones(len(ix),bool)),out,target


def replay(r,o,axis,old,out,arm,ij=None):
    if arm not in ARMS:
        raise ValueError("Invalid spatial consensus arm")
    shift=prior_shift(r,old,axis)
    if arm in ("single","contrast"):
        shift=axis["single"].clip(-.15,.15).copy()
        if arm=="contrast":
            shift+=.5*old["contrast"]
    elif arm not in BASE:
        if arm in ("lr","tb"):
            a=int(arm=="tb")
            shift[:,a::2]+=.5*out["joint"][:,a::2]
        else:
            shift+=.5*out[arm]
    return refine(r,o,dict(single=shift),"single",{2:0.,7:0.},ij)


def known_shift(vectors,r,target):
    """Controlled displacement checks on training positives, never used as GT direction labels."""
    result={}
    for k in ACTIVE:
        sel=target["ix"][r[target["ix"],5]==k]
        for axis in (0,1):
            z=vectors[sel,axis::2,K:,7:].astype(float)
            probe={}
            for key in ("input","fft","context","difference","sum"):
                odd=z[...,SLICES[key][0]+1]
                probe[key]=dict(hit=(odd*np.array(OFF)>0).mean((0,1)).tolist(),
                            signed_mean=odd.mean((0,1)).tolist(),
                            fixed_accuracy=float(np.mean(odd*np.array(OFF)>0)))
            result[f"{k}_{axis}"]=dict(count=len(sel)*2,offsets=list(OFF),results=probe)
    return result
