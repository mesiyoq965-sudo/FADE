"""Learn where boundary evidence peaks, using balanced comparisons around training GTs."""
import numpy as np

from .carrier_model import prior_shift
from .phase_model import refine,SIGN
from .rank_model import ACTIVE,target_data
from .task_fit import scale

BASE=("single","contrast","prior")
MODES=("image","fft","context","additive","joint","separate","neutral","amplitude","cross","shared")
ARMS=(*BASE,*MODES,"lr","tb")
POS=np.arange(-2,3,dtype=float)
WITHIN={"joint","additive","image","separate","neutral","amplitude"}


def field(z):
    """Construct features BEFORE interpolation, so all comparisons share fractional offsets."""
    if z.ndim!=3 or z.shape[1:]!=(9,16) or not np.isfinite(z).all():
        raise ValueError("Expected finite nine-point normal profiles")
    a=z.astype(np.float64)
    f,c,d,v,n=[a[...,j]+1j*a[...,j+1] for j in (6,8,10,12,14)]
    def pair(x,y):
        return np.stack((x.real,x.imag,y.real,y.imag),-1)
    m,q=abs(f),abs(c)
    return dict(image=a[...,:6],fft=a[...,6:8],context=a[...,8:10],
           cross=pair(d,f*c),separate=pair(f*f,c*c),raw=a[...,12:14],neutral=pair(n,v*c),
           amplitude=np.stack((m,q,m*m,q*q,m*q,m*m*q,m*q*q,m*m*q*q),-1))


def arrays(parts,key):
    channels={"image":(),"fft":("fft",),"context":("context",),"cross":("cross",),
        "additive":("fft","context"),"neutral":("raw","context","neutral"),
        "amplitude":("amplitude",),"separate":("fft","context","separate"),
        "joint":("fft","context","cross"),"shared":("fft","context","cross")}
    if key not in channels:
        raise ValueError("Unknown comparison head")
    return np.concatenate([parts[c] for c in ("image",*channels[key])],-1)


def linear(z,t):
    if (z.ndim!=3 or z.shape[1]!=9 or t.ndim!=2 or len(z)!=len(t)
            or not np.isfinite(t).all() or (abs(t)>4.+1.e-10).any()):
        raise ValueError("Interpolation outside observed profile")
    pos=(t+4.).clip(0,8)
    i=np.minimum(pos.astype(np.int64),7)
    a=(pos-i)[...,None]
    j=np.arange(len(t))[:,None]
    return (1.-a)*z[j,i]+a*z[j,i+1]


def differences(z,t,w):
    """Both signs must be inside the observed strip. No one-sided negative examples."""
    x,p=[],[]
    for d in (1.,2.):
        keep=abs(t)<=4.-d
        v=linear(z[keep],t[keep,None]+np.array([0.,-d,d]))
        x.append((v[:,:1]-v[:,1:]).reshape(-1,z.shape[-1]))
        p.append(np.repeat(w[keep],2))
    return np.concatenate(x),np.concatenate(p)


def fit_score(x,w):
    if (x.ndim!=2 or w.shape!=(len(x),) or len(x)<60 or (w<=0).any()
            or not np.isfinite(w).all() or not np.isfinite(x).all()):
        raise ValueError("Insufficient or invalid paired evidence")
    p=w/w.sum()
    rms=np.sqrt(p@(x*x)).clip(min=1.e-5)
    a=x/rms
    penalty=.1
    b=np.zeros(a.shape[1])
    def loss(beta):
        return float(p@np.logaddexp(0.,-a@beta)+.5*penalty*(beta@beta))
    for _ in range(8):
        prob=1./(1.+np.exp((a@b).clip(-60.,60.)))
        grad=penalty*b-a.T@(p*prob)
        if np.max(abs(grad))<1.e-9:
            break
        h=(a.T*(p*prob*(1.-prob)))@a+penalty*np.eye(len(b))
        step=np.linalg.solve(h,grad)
        rate=1.
        while rate>1.e-6 and loss(b-rate*step)>loss(b):
            rate*=.5
        b-=rate*step
    if loss(b)>np.log(2.)+1.e-10:
        raise ValueError("Pair objective increased")
    return dict(beta=b/rms,n=len(x),penalty=penalty,objective=loss(b),
                correct=float(p@((a@b>0)+.5*(a@b==0))))


def discrete(scores,center,sigma):
    """Symmetric five-location posterior relative to a fixed prior, in units of sample spacing."""
    if (scores.shape!=(len(center),9) or not np.isfinite(scores).all() or not np.isfinite(center).all()
            or not .5<=sigma<=2.):
        raise ValueError("Invalid scores, center or width")
    t=center.clip(-4.,4.)
    scale0=np.minimum(1.,(4.-abs(t))*.5)
    offset=scale0[:,None]*POS
    val=linear(scores[...,None],t[:,None]+offset)[...,0]-.5*(offset/sigma)**2
    weight=np.exp(val-val.max(1,keepdims=True))
    # Write as paired differences, to keep constant evidence exactly stationary.
    return scale0*((weight[:,3]-weight[:,1])+2.*(weight[:,4]-weight[:,0]))/weight.sum(1)


def subset(r,k,a):
    sides=(0,1,2,3) if a==2 else (a,a+2)
    i=np.flatnonzero((r[:,5]==k)&(r[:,10]<5))
    return np.repeat(i,len(sides)),np.tile(sides,len(i))


def fit(r,prof,target,keep):
    ix=target["ix"][keep]
    row=r[ix]
    unit=np.maximum(1.,.035*scale(row[:,6:10].astype(float)))
    truth=SIGN*(target["truth"][keep].astype(float)-row[:,6:10])/unit
    models={}
    for k in ACTIVE:
        for a in (0,1,2):
            j,s=subset(row,k,a)
            f=field(prof[ix[j],s])
            t=truth[j,s]
            w=np.sqrt(row[j,4].astype(float))
            group=models[f"{k}_{a}"]=dict(sigma=float(np.clip(np.median(abs(t))/.67449,.5,2.)),
                support=int(len(t)),within=int((abs(t)<=3.).sum()),heads={})
            for key in MODES:
                if (a==2)==(key=="shared"):
                    group["heads"][key]=fit_score(*differences(arrays(f,key),t,w))
    return models


def predict(r,prof,prior,state,keys=MODES):
    if (prof.shape!=(len(r),4,9,16) or prior.shape!=(len(r),4) or not keys
            or len(set(keys))!=len(keys) or not set(keys)<=set(MODES)):
        raise ValueError("Misaligned proposals or head selection")
    result={k:np.zeros_like(prior,dtype=float) for k in keys}
    step=np.maximum(.035,1./scale(r[:,6:10].astype(float)))
    for k in ACTIVE:
        for a in (0,1,2):
            selected=[v for v in keys if (a==2)==(v=="shared")]
            if not selected:
                continue
            group=state[f"{k}_{a}"]
            ids,sides=subset(r,k,a)
            for start in range(0,len(ids),4096):
                i=ids[start:start+4096]
                s=sides[start:start+4096]
                center=SIGN[s]*prior[i,s]/step[i,s]
                f=field(prof[i,s])
                for key in selected:
                    score=arrays(f,key)@group["heads"][key]["beta"]
                    delta=discrete(score,center,group["sigma"])
                    result[key][i,s]=SIGN[s]*(step[i,s]*delta).clip(-.04,.04)
    return result


def crossfit(data,profiles,axis,old,folds,check):
    r=data["rows"]
    _,_,_,f,truth,ix,_=target_data(data,folds)
    target=dict(ix=ix,truth=truth,fold=f)
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if set(f)!={0,1,2,3} or not np.array_equal(assignment[ix],f):
        raise ValueError("Different patient folds")
    prior=prior_shift(r,old,axis)
    out={k:np.zeros_like(prior) for k in MODES}
    for j in range(4):
        check()
        state=fit(r,profiles,target,f!=j)
        take=assignment==j
        pred=predict(r[take],profiles[take],prior[take],state)
        for k,v in pred.items():
            out[k][take]=v
    check()
    return fit(r,profiles,target,np.ones(len(ix),bool)),out,target


def replay(r,o,axis,old,out,arm,ij=None):
    if arm not in ARMS:
        raise ValueError("Invalid boundary ranking arm")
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
