"""Linearize per-neighbor reliability around DFL-weighted consensus, then apply bounded logits."""
import numpy as np

from .phase_model import SIGN
from .rank_model import ACTIVE
from .task_fit import scale
from .transport_features import K,D
from .transport_model import positions,SLICES

EXTRAS={"geometry":(),"additive":("fft","context"),
        "joint":("fft","context","difference","sum"),
        "neutral":("input","context","raw"),
        "separate":("fft","context","harmonic"),
        "amplitude":("fft","context","magnitude"),
        "synthetic":("fft","context","analytic")}
LIMIT=np.log(3.)


def evidence(z,score):
    if (z.shape!=(len(score),K,D) or not np.isfinite(z).all() or not np.isfinite(score).all()
            or (score<=0).any() or (z[...,2:5]<0).any() or (z[...,3:5]>1).any() or np.any(z[z[...,3]==0])):
        raise ValueError("Invalid vote evidence")
    z=z.astype(float,copy=False)
    d,t,s,p,iou,n,b=z[...,:7].transpose(2,0,1)
    d=d.clip(-.2,.2)
    base=(p/score[:,None])*np.exp(-((1.-iou)/.25)**2)/np.sqrt(.25+s*s)
    # All score features are even under simultaneous reflection of position and phase.
    features=dict(geometry=np.stack([np.ones_like(d),np.log1p(s),p/score[:,None],
                  iou,abs(n),b,n*np.sign(t),abs(d),abs(t)],-1))
    phase=z[...,7:]
    for name,(l,r) in SLICES.items():
        v=phase[...,l:r].copy()
        if name!="magnitude":
            # Regularized signed slope avoids exploding at small separations.
            v[...,1::2]*=(t/(t*t+.1**2))[...,None]
        features[name]=v
    phi=2.*np.pi*.18*t
    w=t/(t*t+.1**2)
    features["analytic"]=np.stack([np.cos(phi),w*np.sin(phi),np.cos(2*phi),w*np.sin(2*phi)],-1)
    return d,base,features


def matrix(parts,key):
    if key not in EXTRAS:
        raise ValueError("Unknown confidence features")
    return np.concatenate([parts[name] for name in ("geometry",*EXTRAS[key])],-1)


def consensus(d,base,logits=None):
    a=base if logits is None else base*np.exp(LIMIT*np.tanh(logits/LIMIT))
    w=a/(1.+a.sum(1,keepdims=True))
    return np.sum(w*d,1),w


def linearize(d,base,x):
    mu,w=consensus(d,base)
    return mu,np.einsum("nk,nkj->nj",w*(d-mu[:,None]),x)


def fit_heads(d,base,features,e,w):
    valid=base>0.
    if (len(e)<60 or valid.sum()<60 or not np.isfinite(e).all() or not np.isfinite(w).all()
            or (w<=0).any() or w.shape!=e.shape or len(d)!=len(e)):
        raise ValueError("Insufficient or invalid vote supervision")
    p=w/w.sum()
    state={}
    for key in EXTRAS:
        z=matrix(features,key)
        v=z[valid]
        mean=v.mean(0)
        sd=v.std(0).clip(min=1.e-4)
        mean[0],sd[0]=0.,1.
        x=((z-mean)/sd).clip(-4.,4.)
        mu,j=linearize(d,base,x)
        a=.5*j
        residual=e-.5*mu
        tau=max(.005,float(np.median(abs(residual))))
        # Local pseudo-Huber score and per-example curvature.
        den=np.hypot(tau,residual)
        g=a.T@(p*residual/den)
        h=(a.T*(p*tau*tau/den**3))@a
        lam=.5*float(np.trace(h))/len(g)+1.e-7
        beta=np.linalg.solve(h+lam*np.eye(len(g)),g)
        state[key]=dict(mean=mean,sd=sd,beta=beta,penalty=lam,tau=tau,
                     linearized_gain=float(g@beta-.5*beta@h@beta))
    return state


def estimate(d,base,x,head):
    score=((x-head["mean"])/head["sd"]).clip(-4.,4.)@head["beta"]
    return consensus(d,base,score)[0].clip(-.04,.04)


def fit(rows,vec,target,mask):
    ix=target["ix"][mask]
    r=rows[ix]
    e=SIGN*(target["truth"][mask].astype(float)-r[:,6:10])/scale(r[:,6:10].astype(float))
    state={}
    for k in ACTIVE:
        for a in (0,1):
            j,s=positions(r,k,a)
            score=r[j,4].astype(float)
            state[f"{k}_{a}"]=fit_heads(*evidence(vec[ix[j],s,:K],score),e[j,s],np.sqrt(score))
    return state


def predict(rows,vec,state):
    out={k:np.zeros((len(rows),4)) for k in ("weighted",*EXTRAS)}
    for k in ACTIVE:
        for a in (0,1):
            ids,sides=positions(rows,k,a)
            for start in range(0,len(ids),4096):
                j=ids[start:start+4096]
                s=sides[start:start+4096]
                d,b,x=evidence(vec[j,s,:K],rows[j,4].astype(float))
                out["weighted"][j,s]=SIGN[s]*consensus(d,b)[0].clip(-.04,.04)
                for key in EXTRAS:
                    out[key][j,s]=SIGN[s]*estimate(d,b,matrix(x,key),state[f"{k}_{a}"][key])
    return out
