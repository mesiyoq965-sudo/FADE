"""Class-specific outward displacement heads, shared across the four oriented sides."""
import numpy as np

from .rank_model import ACTIVE,calibrate,lookup,target_data
from .task_fit import base_predict,design,fit_base,scale,standard,ones,ridge
from .task_eval import enforce,pairs
from .phase_features import BINS,D

SIGN=np.array([-1.,-1.,1.,1.])
CHANNELS={
    "gradient":(0,1,2),
    "contrast":(3,4,5),
    "image":tuple(range(6)),
    "phase":tuple(range(6,12)),
    "no_gradient":tuple(range(3,12)),
    "no_contrast":(0,1,2,*range(6,12)),
    "neutral":(*range(6),12,13,8,9,14,15),
    "separate":(*range(10),16,17),
    "joint":tuple(range(12)),
}
PRIMARY=("joint","neutral","image","separate")
STEPS=(.25,.5,1.)
FIXED=.5


def base_shift(rows,base):
    valid=(rows[:,10]<5)&np.isin(rows[:,5],ACTIVE)
    z=np.zeros((len(rows),4))
    if valid.any():
        x=design(rows[valid].astype(float))[0]
        z[valid]=base_predict(base,x,rows[valid,5])
    return z


def signals(rows,profiles,b,u):
    if (profiles.shape!=(len(rows),4,BINS,D) or b.shape!=u.shape or b.shape!=(len(rows),4)
            or not np.isfinite(profiles).all() or not np.isfinite(u).all() or np.any(u<0)):
        raise ValueError("Malformed boundary data")
    # Two within-frequency harmonics as a non-interacting control of identical width.
    f,g=profiles[...,6],profiles[...,7]
    z=np.concatenate([profiles,(f*f-g*g)[...,None],(2*f*g)[...,None]],axis=-1)
    fields=z.reshape(len(rows)*4,BINS,-1).transpose(0,2,1).reshape(len(rows)*4,-1)
    x=design(rows.astype(float))[0]
    angle=np.tile(np.eye(4)[:,:3],(len(rows),1))
    basis=np.column_stack((np.repeat(x,4,axis=0),angle,(b*SIGN).ravel(),np.log1p(u.ravel())))
    return basis,fields.astype(float)


def columns(key):
    return (np.array(CHANNELS[key])[:,None]*BINS+np.arange(BINS)).ravel()


def project(x,z,p):
    a,xs=standard(x,p)
    v,zs=standard(z,p)
    coef=ridge(ones(a),v,p,.02)
    return dict(xs=xs,zs=zs,proj=coef),v-ones(a)@coef


def apply_projection(model,x,z):
    return standard(z,None,model["zs"])[0]-ones(standard(x,None,model["xs"])[0])@model["proj"]


def robust(h,y,p,threshold):
    coef=np.zeros(h.shape[1])
    for _ in range(4):
        w=p*np.minimum(1.,threshold/np.maximum(abs(y-h@coef),1e-9))
        a=h.T*w
        coef=np.linalg.solve(a@h+.12*np.eye(h.shape[1]),a@y)
    return coef


def fit(sample,train,profiles,u):
    r,y,w,_,truth,ix,orig=sample
    x=design(r[train])[0]
    base,b=fit_base(x,y[train],w[train],r[train,5])
    head={}
    for k in ACTIVE:
        mask=train&(r[:,5]==k)
        j=ix[mask]
        d=b[r[train,5]==k]
        cal=calibrate(u[j],orig[mask])
        factor=lookup(cal,u[j])
        xx,zz=signals(r[mask],profiles[j],d,u[j])
        p=np.repeat(w[mask]/w[mask].sum()/4,4)
        model,h=project(xx,zz,p)
        # Outward is positive on all sides. Use true, untruncated targets for robust fitting.
        err=(truth[mask]-r[mask,6:10])/scale(r[mask,6:10])-d.clip(-.15,.15)
        t=(err*SIGN/factor).ravel()
        tau=max(.01,float(np.median(abs(t)))*1.5)
        betas={key:robust(h[:,columns(key)],t,p,tau) for key in CHANNELS}
        head[k]=dict(**model,cal=cal,tau=tau,betas=betas,count=int(mask.sum()))
    return dict(base=base,head=head)


def predict(rows,profiles,u,state,keys=tuple(CHANNELS)):
    if not keys or not set(keys)<=set(CHANNELS) or len(keys)!=len(set(keys)):
        raise ValueError("Unknown or duplicate phase head")
    b=base_shift(rows,state["base"])
    out={a:np.zeros_like(b) for a in keys}
    for k in ACTIVE:
        keep=(rows[:,5]==k)&(rows[:,10]<5)
        if not keep.any():
            continue
        model=state["head"][k]
        x,z=signals(rows[keep],profiles[keep],b[keep],u[keep])
        h=apply_projection(model,x,z)
        factor=lookup(model["cal"],u[keep])
        for key in keys:
            value=h[:,columns(key)]@model["betas"][key]
            out[key][keep]=(value.reshape(-1,4)*factor).clip(-.06,.06)*SIGN
    return dict(single=b,**out)


def crossfit(data,profiles,u,folds,check):
    sample=target_data(data,folds)
    r,_,_,group,truth,ix,_=sample
    rows=data["rows"]
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if not np.array_equal(assignment[ix],group) or set(group)!={0,1,2,3}:
        raise ValueError("Fold assignment mismatch")
    oof={k:np.zeros((len(rows),4)) for k in ("single",*CHANNELS)}
    for f in range(4):
        check()
        state=fit(sample,group!=f,profiles,u)
        j=assignment==f
        result=predict(rows[j],profiles[j],u[j],state)
        for key,value in result.items():
            oof[key][j]=value
    state=fit(sample,np.ones(len(r),bool),profiles,u)
    return state,oof,dict(truth=truth,fold=group,ix=ix)


def proposal(rows,out,key,gains):
    if (key!="single" and key not in CHANNELS) or set(gains)!=set(ACTIVE):
        raise ValueError("Invalid displacement policy")
    xy=rows[:,:4].copy()
    for k in ACTIVE:
        gain=gains[k]
        if not np.isfinite(gain) or not 0<=gain<=1:
            raise ValueError("Invalid displacement gain")
        keep=(rows[:,5]==k)&(rows[:,10]<5)
        origin=rows[keep,6:10].astype(float)
        b=out["single"][keep].clip(-.15,.15)
        if key!="single":
            b=(b+gain*out[key][keep]).clip(-.15,.15)
        xy[keep]=origin+scale(origin)*b
    if not np.isfinite(xy).all() or (xy[:,2:]<=xy[:,:2]).any():
        raise ValueError("Non-finite or inverted proposal")
    return xy


def refine(rows,off,out,key,gains,ij=None):
    xy=proposal(rows,out,key,gains)
    pred,diag=enforce(rows,xy,pairs(rows,off) if ij is None else ij)
    keep=~np.isin(rows[:,5],ACTIVE)|(rows[:,10]==5)
    if not np.array_equal(pred[keep],rows[keep,:6]):
        raise ValueError("Locked proposal moved")
    img=np.repeat(np.arange(len(off)-1),np.diff(off))
    moved=img[(pred[:,:4]!=rows[:,:4]).any(1)]
    wanted=img[(xy!=rows[:,:4]).any(1)]
    diag.update(images=int(len(np.unique(moved))),reverted_images=int(len(np.setdiff1d(wanted,moved))))
    return pred,diag


def diagnostic(rows,target,single,shifted):
    result={}
    for k in ACTIVE:
        choose=rows[target["ix"],5]==k
        ix=target["ix"][choose]
        denom=scale(rows[ix,6:10].astype(float))
        e=SIGN*(target["truth"][choose]-single[ix,:4].astype(float))/denom
        d=SIGN*(shifted[ix,:4].astype(float)-single[ix,:4])/denom
        stats=[]
        for j in range(4):
            a,b=e[:,j],d[:,j]
            meaningful=(abs(a)*denom[:,j]>=1.)
            valid=meaningful&(b!=0)
            acc=float((a[valid]*b[valid]>0).mean()) if valid.any() else None
            stats.append(dict(n=len(a),eligible=int(meaningful.sum()),active=int(valid.sum()),accuracy=acc,
                mae_before=float(abs(a).mean()),mae_after=float(abs(a-b).mean()),
                mean_move=float(abs(b).mean()),dot=float((a*b).mean()),power=float((b*b).mean()),
                mse_drop=float((2*a*b-b*b).mean())))
        result[k]=stats
    return result
