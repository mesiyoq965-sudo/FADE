"""Axis-specific signed displacement, local phase alignment and paired-side regression."""
import numpy as np

from .phase_model import SIGN,base_shift,refine
from .rank_model import ACTIVE,target_data
from .task_fit import fit_base,scale,design,standard

# Same per-side budget in full, separate, neutral and difference variants.
BLOCKS={"calibration":(0,), "image":(0,1), "phase_only":(2,3,4,5),
        "separate":(0,1,2,3,6,7), "neutral":(0,1,8,3,9,10),
        "difference":(0,1,2,3,4,11), "joint":(0,1,2,3,4,5)}
HEADS=(*BLOCKS,"shared","uncoupled","no_shift","no_phase_shift")
ARMS=("single","contrast","previous","shrink",*HEADS,"lr","tb")
STEPS=(.25,.5,1.)
MIRROR=np.array([2,3,0,1])
SIDE=np.array([[0,2],[1,3]])


def sample(profiles,t):
    """Interpolate the nine training-independent outward samples without extrapolation."""
    if (profiles.ndim!=4 or profiles.shape[1:3]!=(4,9) or t.shape!=profiles.shape[:2]
            or not np.isfinite(t).all()):
        raise ValueError("Invalid normal sampling grid")
    idx=(t+4.).clip(0,8)
    i=np.minimum(idx.astype(np.int64),7)
    r=np.arange(len(i))[:,None]
    s=np.arange(4)
    weight=(idx-i)[...,None]
    return profiles[r,s,i]*(1.-weight)+profiles[r,s,i+1]*weight


def phasors(z):
    f=z[...,6]+1j*z[...,7]
    c=z[...,8]+1j*z[...,9]
    x=z[...,12]+1j*z[...,13]
    diff=z[...,10]+1j*z[...,11]
    neutral=z[...,14]+1j*z[...,15]
    return np.stack([f,c,diff,f*c,f*f,c*c,x,neutral,x*c,diff*diff],axis=-1)


def reference(profiles,target,step,w,shared):
    """A template is learned only from the current fitting patients, in the GT frame."""
    u=target/step
    valid=np.abs(u)<=3.
    z=phasors(sample(profiles,u))
    a=w[:,None]*valid
    groups=([0,1,2,3],) if shared else SIDE
    ref=np.zeros((4,z.shape[-1]),complex)
    for js in groups:
        score=a[:,js]
        if (score>0).sum()<30:
            raise ValueError("Not enough in-range boundary samples")
        ref[js]=(score[...,None]*z[:,js]).sum((0,1))/score.sum()
    return np.stack([ref.real,ref.imag],-1)


def tangent(q,dq,ref):
    # For q(t)=a*exp(i*(phi+omega*t)), use a damped rotation-to-template step.
    dot=(q.conj()*ref)
    omega=(q.conj()*dq).imag
    energy=(q.real**2+q.imag**2)
    rate=omega/(energy+.04)
    score=dot.imag*rate/(rate**2+.04)
    return np.stack([score,dot.imag,dot.real,rate],-1)


def features(rows,profiles,base,u,ref):
    if (profiles.shape!=(len(rows),4,9,16) or not np.isfinite(profiles).all()
            or base.shape!=(len(rows),4) or u.shape!=base.shape or (u<0).any()
            or not np.isfinite(u).all() or not np.isfinite(base).all()):
        raise ValueError("Invalid phase or coordinate data")
    size=scale(rows[:,6:10])
    step=np.maximum(.035,1./size)
    shift=SIGN*base.clip(-.15,.15)
    pos=(shift/step).clip(-3.,3.)
    mid=sample(profiles,pos)
    left,right=sample(profiles,pos-1),sample(profiles,pos+1)
    x=phasors(mid)
    dx=.5*(phasors(right)-phasors(left))
    z=tangent(x,dx,ref[None,:,:,0]+1j*ref[None,:,:,1])
    delta=SIGN*(rows[:,6:10]-rows[:,:4])/size
    score=np.broadcast_to(np.log(rows[:,4:5].clip(min=.001)),size.shape)
    dist=np.log1p(10*u)
    geo=np.stack([shift,delta,dist,np.log(size),score,shift*dist,shift*score],-1)
    im=np.concatenate([mid[...,:6],(right-left)[...,:6]*.5,
                       (right+left-2*mid)[...,1:6:3]],-1)
    return [geo,im,*[z[:,:,j] for j in range(z.shape[2])]]


def design_head(parts,key):
    if key in ("uncoupled","shared"):
        key="joint"
    if key in ("no_shift","no_phase_shift"):
        ids=BLOCKS["joint" if key=="no_shift" else "image"][1:]
    else:
        ids=BLOCKS[key]
    return np.concatenate([parts[i] for i in ids],axis=-1)


def split_pairs(z,uncoupled=False):
    if uncoupled:
        return z
    other=z[:,MIRROR]
    return np.concatenate([.5*(z+other),.5*(z-other)],-1)


def fit_axis(z,e,w,js):
    # Robust local score and curvature. The inverse curvature restores units.
    a=z[:,js].reshape(-1,z.shape[-1])
    y=e[:,js].ravel()
    p=np.repeat(w,len(js))
    p=p/p.sum()
    tau=max(.005,float(np.median(abs(y))))
    den=np.sqrt(y*y+tau*tau)
    score=y/den
    curvature=float(p@(tau*tau/den**3))
    xx,stats=standard(a,p)
    xx=np.column_stack([np.ones(len(xx)),xx])
    penalty=np.eye(xx.shape[1])*.35
    penalty[0,0]=.04
    wt=xx.T*p
    beta=np.linalg.solve(wt@xx+penalty,wt@score)
    return dict(tau=tau,curvature=curvature,stats=stats,beta=beta,count=len(y))


def project_axis(model,z,js):
    a=z[:,js].reshape(-1,z.shape[-1])
    x=standard(a,None,model["stats"])[0]
    value=model["beta"][0]+x@model["beta"][1:]
    return (value.reshape(len(z),len(js))/model["curvature"]).clip(-.04,.04)


def groups(key):
    return ([0,1,2,3],) if key=="shared" else SIDE


def nested_base(sample,train):
    r,y,w,group,_,_,_=sample
    x=design(r)[0]
    b=np.zeros_like(y)
    def fit(mask):
        return fit_base(x[mask],y[mask],w[mask],r[mask,5])[0]
    for j in np.unique(group[train]):
        hold=train&(group==j)
        b[hold]=base_shift(r[hold],fit(train&~hold))
    return fit(train),b


def fit(sample,train,profiles,u):
    r,y,w,_,truth,idx,_=sample
    base,b=nested_base(sample,train)
    state=dict(base=base,head={})
    for k in ACTIVE:
        keep=train&(r[:,5]==k)
        rows,ix,d=r[keep],idx[keep],b[keep]
        size=scale(rows[:,6:10])
        target=SIGN*(truth[keep]-rows[:,6:10])/size
        error=target-SIGN*d.clip(-.15,.15)
        model=state["head"][k]=dict(heads={},templates={})
        for label in ("split","shared"):
            ref=reference(profiles[ix],target,np.maximum(.035,1./size),w[keep],label=="shared")
            model["templates"][label]=ref
            parts=features(rows,profiles[ix],d,u[ix],ref)
            for key in HEADS:
                if (key=="shared")!=(label=="shared"):
                    continue
                z=split_pairs(design_head(parts,key),key=="uncoupled")
                model["heads"][key]={j:fit_axis(z,error,w[keep],js) for j,js in enumerate(groups(key))}
    return state


def predict(rows,profiles,u,state,keys=HEADS):
    if not keys or len(set(keys))!=len(keys) or not set(keys)<=set(HEADS):
        raise ValueError("Expected known, distinct axial heads")
    out={k:np.zeros((len(rows),4),float) for k in keys}
    b=base_shift(rows,state["base"])
    for k in ACTIVE:
        keep=(rows[:,5]==k)&(rows[:,10]<5)
        model=state["head"][k]
        ids=np.flatnonzero(keep)
        for start in range(0,len(ids),4096):
            ix=ids[start:start+4096]
            for name in ("split","shared"):
                need=[key for key in keys if (key=="shared")==(name=="shared")]
                if not need:
                    continue
                parts=features(rows[ix].astype(float),profiles[ix],b[ix],u[ix],model["templates"][name])
                for key in need:
                    z=split_pairs(design_head(parts,key),key=="uncoupled")
                    for j,js in enumerate(groups(key)):
                        m=model["heads"][key][j]
                        out[key][np.ix_(ix,js)]=project_axis(m,z,js)*SIGN[js]
    return dict(single=b,**out)


def crossfit(data,profiles,u,folds,check):
    sample=target_data(data,folds)
    _,_,_,group,truth,ix,_=sample
    rows=data["rows"]
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if not np.array_equal(assignment[ix],group) or set(group)!={0,1,2,3}:
        raise ValueError("Invalid patient folds")
    out={k:np.zeros((len(rows),4),float) for k in ("single",*HEADS)}
    for j in range(4):
        check()
        state=fit(sample,group!=j,profiles,u)
        take=assignment==j
        for name,value in predict(rows[take],profiles[take],u[take],state).items():
            out[name][take]=value
    check()
    state=fit(sample,np.ones(len(ix),bool),profiles,u)
    return state,out,dict(ix=ix,truth=truth,fold=group)


def replay(rows,off,out,previous,arm,gains,ij):
    if arm not in ARMS:
        raise ValueError("Unknown axis experiment")
    delta=np.zeros_like(out["single"])
    if arm in ("previous","contrast"):
        delta=previous["contrast"]*.5
        if arm=="previous":
            from .phase_gate import trust
            delta=delta*trust(previous["contrast"],previous["joint"])
    elif arm=="shrink":
        delta=-out["single"]*.5
    elif arm!="single":
        key="joint" if arm in ("lr","tb") else arm
        if set(gains)!=set(ACTIVE) or any(v not in STEPS for v in gains.values()):
            raise ValueError("Invalid step")
        for k in ACTIVE:
            j=rows[:,5]==k
            delta[j]=out[key][j]*gains[k]
        if arm in ("lr","tb"):
            delta[:,SIDE[int(arm=="lr")]]=0.
    return refine(rows,off,dict(single=out["single"],joint=delta),"joint",{k:1. for k in ACTIVE},ij)
