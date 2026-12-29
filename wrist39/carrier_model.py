"""Learn signed, task-specific channel projections and isolate cross-phase evidence."""
import numpy as np

from .carrier_features import NAMES,WIDTH,D
from .phase_model import SIGN,refine
from .rank_model import ACTIVE,target_data
from .task_fit import design,scale,standard,ones,ridge

CROSS=("cross","harmonic","raw_cross","modulus")
KEYS=(*NAMES,*CROSS,"fft_abs","context_abs")
PAIR=("fft","context","cross")
FULL=(*NAMES[1:],"cross")
GROUPS=tuple((k,l,a) for k in ACTIVE for l in (3,4) for a in (0,1))
BASE=("single","contrast","prior")
PROBES=("joint","separate","neutral","amplitude","additive","fft","context","cross",
        "full",*("drop_"+k for k in FULL))
STACK=("stack",*("stack_drop_"+k for k in FULL))
ARMS=(*BASE,*PROBES,*STACK)


def phasors(carriers,level):
    if (level not in (3,4) or carriers.ndim!=4 or carriers.shape[1:]!=(D,WIDTH,2)
            or not np.isfinite(carriers).all()):
        raise ValueError("Expected finite signed branch readouts")
    m=16 if level==3 else WIDTH
    u=carriers[:,:,:m].astype(float)
    z=u[...,0]+1j*u[...,1]
    # A reliability floor prevents arbitrarily magnifying near-zero response.
    q=z/np.sqrt(abs(z)**2+.04)
    def real(a):
        return np.concatenate([a.real,a.imag],-1)
    def mixed(a,b):
        return np.column_stack((real(a*b.conj()),real(a*b)))
    parts={name:real(q[:,i]) for i,name in enumerate(NAMES)}
    raw,f,c=q[:,0],q[:,1],q[:,2]
    parts["cross"]=mixed(f,c)
    parts["harmonic"]=np.column_stack((real(f*f),real(c*c)))
    parts["raw_cross"]=mixed(raw,c)
    a,b=abs(f),abs(c)
    parts["modulus"]=np.column_stack((a*b,a*a*b,a*b*b,a*a*b*b))
    parts["fft_abs"]=np.column_stack((a,a*a))
    parts["context_abs"]=np.column_stack((b,b*b))
    return parts


def control(rows,profile,uncertainty,indices,sides):
    # Control for features of the old estimator, including fine image borders.
    r=rows[indices].astype(float)
    x=design(r)[0]
    z=profile[indices,sides,:,:6].reshape(len(indices),54).astype(float)
    u=uncertainty[indices,sides]
    return np.column_stack((x,z,np.log1p(10*u),SIGN[sides]))


def indices(rows,k,level,axis):
    if (k,level,axis) not in GROUPS:
        raise ValueError("Invalid class, scale or normal")
    ix=np.flatnonzero((rows[:,5]==k)&(rows[:,10]==level))
    return np.repeat(ix,2),np.tile([axis,axis+2],len(ix))


def fit_heads(x,parts,e,w):
    if (len(e)<60 or e.shape!=w.shape or (w<=0).any() or not np.isfinite(e).all()
            or not np.isfinite(w).all() or not np.isfinite(x).all() or set(parts)!=set(KEYS)):
        raise ValueError("Insufficient or malformed training data")
    p=w/w.sum()
    tau=max(.005,float(np.median(abs(e))))
    den=np.sqrt(tau*tau+e*e)
    target=e/den
    curvature=float(p@(tau*tau/den**3))
    n_eff=1./float(p@p)
    # Each measurement is residualized against the same non-phase nuisance basis.
    base,xs=standard(x,p)
    base=ones(base)
    all_z=np.column_stack([parts[key] for key in KEYS])
    if not np.isfinite(all_z).all():
        raise ValueError("Nonfinite branch input")
    z,stats=standard(all_z,p)
    proj=ridge(base,z,p,.03)
    h=z-base@proj
    heads={}
    start=0
    for key in KEYS:
        d=parts[key].shape[1]
        sl=slice(start,start+d)
        v=h[:,sl]
        wt=v.T*p
        penalty=.18+2.*d/n_eff
        beta=np.linalg.solve(wt@v+np.eye(d)*penalty,wt@target)/curvature
        # Factorization avoids storing a separate full projection matrix for each head.
        heads[key]=dict(stats=stats[:,sl],beta=beta,adjust=proj[:,sl]@beta,
                        penalty=penalty,coefficient_norm=float(np.linalg.norm(beta)))
        start+=d
    return dict(n=len(e),n_eff=n_eff,tau=tau,curvature=curvature,xs=xs,heads=heads)


def apply_heads(model,x,parts,keys):
    base=ones(standard(x,None,model["xs"])[0])
    result={}
    for k in keys:
        h=model["heads"][k]
        z=standard(parts[k],None,h["stats"])[0]
        result[k]=(z@h["beta"]-base@h["adjust"]).clip(-.04,.04)
    return result


def fit(rows,profiles,u,carriers,target,mask):
    ix=target["ix"][mask]
    r=rows[ix]
    y=SIGN*(target["truth"][mask].astype(float)-r[:,6:10])/scale(r[:,6:10].astype(float))
    state={}
    for k,level,a in GROUPS:
        j,s=indices(r,k,level,a)
        i=ix[j]
        x=control(rows,profiles,u,i,s)
        z=phasors(carriers[i,s],level)
        state[f"{k}_{level}_{a}"]=fit_heads(x,z,y[j,s],np.sqrt(r[j,4].astype(float)))
    return state


def predict(rows,profiles,u,carriers,state,keys=KEYS):
    if (not keys or not set(keys)<=set(KEYS) or len(keys)!=len(set(keys))
            or carriers.shape!=(len(rows),4,D,WIDTH,2) or u.shape!=(len(rows),4)
            or profiles.shape!=(len(rows),4,9,16)):
        raise ValueError("Invalid channel selection or alignment")
    output={k:np.zeros((len(rows),4)) for k in keys}
    for k,level,a in GROUPS:
        ids,sides=indices(rows,k,level,a)
        for start in range(0,len(ids),4096):
            i=ids[start:start+4096]
            s=sides[start:start+4096]
            x=control(rows,profiles,u,i,s)
            parts=phasors(carriers[i,s],level)
            for name,v in apply_heads(state[f"{k}_{level}_{a}"],x,parts,keys).items():
                output[name][i,s]=v*SIGN[s]
    return output


def crossfit(data,profiles,u,carriers,folds,check):
    rows=data["rows"]
    _,_,_,f,truth,ix,_=target_data(data,folds)
    target=dict(ix=ix,truth=truth,fold=f)
    assignment=np.repeat(folds,np.diff(data["offsets"]))
    if set(f)!={0,1,2,3} or not np.array_equal(assignment[ix],f):
        raise ValueError("Inconsistent training patients")
    out={k:np.zeros((len(rows),4)) for k in KEYS}
    for j in range(4):
        check()
        state=fit(rows,profiles,u,carriers,target,f!=j)
        take=assignment==j
        val=predict(rows[take],profiles[take],u[take],carriers[take],state)
        for k,v in val.items():
            out[k][take]=v
    check()
    final=fit(rows,profiles,u,carriers,target,np.ones(len(ix),bool))
    return final,out,target


def stack_weights(x,e,w):
    """Bounded nonnegative robust regression on patient-out-of-fold increments."""
    if (x.shape!=(len(e),len(FULL)) or e.shape!=w.shape or not len(e) or (w<=0).any()
            or not all(np.isfinite(v).all() for v in (x,e,w))):
        raise ValueError("Malformed out-of-fold channel predictions")
    p=w/w.sum()
    tau=max(.005,float(np.median(abs(e))))
    penalty=.15*((x*x).T@p)+1.e-10
    hessian=(x.T*p)@x+np.diag(penalty)
    # Trace bounds the largest eigenvalue of the PSD majorizer.
    lr=1./np.trace(hessian)
    a=np.zeros(len(FULL))
    def objective(err,b):
        return float(p@(tau*(np.sqrt(tau*tau+err*err)-tau))+.5*penalty@(b*b))
    for _ in range(120):
        err=e-x@a
        gradient=penalty*a-x.T@(p*err*tau/np.sqrt(tau*tau+err*err))
        a=(a-lr*gradient).clip(0.,1.)
    before=objective(e,0*a)
    after=objective(e-x@a,a)
    if after>before+1.e-12:
        raise ValueError("Stack objective increased")
    return dict(weights=a,pre=before,post=after,tau=tau,steps=120,
                initial_gradient=-(x.T@(p*e*tau/np.sqrt(tau*tau+e*e))))


def stack(rows,prior,out,target):
    ix=target["ix"]
    r=rows[ix]
    error=(target["truth"].astype(float)-prior[ix,:4])/scale(r[:,6:10].astype(float))
    state={}
    for k in ACTIVE:
        for a in (0,1):
            use=r[:,5]==k
            x=np.column_stack([out[key][ix[use],a::2].ravel() for key in FULL])
            e=error[use,a::2].ravel()
            w=np.repeat(np.sqrt(r[use,4].astype(float)),2)
            state[f"{k}_{a}"]=stack_weights(x,e,w)
    return state


def prior_shift(rows,old,axis):
    # Prior verified class route: protected single plus contrast on fracture and image on text.
    b=axis["single"].clip(-.15,.15).copy()
    k=rows[:,5]==2
    b[k]+=.5*old["contrast"][k]
    k=rows[:,5]==7
    b[k]+=axis["image"][k]
    return b.clip(-.15,.15)


def composition(arm):
    if arm=="joint":
        return PAIR
    if arm=="separate":
        return ("fft","context","harmonic")
    if arm=="neutral":
        return ("input","context","raw_cross")
    if arm=="amplitude":
        return ("fft_abs","context_abs","modulus")
    if arm=="additive":
        return PAIR[:2]
    if arm in ("fft","context","cross"):
        return (arm,)
    if arm=="full" or arm.startswith("drop_"):
        return tuple(k for k in FULL if arm!="drop_"+k)
    if arm in STACK:
        return tuple(k for k in FULL if arm!="stack_drop_"+k)
    raise ValueError("Invalid readout combination")


def replay(rows,off,axis,old,out,stacking,arm,ij=None):
    if arm not in ARMS:
        raise ValueError("Unknown treatment")
    b=prior_shift(rows,old,axis)
    if arm in ("single","contrast"):
        b=axis["single"].clip(-.15,.15).copy()
        if arm=="contrast":
            b+=old["contrast"]*.5
    elif arm not in BASE:
        keys=composition(arm)
        if arm in STACK:
            for k in ACTIVE:
                keep=rows[:,5]==k
                for a in (0,1):
                    beta=stacking[f"{k}_{a}"]["weights"]
                    b[keep,a::2]+=sum(beta[FULL.index(key)]*out[key][keep,a::2] for key in keys)
        else:
            # Same absolute coefficient in every fixed ablation, including leave-one-out.
            b+=.25*sum(out[key] for key in keys)
    return refine(rows,off,dict(single=b),"single",{2:0.,7:0.},ij)
