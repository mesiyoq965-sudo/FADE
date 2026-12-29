"""Exploratory per-box mixing trained with a first-order ranking objective."""
import numpy as np
import torch

from .rank_model import HEAD,fit_split,lookup,predict_parts,compose,target_data
from .task_eval import Matcher,pairs,enforce
from .task_fit import design,extra_features,scale

TYPES=("adaptive","fixed","neutral")
ARMS=("influence","fixed","neutral","forced","free","peri_force")


def leverage(q):
    """Gradient of unnormalised non-interpolated AP at each threshold."""
    if q.ndim!=2 or not len(q) or not np.isfinite(q).all() or (q<0).any() or (q>1).any():
        raise ValueError("Expected nonempty match probabilities")
    rank=np.arange(1,len(q)+1)[:,None]
    terms=q/rank
    return (np.cumsum(q,axis=0)+q)/rank+np.cumsum(terms[::-1],axis=0)[::-1]-terms


def rank_weights(rows,hits,allowed):
    weights=np.zeros(hits.shape,float)
    for k in HEAD:
        ix=np.flatnonzero((rows[:,5]==k)&allowed)
        order=ix[np.argsort(-rows[ix,4],kind="stable")]
        weights[order]=leverage(hits[order].astype(float))
    return weights


def overlap(p,t):
    inter=(torch.minimum(p[:,2:],t[:,2:])-torch.maximum(p[:,:2],t[:,:2])).clamp(min=0).prod(1)
    return inter/((p[:,2:]-p[:,:2]).prod(1)+(t[:,2:]-t[:,:2]).prod(1)-inter).clamp_min(1e-7)


def descriptors(x,z,state,k,u,conf):
    cal=state["cal"][k]
    uncertainty=lookup(cal,u)
    logit=np.log(conf.clip(.001,.999)/(1-conf.clip(.001,.999)))
    gate=np.column_stack([np.ones(len(x)),np.log(uncertainty.mean(1)),logit/4])
    maps=[extra_features(state["heads"][k]["u_"+name],x,z[name]) for name in ("none","all","neutral")]
    return (*maps,gate,uncertainty)


def route(mode,h0,h1,hx,gate,theta):
    if mode=="neutral":
        return hx
    if mode=="fixed":
        return (h0+h1)*.5
    if mode!="adaptive":
        raise ValueError("Unknown mixer")
    z=gate@theta
    alpha=z.sigmoid() if isinstance(z,torch.Tensor) else 1/(1+np.exp(-z.clip(-40,40)))
    return h0+(h1-h0)*alpha[:,None]


def learn(mode,desc,boxes,target,score_weight,avg):
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32)
    h0,h1,hx,gate,ratio=map(tensor,desc)
    box,truth,w=map(tensor,(boxes,target,score_weight))
    size=tensor(scale(boxes))
    b=torch.zeros((h0.shape[1],4),requires_grad=True)
    theta=torch.zeros(3,requires_grad=True)
    # Nominal shifts in fractions of box dimensions. Limit each update to 2.5%.
    optimizer=torch.optim.Adam([dict(params=[b],lr=.03),dict(params=[theta],lr=.06)])
    tau=(.015+.45*avg*ratio.mean(1)).clamp(.02,.095)
    thresholds=torch.linspace(.50,.95,10)
    w=w/w.sum().clamp_min(1e-8)
    def objective():
        h=route(mode,h0,h1,hx,gate,theta)
        shift=.025*torch.tanh((h@b)*ratio)
        quality=overlap(box+size*shift,truth)
        soft=((quality[:,None]-thresholds)/tau[:,None]).sigmoid()
        return -(w*soft).sum()+.003*b.square().mean()+.0001*theta.square().sum()+3*shift.square().mean()
    start=float(objective().detach())
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss=objective()
        loss.backward()
        optimizer.step()
    finish=float(objective().detach())
    if not np.isfinite(finish) or finish>start+1e-5:
        raise ValueError("Invalid ranking optimisation")
    return dict(theta=theta.detach().numpy().astype(float),beta=b.detach().numpy().astype(float),
                initial=start,final=finish)


def predict(state,rows,u):
    parts=predict_parts(rows,u,state)
    base=compose(rows,parts,"single",0.)
    out={k:np.zeros((len(rows),4),float) for k in TYPES}
    coeff=np.zeros(len(rows),float)
    for k in HEAD:
        ok=(rows[:,5]==k)&(rows[:,10]<5)
        active=rows[ok].astype(float)
        x,z=design(active)
        h0,h1,hx,gate,ratio=descriptors(x,z,state,k,u[ok],active[:,4])
        for mode in TYPES:
            m=state["mix"][k][mode]
            h=route(mode,h0,h1,hx,gate,m["theta"])
            out[mode][ok]=.025*np.tanh((h@m["beta"])*ratio)
            if mode=="adaptive":
                coeff[ok]=1/(1+np.exp(-(gate@m["theta"]).clip(-40,40)))
    return base,out,coeff


def train(data,u,folds,check):
    rows,off=data["rows"],data["offsets"]
    imagefold=np.repeat(folds,np.diff(off))
    sample=target_data(data,folds)
    r,y,w,f,truth,ix,original=sample
    matcher=Matcher(data)
    ij=pairs(rows,off)
    base=np.zeros((len(rows),4),np.float32)
    out={k:np.zeros((len(rows),4),float) for k in TYPES}
    trace=[]
    for j in (0,1,2,3,-1):
        check()
        keep=f!=j
        allowed=imagefold!=j
        state=fit_split(data,u,sample,keep)
        part=predict_parts(rows,u,state)
        pos=compose(rows,part,"single",0.)
        initial,_=enforce(rows,pos,ij)
        # Matching is per image. Only fit-fold rows enter the ranking or the optimiser.
        hits=matcher.match(initial)
        weights=rank_weights(rows,hits,allowed)
        state["mix"]={}
        for k in HEAD:
            index=ix[keep&(r[:,5]==k)]
            active=rows[index].astype(float)
            x,z=design(active)
            desc=descriptors(x,z,state,k,u[index],active[:,4])
            state["mix"][k]={mode:learn(mode,desc,pos[index],truth[keep&(r[:,5]==k)],
                                       weights[index],state["cal"][k]["avg"]) for mode in TYPES}
        trace.append(state["mix"])
        if j!=-1:
            b,d,_=predict(state,rows[~allowed],u[~allowed])
            base[~allowed]=b
            for name,v in d.items():
                out[name][~allowed]=v
    return state,base,out,trace


def combine(rows,base,delta,mode,gain):
    xy=base.astype(float)
    if mode!="single":
        xy+=gain*scale(xy)*delta[mode]
    return xy.astype(np.float32)


def coordinates(rows,base,delta,policy,arm):
    if arm not in ARMS:
        raise ValueError("Unknown influence variant")
    res=rows[:,:4].copy()
    for k in HEAD:
        pick=policy[arm][k]
        if pick["key"]=="anchor":
            continue
        ok=(rows[:,5]==k)&(rows[:,10]<5)
        xy=combine(rows,base,delta,pick["key"],pick["gain"])
        res[ok]=xy[ok]
    return res
