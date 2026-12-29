"""Training-only, patient-fold conditional regression on retained detections."""
import numpy as np

from .task_features import HEAD,GRID,MAPS,WIDTH

CHOICES=("none","half","all")
ARMS=("geometry","single","neutral",*CHOICES,"pooled_half","pooled","raw","task","quality")
D=GRID**2


def scale(box):
    size=(box[:,2:4]-box[:,:2]).clip(min=1.)
    return np.tile(size,(1,2))


def iou(a,b):
    overlap=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    union=(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-overlap
    return overlap/np.maximum(union,1e-7)


def samples(data,folds):
    row,gt,off=(data[k] for k in ("rows","gt","offsets"))
    if len(folds)+1!=len(off) or set(folds)!={0,1,2,3}:
        raise ValueError("Expected four complete training folds")
    bounds=np.searchsorted(gt[:,0],np.arange(len(off)))
    if not np.all(np.diff(gt[:,0])>=0):
        raise ValueError("Unordered labels")
    ix,truth,groups=[],[],[]
    for j,(lo,hi) in enumerate(zip(off[:-1],off[1:])):
        for obj in gt[bounds[j]:bounds[j+1]]:
            k=int(obj[1])
            if k not in HEAD:
                continue
            valid=np.flatnonzero((row[lo:hi,5]==k)&(row[lo:hi,10]<5))+lo
            if not len(valid):
                continue
            # Each GT nominates the highest-confidence same-class survivor above IoU 0.3.
            valid=valid[iou(row[valid,6:10],obj[2:])>=.30]
            if not len(valid):
                continue
            pick=int(valid[np.argmax(row[valid,4])])
            if len(ix) and pick in ix[-(bounds[j+1]-bounds[j]):]:
                continue
            ix.append(pick)
            truth.append(obj[2:])
            groups.append(folds[j])
    if not ix:
        raise ValueError("No matched train detections")
    rows=row[ix].astype(float)
    boxes=rows[:,6:10]
    Y=((np.array(truth)-boxes)/scale(boxes)).clip(-.25,.25)
    return rows,Y,np.sqrt(rows[:,4]),np.array(groups),np.array(truth),np.array(ix)


def design(rows):
    if rows.ndim!=2 or rows.shape[1]!=WIDTH or not np.isfinite(rows).all():
        raise ValueError("Invalid ROI feature matrix")
    b=rows[:,6:10]
    s=scale(b)
    maps=rows[:,12:].reshape(len(rows),len(MAPS),D)
    x=np.column_stack((np.log(s[:,:2]),np.log(rows[:,4].clip(min=.001)),rows[:,10],
                       (b-rows[:,:4])/s,maps[:,0],maps[:,1]))
    return x,dict(zip(MAPS[2:],maps[:,2:].transpose(1,0,2),strict=True))


def standard(x,p,stats=None):
    if stats is None:
        mean=p@x
        sd=np.sqrt(p@((x-mean)**2)).clip(min=1e-5)
        stats=np.stack([mean,sd])
    return ((x-stats[0])/stats[1]).clip(-5,5),stats


def ridge(x,y,p,rate):
    penalty=np.eye(x.shape[1])*rate
    penalty[0,0]=0
    wt=x.T*p
    return np.linalg.solve(wt@x+penalty,wt@y)


def ones(x):
    return np.column_stack((np.ones(len(x)),x))


def fit_base(x,y,w,ids):
    out=np.zeros_like(y)
    models={}
    for k in HEAD:
        ix=ids==k
        if ix.sum()<30:
            raise ValueError("Insufficient independent calibration examples")
        p=w[ix]/w[ix].sum()
        xx,stats=standard(x[ix],p)
        beta=ridge(ones(xx),y[ix],p,.08)
        out[ix]=ones(xx)@beta
        models[k]=dict(stats=stats,beta=beta)
    return models,out


def base_predict(models,x,ids):
    out=np.zeros((len(x),4))
    for k,m in models.items():
        ix=ids==k
        out[ix]=ones(standard(x[ix],None,m["stats"])[0])@m["beta"]
    return out


def fit_extra(x,z,e,w,project):
    p=w/w.sum()
    xx,xstats=standard(x,p)
    zz,zstats=standard(z,p)
    proj=ridge(ones(xx),zz,p,.02) if project else np.zeros((x.shape[1]+1,z.shape[1]))
    h=zz-ones(xx)@proj
    # No free intercept for a cross-branch increment.
    a=h.T*p
    beta=np.linalg.solve(a@h+.08*np.eye(h.shape[1]),a@e)
    return dict(xs=xstats,zs=zstats,proj=proj,beta=beta)


def extra_features(m,x,z):
    xx=standard(x,None,m["xs"])[0]
    zz=standard(z,None,m["zs"])[0]
    return zz-ones(xx)@m["proj"]


def optimum(e,d,w):
    norm=float(w@(d*d).sum(1))
    dot=float(w@(e*d).sum(1))
    gain=float(np.clip(dot/norm,0,1)) if norm>1e-14 else 0.
    return gain,(2*gain*dot-gain**2*norm)/w.sum()


def quality_gain(boxes,truth,b,d,w):
    # Integral over uniformly jittered 0.50,...,0.95 thresholds.
    def value(t):
        pred=boxes+scale(boxes)*(b+t*d).clip(-.15,.15)
        return float(w@np.clip((iou(pred,truth)-.475)/.5,0,1)/w.sum())
    start=value(0.)
    return max(((a,value(a)-start) for a in (0.,.25,.5,.75,1.)),key=lambda t:t[1])


def fit_fold(rows,y,w,train,test):
    ids=rows[:,5]
    x,z=design(rows)
    base,fitted=fit_base(x[train],y[train],w[train],ids[train])
    b=base_predict(base,x[test],ids[test])
    e=y[train]-fitted
    models={}
    outputs={}
    cosines={}
    for kind in ("class","pooled","raw"):
        for name,signal in z.items():
            if name=="neutral" and kind!="class":
                continue
            key=kind+"_"+name
            d=np.zeros_like(b)
            models[key]={}
            for k in ((-1,) if kind=="pooled" else HEAD):
                u=(ids[train]==k)|(k==-1)
                v=(ids[test]==k)|(k==-1)
                m=fit_extra(x[train][u],signal[train][u],e[u],w[train][u],kind!="raw")
                models[key][k]=m
                d[v]=extra_features(m,x[test][v],signal[test][v])@m["beta"]
                if kind=="pooled":
                    h=extra_features(m,x[train],signal[train])
                    # Class gradients at a shared, non-optimal point: zero incremental head.
                    grads=[]
                    for cls in HEAD:
                        mask=ids[train]==cls
                        g=(h[mask].T*w[train][mask])@e[mask]
                        grads.append(g.ravel()/max(np.linalg.norm(g),1e-14))
                    cosines[name]=np.array(grads)@np.array(grads).T
            outputs[key]=d
    return b,outputs,dict(base=base,models=models),cosines


def fit(data,folds):
    rows,y,w,groups,truth,ix=samples(data,folds)
    oof=np.zeros_like(y)
    delta={}
    cosines=[]
    for f in range(4):
        test=groups==f
        b,d,_,cos=fit_fold(rows,y,w,~test,test)
        oof[test]=b
        cosines.append(cos)
        for key,val in d.items():
            delta.setdefault(key,np.zeros_like(y))[test]=val
    all_rows=np.ones(len(rows),bool)
    _,_,models,full_cos=fit_fold(rows,y,w,all_rows,all_rows)
    report=dict(counts={},fold_cosines=cosines,full_cosines=full_cos,choices={},scores={})
    plan={}
    for cls in HEAD:
        valid=rows[:,5]==cls
        report["counts"][cls]=np.bincount(groups[valid],minlength=4).tolist()
        if min(report["counts"][cls])<5:
            raise ValueError("Sparse training fold")
        err=y[valid]-oof[valid]
        scores={k:optimum(err,d[valid],w[valid]) for k,d in delta.items()}
        quality={k:quality_gain(rows[valid,6:10],truth[valid],oof[valid],delta[k][valid],w[valid])
                 for k in ("class_"+a for a in CHOICES)}
        report["scores"][cls]=dict(loss=scores,quality=quality)
        plan[cls]={}
        for mode in ARMS[2:]:
            kind="pooled" if mode.startswith("pooled") else "raw" if mode=="raw" else "class"
            names=(mode,) if mode in (*CHOICES,"neutral") else ("half",) if mode=="pooled_half" else CHOICES
            metric=quality if mode=="quality" else scores
            key=max((kind+"_"+a for a in names),key=lambda k:metric[k][1])
            plan[cls][mode]=dict(key=key,gain=metric[key][0],improvement=metric[key][1])
    report["choices"]=plan
    models["plan"]=plan
    return models,report,dict(selected=ix,target=y,weight=w,fold=groups,truth=truth,base=oof,**delta)


def coordinates(rows,models,mode):
    if mode not in ARMS:
        raise ValueError("Unknown refinement")
    eligible=np.isin(rows[:,5],HEAD)&(rows[:,10]<5)
    result=rows[:,:4].copy()
    selected=rows[eligible].astype(float)
    pos=selected[:,6:10]
    if mode!="geometry":
        x,z=design(selected)
        ids=selected[:,5]
        shift=base_predict(models["base"],x,ids)
        if mode!="single":
            for k in HEAD:
                pick=models["plan"][k][mode]
                key=pick["key"]
                branch=models["models"][key]
                m=branch[-1 if -1 in branch else k]
                v=ids==k
                h=extra_features(m,x[v],z[key.split("_")[1]][v])
                shift[v]+=pick["gain"]*(h@m["beta"])
        pos=pos+scale(pos)*shift.clip(-.15,.15)
    result[eligible]=pos
    if not np.isfinite(result).all() or np.any(result[:,2:]<=result[:,:2]):
        raise ValueError("Malformed box after refinement")
    return result
