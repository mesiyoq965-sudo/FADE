"""Keep all classifier ranks, locally limit new overlaps and check native-space AP."""
import numpy as np
import torch

from .task_features import TAIL,HEAD
from .task_fit import iou,coordinates
from .tail_audit import measure


def pairs(rows,offsets):
    # Sparse same-class pairs. Exclude static tail classes.
    ii=[]
    jj=[]
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        if hi-lo<2:
            continue
        a,b=np.triu_indices(hi-lo,1)
        ii.append(a+lo)
        jj.append(b+lo)
    if not ii:
        return np.empty((2,0),np.int64)
    a,b=np.concatenate(ii),np.concatenate(jj)
    use=(rows[a,5]==rows[b,5])&np.isin(rows[a,5],HEAD)
    return np.stack([a[use],b[use]])


def enforce(rows,xy,ij):
    """An overlap cannot get worse above the original NMS boundary, up to 1e-5."""
    a,b=ij
    base=rows[:,:4]
    limit=np.maximum(iou(base[a],base[b]),.7)+1e-5
    scale=np.ones(len(rows),dtype=np.float32)
    proposed=xy.copy()
    steps=0
    while True:
        bad=iou(proposed[a],proposed[b])>limit
        if steps==0:
            initial=int(bad.sum())
        if not bad.any():
            break
        affected=np.unique(np.r_[a[bad],b[bad]])
        movable=affected[np.any(proposed[affected]!=base[affected],axis=1)]
        if not len(movable) or steps>=801:
            raise ValueError("Unresolvable local overlaps")
        scale[movable]*=.5
        scale[scale<1./128]=0
        proposed[movable]=base[movable]+scale[movable,None]*(xy[movable]-base[movable])
        steps+=1
    result=rows[:,:6].copy()
    result[:,:4]=proposed
    static=np.isin(rows[:,5],TAIL)|(rows[:,10]==5)
    if not np.array_equal(result[static],rows[static,:6]) or not np.array_equal(result[:,4:],rows[:,4:6]):
        raise ValueError("Static labels, scores, tail or P5 moved")
    return result,dict(collisions=initial,attenuated=int((scale<1).sum()),restored=int((scale==0).sum()),
                       steps=steps,changed=int((proposed!=base).any(1).sum()))


def scale_native(box,info):
    x=box.copy()
    x-=info[:,[4,5,4,5]].astype(x.dtype)
    # CUDA's tensor / scalar path multiplies by a rounded FP32 reciprocal.
    # Array division can move an IoU from 0.6999988 to 0.7000015.
    x*=np.reciprocal(info[:,2:3].astype(x.dtype))
    return np.minimum(x.clip(min=0),info[:,[1,0,1,0]].astype(x.dtype))


class Matcher:
    """The local validator's greedy 10-threshold rule, vectorized across boxes."""
    def __init__(self,data):
        gt,self.offsets,self.info=(data[k] for k in ("gt","offsets","info"))
        self.gt=gt[:,1]
        self.images=np.repeat(np.arange(len(self.info)),np.diff(self.offsets))
        self.truth=scale_native(gt[:,2:],self.info[gt[:,0].astype(int)])
        bounds=np.searchsorted(gt[:,0],np.arange(len(self.offsets)))
        a,b=[],[]
        for s,(lo,hi) in enumerate(zip(self.offsets[:-1],self.offsets[1:])):
            if lo==hi or bounds[s]==bounds[s+1]:
                continue
            a.append(np.repeat(np.arange(bounds[s],bounds[s+1]),hi-lo))
            b.append(np.tile(np.arange(lo,hi),bounds[s+1]-bounds[s]))
        tgt,pred=np.concatenate(a),np.concatenate(b)
        use=self.gt[tgt]==data["rows"][pred,5]
        self.tgt,self.pred=tgt[use],pred[use]
        self.levels=torch.linspace(.5,.95,10).numpy()

    def match(self,rows):
        box=scale_native(rows[:,:4],self.info[self.images])
        overlap=iou(self.truth[self.tgt],box[self.pred])
        tp=np.zeros((len(rows),10),dtype=bool)
        for j,threshold in enumerate(self.levels):
            selected=np.flatnonzero(overlap>=threshold)
            im=self.images[self.pred[selected]]
            if not len(im):
                continue
            cuts=np.r_[0,np.flatnonzero(np.diff(im))+1,len(im)]
            # A single qualifying pair needs no assignment work.
            lengths=np.diff(cuts)
            tp[self.pred[selected[cuts[:-1][lengths==1]]],j]=True
            for i in np.flatnonzero(lengths>1):
                cand=selected[cuts[i]:cuts[i+1]]
                order=cand[overlap[cand].argsort()[::-1]]
                order=order[np.unique(self.pred[order],return_index=True)[1]]
                order=order[np.unique(self.tgt[order],return_index=True)[1]]
                tp[self.pred[order],j]=True
        return tp

    def score(self,rows):
        hits=self.match(rows)
        out=measure(rows,hits,self.gt,self.offsets)
        return out,hits


def predict_rows(rows,offsets,model,mode,ij=None):
    if ij is None:
        ij=pairs(rows,offsets)
    xy=coordinates(rows,model,mode)
    pred,diagnostic=enforce(rows,xy,ij)
    img=np.repeat(np.arange(len(offsets)-1),np.diff(offsets))
    wanted=(xy!=rows[:,:4]).any(1)
    actual=(pred[:,:4]!=rows[:,:4]).any(1)
    reverted=np.setdiff1d(img[wanted],img[actual])
    diagnostic.update(images_changed=int(len(np.unique(img[actual]))),
                      fully_reverted=int(len(reverted)))
    return pred,diagnostic
