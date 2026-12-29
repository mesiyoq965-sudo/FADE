"""Decompose paired AP differences at fixed ranks; independently verify each archive."""
import argparse
from pathlib import Path
import time

import numpy as np

from .compare import read
from .data import ROOT,NAMES
from .module_report import sha
from .run import record
from .task_features import HEAD,TAIL,AUDIT
from .task_fit import ARMS
from .task_symmetry import ARMS as MIRROR


def curves(data,k):
    rows,tp,gt=data["rows"],data["tp"],data["gt"]
    order=np.argsort(-rows[:,4])
    take=order[rows[order,5]==k]
    hits=tp[take].cumsum(0)
    n=int((gt==k).sum())
    if not n or not len(take):
        raise ValueError("Missing class")
    recall=hits/n
    precision=hits/np.arange(1,len(take)+1)[:,None]
    grid=np.linspace(0.,1.,101)
    aps=[]
    for r,p in zip(recall.T,precision.T):
        env=np.maximum.accumulate(np.r_[1.,p,0.][::-1])[::-1]
        aps.append(np.trapezoid(np.interp(grid,np.r_[0.,r,1.],env),grid))
    return np.array(aps)


def archive(root,d,arm,seed,base):
    path=root/f"{arm}-{seed}.npz"
    if sha(path)!=d["archives"][path.name]:
        raise ValueError("Stale per-seed archive")
    with np.load(path,allow_pickle=False) as z:
        a=dict(z)
    if any(not np.array_equal(a[k],base[k]) for k in ("offsets","gt")):
        raise ValueError("Different images or labels")
    mask=np.isin(base["rows"][:,5],TAIL)
    if (not np.array_equal(a["rows"][:,4:],base["rows"][:,4:])
            or any(not np.array_equal(a[k][mask],base[k][mask]) for k in ("rows","tp"))):
        raise ValueError("Different tail outputs or ranks")
    ap={k:curves(a,k) for k in HEAD}
    if any(abs(v.mean()-d["scores"][arm][str(seed)]["original"][NAMES[k]])>1e-12 for k,v in ap.items()):
        raise ValueError("AP decomposition error")
    return a,ap


def audit(main,mirror):
    for folder in (main,mirror):
        if read(folder,"completed.json")["report.json"]!=sha(folder/"report.json"):
            raise ValueError("Incomplete study")
    d,m=read(main,"report.json"),read(mirror,"report.json")
    if m["source_sha"]!=sha(main/"report.json"):
        raise ValueError("Wrong pair of studies")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        base=dict(z)
    out={}
    for s in range(3):
        single,ref=archive(main,d,"single",s,base)
        for arm in (*ARMS,*MIRROR):
            folder,source=(main,d) if arm in ARMS else (mirror,m)
            a,ap=archive(folder,source,arm,s,base)
            comparisons={}
            for k in HEAD:
                mask=base["rows"][:,5]==k
                new,old=a["tp"][mask],single["tp"][mask]
                comparisons[NAMES[k]]=dict(gained=(new&~old).sum(0).tolist(),lost=(old&~new).sum(0).tolist(),
                    delta_pp=((ap[k]-ref[k])*100).tolist(),changed_boxes=int((a["rows"][mask]!=
                                          single["rows"][mask]).any(1).sum()))
            out.setdefault(arm,{})[s]=comparisons
    return dict(study=main,mirror=mirror,archives=3*(len(ARMS)+len(MIRROR)),
                reference="single",order="original",iou=[round(.5+.05*i,2) for i in range(10)],changes=out)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--mirror",type=Path,required=True)
    a=p.parse_args()
    try:
        data=audit(a.study,a.mirror)
        path=ROOT/"outputs/wrist39"/f"task-audit-{time.time_ns()}.json"
        record(path,data)
        print(path)
        print("Verified",data["archives"],"rank-locked trials")
    except (KeyError,RuntimeError,OSError,ValueError,TypeError,IndexError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
