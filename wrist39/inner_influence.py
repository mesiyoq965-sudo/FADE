"""Exact leave-one-patient-out sensitivity of stable AP using all fixed threshold decisions."""
import argparse
from pathlib import Path
import time

import numpy as np

from .data import ROOT
from .inner_interval import ARMS,PAIRS,prepare,evaluate
from .inner_study import source
from .module_report import sha
from .run import record,positive


def support(cache,x,y):
    result=[]
    for ids,_,_,patterns,code in cache:
        q=code.reshape(len(ARMS),3,10)
        affected=[np.any(patterns[i]!=patterns[j],0) for i,j in zip(q[x],q[y],strict=True)]
        result.append(dict(by_seed=[len(np.unique(ids[b])) for b in affected],
                           union=len(np.unique(ids[np.any(affected,0)]))))
    return result


def summary(cache,val,ap):
    result={}
    for a,b in PAIRS:
        x,y=ARMS.index(a),ARMS.index(b)
        diff=(ap[:,x]-ap[:,y])*100.
        init=(val[x]-val[y])*100.
        entry=dict(patient_support=support(cache,x,y),metrics={})
        for k,v,m in (("fracture",diff[:,:,0],init[:,0]),("text",diff[:,:,1],init[:,1]),
                      ("map50_95",diff.sum(2)/8,init.sum(1)/8)):
            t=v.mean(1)
            entry["metrics"][k]=dict(all_pp=float(m.mean()),min_pp=float(t.min()),max_pp=float(t.max()),
                    reversed_mean=int((t*m.mean()<0).sum()),nonpositive_mean=int((t<=0).sum()),
                    all_three_positive=int((v>0).all(1).sum()),max_abs_change=float(abs(t-m.mean()).max()))
        result[a+"_minus_"+b]=entry
    return result


def run(a):
    deadline=time.monotonic()+a.minutes*60
    n,cache,val=prepare(a.study)
    root=ROOT/"outputs/wrist39"/f"inner-influence-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    w=np.ones(n,int)
    ap=[]
    for i in range(n):
        if time.monotonic()>=deadline or (root/"STOP").exists():
            raise RuntimeError("Stopped at patient boundary")
        w[i]=0
        ap.append(evaluate(cache,w))
        w[i]=1
        if not i or not (i+1)%200:
            print(i+1,"of",n,flush=True)
    ap=np.array(ap)
    np.savez_compressed(root/"loo.npz",ap=ap,identity=val)
    if not np.array_equal(evaluate(cache,w),val):
        raise ValueError("Patient counts failed to reset")
    record(root/"report.json",dict(args=vars(a),digest=sha(a.study/"report.json"),patients=n,arms=ARMS,
           code=sha(Path(__file__)),base=source("inner_interval.py"),comparisons=summary(cache,val,ap)))
    record(root/"completed.json",{k:sha(root/k) for k in ("report.json","loo.npz")})
    print("verified",n,"omissions, identity restored",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use <=60 minutes")
    try:
        run(a)
    except (ValueError,KeyError,OSError,IndexError,TypeError,RuntimeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
