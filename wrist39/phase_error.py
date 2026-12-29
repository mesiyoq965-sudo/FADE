"""Divide the observed absolute error change into wrong sign, overshoot and useful movements."""
import argparse
from pathlib import Path
import time

import numpy as np

from .compare import read
from .data import ROOT
from .module_report import sha
from .run import record
from .task_fit import scale

TRIALS={"carrier":("joint","additive","full","stack","stack_drop_cross","stack_drop_fft"),
        "border":("joint","additive","separate","lr","tb")}


def separate(e,d):
    if (e.shape!=d.shape or not e.size or not np.isfinite(e).all() or not np.isfinite(d).all()):
        raise ValueError("Invalid error and displacement vectors")
    change=np.abs(e-d)-abs(e)
    wrong=(e*d<=0.)&(d!=0.)
    over=(e*d>0.)&(abs(d)>2.*abs(e))
    useful=change<0.
    groups={"wrong":wrong,"overshoot":over,"useful":useful}
    parts={name:dict(n=int(m.sum()),mean_delta=float(np.where(m,change,0.).mean())) for name,m in groups.items()}
    if (not np.isclose(sum(v["mean_delta"] for v in parts.values()),change.mean(),rtol=0.,atol=1.e-12)
            or np.any((wrong|over)&useful)):
        raise ValueError("Non-disjoint error decomposition")
    return dict(n=e.size,stationary=int((d==0).sum()),mae_delta=float(change.mean()),parts=parts,
        cancel_ratio=float(abs(change.mean())/max(float(np.abs(change).mean()),1.e-12)),
        mse_delta=float(np.mean(d*d-2.*e*d)),mae_before=float(abs(e).mean()),mean_step=float(abs(d).mean()))


def study(folder,kind):
    report=read(folder,"report.json")
    if (read(folder,"completed.json")["report.json"]!=sha(folder/"report.json") or
            report["source"]!=sha(Path(__file__).with_name(kind+"_eval.py"))):
        raise ValueError("Changed evaluation")
    def load(name,*keys):
        if sha(folder/name)!=report["archives"][name]:
            raise ValueError("Changed predictions")
        with np.load(folder/name,allow_pickle=False) as z:
            return [z[k] for k in keys]
    out={}
    for s in range(3):
        ix,truth=load(f"diagnostic-{s}.npz","ix","truth")
        b,=load(f"prior-{s}.npz","rows")
        if len(ix)!=len(np.unique(ix)) or ix.min()<0 or ix.max()>=len(b):
            raise ValueError("Duplicate or invalid selected positive")
        geom,=load(f"single-{s}.npz","rows")
        if not np.array_equal(b[:,4:],geom[:,4:]):
            raise ValueError("Inconsistent ranks")
        # Physical pixel errors, plus relative errors normalized by the SAME prior width/height.
        # The earlier training metric uses the raw geometry scale, so its numeric value can differ.
        norm=scale(b[ix,:4].astype(float))
        e=truth.astype(float)-b[ix,:4]
        for arm in TRIALS[kind]:
            v,=load(f"{arm}-{s}.npz","rows")
            if not np.array_equal(b[:,4:],v[:,4:]):
                raise ValueError("Candidate changed")
            d=v[ix,:4].astype(float)-b[ix,:4]
            details=out.setdefault(arm,{})[s]={}
            for k in (2,7):
                keep=b[ix,5]==k
                details[k]={}
                for j,a in enumerate(("lr","tb")):
                    err,move,width=[q[keep,j::2] for q in (e,d,norm)]
                    details[k][a]=dict(px=separate(err,move),relative=separate(err/width,move/width))
    return dict(source=sha(folder/"report.json"),results=out)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in TRIALS:
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    try:
        results={k:study(getattr(a,k),k) for k in TRIALS}
    except (ValueError,KeyError,IndexError,TypeError,OSError) as exc:
        p.error(str(exc))
    folder=ROOT/"outputs/wrist39"/f"phase-error-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    record(folder/"report.json",dict(args=vars(a),code=sha(Path(__file__)),studies=results))
    print("Fractures, mean pixel MAE contributions, rows pooled within seed, equal seeds")
    print("study arm axis wrong_sign overshoot useful net mean_abs_step")
    for kind,m in results.items():
        for key,byseed in m["results"].items():
            for a in ("lr","tb"):
                v=[x[2][a]["px"] for x in byseed.values()]
                row=[np.mean([p["parts"][f]["mean_delta"] for p in v]) for f in ("wrong","overshoot","useful")]
                row.extend(np.mean([p[f] for p in v]) for f in ("mae_delta","mean_step"))
                print(kind,key,a,*[f"{float(z):+.7f}" for z in row])
    record(folder/"completed.json",{"report.json":sha(folder/"report.json")})


if __name__=="__main__":
    main()
