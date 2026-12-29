"""Conditional per-proposal direction study and original-rank paired evaluation."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .edge_report import ORDERS,checked_cache
from .module_report import compare,sha
from .rank_eval import verify_fit
from .rank_influence import ARMS,HEAD,TYPES,train,combine,coordinates,predict
from .rank_train import load_signals
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,enforce,pairs
from .task_features import AUDIT
from .task_study import pack,unpack,scores,check_inputs


def decisions(trials):
    plan={arm:{} for arm in ARMS}
    for arm in ARMS:
        for k in HEAD:
            if k==4 and arm not in ("free","peri_force"):
                plan[arm][k]=dict(key="anchor",gain=0.)
                continue
            mode=arm if arm in ("neutral","fixed") else "adaptive"
            ref="anchor" if k==4 else "single"
            choices=[] if (arm=="forced" and k!=4) or (arm=="peri_force" and k==4) else [ref]
            if arm=="free" and k==4:
                choices.append("single")
            picks=[]
            for tag,v in trials[0].items():
                if tag not in choices and v["key"]!=mode:
                    continue
                x=np.array([t[tag]["ap"][k]-t[ref]["ap"][k] for t in trials.values()])
                picks.append(dict(key=v["key"],gain=v["gain"],delta=x.tolist(),
                                  score=float(x.mean()-.5*x.std(ddof=1))))
            plan[arm][k]=max(picks,key=lambda v:(v["score"],-v["gain"]))
    return plan


def candidate_scores(data,base,delta,check):
    rows,off=data["rows"],data["offsets"]
    matcher=Matcher(data)
    ij=pairs(rows,off)
    results={}
    for name,gain in [("anchor",0.),("single",0.),*((z,a) for z in TYPES for a in (.25,.5,1.))]:
        check()
        pos=rows[:,:4] if name=="anchor" else combine(rows,base,delta,name,gain)
        pred,_=enforce(rows,pos,ij)
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        key=name if not gain else f"{name}:{gain}"
        results[key]=dict(key=name,gain=gain,ap={k:ap[NAMES[k]] for k in HEAD})
    return results


def run(study,deadline):
    if sha(study/"report.json")!=read(study,"completed.json")["report.json"]:
        raise ValueError("Stale base study")
    main=read(study,"report.json")
    fit=Path(main["fit"])
    inputs,_=verify_fit(fit)
    if main["fit_sha"]!=sha(fit/"completed.json") or sha(Path(inputs["dfl"])/"completed.json")!=inputs["digest"]:
        raise ValueError("Changed calibration data")
    dfl=Path(inputs["dfl"])
    paths,folds=check_inputs([Path(v) for v in inputs["features"].values()])
    fixed,_=checked_cache(AUDIT,"baseline")
    root=ROOT/"outputs/wrist39"/f"rank-extra-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    def check():
        if (root/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Interrupted at a stage boundary")
    trials={}
    torch.manual_seed(39)
    for s,path in sorted(paths.items()):
        data,u=load_signals(dfl,path,"train")
        model,b,delta,trace=train(data,u,folds,check)
        record(root/f"model-{s}.json",pack(model))
        record(root/f"training-{s}.json",dict(fits=pack(trace)))
        np.savez_compressed(root/f"oof-{s}.npz",single=b,**delta)
        print("fitted",s,flush=True)
        trials[s]=candidate_scores(data,b,delta,check)
        record(root/f"trials-{s}.json",trials[s])
        print("scored",s,flush=True)
    plan=decisions(trials)
    record(root/"policy.json",plan)
    print("policy",plan["influence"],flush=True)
    out=dict(source=study,source_sha=sha(study/"report.json"),code={k:sha(Path(__file__).with_name(k))
        for k in ("rank_extra.py","rank_influence.py")},plan=plan,diagnostics={},scores={},gate={})
    for s,path in sorted(paths.items()):
        data,u=load_signals(dfl,path,"val")
        model=unpack(read(root,f"model-{s}.json"))
        rows,off=data["rows"],data["offsets"]
        matcher=Matcher(data)
        ij=pairs(rows,off)
        b,delta,coeff=predict(model,rows,u)
        out["gate"][s]={}
        for k in HEAD:
            val=coeff[(rows[:,5]==k)&(rows[:,10]<5)]
            out["gate"][s][k]=dict(mean=float(val.mean()),sd=float(val.std()),
                                      minimum=float(val.min()),maximum=float(val.max()))
        original=b.copy()
        original[rows[:,5]==4]=rows[rows[:,5]==4,:4]
        with np.load(study/f"single-{s}.npz",allow_pickle=False) as ref:
            if not np.array_equal(enforce(rows,original,ij)[0],ref["rows"]):
                raise ValueError("Different matched single control")
        for arm in ARMS:
            check()
            xy=coordinates(rows,b,delta,plan,arm)
            pred,diag=enforce(rows,xy,ij)
            metric,hits=matcher.score(pred)
            if arm not in ("free","peri_force") and metric["details"][NAMES[4]]!=fixed["details"][NAMES[4]]:
                raise ValueError("Changed protected class")
            out["scores"].setdefault(arm,{})[s]=scores(pred,hits,metric,fixed)
            out["diagnostics"].setdefault(arm,{})[s]=diag
            np.savez_compressed(root/f"{arm}-{s}.npz",rows=pred,tp=hits,gt=matcher.gt,offsets=off)
        print("verified",s,flush=True)
    groups={**{k:{int(s):v for s,v in main["scores"][k].items()} for k in ("single","joint","baseline")},**out["scores"]}
    contrasts=[(k,"single") for k in ARMS]+[("influence",k) for k in ("joint","neutral","fixed","baseline")]
    out["comparisons"]={a+"_minus_"+b:{o:compare({s:v[o] for s,v in groups[a].items()},
                    {s:v[o] for s,v in groups[b].items()}) for o in ORDERS} for a,b in contrasts}
    out["accepted"]=all(out["comparisons"]["influence_minus_"+k][o]["map50_95"]["wins"]==3
                         for o in ORDERS for k in ("single","neutral"))
    lines=["# Per-proposal routing (exploratory)","","Paired changes in percentage points.","",
           "| Pair | Order | Mean | Sample SD | Wins | Seed 0 | Seed 1 | Seed 2 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k,orders in out["comparisons"].items():
        for order,x in orders.items():
            z=x["map50_95"]
            row=[k,order,f"{z['mean_pp']:+.6f}",f"{z['sd_pp']:.6f}",str(z["wins"]),
                 *[f"{v:+.6f}" for v in z["by_seed_pp"].values()]]
            lines.append("| "+" | ".join(row)+" |")
    out["archives"]={f.name:sha(f) for f in sorted(root.iterdir()) if f.is_file()}
    record(root/"report.json",out)
    (root/"table.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    record(root/"completed.json",{n:sha(root/n) for n in ("table.md","report.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use at most 60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a.study,time.monotonic()+a.minutes*60)
    except (OSError,KeyError,RuntimeError,ValueError,TypeError,IndexError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
