"""Replay the predeclared axis controls and paired full-validation comparisons."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_model import ACTIVE,ARMS,predict,replay
from .axis_train import data_sources,direction,verify
from .compare import read
from .data import NAMES,ROOT
from .edge_report import ORDERS,checked_cache
from .module_report import compare,sha
from .phase_eval import validation_targets,verify_locked
from .phase_train import load_profiles
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import AUDIT
from .task_study import scores,unpack

FIXED=("calibration","image","joint","separate","neutral","shared","difference")
ALL=(*ARMS,*("fixed_"+k for k in FIXED))


def weights(folder,s):
    state=read(folder,f"model-{s}.json")
    if state["format"]!="axis-v1" or state["seed"]!=s:
        raise ValueError("Changed model type or seed")
    return unpack(state["model"])


def policy(arm,plan):
    if arm not in ALL:
        raise ValueError("Invalid control")
    if arm.startswith("fixed_"):
        return arm[6:],{2:.5,7:.5}
    return arm,plan


def axis_stats(v):
    # Average the two sides equally. Misses include abstentions on eligible sides.
    return {k:{name:{key:float(np.mean([v[k][j][key] for j in js])) for key in
               ("balanced","fixed_accuracy","mae_before","mae_after","mean_move","mse_drop")}
               for name,js in (("lr",[0,2]),("tb",[1,3]))} for k in ACTIVE}


def summary(out):
    scores=out["scores"]
    tests=[(k,"single") for k in scores if k!="single"]
    for a,controls in (("joint",ARMS),("fixed_joint",["fixed_"+k for k in FIXED]),
                       ("no_shift",("no_phase_shift",))):
        tests.extend((a,b) for b in controls if a!=b and b!="single")
    out["comparisons"]={a+"_minus_"+b:{o:compare({s:v[o] for s,v in scores[a].items()},
                         {s:v[o] for s,v in scores[b].items()}) for o in ORDERS} for a,b in tests}
    out["beats"]={b:all(out["comparisons"]["joint_minus_"+b][o]["map50_95"]["wins"]==3
                         for o in ORDERS) for b in ARMS if b!="joint"}
    def accuracy(arm,s):
        return np.mean([v["balanced"] for v in out["diagnostics"][arm][s]["sides"][2]])
    out["direction_beats_separate"]=[bool(accuracy("joint",s)>accuracy("separate",s)) for s in range(3)]
    out["both_baselines"]=all(out["beats"][k] for k in ("single","contrast"))
    out["phase_supported"]=out["both_baselines"] and all(out["beats"][k] for k in
                           ("image","neutral","separate")) and all(out["direction_beats_separate"])


def table(out):
    lines=["# Axis study, paired seeds 0/1/2","",
           "AP and balanced direction accuracy in percent. No movement counts as a direction miss.",
           "","| Arm | Original mAP | Stable mAP | Fracture | Text | Tail | Periosteal | Fracture LR | Fracture TB |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,v in out["scores"].items():
        d=out["diagnostics"][arm]
        row=[np.mean([t[o][k] for t in v.values()]) for o,k in [("original","map50_95"),
            ("stable","map50_95"),*(("original",t) for t in ("fracture","text","tail_macro","periosteal_reaction"))]]
        row.extend(np.mean([x["axis"][2][j]["balanced"] for x in d.values()]) for j in ("lr","tb"))
        lines.append("| "+arm+" | "+" | ".join(f"{100*x:.6f}" for x in row)+" |")
    lines+=["","| Pair | Order | Mean pp | SD pp | Wins | 0 | 1 | 2 |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for k,vals in out["comparisons"].items():
        for o,v in vals.items():
            t=v["map50_95"]
            fields=[k,o,f"{t['mean_pp']:+.6f}",f"{t['sd_pp']:.6f}",str(t["wins"]),
                    *[f"{x:+.6f}" for x in t["by_seed_pp"].values()]]
            lines.append("| "+" | ".join(fields)+" |")
    return "\n".join(lines)+"\n"


def run(a,deadline):
    parent,plan=verify(a.fit)
    dirs,dfl,_,roots=data_sources(parent)
    gate=read(a.previous,"report.json")
    study=Path(gate["study"])
    main=read(study,"report.json")
    if (read(a.previous,"completed.json")["report.json"]!=sha(a.previous/"report.json") or
            gate["digest"]!=sha(study/"report.json") or main["fit_sha"]!=sha(parent/"completed.json")):
        raise ValueError("Different previous experiment")
    folder=ROOT/"outputs/wrist39"/f"axis-study-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    result=dict(fit=a.fit,fit_sha=sha(a.fit/"completed.json"),previous=a.previous,plan=plan,
                previous_sha=sha(a.previous/"report.json"),source=sha(Path(__file__)),
                scores={},diagnostics={},details={},archives={})
    fixed,_=checked_cache(AUDIT,"baseline")
    for s in range(3):
        data,u,z=load_profiles(dfl,dirs[s],roots[s],"val")
        r,o=data["rows"],data["offsets"]
        matcher=Matcher(data)
        base,h0=matcher.score(r[:,:6].copy())
        if base!=fixed:
            raise ValueError("Changed baseline")
        ij=pairs(r,o)
        target=validation_targets(data,matcher)
        out=predict(r,z,u,weights(a.fit,s))
        name=f"diagnostic-{s}.npz"
        if sha(study/name)!=main["archives"][name] or sha(roots[s]/"val.npz")!=main["validation"][str(s)]:
            raise ValueError("Stale validation profiles")
        with np.load(study/name,allow_pickle=False) as d:
            if any(not np.array_equal(d[k],v) for k,v in target.items()) or not np.allclose(
                    d["single"],out["single"],rtol=0,atol=1.e-9):
                raise ValueError("Different diagnostic set or single stage")
            prev={k:d[k] for k in ("contrast","joint")}
        np.savez(folder/name,**out,**target)
        result["archives"][name]=sha(folder/name)
        for arm in ALL:
            if time.monotonic()>=deadline or (folder/"STOP").exists():
                raise RuntimeError("Stopped between controls")
            pred,diag=replay(r,o,out,prev,*policy(arm,plan),ij)
            raw,hits=matcher.score(pred)
            verify_locked(r,raw,fixed,hits,h0)
            values=dict(rows=pred,tp=hits,gt=matcher.gt,offsets=o)
            if arm in ("single","contrast","previous"):
                ref=("joint" if arm=="previous" else arm)+f"-{s}.npz"
                if sha(a.previous/ref)!=gate["archives"][ref]:
                    raise ValueError("Changed previous control")
                with np.load(a.previous/ref,allow_pickle=False) as old:
                    if any(not np.array_equal(v,old[k]) for k,v in values.items()):
                        raise ValueError("Control replay mismatch "+arm)
            if arm=="single":
                single=pred
                h1=hits
            diag["sides"]=direction(r,target,single,pred)
            diag["axis"]=axis_stats(diag["sides"])
            diag["changes"]={k:dict(moved=int(((r[:,5]==k)&(pred[:,:4]!=single[:,:4]).any(1)).sum()),
                  net_tp=(hits[r[:,5]==k].astype(int)-h1[r[:,5]==k].astype(int)).sum(0).tolist()) for k in ACTIVE}
            name=f"{arm}-{s}.npz"
            np.savez_compressed(folder/name,**values)
            result["archives"][name]=sha(folder/name)
            result["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            result["details"].setdefault(arm,{})[s]=raw["details"]
            result["diagnostics"].setdefault(arm,{})[s]=diag
            print(s,arm,result["scores"][arm][s]["original"]["map50_95"],flush=True)
    summary(result)
    record(folder/"report.json",result)
    (folder/"table.md").write_text(table(result),encoding="utf8")
    record(folder/"completed.json",{f:sha(folder/f) for f in ("report.json","table.md")})
    print("beats",result["beats"],"direction",result["direction_beats_separate"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use at most 60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,TypeError,OSError,KeyError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
