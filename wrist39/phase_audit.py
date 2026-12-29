"""Check stored AP, all protected detections and fresh GPU replay against the originals."""
import argparse
from pathlib import Path

import numpy as np

from .compare import read
from .data import NAMES
from .edge_report import checked_cache,ORDERS
from .module_report import sha
from .phase_eval import ARMS as MAIN,verify
from .phase_gate import ARMS
from .tail_audit import measure
from .task_features import AUDIT,TAIL
from .task_study import scores


def report(folder):
    if read(folder,"completed.json")["report.json"]!=sha(folder/"report.json"):
        raise ValueError("Invalid or changed report")
    return read(folder,"report.json")


def audit(gate,bootstrap,live):
    bounded=report(gate)
    study=Path(bounded["study"])
    main=report(study)
    boot=report(bootstrap)
    if (bounded["digest"]!=sha(study/"report.json") or boot["gate_sha"]!=sha(gate/"report.json")
            or boot["sha"]!=sha(bootstrap/"paired.npz") or
            main["fit_sha"]!=sha(Path(main["fit"])/"completed.json")):
        raise ValueError("Different evaluation sources")
    _,plan=verify(Path(main["fit"]))
    if plan!=main["plan"]:
        raise ValueError("Changed plan")
    fixed,_=checked_cache(AUDIT,"baseline")
    total=0
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as raw:
        original=dict(raw)
    lock=np.isin(original["rows"][:,5],(*TAIL,4))
    for root,entry,arms in ((study,main,MAIN),(gate,bounded,ARMS)):
        for s in range(3):
            for arm in arms:
                name=f"{arm}-{s}.npz"
                if sha(root/name)!=entry["archives"][name]:
                    raise ValueError("Changed archive "+name)
                with np.load(root/name,allow_pickle=False) as z:
                    data=dict(z)
                if (any(not np.array_equal(data[k],original[k]) for k in ("gt","offsets"))
                        or not np.array_equal(data["rows"][:,4:],original["rows"][:,4:])
                        or any(not np.array_equal(data[k][lock],original[k][lock]) for k in ("rows","tp"))):
                    raise ValueError("Different ranks or protected detections")
                metrics=measure(**data)
                if (metrics["details"]!=entry["details"][arm][str(s)]
                        or any(metrics[o][NAMES[4]]!=fixed[o][NAMES[4]] for o in ORDERS)
                        or scores(data["rows"],data["tp"],metrics,fixed)!=entry["scores"][arm][str(s)]):
                    raise ValueError("AP or hashes changed")
                total+=1
    seen=set()
    for path in live:
        args=read(path,"run.json")["args"]
        s=args["seed"]
        done=read(path,"completed.json")
        if s in seen or Path(args["gate"]).resolve()!=gate.resolve():
            raise ValueError("Duplicate or unrelated GPU replay")
        seen.add(s)
        for arm in ("single","joint","contrast"):
            if (not done[arm]["identical"] or
                    read(path,arm+".json")["cache_sha256"]!=sha(path/(arm+".npz"))):
                raise ValueError("Missing or altered GPU result")
            with np.load(path/(arm+".npz"),allow_pickle=False) as a,np.load(
                    gate/f"{arm}-{s}.npz",allow_pickle=False) as b:
                if any(not np.array_equal(a[k],b[k]) for k in ("gt","tp","rows","offsets")):
                    raise ValueError("GPU replay mismatch")
    if seen!={0,1,2}:
        raise ValueError("Require seeds 0, 1 and 2")
    print("verified",total,"outputs,",int(lock.sum()),"protected detections per output, 9 GPU replays")
    for k in ("joint_minus_single","contrast_minus_single","joint_minus_contrast"):
        diff=bounded["comparisons"][k]["original"]["map50_95"]
        print(k,"mean_pp",round(diff["mean_pp"],6),"sd_pp",round(diff["sd_pp"],6),
              "wins",diff["wins"],"stable_bootstrap",boot[k]["map50_95"]["positive"])
    for arm in ("joint","contrast"):
        diagnostics=bounded["diagnostics"][arm]
        for k in ("2","7"):
            sides=[d["sides"][k] for d in diagnostics.values()]
            for key in ("accuracy","mae_before","mae_after","mean_move","mse_drop"):
                print(arm,NAMES[int(k)],key,np.mean([[t[key] for t in v] for v in sides],0))


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--gate",type=Path,required=True)
    p.add_argument("--bootstrap",type=Path,required=True)
    p.add_argument("--live",type=Path,nargs=3,required=True)
    a=p.parse_args()
    if len(set(a.live))!=3:
        p.error("Require three distinct live directories")
    try:
        audit(a.gate,a.bootstrap,a.live)
    except (ValueError,RuntimeError,KeyError,IndexError,OSError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
