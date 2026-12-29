"""Verify output protection on existing full-data runs and a live GPU prediction run."""
import argparse
import time
from pathlib import Path

import torch

from .compare import read
from .data import NAMES,ROOT
from .edge_report import checked_cache,summarize
from .module_report import check_val,compare,sha
from .post_guard import cache,replay
from .run import record


def verify_live(live,reference,baseline):
    check_val(read(live,"run.json"),baseline)
    result=read(live,"metrics.json")
    path=Path(read(live,"run.json")["args"]["weights"])
    if result["sha256"]!=sha(path):
        raise ValueError("Changed model")
    row,gt=checked_cache(live,"ranks")
    source,gt2=checked_cache(path.parent,"ranks")
    if gt!=gt2 or read(path.parent,"run.json")["args"]["mode"]!="partial":
        raise ValueError("Different replay experiment")
    report,edits=replay(reference,cache(path.parent,"ranks"),[i for i,k in NAMES.items()
                        if k in read(path.parent,"transfer.json")["tail"]])
    if (report!=row or result["fallback"]!=[d["ordinal"] for d in edits] or
            any(abs(result["metrics"]["per_class"][k]["ap50_95"]-v)>1e-12
                for k,v in row["original"].items())):
        raise ValueError("The real output guard differs from the cached replay")
    return dict(folder=live.name,checkpoint=path,sha256=result["sha256"],
                fallback=edits,live_equals_replay=True,raw=source,live=row)


def verify_main(folder,data,baseline,gt):
    meta=read(folder,"run.json")
    check_val(meta,baseline)
    result=read(folder,"metrics.json")
    weights=Path(meta["args"]["weights"])
    row=next((x for x in data.values() if x["folder"]==weights.parent.name),None)
    saved,actual=checked_cache(folder,"ranks")
    if (not row or actual!=gt or sha(weights)!=row["sha256"] or result["sha256"]!=row["sha256"]
            or saved!=row["after"] or result["fallback"]!=[c["ordinal"] for c in row["changes"]]):
        raise ValueError("Full-data GPU guard differs from replay")
    return dict(model=weights,folder=folder.name,live_equals_replay=True,fallback=result["fallback"])


def full(audit,baseline,live=None,main_live=None):
    meta=read(baseline,"run.json")
    base=read(baseline,"metrics.json")
    check_val(read(audit,"run.json"),meta)
    done=read(audit,"completed.json")
    fixed,gt=checked_cache(audit,"baseline")
    original=cache(audit,"baseline")
    if (done["baseline"]!=base["model"]["weights_sha256"] or base["model"]["source"]!="wrist"
            or any(abs(v-base["metrics"]["per_class"][k]["ap50_95"])>1e-12
                   for k,v in fixed["original"].items())):
        raise ValueError("Original detector drift")
    data={}
    raw={}
    signature=None
    for name,digest in done["weights"].items():
        folder=audit.parent/name
        meta0=read(folder,"run.json")
        check_val(meta0,meta)
        a=meta0["args"]
        info=read(folder,"transfer.json")
        if (Path(name).name!=name or a["mode"]!="full" or a["train_limit"]!=14403
                or a["seed"] in data or info["images"]!=14403
                or info["weights_sha256"]!=done["baseline"] or sha(folder/"last.pt")!=digest
                or read(folder,"completed.json")!=dict(images=14403,epochs=1,updates=3601)):
            raise ValueError("Expected distinct original full-data runs")
        if signature is None:
            signature=info
        if signature!=info:
            raise ValueError("Changed training inputs")
        row,gt2=checked_cache(audit,name)
        reference=read(folder,"metrics.json")["metrics"]
        if gt!=gt2 or any(abs(reference["per_class"][k]["ap50_95"]-v)>1e-12
                         for k,v in row["original"].items()):
            raise ValueError("Original AP mismatch")
        tail=info["tail"]
        corrected,changes=replay(original,cache(audit,name),[i for i,v in NAMES.items() if v in tail])
        if any(corrected["details"][k]!=fixed["details"][k] or
               corrected["stable"][k]!=fixed["stable"][k] for k in tail):
            raise ValueError("Tail hashes or AP changed")
        data[a["seed"]]=dict(folder=name,sha256=digest,changes=changes,before=row,after=corrected)
        for phase,record0 in (("before",row),("after",corrected)):
            for key in ("original","stable"):
                raw.setdefault(phase+"_"+key,{})[a["seed"]]=summarize(record0[key],tail)
    if set(data)!={0,1,2}:
        raise ValueError("Expected seeds 0/1/2")
    ref={k:summarize(fixed[k],tail) for k in ("original","stable")}
    diffs={k:compare(v,{s:ref[k.split("_")[1]] for s in data}) for k,v in raw.items()}
    return dict(audit=audit.name,reference=ref,details=data,raw=raw,versus_baseline=diffs,
                main_verified=verify_main(main_live,data,meta,gt) if main_live else None,
                verified=verify_live(live,original,meta) if live else None)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--live",type=Path)
    p.add_argument("--main-live",type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    try:
        data=full(a.audit,a.baseline,a.live,a.main_live)
        path=ROOT/"outputs/wrist39"/f"post-report-{time.time_ns()}.json"
        record(path,data)
        print(path)
        for name,metrics in data["versus_baseline"].items():
            print(name,*(round(metrics[k]["mean_pp"],6) for k in ("map50_95","fracture","tail_macro")))
    except (OSError,RuntimeError,KeyError,ValueError,TypeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
