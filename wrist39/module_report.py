"""Recompute paired module effects from completed runs, never from printed scores."""
import argparse
import hashlib
import statistics
import time
from pathlib import Path

import torch

from .compare import metrics, read
from .component_scan import ARMS
from .data import ROOT, NAMES
from .geo_only import read_geometry
from .localize import make_model,read_local
from .refine import GatedGeometry, MODES
from .run import record, seed_all
from .stability import breakdown

CORE=("pyramid","routing")
ORIGINAL=("previous","geometry_only",*CORE)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(plus,minus):
    if set(plus)!=set(minus) or len(plus)<3:
        raise ValueError("Expected at least three matched seeds")
    result={}
    for key in next(iter(plus.values())):
        values={s:100*(plus[s][key]-minus[s][key]) for s in sorted(plus)}
        result[key]=dict(by_seed_pp=values,mean_pp=statistics.mean(values.values()),
                         sd_pp=statistics.stdev(values.values()),wins=sum(v>0 for v in values.values()))
    return result


def check_val(meta,base):
    keys=("manifest_sha256","val_keys_sha256","metrics","image_count","torch","numpy")
    if (any(base[k]!=meta[k] for k in keys) or base["code"]["data.py"]!=meta["code"]["data.py"]
            or any(base["args"][k]!=meta["args"][k] for k in ("batch","size","device","fp32","val_limit"))):
        raise ValueError("Validation protocol mismatch")


def fixed(folder,base,counts):
    done=read(folder,"completed.json")
    meta=read(folder,"run.json")
    check_val(meta,base)
    paths=[Path(p) for p in meta["args"]["weights"]]
    if (len(paths)!=len(done["seeds"]) or len(set(done["seeds"]))!=len(paths)
            or set(done["arms"])!=set(ARMS) or len(paths)<3):
        raise ValueError("Incomplete module scan")
    output={k:{} for k in ARMS}
    files={}
    signature=None
    for s,path in zip(done["seeds"],paths):
        folder0=path.parent
        src=read(folder0,"run.json")
        check_val(src,base)
        info=read(folder0,"transfer.json")
        end=read(folder0,"completed.json")
        row=read(folder,f"seed-{s}.json")
        if (src["args"]["seed"]!=s or src["args"]["mode"]!="full" or end["updates"]!=3601
                or info["images"]!=14403 or row["weights_sha256"]!=sha(path)
                or row["metrics"]["full"]!=read(folder0,"metrics.json")["metrics"]
                or set(row["metrics"])!=set(ARMS)):
            raise ValueError("Incomplete or stale original-model scan")
        if signature is not None and signature!=info:
            raise ValueError("Unmatched scan sources")
        signature=info
        for k,m in row["metrics"].items():
            metrics(dict(metrics=m),counts)
            output[k][s]=breakdown(m,info["tail"])
        files[s]=dict(source=folder0.name,sha256=sha(path))
    return dict(source=folder.name,checkpoints=files,raw=output,
                effects={k:compare(output["full"],output[k]) for k in ARMS[1:]})


def verify_weights(folder,seed,tail,mode):
    seed_all(seed)
    model,_=make_model([i for i,k in NAMES.items() if k in tail])
    before=model.state_dict()
    checkpoint=folder/"last.pt"
    after=read_geometry(checkpoint) if mode=="geometry_only" else read_local(checkpoint)
    head=after.model[-1]
    expected=None if mode in ORIGINAL else mode
    if any(isinstance(b.geo,GatedGeometry)!=(mode=="geometry_only" or
            (mode not in ORIGINAL and mode!="old_geometry")) for b in head.adapters):
        raise ValueError("Unexpected geometry path")
    if (head.nl!=3 or any(getattr(block.freq,"mode",None)!=expected or not
                          (block.use_geo and block.use_context) for block in head.adapters)):
        raise ValueError("Unexpected adapter architecture")
    changed=[]
    for k,t in after.state_dict().items():
        if not torch.isfinite(t).all():
            raise ValueError("Nonfinite checkpoint")
        if not torch.equal(t,before[k]):
            if ".adapters." not in k:
                raise ValueError("Frozen parameter changed")
            changed.append(k)
    for level in (0,1):
        if mode in CORE:
            block=head.adapters[level]
            layer=block.pyramid if mode=="pyramid" else block.fuse
            if any(torch.count_nonzero(p) for p in layer.parameters()):
                raise ValueError("Disabled module is not zero")
        for branch in ("geo.","freq.qkv.","freq.wave.","freq.bands.","ctx.","pyramid.",
                       "fuse.","project.","link_logits","gamma_logit"):
            if (mode=="routing" and branch=="fuse.") or (mode=="pyramid" and branch=="pyramid."):
                continue
            if not any(f".adapters.{level}.{branch}" in key for key in changed):
                raise ValueError(f"Missing update in {folder.name} {level} {branch}")
    return dict(checkpoint=sha(checkpoint),different_from_full_initialization=changed)


def retrained(previous,revised,controls,base,counts,reference,core=None,geometry=None):
    entries=[("previous",f) for f in previous]+[("corrected",f) for f in revised]
    if controls:
        done=read(controls,"completed.json")
        if read(controls,"index.json")!=done:
            raise ValueError("Incomplete reversion queue")
        for name in done["runs"]:
            if Path(name).name!=name or not name.startswith("refine-"):
                raise ValueError("Invalid run directory")
            folder=controls.parent/name
            mode=read(folder,"run.json")["args"]["mode"]
            if mode not in MODES[1:]:
                raise ValueError("Unknown reversion")
            entries.append((mode,folder))
    if core:
        done=read(core,"completed.json")
        if read(core,"index.json")!=done:
            raise ValueError("Incomplete core queue")
        for name in done["runs"]:
            if Path(name).name!=name or not name.startswith("localize-"):
                raise ValueError("Invalid control directory")
            folder=core.parent/name
            arm=read(folder,"run.json")["args"]["disabled"]
            if arm not in CORE:
                raise ValueError("Unknown disabled module")
            entries.append((arm,folder))
    if geometry:
        done=read(geometry,"completed.json")
        if read(geometry,"index.json")!=done:
            raise ValueError("Incomplete geometry-only queue")
        for name in done["runs"]:
            if Path(name).name!=name or not name.startswith("geo-only-"):
                raise ValueError("Invalid geometry directory")
            entries.append(("geometry_only",geometry.parent/name))
    shared=revision=None
    raw,files={},{}
    for mode,f in entries:
        meta=read(f,"run.json")
        check_val(meta,base)
        a=meta["args"]
        seed=a["seed"]
        info=read(f,"transfer.json")
        done=read(f,"completed.json")
        trace=read(f,"diagnostics.json")
        if (seed in raw.setdefault(mode,{}) or a["mode"]!=("full" if mode in ORIGINAL else mode)
                or a["train_limit"]!=2048 or info["images"]!=2048 or info["guard"]!=.0009
                or info["weights_sha256"]!=reference["model"]["weights_sha256"]
                or done!={"updates":512,"epochs":1,"images":2048} or trace["updates"]!=512
                or len(trace["gradients"])!=3 or any(v[2] for v in trace["guard_counts"])):
            raise ValueError(f"Unmatched or incomplete run {f}")
        signature=({k:v for k,v in info.items() if k not in ("params","trainable")},
                   [meta["code"][k] for k in ("blocks.py","model.py","balance.py","run.py")])
        removed={"pyramid":3*(64**2+128**2),"routing":9*(64+128)+6}.get(mode,0)
        if info["trainable"]!=163206-removed or info["params"]!=3175614-removed:
            raise ValueError("Unexpected trainable or fixed parameter count")
        if shared is None:
            shared=signature
        if shared!=signature:
            raise ValueError("Training sources or data changed")
        if mode not in ORIGINAL:
            code=[meta["code"][k] for k in ("refine.py","localize.py")]
            if revision is None:
                revision=code
            if revision!=code:
                raise ValueError("Mixed revisions")
        row=read(f,"metrics.json")
        metrics(row,counts)
        raw[mode][seed]=breakdown(row["metrics"],info["tail"])
        files.setdefault(mode,{})[seed]=dict(folder=f.name,**verify_weights(f,seed,info["tail"],mode))
    if controls and not set(MODES).issubset(raw):
        raise ValueError("Missing reversion")
    if core and not set(CORE).issubset(raw):
        raise ValueError("Missing core comparison")
    if geometry and "geometry_only" not in raw:
        raise ValueError("Missing isolated geometry run")
    ref=breakdown(reference["metrics"],shared[0]["tail"])
    raw["baseline"]={s:ref for s in raw["corrected"]}
    return dict(raw=raw,files=files,effects={k:compare(raw["corrected"],v)
                                            for k,v in raw.items() if k not in ("corrected","geometry_only",*CORE)})


def table(result):
    lines=["# Paired validation differences (percentage points)","",
           "Cells are mean +/- sample SD (positive seeds / all seeds).",
           "Fixed: all on. Retrained: all five corrections. Core: previous box adapter, all on.",
           "Isolated: only the geometry prompt corrected, compared to the previous adapter.",""]
    for section,study in result.items():
        lines.extend([f"## {section}","",
            "| Reference minus | mAP50-95 | fracture | five rare classes | excluding text |",
            "|---|---:|---:|---:|---:|"])
        for name,values in study["effects"].items():
            cells=[]
            for key in ("map50_95","fracture","tail_macro","without_text"):
                v=values[key]
                cells.append(f"{v['mean_pp']:+.5f} +/- {v['sd_pp']:.5f} ({v['wins']}/{len(v['by_seed_pp'])})")
            lines.append("| "+name+" | "+" | ".join(cells)+" |")
        lines.append("")
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--scan",type=Path)
    p.add_argument("--previous",type=Path,nargs="+")
    p.add_argument("--revised",type=Path,nargs="+")
    p.add_argument("--controls",type=Path)
    p.add_argument("--core",type=Path)
    p.add_argument("--geometry",type=Path)
    a=p.parse_args()
    if ((not a.scan and not a.revised) or bool(a.previous)!=bool(a.revised)
            or ((a.controls or a.core or a.geometry) and not a.revised)):
        p.error("Use --scan or paired --previous and --revised paths")
    torch.set_num_threads(3)
    try:
        base=read(a.baseline,"run.json")
        ref=read(a.baseline,"metrics.json")
        if ref["model"]["source"]!="wrist" or base["args"]["weights"] is not None:
            raise ValueError("Expected fixed original detector")
        counts={k:v["count"] for k,v in ref["metrics"]["per_class"].items()}
        metrics(ref,counts)
        result={}
        if a.scan:
            result["fixed"]=fixed(a.scan,base,counts)
        if a.revised:
            result["retrained"]=retrained(a.previous,a.revised,a.controls,base,counts,ref,a.core,a.geometry)
            raw=result["retrained"]["raw"]
            if a.core:
                result["core"]=dict(effects={k:compare(raw["previous"],raw[k]) for k in CORE})
            if a.geometry:
                result["isolated"]=dict(effects={"previous":compare(raw["geometry_only"],raw["previous"])})
        out=ROOT/"outputs/wrist39"/f"module-report-{time.time_ns()}"
        out.mkdir()
        record(out/"report.json",result)
        (out/"table.md").write_text(table(result),encoding="utf8")
        print(out)
        print(table(result))
    except (OSError,KeyError,TypeError,ValueError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
