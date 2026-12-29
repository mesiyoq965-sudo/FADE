"""Measure what actually reaches the context gate on a fixed training sample."""
import argparse
import statistics
import time
from pathlib import Path

import torch

from .blocks import pixel_grid,rms
from .compare import read
from .data import ROOT,WristData,loader,read_manifest
from .edge import MODES,hint
from .post_guard import load
from .model import build,transfer
from .module_report import sha
from .run import key_hash,record


def cosine(d,q):
    numerator=(d*q).sum((2,3)).abs()
    denominator=d.norm(dim=(2,3))*q.norm(dim=(2,3))
    return (numerator/denominator.clamp_min(1e-12)).mean(1)


def inspect(block,x):
    ctx=block.ctx
    a,b=block.link_logits.tanh().unbind()
    grid=pixel_grid(x)
    _,prompt=block.geo(x,grid)
    freq=block.freq(x,prompt,.25*a)
    g=ctx.split(x).chunk(2,1)[1]
    p=g.sigmoid()
    base=ctx(x,None,grid,.5*b)
    delta=ctx(x,freq,grid,.5*b)-base
    result=dict(output_input=cosine(delta,x),output_energy=cosine(delta,rms(x,(1,))),
                output_context=cosine(delta,base),
                relative=delta.flatten(1).norm(dim=1)/base.flatten(1).norm(dim=1).clamp_min(1e-12))
    mode=getattr(ctx,"mode","full")
    if mode!="output":
        if mode=="full":
            energy=rms(freq,(1,))
            unit=energy/(energy+energy.mean((2,3),keepdim=True))
            d=(g+.5*b*(unit-unit.mean((2,3),keepdim=True))).sigmoid()-p
        else:
            d=ctx.coefficient(.5*b)*hint(x,freq,p,mode!="channel")
        out=p+d
        if not torch.isfinite(out).all() or (out<0).any() or (out>1).any():
            raise ValueError("Context gate outside [0,1]")
        result.update(input=cosine(d,x),energy=cosine(d,rms(x,(1,))),gate=cosine(d,p),
                      max_delta=d.abs().flatten(1).amax(1),
                      zero_mean_error=d.mean((2,3)).abs().amax(1))
    return result


@torch.inference_mode()
def probe(report,images=32):
    models={}
    original=build("plain")
    src=transfer(original,"wrist")
    if src["weights_sha256"]!=report["training"]["weights_sha256"]:
        raise ValueError("Changed detector")
    original.eval()
    modes=("full",*MODES,"output") if "output" in report["checks"] else ("full",*MODES)
    for arm in modes:
        for seed,row in report["checks"][arm].items():
            path=ROOT/"outputs/wrist39"/row["folder"]/"last.pt"
            if sha(path)!=row["weights"]:
                raise ValueError("Changed checkpoint")
            models[arm,seed]=load(path).model[-1].adapters
    data=WristData("train",read_manifest(),1024,2,images,augment=False)
    outputs={arm:{} for arm in modes}
    def capture(m,args):
        for (arm,seed),adapters in models.items():
            for i,adapter in enumerate(adapters):
                row=outputs[arm].setdefault(seed,{}).setdefault("P"+str(i+3),{})
                for k,values in inspect(adapter,args[0][i]).items():
                    row.setdefault(k,[]).extend(values.tolist())
    hook=original.model[-1].register_forward_pre_hook(capture)
    try:
        for b in loader(data,2,0):
            original(b["img"].float()/255.)
    finally:
        hook.remove()
    summary={}
    for arm,group in outputs.items():
        for level in ("P3","P4"):
            table=summary.setdefault(arm,{}).setdefault(level,{})
            for k in next(iter(group.values()))[level]:
                scores=[]
                for seed,row in group.items():
                    if len(row[level][k])!=images:
                        raise ValueError("Incomplete capture")
                    scores.append(statistics.median(row[level][k]))
                table[k]=dict(mean=statistics.mean(scores),sd=statistics.stdev(scores))
    return dict(split="train",device="CPU FP32",keys=key_hash(data.keys),images=images,
                summary=summary,raw=outputs)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(3)
    try:
        data=probe(read(a.report,"report.json"))
        data["report"]=sha(a.report/"report.json")
        path=ROOT/"outputs/wrist39"/f"edge-probe-{time.time_ns()}.json"
        record(path,data)
        print(path)
    except (KeyError,ValueError,OSError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
