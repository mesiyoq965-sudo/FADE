"""Paired, fixed-weight interventions on the three-scale box adapter."""
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .blocks import pixel_grid, rms
from .data import DetectionValidator, NAMES
from .intervene import scores
from .localize import GUARD, read_local
from .run import parser, check, setup, new_run, record


ARMS=("full","geometry","fft","haar","context","pyramid","routing","energy",
      "g_to_f","f_to_c","both_links","pointwise")


def project(m,x,y,energy=True):
    if energy:
        dist=(y-y.mean((2,3),keepdim=True)).square()
        y=y*(.5+dist/(4*(dist.mean((2,3),keepdim=True)+1e-5))).sigmoid()
    y=m.project(y/rms(y,(1,)))
    p=x.square().mean((2,3),keepdim=True)
    q=y.square().mean((2,3),keepdim=True)
    return x + m.gamma * (p / ((p+1e-8)*(p+q+1e-8)).sqrt()) * y


def variants(m,x,arms):
    """Return each intervention on both scales, recomputing downstream terms."""
    with torch.autocast(x.device.type,enabled=False):
        z=x.float()
        grid=pixel_grid(z)
        geo,prompt=m.geo(z,grid)
        a,b=m.link_logits.tanh().unbind()
        alpha=m.freq.mix.sigmoid()
        f=m.freq.fourier(z,prompt,.25*a)
        plain=m.freq.fourier(z,None,.25*a)
        w=m.freq.wave(z)
        scales=[F.interpolate(F.avg_pool2d(z,k,k,ceil_mode=True),size=z.shape[-2:],
                              mode="bilinear",align_corners=False) for k in (2,4)]
        pyr=.25*m.pyramid(torch.cat([z,*scales],1))
        out={}
        for name in arms:
            if name=="pointwise":
                out[name]=project(m,z,z,False).to(x.dtype)
                continue
            g=z if name=="geometry" else geo
            fft=plain if name in ("geometry","g_to_f","both_links") else f
            if name=="fft":
                fft=torch.zeros_like(f)
            freq=alpha*fft+(1-alpha)*(z if name=="haar" else w)
            hint=None if name in ("f_to_c","both_links") else freq
            ctx=torch.zeros_like(z) if name=="context" else m.ctx(z,hint,grid,.5*b)
            if name=="routing":
                y=(g+freq+ctx)/3
            else:
                t=m.fuse(torch.cat((g,freq,ctx),1)).softmax(1)
                y=t[:,:1]*g+t[:,1:2]*freq+t[:,2:]*ctx
            if name!="pyramid":
                y=y+pyr
            out[name]=project(m,z,y,name!="energy").to(x.dtype)
        return out


def finish(v):
    legacy=not hasattr(np,"trapz")
    if legacy:
        np.trapz=np.trapezoid
    try:
        v.get_stats()
    finally:
        if legacy:
            del np.trapz
    pc={}
    for k,ap in zip(v.metrics.box.ap_class_index,v.metrics.box.all_ap):
        pc[NAMES[int(k)]]=dict(ap50=float(ap[0]),ap50_95=float(ap.mean()),count=int(v.nt_per_class[k]))
    if len(pc)!=8 or v.seen!=3986:
        raise ValueError("Expected eight classes and the full validation split")
    return dict(images=v.seen,classes=len(pc),per_class=pc,map50=float(v.metrics.box.map50),
                map50_95=float(v.metrics.box.map),fracture_ap=pc["fracture"]["ap50_95"])


@torch.inference_mode()
def scan(net,batches,device,amp,arms,folder,deadline):
    head=net.model[-1]
    if not all(m.use_geo and m.use_context for m in head.adapters):
        raise ValueError("Expected a fully connected three-scale adapter")
    meters={}
    for name in arms:
        v=DetectionValidator(save_dir=folder,args=dict(plots=False,conf=.001,iou=.7,max_det=100,
                                                       imgsz=1024,half=False))
        v.training,v.device,v.data=False,device,{}
        v.init_metrics(net)
        meters[name]=v
    features=[]
    def capture(module,args,output):
        features.extend(args[0])
    hook=head.register_forward_hook(capture)
    try:
        for step,batch in enumerate(batches):
            if time.monotonic()>deadline or (folder/"STOP").exists():
                raise RuntimeError("Stopped at batch boundary. No partial AP reported.")
            features.clear()
            batch=meters["full"].preprocess(batch)
            with torch.autocast(device.type,enabled=amp):
                reference,raw=net(batch["img"])
                outputs=[variants(m,x,arms) for m,x in zip(head.adapters,features[:2])]
                locks=[r[:,64:].index_select(1,head.tail).amax(1,keepdim=True).sigmoid()>=GUARD
                       for r in raw[:2]]
            for name,v in meters.items():
                with torch.autocast(device.type,enabled=amp):
                    alt=[]
                    for i in (0,1):
                        proposal=head.cv2[i](outputs[i][name])
                        box=torch.where(locks[i],raw[i][:,:64],proposal)
                        alt.append(torch.cat((box,raw[i][:,64:]),1))
                    decoded=head._inference([*alt,raw[2]])
                    if name=="full" and not torch.equal(decoded,reference):
                        raise RuntimeError("The all-on reconstruction changed predictions")
                v.update_metrics(v.postprocess(decoded.float()),batch)
            if (step+1)%100==0:
                print("validation",meters["full"].seen,flush=True)
    finally:
        hook.remove()
    return {k:finish(v) for k,v in meters.items()}


def main():
    p=parser(__doc__)
    p.add_argument("--weights",type=Path,nargs="+",required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--minutes",type=int,default=45)
    a=check(p,p.parse_args())
    if (a.val_limit or a.size!=1024 or a.batch!=4 or not 1<=a.minutes<=120 or
            len(set(a.arms))!=len(a.arms) or "full" not in a.arms or len(a.arms)<2):
        p.error("Use full 1024 validation, batch 4, 1-120 minutes and distinct arms including full")
    try:
        from .compare import read
        deadline=time.monotonic()+a.minutes*60
        _,batches,device,amp=setup(a)
        folder=new_run("components",a,batches)
        results={}
        for path in a.weights:
            info=read(path.parent,"run.json")
            seed=info["args"]["seed"]
            if seed in results or path.name!="last.pt" or not (path.parent/"completed.json").is_file():
                raise ValueError("Duplicate seed, invalid or incomplete checkpoint")
            net=read_local(path).to(device).eval()
            print("seed",seed,flush=True)
            metrics=scan(net,batches,device,amp,a.arms,folder,deadline)
            if metrics["full"]!=read(path.parent,"metrics.json")["metrics"]:
                raise RuntimeError("Full arm failed to reproduce stored validation")
            values={k:scores(v,read(path.parent,"transfer.json")["tail"]) for k,v in metrics.items()}
            delta={k:{j:100*(q-v[j]) for j,q in values["full"].items()}
                   for k,v in values.items() if k!="full"}
            results[seed]=dict(weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                metrics=metrics,full_minus_control_pp=delta)
            record(folder/f"seed-{seed}.json",results[seed])
            print({k:round(v["map50_95"],5) for k,v in delta.items()},flush=True)
            del net
        record(folder/"completed.json",dict(seeds=list(results),arms=a.arms))
    except (OSError,KeyError,ValueError,RuntimeError,FloatingPointError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
