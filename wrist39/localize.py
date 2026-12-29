"""Tune only box residuals, keeping all class logits, P5 and tail candidates intact."""
import hashlib
import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from ultralytics.nn.modules.head import Detect

from .balance import census
from .blocks import WristBlock
from .data import ROOT, NAMES, WristData, evaluate, loader
from .model import build, transfer
from .run import check, key_hash, new_run, parser, positive, record, seed_all, setup

# The guard has a margin below the 0.001 multi-label validation threshold.
GUARD = .0009


class BoxAdapter(Detect):
    def __init__(self, head, tail, mode="full"):
        nn.Module.__init__(self)
        if (tuple(head.f)!=(15,18,21) or head.nl!=3 or head.nc!=len(NAMES)
                or not tail or len(set(tail))!=len(tail) or not set(tail)<set(NAMES)):
            raise ValueError("Expected three detection levels and a nonempty proper subset of classes")
        for attr in ("cv2","cv3","dfl","nc","nl","reg_max","no","stride","i","f","type"):
            setattr(self,attr,getattr(head,attr))
        self.adapters = nn.ModuleList(WristBlock(c,mode,links="bounded") for c in (64,128))
        self.register_buffer("tail", torch.tensor(tail,dtype=torch.long))
        self.protect = True
        self.trace = False
        self.checks = []

    def forward(self,features):
        raw=[]
        for i,x in enumerate(features):
            logits = self.cv3[i](x)
            original = self.cv2[i](x)
            box = original
            if i<2:
                proposal = self.cv2[i](self.adapters[i](x))
                lock = logits.index_select(1,self.tail).amax(1,keepdim=True).sigmoid()>=GUARD
                box = torch.where(lock,original,proposal) if self.protect else proposal
                if self.trace:
                    with torch.no_grad():
                        active = logits.float().sigmoid().amax(1,keepdim=True)>.001
                        self.checks.append(torch.stack((active.sum(), (active&lock).sum(),
                            ((box!=original)&lock).sum(), ((box!=original)&active&~lock).sum())))
            raw.append(torch.cat((box,logits),1))
        return raw if self.training else (self._inference(raw),raw)


def make_model(tail,mode="full",init=True):
    net=build("plain")
    info=transfer(net,"wrist") if init else {}
    net.eval().requires_grad_(False)
    net.model[-1]=BoxAdapter(net.model[-1],tail,mode)
    net.eval()
    return net, info


def read_local(path):
    obj=torch.load(path,map_location="cpu",weights_only=True)
    if not isinstance(obj,dict):
        raise ValueError("Expected a box adaptation checkpoint")
    if obj.get("format")=="wrist39-refine-v1":
        from .refine import make_refined
        model,_=make_refined(obj["tail"],obj["mode"],False)
    elif obj.get("format")=="wrist39-localize-v1":
        model,_=make_model(obj["tail"],obj["mode"],False)
    else:
        raise ValueError("Expected a box adaptation checkpoint")
    model.load_state_dict(obj["state"],strict=True)
    if model.model[-1].tail.tolist()!=obj["tail"]:
        raise ValueError("Inconsistent protected classes")
    return model.eval()


def probe_step(head):
    result={}
    for i,block in enumerate(head.adapters):
        row = {}
        for group in ("geo","freq","ctx","project"):
            params=list(getattr(block,group).parameters())
            if any(p.grad is None for p in params):
                raise RuntimeError(f"Missing gradient in {group}")
            row[group]=float(sum(p.grad.abs().sum() for p in params))
        row["gamma"]=float(block.gamma_logit.grad.abs())
        link_grad=block.link_logits.grad
        if link_grad is None:
            if block.use_geo or block.use_context:
                raise RuntimeError("Missing gradient on an enabled connection")
            row["g_to_f"],row["f_to_c"]=0.,0.
        else:
            row["g_to_f"],row["f_to_c"]=link_grad.detach().abs().tolist()
        result[str(i+3)]=row
    return result


def train_one(args,ds,val,device,amp,stats,*,factory=make_model,prefix="localize",deadline=None,
              evaluator=evaluate):
    seed_all(args.seed)
    tail=[i for i,name in NAMES.items() if name in stats["tail"]]
    model,info=factory(tail,args.mode)
    model.to(device)
    head=model.model[-1]
    head.training=True
    head.adapters.train()
    head.trace=True
    trainable=[p for p in model.parameters() if p.requires_grad]
    assert {id(p) for p in trainable}=={id(p) for p in head.adapters.parameters()}
    opt=torch.optim.AdamW(trainable,lr=.001,weight_decay=.0001)
    scaler=torch.amp.GradScaler("cuda",enabled=amp,init_scale=512.)
    batches=loader(ds,args.batch,args.workers,True,args.seed)
    folder=new_run(prefix,args,val)
    record(folder/"transfer.json",dict(**info,train_keys_sha256=key_hash(ds.keys),
        images=len(ds),guard=GUARD,tail=stats["tail"],patients=stats["patients_per_class"],
        params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in trainable)))
    started=time.monotonic()
    costs=torch.zeros(3,device=device)
    updated=0
    grads=[]
    for step,batch in enumerate(batches):
        if deadline is not None and (time.monotonic()>=deadline or (folder/"STOP").exists()):
            raise RuntimeError("Stopped at batch boundary without publishing incomplete metrics")
        rate=.001*min(1,(step+1)/min(20,len(batches)))*(.05+.95*(1+math.cos(math.pi*step/len(batches)))/2)
        opt.param_groups[0]["lr"]=rate
        opt.zero_grad(set_to_none=True)
        for key in ("img","batch_idx","cls","bboxes"):
            batch[key]=batch[key].to(device,non_blocking=True)
        batch["img"]=batch["img"].float()/255.
        with torch.autocast(device.type,enabled=amp):
            loss,terms=model.loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm=nn.utils.clip_grad_norm_(trainable,10.,error_if_nonfinite=True)
        if step in (0,len(batches)//2,len(batches)-1):
            grads.append(dict(step=step+1,norm=norm.item(),branches=probe_step(head)))
        scale=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        updated+=int(scaler.get_scale()>=scale)
        costs+=terms
        if (step+1)%100==0 or step in (0,len(batches)-1):
            print("seed",args.seed,"batch",step+1,"/",len(batches),"seconds",
                  round(time.monotonic()-started,1),flush=True)
    if updated!=len(batches):
        raise RuntimeError("Incomplete optimizer updates")
    guard_counts=torch.stack(head.checks).reshape(-1,2,4).sum(0).tolist()
    head.trace=False
    head.checks.clear()
    if any(row[2]!=0 for row in guard_counts):
        raise RuntimeError("A protected box changed")
    telemetry=dict(updates=updated,gradients=grads,losses=(costs/len(batches)).tolist(),
        guard_counts=guard_counts,links=[(b.link_logits.detach().tanh().cpu()*torch.tensor([.25,.5])).tolist()
                                         for b in head.adapters])
    record(folder/"diagnostics.json",telemetry)
    state=dict(format=f"wrist39-{prefix}-v1",mode=args.mode,tail=tail,state=model.state_dict())
    torch.save(state,folder/"last.tmp")
    os.replace(folder/"last.tmp",folder/"last.pt")
    result=evaluator(model,val,folder,device,amp)
    record(folder/"metrics.json",dict(metrics=result,elapsed=time.monotonic()-started))
    record(folder/"completed.json",dict(epochs=1,updates=updated,images=len(ds)))
    print("AP",result["map50_95"],result["fracture_ap"],flush=True)
    return folder


def main():
    p=parser(__doc__)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--train-limit",type=positive,default=2048)
    p.add_argument("--mode",choices=("independent","geometry","context","full"),default="full")
    p.add_argument("--weights",type=Path)
    p.add_argument("--unguarded",action="store_true")
    a=check(p,p.parse_args())
    seeds=a.seeds or [a.seed]
    if (len(seeds)!=len(set(seeds)) or any(s<0 or s>=2**32 for s in seeds)
            or a.unguarded and not a.weights or a.weights and a.seeds):
        p.error("Use unique unsigned 32-bit training seeds. --unguarded only applies to --weights")
    try:
        manifest,val,device,amp=setup(a)
        if a.weights:
            model=read_local(a.weights)
            model.model[-1].protect=not a.unguarded
            folder=new_run("local-check",a,val)
            result=evaluate(model.to(device),val,folder,device,amp)
            record(folder/"metrics.json",dict(metrics=result,sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest()))
            print(result)
            return
        ds=WristData("train",manifest,a.size,a.batch,a.train_limit,augment=False)
        # Define the tail using the full training census, never the validation labels.
        full=WristData("train",manifest,a.size,a.batch,augment=False)
        stats=census(full)
        del full
        for seed in seeds:
            a.seed=seed
            train_one(a,ds,val,device,amp,stats)
    except (OSError,RuntimeError,ValueError,FloatingPointError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
