"""Keep task-aligned labels tied to the frozen detector during box adaptation."""
import hashlib
import math
import time

import torch
from ultralytics.utils.tal import make_anchors

from .balance import census
from .data import WristData
from .localize import make_model, train_one
from .run import check, new_run, parser, positive, record, setup


class FixedTargets:
    """Reuse the original logits that the protected three-scale head already computes."""
    def __init__(self,net):
        self.net=net
        self.head=net.model[-1]
        self.loss=None
        self.outputs=[[],[],[]]
        self.digest=hashlib.sha256()
        self.steps=0
        self.foreground=0
        self.hooks=[m.register_forward_hook(self._capture(i)) for i,m in enumerate(self.head.cv2)]

    def _capture(self,i):
        def save(module,args,out):
            if self.head.training:
                self.outputs[i].append(out.detach())
        return save

    @torch.no_grad()
    def teacher(self,preds):
        if [len(row) for row in self.outputs]!=[2,2,1]:
            raise ValueError("Expected original and proposed boxes for P3/P4, original for P5")
        dist=torch.cat([row[0].flatten(2) for row in self.outputs],2).transpose(1,2).contiguous()
        for row in self.outputs:
            row.clear()
        anchors,strides=make_anchors(preds,self.loss.stride,.5)
        return self.loss.bbox_decode(anchors,dist)*strides

    def _trace(self,module,args,result):
        _,boxes,scores,fg,_=result
        mask=fg.bool()
        ids=mask.nonzero()
        positive=torch.cat((boxes[mask],scores[mask]),1).float()
        if not torch.isfinite(positive).all():
            raise ValueError("Non-finite teacher assignment")
        self.steps+=1
        self.foreground+=len(ids)
        self.digest.update(len(ids).to_bytes(8,"little"))
        self.digest.update(ids.cpu().numpy().tobytes())
        self.digest.update(positive.cpu().numpy().tobytes())

    def __call__(self,preds,batch):
        if self.loss is None:
            self.loss=self.net.init_criterion()
        fixed=self.teacher(preds)
        def replace_boxes(module,args):
            if fixed.shape!=args[1].shape:
                raise ValueError("Teacher and adapter shapes differ")
            return (args[0],fixed.to(args[1]),*args[2:])
        assigner=self.loss.assigner
        before=assigner.register_forward_pre_hook(replace_boxes)
        after=assigner.register_forward_hook(self._trace)
        try:
            return self.loss(preds,batch)
        finally:
            before.remove()
            after.remove()

    def finish(self,expected):
        for hook in self.hooks:
            hook.remove()
        if any(self.outputs) or self.steps!=expected or self.foreground<=0:
            raise ValueError("Incomplete teacher trace")
        return dict(steps=self.steps,foreground=self.foreground,sha256=self.digest.hexdigest())


def train_fixed(a,train,val,device,amp,stats,deadline):
    traces=[]
    def factory(tail,mode):
        net,info=make_model(tail,mode)
        net.criterion=FixedTargets(net)
        traces.append(net.criterion)
        return net,info
    # No inference-time changes. Save a standard, reloadable localization model.
    folder=train_one(a,train,val,device,amp,stats,factory=factory,deadline=deadline)
    record(folder/"targets.json",traces[0].finish(math.ceil(len(train)/a.batch)))
    return folder


def main():
    p=parser(__doc__)
    p.add_argument("--arms",choices=("full","geometry","context","independent"),nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--minutes",type=positive,default=40)
    a=check(p,p.parse_args())
    if (len(set(a.arms))!=len(a.arms) or len(set(a.seeds))!=len(a.seeds)
            or not all(0<=s<2**32 for s in a.seeds) or a.minutes>120
            or a.val_limit or a.size!=1024 or a.batch!=4 or a.fp32 or a.device!="cuda"):
        p.error("Distinct arms and seeds, CUDA AMP, 1024, batch 4, full validation, <=120 minutes")
    a.train_limit=2048
    a.assignment="frozen"
    deadline=time.monotonic()+60*a.minutes
    try:
        manifest,val,device,amp=setup(a)
        train=WristData("train",manifest,1024,4,a.train_limit,augment=False)
        stats=census(WristData("train",manifest,1024,4,augment=False))
        root=new_run("targets",a,val)
        runs=[]
        for seed in a.seeds:
            for arm in a.arms:
                if (root/"STOP").exists() or time.monotonic()>=deadline:
                    raise RuntimeError("Stopped between runs")
                a.seed,a.mode=seed,arm
                print("arm",arm,seed,flush=True)
                folder=train_fixed(a,train,val,device,amp,stats,deadline)
                runs.append(folder.name)
                record(root/"index.json",dict(runs=runs))
        record(root/"completed.json",dict(runs=runs))
    except (ValueError,RuntimeError,FloatingPointError,OSError,KeyError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
