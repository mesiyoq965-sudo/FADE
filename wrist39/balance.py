"""Bounded quality-aware rare-class multipliers based only on unique training patients."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .data import NAMES


def census(ds):
    boxes, views, people = Counter(), Counter(), [set() for _ in NAMES]
    patients = set()
    for key,label in zip(ds.keys,ds.labels,strict=True):
        pid = int(key.split("_")[0])
        patients.add(pid)
        ids = [int(c) for c in label["cls"].reshape(-1)]
        boxes.update(ids)
        views.update(set(ids))
        for k in set(ids):
            people[k].add(pid)
    if not patients:
        raise ValueError("An empty dataset cannot define class weights")
    threshold = len(patients)/10
    counts = [len(p) for p in people]
    weights = [min(2.5,max(1.,(threshold/n)**.35)) if n else 1. for n in counts]
    return dict(patients=len(patients), boxes=[boxes[k] for k in NAMES],
                views=[views[k] for k in NAMES], patients_per_class=counts,
                threshold=threshold, weights=weights, classes=list(NAMES.values()),
                tail=[NAMES[i] for i,n in enumerate(counts) if 0 < n < threshold])


def multiplier(q, weights):
    # q is a detached assignment target, not the predicted probability.
    return 1 + (weights-1)*q.float().clamp(0,1).sqrt()


class QualityBCE(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weights", weights)
        self.register_buffer("mass", weights.new_zeros(3,len(weights)))

    def forward(self, logits, q):
        loss = F.binary_cross_entropy_with_logits(logits,q,reduction="none")
        scale = multiplier(q,self.weights)
        with torch.no_grad():
            # Absolute derivative contributions before the shared per-batch normalization.
            p = logits.detach().float().sigmoid()
            correct = (q-p).clamp_min(0)
            self.mass[0] += correct.sum((0,1))
            self.mass[1] += (correct*scale).sum((0,1))
            self.mass[2] += ((p-q).clamp_min(0)*scale).sum((0,1))
        return loss * scale


class QualityBoxes(nn.Module):
    def __init__(self, original, weights):
        super().__init__()
        self.original = original
        self.register_buffer("weights", weights)
        self.register_buffer("mass", weights.new_zeros(2,len(weights)))

    def forward(self, pred_dist, pred_boxes, anchors, targets, q, normalizer, foreground):
        weighted = q * multiplier(q,self.weights)
        with torch.no_grad():
            self.mass[0] += q.float().sum((0,1))
            self.mass[1] += weighted.sum((0,1))
        return self.original(pred_dist,pred_boxes,anchors,targets,weighted,normalizer,foreground)


def attach(net, stats, enable):
    criterion = net.init_criterion()
    w = torch.tensor(stats["weights"],device=next(net.parameters()).device,dtype=torch.float32)
    if not enable:
        w = torch.ones_like(w)
    criterion.bce = QualityBCE(w)
    criterion.bbox_loss = QualityBoxes(criterion.bbox_loss,w)
    net.criterion = criterion
    return criterion


def audit(criterion):
    bce,box = criterion.bce.mass, criterion.bbox_loss.mass
    fields = ("cls_up_raw","cls_up_weighted","cls_down_weighted","box_raw","box_weighted")
    rows = torch.cat((bce,box)).cpu().T.tolist()
    bce.zero_()
    box.zero_()
    return {name:dict(zip(fields,rows[i])) for i,name in NAMES.items()}
