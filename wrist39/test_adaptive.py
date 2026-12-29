"""Counterexamples for a fixed-norm, direction-only context connection."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import adaptive,centered,freeze_policy
from .adaptive import (AdaptiveContext,MODES,FIXED,RHO,inject,split_signal,power,
                       make_adaptive,read_adaptive,describe,correlation)
from .adaptive_report import OLD,compare_all,pass_both,direction_change
from .centered import CenteredContext,make_centered,read_centered
from .freeze_policy import MeanContext,MeanCentered
from .localize import make_model,probe_step
from .post_guard import load,select,replay


class DirectionOnly(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)
        torch.set_num_threads(3)

    def test_strength_and_monotonicity(self):
        for scale in (.01,1.,40.):
            x=torch.randn(3,5,15,19)*scale
            c=torch.randn_like(x)*scale
            f=x+2*c+.3*torch.randn_like(x)
            r,s,h,cf,active=split_signal(x,f,c)
            self.assertTrue(active.all())
            before=torch.ones_like(cf)
            for level in (0.,.25,.5,.9,1.):
                delta=inject(c,r,s,cf,active,level)-c
                torch.testing.assert_close((power(delta)/cf).sqrt(),torch.full_like(cf,RHO),
                                           rtol=0,atol=1e-7)
                actual=correlation(delta,s).square()
                predicted=(1-level)**2*power(s)/(power(r)+(1-level)**2*power(s))
                torch.testing.assert_close(actual,predicted,atol=2e-5,rtol=0)
                self.assertTrue((actual<=before+1e-6).all())
                before=actual
            self.assertLess(before.max().item(),1e-8)

    def test_direction_gradient_is_tangent(self):
        r=torch.tensor([1.,-1.,0.,0.],dtype=torch.float64).reshape(1,1,2,2)
        s=torch.tensor([0.,0.,2.,-2.],dtype=torch.float64).reshape_as(r)
        c=r*3
        z=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        def update(t):
            return inject(c,r,s,power(c),torch.ones_like(power(c),dtype=torch.bool),t.sigmoid())-c
        delta=update(z)
        grad=torch.autograd.functional.jacobian(update,z)
        self.assertLess((delta*grad).sum().abs().item(),1e-15)
        self.assertAlmostEqual((grad.norm()/delta.norm()).item(),.25,places=10)
        self.assertTrue(torch.autograd.gradcheck(update,(z,)))

    def test_same_weight_angular_effect_and_inconsistent_measurements(self):
        left=np.array([[[0.,RHO,1.,.5,.5]]])
        right=np.array([[[1.,RHO,1.,.5,0.]]])
        self.assertEqual(direction_change(left,left)["mean_chord"],0.)
        effect=direction_change(left,right)
        self.assertAlmostEqual(effect["mean_angle_deg"],45.)
        self.assertAlmostEqual(effect["mean_chord"],RHO*2*np.sin(np.pi/8))
        bad=right.copy()
        bad[0,0,3]=.4
        with self.assertRaises(ValueError):
            direction_change(left,bad)
        bad=right.copy()
        bad[0,0,4]=.3
        with self.assertRaises(ValueError):
            direction_change(left,bad)
        with self.assertRaises(ValueError):
            direction_change(left[:0],right[:0])

    def test_score_lock_preserves_ties_and_allows_head_localization(self):
        base=torch.tensor([[0,0,1,1,.8,0],[0,0,1,1,.8,2],[0,0,1,1,.8,4]])
        tail=torch.tensor([0])
        proposal=base.clone()
        proposal[1,0]=.25
        out,used=select(base,proposal,tail,lock_scores=True)
        self.assertFalse(used)
        self.assertIs(out,proposal)
        other=proposal.clone()
        other[2,4]=.7
        for z in (other,proposal[:2],proposal[[0,2,1]]):
            self.assertFalse(select(base,z,tail)[1])
            self.assertTrue(select(base,z,tail,lock_scores=True)[1])
        before=dict(gt=np.arange(8),offsets=np.array([0,3]),rows=base.numpy(),tp=np.zeros((3,10),bool))
        after=dict(before,rows=other.numpy(),tp=np.ones((3,10),bool))
        result,edits=replay(before,after,[0],lock_scores=True)
        self.assertEqual(edits,[{"ordinal":0}])
        self.assertEqual(result["original"],result["stable"])
        self.assertEqual(sum(result["original"].values()),0.)

    def test_common_degeneracy_mask_and_no_nan(self):
        for shape in ((1,4,1,1),(2,3,11,9)):
            x=torch.randn(*shape)
            for f,c in ((x,x*.5),(x*0,x),(torch.randn_like(x),x*0)):
                r,s,h,cf,active=split_signal(x,f,c)
                self.assertFalse(active.any())
                self.assertTrue(torch.isfinite(h).all())
                for value in (0.,.5,1.):
                    a=torch.tensor(value,requires_grad=True)
                    y=inject(c,r,s,cf,active,a)
                    self.assertTrue(torch.equal(y,c))
                    y.sum().backward()
                    self.assertEqual(float(a.grad),0.)

    def test_identical_initialization_and_conditional_routing(self):
        tail=[0,1,3,5,6]
        x=[torch.randn(2,k,n,n) for k,n in ((64,16),(128,8),(256,4))]
        torch.manual_seed(19)
        original,_=make_model(tail,"geometry")
        reference=original.state_dict()
        first=None
        for mode in ("half","learned","adaptive","none","all"):
            torch.manual_seed(19)
            net,_=make_adaptive(tail,mode)
            state=net.state_dict()
            self.assertTrue(all(torch.equal(state[k],v) for k,v in reference.items()))
            head=net.model[-1]
            head.training=True
            head.protect=False
            head.adapters.train()
            for m in head.adapters:
                m.ctx.trace={"train":[],"val":[]}
            raw=head(x)
            if first is None:
                first=[v.detach() for v in raw]
            if mode in ("learned","adaptive"):
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(first,raw)))
            if mode in ("none","all"):
                self.assertFalse(torch.equal(first[0],raw[0]))
            sum(y[:,:64].square().mean() for y in raw).backward()
            for level,values in probe_step(head).items():
                self.assertEqual(values["f_to_c"]==0,mode in FIXED)
                m=head.adapters[int(level)-3]
                stats=describe(m.ctx.trace["train"][0].numpy())
                self.assertEqual(stats["lambda_mean"],FIXED.get(mode,.5))
                if mode=="adaptive":
                    self.assertTrue(m.ctx.routing.grad.abs().gt(0).all())
            torch.optim.AdamW(head.adapters.parameters(),lr=.001).step()
            self.assertTrue(all(".adapters." in k or torch.equal(value,reference[k])
                                for k,value in net.state_dict().items()))
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/"last.pt"
                torch.save(dict(format="wrist39-adaptive-v1",mode=mode,tail=tail,state=net.state_dict()),path)
                restored=load(path)
                self.assertEqual(restored.model[-1].nl,3)
                net.eval()
                head.protect=True
                z=torch.rand(1,3,128,128)
                with torch.no_grad():
                    self.assertTrue(torch.equal(net(z)[0],restored(z)[0]))
                torch.save(dict(format="wrong"),path)
                with self.assertRaises(ValueError):
                    read_adaptive(path)

    def test_frozen_is_per_channel_and_prediction_independent(self):
        ctx=AdaptiveContext(4,"adaptive")
        with torch.no_grad():
            ctx.routing.fill_(.2)
        mean=torch.tensor([.1,.2,.3,.4])
        fixed=MeanContext(ctx,mean)
        features=torch.randn(3,4,1,3)
        self.assertFalse(torch.equal(ctx.fraction(features,0.),ctx.fraction(-features,0.)))
        for z in (features,-features):
            self.assertTrue(torch.equal(fixed.fraction(z,0.)[:,:,0,0],mean.expand(3,4)))
        for k,v in ctx.state_dict().items():
            self.assertTrue(torch.equal(v,fixed.state_dict()[k]))

    def test_centered_history_is_lagged_and_eval_is_per_image(self):
        ctx=CenteredContext(4)
        start=torch.ones(4,4,1,3)*.5
        self.assertTrue(torch.equal(ctx.normalize(start),torch.zeros_like(start)))
        batch=torch.randn_like(start)
        d=batch-.5
        torch.testing.assert_close(ctx.normalize(batch),d/(d.square()+.02**2).sqrt())
        torch.testing.assert_close(ctx.history[0],.485+.03*batch.mean(0))
        torch.testing.assert_close(ctx.history[1],.2425+.03*batch.square().mean(0))
        ctx.eval()
        history=ctx.history.clone()
        with torch.no_grad():
            ctx.routing.copy_(torch.tensor([.3,-.2,.1]))
        probs=ctx.fraction(batch,0.)
        torch.testing.assert_close(ctx.fraction(batch[:1],0.),probs[:1])
        self.assertFalse(torch.equal(probs,ctx.fraction(-batch,0.)))
        self.assertTrue(torch.equal(ctx.history,history))
        self.assertEqual(ctx.seen.item(),2)
        mean=probs.mean(0).flatten().detach()
        fixed=MeanCentered(ctx,mean).eval()
        for x in (batch,-batch):
            self.assertTrue(torch.equal(fixed.fraction(x,0.)[:,:,0,0],mean.expand(4,4)))
        for k,v in ctx.state_dict().items():
            self.assertTrue(torch.equal(v,fixed.state_dict()[k]))

    def test_centered_checkpoint_preserves_history_and_dispatch(self):
        tail=[0,1,3,5,6]
        net,_=make_centered(tail)
        for m in net.model[-1].adapters:
            ctx=m.ctx.train()
            ctx.normalize(torch.randn(3,ctx.history.shape[1],1,3))
            with torch.no_grad():
                ctx.routing.fill_(.09)
        net.eval()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"centered.pt"
            torch.save(dict(format="wrist39-centered-v1",mode="centered",
                            tail=tail,state=net.state_dict()),path)
            restored=load(path)
            z=torch.rand(1,3,128,128)
            with torch.no_grad():
                self.assertTrue(torch.equal(net(z)[0],restored(z)[0]))
            for m in restored.model[-1].adapters:
                self.assertEqual(m.ctx.seen.item(),1)
            torch.save(dict(format="wrong"),path)
            with self.assertRaises(ValueError):
                read_centered(path)

    def test_bad_instrumentation_and_invalid_cli(self):
        a=np.zeros((2,4,5),np.float32)
        with self.assertRaises(ValueError):
            describe(a)
        a[:,:,2]=1
        with self.assertRaises(ValueError):
            describe(a)
        a[:,:,1]=RHO
        a[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            describe(a)
        for mod,arg in ((adaptive,"--arms bad"),(adaptive,"--arms adaptive adaptive"),
                        (adaptive,"--arms all --seeds 0 0"),(adaptive,"--arms half --minutes 0"),
                        (adaptive,"--arms learned --val-limit 20"),(adaptive,"--unknown"),
                        (centered,"--seeds 1 1"),(centered,"--seeds -1"),
                        (centered,"--batch 2"),(centered,"--minutes 1000"),
                        (freeze_policy,"--queue missing-policy-queue"),
                        (freeze_policy,"--queue missing --source learned")):
            with patch.object(sys,"argv",[mod.__name__,*arg.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    mod.main()
                self.assertEqual(e.exception.code,2)

    def test_no_winner_from_one_order_or_a_partial_set(self):
        raw={name:{seed:{k:{"map50_95":.45 if name=="adaptive" else .44}
                        for k in ("stable","original")} for seed in range(3)}
             for name in (*OLD,*MODES,"frozen")}
        self.assertTrue(pass_both(compare_all(raw),"adaptive_minus_geometry"))
        raw["adaptive"][1]["original"]["map50_95"]=.44
        self.assertFalse(pass_both(compare_all(raw),"adaptive_minus_geometry"))
        raw["centered"]=raw["adaptive"]
        with self.assertRaises(ValueError):
            compare_all(raw)
        raw["centered_frozen"]=raw["frozen"]
        self.assertFalse(pass_both(compare_all(raw),"centered_minus_geometry"))
        del raw["frozen"][0]
        with self.assertRaises(ValueError):
            compare_all(raw)

    def test_gradient_flows_to_routing_but_not_the_prompt(self):
        from .blocks import pixel_grid
        x=torch.randn(2,4,13,11)
        prompt=torch.randn_like(x,requires_grad=True)
        ctx=AdaptiveContext(4,"adaptive")
        t=torch.tensor(0.,requires_grad=True)
        y=ctx(x,prompt,pixel_grid(x),t)
        (x*y).sum().backward()
        self.assertIsNone(prompt.grad)
        self.assertGreater(abs(float(t.grad)),0.)
        self.assertGreater(ctx.routing.grad.abs().sum().item(),0.)
        self.assertGreater(ctx.split.weight.grad.abs().sum().item(),0.)


if __name__=="__main__":
    unittest.main()
