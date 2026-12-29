"""Regression checks for the second link, matched validation and tied scores."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import edge,tail_audit
from .blocks import pixel_grid,rms
from .edge import hint,make_edge,read_edge
from .localize import make_model
from .post_guard import replay,select
from .output_edge import orthogonal,make_output,read_output
from .tail_audit import ordered_ap,measure


class Gate(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(39)
        self.tail=[0,1,3,5,6]

    def test_redundant_subspace_is_rejected(self):
        x=torch.randn(3,6,11,13)
        g=torch.rand_like(x)
        redundant=.3*x+.15*g+2*rms(x,(1,))-.45
        self.assertLess(hint(x,redundant,g).abs().max().item(),4e-6)
        self.assertGreater(hint(x,redundant,g,False).abs().max().item(),.01)

    def test_bounds_orthogonality_and_singular_cases(self):
        for h,w in [(1,1),(1,2),(5,9),(14,11)]:
            x=torch.randn(2,7,h,w)
            s=torch.randn_like(x)
            for p in (torch.zeros_like(x),torch.ones_like(x),torch.full_like(x,.5),x.sigmoid()):
                d=hint(x,s,p)
                self.assertTrue(torch.isfinite(d).all())
                for q in (1,x,p,rms(x,(1,))):
                    self.assertLess((q*d).mean((2,3)).abs().max().item(),1e-5)
                for b in (-.5,.5):
                    y=p+b*d
                    self.assertTrue(((y>=0)&(y<=1)).all())
                    self.assertLessEqual((y-p).abs().max().item(),.125)
            self.assertEqual(hint(x*0,s*0,p).abs().max().item(),0.)

    def test_neutral_start_detached_hint_and_reload(self):
        for mode in (*edge.MODES,"output"):
            torch.manual_seed(67)
            first,_=make_model(self.tail,"geometry",False)
            torch.manual_seed(67)
            builder,restore=(make_output,read_output) if mode=="output" else (make_edge,read_edge)
            net,_=builder(self.tail,mode,False)
            saved=net.state_dict()
            self.assertTrue(all(torch.equal(saved[k],v) for k,v in first.state_dict().items()))
            h=net.model[-1]
            for i,m in enumerate(h.adapters):
                x=torch.randn(2,64*(i+1),12,15)
                y=first.model[-1].adapters[i](x)
                self.assertTrue(torch.equal(m(x),y))
                with torch.no_grad():
                    m.link_logits[1]=.2
                self.assertFalse(torch.equal(m(x),y))
                freq=torch.randn_like(x,requires_grad=True)
                out=m.ctx(x,freq,pixel_grid(x),.5*m.link_logits[1].tanh())
                out.square().mean().backward()
                self.assertIsNone(freq.grad)
                self.assertGreater(m.link_logits.grad[1].abs().item(),0.)
                if mode!="scalar":
                    self.assertGreater(m.ctx.delta.grad.abs().sum().item(),0.)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"last.pt"
                kind="output" if mode=="output" else "edge"
                torch.save(dict(format=f"wrist39-{kind}-v1",mode=mode,tail=self.tail,state=saved),path)
                restored=restore(path)
                z=torch.rand(1,3,128,128)
                with torch.no_grad():
                    self.assertTrue(torch.equal(restored(z)[0],net(z)[0]))
                torch.save(dict(format="not-edge"),path)
                with self.assertRaises(ValueError):
                    restore(path)

    def test_orthogonal_context_magnitude(self):
        x=torch.randn(2,8,11,17)
        c=torch.randn_like(x)
        s=torch.randn_like(x)
        y=orthogonal(x,s,c)
        self.assertTrue((y.norm(dim=(2,3))<=c.norm(dim=(2,3))+1e-5).all())
        for q in (1,x,c,rms(x,(1,))):
            self.assertLess((y*q).mean((2,3)).abs().max().item(),1e-5)
        self.assertEqual(orthogonal(x,s,0*c).abs().max().item(),0.)
        self.assertLess(orthogonal(x,x+c,c).abs().max().item(),1e-5)


class Ranks(unittest.TestCase):
    def sample(self):
        rows=np.zeros((9,6),np.float32)
        rows[:,4]=[.8,.8,.6,.2,.5,.1,.3,.95,.93]
        rows[:,5]=[0,0,1,2,3,4,5,6,7]
        tp=np.zeros((9,10),bool)
        tp[0]=True
        return rows,tp,np.arange(8)

    def test_tail_ap_does_not_change_when_other_classes_change(self):
        rows,tp,gt=self.sample()
        a=ordered_ap(rows[:-1],tp[:-1],gt,True)
        b=ordered_ap(rows,tp,gt,True)
        self.assertEqual(a["bone_anomaly"],b["bone_anomaly"])
        self.assertAlmostEqual(b["bone_anomaly"],.995)
        report=measure(rows,tp,gt,np.array([0,len(tp)]))
        self.assertEqual(report["details"]["bone_anomaly"]["unique_scores"],1)
        self.assertEqual(report["details"]["bone_anomaly"]["boxes"],2)
        rows[1,4]=.81
        self.assertLess(ordered_ap(rows,tp,gt,True)["bone_anomaly"],.51)

    def test_bad_records_and_empty_predictions(self):
        rows,tp,gt=self.sample()
        self.assertEqual(sum(ordered_ap(rows[:0],tp[:0],gt,True).values()),0)
        with self.assertRaises(ValueError):
            measure(rows,tp,gt,np.array([0,8]))
        with self.assertRaises(ValueError):
            ordered_ap(rows,tp,gt[:-1],True)
        rows[2,4]=np.nan
        with self.assertRaises(ValueError):
            ordered_ap(rows,tp,gt,True)

    def test_invalid_experiments(self):
        for mod,option in [(edge,"--arms partial partial"),(edge,"--arms scalar --minutes 0"),
                           (edge,"--arms channel --seeds 1 1"),(edge,"--arms xyz"),
                           (tail_audit,"--weights missing"),(tail_audit,"--unknown")]:
            with patch.object(sys,"argv",[mod.__name__,*option.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    mod.main()
                self.assertEqual(e.exception.code,2)

    def test_cap_replacement_uses_predictions_only(self):
        rows,tp,gt=self.sample()
        base=np.tile(rows[2],(100,1))
        base[0]=rows[0]
        proposed=base.copy()
        proposed[-1]=rows[1]
        proposed[-1,1]=.1
        ref=dict(gt=gt,rows=base,tp=np.zeros((100,10),bool),offsets=np.array([0,100]))
        new=dict(ref,rows=proposed,tp=np.ones((100,10),bool))
        scores,edits=replay(ref,new,[0])
        self.assertEqual(edits[0]["added"],[dict(cls=0,matched=True)])
        self.assertEqual(scores,measure(**ref))
        # Even favourable new matches must not affect the choice.
        new["tp"][:]=False
        self.assertEqual(replay(ref,new,[0])[0],scores)
        before=torch.from_numpy(base)
        alt=before.clone()
        alt[3,0]=1
        self.assertIs(select(before,alt,torch.tensor([0.]))[0],alt)
        self.assertTrue(select(before,alt[:0],torch.tensor([0.]))[1])
        self.assertFalse(select(before[:0],alt[:0],torch.tensor([0.]))[1])
        with self.assertRaises(ValueError):
            select(before,alt,torch.tensor([]))
        with self.assertRaises(ValueError):
            replay(ref,dict(new,gt=gt[::-1]),[0])

    def test_partial_acceptance_requires_both_score_orders(self):
        from .edge_report import contrasts
        raw={name:{s:{k:{"map50_95":.6 if name=="partial" else .5}
                           for k in ("original","stable")} for s in range(3)}
             for name in ("independent","geometry","full",*edge.MODES)}
        checks={name:{s:dict(different_boxes=[],different_matches=[]) for s in range(3)}
                for name in raw}
        self.assertTrue(contrasts(raw,checks)[1])
        raw["partial"][0]["stable"]["map50_95"]=.49
        self.assertFalse(contrasts(raw,checks)[1])
        del raw["partial"][1]
        with self.assertRaises(ValueError):
            contrasts(raw,checks)


if __name__=="__main__":
    unittest.main()
