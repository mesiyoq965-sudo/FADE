"""Local-equivalence counterexamples, orientation locks, propensity weighting and leakage tests."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import patch_eval as ev
from . import patch_model as m
from . import patch_features as f
from . import patch_train as tr


class PatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)

    def test_padded_tower_has_no_foreign_bias(self):
        net=nn.Sequential(nn.Conv2d(3,6,3,padding=1),nn.Conv2d(6,7,3,padding=1),nn.Conv2d(7,64,1))
        net[0].bias.data.fill_(.7)
        x=torch.randn(2,3,6,8)
        pos=tuple(torch.tensor(v) for v in ([0,0,1,1],[0,3,5,0],[0,4,7,5]))
        z,ok=f.crop(x,pos)
        correct=net(x).permute(0,2,3,1)[pos]
        torch.testing.assert_close(f.tower(net,z,ok),correct,atol=1.e-6,rtol=1.e-5)
        self.assertGreater(float((net(z)[:,:,2,2]-correct).abs().max().detach()),1.e-3)

    def test_normal_axis_gate_partition(self):
        x=torch.randn(3,5,16,2,2,5,5)
        weights=torch.randn(len(m.ARMS),16,2,4,8)
        u=m.modulate(m.phase_bank(x),weights,m.ARMS)
        x[:,:,:,1]*=-1
        v=m.modulate(m.phase_bank(x),weights,m.ARMS)
        self.assertTrue((u.abs()<=.5).all())
        j=m.ARMS.index("tied")
        self.assertTrue(torch.equal(u[j,0],u[j,1]))
        self.assertFalse(torch.equal(u[j,0],v[j,0]))
        for i,k in enumerate(m.ARMS):
            if k!="tied":
                self.assertTrue(torch.equal(u[i,0],v[i,0]))
                self.assertFalse(torch.equal(u[i,1],v[i,1]))

    def test_tilt_invariants(self):
        z=torch.zeros(2,4,16)
        size=torch.full((2,4),12.)
        gamma=z.new_tensor(.06)
        def call(y):
            return m.bounded(z,y,gamma,16,size,("joint","direct"))
        y=torch.ones(2,2,4,16)
        self.assertTrue((call(y)==0).all())
        y[:,:,:,15]+=.005
        d=call(y)
        self.assertTrue((d[0,:,:2]<0).all() and (d[0,:,2:]>0).all())
        self.assertTrue((d[0].abs()>d[1].abs()).all())
        self.assertTrue((d.abs()<=m.MAX_FRACTION*size).all())
        torch.testing.assert_close(d,call(y+1.),atol=1.e-5,rtol=1.e-4)
        with self.assertRaises(ValueError):
            call(y[:1])

    def test_independent_updates_and_safety(self):
        block=nn.Module()
        block.gamma=torch.tensor(.06)
        block.fuse=nn.Conv2d(192,3,1)
        block.project=nn.Conv2d(64,64,1,bias=False)
        cv=nn.Sequential(nn.Conv2d(64,8,3,padding=1),nn.Conv2d(8,8,3,padding=1),nn.Conv2d(8,64,1))
        block.requires_grad_(False)
        cv.requires_grad_(False)
        head=SimpleNamespace(adapters=[block],cv2=[cv])
        z=torch.randn(3,f.width(0))
        z[:,-26:-1]=1.
        z[:,-1]=torch.tensor([0.,1.,0.])
        _,norm,_,_,_=f.unpack(z,0)
        norm[1].fill_(2.)
        norm[2].fill_(1.)
        sz=torch.full((3,4),30.)
        model=m.AxisGates(("joint","self"))
        d=model(head,0,z,sz)
        self.assertEqual(float(d.detach().abs().max()),0.)
        d[0,:,::2].sum().backward()
        g=model.weights[0].grad
        self.assertGreater(float(g[0,:,0].abs().sum()),0.)
        self.assertTrue((g[0,:,1]==0.).all() and (g[1]==0.).all())
        with torch.no_grad():
            model.weights[0][0].normal_(0.,.2)
            changed=model(head,0,z,sz)
        self.assertTrue((changed[:,1]==0.).all() and (changed[1]==0.).all())
        self.assertGreater(float(changed.abs().max()),0.)

    def test_class_balancing_and_fold_exclusion(self):
        r=np.zeros((7,12))
        r[:,5]=[2,7,2,7,2,7,4]
        r[:,4]=[.7,.6,.5,.4,.3,.2,.9]
        hits=np.ones((7,10),bool)
        allowed=np.array([1,1,1,1,0,0,1],bool)
        ids=np.arange(4)
        w=tr.calibration_weights(r,hits,allowed,ids)
        self.assertTrue((w[0,1:]>w[2,1:]).all())
        for group in ([0,2],[1,3]):
            np.testing.assert_allclose(w[group].sum(0),2.)
        hits[~allowed]=False
        r[~allowed,4]=1.
        np.testing.assert_array_equal(w,tr.calibration_weights(r,hits,allowed,ids))
        for bad in ([],[0,0,1],[0,2],[0,1,5],[0,1,6],[0,-1,1],[0,8]):
            with self.assertRaises(ValueError):
                tr.calibration_weights(r,hits,allowed,np.array(bad,int))

    def test_loss_tracks_ten_thresholds(self):
        origin=torch.tensor([[0.,0.,10.,10.]])
        truth=origin+torch.tensor([[1.,0.,1.,0.]])
        rank=torch.ones(1,11)
        d=torch.zeros(2,1,4,requires_grad=True)
        def calc(x):
            return m.loss(x,origin,truth,torch.ones_like(origin)*10,rank,("joint","geometry"))
        self.assertTrue((calc(truth-origin+d)<calc(d)).all())
        grad=torch.autograd.grad(calc(d).sum(),d)[0]
        self.assertTrue((grad[:,:,::2]<0.).all())
        self.assertFalse(torch.equal(grad[0],grad[1]))

    def test_gate_criterion_requires_each_seed_and_order(self):
        obj=dict(scores={k:{s:{o:dict(map50_95=.4,fracture=.6) for o in ("original","stable")}
            for s in range(3)} for k in ev.ALL})
        ev.review(obj)
        self.assertFalse(obj["eligible"])
        for v in obj["scores"]["joint"].values():
            for q in v.values():
                q.update(map50_95=.401,fracture=.61)
        ev.review(obj)
        self.assertTrue(obj["eligible"] and obj["all_controls"])
        obj["scores"]["self"][2]["stable"]["fracture"]=.61
        ev.review(obj)
        self.assertFalse(obj["eligible"])

    def test_reject_bad_shapes_and_argument_boundaries(self):
        for args in ((),("neutral","neutral"),("bogus",)):
            with self.assertRaises(ValueError):
                m.AxisGates(args)
        with self.assertRaises(ValueError):
            f.unpack(torch.empty(1,20),1)
        with self.assertRaises(ValueError):
            tr.batch_order(0,0)
        with self.assertRaises(ValueError):
            m.phase_bank(torch.empty(0,1))
        for module,cmd in ((f,"--split val --fit z --seed 3"),(tr,"--cache q --seed 0 --unknown"),
                (tr,"--cache x --seed 1 --minutes 61"),(ev,"--studies x x x"),(ev,"--fit q extra"),
                (ev,"--fit missing_xyz"),(ev,"--fit a --studies a b c")):
            with patch.object(sys,"argv",["script",*cmd.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    module.main()
            self.assertEqual(e.exception.code,2)


if __name__=="__main__":
    unittest.main()
