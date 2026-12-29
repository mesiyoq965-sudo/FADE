"""Tests for DFL quantisation, calibration leakage, AP sensitivity and routing."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import rank_dfl,rank_eval,rank_train,rank_extra,rank_live
from .rank_dfl import gather
from .rank_model import spread,calibrate,lookup,apply_policy,HEAD
from .rank_influence import leverage,route,learn
from .rank_train import policy
from .task_features import WIDTH


class TestRank(unittest.TestCase):
    def test_quantisation_floor_and_nonadjacent_bins(self):
        r=np.zeros((3,WIDTH))
        r[:,2:4]=[16.,32.]
        r[:,10]=[3,3,4]
        z=np.full((3,4,16),-1000.)
        z[0,:,1:3]=0.
        z[1:,:,0]=0.
        z[1:,:,3]=0.
        u=spread(r,z)
        np.testing.assert_array_equal(u[0],0.)
        np.testing.assert_allclose(u[1],np.sqrt(2)*np.array([.5,.25,.5,.25]))
        np.testing.assert_allclose(u[2],u[1]*2)
        with self.assertRaises(ValueError):
            spread(r,z[:2])
        z[1,0,1]=np.nan
        with self.assertRaises(ValueError):
            spread(r,z)

    def test_gather_repeated_anchor_and_all_levels(self):
        layers=[torch.full((2,72,1,i+1),i,dtype=torch.float32) for i in range(3)]
        got=gather(layers,[torch.tensor([0,1,2,3]),torch.tensor([5,5])])
        self.assertEqual(got.shape,(6,4,16))
        self.assertEqual(got[:,2,7].tolist(),[0.,1.,1.,2.,2.,2.])
        with self.assertRaises(ValueError):
            gather(layers[:2],[])

    def test_constant_data_and_frozen_calibration(self):
        a=np.zeros((100,4))
        m=calibrate(a,a)
        np.testing.assert_array_equal(lookup(m,a),1.)
        x=np.arange(400).reshape(100,4)/400
        m=calibrate(x,x+.1)
        self.assertGreater(lookup(m,x)[-1,-1],lookup(m,x)[0,0])
        on_one=lookup(m,x[:1])
        np.testing.assert_array_equal(lookup(m,np.r_[x[:1],x*100])[:1],on_one)
        with self.assertRaises(ValueError):
            calibrate(x[:1],x[:1])
        with self.assertRaises(ValueError):
            calibrate(-x,x)

    def test_gradient_of_rank_proxy_including_false_positives(self):
        q=np.array([[.1,.2],[.8,.5],[.4,.6]],float)
        weights=leverage(q)
        def score(a):
            return np.sum(a*np.cumsum(a,axis=0)/np.arange(1,len(a)+1)[:,None])
        for ix in np.ndindex(q.shape):
            d=np.zeros_like(q)
            d[ix]=1e-6
            self.assertAlmostEqual((score(q+d)-score(q-d))/2e-6,weights[ix],8)
        self.assertGreater(leverage(np.array([[1.]]))[0,0],leverage(np.array([[0.],[1.]]))[1,0])
        with self.assertRaises(ValueError):
            leverage(q*2)

    def test_stability_penalty_abstains_and_forced_does_not(self):
        def scores(v):
            return {k:v for k in HEAD}
        trials={}
        for i in range(3):
            trials[i]={}
            for name in ("single","anchor","u_half","n_half","u_neutral"):
                gain=0. if name in ("single","anchor") else .25
                value=.5+(gain if i==0 else -.45*gain)
                trials[i][f"{name}:{gain}"]=dict(key=name,gain=gain,ap=scores(value),loss=scores(1-value))
        plan=policy(trials)
        self.assertEqual(plan["joint"][2]["key"],"single")
        self.assertEqual(plan["peri_joint"][4]["key"],"anchor")
        self.assertEqual(plan["peri_force"][4]["key"],"u_half")
        with self.assertRaises(ValueError):
            policy({0:trials[0]})

    def test_peri_lock_and_no_tail_updates(self):
        r=np.zeros((8,WIDTH))
        r[:,5]=np.arange(8)
        r[:,10]=3
        r[:,2:4]=20.
        r[:,6:10]=r[:,:4]+1
        out=dict(single=np.full((8,4),.02))
        plan={"joint":{i:dict(key="anchor" if i==4 else "single",gain=0.) for i in HEAD}}
        coords=apply_policy(r,out,plan,"joint")
        np.testing.assert_array_equal(coords[[0,1,3,4,5,6]],r[[0,1,3,4,5,6],:4])
        self.assertFalse(np.array_equal(coords[2],r[2,:4]))

    def test_per_box_direction_learns(self):
        rng=np.random.default_rng(39)
        z=rng.normal(size=(64,25))
        gate=rng.normal(size=(64,3))
        desc=(z,z*.1,z*.5,gate,np.ones((64,4)))
        b=np.tile([0.,0.,10.,10.],(64,1))
        t=b+.15*np.sign(z[:,:1])
        m=learn("adaptive",desc,b,t,np.ones((64,10)),.05)
        self.assertLess(m["final"],m["initial"])
        self.assertGreater(np.linalg.norm(m["theta"]),0.)
        self.assertGreater(np.linalg.norm(m["beta"]),0.)
        np.testing.assert_allclose(route("fixed",*desc[:4],m["theta"]),z*.55)

    def test_cli_inputs(self):
        for mod,s in ((rank_train,"--dfl a --features x x x"),(rank_dfl,"--features a b c --minutes 0"),
                      (rank_eval,"--fit missing --extra"),(rank_live,"--study x --seed -1"),
                      (rank_extra,"--study x --minutes 61")):
            with patch.object(sys,"argv",["test",*s.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    mod.main()
                self.assertEqual(e.exception.code,2)
