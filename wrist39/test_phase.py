"""Checks for outward sign, phase, branch controls, patient-fold policy and replay."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import phase_bootstrap,phase_eval,phase_features,phase_gate,phase_live,phase_model,phase_train
from .phase_features import grid,edges,riesz,sample,relative,describe
from .phase_model import SIGN,CHANNELS,proposal,robust,diagnostic
from .task_features import WIDTH


class TestBoundary(unittest.TestCase):
    def test_sinusoid_quadrature_and_dc(self):
        for h,w in ((30,40),(31,41)):
            x=torch.arange(w)*2*torch.pi*4/w
            u=x.cos().expand(1,1,h,w)
            z=riesz(u)
            torch.testing.assert_close(z[0,0,0,0],x.cos(),atol=2.e-6,rtol=0)
            torch.testing.assert_close(z[0,0,1,0],x.sin(),atol=2.e-6,rtol=0)
            self.assertLess(float(z[0,0,2].abs().max()),2.e-6)
            self.assertEqual(float(riesz(torch.ones_like(u)).abs().max()),0.)

    def test_nyquist_axis(self):
        x=(torch.arange(32)%2).float().expand(1,1,32,32)
        self.assertLess(float(riesz(x)[:,:,1:].abs().max()),1.e-5)

    def test_normal_orientation_and_step(self):
        b=torch.tensor([[30.,30.,70.,70.]])
        p,q=grid(b,100)
        torch.testing.assert_close((p[0,:,4,6]+1)*50,
                    torch.tensor([[30.,50.],[50.,30.],[70.,50.],[50.,70.]]))
        im=torch.zeros(1,100,100)
        im[:,30:70,30:70]=1.
        v=edges(sample(im,q).squeeze(-1))
        self.assertTrue((v[0,:,4,0]<0).all())
        self.assertTrue((v[0,:,4,3]>.999).all())
        # Move the true left border in by three pixels.
        im[:,:,:33]=0.
        g=edges(sample(im,q).squeeze(-1))[0,0,:,1]
        self.assertLess(int(g.argmax()),4)

    def test_cross_phase_reverses_with_normal(self):
        v=torch.zeros(1,4,1,1,9)
        v[...,4]=1.
        v[...,6]=1.
        f=relative(v)
        self.assertAlmostEqual(float(f[0,0,0,5]),-float(f[0,2,0,5]))
        self.assertGreater(float(f[0,2,0,5]),.9)
        self.assertEqual(float(f[...,4].abs().max()),0.)
        self.assertEqual(float(f[...,8:].abs().max()),0.)

    def test_empty_static_and_tiny(self):
        x=torch.zeros(2,3,32,32)
        states={i:(x,x,x) for i in (0,1)}
        r=torch.zeros(2,12)
        r[:,5]=torch.tensor([2.,4.])
        r[:,10]=3
        r[:,6:10]=torch.tensor([-2.,3.,-1.99,3.01])
        result=describe(x,states,[r[:0],r])
        self.assertEqual(tuple(result.shape),(2,4,9,16))
        self.assertEqual(float(result.abs().max()),0.)
        self.assertEqual(len(describe(x,states,[r[:0],r[:0]])),0)

    def test_regression_sign_and_overshoot(self):
        h=np.linspace(-1,1,500)[:,None]
        y=h[:,0]*.04
        y[0]=4.
        b=robust(h,y,np.ones(len(y))/len(y),.05)
        self.assertGreater(b[0],.02)
        self.assertLess(b[0],.04)
        r=self.rows()
        single=r[:,:6].copy()
        moved=single.copy()
        moved[:,:4]+=SIGN*4
        t=dict(ix=np.array([0,1]),truth=single[:2,:4]+SIGN)
        d=diagnostic(r,t,single,moved)
        self.assertEqual(d[2][0]["accuracy"],1.)
        self.assertLess(d[2][0]["mse_drop"],0.)

    @staticmethod
    def rows():
        r=np.zeros((5,WIDTH),np.float32)
        r[:,:4]=r[:,6:10]=[20,25,120,75]
        r[:,4]=.9
        r[:,5]=[2,7,4,1,2]
        r[:,10]=[3,4,3,3,5]
        return r

    def test_only_active_outward_and_protected(self):
        r=self.rows()
        out=dict(single=np.zeros((5,4)),joint=np.tile(SIGN*.02,(5,1)))
        x=proposal(r,out,"joint",{2:.5,7:1.})
        np.testing.assert_allclose(x[0],[19.,24.5,121.,75.5])
        np.testing.assert_allclose(x[1],[18.,24.,122.,76.])
        np.testing.assert_array_equal(x[2:],r[2:,:4])
        for bad in (np.nan,1.2,-.4):
            with self.assertRaises(ValueError):
                proposal(r,out,"joint",{2:bad,7:1.})
        out["joint"][0,0]=np.nan
        with self.assertRaises(ValueError):
            proposal(r,out,"joint",{2:1.,7:1.})

    def test_equal_dimensions_and_malformed_inputs(self):
        self.assertEqual({len(phase_model.columns(k)) for k in ("joint","neutral","separate")},{108})
        for key in CHANNELS:
            ids=phase_model.columns(key)
            self.assertEqual(len(set(ids)),len(ids))
            self.assertLess(max(ids),18*9)
        r=self.rows()
        with self.assertRaises(ValueError):
            phase_model.signals(r,np.zeros((5,4,9,15)),np.zeros((5,4)),np.zeros((5,4)))
        with self.assertRaises(ValueError):
            phase_model.predict(r,None,None,None,("joint","joint"))

    def test_bound_and_consistency(self):
        v=np.array([[1.,-2.,0.,1.]])
        np.testing.assert_allclose(phase_gate.trust(v,v),1.)
        np.testing.assert_allclose(phase_gate.trust(v,-v),[[1/3,1/3,1.,1/3]])
        np.testing.assert_allclose(phase_gate.trust(v,0*v),[[.5,.5,1.,.5]])
        with self.assertRaises(ValueError):
            phase_gate.trust(v,np.zeros((2,4)))
        with self.assertRaises(ValueError):
            phase_gate.trust(v,v*np.nan)

    def test_selection_has_no_default_win(self):
        trials={s:{f"{k}:{g}":dict(ap={"2":.5,"7":.6}) for k,g in phase_train.TRIALS} for s in range(3)}
        self.assertEqual(phase_train.select(trials)["joint"]["2"]["gain"],0.)
        for v in trials.values():
            v["joint:0.5"]["ap"]["2"]=.6
        self.assertEqual(phase_train.select(trials)["joint"]["2"]["gain"],.5)
        del trials[1]["joint:0.5"]
        with self.assertRaises(ValueError):
            phase_train.select(trials)

    def test_patient_resampling_and_duplicated_rank_ties(self):
        groups=np.array([0,0,1,1,1,3])
        got=phase_bootstrap.group_copy(groups,np.array([2,0,1,2]))
        np.testing.assert_array_equal(got,[0,1,0,1,5,5])
        with self.assertRaises(ValueError):
            phase_bootstrap.group_copy(groups[::-1],np.ones(4,dtype=int))
        with self.assertRaises(ValueError):
            phase_bootstrap.integral(np.array([True,True]),1)
        for mask in range(128):
            flags=np.array([(mask>>i)&1 for i in range(7)],dtype=bool)
            for n in (max(1,int(flags.sum())),11):
                hits=flags.cumsum()
                rec=np.r_[0.,hits/n,1.]
                prec=np.r_[1.,hits/np.arange(1,8),0.]
                env=np.maximum.accumulate(prec[::-1])[::-1]
                grid=phase_bootstrap.GRID
                ref=np.trapezoid(np.interp(grid,rec,env),grid)
                self.assertAlmostEqual(phase_bootstrap.integral(flags,n),ref,places=13)

    def test_invalid_cli_and_missing_artifact(self):
        cases=[(phase_bootstrap,["--gate","none","--repeats","1"]),
               (phase_train,["--rank-fit","abc","--profiles","q","q","w"]),
               (phase_features,["--features","none","--seed","3"]),
               (phase_gate,["--study","missing-no-archive"]),
               (phase_eval,["--fit","missing-no-archive"]),
               (phase_live,["--study","none","--arms","joint","joint"]),
               (phase_live,["--study","none","--gate","q","--arms","fixed_joint"])]
        for module,args in cases:
            for argv in (args,args+["--unrecognized"],args+["extra"]):
                err=io.StringIO()
                with patch.object(sys,"argv",["test",*argv]),contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as e:
                        module.main()
                self.assertEqual(e.exception.code,2)
                self.assertIn("error:",err.getvalue())
                self.assertNotIn("Traceback",err.getvalue())


if __name__=="__main__":
    unittest.main()
