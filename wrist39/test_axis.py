"""Direction, common-phase reference, pairing, fold provenance, controls and CLI errors."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np

from . import axis_model as model
from . import axis_eval,axis_train,axis_live,axis_bootstrap,axis_residual
from .task_features import WIDTH


class TestAxis(unittest.TestCase):
    def test_common_phase_translation_and_orientation(self):
        def encode(t):
            z=np.zeros((1,16))
            f=np.exp(1j*(.4*t+.1))
            c=np.exp(1j*(.4*t-.2))
            z[0,6:12]=[f.real,f.imag,c.real,c.imag,(f*c.conjugate()).real,(f*c.conjugate()).imag]
            return model.phasors(z)[0]
        q=encode(0.)
        rate=(encode(1.)-encode(-1.))*.5
        for t in [-.5,.5]:
            r=encode(t)
            self.assertAlmostEqual(abs(r[2]-q[2]),0.,places=12)
            self.assertGreater(abs(r[3]-q[3]),.1)
            step=model.tangent(q,rate,r)
            self.assertGreater(t*step[3,0],0.)
            self.assertAlmostEqual(step[2,0],0.,places=12)
            np.testing.assert_allclose(step[:,0],model.tangent(q.conj(),rate.conj(),r.conj())[:,0])

    def test_flat_phase_and_wrap(self):
        self.assertTrue(np.all(model.tangent(np.zeros(2,complex),np.zeros(2,complex),1.)==0))
        q=np.array([np.exp(1j*(np.pi-.01))])
        v=model.tangent(q,.4j*q,np.exp(1j*(-np.pi+.01)))
        self.assertTrue(0.<v[0,0]<.1)

    def test_linear_samples_and_border(self):
        z=np.broadcast_to(np.arange(9)[None,None,:,None],(1,4,9,2))
        t=np.array([[-10.,-1.5,.25,10.]])
        np.testing.assert_allclose(model.sample(z,t)[...,0],[[0.,2.5,4.25,8.]])
        for value in [np.full((1,4),np.nan),np.zeros((4,1))]:
            with self.assertRaises(ValueError):
                model.sample(z,value)

    def test_pair_parity(self):
        a=np.arange(8).reshape(1,4,2)
        z=model.split_pairs(a)
        reflected=model.split_pairs(a[:,model.MIRROR])
        np.testing.assert_array_equal(z[...,:2],reflected[...,:2])
        np.testing.assert_array_equal(z[...,2:],-reflected[...,2:])
        np.testing.assert_array_equal(z[...,:2]+z[...,2:],a)
        np.testing.assert_array_equal(model.split_pairs(a,True),a)

    def test_axis_template_must_use_in_range_points(self):
        rng=np.random.default_rng(5)
        z=rng.normal(size=(64,4,9,16))
        t=np.zeros((64,4))
        t[0]=10.
        w=np.ones(64)
        ref=model.reference(z,t,np.ones_like(t),w,False)
        z[0]=10000.
        np.testing.assert_allclose(model.reference(z,t,np.ones_like(t),w,False),ref)
        np.testing.assert_array_equal(ref[0],ref[2])
        self.assertFalse(np.array_equal(ref[0],ref[1]))
        with self.assertRaises(ValueError):
            model.reference(z,t+100,np.ones_like(t),w,False)

    def test_equal_width_controls_and_nan(self):
        r=np.zeros((3,WIDTH))
        r[:,4]=.5
        r[:,8:10]=100.
        z=np.zeros((3,4,9,16))
        b=np.zeros((3,4))
        ref=np.zeros((4,10,2))
        parts=model.features(r,z,b,b,ref)
        self.assertEqual({model.design_head(parts,k).shape[2] for k in
                         ("joint","neutral","separate","difference")},{37})
        z[0,1,0,0]=np.inf
        with self.assertRaises(ValueError):
            model.features(r,z,b,b,ref)

    def test_axis_noise_scales_and_regression(self):
        rng=np.random.default_rng(45)
        z=rng.normal(size=(256,4,1))
        t=z[:,:,0]*[.02,.1,.02,.1]
        x=model.fit_axis(z,t,np.ones(256),[0,2])
        y=model.fit_axis(z,t,np.ones(256),[1,3])
        self.assertGreater(y["tau"],3*x["tau"])
        self.assertLess(y["curvature"],x["curvature"])
        pred=model.project_axis(y,z,[1,3])
        self.assertLessEqual(np.max(abs(pred)),.04)
        self.assertGreater(np.mean(pred*t[:,1::2]>0),.96)

    def test_nested_fit_excludes_own_labels(self):
        rng=np.random.default_rng(8)
        r=rng.normal(size=(480,WIDTH))
        r[:,4]=.8
        r[:,5]=np.tile([2,4,7],160)
        r[:,6:10]=[2.,3.,120.,80.]
        r[:,10]=3
        groups=np.arange(480)%4
        y=rng.normal(size=(480,4))*.01
        pack=(r,y,np.ones(len(r)),groups,None,None,None)
        a,b=model.nested_base(pack,groups!=3)
        y[groups==3]+=10
        c,d=model.nested_base(pack,groups!=3)
        np.testing.assert_array_equal(a[2]["beta"],c[2]["beta"])
        np.testing.assert_array_equal(b,d)
        y[groups==1]+=1
        _,other=model.nested_base(pack,groups!=3)
        np.testing.assert_array_equal(b[groups==1],other[groups==1])
        self.assertGreater(abs(b[groups==0]-other[groups==0]).max(),.01)

    def test_axis_intervention_and_six_locks(self):
        r=np.zeros((9,WIDTH),np.float32)
        r[:,5]=[*range(8),2]
        r[:,10]=3
        r[-1,10]=5
        r[:,:4]=r[:,6:10]=[10.,10.,110.,110.]
        out=dict(single=np.zeros((9,4)),joint=np.tile(model.SIGN*.01,(9,1)))
        for name,expect in [("lr",[9,10,111,110]),("tb",[10,9,110,111])]:
            y,_=model.replay(r,np.arange(10),out,None,name,{2:1.,7:1.},None)
            np.testing.assert_array_equal(y[2,:4],expect)
            j=[0,1,3,4,5,6,8]
            np.testing.assert_array_equal(y[j],r[j,:6])

    def test_direction_abstention_and_majority(self):
        r=np.zeros((8,WIDTH))
        r[:,5]=[2]*4+[7]*4
        r[:,8:10]=50
        p=r[:,:6].copy()
        q=p.copy()
        q[:,:4]=1.
        q[0,:4]=0.
        target=dict(ix=np.arange(8),truth=np.tile([2,2,2,-2]*2,(4,1)).T)
        d=axis_train.direction(r,target,p,q)
        self.assertAlmostEqual(d[2][0]["balanced"],1./3.)
        self.assertAlmostEqual(d[2][0]["fixed_accuracy"],.5)
        self.assertAlmostEqual(d[2][0]["majority"],.75)

    def test_weighted_median_and_zero_increment(self):
        a=np.ones(5)
        d=np.array([.2,-.1,1.,.1,.1])
        g=axis_residual.gain(a-.4*d,a,d)
        self.assertEqual(g["step"],0.)
        self.assertAlmostEqual(g["signed"],-.4)
        self.assertEqual(axis_residual.gain(a,a,0*d)["step"],0.)
        self.assertLessEqual(axis_residual.gain(a,a*.05,d)["step"],.12)
        with self.assertRaises(ValueError):
            axis_residual.gain(a,a,d*np.nan)

    def test_missing_and_duplicate_cli(self):
        cases=[(axis_train,["--parent","missing-axes"]),
               (axis_eval,["--fit","missing-axes","--previous","missing-axes"]),
               (axis_residual,["--study","missing-axes"]),
               (axis_bootstrap,["--residual","none","--repeats","0"]),
               (axis_live,["--study","none","--arms","joint","joint"]),
               (axis_live,["--study","none","--arms","res_routed"])]
        for module,args in cases:
            for argv in (args,args+["extra"],args+["--unrecognized"]):
                err=io.StringIO()
                with patch.object(sys,"argv",["test",*argv]),contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as e:
                        module.main()
                self.assertEqual(e.exception.code,2)
                self.assertIn("error:",err.getvalue())
                self.assertNotIn("Traceback",err.getvalue())


if __name__=="__main__":
    unittest.main()
