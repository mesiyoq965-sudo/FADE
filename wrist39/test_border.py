"""Direction, interpolation, phase invariance, objective and accounting counterexamples."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import border_rank as m
from . import border_train,border_eval,border_live,border_bootstrap,border_audit,phase_error,phase_vote
from .blocks import Spectral


class TestBorder(unittest.TestCase):
    @torch.inference_mode()
    def test_positive_real_gain_cannot_change_global_relative_phase(self):
        torch.manual_seed(39)
        net=Spectral(64).eval()
        x=torch.randn(2,64,17,18)
        q,k,v=torch.fft.rfft2(net.qkv(x),norm="ortho").chunk(3,1)
        msk,temp=net.mask(x)
        gain=msk*((q*k.conj()).real/torch.sqrt((q.abs()**2+1.e-5)*(k.abs()**2+1.e-5))/temp).sigmoid()
        self.assertTrue((gain>0).all())
        raw=[]
        h=net.out.register_forward_pre_hook(lambda mod,arg:raw.append(arg[0]))
        try:
            net.fourier(x,None)
        finally:
            h.remove()
        f=torch.fft.rfft2(raw[0],norm="ortho")
        torch.testing.assert_close(f,gain*v,atol=3.e-6,rtol=2.e-5)
        p=f*k.conj()
        b=v*k.conj()
        good=(p.abs()>.001)&(b.abs()>.001)
        self.assertGreater(int(good.sum()),100)
        torch.testing.assert_close(p[good]/p[good].abs(),b[good]/b[good].abs(),atol=1.e-4,rtol=1.e-4)
        # Unequal reweighting of two frequencies CAN change the local phase.
        self.assertGreater(abs(np.angle(1+1j)-np.angle(1+.3j)),.1)

    def test_discrete_symmetry_and_sign(self):
        t=np.array([0.,.25,-.25,3.75,4.,-5.])
        z=np.broadcast_to(np.arange(9,dtype=float),(len(t),9))
        d=m.discrete(z,t,1.)
        np.testing.assert_allclose(d,-m.discrete(z[:,::-1],-t,1.),atol=1.e-12)
        np.testing.assert_allclose(d,m.discrete(z+500.,t,1.),atol=1.e-12)
        self.assertTrue((d[:4]>0).all())
        self.assertTrue((d[-2:]==0).all())
        self.assertTrue((m.discrete(np.ones_like(z),t,1.)==0).all())
        with self.assertRaises(ValueError):
            m.discrete(z,t,0.)

    def test_interpolation_and_paired_negatives(self):
        z=np.broadcast_to(np.arange(9,dtype=float)[None,:,None],(4,9,1))
        t=np.array([.25,-.25,3.,3.5])
        v,w=m.differences(z,t,np.ones(len(t)))
        self.assertEqual(len(w),10)
        np.testing.assert_array_equal(v[:,0],[1,-1]*3+[2,-2]*2)
        np.testing.assert_allclose(m.linear(z,t[:,None]).flatten(),t+4.)
        with self.assertRaises(ValueError):
            m.linear(z,np.full((4,1),4.01))

    def test_pair_learning_recovers_peak(self):
        u=np.arange(-4,5)
        z=np.tile((-u*u)[None,:,None],(48,1,1)).astype(float)
        x,w=m.differences(z,np.zeros(len(z)),np.ones(len(z)))
        model=m.fit_score(x,w)
        self.assertGreater(model["beta"][0],0.)
        self.assertLess(model["objective"],np.log(2.))
        self.assertAlmostEqual(model["correct"],1.,places=14)
        d=m.discrete(z@model["beta"],np.linspace(-2.,2.,48),1.)
        self.assertTrue((d[:24]>0).all() and (d[24:]<0).all())
        for args in ((x[:0],w[:0]),(x,-w),(x,np.full(len(w),np.nan))):
            with self.assertRaises(ValueError):
                m.fit_score(*args)

    def test_matching_width_and_zeros(self):
        a=m.field(np.zeros((4,9,16)))
        for key in ("joint","separate","amplitude","neutral"):
            v=m.arrays(a,key)
            self.assertEqual(v.shape,(4,9,14))
            self.assertFalse(v.any())
        for x in [np.full((3,9,16),np.nan),np.zeros((3,8,16))]:
            with self.assertRaises(ValueError):
                m.field(x)
        with self.assertRaises(ValueError):
            m.arrays(a,"bad")

    def test_wrong_sign_overshoot_and_ties(self):
        e=np.array([1.,1.,1.,1.,0.,1.])
        d=np.array([-1.,3.,1.5,2.,.25,0.])
        q=phase_error.separate(e,d)
        self.assertEqual([q["parts"][k]["n"] for k in ("wrong","overshoot","useful")],[2,1,1])
        self.assertAlmostEqual(q["mae_delta"],1.75/6.)
        self.assertEqual(q["stationary"],1)
        with self.assertRaises(ValueError):
            phase_error.separate(e,d[:-1])

    def test_invalid_cli(self):
        for module,args in [
           (border_train,["--parent","x","--minutes","0"]),
           (border_train,["--parent","missing_path_does_not_exist"]),
           (border_eval,["--fit","a","--previous","b","unexpected"]),
           (border_live,["--study","a","--arms","lr","lr"]),
           (border_bootstrap,["--study","a","--carrier","b","--seed","-1"]),
           (border_audit,["--study","a","--bootstrap","b","--live","c","c","c"]),
           (phase_vote,["--fit","a","--minutes","61"]),
           (phase_error,["--carrier","a","--border","b","--bad"])]:
            with self.subTest(module=module.__name__),patch.object(sys,"argv",["cmd",*args]),\
                    contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as err:
                module.main()
            self.assertEqual(err.exception.code,2)

    def test_bounded_phase_tie_breaker(self):
        a=np.array([.02,.01,-.02,.01])
        b=np.array([-.02,.01,.01,.02])
        c=np.array([.02,-.04,.03,.02])
        d=phase_vote.blend(a,b,c)
        self.assertTrue((d>=.5*np.minimum(a,b)).all() and (d<=.5*np.maximum(a,b)).all())
        self.assertGreater(d[0],0.)
        self.assertAlmostEqual(d[1],.005)
        np.testing.assert_allclose(d,phase_vote.blend(b,a,c))
        np.testing.assert_allclose(-d,phase_vote.blend(-a,-b,-c))
        np.testing.assert_allclose(phase_vote.blend(a,b,0*c),.25*(a+b))
        with self.assertRaises(ValueError):
            phase_vote.blend(a,b,c[:2])

    def test_no_ties_pass_screening(self):
        equal={k:dict(classes={2:dict(ap=.4),7:dict(ap=.6)}) for k in phase_vote.ARMS}
        self.assertFalse(any(t["passed"] for v in phase_vote.screening([equal]*3).values() for t in v.values()))


if __name__=="__main__":
    unittest.main()
