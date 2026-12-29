"""Geometric phase controls, carrier orientation, NMS indices and evidence guards."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import transport_features as f
from . import transport_model as m
from . import transport_eval,transport_train
from . import transport_confidence as confidence
from . import neighbor_live,neighbor_factors,transport_screen,transport_live,transport_bootstrap


class TestTransport(unittest.TestCase):
    def test_unit_shift_and_ambiguity(self):
        t=torch.tensor([0.,*f.OFF],dtype=torch.float64)
        def series(k,phi):
            return torch.exp(1j*(t*k+phi))
        fields=torch.stack((series(.2,.4),series(.8,1.3),series(.8,-.6)),-1)
        z=fields[None,None,:,None,:,None]
        q=f.transport(z)[0,0]
        self.assertEqual(q.shape,(len(f.OFF),f.D-7))
        self.assertTrue((q[:,3]*t[1:]>0).all() and (q[:,5]*t[1:]>0).all())
        self.assertTrue((q[:,9]*t[1:]>0).all())
        torch.testing.assert_close(q[:,7],torch.zeros_like(q[:,7]),atol=1.e-14,rtol=0.)
        rotated=z*torch.exp(1j*torch.tensor([.1,.5,-1.1],dtype=torch.float64))[None,None,None,None,:,None]
        torch.testing.assert_close(f.transport(rotated),f.transport(z))
        self.assertTrue((f.transport(0*z)==0).all())
        # Non-injectivity: each increment is unambiguous but their product wraps.
        high=torch.stack([series(2.,0.)]*3,-1)[None,None,:,None,:,None]
        self.assertLess(float(f.transport(high)[0,0,-1,9]),0.)

    def test_known_displacement_with_real_riesz_maps(self):
        x=torch.arange(64.)
        wave=torch.cos(2.*torch.pi*x/8)[None,:].expand(64,-1)
        box=torch.tensor([[128.,128.,896.,896.]])
        for axis,v in enumerate((wave,wave.T)):
            maps=f.riesz(v[None,None].expand(1,3,-1,-1).contiguous()).flatten(1,2)[0]
            motion=torch.tensor(f.OFF)[None,None,:].expand(1,4,-1)
            y=f.sample_phase(maps,box,motion,16)
            for s in [axis,axis+2]:
                for j in [3,5,9]:
                    self.assertTrue((y[0,s,:,j]*motion[0,s]>0).all())
                self.assertLess(float(y[0,s,:,7].abs().max()),1.e-6)

    def test_near_border_original_and_neighbor_are_distinct(self):
        row=torch.zeros(1,12)
        row[0,5]=2
        row[0,6:10]=torch.tensor([12.,12.,52.,52.])
        decoded=torch.zeros(128**2+64**2,12)
        decoded[:,:4]=torch.tensor([34.,32.,40.,40.])
        decoded[:,6]=.9
        raw=torch.zeros(72,128,128)
        z=f.neighbors(row,decoded,raw,0)
        self.assertEqual(z.shape,(1,4,f.K,7))
        self.assertTrue((z[...,3]>.8).all())
        self.assertTrue(((z[...,5].abs()+z[...,6])>0).all())
        self.assertTrue((z[:,0,:,5]<=0.).all())
        self.assertTrue((z[:,1,:,5]<=0.).all())
        self.assertTrue((z[:,0,:,0]<0.).all() and (z[:,2,:,0]>0.).all())
        decoded[:,6]=0.
        decoded[0,6]=.99
        decoded[127,6]=.99
        self.assertTrue((f.neighbors(row,decoded,raw,0)==0).all())
        decoded[128**2+1,6]=.99
        row[0,11]=128**2
        self.assertEqual(int((f.neighbors(row,decoded,raw[:,:64,:64],1)[...,3]>0).sum()),4)

    def test_symmetric_moments_and_empty_support(self):
        z=np.zeros((2,f.K,f.D))
        score=np.ones(2)*.7
        parts,radius,a,b=m.moments(z,score)
        self.assertTrue(all(not v.any() for v in [*parts.values(),radius,a,b]))
        z[:,0,:7]=np.array([.07,.5,.2,.6,.8,1.,0.])
        z[:,0,7:]=.1
        # Reflect normal displacement and all imaginary quadrature increments.
        z[1,0,[0,1,5]]*=-1.
        z[1,0,8:25:2]*=-1.
        parts,radius,a,b=m.moments(z,score)
        for name,v in parts.items():
            np.testing.assert_allclose(v[0],-v[1],err_msg=name)
        self.assertTrue((radius>0).all() and (radius<=.04).all())
        self.assertEqual({m.matrix(parts,k).shape[1] for k in
                         ("joint","neutral","amplitude","synthetic","separate")},{18})
        for bad in (np.nan,-.1,1.1,0.):
            z[0,0,3]=bad
            with self.assertRaises(ValueError):
                m.moments(z,score)

    def test_probe_isolation_support_and_corruption(self):
        rng=np.random.default_rng(22)
        n=140
        x=rng.normal(size=(n,8))
        v=rng.normal(size=(n,10))
        parts={"vote":v}
        radius=np.ones(n)*.01
        e=v[:,0]*.01
        state=m.fit_group(x,parts,radius,e,np.ones(n),["vote"])
        step=m.estimate(state,x,parts,radius,"vote")
        self.assertTrue((abs(step)<=radius).all())
        self.assertGreater(float(step@e),.001)
        self.assertFalse(m.estimate(state,x,parts,0*radius,"vote").any())
        with self.assertRaises(ValueError):
            m.fit_group(x,parts,0*radius,e,np.ones(n),["vote"])
        with self.assertRaises(ValueError):
            m.predict(None,None,None,None,None,("vote","vote"))

    def test_bad_args(self):
        for module,args in [(f,["--features","x","--seed","4"]),
              (transport_train,["--parent","a","--features","d","d","d"]),
              (transport_eval,["--fit","x","--previous","a","--bad"]),
              (transport_eval,["--fit","missing_input_39","--previous","x"]),
              (transport_screen,["--fit","x","--minutes","61"]),
              (transport_bootstrap,["--study","x","--repeats","1"]),
              (transport_live,["--study","x","--arms","weighted","weighted"]),
              (neighbor_factors,["--study","x","extra"]),
              (neighbor_live,["--study","x","--parent","a","--seed","3"])]:
            with self.subTest(module=module.__name__),patch.object(sys,"argv",["cmd",*args]),\
                    contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as err:
                module.main()
            self.assertEqual(err.exception.code,2)

    def test_known_probes_are_isolated_from_predict(self):
        from .task_features import WIDTH
        r=np.zeros((2,WIDTH))
        r[:,4]=.8
        r[:,5]=[2,7]
        r[:,6:10]=[10.,10.,30.,30.]
        r[:,10]=[3,4]
        u=np.zeros((2,4))
        prof=np.zeros((2,4,9,16))
        z=np.zeros((2,4,f.SUPPORT,f.D))
        z[:,:,0,:7]=[.01,.5,.1,.6,.75,1.,1.]
        initial=m.predict(r,prof,u,z,{},("weighted","uniform"))
        z[:,:,f.K:]=np.nan
        new=m.predict(r,prof,u,z,{},("weighted","uniform"))
        for key in new:
            np.testing.assert_array_equal(initial[key],new[key])
        np.testing.assert_array_equal(neighbor_live.average(r,z[:,:,:f.K,:5]),new["weighted"])

    def test_precision_jacobian_and_even_symmetry(self):
        rng=np.random.default_rng(39)
        z=rng.normal(0.,.1,(60,f.K,f.D))
        z[:,:,2:5]=rng.uniform(.1,.9,(60,f.K,3))
        d,a,parts=confidence.evidence(z,np.full(len(z),.7))
        z[:,:,[0,1,5]]*=-1.
        z[:,:,8:25:2]*=-1.
        _,_,mirror=confidence.evidence(z,np.full(len(z),.7))
        x=confidence.matrix(parts,"joint")
        np.testing.assert_allclose(x,confidence.matrix(mirror,"joint"))
        mu,j=confidence.linearize(d,a,x)
        b=rng.normal(size=x.shape[-1])
        h=1.e-6
        plus=confidence.consensus(d,a,h*(x@b))[0]
        minus=confidence.consensus(d,a,-h*(x@b))[0]
        np.testing.assert_allclose((plus-minus)/(2*h),j@b,atol=1.e-9,rtol=1.e-7)
        self.assertTrue((abs(mu)<=.2).all())
        with self.assertRaises(ValueError):
            confidence.matrix(parts,"invalid")

    def test_factor_endpoints_and_mass_matching(self):
        r=np.zeros((2,12))
        r[:,4]=.9
        z=np.zeros((2,4,f.K,5))
        z[0,:,0]=[.04,.75,.4,.78,.8]
        results=neighbor_factors.votes(r,z)
        self.assertEqual(len(results),11)
        np.testing.assert_allclose(results["weighted"],neighbor_live.average(r,z))
        np.testing.assert_allclose(results["uniform"][0],m.SIGN*.02)
        for k,v in results.items():
            self.assertFalse(v[1].any())
            if k.startswith("match_no"):
                np.testing.assert_allclose(v,results["weighted"],atol=1.e-12)
        one=neighbor_factors.shapley({k:float(k==7) for k in range(8)})
        for v in one.values():
            self.assertAlmostEqual(v,1./3.)
        with self.assertRaises(ValueError):
            neighbor_factors.shapley({1:1.})

    def test_slim_failures_and_empty_outputs(self):
        boxes=neighbor_live.average(np.empty((0,12)),np.empty((0,4,f.K,5)))
        self.assertEqual(boxes.shape,(0,4))
        with self.assertRaises(ValueError):
            neighbor_live.predict(None,None,torch.empty(0,3,1024,1024))
        with self.assertRaises(ValueError):
            neighbor_live.predict(None,None,torch.zeros(1,3,640,640))
        with self.assertRaises(ValueError):
            neighbor_live.average(np.zeros((1,12)),np.zeros((1,4,f.K,5)))


if __name__=="__main__":
    unittest.main()
