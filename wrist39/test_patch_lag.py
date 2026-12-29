"""Direction, capacity, support, early stopping and interaction counterexamples."""
import contextlib
import io
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .patch_curve_audit import decomposition,flips
from . import patch_lag as g
from . import patch_lag_eval as ev
from . import patch_lag_boot as boot


def harmonic(dx,dy,w=1.):
    t=torch.arange(-2,3,dtype=torch.float32)
    a=torch.stack([t[None,:].expand(5,5),t[:,None].expand(5,5)])
    b=a-torch.tensor([dx,dy])[:,None,None]
    ph=torch.zeros(1,5,1,2,2,5,5)
    ph[0,0,0]=torch.stack([(a*w).cos(),(a*w).sin()],1)
    ph[0,1,0]=torch.stack([(b*w).cos(),(b*w).sin()],1)
    return ph,torch.ones(1,1,5,5)


class LagTests(unittest.TestCase):
    def test_signed_and_even_terms(self):
        for w in (.3,1.,-1.,1.8):
            for dx,dy in ((0.,0.),(.5,-.75),(-1.,1.)):
                bank=g.bank(*harmonic(dx,dy,w))
                vals=bank["lag"][0,0,:,:,2,2].numpy()
                d=np.array([dx,dy])
                expected=np.sin(w)*np.sin(w*d)
                curvature=(1-np.cos(w))*np.cos(w*d)
                for j,y in enumerate((expected,curvature,-expected,curvature)):
                    np.testing.assert_allclose(vals[:,4+j],y,atol=1.e-6)
                self.assertLess(float(bank["auto"][0,0,:,4,2,2].abs().max()),1.e-6)
                self.assertLess(float(bank["magnitude"][0,0,:,4:,2,2].abs().max()),1.e-6)

    def test_wrapped_phase_alias(self):
        lag=g.bank(*harmonic(2.,2.,2.))["lag"]
        self.assertLess(float(lag[0,0,0,4,2,2]),0.)
        ph,v=harmonic(.5,.5)
        ph[:,1]=0.
        self.assertFalse(g.bank(ph,v)["lag"][:,:,:,4:].any())

    def test_no_circular_neighbors(self):
        ph,v=harmonic(1.,-1.)
        v[0,0,2,3]=0.
        for k in ("lag","auto","magnitude"):
            u=g.bank(ph,v)[k][0,0,:,4:]
            self.assertFalse(u[0,:,:,[0,4]].any() or u[1,:,[0,4],:].any())
            self.assertFalse(u[0,:,2,2].any())
            self.assertTrue(u[1,:,2,2].any() or k=="magnitude")
        with self.assertRaises(ValueError):
            g.bank(ph,v[:,:,:,:4])

    def test_parameters_and_joint(self):
        ph,v=harmonic(.4,-.5)
        b=g.bank(ph,v)
        from .patch_model import phase_bank
        old=phase_bank(ph)
        for k in ("joint","separate","self","amplitude"):
            torch.testing.assert_close(b[k],old[k],atol=0.,rtol=0.)
        self.assertEqual(sum(g.LagGate(j).weight[0].numel() for j in (0,1)),3072)
        with self.assertRaises(ValueError):
            g.LagGate(2)

    def test_gradients_do_not_cross(self):
        ph,v=harmonic(.7,-.2)
        gate=g.LagGate(0)
        b=g.bank(ph.expand(-1,-1,16,-1,-1,-1,-1),v)
        z=g.modulate(b,gate.weight,g.ARMS)
        self.assertFalse(z.any())
        j=g.ARMS.index("lag")
        z[j,1].sum().backward()
        energy=gate.weight.grad.abs().flatten(1).sum(1)
        self.assertGreater(float(energy[j]),0.)
        self.assertEqual(int((energy>0).sum()),1)
        self.assertFalse(gate.weight.grad[j,:,0].any())

    def test_selected(self):
        states={e:{"weight":torch.full((len(g.ARMS),3),e)} for e in (1,2,4,8)}
        keep=[2,4,1,8,8,1,2]
        self.assertEqual(g.selected_state(states,keep)["weight"][:,0].tolist(),keep)
        with self.assertRaises(ValueError):
            g.selected_state(states,[0]*7)

    def test_interference_and_reversion(self):
        a=np.ones((3,2))
        z=decomposition(a,a,a,a)
        self.assertEqual((z["alone"],z["after"],z["overlap"],z["remainder"]),(1.,-1.,-2.,0.))
        z=decomposition(a,a,a,a*0)
        self.assertEqual((z["after"],z["remainder"]),(0.,1.))
        self.assertIsNone(decomposition(a,a*0,a,a)["cosine"])
        for bad in (a*float("nan"),a[:0],a[:1]):
            with self.assertRaises(ValueError):
                decomposition(bad,a,a,a)

    def test_same_vs_different_hits(self):
        r=np.zeros((2,6))
        r[:,5]=[2,7]
        a=np.array([[1,0,0],[0,0,0]],bool)
        b=np.array([[0,1,1],[0,0,0]],bool)
        t=flips(r,(a,a*False),(b,b))
        self.assertEqual((t[2]["voted"],t[2]["weighted"],t[2]["same"],t[2]["opposite"]),(3,2,2,0))
        self.assertEqual(flips(r,(a,b),(b,a))[2]["opposite"],3)

    def test_paired_patient_repeats_and_stop(self):
        patients=np.array([0,0,1])
        confidence=np.array([.9,.55,.6])
        labels=np.array([1,1])
        hits=[np.array([True,False,False])]
        codes=np.zeros((len(boot.ARMS)*3,10),dtype=int)
        cache=[(patients,confidence,labels,hits,codes)]*2
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            draws=np.array([[1,1],[2,0],[0,2]])
            a=boot.block(cache,draws,p,time.monotonic()+5)
            self.assertEqual(a.shape,(3,len(boot.ARMS),3,2))
            self.assertTrue(np.all(a[1]>a[0]) and np.all(a[0]>a[2]))
            self.assertFalse(any(s["positive"] for t in boot.summarize(a).values() for s in t.values()))
            (p/"STOP").touch()
            with self.assertRaises(RuntimeError):
                boot.block(cache,draws,p,time.monotonic()+5)
            self.assertEqual(len(list(p.iterdir())),1)

    def test_invalid_bootstrap(self):
        for args in (["--study","x","--workers","5"],["--study","x","--seed","-1"],
                     ["--study","x","--repeats","99"],["--study","missing-data-for-test"]):
            with patch.object(sys,"argv",["boot",*args]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    boot.main()
            self.assertEqual(exc.exception.code,2)

    def test_cli_contract(self):
        for mod,args in ((ev,["--studies","a","a","b"]),(ev,["--unexpected"]),
                         (g,["--cache","none","--seed","-1"]),(g,["--seed","1","--cache","x","extra"])):
            with patch.object(sys,"argv",["trial",*args]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main()
            self.assertEqual(ctx.exception.code,2)
