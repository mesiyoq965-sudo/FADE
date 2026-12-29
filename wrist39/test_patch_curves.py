"""Stopping, capacity, rank leakage and patient-mean invariants for the nested gate study."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from types import SimpleNamespace

from . import patch_curves as c
from . import patch_curve_eval as ev
from .patch_features import width
from .patch_model import AxisGates


class TestNested(unittest.TestCase):
    def test_patient_mass_not_frame_mass(self):
        people=np.array([10,20,10,20,20,20])
        x=np.array([0.,1.,0.,1.,1.,1.])[:,None]
        np.testing.assert_array_equal(c.grouped_summary(x,people),[[0.],[1.]])
        with self.assertRaises(ValueError):
            c.grouped_summary(x,people*0)
        for f in range(4):
            groups=np.repeat(np.arange(4),[2,3,4,5])
            r=c.roles(groups,f)
            self.assertTrue((r[groups==f]==2).all())
            self.assertTrue((r[groups==(f+1)%4]==1).all())
            self.assertEqual(set(r),{0,1,2})
        with self.assertRaises(ValueError):
            c.roles(np.arange(3),0)

    def test_inner_minimum_is_paired_and_ties_choose_first(self):
        loss=np.ones((9,len(c.EPOCHS),len(c.ARMS)))
        loss[:,3:,0]=.99
        loss[0,2,1]=.5
        loss[:,1:,2]+=1.
        result=c.choose(loss)
        self.assertEqual(result["epoch"][:3],[4,2,1])
        self.assertEqual(result["above_one_se"][0],True)
        self.assertFalse(result["above_one_se"][2])
        for bad in (loss[:1],loss[:,:4],loss*np.nan):
            with self.assertRaises(ValueError):
                c.choose(bad)

    def test_sharing_is_structural(self):
        full,small=0,0
        for j in (0,1):
            gate=c.CurveGate(j)
            full+=gate.full[0].numel()
            small+=gate.small[0].numel()
            h=gate.coefficients()
            h[4].sum().backward()
            self.assertTrue((gate.small.grad[1]==h.shape[1]).all())
            self.assertTrue((gate.small.grad[[0,2]]==0).all() and (gate.full.grad==0).all())
        self.assertEqual((full,small),(3072,128))

    def test_reassemble_early_checkpoints(self):
        model=c.CurveGate(0)
        states={k:{name:torch.full_like(p,float(k)) for name,p in model.named_parameters()} for k in c.EPOCHS}
        steps=[2,8,1,4,2,1,8]
        model.load_state_dict(c.selected_state(states,steps))
        self.assertEqual(model.coefficients()[:,0,0,0,0].tolist(),steps)
        with self.assertRaises(ValueError):
            c.selected_state(states,[0]*len(steps))

    def test_full_and_direct_match_old_operator(self):
        torch.manual_seed(315)
        block=nn.Module()
        block.gamma=torch.tensor(.061)
        block.fuse=nn.Conv2d(192,3,1)
        block.project=nn.Conv2d(64,64,1,bias=False)
        cv=nn.Sequential(nn.Conv2d(64,8,3,padding=1),nn.Conv2d(8,8,3,padding=1),nn.Conv2d(8,64,1))
        head=SimpleNamespace(adapters=[block.eval()],cv2=[cv.eval()])
        z=torch.randn(3,width(0))
        z[:,-26:-1]=1.
        z[:,-1]=torch.tensor([0.,1.,0.])
        from .patch_features import unpack
        _,norm,_,_,_=unpack(z,0)
        norm[1].fill_(1.)
        norm[2].fill_(1.)
        model=c.CurveGate(0)
        old=AxisGates(("direct","joint"))
        sz=torch.full((3,4),100.)
        with torch.no_grad():
            model.full.normal_(0.,.03)
            old.weights[0].copy_(model.full[[0,3]])
            new=model(head,0,z,sz)
            ref=old(head,0,z,sz)
        torch.testing.assert_close(new[[0,6]],ref,atol=1.e-4,rtol=1.e-4)
        self.assertTrue((new[:,1]==0).all())

    def test_patient_impact_counts_each_subject_once(self):
        h=np.zeros((3,10),bool)
        x=h.copy()
        x[0,0]=x[1,3]=x[2,3]=True
        h[0,1]=True
        r=np.zeros((3,6))
        r[:,5]=2
        q=ev.patient_impact(x,h,r,np.array([10,10,11]))
        self.assertEqual(q[2],dict(any_gain=2,any_loss=1,both=1,affected=2))

    def test_invalid_cli(self):
        for module,cmd in ((c,"--seed 0 --cache q --minutes 61"),(c,"--seed 4 --cache u"),
                           (ev,"--fit q --studies a b c"),(ev,"--studies a b a"),(ev,"--fit missing_394321"),
                           (ev,"--fit q --bogus"),(ev,"--fit q trailing")):
            with patch.object(sys,"argv",["script",*cmd.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    module.main()
            self.assertEqual(e.exception.code,2)


if __name__=="__main__":
    unittest.main()
