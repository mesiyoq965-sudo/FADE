"""Regression tests for the one-pass long-tail study."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .balance import QualityBCE, attach, audit, census, multiplier
from .blocks import WristBlock, pixel_grid, rms
from .intervene import contrasts
from .model import NAMES, build, read_checkpoint, transfer
from .protect import ProtectedDetector, SharedDetector
from .rapid import ARMS,config
from .train import configure


def setUpModule():
    torch.set_num_threads(3)


class TailLoss(unittest.TestCase):
    def test_count_distinct_patients(self):
        keys = ["0001_a","1_b"] + [f"{i}_a" for i in range(2,101)]
        ds = SimpleNamespace(keys=keys,labels=[
            {"cls":np.array([[1],[1],[2]]) if i<2 else np.array([[2]])} for i in range(len(keys))])
        stats = census(ds)
        self.assertEqual(stats["patients"],100)
        self.assertEqual(stats["patients_per_class"][1],1)
        self.assertEqual(stats["views"][1],2)
        self.assertEqual(stats["boxes"][1],4)
        self.assertEqual(stats["weights"][0],1.)
        self.assertEqual(stats["weights"][2],1.)
        self.assertAlmostEqual(stats["weights"][1],10**.35)
        ds.keys,ds.labels=[],[]
        with self.assertRaises(ValueError):
            census(ds)

    def test_bce_derivative_and_empty_targets(self):
        w = torch.tensor([2.5,1.])
        logits = torch.tensor([[[0.,.25],[1.,-1.],[-2.,2.]]],requires_grad=True)
        q = torch.tensor([[[.25,.9],[0.,0.],[1.,.5]]])
        loss = QualityBCE(w)
        loss(logits,q).sum().backward()
        torch.testing.assert_close(logits.grad, (logits.sigmoid()-q)*multiplier(q,w))
        self.assertEqual(float(multiplier(q,w)[0,0,0]),1.75)
        self.assertEqual(float(multiplier(q,w).max()),2.5)
        zeros = torch.zeros_like(q)
        torch.testing.assert_close(loss(logits,zeros),F.binary_cross_entropy_with_logits(logits,zeros,reduction="none"))
        self.assertTrue(torch.isfinite(loss.mass).all())

    def test_full_detector_weighting_and_frozen_bn(self):
        torch.manual_seed(7)
        net=build(links="bounded")
        transfer(net,"wrist")
        configure(net,False,True)
        bn=net.model[0].bn
        self.assertFalse(bn.training)
        self.assertTrue(bn.weight.requires_grad)
        before=bn.running_mean.clone()
        batch=dict(img=torch.rand(2,3,256,256),batch_idx=torch.tensor([0.,1.]),
                   cls=torch.tensor([[1.],[1.]]),bboxes=torch.tensor([[.5,.5,.25,.25],[.5,.5,.6,.6]]))
        # Random model features can produce zero assignment. Use a fresh, untrained detector as control.
        fresh=build(links="bounded")
        configure(fresh,False,True)
        sample=dict(weights=[1.,2.5,1.,1.,1.,1.,1.,1.])
        base,_=fresh.loss(batch)
        attach(fresh,sample,False)
        same,_=fresh.loss(batch)
        torch.testing.assert_close(base,same,rtol=1e-5,atol=1e-5)
        crit=attach(fresh,sample,True)
        raised,_=fresh.loss(batch)
        row=audit(crit)["bone_lesion"]
        self.assertGreater(row["box_weighted"],row["box_raw"])
        self.assertGreater(float(raised),float(same))
        self.assertEqual(audit(crit)["bone_lesion"]["box_raw"],0.)
        attach(net,sample,True)
        value,_=net.loss(batch)
        value.backward()
        torch.testing.assert_close(bn.running_mean,before)
        self.assertTrue(torch.isfinite(net.model[0].conv.weight.grad).all())
        self.assertGreater(net.model[0].conv.weight.grad.abs().sum().item(),0.)


class Connections(unittest.TestCase):
    def test_shared_trunk_computes_same_outputs_for_matching_prefixes(self):
        a,b = build("plain"),build("full",links="bounded")
        for i in range(15):
            b.model[i].load_state_dict(a.model[i].state_dict())
        counts = [68,18,2509,112,784,390,296,4262]
        separate = ProtectedDetector(a,b,counts).eval()
        shared = SharedDetector(a,b,counts).eval()
        x = torch.randn(2,3,256,256)
        events = []
        with torch.inference_mode():
            expected = separate(x)[0]
            hook=a.model[0].register_forward_hook(lambda *args:events.append(1))
            actual = shared(x)[0]
            hook.remove()
        torch.testing.assert_close(actual,expected)
        self.assertEqual(events,[1])
        self.assertLess(sum(p.numel() for p in shared.parameters()),sum(p.numel() for p in separate.parameters()))

    def test_protected_scores_keep_corresponding_boxes(self):
        a,b = torch.nn.Identity(),torch.nn.Identity()
        a.names = b.names = NAMES
        m = ProtectedDetector(a,b,[99,18,100,112,784,390,296,4262])
        old,new = torch.full((1,12,3),.25),torch.full((1,12,3),.75)
        y = m.combine(old,new)
        self.assertEqual(tuple(y.shape),(1,12,6))
        torch.testing.assert_close(y[:,:6,:3],old[:,:6])
        torch.testing.assert_close(y[:,:4,3:],new[:,:4])
        torch.testing.assert_close(y[:,6:,3:],new[:,6:])
        self.assertFalse(y[:,6:,:3].any())
        self.assertFalse(y[:,4:6,3:].any())
        with self.assertRaises(ValueError):
            m.combine(old,new[:,:11])
        with self.assertRaises(ValueError):
            ProtectedDetector(a,b,[1,2,3])

    def test_equal_at_start_and_learnable(self):
        torch.manual_seed(12)
        a,b = WristBlock(8,"independent",links="bounded"),WristBlock(8,"full",links="bounded")
        b.load_state_dict(a.state_dict())
        x = torch.randn(2,8,16,17)
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
        (b(x)*torch.randn_like(x)).sum().backward()
        self.assertTrue((b.link_logits.grad.abs()>0).all())
        with torch.no_grad():
            b.link_logits.copy_(torch.tensor([-2.,2.]))
        self.assertGreater(float((a(x)-b(x)).abs().max()),1e-6)

    def test_no_feedback_and_bound(self):
        torch.manual_seed(0)
        m = WristBlock(8,links="bounded")
        x = torch.randn(2,8,15,16,requires_grad=True)
        _,p = m.geo(x,pixel_grid(x))
        f = m.freq(x,p,torch.tensor(-.25))
        c = m.ctx(x,f,pixel_grid(x),torch.tensor(.5))
        self.assertIsNone(torch.autograd.grad(f.sum(),p,allow_unused=True,retain_graph=True)[0])
        self.assertIsNone(torch.autograd.grad(c.sum(),f,allow_unused=True)[0])
        v = rms(f.detach(),(1,))
        unit = v/(v+v.mean((2,3),keepdim=True))
        delta = .5*(unit-unit.mean((2,3),keepdim=True))
        self.assertLess(float(delta.mean((2,3)).abs().max()),1e-6)
        g = torch.randn_like(v)
        self.assertLessEqual(float(((g+delta).sigmoid()-g.sigmoid()).abs().max()),.125)
        # A spatially constant prompt must be exactly neutral.
        const = torch.ones_like(p)
        torch.testing.assert_close(m.freq(x,None),m.freq(x,const,torch.tensor(.25)))

    def test_checkpoint_and_factorial(self):
        arch = dict(mode="full",layers=(15,18),gamma=.06,links="bounded")
        model = build(**arch)
        self.assertEqual(sum(p.numel() for p in model.parameters()),3175614)
        with torch.no_grad():
            model.model[15].enhancement.link_logits.fill_(.8)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"test.pt"
            torch.save(dict(format="wrist39-v1",architecture=arch,state=model.state_dict()),path)
            loaded,_ = read_checkpoint(path)
            x = torch.rand(1,3,128,128)
            with torch.no_grad():
                torch.testing.assert_close(loaded.eval()(x)[0],model.eval()(x)[0])
        effects=contrasts(dict(independent=10,geometry=14,context=11,full=12))
        self.assertEqual(effects["interaction"],-3)
        self.assertEqual(effects["context_given_geometry"],-2)
        self.assertEqual(effects["both"],2)
        for mode in ARMS:
            a=config(mode,0)
            self.assertEqual((a.size,a.batch,a.epochs,a.train_limit,a.val_limit),(1024,8,1,None,None))
        with self.assertRaises(ValueError):
            build(links="unknown")


if __name__=="__main__":
    unittest.main()
