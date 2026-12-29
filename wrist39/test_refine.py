"""Falsification checks for each component revision and its controls."""
import tempfile
import unittest
import json
from pathlib import Path

import torch
from .blocks import _frequencies, pixel_grid, Haar
from .component_scan import ARMS, variants
from .core_controls import ablated
from .geo_only import make_geometry, read_geometry
from .localize import make_model, read_local
from .module_report import compare, fixed
from .refine import (GatedGeometry, SlidingHaar, AxialSpectrum, axial_basis,
                     innovation, make_refined, multiplicity, redistribute)


class Revisions(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(39)

    def test_gate_suppresses_prompt(self):
        m=GatedGeometry(2)
        x=torch.randn(1,2,15,19)
        self.assertGreater(m(x,pixel_grid(x))[1].max().item(),.01)
        with torch.no_grad():
            m.flow.weight[2].zero_()
            m.flow.bias[2]=-1000.
        y,p=m(x,pixel_grid(x))
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(p.count_nonzero().item(),0)

    def test_sliding_identity_and_one_pixel_phase(self):
        m=SlidingHaar(1)
        for h,w in ((1,1),(1,13),(12,12),(9,14),(13,11)):
            x=torch.randn(2,1,h,w)
            torch.testing.assert_close(m(x,True),x,rtol=1e-5,atol=1e-6)
        with torch.no_grad():
            m.gate.weight.zero_()
            m.gate.bias.copy_(torch.tensor([0.,.4,-.6,.3]))
        old=Haar(1)
        old.load_state_dict(m.state_dict())
        x=torch.zeros(1,1,16,16)
        x[...,6,6]=1
        for module in (old,m):
            error=(module(x.roll(1,-1))-module(x).roll(1,-1)).abs().max().item()
            if module is old:
                self.assertGreater(error,.01)
            else:
                self.assertLess(error,1e-6)

    def test_rank_and_directional_descriptors(self):
        m=AxialSpectrum(8,"corrected")
        r,a,b=_frequencies(24,24,torch.device("cpu"))
        old=m.axes[0,:,None,None]*a+m.axes[1,:,None,None]*b
        basis=axial_basis(m.axes,a,b)
        self.assertLessEqual(basis.abs().max().item(),1.000001)
        self.assertEqual(int(torch.linalg.matrix_rank(old.flatten(1),tol=1e-4)),2)
        self.assertEqual(int(torch.linalg.matrix_rank(basis.flatten(1),tol=1e-4)),5)
        self.assertTrue((basis[:,0,0]==0).all())
        stripe=torch.arange(24).remainder(4).float().expand(1,8,24,24)-1.5
        self.assertFalse(torch.allclose(m.mask(stripe)[0],m.mask(stripe.transpose(2,3))[0]))
        for h,w in ((9,8),(8,9),(8,8),(9,9)):
            x=torch.randn(2,8,h,w)
            s=torch.fft.rfft2(x)*m.mask(x)[0]
            torch.testing.assert_close(s,torch.fft.rfft2(torch.fft.irfft2(s,s=(h,w))),rtol=1e-5,atol=1e-5)

    def test_energy_non_dc_and_neutrality(self):
        for h,w in ((1,1),(8,9),(9,8),(10,12)):
            x=torch.randn(2,3,h,w)
            z=torch.fft.rfft2(x,norm="ortho")
            t=torch.rand(2,1,h,w//2+1)
            weight=multiplicity(x)*(_frequencies(h,w,x.device)[0]>0)
            self.assertTrue(torch.equal(z,redistribute(z,t,0.,weight)))
            for strength in (-.25,.25):
                out=redistribute(z,t,strength,weight)
                self.assertTrue(torch.equal(out[...,0,0],z[...,0,0]))
                torch.testing.assert_close((out.abs().square()*weight).sum((-2,-1)),
                    (z.abs().square()*weight).sum((-2,-1)),rtol=2e-6,atol=1e-5)
                y=redistribute(x,torch.rand_like(x),strength,torch.ones_like(x))
                torch.testing.assert_close(y.norm(dim=(2,3)),x.norm(dim=(2,3)),rtol=1e-5,atol=1e-6)
        self.assertTrue(torch.isfinite(redistribute(x*0,x*0,.25,torch.ones_like(x))).all())

    def test_innovation_removes_collinear_signal(self):
        x=torch.randn(2,16,8,9)
        f=torch.randn_like(x)
        self.assertLess(innovation(x,x*2).abs().max().item(),2e-6)
        self.assertLess((innovation(x,f)*x).sum(1).abs().max().item(),5e-6)
        self.assertTrue(torch.equal(innovation(x*0,f),f))

    def test_same_weights_fixed_interventions_and_reload(self):
        tail=[0,1,3,5,6]
        old,_=make_model(tail,init=False)
        torch.manual_seed(39)
        net,_=make_refined(tail,init=False)
        self.assertTrue(all(torch.equal(t,net.state_dict()[k]) for k,t in old.state_dict().items()))
        for model in (net,old):
            m=model.model[-1].adapters[0]
            with torch.no_grad():
                m.link_logits.fill_(.7)
                x=torch.randn(2,64,17,16)
                outputs=variants(m,x,ARMS)
                self.assertTrue(torch.equal(outputs["full"],m(x)))
                for k in ARMS[1:]:
                    self.assertFalse(torch.equal(outputs[k],outputs["full"]),k)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"last.pt"
            torch.save(dict(format="wrist39-refine-v1",state=net.state_dict(),
                            tail=tail,mode="corrected"),p)
            loaded=read_local(p)
            x=torch.randn(1,3,128,128)
            with torch.no_grad():
                self.assertTrue(torch.equal(loaded(x)[0],net(x)[0]))
            self.assertEqual(loaded.model[-1].nl,3)

    def test_backward_on_blank_and_textured_inputs(self):
        f=AxialSpectrum(8,"corrected")
        for x in (torch.zeros(1,8,7,8),torch.randn(1,8,7,8)):
            f.zero_grad()
            a=torch.tensor(.1,requires_grad=True)
            f(x.requires_grad_(),torch.rand(1,1,7,8),a).square().mean().backward()
            for p in [x,a,*f.parameters()]:
                self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())

    def test_core_controls_stay_disabled_and_reload(self):
        tail=[0,1,3,5,6]
        for arm,n in (("pyramid",101766),("routing",161472)):
            net,_=ablated(tail,"full",arm,False)
            trainable=[p for p in net.parameters() if p.requires_grad]
            self.assertEqual(sum(p.numel() for p in trainable),n)
            opt=torch.optim.AdamW(trainable,lr=.001)
            head=net.model[-1]
            features=[torch.randn(1,c,h,h) for c,h in [(64,16),(128,8),(256,4)]]
            head.protect=False
            head.training=True
            sum(z[:,:64].square().mean() for z in head(features)).backward()
            opt.step()
            head.eval()
            head.protect=True
            for m in head.adapters:
                disabled=m.pyramid if arm=="pyramid" else m.fuse
                self.assertEqual(len(list(disabled.parameters())),0)
                self.assertTrue(all(t.count_nonzero()==0 for t in disabled.buffers()))
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/"last.pt"
                torch.save(dict(format="wrist39-localize-v1",state=net.state_dict(),
                                tail=tail,mode="full"),p)
                loaded=read_local(p)
                with torch.no_grad():
                    self.assertTrue(torch.equal(head(features)[0],loaded.model[-1](features)[0]))

    def test_single_correction_changes_only_prompt_formula(self):
        tail=[0,1,3,5,6]
        old,_=make_model(tail,init=False)
        torch.manual_seed(39)
        new,_=make_geometry(tail,init=False)
        self.assertTrue(all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items()))
        x=torch.randn(1,64,12,12)
        a,b=old.model[-1].adapters[0],new.model[-1].adapters[0]
        y,p=a.geo(x,pixel_grid(x))
        z,q=b.geo(x,pixel_grid(x))
        self.assertTrue(torch.equal(y,z))
        self.assertFalse(torch.equal(p,q))
        self.assertTrue(torch.equal(a(x),b(x)))
        with torch.no_grad():
            a.link_logits[0]=b.link_logits[0]=1.
        self.assertFalse(torch.equal(a(x),b(x)))
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"last.pt"
            torch.save(dict(format="wrist39-geo-only-v1",state=new.state_dict(),
                            tail=tail,mode="full"),f)
            reloaded=read_geometry(f)
            self.assertTrue(torch.equal(b(x),reloaded.model[-1].adapters[0](x)))


class Evidence(unittest.TestCase):
    def test_unmatched_seeds_and_percentage_points(self):
        first={s:{"ap":.50+.02*s} for s in range(3)}
        second={s:{"ap":.49+.02*s} for s in reversed(range(3))}
        effect=compare(first,second)["ap"]
        self.assertAlmostEqual(effect["mean_pp"],1.)
        self.assertAlmostEqual(effect["sd_pp"],0.)
        self.assertEqual(effect["wins"],3)
        with self.assertRaises(ValueError):
            compare(first,{0:first[0],1:first[1],3:first[2]})

    def test_incomplete_or_duplicate_scan(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            base=dict(manifest_sha256="abc",val_keys_sha256="123",image_count=3986,
                      metrics={},torch="2.6",numpy="2.4",code={"data.py":"code"},
                      args=dict(batch=4,size=1024,device="cuda",fp32=False,val_limit=None,
                                weights=["a","b","c"]))
            (d/"run.json").write_text(json.dumps(base),encoding="utf-8-sig")
            with self.assertRaises(FileNotFoundError):
                fixed(d,base,{})
            for seeds,arms in (([0,0,1],ARMS),([0,1,2],ARMS[:-1])):
                (d/"completed.json").write_text(json.dumps(dict(seeds=seeds,arms=arms)),encoding="utf8")
                with self.assertRaisesRegex(ValueError,"Incomplete module scan"):
                    fixed(d,base,{})


if __name__=="__main__":
    unittest.main()
