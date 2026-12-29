"""Counterexamples for the four separated signal paths."""
import json
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from .blocks import pixel_grid
from .localize import make_model,probe_step
from .local_effect import assigned_loss,fixed_box,total_double
from .target_study import FixedTargets
from .signal_report import effects,indexed,verify_gradients
from .signal_study import (ARMS,calibrated_ac,contrast,effective,DetailHaar,
                           make_signal,load_signal,coefficients)


class Alternatives(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(39)
        self.tail=[0,1,3,5,6]

    def test_ac_no_drift_and_bounded_derivative_on_flat_input(self):
        for h,w in [(1,1),(8,9),(11,6)]:
            for size in [0.,.02,1.,1e3]:
                x=(size*torch.randn(2,5,h,w)).requires_grad_()
                y=(torch.randn_like(x)+3).requires_grad_()
                z=calibrated_ac(x,y)
                ac=x-x.mean((2,3),keepdim=True)
                self.assertTrue((z.norm(dim=(2,3))<=.5*ac.norm(dim=(2,3))+1e-5).all())
                self.assertTrue((z.mean((2,3)).abs()<1e-5).all())
                z.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all())

    def test_haar_average_preserved_and_gain_bounded(self):
        m=DetailHaar(4)
        m.collect=True
        for h,w in [(1,1),(8,10),(9,11)]:
            x=torch.randn(2,4,h,w)
            torch.testing.assert_close(x,m(x,neutral=True))
            z=m(x)
            torch.testing.assert_close(m(torch.ones_like(x)),torch.ones_like(x))
            if min(h,w)>1:
                torch.testing.assert_close(F.avg_pool2d(z,2),F.avg_pool2d(x,2))
            self.assertTrue((m.gains>=.5).all() and (m.gains<=1.5).all())
            self.assertAlmostEqual(float(m.gains[0]),1.)

    def test_cross_link_controls(self):
        x=torch.randn(2,8,17,12)
        self.assertEqual(contrast(x,x).abs().max().item(),0.)
        c=contrast(x,torch.randn_like(x))
        self.assertLessEqual(c.abs().max().item(),1.)
        self.assertLess(c.mean((2,3)).abs().max().item(),1e-6)
        for bound in (.25,.5):
            v=torch.tensor(0.,requires_grad=True)
            z=effective(v,bound)
            self.assertEqual(z.item(),0.)
            z.backward()
            self.assertAlmostEqual(v.grad.item(),16.)
            self.assertLessEqual(effective(torch.arange(-2,3),bound).abs().max().item(),bound)

    def test_equal_initialization_and_isolation(self):
        base,_=make_model(self.tail,init=False)
        x=torch.randn(1,64,13,15)
        for arm in ARMS:
            torch.manual_seed(39)
            net,_=make_signal(self.tail,arm,False)
            ref=base.state_dict()
            self.assertTrue(all(torch.equal(ref[k],v) for k,v in net.state_dict().items()))
            m=net.model[-1].adapters[0]
            self.assertEqual(coefficients(m),[0.,0.])
            old=base.model[-1].adapters[0]
            if arm in ("g2f","f2c"):
                torch.testing.assert_close(m(x),old(x),rtol=0,atol=0)
                with torch.no_grad():
                    m.link_logits[int(arm=="f2c")]=.01
                self.assertFalse(torch.equal(m(x),old(x)))
                y,p=m.geo(torch.ones_like(x),pixel_grid(x))
                self.assertTrue(torch.isfinite(p).all())
                if arm=="g2f":
                    self.assertLess(p.abs().max().item(),1e-6)
            else:
                self.assertFalse(torch.equal(m(x),old(x)))

    def test_gradients_frozen_scales_and_reload(self):
        for arm in ARMS:
            net,_=make_signal(self.tail,arm,True)
            head=net.model[-1]
            head.training=True
            head.protect=False
            x=torch.randn(1,3,128,128)
            before={k:v.clone() for k,v in net.state_dict().items()}
            # Non-flat inputs at P3 and P4. Random untrained deep stems can
            # return nearly zero maps, for which a silent hint is intentional.
            features=[torch.randn(2,c,h,h) for c,h in ((64,16),(128,8),(256,4))]
            pred=head(features)
            sum(v[:,:64].square().mean() for v in pred).backward()
            for row in probe_step(head).values():
                self.assertTrue(all(v>0 or (arm=="no_fft" and k=="g_to_f") for k,v in row.items()),(arm,row))
            for p in head.adapters.parameters():
                self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
            torch.optim.AdamW(head.adapters.parameters(),lr=.001).step()
            self.assertTrue(all(".adapters." in k or torch.equal(v,before[k])
                                for k,v in net.state_dict().items()))
            head.protect=True
            net.eval()
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"last.pt"
                torch.save(dict(format="wrist39-signal-v1",tail=self.tail,mode=arm,state=net.state_dict()),path)
                restored=load_signal(path)
                self.assertEqual(restored.model[-1].nl,3)
                with torch.no_grad():
                    self.assertTrue(torch.equal(net(x)[0],restored(x)[0]))


class Contrasts(unittest.TestCase):
    def test_invalid_cli_before_training(self):
        from . import signal_study,target_study,signal_probe,local_effect,signal_report
        for module in (signal_study,target_study,signal_probe,local_effect,signal_report):
            args=["","--unknown","extra"]
            if module in (signal_study,target_study):
                arm="full" if module==target_study else "fft"
                args+=[f"--arms {arm} {arm}",f"--arms {arm} --seeds 1 1",
                       f"--arms {arm} --minutes 0",f"--arms {arm} --seeds -1",
                       f"--arms {arm} --val-limit 8","--arms wrong"]
            elif module==signal_report:
                args+=["--baseline missing --old missing --groups missing"]
            else:
                args+=["--weights missing --images 0","--weights missing --images 129"]
            for text in args:
                with self.subTest(module=module.__name__,args=text),patch.object(
                        sys,"argv",[module.__name__,*text.split()]),contextlib.redirect_stderr(io.StringIO()) as log:
                    with self.assertRaises(SystemExit) as ex:
                        module.main()
                    self.assertEqual(ex.exception.code,2)
                    self.assertIn("error:",log.getvalue())

    def test_reject_leaking_gradient(self):
        row=dict(geo=.1,ctx=.1,project=.1,freq=.1,gamma=.1,g_to_f=.1,f_to_c=0.)
        trace=dict(updates=512,gradients=[dict(step=i,norm=1.,branches={"3":row,"4":row})
                                          for i in (1,257,512)])
        self.assertEqual(verify_gradients(trace,"geometry"),dict(enabled=36,nonzero=36))
        with self.assertRaises(ValueError):
            verify_gradients(trace,"independent")
        row["gamma"]=float("nan")
        with self.assertRaises(ValueError):
            verify_gradients(trace,"geometry")

    def test_queue_bom_and_stale_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"signals-77"
            root.mkdir()
            run=root.parent/"signal-1"
            run.mkdir()
            def write(path,data):
                path.write_text(json.dumps(data),encoding="utf-8-sig")
            write(root/"run.json",dict(args=dict(arms=["fft"],seeds=[2])))
            write(run/"run.json",dict(args=dict(mode="fft",seed=2)))
            write(root/"completed.json",dict(runs=["signal-1"]))
            write(root/"index.json",dict(runs=["signal-1"]))
            self.assertEqual(indexed(root),[run])
            write(root/"index.json",dict(runs=[]))
            with self.assertRaises(ValueError):
                indexed(root)
            for names in (["signal-1","signal-1"],["../signal-1"],[]):
                for name in ("completed.json","index.json"):
                    write(root/name,dict(runs=names))
                with self.assertRaises(ValueError):
                    indexed(root)

    def test_conditioning_and_interaction(self):
        raw={name:{s:{"map50_95":v+s/100} for s in (0,1,2)}
             for name,v in (("independent",.5),("full",.48),("geometry",.51),
                            ("context",.52),("g2f",.515),("f2c",.53))}
        links,trials=effects(raw)
        self.assertAlmostEqual(links["interaction"]["map50_95"]["mean_pp"],-5.)
        self.assertAlmostEqual(links["geometry_given_context"]["map50_95"]["mean_pp"],-4.)
        self.assertFalse(trials["g2f"]["positive_all"])
        self.assertTrue(trials["f2c"]["positive_all"])
        del raw["full"][1]
        with self.assertRaises(ValueError):
            effects(raw)

    def test_require_disabled_control(self):
        raw={k:{s:{"map50_95":.4} for s in (0,1,2)}
             for k in ("independent","geometry","context","full","fft")}
        with self.assertRaisesRegex(ValueError,"disabled"):
            effects(raw)


class Teacher(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(27)
        self.net,_=make_model([0,1,3,5,6],"full")
        self.head=self.net.model[-1]
        self.head.training=True
        self.head.protect=False
        self.batch=dict(img=torch.rand(1,3,160,160),cls=torch.tensor([[2.]]),
                        bboxes=torch.tensor([[.5,.5,.42,.5]]),batch_idx=torch.tensor([0]))

    def test_fixed_targets_keep_teacher_while_proposal_changes(self):
        head=self.head
        traces=[]
        losses=[]
        for factor in (0.,3.):
            self.net.zero_grad(set_to_none=True)
            teacher=FixedTargets(self.net)
            self.net.criterion=teacher
            with torch.no_grad():
                for m in head.adapters:
                    m.gamma_logit.fill_(-80. if not factor else factor)
            pred=self.net(self.batch["img"])
            if not factor:
                ref=self.net.init_criterion()(pred,self.batch)[0]
            loss=self.net.loss(self.batch,preds=pred)[0]
            if not factor:
                torch.testing.assert_close(loss,ref,rtol=0,atol=0)
            else:
                loss.backward()
                self.assertGreater(float(head.adapters[0].project.weight.grad.abs().sum()),0.)
            losses.append(float(loss.detach()))
            with self.assertRaises(ValueError):
                teacher(pred,self.batch)
            traces.append(teacher.finish(1))
        self.assertEqual(traces[0],traces[1])
        self.assertNotEqual(*losses)
        self.assertFalse(any(m._forward_hooks for m in head.cv2))

    def test_replay_matches_true_loss_including_empty_labels(self):
        for empty in (False,True):
            batch=dict(self.batch)
            if empty:
                for k in ("cls","bboxes","batch_idx"):
                    batch[k]=batch[k][:0]
            raw=self.net(batch["img"])
            criterion=self.net.init_criterion()
            loss,targets=assigned_loss(criterion,raw,batch)
            fixed=fixed_box(criterion,raw,targets)
            replay=total_double(criterion,raw,targets,fixed)
            # Very negative background logits can round BCE to zero in FP32.
            # Compare box terms in isolation and check FP64 BCE against softplus.
            z=torch.cat([v[:,64:].flatten(2) for v in raw],2).transpose(1,2)
            t=targets[0][2] if targets else torch.zeros_like(z)
            den=float(targets[0][3]) if targets else 1.
            cls32=criterion.hyp.cls*criterion.bce(z,t).sum()/den
            cls64=criterion.hyp.cls*(F.softplus(z.double(),threshold=50)-t*z.double()).sum()/den
            torch.testing.assert_close(loss.double()-cls32,fixed,rtol=2e-5,atol=3e-5)
            torch.testing.assert_close(replay,fixed+cls64,rtol=1e-9,atol=1e-10)
            self.assertEqual(bool(targets),not empty)
            if empty:
                self.assertEqual(float(fixed),0.)


if __name__=="__main__":
    unittest.main()
