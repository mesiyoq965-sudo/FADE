"""Sign, identifiability, numerical derivatives, phase controls and experiment guards."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import inner_model as m
from . import inner_train as fit
from . import inner_live as live
from . import inner_study as study
from . import inner_bootstrap as boot
from . import inner_pairs as cross
from . import inner_precision as precision
from . import inner_precise as precise
from . import inner_attribution as attribution
from . import inner_interval as intervals
from . import inner_influence as influence
from .task_study import pack,unpack


class TestGate(unittest.TestCase):
    def test_grouped_orientation(self):
        z=torch.tensor([1.,2.,-3.,0.,-4.,-4.,-4.,-4.]).reshape(1,8,1,1)
        self.assertEqual(m.group(z).flatten().tolist(),[0.,-4.])
        with self.assertRaises(ValueError):
            m.group(z[:,:7])
        a=torch.tensor([1.,-2.,3.]).view(1,1,3,1,1)
        x,y=m.analytic(a)
        self.assertLess(x.imag.item(),0.)
        self.assertGreater(y.imag.item(),0.)
        self.assertTrue((abs(y)<1.).all())
        self.assertTrue(all((z==0.).all() for z in m.analytic(a*0.)))

    def test_sum_difference_ambiguity(self):
        f,c=[torch.exp(1j*torch.tensor(a)) for a in (.4,-.1)]
        t=torch.exp(1j*torch.tensor(.3))
        before=m.code(f,c,"joint")
        after=m.code(f*t,c*t,"joint")
        torch.testing.assert_close(torch.stack(before[6:]),torch.stack(after[6:]))
        self.assertFalse(torch.allclose(torch.stack(before[4:6]),torch.stack(after[4:6])))
        torch.testing.assert_close(torch.stack(m.code(f,c,"amplitude")[4:]),
                                   torch.stack(m.code(-f,c,"amplitude")[4:]))
        self.assertEqual(m.code(f,c,"self"),m.code(-f,c,"self"))
        self.assertNotEqual(m.code(f,c,"joint"),m.code(-f,c,"joint"))
        with self.assertRaises(ValueError):
            m.code(f,c,"unknown")

    def test_zero_start_actual_update_and_bound(self):
        torch.manual_seed(7)
        gate=m.Gate()
        self.assertEqual(sum(p.numel() for p in gate.parameters()),3072)
        for j,c in enumerate((64,128)):
            fields={k:m.analytic(torch.randn(2,c//4,3,5,6)) for k in ("mix","ctx","input","fft","wave")}
            x=torch.randn(2,c,5,6)
            for name in m.ARMS:
                v=m.channels(fields,name)
                self.assertEqual(v.shape,(2,4*c,5,6))
                self.assertTrue(torch.equal(gate(j,x,v),x))
            z=m.channels(fields,"joint")
            v=gate(j,x,z)
            v.square().mean().backward()
            weight=gate.layers[j].weight
            self.assertTrue((weight.grad.abs().sum((0,2,3))>0).all())
            with torch.no_grad():
                weight.sub_(weight.grad*10)
            self.assertFalse(torch.equal(gate(j,x,z),x))
            self.assertTrue((abs(gate.modulate(j,z))<=.5).all())

    def test_dfl_jacobian_and_side_sign(self):
        a=torch.zeros(1,64,requires_grad=True)
        mu=m.distance(a)
        torch.testing.assert_close(mu,torch.full((1,4),7.5))
        (mu*torch.tensor([-8.,-8.,8.,8.])).sum().backward()
        t=a.grad.view(4,16)
        expected=torch.tensor([-8.,-8.,8.,8.])[:,None]*(torch.arange(16)-7.5)/16.
        torch.testing.assert_close(t,expected)
        r=torch.zeros(4,12)
        r[:,5]=torch.tensor([4.,7.,2.,2.])
        r[:,10]=torch.tensor([3.,4.,3.,5.])
        r[:,11]=torch.tensor([0,128**2+65,128**2-1,128**2+64**2])
        for j,loc in enumerate((127,1)):
            ids,(_,y,x)=m.indices(r,torch.arange(4),j)
            self.assertEqual(ids.tolist(),[2-j])
            self.assertEqual((int(x),int(y)),(loc,loc))

    def test_iou_loss_gradient_and_disjoint(self):
        true=torch.tensor([[0.,0.,10.,10.]],dtype=torch.double)
        box=torch.tensor([[-1.,2.,9.,13.]],dtype=torch.double,requires_grad=True)
        fn=lambda z:m.loss_per_box(z,true,torch.full_like(z,10.))
        self.assertTrue(torch.autograd.gradcheck(fn,(box,)))
        self.assertTrue((torch.autograd.grad(fn(box).sum(),box)[0]*(box-true)>0).all())
        self.assertGreater(fn(true+100).item(),1.)
        self.assertAlmostEqual(fn(true).item(),.005)

    def test_paired_training_data(self):
        v=fit.subset(7209)
        np.testing.assert_array_equal(v,fit.subset(7209))
        self.assertEqual(len(np.unique(v)),2048)
        self.assertTrue((np.diff(v.reshape(-1,4),axis=1)==1).all())
        with self.assertRaises(ValueError):
            fit.subset(7208)
        r=np.zeros((3,12))
        r[:,4]=[1.,.25,.8]
        r[:,5]=[2,2,7]
        w=fit.group_weights(r)
        self.assertAlmostEqual(w[0]/w[1],2.)
        self.assertAlmostEqual(w[:2].sum(),w[2])
        for invalid in (r[:2],r[:0],r*0.):
            with self.assertRaises(ValueError):
                fit.group_weights(invalid)

    def test_bad_live_inputs(self):
        for x in (torch.empty(0,3,1024,1024),torch.zeros(1,3,16,16),
                  torch.full((1,3,1024,1024),float("nan"))):
            with self.assertRaises(ValueError):
                live.predict(None,None,{},x)
        for arms in ((),("joint","joint"),("bad",)):
            with self.assertRaises(ValueError):
                live.predict(None,None,{},None,arms)

    def test_cli_rejects_invalid(self):
        for module,cmd in [(live,"--study abc --fit def --seed 4"),(fit,"--fit def --seed 0 --size 640"),
                           (fit,"--fit def --seed 0 --abc"),(study,"--study q --live a a a"),
                           (boot,"--study q --repeats 20"),(boot,"--study q unexpected"),
                           (cross,"--fit a --carrier b --minutes 61")]:
            with patch.object(sys,"argv",["script",*cmd.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    module.main()
                self.assertEqual(e.exception.code,2)

    def test_no_claim_from_ties_or_negative_fracture(self):
        scores={k:{j:{o:dict(map50_95=.4,fracture=.5) for o in ("original","stable")}
                  for j in range(3)} for k in study.COMBINED}
        d=dict(scores=scores)
        study.review(d)
        self.assertFalse(d["phase_pass"])
        for v in scores["joint"].values():
            for s in v.values():
                s.update(map50_95=.41,fracture=.51)
        study.review(d)
        self.assertTrue(d["phase_pass"])
        scores["joint"][1]["stable"]["fracture"]=.49
        study.review(d)
        self.assertFalse(d["phase_pass"])
        ap=np.zeros((100,len(study.COMBINED),3,2))
        ap[:,study.COMBINED.index("joint"),:,0]=.08
        t=boot.summarize(ap)["joint_minus_single"]["map50_95"]
        np.testing.assert_allclose(t["percentiles_pp"],1.)
        self.assertEqual(t["positive"],1.)

    def test_postconstraint_orthogonal_axis_is_locked(self):
        r=np.array([[0.,0.,10.,10.,.8,2.],[3.,0.,13.,10.,.7,2.]])
        ij=np.array([[0],[1]])
        joint=r.copy()
        joint[1,:4]=[1.,5.,11.,15.]
        lr,n=study.isolate(r,r,joint,ij,0)
        self.assertEqual(n,1)
        np.testing.assert_array_equal(lr,r)
        tb,n=study.isolate(r,r,joint,ij,1)
        self.assertEqual(n,0)
        np.testing.assert_array_equal(tb[:,[0,2]],r[:,[0,2]])
        np.testing.assert_array_equal(tb[:,[1,3]],joint[:,[1,3]])
        with self.assertRaises(ValueError):
            study.isolate(r,r,joint,ij,-1)

    def test_precision_holdout_is_by_patient(self):
        keys=[f"{i//3}_{i}" for i in range(7209)]
        ids=precision.heldout(keys)
        self.assertEqual(len(np.unique(ids)),512)
        self.assertFalse(set(ids//3)&set(fit.subset(7209)//3))
        with self.assertRaises(ValueError):
            precision.heldout(["0_all"]*7209)

    def test_precise_tower_restarts_from_zero_and_preserves_guard(self):
        class Head:
            adapters=[None]
            cv2=[torch.nn.Identity()]
        x=torch.randn(2,64,2,2)
        v={k:m.analytic(torch.randn(2,16,3,2,2)) for k in ("mix","ctx")}
        pos=(torch.arange(2),torch.zeros(2,dtype=torch.long),torch.zeros(2,dtype=torch.long))
        info=(None,pos,v,torch.tensor([[False],[True]]),None)
        state={0:(x,x,x),(0,"dtype"):torch.float16}
        gate=m.Gate()
        old=torch.backends.cudnn.allow_tf32
        with patch.object(precise,"suffix",side_effect=lambda block,st,j,y:y.to(st[j,"dtype"])):
            def run():
                return precise.residuals(Head(),state,0,info,{"joint":gate},("joint",))["joint"]
            self.assertTrue((run()==0.).all())
            with torch.no_grad():
                gate.layers[0].weight.normal_(0,.1)
            d=run()
            self.assertTrue((d[1]==0.).all() and (d[0]!=0.).any())
            self.assertEqual(state[0,"dtype"],torch.float16)
        self.assertEqual(torch.backends.cudnn.allow_tf32,old)
        with self.assertRaises(ValueError):
            precise.measure(None,None,None,None,None,())

    def test_attribution_symmetry(self):
        self.assertEqual(len(intervals.ARMS),19)
        self.assertEqual(len(set(intervals.PAIRS)),33)
        rows=np.zeros((100,len(intervals.ARMS),3,2))
        rows[:,intervals.ARMS.index("fp32_lr_joint"),:,0]=.04
        q=intervals.summarize(rows)
        np.testing.assert_allclose(q["fp32_lr_joint_minus_weighted"]["map50_95"],.5)
        np.testing.assert_allclose(q["amp_lr_joint_minus_weighted"]["fracture"],0.)
        keys=["weighted",*[attribution.label(p,x,k) for p in attribution.PREC for x in
                           attribution.AXES for k in m.ARMS]]
        d=dict(scores={k:{s:{o:dict(map50_95=.4,fracture=.5,text=.7) for o in ("original","stable")}
                          for s in range(3)} for k in keys})
        attribution.review(d)
        self.assertFalse(d["precision_pass"])
        self.assertIn("fp32_tb_wave",attribution.table(d))

    def test_leave_one_person_and_correlated_frames(self):
        x=intervals.ARMS.index("fp32_full_joint")
        pattern=np.array([[False,False,False],[True,True,False]])
        code=np.zeros((len(intervals.ARMS),3,10),dtype=int)
        code[x,0,0]=1
        cache=[(np.array([0,0,1]),None,None,pattern,code.ravel())]*2
        val=np.zeros((len(intervals.ARMS),3,2))
        val[x,:,0]=.001
        ap=np.stack([val,-val])
        q=influence.summary(cache,val,ap)["fp32_full_joint_minus_weighted"]
        self.assertEqual(q["patient_support"][0],dict(by_seed=[1,0,0],union=1))
        self.assertEqual(q["metrics"]["map50_95"]["reversed_mean"],1)
        self.assertEqual(q["metrics"]["fracture"]["all_three_positive"],1)

    def test_numerical_reference_is_not_ground_truth(self):
        z=np.zeros((4,21))
        z[:,0]=[2.,2.,7.,7.]
        z[:,1]=[3.,4.,3.,4.]
        z[:,5:9]=[1.,1.,-1.,-1.]
        z[:,9:13]=z[:,5:9]
        z[:,17:21]=-z[:,5:9]
        result=precision.stats(z)["2_0"]["modes"]
        self.assertEqual(result["amp"]["reversed"],4)
        self.assertEqual(result["amp"]["balanced"],1.)
        self.assertEqual(result["suffix32"]["balanced"],0.)
        self.assertEqual(result["tower32"]["zero"],1.)
        with self.assertRaises(ValueError):
            precision.stats(z[:,:20])


class TestCrossChannel(unittest.TestCase):
    def test_off_diagonal_counterexample(self):
        f=np.array([[1j,0.]])
        c=np.array([[0.,1.]])
        self.assertTrue(np.all(f*c==0.))
        self.assertTrue(np.any(cross.bilinear(f,c)[0]!=0.))
        with self.assertRaises(ValueError):
            cross.bilinear(f,c[:0])
        with self.assertRaises(ValueError):
            cross.components(f,np.ones(1))

    def test_cross_channel_real_rotation_roundtrip(self):
        rng=np.random.default_rng(41)
        complex_data=lambda:rng.normal(size=(400,16))+1j*rng.normal(size=(400,16))
        z=[complex_data() for _ in range(3)]
        x=rng.normal(size=(400,4))
        w=np.ones(400)
        model=cross.train_group(x,z,rng.normal(size=400)*.02,w)
        for a in model["axes"]:
            np.testing.assert_allclose(a.T@a,np.eye(6),atol=1.e-10)
        _,feat=cross.features(z,model)
        for k,h in feat.items():
            self.assertEqual(h.shape,(400,32 if k in ("sum","difference") else 64))
        b=cross.predict_group(x,z,model)
        replay=cross.predict_group(x,z,unpack(pack(model)))
        for k,v in b.items():
            self.assertTrue(np.isfinite(v).all() and abs(v).max()<=.02 and abs(v).sum()>0.)
            np.testing.assert_allclose(replay[k],v)
        with self.assertRaises(ValueError):
            cross.train_group(x,z,w,w*0)


if __name__=="__main__":
    unittest.main()
