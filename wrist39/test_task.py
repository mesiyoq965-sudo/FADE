"""Numerical, causal and failure-path checks for conditional localization."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.utils.ops import non_max_suppression

from . import task_features,task_study,task_live
from .task_features import WIDTH,HEAD,MAPS,survivors
from .task_fit import optimum,fit,coordinates,ARMS,quality_gain,design,iou
from .task_eval import enforce,pairs,Matcher,scale_native
from .task_symmetry import reflect,symmetric
from .task_fit import extra_features
from .task_study import pack,unpack


def dummy():
    rng=np.random.default_rng(39)
    n=240
    r=rng.normal(size=(n,WIDTH)).astype("f")
    r[:,:4]=[2,2,22,22]
    r[:,4]=.5
    r[:,5]=np.tile(HEAD,n//3)
    r[:,6:10]=r[:,:4]
    r[:,10]=3
    truth=r[:,:4].copy()
    truth[:,0]+=np.where(r[:,5]==2,1.,-1.)*r[:,12+4*25]
    return dict(rows=r,gt=np.column_stack([np.arange(n),r[:,5],truth]).astype("f"),
                info=np.tile([24,24,1,1,0,0],(n,1)),offsets=np.arange(n+1)),np.arange(n)%4


class TestTask(unittest.TestCase):
    def test_cuda_reciprocal_counterexample_at_070(self):
        b=np.array([[279.99841,851.10974,306.90308,872.49048],
                    [274.33783,852.6843,305.50665,871.3733]],dtype=np.float32)
        meta=np.tile([1315,616,1024/1315,480/616,272,0],(2,1))
        box=scale_native(b,meta)
        self.assertLess(iou(*box),.7)
        other=(b-np.array([272,0,272,0],np.float32))/np.float32(1024/1315)
        self.assertGreater(iou(*other),.7)

    def test_increment_is_equivariant_under_box_mirrors(self):
        data,_=dummy()
        x,z=design(data["rows"].astype(float))
        z=z["half"]
        e=np.random.default_rng(7).normal(size=(len(x),4))
        model=symmetric(x,z,e,np.ones(len(x)))
        value=extra_features(model,x,z)@model["beta"]
        self.assertGreater(abs(value).max(),.001)
        for axis in (1,2,3):
            a,b,t=reflect(x,z,value,axis)
            np.testing.assert_allclose(extra_features(model,a,b)@model["beta"],t,atol=1e-10)
            for original,recovered in zip((x,z,value),reflect(a,b,t,axis),strict=True):
                np.testing.assert_array_equal(original,recovered)

    def test_weighted_optimum_and_counterexamples(self):
        d=np.array([[2.,1.],[0.,1.]])
        w=np.array([.5,1.])
        for t in (-1.,0.,.3,2.):
            a,g=optimum(t*d,d,w)
            self.assertAlmostEqual(a,np.clip(t,0,1))
            self.assertGreaterEqual(g,0.)
            self.assertAlmostEqual(g,w@(((t*d)**2-((t-a)*d)**2).sum(1))/w.sum())
        self.assertEqual(optimum(d,d*0,w),(0.,0.))
        box=np.array([[0.,0.,10.,10.]])
        self.assertEqual(quality_gain(box,box,box*0,np.ones_like(box),np.ones(1)),(0.,0.))

    def test_nms_anchor_identity_tail_and_p5(self):
        b=torch.zeros(1,12,9)
        b[0,0]=torch.arange(9)*70.+50
        b[0,1:4]=32.
        b[0,6]=.8
        b[0,4,0]=.9
        tuned=b.clone()
        tuned[:,0]+=1.
        maps=[torch.ones(1,len(MAPS),8,8)]*2
        r=survivors(b,tuned,[4,3,2],maps,1024)[0]
        ref=non_max_suppression(b.clone(),.001,.7,multi_label=True,max_det=100)[0]
        self.assertTrue(torch.equal(ref,r[:,:6]))
        static=(r[:,5]==0)|(r[:,10]==5)
        self.assertTrue(torch.equal(r[static,:4],r[static,6:10]))
        self.assertTrue(torch.all(r[~static,6]-r[~static,0]==1))
        tuned[0,6,0]=0.
        with self.assertRaises(ValueError):
            survivors(b,tuned,[4,3,2],maps,1024)
        empty=survivors(b*0,b*0,[4,3,2],maps,1024)[0]
        self.assertEqual(empty.shape,(0,WIDTH))

    def test_local_overlap_changes_only_offending_class(self):
        r=dummy()[0]["rows"][:4].copy()
        r[:,5]=[2,2,4,0]
        r[1,[0,2]]+=8.
        proposal=r[:,:4].copy()
        proposal[1]=proposal[0]
        proposal[2]+=1.
        result,stats=enforce(r,proposal,pairs(r,[0,4]))
        self.assertEqual(stats["collisions"],1)
        self.assertTrue(iou(result[0,:4],result[1,:4])<=.70001)
        np.testing.assert_array_equal(result[2,:4],proposal[2])
        proposal[3]+=1.
        with self.assertRaises(ValueError):
            enforce(r,proposal,pairs(r,[0,4]))

    def test_fit_is_disjoint_and_serializable(self):
        data,folds=dummy()
        model,trace,arrays=fit(data,folds)
        restored=unpack(pack(model))
        self.assertEqual(len(arrays["target"]),240)
        self.assertGreater(trace["choices"][2]["task"]["improvement"],0.)
        for mode in ARMS:
            pred=coordinates(data["rows"],model,mode)
            np.testing.assert_array_equal(pred,coordinates(data["rows"],restored,mode))
        changed={k:v.copy() for k,v in data.items()}
        changed["gt"][changed["gt"][:,1]==4,2]+=2
        other=fit(changed,folds)[0]
        keep=data["rows"][:,5]==2
        np.testing.assert_array_equal(coordinates(data["rows"],model,"task")[keep],
                                      coordinates(data["rows"],other,"task")[keep])
        with self.assertRaises(ValueError):
            fit(data,folds*0)
        with self.assertRaises(ValueError):
            coordinates(data["rows"],model,"unregistered")
        with self.assertRaises(ValueError):
            design(np.full((1,WIDTH),np.nan))

    def test_matching_and_duplicate_predictions(self):
        data,_=dummy()
        data["gt"][:,2:]=data["rows"][:,:4]
        self.assertTrue(Matcher(data).match(data["rows"]).all())
        data["rows"]=np.repeat(data["rows"],2,axis=0)
        data["offsets"]*=2
        hits=Matcher(data).match(data["rows"])
        self.assertTrue((hits.sum(0)==240).all())

    def test_cli_rejects_partial_runs(self):
        for module,argv in ((task_study,"--features a a b"),(task_study,"--features a b c --bad"),
                            (task_live,"--study bad --arms single single"),
                            (task_features,"--seed 4"),(task_features,"--minutes 0")):
            with patch.object(sys,"argv",["test",*argv.split()]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    module.main()
                self.assertEqual(error.exception.code,2)


if __name__=="__main__":
    unittest.main()
