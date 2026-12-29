"""Counterexamples for the signed phase probes, robust fit, locked proposals and CLI."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import carrier_model as model
from . import carrier_features as feat
from . import carrier_train,carrier_eval,carrier_live,carrier_bootstrap
from .blocks import WristBlock
from .task_features import TAIL


class TestCarrier(unittest.TestCase):
    def test_quadrature_preserves_normal_orientation(self):
        maps=torch.zeros(feat.D,16,3,16,16)
        maps[:,:,1]=1
        maps[:,:,2]=2
        maps=maps.flatten(0,2)
        box=torch.tensor([[128.,256.,768.,896.]])
        z=feat.measure(maps,box)
        self.assertEqual(z.shape,(1,4,feat.D,32,2))
        torch.testing.assert_close(z[0,:,0,1,1],torch.tensor([-1.,-2.,1.,2.]))
        self.assertTrue((z[:,:,:,16:]==0).all())
        self.assertEqual(feat.measure(maps,box[:0]).shape[0],0)
        with self.assertRaises(ValueError):
            feat.measure(maps[1:],box)

    @torch.inference_mode()
    def test_unprompted_matches_actual_spectral_operator(self):
        torch.manual_seed(39)
        block=WristBlock(64,"geometry",links="bounded").eval()
        block.link_logits[0]=.8
        head=SimpleNamespace(protect=True,tail=torch.tensor(TAIL),adapters=[block],cv2=[])
        net=SimpleNamespace(training=False,model=[head])
        states,hooks=feat.capture(net)
        x=torch.randn(2,64,11,16)
        try:
            block(x)
            v=feat.readouts(block,states,0)
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual(v.shape,(2,feat.D,16,11,16))
        torch.testing.assert_close(v[:,0],block.freq.qkv(x).chunk(3,1)[2])
        torch.testing.assert_close(block.freq.out(v[:,1]),block.freq.fourier(x,None))
        torch.testing.assert_close(v[:,1]+v[:,5],states[0,"field"])
        torch.testing.assert_close(v[:,2],block.freq.qkv(states[0][2]).chunk(3,1)[2])
        self.assertGreater(v[:,5].abs().max(),0.)

    def test_cross_phase_and_equal_width_controls(self):
        def encode(a,b):
            z=np.zeros((1,feat.D,feat.WIDTH,2))
            for i,v in enumerate([.5,a,b]):
                z[0,i,:,0]=np.cos(v)
                z[0,i,:,1]=np.sin(v)
            return model.phasors(z,3)
        p,q=encode(.3,.8),encode(.6,1.1)
        self.assertEqual(set(p),set(model.KEYS))
        for key in model.CROSS:
            self.assertEqual(p[key].shape,(1,64))
        np.testing.assert_allclose(p["cross"][:,:32],q["cross"][:,:32])
        np.testing.assert_allclose(p["modulus"],q["modulus"])
        self.assertGreater(abs(p["cross"][:,32:]-q["cross"][:,32:]).max(),.1)
        self.assertGreater(abs(encode(.8,.3)["cross"]-p["cross"]).max(),.1)
        sizes={sum(p[k].shape[1] for k in model.composition(a))
               for a in ("joint","neutral","separate","amplitude")}
        self.assertEqual(sizes,{128})

    def test_flat_and_malformed(self):
        z=np.zeros((1,feat.D,feat.WIDTH,2))
        self.assertTrue(all(not x.any() for x in model.phasors(z,4).values()))
        with self.assertRaises(ValueError):
            model.phasors(z,5)
        z[0,1,1,1]=np.nan
        with self.assertRaises(ValueError):
            model.phasors(z,3)
        with self.assertRaises(ValueError):
            model.indices(np.empty((0,12)),2,4,2)
        with self.assertRaises(ValueError):
            model.predict(None,None,None,None,None,("input","input"))

    def test_informative_product_and_nuisance_only(self):
        rng=np.random.default_rng(4)
        n=240
        a,b=rng.choice([-1,1],(2,n))
        x=rng.normal(size=(n,4))
        e=.01*a*b
        features={k:rng.normal(size=(n,2)) for k in model.KEYS}
        features["cross"]=np.column_stack([a*b,a])
        features["input"]=x[:,:2]
        state=model.fit_heads(x,features,e,np.ones(n))
        pred=model.apply_heads(state,x,features,["cross","input"])
        self.assertTrue((pred["cross"]*e>0).all())
        self.assertLess(np.abs(pred["input"]).mean(),.01*np.abs(pred["cross"]).mean())
        with self.assertRaises(ValueError):
            model.fit_heads(x,features,e,-np.ones(n))

    def test_nonnegative_combination_has_a_true_zero(self):
        rng=np.random.default_rng(4)
        e=rng.normal(0,.01,200)
        x=np.zeros((len(e),len(model.FULL)))
        x[:,0],x[:,1]=e,-e
        state=model.stack_weights(x,e,np.ones_like(e))
        self.assertLess(state["post"],state["pre"])
        self.assertGreater(state["weights"][0],.5)
        self.assertTrue((state["weights"][1:]==0).all())
        with self.assertRaises(ValueError):
            model.stack_weights(x[:0],e[:0],e[:0])

    def test_removing_one_input_never_renormalizes_the_others(self):
        r=np.zeros((5,12),np.float32)
        r[:,:4]=r[:,6:10]=[10.,20.,110.,220.]
        r[:,4]=.9
        r[:,5]=[2,7,4,6,2]
        r[:,10]=[3,4,3,4,5]
        v=np.zeros((len(r),4))
        out={k:v+.002 for k in model.KEYS}
        stack={f"{k}_{a}":dict(weights=np.zeros(len(model.FULL))) for k in model.ACTIVE for a in (0,1)}
        def boxes(key):
            return model.replay(r,np.arange(len(r)+1),dict(single=v,image=v),dict(contrast=v),out,stack,key)[0]
        ref=boxes("full")
        for name in model.FULL:
            np.testing.assert_allclose(ref[:2,:4]-boxes("drop_"+name)[:2,:4],
                        np.tile([.05,.1,.05,.1],(2,1)),atol=2.e-5)
            np.testing.assert_array_equal(boxes("stack_drop_"+name),boxes("prior"))
        for arm in model.ARMS:
            np.testing.assert_array_equal(boxes(arm)[2:],r[2:,:6])
        with self.assertRaises(ValueError):
            boxes("invalid")

    def test_invalid_cli(self):
        for module,args in [(feat,["--features","x","--seed","3"]),
               (carrier_train,["--parent","a","--features","b","b","b"]),
               (carrier_eval,["--fit","a","--previous","b","extra"]),
               (carrier_bootstrap,["--study","a","--repeats","99"]),
               (carrier_live,["--study","a","--arms","prior","prior"]),
               (carrier_live,["--study","a","--bad-flag"])]:
            with self.subTest(module=module.__name__),patch.object(sys,"argv",["cmd",*args]),\
                    contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as err:
                module.main()
            self.assertEqual(err.exception.code,2)


if __name__=="__main__":
    unittest.main()
