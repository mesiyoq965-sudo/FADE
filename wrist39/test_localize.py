"""Non-regression tests for the three-level, single-model fine-tuning protocol."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .localize import GUARD, make_model, read_local, probe_step
from .model import build, transfer
from .pair_check import bootstrap, compute
from .data import NAMES
from .stability import guard_ablation, paired_delta


class PairedControls(unittest.TestCase):
    @staticmethod
    def group(mode, values):
        raw={i:{"scores":{"ap":v}} for i,v in enumerate(values)}
        return dict(mode=mode,seeds=sorted(raw),raw=raw,summary={"ap":{}},
                    protocol={"images":2048})

    def test_paired_not_unpaired_dispersion(self):
        on=self.group("full",[.70,.40,.26])
        off=self.group("independent",[.69,.39,.25])
        row=paired_delta(on,off)["ap"]
        self.assertEqual(row["wins"],3)
        self.assertAlmostEqual(row["mean_pp"],1.)
        self.assertAlmostEqual(row["sd_pp"],0.)

    def test_reject_mismatched_pairs(self):
        on=self.group("full",[.4,.4,.4])
        for changes in (dict(mode="full"),dict(seeds=[1,2,3]),dict(protocol={"images":14403})):
            off=self.group("independent",[.4,.4,.4])
            off.update(changes)
            with self.assertRaises(ValueError):
                paired_delta(on,off)

    def test_guard_pairing_by_content_and_reject_changed_evaluation(self):
        args=dict(size=1024,batch=4,device="cuda",fp32=False,val_limit=None)
        src=b"# dummy training source for matching\n"
        sha=hashlib.sha256(src).hexdigest()
        protocol=dict(args=args,code={},training_hash=sha,metrics={"split":"val"},torch="t",
                      numpy="n",manifest="m",val="v",counts={k:1 for k in NAMES.values()})
        group=dict(protocol=protocol,tail=["metal"],summary={"map50_95":{}},seeds=[0,1,2],
                   raw={s:dict(checkpoint_sha256=str(s),scores={"map50_95":.5}) for s in range(3)})
        meta=dict(args=dict(**args,unguarded=True,weights="last.pt"),code={"localize.py":sha},
                  metrics=protocol["metrics"],torch="t",numpy="n",manifest_sha256="m",val_keys_sha256="v")
        with tempfile.TemporaryDirectory() as td:
            dirs=[Path(td)/str(s) for s in range(3)]
            for i,d in enumerate(dirs):
                (d/"source").mkdir(parents=True)
                (d/"source"/"localize.py").write_bytes(src)
                (d/"run.json").write_text(json.dumps(meta),encoding="utf-8-sig")
                v=.5-.01*i
                pc={k:dict(count=1,ap50=v,ap50_95=v) for k in NAMES.values()}
                data=dict(images=3986,classes=8,per_class=pc,map50=v,map50_95=v)
                (d/"metrics.json").write_text(json.dumps(dict(sha256=str(i),metrics=data)),encoding="utf8")
            result=guard_ablation(group,dirs[::-1])
            self.assertAlmostEqual(result["guard_minus_unguarded"]["map50_95"]["by_seed_pp"][2],2.)
            for bad in (dirs[:2],[dirs[0],dirs[0],dirs[2]]):
                with self.assertRaises(ValueError):
                    guard_ablation(group,bad)
            meta["args"]["batch"]=8
            (dirs[0]/"run.json").write_text(json.dumps(meta),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Mismatched"):
                guard_ablation(group,dirs)


class BoxSafety(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(39)
        self.tail = [0,1,3,5,6]
        self.net,_ = make_model(self.tail)
        self.head = self.net.model[-1]

    def test_all_scales_and_class_predictions_stay_intact(self):
        base=build("plain")
        transfer(base,"wrist")
        xy=torch.rand(2,3,256,256)
        with torch.no_grad():
            old,ref=base.eval()(xy)
            got,curr=self.net.eval()(xy)
        self.assertEqual(self.head.nl,3)
        self.assertEqual(self.net.stride.tolist(),[8.,16.,32.])
        self.assertEqual(old.shape,got.shape)
        self.assertTrue(torch.equal(old[:,4:],got[:,4:]))
        self.assertTrue(torch.equal(ref[2],curr[2]))
        self.assertTrue(torch.equal(old[:,:,-64:],got[:,:,-64:]))
        for p,q in zip(ref[:2],curr[:2]):
            self.assertTrue(torch.equal(p[:,64:],q[:,64:]))
            guard=p[:,64:][:,self.tail].amax(1).sigmoid()>=GUARD
            self.assertTrue(torch.equal(p.permute(0,2,3,1)[guard],q.permute(0,2,3,1)[guard]))

    def test_forced_guards_both_outcomes(self):
        feats=[torch.randn(1,c,h,h) for c,h in [(64,16),(128,8),(256,4)]]
        with torch.no_grad():
            for level in range(2):
                final=self.head.cv3[level][-1]
                final.weight.zero_()
                final.bias.fill_(-20)
                final.bias[2]=5
            for lock in (True,False):
                for j in range(2):
                    self.head.cv3[j][-1].bias[1]=-6.95 if lock else -8.
                raw=self.head(feats)[1]
                for j in range(2):
                    ref=self.head.cv2[j](feats[j])
                    self.assertEqual(torch.equal(ref,raw[j][:,:64]),lock)
                self.assertTrue(torch.equal(raw[2][:,:64],self.head.cv2[2](feats[2])))

    def test_train_only_enhancements_and_reload(self):
        self.head.training=True
        self.head.adapters.train()
        before={k:t.clone() for k,t in self.net.state_dict().items()}
        params=[p for p in self.net.parameters() if p.requires_grad]
        self.assertEqual(sum(p.numel() for p in params),163206)
        opt=torch.optim.AdamW(params,lr=.001)
        # Exercise the live prediction path with a differentiable box objective.
        x=torch.rand(1,3,256,256)
        self.head.protect=False
        outputs=self.net(x)
        self.assertEqual(len(outputs),3)
        sum(q[:,:64].square().mean() for q in outputs).backward()
        for m in self.head.adapters:
            self.assertTrue(torch.all(m.link_logits.grad.abs()>0))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        opt.step()
        changed=[k for k,v in self.net.state_dict().items() if not torch.equal(v,before[k])]
        self.assertTrue(changed)
        self.assertTrue(all(".adapters." in k for k in changed))
        self.head.protect=True
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"last.pt"
            torch.save(dict(format="wrist39-localize-v1",tail=self.tail,mode="full",
                            state=self.net.state_dict()),path)
            with torch.no_grad():
                y=read_local(path)(x)[0]
                torch.testing.assert_close(y,self.net.eval()(x)[0],rtol=0,atol=0)

    def test_guard_class_contract(self):
        for subset in ([],[0,0],[8],list(range(8))):
            with self.assertRaises(ValueError):
                make_model(subset,init=False)

    def test_disabled_links_report_zero_but_branches_train(self):
        net,_=make_model(self.tail,mode="independent")
        head=net.model[-1]
        head.training=True
        head.protect=False
        raw=net(torch.rand(1,3,256,256))
        sum(q[:,:64].square().mean() for q in raw).backward()
        for row in probe_step(head).values():
            self.assertEqual((row["g_to_f"],row["f_to_c"]),(0.,0.))
            self.assertGreater(min(row["geo"],row["freq"],row["ctx"]),0.)

    def test_paired_identical_models_and_missing_patients(self):
        targets=np.array([2,0,1])
        who=np.array([0,2,0,1])
        tp=np.tile(np.array([[1,1,1,0]],dtype=bool).T,(1,10))
        ranks={k:(targets,who,tp) for k in range(8)}
        np.testing.assert_allclose(compute(ranks,np.ones(3,dtype=int)),.995)
        self.assertTrue(np.isnan(compute(ranks,np.array([0,3,0]))).all())
        result=bootstrap([ranks,ranks],3,self.tail,60,39)
        for row in result["summary"].values():
            self.assertEqual(row["percentile95_pp"],[0.,0.])
            self.assertLess(row["valid"],60)


if __name__=="__main__":
    unittest.main()
