"""Regression checks for the equations, architecture, labels and checkpoint contract."""
import tempfile
import unittest
from pathlib import Path

import torch

from .blocks import STAT_NAMES, Geometry, Haar, Spectral, WristBlock, pixel_grid, resample
from .data import read_boxes, read_manifest
from .model import build, read_checkpoint, transfer
from .train import configure


def setUpModule():
    torch.set_num_threads(3)


class Equations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_grid_cache_eval_then_backward(self):
        from .blocks import _grid, _frequencies
        _grid.cache_clear()
        _frequencies.cache_clear()
        m = WristBlock(8)
        x = torch.randn(2,8,21,23)
        with torch.inference_mode():
            expected = m.eval()(x)
        actual = m.train()(x.requires_grad_())
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for f in (_grid, _frequencies):
            self.assertGreater(f.cache_info().hits, 0)
            self.assertEqual(f.cache_info().maxsize, 8)

    def test_pixel_center_grid(self):
        for h, w in [(1, 1), (2, 7), (17, 18), (32, 32)]:
            x = torch.arange(w, dtype=torch.float32).expand(1, 1, h, w)
            flow = torch.zeros(1, 2, h, w)
            torch.testing.assert_close(resample(x, flow, pixel_grid(x)), x, atol=4e-6, rtol=1e-6)
            if w > 1:
                flow[:, 0].fill_(1.)
                shifted = resample(x, flow, pixel_grid(x))
                torch.testing.assert_close(shifted[..., :-1], x[..., 1:], atol=4e-6, rtol=1e-6)

    def test_double_angle_and_polarity(self):
        m = Geometry(1)
        ramp = torch.arange(17, dtype=torch.float32).expand(1, 1, 17, 17)
        for uniform in [torch.zeros_like(ramp), torch.ones_like(ramp)]:
            self.assertEqual(float(m.offsets(uniform)[0].abs().max()), 0.)
        a, b, confidence = m.tensor(ramp)
        self.assertGreater(float(confidence.min()), .99)
        torch.testing.assert_close(a, -m.tensor(ramp.transpose(-1, -2))[0])
        torch.testing.assert_close(a, m.tensor(-ramp)[0])
        self.assertLess(float(b.abs().max()), 1e-5)
        flow, _ = m.offsets(ramp)
        self.assertLess(float(flow[:, 0].abs().max()), 1e-5)
        self.assertLessEqual(float(flow.norm(dim=1).max()), 3.)

    def test_haar_perfect_reconstruction(self):
        m = Haar(4)
        for shape in [(1, 1), (12, 14), (13, 17)]:
            x = torch.randn(2, 4, *shape)
            torch.testing.assert_close(m(x, neutral=True), x, rtol=1e-5, atol=1e-6)

    def test_oblique_ramp_and_gate_ranges(self):
        g = Geometry(1)
        u = torch.arange(17, dtype=torch.float32)
        x = (u[None,:]+u[:,None])[None,None]
        a,b,w = g.tensor(x)
        self.assertLess(a[...,2:-2,2:-2].abs().max().item(), 1e-6)
        self.assertGreater(b[...,2:-2,2:-2].min().item(), .999)
        self.assertTrue(((w>=0)&(w<=1)).all())
        flow, _ = g.offsets(x)
        self.assertLess(flow.sum(1)[...,2:-2,2:-2].abs().max().item(), 1e-5)

    def test_centering_and_telemetry(self):
        m = WristBlock(8, center_residual=True)
        x = torch.randn(2,8,15,16)
        expected = m(x)
        m.freq.collect = True
        y = m(x)
        torch.testing.assert_close(y, expected)
        self.assertLess((y-x).mean((2,3)).abs().max().item(), 1e-6)
        self.assertGreater((y-x).abs().max().item(), 1e-3)
        self.assertEqual(len(STAT_NAMES), len(m.stats))
        self.assertFalse(m.stats.requires_grad)
        self.assertAlmostEqual(m.stats[3:6].sum().item(), 1., places=5)
        self.assertAlmostEqual(m.stats[9:15].sum().item(), 1., places=5)
        self.assertTrue(((m.stats[15:] >= .5)&(m.stats[15:] <= 1.5)).all())
        y.square().mean().backward()
        self.assertTrue((m.freq.bands[-1].weight.grad.abs().sum((1,2,3)) > 0).all())
        point = x[:,:,:1,:1]
        torch.testing.assert_close(m(point), point)

    def test_fft_real_symmetry_and_position(self):
        m = Spectral(8)
        for shape in [(12, 14), (13, 17), (14, 17), (11, 16)]:
            x = torch.randn(1, 8, *shape)
            mask, _ = m.mask(x)
            self.assertEqual(mask.shape[-1], shape[-1]//2+1)
            spec = torch.fft.rfft2(x)*mask
            torch.testing.assert_close(torch.fft.rfft2(torch.fft.irfft2(spec,s=shape)), spec,
                                       atol=1e-5, rtol=1e-5)
            p = torch.zeros(1, 1, *shape)
            p[..., 1:4, 1:4] = 1
            q = p.roll((3, 5), (-2, -1))
            torch.testing.assert_close(torch.fft.rfft2(p).abs(), torch.fft.rfft2(q).abs(), atol=2e-6, rtol=1e-5)
            diff = m.fourier(x, p) - m.fourier(x, q)
            self.assertGreater(float(diff.abs().max()), 1e-4)

    def test_constant_and_residual_bound(self):
        for gamma in (.001, .06, .32):
            m = WristBlock(8, gamma=gamma)
            self.assertAlmostEqual(float(m.gamma), gamma, places=6)
            for x in (torch.zeros(2, 8, 4, 4), torch.randn(2, 8, 17, 19), torch.ones(1, 8, 1, 1)):
                x.requires_grad_()
                y = m(x)
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(((y-x).norm(dim=(2,3)) <= gamma*x.norm(dim=(2,3))+2e-5).all())
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            m.eval()
            torch.testing.assert_close(m(x), y)
        for gamma in (0, .5, float("nan")):
            with self.assertRaises(ValueError):
                WristBlock(8, gamma=gamma)

    def test_ablation_edges_only(self):
        state = WristBlock(8).state_dict()
        x = torch.randn(2, 8, 16, 16)
        scores = []
        for mode, geo, ctx in [("independent", False, False), ("geometry", True, False),
                               ("context", False, True), ("full", True, True)]:
            m = WristBlock(8, mode)
            m.load_state_dict(state, strict=True)
            seen = []
            def trace(module, inputs):
                seen.append(inputs[1] is not None)
            m.freq.register_forward_pre_hook(trace)
            m.ctx.register_forward_pre_hook(trace)
            scores.append(m(x))
            self.assertEqual(seen, [geo, ctx])
        for i,y in enumerate(scores):
            for z in scores[:i]:
                self.assertGreater(float((y-z).abs().max()), 1e-6)


class Detector(unittest.TestCase):
    def test_frozen_detector_stays_frozen(self):
        net = build(center_residual=True)
        configure(net, True)
        baseline = {k:v.clone() for k,v in net.state_dict().items()}
        params = [p for p in net.parameters() if p.requires_grad]
        self.assertEqual(sum(p.numel() for p in params), 163202)
        opt = torch.optim.AdamW(params, lr=.001)
        loss,_ = net.loss(dict(img=torch.rand(2,3,128,128), cls=torch.tensor([[2.]]),
                      batch_idx=torch.tensor([0.]), bboxes=torch.tensor([[.5,.5,.2,.2]])))
        loss.backward()
        opt.step()
        changed = [k for k,v in net.state_dict().items() if not torch.equal(v,baseline[k])]
        self.assertTrue(changed)
        self.assertTrue(all(".enhancement." in k for k in changed))
        self.assertTrue(all(any(k.startswith(f"model.{i}.") for k in changed) for i in (15,18)))

    def test_checkpoint_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"test.pt"
            with self.assertRaises(FileNotFoundError):
                read_checkpoint(f)
            for data in (b"", b"corrupt file"):
                f.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_checkpoint(f)
            for obj in ({}, {"format":"wrist39-v1"}, {"format":"wrist39-v1","architecture":
                        {"mode":"full","layers":[15,18],"gamma":.06,"extra":True},"state":{}}):
                torch.save(obj,f)
                with self.assertRaises(ValueError):
                    read_checkpoint(f)

    def test_real_loss_and_shape(self):
        torch.manual_seed(39)
        m = build()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 3175610)
        self.assertEqual(m.stride.tolist(), [8.,16.,32.])
        with torch.no_grad():
            y = m.eval()(torch.rand(1, 3, 1024, 1024))[0]
            self.assertEqual(list(y.shape), [1, 12, 21504])
        m.train()
        img = torch.rand(2, 3, 256, 256)
        for n in (0,2):
            m.zero_grad(set_to_none=True)
            loss, _ = m.loss(dict(img=img, cls=torch.full((n,1),2.),batch_idx=torch.arange(n).float(),
                                  bboxes=torch.tensor([[.5,.5,.24,.32]]).repeat(n,1)))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for layer in (15,18):
                for name,p in m.model[layer].enhancement.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    if n:
                        self.assertGreater(float(p.grad.abs().sum()), 0, name)

    def test_transfer_and_roundtrip(self):
        for source in ("wrist","coco"):
            arch = dict(mode="full",layers=(15,18),gamma=.06)
            net = build(**arch)
            report = transfer(net, source)
            self.assertEqual(report["c2f"], {"15":24, "18":24})
            if source=="wrist":
                self.assertFalse(report["skipped"])
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"test.pt"
            torch.save(dict(format="wrist39-v1",architecture=arch,state=net.state_dict()),f)
            restored, _ = read_checkpoint(f)
            x = torch.randn(1,3,128,128)
            with torch.no_grad():
                torch.testing.assert_close(net.eval()(x)[0],restored.eval()(x)[0])
        for layers in [(12,), (15,15), ()]:
            with self.assertRaises(ValueError):
                build(layers=layers)

    def test_layer_selection(self):
        for layers in ((15,), (18,), (15,18)):
            m = build("independent",layers)
            self.assertEqual(tuple(i for i,b in enumerate(m.model) if hasattr(b,"enhancement")), layers)
        plain = build("plain")
        self.assertEqual(sum(p.numel() for p in plain.parameters()), 3012408)


class Dataset(unittest.TestCase):
    def test_boxes_and_bom(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"label.txt"
            with self.assertRaises(FileNotFoundError):
                read_boxes(f, False)
            f.write_text("",encoding="utf8")
            self.assertEqual(read_boxes(f, False).shape, (0,5))
            box = "2 .5 .5 1 1"
            f.write_text(box, encoding="utf-8-sig")
            self.assertEqual(len(read_boxes(f,True)),1)
            with self.assertRaises(ValueError):
                read_boxes(f,False)
            for bad in [box+"\n"+box, "8 .5 .5 .1 .1","nan .5 .5 .1 .2",
                        "2 0 .5 .1 .1", "2 .5 .5 0 1", "2 .5 .5 1 1 extra"]:
                f.write_text(bad,encoding="utf8")
                with self.assertRaises(ValueError):
                    read_boxes(f,True)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"data1").mkdir()
            f = root/"data1/dataset_split_patientwise_70_20_10.csv"
            data = "filestem,patient_id,split,fracture_visible\n1_a,1,train,1.0\n2_b,2,val,\n3_c,3,test,\n"
            f.write_text(data,encoding="utf-8-sig")
            self.assertEqual(read_manifest(root)["train"], {"1_a":True})
            for bad in ["",data+"1_a,1,train,\n",data+"01_x,01,val,\n",data+"4_d,4,unknown,\n",
                        data+"4_x,4,train,bad\n",data+"4_x,4,train\n"]:
                f.write_text(bad,encoding="utf8")
                with self.assertRaises(ValueError):
                    read_manifest(root)


if __name__ == "__main__":
    unittest.main()
