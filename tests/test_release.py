"""CPU checks using generated tensors only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from data import partition, rows
from metrics import PixelMetrics, image_metrics
from models.class_adaptive_prompting import ClassAdaptivePrompting
from models.evaluate import compute_s_pix_from_maps, compute_s_text_from_pro_img
from models.freq_resgate_advanced import MultiScaleFreqResGate
from models.VPB import Context_Prompting


class Tests(unittest.TestCase):
    def test_split(self):
        data = [
            dict(cls_name=c, anomaly=a, img_path=f"{c}/{a}/{i}")
            for c in ["candle", "cashew"]
            for a in (0, 1)
            for i in range(10)
        ]
        train, val = partition(data, 42)
        self.assertEqual((len(train), len(val)), (32, 8))
        self.assertEqual(partition(data[::-1], 42), (train, val))
        self.assertFalse({r["img_path"] for r in train} & {r["img_path"] for r in val})
        for c in ["candle", "cashew"]:
            for a in (0, 1):
                self.assertEqual(sum(r["anomaly"] == a and r["cls_name"] == c for r in val), 2)

    def test_invalid_data(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "meta_visa.json"
            for record in [
                dict(img_path="../x", anomaly=0),
                dict(img_path="x", anomaly=1),
                dict(img_path="x", anomaly=0),
            ]:
                p.write_text(json.dumps({"test": {"candle": [record, record]}}))
                with self.assertRaises(ValueError):
                    rows(td, "visa")

    def test_threshold_transfer(self):
        labels = [0, 0, 1, 1]
        src = image_metrics(labels, [0, 0.1, 0.8, 0.9])
        tgt = image_metrics(labels, [0, 0.1, 0.2, 0.3], src["threshold"])
        self.assertEqual(tgt["f1"], 0.0)
        self.assertEqual(tgt["f1max"], 1.0)
        self.assertEqual(tgt["threshold"], src["threshold"])

    def test_pixel_ties(self):
        y = [0, 1, 0, 1, 0, 1]
        scores = [0.5, 0.5, 0.25, 0.75, 0, 1]
        hist = PixelMetrics()
        hist.add(y[:3], scores[:3])
        hist.add(y[3:], scores[3:])
        exact = image_metrics(y, scores)
        approx = hist.report()
        for key in ["auroc", "ap", "f1max", "f1"]:
            self.assertAlmostEqual(approx[key], exact[key])
        self.assertEqual(hist.report(0.75)["threshold"], 0.75)
        self.assertIsNone(image_metrics([1, 1], [0.8, 0.9], 0.5)["auroc"])

    def test_prompt_parameter_kept(self):
        cap = ClassAdaptivePrompting(30, 10, 64)
        original = cap.class_delta.weight
        output = cap(torch.zeros(3, 10, 64), ["candle"])
        output.sum().backward()
        self.assertIs(original, cap.class_delta.weight)
        self.assertGreater(original.grad.abs().sum().item(), 0)

    def test_fusion(self):
        logits = torch.tensor([[[0.0], [0.0], [1.0], [2.0]]])
        score = compute_s_text_from_pro_img(logits)
        peak, mask = compute_s_pix_from_maps([logits.view(1, 4, 1, 1)])
        self.assertTrue(torch.allclose(score, peak))
        obj = SimpleNamespace(args=SimpleNamespace(fusion_weights=[0.8, 0.1, 0.1]))
        mixed, _ = Context_Prompting.fuse_scores(obj, score, torch.ones_like(score), peak)
        self.assertTrue(torch.allclose(mixed, 0.9 * score + 0.1))

    def test_src_gradient(self):
        model = MultiScaleFreqResGate([64, 64])
        x = [torch.randn(2, 49, 64, requires_grad=True) for _ in range(2)]
        out, _ = model(x)
        self.assertEqual([m.shape for m in out], [m.shape for m in x])
        sum(m[..., 0].mean() for m in out).backward()
        self.assertTrue(all(torch.isfinite(m.grad).all() and m.grad.abs().sum() > 0 for m in x))


if __name__ == "__main__":
    unittest.main()
