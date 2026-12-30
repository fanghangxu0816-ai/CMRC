"""Run source validation and target evaluation using a single immutable checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import IMAGE_ONLY, Samples, partition, rows
from metrics import PixelMetrics, image_metrics
from models.anomaly_prototype_memory import AnomalyPrototypeMemory
from models.evaluate import compute_s_pix_from_maps, compute_s_text_from_pro_img
from models.fine_grained_alignment import HierarchicalVisionTextAlignment
from models.freq_resgate_advanced import MultiScaleFreqResGate
from models.model_CLIP import Load_CLIP, tokenize
from models.VPB import Context_Prompting, TextEncoder
from train import _transform_test, setup_seed


class Detector:
    def __init__(self, checkpoint, weights, device, fusion):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "config" not in ckpt or "stage" not in ckpt:
            raise ValueError("Expected a checkpoint created by this release of train.py.")
        self.device = device
        a = self.a = argparse.Namespace(**ckpt["config"])
        self.stage = ckpt["stage"]
        a.sample_num = a.eval_samples
        if fusion == "paper":
            a.fusion_weights = [0.8, 0.1, 0.1]
        if fusion == "text":
            a.fusion_weights = [1.0, 0.0, 0.0]
        self.clip = Load_CLIP(a.image_size, weights, device=device)[0].eval().requires_grad_(False)
        self.head = Context_Prompting(a)
        self.encoder = TextEncoder(self.clip, a)
        self.freq = MultiScaleFreqResGate([a.vision_width] * len(a.features_list), 8, 2)
        self.align = HierarchicalVisionTextAlignment(a.embed_dim, a.vision_width)
        self.memory = AnomalyPrototypeMemory(
            dim=a.embed_dim,
            num_prototypes=a.num_prototypes,
            domain_prototypes=a.domain_prototypes,
            momentum=a.prototype_momentum,
            temperature=0.1,
            diversity_weight=0.1,
            use_sparse=a.use_sparse_test,
            lambda_sparse=a.lambda_sparse,
            tau_simplex=a.tau_simplex,
            max_iter=a.sparse_max_iter,
            enable_cross_domain=True,
        )
        self.memory.load_cross_domain_state(ckpt["cross_domain_state"])
        for module, name in [
            (self.head, "MyModel"),
            (self.freq, "freq_module"),
            (self.align, "alignment"),
            (self.memory, "prototype_memory"),
        ]:
            module.load_state_dict(ckpt[name], strict=True)
            module.to(device).eval()
        self.encoder.cap.load_state_dict(
            {
                k.removeprefix("cap."): v
                for k, v in ckpt["PFL_TextEncoder"].items()
                if k.startswith("cap.")
            },
            strict=False,
        )
        expected = {
            k
            for k in self.encoder.state_dict()
            if "clip_model." not in k and k != "cap.base_text_feats"
        }
        if expected != set(ckpt["PFL_TextEncoder"]):
            raise ValueError("Unexpected prompt state keys")
        self.encoder.to(device).eval()
        self.difficulty = ckpt.get("cap_difficulty_scores", {})

    @torch.no_grad()
    def predict(self, image, name):
        a = self.a
        features, _, tokens = self.clip.encode_image(image.to(self.device), a.features_list)
        tokens, _ = self.freq(tokens)
        text, _ = self.head.forward_ensemble(
            self.encoder, features, tokens, [name], self.device, tokenize, mode="test"
        )
        text = self.align(text, torch.cat(tokens, dim=1))
        logits, maps = self.head(text, features, tokens, self.stage, "test", a)
        st = compute_s_text_from_pro_img(logits)
        sp, mask = compute_s_pix_from_maps(maps)
        sd, _ = self.memory(
            features,
            [name],
            is_training=False,
            use_sparse=a.use_sparse_test,
            lambda_sparse=a.lambda_sparse,
        )
        score, _ = self.head.fuse_scores(st, sd.view_as(st), sp)
        return [x.item() for x in (st, sd, sp, score)], mask.squeeze(0).cpu().numpy()


def score(det, root, records, dest, pixel=True, thresholds=None):
    a = det.a
    setup_seed(a.seed)
    det.head.zk_a = det.head.zk_n = None
    det.encoder.cap.difficulty_scores = det.difficulty.copy()
    data = Samples(root, records, _transform_test(a.image_size), a.image_size)
    labels, scores = [], []
    hist = PixelMetrics()
    with dest.open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["image", "class", "label", "text", "dprm", "peak", "score"])
        for batch in tqdm(DataLoader(data, batch_size=1), desc=dest.stem):
            name = batch["cls_name"][0]
            label = batch["anomaly"].item()
            values, mask = det.predict(batch["img"], name)
            out.writerow([batch["img_path"][0], name, label, *values])
            labels.append(label)
            scores.append(values[-1])
            if pixel:
                hist.add(batch["img_mask"].numpy(), mask)
    result = {
        "image": image_metrics(
            labels, scores, None if thresholds is None else thresholds["image"]["threshold"]
        )
    }
    if pixel:
        result["pixel"] = hist.report(
            None if thresholds is None else thresholds["pixel"]["threshold"]
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--target-root", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--key", default="test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fusion", choices=["checkpoint", "text", "paper"], default="checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.device.startswith("cuda:"):
        torch.cuda.set_device(torch.device(args.device))
    det = Detector(args.checkpoint, args.weights, args.device, args.fusion)
    a = det.a
    if args.target == a.dataset:
        raise ValueError("Choose a different target dataset.")
    source = rows(args.source_root, a.dataset, a.key, True)
    train, val = partition(source, a.split_seed)
    split = json.loads((args.checkpoint.parent / "split.json").read_text())
    if any(
        split[k] != [r["img_path"] for r in rs] for k, rs in [("train", train), ("validation", val)]
    ):
        raise ValueError("Source manifest does not match the saved split")
    args.output.mkdir(parents=True, exist_ok=True)
    v = score(det, args.source_root, val, args.output / "source.csv")
    if not all("threshold" in v[k] for k in ("image", "pixel")):
        raise ValueError("Source validation needs normal and anomalous images and pixels.")
    target = rows(args.target_root, args.target, args.key, True)
    if {(Path(args.source_root) / r["img_path"]).resolve() for r in source}.intersection(
        (Path(args.target_root) / r["img_path"]).resolve() for r in target
    ):
        raise ValueError("Source and target share image paths")
    t = score(
        det, args.target_root, target, args.output / "target.csv", args.target not in IMAGE_ONLY, v
    )
    report = dict(
        source=a.dataset,
        target=args.target,
        fusion=a.fusion_weights,
        stage=det.stage,
        seed=a.seed,
        split_seed=a.split_seed,
        pixel_bins=PixelMetrics.bins,
        validation=v,
        results=t,
    )
    body = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
