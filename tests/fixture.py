"""Create synthetic inputs for execution checks. No real weights or data."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.model_CLIP import CLIP


def create(root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(10)
    torch.manual_seed(10)
    model = CLIP(64, 32, 2, 128, 8, 77, 49408, 64, 1, 1, 1, 0)
    torch.save(model.state_dict(), root / "tiny.pt")
    arch = dict(vision_cfg=dict(width=128), text_cfg=dict(width=64), embed_dim=64)
    (root / "arch.json").write_text(json.dumps(arch))
    cfg = json.loads(Path("configs/experiment.json").read_text())
    cfg.update(
        image_size=32,
        features_list=[1, 2],
        epochs=1,
        batch_size=4,
        eval_samples=2,
        save_freq=1,
        num_flows=2,
    )
    (root / "experiment.json").write_text(json.dumps(cfg))
    for dataset, names in [("visa", ["candle", "cashew"]), ("mvtec", ["bottle"])]:
        records = {n: [] for n in names}
        for name in names:
            for i in range(10):
                im = rng.integers(20, 110, (32, 32, 3), dtype=np.uint8)
                mask = np.zeros((32, 32), dtype=np.uint8)
                if i % 2:
                    im[4:15, 5:15] = 250
                    mask[4:15, 5:15] = 255
                stem = f"{name}_{i}"
                Image.fromarray(im).save(root / (stem + ".png"))
                Image.fromarray(mask).save(root / (stem + "_mask.png"))
                records[name].append(
                    dict(
                        img_path=stem + ".png",
                        mask_path=stem + "_mask.png",
                        cls_name=name,
                        anomaly=i % 2,
                    )
                )
        (root / f"meta_{dataset}.json").write_text(json.dumps(dict(test=records)))


if __name__ == "__main__":
    import sys

    create(sys.argv[1])
