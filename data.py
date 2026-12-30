"""Data manifests for Bayes-PFL style anomaly datasets."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_ONLY = {"HeadCT", "BrainMRI", "Br35H"}


def rows(root, dataset, key="test", verify=False):
    root = Path(root)
    meta = json.loads((root / f"meta_{dataset}.json").read_text(encoding="utf8"))
    seen = set()
    records = []
    for name, entries in meta[key].items():
        if not name or "." in name:
            raise ValueError(f"Invalid class key: {name}")
        for entry in entries:
            label = int(entry["anomaly"])
            if label not in (0, 1) or name != entry.get("cls_name", name):
                raise ValueError(f"Inconsistent class or label: {entry}")
            img = entry["img_path"]
            mask = entry.get("mask_path") or ""
            if label and dataset not in IMAGE_ONLY and not mask:
                raise ValueError(f"Missing mask: {img}")
            for item in [img, mask] if mask else [img]:
                p = (root / item).resolve()
                if not item or Path(item).is_absolute() or not p.is_relative_to(root.resolve()):
                    raise ValueError(f"Expected a relative path under data root: {item}")
                if verify and not p.is_file():
                    raise FileNotFoundError(p)
            path = (root / img).resolve()
            if path in seen:
                raise ValueError(f"Duplicate image: {img}")
            seen.add(path)
            records.append(dict(img_path=img, mask_path=mask, cls_name=name, anomaly=label))
    if not records:
        raise ValueError(f"Empty manifest: {dataset}/{key}")
    return records


def partition(records, seed):
    groups = defaultdict(list)
    for r in records:
        groups[(r["cls_name"], r["anomaly"])].append(r)
    rng = random.Random(seed)
    train, val = [], []
    for group in sorted(groups):
        entries = sorted(groups[group], key=lambda x: x["img_path"])
        if len(entries) < 2:
            raise ValueError(f"Need >=2 images per class/label group: {group}")
        rng.shuffle(entries)
        count = max(1, round(len(entries) * 0.2))
        val.extend(entries[:count])
        train.extend(entries[count:])
    return train, val


def source_sets(args):
    records = rows(args.train_data_path, args.dataset, args.key, verify=True)
    train, val = partition(records, args.split_seed)
    split = {
        "source": args.dataset,
        "seed": args.split_seed,
        "key": args.key,
        "train": [r["img_path"] for r in train],
        "validation": [r["img_path"] for r in val],
    }
    out = Path(args.save_path) / "split.json"
    if out.exists() and json.loads(out.read_text()) != split:
        raise ValueError("Existing split differs. Use a fresh output directory.")
    out.write_text(json.dumps(split, indent=2), encoding="utf8")
    return train, val


class Samples(Dataset):
    def __init__(self, root, records, preprocess, size, train=False):
        self.root = Path(root)
        self.records = records
        self.preprocess = preprocess
        self.mask = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
        self.aug = None
        if train:
            import albumentations as A

            self.aug = A.Compose(
                [
                    A.Rotate(limit=30, p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(p=0.5),
                    A.GaussNoise(p=0.5),
                    A.OneOf(
                        [A.Blur(blur_limit=3, p=0.5), A.ColorJitter(p=0.5), A.GaussianBlur(p=0.5)],
                        p=0.5,
                    ),
                ]
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(self.root / r["img_path"]) as im:
            image = im.convert("RGB")
        mask = Image.new("L", image.size)
        if r["anomaly"] and r["mask_path"]:
            with Image.open(self.root / r["mask_path"]) as m:
                mask = Image.fromarray((np.asarray(m.convert("L")) > 0).astype("uint8") * 255)
            if image.size != mask.size:
                raise ValueError(f"Image and mask dimensions differ: {r['img_path']}")
        if self.aug:
            out = self.aug(image=np.array(image)[:, :, ::-1].copy(), mask=np.array(mask))
            image = Image.fromarray(out["image"][:, :, ::-1].copy())
            mask = Image.fromarray(out["mask"])
        return {**r, "img": self.preprocess(image), "img_mask": self.mask(mask)}


def loaders(args, preprocess):
    train, val = source_sets(args)

    def ds(records, train=False):
        return Samples(args.train_data_path, records, preprocess, args.image_size, train)

    if args.batch_size < 2 or len(train) < 2:
        raise ValueError("Batch normalization requires at least two training images per batch.")
    return (
        DataLoader(
            ds(train, True),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=len(train) % args.batch_size == 1,
        ),
        DataLoader(ds(val), batch_size=1),
        sorted({r["cls_name"] for r in train}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check the input manifest and all referenced paths."
    )
    parser.add_argument("root")
    parser.add_argument("dataset")
    parser.add_argument("--key", default="test")
    args = parser.parse_args()
    dataset = rows(args.root, args.dataset, args.key, True)
    print(
        f"{len(dataset)} images, {sum(r['anomaly'] for r in dataset)} anomalies, {len(set(r['cls_name'] for r in dataset))} classes"
    )
