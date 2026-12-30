"""Index labeled VisA / MVTec test images under a shared data directory."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def manifest(root, dataset, folder):
    root = Path(root).resolve()
    base = (root / folder).resolve()
    if not base.is_relative_to(root) or not base.is_dir():
        raise ValueError("Expected a dataset folder beneath the data root")
    records = defaultdict(list)
    seen = set()

    def add(name, image, mask, anomaly):
        image = image.resolve()
        if not image.is_file() or image in seen:
            raise ValueError(f"Missing or repeated image: {image}")
        seen.add(image)
        path = image.relative_to(root).as_posix()
        if anomaly and (mask is None or not mask.is_file()):
            raise FileNotFoundError(f"Missing mask for {image}")
        records[name].append(
            dict(
                img_path=path,
                mask_path=mask.resolve().relative_to(root).as_posix() if anomaly else "",
                cls_name=name,
                anomaly=int(anomaly),
            )
        )

    csv_file = base / "split_csv/1cls.csv"
    if dataset == "visa" and csv_file.is_file():
        with csv_file.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["split"].strip().lower() != "test":
                    continue
                label = r["label"].strip().lower()
                if label not in {"normal", "anomaly"}:
                    raise ValueError(f"Unexpected VisA label: {label}")
                add(
                    r["object"].strip(),
                    base / r["image"].strip(),
                    base / r["mask"].strip() if label == "anomaly" else None,
                    label == "anomaly",
                )
    else:
        for image in sorted(base.glob("*/test/*/*")):
            if image.suffix.lower() not in EXTENSIONS:
                continue
            cls = image.parents[2]
            defect = image.parent.name
            bad = defect.lower() not in {"good", "normal"}
            mask = None
            if bad:
                folder = cls / "ground_truth" / defect
                candidates = [
                    folder / (image.stem + suffix) for suffix in ["_mask.png", ".png", ".bmp"]
                ]
                matches = [p for p in candidates if p.exists()]
                if len(matches) != 1:
                    raise ValueError(f"Expected one mask for {image}, found {len(matches)}")
                mask = matches[0]
            add(cls.name, image, mask, bad)
    if not records:
        raise ValueError(f"No test images in {base}")
    return {"test": dict(records)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dataset", choices=["visa", "mvtec"])
    p.add_argument(
        "--folder", help="Subdirectory under the data root. Defaults to the dataset name."
    )
    args = p.parse_args()
    meta = manifest(args.root, args.dataset, args.folder or args.dataset)
    dest = args.root / f"meta_{args.dataset}.json"
    with dest.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
    print(dest, len(meta["test"]), "classes")
