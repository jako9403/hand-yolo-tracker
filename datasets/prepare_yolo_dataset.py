#!/usr/bin/env python3
"""Validate or create the expected YOLO dataset folder layout.

Usage:
    python datasets/prepare_yolo_dataset.py [--dataset hand_yolo]

What it does:
  1. Checks that  datasets/<name>/images/{train,val}  and
     datasets/<name>/labels/{train,val}  exist.
  2. Counts images and label files and prints a summary.
  3. If a  datasets/raw/  folder with loose images + labels exists
     it can auto-split them 80/20 into train/val.
"""

import argparse
import random
import shutil
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent


def check_folder(name: str) -> bool:
    """Return True if the dataset folder looks valid."""
    base = DATASETS_DIR / name
    ok = True
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        p = base / sub
        if not p.is_dir():
            print(f"  MISSING: {p}")
            ok = False
        else:
            n = len(list(p.iterdir()))
            print(f"  OK: {p}  ({n} files)")
    return ok


def auto_split(name: str, ratio: float = 0.8, seed: int = 42):
    """Split datasets/raw/ images+labels into train/val under <name>."""
    raw = DATASETS_DIR / "raw"
    if not raw.is_dir():
        print(f"No raw/ folder found at {raw} — nothing to split.")
        return

    images = sorted(raw.glob("*.jpg")) + sorted(raw.glob("*.png"))
    if not images:
        print("No images found in raw/ folder.")
        return

    random.seed(seed)
    random.shuffle(images)
    split = int(len(images) * ratio)
    train_imgs, val_imgs = images[:split], images[split:]

    base = DATASETS_DIR / name
    for split_name, img_list in [("train", train_imgs), ("val", val_imgs)]:
        img_dir = base / "images" / split_name
        lbl_dir = base / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img in img_list:
            shutil.copy2(img, img_dir / img.name)
            lbl = img.with_suffix(".txt")
            if lbl.exists():
                shutil.copy2(lbl, lbl_dir / lbl.name)

    print(f"Split {len(images)} images → {len(train_imgs)} train, {len(val_imgs)} val")
    print(f"Dataset folder: {base}")


def main():
    parser = argparse.ArgumentParser(description="Prepare / check YOLO dataset layout")
    parser.add_argument("--dataset", default="hand_yolo",
                        help="Subfolder name under datasets/  (default: hand_yolo)")
    parser.add_argument("--split-raw", action="store_true",
                        help="Auto-split datasets/raw/ into train/val")
    args = parser.parse_args()

    print(f"=== Dataset: {args.dataset} ===")
    if args.split_raw:
        auto_split(args.dataset)
    valid = check_folder(args.dataset)
    if valid:
        print("\nDataset layout looks good!  Ready to train.")
    else:
        print("\nSome folders are missing.  Run with --split-raw or download a dataset first.")


if __name__ == "__main__":
    main()
