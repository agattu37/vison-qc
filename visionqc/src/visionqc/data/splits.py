"""Build deterministic training, validation, and test splits for VisionQC."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import get_logger, save_json

logger = get_logger("visionqc.splits")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
GOOD_LABEL = "good"


def _list_images(folder: Path) -> list[Path]:
    # Collect supported image files in a consistent order.
    if not folder.is_dir():
        return []

    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def scan_dataset(root: str | Path) -> dict[str, Any]:
    # Validate the dataset directory and discover available classes.
    root = Path(root)

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    train_good = _list_images(root / "train" / "good")

    if len(train_good) < 2:
        raise ValueError(
            "At least two normal training images are required."
        )

    test_dir = root / "test"

    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"Missing test directory: {test_dir}"
        )

    test_pools: dict[str, list[Path]] = {}

    for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        images = _list_images(sub)

        if images:
            test_pools[sub.name] = images

    # AUROC requires both normal and defective samples.
    if GOOD_LABEL not in test_pools:
        raise ValueError("No normal images found in test/good.")

    defect_types = sorted(
        label for label in test_pools if label != GOOD_LABEL
    )

    if not defect_types:
        raise ValueError("No defect classes found in the dataset.")

    logger.info("Scanned dataset: %s", root)
    logger.info("Normal training images: %d", len(train_good))

    for label, images in sorted(test_pools.items()):
        logger.info("Class %s: %d images", label, len(images))

    return {
        "root": str(root),
        "train_good": train_good,
        "test_pools": test_pools,
        "defect_types": defect_types,
    }


def _mask_for(
    root: Path,
    image_path: Path,
    label: str,
) -> str | None:
    # Normal images do not require defect masks.
    if label == GOOD_LABEL:
        return None

    gt_dir = root / "ground_truth" / label

    if not gt_dir.is_dir():
        return None

    stem = image_path.stem

    # Support common MVTec mask naming conventions.
    for candidate in (
        f"{stem}_mask.png",
        f"{stem}.png",
        f"{stem}_mask.bmp",
    ):
        path = gt_dir / candidate

        if path.is_file():
            return str(path)

    return None


def build_splits(
    root: str | Path,
    holdout_frac: float = 0.5,
    val_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    # Validate split proportions.
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError("holdout_frac must be between 0 and 1.")

    if not 0.0 <= val_frac < 1.0:
        raise ValueError("val_frac must be in [0, 1).")

    info = scan_dataset(root)
    root_p = Path(info["root"])

    # Use a fixed seed for reproducible experiments.
    rng = np.random.default_rng(seed)

    holdout: list[dict] = []
    remainder: list[dict] = []

    # Reserve a shared test set for all models.
    # Split each class separately to preserve class representation.
    for label, paths in sorted(info["test_pools"].items()):
        if label != GOOD_LABEL and len(paths) < 2:
            raise ValueError(
                f"Defect class '{label}' needs at least two images "
                "for separate training and testing."
            )

        indices = rng.permutation(len(paths))

        n_hold = max(1, int(round(len(paths) * holdout_frac)))

        if len(paths) > 1:
            n_hold = min(n_hold, len(paths) - 1)

        for rank, index in enumerate(indices):
            path = paths[index]

            record = {
                "path": str(path),
                "label": label,
                "is_defect": int(label != GOOD_LABEL),
                "mask": _mask_for(root_p, path, label),
                "source": "test",
            }

            if rank < n_hold:
                holdout.append(record)
            else:
                remainder.append(record)

    # Prepare normal images from the original training directory.
    normal_records = [
        {
            "path": str(path),
            "label": GOOD_LABEL,
            "is_defect": 0,
            "mask": None,
            "source": "train",
        }
        for path in info["train_good"]
    ]

    # Combine normal images and remaining labelled examples.
    sup_pool = remainder + normal_records

    by_label: dict[str, list[dict]] = defaultdict(list)

    for record in sup_pool:
        by_label[record["label"]].append(record)

    sup_train: list[dict] = []
    sup_val: list[dict] = []

    # Create stratified training and validation splits.
    for label, records in sorted(by_label.items()):
        order = rng.permutation(len(records))
        n_val = 0

        if val_frac > 0 and len(records) > 1:
            n_val = int(round(len(records) * val_frac))
            n_val = max(1, min(n_val, len(records) - 1))

        for rank, index in enumerate(order):
            if rank < n_val:
                sup_val.append(records[index])
            else:
                sup_train.append(records[index])

    # Exclude validation images from anomaly detector training.
    # PaDiM and the autoencoder only receive normal training images.
    anomaly_fit = [
        dict(record)
        for record in sup_train
        if record["source"] == "train"
        and record["label"] == GOOD_LABEL
    ]

    if len(anomaly_fit) < 2:
        raise ValueError(
            "Insufficient normal images for anomaly detection. "
            "Reduce val_frac or provide more training images."
        )

    # Keep the normal class at index zero.
    classes = [GOOD_LABEL] + list(info["defect_types"])

    manifest = {
        "root": str(root_p),
        "seed": seed,
        "holdout_frac": holdout_frac,
        "val_frac": val_frac,
        "classes": classes,
        "class_to_idx": {
            label: index
            for index, label in enumerate(classes)
        },
        "splits": {
            "anomaly_fit": anomaly_fit,
            "sup_train": sup_train,
            "sup_val": sup_val,
            "test": holdout,
        },
    }

    # Verify split integrity before saving.
    _verify_no_leak(manifest)
    _log_summary(manifest)

    return manifest


def _verify_no_leak(manifest: dict[str, Any]) -> None:
    # Resolve paths to catch references to the same underlying path.
    splits = manifest["splits"]

    paths = {
        name: {
            str(Path(record["path"]).resolve())
            for record in records
        }
        for name, records in splits.items()
    }

    # Normal training images can be shared between training models.
    # Validation and test images must remain isolated.
    checks = [
        ("test", "anomaly_fit"),
        ("test", "sup_train"),
        ("test", "sup_val"),
        ("sup_val", "sup_train"),
        ("sup_val", "anomaly_fit"),
    ]

    for first, second in checks:
        overlap = paths[first] & paths[second]

        if overlap:
            raise AssertionError(
                f"LEAK: {len(overlap)} images shared between "
                f"'{first}' and '{second}'. "
                f"Example: {sorted(overlap)[0]}"
            )

    # Check for repeated paths within individual splits.
    for name, records in splits.items():
        if len(paths[name]) != len(records):
            raise AssertionError(
                f"Duplicate image paths detected in '{name}'."
            )

    # Prevent defective images from entering anomaly training.
    for record in splits["anomaly_fit"]:
        if record["is_defect"] or record["label"] != GOOD_LABEL:
            raise AssertionError(
                f"Defective image in anomaly training: {record['path']}"
            )

    logger.info("Training, validation and test overlap checks passed.")


def _log_summary(manifest: dict[str, Any]) -> None:
    # Log the number of images in each class and split.
    for name, records in manifest["splits"].items():
        counts: dict[str, int] = defaultdict(int)

        for record in records:
            counts[record["label"]] += 1

        detail = ", ".join(
            f"{label}={count}"
            for label, count in sorted(counts.items())
        )

        logger.info(
            "%-12s n=%-5d [%s]",
            name,
            len(records),
            detail,
        )

    n_masks = sum(
        1 for record in manifest["splits"]["test"]
        if record["mask"]
    )

    logger.info("Test images with ground-truth masks: %d", n_masks)


def main() -> None:
    # Read configuration from command-line arguments.
    parser = argparse.ArgumentParser(
        description="Build the VisionQC split manifest."
    )

    parser.add_argument("--root", default="data/synthetic")
    parser.add_argument("--out", default="artifacts/splits.json")
    parser.add_argument("--holdout-frac", type=float, default=0.5)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    manifest = build_splits(
        args.root,
        args.holdout_frac,
        args.val_frac,
        args.seed,
    )

    save_json(manifest, args.out)
    logger.info("Saved split manifest to %s", args.out)


if __name__ == "__main__":
    main()
