"""Dataset preparation, driver-disjoint splitting, and domain-safe SOTA augmentations."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from ml.config import (
    ACTIVITY_MAP,
    ARTIFACTS_DIR,
    CLASS_METADATA_PATH,
    CLASS_NAMES,
    CSV_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    N_FOLDS,
    ROOT_DIR,
    SAMPLES_DIR,
    SAMPLES_MANIFEST_PATH,
    SEED,
    SPLIT_MANIFEST_PATH,
    TEST_IMGS_DIR,
    TRAIN_IMGS_DIR,
    VAL_FOLD,
    class_metadata_dict,
)


def prepare_data_and_splits(force_recreate_samples: bool = False) -> dict[str, Any]:
    """Deduplicate driver_imgs_list.csv, build deterministic driver-disjoint split, and curate samples."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    raw_rows = len(df)
    df = df.drop_duplicates(subset=["subject", "classname", "img"]).reset_index(drop=True)
    dedup_rows = len(df)

    # Verify every row exists on disk
    rel_paths: list[str] = []
    class_indices: list[int] = []
    for row in df.itertuples(index=False):
        img_path = TRAIN_IMGS_DIR / row.classname / row.img
        if not img_path.exists():
            raise FileNotFoundError(f"Dataset image missing on disk: {img_path}")
        rel_paths.append(f"data/imgs/train/{row.classname}/{row.img}")
        class_indices.append(int(row.classname[1:]))

    df["rel_path"] = rel_paths
    df["label"] = class_indices

    if dedup_rows != raw_rows:
        df[["subject", "classname", "img"]].to_csv(CSV_PATH, index=False)

    # StratifiedGroupKFold grouped by driver subject (zero driver leakage)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], groups=df["subject"])):
        df.loc[val_idx, "fold"] = fold_idx

    train_df = df[df["fold"] != VAL_FOLD].reset_index(drop=True)
    val_df = df[df["fold"] == VAL_FOLD].reset_index(drop=True)

    train_drivers = sorted(train_df["subject"].unique().tolist())
    val_drivers = sorted(val_df["subject"].unique().tolist())
    assert set(train_drivers).isdisjoint(set(val_drivers)), "Driver leakage detected!"

    manifest = {
        "seed": SEED,
        "n_folds": N_FOLDS,
        "val_fold": VAL_FOLD,
        "raw_csv_rows": raw_rows,
        "deduplicated_rows": dedup_rows,
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "train_drivers": train_drivers,
        "val_drivers": val_drivers,
        "val_class_counts": val_df["classname"].value_counts().sort_index().to_dict(),
        "train_class_counts": train_df["classname"].value_counts().sort_index().to_dict(),
        "records": df[["subject", "classname", "label", "img", "rel_path", "fold"]].to_dict(
            orient="records"
        ),
    }

    SPLIT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    CLASS_METADATA_PATH.write_text(json.dumps(class_metadata_dict(), indent=2), encoding="utf-8")

    # Curate sample frames in data/samples/ (one per class from unseen val drivers + unlabeled test frames)
    _curate_samples(val_df, force=force_recreate_samples)
    return manifest


def _curate_samples(val_df: pd.DataFrame, force: bool = False) -> None:
    if SAMPLES_MANIFEST_PATH.exists() and not force:
        return

    samples: list[dict[str, Any]] = []

    # Handle legacy root sample images cleanly by moving them into data/samples/
    legacy_root_samples = ["img_292.jpg", "img_20041.jpg", "img_612.jpg", "img_92068.jpg"]
    for fn in legacy_root_samples:
        src = ROOT_DIR / fn
        dst = SAMPLES_DIR / fn
        if src.exists():
            shutil.move(str(src), str(dst))

    # Pick 1 unseen-validation-driver sample per class c0..c9
    used_files: set[str] = set()
    for cid in CLASS_NAMES:
        cls_rows = val_df[val_df["classname"] == cid].sort_values("img")
        chosen = cls_rows.iloc[len(cls_rows) // 2]
        src_path = ROOT_DIR / chosen["rel_path"]
        sample_name = f"val_{cid}_{chosen['subject']}_{chosen['img']}"
        dst_path = SAMPLES_DIR / sample_name
        shutil.copy2(src_path, dst_path)
        used_files.add(sample_name)
        samples.append(
            {
                "filename": sample_name,
                "source": "unseen_validation_driver",
                "driver_id": chosen["subject"],
                "true_class_id": cid,
                "true_label": ACTIVITY_MAP[cid],
            }
        )

    # Include the unlabeled test images (from root sample jpgs or data/imgs/test)
    for idx, fn in enumerate(["img_612.jpg", "img_92068.jpg"]):
        dst_path = SAMPLES_DIR / fn
        if not dst_path.exists():
            test_src = TEST_IMGS_DIR / fn
            if test_src.exists():
                shutil.copy2(test_src, dst_path)
        if dst_path.exists():
            samples.append(
                {
                    "filename": fn,
                    "source": "unlabeled_test_set",
                    "driver_id": None,
                    "true_class_id": None,
                    "true_label": f"Test Cabin Frame #{idx + 1}",
                }
            )

    # Remove unused root duplicates img_292.jpg / img_20041.jpg if they belonged to train drivers
    for fn in ["img_292.jpg", "img_20041.jpg"]:
        p = SAMPLES_DIR / fn
        if p.exists() and fn not in used_files:
            p.unlink()

    SAMPLES_MANIFEST_PATH.write_text(json.dumps(samples, indent=2), encoding="utf-8")


def load_split_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load deterministic driver-disjoint train and unseen-driver validation DataFrames."""
    if not SPLIT_MANIFEST_PATH.exists():
        prepare_data_and_splits()
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.DataFrame(manifest["records"])
    train_df = df[df["fold"] != manifest["val_fold"]].reset_index(drop=True)
    val_df = df[df["fold"] == manifest["val_fold"]].reset_index(drop=True)
    return train_df, val_df, manifest


def get_train_transforms(img_size: int, aug_level: str = "standard") -> A.Compose:
    """Domain-safe training augmentations. STRICTLY NO HorizontalFlip (left/right classes!)."""
    if aug_level == "strong":
        affine_p, color_p, dropout_p, max_holes, gray_p = 0.85, 0.90, 0.35, 4, 0.18
    else:
        affine_p, color_p, dropout_p, max_holes, gray_p = 0.75, 0.75, 0.30, 3, 0.10

    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.08, 0.08),
                rotate=(-12, 12),
                border_mode=cv2.BORDER_REFLECT_101,
                p=affine_p,
            ),
            A.OneOf(
                [
                    A.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.28, hue=0.06, p=1.0),
                    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=24, val_shift_limit=20, p=1.0),
                ],
                p=color_p,
            ),
            A.ToGray(p=gray_p),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.GaussNoise(std_range=(0.015, 0.05), p=1.0),
                ],
                p=0.20,
            ),
            A.CoarseDropout(
                num_holes_range=(1, max_holes),
                hole_height_range=(max(8, img_size // 20), max(16, img_size // 8)),
                hole_width_range=(max(8, img_size // 20), max(16, img_size // 8)),
                p=dropout_p,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size: int) -> A.Compose:
    """Deterministic validation / inference preprocessing."""
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_tta_tensors(img_rgb: np.ndarray, img_size: int) -> torch.Tensor:
    """Build 4 orientation-preserving TTA views (NO horizontal flip!) as [4, 3, H, W]."""
    h, w = img_rgb.shape[:2]
    norm = A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )

    views: list[torch.Tensor] = []

    # View 1: Full frame
    views.append(norm(image=img_rgb)["image"])

    # View 2: 94% center crop
    cy1, cy2 = int(h * 0.03), int(h * 0.97)
    cx1, cx2 = int(w * 0.03), int(w * 0.97)
    views.append(norm(image=img_rgb[cy1:cy2, cx1:cx2])["image"])

    # View 3: 90% center crop (tighter cabin focus)
    ty1, ty2 = int(h * 0.05), int(h * 0.95)
    tx1, tx2 = int(w * 0.05), int(w * 0.95)
    views.append(norm(image=img_rgb[ty1:ty2, tx1:tx2])["image"])

    # View 4: Slight brightness/contrast lift on full frame for low-light invariance
    bright = cv2.convertScaleAbs(img_rgb, alpha=1.08, beta=6)
    views.append(norm(image=bright)["image"])

    return torch.stack(views, dim=0)


def worker_init_fn(_worker_id: int) -> None:
    """Prevent OpenCV thread oversubscription across DataLoader workers on i7-14650HX."""
    cv2.setNumThreads(0)


class DriverBehaviorDataset(Dataset):
    """PyTorch Dataset for driver distraction images (supports optional soft targets for pseudo-labels)."""

    def __init__(
        self,
        paths: list[str | Path],
        labels: list[int] | None = None,
        soft_targets: np.ndarray | None = None,
        transform: A.Compose | None = None,
    ) -> None:
        self.paths = [Path(p) if Path(p).is_absolute() else ROOT_DIR / p for p in paths]
        self.labels = labels
        self.soft_targets = soft_targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        cv2.setNumThreads(0)
        path = self.paths[idx]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            tensor = self.transform(image=rgb)["image"]
        else:
            tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        item: dict[str, Any] = {"image": tensor, "path": str(path)}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        if self.soft_targets is not None:
            item["soft_target"] = torch.from_numpy(self.soft_targets[idx].astype(np.float32))
        return item


if __name__ == "__main__":
    manifest = prepare_data_and_splits(force_recreate_samples=True)
    print(f"Deduplicated CSV: {manifest['raw_csv_rows']} -> {manifest['deduplicated_rows']} unique rows")
    print(f"Train drivers ({len(manifest['train_drivers'])}): {manifest['train_drivers']} -> {manifest['train_count']} images")
    print(f"Unseen val drivers ({len(manifest['val_drivers'])}): {manifest['val_drivers']} -> {manifest['val_count']} images")
    print("Val class counts:", manifest["val_class_counts"])
