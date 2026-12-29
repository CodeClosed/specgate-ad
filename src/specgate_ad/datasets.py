"""Unified dataset loaders and deterministic K-shot split utilities.

Supports:
  - MVTec AD (15 categories)
  - VisA (12 categories, both MVTec-converted and official split_csv/1cls.csv layouts)
  - MVTec AD 2 (8 categories, public test split & illumination-shifted splits)
"""

import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

MVTEC_AD_CATEGORIES = [
    "carpet", "grid", "leather", "tile", "wood",  # 5 textures
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",  # 10 objects
]

MVTEC_TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}

VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]

MVTEC_AD2_CATEGORIES = [
    "can", "fabric", "fruit_jelly", "rice",
    "sheet_metal", "vial", "wall_plugs", "walnuts",
]


@dataclass
class SampleRecord:
    image_path: str
    mask_path: Optional[str]
    is_anomalous: int  # 0 = normal, 1 = anomalous
    defect_type: str


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    files = [
        p for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return files


def find_dataset_root(candidates: List[str]) -> Optional[Path]:
    """Search common Kaggle & local candidate paths and return the first existing directory."""
    for c in candidates:
        p = Path(c)
        if p.exists() and p.is_dir():
            return p
    return None


def discover_mvtec_category(root: Path, category: str) -> Tuple[List[str], List[SampleRecord]]:
    """Discover train/good images and test records for one MVTec AD category."""
    cat_dir = root / category
    train_good = [str(p) for p in _list_images(cat_dir / "train" / "good")]
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"

    test_records: List[SampleRecord] = []
    if not test_dir.exists():
        return train_good, test_records

    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect_name = defect_dir.name
        is_anom = 0 if defect_name == "good" else 1
        for img_path in _list_images(defect_dir):
            mask_path: Optional[str] = None
            if is_anom:
                # Standard MVTec AD naming: <stem>_mask.png (fallback to <stem>.png)
                cand1 = gt_dir / defect_name / f"{img_path.stem}_mask.png"
                cand2 = gt_dir / defect_name / f"{img_path.stem}.png"
                if cand1.exists():
                    mask_path = str(cand1)
                elif cand2.exists():
                    mask_path = str(cand2)
            test_records.append(
                SampleRecord(
                    image_path=str(img_path),
                    mask_path=mask_path,
                    is_anomalous=is_anom,
                    defect_type=defect_name,
                )
            )
    return train_good, test_records


def discover_visa_category(root: Path, category: str) -> Tuple[List[str], List[SampleRecord]]:
    """Discover train/good and test records for one VisA category.

    Handles both:
      1) MVTec-converted VisA directory layout (train/good, test/..., ground_truth/...)
      2) Official VisA layout with split_csv/1cls.csv
    """
    # Check MVTec-style converted layout first
    if (root / category / "train" / "good").exists():
        return discover_mvtec_category(root, category)

    csv_path = root / "split_csv" / "1cls.csv"
    if csv_path.exists():
        train_good: List[str] = []
        test_records: List[SampleRecord] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["object"] != category:
                    continue
                img_full = str(root / row["image"])
                if row["split"] == "train" and row["label"] == "normal":
                    train_good.append(img_full)
                elif row["split"] == "test":
                    is_anom = 0 if row["label"] == "normal" else 1
                    mask_rel = row.get("mask", "").strip()
                    mask_full = str(root / mask_rel) if (is_anom and mask_rel) else None
                    test_records.append(
                        SampleRecord(
                            image_path=img_full,
                            mask_path=mask_full,
                            is_anomalous=is_anom,
                            defect_type="good" if not is_anom else "anomaly",
                        )
                    )
        return sorted(train_good), test_records

    # Fallback: official VisA Data/Images/{Normal,Anomaly} + Data/Masks/Anomaly layout
    data_dir = root / category / "Data"
    normal_imgs = _list_images(data_dir / "Images" / "Normal")
    anom_imgs = _list_images(data_dir / "Images" / "Anomaly")
    mask_dir = data_dir / "Masks" / "Anomaly"
    if not normal_imgs:
        raise FileNotFoundError(f"Could not locate VisA category '{category}' under {root}")

    # Standard 90/10 normal split (matches VisA 1cls protocol)
    n_test_norm = max(10, int(round(0.1 * len(normal_imgs))))
    train_good = [str(p) for p in normal_imgs[:-n_test_norm]]
    test_records = [
        SampleRecord(image_path=str(p), mask_path=None, is_anomalous=0, defect_type="good")
        for p in normal_imgs[-n_test_norm:]
    ]
    for p in anom_imgs:
        mask_cand = mask_dir / f"{p.stem}.png"
        test_records.append(
            SampleRecord(
                image_path=str(p),
                mask_path=str(mask_cand) if mask_cand.exists() else None,
                is_anomalous=1,
                defect_type="anomaly",
            )
        )
    return train_good, test_records


def discover_mvtec_ad2_category(
    root: Path,
    category: str,
    split_name: str = "test_public",
) -> Tuple[List[str], List[SampleRecord]]:
    """Discover train/good and test_public (or lighting-shift) records for MVTec AD 2."""
    cat_dir = root / category
    train_good = [str(p) for p in _list_images(cat_dir / "train" / "good")]

    test_dir = cat_dir / split_name
    if not test_dir.exists():
        test_dir = cat_dir / "test"
    gt_dir = test_dir / "ground_truth"
    if not gt_dir.exists():
        gt_dir = cat_dir / "ground_truth"

    test_records: List[SampleRecord] = []
    if not test_dir.exists():
        return train_good, test_records

    for sub in sorted(p for p in test_dir.iterdir() if p.is_dir() and p.name != "ground_truth"):
        is_anom = 0 if sub.name == "good" else 1
        for img_path in _list_images(sub):
            mask_path: Optional[str] = None
            if is_anom:
                for cand in (
                    gt_dir / sub.name / f"{img_path.stem}_mask.png",
                    gt_dir / sub.name / f"{img_path.stem}.png",
                    gt_dir / f"{img_path.stem}_mask.png",
                    gt_dir / f"{img_path.stem}.png",
                ):
                    if cand.exists():
                        mask_path = str(cand)
                        break
            test_records.append(
                SampleRecord(
                    image_path=str(img_path),
                    mask_path=mask_path,
                    is_anomalous=is_anom,
                    defect_type=sub.name,
                )
            )
    return train_good, test_records


def sample_k_shot(train_good_paths: List[str], k: int, seed: int = 0) -> List[str]:
    """Deterministically sample K normal reference images."""
    if len(train_good_paths) < k:
        raise ValueError(f"Requested K={k} shots, but only {len(train_good_paths)} images available.")
    rng = random.Random(seed)
    return sorted(rng.sample(sorted(train_good_paths), k))


def build_and_save_kshot_splits(
    dataset_root: Path,
    dataset_name: str,
    categories: List[str],
    k_values: Tuple[int, ...] = (1, 2, 5),
    seeds: Tuple[int, ...] = (0, 1, 2),
    save_path: Optional[Path] = None,
) -> Dict:
    """Create deterministic K-shot splits shared across all baselines and ablations."""
    discover_fn = {
        "mvtec_ad": discover_mvtec_category,
        "visa": discover_visa_category,
        "mvtec_ad2": discover_mvtec_ad2_category,
    }[dataset_name]

    splits: Dict = {"dataset": dataset_name, "root": str(dataset_root), "categories": {}}
    for cat in categories:
        train_good, _ = discover_fn(dataset_root, cat)
        if not train_good:
            continue
        cat_splits: Dict = {}
        for k in k_values:
            if len(train_good) < k:
                continue
            cat_splits[str(k)] = {
                str(s): [os.path.relpath(p, dataset_root) for p in sample_k_shot(train_good, k, s)]
                for s in seeds
            }
        splits["categories"][cat] = cat_splits

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)
    return splits


def load_rgb_image(path: str, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Load RGB image as float32 numpy array in [0, 1] with shape (H, W, 3)."""
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_binary_mask(
    mask_path: Optional[str],
    size: Tuple[int, int],
) -> np.ndarray:
    """Load binary ground-truth mask as uint8 numpy array in {0, 1} with shape (H, W)."""
    if mask_path is None or not os.path.exists(mask_path):
        return np.zeros(size, dtype=np.uint8)
    mask = Image.open(mask_path).convert("L")
    mask = mask.resize((size[1], size[0]), Image.NEAREST)
    arr = np.asarray(mask, dtype=np.uint8)
    return (arr > 0).astype(np.uint8)


def numpy_batch_to_torch(images_hwc: List[np.ndarray]):
    """Convert list of (H, W, 3) float32 numpy arrays in [0, 1] to torch Tensor (B, 3, H, W)."""
    import torch

    stacked = np.stack(images_hwc, axis=0)  # (B, H, W, 3)
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous().float()
