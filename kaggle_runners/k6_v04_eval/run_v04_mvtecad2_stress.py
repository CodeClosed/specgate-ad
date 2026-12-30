"""Head-to-Head Evaluation: SpecGate-AD v0.3 vs SpecGate-AD v0.4 (Single Global Config).

Evaluates all 5 opt-in v0.4 upgrades cleanly against frozen v0.3 on:
  1) MVTec AD 2 (all 7 present test_public categories, K=1 & K=5, 2 seeds)
  2) 10-Condition Illumination & Sensor-Noise Stress Test (8 MVTec AD categories, K=5)
  3) MVTec AD (all 15 categories, K=5, seed=0) — checks logical/layout & overall cleanliness

Works on BOTH Kaggle GPUs and Google Colab Pro Tesla T4 with zero edits.
"""

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm>=0.9.16"])

import numpy as np
import pandas as pd
import torch


def _locate_specgate_ad() -> Path:
    candidates = [
        os.environ.get("SPECGATE_SRC_DIR", ""),
        "/content/specgate_src",
        "/kaggle/input",
        "../src",
        "./src",
    ]
    for raw in candidates:
        if not raw:
            continue
        base = Path(raw)
        if not base.exists():
            continue
        if (base / "specgate_ad" / "__init__.py").exists():
            return base
        for init_file in base.rglob("specgate_ad/__init__.py"):
            return init_file.parent.parent
    work_base = Path(os.environ.get("SPECGATE_WORK_DIR", "/kaggle/working"))
    for raw in candidates[:3]:
        if not raw or not Path(raw).exists():
            continue
        for mp in Path(raw).rglob("model.py"):
            d = mp.parent
            if (d / "spectral.py").exists() and (d / "refinement.py").exists() and (d / "config.py").exists():
                pkg_parent = work_base / "_pkg"
                pkg_dir = pkg_parent / "specgate_ad"
                if pkg_dir.exists():
                    shutil.rmtree(pkg_dir)
                shutil.copytree(d, pkg_dir)
                print(f"[INFO] Assembled specgate_ad package from {d} -> {pkg_dir}", flush=True)
                return pkg_parent
    raise FileNotFoundError("Could not find specgate_ad package")


def _find_mvtec_root() -> Path:
    for raw in [os.environ.get("MVTEC_DIR", ""), "/content/data", "/kaggle/input"]:
        if not raw or not Path(raw).exists():
            continue
        root = Path(raw)
        if (root / "metal_nut" / "train" / "good").exists():
            return root
        for p in root.rglob("metal_nut"):
            if p.is_dir() and (p / "train" / "good").exists():
                return p.parent
    raise FileNotFoundError("MVTec AD dataset not found!")


def _find_ad2_root() -> Path:
    for raw in [os.environ.get("AD2_DIR", ""), "/content/data", "/kaggle/input"]:
        if not raw or not Path(raw).exists():
            continue
        root = Path(raw)
        if (root / "vial" / "train" / "good").exists():
            return root
        for p in root.rglob("vial"):
            if p.is_dir() and (p / "train" / "good").exists():
                return p.parent
    raise FileNotFoundError("MVTec AD 2 dataset not found!")


SRC_ROOT = _locate_specgate_ad()
sys.path.insert(0, str(SRC_ROOT))

from specgate_ad.config import SpecGateConfig
from specgate_ad.corruptions import get_stress_test_suite
from specgate_ad.datasets import (
    MVTEC_AD2_CATEGORIES,
    MVTEC_AD_CATEGORIES,
    discover_mvtec_ad2_category,
    discover_mvtec_category,
    load_binary_mask,
    load_rgb_image,
    numpy_batch_to_torch,
    sample_k_shot,
)
from specgate_ad.metrics import evaluate_all_metrics
from specgate_ad.model import SpecGateAD
from specgate_ad.semantic import SemanticExtractor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
WORK_DIR = Path(os.environ.get("SPECGATE_WORK_DIR", "/kaggle/working"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()

cfg_v03 = SpecGateConfig(device=DEVICE)
cfg_v04 = SpecGateConfig.v04(device=DEVICE)
dino_b = SemanticExtractor(backbone_name=cfg_v03.backbone_name, img_size=448, layers=(5, 8, 11), device=DEVICE)

STRESS_CATS = ["carpet", "tile", "wood", "bottle", "cable", "metal_nut", "pill", "transistor"]


@torch.no_grad()
def run_pair(sup_t: torch.Tensor, qry_t: torch.Tensor, labels, masks_np, dataset_name: str, cat: str, k: int, seed: int, cond: str = "clean", batch_size: int = 16):
    rows = []
    for tag, cfg in [("SpecGate_v03", cfg_v03), ("SpecGate_v04", cfg_v04)]:
        model = SpecGateAD(config=cfg, semantic_extractor=dino_b)
        model.fit(sup_t)
        amaps, iscores = [], []
        for s in range(0, qry_t.shape[0], batch_size):
            out = model.predict(qry_t[s : s + batch_size], out_size=(256, 256))
            amaps.append(out["anomaly_maps"].cpu().numpy())
            iscores.append(out["image_scores"].cpu().numpy())
        amaps_np = np.concatenate(amaps, axis=0)
        iscores_np = np.concatenate(iscores, axis=0)
        m = evaluate_all_metrics(iscores_np, labels, amaps_np, masks_np, eval_size=256)
        rows.append({
            "Dataset": dataset_name,
            "Condition": cond,
            "Method": tag,
            "K": k,
            "Seed": seed,
            "Category": cat,
            **{mk: round(float(mv), 3) for mk, mv in m.items()},
        })
    return rows


# ============================================================
# 1) MVTec AD 2 (all present test_public cats, K=1 & 5, 2 seeds)
# ============================================================
ad2_rows = []
try:
    ad2_root = _find_ad2_root()
    print(f"[INFO] Running MVTec AD 2 from {ad2_root}", flush=True)
    for cat in MVTEC_AD2_CATEGORIES:
        train_paths, test_recs = discover_mvtec_ad2_category(ad2_root, cat)
        if not train_paths or not test_recs:
            print(f"[SKIP] AD2 {cat} absent", flush=True)
            continue
        test_imgs = [load_rgb_image(r.image_path, size=(512, 512)) for r in test_recs]
        test_t = numpy_batch_to_torch(test_imgs)
        labels = [r.is_anomalous for r in test_recs]
        masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_recs]
        for k in (1, 5):
            if len(train_paths) < k:
                continue
            for seed in (0, 1):
                sup_paths = sample_k_shot(train_paths, k, seed)
                sup_imgs = [load_rgb_image(p, size=(512, 512)) for p in sup_paths]
                sup_t = numpy_batch_to_torch(sup_imgs)
                ad2_rows.extend(run_pair(sup_t, test_t, labels, masks, "MVTec_AD_2", cat, k, seed))
        pd.DataFrame(ad2_rows).to_csv(WORK_DIR / "v04_vs_v03_mvtecad2.csv", index=False)
        print(f"[AD2] Finished {cat} ({time.time() - t0:.0f}s)", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ad2_df = pd.DataFrame(ad2_rows)
    ad2_df.to_csv(WORK_DIR / "v04_vs_v03_mvtecad2.csv", index=False)
except Exception as e:
    print(f"[WARN] AD2 block skipped/failed: {e}", flush=True)
    ad2_df = pd.DataFrame()

# ============================================================
# 2) MVTec AD K=5 (15 cats, seed=0) + 10-Cond Stress Test (8 cats)
# ============================================================
mvtec_root = _find_mvtec_root()
print(f"[INFO] Running MVTec AD + 10-Cond Stress from {mvtec_root}", flush=True)
suite = get_stress_test_suite()
mvtec_rows = []
stress_rows = []

for cat in MVTEC_AD_CATEGORIES:
    train_paths, test_recs = discover_mvtec_category(mvtec_root, cat)
    if not train_paths or not test_recs or len(train_paths) < 5:
        continue
    sup_paths = sample_k_shot(train_paths, 5, 0)
    sup_imgs = [load_rgb_image(p, size=(512, 512)) for p in sup_paths]
    sup_t = numpy_batch_to_torch(sup_imgs)
    test_imgs_hwc = [load_rgb_image(r.image_path, size=(512, 512)) for r in test_recs]
    labels = [r.is_anomalous for r in test_recs]
    masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_recs]

    clean_t = numpy_batch_to_torch(test_imgs_hwc)
    mvtec_rows.extend(run_pair(sup_t, clean_t, labels, masks, "MVTec_AD", cat, 5, 0))
    pd.DataFrame(mvtec_rows).to_csv(WORK_DIR / "v04_vs_v03_mvtec_k5.csv", index=False)

    if cat in STRESS_CATS:
        for cond_name, fn in suite.items():
            corrupted = [fn(img, idx) for idx, img in enumerate(test_imgs_hwc)]
            q_t = numpy_batch_to_torch(corrupted)
            stress_rows.extend(run_pair(sup_t, q_t, labels, masks, "Stress_MVTec", cat, 5, 0, cond=cond_name))
        pd.DataFrame(stress_rows).to_csv(WORK_DIR / "v04_vs_v03_stress.csv", index=False)
    print(f"[MVTEC] Finished {cat} ({time.time() - t0:.0f}s)", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

mvtec_df = pd.DataFrame(mvtec_rows)
stress_df = pd.DataFrame(stress_rows)
mvtec_df.to_csv(WORK_DIR / "v04_vs_v03_mvtec_k5.csv", index=False)
stress_df.to_csv(WORK_DIR / "v04_vs_v03_stress.csv", index=False)

# ============================================================
# Summary JSON & Printed Tables
# ============================================================
summary = {"elapsed_sec": round(time.time() - t0, 1)}
if not ad2_df.empty:
    summary["mvtecad2_means"] = ad2_df.groupby(["K", "Method"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2).reset_index().to_dict("records")
    vj = ad2_df[ad2_df["Category"].isin(["vial", "fruit_jelly"])].groupby(["K", "Method"])[["AUPRO@0.05", "Boundary-F1"]].mean().round(2).reset_index()
    summary["vial_fruit_jelly"] = vj.to_dict("records")
    print("\n=== MVTEC AD 2 MEAN ===\n", ad2_df.groupby(["K", "Method"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2))
    print("\n=== VIAL + FRUIT_JELLY ===\n", vj)

if not mvtec_df.empty:
    summary["mvtec_k5_means"] = mvtec_df.groupby("Method")[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2).reset_index().to_dict("records")
    print("\n=== MVTEC AD K=5 (15 cats, seed 0) ===\n", mvtec_df.groupby("Method")[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2))

if not stress_df.empty:
    summary["stress_aupro05"] = stress_df.pivot_table(index="Condition", columns="Method", values="AUPRO@0.05", aggfunc="mean").round(2).reset_index().to_dict("records")
    summary["stress_iauroc"] = stress_df.pivot_table(index="Condition", columns="Method", values="I-AUROC", aggfunc="mean").round(2).reset_index().to_dict("records")
    print("\n=== STRESS TEST AUPRO@0.05 ===\n", stress_df.pivot_table(index="Condition", columns="Method", values="AUPRO@0.05", aggfunc="mean").round(2))
    print("\n=== STRESS TEST I-AUROC ===\n", stress_df.pivot_table(index="Condition", columns="Method", values="I-AUROC", aggfunc="mean").round(2))

(WORK_DIR / "v04_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\n[DONE] Total elapsed: {time.time() - t0:.1f}s")
