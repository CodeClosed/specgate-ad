"""Kaggle GPU Kernel 1: Full MVTec AD Benchmark, V0->V5 Ablation, Sensitivity, Efficiency & Paper Figures."""

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Ensure timm >= 0.9.16 is available
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm>=0.9.16"])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Robustly locate specgate_ad package from Colab env, Kaggle dataset, or local src
def _locate_specgate_ad() -> Path:
    import shutil
    candidates = [
        os.environ.get("SPECGATE_SRC_DIR", ""),
        "/content/_pkg_v4",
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
    # Fallback: Kaggle stripped the single top-level directory inside specgate_ad.zip
    work_base = Path(os.environ.get("SPECGATE_WORK_DIR", "/kaggle/working"))
    for raw in candidates[:3]:
        if not raw or not Path(raw).exists():
            continue
        for mp in Path(raw).rglob("model.py"):
            d = mp.parent
            if (d / "spectral.py").exists() and (d / "refinement.py").exists() and (d / "baselines.py").exists():
                pkg_parent = work_base / "_pkg"
                pkg_dir = pkg_parent / "specgate_ad"
                if pkg_dir.exists():
                    shutil.rmtree(pkg_dir)
                shutil.copytree(d, pkg_dir)
                print(f"[INFO] Assembled specgate_ad package from {d} -> {pkg_dir}", flush=True)
                return pkg_parent
    raise FileNotFoundError("Could not find specgate_ad package in env/Colab/Kaggle paths")


def _find_mvtec_root() -> Path:
    roots = [
        Path(p)
        for p in [os.environ.get("SPECGATE_DATA_DIR", ""), "/content/data", "/kaggle/input"]
        if p and Path(p).exists()
    ]
    for root in roots:
        if (root / "metal_nut" / "train" / "good").exists():
            return root
        for cand in [root / "mvtec-ad", root / "mvtec-ad" / "mvtec_anomaly_detection"]:
            if (cand / "metal_nut" / "train" / "good").exists():
                return cand
        for p in root.rglob("metal_nut"):
            if p.is_dir() and (p / "train" / "good").exists():
                return p.parent
    raise FileNotFoundError("MVTec AD dataset not found!")

SRC_ROOT = _locate_specgate_ad()
sys.path.insert(0, str(SRC_ROOT))
print(f"[INFO] Loaded specgate_ad from: {SRC_ROOT}", flush=True)

from specgate_ad.baselines import (
    PaDiMBaseline,
    PatchCoreBaseline,
    _WideResNetFeatureExtractor,
    make_anomaly_dino,
    make_naive_wavelet_dino,
)
from specgate_ad.config import SUBBAND_NAMES, SpecGateConfig
from specgate_ad.corruptions import get_stress_test_suite
from specgate_ad.datasets import (
    MVTEC_AD_CATEGORIES,
    build_and_save_kshot_splits,
    discover_mvtec_category,
    find_dataset_root,
    load_binary_mask,
    load_rgb_image,
    numpy_batch_to_torch,
)
from specgate_ad.metrics import evaluate_all_metrics
from specgate_ad.model import SpecGateAD
from specgate_ad.semantic import SemanticExtractor
from specgate_ad.spectral import SpectralExtractor, multi_scale_retinex
from specgate_ad.visualization import (
    plot_efficiency_pareto,
    plot_qualitative_comparison_grid,
    plot_variance_gate_comparison,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert torch.cuda.is_available(), "Refusing silent CPU fallback!"
WORK_DIR = Path(os.environ.get("SPECGATE_WORK_DIR", "/kaggle/working"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = WORK_DIR / "paper_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Device: {DEVICE} | CUDA name: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}", flush=True)

MVTEC_ROOT = _find_mvtec_root()
assert MVTEC_ROOT is not None, "MVTec AD dataset not found!"
print(f"[INFO] MVTec AD root: {MVTEC_ROOT}", flush=True)

# 1. Deterministic splits
SPLITS_PATH = WORK_DIR / "splits_mvtec.json"
splits = build_and_save_kshot_splits(
    dataset_root=MVTEC_ROOT,
    dataset_name="mvtec_ad",
    categories=MVTEC_AD_CATEGORIES,
    k_values=(1, 2, 5),
    seeds=(0, 1, 2),
    save_path=SPLITS_PATH,
)

# 2. Shared frozen backbones
wrn_ext = _WideResNetFeatureExtractor(img_size=256, device=DEVICE)
dino_b = SemanticExtractor(
    backbone_name="vit_base_patch14_dinov2.lvd142m",
    img_size=448,
    layers=(5, 8, 11),
    device=DEVICE,
)
spec_retinex_ext = SpectralExtractor(spectral_size=512, grid_size=32, use_retinex=True).to(DEVICE)
spec_raw_ext = SpectralExtractor(spectral_size=512, grid_size=32, use_retinex=False).to(DEVICE)


@torch.no_grad()
def extract_cached_features(image_paths, sem_ext, spec_ret_ext, spec_raw_ext, batch_size=16):
    """Extract DINOv2 + Retinex-Spectral + Raw-Spectral features ONCE per category (stored in CPU FP16/FP32)."""
    sem_list = []
    ret_grids = {b: [] for b in SUBBAND_NAMES}
    raw_grids = {b: [] for b in SUBBAND_NAMES}
    ret_refl, raw_refl = [], []
    ret_l1 = {b: [] for b in ("LH1", "HL1", "HH1")}
    raw_l1 = {b: [] for b in ("LH1", "HL1", "HH1")}

    for start in range(0, len(image_paths), batch_size):
        b_paths = image_paths[start : start + batch_size]
        imgs_t = numpy_batch_to_torch([load_rgb_image(p, size=(512, 512)) for p in b_paths]).to(DEVICE)

        sem_list.append(sem_ext(imgs_t).half().cpu())

        out_r = spec_ret_ext(imgs_t)
        for b in SUBBAND_NAMES:
            ret_grids[b].append(out_r["subband_grids"][b].cpu())
        ret_refl.append(out_r["reflectance"].half().cpu())
        for b in ("LH1", "HL1", "HH1"):
            ret_l1[b].append(out_r["level1_details"][b].half().cpu())

        if spec_raw_ext is not None:
            out_w = spec_raw_ext(imgs_t)
            for b in SUBBAND_NAMES:
                raw_grids[b].append(out_w["subband_grids"][b].cpu())
            raw_refl.append(out_w["reflectance"].half().cpu())
            for b in ("LH1", "HL1", "HH1"):
                raw_l1[b].append(out_w["level1_details"][b].half().cpu())

    res = {
        "sem": torch.cat(sem_list, dim=0),
        "spec_retinex": {
            "subband_grids": {b: torch.cat(ret_grids[b], dim=0) for b in SUBBAND_NAMES},
            "reflectance": torch.cat(ret_refl, dim=0),
            "level1_details": {b: torch.cat(ret_l1[b], dim=0) for b in ("LH1", "HL1", "HH1")},
        },
    }
    if spec_raw_ext is not None:
        res["spec_raw"] = {
            "subband_grids": {b: torch.cat(raw_grids[b], dim=0) for b in SUBBAND_NAMES},
            "reflectance": torch.cat(raw_refl, dim=0),
            "level1_details": {b: torch.cat(raw_l1[b], dim=0) for b in ("LH1", "HL1", "HH1")},
        }
    return res


def _slice_spec(spec_dict, idx_tensor):
    return {
        "subband_grids": {b: spec_dict["subband_grids"][b][idx_tensor] for b in SUBBAND_NAMES},
        "reflectance": spec_dict["reflectance"][idx_tensor],
        "level1_details": {b: spec_dict["level1_details"][b][idx_tensor] for b in ("LH1", "HL1", "HH1")},
    }


def eval_specgate_cached(model, sup_sem, sup_spec, test_sem, test_spec, labels, masks, batch_size=16, eval_size=256):
    model.fit_features(sup_sem, sup_spec if model.cfg.use_spectral else None)
    all_scores, all_maps = [], []
    n_test = test_sem.shape[0]
    for start in range(0, n_test, batch_size):
        end = min(n_test, start + batch_size)
        idx = torch.arange(start, end)
        out = model.predict_features(test_sem[idx], _slice_spec(test_spec, idx), out_size=(eval_size, eval_size))
        all_scores.extend(out["image_scores"].cpu().numpy().tolist())
        all_maps.extend(list(out["anomaly_maps"].cpu().numpy()))
    m = evaluate_all_metrics(all_scores, labels, all_maps, masks, eval_size=eval_size)
    m["Mem_MB"] = round(model.memory_footprint_mb(), 2)
    return m


def eval_cnn_baseline(model, sup_imgs_t, test_imgs_list, labels, masks, batch_size=16, eval_size=256):
    model.fit(sup_imgs_t)
    all_scores, all_maps = [], []
    for start in range(0, len(test_imgs_list), batch_size):
        bt = numpy_batch_to_torch(test_imgs_list[start : start + batch_size])
        out = model.predict(bt, out_size=(eval_size, eval_size))
        all_scores.extend(out["image_scores"].cpu().numpy().tolist())
        all_maps.extend(list(out["anomaly_maps"].cpu().numpy()))
    m = evaluate_all_metrics(all_scores, labels, all_maps, masks, eval_size=eval_size)
    m["Mem_MB"] = round(model.memory_footprint_mb(), 2)
    return m


# 3. Full 15-Category MVTec AD Benchmark (PaDiM, PatchCore, V0..V5)
K_VALUES = (1, 2, 5)
SEEDS = (0, 1, 2)
variants = SpecGateConfig.ablation_variants(device=DEVICE)

all_rows = []
saved_gates = {}
t_start = time.time()

for cat_idx, cat in enumerate(MVTEC_AD_CATEGORIES, start=1):
    t_cat = time.time()
    _, test_records = discover_mvtec_category(MVTEC_ROOT, cat)
    test_paths = [r.image_path for r in test_records]
    test_labels = [r.is_anomalous for r in test_records]
    test_masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_records]

    # Gather union of all unique support image paths across K & seeds (<= 15 unique images!)
    unique_sup = sorted({
        str(MVTEC_ROOT / rel)
        for k in K_VALUES
        for s in SEEDS
        for rel in splits["categories"][cat][str(k)][str(s)]
    })
    sup_idx_map = {p: i for i, p in enumerate(unique_sup)}

    # Extract features ONCE for support union + test set
    sup_cache = extract_cached_features(unique_sup, dino_b, spec_retinex_ext, spec_raw_ext)
    test_cache = extract_cached_features(test_paths, dino_b, spec_retinex_ext, spec_raw_ext)

    # Preload RGB numpy arrays once for PaDiM & PatchCore
    sup_rgb_cache = {p: load_rgb_image(p, size=(256, 256)) for p in unique_sup}
    test_rgb_256 = [load_rgb_image(p, size=(256, 256)) for p in test_paths]

    for k in K_VALUES:
        for seed in SEEDS:
            sup_paths = [str(MVTEC_ROOT / rel) for rel in splits["categories"][cat][str(k)][str(seed)]]
            sup_idx = torch.tensor([sup_idx_map[p] for p in sup_paths], dtype=torch.long)

            # CNN Baselines: PaDiM & PatchCore
            sup_t_256 = numpy_batch_to_torch([sup_rgb_cache[p] for p in sup_paths])
            for m_name, model in [
                ("PaDiM", PaDiMBaseline(seed=seed, device=DEVICE, extractor=wrn_ext)),
                ("PatchCore", PatchCoreBaseline(device=DEVICE, extractor=wrn_ext)),
            ]:
                m = eval_cnn_baseline(model, sup_t_256, test_rgb_256, test_labels, test_masks)
                all_rows.append({"Method": m_name, "K": k, "Seed": seed, "Category": cat, **m})

            # V0..V5 (V0=AnomalyDINO, V1=NaiveWavelet, V5=SpecGate-AD Full)
            for v_name, v_cfg in variants.items():
                spec_key = "spec_retinex" if v_cfg.use_retinex else "spec_raw"
                model = SpecGateAD(v_cfg, semantic_extractor=dino_b)
                m = eval_specgate_cached(
                    model,
                    sup_cache["sem"][sup_idx],
                    _slice_spec(sup_cache[spec_key], sup_idx),
                    test_cache["sem"],
                    test_cache[spec_key],
                    test_labels,
                    test_masks,
                )
                if v_name == "V5_SpecGateAD_Full" and k == 5 and seed == 0:
                    saved_gates[cat] = model.gate_weights
                all_rows.append({"Method": v_name, "K": k, "Seed": seed, "Category": cat, **m})

    del sup_cache, test_cache, sup_rgb_cache, test_rgb_256
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[{cat_idx:2d}/15] Finished {cat:11s} in {time.time() - t_cat:.1f}s (total {time.time() - t_start:.1f}s)", flush=True)

df_all = pd.DataFrame(all_rows)
df_all.to_csv(WORK_DIR / "mvtec_full_results.csv", index=False)

# Save cleanly split CSVs matching Notebooks 2, 3, 4
rename_map = {
    "V0_AnomalyDINO": "AnomalyDINO",
    "V1_Plus_NaiveWavelet": "NaiveWavelet-DINO",
    "V5_SpecGateAD_Full": "SpecGate-AD",
}
df_base = df_all[df_all["Method"].isin(["PaDiM", "PatchCore", "V0_AnomalyDINO", "V1_Plus_NaiveWavelet"])].copy()
df_base["Method"] = df_base["Method"].replace(rename_map)
df_base.to_csv(WORK_DIR / "baselines_mvtec.csv", index=False)

df_sg = df_all[df_all["Method"] == "V5_SpecGateAD_Full"].copy()
df_sg["Method"] = "SpecGate-AD"
df_sg.to_csv(WORK_DIR / "specgate_mvtec.csv", index=False)

df_abl = df_all[df_all["Method"].str.startswith("V")].copy().rename(columns={"Method": "Variant"})
df_abl.to_csv(WORK_DIR / "ablation_mvtec.csv", index=False)

with open(WORK_DIR / "gate_weights_mvtec.json", "w") as f:
    json.dump(saved_gates, f, indent=2)

print("\n=== MVTEC AD HEAD-TO-HEAD SUMMARY (MEAN OVER 15 CATEGORIES x 3 SEEDS) ===", flush=True)
df_h2h = pd.concat([df_base, df_sg], ignore_index=True)
print(df_h2h.groupby(["K", "Method"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1", "Mem_MB"]].mean().round(2).to_string(), flush=True)

print("\n=== PROGRESSIVE ABLATION (V0 -> V5) ===", flush=True)
print(df_abl.groupby(["K", "Variant"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2).to_string(), flush=True)

# 4. Sensitivity Sweeps + Efficiency Profiling (Dev Subset: carpet, metal_nut, pill, transistor)
print("\n[INFO] Running Sensitivity Sweeps & Efficiency Profiling...", flush=True)
DEV_CATS = ["carpet", "metal_nut", "pill", "transistor"]
sens_rows = []
dino_s = SemanticExtractor(backbone_name="vit_small_patch14_dinov2.lvd142m", img_size=448, layers=(3, 7, 11), device=DEVICE)

for cat in DEV_CATS:
    _, test_records = discover_mvtec_category(MVTEC_ROOT, cat)
    test_paths = [r.image_path for r in test_records]
    test_labels = [r.is_anomalous for r in test_records]
    test_masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_records]
    sup_paths = [str(MVTEC_ROOT / rel) for rel in splits["categories"][cat]["5"]["0"]]

    sup_c = extract_cached_features(sup_paths, dino_b, spec_retinex_ext, None)
    tst_c = extract_cached_features(test_paths, dino_b, spec_retinex_ext, None)

    for tau in [0.5, 1.0, 2.0, 4.0, 8.0]:
        m = eval_specgate_cached(
            SpecGateAD(SpecGateConfig(gate_temperature=tau, device=DEVICE), semantic_extractor=dino_b),
            sup_c["sem"], sup_c["spec_retinex"], tst_c["sem"], tst_c["spec_retinex"], test_labels, test_masks,
        )
        sens_rows.append({"Sweep": "tau", "Value": str(tau), "Category": cat, **m})

    for alpha in [0.0, 0.3, 0.5, 0.6, 0.75, 0.85, 1.0]:
        m = eval_specgate_cached(
            SpecGateAD(SpecGateConfig(fusion_alpha=alpha, device=DEVICE), semantic_extractor=dino_b),
            sup_c["sem"], sup_c["spec_retinex"], tst_c["sem"], tst_c["spec_retinex"], test_labels, test_masks,
        )
        sens_rows.append({"Sweep": "alpha", "Value": str(alpha), "Category": cat, **m})

    # ViT-S/14 lightweight comparison
    sup_cs = extract_cached_features(sup_paths, dino_s, spec_retinex_ext, None)
    tst_cs = extract_cached_features(test_paths, dino_s, spec_retinex_ext, None)
    for b_name, ext, sc, tc in [("ViT-S/14", dino_s, sup_cs, tst_cs), ("ViT-B/14", dino_b, sup_c, tst_c)]:
        m = eval_specgate_cached(
            SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=ext),
            sc["sem"], sc["spec_retinex"], tc["sem"], tc["spec_retinex"], test_labels, test_masks,
        )
        sens_rows.append({"Sweep": "backbone", "Value": b_name, "Category": cat, **m})

    del sup_c, tst_c, sup_cs, tst_cs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv(WORK_DIR / "sensitivity_results.csv", index=False)
print(df_sens.groupby(["Sweep", "Value"])[["I-AUROC", "P-AUROC", "AUPRO@0.05", "Boundary-F1", "Mem_MB"]].mean().round(2).to_string(), flush=True)

# 5. Latency & Memory Efficiency Table (5-shot on metal_nut)
sup_paths = [str(MVTEC_ROOT / rel) for rel in splits["categories"]["metal_nut"]["5"]["0"]]
sup_512 = numpy_batch_to_torch([load_rgb_image(p, size=(512, 512)) for p in sup_paths])
sample_512 = sup_512[:1]

eff_rows = []
for name, model in [
    ("PatchCore", PatchCoreBaseline(device=DEVICE, extractor=wrn_ext).fit(sup_512)),
    ("AnomalyDINO", make_anomaly_dino(semantic_extractor=dino_b, device=DEVICE).fit(sup_512)),
    ("SpecGate-AD (ViT-S/14)", SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=dino_s).fit(sup_512)),
    ("SpecGate-AD (ViT-B/14)", SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=dino_b).fit(sup_512)),
]:
    lat = round(model.benchmark_latency_ms(sample_512, warmup=5, runs=30), 2)
    mem = round(model.memory_footprint_mb(), 2)
    eff_rows.append({"Method": name, "Latency_ms": lat, "FPS": round(1000.0 / lat, 1), "Mem_MB": mem})

df_eff = pd.DataFrame(eff_rows)
df_eff.to_csv(WORK_DIR / "efficiency_results.csv", index=False)
print("\n=== EFFICIENCY PROFILE (5-SHOT, KAGGLE GPU) ===", flush=True)
print(df_eff.to_string(index=False), flush=True)

# 6. Paper Figures (300 DPI): Variance Gates, Qualitative Grid, Efficiency Pareto
print("\n[INFO] Generating 300 DPI Paper Figures...", flush=True)
selected_gates = {k: saved_gates[k] for k in ["metal_nut", "pill", "carpet", "leather"] if k in saved_gates}
plot_variance_gate_comparison(selected_gates, save_path=FIG_DIR / "fig2_variance_gates.png", dpi=300)
plt.close("all")

suite = get_stress_test_suite()
showcase_specs = [
    ("metal_nut", "clean", "metal_nut\n(scratch)"),
    ("pill", "illum_gradient", "pill\n(lighting gradient)"),
    ("carpet", "gauss_20", "carpet\n(Gaussian σ=20)"),
    ("transistor", "clean", "transistor\n(structural)"),
]
grid_rows = []
for cat, corr_key, title in showcase_specs:
    _, test_recs = discover_mvtec_category(MVTEC_ROOT, cat)
    sup_p = [str(MVTEC_ROOT / rel) for rel in splits["categories"][cat]["5"]["0"]]
    sup_t = numpy_batch_to_torch([load_rgb_image(p, size=(512, 512)) for p in sup_p])
    rec = next(r for r in test_recs if r.is_anomalous == 1)
    img_np = suite[corr_key](load_rgb_image(rec.image_path, size=(512, 512)), 0)
    mask_np = load_binary_mask(rec.mask_path, size=(512, 512))
    q_t = numpy_batch_to_torch([img_np])
    models = {
        "PatchCore": PatchCoreBaseline(device=DEVICE, extractor=wrn_ext).fit(sup_t),
        "AnomalyDINO": make_anomaly_dino(semantic_extractor=dino_b, device=DEVICE).fit(sup_t),
        "NaiveWavelet": make_naive_wavelet_dino(semantic_extractor=dino_b, device=DEVICE).fit(sup_t),
        "SpecGate-AD": SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=dino_b).fit(sup_t),
    }
    maps = {name: m.predict(q_t, out_size=(512, 512))["anomaly_maps"][0].cpu().numpy() for name, m in models.items()}
    grid_rows.append({"title": title, "image": img_np, "mask": mask_np, "maps": maps})

plot_qualitative_comparison_grid(grid_rows, save_path=FIG_DIR / "fig1_qualitative_grid.png", dpi=300)
plt.close("all")

# Efficiency Pareto using 5-shot AUPRO@0.05
k5_scores = df_h2h[df_h2h["K"] == 5].groupby("Method")["AUPRO@0.05"].mean().to_dict()
vits_score = float(df_sens[(df_sens["Sweep"] == "backbone") & (df_sens["Value"] == "ViT-S/14")]["AUPRO@0.05"].mean())
pareto_scores = [
    k5_scores.get("PatchCore", 0.0),
    k5_scores.get("AnomalyDINO", 0.0),
    vits_score,
    k5_scores.get("SpecGate-AD", 0.0),
]
plot_efficiency_pareto(
    df_eff["Method"].tolist(),
    df_eff["Latency_ms"].tolist(),
    pareto_scores,
    df_eff["Mem_MB"].tolist(),
    save_path=FIG_DIR / "fig4_efficiency_pareto.png",
    dpi=300,
)
plt.close("all")
print(f"[DONE] Kernel 1 completed in {(time.time() - t_start)/60.0:.1f} min!", flush=True)
