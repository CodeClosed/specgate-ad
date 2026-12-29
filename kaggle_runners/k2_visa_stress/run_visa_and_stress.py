"""Kaggle GPU Kernel 2: VisA Benchmark (12 categories) + 10-Condition Illumination & Noise Stress Test."""

import gc
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm>=0.9.16"])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch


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
    raise FileNotFoundError("Could not find specgate_ad package")


def _find_root_by_marker(marker_rel: str, label: str) -> Path:
    marker_parts = Path(marker_rel).parts
    roots = [
        Path(p)
        for p in [os.environ.get("SPECGATE_DATA_DIR", ""), "/content/data", "/kaggle/input"]
        if p and Path(p).exists()
    ]
    for root in roots:
        if (root / marker_rel).exists():
            return root
        for p in root.rglob(marker_parts[0]):
            if p.is_dir() and (p.parent / marker_rel).exists():
                return p.parent
    raise FileNotFoundError(f"{label} dataset not found!")


SRC_ROOT = _locate_specgate_ad()
sys.path.insert(0, str(SRC_ROOT))

from specgate_ad.baselines import (
    PatchCoreBaseline,
    _WideResNetFeatureExtractor,
    make_anomaly_dino,
    make_naive_wavelet_dino,
)
from specgate_ad.config import SUBBAND_NAMES, SpecGateConfig
from specgate_ad.corruptions import get_stress_test_suite
from specgate_ad.datasets import (
    MVTEC_AD_CATEGORIES,
    VISA_CATEGORIES,
    build_and_save_kshot_splits,
    discover_mvtec_category,
    discover_visa_category,
    find_dataset_root,
    load_binary_mask,
    load_rgb_image,
    numpy_batch_to_torch,
)
from specgate_ad.metrics import evaluate_all_metrics
from specgate_ad.model import SpecGateAD
from specgate_ad.semantic import SemanticExtractor
from specgate_ad.spectral import SpectralExtractor
from specgate_ad.visualization import plot_robustness_curves

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert torch.cuda.is_available(), "Refusing silent CPU fallback!"
WORK_DIR = Path(os.environ.get("SPECGATE_WORK_DIR", "/kaggle/working"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = WORK_DIR / "paper_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
t_start = time.time()

wrn_ext = _WideResNetFeatureExtractor(img_size=256, device=DEVICE)
dino_b = SemanticExtractor(backbone_name="vit_base_patch14_dinov2.lvd142m", img_size=448, layers=(5, 8, 11), device=DEVICE)
spec_ret = SpectralExtractor(spectral_size=512, grid_size=32, use_retinex=True).to(DEVICE)
spec_raw = SpectralExtractor(spectral_size=512, grid_size=32, use_retinex=False).to(DEVICE)


@torch.no_grad()
def extract_cached_from_arrays(imgs_hwc_list, batch_size=16):
    sem_list = []
    ret_grids = {b: [] for b in SUBBAND_NAMES}
    raw_grids = {b: [] for b in SUBBAND_NAMES}
    ret_refl, raw_refl = [], []
    ret_l1 = {b: [] for b in ("LH1", "HL1", "HH1")}
    raw_l1 = {b: [] for b in ("LH1", "HL1", "HH1")}

    for s in range(0, len(imgs_hwc_list), batch_size):
        bt = numpy_batch_to_torch(imgs_hwc_list[s : s + batch_size]).to(DEVICE)
        sem_list.append(dino_b(bt).half().cpu())

        out_r = spec_ret(bt)
        for b in SUBBAND_NAMES:
            ret_grids[b].append(out_r["subband_grids"][b].cpu())
        ret_refl.append(out_r["reflectance"].half().cpu())
        for b in ("LH1", "HL1", "HH1"):
            ret_l1[b].append(out_r["level1_details"][b].half().cpu())

        out_w = spec_raw(bt)
        for b in SUBBAND_NAMES:
            raw_grids[b].append(out_w["subband_grids"][b].cpu())
        raw_refl.append(out_w["reflectance"].half().cpu())
        for b in ("LH1", "HL1", "HH1"):
            raw_l1[b].append(out_w["level1_details"][b].half().cpu())

    return {
        "sem": torch.cat(sem_list, dim=0),
        "spec_retinex": {
            "subband_grids": {b: torch.cat(ret_grids[b], dim=0) for b in SUBBAND_NAMES},
            "reflectance": torch.cat(ret_refl, dim=0),
            "level1_details": {b: torch.cat(ret_l1[b], dim=0) for b in ("LH1", "HL1", "HH1")},
        },
        "spec_raw": {
            "subband_grids": {b: torch.cat(raw_grids[b], dim=0) for b in SUBBAND_NAMES},
            "reflectance": torch.cat(raw_refl, dim=0),
            "level1_details": {b: torch.cat(raw_l1[b], dim=0) for b in ("LH1", "HL1", "HH1")},
        },
    }


def _slice_spec(d, idx):
    return {
        "subband_grids": {b: d["subband_grids"][b][idx] for b in SUBBAND_NAMES},
        "reflectance": d["reflectance"][idx],
        "level1_details": {b: d["level1_details"][b][idx] for b in ("LH1", "HL1", "HH1")},
    }


def eval_sg_cached(model, sup_sem, sup_spec, tst_sem, tst_spec, labels, masks, batch_size=16, eval_size=256):
    model.fit_features(sup_sem, sup_spec if model.cfg.use_spectral else None)
    scores, maps = [], []
    n = tst_sem.shape[0]
    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(n, s + batch_size))
        out = model.predict_features(tst_sem[idx], _slice_spec(tst_spec, idx), out_size=(eval_size, eval_size))
        scores.extend(out["image_scores"].cpu().numpy().tolist())
        maps.extend(list(out["anomaly_maps"].cpu().numpy()))
    return evaluate_all_metrics(scores, labels, maps, masks, eval_size=eval_size)


def eval_patchcore(sup_imgs, tst_imgs, labels, masks, batch_size=16, eval_size=256):
    model = PatchCoreBaseline(device=DEVICE, extractor=wrn_ext).fit(numpy_batch_to_torch(sup_imgs))
    scores, maps = [], []
    for s in range(0, len(tst_imgs), batch_size):
        out = model.predict(numpy_batch_to_torch(tst_imgs[s : s + batch_size]), out_size=(eval_size, eval_size))
        scores.extend(out["image_scores"].cpu().numpy().tolist())
        maps.extend(list(out["anomaly_maps"].cpu().numpy()))
    return evaluate_all_metrics(scores, labels, maps, masks, eval_size=eval_size)


# =====================================================================
# PART A: VisA Benchmark (All 12 Categories, K = 1 & 5, Seeds 0 & 1)
# =====================================================================
VISA_ROOT = _find_root_by_marker("candle/Data/Images/Normal", "VisA")
assert VISA_ROOT is not None, "VisA dataset not found!"
print(f"[INFO] Running VisA benchmark from {VISA_ROOT}", flush=True)

visa_splits = build_and_save_kshot_splits(VISA_ROOT, "visa", VISA_CATEGORIES, k_values=(1, 5), seeds=(0, 1))
visa_rows = []

for ci, cat in enumerate(list(visa_splits["categories"].keys()), start=1):
    t0 = time.time()
    _, test_recs = discover_visa_category(VISA_ROOT, cat)
    labels = [r.is_anomalous for r in test_recs]
    masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_recs]
    tst_imgs = [load_rgb_image(r.image_path, size=(512, 512)) for r in test_recs]

    uniq_sup = sorted({
        str(VISA_ROOT / rel)
        for k in (1, 5)
        for s in (0, 1)
        for rel in visa_splits["categories"][cat][str(k)][str(s)]
    })
    sup_map = {p: i for i, p in enumerate(uniq_sup)}
    sup_imgs_all = [load_rgb_image(p, size=(512, 512)) for p in uniq_sup]

    sup_c = extract_cached_from_arrays(sup_imgs_all)
    tst_c = extract_cached_from_arrays(tst_imgs)

    for k in (1, 5):
        for seed in (0, 1):
            sp = [str(VISA_ROOT / rel) for rel in visa_splits["categories"][cat][str(k)][str(seed)]]
            s_idx = torch.tensor([sup_map[p] for p in sp], dtype=torch.long)

            m_pc = eval_patchcore([sup_imgs_all[i] for i in s_idx.tolist()], tst_imgs, labels, masks)
            visa_rows.append({"Dataset": "VisA", "Method": "PatchCore", "K": k, "Seed": seed, "Category": cat, **m_pc})

            for m_name, model, sk in [
                ("AnomalyDINO", make_anomaly_dino(semantic_extractor=dino_b, device=DEVICE), "spec_raw"),
                ("NaiveWavelet-DINO", make_naive_wavelet_dino(semantic_extractor=dino_b, device=DEVICE), "spec_raw"),
                ("SpecGate-AD", SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=dino_b), "spec_retinex"),
            ]:
                m = eval_sg_cached(
                    model, sup_c["sem"][s_idx], _slice_spec(sup_c[sk], s_idx),
                    tst_c["sem"], tst_c[sk], labels, masks,
                )
                visa_rows.append({"Dataset": "VisA", "Method": m_name, "K": k, "Seed": seed, "Category": cat, **m})

    del sup_c, tst_c, tst_imgs, sup_imgs_all
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[VisA {ci:2d}/12] {cat:12s} done in {time.time() - t0:.1f}s", flush=True)

df_visa = pd.DataFrame(visa_rows)
df_visa.to_csv(WORK_DIR / "results_visa.csv", index=False)
print("\n=== VISA SUMMARY ===", flush=True)
print(df_visa.groupby(["K", "Method"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2).to_string(), flush=True)

# =====================================================================
# PART B: 10-Condition Illumination & Noise Stress-Test Suite (MVTec AD)
# =====================================================================
MVTEC_ROOT = _find_root_by_marker("metal_nut/train/good", "MVTec AD")
assert MVTEC_ROOT is not None
mv_splits = build_and_save_kshot_splits(MVTEC_ROOT, "mvtec_ad", MVTEC_AD_CATEGORIES, k_values=(5,), seeds=(0,))

STRESS_CATS = ["carpet", "leather", "tile", "metal_nut", "pill", "capsule", "transistor", "screw"]
suite = get_stress_test_suite()
stress_rows = []

print("\n[INFO] Running 10-Condition Illumination & Sensor-Noise Stress Test...", flush=True)
for cat in STRESS_CATS:
    t0 = time.time()
    _, test_recs = discover_mvtec_category(MVTEC_ROOT, cat)
    labels = [r.is_anomalous for r in test_recs]
    masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_recs]
    clean_test = [load_rgb_image(r.image_path, size=(512, 512)) for r in test_recs]

    sup_paths = [str(MVTEC_ROOT / rel) for rel in mv_splits["categories"][cat]["5"]["0"]]
    sup_imgs = [load_rgb_image(p, size=(512, 512)) for p in sup_paths]
    sup_c = extract_cached_from_arrays(sup_imgs)

    # Fit models ONCE on clean 5-shot normal support images!
    pc_model = PatchCoreBaseline(device=DEVICE, extractor=wrn_ext).fit(numpy_batch_to_torch(sup_imgs))
    dino_model = make_anomaly_dino(semantic_extractor=dino_b, device=DEVICE).fit_features(sup_c["sem"], None)
    naive_model = make_naive_wavelet_dino(semantic_extractor=dino_b, device=DEVICE).fit_features(sup_c["sem"], sup_c["spec_raw"])
    sg_model = SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=dino_b).fit_features(sup_c["sem"], sup_c["spec_retinex"])

    for corr_name, corr_fn in suite.items():
        corr_imgs = [corr_fn(img, i) for i, img in enumerate(clean_test)]
        tst_c = extract_cached_from_arrays(corr_imgs)

        # PatchCore on corrupted test images
        pc_scores, pc_maps = [], []
        for s in range(0, len(corr_imgs), 16):
            out = pc_model.predict(numpy_batch_to_torch(corr_imgs[s : s + 16]), out_size=(256, 256))
            pc_scores.extend(out["image_scores"].cpu().numpy().tolist())
            pc_maps.extend(list(out["anomaly_maps"].cpu().numpy()))
        stress_rows.append({"Corruption": corr_name, "Method": "PatchCore", "Category": cat, **evaluate_all_metrics(pc_scores, labels, pc_maps, masks)})

        for m_name, mdl, sk in [
            ("AnomalyDINO", dino_model, "spec_raw"),
            ("NaiveWavelet-DINO", naive_model, "spec_raw"),
            ("SpecGate-AD", sg_model, "spec_retinex"),
        ]:
            scores, maps = [], []
            n = tst_c["sem"].shape[0]
            for s in range(0, n, 16):
                idx = torch.arange(s, min(n, s + 16))
                out = mdl.predict_features(tst_c["sem"][idx], _slice_spec(tst_c[sk], idx), out_size=(256, 256))
                scores.extend(out["image_scores"].cpu().numpy().tolist())
                maps.extend(list(out["anomaly_maps"].cpu().numpy()))
            stress_rows.append({"Corruption": corr_name, "Method": m_name, "Category": cat, **evaluate_all_metrics(scores, labels, maps, masks)})

        del tst_c

    del sup_c, clean_test, sup_imgs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Stress] {cat:11s} done across 10 corruptions in {time.time() - t0:.1f}s", flush=True)

df_stress = pd.DataFrame(stress_rows)
df_stress.to_csv(WORK_DIR / "stress_test_results.csv", index=False)
print("\n=== STRESS-TEST AUPRO@0.05 SUMMARY ===", flush=True)
piv = df_stress.groupby(["Corruption", "Method"])["AUPRO@0.05"].mean().round(2).unstack("Method")
print(piv.to_string(), flush=True)

# Plot 300 DPI Robustness Degradation Curves
illum_order = ["clean", "illum_dark", "illum_glare", "illum_gradient"]
plot_robustness_curves(
    ["Clean", "Dark", "Glare", "Shading Gradient"],
    {m: [piv.loc[c, m] for c in illum_order] for m in piv.columns},
    xlabel="Illumination Condition",
    ylabel="AUPRO@0.05 (%)",
    title="Illumination-Shift Robustness on MVTec AD (5-Shot)",
    save_path=FIG_DIR / "fig3a_illumination_robustness.png",
    dpi=300,
)
plt.close("all")

noise_order = ["clean", "gauss_10", "gauss_20", "gauss_30"]
plot_robustness_curves(
    ["Clean", "σ=10", "σ=20", "σ=30"],
    {m: [piv.loc[c, m] for c in noise_order] for m in piv.columns},
    xlabel="Gaussian Sensor Noise Level",
    ylabel="AUPRO@0.05 (%)",
    title="Gaussian Sensor-Noise Robustness on MVTec AD (5-Shot)",
    save_path=FIG_DIR / "fig3b_noise_robustness.png",
    dpi=300,
)
plt.close("all")

sp_order = ["clean", "sp_1pct", "sp_3pct", "sp_5pct"]
plot_robustness_curves(
    ["Clean", "1% S&P", "3% S&P", "5% S&P"],
    {m: [piv.loc[c, m] for c in sp_order] for m in piv.columns},
    xlabel="Impulse (Salt & Pepper) Noise Density",
    ylabel="AUPRO@0.05 (%)",
    title="Impulse Noise Robustness on MVTec AD (5-Shot)",
    save_path=FIG_DIR / "fig3c_sp_noise_robustness.png",
    dpi=300,
)
plt.close("all")
print(f"[DONE] Kernel 2 completed in {(time.time() - t_start)/60.0:.1f} min!", flush=True)
