"""Kaggle GPU Kernel 3: MVTec AD 2 Next-Gen Industrial Benchmark (All 8 Categories)."""

import gc
import json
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


def _find_ad2_root() -> Path:
    roots = [
        Path(p)
        for p in [os.environ.get("SPECGATE_DATA_DIR", ""), "/content/data", "/kaggle/input"]
        if p and Path(p).exists()
    ]
    for root in roots:
        if (root / "vial" / "train" / "good").exists():
            return root
        for p in root.rglob("vial"):
            if p.is_dir() and (p / "train" / "good").exists():
                return p.parent
    raise FileNotFoundError("MVTec AD 2 dataset not found!")


SRC_ROOT = _locate_specgate_ad()
sys.path.insert(0, str(SRC_ROOT))

from specgate_ad.baselines import (
    PatchCoreBaseline,
    _WideResNetFeatureExtractor,
    make_anomaly_dino,
    make_naive_wavelet_dino,
)
from specgate_ad.config import SUBBAND_NAMES, SpecGateConfig
from specgate_ad.datasets import (
    MVTEC_AD2_CATEGORIES,
    build_and_save_kshot_splits,
    discover_mvtec_ad2_category,
    find_dataset_root,
    load_binary_mask,
    load_rgb_image,
    numpy_batch_to_torch,
)
from specgate_ad.metrics import evaluate_all_metrics
from specgate_ad.model import SpecGateAD
from specgate_ad.semantic import SemanticExtractor
from specgate_ad.spectral import SpectralExtractor
from specgate_ad.visualization import plot_qualitative_comparison_grid

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert torch.cuda.is_available(), "Refusing silent CPU fallback!"
WORK_DIR = Path(os.environ.get("SPECGATE_WORK_DIR", "/kaggle/working"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = WORK_DIR / "paper_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
t_start = time.time()

AD2_ROOT = _find_ad2_root()
assert AD2_ROOT is not None, "MVTec AD 2 dataset not found!"
print(f"[INFO] MVTec AD 2 root: {AD2_ROOT}", flush=True)

wrn_ext = _WideResNetFeatureExtractor(img_size=256, device=DEVICE)
dino_b = SemanticExtractor(backbone_name="vit_base_patch14_dinov2.lvd142m", img_size=448, layers=(5, 8, 11), device=DEVICE)
spec_ret = SpectralExtractor(spectral_size=512, grid_size=32, use_retinex=True).to(DEVICE)
spec_raw = SpectralExtractor(spectral_size=512, grid_size=32, use_retinex=False).to(DEVICE)


@torch.no_grad()
def extract_cached_from_arrays(imgs_hwc_list, batch_size=12):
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


ad2_splits = build_and_save_kshot_splits(AD2_ROOT, "mvtec_ad2", MVTEC_AD2_CATEGORIES, k_values=(1, 5), seeds=(0, 1))
rows = []
qual_rows = []
saved_gates = {}
QUAL_CATS = {"vial", "sheet_metal", "fabric", "can"}

for ci, cat in enumerate(list(ad2_splits["categories"].keys()), start=1):
    t0 = time.time()
    _, test_recs = discover_mvtec_ad2_category(AD2_ROOT, cat, split_name="test_public")
    if not test_recs:
        print(f"[WARN] No test_public records found for {cat}, skipping.", flush=True)
        continue

    labels = [r.is_anomalous for r in test_recs]
    masks = [load_binary_mask(r.mask_path, size=(256, 256)) for r in test_recs]
    tst_imgs = [load_rgb_image(r.image_path, size=(512, 512)) for r in test_recs]

    uniq_sup = sorted({
        str(AD2_ROOT / rel)
        for k in (1, 5)
        for s in (0, 1)
        for rel in ad2_splits["categories"][cat][str(k)][str(s)]
    })
    sup_map = {p: i for i, p in enumerate(uniq_sup)}
    sup_imgs_all = [load_rgb_image(p, size=(512, 512)) for p in uniq_sup]

    sup_c = extract_cached_from_arrays(sup_imgs_all)
    tst_c = extract_cached_from_arrays(tst_imgs)

    for k in (1, 5):
        for seed in (0, 1):
            sp = [str(AD2_ROOT / rel) for rel in ad2_splits["categories"][cat][str(k)][str(seed)]]
            s_idx = torch.tensor([sup_map[p] for p in sp], dtype=torch.long)

            # PatchCore
            pc = PatchCoreBaseline(device=DEVICE, extractor=wrn_ext).fit(
                numpy_batch_to_torch([sup_imgs_all[i] for i in s_idx.tolist()])
            )
            pc_scores, pc_maps = [], []
            for s in range(0, len(tst_imgs), 12):
                out = pc.predict(numpy_batch_to_torch(tst_imgs[s : s + 12]), out_size=(256, 256))
                pc_scores.extend(out["image_scores"].cpu().numpy().tolist())
                pc_maps.extend(list(out["anomaly_maps"].cpu().numpy()))
            rows.append({"Dataset": "MVTec_AD_2", "Method": "PatchCore", "K": k, "Seed": seed, "Category": cat, **evaluate_all_metrics(pc_scores, labels, pc_maps, masks)})

            # AnomalyDINO, NaiveWavelet, SpecGate-AD
            saved_maps_for_qual = {"PatchCore": pc_maps} if (k == 5 and seed == 0 and cat in QUAL_CATS) else None
            for m_name, model, sk in [
                ("AnomalyDINO", make_anomaly_dino(semantic_extractor=dino_b, device=DEVICE), "spec_raw"),
                ("NaiveWavelet-DINO", make_naive_wavelet_dino(semantic_extractor=dino_b, device=DEVICE), "spec_raw"),
                ("SpecGate-AD", SpecGateAD(SpecGateConfig(device=DEVICE), semantic_extractor=dino_b), "spec_retinex"),
            ]:
                model.fit_features(sup_c["sem"][s_idx], _slice_spec(sup_c[sk], s_idx) if model.cfg.use_spectral else None)
                scores, maps = [], []
                n = tst_c["sem"].shape[0]
                for s in range(0, n, 12):
                    idx = torch.arange(s, min(n, s + 12))
                    out = model.predict_features(tst_c["sem"][idx], _slice_spec(tst_c[sk], idx), out_size=(256, 256))
                    scores.extend(out["image_scores"].cpu().numpy().tolist())
                    maps.extend(list(out["anomaly_maps"].cpu().numpy()))
                rows.append({"Dataset": "MVTec_AD_2", "Method": m_name, "K": k, "Seed": seed, "Category": cat, **evaluate_all_metrics(scores, labels, maps, masks)})
                if m_name == "SpecGate-AD" and k == 5 and seed == 0:
                    saved_gates[cat] = dict(model.gate_weights)
                if saved_maps_for_qual is not None:
                    saved_maps_for_qual[m_name] = maps

            if saved_maps_for_qual is not None:
                anom_idx = next((i for i, l in enumerate(labels) if l == 1 and masks[i].sum() > 0), None)
                if anom_idx is not None:
                    qual_rows.append({
                        "title": f"MVTec AD 2\n({cat})",
                        "image": load_rgb_image(test_recs[anom_idx].image_path, size=(256, 256)),
                        "mask": masks[anom_idx],
                        "maps": {
                            "PatchCore": saved_maps_for_qual["PatchCore"][anom_idx],
                            "AnomalyDINO": saved_maps_for_qual["AnomalyDINO"][anom_idx],
                            "NaiveWavelet": saved_maps_for_qual["NaiveWavelet-DINO"][anom_idx],
                            "SpecGate-AD": saved_maps_for_qual["SpecGate-AD"][anom_idx],
                        },
                    })

    del sup_c, tst_c, tst_imgs, sup_imgs_all
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[MVTec AD 2 {ci:2d}/8] {cat:12s} done in {time.time() - t0:.1f}s", flush=True)

df_ad2 = pd.DataFrame(rows)
df_ad2.to_csv(WORK_DIR / "results_mvtecad2.csv", index=False)
with open(WORK_DIR / "gate_weights_mvtecad2.json", "w") as f:
    json.dump(saved_gates, f, indent=2)

print("\n=== MVTEC AD 2 SUMMARY (ALL AVAILABLE CATEGORIES, test_public) ===", flush=True)
print(df_ad2.groupby(["K", "Method"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2).to_string(), flush=True)

print("\n=== MVTEC AD 2 K=5 PER-CATEGORY BREAKDOWN ===", flush=True)
print(df_ad2[df_ad2["K"] == 5].groupby(["Category", "Method"])[["I-AUROC", "P-AUROC", "AUPRO@0.30", "AUPRO@0.05", "Boundary-F1"]].mean().round(2).to_string(), flush=True)

print("\n=== MVTEC AD 2 K=5 SEED=0 VARIANCE GATE WEIGHTS (L1 vs L3) ===", flush=True)
for g_cat, gw in saved_gates.items():
    l1_sum = sum(gw[b] for b in ("LH1", "HL1", "HH1"))
    l2_sum = sum(gw[b] for b in ("LH2", "HL2", "HH2"))
    l3_sum = sum(gw[b] for b in ("LL3", "LH3", "HL3", "HH3"))
    print(f"  {g_cat:12s}: L1={l1_sum:.3f} | L2={l2_sum:.3f} | L3={l3_sum:.3f}", flush=True)

if qual_rows:
    plot_qualitative_comparison_grid(qual_rows, save_path=FIG_DIR / "fig5_mvtecad2_qualitative.png", dpi=300)
    plt.close("all")

print(f"[DONE] Kernel 3 completed in {(time.time() - t_start)/60.0:.1f} min!", flush=True)
