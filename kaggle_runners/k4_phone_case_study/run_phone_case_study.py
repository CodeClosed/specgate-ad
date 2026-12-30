"""Full PyTorch DINOv2 ViT-B/14 case study on the unseen smartphone screen guard dataset.

Evaluates PatchCore, AnomalyDINO (V0), and SpecGate-AD v0.3 on the FULL uncropped
phone frames (with bezels + desk background) across Clean, Harsh Glare, Dark Room,
and a leave-one-out clean normal control (normal_5 vs normal_1..4).
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Locate specgate_ad source package in Kaggle input mount
for cand in [
    "/kaggle/input/specgate-ad-src",
    "/kaggle/input/specgate-ad-src/src",
    "/kaggle/input/datasets/vihaanvarshney300406/specgate-ad-src",
    "/kaggle/input/datasets/vihaanvarshney300406/specgate-ad-src/src",
]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)
    if os.path.isdir(os.path.join(cand, "specgate_ad")) and cand not in sys.path:
        sys.path.insert(0, cand)

from specgate_ad.config import SpecGateConfig
from specgate_ad.semantic import SemanticExtractor
from specgate_ad.model import SpecGateAD
from specgate_ad.baselines import PatchCoreBaseline, make_anomaly_dino
from specgate_ad.corruptions import apply_gamma_brightness

print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# Locate phone-screen-guard-case-study dataset
DATA_ROOT = None
for p in Path("/kaggle/input").rglob("damaged_1.jpg"):
    DATA_ROOT = p.parent.parent
    break
if DATA_ROOT is None:
    raise FileNotFoundError(f"Could not find damaged_1.jpg under /kaggle/input: {list(Path('/kaggle/input').iterdir())}")
print("Found phone dataset at:", DATA_ROOT)

NORMAL_PATHS = sorted((DATA_ROOT / "normal").glob("normal_*.jpg"))
TEST_PATH = DATA_ROOT / "test" / "damaged_1.jpg"
assert len(NORMAL_PATHS) == 5, f"Expected 5 normal images, got {NORMAL_PATHS}"
assert TEST_PATH.exists(), f"Missing {TEST_PATH}"

OUT_DIR = Path("/kaggle/working")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_center_square(path: Path, size: int = 512) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.float32) / 255.0


def to_tensor(arr_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr_hwc).permute(2, 0, 1).contiguous()


def peak_info(amap: np.ndarray):
    idx = int(np.argmax(amap))
    y, x = divmod(idx, amap.shape[1])
    return {
        "max": round(float(amap[y, x]), 4),
        "x_pct": round(100.0 * x / amap.shape[1], 1),
        "y_pct": round(100.0 * y / amap.shape[0], 1),
    }


def eval_model(name: str, builder, normals_np, queries_dict, loo_hold_idx: int = 4):
    # 1) Full 5-shot fit -> test queries
    sup_5 = torch.stack([to_tensor(a) for a in normals_np], dim=0)
    m5 = builder()
    m5.fit(sup_5)

    maps = {}
    scores = {}
    peaks = {}
    for qname, qarr in queries_dict.items():
        qt = to_tensor(qarr).unsqueeze(0)
        out = m5.predict(qt, out_size=(512, 512))
        am = out["anomaly_maps"][0].detach().cpu().numpy().astype(np.float32)
        sc = float(out["image_scores"][0].detach().cpu().item())
        maps[qname] = am
        scores[qname] = round(sc, 4)
        peaks[qname] = peak_info(am)

    # 2) Leave-one-out clean control (normal_5 held out against normal_1..4)
    loo_normals = [a for i, a in enumerate(normals_np) if i != loo_hold_idx]
    m_loo = builder()
    m_loo.fit(torch.stack([to_tensor(a) for a in loo_normals], dim=0))
    out_loo = m_loo.predict(to_tensor(normals_np[loo_hold_idx]).unsqueeze(0), out_size=(512, 512))
    loo_map = out_loo["anomaly_maps"][0].detach().cpu().numpy().astype(np.float32)
    loo_score = float(out_loo["image_scores"][0].detach().cpu().item())
    loo_p999 = float(np.quantile(loo_map, 0.999))
    loo_max = float(loo_map.max())

    # Separation ratios (defect score / clean LOO score)
    denom = max(loo_score, 1e-6)
    ratios = {k: round(scores[k] / denom, 2) for k in scores}

    info = {
        "name": name,
        "scores": scores,
        "clean_loo_score": round(loo_score, 4),
        "clean_loo_map_p999": round(loo_p999, 4),
        "clean_loo_map_max": round(loo_max, 4),
        "separation_ratios": ratios,
        "peaks": peaks,
        "memory_mb": round(float(m5.memory_footprint_mb()), 3),
    }
    if hasattr(m5, "gate_weights") and m5.gate_weights:
        info["gate_weights"] = {k: round(float(v), 4) for k, v in m5.gate_weights.items()}
    print(f"[{name}] scores={scores} | clean_loo={info['clean_loo_score']} | ratios={ratios} | peaks={peaks}")
    return info, maps, loo_map


normals_np = [load_center_square(p, 512) for p in NORMAL_PATHS]
damaged_clean = load_center_square(TEST_PATH, 512)
damaged_glare = apply_gamma_brightness(damaged_clean, gamma=0.55, gain=1.35)
damaged_dark = apply_gamma_brightness(damaged_clean, gamma=2.0, gain=0.60)

queries = {
    "damaged_clean": damaged_clean,
    "damaged_glare": damaged_glare,
    "damaged_dark": damaged_dark,
}

base_cfg = SpecGateConfig()
shared_sem = SemanticExtractor(
    backbone_name=base_cfg.backbone_name,
    img_size=base_cfg.semantic_size,
    layers=base_cfg.semantic_layers,
    use_fp16=base_cfg.use_fp16,
    device="cuda" if torch.cuda.is_available() else "cpu",
)

pc_info, pc_maps, pc_loo = eval_model(
    "PatchCore",
    lambda: PatchCoreBaseline(device="cuda" if torch.cuda.is_available() else "cpu"),
    normals_np, queries,
)
ad_info, ad_maps, ad_loo = eval_model(
    "AnomalyDINO (V0)",
    lambda: make_anomaly_dino(semantic_extractor=shared_sem),
    normals_np, queries,
)
sg_info, sg_maps, sg_loo = eval_model(
    "SpecGate-AD v0.3",
    lambda: SpecGateAD(config=SpecGateConfig(), semantic_extractor=shared_sem),
    normals_np, queries,
)

# Save metrics JSON
summary = {
    "dataset": "phone_screen_guard_dataset (full uncropped 512x512, 5 normal refs + damaged_1)",
    "config": {
        "backbone": base_cfg.backbone_name,
        "semantic_size": base_cfg.semantic_size,
        "spectral_size": base_cfg.spectral_size,
        "fusion_alpha": base_cfg.fusion_alpha,
        "gate_temperature": base_cfg.gate_temperature,
        "retinex_eps": base_cfg.retinex_eps,
        "guided_radius": base_cfg.guided_radius,
        "guided_blend": base_cfg.guided_blend,
        "morph_boost_beta": base_cfg.morph_boost_beta,
    },
    "models": {
        "PatchCore": pc_info,
        "AnomalyDINO": ad_info,
        "SpecGate-AD": sg_info,
    },
}
with open(OUT_DIR / "phone_case_study_metrics.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

# Render crisp 300 DPI qualitative figure (2 rows x 4 cols)
# Honest scaling: per-method colorbar range anchored at [clean_loo_p999 * 0.5, max(clean_row, glare_row) p99.8]
def norm_method_map(amap: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((amap - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

method_pack = [
    ("PatchCore\n(WideResNet-50)", pc_info, pc_maps, pc_loo),
    ("AnomalyDINO (V0)\n(DINOv2 ViT-B/14)", ad_info, ad_maps, ad_loo),
    ("SpecGate-AD v0.3\n(Ours, Full PyTorch)", sg_info, sg_maps, sg_loo),
]

ranges = {}
for mname, minfo, mmaps, mloo in method_pack:
    lo = float(np.quantile(mloo, 0.90))
    hi = max(
        float(np.quantile(mmaps["damaged_clean"], 0.998)),
        float(np.quantile(mmaps["damaged_glare"], 0.998)),
        float(np.quantile(mloo, 0.999)) * 1.15,
    )
    ranges[mname] = (lo, hi)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
})

fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.2), facecolor="#ffffff")
rows = [
    ("damaged_clean", "Clean Full Phone\n(Uncropped w/ Bezel)"),
    ("damaged_glare", "Harsh Glare Stress\n(γ=0.55, gain=1.35)"),
]

for r_idx, (qkey, rlabel) in enumerate(rows):
    ax0 = axes[r_idx, 0]
    ax0.imshow(queries[qkey])
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_ylabel(rlabel, fontsize=10.5, fontweight="bold", color="#0f172a", labelpad=8)
    if r_idx == 0:
        ax0.set_title("Input Query\n(Unseen Test Photo)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)

    for c_idx, (mname, minfo, mmaps, _) in enumerate(method_pack, start=1):
        ax = axes[r_idx, c_idx]
        lo, hi = ranges[mname]
        hm = norm_method_map(mmaps[qkey], lo, hi)
        ax.imshow(queries[qkey])
        alpha_map = np.clip((hm - 0.12) / 0.88, 0.0, 1.0) * 0.72
        cmap_rgba = plt.cm.turbo(hm)
        cmap_rgba[..., 3] = alpha_map
        ax.imshow(cmap_rgba)
        ax.set_xticks([])
        ax.set_yticks([])

        ratio = minfo["separation_ratios"][qkey]
        sc = minfo["scores"][qkey]
        pk = minfo["peaks"][qkey]
        is_ours = "SpecGate" in mname
        border_col = "#1d4ed8" if is_ours else "#cbd5e1"
        border_lw = 2.2 if is_ours else 0.9
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(border_lw)

        if r_idx == 0:
            ax.set_title(
                mname,
                fontsize=11,
                fontweight="bold",
                color="#1d4ed8" if is_ours else "#0f172a",
                pad=10,
            )

        badge_bg = "#1d4ed8" if is_ours else "#0f172a"
        ax.text(
            0.03, 0.04,
            f"Score {sc:.2f}  |  {ratio:.2f}× clean\nPeak ({pk['x_pct']:.0f}%, {pk['y_pct']:.0f}%)",
            transform=ax.transAxes,
            fontsize=7.6,
            fontweight="bold",
            color="#ffffff",
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=badge_bg, alpha=0.86, edgecolor="none"),
        )

fig.suptitle(
    "Unseen Real-World Case Study: Smartphone Screen Guard (Full Uncropped 512×512, K=5, DINOv2 ViT-B/14)",
    fontsize=13.2,
    fontweight="bold",
    color="#0f172a",
    y=0.985,
)
fig.text(
    0.5, 0.014,
    "Each method is scaled honestly relative to its own 4-shot leave-one-out clean control (normal_5). Ratio = defect image score ÷ clean LOO image score.",
    ha="center",
    fontsize=8.6,
    color="#475569",
)
plt.tight_layout(rect=[0.01, 0.035, 0.99, 0.945], w_pad=0.8, h_pad=1.0)
fig.savefig(OUT_DIR / "fig6_phone_case_study.png", dpi=300, facecolor="#ffffff")
plt.close(fig)
print("Saved fig6_phone_case_study.png and phone_case_study_metrics.json")
