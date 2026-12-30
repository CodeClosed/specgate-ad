#!/usr/bin/env python3
"""Reproducible data generator for the SpecGate-AD web showcase.

Reads every authoritative CSV and JSON in <repo>/outputs/, audits all numeric
cells for NaN/Inf/missing values, syncs the 8 300 DPI paper figures into
web/public/figures/, and emits strongly typed TypeScript modules under
web/src/data/:

  - benchmarks.ts
  - gateWeights.ts
  - explanations.ts
  - index.ts

Usage (stdlib only, Python 3.9+):
    python web/scripts/sync-data.py
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import struct
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WEB_DIR = SCRIPT_DIR.parent
REPO_ROOT = WEB_DIR.parent
OUTPUTS_DIR = REPO_ROOT / "outputs"
PAPER_FIGURES_DIR = OUTPUTS_DIR / "paper_figures"
PUBLIC_FIGURES_DIR = WEB_DIR / "public" / "figures"
DATA_DIR = WEB_DIR / "src" / "data"

SUBBAND_ORDER = [
    "LH1",
    "HL1",
    "HH1",
    "LH2",
    "HL2",
    "HH2",
    "LL3",
    "LH3",
    "HL3",
    "HH3",
]

METRIC_COLS = [
    "I-AUROC",
    "P-AUROC",
    "AUPRO@0.30",
    "AUPRO@0.05",
    "Boundary-F1",
]

SOURCE_FILES = [
    "baselines_mvtec.csv",
    "specgate_mvtec.csv",
    "ablation_mvtec.csv",
    "sensitivity_results.csv",
    "efficiency_results.csv",
    "results_visa.csv",
    "stress_test_results.csv",
    "results_mvtecad2.csv",
    "gate_weights_mvtec.json",
    "gate_weights_mvtecad2.json",
]

DEV_SUBSET_CATEGORIES = ["carpet", "metal_nut", "pill", "transistor"]

FIGURE_SPECS = [
    {
        "id": "fig0",
        "filename": "fig0_architecture.png",
        "title": "How SpecGate-AD Inspects a Part (4-Stage Pipeline)",
        "shortLabel": "Architecture",
        "tag": "System Overview",
        "laymanCaption": (
            "A single factory photo flows through two eyes at once: one eye "
            "recognizes what the part should look like, while the other erases "
            "shadows, hunts for tiny scratches, mutes noisy background textures, "
            "and traces crisp defect edges."
        ),
        "researchCaption": (
            "End-to-end SpecGate-AD v0.3 dual-domain pipeline pairing frozen "
            "multi-layer DINOv2 ViT-B/14 patch tokens (layers {6,9,12}, 32x32) "
            "with Multi-Scale Retinex (eps=0.05) + unit-L1 3-level 2D Haar DWT, "
            "dimensionless NSR Variance-Gated fusion (tau=2.0, alpha=0.75), and "
            "residual guided + core-gated morphological Top-Hat refinement."
        ),
    },
    {
        "id": "fig1",
        "filename": "fig1_qualitative_grid.png",
        "title": "Side-by-Side Heatmaps on Tough MVTec AD Defects",
        "shortLabel": "MVTec Qualitative",
        "tag": "Visual Proof",
        "laymanCaption": (
            "Across metal nuts, pills under uneven lighting, noisy carpet, and "
            "transistors, SpecGate-AD lights up the actual defect cleanly with "
            "sharper outlines and fewer distracting false alarms than older methods."
        ),
        "researchCaption": (
            "Six-column qualitative comparison (input, ground truth, PatchCore, "
            "AnomalyDINO, NaiveWavelet-DINO, SpecGate-AD) on metal_nut, pill "
            "under illumination gradient, carpet with Gaussian noise (sigma=20), "
            "and transistor at K=5."
        ),
    },
    {
        "id": "fig2",
        "filename": "fig2_variance_gates.png",
        "title": "Smart Volume Knobs: Smooth Metal vs. Busy Textures",
        "shortLabel": "Variance Gates",
        "tag": "Core Novelty",
        "laymanCaption": (
            "Without ever seeing a broken part, SpecGate-AD turns up the "
            "micro-scratch detector on smooth parts like metal nuts and pills, "
            "while automatically turning it down on textured surfaces like woven carpet and grained leather."
        ),
        "researchCaption": (
            "Learned dimensionless NSR Variance-Gate weights g_{s,b} (K=5, seed 0) "
            "comparing smooth machined/coated objects against periodic and stochastic "
            "textures, highlighting strong HH1 weighting on smooth parts and LL3/L3 "
            "preservation on chaotic organic shells."
        ),
    },
    {
        "id": "fig3a",
        "filename": "fig3a_illumination_robustness.png",
        "title": "Lighting Stress Test: Dark Rooms, Glare & Shadows",
        "shortLabel": "Lighting Curve",
        "tag": "Stress Test",
        "laymanCaption": (
            "When factory lights dim, flare, or cast gradients, PatchCore collapses "
            "sharply. SpecGate-AD stays on top across every lighting condition—with "
            "its biggest jump right under harsh glare."
        ),
        "researchCaption": (
            "Strict AUPRO@0.05 across clean, illum_dark, illum_glare, and "
            "illum_gradient (8 MVTec AD categories, K=5). SpecGate-AD ranks #1 in "
            "all 4 illumination regimes, gaining +1.99 over AnomalyDINO and +28.24 "
            "over PatchCore under harsh glare (exact unrounded mean diffs)."
        ),
    },
    {
        "id": "fig3b",
        "filename": "fig3b_noise_robustness.png",
        "title": "Camera Sensor Noise Test (Grainy Photos)",
        "shortLabel": "Gaussian Noise",
        "tag": "Stress Test",
        "laymanCaption": (
            "Even when camera grain gets heavy (sigma up to 30), SpecGate-AD keeps "
            "finding defects more accurately than every baseline instead of mistaking "
            "static snow for scratches."
        ),
        "researchCaption": (
            "Strict AUPRO@0.05 under additive Gaussian sensor noise "
            "(sigma in {0, 10, 20, 30}, 8 MVTec AD categories, K=5), where "
            "tanh Z-score saturation and NSR gating prevent high-frequency noise "
            "amplification."
        ),
    },
    {
        "id": "fig3c",
        "filename": "fig3c_sp_noise_robustness.png",
        "title": "Dead-Pixel / Dust Speckle Test (Salt & Pepper Noise)",
        "shortLabel": "Impulse Noise",
        "tag": "Stress Test",
        "laymanCaption": (
            "When random pixels turn pure white or black like camera dust or dead "
            "sensors, SpecGate-AD ignores isolated single-pixel spikes and stays #1 "
            "at 1%, 3%, and 5% corruption."
        ),
        "researchCaption": (
            "Strict AUPRO@0.05 under impulse (salt-and-pepper) noise at 0%, 1%, 3%, "
            "and 5% density (8 MVTec AD categories, K=5). Top-2 peak pooling on "
            "Levels 1-2 suppresses isolated single-pixel impulse spikes."
        ),
    },
    {
        "id": "fig4",
        "filename": "fig4_efficiency_pareto.png",
        "title": "Speed, Memory & Accuracy Trade-Off (Pareto Frontier)",
        "shortLabel": "Efficiency Pareto",
        "tag": "Real-Time Speed",
        "laymanCaption": (
            "The lighter ViT-S/14 version checks 32.5 parts per second using just "
            "4.34 MB of memory—smaller than a single smartphone photo—while beating "
            "both PatchCore and AnomalyDINO on accuracy."
        ),
        "researchCaption": (
            "Strictly apples-to-apples Pareto comparison on the 4-category MVTec AD "
            "dev subset (carpet, metal_nut, pill, transistor; K=5, seed 0) paired with "
            "warmed Tesla T4 latency/FPS/memory measurements on metal_nut."
        ),
    },
    {
        "id": "fig5",
        "filename": "fig5_mvtecad2_qualitative.png",
        "title": "Next-Gen Real-World Tests (MVTec AD 2)",
        "shortLabel": "MVTec AD 2 Grid",
        "tag": "Next-Gen Benchmark",
        "laymanCaption": (
            "MVTec AD 2 adds tough real-world cans, patterned fabric, brushed sheet "
            "metal, and glass vials with shifting lighting. SpecGate-AD highlights "
            "subtle dents and streaks more crisply than the baselines."
        ),
        "researchCaption": (
            "Qualitative MVTec AD 2 test_public localization grid across can, fabric, "
            "sheet_metal, and vial (K=5). Across all 7 available categories, "
            "SpecGate-AD leads official strict AUPRO@0.05 at both K=1 and K=5."
        ),
    },
]

# Archetypes & plain-English category takeaways grounded in the real JSON weights.
CATEGORY_META: dict[str, dict[str, str]] = {
    # MVTec AD (15)
    "bottle": {
        "displayName": "Bottle",
        "archetype": "smooth",
        "takeaway": (
            "Because glass bottle rims and bodies are clean and smooth, the gate puts "
            "42.4% of its trust on ultra-fine Level-1 details—led by HH1 (21.4%)—to spot "
            "tiny chips and hairline cracks."
        ),
    },
    "cable": {
        "displayName": "Cable",
        "archetype": "smooth",
        "takeaway": (
            "Insulated cable jackets mix smooth color sections with fine printed text, "
            "so weights stay balanced across Level-1 (38.2%), Level-2 (32.9%), and "
            "Level-3 (28.9%) to catch nicks, bends, and missing wires alike."
        ),
    },
    "capsule": {
        "displayName": "Capsule",
        "archetype": "smooth",
        "takeaway": (
            "Glossy capsules sit against a clean uniform backdrop with subtle shading, "
            "giving LL3 a high 20.9% weight for dent/color shifts while keeping HH1 "
            "(14.7%) sharp for micro-scratches."
        ),
    },
    "carpet": {
        "displayName": "Carpet",
        "archetype": "textured",
        "takeaway": (
            "Woven carpet loops vary steadily in every direction, yet tight knots still "
            "keep diagonal HH1 (21.3%) and HH2 (14.4%) informative while keeping broad "
            "LL3 brightness very low (3.8%)."
        ),
    },
    "grid": {
        "displayName": "Grid",
        "archetype": "anisotropic",
        "takeaway": (
            "The repeating wire mesh exposes dramatic orientation selectivity: LH1 "
            "(21.4%) is over 100x stronger than HL1 (0.2%), automatically muting the "
            "axis dominated by normal grid bars."
        ),
    },
    "hazelnut": {
        "displayName": "Hazelnut",
        "archetype": "organic",
        "takeaway": (
            "Rough, unpredictable nut shells are packed with random micro-wrinkles, so "
            "SpecGate-AD slashes HH1 down to just 4.1% and shifts 45.9% weight to calmer "
            "Level-3 structure to avoid false alarms."
        ),
    },
    "leather": {
        "displayName": "Leather",
        "archetype": "textured",
        "takeaway": (
            "Fine pebble grain stays consistent enough across normal hides that Level-1 "
            "keeps 41.9% weight for tiny cuts and pokes, while overall lighting/tone LL3 "
            "is suppressed to just 2.4%."
        ),
    },
    "metal_nut": {
        "displayName": "Metal Nut",
        "archetype": "smooth",
        "takeaway": (
            "Smooth machined metal gives almost zero background chatter, so Level-1 "
            "receives the highest share of any category (49.8%, with HH1 at 29.4%) to "
            "pinpoint 2-pixel scratches instantly."
        ),
    },
    "pill": {
        "displayName": "Pill",
        "archetype": "smooth",
        "takeaway": (
            "A flat matte tablet coating earns the single highest HH1 weight in the "
            "entire study (31.4%), turning the micro-defect detector nearly wide open "
            "for cracks and chipped lettering."
        ),
    },
    "screw": {
        "displayName": "Screw",
        "archetype": "smooth",
        "takeaway": (
            "Thin screws vary in angle against a wide empty background, so the gate "
            "leans hardest on broad Level-3 shape/contrast—LL3 reaches 26.0%, the "
            "highest of all 22 categories."
        ),
    },
    "tile": {
        "displayName": "Tile",
        "archetype": "smooth",
        "takeaway": (
            "Uniform ceramic tile surfaces quiet down coarse shading (LL3 just 3.5%) "
            "and direct 46.4% of spectral trust to Level-1—led by HH1 (27.0%)—to catch "
            "fine cracks and glue spots."
        ),
    },
    "toothbrush": {
        "displayName": "Toothbrush",
        "archetype": "anisotropic",
        "takeaway": (
            "Parallel bristles create strong directional texture, causing the gate to "
            "trim LH1 down to 4.6% while keeping HL1 (11.5%) and diagonal HH1 (22.4%) "
            "active for bent or missing tufts."
        ),
    },
    "transistor": {
        "displayName": "Transistor",
        "archetype": "smooth",
        "takeaway": (
            "Flat molded plastic and clean metallic leads let Level-1 hold 45.3% weight "
            "(HH1 at 25.0%), spotlighting hairline case damage and slight lead bending."
        ),
    },
    "wood": {
        "displayName": "Wood",
        "archetype": "anisotropic",
        "takeaway": (
            "Vertical wood grain triggers clear orientation gating: HL1 (15.8%) and HL3 "
            "(12.0%) outweigh LH1 (9.2%) and LH3 (3.6%), catching cross-grain scratches "
            "without reacting to natural streaks."
        ),
    },
    "zipper": {
        "displayName": "Zipper",
        "archetype": "anisotropic",
        "takeaway": (
            "Repeating zipper teeth and woven tape reward fine and medium bands together "
            "(Level-1 42.5%, Level-2 35.9%), muting global tone LL3 (3.4%) so broken or "
            "misaligned teeth pop right out."
        ),
    },
    # MVTec AD 2 (7)
    "can": {
        "displayName": "Can",
        "archetype": "smooth",
        "takeaway": (
            "Smooth aluminum walls let Level-1 take 42.7% weight (HH1 19.1%), while "
            "HL3 drops to 1.4% to stay calm against vertical reflections along the "
            "curved cylinder."
        ),
    },
    "fabric": {
        "displayName": "Fabric",
        "archetype": "textured",
        "takeaway": (
            "Busy printed floral dots make ultra-fine pixels noisy, so the gate shifts "
            "peak trust to mid-scale Level-2 (37.4%, LH2 15.4%) while toning HH1 down "
            "to 10.9%."
        ),
    },
    "fruit_jelly": {
        "displayName": "Fruit Jelly",
        "archetype": "organic",
        "takeaway": (
            "Translucent jelly contains irregular shapes and internal highlights, so "
            "HL2 is muted to 2.6% while broad shape LL3 (11.2%) works alongside fine "
            "edge bands (40.1% Level-1)."
        ),
    },
    "rice": {
        "displayName": "Rice",
        "archetype": "textured",
        "takeaway": (
            "Packed small grains repeat cleanly enough that Level-1 keeps 45.2% weight "
            "(HH1 19.8%) to catch tiny contaminants and discolored grains, while broad "
            "LL3 brightness stays muted (3.0%)."
        ),
    },
    "sheet_metal": {
        "displayName": "Sheet Metal",
        "archetype": "anisotropic",
        "takeaway": (
            "Brushed metal streaks split orientation weights cleanly: HL1 (13.8%) and "
            "HL2 (13.5%) outweigh LH1 (9.9%) and LH2 (8.1%), suppressing lighting drift "
            "(LL3 just 2.4%) while keeping HH1 sharp (17.9%)."
        ),
    },
    "vial": {
        "displayName": "Vial",
        "archetype": "smooth",
        "takeaway": (
            "Clear laboratory glass rewards sharp Level-1 edges (44.7%, LH1 15.2%, "
            "HH1 16.7%) for fine cracks and chips while dialing coarse diagonal HH3 "
            "almost all the way off (2.0%)."
        ),
    },
    "walnuts": {
        "displayName": "Walnuts",
        "archetype": "organic",
        "takeaway": (
            "Just like MVTec AD hazelnut, deeply wrinkled walnut shells cause HH1 to "
            "drop to 4.2% and shift 44.7% of weight to coarse Level-3 (LL3 12.8%) to "
            "ignore natural ridges."
        ),
    },
}

STRESS_META: list[tuple[str, str, str, int]] = [
    ("clean", "Clean Studio", "clean", 0),
    ("illum_dark", "Dark Room", "illumination", 1),
    ("illum_glare", "Harsh Glare", "illumination", 2),
    ("illum_gradient", "Lighting Gradient", "illumination", 3),
    ("gauss_10", "Gaussian Noise (σ=10)", "gaussian", 10),
    ("gauss_20", "Gaussian Noise (σ=20)", "gaussian", 20),
    ("gauss_30", "Gaussian Noise (σ=30)", "gaussian", 30),
    ("sp_1pct", "Dead Pixels (1%)", "salt_pepper", 1),
    ("sp_3pct", "Dead Pixels (3%)", "salt_pepper", 3),
    ("sp_5pct", "Dead Pixels (5%)", "salt_pepper", 5),
]

ABLATION_META: dict[str, tuple[str, str, str, str]] = {
    "V0_AnomalyDINO": (
        "V0",
        "AnomalyDINO (Baseline)",
        "V0 DINO only",
        "Frozen vision patches alone — misses tiny 2–4 px hairline scratches.",
    ),
    "V1_Plus_NaiveWavelet": (
        "V1",
        "+ Naive Wavelets",
        "V1 + Wavelet",
        "Adds Haar detail bands without shadow erasing or smart noise muting.",
    ),
    "V2_Plus_Retinex": (
        "V2",
        "+ Shadow Eraser (Retinex)",
        "V2 + Retinex",
        "Normalizes lighting drift and glare before extracting wavelet details.",
    ),
    "V3_Plus_VarianceGate": (
        "V3",
        "+ Smart Variance Gate",
        "V3 + NSR Gate",
        "Automatically mutes noisy sub-bands and yields interpretable per-part weights.",
    ),
    "V4_Plus_GuidedUp": (
        "V4",
        "+ Edge-Guided Upsampling",
        "V4 + Guided",
        "Snaps coarse anomaly blobs directly onto crisp Retinex object edges.",
    ),
    "V5_SpecGateAD_Full": (
        "V5",
        "SpecGate-AD (Full + Morph)",
        "V5 Full",
        "Adds smooth core-gated Top-Hat sharpening and 3x3 close-open cleanup.",
    ),
}


def read_png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        sig = f.read(24)
    if len(sig) < 24 or sig[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG: {path}")
    w, h = struct.unpack(">II", sig[16:24])
    return int(w), int(h)


def check_finite(val: float, context: str) -> float:
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Non-finite number ({val}) at {context}")
    return val


def load_csv_audited(name: str, numeric_cols: list[str]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    path = OUTPUTS_DIR / name
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    nan_count = 0
    for idx, row in enumerate(rows):
        for col in numeric_cols:
            raw = row.get(col, "")
            if raw is None or raw.strip() == "":
                nan_count += 1
                raise ValueError(f"Missing value in {name} row {idx} col {col}")
            val = float(raw)
            if math.isnan(val) or math.isinf(val):
                nan_count += 1
                raise ValueError(f"NaN/Inf in {name} row {idx} col {col}: {raw}")
    return rows, {"name": name, "rows": len(rows), "nanCount": nan_count}


def load_json_audited(name: str) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    path = OUTPUTS_DIR / name
    data = json.loads(path.read_text(encoding="utf-8"))
    nan_count = 0
    entry_count = 0
    for cat, weights in data.items():
        for band in SUBBAND_ORDER:
            if band not in weights:
                raise ValueError(f"Missing sub-band {band} in {name}:{cat}")
            val = float(weights[band])
            if math.isnan(val) or math.isinf(val):
                nan_count += 1
                raise ValueError(f"NaN/Inf in {name}:{cat}.{band}")
            entry_count += 1
    return data, {"name": name, "rows": len(data), "nanCount": nan_count}


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot compute mean of empty list")
    return sum(values) / len(values)


def r2(val: float) -> float:
    checked = check_finite(val, "round2")
    return float(Decimal(f"{checked:.10f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def metric_tuple(rows: list[dict[str, str]]) -> dict[str, float]:
    return {
        "iAuroc": r2(mean([float(r["I-AUROC"]) for r in rows])),
        "pAuroc": r2(mean([float(r["P-AUROC"]) for r in rows])),
        "aupro30": r2(mean([float(r["AUPRO@0.30"]) for r in rows])),
        "aupro05": r2(mean([float(r["AUPRO@0.05"]) for r in rows])),
        "boundaryF1": r2(mean([float(r["Boundary-F1"]) for r in rows])),
    }


def metric_delta(a: dict[str, float], b: dict[str, float], raw_a: list[dict[str, str]], raw_b: list[dict[str, str]]) -> dict[str, float]:
    # Compute deltas from unrounded means so displayed deltas match exact CSV differences.
    def diff(col: str) -> float:
        return r2(mean([float(r[col]) for r in raw_a]) - mean([float(r[col]) for r in raw_b]))

    _ = (a, b)
    return {
        "deltaIAuroc": diff("I-AUROC"),
        "deltaPAuroc": diff("P-AUROC"),
        "deltaAupro30": diff("AUPRO@0.30"),
        "deltaAupro05": diff("AUPRO@0.05"),
        "deltaBoundaryF1": diff("Boundary-F1"),
    }


def ts_literal(obj: Any, indent: int = 0) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def sync_figures() -> list[dict[str, Any]]:
    PUBLIC_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    result: list[dict[str, Any]] = []
    for spec in FIGURE_SPECS:
        src = PAPER_FIGURES_DIR / spec["filename"]
        dst = PUBLIC_FIGURES_DIR / spec["filename"]
        if not src.exists():
            raise FileNotFoundError(f"Missing source figure: {src}")
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        w, h = read_png_size(dst)
        entry = {
            **spec,
            "src": f"/figures/{spec['filename']}",
            "widthPx": w,
            "heightPx": h,
        }
        result.append(entry)
    return result


def build_benchmarks_ts(audit_files: list[dict[str, Any]]) -> str:
    baselines, a = load_csv_audited("baselines_mvtec.csv", METRIC_COLS + ["Mem_MB"])
    audit_files.append(a)
    specgate, a = load_csv_audited("specgate_mvtec.csv", METRIC_COLS + ["Mem_MB"])
    audit_files.append(a)
    ablation, a = load_csv_audited("ablation_mvtec.csv", METRIC_COLS + ["Mem_MB"])
    audit_files.append(a)
    sensitivity, a = load_csv_audited("sensitivity_results.csv", METRIC_COLS + ["Mem_MB"])
    audit_files.append(a)
    efficiency, a = load_csv_audited("efficiency_results.csv", ["Latency_ms", "FPS", "Mem_MB"])
    audit_files.append(a)
    visa, a = load_csv_audited("results_visa.csv", METRIC_COLS)
    audit_files.append(a)
    stress, a = load_csv_audited("stress_test_results.csv", METRIC_COLS)
    audit_files.append(a)
    mvtecad2, a = load_csv_audited("results_mvtecad2.csv", METRIC_COLS)
    audit_files.append(a)

    # 1. MVTec AD overall (K=1,2,5 x 5 methods)
    mvtec_combined = baselines + specgate
    method_order = ["PaDiM", "PatchCore", "AnomalyDINO", "NaiveWavelet-DINO", "SpecGate-AD"]
    mvtec_overall: list[dict[str, Any]] = []
    mvtec_wins_count = 0
    for k in (1, 2, 5):
        per_method: dict[str, dict[str, Any]] = {}
        for m in method_order:
            rows = [r for r in mvtec_combined if int(r["K"]) == k and r["Method"] == m]
            if len(rows) != 45:
                raise ValueError(f"Expected 45 MVTec rows for K={k} {m}, got {len(rows)}")
            mt = metric_tuple(rows)
            row_obj = {
                "k": k,
                "method": m,
                **mt,
                "memMb": r2(mean([float(r["Mem_MB"]) for r in rows])),
            }
            per_method[m] = row_obj
            mvtec_overall.append(row_obj)
        for metric_key in ("iAuroc", "pAuroc", "aupro30", "aupro05", "boundaryF1"):
            best = max(per_method[m][metric_key] for m in method_order)
            if per_method["SpecGate-AD"][metric_key] >= best:
                mvtec_wins_count += 1

    # 2. MVTec AD K=5 per-category SpecGate vs AnomalyDINO delta (all 15 cats)
    mvtec_cats = sorted({r["Category"] for r in specgate})
    mvtec_k5_deltas: list[dict[str, Any]] = []
    for cat in mvtec_cats:
        sg_rows = [r for r in specgate if int(r["K"]) == 5 and r["Category"] == cat]
        ad_rows = [r for r in baselines if int(r["K"]) == 5 and r["Method"] == "AnomalyDINO" and r["Category"] == cat]
        sg_m = metric_tuple(sg_rows)
        ad_m = metric_tuple(ad_rows)
        d = metric_delta(sg_m, ad_m, sg_rows, ad_rows)
        mvtec_k5_deltas.append(
            {
                "category": cat,
                "displayName": CATEGORY_META[cat]["displayName"],
                "specGate": sg_m,
                "anomalyDino": ad_m,
                **d,
            }
        )
    mvtec_k5_deltas.sort(key=lambda x: x["deltaAupro05"], reverse=True)
    mvtec_cat_wins = sum(1 for row in mvtec_k5_deltas if row["deltaAupro05"] > 0)

    # 3. Progressive Ablation V0..V5 (K=1,2,5)
    variant_order = list(ABLATION_META.keys())
    ablation_rows: list[dict[str, Any]] = []
    for k in (1, 2, 5):
        for var in variant_order:
            rows = [r for r in ablation if int(r["K"]) == k and r["Variant"] == var]
            if len(rows) != 45:
                raise ValueError(f"Expected 45 ablation rows for K={k} {var}, got {len(rows)}")
            vid, label, short_label, plain_note = ABLATION_META[var]
            ablation_rows.append(
                {
                    "k": k,
                    "variantId": vid,
                    "variant": var,
                    "label": label,
                    "shortLabel": short_label,
                    "plainNote": plain_note,
                    **metric_tuple(rows),
                    "memMb": r2(mean([float(r["Mem_MB"]) for r in rows])),
                }
            )

    # 4. VisA overall (K=1,5) + K=1 PCB micro-defect deltas
    cross_methods = ["PatchCore", "AnomalyDINO", "NaiveWavelet-DINO", "SpecGate-AD"]
    visa_overall: list[dict[str, Any]] = []
    for k in (1, 5):
        for m in cross_methods:
            rows = [r for r in visa if int(r["K"]) == k and r["Method"] == m]
            if len(rows) != 24:
                raise ValueError(f"Expected 24 VisA rows for K={k} {m}, got {len(rows)}")
            visa_overall.append(
                {
                    "dataset": "VisA",
                    "k": k,
                    "method": m,
                    **metric_tuple(rows),
                }
            )

    visa_pcb_deltas: list[dict[str, Any]] = []
    for cat in ("pcb1", "pcb2", "pcb3", "pcb4"):
        sg_rows = [r for r in visa if int(r["K"]) == 1 and r["Method"] == "SpecGate-AD" and r["Category"] == cat]
        ad_rows = [r for r in visa if int(r["K"]) == 1 and r["Method"] == "AnomalyDINO" and r["Category"] == cat]
        sg_m = metric_tuple(sg_rows)
        ad_m = metric_tuple(ad_rows)
        d = metric_delta(sg_m, ad_m, sg_rows, ad_rows)
        visa_pcb_deltas.append(
            {
                "category": cat,
                "specGate": sg_m,
                "anomalyDino": ad_m,
                **d,
            }
        )

    # 5. MVTec AD 2 overall (K=1,5)
    mvtecad2_overall: list[dict[str, Any]] = []
    for k in (1, 5):
        for m in cross_methods:
            rows = [r for r in mvtecad2 if int(r["K"]) == k and r["Method"] == m]
            if len(rows) != 14:
                raise ValueError(f"Expected 14 MVTec AD 2 rows for K={k} {m}, got {len(rows)}")
            mvtecad2_overall.append(
                {
                    "dataset": "MVTec AD 2",
                    "k": k,
                    "method": m,
                    **metric_tuple(rows),
                }
            )

    # 6. 10-Condition Stress Test
    stress_rows: list[dict[str, Any]] = []
    stress_aupro_wins = 0
    stress_bf1_wins_or_ties = 0
    for cond, label, group, severity in STRESS_META:
        methods_map: dict[str, dict[str, float]] = {}
        raw_map: dict[str, list[dict[str, str]]] = {}
        for m in cross_methods:
            rows = [r for r in stress if r["Corruption"] == cond and r["Method"] == m]
            if len(rows) != 8:
                raise ValueError(f"Expected 8 stress rows for {cond} {m}, got {len(rows)}")
            raw_map[m] = rows
            methods_map[m] = metric_tuple(rows)
        sg_pro = methods_map["SpecGate-AD"]["aupro05"]
        sg_bf1 = methods_map["SpecGate-AD"]["boundaryF1"]
        wins_pro = sg_pro >= max(methods_map[m]["aupro05"] for m in cross_methods)
        wins_bf1 = sg_bf1 >= max(methods_map[m]["boundaryF1"] for m in cross_methods)
        if wins_pro:
            stress_aupro_wins += 1
        if wins_bf1:
            stress_bf1_wins_or_ties += 1
        gain_pc = r2(mean([float(r["AUPRO@0.05"]) for r in raw_map["SpecGate-AD"]]) - mean([float(r["AUPRO@0.05"]) for r in raw_map["PatchCore"]]))
        gain_ad = r2(mean([float(r["AUPRO@0.05"]) for r in raw_map["SpecGate-AD"]]) - mean([float(r["AUPRO@0.05"]) for r in raw_map["AnomalyDINO"]]))
        stress_rows.append(
            {
                "condition": cond,
                "label": label,
                "group": group,
                "severity": severity,
                "methods": methods_map,
                "specGateWinsAupro05": wins_pro,
                "specGateWinsOrTiesBf1": wins_bf1,
                "gainVsPatchCoreAupro05": gain_pc,
                "gainVsAnomalyDinoAupro05": gain_ad,
            }
        )

    # 7. Sensitivity sweeps (tau, alpha, backbone) averaged over 4 dev cats
    grouped_sens: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    sens_order: list[tuple[str, str]] = []
    for r in sensitivity:
        key = (r["Sweep"], r["Value"])
        if key not in grouped_sens:
            sens_order.append(key)
        grouped_sens[key].append(r)

    sensitivity_rows: list[dict[str, Any]] = []
    for sweep, val in sens_order:
        rows = grouped_sens[(sweep, val)]
        if len(rows) != 4:
            raise ValueError(f"Expected 4 sensitivity rows for {sweep}={val}, got {len(rows)}")
        num_val: float | None = None
        if sweep in ("tau", "alpha"):
            num_val = float(val)
        sensitivity_rows.append(
            {
                "sweep": sweep,
                "value": val,
                "numericValue": num_val,
                "memMb": r2(mean([float(r["Mem_MB"]) for r in rows])),
                **metric_tuple(rows),
            }
        )

    # 8. Efficiency + strictly apples-to-apples 4-cat K=5 seed=0 dev AUPRO@0.05
    dev_set = set(DEV_SUBSET_CATEGORIES)
    efficiency_rows: list[dict[str, Any]] = []
    for r in efficiency:
        m = r["Method"]
        if m == "PatchCore":
            dev_rows = [x for x in baselines if x["Method"] == "PatchCore" and int(x["K"]) == 5 and int(x["Seed"]) == 0 and x["Category"] in dev_set]
        elif m == "AnomalyDINO":
            dev_rows = [x for x in baselines if x["Method"] == "AnomalyDINO" and int(x["K"]) == 5 and int(x["Seed"]) == 0 and x["Category"] in dev_set]
        elif m == "SpecGate-AD (ViT-S/14)":
            dev_rows = [x for x in sensitivity if x["Sweep"] == "backbone" and x["Value"] == "ViT-S/14" and x["Category"] in dev_set]
        elif m == "SpecGate-AD (ViT-B/14)":
            dev_rows = [x for x in specgate if int(x["K"]) == 5 and int(x["Seed"]) == 0 and x["Category"] in dev_set]
        else:
            raise ValueError(f"Unexpected method in efficiency_results.csv: {m}")
        if len(dev_rows) != 4:
            raise ValueError(f"Expected 4 dev rows for {m}, got {len(dev_rows)}")
        mt = metric_tuple(dev_rows)
        efficiency_rows.append(
            {
                "method": m,
                "latencyMs": r2(float(r["Latency_ms"])),
                "fps": r2(float(r["FPS"])),
                "memMb": r2(float(r["Mem_MB"])),
                "devAupro05": mt["aupro05"],
                "devIAuroc": mt["iAuroc"],
                "devBoundaryF1": mt["boundaryF1"],
                "devSubsetNote": "MVTec AD 4-cat dev subset (carpet, metal_nut, pill, transistor), K=5, seed 0",
            }
        )

    eff_vits = next(x for x in efficiency_rows if x["method"] == "SpecGate-AD (ViT-S/14)")
    glare_row = next(x for x in stress_rows if x["condition"] == "illum_glare")
    mvtec_k5_sg = next(x for x in mvtec_overall if x["k"] == 5 and x["method"] == "SpecGate-AD")
    mvtec_k5_padim = next(x for x in mvtec_overall if x["k"] == 5 and x["method"] == "PaDiM")
    mvtec_k5_pc = next(x for x in mvtec_overall if x["k"] == 5 and x["method"] == "PatchCore")

    headline_stats = {
        "mvtecSweepWins": mvtec_wins_count,
        "mvtecSweepTotal": 15,
        "mvtecK5CategoryWins": mvtec_cat_wins,
        "mvtecK5CategoryTotal": len(mvtec_k5_deltas),
        "stressAupro05Wins": stress_aupro_wins,
        "stressBf1WinsOrTies": stress_bf1_wins_or_ties,
        "stressConditionTotal": len(stress_rows),
        "glareGainVsAnomalyDino": glare_row["gainVsAnomalyDinoAupro05"],
        "glareGainVsPatchCore": glare_row["gainVsPatchCoreAupro05"],
        "vitSFps": eff_vits["fps"],
        "vitSMemMb": eff_vits["memMb"],
        "vitSLatencyMs": eff_vits["latencyMs"],
        "mvtecK5SpecGateAupro05": mvtec_k5_sg["aupro05"],
        "mvtecK5PatchCoreGain": r2(mvtec_k5_sg["aupro05"] - mvtec_k5_pc["aupro05"]),
        "padimMemoryRatioK5": round(mvtec_k5_padim["memMb"] / mvtec_k5_sg["memMb"], 1),
    }

    audit_summary = {
        "totalFiles": len(audit_files),
        "totalRows": sum(f["rows"] for f in audit_files),
        "nanCount": sum(f["nanCount"] for f in audit_files),
        "files": audit_files,
        "devSubsetCategories": DEV_SUBSET_CATEGORIES,
    }

    header = """// AUTO-GENERATED by web/scripts/sync-data.py — DO NOT EDIT BY HAND.
// Every metric is computed directly from <repo>/outputs/*.csv.

export interface MetricTuple {
  iAuroc: number;
  pAuroc: number;
  aupro30: number;
  aupro05: number;
  boundaryF1: number;
}

export type MvtecMethod =
  | 'PaDiM'
  | 'PatchCore'
  | 'AnomalyDINO'
  | 'NaiveWavelet-DINO'
  | 'SpecGate-AD';

export type CrossDatasetMethod = Exclude<MvtecMethod, 'PaDiM'>;

export interface MvtecOverallRow extends MetricTuple {
  k: 1 | 2 | 5;
  method: MvtecMethod;
  memMb: number;
}

export interface MvtecCategoryDelta {
  category: string;
  displayName: string;
  specGate: MetricTuple;
  anomalyDino: MetricTuple;
  deltaIAuroc: number;
  deltaPAuroc: number;
  deltaAupro30: number;
  deltaAupro05: number;
  deltaBoundaryF1: number;
}

export type AblationVariantId = 'V0' | 'V1' | 'V2' | 'V3' | 'V4' | 'V5';

export interface AblationRow extends MetricTuple {
  k: 1 | 2 | 5;
  variantId: AblationVariantId;
  variant: string;
  label: string;
  shortLabel: string;
  plainNote: string;
  memMb: number;
}

export interface CrossDatasetOverallRow extends MetricTuple {
  dataset: 'VisA' | 'MVTec AD 2';
  k: 1 | 5;
  method: CrossDatasetMethod;
}

export interface VisaPcbDeltaRow {
  category: 'pcb1' | 'pcb2' | 'pcb3' | 'pcb4';
  specGate: MetricTuple;
  anomalyDino: MetricTuple;
  deltaIAuroc: number;
  deltaPAuroc: number;
  deltaAupro30: number;
  deltaAupro05: number;
  deltaBoundaryF1: number;
}

export type StressConditionId =
  | 'clean'
  | 'illum_dark'
  | 'illum_glare'
  | 'illum_gradient'
  | 'gauss_10'
  | 'gauss_20'
  | 'gauss_30'
  | 'sp_1pct'
  | 'sp_3pct'
  | 'sp_5pct';

export interface StressConditionRow {
  condition: StressConditionId;
  label: string;
  group: 'clean' | 'illumination' | 'gaussian' | 'salt_pepper';
  severity: number;
  methods: Record<CrossDatasetMethod, MetricTuple>;
  specGateWinsAupro05: boolean;
  specGateWinsOrTiesBf1: boolean;
  gainVsPatchCoreAupro05: number;
  gainVsAnomalyDinoAupro05: number;
}

export interface SensitivitySweepRow extends MetricTuple {
  sweep: 'tau' | 'alpha' | 'backbone';
  value: string;
  numericValue: number | null;
  memMb: number;
}

export interface EfficiencyRow {
  method: 'PatchCore' | 'AnomalyDINO' | 'SpecGate-AD (ViT-S/14)' | 'SpecGate-AD (ViT-B/14)';
  latencyMs: number;
  fps: number;
  memMb: number;
  devAupro05: number;
  devIAuroc: number;
  devBoundaryF1: number;
  devSubsetNote: string;
}

export interface HeadlineStats {
  mvtecSweepWins: number;
  mvtecSweepTotal: number;
  mvtecK5CategoryWins: number;
  mvtecK5CategoryTotal: number;
  stressAupro05Wins: number;
  stressBf1WinsOrTies: number;
  stressConditionTotal: number;
  glareGainVsAnomalyDino: number;
  glareGainVsPatchCore: number;
  vitSFps: number;
  vitSMemMb: number;
  vitSLatencyMs: number;
  mvtecK5SpecGateAupro05: number;
  mvtecK5PatchCoreGain: number;
  padimMemoryRatioK5: number;
}

export interface CsvAuditSummary {
  totalFiles: number;
  totalRows: number;
  nanCount: number;
  files: ReadonlyArray<{ name: string; rows: number; nanCount: number }>;
  devSubsetCategories: readonly string[];
}
"""
    return (
        header
        + f"\nexport const MVTEC_OVERALL: readonly MvtecOverallRow[] = {ts_literal(mvtec_overall)};\n"
        + f"\nexport const MVTEC_K5_CATEGORY_DELTAS: readonly MvtecCategoryDelta[] = {ts_literal(mvtec_k5_deltas)};\n"
        + f"\nexport const ABLATION_MVTEC: readonly AblationRow[] = {ts_literal(ablation_rows)};\n"
        + f"\nexport const VISA_OVERALL: readonly CrossDatasetOverallRow[] = {ts_literal(visa_overall)};\n"
        + f"\nexport const VISA_K1_PCB_DELTAS: readonly VisaPcbDeltaRow[] = {ts_literal(visa_pcb_deltas)};\n"
        + f"\nexport const MVTECAD2_OVERALL: readonly CrossDatasetOverallRow[] = {ts_literal(mvtecad2_overall)};\n"
        + f"\nexport const STRESS_TEST_RESULTS: readonly StressConditionRow[] = {ts_literal(stress_rows)};\n"
        + f"\nexport const SENSITIVITY_SWEEPS: readonly SensitivitySweepRow[] = {ts_literal(sensitivity_rows)};\n"
        + f"\nexport const EFFICIENCY_RESULTS: readonly EfficiencyRow[] = {ts_literal(efficiency_rows)};\n"
        + f"\nexport const HEADLINE_STATS: HeadlineStats = {ts_literal(headline_stats)};\n"
        + f"\nexport const CSV_AUDIT_SUMMARY: CsvAuditSummary = {ts_literal(audit_summary)};\n"
    )


def build_gate_weights_ts(audit_files: list[dict[str, Any]]) -> str:
    mvtec_json, a1 = load_json_audited("gate_weights_mvtec.json")
    mvtec2_json, a2 = load_json_audited("gate_weights_mvtecad2.json")
    audit_files.extend([a1, a2])

    def build_profiles(raw: dict[str, dict[str, float]], dataset_label: str, prefix: str) -> list[dict[str, Any]]:
        profiles: list[dict[str, Any]] = []
        for cat in sorted(raw.keys()):
            w_raw = raw[cat]
            weights = {band: float(w_raw[band]) for band in SUBBAND_ORDER}
            l1 = round(weights["LH1"] + weights["HL1"] + weights["HH1"], 6)
            l2 = round(weights["LH2"] + weights["HL2"] + weights["HH2"], 6)
            l3 = round(weights["LL3"] + weights["LH3"] + weights["HL3"] + weights["HH3"], 6)
            total = l1 + l2 + l3
            if not (0.999 <= total <= 1.001):
                raise ValueError(f"Gate weights for {dataset_label}:{cat} sum to {total}")
            dominant = max(SUBBAND_ORDER, key=lambda b: weights[b])
            quietest = min(SUBBAND_ORDER, key=lambda b: weights[b])
            meta = CATEGORY_META[cat]
            profiles.append(
                {
                    "id": f"{prefix}:{cat}",
                    "category": cat,
                    "displayName": meta["displayName"],
                    "dataset": dataset_label,
                    "surfaceArchetype": meta["archetype"],
                    "weights": weights,
                    "l1Sum": l1,
                    "l2Sum": l2,
                    "l3Sum": l3,
                    "dominantSubband": dominant,
                    "quietestSubband": quietest,
                    "takeaway": meta["takeaway"],
                }
            )
        return profiles

    mvtec_profiles = build_profiles(mvtec_json, "MVTec AD", "mvtec")
    mvtec2_profiles = build_profiles(mvtec2_json, "MVTec AD 2", "mvtecad2")
    all_profiles = mvtec_profiles + mvtec2_profiles

    if len(mvtec_profiles) != 15 or len(mvtec2_profiles) != 7:
        raise ValueError(f"Expected 15+7 gate profiles, got {len(mvtec_profiles)}+{len(mvtec2_profiles)}")

    header = """// AUTO-GENERATED by web/scripts/sync-data.py — DO NOT EDIT BY HAND.
// Exact learned NSR Variance-Gate weights (K=5, seed 0) from Tesla T4 runs.

export type SubbandKey =
  | 'LH1'
  | 'HL1'
  | 'HH1'
  | 'LH2'
  | 'HL2'
  | 'HH2'
  | 'LL3'
  | 'LH3'
  | 'HL3'
  | 'HH3';

export type GateDatasetLabel = 'MVTec AD' | 'MVTec AD 2';

export type SurfaceArchetype = 'smooth' | 'textured' | 'anisotropic' | 'organic';

export interface CategoryGateProfile {
  id: string;
  category: string;
  displayName: string;
  dataset: GateDatasetLabel;
  surfaceArchetype: SurfaceArchetype;
  weights: Record<SubbandKey, number>;
  l1Sum: number;
  l2Sum: number;
  l3Sum: number;
  dominantSubband: SubbandKey;
  quietestSubband: SubbandKey;
  takeaway: string;
}
"""
    return (
        header
        + f"\nexport const SUBBAND_ORDER: readonly SubbandKey[] = {ts_literal(SUBBAND_ORDER)};\n"
        + f"\nexport const GATE_WEIGHTS_MVTEC: readonly CategoryGateProfile[] = {ts_literal(mvtec_profiles)};\n"
        + f"\nexport const GATE_WEIGHTS_MVTECAD2: readonly CategoryGateProfile[] = {ts_literal(mvtec2_profiles)};\n"
        + f"\nexport const ALL_GATE_WEIGHTS: readonly CategoryGateProfile[] = {ts_literal(all_profiles)};\n"
    )


def build_explanations_ts(figures: list[dict[str, Any]]) -> str:
    pipeline_stages = [
        {
            "step": 1,
            "id": "shadow-eraser",
            "plainTitle": "Erase Shadows & Glare",
            "researchTitle": "Multi-Scale Retinex (MSR) Illumination Normalization",
            "analogy": "Like putting on smart polarized glasses that strip away room glare while keeping scratches crisp.",
            "plainSummary": (
                "Factory lighting changes constantly—dark corners, shiny reflections, and harsh spotlights. "
                "We flatten uneven brightness across three blur scales so a shadow never pretends to be a crack, "
                "while a separate color eye still catches stains."
            ),
            "researchSummary": (
                "Applies log-ratio Multi-Scale Retinex across three Gaussian scales with regularization eps=0.05, "
                "followed by robust median/IQR normalization clipped to [-3.5, 3.5]. Stream A (DINOv2) retains "
                "original RGB so macroscopic color stains remain detectable."
            ),
            "equation": "R(x) = (1/3) sum_s [log(I(x) + eps) - log(G_s * I(x) + eps)],  eps = 0.05",
            "keyParam": "eps = 0.05, clip = [-3.5, 3.5]",
            "outputShape": "Normalized reflectance map (full-res luminance)",
        },
        {
            "step": 2,
            "id": "microscope-bands",
            "plainTitle": "Split Into Micro-Details",
            "researchTitle": "Unit-L1 3-Level 2D Haar DWT + Top-k Peak Pooling",
            "analogy": "Like swapping from a magnifying glass to a microscope, sorting details by size and direction.",
            "plainSummary": (
                "Standard AI chops photos into big 14x14-pixel squares, blurring out 2-pixel hairline scratches. "
                "Our wavelet splitter divides the image into 10 detail bands—tiny, medium, and broad—covering "
                "horizontal, vertical, and diagonal edges aligned to the exact same grid."
            ),
            "researchSummary": (
                "Computes a 3-level 2D Haar DWT with uniform 0.25 scaling (unit-L1 gain, eliminating 2x/4x/8x LL "
                "inflation). Each of the 10 sub-bands is pooled to match the semantic patch grid via mean, std, "
                "and impulse-resistant top-k peak pooling (k=2 on Levels 1-2, k=1 on Level 3)."
            ),
            "equation": "f in {LL, LH, HL, HH} scaled by 0.25;  pool = [mean, top-k(k=2 L1-L2, 1 L3), std]",
            "keyParam": "Unit-L1 0.25 Haar, top-k peak (k=2)",
            "outputShape": "10 sub-band tensors aligned to semantic grid",
        },
        {
            "step": 3,
            "id": "smart-volume-knobs",
            "plainTitle": "Auto-Mute Normal Texture",
            "researchTitle": "Dimensionless NSR Variance-Gated Dual-Domain Fusion",
            "analogy": "Like smart noise-canceling headphones: silence the normal hum, amplify only unusual clicks.",
            "plainSummary": (
                "Every normal part has its own natural look. Smooth metal has almost zero chatter, so we turn its "
                "micro-scratch knob way up; bumpy hazelnut shells are noisy everywhere, so we turn their fine knob "
                "down—learned purely from 1 to 5 normal photos with zero broken examples."
            ),
            "researchSummary": (
                "Uses Leave-One-Shot-Out matching (K>=2) or 3x3-excluded non-local self-matching (K=1) to estimate "
                "tail-robust noise floor sigma_rob = max(std, (q95 - mu)/1.645). Dividing by RMS signal spread S_{s,b} "
                "yields dimensionless NSR rho, mapped via softmax(-tau * rho_tilde) and fused with tanh-capped Z-scores."
            ),
            "equation": "rho = (mu + sigma_rob) / (S + 0.05),  g = softmax(-tau * rho_tilde),  A = alpha*Z_sem + (1-alpha)*A_spec",
            "keyParam": "tau = 2.0, alpha = 0.75, c = 5.0",
            "outputShape": "Calibrated coarse anomaly map + decoupled image score",
        },
        {
            "step": 4,
            "id": "edge-tracer",
            "plainTitle": "Trace Crisp Edges",
            "researchTitle": "Residual Guided Upsampling + Core-Gated Morphological Top-Hat",
            "analogy": "Like tracing a highlighter cleanly inside the ink lines instead of smudging a fuzzy marker blob.",
            "plainSummary": (
                "Instead of stretching a blurry heatmap over the photo, we snap anomaly highlights directly to the "
                "real object edges, sharpen the centers of true thin scratches, and sweep away stray single-pixel "
                "specks so operators see one clear verdict and crisp outline."
            ),
            "researchSummary": (
                "Blends pre-smoothed coarse map S with fast O(N) Retinex-guided upsampling "
                "(r=4, eps=0.10, lambda=0.45), multiplies by (1 + beta*c_L1*core*T_smooth) using a "
                "smooth-envelope (sigma=1.5), core-gated White+Black Top-Hat prior (r=2, beta=0.12) "
                "damped quadratically by learned L1 gate confidence, and cleans with 3x3 close-then-open "
                "plus sigma=1.0 anti-aliasing."
            ),
            "equation": "R = (1-lambda)*S + lambda*Guided(I_ret, S);  Out = Open(Close(R*(1 + beta*c_L1*core*T_smooth)))",
            "keyParam": "r = 4, eps = 0.10, lambda = 0.45, beta = 0.12",
            "outputShape": "Full-resolution crisp pixel map + PASS/DEFECT verdict",
        },
    ]

    subband_explanations = [
        {
            "key": "LH1",
            "level": 1,
            "orientation": "LH",
            "friendlyName": "Tiny Horizontal Scratches (LH1)",
            "shortFriendlyName": "Tiny Horiz. (LH1)",
            "plainDescription": "Catches ultra-thin horizontal cracks, cuts, and missing horizontal wires at 2-pixel scale.",
            "researchDescription": "Level-1 Low-High Haar sub-band capturing fine horizontal intensity transitions.",
            "detects": "Thin horizontal scratches, hairline slits, cross-vertical seams",
            "noiseRisk": "medium",
        },
        {
            "key": "HL1",
            "level": 1,
            "orientation": "HL",
            "friendlyName": "Tiny Vertical Scratches (HL1)",
            "shortFriendlyName": "Tiny Vert. (HL1)",
            "plainDescription": "Catches ultra-thin vertical lines, splits, and score marks—muted automatically on brushed metal.",
            "researchDescription": "Level-1 High-Low Haar sub-band capturing fine vertical edge discontinuities.",
            "detects": "Thin vertical cracks, hairlines, missing vertical fibers",
            "noiseRisk": "medium",
        },
        {
            "key": "HH1",
            "level": 1,
            "orientation": "HH",
            "friendlyName": "Tiny Diagonal Scratches (HH1)",
            "shortFriendlyName": "Tiny Diag. (HH1)",
            "plainDescription": "Most sensitive microscope band for 2-pixel pinholes, sharp dings, and diagonal scratches on smooth parts.",
            "researchDescription": "Level-1 High-High Haar sub-band capturing diagonal corners, pinholes, and finest texture chatter.",
            "detects": "Pinholes, micro-chips, diagonal scratches, sharp specks",
            "noiseRisk": "high",
        },
        {
            "key": "LH2",
            "level": 2,
            "orientation": "LH",
            "friendlyName": "Medium Horizontal Defects (LH2)",
            "shortFriendlyName": "Med. Horiz. (LH2)",
            "plainDescription": "Spots wider horizontal cracks, tears, and misaligned bands across mid-sized neighborhoods.",
            "researchDescription": "Level-2 Low-High Haar sub-band capturing intermediate horizontal edges.",
            "detects": "Wider horizontal tears, print smears, frayed rows",
            "noiseRisk": "medium",
        },
        {
            "key": "HL2",
            "level": 2,
            "orientation": "HL",
            "friendlyName": "Medium Vertical Defects (HL2)",
            "shortFriendlyName": "Med. Vert. (HL2)",
            "plainDescription": "Spots mid-width vertical dents, creases, and missing ribs—often stays reliable on patterned cloth.",
            "researchDescription": "Level-2 High-Low Haar sub-band capturing intermediate vertical structure.",
            "detects": "Vertical creases, edge dents, chipped side walls",
            "noiseRisk": "medium",
        },
        {
            "key": "HH2",
            "level": 2,
            "orientation": "HH",
            "friendlyName": "Medium Diagonal Marks (HH2)",
            "shortFriendlyName": "Med. Diag. (HH2)",
            "plainDescription": "Picks up medium chips, small holes, and rough scuffs too big for Level-1 yet too small for AI patches.",
            "researchDescription": "Level-2 High-High Haar sub-band capturing intermediate diagonal/corner anomalies.",
            "detects": "Small chips, scuffs, pitting, corner nicks",
            "noiseRisk": "medium",
        },
        {
            "key": "LL3",
            "level": 3,
            "orientation": "LL",
            "friendlyName": "Overall Brightness & Stains (LL3)",
            "shortFriendlyName": "Brightness (LL3)",
            "plainDescription": "Tracks broad shading, big blotches, or overall missing chunks—kept healthy by unit-L1 scaling.",
            "researchDescription": "Level-3 Low-Low approximation band representing coarse normalized reflectance intensity.",
            "detects": "Large stains, missing chunks, broad dents, shape shifts",
            "noiseRisk": "low",
        },
        {
            "key": "LH3",
            "level": 3,
            "orientation": "LH",
            "friendlyName": "Broad Horizontal Contours (LH3)",
            "shortFriendlyName": "Broad Horiz. (LH3)",
            "plainDescription": "Monitors large horizontal outlines and bends, staying steady even on rough organic shells.",
            "researchDescription": "Level-3 Low-High coarse Haar band encoding macroscopic horizontal contours.",
            "detects": "Bent edges, large horizontal warping, coarse tears",
            "noiseRisk": "low",
        },
        {
            "key": "HL3",
            "level": 3,
            "orientation": "HL",
            "friendlyName": "Broad Vertical Contours (HL3)",
            "shortFriendlyName": "Broad Vert. (HL3)",
            "plainDescription": "Monitors large vertical silhouettes and deep grooves—helps catch warped parts without fine chatter.",
            "researchDescription": "Level-3 High-Low coarse Haar band encoding macroscopic vertical contours.",
            "detects": "Warped profiles, deep vertical cuts, large missing tabs",
            "noiseRisk": "low",
        },
        {
            "key": "HH3",
            "level": 3,
            "orientation": "HH",
            "friendlyName": "Broad Surface Roughness (HH3)",
            "shortFriendlyName": "Roughness (HH3)",
            "plainDescription": "Captures coarse irregular patches, big dents, or foreign blobs while ignoring pixel-level grain.",
            "researchDescription": "Level-3 High-High coarse Haar band capturing large diagonal/blob discontinuities.",
            "detects": "Foreign blobs, broad bruises, coarse texture breaks",
            "noiseRisk": "low",
        },
    ]

    sample_presets = [
        {
            "id": "metal_nut",
            "name": "Metal Nut",
            "datasetTag": "MVTec AD",
            "surfaceArchetype": "smooth",
            "plainDescription": "Smooth machined steel hex nut with a clean central borehole.",
            "watchFor": "Thin scratches across the flat ring, edge nicks, or flipped plating.",
            "typicalGateNote": "Very high L1 sensitivity (real Tesla T4 metal_nut: 49.8% L1, 29.4% HH1).",
            "researchNote": "Smooth isotropic reflectance yields low NSR in L1 bands and maximal HH1 weight.",
            "defaultDefectHint": "Try painting a thin Scratch across the shiny ring or flipping on Harsh Glare.",
        },
        {
            "id": "pill",
            "name": "Pill",
            "datasetTag": "MVTec AD",
            "surfaceArchetype": "smooth",
            "plainDescription": "Smooth coated pharmaceutical tablet with subtle bevel lighting.",
            "watchFor": "Hairline cracks, chipped edges, or discolored speckles.",
            "typicalGateNote": "Highest HH1 weight in the study (real Tesla T4 pill: 31.4% HH1, 47.4% L1).",
            "researchNote": "Low micro-texture variance makes Level-1 diagonal energy ideal for fine cracks.",
            "defaultDefectHint": "Test Lighting Gradient to watch Retinex suppress uneven shading.",
        },
        {
            "id": "carpet",
            "name": "Carpet",
            "datasetTag": "MVTec AD",
            "surfaceArchetype": "textured",
            "plainDescription": "Tightly woven fabric fibers with natural random surface chatter.",
            "watchFor": "Cuts, pulled threads, or dark oil stains hidden inside fibers.",
            "typicalGateNote": "Suppresses broad brightness drift (real Tesla T4 carpet: LL3 just 3.8%).",
            "researchNote": "Stochastic fiber weave tests noise-floor estimation vs. naive wavelet false alarms.",
            "defaultDefectHint": "Raise Camera Noise to σ=20 and compare SpecGate-AD vs. Naive Wavelet.",
        },
        {
            "id": "sheet_metal",
            "name": "Sheet Metal",
            "datasetTag": "MVTec AD 2",
            "surfaceArchetype": "anisotropic",
            "plainDescription": "Vertically brushed metal panel with parallel hairline machining streaks.",
            "watchFor": "Cross-grain scratches, sharp dents, or dark gouges cutting across lines.",
            "typicalGateNote": "Directional weighting (real Tesla T4 sheet_metal: HL1 13.8% vs. LH1 9.9%).",
            "researchNote": "Anisotropic vertical brushing tests orientation-specific Haar gating.",
            "defaultDefectHint": "Draw a horizontal scratch across the vertical grain to trigger a crisp hit.",
        },
        {
            "id": "pcb",
            "name": "Circuit Board (PCB)",
            "datasetTag": "VisA",
            "surfaceArchetype": "smooth",
            "plainDescription": "Precision green board with thin copper traces and solder pads.",
            "watchFor": "Tiny broken traces, solder bridges, or missing micro-pads.",
            "typicalGateNote": "Inspired by VisA K=1 PCB wins (pcb3 +7.73, pcb2 +3.70, pcb1 +1.58 AUPRO@0.05).",
            "researchNote": "Sub-patch micro-defects where 14x14 ViT patch pooling alone loses thin gaps.",
            "defaultDefectHint": "Switch to V0 AnomalyDINO vs. V5 Full inside Advanced Lab Controls.",
        },
        {
            "id": "walnut",
            "name": "Walnut Shell",
            "datasetTag": "MVTec AD 2",
            "surfaceArchetype": "organic",
            "plainDescription": "Deeply wrinkled organic shell with bumpy ridges everywhere.",
            "watchFor": "Real cracks, smashed corners, or discolored rot patches.",
            "typicalGateNote": "Mutes noisy HH1 (real Tesla T4 walnuts: HH1 4.2%, Level-3 44.7%).",
            "researchNote": "Extreme natural high-frequency variance demonstrates HH1 damping and L3 stability.",
            "defaultDefectHint": "Inspect Live Gate Weights—HH1 drops dramatically compared to Metal Nut.",
        },
    ]

    faq_items = [
        {
            "id": "faq-novelty",
            "question": "If it uses DINOv2, what did SpecGate-AD actually invent?",
            "shortAnswer": "DINOv2 is the shared frozen eyes; SpecGate-AD adds the microscope, auto-muting gate, and crisp edge tracer.",
            "plainAnswer": (
                "Think of DINOv2 as a standard camera lens that everyone uses as a baseline—it recognizes big "
                "objects well, but blurs out 2-pixel hairline scratches and struggles with glare and noisy textures. "
                "SpecGate-AD adds three new pieces on top: shadow-erasing Retinex + micro-detail wavelets, "
                "automatic per-part noise muting learned from normal photos alone, and crisp edge-guided refinement."
            ),
            "researchAnswer": (
                "DINOv2 serves purely as the frozen semantic baseline (V0 AnomalyDINO), analogous to WideResNet-50 "
                "in PatchCore. Our three novel contributions—unit-L1 Top-2 peak-pooled Retinex+Haar fusion, "
                "dimensionless NSR Variance-Gated weighting via internal self-matching, and residual Guided + "
                "core-gated Top-Hat refinement—produce a 15/15 #1 sweep on MVTec AD (+1.05/+1.44/+1.07 AUPRO@0.05) "
                "and 10/10 #1 on the Stress Test (+1.99 on glare)."
            ),
            "metricProof": "15/15 #1 MVTec AD sweep · 10/10 Stress-Test wins",
        },
        {
            "id": "faq-no-training",
            "question": "Why not just train a deep neural network on broken parts?",
            "shortAnswer": "Real factories often have zero broken examples when launching a new product.",
            "plainAnswer": (
                "Training a traditional defect-finder requires hundreds of labeled photos of every possible break—"
                "and it can still miss a brand-new defect type it has never seen before. SpecGate-AD needs only "
                "1 to 5 normal photos, enrolls a new part in under 2 seconds, and flags anything unusual."
            ),
            "researchAnswer": (
                "Supervised segmentation fails under unseen defect modes and data scarcity. Operating strictly in "
                "the training-free few-shot regime (K in {1, 2, 5}, zero defective shots), SpecGate-AD stores a "
                "compact 1.62-8.09 MB memory bank and generalizes instantly to arbitrary unseen anomalies."
            ),
            "metricProof": "0 training epochs · 1.62–8.09 MB memory bank",
        },
        {
            "id": "faq-one-shot-gate",
            "question": "How can smart noise-muting learn variance from just 1 normal photo?",
            "shortAnswer": "It compares every spot on the photo against other spots on the exact same photo.",
            "plainAnswer": (
                "When you give 2–5 normal photos, it compares each photo against the others. When you give just "
                "1 normal photo, it checks how well each tiny patch matches other patches elsewhere on that same "
                "part (skipping its immediate neighbors). Even in one single carpet photo, fibers look busy everywhere; "
                "in one metal nut photo, flat metal stays calm everywhere."
            ),
            "researchAnswer": (
                "For K>=2, internal residuals use Leave-One-Shot-Out cross-matching across support shots. For K=1, "
                "non-local spatial self-matching excludes each patch's 3x3 local neighborhood, yielding tail-robust "
                "sigma_rob = max(std, (q95 - mu)/1.645) and dimensionless NSR rho_{s,b} consistently at 1-shot."
            ),
            "metricProof": "K=1 MVTec AD: 69.19 AUPRO@0.05 (+1.05 vs. AnomalyDINO)",
        },
        {
            "id": "faq-wavelets-vs-fft",
            "question": "Why use Haar wavelets instead of Fourier Transform (FFT)?",
            "shortAnswer": "FFT tells you a scratch exists somewhere; wavelets tell you exact size, angle, and pixel location.",
            "plainAnswer": (
                "An FFT mixes the whole photo together—great for counting ripples, terrible for pointing a finger "
                "at where a 3-pixel crack sits. Haar wavelets work like tiny local rulers that keep the exact map "
                "position while sorting horizontal, vertical, and diagonal details in a single ultra-fast pass."
            ),
            "researchAnswer": (
                "Global FFT sacrifices spatial localization. A 3-level unit-L1 (0.25-scaled) orthogonal 2D Haar DWT "
                "is O(N), preserves exact dyadic spatial alignment to the semantic patch grid (8x8/4x4/2x2 blocks), "
                "and decouples horizontal (LH), vertical (HL), and diagonal/point (HH) orientations without extra "
                "Gabor hyperparameter tuning."
            ),
            "metricProof": "O(N) 3-level unit-L1 Haar · 32.5 FPS on ViT-S/14",
        },
        {
            "id": "faq-retinex-color",
            "question": "If Retinex erases shadows, won't it accidentally erase color stains too?",
            "shortAnswer": "No—because the main semantic eye still looks at the untouched original color photo.",
            "plainAnswer": (
                "That is the superpower of using two eyes in parallel. Eye A sees original RGB colors so oil stains, "
                "discoloration, and wrong labels get caught immediately. Eye B uses Retinex purely to read surface "
                "scratches and geometry without getting fooled by dark rooms or glare."
            ),
            "researchAnswer": (
                "Dual-domain decoupling feeds unmodified RGB images to frozen DINOv2 (Z_sem) while applying "
                "log-ratio Multi-Scale Retinex only to the spectral branch (A_spec). Fusing alpha*Z_sem + "
                "(1-alpha)*A_spec (alpha=0.75) retains full chromatic/semantic anomaly sensitivity alongside "
                "illumination-invariant geometric precision."
            ),
            "metricProof": "illum_glare: 68.56 AUPRO@0.05 (+28.24 vs. PatchCore)",
        },
        {
            "id": "faq-aupro05",
            "question": "Why measure AUPRO@0.05 and Boundary-F1 instead of just plain accuracy?",
            "shortAnswer": "A photo can be 99.9% healthy—missing a tiny 0.1% scratch still looks like 99.9% pixel accuracy!",
            "plainAnswer": (
                "If a crack covers only 100 pixels on a huge part, a lazy detector that misses the crack entirely "
                "still scores sky-high on ordinary pixel metrics. Strict AUPRO@0.05 treats every tiny defect "
                "equally while allowing at most 5% false-alarm area, and Boundary-F1 checks whether the outline "
                "hugs the real crack instead of painting a giant blurry circle."
            ),
            "researchAnswer": (
                "MVTec AD 2 designates AUPRO@0.05 (region-weighted overlap integrated only up to 5% FPR) as the "
                "official strict localization metric to eliminate class-imbalance optimism. Boundary-F1 directly "
                "evaluates 2-px contour sharpness gained from guided and morphological refinement."
            ),
            "metricProof": "MVTec AD 2 K=5 AUPRO@0.05: 41.15 (+29.64 vs. PatchCore)",
        },
        {
            "id": "faq-single-config",
            "question": "Did you hand-tune settings for each factory part to get #1?",
            "shortAnswer": "Never—one single frozen configuration ran across every dataset, category, and stress test.",
            "plainAnswer": (
                "Hand-tweaking knobs per product would cheat real-world deployment. Every single number on this "
                "page—all 15 MVTec AD parts, 12 VisA parts, 7 MVTec AD 2 parts, and 10 harsh lighting/noise tests—"
                "comes from one fixed set of default settings. Moving the gate knob anywhere from 0.5 to 8.0 barely "
                "changes accuracy by a tenth of a point."
            ),
            "researchAnswer": (
                "All CSVs were produced by one fixed global SpecGateConfig v0.3 (alpha=0.75, tau=2.0, "
                "retinex_eps=0.05, spectral_z_cap=5.0, guided_eps=0.10, blend=0.45, beta=0.12). Sensitivity "
                "sweeps over tau in [0.5, 8.0] vary only 96.74-96.76 I-AUROC and 78.69-78.84 AUPRO@0.05."
            ),
            "metricProof": "tau in [0.5, 8.0]: 78.69–78.84 AUPRO@0.05 (4-cat dev)",
        },
        {
            "id": "faq-limitations",
            "question": "What are the honest limitations and where could it still stumble?",
            "shortAnswer": "Blurry translucent edges, extreme mirror glare, and pure counting/layout puzzles.",
            "plainAnswer": (
                "Good science admits trade-offs! On soft translucent parts like fruit jelly and glass vials, gentle "
                "blurring slightly beats sharp edge tracing on contour F1—even while SpecGate-AD still wins strict "
                "AUPRO@0.05. It also focuses on local surface defects rather than counting logic (like '3 screws "
                "instead of 4'), and blinding mirror glare remains tough without polarized cameras."
            ),
            "researchAnswer": (
                "Three documented trade-offs: (1) On MVTec AD 2 translucent/diffuse parts, NaiveWavelet-DINO edges "
                "2-px Boundary-F1 at K=5 (16.02 vs. 15.03), though SpecGate-AD leads official AUPRO@0.05 (41.15 vs. "
                "40.74). (2) On clean studio MVTec AD, V2->V3 sits within +/-0.04 pts while providing physical gate "
                "interpretability and MVTec AD 2 stability. (3) Logical/count anomalies need global relational modeling."
            ),
            "metricProof": "MVTec AD 2 K=5: 41.15 AUPRO@0.05 vs. 15.03/16.02 BF1",
        },
    ]

    surface_analogy = {
        "smooth": {
            "label": "Smooth Machined Metal",
            "categoryRef": "metal_nut",
            "l1Pct": 49.8,
            "l2Pct": 33.6,
            "l3Pct": 16.6,
            "hh1Pct": 29.4,
            "summary": "Calm surface with zero background chatter—SpecGate-AD cranks HH1 wide open to catch 2-pixel hairline scratches.",
        },
        "rough": {
            "label": "Chaotic Organic Shell",
            "categoryRef": "hazelnut",
            "l1Pct": 21.4,
            "l2Pct": 32.7,
            "l3Pct": 45.9,
            "hh1Pct": 4.1,
            "summary": "Naturally bumpy everywhere—SpecGate-AD turns HH1 down 7x and listens to calmer broad structure to prevent false alarms.",
        },
    }

    header = """// AUTO-GENERATED by web/scripts/sync-data.py — DO NOT EDIT BY HAND.
// Plain-English and Research/Math copy aligned with SpecGate-AD v0.3 and Tesla T4 outputs.

import type { SubbandKey, SurfaceArchetype } from './gateWeights';

export type SamplePresetId =
  | 'metal_nut'
  | 'pill'
  | 'carpet'
  | 'sheet_metal'
  | 'pcb'
  | 'walnut';

export interface PipelineStageInfo {
  step: 1 | 2 | 3 | 4;
  id: string;
  plainTitle: string;
  researchTitle: string;
  analogy: string;
  plainSummary: string;
  researchSummary: string;
  equation: string;
  keyParam: string;
  outputShape: string;
}

export interface SubbandExplanation {
  key: SubbandKey;
  level: 1 | 2 | 3;
  orientation: 'LL' | 'LH' | 'HL' | 'HH';
  friendlyName: string;
  shortFriendlyName: string;
  plainDescription: string;
  researchDescription: string;
  detects: string;
  noiseRisk: 'low' | 'medium' | 'high';
}

export interface SamplePresetInfo {
  id: SamplePresetId;
  name: string;
  datasetTag: string;
  surfaceArchetype: SurfaceArchetype;
  plainDescription: string;
  watchFor: string;
  typicalGateNote: string;
  researchNote: string;
  defaultDefectHint: string;
}

export interface FaqItem {
  id: string;
  question: string;
  shortAnswer: string;
  plainAnswer: string;
  researchAnswer: string;
  metricProof: string;
}

export interface FigureMetadata {
  id: string;
  filename: string;
  src: string;
  title: string;
  shortLabel: string;
  tag: string;
  widthPx: number;
  heightPx: number;
  laymanCaption: string;
  researchCaption: string;
}

export interface SurfaceAnalogyItem {
  label: string;
  categoryRef: string;
  l1Pct: number;
  l2Pct: number;
  l3Pct: number;
  hh1Pct: number;
  summary: string;
}
"""
    return (
        header
        + f"\nexport const PIPELINE_STAGES: readonly PipelineStageInfo[] = {ts_literal(pipeline_stages)};\n"
        + f"\nexport const SUBBAND_EXPLANATIONS: readonly SubbandExplanation[] = {ts_literal(subband_explanations)};\n"
        + f"\nexport const SAMPLE_PRESETS: readonly SamplePresetInfo[] = {ts_literal(sample_presets)};\n"
        + f"\nexport const FAQ_ITEMS: readonly FaqItem[] = {ts_literal(faq_items)};\n"
        + f"\nexport const FIGURES_METADATA: readonly FigureMetadata[] = {ts_literal(figures)};\n"
        + f"\nexport const SURFACE_ANALOGY: {{ smooth: SurfaceAnalogyItem; rough: SurfaceAnalogyItem }} = {ts_literal(surface_analogy)};\n"
    )


def build_index_ts() -> str:
    return """// AUTO-GENERATED by web/scripts/sync-data.py — DO NOT EDIT BY HAND.
export * from './benchmarks';
export * from './gateWeights';
export * from './explanations';
"""


def main() -> None:
    missing = [name for name in SOURCE_FILES if not (OUTPUTS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected output files: {missing}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    figures = sync_figures()

    audit_files: list[dict[str, Any]] = []
    gate_weights_ts = build_gate_weights_ts(audit_files)
    benchmarks_ts = build_benchmarks_ts(audit_files)

    total_files = len(audit_files)
    total_rows = sum(f["rows"] for f in audit_files)
    total_nans = sum(f["nanCount"] for f in audit_files)
    if total_files != len(SOURCE_FILES) or total_nans != 0:
        raise ValueError(f"Audit check failed: files={total_files}, nans={total_nans}")

    explanations_ts = build_explanations_ts(figures)
    index_ts = build_index_ts()

    (DATA_DIR / "benchmarks.ts").write_text(benchmarks_ts, encoding="utf-8")
    (DATA_DIR / "gateWeights.ts").write_text(gate_weights_ts, encoding="utf-8")
    (DATA_DIR / "explanations.ts").write_text(explanations_ts, encoding="utf-8")
    (DATA_DIR / "index.ts").write_text(index_ts, encoding="utf-8")

    print(f"Synced {len(figures)} figures -> {PUBLIC_FIGURES_DIR}")
    print(f"Audited {total_files} data files ({total_rows} records, {total_nans} NaNs):")
    for f in audit_files:
        print(f"  - {f['name']}: {f['rows']} rows, {f['nanCount']} NaNs")
    print(f"Wrote benchmarks.ts, gateWeights.ts, explanations.ts, index.ts -> {DATA_DIR}")


if __name__ == "__main__":
    main()
