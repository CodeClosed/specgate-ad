"""Publication-ready 300 DPI plotting utilities for SpecGate-AD (Notebook 6)."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .config import SUBBAND_NAMES


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def plot_qualitative_comparison_grid(
    rows: List[Dict],
    method_names: Sequence[str] = ("PatchCore", "AnomalyDINO", "NaiveWavelet", "SpecGate-AD"),
    save_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot a publication-grade 6-column comparison grid.

    Each entry in `rows` must have:
      - "title": str (e.g., "metal_nut (scratch)")
      - "image": (H, W, 3) float32 in [0, 1]
      - "mask": (H, W) uint8 in {0, 1}
      - "maps": Dict[method_name, (H, W) float32]
    """
    n_rows = len(rows)
    n_cols = 2 + len(method_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 2.7 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = ["Input Image", "Ground Truth"] + list(method_names)
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold")

    for r, row in enumerate(rows):
        img = np.clip(row["image"], 0.0, 1.0)
        mask = row["mask"]

        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(row["title"], fontsize=10, fontweight="bold")

        axes[r, 1].imshow(img)
        axes[r, 1].imshow(mask, cmap="Reds", alpha=0.55 * (mask > 0))

        for c_idx, m_name in enumerate(method_names):
            ax = axes[r, 2 + c_idx]
            amap = _norm01(row["maps"][m_name])
            ax.imshow(img, alpha=0.45)
            ax.imshow(amap, cmap="inferno", alpha=0.65)

        for c in range(n_cols):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_variance_gate_comparison(
    gates_by_category: Dict[str, Dict[str, float]],
    save_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot learned Variance-Gate weights g_{s,b} comparing smooth objects vs. rough textures."""
    cats = list(gates_by_category.keys())
    x = np.arange(len(SUBBAND_NAMES))
    width = 0.8 / max(1, len(cats))

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    for i, cat in enumerate(cats):
        vals = [gates_by_category[cat].get(sb, 0.0) for sb in SUBBAND_NAMES]
        offset = (i - (len(cats) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=cat, alpha=0.9)

    ax.axhline(1.0 / len(SUBBAND_NAMES), color="gray", linestyle="--", linewidth=1.1, label="Uniform (No Gate)")
    ax.set_xticks(x)
    ax.set_xticklabels(SUBBAND_NAMES, fontsize=10, fontweight="bold")
    ax.set_ylabel("Learned Reliability Gate Weight $g_{s,b}$", fontsize=11)
    ax.set_title("Few-Shot Variance-Gated Sub-Band Reliability: Smooth Object vs. Stochastic Texture", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_robustness_curves(
    x_labels: Sequence[str],
    results_by_method: Dict[str, Sequence[float]],
    xlabel: str,
    ylabel: str = "AUPRO@0.05 (%)",
    title: str = "Robustness Under Industrial Corruptions",
    save_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot degradation curves across lighting shifts or increasing noise levels."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    markers = ["o", "s", "^", "D", "v"]
    for idx, (method, vals) in enumerate(results_by_method.items()):
        lw = 2.8 if "SpecGate" in method else 1.8
        ax.plot(
            x_labels,
            vals,
            marker=markers[idx % len(markers)],
            linewidth=lw,
            markersize=7,
            label=method,
        )

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_efficiency_pareto(
    methods: Sequence[str],
    latency_ms: Sequence[float],
    score_vals: Sequence[float],
    memory_mb: Sequence[float],
    ylabel: str = "AUPRO@0.05 (%)",
    save_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot accuracy vs. inference latency with bubble size proportional to memory bank MB."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sizes = [max(80.0, m * 12.0) for m in memory_mb]

    for m, lat, sc, sz, mem in zip(methods, latency_ms, score_vals, sizes, memory_mb):
        ax.scatter(lat, sc, s=sz, alpha=0.8, edgecolors="black", linewidths=1.2)
        ax.annotate(
            f"{m}\n({mem:.1f} MB)",
            (lat, sc),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=9,
            fontweight="bold" if "SpecGate" in m else "normal",
        )

    ax.set_xlabel("Inference Latency on Kaggle T4 (ms / image) — Lower is Better", fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title("Accuracy vs. Speed & Memory Footprint", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig
