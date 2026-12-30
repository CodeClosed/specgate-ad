"""Inspect any custom folder of normal + test images using full PyTorch SpecGate-AD v0.3.

Example:
    python scripts/inspect_folder.py ^
        --normal-dir path/to/normal_5 ^
        --test-dir path/to/test_images ^
        --out-dir outputs/custom_run
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from specgate_ad.config import SpecGateConfig
from specgate_ad.model import SpecGateAD

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def list_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise ValueError(f"No supported images found in {folder}")
    return files


def load_image_tensor(path: Path, size: int = 512, crop_inset_pct: float = 0.0) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = min(w, h)
        if crop_inset_pct > 0:
            side = max(8, int(round(side * (1.0 - min(60.0, crop_inset_pct) / 100.0))))
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.float32) / 255.0


def save_overlay(img_hwc: np.ndarray, amap: np.ndarray, threshold: float, score: float, verdict: str, out_path: Path) -> None:
    lo = threshold * 0.35
    hi = max(threshold * 2.0, float(np.quantile(amap, 0.998)), threshold + 0.5)
    norm = np.clip((amap - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    rgba = plt.cm.turbo(norm)
    rgba[..., 3] = np.clip(norm, 0.0, 1.0) * 0.68

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.8), facecolor="#ffffff")
    axes[0].imshow(img_hwc)
    axes[0].set_title(out_path.stem, fontsize=10.5, fontweight="bold", pad=8)
    axes[0].axis("off")

    axes[1].imshow(img_hwc)
    axes[1].imshow(rgba)
    col = "#dc2626" if verdict == "DEFECT" else "#059669"
    axes[1].set_title(f"{verdict}  |  Score {score:.2f} / Thr {threshold:.2f}", fontsize=10.5, fontweight="bold", color=col, pad=8)
    axes[1].axis("off")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], pad=0.9)
    fig.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PyTorch SpecGate-AD v0.3 on custom image folders.")
    parser.add_argument("--normal-dir", type=Path, required=True, help="Folder of 1+ normal reference images.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Folder of test images to inspect.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/custom_inspect"), help="Output directory for overlays & verdicts.json.")
    parser.add_argument("--backbone", type=str, default="vit_base_patch14_dinov2.lvd142m", help="timm DINOv2 backbone name.")
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="Multiplier applied to calibrated cutoff.")
    parser.add_argument("--crop-inset-pct", type=float, default=0.0, help="Optional symmetric outer-margin crop (0..60%%).")
    parser.add_argument("--size", type=int, default=512, help="Working square resolution (default 512).")
    args = parser.parse_args()

    normal_paths = list_images(args.normal_dir)
    test_paths = list_images(args.test_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    normals_np = [load_image_tensor(p, size=args.size, crop_inset_pct=args.crop_inset_pct) for p in normal_paths]
    sup_tensor = torch.stack([torch.from_numpy(a).permute(2, 0, 1) for a in normals_np], dim=0)

    cfg = SpecGateConfig(backbone_name=args.backbone)
    model = SpecGateAD(config=cfg)
    auto_thr = model.calibrate_threshold(sup_tensor)
    eff_thr = auto_thr * max(0.25, min(2.0, args.threshold_scale))

    print(f"Enrolled {len(normal_paths)} normal image(s) | backbone={args.backbone} | device={model.device}")
    print(f"Calibrated cutoff={auto_thr:.3f} | effective threshold={eff_thr:.3f} (scale={args.threshold_scale:.2f}x)")
    print("-" * 74)

    records = []
    for tp in test_paths:
        arr = load_image_tensor(tp, size=args.size, crop_inset_pct=args.crop_inset_pct)
        qt = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        out = model.predict_with_verdict(qt, out_size=(args.size, args.size), threshold=eff_thr)
        score = float(out["image_scores"][0].item())
        verdict = out["verdicts"][0]
        amap = out["anomaly_maps"][0].detach().cpu().numpy()

        overlay_path = args.out_dir / f"{tp.stem}_overlay.png"
        save_overlay(arr, amap, eff_thr, score, verdict, overlay_path)
        records.append({
            "file": tp.name,
            "verdict": verdict,
            "score": round(score, 4),
            "threshold": round(eff_thr, 4),
            "overlay": str(overlay_path),
        })
        print(f"  {tp.name:<30} | {verdict:<6} | score={score:7.3f} | thr={eff_thr:.3f}")

    summary = {
        "normal_count": len(normal_paths),
        "backbone": args.backbone,
        "crop_inset_pct": args.crop_inset_pct,
        "auto_threshold": round(auto_thr, 4),
        "effective_threshold": round(eff_thr, 4),
        "gate_weights": {k: round(float(v), 4) for k, v in model.gate_weights.items()},
        "results": records,
    }
    json_path = args.out_dir / "verdicts.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("-" * 74)
    print(f"Saved overlays and summary JSON to {args.out_dir}")


if __name__ == "__main__":
    main()
