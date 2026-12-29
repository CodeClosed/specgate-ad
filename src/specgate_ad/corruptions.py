"""Reproducible Illumination-Shift & Sensor-Noise Stress-Test Corruptions.

Matches BCSE417P PDF Problems #3 (illumination variations), #9 (Gaussian &
impulse noise), and #18 (noise-robust frequency anomaly detection).
All functions operate cleanly on float32 RGB arrays in [0, 1] with shape (H, W, 3).
"""

from typing import Callable, Dict

import numpy as np


def apply_gamma_brightness(
    img: np.ndarray,
    gamma: float = 2.0,
    gain: float = 0.65,
) -> np.ndarray:
    """Simulate dark factory lighting (gamma>1, gain<1) or glare (gamma<1, gain>1)."""
    out = np.power(np.clip(img, 1e-6, 1.0), gamma) * gain
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_directional_shading(
    img: np.ndarray,
    min_illum: float = 0.40,
    max_illum: float = 1.35,
    angle_deg: float = 30.0,
) -> np.ndarray:
    """Simulate non-uniform directional factory lamp illumination gradient."""
    h, w = img.shape[:2]
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    rad = np.deg2rad(angle_deg)
    proj = xx * np.cos(rad) + yy * np.sin(rad)
    proj_01 = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)
    illum = min_illum + (max_illum - min_illum) * proj_01
    return np.clip(img * illum[..., None], 0.0, 1.0).astype(np.float32)


def apply_gaussian_noise(
    img: np.ndarray,
    sigma_255: float = 20.0,
    seed: int = 42,
) -> np.ndarray:
    """Add deterministic zero-mean Gaussian sensor noise (sigma specified on 0..255 scale)."""
    rng = np.random.default_rng(seed)
    sigma = sigma_255 / 255.0
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def apply_salt_pepper_noise(
    img: np.ndarray,
    density: float = 0.03,
    seed: int = 42,
) -> np.ndarray:
    """Add deterministic impulse (salt-and-pepper) noise affecting `density` fraction of pixels."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = img.shape[:2]
    u = rng.random((h, w))
    out[u < (density / 2.0)] = 0.0
    out[(u >= (density / 2.0)) & (u < density)] = 1.0
    return out.astype(np.float32)


def get_stress_test_suite() -> Dict[str, Callable[[np.ndarray, int], np.ndarray]]:
    """Return the standard reproducible corruption suite for Notebook 5.

    Each callable accepts (img_hwc_float01, idx_seed) -> corrupted_img_hwc_float01.
    """
    return {
        "clean": lambda img, idx: img,
        "illum_dark": lambda img, idx: apply_gamma_brightness(img, gamma=2.0, gain=0.60),
        "illum_glare": lambda img, idx: apply_gamma_brightness(img, gamma=0.55, gain=1.35),
        "illum_gradient": lambda img, idx: apply_directional_shading(img, 0.40, 1.35, 30.0),
        "gauss_10": lambda img, idx: apply_gaussian_noise(img, sigma_255=10.0, seed=1000 + idx),
        "gauss_20": lambda img, idx: apply_gaussian_noise(img, sigma_255=20.0, seed=2000 + idx),
        "gauss_30": lambda img, idx: apply_gaussian_noise(img, sigma_255=30.0, seed=3000 + idx),
        "sp_1pct": lambda img, idx: apply_salt_pepper_noise(img, density=0.01, seed=4000 + idx),
        "sp_3pct": lambda img, idx: apply_salt_pepper_noise(img, density=0.03, seed=5000 + idx),
        "sp_5pct": lambda img, idx: apply_salt_pepper_noise(img, density=0.05, seed=6000 + idx),
    }
