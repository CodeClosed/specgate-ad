"""Stream B: Multi-Scale Retinex (MSR) + 3-Level 2D Haar Wavelet Spectral Extractor.

All operations are implemented in pure PyTorch for fast GPU execution on Kaggle
with zero external wavelet/ximgproc dependency failures.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SUBBAND_NAMES


def _make_gaussian_1d(
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
    max_radius: int = 0,
) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    if max_radius > 0:
        radius = min(radius, max_radius)
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    return kernel


def _fast_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable pyramid-accelerated Gaussian blur for large MSR sigmas.

    Args:
        x: Tensor of shape (B, 1, H, W).
        sigma: Gaussian standard deviation in pixels at input resolution.
    """
    if sigma <= 0.0:
        return x

    _, _, h, w = x.shape
    # Downsample aggressively when sigma is large so kernel stays <= ~35 px
    scale = 1
    while sigma / scale > 6.0 and min(h // (scale * 2), w // (scale * 2)) >= 16:
        scale *= 2

    if scale > 1:
        work = F.interpolate(
            x, size=(h // scale, w // scale), mode="bilinear", align_corners=False
        )
        eff_sigma = sigma / scale
    else:
        work = x
        eff_sigma = sigma

    max_radius = max(work.shape[-2], work.shape[-1])
    k1d = _make_gaussian_1d(eff_sigma, x.device, x.dtype, max_radius=max_radius)
    pad = k1d.numel() // 2
    kx = k1d.view(1, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1)

    work = F.pad(work, (pad, pad, 0, 0), mode="replicate")
    work = F.conv2d(work, kx)
    work = F.pad(work, (0, 0, pad, pad), mode="replicate")
    work = F.conv2d(work, ky)

    if scale > 1:
        work = F.interpolate(work, size=(h, w), mode="bilinear", align_corners=False)
    return work


def rgb_to_luminance(img: torch.Tensor) -> torch.Tensor:
    """Convert RGB tensor in [0, 1] of shape (B, 3, H, W) to luminance (B, 1, H, W)."""
    if img.shape[1] == 1:
        return img
    weights = torch.tensor([0.299, 0.587, 0.114], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
    return (img * weights).sum(dim=1, keepdim=True)


def robust_standardize(x: torch.Tensor, clip_val: float = 3.5, eps: float = 1e-6) -> torch.Tensor:
    """Per-image robust standardization using median and IQR (falls back to std)."""
    b = x.shape[0]
    flat = x.view(b, -1)
    median = flat.median(dim=1).values.view(b, 1, 1, 1)
    q75 = torch.quantile(flat, 0.75, dim=1).view(b, 1, 1, 1)
    q25 = torch.quantile(flat, 0.25, dim=1).view(b, 1, 1, 1)
    scale = (q75 - q25) / 1.349  # Normal-consistent IQR scale
    std = flat.std(dim=1, unbiased=False).view(b, 1, 1, 1)
    scale = torch.where(scale < 1e-4, std, scale)
    out = (x - median) / (scale + eps)
    return torch.clamp(out, -clip_val, clip_val)


def multi_scale_retinex(
    img_rgb: torch.Tensor,
    sigmas: Tuple[float, ...] = (15.0, 80.0, 250.0),
    eps: float = 0.05,
) -> torch.Tensor:
    """Compute Multi-Scale Retinex (MSR) illumination-normalized reflectance.

    Args:
        img_rgb: Tensor in [0, 1] of shape (B, 3, H, W).
    Returns:
        Standardized reflectance tensor of shape (B, 1, H, W).
    """
    lum = torch.clamp(rgb_to_luminance(img_rgb), 0.0, 1.0)
    log_lum = torch.log(lum + eps)

    msr = torch.zeros_like(lum)
    w = 1.0 / len(sigmas)
    for sigma in sigmas:
        illum = torch.clamp(_fast_gaussian_blur(lum, sigma), min=0.0)
        msr = msr + w * (log_lum - torch.log(illum + eps))

    return robust_standardize(msr)


class HaarDWT2D(nn.Module):
    """Orthonormal 2D Haar Discrete Wavelet Transform (single level) in PyTorch."""

    def __init__(self) -> None:
        super().__init__()
        ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) * 0.25
        lh = torch.tensor([[1.0, -1.0], [1.0, -1.0]]) * 0.25
        hl = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]) * 0.25
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) * 0.25
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
        self.register_buffer("filters", filters)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose (B, 1, H, W) into (LL, LH, HL, HH) each of shape (B, 1, H/2, W/2)."""
        out = F.conv2d(x, self.filters.to(device=x.device, dtype=x.dtype), stride=2)
        ll, lh, hl, hh = torch.chunk(out, 4, dim=1)
        return ll, lh, hl, hh


class SpectralExtractor(nn.Module):
    """Stream B: MSR illumination normalization + 3-level Haar DWT + 32x32 peak pooling."""

    def __init__(
        self,
        spectral_size: int = 512,
        grid_size: int = 32,
        retinex_sigmas: Tuple[float, ...] = (15.0, 80.0, 250.0),
        retinex_eps: float = 0.05,
        use_retinex: bool = True,
    ) -> None:
        super().__init__()
        if spectral_size % (grid_size * 8) != 0:
            raise ValueError(
                f"spectral_size ({spectral_size}) must be divisible by grid_size*8 ({grid_size * 8}) "
                "for exact 3-level dyadic alignment."
            )
        self.spectral_size = spectral_size
        self.grid_size = grid_size
        self.retinex_sigmas = retinex_sigmas
        self.retinex_eps = retinex_eps
        self.use_retinex = use_retinex
        self.dwt = HaarDWT2D()

    def _pool_to_grid(self, subband: torch.Tensor, signed_mean: bool = False) -> torch.Tensor:
        """Pool a (B, 1, H_s, W_s) subband into (B, grid, grid, 3) [mean, max, std]."""
        b, _, h, w = subband.shape
        g = self.grid_size
        bh, bw = h // g, w // g

        # Reshape into non-overlapping blocks aligned to the 32x32 DINOv2 grid
        blocks = subband.view(b, g, bh, g, bw).permute(0, 1, 3, 2, 4).reshape(b, g, g, bh * bw)
        abs_blocks = blocks.abs()

        mean_val = blocks.mean(dim=-1) if signed_mean else abs_blocks.mean(dim=-1)
        k_peak = 2 if abs_blocks.shape[-1] >= 16 else 1
        peak_val = torch.topk(abs_blocks, k=k_peak, dim=-1).values.mean(dim=-1)
        std_val = abs_blocks.std(dim=-1, unbiased=False)
        return torch.stack([mean_val, peak_val, std_val], dim=-1)  # (B, g, g, 3)

    @torch.no_grad()
    def forward(self, img_rgb: torch.Tensor) -> Dict[str, object]:
        """Extract 10 patch-aligned spectral sub-band grids plus high-res guidance maps.

        Args:
            img_rgb: Tensor in [0, 1] of shape (B, 3, H, W).
        Returns:
            dict with keys:
              - "subband_grids": Dict[str, Tensor] each (B, 32, 32, 3)
              - "reflectance": Tensor (B, 1, 512, 512)
              - "level1_details": Dict[str, Tensor] for LH1/HL1/HH1 each (B, 1, 256, 256)
        """
        x = F.interpolate(
            img_rgb.float(),
            size=(self.spectral_size, self.spectral_size),
            mode="bilinear",
            align_corners=False,
        )

        if self.use_retinex:
            reflectance = multi_scale_retinex(x, self.retinex_sigmas, self.retinex_eps)
        else:
            reflectance = robust_standardize(rgb_to_luminance(x))

        ll1, lh1, hl1, hh1 = self.dwt(reflectance)
        ll2, lh2, hl2, hh2 = self.dwt(ll1)
        ll3, lh3, hl3, hh3 = self.dwt(ll2)

        raw_subbands = {
            "LH1": (lh1, False),
            "HL1": (hl1, False),
            "HH1": (hh1, False),
            "LH2": (lh2, False),
            "HL2": (hl2, False),
            "HH2": (hh2, False),
            "LL3": (ll3, True),
            "LH3": (lh3, False),
            "HL3": (hl3, False),
            "HH3": (hh3, False),
        }

        subband_grids = {
            name: self._pool_to_grid(tensor, signed_mean=is_signed)
            for name, (tensor, is_signed) in raw_subbands.items()
        }

        return {
            "subband_grids": subband_grids,
            "reflectance": reflectance,
            "level1_details": {
                "LH1": lh1.abs(),
                "HL1": hl1.abs(),
                "HH1": hh1.abs(),
            },
        }
