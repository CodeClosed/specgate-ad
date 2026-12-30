"""Stage 4: Edge-Preserving Guided Upsampling & Morphological Boundary Refinement.

All operations run in pure PyTorch (GPU-ready, zero cv2.ximgproc dependencies).
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spectral import _fast_gaussian_blur


def _box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Fast O(N) mean box filter via avg_pool2d with reflect/replicate padding."""
    if radius <= 0:
        return x
    k = 2 * radius + 1
    mode = "reflect" if radius < min(x.shape[-2], x.shape[-1]) else "replicate"
    padded = F.pad(x, (radius, radius, radius, radius), mode=mode)
    return F.avg_pool2d(padded, kernel_size=k, stride=1)


def fast_guided_filter(
    guide: torch.Tensor,
    src: torch.Tensor,
    radius: int = 8,
    eps: float = 1e-2,
) -> torch.Tensor:
    """Closed-form edge-preserving Guided Filter (He et al., TPAMI 2013).

    Args:
        guide: High-res guidance image (B, 1, H, W), e.g., Retinex reflectance.
        src: Upsampled coarse anomaly map (B, 1, H, W).
        radius: Local linear window radius in pixels.
        eps: Regularization controlling edge-snapping strength.
    """
    mean_i = _box_filter(guide, radius)
    mean_p = _box_filter(src, radius)
    mean_ip = _box_filter(guide * src, radius)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = _box_filter(guide * guide, radius)
    var_i = torch.clamp(mean_ii - mean_i * mean_i, min=0.0)

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    out = mean_a * guide + mean_b
    return torch.clamp(out, min=0.0)


def morph_dilate(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.max_pool2d(padded, kernel_size=kernel_size, stride=1)


def morph_erode(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    if kernel_size <= 1:
        return x
    return -morph_dilate(-x, kernel_size)


def morph_open(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    return morph_dilate(morph_erode(x, kernel_size), kernel_size)


def morph_close(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    return morph_erode(morph_dilate(x, kernel_size), kernel_size)


def combined_tophat(x: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """White Top-Hat (bright scratches) + Black Top-Hat (dark cracks/pits)."""
    k = 2 * radius + 1
    white_th = torch.clamp(x - morph_open(x, k), min=0.0)
    black_th = torch.clamp(morph_close(x, k) - x, min=0.0)
    return white_th + black_th


def _robust_01_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize a non-negative (B, 1, H, W) map cleanly to [0, 1] using p99."""
    b = x.shape[0]
    flat = x.view(b, -1)
    hi = torch.quantile(flat, 0.99, dim=1).view(b, 1, 1, 1)
    return torch.clamp(x / (hi + eps), 0.0, 1.0)


class MorphEdgeRefiner(nn.Module):
    """Coarse-to-fine edge-snapping & morphological anomaly map refinement."""

    def __init__(
        self,
        use_guided_upsample: bool = True,
        use_morph_refinement: bool = True,
        guided_radius: int = 4,
        guided_eps: float = 0.10,
        guided_blend: float = 0.45,
        tophat_radius: int = 2,
        morph_boost_beta: float = 0.12,
        cleanup_kernel: int = 3,
        gaussian_sigma_fallback: float = 4.0,
        use_adaptive_refinement: bool = False,
    ) -> None:
        super().__init__()
        self.use_guided_upsample = use_guided_upsample
        self.use_morph_refinement = use_morph_refinement
        self.guided_radius = guided_radius
        self.guided_eps = guided_eps
        self.guided_blend = guided_blend
        self.tophat_radius = tophat_radius
        self.morph_boost_beta = morph_boost_beta
        self.cleanup_kernel = cleanup_kernel
        self.gaussian_sigma_fallback = gaussian_sigma_fallback
        self.use_adaptive_refinement = use_adaptive_refinement

    @torch.no_grad()
    def forward(
        self,
        coarse_map: torch.Tensor,
        reflectance: torch.Tensor,
        level1_details: Dict[str, torch.Tensor],
        gate_weights: Dict[str, float],
        out_size: tuple,
    ) -> torch.Tensor:
        """Refine coarse (B, 1, 32, 32) anomaly map to crisp (B, 1, H, W) map.

        Args:
            coarse_map: Tensor (B, 1, 32, 32)
            reflectance: Retinex luminance (B, 1, 512, 512)
            level1_details: Dict with LH1, HL1, HH1 magnitude maps (B, 1, 256, 256)
            gate_weights: Learned variance-gate weights g_{s,b}
            out_size: Target (H, W) output resolution
        """
        work_h, work_w = reflectance.shape[-2:]
        up = F.interpolate(
            coarse_map, size=(work_h, work_w), mode="bilinear", align_corners=False
        )

        smooth_up = _fast_gaussian_blur(up, self.gaussian_sigma_fallback)

        # Fallback baseline mode (V0..V3): standard Gaussian blur upsampling
        if not self.use_guided_upsample and not self.use_morph_refinement:
            return F.interpolate(smooth_up, size=out_size, mode="bilinear", align_corners=False)

        # Optional v0.4 anomaly-edge coherence estimator (keeps translucent/diffuse defects smooth)
        sharp_conf = None
        if self.use_adaptive_refinement:
            kx = torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                device=reflectance.device,
                dtype=reflectance.dtype,
            ).view(1, 1, 3, 3) * 0.25
            ky = kx.transpose(-2, -1)
            r_pad = F.pad(reflectance, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(r_pad, kx)
            gy = F.conv2d(r_pad, ky)
            edge_mag = _robust_01_norm(torch.sqrt(gx * gx + gy * gy + 1e-8))
            core_w = _robust_01_norm(smooth_up) ** 2
            anom_edge = (edge_mag * core_w).sum(dim=(-2, -1)) / (core_w.sum(dim=(-2, -1)) + 1e-5)
            bg_edge = edge_mag.mean(dim=(-2, -1)) + 1e-5
            sharp_conf = torch.clamp((anom_edge / bg_edge - 0.65) / 0.65, 0.0, 1.0).view(-1, 1, 1, 1)

        # Step 4A: Residual Edge-preserving Guided Upsampling
        if self.use_guided_upsample:
            # Normalize guidance image into ~[0, 1] for stable eps scaling
            guide = _robust_01_norm(reflectance - reflectance.amin(dim=(-2, -1), keepdim=True))
            guided = fast_guided_filter(
                guide=guide,
                src=smooth_up,
                radius=self.guided_radius,
                eps=self.guided_eps,
            )
            eff_blend = self.guided_blend if sharp_conf is None else self.guided_blend * sharp_conf
            refined = (1.0 - eff_blend) * smooth_up + eff_blend * guided
        else:
            refined = smooth_up

        # Step 4B & 4C: Gated High-Res Top-Hat Micro-Defect Boost + Morph Cleanup
        if self.use_morph_refinement:
            tophat = combined_tophat(reflectance, radius=self.tophat_radius)  # (B, 1, 512, 512)

            # Weight Level-1 high-frequency energy by learned reliability gates!
            g_l1_sum = 0.0
            e1 = torch.zeros_like(level1_details["HH1"])
            for band in ("LH1", "HL1", "HH1"):
                w_b = float(gate_weights.get(band, 0.1))
                e1 = e1 + w_b * level1_details[band]
                g_l1_sum += w_b

            e1_up = F.interpolate(e1, size=(work_h, work_w), mode="bilinear", align_corners=False)

            # Quadratic damping anchored at 0.15..0.40 Level-1 share; shuts off cleanly on noisy textures
            l1_confidence = min(1.0, max(0.0, (g_l1_sum - 0.15) / 0.25)) ** 2
            prior_hr = _robust_01_norm(0.5 * _robust_01_norm(tophat) + 0.5 * _robust_01_norm(e1_up))
            # Smooth envelope avoids 1px jagged sawtooth contours; core_gate restricts boost to defect cores
            prior_smooth = _fast_gaussian_blur(prior_hr, sigma=1.5)
            core_gate = _robust_01_norm(refined) ** 2
            eff_beta = (
                self.morph_boost_beta * l1_confidence
                if sharp_conf is None
                else (self.morph_boost_beta * l1_confidence) * sharp_conf
            )
            refined = refined * (1.0 + eff_beta * core_gate * prior_smooth)

            # Gentle 3x3 close -> open + 1.0px anti-aliasing preserves smooth boundaries within 2px tolerance
            cleaned = morph_close(refined, self.cleanup_kernel)
            cleaned = morph_open(cleaned, self.cleanup_kernel)
            cleaned = _fast_gaussian_blur(cleaned, sigma=1.0)
            if sharp_conf is not None:
                smooth_only = _fast_gaussian_blur(refined, sigma=1.0)
                refined = (1.0 - sharp_conf) * smooth_only + sharp_conf * cleaned
            else:
                refined = cleaned

        return F.interpolate(refined, size=out_size, mode="bilinear", align_corners=False)
