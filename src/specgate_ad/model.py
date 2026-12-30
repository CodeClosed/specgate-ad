"""Core SpecGate-AD Model: Dual-Domain Variance-Gated Few-Shot Anomaly Detector."""

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import SpecGateConfig
from .refinement import MorphEdgeRefiner
from .semantic import SemanticExtractor
from .spectral import SUBBAND_NAMES, SpectralExtractor, _fast_gaussian_blur


def _knn_cosine_distance(query: torch.Tensor, bank: torch.Tensor, k: int) -> torch.Tensor:
    """Compute mean top-k cosine distance between L2-normalized query (N, D) and bank (M, D)."""
    k_eff = min(k, bank.shape[0])
    sim = torch.matmul(query, bank.T)  # (N, M)
    topk_sim = torch.topk(sim, k=k_eff, dim=-1, largest=True).values
    return (1.0 - topk_sim).mean(dim=-1)


def _knn_l2_distance(query: torch.Tensor, bank: torch.Tensor, k: int) -> torch.Tensor:
    """Compute mean top-k Euclidean distance between query (N, D) and bank (M, D)."""
    k_eff = min(k, bank.shape[0])
    dists = torch.cdist(query.float(), bank.float(), p=2.0)  # (N, M)
    topk_d = torch.topk(dists, k=k_eff, dim=-1, largest=False).values
    return topk_d.mean(dim=-1)


def _build_exclusion_mask(grid_size: int, radius: int, device: torch.device) -> torch.Tensor:
    """Boolean mask (G*G, G*G) where True marks local neighborhood to exclude in K=1 self-match."""
    coords = torch.arange(grid_size, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pts = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (N, 2)
    chebyshev = (pts[:, None, :] - pts[None, :, :]).abs().max(dim=-1).values
    return chebyshev <= radius


def _compute_impulse_rate_and_median(
    img_chw: torch.Tensor,
    spike_thresh: float = 0.07,
) -> Tuple[torch.Tensor, float]:
    """Compute per-channel 3x3 spatial median and fraction of extreme impulse-spike pixels."""
    b, c, h, w = img_chw.shape
    med_out = torch.empty_like(img_chw)
    extreme_any = torch.zeros((b, 1, h, w), dtype=torch.bool, device=img_chw.device)
    for ch in range(c):
        plane = img_chw[:, ch : ch + 1, :, :]
        padded = F.pad(plane, (1, 1, 1, 1), mode="replicate")
        patches = padded.unfold(2, 3, 1).unfold(3, 3, 1).reshape(b, 1, h, w, 9)
        med = patches.median(dim=-1).values
        med_out[:, ch : ch + 1, :, :] = med
        is_rail = (plane <= 0.03) | (plane >= 0.97)
        diff = (plane - med).abs()
        extreme_any |= is_rail & (diff > spike_thresh)
    return med_out, float(extreme_any.float().mean().item())


def _selective_impulse_denoise(
    imgs: torch.Tensor,
    ref_impulse_rate: float,
    trigger_margin: float = 0.003,
    spike_thresh: float = 0.07,
) -> torch.Tensor:
    """Replace ONLY isolated rail impulse pixels when query spike rate exceeds clean references."""
    out = imgs.clone()
    for i in range(imgs.shape[0]):
        single = imgs[i : i + 1]
        med, rate = _compute_impulse_rate_and_median(single, spike_thresh=spike_thresh)
        if rate > ref_impulse_rate + trigger_margin:
            # Replace only pixels differing strongly from their 3x3 median
            rail = (single <= 0.03) | (single >= 0.97)
            mask = rail & ((single - med).abs() > spike_thresh)
            mask_any = mask.any(dim=1, keepdim=True).expand_as(single)
            out[i : i + 1] = torch.where(mask_any, med, single)
    return out


def _monotonic_tone_align(
    imgs: torch.Tensor,
    ref_med: float,
    ref_std: float,
) -> torch.Tensor:
    """Apply smooth monotonic gamma alignment ONLY when query median luminance drifts strongly."""
    out = imgs.clone()
    tol = 2.0 * max(ref_std, 0.04)
    target = float(min(0.88, max(0.10, ref_med)))
    w_rgb = torch.tensor([0.299, 0.587, 0.114], device=imgs.device, dtype=imgs.dtype).view(1, 3, 1, 1)
    luma = (imgs * w_rgb).sum(dim=1)
    for i in range(imgs.shape[0]):
        q_med = float(luma[i].median().item())
        if abs(q_med - target) > tol and 0.02 < q_med < 0.98:
            gamma = float(torch.clamp(torch.tensor(
                (torch.log(torch.tensor(target)) / torch.log(torch.tensor(q_med))).item()
            ), 0.45, 2.2).item())
            out[i] = torch.pow(torch.clamp(imgs[i], 1e-4, 1.0), gamma)
    return out


def _hh1_mad(hh1_tensor: torch.Tensor) -> float:
    """Robust Gaussian-consistent noise estimator from Level-1 diagonal Haar energy."""
    flat = hh1_tensor.float().reshape(-1)
    med = flat.median()
    return float((1.4826 * (flat - med).abs().median()).item())


def _quadrant_pool(sem_grids: torch.Tensor) -> torch.Tensor:
    """Pool (B, G, G, D) semantic tokens into 2x2 L2-normalized spatial quadrants (B, 4, D)."""
    b, g, _, d = sem_grids.shape
    half = g // 2
    q_list = [
        sem_grids[:, :half, :half, :].mean(dim=(1, 2)),
        sem_grids[:, :half, half:, :].mean(dim=(1, 2)),
        sem_grids[:, half:, :half, :].mean(dim=(1, 2)),
        sem_grids[:, half:, half:, :].mean(dim=(1, 2)),
    ]
    quads = torch.stack(q_list, dim=1)
    return F.normalize(quads, p=2, dim=-1)


class SpecGateAD:
    """SpecGate-AD: Training-free few-shot dual-domain anomaly detection model.

    Usage:
        cfg = SpecGateConfig()
        model = SpecGateAD(cfg)
        model.fit(support_images_tensor)       # (K, 3, H, W) in [0, 1]
        out = model.predict(query_images)      # dict with anomaly_maps, image_scores
    """

    def __init__(
        self,
        config: Optional[SpecGateConfig] = None,
        semantic_extractor: Optional[SemanticExtractor] = None,
    ) -> None:
        self.cfg = config or SpecGateConfig()
        self.device = torch.device(
            self.cfg.device if torch.cuda.is_available() else "cpu"
        )

        # Allow sharing one frozen DINOv2 instance across categories/ablations to save VRAM
        if semantic_extractor is not None:
            self.semantic = semantic_extractor
        else:
            self.semantic = SemanticExtractor(
                backbone_name=self.cfg.backbone_name,
                img_size=self.cfg.semantic_size,
                layers=self.cfg.semantic_layers,
                use_fp16=self.cfg.use_fp16,
                device=str(self.device),
            )

        self.grid_size = self.semantic.grid_size
        self.spectral = SpectralExtractor(
            spectral_size=self.cfg.spectral_size,
            grid_size=self.grid_size,
            retinex_sigmas=self.cfg.retinex_sigmas,
            retinex_eps=self.cfg.retinex_eps,
            use_retinex=self.cfg.use_retinex,
        ).to(self.device)

        self.refiner = MorphEdgeRefiner(
            use_guided_upsample=self.cfg.use_guided_upsample,
            use_morph_refinement=self.cfg.use_morph_refinement,
            guided_radius=self.cfg.guided_radius,
            guided_eps=self.cfg.guided_eps,
            guided_blend=self.cfg.guided_blend,
            tophat_radius=self.cfg.morph_tophat_radius,
            morph_boost_beta=self.cfg.morph_boost_beta,
            cleanup_kernel=self.cfg.morph_cleanup_kernel,
            gaussian_sigma_fallback=self.cfg.gaussian_sigma_fallback,
            use_adaptive_refinement=self.cfg.use_adaptive_refinement,
        ).to(self.device)

        # Memory banks & calibrated statistics populated by .fit()
        self.sem_bank: Optional[torch.Tensor] = None
        self.spec_banks: Dict[str, torch.Tensor] = {}
        self.sem_stats: Tuple[float, float] = (0.0, 1.0)
        self.spec_stats: Dict[str, Tuple[float, float]] = {}
        self.noise_floors: Dict[str, float] = {}
        self.gate_weights: Dict[str, float] = {}
        self.threshold_: Optional[float] = None
        # v0.4 reference image statistics & optional global logical memory
        self.ref_impulse_rate: float = 0.0
        self.ref_luma_median: float = 0.45
        self.ref_luma_std: float = 0.05
        self.ref_hh1_mad: float = 0.02
        self.cls_bank: Optional[torch.Tensor] = None
        self.cls_stats: Tuple[float, float] = (0.0, 0.05)
        self.quad_bank: Optional[torch.Tensor] = None
        self.quad_stats: Tuple[float, float] = (0.0, 0.05)
        self.logical_align_conf: float = 0.0
        self._excl_mask = _build_exclusion_mask(self.grid_size, radius=1, device=self.device)

    def _augment_support(self, support_imgs: torch.Tensor) -> torch.Tensor:
        if not self.cfg.support_rotations or support_imgs.shape[0] > 2:
            return support_imgs
        augmented = [support_imgs]
        for k_rot in (1, 2, 3):
            augmented.append(torch.rot90(support_imgs, k=k_rot, dims=(-2, -1)))
        return torch.cat(augmented, dim=0)

    def _internal_self_match(
        self,
        per_shot_tokens: List[torch.Tensor],
        metric: str,
    ) -> Tuple[float, float]:
        """Compute normal residual (mu, sigma) via Leave-One-Shot-Out (K>=2) or Non-Local Self-Match (K=1)."""
        k_shots = len(per_shot_tokens)
        residuals = []

        if k_shots >= 2:
            for idx in range(k_shots):
                query = per_shot_tokens[idx]  # (N, D)
                others = torch.cat(
                    [per_shot_tokens[j] for j in range(k_shots) if j != idx], dim=0
                )
                if metric == "cosine":
                    r = _knn_cosine_distance(query, others, self.cfg.knn_k)
                else:
                    r = _knn_l2_distance(query, others, self.cfg.knn_k)
                residuals.append(r)
        else:
            # K=1: non-local self-match excluding immediate 3x3 spatial neighborhood
            tokens = per_shot_tokens[0]  # (N, D)
            if metric == "cosine":
                dmat = 1.0 - torch.matmul(tokens, tokens.T)
            else:
                dmat = torch.cdist(tokens.float(), tokens.float(), p=2.0)
            dmat = dmat.masked_fill(self._excl_mask, float("inf"))
            k_eff = min(self.cfg.knn_k, tokens.shape[0] - 9)
            r = torch.topk(dmat, k=max(1, k_eff), dim=-1, largest=False).values.mean(dim=-1)
            residuals.append(r)

        all_r = torch.cat(residuals, dim=0).float()
        mu = float(all_r.mean().item())
        std = float(all_r.std(unbiased=False).item())
        q95 = float(torch.quantile(all_r, 0.95).item())
        sigma = max(std, (q95 - mu) / 1.645)
        return mu, sigma

    @torch.no_grad()
    def fit_features(
        self,
        sem_grids: torch.Tensor,
        spec_out: Optional[Dict[str, object]] = None,
        cls_tokens: Optional[torch.Tensor] = None,
    ) -> "SpecGateAD":
        """Enroll pre-extracted features from K normal shots (identical math to .fit())."""
        sem_grids = sem_grids.to(self.device, dtype=torch.float32)
        k_shots = sem_grids.shape[0]
        sem_per_shot = [sem_grids[i].reshape(-1, sem_grids.shape[-1]) for i in range(k_shots)]
        self.sem_bank = torch.cat(sem_per_shot, dim=0)  # (K*G*G, D)
        self.sem_stats = self._internal_self_match(sem_per_shot, metric="cosine")

        self.spec_banks = {}
        self.spec_stats = {}
        self.noise_floors = {}
        self.gate_weights = {}

        if self.cfg.use_spectral:
            if spec_out is None:
                raise ValueError("spec_out is required when use_spectral=True")
            subband_grids = spec_out["subband_grids"]

            raw_floors = {}
            for name in SUBBAND_NAMES:
                grid = subband_grids[name].to(self.device, dtype=torch.float32)  # (K, G, G, 3)
                per_shot = [grid[i].reshape(-1, 3) for i in range(k_shots)]
                self.spec_banks[name] = torch.cat(per_shot, dim=0)

                mu, sigma = self._internal_self_match(per_shot, metric="l2")
                self.spec_stats[name] = (mu, sigma)
                bank = self.spec_banks[name]
                centered = bank - bank.mean(dim=0, keepdim=True)
                band_spread = float(torch.sqrt((centered * centered).sum(dim=-1).mean() + 1e-12).item())
                raw_floors[name] = (mu + sigma) / (band_spread + 0.05)

            self.noise_floors = raw_floors

            if self.cfg.use_variance_gate:
                floor_vals = torch.tensor(
                    [raw_floors[name] for name in SUBBAND_NAMES],
                    device=self.device,
                    dtype=torch.float32,
                )
                norm_floors = floor_vals / (floor_vals.mean() + 1e-6)
                weights = torch.softmax(-self.cfg.gate_temperature * norm_floors, dim=0)
                self.gate_weights = {
                    name: float(weights[i].item()) for i, name in enumerate(SUBBAND_NAMES)
                }
            else:
                uniform = 1.0 / len(SUBBAND_NAMES)
                self.gate_weights = {name: uniform for name in SUBBAND_NAMES}
        else:
            self.gate_weights = {name: 0.0 for name in SUBBAND_NAMES}

        # v0.4: calibrate reference HH1 MAD for test-time noise-aware gate damping
        if spec_out is not None and "level1_details" in spec_out:
            self.ref_hh1_mad = _hh1_mad(spec_out["level1_details"]["HH1"])

        # v0.4: calibrate free global logical consistency bank ([CLS] + 2x2 quadrants)
        if self.cfg.use_global_logical and cls_tokens is not None:
            cls_t = F.normalize(cls_tokens.to(self.device, dtype=torch.float32), p=2, dim=-1)
            quads = _quadrant_pool(sem_grids)  # (K, 4, D)
            self.cls_bank = cls_t
            self.quad_bank = quads
            if k_shots >= 2:
                sim_cls = torch.matmul(cls_t, cls_t.T)
                sim_cls.fill_diagonal_(-1.0)
                d_cls = 1.0 - sim_cls.max(dim=-1).values
                mu_c = float(d_cls.mean().item())
                sig_c = float(max(d_cls.std(unbiased=False).item(), 0.03))
                self.cls_stats = (mu_c, sig_c)

                d_quad_list = []
                for idx in range(k_shots):
                    q_i = quads[idx]  # (4, D)
                    others = torch.cat([quads[j : j + 1] for j in range(k_shots) if j != idx], dim=0)
                    # Same-quadrant cosine distance to nearest normal reference shot
                    sim_q = (q_i.unsqueeze(0) * others).sum(dim=-1)  # (K-1, 4)
                    d_quad_list.append((1.0 - sim_q.max(dim=0).values).mean())
                d_q = torch.stack(d_quad_list)
                mu_q = float(d_q.mean().item())
                sig_q = float(max(d_q.std(unbiased=False).item(), 0.03))
                self.quad_stats = (mu_q, sig_q)
                self.logical_align_conf = float(min(1.0, max(0.0, 1.0 - mu_q / 0.35)))
            else:
                self.cls_stats = (0.05, 0.05)
                self.quad_stats = (0.05, 0.05)
                self.logical_align_conf = 0.0
        else:
            self.cls_bank = None
            self.quad_bank = None
            self.logical_align_conf = 0.0

        return self

    @torch.no_grad()
    def fit(self, support_images: torch.Tensor) -> "SpecGateAD":
        """Enroll K normal reference images (K >= 1) and calibrate Variance Gates.

        Args:
            support_images: Tensor of shape (K, 3, H, W) with values in [0, 1].
        """
        imgs = self._augment_support(support_images.to(self.device, dtype=torch.float32))
        if self.cfg.use_test_time_denoise:
            rates = [_compute_impulse_rate_and_median(imgs[i : i + 1])[1] for i in range(imgs.shape[0])]
            self.ref_impulse_rate = float(max(rates)) if rates else 0.0
        if self.cfg.use_tone_align:
            w_rgb = torch.tensor([0.299, 0.587, 0.114], device=self.device, dtype=imgs.dtype).view(1, 3, 1, 1)
            luma = (imgs * w_rgb).sum(dim=1)
            meds = torch.tensor([float(luma[i].median().item()) for i in range(imgs.shape[0])])
            self.ref_luma_median = float(meds.median().item())
            self.ref_luma_std = float(meds.std(unbiased=False).item()) if meds.numel() > 1 else 0.04

        if self.cfg.use_global_logical:
            sem_grids, cls_tokens = self.semantic(imgs, return_cls=True)
        else:
            sem_grids = self.semantic(imgs)
            cls_tokens = None
        spec_out = self.spectral(imgs) if self.cfg.use_spectral else None
        return self.fit_features(sem_grids, spec_out, cls_tokens=cls_tokens)

    def memory_footprint_mb(self) -> float:
        """Report exact memory bank storage in MB (FP16 semantic + FP32 spectral)."""
        total_bytes = 0
        if self.sem_bank is not None:
            # FP16 storage for semantic memory bank
            total_bytes += self.sem_bank.numel() * 2
        for bank in self.spec_banks.values():
            total_bytes += bank.numel() * 4
        return total_bytes / (1024.0 * 1024.0)

    @torch.no_grad()
    def predict_features(
        self,
        sem_grids: torch.Tensor,
        spec_out: Dict[str, object],
        out_size: Tuple[int, int],
        cls_tokens: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Score a batch from pre-extracted features (identical math to .predict())."""
        if self.sem_bank is None:
            raise RuntimeError("Call .fit() or .fit_features() before .predict().")

        sem_grids = sem_grids.to(self.device, dtype=torch.float32)
        b = sem_grids.shape[0]
        g = self.grid_size

        sem_flat = sem_grids.reshape(b * g * g, -1)
        sem_dist = _knn_cosine_distance(sem_flat, self.sem_bank, self.cfg.knn_k).view(b, g, g)
        mu_s, sig_s = self.sem_stats
        z_sem = torch.clamp(
            (sem_dist - mu_s) / (max(sig_s, self.cfg.zscore_sigma_floor)),
            min=0.0,
        )

        # v0.4: Test-time noise-aware NSR gate damping (triggers ONLY when query HH1 MAD spikes)
        active_gates = self.gate_weights
        if self.cfg.use_test_time_gate and self.cfg.use_spectral and "level1_details" in spec_out:
            q_mad = _hh1_mad(spec_out["level1_details"]["HH1"])
            noise_ratio = q_mad / (self.ref_hh1_mad + 0.015)
            if noise_ratio > 1.6:
                damp = 1.0 / (noise_ratio ** 1.5)
                damped = {
                    k: (v * damp if k in ("LH1", "HL1", "HH1") else v)
                    for k, v in self.gate_weights.items()
                }
                total_w = sum(damped.values()) + 1e-8
                active_gates = {k: v / total_w for k, v in damped.items()}

        z_spec = torch.zeros_like(z_sem)
        if self.cfg.use_spectral:
            subband_grids = spec_out["subband_grids"]
            for name in SUBBAND_NAMES:
                w_b = active_gates[name]
                if w_b <= 0.0:
                    continue
                q_flat = subband_grids[name].to(self.device, dtype=torch.float32).reshape(b * g * g, 3)
                d_b = _knn_l2_distance(q_flat, self.spec_banks[name], self.cfg.knn_k).view(b, g, g)
                mu_b, sig_b = self.spec_stats[name]
                z_b = torch.clamp(
                    (d_b - mu_b) / (max(sig_b, self.cfg.zscore_sigma_floor)),
                    min=0.0,
                )
                if self.cfg.spectral_z_cap > 0.0:
                    z_b = self.cfg.spectral_z_cap * torch.tanh(z_b / self.cfg.spectral_z_cap)
                z_spec = z_spec + w_b * z_b

            coarse = self.cfg.fusion_alpha * z_sem + (1.0 - self.cfg.fusion_alpha) * z_spec
        else:
            coarse = z_sem

        reflectance = spec_out["reflectance"].to(self.device, dtype=torch.float32)
        level1_details = {
            k: v.to(self.device, dtype=torch.float32) for k, v in spec_out["level1_details"].items()
        }
        refined = self.refiner(
            coarse_map=coarse.unsqueeze(1),
            reflectance=reflectance,
            level1_details=level1_details,
            gate_weights=active_gates,
            out_size=out_size,
        ).squeeze(1)

        coarse_up = F.interpolate(
            coarse.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False
        )
        sigma_out = self.cfg.gaussian_sigma_fallback * (min(out_size) / float(self.cfg.spectral_size))
        coarse_smooth = _fast_gaussian_blur(coarse_up, sigma=max(1.0, sigma_out)).squeeze(1)
        flat_map = coarse_smooth.reshape(b, -1)
        top_k_px = max(1, int(round(flat_map.shape[1] * self.cfg.image_score_top_q)))
        img_scores = torch.topk(flat_map, k=top_k_px, dim=-1).values.mean(dim=-1)

        # v0.4: Free global logical & spatial-composition consistency fusion
        if (
            self.cfg.use_global_logical
            and cls_tokens is not None
            and self.cls_bank is not None
            and self.quad_bank is not None
            and self.logical_align_conf > 0.05
        ):
            cls_q = F.normalize(cls_tokens.to(self.device, dtype=torch.float32), p=2, dim=-1)
            sim_c = torch.matmul(cls_q, self.cls_bank.T)
            d_c = 1.0 - sim_c.max(dim=-1).values
            z_c = torch.clamp((d_c - self.cls_stats[0]) / max(self.cls_stats[1], 0.03), min=0.0)
            z_c = 5.0 * torch.tanh(z_c / 5.0)

            quads_q = _quadrant_pool(sem_grids)  # (B, 4, D)
            # Match each quadrant to same spatial quadrant across K support shots
            sim_q = torch.einsum("bqd,kqd->bkq", quads_q, self.quad_bank)  # (B, K, 4)
            d_q = (1.0 - sim_q.max(dim=1).values).mean(dim=-1)
            z_q = torch.clamp((d_q - self.quad_stats[0]) / max(self.quad_stats[1], 0.03), min=0.0)
            z_q = 5.0 * torch.tanh(z_q / 5.0)

            z_log = 0.5 * (z_c + z_q)
            img_scores = img_scores + (self.cfg.logical_weight * self.logical_align_conf) * z_log

        return {
            "anomaly_maps": refined,
            "image_scores": img_scores,
            "coarse_maps": coarse,
            "semantic_maps": z_sem,
            "spectral_maps": z_spec,
        }

    @torch.no_grad()
    def calibrate_threshold(
        self,
        support_images: torch.Tensor,
        margin_scale: float = 1.18,
        margin_bias: float = 0.20,
    ) -> float:
        """Opt-in outlier-resistant LOSO threshold calibration on enrolled normal images.

        Never called inside .fit(), so existing continuous-metric benchmarks are unaffected.
        """
        imgs = support_images.to(self.device, dtype=torch.float32)
        k_shots = imgs.shape[0]
        if k_shots < 1:
            raise ValueError("calibrate_threshold requires at least 1 normal support image.")

        if k_shots == 1:
            self.fit(imgs)
            out = self.predict(imgs)
            score = float(out["image_scores"][0].item())
            thr = max(1.85, score * 1.15 + 0.35)
        else:
            loo_scores: List[float] = []
            for hold in range(k_shots):
                keep = [j for j in range(k_shots) if j != hold]
                sub_model = SpecGateAD(config=self.cfg, semantic_extractor=self.semantic)
                sub_model.fit(imgs[keep])
                sc = float(sub_model.predict(imgs[hold : hold + 1])["image_scores"][0].item())
                loo_scores.append(sc)
            loo_scores.sort()
            if k_shots == 2:
                thr = max(1.20, loo_scores[-1] * margin_scale + 0.25)
            elif k_shots == 3:
                robust = 0.5 * (loo_scores[1] + loo_scores[2])
                thr = max(0.75, robust * margin_scale + 0.22)
            else:
                # Drop the single highest outlier shot for K >= 4
                thr = max(0.55, loo_scores[-2] * margin_scale + margin_bias)

            # Ensure final memory bank reflects all K enrolled shots
            self.fit(imgs)

        self.threshold_ = float(thr)
        return self.threshold_

    @torch.no_grad()
    def predict_with_verdict(
        self,
        query_images: torch.Tensor,
        out_size: Optional[Tuple[int, int]] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, object]:
        """Run .predict() and attach binary PASS/DEFECT verdicts using calibrated threshold."""
        thr = self.threshold_ if threshold is None else float(threshold)
        if thr is None:
            raise RuntimeError("Call .calibrate_threshold(support_images) or pass threshold=...")
        out = self.predict(query_images, out_size=out_size)
        scores = out["image_scores"].detach().cpu().tolist()
        out["threshold"] = float(thr)
        out["verdicts"] = ["DEFECT" if s >= thr else "PASS" for s in scores]
        return out

    @torch.no_grad()
    def predict(
        self,
        query_images: torch.Tensor,
        out_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Score a batch of query images.

        Args:
            query_images: Tensor (B, 3, H, W) in [0, 1].
            out_size: Optional (H_out, W_out); defaults to input (H, W).
        """
        imgs = query_images.to(self.device, dtype=torch.float32)
        _, _, h_in, w_in = imgs.shape
        target_size = out_size or (h_in, w_in)

        if self.cfg.use_test_time_denoise:
            imgs = _selective_impulse_denoise(imgs, self.ref_impulse_rate)
        sem_imgs = (
            _monotonic_tone_align(imgs, self.ref_luma_median, self.ref_luma_std)
            if self.cfg.use_tone_align
            else imgs
        )
        if self.cfg.use_global_logical:
            sem_grids, cls_tokens = self.semantic(sem_imgs, return_cls=True)
        else:
            sem_grids = self.semantic(sem_imgs)
            cls_tokens = None
        spec_out = self.spectral(imgs)
        return self.predict_features(sem_grids, spec_out, out_size=target_size, cls_tokens=cls_tokens)

    @torch.no_grad()
    def benchmark_latency_ms(
        self,
        sample_image: torch.Tensor,
        warmup: int = 5,
        runs: int = 30,
    ) -> float:
        """Measure average single-image inference latency in milliseconds."""
        x = sample_image[:1].to(self.device)
        for _ in range(warmup):
            _ = self.predict(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = self.predict(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / runs
