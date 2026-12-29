"""Fair baseline implementations for apples-to-apples comparison on Kaggle.

Baselines included:
  1. PaDiMBaseline       — WideResNet-50 multi-scale Gaussian + shrinkage covariance (few-shot safe)
  2. PatchCoreBaseline   — WideResNet-50 layers 2+3 + local neighborhood agg + optional coreset k-NN
  3. make_anomaly_dino   — Frozen DINOv2 ViT-B/14 nearest-neighbor baseline (V0)
  4. make_naive_wavelet  — Frozen DINOv2 + un-gated Haar DWT control (V1)
"""

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SpecGateConfig
from .model import SpecGateAD
from .semantic import IMAGENET_MEAN, IMAGENET_STD, SemanticExtractor
from .spectral import _fast_gaussian_blur


class _WideResNetFeatureExtractor(nn.Module):
    """Frozen WideResNet-50-2 extracting intermediate feature maps (layers 1, 2, 3)."""

    def __init__(self, img_size: int = 256, device: str = "cuda") -> None:
        super().__init__()
        import timm

        self.img_size = img_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.backbone = timm.create_model(
            "wide_resnet50_2",
            pretrained=True,
            features_only=True,
            out_indices=(1, 2, 3),  # layer1 (256ch), layer2 (512ch), layer3 (1024ch)
        )
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.to(self.device)

        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @torch.no_grad()
    def forward(self, img_rgb: torch.Tensor) -> List[torch.Tensor]:
        x = F.interpolate(
            img_rgb.to(self.device, dtype=torch.float32),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        x = (x - self.mean) / self.std
        return self.backbone(x)


class PaDiMBaseline:
    """PaDiM (Defard et al., 2021) with strong covariance shrinkage for few-shot stability."""

    def __init__(
        self,
        img_size: int = 256,
        n_channels: int = 256,
        shrinkage_eps: float = 0.05,
        seed: int = 0,
        device: str = "cuda",
        extractor: Optional[_WideResNetFeatureExtractor] = None,
    ) -> None:
        self.img_size = img_size
        self.n_channels = n_channels
        self.shrinkage_eps = shrinkage_eps
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.extractor = extractor or _WideResNetFeatureExtractor(img_size=img_size, device=str(self.device))

        gen = torch.Generator().manual_seed(seed)
        # WideResNet-50 layers 1+2+3 total channels = 256 + 512 + 1024 = 1792
        self.channel_idx = torch.randperm(1792, generator=gen)[:n_channels].to(self.device)
        self.mean_map: Optional[torch.Tensor] = None
        self.inv_cov: Optional[torch.Tensor] = None

    def _concat_embeddings(self, imgs: torch.Tensor) -> torch.Tensor:
        f1, f2, f3 = self.extractor(imgs)
        # Align to layer2 spatial resolution (H/8 x W/8 = 32x32 for 256x256 input)
        target_hw = f2.shape[-2:]
        f1_r = F.interpolate(f1, size=target_hw, mode="bilinear", align_corners=False)
        f3_r = F.interpolate(f3, size=target_hw, mode="bilinear", align_corners=False)
        cat = torch.cat([f1_r, f2, f3_r], dim=1)  # (B, 1792, 32, 32)
        return cat[:, self.channel_idx, :, :]

    @torch.no_grad()
    def fit(self, support_images: torch.Tensor) -> "PaDiMBaseline":
        emb = self._concat_embeddings(support_images)  # (K, C, H, W)
        k_shots, c, h, w = emb.shape
        flat = emb.permute(2, 3, 0, 1).reshape(h * w, k_shots, c)  # (N, K, C)
        self.mean_map = flat.mean(dim=1)  # (N, C)

        eye = torch.eye(c, device=self.device, dtype=torch.float32).unsqueeze(0)
        if k_shots >= 2:
            centered = flat - self.mean_map.unsqueeze(1)
            cov = torch.matmul(centered.transpose(1, 2), centered) / max(1, k_shots - 1)
            cov = cov + self.shrinkage_eps * eye
            # Compute batched matrix inverse on CPU to avoid magma-cuda130 sgetrf_batched bug on T4
            self.inv_cov = torch.linalg.inv(cov.detach().cpu().float()).to(self.device)
        else:
            # K=1 fallback: isotropic shrinkage covariance (Mahalanobis -> scaled Euclidean)
            self.inv_cov = (eye / self.shrinkage_eps).expand(h * w, -1, -1).contiguous()
        self._hw = (h, w)
        return self

    def memory_footprint_mb(self) -> float:
        if self.mean_map is None or self.inv_cov is None:
            return 0.0
        total_bytes = (self.mean_map.numel() + self.inv_cov.numel()) * 4
        return total_bytes / (1024.0 * 1024.0)

    @torch.no_grad()
    def predict(
        self,
        query_images: torch.Tensor,
        out_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        b, _, h_in, w_in = query_images.shape
        target_size = out_size or (h_in, w_in)
        emb = self._concat_embeddings(query_images)  # (B, C, H, W)
        h, w = self._hw
        flat = emb.permute(0, 2, 3, 1).reshape(b, h * w, -1)  # (B, N, C)
        diff = flat - self.mean_map.unsqueeze(0)  # (B, N, C)

        # Batched Mahalanobis distance: sqrt(diff^T @ inv_cov @ diff)
        left = torch.einsum("bnc,ncd->bnd", diff, self.inv_cov)
        dist_sq = torch.clamp((left * diff).sum(dim=-1), min=0.0)
        dist_map = torch.sqrt(dist_sq).view(b, 1, h, w)

        up = F.interpolate(dist_map, size=target_size, mode="bilinear", align_corners=False)
        smooth = _fast_gaussian_blur(up, sigma=4.0).squeeze(1)
        img_scores = smooth.reshape(b, -1).max(dim=-1).values
        return {"anomaly_maps": smooth, "image_scores": img_scores}


class PatchCoreBaseline:
    """PatchCore (Roth et al., CVPR 2022) with WideResNet-50 layers 2+3 & coreset memory bank."""

    def __init__(
        self,
        img_size: int = 256,
        knn_k: int = 3,
        coreset_ratio: float = 0.25,
        max_bank_patches: int = 4096,
        device: str = "cuda",
        extractor: Optional[_WideResNetFeatureExtractor] = None,
    ) -> None:
        self.img_size = img_size
        self.knn_k = knn_k
        self.coreset_ratio = coreset_ratio
        self.max_bank_patches = max_bank_patches
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.extractor = extractor or _WideResNetFeatureExtractor(img_size=img_size, device=str(self.device))
        self.memory_bank: Optional[torch.Tensor] = None

    def _extract_patch_features(self, imgs: torch.Tensor) -> torch.Tensor:
        _, f2, f3 = self.extractor(imgs)  # f2: (B, 512, 32, 32), f3: (B, 1024, 16, 16)
        f2_agg = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3_agg = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3_up = F.interpolate(f3_agg, size=f2_agg.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([f2_agg, f3_up], dim=1)  # (B, 1536, 32, 32)
        return F.normalize(cat, p=2, dim=1)

    def _greedy_coreset(self, feats: torch.Tensor, target_n: int) -> torch.Tensor:
        """Fast GPU greedy k-center coreset subsampling (random projection accelerated)."""
        n, d = feats.shape
        if n <= target_n:
            return feats
        # Random projection to 128D for fast distance estimation (exact PatchCore trick)
        gen = torch.Generator(device=feats.device).manual_seed(0)
        proj = torch.randn(d, 128, generator=gen, device=feats.device) / (128.0 ** 0.5)
        low = feats @ proj  # (N, 128)

        selected = [0]
        min_dists = torch.cdist(low, low[0:1], p=2.0).squeeze(-1)
        for _ in range(1, target_n):
            next_idx = int(torch.argmax(min_dists).item())
            selected.append(next_idx)
            new_d = torch.cdist(low, low[next_idx : next_idx + 1], p=2.0).squeeze(-1)
            min_dists = torch.minimum(min_dists, new_d)
        return feats[selected]

    @torch.no_grad()
    def fit(self, support_images: torch.Tensor) -> "PatchCoreBaseline":
        feats = self._extract_patch_features(support_images)  # (K, 1536, H, W)
        k, c, h, w = feats.shape
        all_patches = feats.permute(0, 2, 3, 1).reshape(k * h * w, c)
        target_n = min(
            self.max_bank_patches,
            max(256, int(round(all_patches.shape[0] * self.coreset_ratio))),
        )
        self.memory_bank = self._greedy_coreset(all_patches, target_n)
        self._hw = (h, w)
        return self

    def memory_footprint_mb(self) -> float:
        if self.memory_bank is None:
            return 0.0
        return (self.memory_bank.numel() * 4) / (1024.0 * 1024.0)

    @torch.no_grad()
    def predict(
        self,
        query_images: torch.Tensor,
        out_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        b, _, h_in, w_in = query_images.shape
        target_size = out_size or (h_in, w_in)
        feats = self._extract_patch_features(query_images)
        h, w = self._hw
        q = feats.permute(0, 2, 3, 1).reshape(b * h * w, -1)

        dists = torch.cdist(q, self.memory_bank, p=2.0)
        k_eff = min(self.knn_k, self.memory_bank.shape[0])
        patch_scores = torch.topk(dists, k=k_eff, dim=-1, largest=False).values.mean(dim=-1)
        coarse = patch_scores.view(b, 1, h, w)

        up = F.interpolate(coarse, size=target_size, mode="bilinear", align_corners=False)
        smooth = _fast_gaussian_blur(up, sigma=4.0).squeeze(1)
        img_scores = coarse.reshape(b, -1).max(dim=-1).values
        return {"anomaly_maps": smooth, "image_scores": img_scores}

    @torch.no_grad()
    def benchmark_latency_ms(self, sample_image: torch.Tensor, warmup: int = 5, runs: int = 30) -> float:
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


def make_anomaly_dino(
    semantic_extractor: Optional[SemanticExtractor] = None,
    **overrides,
) -> SpecGateAD:
    """Create the V0 AnomalyDINO (DINOv2-only) baseline."""
    return SpecGateAD(
        config=SpecGateConfig.anomaly_dino_baseline(**overrides),
        semantic_extractor=semantic_extractor,
    )


def make_naive_wavelet_dino(
    semantic_extractor: Optional[SemanticExtractor] = None,
    **overrides,
) -> SpecGateAD:
    """Create the V1 Naive Wavelet-DINO control (equal weights, no Retinex, Gaussian blur)."""
    return SpecGateAD(
        config=SpecGateConfig.naive_wavelet_dino(**overrides),
        semantic_extractor=semantic_extractor,
    )
