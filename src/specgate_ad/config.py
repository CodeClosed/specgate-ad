"""Configuration dataclass for SpecGate-AD and its ablation variants."""

from dataclasses import dataclass, field
from typing import Tuple

SUBBAND_NAMES: Tuple[str, ...] = (
    "LH1", "HL1", "HH1",
    "LH2", "HL2", "HH2",
    "LL3", "LH3", "HL3", "HH3",
)


@dataclass
class SpecGateConfig:
    """All hyperparameters and ablation switches for SpecGate-AD.

    Keep one fixed global configuration across all categories and datasets
    to avoid per-category overfitting.
    """

    # --- Backbone (Stream A: Semantic) ---
    backbone_name: str = "vit_base_patch14_dinov2.lvd142m"
    semantic_size: int = 448  # 448 / 14 = 32x32 patch grid
    semantic_layers: Tuple[int, ...] = (5, 8, 11)  # 0-indexed (layers 6, 9, 12)
    use_fp16: bool = True

    # --- Spectral Stream (Stream B: Retinex + 3-Level Haar DWT) ---
    spectral_size: int = 512  # Dyadic: 256 -> 128 -> 64 -> exact 32x32 alignment
    retinex_sigmas: Tuple[float, ...] = (15.0, 80.0, 250.0)
    retinex_eps: float = 0.05
    dwt_levels: int = 3

    # --- Stage 3: Variance-Gated Few-Shot Calibration & Fusion ---
    knn_k: int = 3  # Top-k nearest neighbors for noise-resistant scoring
    gate_temperature: float = 2.0  # Sharpness tau in softmax(-tau * nu_{s,b})
    fusion_alpha: float = 0.75  # Semantic weight; (1 - alpha) is Spectral weight
    zscore_sigma_floor: float = 0.02  # Prevents division blow-up on constant surfaces
    spectral_z_cap: float = 5.0  # Smooth tanh saturation cap for spectral Z-scores
    support_rotations: bool = False  # Optional 90-deg augmentation for K=1/2

    # --- Stage 4: Edge- & Morphology-Guided Refinement ---
    guided_radius: int = 4
    guided_eps: float = 0.10
    guided_blend: float = 0.45  # Residual blend between smooth_up and guided map
    morph_tophat_radius: int = 2
    morph_boost_beta: float = 0.12
    morph_cleanup_kernel: int = 3
    gaussian_sigma_fallback: float = 4.0  # Used only when refinement is disabled
    image_score_top_q: float = 0.005  # Mean of top 0.5% highest anomaly pixels

    # --- Clean Ablation Toggles (V0 -> V5) ---
    use_spectral: bool = True
    use_retinex: bool = True
    use_variance_gate: bool = True
    use_guided_upsample: bool = True
    use_morph_refinement: bool = True

    # --- Opt-in v0.4 Adaptive & Test-Time Robustness Extensions (all False = exact v0.3) ---
    use_test_time_denoise: bool = False
    use_tone_align: bool = False
    use_test_time_gate: bool = False
    use_adaptive_refinement: bool = False
    use_global_logical: bool = False
    logical_weight: float = 0.12

    # --- Runtime ---
    device: str = "cuda"

    @classmethod
    def v04(cls, **overrides) -> "SpecGateConfig":
        """SpecGate-AD v0.4: enables selective impulse guard, tone alignment, test-time gate,
        anomaly-edge adaptive refinement, and free CLS+quadrant global logical scoring.
        """
        cfg = cls(
            use_test_time_denoise=True,
            use_tone_align=True,
            use_test_time_gate=True,
            use_adaptive_refinement=True,
            use_global_logical=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def anomaly_dino_baseline(cls, **overrides) -> "SpecGateConfig":
        """V0: Pure DINOv2 nearest-neighbor baseline (AnomalyDINO-style)."""
        cfg = cls(
            use_spectral=False,
            use_retinex=False,
            use_variance_gate=False,
            use_guided_upsample=False,
            use_morph_refinement=False,
            fusion_alpha=1.0,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def naive_wavelet_dino(cls, **overrides) -> "SpecGateConfig":
        """V1: DINOv2 + equal-weight Haar DWT (no Retinex, no Gate, Gaussian blur)."""
        cfg = cls(
            use_spectral=True,
            use_retinex=False,
            use_variance_gate=False,
            use_guided_upsample=False,
            use_morph_refinement=False,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def ablation_variants(cls, **overrides) -> dict:
        """Return the exact V0..V5 progressive ablation dictionary."""
        return {
            "V0_AnomalyDINO": cls.anomaly_dino_baseline(**overrides),
            "V1_Plus_NaiveWavelet": cls.naive_wavelet_dino(**overrides),
            "V2_Plus_Retinex": cls(
                use_spectral=True,
                use_retinex=True,
                use_variance_gate=False,
                use_guided_upsample=False,
                use_morph_refinement=False,
                **overrides,
            ),
            "V3_Plus_VarianceGate": cls(
                use_spectral=True,
                use_retinex=True,
                use_variance_gate=True,
                use_guided_upsample=False,
                use_morph_refinement=False,
                **overrides,
            ),
            "V4_Plus_GuidedUp": cls(
                use_spectral=True,
                use_retinex=True,
                use_variance_gate=True,
                use_guided_upsample=True,
                use_morph_refinement=False,
                **overrides,
            ),
            "V5_SpecGateAD_Full": cls(
                use_spectral=True,
                use_retinex=True,
                use_variance_gate=True,
                use_guided_upsample=True,
                use_morph_refinement=True,
                **overrides,
            ),
        }
