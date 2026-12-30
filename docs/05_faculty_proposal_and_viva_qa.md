# Step 5: Ready-to-Submit Faculty Proposal & Viva Q&A Cheat Sheet

Use Section 5.1 to get immediate faculty approval for your project topic, and study Section 5.2 before Review 1, Review 2, and Final Viva.

---

## 5.1 Copy-Pasteable Project Proposal / Synopsis (BCSE417P)

### Proposed Title
**SpecGate-AD: Illumination-Robust Dual-Domain Few-Shot Industrial Anomaly Detection via Variance-Gated Wavelet Fusion and Morphological Boundary Refinement**

### Alignment with Course Research Topics (BCSE417L / BCSE417P)
Directly integrates and extends three core Machine Vision research themes from the course syllabus:
- **Theme 2 — Few-Shot Industrial Anomaly Detection** (Problems #4, #6)
- **Theme 6 — Frequency-Aware Anomaly Detection** (Problems #16, #17, #18)
- **Themes 1 & 7 — Edge- and Morphology-Guided Defect Localization** (Problems #1, #3, #19)

### 1. Problem Statement & Motivation
Automated optical inspection (AOI) in manufacturing faces three coupled real-world challenges:
1. **Scarcity of labeled data:** Only a handful ($K \in \{1, 2, 5\}$) of normal reference samples are available when launching a new product line, and defective patterns are unseen.
2. **Microscopic defects vs. patch-token blindness:** Recent few-shot vision foundation models (e.g., DINOv2-based nearest-neighbor detectors like AnomalyDINO) divide images into $14 \times 14$ pixel patches, averaging out 2–4 pixel hairline scratches, micro-cracks, and pinholes, while bilinear + Gaussian upsampling smears fine defect boundaries.
3. **Illumination shifts and texture-noise false positives:** CNN memory-bank methods (e.g., PatchCore) degrade severely under varying lighting conditions (as exposed by the 2025 **MVTec AD 2** benchmark), while naive wavelet-CNN fusion amplifies sensor noise and normal high-frequency fluctuations on stochastic textures (e.g., fabric, carpet, leather).

### 2. Proposed Methodology (`SpecGate-AD v0.3` — Original Contributions)
We propose **SpecGate-AD**, a lightweight, training-free dual-domain few-shot anomaly detection framework with three novel components:
1. **Illumination-Normalized Dual-Domain Representation:** Pairs frozen multi-layer **DINOv2** semantic patch tokens (`448×448` → layers `{6, 9, 12}` → `32×32×768`) with a **Multi-Scale Retinex (MSR, `ε = 0.05`) + Unit-$L_1$ 3-Level 2D Haar Wavelet (`0.25` factor)** spectral branch using impulse-resistant **Top-2 peak pooling** (`mean`, `top-k` peak with `k=2` on Levels 1–2 and `k=1` on Level 3, `std`) aligned 1-to-1 to the same `32×32` spatial grid—eliminating lighting drift, cross-scale `LL` gain inflation, and impulse-spike blow-ups.
2. **Dimensionless NSR Variance-Gated Sub-Band Reliability Weighting:** Estimates each wavelet sub-band's tail-robust normal residual ($\mu_{s,b}, \sigma_{\text{rob}} = \max(\text{std}, (q_{95}-\mu)/1.645)$) directly from the $K$ normal shots via internal self-matching (Leave-One-Shot-Out for $K\ge2$, non-local $3\times3$-excluded self-matching for $K=1$), normalized by each sub-band's RMS signal spread $S_{s,b}$ to yield a **dimensionless Noise-to-Signal Ratio** $\rho_{s,b} = (\mu_{s,b}+\sigma_{s,b})/(S_{s,b}+0.05)$. Softmax gating ($g_{s,b}=\text{softmax}(-\tau \tilde{\rho}_{s,b}), \tau=2.0$) keeps `LL3` healthy while suppressing noisy `HH1` bands on chaotic textures. Sub-band Z-scores use smooth `tanh` saturation ($c=5.0$) before fusion ($\alpha=0.75$), and image-level scores $S_{\text{img}}$ are pooled from the **Gaussian-smoothed coarse map** (decoupled from sharpening).
3. **Contour-Clean Edge- & Morphology-Guided Refinement:** Applies **residual Retinex-guided upsampling** ($r=4, \varepsilon=0.10, \lambda=0.45$) blended with a pre-smoothed map to preserve defect-interior cohesion, modulated by a **smooth-envelope ($\sigma=1.5$), core-gated White + Black Morphological Top-Hat** prior ($r=2, \beta=0.12$, quadratic Level-1 confidence damping), followed by $3\times3$ close-then-open cleanup and $\sigma=1.0$ anti-aliasing.

### 3. Verified Headline Results (Single Global Config, Tesla T4)
- **MVTec AD (15 cats × 3 seeds):** **15 / 15 #1 clean sweep** across all metrics at `K ∈ {1, 2, 5}` (K=5: **95.21** I-AUROC, **97.62** P-AUROC, **94.08** AUPRO@0.30, **76.94** AUPRO@0.05, **23.68** BF1; **15 / 15** per-category K=5 AUPRO@0.05 wins over AnomalyDINO, led by `screw +5.25` and `hazelnut +1.85 / +6.86 BF1`).
- **VisA (12 cats × 2 seeds):** #1 `I-AUROC` (`86.92`/`89.96`) and `AUPRO@0.30` (`88.98`/`92.40`) at both K=1 and K=5; strong PCB micro-defect wins at K=1 (`pcb3 +7.73`, `pcb2 +3.70` AUPRO@0.05 vs. AnomalyDINO).
- **MVTec AD 2 (7 `test_public` cats × 2 seeds):** #1 `P-AUROC` (`87.18`/`89.21`) and official strict `AUPRO@0.05` (`34.10`/`41.15`, **+29.64** vs. PatchCore at K=5).
- **10-Condition Stress Test (8 MVTec cats, K=5):** **10 / 10 #1** on `AUPRO@0.05` (e.g., `illum_glare`: **68.56**, +1.99 vs. AnomalyDINO, +28.25 vs. PatchCore) and **9 / 10 #1** (+1 tie) on `Boundary-F1`.
- **Efficiency (5-shot, Tesla T4):** `ViT-S/14` runs at **30.75 ms (32.5 FPS)** in **4.34 MB**; `ViT-B/14` runs at **40.44 ms (24.7 FPS)** in **8.09 MB** (vs. PaDiM **257 MB**).

### 4. Datasets, Baselines & Evaluation Protocol
- **Datasets:** **MVTec AD** (15 categories, 1/2/5-shot), **VisA** (12 categories, multi-object & PCB micro-defects), **MVTec AD 2** (7 available `test_public` categories; `wall_plugs` absent in public mirror), plus a 10-condition **Illumination & Noise Stress-Test Suite**.
- **Baselines:** PaDiM (WideResNet-50), PatchCore (WideResNet-50), AnomalyDINO (`V0`, DINOv2-only), and Naive Wavelet-DINO (`V1`, un-gated control).
- **Metrics:** Image AUROC, Pixel AUROC, **$\text{AUPRO}_{0.30}$ & strict $\text{AUPRO}_{0.05}$**, **Boundary F1-score**, Memory Footprint (MB), and Inference Latency (ms/image).

---

## 5.2 Faculty Review & Viva Q&A Cheat Sheet

Prepare crisp, confident answers to the toughest questions professors ask:

### Q1: *"Isn't DINOv2 doing most of the heavy lifting? What is actually YOUR novel contribution?"*
**Strong Answer:**
> "DINOv2 is our frozen semantic baseline (`V0` / AnomalyDINO), just like WideResNet-50 is PatchCore's backbone. Our novelty is solving three documented failure modes of DINOv2: (1) sub-patch blindness to 2–4 px defects via Top-2 peak-pooled Retinex + unit-$L_1$ Haar sub-bands, (2) automatic suppression of texture/sensor noise via our **dimensionless NSR Variance-Gated Reliability Weighting** derived from internal normal self-matching, and (3) crisp boundary recovery via **residual Guided + core-gated Morphological Top-Hat Refinement**. Our 6-row ablation (`V0 → V5`) on 15 MVTec AD categories × 3 seeds isolates each gain: overall `SpecGate-AD` wins **15/15** head-to-head metric cells (`+1.05/+1.44/+1.07` AUPRO@0.05 over AnomalyDINO) and **10/10** Stress-Test conditions (`+1.99` on glare)."

### Q2: *"Why not train an end-to-end U-Net or CNN instead of a training-free few-shot framework?"*
**Strong Answer:**
> "Supervised U-Nets require hundreds of pixel-labeled defective training images and fail when a previously unseen defect type appears on a production line. In our problem setting (Theme 2: Few-Shot Industrial Anomaly Detection), we only assume $K = 1, 2,$ or $5$ normal images and **zero** defective images during enrollment. A training-free memory-bank + statistical calibration approach generalizes immediately to unseen defects and enrolls a new factory product in under 2 seconds."

### Q3: *"How does your Variance Gate work when $K = 1$ (only ONE normal image)? You can't take variance across 1 image!"*
**Strong Answer:**
> "Great question—that is why we designed two mathematically consistent self-matching regimes! For $K \ge 2$, we use Leave-One-Shot-Out cross-matching across images. For $K = 1$, we use **Non-Local Spatial Self-Matching**: every patch in the single normal image is matched to its nearest neighbor among all other patches in that same image *excluding* its immediate $3 \times 3$ local neighborhood. Even within 1 single carpet image, chaotic `HH1` fibers have high non-local self-match residual variance, whereas on 1 single metal nut image, smooth surfaces have near-zero `HH1` residual variance—so the gate works seamlessly even at 1-shot!"

### Q4: *"Why use Haar wavelets instead of FFT (Fourier Transform) or Gabor filters?"*
**Strong Answer:**
> "Global FFT loses spatial localization—it tells you *what* frequencies exist in the whole image, not *where* a 3-pixel crack is located. Gabor filter banks are spatially localized, but require choosing many orientation/frequency hyperparameters and are computationally heavier. A 3-level **2D Haar Discrete Wavelet Transform** is orthogonal, multi-scale, $O(N)$ fast, preserves exact dyadic spatial localization ($8\times8$, $4\times4$, $2\times2$ blocks per DINOv2 patch), and naturally separates horizontal (`LH`), vertical (`HL`), and diagonal/point (`HH`) discontinuities."

### Q5: *"What if the defect IS a lighting or color stain—won't Multi-Scale Retinex erase color defects?"*
**Strong Answer:**
> "That is the exact reason we use a **Dual-Domain architecture**! Stream A (DINOv2) sees the original RGB image, so macroscopic color stains, missing parts, or wrong-colored components are immediately caught by $Z_{\text{sem}}$. Stream B (Retinex + Wavelets) focuses specifically on **illumination-invariant surface geometry and micro-texture**. By fusing calibrated $Z_{\text{sem}}$ and $A_{\text{spec}}$, we get color/semantic sensitivity *without* losing illumination invariance for surface defects."

### Q6: *"Why do you report $\text{AUPRO}_{0.05}$ and Boundary F1 when most older papers only report Image and Pixel AUROC?"*
**Strong Answer:**
> "Pixel AUROC is heavily biased by class imbalance: if a scratch covers 0.1% of an image, missing it entirely can still give 96% Pixel AUROC! **$\text{AUPRO}_{0.05}$** weights every individual defect region equally (so tiny scratches matter as much as giant holes) and restricts the false positive rate to $\le 5\%$ (the official strict standard introduced in MVTec AD 2). **Boundary F1** specifically measures whether our morphological-guided refinement recovers sharp defect contours instead of blurry Gaussian blobs."

### Q7: *"Doesn't Morphological Top-Hat amplify normal textures on rough surfaces like carpet?"*
**Strong Answer:**
> "Two safeguards prevent that—plus our `v0.3` core-gating: (1) our high-resolution detail prior weights Level-1 energy by the **same learned NSR Variance Gate $g_{1,b}$** with quadratic damping anchored on `(g_L1 - 0.15)/0.25`; (2) it is smoothed (`σ = 1.5`) and multiplied by **both** the guided map and `core_gate = Norm(A_guided)^2`, so it can only sharpen cores of already-detected anomalies—never background textures. On MVTec AD `V4 → V5`, this boosts `AUPRO@0.05` by **+0.22 to +0.34** and `Boundary-F1` by **+0.18 to +0.43** at every shot count."

### Q8: *"What if an object in the test image is rotated compared to the 1 normal shot?"*
**Strong Answer:**
> "Because our patch memory bank performs **position-agnostic** nearest-neighbor search (unlike PaDiM, which assumes strict pixel-to-pixel alignment), a rotated part can match its normal appearance anywhere in the support bank. Additionally, for $K=1$ or $K=2$, applying 4 lightweight $90^\circ$ rotations to the support images during enrollment (taking <0.2 seconds) makes both DINOv2 and the oriented wavelet sub-bands (`LH`/`HL`) rotation-robust."

### Q9: *"How do you know your hyperparameters ($\alpha, \tau, \beta$) aren't overfitted to MVTec AD?"*
**Strong Answer:**
> "We use **one single fixed global set of hyperparameters** (`SpecGateConfig v0.3`: `α=0.75`, `τ=2.0`, `retinex_eps=0.05`, `spectral_z_cap=5.0`, `guided_eps=0.10`, `blend=0.45`, `β=0.12`) across all 15 categories of MVTec AD, all 12 categories of VisA, and all 7 public MVTec AD 2 categories—zero per-category tuning. Our sensitivity sweep shows rock-solid stability across `τ ∈ [0.5, 8.0]` (`I-AUROC` `96.74–96.76`, `AUPRO@0.05` `78.69–78.84`) and `α ∈ [0.3, 0.85]`."

### Q10: *"What are the honest limitations of SpecGate-AD and future work?"*
*(Professors LOVE honest scientific self-awareness!)*
**Strong Answer:**
> "Three honest limitations: (1) On diffuse/translucent objects in MVTec AD 2 (`vial`, `fruit_jelly`), Gaussian smoothing slightly edges out morphological sharpening on 2-px `Boundary-F1` (`16.02` vs. `15.03` at K=5), even though SpecGate-AD leads strict `AUPRO@0.05` (`41.15` vs. `40.74`). (2) On clean studio MVTec AD images, `V2` and `V3` are within `±0.04` pts—the NSR Variance Gate pays off mainly in interpretability (`hazelnut HH1=0.041`, `walnuts HH1=0.042/LL3=0.128`) and cross-scale robustness. (3) Pure logical anomalies (e.g., wrong count/placement) still need global relational reasoning beyond local k-NN patches, and extreme mirror glare remains challenging without polarization priors."

### Q11: *"Have you tested fixes for heavy impulse noise and dark-room lighting shifts?"*
**Strong Answer:**
> "Yes — we implemented opt-in **SpecGate-AD v0.4** (`SpecGateConfig.v04()`, keeping frozen `v0.3` defaults intact) with a selective `3×3` rail-impulse guard, monotonic gamma tone alignment, test-time `HH1`-MAD gate damping, anomaly-edge coherence adaptive refinement, and free `[CLS]`+`2×2` quadrant consistency. Verified head-to-head on **Colab Pro NVIDIA L4** (`outputs/v04_experiments/v04_summary.json`), `v0.4` recovers 5% salt-and-pepper `AUPRO@0.05` by **+20.79 pts** (`57.53 → 78.32%`, `I-AUROC +6.40`), lifts dark-lighting `AUPRO@0.05` by **+1.66 pts** (`77.18 → 78.84%`), and raises Gaussian `I-AUROC` across all three noise levels (`+0.19` to `+0.26`) with neutral clean MVTec AD (`94.56 → 94.58%`) and AD 2 (`K=1 I-AUROC +0.25`)."
