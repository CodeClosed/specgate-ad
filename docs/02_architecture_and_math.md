# Step 2: SpecGate-AD Architecture & Mathematical Formulation

This guide walks through **SpecGate-AD** stage by stage—from raw RGB input image to final pixel-level anomaly map and image score—with **plain-English intuition**, **exact tensor shapes**, **clean math**, and a **worked numerical example**.

---

## 2.1 End-to-End Architecture Diagram

```mermaid
flowchart TD
    IN["Input Image I (H x W x 3)"] --> A1["Resize 448x448"]
    IN --> B1["Resize 512x512 -> Grayscale / Luminance"]

    subgraph StreamA["Stream A: Semantic Branch (Macro Structure)"]
        A1 --> A2["Frozen DINOv2 ViT-B/14 (Patch=14)"]
        A2 --> A3["Multi-Layer Patch Tokens (Layers 6, 9, 12)"]
        A3 --> A4["L2-Norm Semantic Grid F_sem: (32 x 32 x 768)"]
    end

    subgraph StreamB["Stream B: Illumination-Normalized Spectral Branch (Micro Details)"]
        B1 --> B2["Multi-Scale Retinex (MSR, eps=0.05)"]
        B2 --> B3["3-Level L1-Normalized 2D Haar DWT (0.25 factor)"]
        B3 --> B4["Patch-Aligned Sub-Band Stats (Mean, Top-2 Peak, Std)"]
        B4 --> B5["10 Sub-Band Feature Grids F_{s,b}: (32 x 32 x 3)"]
    end

    subgraph Stage3["Stage 3: Few-Shot NSR Variance-Gated Fusion (CORE NOVELTY)"]
        A4 --> M1["Semantic Memory Bank + Cosine kNN Distance"]
        B5 --> M2["Per-Sub-Band Memory Banks + Tail-Robust Self-Match"]
        M2 --> G1["Dimensionless NSR rho_{s,b} = (mu_{s,b} + sigma_{s,b}) / (S_{s,b} + 0.05)"]
        G1 --> G2["Reliability Gate Weights g_{s,b} = Softmax(-tau * rho_tilde_{s,b})"]
        M1 --> FUSE["Tanh-Capped Z-Score Calibration + Reliability-Weighted Fusion"]
        M2 --> FUSE
        G2 --> FUSE
        FUSE --> COARSE["Coarse Dual-Domain Anomaly Map A_coarse (32 x 32)"]
    end

    subgraph Stage4["Stage 4: Contour-Clean Edge- & Morphology-Guided Refinement"]
        B2 --> HR1["Smooth Top-Hat + Gated Level-1 Prior (sigma=1.5)"]
        B2 --> GUIDE["Guidance Image (Retinex Luminance, 512 x 512)"]
        COARSE --> UP["Residual Guided Filter (r=4, eps=0.10, blend=0.45)"]
        GUIDE --> UP
        UP --> MOD["Core-Gated Boost (beta=0.12) + 3x3 Close-Open + sigma=1.0 AA"]
        HR1 --> MOD
        MOD --> OUT1["Final Pixel Anomaly Map A_final (H x W)"]
        COARSE --> OUT2["Gaussian-Smoothed Coarse Top-q% -> Image Score S_img"]
    end
```

---

## 2.2 Why Two Input Resolutions (`448×448` and `512×512`)?

This is a neat engineering detail worth explaining to your faculty:
- **DINOv2** has a fixed patch size of $P = 14$. Resizing to $448 \times 448$ produces an exact **$32 \times 32$** spatial token grid ($448 / 14 = 32$).
- **2D Haar Wavelet Transform** halves spatial dimensions at every level (dyadic powers of 2). Resizing to $512 \times 512$ produces:
  - **Level 1 DWT:** $256 \times 256 \rightarrow$ divides cleanly into $32 \times 32$ cells of size **$8 \times 8$** each!
  - **Level 2 DWT:** $128 \times 128 \rightarrow$ divides cleanly into $32 \times 32$ cells of size **$4 \times 4$** each!
  - **Level 3 DWT:** $64 \times 64 \rightarrow$ divides cleanly into $32 \times 32$ cells of size **$2 \times 2$** each!

Because both streams align to the **exact same $32 \times 32$ spatial grid** with zero fractional rounding or misalignment, every semantic token $(i, j)$ maps 1-to-1 to its corresponding multi-scale wavelet patch!

---

## 2.3 Stage 1 — Stream A: Multi-Layer Semantic Branch (Frozen DINOv2)

**Intuition:** Even with only 1–5 normal images, a self-supervised Vision Transformer pretrained on 142M images (**DINOv2**) already understands object geometry, parts, and structural layouts.

1. Resize input RGB image to $448 \times 448$ and apply standard ImageNet normalization.
2. Pass through frozen **DINOv2 ViT-B/14** (or ViT-S/14 for an ultra-lightweight variant).
3. Instead of taking *only* the last layer (which is overly abstract and loses local geometry), extract and average patch tokens from **intermediate + deep layers** (e.g., blocks $\{6, 9, 12\}$ for ViT-B/14, or $\{4, 8, 12\}$ for ViT-S/14), discarding the `[CLS]` (and register, if using `dinov2_reg`) tokens:
   $$F_{\text{sem}}(i, j) = \frac{\tilde{f}(i, j)}{\|\tilde{f}(i, j)\|_2}, \quad \tilde{f}(i, j) = \frac{1}{|\mathcal{L}|} \sum_{\ell \in \mathcal{L}} \text{LayerNorm}\!\left(T^{(\ell)}(i, j)\right)$$
4. **Optional background masking (for object categories):** Following AnomalyDINO, a quick PCA of DINOv2 tokens can optionally mask out uniform studio backgrounds when computing image scores (useful for isolated objects like screws/capsules, disabled automatically for full-frame textures like carpet/grid).
5. **Output shape:** $F_{\text{sem}} \in \mathbb{R}^{32 \times 32 \times D}$ ($D = 768$ for ViT-B/14, $D = 384$ for ViT-S/14).

---

## 2.4 Stage 2 — Stream B: Illumination-Normalized Spectral Branch

**Intuition:** Why do standard CNNs and raw wavelets break under lighting changes? Because an observed image $I(x, y)$ is the product of **illumination** $L(x, y)$ (which varies with factory lamps/shadows) and **surface reflectance** $R(x, y)$ (the true physical material and defects):
$$I(x, y) = L(x, y) \cdot R(x, y)$$

### Step 2A: Multi-Scale Retinex (MSR) Illumination Normalization
Convert $I$ ($512 \times 512$) to luminance $Y(x, y) \in [0, 1]$. Taking the logarithm turns multiplication into addition ($\log I = \log L + \log R$). Since illumination $L$ varies smoothly across space, blurring $\log Y$ with Gaussian kernels $G_{\sigma_m}$ estimates $\log L$. Subtracting it recovers **illumination-invariant reflectance**:
$$R_{\text{MSR}}(x, y) = \sum_{m=1}^{3} \frac{1}{3} \Big[\log\big(Y(x, y) + \epsilon\big) - \log\big((G_{\sigma_m} * Y)(x, y) + \epsilon\big)\Big]$$
with $\sigma \in \{15, 80, 250\}$ and $\epsilon = 0.05$ (prevents dark-shadow noise amplification). We then apply robust standardization (zero median, unit interquartile range, clipped to $[-3.5, 3.5]$) to obtain $\hat{R}(x, y)$.

> **Why this beats CLAHE alone:** CLAHE boosts contrast in dark uniform regions and amplifies sensor noise unpredictably, whereas MSR explicitly removes multiplicative illumination gradients across multiple spatial scales.

### Step 2B: Scale-Invariant 3-Level 2D Haar Discrete Wavelet Transform (DWT)
Apply a 3-level 2D Haar DWT with **unit-$L_1$-normalized filters** ($0.25$ factor instead of orthonormal $0.5$) to $\hat{R} \in \mathbb{R}^{512 \times 512}$ so Levels 1, 2, and 3 share identical physical reflectance units (preventing progressive $2\times/4\times/8\times$ `LL` gain inflation across levels):
- **Level 1 ($256 \times 256$):** Captures **microscopic** 1–4 px scratches, pinholes, and sharp edges in $(LH_1, HL_1, HH_1)$.
- **Level 2 ($128 \times 128$):** Captures **medium-scale** cracks, thread breaks, and local surface roughness in $(LH_2, HL_2, HH_2)$.
- **Level 3 ($64 \times 64$):** Captures **coarser** structural ripples and low-frequency shading/stain deviations in $(LL_3, LH_3, HL_3, HH_3)$.

This yields **10 distinct frequency sub-bands**:
$$\mathcal{B} = \{LH_1, HL_1, HH_1, \; LH_2, HL_2, HH_2, \; LL_3, LH_3, HL_3, HH_3\}$$
- $LH$: Horizontal edges/scratches
- $HL$: Vertical edges/scratches
- $HH$: Diagonal edges, corners, tiny spots/pinholes
- $LL_3$: Coarsest reflectance structure (catches dark stains/discoloration)

### Step 2C: Impulse-Resistant Peak-Preserving Sub-Patch Pooling to the $32 \times 32$ Grid
For each sub-band $b \in \mathcal{B}$ at scale $s$, partition its magnitude map $|W_{s,b}|$ (and signed values for $LL_3$ mean) into the $32 \times 32$ non-overlapping patch blocks (block size $8\times8$ at Level 1, $4\times4$ at Level 2, $2\times2$ at Level 3). For every cell $(i, j)$, compute a 3-dimensional descriptor using **top-$k_p$ mean peak pooling** ($k_p = 2$ for Levels 1–2 where block area $\ge 16$, $k_p = 1$ for Level 3):
$$F_{s,b}(i, j) = \Big[\, \underbrace{\text{mean}(|W_{s,b}|_{ij})}_{\text{average texture energy}}, \; \underbrace{\text{mean}(\text{Top-}k_p(|W_{s,b}|_{ij}))}_{\text{catches thin scratches, resists 1px salt\&pepper!}}, \; \underbrace{\text{std}(|W_{s,b}|_{ij})}_{\text{local roughness variance}} \,\Big] \in \mathbb{R}^3$$

> **Why Top-2 peak beats raw `mean` and raw `max`:** `mean` washes out a 2-pixel hairline scratch inside a $16\times16$ patch, while raw `max` explodes on a single dead/salt-and-pepper pixel. Averaging the top 2 coefficients catches real multi-pixel scratches while suppressing isolated impulse spikes.

---

## 2.5 Stage 3 — Few-Shot Variance-Gated Sub-Band Reliability Weighting *(The Core Novelty!)*

This is the mathematical heart of **SpecGate-AD**—what makes it genuinely better than naive wavelet fusion and pure DINOv2.

### The Core Question
Given **only $K \in \{1, 2, 5\}$ normal reference images**, how can the model *automatically know* whether high-frequency sub-band $HH_1$ is a **reliable defect detector** (like on a smooth metal nut) or a **noisy false-alarm generator** (like on a rough carpet)?

### Step 3A: Build Compact Memory Banks from the $K$ Normal Shots
For the semantic stream and each of the 10 spectral sub-bands $(s, b) \in \mathcal{B}$:
- Store the normal patch descriptors from all $K$ support images:
  - Semantic bank: $\mathcal{M}_{\text{sem}} \in \mathbb{R}^{(K \cdot 1024) \times D}$ (for $K=5$, only $5120$ vectors $\approx 15\text{ MB}$ in FP16—tiny!)
  - Spectral banks: $\mathcal{M}_{s,b} \in \mathbb{R}^{(K \cdot 1024) \times 3}$ (for $K=5$, only $60\text{ KB}$ per sub-band—practically zero memory!)

*(Optional augmentation for $K=1$ or $K=2$: adding mild rotations/flips for rotation-invariant textures expands the support bank cleanly without overfitting.)*

### Step 3B: Measure Each Sub-Band's Normal Noise Floor (Internal Self-Matching)
Before seeing *any* test image, we score the **normal support patches against themselves** to measure how unpredictable each sub-band is on *normal* surfaces:
- **When $K \ge 2$ (Leave-One-Shot-Out Cross-Matching):** For each support image $k \in \{1, \dots, K\}$, compute the nearest-neighbor distance of every patch $(i, j)$ in image $k$ against the bank built from the *other* $K-1$ normal images:
  $$r^{(k)}_{s,b}(i, j) = \min_{p \in \mathcal{M}^{(-k)}_{s,b}} \big\| F^{(k)}_{s,b}(i, j) - p \big\|_2$$
- **When $K = 1$ (Non-Local Self-Matching):** Compute each patch's nearest-neighbor distance to all other patches in the same normal image *excluding* its immediate $3 \times 3$ spatial neighborhood (so it cannot cheat by matching itself or an overlapping neighbor):
  $$r^{(1)}_{s,b}(i, j) = \min_{(u,v) \notin \mathcal{N}_{3\times3}(i,j)} \big\| F^{(1)}_{s,b}(i, j) - F^{(1)}_{s,b}(u, v) \big\|_2$$

Collect all normal residuals $\{r_{s,b}\}$ across the support set and compute **tail-robust calibration statistics** (prevents zero-inflated smooth backgrounds from collapsing $\sigma_{s,b}$):
- **Normal residual mean:** $\mu_{s,b} = \text{mean}(r_{s,b})$
- **Tail-robust residual std:** $\sigma_{s,b} = \max\!\Big(\text{std}(r_{s,b}), \; \frac{q_{95}(r_{s,b}) - \mu_{s,b}}{1.645}\Big)$
- **Sub-band RMS signal spread:** $S_{s,b} = \sqrt{\mathbb{E}_{p \in \mathcal{M}_{s,b}}\big[\|p - \bar{p}_{s,b}\|_2^2\big]}$
- **Dimensionless Noise-to-Signal Ratio (NSR):**
  $$\rho_{s,b} = \frac{\mu_{s,b} + \sigma_{s,b}}{S_{s,b} + 0.05}$$

*(Dividing by $S_{s,b} + 0.05$ puts signed coarse `LL3` and sparse high-frequency `HH1` on the exact same dimensionless reliability scale so `LL3` never collapses to zero! The exact same internal self-match runs on the Semantic stream using cosine distance $1 - \cos(\cdot, \cdot)$ to obtain $\mu_{\text{sem}}, \sigma_{\text{sem}}$.)*

### Step 3C: Compute NSR Variance-Gated Sub-Band Reliability Weights
Normalize $\tilde{\rho}_{s,b} = \rho_{s,b} / (\text{mean}(\rho) + 10^{-6})$ and convert into **Reliability Gate Weights** via temperature-scaled softmax ($\tau = 2.0$):
$$g_{s,b} = \frac{\exp\!\big(-\tau \cdot \tilde{\rho}_{s,b}\big)}{\sum_{(s', b') \in \mathcal{B}} \exp\!\big(-\tau \cdot \tilde{\rho}_{s', b'}\big)}, \qquad \sum_{(s,b) \in \mathcal{B}} g_{s,b} = 1$$

### Step 3D: Tanh-Saturated Z-Score Calibration & Dual-Domain Fusion
At test time, for a query image patch $(i, j)$:
1. **Compute raw k-NN distances** (average distance to top-$k$ nearest neighbors, $k=3$, for noise resistance):
   - Semantic distance: $d_{\text{sem}}(i, j) = \frac{1}{k}\sum_{m=1}^{k} \big(1 - \cos(F_{\text{sem}}(i, j), \, p^{(m)}_{\text{sem}})\big)$
   - Spectral sub-band distance: $d_{s,b}(i, j) = \frac{1}{k}\sum_{m=1}^{k} \big\|F_{s,b}(i, j) - p^{(m)}_{s,b}\big\|_2$
2. **Statistically calibrate into Z-scores** using $\sigma_{\text{floor}} = 0.02$, and apply **smooth `tanh` saturation** ($c = 5.0$) to spectral Z-scores so extreme normal bubbles/wrinkles cannot hijack semantic detections:
   $$Z_{\text{sem}}(i, j) = \max\!\left(0, \; \frac{d_{\text{sem}}(i, j) - \mu_{\text{sem}}}{\max(\sigma_{\text{sem}}, \sigma_{\text{floor}})}\right), \qquad Z_{s,b}(i, j) = c \cdot \tanh\!\left(\frac{1}{c} \max\!\left(0, \; \frac{d_{s,b}(i, j) - \mu_{s,b}}{\max(\sigma_{s,b}, \sigma_{\text{floor}})}\right)\right)$$
3. **Variance-Gated Spectral Anomaly Map ($32 \times 32$):**
   $$A_{\text{spec}}(i, j) = \sum_{(s,b) \in \mathcal{B}} g_{s,b} \cdot Z_{s,b}(i, j)$$
4. **Coarse Dual-Domain Anomaly Map ($32 \times 32$):**
   $$A_{\text{coarse}}(i, j) = \alpha \cdot Z_{\text{sem}}(i, j) + (1 - \alpha) \cdot A_{\text{spec}}(i, j)$$
   (Default $\alpha = 0.75$, anchoring global structure on DINOv2 while letting reliability-gated wavelets sharpen fine surface defects and illumination invariance.)

---

## 2.6 Worked Numerical Example: *Smooth Metal Nut* vs. *Noisy Carpet*

This example makes the intuition unforgettable during faculty reviews:

### Case A: Smooth Metal Nut with a 2-pixel Hairline Scratch
- On the $K=4$ normal metal nuts, the surface is smooth:
  - $HH_1$ normal noise floor $\tilde{\nu}_{1, HH} = 0.05$ (nearly silent!) $\implies$ **High Gate Weight $g_{1, HH} = 0.22$**.
  - $LL_3$ normal noise floor $\tilde{\nu}_{3, LL} = 0.12$ $\implies$ moderate weight $g_{3, LL} = 0.12$.
- On a test metal nut with a tiny 2-pixel scratch:
  - **DINOv2 (`AnomalyDINO`):** Patch averaging dilutes the scratch $\implies Z_{\text{sem}} = 1.4$ (**borderline / missed!**).
  - **Wavelet $HH_1$ `max` energy:** Spikes massively over the silent normal floor $\implies Z_{1, HH} = 11.5$!
  - **SpecGate-AD:** High gate $g_{1, HH}$ lets that $11.5$ signal pass right through $\implies$ **crisp, unmistakable detection!**

### Case B: Rough Carpet with Sensor Noise (Normal Test Image)
- On the $K=4$ normal carpets, fine fibers fluctuate randomly everywhere:
  - $HH_1$ normal noise floor $\tilde{\nu}_{1, HH} = 0.85$ (chaotic!) $\implies$ **Tiny Gate Weight $g_{1, HH} = 0.02$** (automatically muted!).
  - Coarser structural bands ($LH_3, HL_3, LL_3$) have lower noise floor $\tilde{\nu} \approx 0.20$ $\implies$ higher gate weights.
- On a *normal* test carpet with slightly higher camera noise:
  - **Naive Wavelet-CNN:** Fixed high weight on $HH_1$ fires false alarms across the whole carpet!
  - **SpecGate-AD:** $g_{1, HH} = 0.02$ suppresses the noise, while $Z_{\text{sem}}$ and coarse bands confirm the carpet weave is normal $\implies$ **zero false positives!**

---

## 2.7 Stage 4 — Edge- & Morphology-Guided Coarse-to-Fine Refinement

**Intuition:** $A_{\text{coarse}}$ is only $32 \times 32$. If you naively upsample it and apply Gaussian blur (like PatchCore and AnomalyDINO do), a sharp 3-pixel crack becomes a 25-pixel-wide blurry cloud.

SpecGate-AD replaces Gaussian blur with a **3-step classical-meets-modern Machine Vision refinement**:

### Step 4A: Residual Edge-Preserving Guided Upsampling
Bilinearly upsample $A_{\text{coarse}}$ from $32 \times 32$ to $512 \times 512$ and pre-smooth lightly ($A_{\text{smooth}} = G_{\sigma=4} * \text{Up}(A_{\text{coarse}})$). Apply a **Fast Guided Filter** (He et al., closed-form linear time $O(N)$) using normalized Retinex reflectance $\tilde{R} \in [0, 1]$ as guidance, then blend residually ($\lambda = 0.45$) so uniform defect interiors stay cohesive while true object/scratch boundaries sharpen:
$$A_{\text{guided}} = (1 - \lambda)\, A_{\text{smooth}} + \lambda \cdot \text{GuidedFilter}\big(\text{guide}=\tilde{R}, \; \text{src}=A_{\text{smooth}}, \; r=4, \; \varepsilon=0.10\big)$$

### Step 4B: Smooth-Envelope Core-Gated Morphological Top-Hat Boost
Compute combined **White + Black Morphological Top-Hat** on $\hat{R}$ ($r = 2\text{ px}$) and fuse with gated Level-1 wavelet details $E_{1,\text{gated}} = \sum_{b \in \{LH_1, HL_1, HH_1\}} g_{1,b} |W_{1,b}|$, normalized to $[0, 1]$ and smoothed ($\sigma = 1.5$) into $P_{\text{smooth}}$ (eliminates 1-px sawtooth contours!). Gate the boost quadratically by **both** Level-1 reliability confidence $c_{L1} = \text{clip}\!\big((\sum g_{1,b} - 0.15)/0.25, 0, 1\big)^2$ and the normalized defect core $C = \text{Norm}_{p99}(A_{\text{guided}})^2$:
$$A_{\text{boosted}} = A_{\text{guided}} \cdot \big(1 + (\beta \cdot c_{L1}) \cdot C \cdot P_{\text{smooth}}\big), \qquad \beta = 0.12$$

### Step 4C: Morphological Cleanup, Anti-Aliasing & Decoupled Image Scoring
1. **Morphological Closing** ($3\times3$ kernel) bridges 1–2 px gaps along thin cracks, followed by **Morphological Opening** ($3\times3$ kernel) to strip isolated sensor noise spikes.
2. **Light anti-aliasing** ($G_{\sigma=1.0}$) removes discrete morphological staircase steps, keeping contours smooth within 2-px Boundary-F1 tolerance, then resize $A_{\text{final}}$ to $(H, W)$.
3. **Decoupled Image-Level Anomaly Score ($S_{\text{img}}$):** Computed from the **Gaussian-smoothed coarse fusion map** (decoupled from Stage-4 edge/Top-Hat sharpening so normal specular dots never poison `I-AUROC`), taking the mean of the top-$q\%$ pixels ($q = 0.5\%$):
   $$S_{\text{img}} = \text{Mean}\!\Big(\text{TopK}_{q\%}\big(G_{\sigma_{\text{out}}} * \text{Up}(A_{\text{coarse}})\big)\Big)$$

---

## 2.8 Summary of Hyperparameters (Single Global Config Across All Datasets)

| Parameter | Default (`v0.3`) | Meaning |
| :--- | :--- | :--- |
| Backbone | `vit_base_patch14_dinov2.lvd142m` | Frozen semantic extractor (lightweight `vit_small_patch14_dinov2` hits 32.5 FPS / 4.34 MB) |
| DINOv2 layers $\mathcal{L}$ | `{6, 9, 12}` (`0`-idx `5, 8, 11`) | Mid-to-deep multi-scale semantic representation |
| MSR scales $\sigma$, $\epsilon$ | `{15, 80, 250}`, `0.05` | Multi-Scale Retinex illumination estimation + dark-noise floor |
| Wavelet family | `haar` (3 levels, `0.25` $L_1$-norm) | Scale-invariant Haar DWT + top-2 peak pooling (L1/L2) |
| Gate temperature $\tau$ | `2.0` | Sharpness of NSR Variance Gate softmax |
| Z-score floor / `tanh` cap $c$ | `0.02` / `5.0` | Prevents zero-variance blow-up & outlier hijacking |
| Fusion balance $\alpha$ | `0.75` | Semantic vs. NSR Variance-Gated Spectral blend |
| Guided Filter $(r, \varepsilon, \lambda)$ | `(4, 0.10, 0.45)` | Residual edge-snapping upsampling |
| Morph boost $(r_{\text{th}}, \beta, k)$ | `(2, 0.12, 3)` | Core-gated smooth-envelope Top-Hat + 3×3 close-open + `sigma=1.0` AA |

---

## 2.9 Opt-In `v0.4` Test-Time Robustness Extensions (`SpecGateConfig.v04()`)

To address real-world impulse spikes, extreme exposure drift, and heavy Gaussian grain without changing frozen `v0.3` defaults (all flags default to `False` in `SpecGateConfig()`), five opt-in upgrades are available via `SpecGateConfig.v04()`:

1. **Selective `3×3` Rail-Impulse Guard (`use_test_time_denoise=True`):** Measures the fraction of extreme rail pixels (`≤ 0.03` or `≥ 0.97`) deviating by `> 0.07` from their `3×3` replicate-padded spatial median. Only when query rate exceeds `ref_impulse_rate + 0.003` are those isolated spike pixels replaced — leaving clean photos untouched (`sp_5pct` `AUPRO@0.05`: `57.53 → 78.32%`, **`+20.79 pts`** on Colab Pro L4).
2. **Monotonic Gamma Tone Alignment (`use_tone_align=True`):** Applies a smooth clipped gamma curve (`γ ∈ [0.45, 2.2]`) to the semantic branch only when query median luminance drifts beyond `2 × max(ref_std, 0.04)` (`illum_dark` `AUPRO@0.05`: `77.18 → 78.84%`, **`+1.66 pts`**).
3. **Test-Time `HH1`-MAD Gate Damping (`use_test_time_gate=True`):** Estimates query noise via `1.4826 × MAD(HH1)`. When `noiseRatio = q_mad / (ref_mad + 0.015) > 1.6`, damps `LH1`/`HL1`/`HH1` weights by `1 / noiseRatio^1.5` and re-normalizes (lifts `I-AUROC` `+0.19` to `+0.26` across `gauss_10/20/30`).
4. **Anomaly-Edge Coherence Adaptive Refinement (`use_adaptive_refinement=True`):** Scales guided blend, Top-Hat boost, and `close→open` cleanup by Sobel edge coherence `sharp_conf = clamp((anom_edge/bg_edge - 0.65)/0.65, 0, 1)` to keep diffuse/translucent anomalies smooth.
5. **Free `[CLS]` + `2×2` Quadrant Global Consistency (`use_global_logical=True`, `logical_weight=0.12`):** Reuses DINOv2's `[CLS]` token and `2×2` pooled patch quadrants from the existing forward pass (zero extra backbone compute) to nudge layout/logical anomaly scores.

Verified head-to-head results are documented in Section 6.9 of [`06_experimental_results.md`](./06_experimental_results.md).

---

**Next:** Proceed to [`03_datasets_metrics_and_baselines.md`](./03_datasets_metrics_and_baselines.md) to understand the exact benchmarks, stress tests, baselines, and evaluation metrics.
