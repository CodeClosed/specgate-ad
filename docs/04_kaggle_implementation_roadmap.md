# Step 4: Step-by-Step Kaggle Implementation Roadmap

This guide translates **SpecGate-AD** into a clean, modular, **6-notebook Kaggle workflow** designed specifically around free Kaggle limits (**T4 x2 or P100 16 GB VRAM, 30 GPU hrs/week, 12h max session, ~20 GB working disk**).

---

## 4.1 Kaggle Environment Setup (Use in Every Notebook)

- **Accelerator:** `GPU T4 x2` (or `GPU P100` — both run DINOv2 ViT-B/14 effortlessly in FP16!).
- **Internet:** ON (only needed in Cell 1 to install packages and download pretrained DINOv2 weights once; save weights to a Kaggle Dataset if you want instant offline startup).
- **Cell 1 — Standard Dependencies:**
  ```python
  !pip install -q timm pywavelets kornia scikit-image scipy faiss-cpu opencv-python-headless
  ```
  - `timm`: loads frozen `vit_base_patch14_dinov2.lvd142m` (or `vit_small_patch14_dinov2.lvd142m`) cleanly with `dynamic_img_size=True` so `448x448` works natively.
  - `pywavelets` (or pure-PyTorch `conv2d` Haar filters — even faster on GPU!).
  - `kornia` / `opencv`: fast GPU/CPU Guided Filter and Morphological Top-Hat / Opening / Closing.
  - `faiss-cpu` (or pure PyTorch `torch.cdist` / matrix multiply on GPU — for $K \le 5$ shots, $K \cdot 1024 \le 5120$ vectors fits entirely in GPU L2 cache and runs in **<1 millisecond** using pure `torch.matmul`!).

> **Pro tip for Kaggle speed:** Since $K \in \{1, 2, 5\}$ gives at most $5120$ patch vectors per memory bank, **do NOT use slow CPU `sklearn.NearestNeighbors`**! Use batched GPU matrix multiplication (`1 - Q @ M.T` for cosine distance, `torch.cdist(Q, M)` for L2 distance). That makes an entire 15-category MVTec AD run finish in **under 5 minutes on a T4 GPU**!

---

## 4.2 The 6-Notebook Execution Plan

Build and verify one notebook at a time. Never jump straight to Notebook 6 before verifying Notebook 2's baseline numbers match published papers!

### Notebook 1 — `01_data_and_stresstest_setup.ipynb` (Day 1)
**Goal:** Verify datasets, deterministic $K$-shot splits, and build the illumination/noise stress-test generator.
- Attach Kaggle MVTec AD dataset (`/kaggle/input/mvtec-ad/...`) and VisA dataset.
- Write a deterministic `sample_k_shot(category_dir, K, seed)` function that saves exact file lists for `K ∈ {1, 2, 5}` and `seed ∈ {0, 1, 2}` to `/kaggle/working/splits.json` (so **every baseline and ablation uses the exact same images**!).
- Implement and visually verify:
  - Multi-Scale Retinex (MSR) normalization (`sigma = [15, 80, 250]`) on dark/glare/gradient images — plot side-by-side RGB vs. Retinex reflectance!
  - 3-level 2D Haar DWT (`LH, HL, HH` sub-bands) on a smooth `metal_nut` scratch vs. normal `carpet` — verify visually that the scratch lights up in `LH1/HL1/HH1`!
  - Synthetic stress-test transforms (`apply_lighting_shift`, `apply_gaussian_noise`, `apply_salt_pepper_noise`).
- **Sanity check:** Save 3 diagnostic figures proving Retinex neutralizes lighting gradients and Haar `HH1` exposes 2px scratches.

### Notebook 2 — `02_baselines_benchmark.ipynb` (Days 2–3)
**Goal:** Implement & benchmark the 4 baselines on MVTec AD (`K = 1, 2, 5`, 3 seeds) and save raw results to `baselines_mvtec.csv`.
1. Implement unified metric evaluator (`eval_metrics.py`):
   - `compute_image_auroc(scores, labels)`
   - `compute_pixel_auroc(maps, masks)`
   - `compute_aupro(maps, masks, max_fpr=0.30)` and `compute_aupro(..., max_fpr=0.05)`
   - `compute_boundary_f1(maps, masks, tolerance=2)`
2. Run and log all 4 baselines:
   - **PaDiM** (WideResNet-50, random 550 channels, shrinkage covariance for few-shot stability)
   - **PatchCore** (WideResNet-50 layers 2+3, greedy coreset / full bank for $K\le 5$)
   - **AnomalyDINO** (Frozen DINOv2 ViT-B/14, cosine k-NN, bilinear + Gaussian blur $\sigma=4$)
   - **Naive Wavelet-DINO** (DINOv2 + equal-weight Haar DWT, no Retinex, no Variance Gate, Gaussian blur)
- **Sanity check:** On MVTec AD 1-shot, your **AnomalyDINO** baseline should achieve roughly **~94–96% Image AUROC** and **~95–97% Pixel AUROC**. If it is way lower (e.g., 75%), debug image normalization or token reshaping before moving on!

### Notebook 3 — `03_specgate_ad_core.ipynb` (Days 4–6)
**Goal:** Implement **SpecGate-AD** cleanly in modular PyTorch classes and verify it beats all 4 baselines!
Build 4 clean, self-contained classes:
1. `SemanticExtractor` — Frozen DINOv2 (`448x448` $\rightarrow$ layers `{6, 9, 12}` $\rightarrow$ L2-normalized `32x32x768`).
2. `SpectralExtractor` — `512x512` $\rightarrow$ Multi-Scale Retinex $\rightarrow$ 3-Level Haar DWT $\rightarrow$ 10 sub-bands pooled (`mean, max, std`) to `32x32x3`, PLUS high-res Level-1 detail maps (`256x256`) and Retinex reflectance (`512x512`).
3. `VarianceGatedMemoryBank` —
   - `.fit(support_images)`: stores semantic + 10 spectral banks; runs Leave-One-Shot-Out ($K\ge2$) or Non-Local $3\times3$-excluded self-matching ($K=1$); computes $(\mu, \sigma)$, normal noise floor $\nu_{s,b}$, and gate weights $g_{s,b}$.
   - `.predict_coarse(query_image)`: computes k-NN distances, applies Z-score calibration, multiplies by $g_{s,b}$, fuses $A_{\text{coarse}} = \alpha Z_{\text{sem}} + (1-\alpha) A_{\text{spec}}$.
4. `MorphEdgeRefiner` —
   - Guided Filter upsampling (`32x32` $\rightarrow$ `512x512`) guided by Retinex reflectance $\hat{R}$.
   - White + Black Morphological Top-Hat ($r=3$) combined with gated Level-1 energy $\rightarrow$ multiplicative micro-defect boost $(1 + \beta P_{\text{hr}})$.
   - Morphological Opening ($3\times3$) + Closing ($3\times3$) $\rightarrow$ resize to $(H, W)$ + Top-$q\%$ image score.
- **Sanity check:** Print the learned gate weights $g_{s,b}$ for `metal_nut` vs. `carpet`! You should immediately see **higher Level-1 `HH1/LH1/HL1` weights on `metal_nut`** and **suppressed Level-1 `HH1` weights on `carpet`**!

### Notebook 4 — `04_ablation_and_sensitivity.ipynb` (Days 7–8)
**Goal:** Produce the publication-grade **Ablation Table** and **Hyperparameter Sensitivity Plots** (this is what separates an A+ research paper from a hobby project!).

Run the exact 6-row progressive ablation on MVTec AD (1-shot & 5-shot, averaged over 3 seeds):

| Variant | DINOv2 | MSR Retinex | 3-Lvl Haar DWT | Variance Gate $g_{s,b}$ | Morph-Edge Refine | I-AUROC | P-AUROC | $\text{AUPRO}_{0.05}$ | BF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0** (AnomalyDINO baseline) | ✓ | ✗ | ✗ | ✗ | ✗ | — | — | — | — |
| **V1** (+ Naive Wavelet) | ✓ | ✗ | ✓ | ✗ | ✗ | — | — | — | — |
| **V2** (+ Retinex Norm) | ✓ | ✓ | ✓ | ✗ | ✗ | — | — | — | — |
| **V3** (+ Variance Gate) | ✓ | ✓ | ✓ | ✓ | ✗ | — | — | — | — |
| **V4** (+ Guided Up only) | ✓ | ✓ | ✓ | ✓ | Guided | — | — | — | — |
| **V5 (Full SpecGate-AD)** | ✓ | ✓ | ✓ | ✓ | Guided + Morph | **Best** | **Best** | **Best** | **Best** |

Also run 3 lightweight hyperparameter sweeps (on a fast 4-category dev subset: `carpet`, `metal_nut`, `pill`, `transistor`):
- Gate temperature $\tau \in \{0.5, 1.0, 2.0, 4.0, 8.0\}$
- Fusion weight $\alpha \in \{0.0, 0.3, 0.5, 0.6, 0.7, 0.85, 1.0\}$
- Backbone speed vs. accuracy: `ViT-S/14` (21M params, ultra-fast) vs. `ViT-B/14` (86M params)

### Notebook 5 — `05_visa_mvtecad2_and_robustness.ipynb` (Days 9–11)
**Goal:** Run the final multi-benchmark evaluation & robustness stress tests:
1. **VisA (1-shot & 5-shot):** Highlights SpecGate-AD's superiority on tiny PCB & multi-instance defects.
2. **MVTec AD 2 (1-shot & 5-shot, including lighting-shift split):** Highlights SpecGate-AD's large jump in $\text{AUPRO}_{0.05}$ under difficult optics & lighting.
3. **MVTec AD Stress-Test Suite:** Compare PatchCore, AnomalyDINO, Naive Wavelet-DINO, and SpecGate-AD under:
   - Illumination shifts (dark, glare, directional gradient)
   - Gaussian noise ($\sigma = 10, 20, 30$)
   - Salt-and-Pepper noise ($1\%, 3\%, 5\%$)
4. **Efficiency benchmark:** Table of Memory Bank MB & Inference Latency (ms/image) on Kaggle T4.

### Notebook 6 — `06_paper_figures_and_visuals.ipynb` (Day 12)
**Goal:** Generate crisp, high-DPI (300 DPI) plots for your report and presentation slides:
1. **Visual Heatmap Grid (6 columns):** Input Image | Ground Truth Mask | PatchCore | AnomalyDINO | Naive Wavelet-DINO | **SpecGate-AD** (pick 4 killer failure cases: a tiny hairline scratch on `metal_nut`/`pill`, a `carpet` normal image under noise, a dark/glare shifted image, and a thin crack on `MVTec AD 2`/`VisA`!).
2. **Variance Gate Bar Chart:** Side-by-side learned gate weights $g_{s,b}$ across the 10 wavelet sub-bands for *Smooth Object (`metal_nut`)* vs. *Stochastic Texture (`carpet`)* — visually proves the core novelty in 3 seconds!
3. **Robustness Degradation Curves:** Line plots of AUROC & $\text{AUPRO}_{0.05}$ vs. Noise Level ($\sigma$) and Illumination Gamma ($\gamma$) — showing PatchCore & Naive Wavelet dropping steeply while SpecGate-AD stays flat!
4. **Pareto Scatter Plot:** $\text{AUPRO}_{0.05}$ vs. Inference Latency (ms) & Memory Bank Size (MB).

### Follow-Up Colab Pro L4 Notebooks (`07_*.ipynb`)
- **`07_colab_mvtecad2.ipynb`:** Selective-extract runner for **MVTec AD 2** (`/train/good/` and `/test_public/` only, skipping ~20 GB of unlabeled `test_private`).
- **`07_specgate_v04_benchmark.ipynb`:** Head-to-head **`SpecGate-AD v0.3` vs. opt-in `v0.4`** evaluation across MVTec AD 2 (7 cats, `K=1,5`, 2 seeds), MVTec AD (`K=5`, 15 cats), and the 10-condition Stress Test (8 cats), outputting `outputs/v04_experiments/`.

---

## 4.3 Common Kaggle Pitfalls (Avoid These Early!)

1. **Data Leakage in Hyperparameter Tuning:** Never tune $\alpha, \tau, \beta$ on all 15 test categories and report those same numbers as "unseen". Tune defaults on a small dev subset (or keep fixed theoretical defaults like $\tau=2.0, \alpha=0.75$) and apply **identical global hyperparameters** across *every* category of MVTec AD, VisA, and MVTec AD 2!
2. **Memory Leaks Across Categories:** After finishing each category in a loop, call `del bank; torch.cuda.empty_cache()` so GPU RAM never creeps up.
3. **Slow AUPRO Calculation:** Computing exact connected-component PRO at 1,000 thresholds in pure Python loops is slow. Downsample anomaly maps + GT masks to `256x256` during AUPRO evaluation (standard practice in `anomalib` & PatchCore repos) and sample 200 log-spaced thresholds between min and max scores — makes AUPRO 20x faster with <0.05% numerical difference!
4. **Background vs. Foreground Masking:** Be consistent! If you enable DINOv2 PCA foreground masking on object categories, enable it identically for both `AnomalyDINO` and `SpecGate-AD` so improvements come strictly from your novel contributions, not a hidden trick.
5. **Reproducibility:** Always fix `random`, `numpy`, and `torch` seeds (`seed = 0, 1, 2`) and save every CSV result to `/kaggle/working/` (and commit/download it as a Kaggle Notebook Output version).

---

**Next:** Proceed to [`05_faculty_proposal_and_viva_qa.md`](./05_faculty_proposal_and_viva_qa.md) for your copy-pasteable Faculty Synopsis and Viva Defense Cheat Sheet.
