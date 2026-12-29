# Step 3: Datasets, Stress Tests, Baselines & Evaluation Metrics

A research model is only as convincing as its **benchmarks**, **baselines**, and **metrics**. This document explains every dataset you will run on Kaggle, how to stress-test robustness, which SOTA baselines you must beat, and what each evaluation metric actually measures.

---

## 3.1 Benchmark Datasets (All Listed in Your Course PDF)

You will evaluate **SpecGate-AD** across **3 progressively harder industrial benchmarks** plus a **controlled robustness stress test**:

### 1. MVTec AD (Classic Gold Standard — Start Here!)
- **Categories:** 15 total — **5 Textures** (`carpet`, `grid`, `leather`, `tile`, `wood`) + **10 Objects** (`bottle`, `cable`, `capsule`, `hazelnut`, `metal_nut`, `pill`, `screw`, `toothbrush`, `transistor`, `zipper`).
- **Size:** ~5 GB (already hosted directly on Kaggle Datasets — 1-click attach!).
- **Role in your study:** Proves SpecGate-AD matches or exceeds SOTA in **1-shot, 2-shot, and 5-shot** settings on standard industrial inspection, and lets you contrast **Texture categories** vs. **Object categories** to showcase your Variance Gate in action!
- **Folder structure:**
  ```text
  mvtec_ad/
  └── metal_nut/
      ├── train/good/              # Sample K ∈ {1, 2, 5} normal images from here
      ├── test/
      │   ├── good/                # Normal test images
      │   ├── scratch/             # Defective test images (multiple defect types)
      │   └── ...
      └── ground_truth/
          └── scratch/             # Binary pixel masks (255 = defect, 0 = normal)
  ```

### 2. VisA (Visual Anomaly — Multi-Object & Complex Micro-Defects)
- **Categories:** 12 categories (`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `macaroni1`, `macaroni2`, `pcb1`, `pcb2`, `pcb3`, `pcb4`, `pipe_fryum`).
- **Size:** ~1.7 GB (available on Kaggle Datasets or direct AWS download).
- **Why VisA matters:** Contains **multi-instance layouts** (e.g., multiple PCB boards/macaroni in one image) and **extremely tiny defects** (small PCB solder bridges, missing components) — the exact regime where DINOv2's $14\times14$ patch averaging struggles and SpecGate-AD's wavelet peak-pooling shines!

### 3. MVTec AD 2 (2025 Next-Gen Challenge — Your Biggest Differentiator!)
- **Categories:** 8 challenging real-world industrial categories (`can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wall_plugs`, `walnuts`).
- **Why MVTec AD 2 is a goldmine for your project:**
  - Explicitly recommended in `BCSE417P – Research Topics.pdf`.
  - Features **transparent objects** (`vial`), **highly reflective surfaces** (`sheet_metal`), **bulk items** (`rice`, `walnuts`), **tiny border defects**, and **varying lighting conditions** (`test_public` and illumination-shifted splits).
  - Standard SOTA models still score **well below saturation (<60% AU-PRO)** here — giving you massive headroom to demonstrate genuine improvements over PaDiM, PatchCore, and vanilla AnomalyDINO!
- **How to load on Kaggle:** Download from the official MVTec AD 2 release (`mvtec.com`) or `anomalib`/HuggingFace mirror, upload the public split as a private Kaggle Dataset once, and attach it cleanly to your notebooks.

---

## 3.2 Controlled Robustness Stress-Test Suite (Guaranteed Win in Your Paper!)

In addition to clean test sets, create a **reproducible corrupted test suite** on MVTec AD (matching PDF Problem #9 & #18: *"Evaluate its ability to distinguish defects from noise and normal texture variations"* and Problem #3: *"varying contrast conditions"*):

1. **Illumination Shift Test (Gamma + Linear Shading Gradient):**
   - Darkened factory lighting ($\gamma = 2.0$, brightness $\times 0.6$)
   - Overexposed glare ($\gamma = 0.5$, brightness $\times 1.4$)
   - Non-uniform directional lamp gradient across the image ($L(x, y) = 0.5 + 1.0 \cdot \frac{x}{W}$)
   - *Expected result:* PatchCore collapses sharply; AnomalyDINO degrades noticeably; **SpecGate-AD stays nearly flat** thanks to Multi-Scale Retinex normalization!
2. **Sensor Noise Stress Test:**
   - **Gaussian noise:** $\sigma_{\text{noise}} \in \{10, 20, 30\}$ (out of 255)
   - **Impulse (Salt-and-Pepper) noise:** density $p \in \{1\%, 3\%, 5\%\}$
   - *Expected result:* Naive Wavelet-CNN collapses (high-frequency noise floods `HH`); **SpecGate-AD stays robust** thanks to Variance Gating + Morphological Opening!

---

## 3.3 The 4 Baselines You Must Compare Against

Always run **all baselines using the exact same $K$-shot support images (fixed random seeds: `seed ∈ {0, 1, 2}`)** so the comparison is 100% fair and scientifically airtight!

| Baseline | Type | Backbone | Why Include It |
| :--- | :--- | :--- | :--- |
| **1. PaDiM** | Distribution-based CNN | WideResNet-50 | Classic baseline; exposes covariance collapse in 1/2/5-shot settings. |
| **2. PatchCore** | Memory-bank CNN | WideResNet-50 | Most cited industrial AD baseline; exposes lighting sensitivity & memory footprint. |
| **3. AnomalyDINO** | Few-shot ViT k-NN | Frozen DINOv2 ViT-B/14 | Current strong few-shot SOTA; isolates whether your Spectral + Variance Gate + Morphology modules genuinely beat pure DINOv2! |
| **4. Naive Wavelet-DINO** | Fixed-weight DWT + DINOv2 (no Retinex, no Variance Gate, Gaussian upsample) | Frozen DINOv2 + Haar DWT | Crucial scientific control! Proves that *simply gluing wavelets to DINOv2* hurts on rough textures/noise, whereas **your Variance Gate** solves it! |

---

## 3.4 Evaluation Metrics Explained Simply (For Your Viva & Report)

Make sure you can explain every single metric on a whiteboard without hesitating:

### 1. Image-Level AUROC (I-AUROC)
- **What it asks:** *"Across all possible thresholds, how accurately does the model rank defective images higher than normal images?"*
- **Range:** $50\%$ (random guess) to $100\%$ (perfect separation).
- **Why it's not enough alone:** An image can get a high score for the wrong reason (e.g., background glare instead of the actual crack).

### 2. Pixel-Level AUROC (P-AUROC)
- **What it asks:** *"How accurately do the pixel anomaly scores separate defective pixels from normal pixels?"*
- **Trap to know for your viva:** Because defects often occupy $<1\%$ of image pixels, a model can miss tiny defects completely and still get 95%+ Pixel AUROC just by getting the huge normal background right! That is why **AUPRO** is mandatory.

### 3. AUPRO — Area Under the Per-Region Overlap Curve ($\text{AUPRO}_{0.30}$ & strict $\text{AUPRO}_{0.05}$)
- **What it asks:** *"For EVERY individual ground-truth defect region (whether tiny 20-pixel crack or huge 5000-pixel tear), what fraction of that region is overlapped, averaged equally across regions, while keeping the False Positive Rate (FPR) below a strict budget (30% or 5%)?"*
- **Why it is your secret weapon metric:**
  - Equal weight per connected defect component means **finding 2-pixel hairline scratches counts just as much as finding huge holes**!
  - **$\text{AUPRO}_{0.05}$** (strict FPR $\le 5\%$, emphasized in MVTec AD 2) heavily penalizes blurry Gaussian-upsampled blobs and rewards **SpecGate-AD's crisp guided + morphological refinement**!

### 4. Boundary F1-Score (BF1)
- **What it asks:** *"How closely does the boundary contour of the predicted defect mask match the ground-truth defect contour within a small tolerance (e.g., $\delta = 2$ pixels)?"*
- **Formula:**
  $$\text{BF1} = \frac{2 \cdot P_{\text{boundary}} \cdot R_{\text{boundary}}}{P_{\text{boundary}} + R_{\text{boundary}}}$$
  where predicted/GT contours are extracted via morphological gradient (`dilate(M) - erode(M)`).
- Directly validates **Stage 4 (Edge- & Morphology-Guided Refinement)** and fulfills PDF Theme 1 & 7 evaluation criteria!

### 5. Efficiency Metrics (Crucial for PDF Theme 2 #6)
- **Memory Bank Footprint (MB):** Total size of stored normal reference features for $K \in \{1, 2, 5\}$ shots (compare PatchCore's coreset vs. SpecGate-AD's tiny FP16 semantic + 3-dim spectral banks).
- **Inference Latency (ms / image) & FPS:** Measured on Kaggle T4 GPU (averaged over 100 test images after 10 warmup passes).

---

**Next:** Proceed to [`04_kaggle_implementation_roadmap.md`](./04_kaggle_implementation_roadmap.md) for your exact 6-notebook Kaggle build plan, dependencies, and ablation table template.
