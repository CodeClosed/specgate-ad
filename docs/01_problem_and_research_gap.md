# Step 1: Problem Background & The Research Gap

Before touching any code or math, you need a crystal-clear mental model of **what problem we are solving**, **how existing systems work**, and **why they still fail** in real factories.

---

## 1.1 What Is Few-Shot Industrial Anomaly Detection?

In real manufacturing lines (electronics, metal machining, pharmaceuticals, textiles, glass vials):
- **Normal (good) products** are abundant, but when a factory switches to a new product line, you may only have **$K = 1, 2,$ or $5$ normal sample images** ready before inspection starts.
- **Defective products** are rare, unpredictable, and come in infinite unseen forms (a hairline scratch, a missing pin, an oil stain, a bent wire, a microscopic crack).

Because you cannot collect thousands of labeled defect images for every defect type, **supervised segmentation (like standard U-Net) fails to generalize to unseen defects**.

Instead, **Few-Shot Industrial Anomaly Detection (FS-IAD)** works like this:
1. **Enrollment (Support Set):** Show the model only $K \in \{1, 2, 5\}$ *normal* images of an object category (zero defective training images!).
2. **Inference (Query Image):** Given a new test image, the model must output:
   - **Image-level anomaly score** $S_{\text{img}} \in \mathbb{R}$: *"Is this product defective or normal?"*
   - **Pixel-level anomaly heatmap** $A(x, y) \in \mathbb{R}^{H \times W}$: *"Exactly which pixels contain the defect?"*

---

## 1.2 How Existing Systems Work (And Where Each Breaks)

To claim your model is **better than existing systems**, you must understand the three dominant baseline families you will compare against.

### Family 1: Distribution-Based CNNs — **PaDiM** (Defard et al., 2021)
- **How it works:** Passes normal images through a pretrained ResNet/WideResNet, extracts feature vectors at each spatial location $(i, j)$, and fits a multivariate Gaussian $\mathcal{N}(\mu_{ij}, \Sigma_{ij})$ per pixel patch. At test time, measures Mahalanobis distance.
- **Where it fails:**
  - Needs **hundreds of normal images** to estimate covariance matrices $\Sigma_{ij}$ accurately. With only $K = 1$ or $5$ shots, covariance estimation collapses!
  - Assumes objects are **strictly aligned** pixel-for-pixel (breaks if the object rotates or shifts slightly).

### Family 2: Memory-Bank CNNs — **PatchCore** (Roth et al., CVPR 2022)
- **How it works:** Extracts mid-level patch features from a pretrained WideResNet-50, stores a subsampled "coreset" memory bank of normal patch vectors, and scores every test patch by its Euclidean distance to its nearest neighbor in the memory bank.
- **Where it fails:**
  - **Illumination shifts:** ImageNet CNN features change dramatically when lighting gets darker, brighter, or uneven (e.g., MVTec AD 2's lighting shifts), causing massive false positives.
  - **Few-shot scarcity:** WideResNet-50 features lack strong semantic invariance when $K = 1\text{–}5$.
  - **Memory & speed:** Standard coreset memory banks can be large and slow to build/search.

### Family 3: Self-Supervised ViT Nearest-Neighbor — **AnomalyDINO** (Damm et al., WACV 2025)
- **How it works:** Replaces CNNs with a frozen **DINOv2** Vision Transformer (ViT-S/14 or ViT-B/14). Stores DINOv2 patch tokens from the $K$ normal images and scores test patches via cosine distance to the nearest normal token.
- **Why it is strong:** DINOv2 tokens are remarkably semantic and invariant—even at **1-shot**, AnomalyDINO jumped past ~96% Image AUROC on classic MVTec AD!
- **Where it STILL fails (our exact opportunity!):**
  1. **Sub-Patch Blindness ($14 \times 14$ Averaging):** DINOv2 chops an image into $14 \times 14$ pixel patches in its very first layer. A **2-pixel-wide hairline scratch, micro-crack, or tiny pinhole** gets averaged with 192 normal background pixels inside the patch token—making its embedding nearly indistinguishable from normal!
  2. **Coarse, Blurry Localization:** DINOv2 outputs a coarse grid (e.g., $32 \times 32$ or $37 \times 37$). AnomalyDINO simply bilinearly upsamples it to full resolution and applies a Gaussian blur ($\sigma = 4$). That turns sharp thin cracks into wide blurry blobs, hurting strict pixel localization metrics (**$\text{AUPRO}_{0.05}$** and **Boundary F1**).
  3. **No Explicit Illumination / High-Frequency Physics:** Under extreme glare, dark-field optics, or low-contrast surface scratches (the exact challenges of **MVTec AD 2**), pure DINOv2 tokens miss subtle surface micro-textures.

### Family 4: Naive Frequency / Wavelet-Enhanced Methods (e.g., WE-PaDiM, Wavelet-CNN)
- **How they work:** Apply 2D Discrete Wavelet Transform (DWT) to images or CNN features and concatenate the high-frequency sub-bands (`LH`, `HL`, `HH`) with spatial features.
- **Where they fail:**
  - **The Texture-Noise Trap:** High-frequency sub-bands (`HH`, `LH`, `HL`) are great for spotting a tiny scratch on a **smooth metal nut or glass vial**. *However*, on a **stochastic rough texture (carpet, leather, wood, fabric)** or under **camera sensor noise**, normal images naturally have chaotic high-frequency energy everywhere!
  - Fixed/equal concatenation of wavelet sub-bands causes **massive false alarms on rough textures and noisy images**.

---

## 1.3 How SpecGate-AD Solves All Four Failure Modes

Look at the 1-to-1 mapping between existing bottlenecks and our design:

| Existing Bottleneck | How SpecGate-AD Fixes It | Maps to PDF Problem # |
| :--- | :--- | :--- |
| **Illumination shifts & low contrast** (PatchCore / MVTec AD 2) | **Multi-Scale Retinex (MSR)** illumination normalization before frequency extraction removes lighting drift while preserving local surface reflectance. | Theme 1 (#3), Theme 8 (#23) |
| **Sub-patch blindness to 2–4px defects** (DINOv2 $14\times14$ patches) | **3-Level 2D Haar Wavelet Stream** computes local *max* + *mean* + *std* detail energy aligned to the $32\times32$ patch grid so tiny spikes are never averaged away. | Theme 6 (#16, #17), Theme 2 (#4) |
| **False positives on rough textures & sensor noise** (Naive Wavelet-CNN) | **Few-Shot Variance-Gated Sub-Band Reliability Weighting:** automatically measures each sub-band's normal noise floor from the $K$ support shots—giving high weight to `HH/LH/HL` on smooth parts and automatically suppressing them on chaotic textures or noisy sensors. | Theme 6 (#18), Theme 2 (#6) |
| **Blurry boundaries & broken thin cracks** (Gaussian-blurred upsampling) | **Edge- & Morphology-Guided Coarse-to-Fine Refinement:** Guided Filter upsampling snaps anomaly edges to real physical edges, boosted by high-res Morphological Top-Hat micro-defect priors and Opening/Closing cleanup. | Theme 1 (#1, #2), Theme 7 (#19, #21) |

---

## 1.4 Why Faculty Will Love This Research Framing

1. **Not a random mashup:** Every single component exists to fix a **specific, measurable weakness** of the previous baseline.
2. **Clean ablation story:** You can turn each of the 4 components ON one by one and prove quantitatively on the table that each one improves AUROC, $\text{AUPRO}_{0.05}$, Boundary F1, or Noise/Lighting Robustness.
3. **Training-free / ultra-fast on Kaggle:** Because DINOv2 is frozen and the spectral + variance-gate calibration runs statistically on $K$ shots, you don't waste 10 hours training unstable GANs/Autoencoders per category—you can run **full 15-category MVTec AD + 12-category VisA + MVTec AD 2 + stress tests** right on free Kaggle T4 GPUs!

---

**Next:** Proceed to [`02_architecture_and_math.md`](./02_architecture_and_math.md) to learn the exact step-by-step pipeline, tensor shapes, and equations behind SpecGate-AD.
