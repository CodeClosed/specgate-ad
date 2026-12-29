# SpecGate-AD Interactive Lab

Domain vocabulary bridging plain-English inspection terms used in the interactive web lab with the exact mathematical concepts of SpecGate-AD v0.3.

## Language

### Pipeline Stages

**Shadow Eraser**:
Multi-Scale Retinex (MSR) illumination normalization that separates surface reflectance from lighting shifts, glare, and dark shadows before defect analysis.
_Avoid_: Brightness filter, auto-exposure, contrast boost

**Microscope Bands**:
The ten unit-L1 3-level 2D Haar Discrete Wavelet Transform (DWT) sub-bands (`LH1`, `HL1`, `HH1`, `LH2`, `HL2`, `HH2`, `LL3`, `LH3`, `HL3`, `HH3`) that split reflectance into directional fine, medium, and coarse spatial frequencies without coarse-level amplitude inflation.
_Avoid_: Frequency filters, edge channels, Fourier bins

**Smart Volume Knobs**:
Variance Gates computed via softmax over normalized dimensionless noise-to-signal ratios (NSR), automatically muting noisy high-frequency **Microscope Bands** on rough textures while amplifying them on smooth surfaces.
_Avoid_: Manual weights, attention heads, learned knobs

**Edge Tracer**:
Stage 4 edge-preserving Guided Filter upsampling blended with a core-gated morphological Top-Hat boost and close-open cleanup that snaps blurry suspicion blobs tightly to physical scratch and crack boundaries.
_Avoid_: Sharpening filter, blur removal, segmentation mask

**Look-and-Color Check**:
The semantic stream that summarizes local appearance, color, and gradient context on a 16×16 patch grid and compares query patches against the **Reference Photos** using cosine distance.
_Avoid_: Color histogram, deep classifier, object detector

**Detail-and-Texture Check**:
The spectral stream combining the **Shadow Eraser**, **Microscope Bands**, and **Smart Volume Knobs** to spot hairline scratches, pits, and subtle micro-defects missed by coarse patch descriptors.
_Avoid_: Texture classifier, noise detector

### Calibration & Scoring

**Reference Photos**:
The small set of 1 to 5 defect-free normal images (the few-shot support bank) used to teach the inspector what a healthy part looks like with zero gradient training.
_Avoid_: Training dataset, ground truth, labeled examples

**Self-Check Baseline**:
The internal normal-error distribution measured among **Reference Photos** via leave-one-shot-out matching (when K ≥ 2) or 3×3-excluded non-local self-match (when K = 1), using a tail-robust spread estimate to normalize Z-scores.
_Avoid_: Validation loss, calibration curve, global threshold

**Combined Suspicion Map**:
The fused coarse patch-level anomaly map blending the **Look-and-Color Check** and the **Detail-and-Texture Check** prior to **Edge Tracer** refinement.
_Avoid_: Raw heatmap, probability map, defect mask

**Inspection Verdict**:
The final `PASS` or `DEFECT` decision derived from the decoupled coarse-smoothed image-level anomaly score (`imageScore`) compared against the calibrated normal threshold, preventing one-pixel spikes from flipping healthy parts.
_Avoid_: Classification label, confidence score, pixel vote

**Confidence Reading**:
A bounded percentage summarizing how decisively the decoupled image score sits above or below the **Inspection Verdict** threshold.
_Avoid_: Softmax probability, accuracy, true-positive rate

**Affected Area**:
The percentage of inspected image pixels whose refined anomaly intensity exceeds the active defect contour level.
_Avoid_: Defect count, damage ratio, recall

### Playground & Evaluation

**Stress Test**:
Deterministic lighting and noise corruptions (dark room, harsh glare, shading gradient, Gaussian sensor noise, and salt-and-pepper dead pixels) applied to a test photo to expose fragility.
_Avoid_: Random filter, augmentation, blur test

**Defect Paint Brush**:
Interactive user-drawn strokes (scratch, dark crack, or stain) composited directly onto the query part to test real-time defect localization.
_Avoid_: Annotation tool, mask editor, eraser

**Ablation Mode**:
Progressive feature-switch presets (`V0` through `V5`) that enable or disable the **Shadow Eraser**, **Microscope Bands**, **Smart Volume Knobs**, Guided Filter, and morphological boost to isolate each stage's contribution.
_Avoid_: Difficulty level, speed preset, quality mode

**Naive Wavelet Baseline**:
A comparison detector that keeps all **Microscope Bands** equally weighted with no **Shadow Eraser**, no **Smart Volume Knobs**, and plain Gaussian upsampling.
_Avoid_: Old version, weak mode

**RGB Baseline**:
A comparison detector that measures raw RGB patch dissimilarity against **Reference Photos** without Retinex, wavelets, or edge refinement.
_Avoid_: Pixel diff, raw image score
