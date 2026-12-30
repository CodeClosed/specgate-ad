# SpecGate-AD — BCSE417P Machine Vision Research Project

> **Full Title:** *SpecGate-AD: Illumination-Robust Dual-Domain Few-Shot Industrial Anomaly Detection via Variance-Gated Wavelet Fusion and Morphological Boundary Refinement*
>
> **Live Interactive Demo (Try Everything in Your Browser — Zero GPU Needed):** **https://specgate-ad.vercel.app**

This repository contains the complete, step-by-step research documentation for building, understanding, benchmarking, and defending **SpecGate-AD** for **BCSE417L / BCSE417P (Machine Vision)** using **Kaggle Notebooks (T4/P100 GPUs)**.

---

## Why SpecGate-AD?

From the course topic list (`BCSE417P – Research Topics.pdf`), **SpecGate-AD** synthesizes three high-impact Machine Vision themes into one unified, training-free / few-shot architecture:

- **Theme 2 — Few-Shot Industrial Anomaly Detection** (Problems #4, #6)
- **Theme 6 — Frequency-Aware Anomaly Detection** (Problems #16, #17, #18)
- **Themes 1 & 7 — Edge- & Morphology-Guided Defect Localization** (Problems #1, #3, #19)

It directly targets the documented failure modes of current state-of-the-art systems (**PaDiM**, **PatchCore**, and **AnomalyDINO / DINOv2**) on both classic (**MVTec AD**, **VisA**) and next-generation (**MVTec AD 2**) industrial inspection benchmarks:

1. **Sub-patch blindness:** Vision Transformers (DINOv2) divide images into $14 \times 14$ patches, washing out 2–4 pixel hairline scratches and pinholes.
2. **Illumination fragility:** Memory-bank CNNs (PatchCore) suffer sharp drops under lighting shifts (e.g., MVTec AD 2's varying-lighting splits).
3. **Texture/noise false positives:** Naive wavelet-CNN fusion amplifies sensor noise and normal stochastic textures (carpet, wood, leather).
4. **Blurry defect boundaries:** Naive bilinear upsampling + Gaussian blur destroys crisp boundaries and hurts $\text{AUPRO}_{0.05}$ and Boundary F1.

---

## Step-by-Step Reading Order

Follow the guides in order—each builds directly on the previous one:

| Step | Document | What You Will Learn |
| :--- | :--- | :--- |
| **Step 1** | [`docs/01_problem_and_research_gap.md`](./docs/01_problem_and_research_gap.md) | Plain-English explanation of Industrial Anomaly Detection, how PatchCore / PaDiM / AnomalyDINO work, where they fail, and exactly how SpecGate-AD bridges the gap. |
| **Step 2** | [`docs/02_architecture_and_math.md`](./docs/02_architecture_and_math.md) | Full end-to-end walkthrough of SpecGate-AD's 4 stages, tensor shapes, exact equations, architecture diagram, and a worked numerical example (*Smooth Metal Nut* vs. *Noisy Carpet*). |
| **Step 3** | [`docs/03_datasets_metrics_and_baselines.md`](./docs/03_datasets_metrics_and_baselines.md) | Deep dive into MVTec AD, VisA, and MVTec AD 2; synthetic noise/lighting stress tests; how to implement baselines; and clear definitions of AUROC, $\text{AUPRO}_{0.05}$, and Boundary F1. |
| **Step 4** | [`docs/04_kaggle_implementation_roadmap.md`](./docs/04_kaggle_implementation_roadmap.md) | Exact 6-notebook Kaggle execution plan, T4/P100 setup, PyTorch dependencies, ablation table template, hyperparameter defaults, and Kaggle troubleshooting. |
| **Step 5** | [`docs/05_faculty_proposal_and_viva_qa.md`](./docs/05_faculty_proposal_and_viva_qa.md) | Copy-pasteable 1-page Faculty Synopsis / Abstract + 12 tough viva/review questions with strong, technically rigorous answers. |
| **Step 6** | [`docs/06_experimental_results.md`](./docs/06_experimental_results.md) | Complete verified Colab Pro Tesla T4 experimental results across MVTec AD (15/15 #1), VisA, MVTec AD 2, 10-condition Stress Test (10/10 #1 `AUPRO@0.05`), ablation, sensitivity, efficiency, and 300 DPI figures. |
| **Step 7** | [`docs/07_viva_live_demo_script.md`](./docs/07_viva_live_demo_script.md) | 90-second timed live viva demo walkthrough combining slides, the live website, custom smartphone screen-guard test, and 5 rapid-fire faculty follow-ups. |

---

## Verified Headline Results (`SpecGate-AD v0.3`, Tesla T4)

| Benchmark | Split | Best Baseline (`AUPRO@0.05`) | **`SpecGate-AD` (`AUPRO@0.05`)** | Notable Win |
| :--- | :--- | ---: | ---: | :--- |
| **MVTec AD** (15 cats, 3 seeds) | `K=1` / `2` / `5` | `68.68` / `72.73` / `76.40` | **`69.19` / `73.36` / `76.94`** | **15 / 15 #1 sweep** across all 5 metrics; **8.09 MB** at K=5 |
| **VisA** (12 cats, 2 seeds) | `K=1` / `5` | `65.58` / **`72.43`** | **`65.90`** / `72.41` | #1 `I-AUROC` & `AUPRO@0.30` at both K=1 & K=5 |
| **MVTec AD 2** (7 cats, 2 seeds) | `K=1` / `5` | `33.35` / `40.74` | **`34.10` / `41.15`** | #1 `P-AUROC` & official `AUPRO@0.05` at both K=1 & K=5 |
| **Stress Test** (10 cond., 8 cats) | `K=5` (`illum_glare`) | `67.52` (`40.31` PatchCore) | **`68.56`** | **10 / 10 #1** on `AUPRO@0.05` (+1.99 vs. AnomalyDINO on glare) |

Full tables, `V0 → V5` ablation, Variance-Gate weights, and 300 DPI figures: [`docs/06_experimental_results.md`](./docs/06_experimental_results.md).

### Opt-In `SpecGate-AD v0.4` Stress-Recovery Follow-Up (Colab Pro L4)

All `v0.4` test-time guards are opt-in via `SpecGateConfig.v04()` (frozen `v0.3` defaults preserved). Head-to-head numbers from [`outputs/v04_experiments/v04_summary.json`](./outputs/v04_experiments/v04_summary.json) (8 MVTec AD categories, `K=5`):

| Condition | `AUPRO@0.05` (`v0.3 → v0.4`) | Δ | `I-AUROC` (`v0.3 → v0.4`) | Δ |
| :--- | ---: | ---: | ---: | ---: |
| **`sp_5pct`** (5% dead pixels) | `57.53 → 78.32` | **`+20.79`** | `91.13 → 97.53` | **`+6.40`** |
| **`sp_3pct`** (3% dead pixels) | `62.14 → 78.68` | **`+16.54`** | `93.13 → 97.80` | **`+4.67`** |
| **`sp_1pct`** (1% dead pixels) | `67.13 → 78.88` | **`+11.75`** | `94.52 → 97.81` | **`+3.29`** |
| **`illum_dark`** (dark lighting) | `77.18 → 78.84` | **`+1.66`** | `96.84 → 97.82` | **`+0.98`** |
| **`clean`** (control) | `79.10 → 79.00` | `-0.10` | `97.84 → 97.86` | `+0.02` |

---

## Submission Deliverables (Ready for BCSE417P Review & Viva)

| Deliverable | File | Description |
| :--- | :--- | :--- |
| **Live Web App** | [`web/`](./web/) · [Demo](https://specgate-ad.vercel.app) | React 19 + TypeScript + Vite interactive playground (Plain English ↔ Math Mode, 2D Auto-Align, optional lazy DINOv2 ViT-S/14 via WebGPU/WASM, `v0.4` impulse/noise guards, custom photo upload with Surface Focus crop & Cutoff Sensitivity sliders, live defect brush & stress sliders) + [`web/GLOSSARY.md`](./web/GLOSSARY.md). |
| **IEEE Paper (PDF)** | [`report/specgate_ad_ieee.pdf`](./report/specgate_ad_ieee.pdf) | 6-page two-column IEEE-format research report with native equations, Tables I–V, Figs. 1–6, and 12 references. |
| **IEEE LaTeX Source** | [`report/specgate_ad_ieee.tex`](./report/specgate_ad_ieee.tex) | Overleaf-ready `IEEEtran` source + [`references.bib`](./report/references.bib) + self-contained `report/figures/`. |
| **Viva Presentation** | [`presentation/SpecGate_AD_BCSE417P.pptx`](./presentation/SpecGate_AD_BCSE417P.pptx) | 15-slide 16:9 presentation covering gap, architecture, NSR Variance Gate, all benchmarks, stress tests, smartphone case study, `v0.4` follow-up, efficiency, and Q&A. |

---

## Quick Architecture Summary

```text
Input Image (Test or K Normal Reference Images, K ∈ {1, 2, 5})
   │
   ├──► [Stream A: Semantic Branch]
   │      Resize (448×448) ─► Frozen DINOv2 (ViT-B/14) ─► 32×32 Patch Tokens
   │
   ├──► [Stream B: Illumination-Normalized Spectral Branch]
   │      Resize (512×512) ─► Multi-Scale Retinex (MSR) ─► 3-Level 2D Haar DWT
   │      └─► Sub-band stats (mean/max/std) pooled to exact 32×32 grid
   │
   ├──► [Stage 3: Few-Shot Variance-Gated Reliability Fusion]  ◄── CORE NOVELTY
   │      Internal Normal Self-Matching (K shots) ─► Noise Floor (μ + σ) per sub-band
   │      └─► Automatic Gate Weights g_{s,b} (high on smooth parts, low on noisy textures)
   │      └─► Calibrated Dual-Domain Coarse Anomaly Map (32×32)
   │
   └──► [Stage 4: Edge- & Morphology-Guided Coarse-to-Fine Refinement]
          Guided Upsampling (snaps to Retinex edges) + Morph Top-Hat Micro-Defect Boost
          + Morphological Opening/Closing ─► Crisp Full-Res Pixel Anomaly Map & Image Score
```

---

## Project Code & Kaggle Notebook Structure

```text
MV2_project/
├── README.md
├── requirements.txt
├── docs/                                         # Step-by-step study, results & viva guides (Steps 1–7)
├── src/specgate_ad/                              # Modular pure-PyTorch package (frozen v0.3 + opt-in v0.4)
│   ├── config.py                                 # SpecGateConfig (v0.3 default) + .v04() + V0..V5 presets
│   ├── spectral.py                               # Multi-Scale Retinex + 3-Level Haar DWT (GPU pure-PyTorch)
│   ├── semantic.py                               # Frozen DINOv2 multi-layer patch (+ optional [CLS]) extractor
│   ├── refinement.py                             # Fast Guided Filter + Morph Top-Hat + adaptive coherence
│   ├── model.py                                  # SpecGateAD (Variance-Gated bank + opt-in v0.4 guards & LOSO)
│   ├── baselines.py                              # PaDiM, PatchCore, AnomalyDINO, NaiveWavelet-DINO
│   ├── datasets.py                               # MVTec AD, VisA, MVTec AD 2 loaders + deterministic K-shot splits
│   ├── corruptions.py                            # 10-condition Illumination & Noise stress-test suite
│   ├── metrics.py                                # I-AUROC, P-AUROC, AUPRO@0.30, AUPRO@0.05, Boundary-F1
│   └── visualization.py                          # 300 DPI paper-ready figures
├── scripts/
│   └── inspect_folder.py                         # Full PyTorch CLI inspector for any custom folder
├── outputs/                                      # Verified v0.3 CSVs, 300 DPI figures & v04_experiments/
├── report/                                       # 6-page IEEE PDF, LaTeX source, HTML & figures/
├── presentation/                                 # 15-slide BCSE417P viva deck (.pptx)
├── web/                                          # Live React 19 + TS playground (https://specgate-ad.vercel.app)
└── notebooks/                                    # Kaggle & Colab Pro GPU notebooks
    ├── 01_data_and_stresstest_setup.ipynb
    ├── 02_baselines_benchmark.ipynb
    ├── 03_specgate_ad_core.ipynb
    ├── 04_ablation_and_sensitivity.ipynb
    ├── 05_visa_mvtecad2_and_robustness.ipynb
    ├── 06_paper_figures_and_visuals.ipynb
    ├── 07_colab_mvtecad2.ipynb                   # Colab Pro MVTec AD 2 selective-extract runner
    └── 07_specgate_v04_benchmark.ipynb           # Colab Pro L4 v0.3 vs v0.4 head-to-head benchmark
```

## 3-Step Kaggle Quick Start

1. **Upload `src/` once as a Kaggle Dataset:** On Kaggle (`Datasets → New Dataset`), upload the `src/` folder and name the dataset **`specgate-ad-src`** (private is fine). Every notebook automatically detects `/kaggle/input/specgate-ad-src`!
2. **Attach datasets & GPU:** Create a Kaggle Notebook from `notebooks/01_data_and_stresstest_setup.ipynb`, turn on **Accelerator: GPU T4 x2 (or P100)** + **Internet: ON**, and attach `specgate-ad-src` + an **MVTec AD** Kaggle dataset.
3. **Run Notebooks `01` → `06` in order:**
   - Start with `FAST_DEMO = True` in Notebooks 2–4 to verify everything end-to-end in ~2 minutes.
   - Flip `FAST_DEMO = False` for the full 15-category MVTec AD + VisA + MVTec AD 2 + 10-condition stress-test run and export 300 DPI report figures in Notebook 6!

## Inspect Your Own Folder (Full PyTorch CLI)

To run the full frozen DINOv2 **SpecGate-AD v0.3** model on any custom folder of normal + test photos (with outlier-resistant LOSO threshold calibration, optional bezel crop, and overlay PNGs):

```bash
python scripts/inspect_folder.py --normal-dir path/to/normal_5 --test-dir path/to/test_images --out-dir outputs/custom_run --crop-inset-pct 0
```
