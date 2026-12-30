# ADR 001: Client-Side Pure TypeScript SpecGate-AD Engine

The interactive web lab needs to run real SpecGate-AD v0.3 inspection live on user-painted defects, lighting corruptions, and uploaded photos with zero hosting infrastructure, zero GPU requirement, and instant feedback (<40 ms per inspection). We decided to implement a pure, zero-side-effect TypeScript engine (`web/src/engine/`) operating at a dyadic 128×128 work resolution and 16×16 patch grid, mirroring the mathematical pipeline of `src/specgate_ad/`.

## Considered Options

- **Python/FastAPI GPU backend running full DINOv2 ViT-B/14**: Exact parity with Kaggle Tesla T4 evaluation, but requires persistent GPU hosting, adds network latency on every slider drag, blocks offline demos, and creates privacy friction for uploaded images.
- **Browser WebGPU / ONNX DINOv2 ViT-B/14**: Eliminates servers, but requires a ~100–350 MB model download, fails on older/CPU-only laptops and Safari/headless environments, and stalls initial page load for seconds.
- **Precomputed static images only**: Instant load, but cannot inspect user-uploaded photos, custom brush strokes, arbitrary noise/lighting sliders, or interactive ablation toggles.
- **Pure-TypeScript faithful SpecGate-AD engine (chosen)**: Zero dependencies, zero model downloads, deterministic results in both browser and Node/Vitest, and exact fidelity for all novel SpecGate-AD stages.

## Architectural Decisions

1. **Exact dyadic scaling (512→128 work resolution, 32→16 patch grid)**:
   - Input images (256×256 procedural parts or arbitrary uploads) are bilinearly resampled to `128×128`.
   - 3-level 2D Haar DWT produces exact `64×64`, `32×32`, and `16×16` sub-bands, aligning cleanly to the `16×16` patch grid via `4×4`, `2×2`, and `1×1` non-overlapping blocks (`k=2` top-k peak pooling on L1/L2, `k=1` on L3).
   - Multi-Scale Retinex sigmas scale proportionally from `[15, 80, 250]` at 512px to `[4, 16, 48]` at 128px with the same `eps = 0.05` and median/IQR robust standardization clipped to `[-3.5, 3.5]`.
   - Runtime stays well under 60 ms per full inspection (measured ~24 ms V0, ~38 ms V3, ~56 ms V5 including both live comparison baselines on laptop CPU) without Web Workers or WASM.
2. **Exact SpecGate-AD v0.3 math fidelity**:
   - Unit-L1 Haar filters (factor `0.25` across all four kernels) eliminate 2×/4×/8× `LL` amplitude inflation.
   - Internal self-match uses Leave-One-Shot-Out (`K ≥ 2`) or 3×3-excluded non-local self-match (`K = 1`) with tail-robust `sigma_rob = max(std, (q95 - mu) / 1.645)`.
   - Dimensionless NSR Variance Gate uses `rho = (mu + sigma_rob) / (S + 0.05)` and `softmax(-tau * rho / mean(rho))`.
   - Spectral Z-scores apply smooth saturation `c * tanh(z / c)` (`c = 5.0`), fused at `alpha = 0.75`.
   - `imageScore` is computed strictly from the decoupled coarse-smoothed map (top 0.5% mean) before morphological boosting.
   - Stage 4 uses closed-form `O(N)` box-filter Guided Filtering (`radius=4`, `eps=0.10`, residual blend `0.45`), White+Black Top-Hat + gated smooth Level-1 boost (`beta=0.12`, quadratic anchor `0.15..0.40`, `core_gate`), and `3×3` close→open + `1.0 px` anti-aliasing.
3. **Browser-native Semantic Stream stand-in**:
   - Stream A replaces frozen DINOv2 patch tokens with an L2-normalized multi-scale local color + Sobel gradient + neighborhood descriptor on the identical `16×16` grid. It runs synchronously in milliseconds while preserving real cosine k-NN geometry and failure modes under lighting shifts; meanwhile, the Benchmark Explorer surfaces exact Tesla T4 DINOv2 numbers from `outputs/*.csv` and `outputs/*.json` with clear separation between live demo inference and reported paper metrics.

## Consequences

- Every engine module is pure and deterministic, so Vitest tests verify invariants (illumination invariance, unit-L1 gain, sub-band gating behavior, all 6 presets PASS/DEFECT separation, and latency) directly in Node without browser mocks.
- User uploads never leave the browser.
- Because the semantic descriptor is lighter than DINOv2 ViT-B/14, extreme geometric deformations outside the 6 factory archetypes can have lower semantic recall than the Tesla T4 pipeline, which is documented transparently in the UI and glossary.

## Amendment (v0.4 Guards, Rigid 2D Auto-Align & Optional In-Browser DINOv2)

Without changing initial load size or requiring a server, three client-side enhancements were added on top of the frozen `v0.3` defaults:

1. **Optional lazy-loaded DINOv2 ViT-S/14 (`web/src/engine/dinov2Web.ts`)**: In *Upload Your Own* mode, users can explicitly toggle on real `Xenova/dinov2-small` (`q8` ONNX via `@huggingface/transformers`, WebGPU with WASM fallback) producing L2-normalized `16×16×384` patch grids entirely in-browser. Dynamic `import()` keeps the default bundle ultra-lean (~2.37 kB loader chunk; zero model download unless toggled).
2. **Illumination-invariant 2D rigid Auto-Align (`web/src/engine/align.ts`)**: Estimates `±10%` translation and `±12°` rotation against the first reference photo with automatic border trimming so handheld captures lock cleanly before patch enrollment and scoring.
3. **Browser `v0.4` noise & edge guards (`web/src/engine/detector.ts`)**: Mirrors the verified PyTorch `SpecGateConfig.v04()` test-time safeguards — selective `3×3` rail-impulse denoising across all pixels (including 1-px borders with replicate clamping), test-time `HH1`-MAD noise-aware Level-1 gate damping (`>1.6×` reference noise), and anomaly-edge coherence adaptive refinement. Un-guarded baselines continue to inspect the raw query for honest stress comparisons.
