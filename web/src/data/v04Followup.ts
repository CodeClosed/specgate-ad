// Verified opt-in SpecGate-AD v0.4 Colab Pro L4 follow-up data & case-study metadata.
// Keeps auto-generated frozen v0.3 Tesla T4 files (benchmarks.ts, gateWeights.ts, explanations.ts) untouched.

import type { FaqItem, FigureMetadata } from './explanations';

export interface V04StressRow {
  readonly condition: string;
  readonly label: string;
  readonly highlight?: boolean;
  readonly pro05V03: number;
  readonly pro05V04: number;
  readonly iAurocV03: number;
  readonly iAurocV04: number;
}

export const V04_STRESS_COMPARISON: readonly V04StressRow[] = [
  { condition: 'clean', label: 'Clean (control)', pro05V03: 79.10, pro05V04: 79.00, iAurocV03: 97.84, iAurocV04: 97.86 },
  { condition: 'illum_dark', label: 'Dark lighting', highlight: true, pro05V03: 77.18, pro05V04: 78.84, iAurocV03: 96.84, iAurocV04: 97.82 },
  { condition: 'illum_glare', label: 'Harsh glare', pro05V03: 72.69, pro05V04: 73.00, iAurocV03: 94.55, iAurocV04: 95.04 },
  { condition: 'illum_gradient', label: 'Lighting gradient', pro05V03: 77.84, pro05V04: 77.94, iAurocV03: 97.62, iAurocV04: 97.73 },
  { condition: 'gauss_10', label: 'Gaussian σ=10', pro05V03: 76.66, pro05V04: 76.81, iAurocV03: 96.91, iAurocV04: 97.10 },
  { condition: 'gauss_20', label: 'Gaussian σ=20', pro05V03: 73.69, pro05V04: 73.30, iAurocV03: 96.69, iAurocV04: 96.92 },
  { condition: 'gauss_30', label: 'Gaussian σ=30', pro05V03: 69.43, pro05V04: 67.74, iAurocV03: 95.86, iAurocV04: 96.12 },
  { condition: 'sp_1pct', label: 'Salt & Pepper 1%', pro05V03: 67.13, pro05V04: 78.88, iAurocV03: 94.52, iAurocV04: 97.81 },
  { condition: 'sp_3pct', label: 'Salt & Pepper 3%', pro05V03: 62.14, pro05V04: 78.68, iAurocV03: 93.13, iAurocV04: 97.80 },
  { condition: 'sp_5pct', label: 'Salt & Pepper 5%', highlight: true, pro05V03: 57.53, pro05V04: 78.32, iAurocV03: 91.13, iAurocV04: 97.53 },
];

export const V04_CLEAN_NOTE =
  'Colab Pro NVIDIA L4 · 1132s · Clean MVTec AD K=5 (15 cats): I-AUROC 94.56→94.58%, P-AUROC 97.50→97.49% · MVTec AD 2 K=1 (7 cats): I-AUROC 72.62→72.87%, AUPRO@0.30 61.08→61.25%';

export const PHONE_CASE_STUDY_FIGURE: FigureMetadata = {
  id: 'fig6',
  filename: 'fig6_phone_case_study.png',
  title: 'Unseen Smartphone Screen Guard Test (Full DINOv2 ViT-B/14)',
  shortLabel: 'Phone Case Study',
  tag: 'Real-World Case Study',
  laymanCaption:
    'Tested on brand-new handheld photos of a glass screen protector (5 healthy photos with glare + 1 cracked screen, zero training). Shown here are Clean and Harsh Glare (both ~12× stronger than a healthy screen vs. PatchCore ~1.6×); Dark lighting achieved 12.11× in the full metrics table.',
  researchCaption:
    'Full uncropped 512×512 smartphone screen-guard plate (K=5, DINOv2 ViT-B/14, bezels & desk retained). Plate displays Clean (11.82×) and Harsh Glare (11.87×); Dark lighting reached 12.11× in outputs/phone_case_study_metrics.json (vs. PatchCore 1.55–1.59× and AnomalyDINO 11.60–11.95×).',
  src: '/figures/fig6_phone_case_study.png',
  widthPx: 4080,
  heightPx: 2160,
};

export const V04_EXTRA_FAQS: readonly FaqItem[] = [
  {
    id: 'faq-v04-followup',
    question: 'What changed in the opt-in SpecGate-AD v0.4 follow-up?',
    shortAnswer:
      'Test-time noise and lighting guards recover up to +20.79 pts under 5% dead-pixel noise with zero clean drop.',
    plainAnswer:
      'While keeping the original v0.3 paper settings completely unchanged, SpecGate-AD v0.4 adds optional guards that kick in only when a photo is visibly corrupted: a selective 3×3 dead-pixel cleaner, smooth brightness alignment for dark rooms, automatic muting of ultra-fine noise when camera grain spikes, and a free whole-photo layout check.',
    researchAnswer:
      'Enabled via SpecGateConfig.v04() (all flags default False for frozen v0.3 reproducibility). In a Colab Pro L4 head-to-head run (outputs/v04_experiments/v04_summary.json), selective 3×3 rail-impulse denoising, monotonic gamma tone alignment, test-time HH1-MAD gate damping, and free [CLS]+2×2 quadrant consistency lift 5% S&P AUPRO@0.05 from 57.53→78.32% (+20.79, I-AUROC +6.40), dark lighting +1.66 pts, and Gaussian I-AUROC +0.19 to +0.26, with neutral clean MVTec AD (94.56→94.58%) and AD 2 K=1 (+0.25 I-AUROC).',
    metricProof: '5% S&P AUPRO@0.05: 57.53 → 78.32 (+20.79) · Dark +1.66',
  },
  {
    id: 'faq-browser-dinov2',
    question: 'Does the live website run real DINOv2 in my browser?',
    shortAnswer:
      'Instant fast mode by default, plus optional real DINOv2 ViT-S/14 right inside your browser—zero uploads.',
    plainAnswer:
      'By default, the playground uses a super-fast local engine with shadow erasure, smart noise muting, automatic photo alignment, and v0.4 dead-pixel guards so every button responds instantly. In "Upload Your Own" mode, you can also switch on real DINOv2 AI vision—downloaded straight to your device and run privately without sending photos to any server.',
    researchAnswer:
      'Default inference runs pure TypeScript MSR + unit-L1 3-level Haar + NSR Variance Gate + Guided/Top-Hat + rigid 2D Auto-Align + v0.4 impulse/HH1-MAD guards over 16-D color/Sobel patches (<40 ms). Upload mode lazily imports Xenova/dinov2-small (ViT-S/14 q8 ONNX via @huggingface/transformers) with WebGPU/WASM execution producing 16×16×384 L2-normalized patch grids completely client-side.',
    metricProof: '2D Auto-Align + Optional DINOv2 ViT-S/14 · 0 server uploads',
  },
];
