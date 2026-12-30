export interface RgbImage {
  readonly width: number;
  readonly height: number;
  /** Row-major RGBA bytes of length width * height * 4. */
  readonly data: Uint8ClampedArray;
}

export const SUBBAND_NAMES = [
  "LH1",
  "HL1",
  "HH1",
  "LH2",
  "HL2",
  "HH2",
  "LL3",
  "LH3",
  "HL3",
  "HH3",
] as const;

export type SubbandName = (typeof SUBBAND_NAMES)[number];

export type LightingCondition = "clean" | "dark" | "glare" | "gradient";

export interface CorruptionSettings {
  readonly lighting: LightingCondition;
  /** Additive Gaussian sensor noise std dev in [0, 255] intensity units. */
  readonly gaussianSigma: number;
  /** Impulse (salt-and-pepper) pixel percentage in [0, 100]. */
  readonly saltPepperPct: number;
  readonly seed?: number;
}

export type AblationPresetId = "V0" | "V1" | "V2" | "V3" | "V4" | "V5";

export type SamplePresetId =
  | "metal_nut"
  | "pill"
  | "carpet"
  | "sheet_metal"
  | "pcb"
  | "walnut";

export const SAMPLE_PRESET_IDS: readonly SamplePresetId[] = [
  "metal_nut",
  "pill",
  "carpet",
  "sheet_metal",
  "pcb",
  "walnut",
] as const;

export type DefectBrushKind = "scratch" | "crack" | "stain";

export interface DefectBrushStroke {
  /** Normalized or pixel-space polyline vertices in [x, y] image coordinates. */
  readonly points: readonly [number, number][];
  readonly kind: DefectBrushKind;
  /** Stroke radius in pixels of the target image. */
  readonly radius: number;
}

export interface EngineConfig {
  readonly workSize: number;
  readonly gridSize: number;
  readonly retinexSigmas: readonly [number, number, number];
  readonly retinexEps: number;
  readonly knnK: number;
  readonly fusionAlpha: number;
  readonly gateTemperature: number;
  readonly zscoreSigmaFloor: number;
  readonly spectralZCap: number;
  readonly guidedRadius: number;
  readonly guidedEps: number;
  readonly guidedBlend: number;
  readonly morphTophatRadius: number;
  readonly morphBoostBeta: number;
  readonly morphCleanupKernel: number;
  readonly gaussianSigmaFallback: number;
  readonly imageScoreTopQ: number;
  /** Multiplier applied to the auto-calibrated cutoff threshold (0.25..2.0; default 1.0). */
  readonly thresholdScale: number;
  readonly useSpectral: boolean;
  readonly useRetinex: boolean;
  readonly useVarianceGate: boolean;
  readonly useGuidedUpsample: boolean;
  readonly useMorphRefinement: boolean;
}

export const DEFAULT_ENGINE_CONFIG: EngineConfig = {
  workSize: 128,
  gridSize: 16,
  retinexSigmas: [4, 16, 48],
  retinexEps: 0.05,
  knnK: 3,
  fusionAlpha: 0.75,
  gateTemperature: 2.0,
  zscoreSigmaFloor: 0.004,
  spectralZCap: 5.0,
  guidedRadius: 4,
  guidedEps: 0.1,
  guidedBlend: 0.45,
  morphTophatRadius: 2,
  morphBoostBeta: 0.12,
  morphCleanupKernel: 3,
  gaussianSigmaFallback: 2.0,
  imageScoreTopQ: 0.005,
  thresholdScale: 1.0,
  useSpectral: true,
  useRetinex: true,
  useVarianceGate: true,
  useGuidedUpsample: true,
  useMorphRefinement: true,
};

export const ABLATION_PRESETS: Record<AblationPresetId, EngineConfig> = {
  V0: {
    ...DEFAULT_ENGINE_CONFIG,
    useSpectral: false,
    useRetinex: false,
    useVarianceGate: false,
    useGuidedUpsample: false,
    useMorphRefinement: false,
    fusionAlpha: 1.0,
  },
  V1: {
    ...DEFAULT_ENGINE_CONFIG,
    useSpectral: true,
    useRetinex: false,
    useVarianceGate: false,
    useGuidedUpsample: false,
    useMorphRefinement: false,
  },
  V2: {
    ...DEFAULT_ENGINE_CONFIG,
    useSpectral: true,
    useRetinex: true,
    useVarianceGate: false,
    useGuidedUpsample: false,
    useMorphRefinement: false,
  },
  V3: {
    ...DEFAULT_ENGINE_CONFIG,
    useSpectral: true,
    useRetinex: true,
    useVarianceGate: true,
    useGuidedUpsample: false,
    useMorphRefinement: false,
  },
  V4: {
    ...DEFAULT_ENGINE_CONFIG,
    useSpectral: true,
    useRetinex: true,
    useVarianceGate: true,
    useGuidedUpsample: true,
    useMorphRefinement: false,
  },
  V5: {
    ...DEFAULT_ENGINE_CONFIG,
  },
};

export const ABLATION_LABELS: Record<AblationPresetId, string> = {
  V0: "Color & Structure Only",
  V1: "+ Naive Wavelets (No Gate)",
  V2: "+ Shadow Eraser (Retinex)",
  V3: "+ Smart Volume Knobs (NSR Gate)",
  V4: "+ Edge Tracer (Guided Filter)",
  V5: "Full SpecGate-AD v0.3",
};

export interface NormalStats {
  readonly mu: number;
  readonly sigma: number;
}

export interface SupportBank {
  readonly config: EngineConfig;
  readonly shotCount: number;
  readonly workSize: number;
  readonly gridSize: number;
  readonly semDim: number;
  readonly semBank: Float32Array;
  readonly semStats: NormalStats;
  readonly specBanks: Record<SubbandName, Float32Array>;
  readonly specStats: Record<SubbandName, NormalStats>;
  readonly noiseFloors: Record<SubbandName, number>;
  readonly gateWeights: Record<SubbandName, number>;
  readonly threshold: number;
  /** Internal baseline memory banks for fair side-by-side comparison. */
  readonly naiveWaveletBanks: Record<SubbandName, Float32Array>;
  readonly naiveWaveletStats: Record<SubbandName, NormalStats>;
  readonly naiveSemStats: NormalStats;
  readonly rgbBank: Float32Array;
  readonly rgbStats: NormalStats;
  readonly rgbThreshold: number;
  readonly naiveThreshold: number;
  /** v0.4 test-time guards calibrated strictly from normal reference images. */
  readonly refImpulseRate?: number;
  readonly refHh1Mad?: number;
}

export interface InspectionMaps {
  /** Normalized Retinex reflectance in [0, 1] at workSize x workSize. */
  readonly retinex: Float32Array;
  /** Normalized Level-1 high-frequency energy magnitude in [0, 1] at workSize x workSize. */
  readonly level1Energy: Float32Array;
  /** Non-negative calibrated semantic Z-score map at workSize x workSize. */
  readonly semantic: Float32Array;
  /** Non-negative variance-gated spectral Z-score map at workSize x workSize. */
  readonly spectral: Float32Array;
  /** Non-negative dual-domain fused coarse map at workSize x workSize. */
  readonly coarse: Float32Array;
  /** Non-negative Stage 4A Guided-Filter upsampled map at workSize x workSize. */
  readonly guided: Float32Array;
  /** Non-negative final refined anomaly map at workSize x workSize. */
  readonly final: Float32Array;
  /** Non-negative V1 Naive Wavelet baseline map at workSize x workSize. */
  readonly naiveWavelet: Float32Array;
  /** Non-negative raw RGB patch baseline map at workSize x workSize. */
  readonly rgbBaseline: Float32Array;
}

export interface InspectionResult {
  readonly verdict: "PASS" | "DEFECT";
  readonly confidencePct: number;
  readonly imageScore: number;
  readonly threshold: number;
  readonly defectAreaPct: number;
  readonly plainSummary: string;
  readonly gateWeights: Record<SubbandName, number>;
  readonly l1Share: number;
  readonly l2Share: number;
  readonly l3Share: number;
  readonly elapsedMs: number;
  readonly workSize: number;
  readonly gridSize: number;
  readonly maps: InspectionMaps;
  readonly baselineScores: {
    readonly naiveWavelet: number;
    readonly rgbBaseline: number;
  };
}
