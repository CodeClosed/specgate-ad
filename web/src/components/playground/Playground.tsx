import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ABLATION_PRESETS,
  DEFAULT_ENGINE_CONFIG,
  alignToReference,
  applyBrushStrokes,
  applyCorruption,
  cropCenterZoom,
  enrollSupport,
  generateFactorySample,
  inspectImage,
  type AblationPresetId,
  type CorruptionSettings,
  type DefectBrushKind,
  type DefectBrushStroke,
  type EngineConfig,
  type SamplePresetId,
} from "../../engine";
import { rgbImageToDataUrl } from "./canvasUtils";
import { ControlsBar } from "./ControlsBar";
import { DefectCanvas } from "./DefectCanvas";
import { SampleSelector, type UploadedPhoto } from "./SampleSelector";
import { StageXRay } from "./StageXRay";
import { VerdictBanner } from "./VerdictBanner";
import "./playground.css";

const SUPPORT_SEEDS = [0, 1, 2, 3, 4] as const;
const TEST_SEED = 10;

const CLEAN_CORRUPTION: CorruptionSettings = {
  lighting: "clean",
  gaussianSigma: 0,
  saltPepperPct: 0,
  seed: 7,
};

function configsMatch(a: EngineConfig, b: EngineConfig): boolean {
  return (
    a.useSpectral === b.useSpectral &&
    a.useRetinex === b.useRetinex &&
    a.useVarianceGate === b.useVarianceGate &&
    a.useGuidedUpsample === b.useGuidedUpsample &&
    a.useMorphRefinement === b.useMorphRefinement &&
    Math.abs(a.fusionAlpha - b.fusionAlpha) < 1e-4 &&
    Math.abs(a.gateTemperature - b.gateTemperature) < 1e-4
  );
}

function detectActivePreset(cfg: EngineConfig): AblationPresetId | "custom" {
  const order: AblationPresetId[] = ["V5", "V4", "V3", "V2", "V1", "V0"];
  for (const id of order) {
    if (configsMatch(cfg, ABLATION_PRESETS[id])) return id;
  }
  return "custom";
}

/** Smoothly throttles slider-driven values through requestAnimationFrame. */
function useRafValue<T>(value: T): T {
  const [settled, setSettled] = useState<T>(value);
  const frameRef = useRef<number | null>(null);
  const latestRef = useRef<T>(value);

  useEffect(() => {
    latestRef.current = value;
    if (frameRef.current !== null) return;
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null;
      setSettled(latestRef.current);
    });
  }, [value]);

  useEffect(() => {
    return () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    };
  }, []);

  return settled;
}

export function Playground({ showMath }: { showMath: boolean }) {
  const [mode, setMode] = useState<"presets" | "upload">("presets");
  const [presetId, setPresetId] = useState<SamplePresetId>("metal_nut");
  const [variant, setVariant] = useState<"normal" | "defective">("defective");

  const [uploadedNormals, setUploadedNormals] = useState<UploadedPhoto[]>([]);
  const [uploadedTest, setUploadedTest] = useState<UploadedPhoto | null>(null);
  const [uploadCropPct, setUploadCropPct] = useState<number>(0);
  const [autoAlignUpload, setAutoAlignUpload] = useState<boolean>(true);

  const [brushKind, setBrushKind] = useState<DefectBrushKind>("scratch");
  const [brushRadius, setBrushRadius] = useState<number>(4);
  const [strokes, setStrokes] = useState<DefectBrushStroke[]>([]);
  const [overlayOpacity, setOverlayOpacity] = useState<number>(0.72);

  const [corruption, setCorruption] = useState<CorruptionSettings>(CLEAN_CORRUPTION);
  const [config, setConfig] = useState<EngineConfig>(DEFAULT_ENGINE_CONFIG);
  const [shotCount, setShotCount] = useState<number>(3);

  const activePreset = useMemo(() => detectActivePreset(config), [config]);

  // Throttle high-frequency slider drags onto rAF so interaction stays effortless.
  const settledCorruption = useRafValue(corruption);
  const settledConfig = useRafValue(config);
  const settledUploadCropPct = useRafValue(uploadCropPct);

  // Optional illumination-invariant 2D translation alignment against first reference photo
  const alignedNormals = useMemo(() => {
    if (mode !== "upload" || uploadedNormals.length === 0) return [];
    const anchor = uploadedNormals[0].image;
    return uploadedNormals.map((p, idx) =>
      idx === 0 || !autoAlignUpload ? p.image : alignToReference(anchor, p.image).image,
    );
  }, [mode, uploadedNormals, autoAlignUpload]);

  const alignedTestResult = useMemo(() => {
    if (mode !== "upload" || !uploadedTest) return null;
    if (!autoAlignUpload || uploadedNormals.length === 0) {
      return { image: uploadedTest.image, dx: 0, dy: 0, applied: false, confidence: 0 };
    }
    return alignToReference(uploadedNormals[0].image, uploadedTest.image);
  }, [mode, uploadedTest, uploadedNormals, autoAlignUpload]);

  const alignmentBadge = useMemo(() => {
    if (mode !== "upload" || !autoAlignUpload || !alignedTestResult) return null;
    if (!alignedTestResult.applied) return "In sync";
    const fmt = (n: number) => (n > 0 ? `+${n}` : `${n}`);
    return `Aligned (${fmt(alignedTestResult.dx)}, ${fmt(alignedTestResult.dy)} px)`;
  }, [mode, autoAlignUpload, alignedTestResult]);

  // 1) Memoized normal support bank enrollment
  const supportBank = useMemo(() => {
    if (mode === "upload") {
      if (alignedNormals.length === 0) return null;
      return enrollSupport(
        alignedNormals.map((img) => cropCenterZoom(img, settledUploadCropPct, 256)),
        settledConfig,
      );
    }
    const normals = SUPPORT_SEEDS.slice(0, shotCount).map((seed) =>
      generateFactorySample(presetId, { variant: "normal", seed, size: 256 }),
    );
    return enrollSupport(normals, settledConfig);
  }, [mode, presetId, shotCount, alignedNormals, settledUploadCropPct, settledConfig]);

  // 2) Base test image (unpainted, uncorrupted)
  const baseTestImage = useMemo(() => {
    if (mode === "upload") {
      return alignedTestResult
        ? cropCenterZoom(alignedTestResult.image, settledUploadCropPct, 256)
        : null;
    }
    return generateFactorySample(presetId, { variant, seed: TEST_SEED, size: 256 });
  }, [mode, presetId, variant, alignedTestResult, settledUploadCropPct]);

  // Fallback blank 256x256 placeholder only when upload mode has no test photo yet
  const fallbackCanvasImage = useMemo(() => {
    const data = new Uint8ClampedArray(256 * 256 * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 242;
      data[i + 1] = 240;
      data[i + 2] = 234;
      data[i + 3] = 255;
    }
    return { width: 256, height: 256, data };
  }, []);

  // 3) Composite painted strokes (fast)
  const paintedImage = useMemo(() => {
    if (!baseTestImage) return null;
    return strokes.length > 0 ? applyBrushStrokes(baseTestImage, strokes) : baseTestImage;
  }, [baseTestImage, strokes]);

  // 4) Apply deterministic lighting & noise stress test (throttled on slider drags)
  const displayQueryImage = useMemo(() => {
    if (!paintedImage) return null;
    return applyCorruption(paintedImage, settledCorruption);
  }, [paintedImage, settledCorruption]);

  // 5) Real-time SpecGate-AD inspection + both baseline comparisons
  const result = useMemo(() => {
    if (!supportBank || !displayQueryImage) return null;
    return inspectImage(supportBank, displayQueryImage, settledConfig);
  }, [supportBank, displayQueryImage, settledConfig]);

  const handleSelectPreset = useCallback((id: SamplePresetId) => {
    setPresetId(id);
    setStrokes([]);
  }, []);

  const handleVariantChange = useCallback((next: "normal" | "defective") => {
    setVariant(next);
    setStrokes([]);
  }, []);

  const handleCommitStroke = useCallback((stroke: DefectBrushStroke) => {
    setStrokes((prev) => [...prev, stroke]);
  }, []);

  const handleUndo = useCallback(() => {
    setStrokes((prev) => prev.slice(0, -1));
  }, []);

  const handleClearPaint = useCallback(() => {
    setStrokes([]);
  }, []);

  const handleResetAll = useCallback(() => {
    setStrokes([]);
    setCorruption(CLEAN_CORRUPTION);
  }, []);

  const handleSelectAblation = useCallback((id: AblationPresetId) => {
    setConfig({ ...ABLATION_PRESETS[id] });
  }, []);

  const handlePatchConfig = useCallback((patch: Partial<EngineConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetConfig = useCallback(() => {
    setConfig({ ...DEFAULT_ENGINE_CONFIG });
    setShotCount(3);
    setUploadCropPct(0);
    setAutoAlignUpload(true);
  }, []);

  const handleAddNormals = useCallback((photos: UploadedPhoto[]) => {
    setUploadedNormals((prev) => [...prev, ...photos].slice(0, 5));
  }, []);

  const handleRemoveNormal = useCallback((id: string) => {
    setUploadedNormals((prev) => prev.filter((p) => p.id !== id));
  }, []);

  const handleSetUploadedTest = useCallback((photo: UploadedPhoto | null) => {
    setUploadedTest(photo);
    setStrokes([]);
  }, []);

  const handleLoadDemoFromUpload = useCallback(() => {
    const normals: UploadedPhoto[] = [0, 1, 2].map((seed) => {
      const img = generateFactorySample("metal_nut", { variant: "normal", seed, size: 256 });
      return {
        id: `demo-norm-${seed}`,
        name: `metal_nut_normal_${seed + 1}.png`,
        image: img,
        thumbUrl: rgbImageToDataUrl(img, 96),
      };
    });
    const testImg = generateFactorySample("metal_nut", { variant: "defective", seed: TEST_SEED, size: 256 });
    setUploadedNormals(normals);
    setUploadedTest({
      id: "demo-test-1",
      name: "metal_nut_scratched.png",
      image: testImg,
      thumbUrl: rgbImageToDataUrl(testImg, 96),
    });
    setStrokes([]);
  }, []);

  const isUploadReady = mode === "presets" || (uploadedNormals.length > 0 && uploadedTest !== null);
  const activeShotCount = mode === "upload" ? uploadedNormals.length : shotCount;

  return (
    <div className="pg-root">
      {/* Step 1: Pick a Factory Part or Upload Your Own */}
      <SampleSelector
        mode={mode}
        onModeChange={setMode}
        presetId={presetId}
        onSelectPreset={handleSelectPreset}
        variant={variant}
        onVariantChange={handleVariantChange}
        uploadedNormals={uploadedNormals}
        onAddNormals={handleAddNormals}
        onRemoveNormal={handleRemoveNormal}
        uploadedTest={uploadedTest}
        onSetUploadedTest={handleSetUploadedTest}
        onLoadDemoFromUpload={handleLoadDemoFromUpload}
        uploadCropPct={uploadCropPct}
        onUploadCropPctChange={setUploadCropPct}
        autoAlignUpload={autoAlignUpload}
        onAutoAlignUploadChange={setAutoAlignUpload}
        alignmentBadge={alignmentBadge}
        showMath={showMath}
      />

      <hr className="pg-divider" />

      {/* Step 2: Paint a Defect or Stress-Test It Live */}
      <DefectCanvas
        displayImage={displayQueryImage ?? fallbackCanvasImage}
        result={result}
        brushKind={brushKind}
        onBrushKindChange={setBrushKind}
        brushRadius={brushRadius}
        onBrushRadiusChange={setBrushRadius}
        strokes={strokes}
        onCommitStroke={handleCommitStroke}
        onUndo={handleUndo}
        onClearPaint={handleClearPaint}
        onResetAll={handleResetAll}
        overlayOpacity={overlayOpacity}
        onOverlayOpacityChange={setOverlayOpacity}
        corruption={corruption}
        onCorruptionChange={setCorruption}
        disabled={!isUploadReady}
      />

      <hr className="pg-divider" />

      {/* Step 3: Instant Inspection Verdict & Side-by-Side Comparison */}
      <div className="pg-step-block">
        <div className="pg-step-head pg-step-head--tight">
          <div className="pg-step-title-group">
            <h3 className="pg-step-title">
              <span className="pg-step-badge" aria-hidden="true">3</span>
              Instant inspection verdict
            </h3>
            <p className="pg-step-hint">
              Computed locally in your browser from {activeShotCount || 0}{" "}
              {activeShotCount === 1 ? "normal photo" : "normal photos"} with zero training.
            </p>
          </div>
        </div>

        {result && supportBank && displayQueryImage ? (
          <>
            <VerdictBanner
              result={result}
              shotCount={activeShotCount}
              showMath={showMath}
              autoThreshold={supportBank.threshold}
              thresholdScale={config.thresholdScale}
              onThresholdScaleChange={(s) => handlePatchConfig({ thresholdScale: s })}
              showSensitivity={mode === "upload" || Math.abs(config.thresholdScale - 1.0) > 1e-3}
            />
            <StageXRay
              queryImage={displayQueryImage}
              result={result}
              noiseFloors={supportBank.noiseFloors}
              naiveThreshold={supportBank.naiveThreshold}
              rgbThreshold={supportBank.rgbThreshold}
              config={settledConfig}
              activePreset={activePreset}
              overlayOpacity={overlayOpacity}
              showMath={showMath}
            />
          </>
        ) : (
          <div className="pg-waiting-verdict">
            Add at least 1 normal reference photo and 1 test photo in Step 1 to generate a live verdict
            and stage-by-stage X-Ray.
          </div>
        )}
      </div>

      {/* Collapsible Advanced Lab Controls (collapsed by default) */}
      <ControlsBar
        config={config}
        activePreset={activePreset}
        onSelectPreset={handleSelectAblation}
        onChangeConfig={handlePatchConfig}
        onResetDefaults={handleResetConfig}
        shotCount={shotCount}
        onShotCountChange={setShotCount}
        isUploadMode={mode === "upload"}
        uploadedNormalCount={uploadedNormals.length}
        showMath={showMath}
      />
    </div>
  );
}
