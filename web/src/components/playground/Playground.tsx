import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ABLATION_PRESETS,
  DEFAULT_ENGINE_CONFIG,
  alignToReference,
  applyBrushStrokes,
  applyCorruption,
  cropCenterZoom,
  enrollSupport,
  frameRgbImageToSquare,
  generateFactorySample,
  inspectImage,
  type AblationPresetId,
  type CorruptionSettings,
  type DefectBrushKind,
  type DefectBrushStroke,
  type EngineConfig,
  type SamplePresetId,
} from "../../engine";
import { exportInspectionReportPng, rgbImageToDataUrl } from "./canvasUtils";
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
  const [uploadFraming, setUploadFraming] = useState<"crop" | "fit">("crop");
  const [autoAlignUpload, setAutoAlignUpload] = useState<boolean>(true);
  const [backboneMode, setBackboneMode] = useState<"fast" | "dinov2">("fast");
  const [dinoStatus, setDinoStatus] = useState<string | null>(null);
  const [dinoSupportEmbeddings, setDinoSupportEmbeddings] = useState<Float32Array[] | null>(null);
  const [dinoQueryEmbedding, setDinoQueryEmbedding] = useState<Float32Array | null>(null);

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

  // Frame uploaded rectangular photos cleanly to square (Center Crop vs Fit Whole Photo)
  const framedNormals = useMemo(() => {
    if (mode !== "upload" || uploadedNormals.length === 0) return [];
    return uploadedNormals.map((p) => frameRgbImageToSquare(p.image, uploadFraming, 512));
  }, [mode, uploadedNormals, uploadFraming]);

  const framedTest = useMemo(() => {
    if (mode !== "upload" || !uploadedTest) return null;
    return frameRgbImageToSquare(uploadedTest.image, uploadFraming, 512);
  }, [mode, uploadedTest, uploadFraming]);

  // Optional illumination-invariant 2D rigid alignment (shift + rotation) against reference #0
  const alignedNormalResults = useMemo(() => {
    if (mode !== "upload" || framedNormals.length === 0) return [];
    const anchor = framedNormals[0];
    return framedNormals.map((img, idx) =>
      idx === 0 || !autoAlignUpload
        ? { image: img, dx: 0, dy: 0, angleDeg: 0, borderTrimPct: 0, applied: false, confidence: 1 }
        : alignToReference(anchor, img),
    );
  }, [mode, framedNormals, autoAlignUpload]);

  const alignedTestResult = useMemo(() => {
    if (mode !== "upload" || !framedTest) return null;
    if (!autoAlignUpload || framedNormals.length === 0) {
      return { image: framedTest, dx: 0, dy: 0, angleDeg: 0, borderTrimPct: 0, applied: false, confidence: 0 };
    }
    return alignToReference(framedNormals[0], framedTest);
  }, [mode, framedTest, framedNormals, autoAlignUpload]);

  // Auto-trim replicated/stretched borders after rigid alignment (keeps manual slider override if larger)
  const autoTrimPct = useMemo(() => {
    if (mode !== "upload" || !autoAlignUpload) return 0;
    let maxTrim = alignedTestResult?.borderTrimPct ?? 0;
    for (const r of alignedNormalResults) {
      if (r.borderTrimPct > maxTrim) maxTrim = r.borderTrimPct;
    }
    return maxTrim;
  }, [mode, autoAlignUpload, alignedNormalResults, alignedTestResult]);

  const effectiveCropPct = Math.max(settledUploadCropPct, autoTrimPct);

  const alignmentBadge = useMemo(() => {
    if (mode !== "upload" || !autoAlignUpload || !alignedTestResult) return null;
    if (!alignedTestResult.applied) {
      return autoTrimPct > 0 ? `Auto-trim ${autoTrimPct}%` : "In sync";
    }
    const fmt = (n: number) => (n > 0 ? `+${n}` : `${n}`);
    const ang = alignedTestResult.angleDeg !== 0 ? `, ${fmt(alignedTestResult.angleDeg)}°` : "";
    const trim = autoTrimPct > 0 ? ` · trim ${autoTrimPct}%` : "";
    return `Aligned (${fmt(alignedTestResult.dx)},${fmt(alignedTestResult.dy)} px${ang})${trim}`;
  }, [mode, autoAlignUpload, alignedTestResult, autoTrimPct]);

  // Cropped/zoomed 256x256 input images (shared between DINOv2 and spectral stream)
  const preparedUploadNormals = useMemo(() => {
    if (mode !== "upload" || alignedNormalResults.length === 0) return [];
    return alignedNormalResults.map((r) => cropCenterZoom(r.image, effectiveCropPct, 256));
  }, [mode, alignedNormalResults, effectiveCropPct]);

  const preparedUploadTest = useMemo(() => {
    if (mode !== "upload" || !alignedTestResult) return null;
    return cropCenterZoom(alignedTestResult.image, effectiveCropPct, 256);
  }, [mode, alignedTestResult, effectiveCropPct]);

  // 2) Base test image (unpainted, uncorrupted)
  const baseTestImage = useMemo(() => {
    if (mode === "upload") {
      return preparedUploadTest;
    }
    return generateFactorySample(presetId, { variant, seed: TEST_SEED, size: 256 });
  }, [mode, presetId, variant, preparedUploadTest]);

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

  // Lazy real DINOv2 ViT-S/14 extraction (only imported when user selects "Real DINOv2")
  useEffect(() => {
    if (backboneMode !== "dinov2" || mode !== "upload" || preparedUploadNormals.length === 0 || !displayQueryImage) {
      setDinoSupportEmbeddings(null);
      setDinoQueryEmbedding(null);
      if (backboneMode === "fast") setDinoStatus(null);
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        setDinoStatus("Loading DINOv2 ViT-S/14…");
        const { extractDinov2PatchGrid } = await import("../../engine/dinov2Web");
        const supVecs: Float32Array[] = [];
        let devLabel = "wasm";
        for (let i = 0; i < preparedUploadNormals.length; i++) {
          if (cancelled) return;
          const out = await extractDinov2PatchGrid(preparedUploadNormals[i], (p) => {
            if (!cancelled) setDinoStatus(p.status);
          });
          supVecs.push(out.grid);
          devLabel = out.device;
        }
        if (cancelled) return;
        setDinoStatus(`Scoring query (${devLabel.toUpperCase()})…`);
        const qOut = await extractDinov2PatchGrid(displayQueryImage);
        if (cancelled) return;
        setDinoSupportEmbeddings(supVecs);
        setDinoQueryEmbedding(qOut.grid);
        setDinoStatus(`DINOv2 Active (${qOut.device.toUpperCase()})`);
      } catch (err) {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : "Failed to load DINOv2";
        setDinoStatus(`Fallback: ${msg.slice(0, 42)}`);
        setDinoSupportEmbeddings(null);
        setDinoQueryEmbedding(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [backboneMode, mode, preparedUploadNormals, displayQueryImage]);

  // 1) Memoized normal support bank enrollment (uses real DINOv2 embeddings when ready)
  const useDinoActive =
    backboneMode === "dinov2" &&
    mode === "upload" &&
    dinoSupportEmbeddings !== null &&
    dinoSupportEmbeddings.length === preparedUploadNormals.length &&
    dinoQueryEmbedding !== null;

  const supportBank = useMemo(() => {
    if (mode === "upload") {
      if (preparedUploadNormals.length === 0) return null;
      return enrollSupport(
        preparedUploadNormals,
        settledConfig,
        useDinoActive ? dinoSupportEmbeddings! : undefined,
      );
    }
    const normals = SUPPORT_SEEDS.slice(0, shotCount).map((seed) =>
      generateFactorySample(presetId, { variant: "normal", seed, size: 256 }),
    );
    return enrollSupport(normals, settledConfig);
  }, [mode, presetId, shotCount, preparedUploadNormals, settledConfig, useDinoActive, dinoSupportEmbeddings]);

  // 5) Real-time SpecGate-AD inspection + both baseline comparisons
  const result = useMemo(() => {
    if (!supportBank || !displayQueryImage) return null;
    return inspectImage(
      supportBank,
      displayQueryImage,
      settledConfig,
      useDinoActive ? dinoQueryEmbedding! : undefined,
    );
  }, [supportBank, displayQueryImage, settledConfig, useDinoActive, dinoQueryEmbedding]);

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
    setUploadFraming("crop");
    setAutoAlignUpload(true);
    setBackboneMode("fast");
  }, []);

  const isUploadReady = mode === "presets" || (uploadedNormals.length > 0 && uploadedTest !== null);
  const activeShotCount = mode === "upload" ? uploadedNormals.length : shotCount;

  const handleDownloadReport = useCallback(() => {
    if (!result || !displayQueryImage) return;
    const backboneLabel = useDinoActive ? "DINOv2 ViT-S/14 (Browser)" : "Fast Local 16-D + Haar";
    exportInspectionReportPng(displayQueryImage, result, activeShotCount, backboneLabel, overlayOpacity);
  }, [result, displayQueryImage, useDinoActive, activeShotCount, overlayOpacity]);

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
        uploadFraming={uploadFraming}
        onUploadFramingChange={setUploadFraming}
        autoAlignUpload={autoAlignUpload}
        onAutoAlignUploadChange={setAutoAlignUpload}
        alignmentBadge={alignmentBadge}
        backboneMode={backboneMode}
        onBackboneModeChange={setBackboneMode}
        dinoStatus={dinoStatus}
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
              onDownloadReport={handleDownloadReport}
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
