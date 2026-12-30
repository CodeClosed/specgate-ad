import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { CheckCircle2, ImagePlus, RotateCcw, Trash2, Upload, X } from "lucide-react";
import { SAMPLE_PRESETS, type SamplePresetInfo } from "../../data";
import {
  generateFactorySample,
  type RgbImage,
  type SamplePresetId,
} from "../../engine";
import { decodeImageFilePreserveAspect, drawRgbImageToCanvas, rgbImageToDataUrl } from "./canvasUtils";

export interface UploadedPhoto {
  id: string;
  name: string;
  image: RgbImage;
  thumbUrl: string;
}

export interface SampleSelectorProps {
  mode: "presets" | "upload";
  onModeChange: (mode: "presets" | "upload") => void;
  presetId: SamplePresetId;
  onSelectPreset: (id: SamplePresetId) => void;
  variant: "normal" | "defective";
  onVariantChange: (v: "normal" | "defective") => void;
  uploadedNormals: UploadedPhoto[];
  onAddNormals: (photos: UploadedPhoto[]) => void;
  onRemoveNormal: (id: string) => void;
  uploadedTest: UploadedPhoto | null;
  onSetUploadedTest: (photo: UploadedPhoto | null) => void;
  onLoadDemoFromUpload: () => void;
  uploadCropPct: number;
  onUploadCropPctChange: (pct: number) => void;
  uploadFraming: "crop" | "fit";
  onUploadFramingChange: (mode: "crop" | "fit") => void;
  autoAlignUpload: boolean;
  onAutoAlignUploadChange: (enabled: boolean) => void;
  alignmentBadge: string | null;
  backboneMode: "fast" | "dinov2";
  onBackboneModeChange: (mode: "fast" | "dinov2") => void;
  dinoStatus: string | null;
  showMath: boolean;
}

const MAX_UPLOAD_NORMALS = 5;

function PresetThumb({
  preset,
  variant,
  selected,
  onSelect,
}: {
  preset: SamplePresetInfo;
  variant: "normal" | "defective";
  selected: boolean;
  onSelect: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sample = useMemo(
    () =>
      generateFactorySample(preset.id, {
        variant,
        seed: 10,
        size: 128,
      }),
    [preset.id, variant],
  );

  useEffect(() => {
    if (canvasRef.current) {
      drawRgbImageToCanvas(sample, canvasRef.current);
    }
  }, [sample]);

  return (
    <button
      type="button"
      className={`pg-thumb${selected ? " pg-thumb--active" : ""}`}
      aria-pressed={selected}
      onClick={onSelect}
    >
      <span className="pg-thumb__frame">
        <canvas
          ref={canvasRef}
          className="pg-thumb__canvas"
          aria-hidden="true"
        />
        {selected && (
          <span className="pg-thumb__check" aria-hidden="true">
            <CheckCircle2 size={14} strokeWidth={2.4} />
          </span>
        )}
      </span>
      <span className="pg-thumb__name">{preset.name}</span>
      <span className="pg-thumb__meta">{preset.surfaceArchetype}</span>
    </button>
  );
}

export function SampleSelector({
  mode,
  onModeChange,
  presetId,
  onSelectPreset,
  variant,
  onVariantChange,
  uploadedNormals,
  onAddNormals,
  onRemoveNormal,
  uploadedTest,
  onSetUploadedTest,
  onLoadDemoFromUpload,
  uploadCropPct,
  onUploadCropPctChange,
  uploadFraming,
  onUploadFramingChange,
  autoAlignUpload,
  onAutoAlignUploadChange,
  alignmentBadge,
  backboneMode,
  onBackboneModeChange,
  dinoStatus,
  showMath,
}: SampleSelectorProps) {
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragTarget, setDragTarget] = useState<"normals" | "test" | null>(null);
  const [decoding, setDecoding] = useState(false);

  const normalsInputRef = useRef<HTMLInputElement | null>(null);
  const testInputRef = useRef<HTMLInputElement | null>(null);

  const activePresetInfo = useMemo(
    () => SAMPLE_PRESETS.find((p) => p.id === presetId) ?? SAMPLE_PRESETS[0],
    [presetId],
  );

  async function handleNormalFiles(files: FileList | File[]) {
    const remaining = MAX_UPLOAD_NORMALS - uploadedNormals.length;
    if (remaining <= 0) {
      setUploadError(`You can upload up to ${MAX_UPLOAD_NORMALS} normal reference photos. Remove one to replace it.`);
      return;
    }
    const list = Array.from(files).slice(0, remaining);
    if (list.length === 0) return;

    setUploadError(null);
    setDecoding(true);
    try {
      const decoded: UploadedPhoto[] = [];
      for (const file of list) {
        const image = await decodeImageFilePreserveAspect(file, 512);
        decoded.push({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          name: file.name,
          image,
          thumbUrl: rgbImageToDataUrl(image, 96),
        });
      }
      onAddNormals(decoded);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Could not load image files.");
    } finally {
      setDecoding(false);
    }
  }

  async function handleTestFile(files: FileList | File[]) {
    const file = Array.from(files)[0];
    if (!file) return;
    setUploadError(null);
    setDecoding(true);
    try {
      const image = await decodeImageFilePreserveAspect(file, 512);
      onSetUploadedTest({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        name: file.name,
        image,
        thumbUrl: rgbImageToDataUrl(image, 96),
      });
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Could not load test photo.");
    } finally {
      setDecoding(false);
    }
  }

  function handleDrop(target: "normals" | "test", e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragTarget(null);
    if (target === "normals") {
      void handleNormalFiles(e.dataTransfer.files);
    } else {
      void handleTestFile(e.dataTransfer.files);
    }
  }

  return (
    <div className="pg-step-block">
      <div className="pg-step-head">
        <div className="pg-step-title-group">
          <h3 className="pg-step-title">
            <span className="pg-step-badge" aria-hidden="true">1</span>
            {mode === "presets" ? "Pick a factory part" : "Upload your own photos"}
          </h3>
          <p className="pg-step-hint">
            {mode === "presets"
              ? activePresetInfo.plainDescription
              : "Add 1 to 5 clean normal photos plus 1 test photo—decoded locally and never uploaded anywhere."}
          </p>
        </div>

        <div className="pg-step-actions">
          <div className="pg-segmented" role="group" aria-label="Sample source">
            <button
              type="button"
              className={`pg-segmented__btn${mode === "presets" ? " pg-segmented__btn--active" : ""}`}
              aria-pressed={mode === "presets"}
              onClick={() => onModeChange("presets")}
            >
              Factory Samples
            </button>
            <button
              type="button"
              className={`pg-segmented__btn${mode === "upload" ? " pg-segmented__btn--active" : ""}`}
              aria-pressed={mode === "upload"}
              onClick={() => onModeChange("upload")}
            >
              Upload Your Own
            </button>
          </div>

          {mode === "presets" && (
            <div className="pg-segmented" role="group" aria-label="Initial test part state">
              <button
                type="button"
                className={`pg-segmented__btn${variant === "normal" ? " pg-segmented__btn--emerald" : ""}`}
                aria-pressed={variant === "normal"}
                onClick={() => onVariantChange("normal")}
              >
                Clean
              </button>
              <button
                type="button"
                className={`pg-segmented__btn${variant === "defective" ? " pg-segmented__btn--vermilion" : ""}`}
                aria-pressed={variant === "defective"}
                onClick={() => onVariantChange("defective")}
              >
                Defective
              </button>
            </div>
          )}
        </div>
      </div>

      {mode === "presets" ? (
        <>
          <div className="pg-thumbs-grid" role="group" aria-label="Factory part presets">
            {SAMPLE_PRESETS.map((preset) => (
              <PresetThumb
                key={preset.id}
                preset={preset}
                variant={variant}
                selected={preset.id === presetId}
                onSelect={() => onSelectPreset(preset.id)}
              />
            ))}
          </div>
          <p className="pg-preset-tip">
            <strong>What to try:</strong> {activePresetInfo.defaultDefectHint}{" "}
            <span className="pg-preset-tip__note">
              Dataset benchmark reference —{" "}
              {showMath ? activePresetInfo.researchNote : activePresetInfo.typicalGateNote}{" "}
              (The synthetic Canvas part below computes its own live gates in real time.)
            </span>
          </p>
        </>
      ) : (
        <div className="pg-upload-grid">
          <div
            className={`pg-dropzone${dragTarget === "normals" ? " pg-dropzone--drag" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragTarget("normals");
            }}
            onDragLeave={() => setDragTarget(null)}
            onDrop={(e) => handleDrop("normals", e)}
          >
            <div className="pg-dropzone__top">
              <div>
                <div className="pg-dropzone__title">
                  Reference Photos (Normal)
                  <span className="pg-count-pill mono-num">
                    {uploadedNormals.length}/{MAX_UPLOAD_NORMALS}
                  </span>
                </div>
                <p className="pg-dropzone__sub">
                  Drop 1–5 healthy photos of the same object under similar framing.
                </p>
              </div>
              <button
                type="button"
                className="btn btn--secondary pg-btn-sm"
                onClick={() => normalsInputRef.current?.click()}
                disabled={decoding || uploadedNormals.length >= MAX_UPLOAD_NORMALS}
              >
                <ImagePlus size={16} strokeWidth={2} />
                Add photos
              </button>
              <input
                ref={normalsInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                multiple
                className="sr-only"
                aria-label="Upload 1 to 5 normal reference photos"
                onChange={(e) => {
                  if (e.target.files) void handleNormalFiles(e.target.files);
                  e.target.value = "";
                }}
              />
            </div>

            {uploadedNormals.length > 0 ? (
              <div className="pg-uploaded-list">
                {uploadedNormals.map((photo, idx) => (
                  <div key={photo.id} className="pg-uploaded-item">
                    <img src={photo.thumbUrl} alt={`Reference photo ${idx + 1}: ${photo.name}`} />
                    <button
                      type="button"
                      className="pg-uploaded-remove"
                      aria-label={`Remove reference photo ${photo.name}`}
                      onClick={() => onRemoveNormal(photo.id)}
                    >
                      <X size={12} strokeWidth={2.5} />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="pg-dropzone__empty">
                <Upload size={18} strokeWidth={1.8} aria-hidden="true" />
                <span>Drag PNG/JPG/WebP photos here, or click Add photos.</span>
              </div>
            )}
          </div>

          <div
            className={`pg-dropzone${dragTarget === "test" ? " pg-dropzone--drag" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragTarget("test");
            }}
            onDragLeave={() => setDragTarget(null)}
            onDrop={(e) => handleDrop("test", e)}
          >
            <div className="pg-dropzone__top">
              <div>
                <div className="pg-dropzone__title">Test Photo (Inspect This)</div>
                <p className="pg-dropzone__sub">
                  Pick a photo to inspect—you can still paint scratches or add glare in Step 2.
                </p>
              </div>
              <button
                type="button"
                className="btn btn--secondary pg-btn-sm"
                onClick={() => testInputRef.current?.click()}
                disabled={decoding}
              >
                <Upload size={16} strokeWidth={2} />
                {uploadedTest ? "Replace" : "Choose photo"}
              </button>
              <input
                ref={testInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="sr-only"
                aria-label="Upload test photo to inspect"
                onChange={(e) => {
                  if (e.target.files) void handleTestFile(e.target.files);
                  e.target.value = "";
                }}
              />
            </div>

            {uploadedTest ? (
              <div className="pg-test-preview-row">
                <img
                  src={uploadedTest.thumbUrl}
                  alt={`Test photo: ${uploadedTest.name}`}
                  className="pg-test-preview-img"
                />
                <div className="pg-test-preview-info">
                  <span className="pg-test-preview-name">{uploadedTest.name}</span>
                  <span className="pg-test-preview-sub">
                    {uploadCropPct > 0
                      ? `Focused on inner ${100 - uploadCropPct}% · ${uploadFraming === "fit" ? "fit" : "crop"} 256×256 px`
                      : `${uploadFraming === "fit" ? "Whole photo fit" : "Center-cropped"} · max ${uploadedTest.image.width}×${uploadedTest.image.height} px`}
                  </span>
                </div>
                <button
                  type="button"
                  className="pg-icon-btn"
                  aria-label="Remove test photo"
                  onClick={() => onSetUploadedTest(null)}
                >
                  <Trash2 size={15} strokeWidth={2} />
                </button>
              </div>
            ) : (
              <div className="pg-dropzone__empty">
                <ImagePlus size={18} strokeWidth={1.8} aria-hidden="true" />
                <span>Drag 1 test photo here, or click Choose photo.</span>
              </div>
            )}
          </div>

          {uploadError && (
            <div className="pg-upload-error" role="alert">
              {uploadError}
            </div>
          )}

          {(uploadedNormals.length > 0 || uploadedTest !== null) && (
            <div className="pg-focus-strip">
              <div className="pg-focus-strip__head">
                <div className="pg-focus-strip__copy">
                  <span className="pg-focus-strip__title">
                    Surface Focus (Trim Outer Margins)
                    <span className="pg-count-pill mono-num">
                      {uploadCropPct === 0 ? "Full frame" : `Inner ${100 - uploadCropPct}%`}
                    </span>
                  </span>
                  <span className="pg-focus-strip__hint">
                    Zoom past bezels or table edges when camera framing shifts slightly between shots.
                  </span>
                </div>
                <div className="pg-focus-strip__actions">
                  <div className="pg-segmented" role="group" aria-label="Rectangular photo framing">
                    <button
                      type="button"
                      className={`pg-segmented__btn${uploadFraming === "crop" ? " pg-segmented__btn--active" : ""}`}
                      aria-pressed={uploadFraming === "crop"}
                      onClick={() => onUploadFramingChange("crop")}
                    >
                      Center Crop
                    </button>
                    <button
                      type="button"
                      className={`pg-segmented__btn${uploadFraming === "fit" ? " pg-segmented__btn--active" : ""}`}
                      aria-pressed={uploadFraming === "fit"}
                      onClick={() => onUploadFramingChange("fit")}
                    >
                      Fit Whole Photo
                    </button>
                  </div>
                  <label className="pg-align-toggle">
                    <input
                      type="checkbox"
                      checked={autoAlignUpload}
                      onChange={(e) => onAutoAlignUploadChange(e.target.checked)}
                    />
                    <span>Auto-Align Framing</span>
                  </label>
                  {autoAlignUpload && alignmentBadge && (
                    <span className="pg-count-pill mono-num">{alignmentBadge}</span>
                  )}
                  {uploadCropPct > 0 && (
                    <button
                      type="button"
                      className="pg-mini-btn"
                      onClick={() => onUploadCropPctChange(0)}
                    >
                      <RotateCcw size={13} strokeWidth={2} aria-hidden="true" />
                      Reset
                    </button>
                  )}
                </div>
              </div>
              <label className="pg-focus-strip__slider">
                <span className="sr-only">Trim outer margin percentage</span>
                <input
                  type="range"
                  min={0}
                  max={60}
                  step={5}
                  value={uploadCropPct}
                  onChange={(e) => onUploadCropPctChange(Number(e.target.value))}
                />
                <span className="pg-slider-ticks">
                  <span>0% (Full photo)</span>
                  <span className="mono-num">30%</span>
                  <span>60% (Tight zoom)</span>
                </span>
              </label>

              <div className="pg-backbone-row">
                <span className="pg-backbone-row__label">
                  Vision Backbone:
                  <small>Real DINOv2 downloads once (~23 MB q8 ONNX) &amp; runs locally via WebGPU/WASM.</small>
                </span>
                <div className="pg-backbone-row__controls">
                  <div className="pg-segmented" role="group" aria-label="Semantic backbone">
                    <button
                      type="button"
                      className={`pg-segmented__btn${backboneMode === "fast" ? " pg-segmented__btn--active" : ""}`}
                      aria-pressed={backboneMode === "fast"}
                      onClick={() => onBackboneModeChange("fast")}
                    >
                      Fast Local (0 MB)
                    </button>
                    <button
                      type="button"
                      className={`pg-segmented__btn${backboneMode === "dinov2" ? " pg-segmented__btn--active" : ""}`}
                      aria-pressed={backboneMode === "dinov2"}
                      onClick={() => onBackboneModeChange("dinov2")}
                    >
                      Real DINOv2 ViT-S/14
                    </button>
                  </div>
                  {dinoStatus && <span className="pg-count-pill mono-num">{dinoStatus}</span>}
                </div>
              </div>
            </div>
          )}

          {(uploadedNormals.length === 0 || !uploadedTest) && (
            <div className="pg-upload-helper">
              <span>
                {decoding
                  ? "Decoding photos locally on canvas..."
                  : "Want to test upload mode right away with sample images?"}
              </span>
              {!decoding && (
                <button
                  type="button"
                  className="pg-link-btn"
                  onClick={onLoadDemoFromUpload}
                >
                  Load demo Metal Nut photos into slots
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
