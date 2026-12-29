import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import {
  Droplet,
  Eraser,
  Eye,
  EyeOff,
  Minus,
  Paintbrush,
  RotateCcw,
  Sun,
  SunDim,
  Sparkles,
  SunMedium,
  Undo2,
  Zap,
} from "lucide-react";
import {
  applyBrushStrokes,
  type CorruptionSettings,
  type DefectBrushKind,
  type DefectBrushStroke,
  type InspectionResult,
  type LightingCondition,
  type RgbImage,
} from "../../engine";
import { drawMapToCanvas } from "./canvasUtils";

export interface DefectCanvasProps {
  /** Base part image after corruption, before user's live in-progress stroke. */
  displayImage: RgbImage;
  /** Result maps for heat overlay. */
  result: InspectionResult | null;
  brushKind: DefectBrushKind;
  onBrushKindChange: (kind: DefectBrushKind) => void;
  brushRadius: number;
  onBrushRadiusChange: (r: number) => void;
  strokes: DefectBrushStroke[];
  onCommitStroke: (stroke: DefectBrushStroke) => void;
  onUndo: () => void;
  onClearPaint: () => void;
  onResetAll: () => void;
  overlayOpacity: number;
  onOverlayOpacityChange: (opacity: number) => void;
  corruption: CorruptionSettings;
  onCorruptionChange: (next: CorruptionSettings) => void;
  disabled?: boolean;
}

const BRUSH_OPTIONS: readonly {
  kind: DefectBrushKind;
  label: string;
  desc: string;
}[] = [
  { kind: "scratch", label: "Scratch", desc: "Bright hairline scrape" },
  { kind: "crack", label: "Dark Crack", desc: "Deep pit or fracture" },
  { kind: "stain", label: "Stain", desc: "Surface oil or blotch" },
];

const SIZE_OPTIONS: readonly { label: string; radius: number }[] = [
  { label: "Thin", radius: 2 },
  { label: "Med", radius: 4 },
  { label: "Thick", radius: 7.5 },
];

const LIGHTING_OPTIONS: readonly {
  id: LightingCondition;
  label: string;
  hint: string;
}[] = [
  { id: "clean", label: "Clean", hint: "Balanced studio light" },
  { id: "dark", label: "Dark Room", hint: "Dim low-exposure shot" },
  { id: "glare", label: "Harsh Glare", hint: "Bright specular spotlight" },
  { id: "gradient", label: "Shading Gradient", hint: "Uneven side shadow" },
];

function LightingIcon({ id }: { id: LightingCondition }) {
  switch (id) {
    case "clean":
      return <Sun size={15} strokeWidth={2} aria-hidden="true" />;
    case "dark":
      return <SunDim size={15} strokeWidth={2} aria-hidden="true" />;
    case "glare":
      return <Sparkles size={15} strokeWidth={2} aria-hidden="true" />;
    case "gradient":
      return <SunMedium size={15} strokeWidth={2} aria-hidden="true" />;
  }
}

export function DefectCanvas({
  displayImage,
  result,
  brushKind,
  onBrushKindChange,
  brushRadius,
  onBrushRadiusChange,
  strokes,
  onCommitStroke,
  onUndo,
  onClearPaint,
  onResetAll,
  overlayOpacity,
  onOverlayOpacityChange,
  corruption,
  onCorruptionChange,
  disabled = false,
}: DefectCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activePointsRef = useRef<[number, number][]>([]);
  const [isDrawing, setIsDrawing] = useState(false);
  const [hoverPos, setHoverPos] = useState<{ xPct: number; yPct: number; radiusPct: number } | null>(null);
  const [previewTick, setPreviewTick] = useState(0);
  const lastOpacityRef = useRef(0.72);
  const rafPreviewRef = useRef<number | null>(null);

  useEffect(() => {
    if (overlayOpacity > 0.05) {
      lastOpacityRef.current = overlayOpacity;
    }
  }, [overlayOpacity]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const base =
      isDrawing && activePointsRef.current.length > 0
        ? applyBrushStrokes(displayImage, [
            {
              kind: brushKind,
              radius: brushRadius,
              points: activePointsRef.current,
            },
          ])
        : displayImage;

    if (result && overlayOpacity > 0.001 && !isDrawing) {
      const maxScore = Math.max(result.threshold * 2.1, 4.0);
      drawMapToCanvas(result.maps.final, result.workSize, result.workSize, canvas, {
        mode: "overlay",
        baseImage: base,
        threshold: result.threshold,
        maxScore,
        opacity: overlayOpacity,
      });
      return;
    }

    if (canvas.width !== base.width || canvas.height !== base.height) {
      canvas.width = base.width;
      canvas.height = base.height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const imgData = ctx.createImageData(base.width, base.height);
    imgData.data.set(base.data);
    ctx.putImageData(imgData, 0, 0);
  }, [displayImage, result, overlayOpacity, isDrawing, brushKind, brushRadius, previewTick]);

  useEffect(() => {
    return () => {
      if (rafPreviewRef.current !== null) cancelAnimationFrame(rafPreviewRef.current);
    };
  }, []);

  function pointerToImageCoords(e: ReactPointerEvent<HTMLCanvasElement>): [number, number] {
    const rect = e.currentTarget.getBoundingClientRect();
    const xNorm = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const yNorm = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    return [xNorm * displayImage.width, yNorm * displayImage.height];
  }

  function schedulePreviewPaint() {
    if (rafPreviewRef.current !== null) return;
    rafPreviewRef.current = requestAnimationFrame(() => {
      rafPreviewRef.current = null;
      setPreviewTick((t) => t + 1);
    });
  }

  function handlePointerDown(e: ReactPointerEvent<HTMLCanvasElement>) {
    if (disabled || e.button > 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = pointerToImageCoords(e);
    activePointsRef.current = [pt];
    setIsDrawing(true);
    schedulePreviewPaint();
  }

  function handlePointerMove(e: ReactPointerEvent<HTMLCanvasElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const xPct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
    const yPct = Math.max(0, Math.min(100, ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100));
    setHoverPos({
      xPct,
      yPct,
      radiusPct: (brushRadius / displayImage.width) * 100,
    });

    if (!isDrawing) return;
    const pt = pointerToImageCoords(e);
    const prev = activePointsRef.current[activePointsRef.current.length - 1];
    if (prev && Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) < 1.5) return;
    activePointsRef.current.push(pt);
    schedulePreviewPaint();
  }

  function finishStroke(e: ReactPointerEvent<HTMLCanvasElement>) {
    if (!isDrawing) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const pts = [...activePointsRef.current];
    activePointsRef.current = [];
    setIsDrawing(false);
    if (pts.length >= 1) {
      onCommitStroke({
        kind: brushKind,
        radius: brushRadius,
        points: pts.length === 1 ? [pts[0], [pts[0][0] + 0.5, pts[0][1] + 0.5]] : pts,
      });
    }
  }

  const hasCorruption =
    corruption.lighting !== "clean" ||
    corruption.gaussianSigma > 0 ||
    corruption.saltPepperPct > 0;

  return (
    <div className="pg-step-block pg-step2-grid">
      {/* Left: Interactive Painting Canvas */}
      <div className="pg-canvas-col">
        <div className="pg-step-head pg-step-head--tight">
          <div className="pg-step-title-group">
            <h3 className="pg-step-title">
              <span className="pg-step-badge" aria-hidden="true">2</span>
              Paint a defect or stress-test it
            </h3>
            <p className="pg-step-hint">
              Click or drag right on the part to draw a scratch, crack, or stain.
            </p>
          </div>
        </div>

        <div className="pg-canvas-stage">
          <canvas
            ref={canvasRef}
            width={displayImage.width}
            height={displayImage.height}
            className={`pg-paint-canvas${disabled ? " pg-paint-canvas--disabled" : ""}`}
            aria-label="Interactive defect painting canvas. Drag across the part to paint a simulated defect."
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={finishStroke}
            onPointerCancel={finishStroke}
            onPointerLeave={() => {
              setHoverPos(null);
            }}
          />

          {!disabled && hoverPos && (
            <span
              className={`pg-cursor-ring pg-cursor-ring--${brushKind}`}
              aria-hidden="true"
              style={{
                left: `${hoverPos.xPct}%`,
                top: `${hoverPos.yPct}%`,
                width: `${Math.max(5, hoverPos.radiusPct * 2)}%`,
                height: `${Math.max(5, hoverPos.radiusPct * 2)}%`,
              }}
            />
          )}

          {disabled && (
            <div className="pg-canvas-empty-msg">
              Upload at least 1 normal photo and 1 test photo in Step 1 to activate live inspection.
            </div>
          )}

          {!disabled && strokes.length === 0 && (
            <div className="pg-canvas-cue" aria-hidden="true">
              <Paintbrush size={13} strokeWidth={2.2} />
              <span>Drag to paint</span>
            </div>
          )}
        </div>

        <div className="pg-overlay-bar">
          <button
            type="button"
            className="pg-icon-chip"
            aria-pressed={overlayOpacity > 0.05}
            onClick={() =>
              onOverlayOpacityChange(overlayOpacity > 0.05 ? 0 : lastOpacityRef.current)
            }
          >
            {overlayOpacity > 0.05 ? (
              <Eye size={14} strokeWidth={2} aria-hidden="true" />
            ) : (
              <EyeOff size={14} strokeWidth={2} aria-hidden="true" />
            )}
            Heat Overlay
          </button>

          <label className="pg-overlay-slider">
            <span className="sr-only">Heatmap overlay opacity</span>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={Math.round(overlayOpacity * 100)}
              onChange={(e) => onOverlayOpacityChange(Number(e.target.value) / 100)}
              disabled={disabled}
            />
            <span className="mono-num pg-overlay-pct">{Math.round(overlayOpacity * 100)}%</span>
          </label>
        </div>
      </div>

      {/* Right: Brush Tools + Stress Test Lighting & Noise */}
      <div className="pg-tools-col">
        <div className="pg-panel">
          <div className="pg-panel__head">
            <span className="pg-panel__title">Defect Paint Brush</span>
            <div className="pg-tool-actions">
              <button
                type="button"
                className="pg-mini-btn"
                onClick={onUndo}
                disabled={disabled || strokes.length === 0}
                title="Undo last stroke"
              >
                <Undo2 size={14} strokeWidth={2} aria-hidden="true" />
                Undo
              </button>
              <button
                type="button"
                className="pg-mini-btn"
                onClick={onClearPaint}
                disabled={disabled || strokes.length === 0}
                title="Clear painted defects"
              >
                <Eraser size={14} strokeWidth={2} aria-hidden="true" />
                Clear
              </button>
              <button
                type="button"
                className="pg-mini-btn"
                onClick={onResetAll}
                disabled={disabled || (strokes.length === 0 && !hasCorruption)}
                title="Reset strokes, lighting, and noise"
              >
                <RotateCcw size={14} strokeWidth={2} aria-hidden="true" />
                Reset
              </button>
            </div>
          </div>

          <div className="pg-brush-row" role="group" aria-label="Defect brush type">
            {BRUSH_OPTIONS.map((opt) => (
              <button
                key={opt.kind}
                type="button"
                className={`pg-choice-btn${brushKind === opt.kind ? " pg-choice-btn--active" : ""}`}
                aria-pressed={brushKind === opt.kind}
                onClick={() => onBrushKindChange(opt.kind)}
                disabled={disabled}
              >
                <span className="pg-choice-btn__top">
                  {opt.kind === "scratch" ? (
                    <Minus size={14} strokeWidth={2.4} aria-hidden="true" />
                  ) : opt.kind === "crack" ? (
                    <Zap size={14} strokeWidth={2.2} aria-hidden="true" />
                  ) : (
                    <Droplet size={14} strokeWidth={2.2} aria-hidden="true" />
                  )}
                  <strong>{opt.label}</strong>
                </span>
                <span className="pg-choice-btn__sub">{opt.desc}</span>
              </button>
            ))}
          </div>

          <div className="pg-size-row" role="group" aria-label="Brush size">
            <span className="pg-inline-label">Brush size</span>
            <div className="pg-segmented">
              {SIZE_OPTIONS.map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  className={`pg-segmented__btn${Math.abs(brushRadius - opt.radius) < 0.1 ? " pg-segmented__btn--active" : ""}`}
                  aria-pressed={Math.abs(brushRadius - opt.radius) < 0.1}
                  onClick={() => onBrushRadiusChange(opt.radius)}
                  disabled={disabled}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {strokes.length > 0 && (
              <span className="pg-stroke-count mono-num">
                {strokes.length} {strokes.length === 1 ? "stroke" : "strokes"}
              </span>
            )}
          </div>
        </div>

        <div className="pg-panel">
          <div className="pg-panel__head">
            <span className="pg-panel__title">Factory Stress Test</span>
            {hasCorruption && (
              <button
                type="button"
                className="pg-link-btn"
                onClick={() =>
                  onCorruptionChange({
                    lighting: "clean",
                    gaussianSigma: 0,
                    saltPepperPct: 0,
                    seed: corruption.seed,
                  })
                }
              >
                Restore clean light
              </button>
            )}
          </div>

          <div className="pg-lighting-grid" role="group" aria-label="Lighting conditions">
            {LIGHTING_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`pg-choice-btn${corruption.lighting === opt.id ? " pg-choice-btn--active" : ""}`}
                aria-pressed={corruption.lighting === opt.id}
                onClick={() => onCorruptionChange({ ...corruption, lighting: opt.id })}
                disabled={disabled}
                title={opt.hint}
              >
                <span className="pg-choice-btn__top">
                  <LightingIcon id={opt.id} />
                  <strong>{opt.label}</strong>
                </span>
                <span className="pg-choice-btn__sub">{opt.hint}</span>
              </button>
            ))}
          </div>

          <div className="pg-sliders">
            <label className="pg-slider-field">
              <span className="pg-slider-field__top">
                <span>Camera Noise σ</span>
                <span className="mono-num pg-slider-val">{corruption.gaussianSigma.toFixed(0)}</span>
              </span>
              <input
                type="range"
                min={0}
                max={30}
                step={1}
                value={corruption.gaussianSigma}
                onChange={(e) =>
                  onCorruptionChange({
                    ...corruption,
                    gaussianSigma: Number(e.target.value),
                  })
                }
                disabled={disabled}
              />
              <span className="pg-slider-ticks">
                <span>0 (Clean)</span>
                <span>15</span>
                <span>30 (Grainy)</span>
              </span>
            </label>

            <label className="pg-slider-field">
              <span className="pg-slider-field__top">
                <span>Dead Pixels (Salt &amp; Pepper)</span>
                <span className="mono-num pg-slider-val">{corruption.saltPepperPct.toFixed(1)}%</span>
              </span>
              <input
                type="range"
                min={0}
                max={5}
                step={0.5}
                value={corruption.saltPepperPct}
                onChange={(e) =>
                  onCorruptionChange({
                    ...corruption,
                    saltPepperPct: Number(e.target.value),
                  })
                }
                disabled={disabled}
              />
              <span className="pg-slider-ticks">
                <span>0%</span>
                <span>2.5%</span>
                <span>5.0%</span>
              </span>
            </label>
          </div>
        </div>
      </div>
    </div>
  );
}
