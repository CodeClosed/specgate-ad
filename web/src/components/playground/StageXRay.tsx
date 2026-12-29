import { useEffect, useRef, useState } from "react";
import {
  type AblationPresetId,
  type EngineConfig,
  type InspectionResult,
  type RgbImage,
  type SubbandName,
} from "../../engine";
import { drawMapToCanvas, drawRgbImageToCanvas } from "./canvasUtils";
import { LiveGateChart } from "./LiveGateChart";

export type XRayStageId =
  | "original"
  | "shadow-eraser"
  | "micro-details"
  | "smart-knobs"
  | "edge-tracer";

export interface StageXRayProps {
  queryImage: RgbImage;
  result: InspectionResult;
  noiseFloors: Record<SubbandName, number>;
  naiveThreshold: number;
  rgbThreshold: number;
  config: EngineConfig;
  activePreset: AblationPresetId | "custom";
  overlayOpacity: number;
  showMath: boolean;
}

const STAGE_TABS: readonly {
  id: XRayStageId;
  label: string;
  shortLabel: string;
}[] = [
  { id: "original", label: "Original", shortLabel: "Original" },
  { id: "shadow-eraser", label: "1. Shadow Eraser", shortLabel: "1. Shadows" },
  { id: "micro-details", label: "2. Micro-Details", shortLabel: "2. Details" },
  { id: "smart-knobs", label: "3. Smart Volume Knobs", shortLabel: "3. Knobs" },
  { id: "edge-tracer", label: "4. Edge-Traced Final Map", shortLabel: "4. Final" },
];

function ComparisonCard({
  title,
  subtitle,
  map,
  workSize,
  baseImage,
  score,
  methodThreshold,
  sharedThreshold,
  sharedMax,
  overlayOpacity,
  highlight,
}: {
  title: string;
  subtitle: string;
  map: Float32Array;
  workSize: number;
  baseImage: RgbImage;
  score: number;
  methodThreshold: number;
  sharedThreshold: number;
  sharedMax: number;
  overlayOpacity: number;
  highlight?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const flagged = score >= methodThreshold;

  useEffect(() => {
    if (!canvasRef.current) return;
    drawMapToCanvas(map, workSize, workSize, canvasRef.current, {
      mode: "overlay",
      baseImage,
      threshold: sharedThreshold,
      maxScore: sharedMax,
      opacity: Math.max(0.62, overlayOpacity),
    });
  }, [map, workSize, baseImage, sharedThreshold, sharedMax, overlayOpacity]);

  return (
    <div className={`pg-compare-card${highlight ? " pg-compare-card--primary" : ""}`}>
      <div className="pg-compare-card__head">
        <div>
          <h5 className="pg-compare-card__title">{title}</h5>
          <span className="pg-compare-card__sub">{subtitle}</span>
        </div>
        <span
          className={`pg-verdict-chip mono-num ${
            flagged ? "pg-verdict-chip--defect" : "pg-verdict-chip--pass"
          }`}
        >
          {flagged ? "DEFECT" : "PASS"}
        </span>
      </div>

      <div className="pg-compare-card__frame">
        <canvas ref={canvasRef} className="pg-compare-card__canvas" aria-label={`${title} heatmap`} />
      </div>

      <div className="pg-compare-card__foot">
        <span className="pg-compare-card__metric">
          Score <strong className="mono-num">{score.toFixed(2)}</strong>
        </span>
        <span className="pg-compare-card__metric pg-compare-card__metric--muted">
          Cutoff <span className="mono-num">{methodThreshold.toFixed(2)}</span>
        </span>
      </div>
    </div>
  );
}

export function StageXRay({
  queryImage,
  result,
  noiseFloors,
  naiveThreshold,
  rgbThreshold,
  config,
  activePreset,
  overlayOpacity,
  showMath,
}: StageXRayProps) {
  const [stage, setStage] = useState<XRayStageId>("edge-tracer");
  const [finalSubView, setFinalSubView] = useState<"final" | "guided" | "coarse">("final");
  const xrayCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const sharedMax = Math.max(result.threshold * 2.1, 4.0);

  useEffect(() => {
    const canvas = xrayCanvasRef.current;
    if (!canvas || stage === "smart-knobs") return;

    if (stage === "original") {
      drawRgbImageToCanvas(queryImage, canvas);
      return;
    }

    if (stage === "shadow-eraser") {
      drawMapToCanvas(result.maps.retinex, result.workSize, result.workSize, canvas, {
        mode: "gray",
        baseImage: queryImage,
      });
      return;
    }

    if (stage === "micro-details") {
      drawMapToCanvas(result.maps.level1Energy, result.workSize, result.workSize, canvas, {
        mode: "cobalt",
        baseImage: queryImage,
      });
      return;
    }

    const activeMap =
      finalSubView === "coarse"
        ? result.maps.coarse
        : finalSubView === "guided"
          ? result.maps.guided
          : result.maps.final;

    drawMapToCanvas(activeMap, result.workSize, result.workSize, canvas, {
      mode: "overlay",
      baseImage: queryImage,
      threshold: result.threshold,
      maxScore: sharedMax,
      opacity: Math.max(0.68, overlayOpacity),
    });
  }, [stage, finalSubView, queryImage, result, sharedMax, overlayOpacity]);

  const specGateLabel =
    activePreset === "custom" ? "SpecGate-AD (Custom)" : `SpecGate-AD (${activePreset})`;

  return (
    <div className="pg-xray-wrap">
      {/* 3-Way Side-by-Side Comparison */}
      <div className="pg-compare-section">
        <div className="pg-subhead">
          <div>
            <h4 className="pg-subhead__title">Side-by-side comparison</h4>
            <p className="pg-subhead__desc">
              All three heatmaps share the same color scale—try turning on <strong>Harsh Glare</strong>,{" "}
              <strong>Camera Noise</strong>, or switching to <strong>Carpet</strong> to watch the baselines panic.
            </p>
          </div>
          <div className="pg-heat-legend" aria-label="Heatmap scale legend">
            <span>Calm</span>
            <span className="pg-heat-legend__bar" aria-hidden="true" />
            <span>Strong Defect</span>
          </div>
        </div>

        <div className="pg-compare-grid">
          <ComparisonCard
            title={specGateLabel}
            subtitle="Retinex + Smart Gate + Edge Trace"
            map={result.maps.final}
            workSize={result.workSize}
            baseImage={queryImage}
            score={result.imageScore}
            methodThreshold={result.threshold}
            sharedThreshold={result.threshold}
            sharedMax={sharedMax}
            overlayOpacity={overlayOpacity}
            highlight
          />
          <ComparisonCard
            title="Naive Wavelet (No Gate)"
            subtitle="No Retinex · Equal 10% bands"
            map={result.maps.naiveWavelet}
            workSize={result.workSize}
            baseImage={queryImage}
            score={result.baselineScores.naiveWavelet}
            methodThreshold={naiveThreshold}
            sharedThreshold={result.threshold}
            sharedMax={sharedMax}
            overlayOpacity={overlayOpacity}
          />
          <ComparisonCard
            title="RGB Baseline"
            subtitle="Raw color patches · No wavelets"
            map={result.maps.rgbBaseline}
            workSize={result.workSize}
            baseImage={queryImage}
            score={result.baselineScores.rgbBaseline}
            methodThreshold={rgbThreshold}
            sharedThreshold={result.threshold}
            sharedMax={sharedMax}
            overlayOpacity={overlayOpacity}
          />
        </div>
      </div>

      {/* Interactive Stage X-Ray */}
      <div className="pg-xray-section">
        <div className="pg-subhead">
          <div>
            <h4 className="pg-subhead__title">Stage X-Ray: peek inside SpecGate-AD</h4>
            <p className="pg-subhead__desc">
              Step through what the inspector actually sees from raw photo to final edge-traced map.
            </p>
          </div>
        </div>

        <div className="pg-xray-tabs" role="tablist" aria-label="Pipeline X-Ray stages">
          {STAGE_TABS.map((tab) => {
            const active = tab.id === stage;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`pg-xray-tab${active ? " pg-xray-tab--active" : ""}`}
                onClick={() => setStage(tab.id)}
              >
                <span className="pg-xray-tab__long">{tab.label}</span>
                <span className="pg-xray-tab__short">{tab.shortLabel}</span>
              </button>
            );
          })}
        </div>

        <div className="pg-xray-panel" role="tabpanel">
          {stage === "smart-knobs" ? (
            <div className="pg-xray-gate-host">
              <LiveGateChart
                gateWeights={result.gateWeights}
                l1Share={result.l1Share}
                l2Share={result.l2Share}
                l3Share={result.l3Share}
                noiseFloors={noiseFloors}
                useSpectral={config.useSpectral}
                useVarianceGate={config.useVarianceGate}
                showMath={showMath}
              />
            </div>
          ) : (
            <div className="pg-xray-visual-grid">
              <div className="pg-xray-canvas-frame">
                <canvas
                  ref={xrayCanvasRef}
                  width={queryImage.width}
                  height={queryImage.height}
                  className="pg-xray-canvas"
                  aria-label={`Stage X-Ray view: ${stage}`}
                />
              </div>

              <div className="pg-xray-copy">
                {stage === "original" && (
                  <>
                    <h5 className="pg-xray-copy__title">Original input photo</h5>
                    <p className="pg-xray-copy__body">
                      This is the exact 256×256 image entering both eyes at once—including any defect you
                      painted and any lighting or camera-noise stress test currently active. The
                      Look-and-Color Check always reads this untouched color photo so oil stains and
                      discoloration never disappear.
                    </p>
                    {showMath && (
                      <div className="math-note pg-math-compact">
                        <span className="math-note__label">Input Tensor &amp; Stream Split</span>
                        <code className="math-formula">
                          I in [0, 1]^(3 x 256 x 256) -&gt; Stream A (color+grad 16x16 grid) || Stream B (128x128 MSR+Haar)
                        </code>
                      </div>
                    )}
                  </>
                )}

                {stage === "shadow-eraser" && (
                  <>
                    <h5 className="pg-xray-copy__title">
                      1. Shadow Eraser{" "}
                      {!config.useRetinex && <span className="pg-off-tag">OFF</span>}
                    </h5>
                    <p className="pg-xray-copy__body">
                      {config.useRetinex
                        ? "Multi-Scale Retinex strips away dim corners, harsh spotlights, and shading gradients across three blur sizes so only real physical surface structure remains—like polarized lab glasses."
                        : "Shadow Eraser (Retinex) is currently turned OFF in Advanced Lab Controls. You are seeing raw grayscale luminance, which darkens or blows out whenever lighting shifts."}
                    </p>
                    {showMath && (
                      <div className="math-note pg-math-compact">
                        <span className="math-note__label">Multi-Scale Retinex (MSR)</span>
                        <code className="math-formula">
                          R(x) = (1/3) sum_(s in {`{4,16,48}`}) [log(I + {config.retinexEps.toFixed(2)}) - log(G_s * I + {config.retinexEps.toFixed(2)})]
                        </code>
                      </div>
                    )}
                  </>
                )}

                {stage === "micro-details" && (
                  <>
                    <h5 className="pg-xray-copy__title">
                      2. Micro-Details (Level-1 Haar Energy)
                    </h5>
                    <p className="pg-xray-copy__body">
                      Dark cobalt ink marks the sharpest 2-pixel edges, hairline scratches, and fine texture
                      across horizontal (LH1), vertical (HL1), and diagonal (HH1) Microscope Bands—weighted
                      live by the Smart Volume Knobs so calm metal highlights scratches while noisy fibers
                      stay damped.
                    </p>
                    {showMath && (
                      <div className="math-note pg-math-compact">
                        <span className="math-note__label">Unit-L1 2D Haar DWT (0.25 scaling)</span>
                        <code className="math-formula">
                          E_1 = g_LH1*|LH1| + g_HL1*|HL1| + g_HH1*|HH1| ; pool = [mean, top-2 peak, std]
                        </code>
                      </div>
                    )}
                  </>
                )}

                {stage === "edge-tracer" && (
                  <>
                    <h5 className="pg-xray-copy__title">4. Edge-Traced Final Map</h5>
                    <p className="pg-xray-copy__body">
                      Toggle below to compare the raw coarse patch grid, the edge-snapped Guided Filter
                      blend, and the final morphologically cleaned heatmap—notice how the suspicion blob
                      tightens onto crisp physical defect edges.
                    </p>

                    <div className="pg-segmented pg-subview-toggle" role="group" aria-label="Refinement sub-stage">
                      <button
                        type="button"
                        className={`pg-segmented__btn${finalSubView === "coarse" ? " pg-segmented__btn--active" : ""}`}
                        aria-pressed={finalSubView === "coarse"}
                        onClick={() => setFinalSubView("coarse")}
                      >
                        Coarse Grid
                      </button>
                      <button
                        type="button"
                        className={`pg-segmented__btn${finalSubView === "guided" ? " pg-segmented__btn--active" : ""}`}
                        aria-pressed={finalSubView === "guided"}
                        onClick={() => setFinalSubView("guided")}
                      >
                        Guided Filter
                      </button>
                      <button
                        type="button"
                        className={`pg-segmented__btn${finalSubView === "final" ? " pg-segmented__btn--active" : ""}`}
                        aria-pressed={finalSubView === "final"}
                        onClick={() => setFinalSubView("final")}
                      >
                        Final Edge-Traced
                      </button>
                    </div>

                    {showMath && (
                      <div className="math-note pg-math-compact">
                        <span className="math-note__label">Guided Upsampling &amp; Morph Top-Hat</span>
                        <code className="math-formula">
                          R = (1-{config.guidedBlend.toFixed(2)})*S + {config.guidedBlend.toFixed(2)}*Guided(I_ret, S, r={config.guidedRadius}, eps={config.guidedEps.toFixed(2)}) ; Out = Open(Close(R*(1 + {config.morphBoostBeta.toFixed(2)}*c_L1*core*T)))
                        </code>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
