import { useState } from "react";
import { ChevronDown, ChevronUp, RotateCcw, SlidersHorizontal } from "lucide-react";
import {
  ABLATION_LABELS,
  ABLATION_PRESETS,
  DEFAULT_ENGINE_CONFIG,
  type AblationPresetId,
  type EngineConfig,
} from "../../engine";

export interface ControlsBarProps {
  config: EngineConfig;
  activePreset: AblationPresetId | "custom";
  onSelectPreset: (id: AblationPresetId) => void;
  onChangeConfig: (patch: Partial<EngineConfig>) => void;
  onResetDefaults: () => void;
  shotCount: number;
  onShotCountChange: (k: number) => void;
  isUploadMode: boolean;
  uploadedNormalCount: number;
  showMath: boolean;
}

const PRESET_ORDER: readonly AblationPresetId[] = ["V0", "V1", "V2", "V3", "V4", "V5"];

const MODULE_SWITCHES: readonly {
  key: keyof Pick<
    EngineConfig,
    | "useRetinex"
    | "useSpectral"
    | "useVarianceGate"
    | "useGuidedUpsample"
    | "useMorphRefinement"
  >;
  plainLabel: string;
  techLabel: string;
}[] = [
  { key: "useRetinex", plainLabel: "Shadow Eraser", techLabel: "Retinex MSR" },
  { key: "useSpectral", plainLabel: "Microscope Bands", techLabel: "Haar Wavelets" },
  { key: "useVarianceGate", plainLabel: "Smart Volume Knobs", techLabel: "NSR Gate" },
  { key: "useGuidedUpsample", plainLabel: "Edge Snapping", techLabel: "Guided Filter" },
  { key: "useMorphRefinement", plainLabel: "Scratch Sharpening", techLabel: "Morph Top-Hat" },
];

export function ControlsBar({
  config,
  activePreset,
  onSelectPreset,
  onChangeConfig,
  onResetDefaults,
  shotCount,
  onShotCountChange,
  isUploadMode,
  uploadedNormalCount,
  showMath,
}: ControlsBarProps) {
  const [open, setOpen] = useState(false);

  const effectiveK = isUploadMode ? uploadedNormalCount : shotCount;
  const presetBadge =
    activePreset === "custom" ? "Custom Config" : `${activePreset} · ${ABLATION_LABELS[activePreset]}`;

  return (
    <div className={`pg-drawer${open ? " pg-drawer--open" : ""}`}>
      <button
        type="button"
        className="pg-drawer__toggle"
        aria-expanded={open}
        aria-controls="pg-advanced-controls"
        onClick={() => setOpen((prev) => !prev)}
      >
        <span className="pg-drawer__toggle-left">
          <SlidersHorizontal size={16} strokeWidth={2} aria-hidden="true" />
          <strong>Advanced Lab Controls</strong>
          <span className="pg-drawer__subtitle">(Ablation &amp; Tuning)</span>
        </span>

        <span className="pg-drawer__toggle-right">
          <span className="pg-drawer__badge mono-num">
            {activePreset === "custom" ? "Custom" : activePreset} · K={effectiveK} · α={config.fusionAlpha.toFixed(2)} · τ={config.gateTemperature.toFixed(1)}
          </span>
          {open ? (
            <ChevronUp size={18} strokeWidth={2} aria-hidden="true" />
          ) : (
            <ChevronDown size={18} strokeWidth={2} aria-hidden="true" />
          )}
        </span>
      </button>

      {open && (
        <div id="pg-advanced-controls" className="pg-drawer__body">
          <div className="pg-drawer__top-row">
            <span className="pg-drawer__active-desc">
              Active mode: <strong>{presetBadge}</strong>
            </span>
            <button
              type="button"
              className="pg-mini-btn"
              onClick={onResetDefaults}
            >
              <RotateCcw size={13} strokeWidth={2} aria-hidden="true" />
              Reset to defaults
            </button>
          </div>

          <div className="pg-control-group">
            <span className="pg-control-group__label">Progressive Ablation Presets (V0 → V5)</span>
            <div className="pg-preset-pills" role="group" aria-label="Ablation presets">
              {PRESET_ORDER.map((id) => {
                const isActive = activePreset === id;
                const p = ABLATION_PRESETS[id];
                const title = `${id}: ${ABLATION_LABELS[id]} (α=${p.fusionAlpha.toFixed(2)})`;
                return (
                  <button
                    key={id}
                    type="button"
                    className={`pg-ablation-btn${isActive ? " pg-ablation-btn--active" : ""}`}
                    aria-pressed={isActive}
                    onClick={() => onSelectPreset(id)}
                    title={title}
                  >
                    <span className="mono-num pg-ablation-btn__id">{id}</span>
                    <span className="pg-ablation-btn__name">{ABLATION_LABELS[id]}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="pg-drawer__split">
            <div className="pg-control-group">
              <span className="pg-control-group__label">Individual Modules</span>
              <div className="pg-switch-grid">
                {MODULE_SWITCHES.map((sw) => {
                  const checked = config[sw.key];
                  const gateBlocked = sw.key === "useVarianceGate" && !config.useSpectral;
                  return (
                    <label
                      key={sw.key}
                      className={`pg-switch-item${gateBlocked ? " pg-switch-item--disabled" : ""}`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={gateBlocked}
                        onChange={(e) => {
                          const val = e.target.checked;
                          if (sw.key === "useSpectral" && !val) {
                            onChangeConfig({
                              useSpectral: false,
                              useVarianceGate: false,
                            });
                          } else {
                            onChangeConfig({ [sw.key]: val });
                          }
                        }}
                      />
                      <span className="pg-switch-item__copy">
                        <strong>{showMath ? sw.techLabel : sw.plainLabel}</strong>
                        <small>{showMath ? sw.plainLabel : sw.techLabel}</small>
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="pg-control-group">
              <span className="pg-control-group__label">Few-Shot Bank &amp; Fusion Tuning</span>

              <div className="pg-k-row">
                <span className="pg-inline-label">
                  Reference photos (K)
                </span>
                {isUploadMode ? (
                  <span className="pg-k-readonly mono-num">
                    {uploadedNormalCount} uploaded (manage in Step 1)
                  </span>
                ) : (
                  <div className="pg-segmented" role="group" aria-label="Number of normal reference photos">
                    {[1, 2, 3, 4, 5].map((k) => (
                      <button
                        key={k}
                        type="button"
                        className={`pg-segmented__btn mono-num${shotCount === k ? " pg-segmented__btn--active" : ""}`}
                        aria-pressed={shotCount === k}
                        onClick={() => onShotCountChange(k)}
                      >
                        K={k}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="pg-sliders">
                <label className="pg-slider-field">
                  <span className="pg-slider-field__top">
                    <span>
                      Fusion Balance (α){" "}
                      <small className="pg-slider-note">
                        {Math.round(config.fusionAlpha * 100)}% Look / {Math.round((1 - config.fusionAlpha) * 100)}% Detail
                      </small>
                    </span>
                    <span className="mono-num pg-slider-val">{config.fusionAlpha.toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={config.fusionAlpha}
                    disabled={!config.useSpectral}
                    onChange={(e) => onChangeConfig({ fusionAlpha: Number(e.target.value) })}
                  />
                  <span className="pg-slider-ticks">
                    <span>0.00 (Detail only)</span>
                    <span className="mono-num">Default {DEFAULT_ENGINE_CONFIG.fusionAlpha.toFixed(2)}</span>
                    <span>1.00 (Semantic only)</span>
                  </span>
                </label>

                <label className="pg-slider-field">
                  <span className="pg-slider-field__top">
                    <span>
                      Gate Sharpness (τ){" "}
                      <small className="pg-slider-note">
                        {config.useVarianceGate ? "Higher mutes noisy bands harder" : "Enable NSR Gate first"}
                      </small>
                    </span>
                    <span className="mono-num pg-slider-val">{config.gateTemperature.toFixed(1)}</span>
                  </span>
                  <input
                    type="range"
                    min={0.5}
                    max={8}
                    step={0.5}
                    value={config.gateTemperature}
                    disabled={!config.useSpectral || !config.useVarianceGate}
                    onChange={(e) => onChangeConfig({ gateTemperature: Number(e.target.value) })}
                  />
                  <span className="pg-slider-ticks">
                    <span>0.5 (Gentle)</span>
                    <span className="mono-num">Default {DEFAULT_ENGINE_CONFIG.gateTemperature.toFixed(1)}</span>
                    <span>8.0 (Sharp)</span>
                  </span>
                </label>
              </div>
            </div>
          </div>

          {showMath && (
            <div className="math-note pg-math-compact">
              <span className="math-note__label">Active Engine Config (v0.3 defaults + v0.4 guards)</span>
              <code className="math-formula">
                alpha={config.fusionAlpha.toFixed(2)} · tau={config.gateTemperature.toFixed(1)} · retinex_eps={config.retinexEps.toFixed(2)} · z_cap={config.spectralZCap.toFixed(1)} · guided(r={config.guidedRadius}, eps={config.guidedEps.toFixed(2)}, blend={config.guidedBlend.toFixed(2)}) · morph_beta={config.morphBoostBeta.toFixed(2)}
              </code>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
