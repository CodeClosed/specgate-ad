import { useState } from 'react';
import { ChevronLeft, ChevronRight, Layers, Sparkles } from 'lucide-react';
import {
  ALL_GATE_WEIGHTS,
  PIPELINE_STAGES,
  SUBBAND_EXPLANATIONS,
  SURFACE_ANALOGY,
} from '../data';
import type { CategoryGateProfile } from '../data';

interface HowItWorksProps {
  showMath: boolean;
}

const BAND_COLORS = {
  l1: '#1D4ED8',
  l2: '#059669',
  l3: '#D97706',
};

function StageDiagram({ step }: { step: 1 | 2 | 3 | 4 }) {
  if (step === 1) {
    return (
      <svg viewBox="0 0 360 220" width="100%" role="img" aria-label="Shadow eraser flattening uneven lighting">
        <defs>
          <linearGradient id="stage1Raw" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#F3F4F6" />
            <stop offset="100%" stopColor="#6B7280" />
          </linearGradient>
        </defs>
        <rect x="14" y="24" width="136" height="148" rx="10" fill="url(#stage1Raw)" stroke="#CBC6BA" />
        <circle cx="82" cy="98" r="36" fill="none" stroke="#374151" strokeWidth="2.5" opacity="0.6" />
        <line x1="94" y1="76" x2="114" y2="96" stroke="#111827" strokeWidth="2.2" strokeLinecap="round" />
        <text x="82" y="194" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="600" fill="#4B5563">
          Uneven shadow + glare
        </text>

        <path d="M162 98 L198 98" stroke="#1D4ED8" strokeWidth="2.5" strokeLinecap="round" />
        <polygon points="196,92 208,98 196,104" fill="#1D4ED8" />

        <rect x="210" y="24" width="136" height="148" rx="10" fill="#FFFFFF" stroke="#1D4ED8" strokeWidth="1.5" />
        <circle cx="278" cy="98" r="36" fill="#F2F0EA" stroke="#9CA3AF" strokeWidth="2" />
        <line x1="290" y1="76" x2="310" y2="96" stroke="#DC2626" strokeWidth="3" strokeLinecap="round" />
        <text x="278" y="194" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="600" fill="#1E40AF">
          Clean reflectance map
        </text>
      </svg>
    );
  }

  if (step === 2) {
    return (
      <svg viewBox="0 0 360 220" width="100%" role="img" aria-label="3-level Haar wavelet decomposition splitting photo into 10 bands">
        <rect x="22" y="22" width="152" height="152" rx="8" fill="#EFF6FF" stroke="#1D4ED8" strokeWidth="1.5" />
        <line x1="98" y1="22" x2="98" y2="174" stroke="#93C5FD" strokeWidth="1.5" />
        <line x1="22" y1="98" x2="174" y2="98" stroke="#93C5FD" strokeWidth="1.5" />
        <line x1="60" y1="22" x2="60" y2="98" stroke="#93C5FD" strokeWidth="1" />
        <line x1="22" y1="60" x2="98" y2="60" stroke="#93C5FD" strokeWidth="1" />
        <line x1="41" y1="22" x2="41" y2="60" stroke="#D97706" strokeWidth="1" />
        <line x1="22" y1="41" x2="60" y2="41" stroke="#D97706" strokeWidth="1" />

        <rect x="23" y="23" width="17" height="17" fill="#FEF3C7" />
        <text x="136" y="64" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fontWeight="700" fill="#1E40AF">HL1</text>
        <text x="60" y="140" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fontWeight="700" fill="#1E40AF">LH1</text>
        <text x="136" y="140" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fontWeight="700" fill="#1E40AF">HH1</text>
        <text x="79" y="45" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9" fontWeight="600" fill="#047857">HL2</text>
        <text x="41" y="83" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9" fontWeight="600" fill="#047857">LH2</text>
        <text x="79" y="83" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9" fontWeight="600" fill="#047857">HH2</text>
        <text x="98" y="198" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="600" fill="#4B5563">
          3-level dyadic wavelet tree
        </text>

        <rect x="204" y="34" width="136" height="36" rx="8" fill="#EFF6FF" stroke="#BFDBFE" />
        <text x="272" y="56" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="11.5" fontWeight="700" fill="#1E40AF">L1: Tiny 2-px cracks</text>

        <rect x="204" y="82" width="136" height="36" rx="8" fill="#ECFDF5" stroke="#A7F3D0" />
        <text x="272" y="104" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="11.5" fontWeight="700" fill="#047857">L2: Medium tears</text>

        <rect x="204" y="130" width="136" height="36" rx="8" fill="#FFFBEB" stroke="#FDE68A" />
        <text x="272" y="152" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="11.5" fontWeight="700" fill="#B45309">L3: Broad dents/stains</text>
      </svg>
    );
  }

  if (step === 3) {
    return (
      <svg viewBox="0 0 360 220" width="100%" role="img" aria-label="Auto-muting volume knobs adapting to smooth metal versus bumpy texture">
        <rect x="20" y="24" width="146" height="150" rx="10" fill="#FFFFFF" stroke="#E2DFD7" />
        <text x="93" y="48" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="700" fill="#111827">Smooth Metal</text>
        <rect x="44" y="66" width="22" height="84" rx="4" fill="#F2F0EA" />
        <rect x="44" y="76" width="22" height="74" rx="4" fill="#1D4ED8" />
        <rect x="82" y="66" width="22" height="84" rx="4" fill="#F2F0EA" />
        <rect x="82" y="96" width="22" height="54" rx="4" fill="#059669" />
        <rect x="120" y="66" width="22" height="84" rx="4" fill="#F2F0EA" />
        <rect x="120" y="122" width="22" height="28" rx="4" fill="#D97706" />
        <text x="55" y="166" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">L1</text>
        <text x="93" y="166" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">L2</text>
        <text x="131" y="166" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">L3</text>

        <rect x="194" y="24" width="146" height="150" rx="10" fill="#FFFFFF" stroke="#E2DFD7" />
        <text x="267" y="48" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="700" fill="#111827">Rough Shell</text>
        <rect x="218" y="66" width="22" height="84" rx="4" fill="#F2F0EA" />
        <rect x="218" y="120" width="22" height="30" rx="4" fill="#1D4ED8" />
        <rect x="256" y="66" width="22" height="84" rx="4" fill="#F2F0EA" />
        <rect x="256" y="99" width="22" height="51" rx="4" fill="#059669" />
        <rect x="294" y="66" width="22" height="84" rx="4" fill="#F2F0EA" />
        <rect x="294" y="80" width="22" height="70" rx="4" fill="#D97706" />
        <text x="229" y="166" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">L1</text>
        <text x="267" y="166" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">L2</text>
        <text x="305" y="166" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">L3</text>

        <text x="180" y="198" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="600" fill="#4B5563">
          Noise-canceling weights learned from normal parts only
        </text>
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 360 220" width="100%" role="img" aria-label="Blurry patch heatmap sharpened into crisp defect contour">
      <rect x="14" y="24" width="136" height="148" rx="10" fill="#F2F0EA" stroke="#CBC6BA" />
      <circle cx="82" cy="98" r="38" fill="#DC2626" opacity="0.22" />
      <circle cx="82" cy="98" r="24" fill="#DC2626" opacity="0.32" />
      <line x1="60" y1="118" x2="106" y2="78" stroke="#111827" strokeWidth="1.5" strokeDasharray="3 3" opacity="0.55" />
      <text x="82" y="194" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="600" fill="#4B5563">
        Blurry coarse blob
      </text>

      <path d="M162 98 L198 98" stroke="#1D4ED8" strokeWidth="2.5" strokeLinecap="round" />
      <polygon points="196,92 208,98 196,104" fill="#1D4ED8" />

      <rect x="210" y="24" width="136" height="148" rx="10" fill="#FFFFFF" stroke="#1D4ED8" strokeWidth="1.5" />
      <path
        d="M254 119 L304 76"
        stroke="#FEE2E2"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <path
        d="M254 119 L304 76"
        stroke="#DC2626"
        strokeWidth="4"
        strokeLinecap="round"
      />
      <text x="278" y="194" textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="12" fontWeight="600" fill="#1E40AF">
        Crisp edge-traced mask
      </text>
    </svg>
  );
}

export function HowItWorks({ showMath }: HowItWorksProps) {
  const [activeStep, setActiveStep] = useState<number>(0);
  const [analogyKey, setAnalogyKey] = useState<'smooth' | 'carpet' | 'walnut'>('smooth');
  const [showAllBands, setShowAllBands] = useState(false);

  const stage = PIPELINE_STAGES[activeStep];

  const metalNut = ALL_GATE_WEIGHTS.find((c) => c.category === 'metal_nut');
  const carpet = ALL_GATE_WEIGHTS.find((c) => c.category === 'carpet');
  const hazelnut = ALL_GATE_WEIGHTS.find((c) => c.category === 'hazelnut');

  const analogyOptions: Record<
    'smooth' | 'carpet' | 'walnut',
    {
      label: string;
      profile: CategoryGateProfile | undefined;
      summary: string;
      l1Pct: number;
      l2Pct: number;
      l3Pct: number;
      hh1Pct: number;
    }
  > = {
    smooth: {
      label: 'Smooth Metal',
      profile: metalNut,
      summary: SURFACE_ANALOGY.smooth.summary,
      l1Pct: metalNut ? Number((metalNut.l1Sum * 100).toFixed(1)) : SURFACE_ANALOGY.smooth.l1Pct,
      l2Pct: metalNut ? Number((metalNut.l2Sum * 100).toFixed(1)) : SURFACE_ANALOGY.smooth.l2Pct,
      l3Pct: metalNut ? Number((metalNut.l3Sum * 100).toFixed(1)) : SURFACE_ANALOGY.smooth.l3Pct,
      hh1Pct: metalNut ? Number((metalNut.weights.HH1 * 100).toFixed(1)) : SURFACE_ANALOGY.smooth.hh1Pct,
    },
    carpet: {
      label: 'Rough Carpet',
      profile: carpet,
      summary:
        carpet?.takeaway ??
        'Woven loops create steady fiber chatter everywhere, so broad brightness drift (LL3) is muted to just 3.8% while tight cross-fiber breaks still stand out.',
      l1Pct: carpet ? Number((carpet.l1Sum * 100).toFixed(1)) : 43.0,
      l2Pct: carpet ? Number((carpet.l2Sum * 100).toFixed(1)) : 31.2,
      l3Pct: carpet ? Number((carpet.l3Sum * 100).toFixed(1)) : 25.8,
      hh1Pct: carpet ? Number((carpet.weights.HH1 * 100).toFixed(1)) : 21.3,
    },
    walnut: {
      label: 'Bumpy Hazelnut',
      profile: hazelnut,
      summary: SURFACE_ANALOGY.rough.summary,
      l1Pct: hazelnut ? Number((hazelnut.l1Sum * 100).toFixed(1)) : SURFACE_ANALOGY.rough.l1Pct,
      l2Pct: hazelnut ? Number((hazelnut.l2Sum * 100).toFixed(1)) : SURFACE_ANALOGY.rough.l2Pct,
      l3Pct: hazelnut ? Number((hazelnut.l3Sum * 100).toFixed(1)) : SURFACE_ANALOGY.rough.l3Pct,
      hh1Pct: hazelnut ? Number((hazelnut.weights.HH1 * 100).toFixed(1)) : SURFACE_ANALOGY.rough.hh1Pct,
    },
  };

  const activeAnalogy = analogyOptions[analogyKey];

  return (
    <section id="how-it-works" className="section section--alt">
      <div className="container">
        <div className="section-header">
          <h2 className="section-title">How SpecGate-AD works in four steps</h2>
          <p className="section-lead">
            {showMath
              ? 'Dual-domain inference pairs a frozen DINOv2 ViT semantic branch (original RGB) with a Retinex-normalized, unit-L1 Haar wavelet branch modulated by an unsupervised NSR Variance Gate.'
              : 'Walk through the four simple stages that turn one normal photo into a fast, glare-proof defect detector.'}
          </p>
        </div>

        <div className="stepper-rail" role="tablist" aria-label="Pipeline stages">
          {PIPELINE_STAGES.map((item, idx) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              id={`step-tab-${item.step}`}
              aria-selected={activeStep === idx}
              aria-controls={`step-panel-${item.step}`}
              className="stepper-tab"
              onClick={() => setActiveStep(idx)}
            >
              <span className="stepper-tab__num">Step {item.step} of 4</span>
              <span className="stepper-tab__title">
                {showMath ? item.researchTitle : item.plainTitle}
              </span>
            </button>
          ))}
        </div>

        <div
          id={`step-panel-${stage.step}`}
          role="tabpanel"
          aria-labelledby={`step-tab-${stage.step}`}
          className="stepper-panel"
        >
          <div>
            <h3 className="stepper-panel__title">
              {stage.step}. {showMath ? stage.researchTitle : stage.plainTitle}
            </h3>
            <p className="stepper-panel__body">
              {showMath ? stage.researchSummary : stage.plainSummary}
            </p>
            <p className="stepper-panel__analogy">
              <strong>Everyday analogy:</strong> {stage.analogy}
            </p>

            {showMath && (
              <div className="math-note">
                <span className="math-note__label">Mathematical formulation</span>
                <code className="math-formula">{stage.equation}</code>
                <div style={{ marginTop: '0.4rem', fontSize: '0.82rem', color: 'var(--muted)' }}>
                  <strong style={{ color: 'var(--ink)' }}>Defaults:</strong> {stage.keyParam}
                  {' · '}
                  <strong style={{ color: 'var(--ink)' }}>Output:</strong> {stage.outputShape}
                </div>
              </div>
            )}

            <div className="stepper-nav">
              <button
                type="button"
                className="btn btn--secondary"
                disabled={activeStep === 0}
                onClick={() => setActiveStep((prev) => Math.max(0, prev - 1))}
              >
                <ChevronLeft size={16} aria-hidden="true" />
                Previous
              </button>
              <button
                type="button"
                className="btn btn--primary"
                disabled={activeStep === PIPELINE_STAGES.length - 1}
                onClick={() => setActiveStep((prev) => Math.min(PIPELINE_STAGES.length - 1, prev + 1))}
              >
                Next step
                <ChevronRight size={16} aria-hidden="true" />
              </button>
            </div>
          </div>

          <div className="stepper-diagram">
            <StageDiagram step={stage.step} />
          </div>
        </div>

        <div className="analogy-compare" aria-label="Surface comparison analogy">
          <div className="analogy-compare__top">
            <h3 className="analogy-compare__title">
              <Sparkles size={17} style={{ display: 'inline', verticalAlign: '-3px', marginRight: '0.4rem', color: 'var(--cobalt)' }} aria-hidden="true" />
              Smooth Metal vs. Rough Carpet: watch the volume knobs adapt
            </h3>
            <div className="filter-row__group" role="group" aria-label="Choose example surface">
              {(['smooth', 'carpet', 'walnut'] as const).map((key) => (
                <button
                  key={key}
                  type="button"
                  className="pill"
                  aria-pressed={analogyKey === key}
                  onClick={() => setAnalogyKey(key)}
                >
                  {analogyOptions[key].label}
                </button>
              ))}
            </div>
          </div>

          <div className="analogy-compare__grid">
            <div className="knob-list">
              <div className="knob-row">
                <span className="knob-row__name">Level 1 · Tiny (2px)</span>
                <div className="knob-row__track">
                  <div className="knob-row__fill" style={{ width: `${Math.min(100, activeAnalogy.l1Pct * 1.6)}%`, background: BAND_COLORS.l1 }} />
                </div>
                <span className="knob-row__val">{activeAnalogy.l1Pct.toFixed(1)}%</span>
              </div>
              <div className="knob-row">
                <span className="knob-row__name">Level 2 · Medium</span>
                <div className="knob-row__track">
                  <div className="knob-row__fill" style={{ width: `${Math.min(100, activeAnalogy.l2Pct * 1.6)}%`, background: BAND_COLORS.l2 }} />
                </div>
                <span className="knob-row__val">{activeAnalogy.l2Pct.toFixed(1)}%</span>
              </div>
              <div className="knob-row">
                <span className="knob-row__name">Level 3 · Broad</span>
                <div className="knob-row__track">
                  <div className="knob-row__fill" style={{ width: `${Math.min(100, activeAnalogy.l3Pct * 1.6)}%`, background: BAND_COLORS.l3 }} />
                </div>
                <span className="knob-row__val">{activeAnalogy.l3Pct.toFixed(1)}%</span>
              </div>
              <div className="knob-row">
                <span className="knob-row__name">HH1 (Diag. Pinpoint)</span>
                <div className="knob-row__track">
                  <div className="knob-row__fill" style={{ width: `${Math.min(100, activeAnalogy.hh1Pct * 2.5)}%`, background: 'var(--vermilion)' }} />
                </div>
                <span className="knob-row__val">{activeAnalogy.hh1Pct.toFixed(1)}%</span>
              </div>
            </div>

            <div>
              <p style={{ margin: '0 0 0.65rem', fontWeight: 600, color: 'var(--ink)' }}>
                {activeAnalogy.profile
                  ? `Real Tesla T4 weights — ${activeAnalogy.profile.displayName} (${activeAnalogy.profile.dataset})`
                  : activeAnalogy.label}
              </p>
              <p style={{ margin: 0, color: 'var(--muted)', fontSize: '0.94rem' }}>
                {activeAnalogy.summary}
              </p>
              {activeAnalogy.profile && (
                <p style={{ margin: '0.55rem 0 0', fontSize: '0.84rem', color: 'var(--muted)' }}>
                  LL3 broad brightness weight:{' '}
                  <strong className="mono-num" style={{ color: 'var(--ink)' }}>
                    {(activeAnalogy.profile.weights.LL3 * 100).toFixed(1)}%
                  </strong>
                  {' · '}
                  Dominant band:{' '}
                  <strong className="mono-num" style={{ color: 'var(--cobalt-ink)' }}>
                    {activeAnalogy.profile.dominantSubband}
                  </strong>
                </p>
              )}
            </div>
          </div>
        </div>

        <div style={{ marginTop: '1.25rem' }}>
          <button
            type="button"
            className="pill"
            aria-expanded={showAllBands}
            onClick={() => setShowAllBands((prev) => !prev)}
          >
            <Layers size={14} aria-hidden="true" />
            {showAllBands ? 'Hide' : 'Explore'} all 10 wavelet detail bands
          </button>

          {showAllBands && (
            <div className="subband-legend" aria-label="Guide to the 10 wavelet sub-bands">
              {SUBBAND_EXPLANATIONS.map((band) => {
                const levelClass =
                  band.level === 1
                    ? 'pill--cobalt'
                    : band.level === 2
                      ? 'pill--emerald'
                      : 'pill--amber';
                return (
                  <div key={band.key} className="subband-legend__item">
                    <div className="subband-legend__head">
                      <span className="subband-legend__code">
                        {showMath ? band.key : band.shortFriendlyName}
                      </span>
                      <span className={`pill ${levelClass}`} style={{ padding: '0.15rem 0.5rem', fontSize: '0.7rem', cursor: 'default' }}>
                        L{band.level}
                      </span>
                    </div>
                    <p className="subband-legend__desc">
                      {showMath ? band.researchDescription : band.plainDescription}
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
