import { useMemo, useState } from 'react';
import {
  ABLATION_MVTEC,
  CSV_AUDIT_SUMMARY,
  EFFICIENCY_RESULTS,
  HEADLINE_STATS,
  MVTEC_K5_CATEGORY_DELTAS,
  MVTEC_OVERALL,
  MVTECAD2_OVERALL,
  SENSITIVITY_SWEEPS,
  STRESS_TEST_RESULTS,
  VISA_K1_PCB_DELTAS,
  VISA_OVERALL,
} from '../data';
import type { CrossDatasetMethod, MetricTuple, MvtecMethod, StressConditionRow } from '../data';
import { V04_CLEAN_NOTE, V04_STRESS_COMPARISON } from '../data/v04Followup';

interface BenchmarkExplorerProps {
  showMath: boolean;
}

type BenchTabId = 'mvtec' | 'stress' | 'ablation' | 'cross' | 'efficiency';
type MetricKey = keyof MetricTuple;

const TABS: ReadonlyArray<{ id: BenchTabId; label: string }> = [
  { id: 'mvtec', label: 'MVTec AD' },
  { id: 'stress', label: '10-Condition Stress Test' },
  { id: 'ablation', label: 'V0→V5 Ablation' },
  { id: 'cross', label: 'VisA & MVTec AD 2' },
  { id: 'efficiency', label: 'Speed & Memory' },
];

const METHOD_COLOR: Record<MvtecMethod, string> = {
  PaDiM: '#94A3B8',
  PatchCore: '#64748B',
  AnomalyDINO: '#D97706',
  'NaiveWavelet-DINO': '#059669',
  'SpecGate-AD': '#1D4ED8',
};

const CROSS_METHODS: readonly CrossDatasetMethod[] = [
  'PatchCore',
  'AnomalyDINO',
  'NaiveWavelet-DINO',
  'SpecGate-AD',
];

const METRIC_LABELS: Record<MetricKey, string> = {
  aupro05: 'AUPRO@0.05',
  aupro30: 'AUPRO@0.30',
  iAuroc: 'I-AUROC',
  pAuroc: 'P-AUROC',
  boundaryF1: 'Boundary-F1',
};

function fmtSigned(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}`;
}

function HorizontalMetricBars({
  title,
  items,
  maxValue = 100,
}: {
  title: string;
  items: ReadonlyArray<{ label: string; value: number; color: string; highlight?: boolean }>;
  maxValue?: number;
}) {
  const rowH = 34;
  const topPad = 14;
  const labelW = 166;
  const barAreaW = 342;
  const rightPad = 64;
  const svgW = labelW + barAreaW + rightPad;
  const svgH = topPad + items.length * rowH + 22;

  return (
    <div className="chart-wrap">
      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        width="100%"
        style={{ maxWidth: '680px', display: 'block' }}
        role="img"
        aria-label={title}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const x = labelW + t * barAreaW;
          return (
            <g key={t}>
              <line x1={x} y1={topPad - 4} x2={x} y2={svgH - 20} stroke="#E2DFD7" strokeDasharray={t === 0 ? undefined : '3 3'} />
              <text
                x={x}
                y={svgH - 4}
                textAnchor="middle"
                fontFamily="JetBrains Mono, monospace"
                fontSize="10"
                fill="#4B5563"
              >
                {Math.round(t * maxValue)}
              </text>
            </g>
          );
        })}

        {items.map((item, idx) => {
          const y = topPad + idx * rowH;
          const w = Math.max(0, Math.min(barAreaW, (item.value / maxValue) * barAreaW));
          return (
            <g key={item.label}>
              <text
                x={labelW - 10}
                y={y + 15}
                textAnchor="end"
                fontFamily="Plus Jakarta Sans, sans-serif"
                fontSize="12"
                fontWeight={item.highlight ? '700' : '500'}
                fill={item.highlight ? '#111827' : '#4B5563'}
              >
                {item.label}
              </text>
              <rect x={labelW} y={y + 3} width={barAreaW} height={18} rx={4} fill="#F2F0EA" />
              <rect x={labelW} y={y + 3} width={w} height={18} rx={4} fill={item.color} />
              <text
                x={labelW + w + 8}
                y={y + 16}
                fontFamily="JetBrains Mono, monospace"
                fontSize="11.5"
                fontWeight={item.highlight ? '700' : '500'}
                fill={item.highlight ? '#1E40AF' : '#111827'}
              >
                {item.value.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function DeltaBarChart({
  rows,
  ariaLabel,
}: {
  rows: ReadonlyArray<{ label: string; delta: number }>;
  ariaLabel: string;
}) {
  const maxAbs = Math.max(1.5, ...rows.map((r) => Math.abs(r.delta)));
  const scaleMax = Math.ceil(maxAbs * 2) / 2;
  const rowH = 26;
  const labelW = 104;
  const halfW = 180;
  const rightPad = 56;
  const svgW = labelW + halfW * 2 + rightPad;
  const zeroX = labelW + halfW;
  const svgH = 20 + rows.length * rowH + 18;

  return (
    <div className="chart-wrap">
      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        width="100%"
        style={{ maxWidth: '640px', display: 'block' }}
        role="img"
        aria-label={ariaLabel}
      >
        <line x1={zeroX} y1={12} x2={zeroX} y2={svgH - 18} stroke="#111827" strokeWidth="1.2" />
        {[-scaleMax, -scaleMax / 2, 0, scaleMax / 2, scaleMax].map((tick) => {
          const x = zeroX + (tick / scaleMax) * halfW;
          return (
            <g key={tick}>
              {tick !== 0 && (
                <line x1={x} y1={12} x2={x} y2={svgH - 18} stroke="#E2DFD7" strokeDasharray="3 3" />
              )}
              <text x={x} y={svgH - 3} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#4B5563">
                {tick > 0 ? `+${tick.toFixed(1)}` : tick.toFixed(1)}
              </text>
            </g>
          );
        })}

        {rows.map((row, idx) => {
          const y = 16 + idx * rowH;
          const barW = (Math.abs(row.delta) / scaleMax) * halfW;
          const isPos = row.delta >= 0;
          const x = isPos ? zeroX : zeroX - barW;
          const color = isPos ? '#059669' : '#DC2626';
          return (
            <g key={row.label}>
              <text
                x={labelW - 8}
                y={y + 13}
                textAnchor="end"
                fontFamily="Plus Jakarta Sans, sans-serif"
                fontSize="11.5"
                fontWeight="600"
                fill="#111827"
              >
                {row.label}
              </text>
              <rect x={x} y={y + 2} width={Math.max(2, barW)} height={15} rx={3} fill={color} />
              <text
                x={isPos ? zeroX + barW + 6 : zeroX - barW - 6}
                y={y + 13}
                textAnchor={isPos ? 'start' : 'end'}
                fontFamily="JetBrains Mono, monospace"
                fontSize="10.5"
                fontWeight="600"
                fill={isPos ? '#047857' : '#B91C1C'}
              >
                {fmtSigned(row.delta)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function StressLineChart({
  rows,
  metric,
  title,
}: {
  rows: ReadonlyArray<StressConditionRow>;
  metric: MetricKey;
  title: string;
}) {
  const allVals = rows.flatMap((r) => CROSS_METHODS.map((m) => r.methods[m][metric]));
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const yMin = Math.max(0, Math.floor((rawMin - 4) / 10) * 10);
  const yMax = Math.min(100, Math.ceil((rawMax + 3) / 10) * 10);
  const span = Math.max(10, yMax - yMin);

  const svgW = 540;
  const svgH = 240;
  const padL = 44;
  const padR = 20;
  const padT = 18;
  const padB = 42;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const xPos = (i: number) =>
    rows.length === 1 ? padL + plotW / 2 : padL + (i / (rows.length - 1)) * plotW;
  const yPos = (val: number) => padT + (1 - (val - yMin) / span) * plotH;

  const yTicks = [yMin, yMin + span * 0.25, yMin + span * 0.5, yMin + span * 0.75, yMax];

  return (
    <div style={{ background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: '12px', padding: '0.85rem' }}>
      <p style={{ margin: '0 0 0.45rem', fontSize: '0.88rem', fontWeight: 700, color: 'var(--ink)' }}>
        {title}
      </p>
      <svg viewBox={`0 0 ${svgW} ${svgH}`} width="100%" role="img" aria-label={title}>
        {yTicks.map((t) => {
          const y = yPos(t);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={svgW - padR} y2={y} stroke="#E2DFD7" strokeDasharray="3 3" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="10" fill="#4B5563">
                {t.toFixed(0)}
              </text>
            </g>
          );
        })}

        {CROSS_METHODS.map((method) => {
          const pts = rows.map((r, i) => `${xPos(i).toFixed(1)},${yPos(r.methods[method][metric]).toFixed(1)}`).join(' ');
          const isOurs = method === 'SpecGate-AD';
          return (
            <g key={method}>
              <polyline
                fill="none"
                stroke={METHOD_COLOR[method]}
                strokeWidth={isOurs ? 3 : 2}
                strokeDasharray={method === 'NaiveWavelet-DINO' ? '5 3' : undefined}
                strokeLinejoin="round"
                strokeLinecap="round"
                points={pts}
              />
              {rows.map((r, i) => (
                <circle
                  key={`${method}-${r.condition}`}
                  cx={xPos(i)}
                  cy={yPos(r.methods[method][metric])}
                  r={isOurs ? 4.2 : 3}
                  fill={METHOD_COLOR[method]}
                  stroke="#FFFFFF"
                  strokeWidth="1.2"
                >
                  <title>{`${method} · ${r.label}: ${r.methods[method][metric].toFixed(2)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}

        {rows.map((r, i) => (
          <text
            key={r.condition}
            x={xPos(i)}
            y={svgH - 14}
            textAnchor="middle"
            fontFamily="Plus Jakarta Sans, sans-serif"
            fontSize="10.5"
            fontWeight="600"
            fill="#4B5563"
          >
            {r.label.replace('Illumination: ', '').replace('Gaussian ', '').replace('Salt & Pepper ', 'S&P ')}
          </text>
        ))}
      </svg>
    </div>
  );
}

function ParetoScatter() {
  const svgW = 640;
  const svgH = 310;
  const padL = 60;
  const padR = 40;
  const padT = 26;
  const padB = 48;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const xMin = 0;
  const xMax = 120;
  const yMin = 60;
  const yMax = 88;

  const xPos = (fps: number) => padL + ((fps - xMin) / (xMax - xMin)) * plotW;
  const yPos = (aupro: number) => padT + (1 - (aupro - yMin) / (yMax - yMin)) * plotH;

  const colorOf = (method: string) => {
    if (method.includes('ViT-S')) return '#1D4ED8';
    if (method.includes('ViT-B')) return '#059669';
    if (method === 'AnomalyDINO') return '#D97706';
    return '#64748B';
  };

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${svgW} ${svgH}`} width="100%" style={{ maxWidth: '680px', display: 'block' }} role="img" aria-label="Pareto frontier of FPS versus 4-category dev AUPRO@0.05">
        {[60, 65, 70, 75, 80, 85].map((v) => (
          <g key={v}>
            <line x1={padL} y1={yPos(v)} x2={svgW - padR} y2={yPos(v)} stroke="#E2DFD7" strokeDasharray="3 3" />
            <text x={padL - 8} y={yPos(v) + 4} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="10.5" fill="#4B5563">{v}</text>
          </g>
        ))}
        {[0, 25, 50, 75, 100].map((f) => (
          <g key={f}>
            <line x1={xPos(f)} y1={padT} x2={xPos(f)} y2={svgH - padB} stroke="#E2DFD7" strokeDasharray="3 3" />
            <text x={xPos(f)} y={svgH - padB + 18} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="10.5" fill="#4B5563">{f} FPS</text>
          </g>
        ))}
        <text x={15} y={padT + plotH / 2} transform={`rotate(-90 15 ${padT + plotH / 2})`} textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="11.5" fontWeight="600" fill="#4B5563">
          AUPRO@0.05 (4-cat dev, K=5)
        </text>
        <text x={padL + plotW / 2} y={svgH - 8} textAnchor="middle" fontFamily="Plus Jakarta Sans, sans-serif" fontSize="11.5" fontWeight="600" fill="#4B5563">
          Tesla T4 throughput (higher is faster)
        </text>

        {EFFICIENCY_RESULTS.map((row) => {
          const cx = xPos(row.fps);
          const cy = yPos(row.devAupro05);
          const r = 7 + row.memMb * 1.1;
          const color = colorOf(row.method);
          const isViTS = row.method.includes('ViT-S');
          const isViTB = row.method.includes('ViT-B');
          const isAd = row.method === 'AnomalyDINO';

          // Explicit collision-free callout positions with leader lines for clustered top points
          let textX = cx;
          let textY = cy - r - 24;
          let anchor: 'start' | 'middle' | 'end' = 'middle';
          let leader: { x1: number; y1: number; x2: number; y2: number } | null = null;

          if (isViTB) {
            textX = 162;
            textY = 48;
            anchor = 'end';
            leader = { x1: cx - 4, y1: cy - r - 2, x2: 152, y2: 67 };
          } else if (isViTS) {
            textX = 242;
            textY = 48;
            anchor = 'start';
            leader = { x1: cx + 4, y1: cy - r - 2, x2: 238, y2: 58 };
          } else if (isAd) {
            textX = 272;
            textY = 128;
            anchor = 'start';
            leader = { x1: cx + r + 2, y1: cy + 6, x2: 268, y2: 128 };
          } else {
            textX = cx;
            textY = cy - r - 24;
            anchor = 'middle';
          }

          return (
            <g key={row.method}>
              {leader && (
                <line
                  x1={leader.x1}
                  y1={leader.y1}
                  x2={leader.x2}
                  y2={leader.y2}
                  stroke={color}
                  strokeWidth="1.2"
                  strokeOpacity="0.65"
                />
              )}
              <circle cx={cx} cy={cy} r={r} fill={color} fillOpacity={0.2} stroke={color} strokeWidth={2.2} />
              <circle cx={cx} cy={cy} r={3.5} fill={color} />
              <text x={textX} y={textY} textAnchor={anchor} fontFamily="Plus Jakarta Sans, sans-serif" fontSize="11.2" fontWeight="700" fill="#111827">
                {row.method.replace('SpecGate-AD ', '')}
              </text>
              <text x={textX} y={textY + 14} textAnchor={anchor} fontFamily="JetBrains Mono, monospace" fontSize="10" fill="#4B5563">
                {row.devAupro05.toFixed(2)} · {row.memMb.toFixed(2)} MB
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function SensitivityChart({
  sweep,
  title,
  highlightValue,
}: {
  sweep: 'tau' | 'alpha';
  title: string;
  highlightValue: string;
}) {
  const rows = SENSITIVITY_SWEEPS.filter((r) => r.sweep === sweep && r.numericValue !== null);
  const svgW = 460;
  const svgH = 210;
  const padL = 46;
  const padR = 20;
  const padT = 18;
  const padB = 38;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const yMin = sweep === 'tau' ? 75 : 10;
  const yMax = sweep === 'tau' ? 82 : 85;
  const xPos = (i: number) => padL + (i / Math.max(1, rows.length - 1)) * plotW;
  const yPos = (v: number) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  const pts = rows.map((r, i) => `${xPos(i).toFixed(1)},${yPos(r.aupro05).toFixed(1)}`).join(' ');
  const ticks = sweep === 'tau' ? [76, 78, 80, 82] : [20, 40, 60, 80];

  return (
    <div style={{ background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: '12px', padding: '0.85rem' }}>
      <p style={{ margin: '0 0 0.45rem', fontSize: '0.88rem', fontWeight: 700, color: 'var(--ink)' }}>
        {title}
      </p>
      <svg viewBox={`0 0 ${svgW} ${svgH}`} width="100%" role="img" aria-label={title}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} y1={yPos(t)} x2={svgW - padR} y2={yPos(t)} stroke="#E2DFD7" strokeDasharray="3 3" />
            <text x={padL - 8} y={yPos(t) + 4} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="10" fill="#4B5563">{t}</text>
          </g>
        ))}
        <polyline fill="none" stroke="#1D4ED8" strokeWidth="2.6" points={pts} strokeLinejoin="round" />
        {rows.map((r, i) => {
          const isDefault = r.value === highlightValue;
          return (
            <g key={r.value}>
              <circle
                cx={xPos(i)}
                cy={yPos(r.aupro05)}
                r={isDefault ? 6 : 3.8}
                fill={isDefault ? '#DC2626' : '#1D4ED8'}
                stroke="#FFFFFF"
                strokeWidth="1.5"
              >
                <title>{`${sweep}=${r.value}: AUPRO@0.05 ${r.aupro05.toFixed(2)}, I-AUROC ${r.iAuroc.toFixed(2)}`}</title>
              </circle>
              <text x={xPos(i)} y={svgH - 12} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="10" fontWeight={isDefault ? '700' : '500'} fill={isDefault ? '#B91C1C' : '#4B5563'}>
                {r.value}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function BenchmarkExplorer({ showMath }: BenchmarkExplorerProps) {
  const [activeTab, setActiveTab] = useState<BenchTabId>('mvtec');
  const [shotK, setShotK] = useState<1 | 2 | 5>(5);
  const [stressMetric, setStressMetric] = useState<MetricKey>('aupro05');

  const mvtecRows = useMemo(() => MVTEC_OVERALL.filter((r) => r.k === shotK), [shotK]);
  const ablationRows = useMemo(() => ABLATION_MVTEC.filter((r) => r.k === shotK), [shotK]);

  const effectiveCrossK: 1 | 5 = shotK === 2 ? 5 : shotK;
  const visaRows = useMemo(
    () => VISA_OVERALL.filter((r) => r.k === effectiveCrossK),
    [effectiveCrossK]
  );
  const ad2Rows = useMemo(
    () => MVTECAD2_OVERALL.filter((r) => r.k === effectiveCrossK),
    [effectiveCrossK]
  );

  const cleanRow = STRESS_TEST_RESULTS.find((r) => r.condition === 'clean');
  const illumRows = useMemo(
    () => STRESS_TEST_RESULTS.filter((r) => r.group === 'clean' || r.group === 'illumination'),
    []
  );
  const gaussRows = useMemo(
    () => [
      ...(cleanRow ? [cleanRow] : []),
      ...STRESS_TEST_RESULTS.filter((r) => r.group === 'gaussian'),
    ],
    [cleanRow]
  );
  const spRows = useMemo(
    () => [
      ...(cleanRow ? [cleanRow] : []),
      ...STRESS_TEST_RESULTS.filter((r) => r.group === 'salt_pepper'),
    ],
    [cleanRow]
  );

  const showShotSwitcher = activeTab === 'mvtec' || activeTab === 'ablation' || activeTab === 'cross';

  return (
    <section id="results" className="section section--alt">
      <div className="container">
        <div className="section-header">
          <h2 className="section-title">Real benchmark results, zero guesswork</h2>
          <p className="section-lead">
            {showMath
              ? 'One frozen SpecGateConfig v0.3 evaluated across MVTec AD (15 cats, 3 seeds), VisA (12 cats), MVTec AD 2 (7 test_public cats), and a 10-condition corruption suite on Tesla T4. Every table pulls directly from outputs/*.csv.'
              : 'Every chart and number below comes straight from our real Tesla T4 GPU tests—using one single setting for every product, with zero per-part cheating.'}
          </p>
        </div>

        <div className="bench-toolbar">
          <div className="tabs-scroll" role="tablist" aria-label="Benchmark views">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={activeTab === tab.id}
                className="pill"
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {showShotSwitcher && (
            <div className="shot-switcher" role="group" aria-label="Number of normal reference photos (K)">
              {([1, 2, 5] as const).map((k) => {
                const disabled = activeTab === 'cross' && k === 2;
                return (
                  <button
                    key={k}
                    type="button"
                    className="shot-switcher__btn"
                    aria-pressed={activeTab === 'cross' ? effectiveCrossK === k : shotK === k}
                    disabled={disabled}
                    style={disabled ? { opacity: 0.4, cursor: 'not-allowed' } : undefined}
                    onClick={() => setShotK(k)}
                    title={disabled ? 'VisA and MVTec AD 2 were evaluated at K=1 and K=5' : `Show K=${k} normal photos`}
                  >
                    K={k}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {activeTab === 'mvtec' && (
          <>
            <div className="bench-card">
              <div className="bench-card__head">
                <div>
                  <h3 className="bench-card__title">
                    MVTec AD overall comparison ({shotK}-shot, 15 categories × 3 seeds)
                  </h3>
                  <p className="bench-card__subtitle">
                    {showMath
                      ? 'Strict localization AUPRO@0.05 ranks SpecGate-AD #1 across all 3 shot budgets and all 5 metrics (15/15 sweep).'
                      : 'Higher is better. SpecGate-AD beats every competing baseline across all 15 headline numbers.'}
                  </p>
                </div>
                <span className="pill pill--emerald" style={{ cursor: 'default' }}>
                  {HEADLINE_STATS.mvtecSweepWins}/{HEADLINE_STATS.mvtecSweepTotal} #1 Sweep
                </span>
              </div>

              <div className="bench-grid-2" style={{ marginTop: 0, marginBottom: '1.25rem' }}>
                <div>
                  <p style={{ margin: '0 0 0.45rem', fontSize: '0.88rem', fontWeight: 700 }}>
                    Strict Localization (AUPRO@0.05) — K={shotK}
                  </p>
                  <HorizontalMetricBars
                    title={`MVTec AD AUPRO@0.05 at K=${shotK}`}
                    items={mvtecRows.map((r) => ({
                      label: r.method,
                      value: r.aupro05,
                      color: METHOD_COLOR[r.method],
                      highlight: r.method === 'SpecGate-AD',
                    }))}
                  />
                </div>
                <div>
                  <p style={{ margin: '0 0 0.45rem', fontSize: '0.88rem', fontWeight: 700 }}>
                    Image Detection (I-AUROC) — K={shotK}
                  </p>
                  <HorizontalMetricBars
                    title={`MVTec AD I-AUROC at K=${shotK}`}
                    items={mvtecRows.map((r) => ({
                      label: r.method,
                      value: r.iAuroc,
                      color: METHOD_COLOR[r.method],
                      highlight: r.method === 'SpecGate-AD',
                    }))}
                  />
                </div>
              </div>

              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th className="num">I-AUROC</th>
                      <th className="num">P-AUROC</th>
                      <th className="num">AUPRO@0.30</th>
                      <th className="num">AUPRO@0.05</th>
                      <th className="num">Boundary-F1</th>
                      <th className="num">Memory (MB)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mvtecRows.map((r) => (
                      <tr key={r.method} className={r.method === 'SpecGate-AD' ? 'is-highlight' : undefined}>
                        <td>{r.method}</td>
                        <td className="num">{r.iAuroc.toFixed(2)}</td>
                        <td className="num">{r.pAuroc.toFixed(2)}</td>
                        <td className="num">{r.aupro30.toFixed(2)}</td>
                        <td className="num">{r.aupro05.toFixed(2)}</td>
                        <td className="num">{r.boundaryF1.toFixed(2)}</td>
                        <td className="num">{r.memMb.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bench-card">
              <div className="bench-card__head">
                <div>
                  <h3 className="bench-card__title">
                    All 15 MVTec AD parts: SpecGate-AD vs. AnomalyDINO (K=5 AUPRO@0.05 gain)
                  </h3>
                  <p className="bench-card__subtitle">
                    Wins on {HEADLINE_STATS.mvtecK5CategoryWins}/{HEADLINE_STATS.mvtecK5CategoryTotal} individual categories — even when AnomalyDINO is already strong.
                  </p>
                </div>
              </div>

              <DeltaBarChart
                ariaLabel="MVTec AD K=5 per-category AUPRO@0.05 delta versus AnomalyDINO"
                rows={MVTEC_K5_CATEGORY_DELTAS.map((d) => ({
                  label: d.displayName,
                  delta: d.deltaAupro05,
                }))}
              />

              <div className="table-scroll" style={{ marginTop: '1rem' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Category</th>
                      <th className="num">SpecGate AUPRO@0.05</th>
                      <th className="num">AnomalyDINO AUPRO@0.05</th>
                      <th className="num">Delta</th>
                      <th className="num">SpecGate BF1</th>
                      <th className="num">BF1 Delta</th>
                    </tr>
                  </thead>
                  <tbody>
                    {MVTEC_K5_CATEGORY_DELTAS.map((d) => (
                      <tr key={d.category}>
                        <td><strong>{d.displayName}</strong></td>
                        <td className="num">{d.specGate.aupro05.toFixed(2)}</td>
                        <td className="num">{d.anomalyDino.aupro05.toFixed(2)}</td>
                        <td className={`num ${d.deltaAupro05 >= 0 ? 'delta-pos' : 'delta-neg'}`}>
                          {fmtSigned(d.deltaAupro05)}
                        </td>
                        <td className="num">{d.specGate.boundaryF1.toFixed(2)}</td>
                        <td className={`num ${d.deltaBoundaryF1 >= 0 ? 'delta-pos' : 'delta-neg'}`}>
                          {fmtSigned(d.deltaBoundaryF1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {activeTab === 'stress' && (
          <div className="bench-card">
            <div className="bench-card__head">
              <div>
                <h3 className="bench-card__title">
                  10-Condition Stress Test (8 MVTec AD parts, K=5)
                </h3>
                <p className="bench-card__subtitle">
                  #1 on {HEADLINE_STATS.stressAupro05Wins}/{HEADLINE_STATS.stressConditionTotal} conditions for AUPRO@0.05 ({HEADLINE_STATS.stressBf1WinsOrTies}/{HEADLINE_STATS.stressConditionTotal} wins or ties on Boundary-F1). Biggest jump: harsh glare ({fmtSigned(HEADLINE_STATS.glareGainVsAnomalyDino)} vs. AnomalyDINO, {fmtSigned(HEADLINE_STATS.glareGainVsPatchCore)} vs. PatchCore).
                </p>
              </div>
              <div className="filter-row__group" role="group" aria-label="Stress test metric">
                {(['aupro05', 'iAuroc', 'boundaryF1'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className="pill"
                    aria-pressed={stressMetric === m}
                    onClick={() => setStressMetric(m)}
                  >
                    {METRIC_LABELS[m]}
                  </button>
                ))}
              </div>
            </div>

            <div className="chart-legend" aria-label="Method color legend">
              {CROSS_METHODS.map((m) => (
                <span key={m} className="chart-legend__item">
                  <span className="chart-legend__swatch" style={{ background: METHOD_COLOR[m] }} />
                  {m}
                </span>
              ))}
            </div>

            <div className="bench-grid-2" style={{ marginTop: 0 }}>
              <StressLineChart
                rows={illumRows}
                metric={stressMetric}
                title={`Lighting shifts — ${METRIC_LABELS[stressMetric]}`}
              />
              <StressLineChart
                rows={gaussRows}
                metric={stressMetric}
                title={`Camera grain (Gaussian σ) — ${METRIC_LABELS[stressMetric]}`}
              />
            </div>
            <div style={{ marginTop: '1.15rem', maxWidth: '620px' }}>
              <StressLineChart
                rows={spRows}
                metric={stressMetric}
                title={`Dead pixels (Salt & Pepper) — ${METRIC_LABELS[stressMetric]}`}
              />
            </div>

            <div className="table-scroll" style={{ marginTop: '1.25rem' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th className="num">PatchCore</th>
                    <th className="num">AnomalyDINO</th>
                    <th className="num">NaiveWavelet</th>
                    <th className="num">SpecGate-AD</th>
                    <th className="num">vs. AD</th>
                    <th className="num">vs. PC</th>
                  </tr>
                </thead>
                <tbody>
                  {STRESS_TEST_RESULTS.map((r) => (
                    <tr key={r.condition} className={r.condition === 'illum_glare' ? 'is-highlight' : undefined}>
                      <td><strong>{r.label}</strong></td>
                      <td className="num">{r.methods.PatchCore[stressMetric].toFixed(2)}</td>
                      <td className="num">{r.methods.AnomalyDINO[stressMetric].toFixed(2)}</td>
                      <td className="num">{r.methods['NaiveWavelet-DINO'][stressMetric].toFixed(2)}</td>
                      <td className="num" style={{ color: 'var(--cobalt-ink)', fontWeight: 700 }}>
                        {r.methods['SpecGate-AD'][stressMetric].toFixed(2)}
                      </td>
                      <td className={`num ${r.methods['SpecGate-AD'][stressMetric] >= r.methods.AnomalyDINO[stressMetric] ? 'delta-pos' : 'delta-neg'}`}>
                        {fmtSigned(r.methods['SpecGate-AD'][stressMetric] - r.methods.AnomalyDINO[stressMetric])}
                      </td>
                      <td className={`num ${r.methods['SpecGate-AD'][stressMetric] >= r.methods.PatchCore[stressMetric] ? 'delta-pos' : 'delta-neg'}`}>
                        {fmtSigned(r.methods['SpecGate-AD'][stressMetric] - r.methods.PatchCore[stressMetric])}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ marginTop: '1.75rem', paddingTop: '1.35rem', borderTop: '1px solid var(--border)' }}>
              <div className="bench-card__head" style={{ marginBottom: '0.9rem' }}>
                <div>
                  <h3 className="bench-card__title" style={{ fontSize: '1.05rem' }}>
                    Opt-In v0.4 Stress-Recovery Follow-Up (Colab Pro L4)
                  </h3>
                  <p className="bench-card__sub">
                    {showMath
                      ? 'SpecGateConfig.v04() (frozen v0.3 defaults preserved) adds selective 3×3 rail-impulse denoising, monotonic gamma tone alignment, and test-time HH1-MAD gate damping. Head-to-head across 8 MVTec AD categories, K=5, seed 0.'
                      : 'Optional v0.4 guards kick in only on visibly noisy or dim photos—recovering nearly all dead-pixel loss with zero clean accuracy drop.'}
                  </p>
                </div>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Condition</th>
                      <th className="num">AUPRO@0.05 v0.3</th>
                      <th className="num">v0.4</th>
                      <th className="num">Δ PRO.05</th>
                      <th className="num">I-AUROC v0.3</th>
                      <th className="num">v0.4</th>
                      <th className="num">Δ I-AUROC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {V04_STRESS_COMPARISON.map((r) => {
                      const dPro = r.pro05V04 - r.pro05V03;
                      const dIau = r.iAurocV04 - r.iAurocV03;
                      return (
                        <tr key={r.condition} className={r.highlight ? 'is-highlight' : undefined}>
                          <td><strong>{r.label}</strong></td>
                          <td className="num">{r.pro05V03.toFixed(2)}</td>
                          <td className="num" style={{ color: 'var(--cobalt-ink)', fontWeight: 700 }}>
                            {r.pro05V04.toFixed(2)}
                          </td>
                          <td className={`num ${dPro >= 0 ? 'delta-pos' : 'delta-neg'}`}>
                            {fmtSigned(dPro)}
                          </td>
                          <td className="num">{r.iAurocV03.toFixed(2)}</td>
                          <td className="num" style={{ color: 'var(--cobalt-ink)', fontWeight: 700 }}>
                            {r.iAurocV04.toFixed(2)}
                          </td>
                          <td className={`num ${dIau >= 0 ? 'delta-pos' : 'delta-neg'}`}>
                            {fmtSigned(dIau)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="bench-card__sub" style={{ marginTop: '0.65rem', fontSize: '0.8rem' }}>
                {V04_CLEAN_NOTE}
              </p>
            </div>
          </div>
        )}

        {activeTab === 'ablation' && (
          <div className="bench-card">
            <div className="bench-card__head">
              <div>
                <h3 className="bench-card__title">
                  Progressive Ablation V0 → V5 ({shotK}-shot, 15 MVTec AD parts × 3 seeds)
                </h3>
                <p className="bench-card__subtitle">
                  {showMath
                    ? 'Isolates each contribution sequentially from frozen AnomalyDINO baseline (V0) through full SpecGate-AD v0.3 (V5).'
                    : 'Watch what happens when we add each piece one at a time—from the basic baseline (V0) up to full SpecGate-AD (V5).'}
                </p>
              </div>
            </div>

            <div className="bench-grid-2" style={{ marginTop: 0, marginBottom: '1.25rem' }}>
              <div>
                <p style={{ margin: '0 0 0.45rem', fontSize: '0.88rem', fontWeight: 700 }}>
                  AUPRO@0.05 Progression — K={shotK}
                </p>
                <HorizontalMetricBars
                  title={`Ablation AUPRO@0.05 at K=${shotK}`}
                  maxValue={100}
                  items={ablationRows.map((r) => {
                    const cleanShort = r.shortLabel.replace(new RegExp(`^${r.variantId}\\s*[:\\-–—]?\\s*`, 'i'), '');
                    return {
                      label: `${r.variantId}: ${cleanShort}`,
                      value: r.aupro05,
                      color: r.variantId === 'V5' ? '#1D4ED8' : r.variantId === 'V0' ? '#94A3B8' : '#059669',
                      highlight: r.variantId === 'V5',
                    };
                  })}
                />
              </div>
              <div>
                <p style={{ margin: '0 0 0.45rem', fontSize: '0.88rem', fontWeight: 700 }}>
                  Contour Sharpness (Boundary-F1) — K={shotK}
                </p>
                <HorizontalMetricBars
                  title={`Ablation Boundary-F1 at K=${shotK}`}
                  maxValue={40}
                  items={ablationRows.map((r) => {
                    const cleanShort = r.shortLabel.replace(new RegExp(`^${r.variantId}\\s*[:\\-–—]?\\s*`, 'i'), '');
                    return {
                      label: `${r.variantId}: ${cleanShort}`,
                      value: r.boundaryF1,
                      color: r.variantId === 'V5' ? '#1D4ED8' : r.variantId === 'V0' ? '#94A3B8' : '#D97706',
                      highlight: r.variantId === 'V5',
                    };
                  })}
                />
              </div>
            </div>

            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>What changed</th>
                    <th className="num">I-AUROC</th>
                    <th className="num">AUPRO@0.05</th>
                    <th className="num">Boundary-F1</th>
                    <th className="num">Mem (MB)</th>
                  </tr>
                </thead>
                <tbody>
                  {ablationRows.map((r) => (
                    <tr key={r.variantId} className={r.variantId === 'V5' ? 'is-highlight' : undefined}>
                      <td className="mono-num"><strong>{r.variantId}</strong></td>
                      <td style={{ whiteSpace: 'normal', minWidth: '220px' }}>
                        <strong>{r.shortLabel}</strong>
                        <div style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                          {showMath ? r.label : r.plainNote}
                        </div>
                      </td>
                      <td className="num">{r.iAuroc.toFixed(2)}</td>
                      <td className="num">{r.aupro05.toFixed(2)}</td>
                      <td className="num">{r.boundaryF1.toFixed(2)}</td>
                      <td className="num">{r.memMb.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {activeTab === 'cross' && (
          <>
            <div className="bench-grid-2" style={{ marginTop: 0 }}>
              <div className="bench-card">
                <div className="bench-card__head">
                  <div>
                    <h3 className="bench-card__title">VisA (12 categories, K={effectiveCrossK})</h3>
                    <p className="bench-card__subtitle">
                      Tiny PCBs, capsules, and natural food parts.
                    </p>
                  </div>
                </div>
                <HorizontalMetricBars
                  title={`VisA AUPRO@0.05 at K=${effectiveCrossK}`}
                  maxValue={80}
                  items={visaRows.map((r) => ({
                    label: r.method,
                    value: r.aupro05,
                    color: METHOD_COLOR[r.method],
                    highlight: r.method === 'SpecGate-AD',
                  }))}
                />
                <div className="table-scroll" style={{ marginTop: '0.9rem' }}>
                  <table className="data-table" style={{ minWidth: '420px' }}>
                    <thead>
                      <tr>
                        <th>Method</th>
                        <th className="num">I-AUROC</th>
                        <th className="num">AUPRO@0.05</th>
                        <th className="num">BF1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visaRows.map((r) => (
                        <tr key={r.method} className={r.method === 'SpecGate-AD' ? 'is-highlight' : undefined}>
                          <td>{r.method}</td>
                          <td className="num">{r.iAuroc.toFixed(2)}</td>
                          <td className="num">{r.aupro05.toFixed(2)}</td>
                          <td className="num">{r.boundaryF1.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="bench-card">
                <div className="bench-card__head">
                  <div>
                    <h3 className="bench-card__title">MVTec AD 2 (7 categories, K={effectiveCrossK})</h3>
                    <p className="bench-card__subtitle">
                      Next-gen real-world lighting, reflections &amp; translucent parts.
                    </p>
                  </div>
                </div>
                <HorizontalMetricBars
                  title={`MVTec AD 2 AUPRO@0.05 at K=${effectiveCrossK}`}
                  maxValue={60}
                  items={ad2Rows.map((r) => ({
                    label: r.method,
                    value: r.aupro05,
                    color: METHOD_COLOR[r.method],
                    highlight: r.method === 'SpecGate-AD',
                  }))}
                />
                <div className="table-scroll" style={{ marginTop: '0.9rem' }}>
                  <table className="data-table" style={{ minWidth: '420px' }}>
                    <thead>
                      <tr>
                        <th>Method</th>
                        <th className="num">I-AUROC</th>
                        <th className="num">AUPRO@0.05</th>
                        <th className="num">BF1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ad2Rows.map((r) => (
                        <tr key={r.method} className={r.method === 'SpecGate-AD' ? 'is-highlight' : undefined}>
                          <td>{r.method}</td>
                          <td className="num">{r.iAuroc.toFixed(2)}</td>
                          <td className="num">{r.aupro05.toFixed(2)}</td>
                          <td className="num">{r.boundaryF1.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p style={{ margin: '0.75rem 0 0', fontSize: '0.82rem', color: 'var(--muted)' }}>
                  Honest note: SpecGate-AD wins official strict AUPRO@0.05 at both K=1 and K=5; on soft translucent parts at K=5, smoother NaiveWavelet-DINO slightly edges 2-px Boundary-F1 (16.02 vs. 15.03).
                </p>
              </div>
            </div>

            <div className="bench-card" style={{ marginTop: '1.15rem' }}>
              <div className="bench-card__head">
                <div>
                  <h3 className="bench-card__title">
                    VisA K=1 PCB micro-defect deltas (SpecGate-AD vs. AnomalyDINO)
                  </h3>
                  <p className="bench-card__subtitle">
                    Sub-patch circuit board breaks show where high-resolution wavelets shine with just 1 normal photo.
                  </p>
                </div>
              </div>
              <DeltaBarChart
                ariaLabel="VisA K=1 PCB AUPRO@0.05 gain versus AnomalyDINO"
                rows={VISA_K1_PCB_DELTAS.map((r) => ({
                  label: r.category.toUpperCase(),
                  delta: r.deltaAupro05,
                }))}
              />
            </div>
          </>
        )}

        {activeTab === 'efficiency' && (
          <>
            <div className="bench-card">
              <div className="kpi-row">
                <div className="kpi-tile">
                  <div className="kpi-tile__val">{HEADLINE_STATS.vitSFps} FPS</div>
                  <div className="kpi-tile__label">ViT-S/14 real-time speed (Tesla T4)</div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-tile__val">{HEADLINE_STATS.vitSMemMb} MB</div>
                  <div className="kpi-tile__label">ViT-S/14 memory bank (K=5)</div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-tile__val">{HEADLINE_STATS.vitSLatencyMs} ms</div>
                  <div className="kpi-tile__label">Per-image latency (ViT-S/14)</div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-tile__val">{HEADLINE_STATS.padimMemoryRatioK5}× smaller</div>
                  <div className="kpi-tile__label">ViT-B/14 (8.09 MB) vs. PaDiM (257 MB)</div>
                </div>
              </div>

              <div className="bench-card__head">
                <div>
                  <h3 className="bench-card__title">Speed, Memory &amp; Accuracy (apples-to-apples 4-cat dev)</h3>
                  <p className="bench-card__subtitle">
                    Same 4 categories ({CSV_AUDIT_SUMMARY.devSubsetCategories.join(', ')}), K=5, seed 0 — paired with warmed Tesla T4 runtime benchmarks.
                  </p>
                </div>
              </div>

              <ParetoScatter />

              <div className="table-scroll" style={{ marginTop: '1rem' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th className="num">Latency (ms)</th>
                      <th className="num">FPS</th>
                      <th className="num">Memory (MB)</th>
                      <th className="num">Dev AUPRO@0.05</th>
                      <th className="num">Dev I-AUROC</th>
                      <th className="num">Dev BF1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {EFFICIENCY_RESULTS.map((r) => (
                      <tr key={r.method} className={r.method.includes('SpecGate-AD') ? 'is-highlight' : undefined}>
                        <td>{r.method}</td>
                        <td className="num">{r.latencyMs.toFixed(2)}</td>
                        <td className="num">{r.fps.toFixed(1)}</td>
                        <td className="num">{r.memMb.toFixed(2)}</td>
                        <td className="num">{r.devAupro05.toFixed(2)}</td>
                        <td className="num">{r.devIAuroc.toFixed(2)}</td>
                        <td className="num">{r.devBoundaryF1.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bench-card">
              <div className="bench-card__head">
                <div>
                  <h3 className="bench-card__title">Robustness to hyperparameter choices (red dot = frozen default)</h3>
                  <p className="bench-card__subtitle">
                    Accuracy stays flat across wide changes in gate sharpness (τ) and fusion balance (α &ge; 0.3), proving zero brittle tuning.
                  </p>
                </div>
              </div>
              <div className="bench-grid-2" style={{ marginTop: 0 }}>
                <SensitivityChart
                  sweep="tau"
                  title="Gate sharpness sweep (τ) — AUPRO@0.05"
                  highlightValue="2.0"
                />
                <SensitivityChart
                  sweep="alpha"
                  title="Semantic vs. spectral fusion (α) — AUPRO@0.05"
                  highlightValue="0.75"
                />
              </div>
            </div>
          </>
        )}

        <p style={{ marginTop: '1rem', fontSize: '0.8rem', color: 'var(--muted)', textAlign: 'right' }}>
          Source audit: <span className="mono-num">{CSV_AUDIT_SUMMARY.totalFiles}</span> verified files ·{' '}
          <span className="mono-num">{CSV_AUDIT_SUMMARY.totalRows.toLocaleString()}</span> records ·{' '}
          <span className="mono-num">{CSV_AUDIT_SUMMARY.nanCount}</span> NaNs
        </p>
      </div>
    </section>
  );
}
