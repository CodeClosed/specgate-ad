import { useMemo, useState } from 'react';
import {
  ALL_GATE_WEIGHTS,
  SUBBAND_EXPLANATIONS,
  SUBBAND_ORDER,
} from '../data';
import type { GateDatasetLabel, SurfaceArchetype } from '../data';

interface GateExplorerProps {
  showMath: boolean;
}

const ARCHETYPE_LABELS: Record<'all' | SurfaceArchetype, string> = {
  all: 'All surfaces',
  smooth: 'Smooth',
  textured: 'Textured',
  anisotropic: 'Anisotropic',
  organic: 'Organic',
};

const LEVEL_COLOR: Record<1 | 2 | 3, string> = {
  1: '#1D4ED8',
  2: '#059669',
  3: '#D97706',
};

export function GateExplorer({ showMath }: GateExplorerProps) {
  const [datasetFilter, setDatasetFilter] = useState<'all' | GateDatasetLabel>('all');
  const [archetypeFilter, setArchetypeFilter] = useState<'all' | SurfaceArchetype>('all');
  const [selectedId, setSelectedId] = useState<string>('mvtec:metal_nut');

  const subbandMetaMap = useMemo(() => {
    const map = new Map<string, (typeof SUBBAND_EXPLANATIONS)[number]>();
    for (const item of SUBBAND_EXPLANATIONS) {
      map.set(item.key, item);
    }
    return map;
  }, []);

  const filtered = useMemo(
    () =>
      ALL_GATE_WEIGHTS.filter((item) => {
        if (datasetFilter !== 'all' && item.dataset !== datasetFilter) return false;
        if (archetypeFilter !== 'all' && item.surfaceArchetype !== archetypeFilter) return false;
        return true;
      }),
    [datasetFilter, archetypeFilter]
  );

  const selected =
    filtered.find((item) => item.id === selectedId) ?? filtered[0] ?? ALL_GATE_WEIGHTS[0];

  // Shared 0–35% axis lets visitors immediately see HH1 drop 7x from pill (31.4%) to walnuts (4.2%)
  const barAxisMax = useMemo(() => {
    const maxVal = Math.max(...SUBBAND_ORDER.map((k) => selected.weights[k]));
    return Math.max(0.35, Math.ceil(maxVal * 20) / 20);
  }, [selected]);

  const l1Pct = selected.l1Sum * 100;
  const l2Pct = selected.l2Sum * 100;
  const l3Pct = selected.l3Sum * 100;

  return (
    <section id="smart-gates" className="section">
      <div className="container">
        <div className="section-header">
          <h2 className="section-title">Smart Gates across all 22 real factory parts</h2>
          <p className="section-lead">
            {showMath
              ? 'Exact learned NSR Variance-Gate distributions (K=5, seed 0) from Tesla T4 runs on all 15 MVTec AD and 7 MVTec AD 2 categories. Fixed 0–35% scale preserves cross-category contrast.'
              : 'Pick any real product below to see how SpecGate-AD automatically tuned its 10 detail volume knobs—without ever seeing a single broken photo.'}
          </p>
        </div>

        <div className="filter-row" aria-label="Filter categories">
          <div className="filter-row__group" role="group" aria-label="Filter by dataset">
            {(['all', 'MVTec AD', 'MVTec AD 2'] as const).map((ds) => {
              const count =
                ds === 'all'
                  ? ALL_GATE_WEIGHTS.length
                  : ALL_GATE_WEIGHTS.filter((c) => c.dataset === ds).length;
              return (
                <button
                  key={ds}
                  type="button"
                  className="pill"
                  aria-pressed={datasetFilter === ds}
                  onClick={() => setDatasetFilter(ds)}
                >
                  {ds === 'all' ? 'All datasets' : ds} ({count})
                </button>
              );
            })}
          </div>

          <span className="filter-row__sep" aria-hidden="true" />

          <div className="filter-row__group" role="group" aria-label="Filter by surface type">
            {(['all', 'smooth', 'textured', 'anisotropic', 'organic'] as const).map((arch) => (
              <button
                key={arch}
                type="button"
                className="pill"
                aria-pressed={archetypeFilter === arch}
                onClick={() => setArchetypeFilter(arch)}
              >
                {ARCHETYPE_LABELS[arch]}
              </button>
            ))}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="bench-card" style={{ textAlign: 'center' }}>
            <p style={{ margin: '0 0 0.75rem', color: 'var(--muted)' }}>
              No parts match that dataset and surface filter combination.
            </p>
            <button
              type="button"
              className="btn btn--secondary"
              onClick={() => {
                setDatasetFilter('all');
                setArchetypeFilter('all');
              }}
            >
              Reset filters
            </button>
          </div>
        ) : (
          <div className="gate-layout">
            <div className="gate-list" role="group" aria-label="Factory part categories">
              {filtered.map((item) => {
                const isSelected = item.id === selected.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={isSelected}
                    className="gate-item"
                    onClick={() => setSelectedId(item.id)}
                  >
                    <span className="gate-item__name">{item.displayName}</span>
                    <span className="gate-item__meta">
                      <span>{item.dataset === 'MVTec AD 2' ? 'AD 2' : 'MVTec'}</span>
                      <span className="mono-num">
                        {item.dominantSubband} {(item.weights[item.dominantSubband] * 100).toFixed(0)}%
                      </span>
                    </span>
                  </button>
                );
              })}
            </div>

            <article className="gate-detail" aria-live="polite">
              <div className="gate-detail__head">
                <div>
                  <h3 className="gate-detail__title">{selected.displayName}</h3>
                  <p style={{ margin: '0.2rem 0 0', fontSize: '0.86rem', color: 'var(--muted)' }}>
                    Real Tesla T4 weights (K=5, seed 0) · Scale 0%–{(barAxisMax * 100).toFixed(0)}%
                  </p>
                </div>
                <div className="gate-detail__badges">
                  <span className="pill pill--cobalt" style={{ cursor: 'default' }}>
                    {selected.dataset}
                  </span>
                  <span className="pill" style={{ cursor: 'default', textTransform: 'capitalize' }}>
                    {selected.surfaceArchetype}
                  </span>
                  <span className="pill pill--emerald" style={{ cursor: 'default' }}>
                    Top: <span className="mono-num">{selected.dominantSubband}</span>
                  </span>
                  <span className="pill pill--amber" style={{ cursor: 'default' }}>
                    Muted: <span className="mono-num">{selected.quietestSubband}</span>
                  </span>
                </div>
              </div>

              <p className="gate-detail__takeaway">{selected.takeaway}</p>

              <div className="level-split">
                <div className="level-split__bar" role="img" aria-label={`Level 1 ${l1Pct.toFixed(1)}%, Level 2 ${l2Pct.toFixed(1)}%, Level 3 ${l3Pct.toFixed(1)}%`}>
                  <div className="level-split__seg" style={{ width: `${l1Pct}%`, background: LEVEL_COLOR[1] }} />
                  <div className="level-split__seg" style={{ width: `${l2Pct}%`, background: LEVEL_COLOR[2] }} />
                  <div className="level-split__seg" style={{ width: `${l3Pct}%`, background: LEVEL_COLOR[3] }} />
                </div>
                <div className="level-split__legend">
                  <span>
                    <span className="level-split__dot" style={{ background: LEVEL_COLOR[1] }} />
                    Level 1 (2-px micro): <strong className="mono-num">{l1Pct.toFixed(1)}%</strong>
                  </span>
                  <span>
                    <span className="level-split__dot" style={{ background: LEVEL_COLOR[2] }} />
                    Level 2 (medium): <strong className="mono-num">{l2Pct.toFixed(1)}%</strong>
                  </span>
                  <span>
                    <span className="level-split__dot" style={{ background: LEVEL_COLOR[3] }} />
                    Level 3 (broad): <strong className="mono-num">{l3Pct.toFixed(1)}%</strong>
                  </span>
                </div>
              </div>

              <div className="band-bars" aria-label="10 wavelet sub-band weights">
                {SUBBAND_ORDER.map((bandKey) => {
                  const meta = subbandMetaMap.get(bandKey);
                  const w = selected.weights[bandKey];
                  const pct = w * 100;
                  const widthPct = Math.min(100, (w / barAxisMax) * 100);
                  const level = meta?.level ?? 1;
                  return (
                    <div key={bandKey} className="band-bar">
                      <div className="band-bar__label">
                        <span className="band-bar__name">
                          {showMath ? bandKey : meta?.shortFriendlyName ?? bandKey}
                        </span>
                        <span className="band-bar__code">
                          {showMath ? meta?.orientation + ' · L' + level : bandKey}
                        </span>
                      </div>
                      <div className="band-bar__track" title={`${bandKey}: ${pct.toFixed(2)}%`}>
                        <div
                          className="band-bar__fill"
                          style={{ width: `${widthPct}%`, background: LEVEL_COLOR[level] }}
                        />
                      </div>
                      <span className="band-bar__val">{pct.toFixed(1)}%</span>
                    </div>
                  );
                })}
              </div>

              {showMath && (
                <div className="math-note">
                  <span className="math-note__label">NSR Variance-Gate normalization</span>
                  <code className="math-formula">
                    rho_&#123;s,b&#125; = (mu + sigma_rob) / (S_&#123;s,b&#125; + 0.05), &nbsp;
                    g_&#123;s,b&#125; = softmax(-tau * rho_tilde_&#123;s,b&#125;), &nbsp; tau = 2.0
                  </code>
                  <div style={{ marginTop: '0.35rem', fontSize: '0.82rem', color: 'var(--muted)' }}>
                    Weights sum strictly to 1.000 across all 10 sub-bands. Lower internal residual variance relative to signal RMS raises a sub-band&apos;s trust weight automatically.
                  </div>
                </div>
              )}
            </article>
          </div>
        )}
      </div>
    </section>
  );
}
