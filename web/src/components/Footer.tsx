import { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import { CSV_AUDIT_SUMMARY, FAQ_ITEMS } from '../data';

interface FooterProps {
  showMath: boolean;
}

export function FaqSection({ showMath }: FooterProps) {
  const [openId, setOpenId] = useState<string | null>(FAQ_ITEMS[0]?.id ?? null);

  return (
    <section id="faq" className="section section--alt">
      <div className="container">
        <div className="section-header">
          <h2 className="section-title">Questions &amp; viva answers</h2>
          <p className="section-lead">
            {showMath
              ? 'Direct technical answers covering architectural novelty, one-shot estimation, Retinex decoupling, strict metrics, single-config discipline, and documented limitations.'
              : 'Plain answers to the questions reviewers, engineers, and professors ask most.'}
          </p>
        </div>

        <div className="faq-list">
          {FAQ_ITEMS.map((item) => {
            const isOpen = openId === item.id;
            return (
              <div key={item.id} className="faq-item">
                <button
                  type="button"
                  className="faq-item__trigger"
                  aria-expanded={isOpen}
                  aria-controls={`faq-panel-${item.id}`}
                  onClick={() => setOpenId((prev) => (prev === item.id ? null : item.id))}
                >
                  <span>{item.question}</span>
                  <ChevronDown
                    size={18}
                    aria-hidden="true"
                    className={`faq-item__chevron ${isOpen ? 'faq-item__chevron--open' : ''}`}
                  />
                </button>
                {isOpen && (
                  <div id={`faq-panel-${item.id}`} className="faq-item__panel">
                    <p style={{ color: 'var(--ink)', fontWeight: 600, marginBottom: '0.45rem' }}>
                      {item.shortAnswer}
                    </p>
                    <p>{showMath ? item.researchAnswer : item.plainAnswer}</p>
                    <div style={{ marginTop: '0.65rem' }}>
                      <span className="pill pill--cobalt" style={{ cursor: 'default', fontSize: '0.76rem' }}>
                        {item.metricProof}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

export function Footer({ showMath }: FooterProps) {
  return (
    <footer className="site-footer">
      <div className="container">
        <div className="site-footer__grid">
          <div>
            <p className="site-footer__brand">SpecGate-AD</p>
            <p className="site-footer__note">
              {showMath
                ? 'Training-free few-shot industrial anomaly detection combining frozen DINOv2 semantics with Retinex-normalized unit-L1 Haar wavelets, dimensionless NSR Variance Gating, and edge-aware refinement.'
                : 'Spot tiny 2-pixel factory defects from just 1 normal photo—zero training, real-time speed, and resilient to glare and sensor noise.'}
            </p>
            <p className="site-footer__note" style={{ marginTop: '0.65rem', fontSize: '0.82rem' }}>
              Live browser playground runs a faithful pure-TypeScript engine locally on your device. Benchmark tables, gate weights, and 300 DPI figures come directly from {CSV_AUDIT_SUMMARY.totalFiles} verified Tesla T4 output files ({CSV_AUDIT_SUMMARY.totalRows.toLocaleString()} rows, {CSV_AUDIT_SUMMARY.nanCount} NaNs).
            </p>
          </div>

          <div>
            <h3 className="site-footer__col-title">Explore this site</h3>
            <ul className="site-footer__links">
              <li><a href="#try-it">Try It Live</a></li>
              <li><a href="#how-it-works">How It Works</a></li>
              <li><a href="#smart-gates">Smart Gates (22 Parts)</a></li>
              <li><a href="#results">Real Results &amp; Stress Tests</a></li>
              <li><a href="#figures">300 DPI Figures</a></li>
              <li><a href="#faq">Questions &amp; Viva Answers</a></li>
            </ul>
          </div>

          <div>
            <h3 className="site-footer__col-title">Project repository</h3>
            <ul className="site-footer__links">
              <li>
                <span style={{ color: 'var(--muted)' }}>
                  Paper report: <code className="mono-num">report/specgate_ad_ieee.pdf</code>
                </span>
              </li>
              <li>
                <span style={{ color: 'var(--muted)' }}>
                  Math notes: <code className="mono-num">docs/02_architecture_and_math.md</code>
                </span>
              </li>
              <li>
                <span style={{ color: 'var(--muted)' }}>
                  Full results: <code className="mono-num">docs/06_experimental_results.md</code>
                </span>
              </li>
              <li>
                <span style={{ color: 'var(--muted)' }}>
                  Engine glossary: <code className="mono-num">web/GLOSSARY.md</code>
                </span>
              </li>
              <li>
                <span style={{ color: 'var(--muted)' }}>
                  Architecture ADR: <code className="mono-num">web/docs/adr/001-client-side-specgate-engine.md</code>
                </span>
              </li>
              <li>
                <a href="#results">
                  Data sync: <code className="mono-num">web/scripts/sync-data.py</code>
                </a>
              </li>
            </ul>
          </div>
        </div>

        <div className="site-footer__bottom">
          <span>SpecGate-AD v0.3 · BCSE417P Research Project</span>
          <span>Strict light-mode Editorial Precision Lab · Zero server uploads</span>
        </div>
      </div>
    </footer>
  );
}
