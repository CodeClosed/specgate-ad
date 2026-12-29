import { ArrowDownRight, Play, ShieldCheck } from 'lucide-react';

interface HeroProps {
  showMath: boolean;
}

const PROOF_ITEMS = [
  {
    value: '15/15 #1 on MVTec AD',
    label: 'Top mean AUPRO@0.05 across every category',
  },
  {
    value: '10/10 Stress-Test Wins',
    label: 'Lighting shifts, glare, Gaussian & dead pixels',
  },
  {
    value: '32.5 FPS · 4.34 MB',
    label: 'Real-time Tesla T4 speed, tiny memory footprint',
  },
  {
    value: 'Zero Training Needed',
    label: 'Works straight from 1 to 5 normal photos',
  },
];

export function Hero({ showMath }: HeroProps) {
  return (
    <section id="top" className="hero">
      <div className="container">
        <div className="hero__grid">
          <div>
            <h1 className="hero__headline">
              Spot tiny 2-pixel defects from just 1 normal photo.
            </h1>
            <p className="hero__lead">
              {showMath
                ? 'SpecGate-AD fuses a frozen DINOv2 semantic stream with a Retinex-normalized, unit-L1 3-level Haar wavelet stream modulated by an unsupervised NSR Variance Gate and edge-aware guided refinement.'
                : 'Factory cameras often miss hairline cracks or mistake harsh glare for damage. SpecGate-AD learns what normal looks like in one snapshot, cancels normal texture automatically, and traces crisp defect edges with zero training.'}
            </p>
            <div className="hero__ctas">
              <a href="#try-it" className="btn btn--primary">
                <Play size={16} strokeWidth={2.2} aria-hidden="true" />
                Try It Live
              </a>
              <a href="#how-it-works" className="btn btn--secondary">
                See How It Works
                <ArrowDownRight size={17} strokeWidth={2.2} aria-hidden="true" />
              </a>
            </div>
          </div>

          <figure
            className="hero__visual"
            aria-label="Schematic of SpecGate-AD catching a hairline crack despite uneven lighting"
          >
            <div className="hero__plate-head">
              <span>How one inspection works</span>
              <span className="pill pill--emerald">
                <ShieldCheck size={13} strokeWidth={2.3} aria-hidden="true" />
                Schematic
              </span>
            </div>

            <div className="hero__plate-stage">
              <div className="hero__plate-cell">
                <svg viewBox="0 0 120 120" role="img" aria-label="Part under uneven shadow with hairline crack">
                  <defs>
                    <linearGradient id="heroShadow" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0%" stopColor="#E5E7EB" />
                      <stop offset="55%" stopColor="#D1D5DB" />
                      <stop offset="100%" stopColor="#9CA3AF" />
                    </linearGradient>
                  </defs>
                  <rect width="120" height="120" rx="10" fill="url(#heroShadow)" />
                  <circle cx="60" cy="60" r="40" fill="#CBD5E1" stroke="#64748B" strokeWidth="2.5" />
                  <circle cx="60" cy="60" r="16" fill="#F8F7F4" stroke="#64748B" strokeWidth="2" />
                  <line x1="76" y1="42" x2="94" y2="52" stroke="#1E293B" strokeWidth="1.6" strokeLinecap="round" />
                  <path d="M16 14 L52 14" stroke="#FFFFFF" strokeWidth="5" strokeOpacity="0.45" strokeLinecap="round" />
                </svg>
                <span className="hero__plate-cap">1. Test Photo</span>
                <span className="hero__plate-sub">Shadow + crack</span>
              </div>

              <div className="hero__plate-cell">
                <svg viewBox="0 0 120 120" role="img" aria-label="Wavelet sub-band grid isolating high-frequency crack">
                  <rect width="120" height="120" rx="10" fill="#F2F0EA" />
                  <rect x="8" y="8" width="50" height="50" rx="4" fill="#E2DFD7" stroke="#CBC6BA" />
                  <rect x="62" y="8" width="50" height="50" rx="4" fill="#DBEAFE" stroke="#93C5FD" />
                  <rect x="8" y="62" width="50" height="50" rx="4" fill="#E2DFD7" stroke="#CBC6BA" />
                  <rect x="62" y="62" width="50" height="50" rx="4" fill="#EFF6FF" stroke="#1D4ED8" strokeWidth="1.5" />
                  <text x="33" y="36" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fill="#4B5563">LL</text>
                  <text x="87" y="36" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fill="#1E40AF">HL</text>
                  <text x="33" y="90" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fill="#4B5563">LH</text>
                  <text x="87" y="90" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="11" fontWeight="700" fill="#1D4ED8">HH</text>
                  <line x1="74" y1="22" x2="96" y2="30" stroke="#1D4ED8" strokeWidth="2" strokeLinecap="round" opacity="0.65" />
                  <line x1="75" y1="74" x2="99" y2="85" stroke="#DC2626" strokeWidth="2.4" strokeLinecap="round" />
                </svg>
                <span className="hero__plate-cap">2. Smart Gate</span>
                <span className="hero__plate-sub">Mutes noise</span>
              </div>

              <div className="hero__plate-cell hero__plate-cell--accent">
                <svg viewBox="0 0 120 120" role="img" aria-label="Final sharp defect localization map">
                  <rect width="120" height="120" rx="10" fill="#FFFFFF" />
                  <circle cx="60" cy="60" r="40" fill="#F1F5F9" stroke="#CBD5E1" strokeWidth="2" />
                  <circle cx="60" cy="60" r="16" fill="#FFFFFF" stroke="#CBD5E1" strokeWidth="2" />
                  <rect x="71" y="37" width="28" height="20" rx="5" fill="#FEE2E2" stroke="#DC2626" strokeWidth="1.5" />
                  <line x1="76" y1="42" x2="94" y2="52" stroke="#DC2626" strokeWidth="3.2" strokeLinecap="round" />
                </svg>
                <span className="hero__plate-cap">3. Crisp Mask</span>
                <span className="hero__plate-sub">Exact crack edge</span>
              </div>
            </div>

            <figcaption className="hero__plate-foot">
              <span>Normal surface variation stays quiet.</span>
              <span className="mono-num" style={{ color: 'var(--vermilion-ink)', fontWeight: 600 }}>
                DEFECT · 98%
              </span>
            </figcaption>
          </figure>
        </div>

        <div className="proof-strip" aria-label="Headline benchmark evidence">
          {PROOF_ITEMS.map((item) => (
            <div key={item.value} className="proof-strip__item">
              <div className="proof-strip__value">{item.value}</div>
              <div className="proof-strip__label">{item.label}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
