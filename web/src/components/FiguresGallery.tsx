import { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Maximize2, X } from 'lucide-react';
import { FIGURES_METADATA } from '../data';
import { PHONE_CASE_STUDY_FIGURE } from '../data/v04Followup';

const ALL_FIGURES = [...FIGURES_METADATA, PHONE_CASE_STUDY_FIGURE];

interface FiguresGalleryProps {
  showMath: boolean;
}

export function FiguresGallery({ showMath }: FiguresGalleryProps) {
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const triggerRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const lastOpenedIndex = useRef<number | null>(null);

  const openLightbox = (index: number) => {
    lastOpenedIndex.current = index;
    setActiveIndex(index);
  };

  const closeLightbox = () => {
    setActiveIndex(null);
    if (lastOpenedIndex.current !== null) {
      triggerRefs.current[lastOpenedIndex.current]?.focus();
    }
  };

  const stepLightbox = (dir: -1 | 1) => {
    setActiveIndex((prev) => {
      if (prev === null) return null;
      return (prev + dir + ALL_FIGURES.length) % ALL_FIGURES.length;
    });
  };

  useEffect(() => {
    if (activeIndex === null) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeLightbox();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepLightbox(1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepLightbox(-1);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [activeIndex]);

  const activeFigure = activeIndex !== null ? ALL_FIGURES[activeIndex] : null;

  return (
    <section id="figures" className="section">
      <div className="container">
        <div className="section-header">
          <h2 className="section-title">Publication figures at 300 DPI</h2>
          <p className="section-lead">
            {showMath
              ? 'All 9 high-resolution paper & case-study plates exported directly from GPU evaluation artifacts. Click any figure to zoom or use arrow keys to step through.'
              : 'Real visual outputs from our GPU experiments and smartphone case study—click any plate to zoom in full detail.'}
          </p>
        </div>

        <div className="figures-grid">
          {ALL_FIGURES.map((fig, index) => (
            <article key={fig.id} className="figure-card">
              <button
                ref={(el) => {
                  triggerRefs.current[index] = el;
                }}
                type="button"
                className="figure-card__trigger"
                aria-label={`Zoom figure: ${fig.title}`}
                onClick={() => openLightbox(index)}
              >
                <img
                  src={fig.src}
                  alt={fig.title}
                  width={fig.widthPx}
                  height={fig.heightPx}
                  loading="lazy"
                  className="figure-card__img"
                />
                <span className="figure-card__zoom" aria-hidden="true">
                  <Maximize2 size={12} />
                  Zoom
                </span>
              </button>

              <div className="figure-card__body">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.5rem' }}>
                  <span className="pill" style={{ cursor: 'default', fontSize: '0.72rem', padding: '0.18rem 0.55rem' }}>
                    {fig.tag}
                  </span>
                  <span className="mono-num" style={{ fontSize: '0.72rem', color: 'var(--muted)' }}>
                    {fig.widthPx}×{fig.heightPx}
                  </span>
                </div>
                <h3 className="figure-card__title">{fig.title}</h3>
                <p className="figure-card__caption">
                  {showMath ? fig.researchCaption : fig.laymanCaption}
                </p>
              </div>
            </article>
          ))}
        </div>
      </div>

      {activeFigure && activeIndex !== null && (
        <div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          aria-labelledby="lightbox-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeLightbox();
          }}
        >
          <div className="lightbox__dialog">
            <div className="lightbox__head">
              <div>
                <h3 id="lightbox-title" className="lightbox__title">
                  {activeFigure.title}
                </h3>
                <span className="mono-num" style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                  {activeIndex + 1} / {ALL_FIGURES.length} · {activeFigure.filename}
                </span>
              </div>
              <div className="lightbox__actions">
                <button
                  type="button"
                  className="lightbox__icon-btn"
                  aria-label="Previous figure"
                  onClick={() => stepLightbox(-1)}
                >
                  <ChevronLeft size={18} />
                </button>
                <button
                  type="button"
                  className="lightbox__icon-btn"
                  aria-label="Next figure"
                  onClick={() => stepLightbox(1)}
                >
                  <ChevronRight size={18} />
                </button>
                <button
                  type="button"
                  className="lightbox__icon-btn"
                  aria-label="Close lightbox"
                  onClick={closeLightbox}
                  autoFocus
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            <div className="lightbox__media">
              <img src={activeFigure.src} alt={activeFigure.title} />
            </div>

            <div className="lightbox__foot">
              <p style={{ margin: 0 }}>
                {showMath ? activeFigure.researchCaption : activeFigure.laymanCaption}
              </p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
