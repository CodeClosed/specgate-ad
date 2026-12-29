import { useState } from 'react';
import { BookOpen, Menu, ScanSearch, Sigma, X } from 'lucide-react';

interface NavbarProps {
  showMath: boolean;
  onToggleMath: (next: boolean) => void;
}

const NAV_LINKS = [
  { href: '#try-it', label: 'Try It Live' },
  { href: '#how-it-works', label: 'How It Works' },
  { href: '#smart-gates', label: 'Smart Gates' },
  { href: '#results', label: 'Real Results' },
  { href: '#figures', label: 'Figures' },
];

export function Navbar({ showMath, onToggleMath }: NavbarProps) {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="navbar">
      <div className="container navbar__inner">
        <a href="#top" className="navbar__brand" aria-label="SpecGate-AD Home">
          <span className="navbar__mark" aria-hidden="true">
            <ScanSearch size={17} strokeWidth={2.2} />
          </span>
          <span>SpecGate-AD</span>
        </a>

        <nav aria-label="Primary navigation">
          <ul className="navbar__links">
            {NAV_LINKS.map((item) => (
              <li key={item.href}>
                <a className="navbar__link" href={item.href}>
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <div className="navbar__actions">
          <div
            className="mode-toggle"
            role="group"
            aria-label="Explanation detail level"
          >
            <button
              type="button"
              className={`mode-toggle__btn ${!showMath ? 'mode-toggle__btn--active' : ''}`}
              aria-pressed={!showMath}
              onClick={() => onToggleMath(false)}
            >
              <BookOpen size={14} strokeWidth={2.2} aria-hidden="true" />
              <span>Plain</span>
              <span className="mode-toggle__label-long"> English</span>
            </button>
            <button
              type="button"
              className={`mode-toggle__btn ${showMath ? 'mode-toggle__btn--active' : ''}`}
              aria-pressed={showMath}
              onClick={() => onToggleMath(true)}
            >
              <Sigma size={14} strokeWidth={2.2} aria-hidden="true" />
              <span>Math</span>
              <span className="mode-toggle__label-long"> &amp; Research</span>
            </button>
          </div>

          <button
            type="button"
            className="navbar__menu-btn"
            aria-expanded={menuOpen}
            aria-controls="mobile-nav-panel"
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMenuOpen((prev) => !prev)}
          >
            {menuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav
          id="mobile-nav-panel"
          className="navbar__mobile-panel"
          aria-label="Mobile navigation"
        >
          <ul className="navbar__mobile-links">
            {NAV_LINKS.map((item) => (
              <li key={item.href}>
                <a href={item.href} onClick={() => setMenuOpen(false)}>
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      )}
    </header>
  );
}
