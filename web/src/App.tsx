import { useState } from 'react';
import { Navbar } from './components/Navbar';
import { Hero } from './components/Hero';
import { Playground } from './components/playground/Playground';
import { HowItWorks } from './components/HowItWorks';
import { GateExplorer } from './components/GateExplorer';
import { BenchmarkExplorer } from './components/BenchmarkExplorer';
import { FiguresGallery } from './components/FiguresGallery';
import { FaqSection, Footer } from './components/Footer';

export default function App() {
  const [showMath, setShowMath] = useState(false);

  return (
    <>
      <Navbar showMath={showMath} onToggleMath={setShowMath} />

      <main>
        <Hero showMath={showMath} />

        <section id="try-it" className="section section--surface">
          <div className="container">
            <div className="section-header">
              <h2 className="section-title">Try SpecGate-AD live in your browser</h2>
              <p className="section-lead">
                {showMath
                  ? 'Zero-server client-side TypeScript engine running Multi-Scale Retinex, unit-L1 3-level Haar DWT, internal self-matching NSR Variance Gating, Residual Guided Filtering, and core-gated Morph Top-Hat refinement directly in Canvas.'
                  : 'Pick a factory part or upload your own photo, paint a scratch or switch on harsh glare, and see the verdict update instantly—everything runs locally on your device.'}
              </p>
            </div>

            <div className="playground-shell">
              <Playground showMath={showMath} />
            </div>
          </div>
        </section>

        <HowItWorks showMath={showMath} />
        <GateExplorer showMath={showMath} />
        <BenchmarkExplorer showMath={showMath} />
        <FiguresGallery showMath={showMath} />
        <FaqSection showMath={showMath} />
      </main>

      <Footer showMath={showMath} />
    </>
  );
}
