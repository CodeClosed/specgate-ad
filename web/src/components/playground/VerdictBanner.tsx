import { AlertTriangle, CheckCircle2, Clock, Gauge, ScanLine, ShieldCheck } from "lucide-react";
import type { InspectionResult } from "../../engine";

export interface VerdictBannerProps {
  result: InspectionResult;
  shotCount: number;
  showMath: boolean;
}

export function VerdictBanner({ result, shotCount, showMath }: VerdictBannerProps) {
  const isDefect = result.verdict === "DEFECT";
  const scoreRatio = Math.min(1, result.imageScore / Math.max(0.5, result.threshold * 2.0));
  const cutoffPct = Math.min(92, Math.max(12, (result.threshold / Math.max(0.5, result.threshold * 2.0)) * 100));

  return (
    <div
      className={`pg-verdict ${isDefect ? "pg-verdict--defect" : "pg-verdict--pass"}`}
      role="status"
      aria-live="polite"
    >
      <div className="pg-verdict__main">
        <span className="pg-verdict__icon" aria-hidden="true">
          {isDefect ? (
            <AlertTriangle size={26} strokeWidth={2.2} />
          ) : (
            <CheckCircle2 size={26} strokeWidth={2.2} />
          )}
        </span>

        <div className="pg-verdict__copy">
          <div className="pg-verdict__headline-row">
            <h4 className="pg-verdict__headline">
              {isDefect ? "DEFECT DETECTED" : "PASS — Part Looks Normal"}
            </h4>
            <span className="pg-verdict__shot-tag mono-num">
              {shotCount === 1 ? "1-shot self-check" : `${shotCount} normal shots`}
            </span>
          </div>
          <p className="pg-verdict__summary">{result.plainSummary}</p>
        </div>
      </div>

      <div className="pg-verdict__metrics">
        <div className="pg-metric">
          <span className="pg-metric__label">
            <ShieldCheck size={13} strokeWidth={2} aria-hidden="true" />
            Confidence Reading
          </span>
          <span className="pg-metric__value mono-num">{result.confidencePct.toFixed(1)}%</span>
        </div>

        <div className="pg-metric">
          <span className="pg-metric__label">
            <ScanLine size={13} strokeWidth={2} aria-hidden="true" />
            Affected Area
          </span>
          <span className="pg-metric__value mono-num">{result.defectAreaPct.toFixed(1)}%</span>
        </div>

        <div className="pg-metric">
          <span className="pg-metric__label">
            <Clock size={13} strokeWidth={2} aria-hidden="true" />
            Inference Time
          </span>
          <span className="pg-metric__value mono-num">{result.elapsedMs.toFixed(1)} ms</span>
        </div>

        <div className="pg-metric">
          <span className="pg-metric__label">
            <Gauge size={13} strokeWidth={2} aria-hidden="true" />
            Score / Cutoff
          </span>
          <span className="pg-metric__value mono-num">
            {result.imageScore.toFixed(2)} / {result.threshold.toFixed(2)}
          </span>
        </div>
      </div>

      <div className="pg-verdict__meter" aria-hidden="true">
        <div className="pg-verdict__meter-track">
          <div
            className="pg-verdict__meter-fill"
            style={{ width: `${Math.round(scoreRatio * 100)}%` }}
          />
          <div
            className="pg-verdict__meter-cutoff"
            style={{ left: `${cutoffPct}%` }}
            title={`Normal cutoff: ${result.threshold.toFixed(2)}`}
          />
        </div>
        <div className="pg-verdict__meter-labels">
          <span className="pg-meter-lbl">
            <span className="pg-meter-lbl__long">Normal (0.0)</span>
            <span className="pg-meter-lbl__short mono-num">0.0</span>
          </span>
          <span className="pg-meter-lbl mono-num">Cutoff {result.threshold.toFixed(2)}</span>
          <span className="pg-meter-lbl">
            <span className="pg-meter-lbl__long">
              Strong defect (<span className="mono-num">{(result.threshold * 2).toFixed(1)}+</span>)
            </span>
            <span className="pg-meter-lbl__short mono-num">{(result.threshold * 2).toFixed(1)}+</span>
          </span>
        </div>
      </div>

      {showMath && (
        <div className="math-note pg-math-compact">
          <span className="math-note__label">Decoupled Image Score &amp; Verdict</span>
          <code className="math-formula">
            S_img = mean(top 0.5% of G_sigma(coarse)) = {result.imageScore.toFixed(3)}{" "}
            {isDefect ? ">=" : "<"} tau_thr ({result.threshold.toFixed(3)}) =&gt; {result.verdict}
          </code>
        </div>
      )}
    </div>
  );
}
