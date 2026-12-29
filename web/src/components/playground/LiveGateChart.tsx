import { useMemo } from "react";
import { SUBBAND_EXPLANATIONS } from "../../data";
import { SUBBAND_NAMES, type SubbandName } from "../../engine";

export interface LiveGateChartProps {
  gateWeights: Record<SubbandName, number>;
  l1Share: number;
  l2Share: number;
  l3Share: number;
  noiseFloors?: Record<SubbandName, number>;
  useSpectral: boolean;
  useVarianceGate: boolean;
  showMath: boolean;
}

function bandLevel(name: SubbandName): 1 | 2 | 3 {
  if (name.endsWith("1")) return 1;
  if (name.endsWith("2")) return 2;
  return 3;
}

export function LiveGateChart({
  gateWeights,
  l1Share,
  l2Share,
  l3Share,
  noiseFloors,
  useSpectral,
  useVarianceGate,
  showMath,
}: LiveGateChartProps) {
  const explainMap = useMemo(() => {
    const out = new Map<SubbandName, (typeof SUBBAND_EXPLANATIONS)[number]>();
    for (const item of SUBBAND_EXPLANATIONS) {
      out.set(item.key as SubbandName, item);
    }
    return out;
  }, []);

  const maxWeight = useMemo(() => {
    let m = 0.25;
    for (const name of SUBBAND_NAMES) {
      if (gateWeights[name] > m) m = gateWeights[name];
    }
    return Math.ceil(m * 20) / 20;
  }, [gateWeights]);

  const { dominant, quietest } = useMemo(() => {
    let dom: SubbandName = "HH1";
    let qui: SubbandName = "LL3";
    for (const name of SUBBAND_NAMES) {
      if (gateWeights[name] > gateWeights[dom]) dom = name;
      if (gateWeights[name] < gateWeights[qui]) qui = name;
    }
    return { dominant: dom, quietest: qui };
  }, [gateWeights]);

  if (!useSpectral) {
    return (
      <div className="pg-gate-off">
        <strong>Detail-and-Texture Check is turned off</strong> (Ablation V0). Only the coarse
        Look-and-Color Check is running right now—all 10 Microscope Bands are muted at 0%. Turn on{" "}
        <em>Haar Wavelets</em> inside Advanced Lab Controls to watch the Smart Volume Knobs adapt live.
      </div>
    );
  }

  return (
    <div className="pg-gate">
      <div className="pg-gate__summary">
        <div className="pg-gate__summary-copy">
          <strong>
            {useVarianceGate
              ? `Listening loudest to ${dominant} (${(gateWeights[dominant] * 100).toFixed(1)}%)`
              : "All 10 bands locked equally at 10.0% (Gate OFF)"}
          </strong>
          <span>
            {useVarianceGate
              ? `Auto-muted ${quietest} down to ${(gateWeights[quietest] * 100).toFixed(1)}% using only the normal reference photos.`
              : "Turn on NSR Variance Gate in Advanced Lab Controls to auto-mute noisy surface chatter."}
          </span>
        </div>

        <div className="pg-level-legend" aria-label="Scale energy distribution">
          <span className="pg-level-chip pg-level-chip--l1 mono-num">
            Fine L1 {(l1Share * 100).toFixed(0)}%
          </span>
          <span className="pg-level-chip pg-level-chip--l2 mono-num">
            Med L2 {(l2Share * 100).toFixed(0)}%
          </span>
          <span className="pg-level-chip pg-level-chip--l3 mono-num">
            Broad L3 {(l3Share * 100).toFixed(0)}%
          </span>
        </div>
      </div>

      <div className="pg-level-bar" role="img" aria-label={`L1 ${(l1Share * 100).toFixed(1)}%, L2 ${(l2Share * 100).toFixed(1)}%, L3 ${(l3Share * 100).toFixed(1)}%`}>
        <span className="pg-level-bar__seg pg-level-bar__seg--l1" style={{ width: `${l1Share * 100}%` }} />
        <span className="pg-level-bar__seg pg-level-bar__seg--l2" style={{ width: `${l2Share * 100}%` }} />
        <span className="pg-level-bar__seg pg-level-bar__seg--l3" style={{ width: `${l3Share * 100}%` }} />
      </div>

      <div className="pg-gate__bars">
        {SUBBAND_NAMES.map((name) => {
          const w = gateWeights[name];
          const pct = w * 100;
          const barPct = Math.max(1.5, (w / maxWeight) * 100);
          const lvl = bandLevel(name);
          const info = explainMap.get(name);
          const rho = noiseFloors?.[name];

          return (
            <div key={name} className="pg-gate-row" title={info?.plainDescription}>
              <div className="pg-gate-row__label">
                <span className="pg-gate-row__name">
                  {info ? info.shortFriendlyName : name}
                </span>
                {showMath && typeof rho === "number" && (
                  <span className="pg-gate-row__rho mono-num">ρ={rho.toFixed(2)}</span>
                )}
              </div>

              <div className="pg-gate-row__track">
                <div
                  className={`pg-gate-row__fill pg-gate-row__fill--l${lvl}`}
                  style={{ width: `${barPct}%` }}
                />
              </div>

              <span className="pg-gate-row__val mono-num">{pct.toFixed(1)}%</span>
            </div>
          );
        })}
      </div>

      {showMath && (
        <div className="math-note pg-math-compact">
          <span className="math-note__label">Dimensionless NSR Variance Gate</span>
          <code className="math-formula">
            rho_(s,b) = (mu + max(std, (q95 - mu)/1.645)) / (S + 0.05) ; g = softmax(-tau * rho / mean(rho))
          </code>
        </div>
      )}
    </div>
  );
}
