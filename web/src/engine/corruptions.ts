import type { CorruptionSettings, RgbImage } from "./types";

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return Math.round(v);
}

/** Deterministic lighting and sensor-noise Stress Test corruption. */
export function applyCorruption(img: RgbImage, settings: CorruptionSettings): RgbImage {
  const { width, height, data } = img;
  const out = new Uint8ClampedArray(data.length);
  const { lighting, gaussianSigma, saltPepperPct, seed = 2026 } = settings;

  const isNoop =
    lighting === "clean" && gaussianSigma <= 0 && saltPepperPct <= 0;
  if (isNoop) {
    out.set(data);
    return { width, height, data: out };
  }

  const rng = mulberry32(seed);
  let spareReady = false;
  let spare = 0;

  const randNormal = (): number => {
    if (spareReady) {
      spareReady = false;
      return spare;
    }
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const angle = 2.0 * Math.PI * u2;
    spare = mag * Math.sin(angle);
    spareReady = true;
    return mag * Math.cos(angle);
  };

  const spProb = Math.max(0, Math.min(1, saltPepperPct / 100));
  const invWm1 = width > 1 ? 1 / (width - 1) : 0;
  const invHm1 = height > 1 ? 1 / (height - 1) : 0;

  // Glare hotspot anchored off-center in upper-right quadrant like a harsh factory LED
  const gxCenter = 0.72;
  const gyCenter = 0.30;
  const glareInvVar = 1 / (2 * 0.24 * 0.24);

  for (let y = 0; y < height; y++) {
    const ny = y * invHm1;
    const dyG = ny - gyCenter;
    for (let x = 0; x < width; x++) {
      const nx = x * invWm1;
      const o = (y * width + x) * 4;

      if (spProb > 0 && rng() < spProb) {
        const val = rng() < 0.5 ? 0 : 255;
        out[o] = val;
        out[o + 1] = val;
        out[o + 2] = val;
        out[o + 3] = 255;
        continue;
      }

      let r = data[o];
      let g = data[o + 1];
      let b = data[o + 2];

      if (lighting === "dark") {
        const vignette = 0.85 + 0.15 * (1 - Math.hypot(nx - 0.5, ny - 0.5));
        const factor = 0.36 * vignette;
        r *= factor;
        g *= factor;
        b *= factor * 1.04;
      } else if (lighting === "glare") {
        const dxG = nx - gxCenter;
        const hotspot = Math.exp(-(dxG * dxG + dyG * dyG) * glareInvVar);
        const lift = 1.08 + 0.25 * hotspot;
        const add = 148 * hotspot;
        r = r * lift + add;
        g = g * lift + add * 0.98;
        b = b * lift + add * 0.92;
      } else if (lighting === "gradient") {
        const ramp = 0.36 + 0.88 * (0.85 * nx + 0.15 * ny);
        r *= ramp;
        g *= ramp;
        b *= ramp;
      }

      if (gaussianSigma > 0) {
        r += randNormal() * gaussianSigma;
        g += randNormal() * gaussianSigma;
        b += randNormal() * gaussianSigma;
      }

      out[o] = clampByte(r);
      out[o + 1] = clampByte(g);
      out[o + 2] = clampByte(b);
      out[o + 3] = 255;
    }
  }

  return { width, height, data: out };
}
