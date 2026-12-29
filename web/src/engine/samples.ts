import type { DefectBrushStroke, RgbImage, SamplePresetId } from "./types";

export interface GenerateSampleOptions {
  readonly variant?: "normal" | "defective";
  readonly seed?: number;
  readonly size?: number;
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2D(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function smoothstep(t: number): number {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  return c * c * (3 - 2 * c);
}

function valueNoise2D(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = smoothstep(x - ix);
  const fy = smoothstep(y - iy);
  const v00 = hash2D(ix, iy, seed);
  const v10 = hash2D(ix + 1, iy, seed);
  const v01 = hash2D(ix, iy + 1, seed);
  const v11 = hash2D(ix + 1, iy + 1, seed);
  const top = v00 + (v10 - v00) * fx;
  const bot = v01 + (v11 - v01) * fx;
  return top + (bot - top) * fy;
}

function fbm2D(x: number, y: number, seed: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += valueNoise2D(x * freq, y * freq, seed + o * 97) * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.02;
  }
  return sum / norm;
}

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return Math.round(v);
}

function distToSegment(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  if (lenSq < 1e-6) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / lenSq));
  return Math.hypot(px - (ax + t * abx), py - (ay + t * aby));
}

function hexSdf(px: number, py: number, radius: number): number {
  const kx = -0.866025404;
  const ky = 0.5;
  const kz = 0.577350269;
  let x = Math.abs(px);
  let y = Math.abs(py);
  const dot = kx * x + ky * y;
  if (dot < 0) {
    x -= 2 * dot * kx;
    y -= 2 * dot * ky;
  }
  x -= Math.max(-kz * radius, Math.min(kz * radius, x));
  y -= radius;
  return Math.hypot(x, y) * Math.sign(y);
}

function setPixel(
  data: Uint8ClampedArray,
  idx: number,
  r: number,
  g: number,
  b: number,
): void {
  data[idx] = clampByte(r);
  data[idx + 1] = clampByte(g);
  data[idx + 2] = clampByte(b);
  data[idx + 3] = 255;
}

function renderMetalNut(size: number, seed: number, defective: boolean): RgbImage {
  const data = new Uint8ClampedArray(size * size * 4);
  const rng = mulberry32(seed * 131 + 17);
  const angleShift = (rng() - 0.5) * 0.03;
  const toneShift = (rng() - 0.5) * 10;
  const grainSeed = seed + 11;
  const cosA = Math.cos(angleShift);
  const sinA = Math.sin(angleShift);
  const cx = size * 0.5;
  const cy = size * 0.5;
  const outerR = size * 0.34;
  const innerR = size * 0.165;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const dx = x - cx;
      const dy = y - cy;
      const rx = dx * cosA - dy * sinA;
      const ry = dx * sinA + dy * cosA;
      const rDist = Math.hypot(dx, dy);

      const dHex = hexSdf(rx, ry, outerR);
      const dHole = rDist - innerR;

      // Dark anodized slate inspection tray background
      const bgNoise = (fbm2D(x * 0.06, y * 0.06, grainSeed, 3) - 0.5) * 10;
      let r = 34 + bgNoise;
      let g = 37 + bgNoise;
      let b = 43 + bgNoise;

      // Soft drop shadow beneath hex nut
      const dShadow = hexSdf(rx - 6, ry - 8, outerR + 3);
      if (dShadow < 8) {
        const s = 1 - 0.48 * smoothstep((8 - dShadow) / 14);
        r *= s;
        g *= s;
        b *= s;
      }

      if (dHex <= 0) {
        const angle = Math.atan2(ry, rx);
        const radialBrush = Math.sin(rDist * 1.4 + fbm2D(x * 0.08, y * 0.08, grainSeed, 2) * 3) * 7;
        const spec = Math.cos(angle * 2 - 0.7) * 20;
        const fine = (hash2D(x, y, grainSeed) - 0.5) * 8;
        let metal = 166 + spec + radialBrush + fine + toneShift;

        // Outer bevel highlight and edge chamfer
        if (dHex > -size * 0.032) {
          const t = (dHex + size * 0.032) / (size * 0.032);
          metal -= 26 * t;
        }
        // Subtle chamfer ring around center borehole
        if (dHole >= 0 && dHole < size * 0.035) {
          const ringT = dHole / (size * 0.035);
          metal += (1 - ringT) * 24 - 14 * Math.sin(ringT * Math.PI);
        }

        if (dHole < 0) {
          // Dark threaded borehole interior
          const thread = Math.sin(rDist * 2.2) * 11;
          const depth = smoothstep(-dHole / (innerR * 0.4));
          const holeTone = (44 + thread) * (1 - 0.45 * depth) + 22 * (1 - depth);
          r = holeTone;
          g = holeTone + 2;
          b = holeTone + 5;
        } else {
          r = metal;
          g = metal + 3;
          b = metal + 8;
        }
      }

      setPixel(data, i, r, g, b);
    }
  }

  let img: RgbImage = { width: size, height: size, data };
  if (defective) {
    const s = size / 256;
    img = applyBrushStrokes(img, [
      {
        kind: "crack",
        radius: 3.4 * s,
        points: [
          [138 * s, 72 * s],
          [170 * s, 96 * s],
        ],
      },
      {
        kind: "scratch",
        radius: 2.8 * s,
        points: [
          [124 * s, 66 * s],
          [166 * s, 88 * s],
          [184 * s, 122 * s],
        ],
      },
    ]);
  }
  return img;
}

function renderPill(size: number, seed: number, defective: boolean): RgbImage {
  const data = new Uint8ClampedArray(size * size * 4);
  const rng = mulberry32(seed * 193 + 29);
  const toneShift = (rng() - 0.5) * 6;
  const cx = size * 0.5;
  const cy = size * 0.5;
  const pillR = size * 0.31;
  const speckSeed = seed + 41;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const dx = x - cx;
      const dy = y - cy;
      const dist = Math.hypot(dx, dy);

      // Matte charcoal conveyor backdrop
      const bg = 29 + (fbm2D(x * 0.05, y * 0.05, speckSeed, 2) - 0.5) * 8;
      let r = bg;
      let g = bg + 1;
      let b = bg + 4;

      // Grounding shadow
      const shDist = Math.hypot(dx - 5, dy - 7);
      if (shDist < pillR + 12) {
        const sh = 1 - 0.52 * smoothstep((pillR + 12 - shDist) / 18);
        r *= sh;
        g *= sh;
        b *= sh;
      }

      if (dist <= pillR) {
        const normR = dist / pillR;
        const bevel = normR > 0.86 ? 1 - 0.22 * smoothstep((normR - 0.86) / 0.14) : 1;
        const lx = -0.35;
        const ly = -0.45;
        const dome = Math.max(0, 1 - normR * normR);
        const shade = 0.86 + 0.18 * Math.max(0, (dx / pillR) * lx + (dy / pillR) * ly + Math.sqrt(dome) * 0.8);

        let pr = (232 + toneShift) * shade * bevel;
        let pg = (229 + toneShift) * shade * bevel;
        let pb = (220 + toneShift) * shade * bevel;

        // Characteristic faint powder speckles across coated tablet
        const speck = hash2D(Math.floor(x / 2), Math.floor(y / 2), speckSeed + 7);
        if (speck > 0.965) {
          pr -= 18;
          pg -= 14;
          pb -= 4;
        }
        const micro = (hash2D(x, y, speckSeed) - 0.5) * 5;
        pr += micro;
        pg += micro;
        pb += micro;

        // Center bisecting score groove
        if (Math.abs(dy) < size * 0.022 && Math.abs(dx) < pillR * 0.72) {
          const grooveT = 1 - Math.abs(dy) / (size * 0.022);
          const grooveDark = 1 - 0.28 * grooveT * grooveT;
          pr *= grooveDark;
          pg *= grooveDark;
          pb *= grooveDark;
        }

        r = pr;
        g = pg;
        b = pb;
      }

      setPixel(data, i, r, g, b);
    }
  }

  let img: RgbImage = { width: size, height: size, data };
  if (defective) {
    const s = size / 256;
    img = applyBrushStrokes(img, [
      {
        kind: "stain",
        radius: 13 * s,
        points: [[96 * s, 96 * s]],
      },
      {
        kind: "crack",
        radius: 2.8 * s,
        points: [
          [82 * s, 92 * s],
          [104 * s, 102 * s],
          [124 * s, 94 * s],
        ],
      },
    ]);
  }
  return img;
}

function renderCarpet(size: number, seed: number, defective: boolean): RgbImage {
  const data = new Uint8ClampedArray(size * size * 4);
  const rng = mulberry32(seed * 251 + 7);
  const phaseX = rng() * 6.28;
  const phaseY = rng() * 6.28;
  const toneShift = (rng() - 0.5) * 8;
  const noiseSeed = seed + 73;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const warp = Math.sin(x * 0.58 + phaseX) * 0.5 + 0.5;
      const weft = Math.sin(y * 0.58 + phaseY) * 0.5 + 0.5;
      const checker = ((Math.floor(x / 5) + Math.floor(y / 5)) & 1) === 0 ? 1 : -1;
      const weave = 0.55 * (checker > 0 ? warp : weft) + 0.45 * (warp * weft);
      const fiber = (fbm2D(x * 0.22, y * 0.22, noiseSeed, 3) - 0.5) * 26;
      const grit = (hash2D(x, y, noiseSeed + 19) - 0.5) * 16;

      // Natural woven denim-slate wool carpet
      const base = 78 + weave * 54 + fiber + grit + toneShift;
      setPixel(data, i, base * 0.90, base * 0.97, base * 1.08);
    }
  }

  let img: RgbImage = { width: size, height: size, data };
  if (defective) {
    const s = size / 256;
    img = applyBrushStrokes(img, [
      {
        kind: "crack",
        radius: 10 * s,
        points: [
          [142 * s, 108 * s],
          [160 * s, 122 * s],
          [176 * s, 142 * s],
        ],
      },
      {
        kind: "scratch",
        radius: 2.6 * s,
        points: [
          [134 * s, 118 * s],
          [166 * s, 108 * s],
          [184 * s, 134 * s],
        ],
      },
    ]);
  }
  return img;
}

function renderSheetMetal(size: number, seed: number, defective: boolean): RgbImage {
  const data = new Uint8ClampedArray(size * size * 4);
  const rng = mulberry32(seed * 97 + 53);
  const shift = (rng() - 0.5) * 12;
  const brushSeed = seed + 31;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      // Strongly anisotropic vertically brushed aluminum streaks
      const streak1 = (valueNoise2D(x * 0.95, y * 0.04, brushSeed) - 0.5) * 24;
      const streak2 = (valueNoise2D(x * 2.4, y * 0.09, brushSeed + 13) - 0.5) * 14;
      const band = Math.sin((x / size) * Math.PI * 1.8 - 0.6) * 24;
      const micro = (hash2D(x, y, brushSeed + 5) - 0.5) * 6;
      const val = 152 + band + streak1 + streak2 + micro + shift;

      setPixel(data, i, val - 2, val + 2, val + 7);
    }
  }

  let img: RgbImage = { width: size, height: size, data };
  if (defective) {
    const s = size / 256;
    img = applyBrushStrokes(img, [
      {
        kind: "crack",
        radius: 2.2 * s,
        points: [
          [52 * s, 152 * s],
          [128 * s, 118 * s],
          [206 * s, 86 * s],
        ],
      },
      {
        kind: "scratch",
        radius: 3.0 * s,
        points: [
          [56 * s, 148 * s],
          [128 * s, 114 * s],
          [204 * s, 82 * s],
        ],
      },
    ]);
  }
  return img;
}

function renderPcb(size: number, seed: number, defective: boolean): RgbImage {
  const data = new Uint8ClampedArray(size * size * 4);
  const rng = mulberry32(seed * 179 + 13);
  const maskShift = (rng() - 0.5) * 6;
  const noiseSeed = seed + 89;
  const s = size / 256;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const tex = (fbm2D(x * 0.08, y * 0.08, noiseSeed, 2) - 0.5) * 8;
      // Rich matte emerald solder-mask base
      let r = 24 + tex + maskShift * 0.4;
      let g = 86 + tex + maskShift;
      let b = 56 + tex + maskShift * 0.5;

      // Parallel copper signal traces beneath solder mask
      const traceY = [36, 56, 76, 180, 200, 220];
      for (const ty of traceY) {
        if (Math.abs(y - ty * s) < 2.4 * s && x > 22 * s && x < 234 * s) {
          r = 56;
          g = 136;
          b = 88;
        }
      }
      // Vertical bus traces connecting to center IC
      const traceX = [94, 114, 134, 154, 174];
      for (const tx of traceX) {
        if (Math.abs(x - tx * s) < 2.2 * s && y > 36 * s && y < 220 * s) {
          r = 62;
          g = 142;
          b = 92;
        }
      }
      // Gold vias / pads along rows
      for (const ty of [36, 56, 200, 220]) {
        for (const px of [44, 72, 184, 212]) {
          const d = Math.hypot(x - px * s, y - ty * s);
          if (d < 7.2 * s) {
            r = 210;
            g = 172;
            b = 76;
          }
          if (d < 3.0 * s) {
            r = 22;
            g = 28;
            b = 26;
          }
        }
      }
      // Corner mounting holes
      for (const [hx, hy] of [
        [20, 20],
        [236, 20],
        [20, 236],
        [236, 236],
      ]) {
        const d = Math.hypot(x - hx * s, y - hy * s);
        if (d < 10 * s) {
          r = 196;
          g = 174;
          b = 112;
        }
        if (d < 6 * s) {
          r = 24;
          g = 27;
          b = 30;
        }
      }

      // Centered matte-black QFP IC package + metallic pins
      const icHalf = 38 * s;
      const dx = x - size * 0.5;
      const dy = y - size * 0.5;
      if (Math.abs(dx) < icHalf && Math.abs(dy) < icHalf) {
        const grain = (hash2D(x, y, noiseSeed) - 0.5) * 6;
        r = 34 + grain;
        g = 37 + grain;
        b = 41 + grain;
        // Pin-1 orientation dot
        if (Math.hypot(dx + icHalf - 11 * s, dy + icHalf - 11 * s) < 3.8 * s) {
          r = 210;
          g = 212;
          b = 205;
        }
      } else {
        // Metallic IC leads along top/bottom/left/right
        for (const p of [-26, -13, 0, 13, 26]) {
          const ps = p * s;
          if (
            (Math.abs(dx - ps) < 2.6 * s && Math.abs(dy) >= icHalf && Math.abs(dy) <= icHalf + 11 * s) ||
            (Math.abs(dy - ps) < 2.6 * s && Math.abs(dx) >= icHalf && Math.abs(dx) <= icHalf + 11 * s)
          ) {
            r = 194;
            g = 200;
            b = 206;
          }
        }
      }

      setPixel(data, i, r, g, b);
    }
  }

  let img: RgbImage = { width: size, height: size, data };
  if (defective) {
    const s = size / 256;
    img = applyBrushStrokes(img, [
      {
        kind: "crack",
        radius: 6.0 * s,
        points: [
          [146 * s, 46 * s],
          [174 * s, 62 * s],
          [192 * s, 68 * s],
        ],
      },
      {
        kind: "scratch",
        radius: 2.5 * s,
        points: [
          [132 * s, 54 * s],
          [202 * s, 58 * s],
        ],
      },
    ]);
  }
  return img;
}

function renderWalnut(size: number, seed: number, defective: boolean): RgbImage {
  const data = new Uint8ClampedArray(size * size * 4);
  const rng = mulberry32(seed * 311 + 5);
  const rxScale = 0.28 + (rng() - 0.5) * 0.012;
  const ryScale = 0.34 + (rng() - 0.5) * 0.012;
  const ridgeSeed = seed + 101;
  const toneShift = (rng() - 0.5) * 8;
  const cx = size * 0.5;
  const cy = size * 0.5;
  const rx = size * rxScale;
  const ry = size * ryScale;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const dx = (x - cx) / rx;
      const dy = (y - cy) / ry;
      const dEll = Math.hypot(dx, dy);

      // Soft warm neutral backdrop like an overhead studio mat
      const bgNoise = (fbm2D(x * 0.04, y * 0.04, ridgeSeed, 2) - 0.5) * 8;
      let r = 216 + bgNoise;
      let g = 212 + bgNoise;
      let b = 204 + bgNoise;

      // Grounding shadow
      const shD = Math.hypot((x - cx - 7) / (rx * 1.06), (y - cy - 10) / (ry * 1.06));
      if (shD < 1.15) {
        const s = 1 - 0.36 * smoothstep((1.15 - shD) / 0.3);
        r *= s;
        g *= s;
        b *= s;
      }

      if (dEll <= 1.0) {
        const z = Math.sqrt(Math.max(0, 1 - dEll * dEll));
        const light = 0.58 + 0.5 * Math.max(0, -dx * 0.38 - dy * 0.42 + z * 0.8);
        // Organic wrinkled ridge folds
        const n1 = fbm2D(x * 0.048, y * 0.048, ridgeSeed, 4);
        const ridge = 1 - Math.abs(2 * n1 - 1);
        const seam = Math.exp(-Math.pow(dx / 0.08, 2));
        const wrinkle = ridge * 0.65 + (fbm2D(x * 0.14, y * 0.14, ridgeSeed + 23, 2) - 0.5) * 0.35;
        const val = (0.58 + 0.42 * wrinkle + 0.16 * seam) * light;

        r = (146 + toneShift) * val;
        g = (102 + toneShift * 0.7) * val;
        b = (64 + toneShift * 0.5) * val;
      }

      setPixel(data, i, r, g, b);
    }
  }

  let img: RgbImage = { width: size, height: size, data };
  if (defective) {
    const s = size / 256;
    img = applyBrushStrokes(img, [
      {
        kind: "crack",
        radius: 8.5 * s,
        points: [
          [104 * s, 110 * s],
          [128 * s, 134 * s],
          [154 * s, 158 * s],
        ],
      },
      {
        kind: "stain",
        radius: 17 * s,
        points: [[148 * s, 146 * s]],
      },
    ]);
  }
  return img;
}

/** Generate a crisp deterministic procedural 256x256 factory-part sample. */
export function generateFactorySample(
  presetId: SamplePresetId,
  options: GenerateSampleOptions = {},
): RgbImage {
  const variant = options.variant ?? "normal";
  const seed = options.seed ?? 0;
  const size = options.size ?? 256;
  const defective = variant === "defective";

  switch (presetId) {
    case "metal_nut":
      return renderMetalNut(size, seed, defective);
    case "pill":
      return renderPill(size, seed, defective);
    case "carpet":
      return renderCarpet(size, seed, defective);
    case "sheet_metal":
      return renderSheetMetal(size, seed, defective);
    case "pcb":
      return renderPcb(size, seed, defective);
    case "walnut":
      return renderWalnut(size, seed, defective);
  }
}

/** Composite user-drawn scratch, crack, or stain strokes onto a copy of img. */
export function applyBrushStrokes(
  img: RgbImage,
  strokes: readonly DefectBrushStroke[],
): RgbImage {
  const { width, height, data } = img;
  const out = new Uint8ClampedArray(data);
  if (strokes.length === 0) {
    return { width, height, data: out };
  }

  for (const stroke of strokes) {
    const { points, kind, radius } = stroke;
    if (points.length === 0 || radius <= 0) continue;

    // Bounding box around stroke to keep real-time painting instant
    let minX = width;
    let maxX = 0;
    let minY = height;
    let maxY = 0;
    const pad = radius + 4;
    for (const [px, py] of points) {
      if (px - pad < minX) minX = px - pad;
      if (px + pad > maxX) maxX = px + pad;
      if (py - pad < minY) minY = py - pad;
      if (py + pad > maxY) maxY = py + pad;
    }

    const x0 = Math.max(0, Math.floor(minX));
    const x1 = Math.min(width - 1, Math.ceil(maxX));
    const y0 = Math.max(0, Math.floor(minY));
    const y1 = Math.min(height - 1, Math.ceil(maxY));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        let dMin = Infinity;
        if (points.length === 1) {
          dMin = Math.hypot(x - points[0][0], y - points[0][1]);
        } else {
          for (let s = 0; s < points.length - 1; s++) {
            const d = distToSegment(
              x,
              y,
              points[s][0],
              points[s][1],
              points[s + 1][0],
              points[s + 1][1],
            );
            if (d < dMin) dMin = d;
          }
        }

        if (dMin > pad) continue;
        const o = (y * width + x) * 4;
        const baseR = out[o];
        const baseG = out[o + 1];
        const baseB = out[o + 2];

        if (kind === "scratch") {
          const core = 1 - smoothstep(dMin / Math.max(0.8, radius));
          const halo = 1 - smoothstep(Math.abs(dMin - radius * 1.1) / Math.max(1.0, radius * 0.9));
          // Bright metallic gouge core with faint dark bevel edge
          const r = baseR * (1 - 0.35 * halo) * (1 - core) + 245 * core;
          const g = baseG * (1 - 0.35 * halo) * (1 - core) + 246 * core;
          const b = baseB * (1 - 0.35 * halo) * (1 - core) + 248 * core;
          setPixel(out, o, r, g, b);
        } else if (kind === "crack") {
          const core = 1 - smoothstep(dMin / Math.max(1.0, radius));
          const edge = 1 - smoothstep(Math.abs(dMin - radius) / Math.max(1.0, radius * 0.7));
          const r = baseR * (1 - 0.28 * edge) * (1 - 0.90 * core) + 18 * core;
          const g = baseG * (1 - 0.28 * edge) * (1 - 0.90 * core) + 14 * core;
          const b = baseB * (1 - 0.28 * edge) * (1 - 0.90 * core) + 14 * core;
          setPixel(out, o, r, g, b);
        } else {
          // Organic warm-brown oil/scorch stain
          const blotch = fbm2D(x * 0.12, y * 0.12, 307, 3);
          const falloff = 1 - smoothstep((dMin - radius * 0.15) / Math.max(1.5, radius * 1.15));
          const alpha = Math.max(0, Math.min(0.82, falloff * (0.55 + 0.45 * blotch)));
          const r = baseR * (1 - alpha) + 104 * alpha;
          const g = baseG * (1 - alpha) + 56 * alpha;
          const b = baseB * (1 - alpha) + 28 * alpha;
          setPixel(out, o, r, g, b);
        }
      }
    }
  }

  return { width, height, data: out };
}
