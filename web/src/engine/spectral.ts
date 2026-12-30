import { SUBBAND_NAMES, type RgbImage, type SubbandName } from "./types";

export interface HaarSubbands {
  readonly width: number;
  readonly height: number;
  readonly ll: Float32Array;
  readonly lh: Float32Array;
  readonly hl: Float32Array;
  readonly hh: Float32Array;
}

export interface SpectralExtractionOptions {
  readonly workSize: number;
  readonly gridSize: number;
  readonly retinexSigmas: readonly [number, number, number];
  readonly retinexEps: number;
  readonly useRetinex: boolean;
}

export interface SpectralFeatures {
  readonly workSize: number;
  readonly gridSize: number;
  /** RGB channels resampled to workSize x workSize in [0, 1]. */
  readonly r: Float32Array;
  readonly g: Float32Array;
  readonly b: Float32Array;
  readonly gray: Float32Array;
  /** Robust-standardized reflectance in [-3.5, 3.5] at workSize x workSize. */
  readonly reflectance: Float32Array;
  /** 10 patch-aligned sub-band grids, each length gridSize * gridSize * 3 ([mean, peak, std]). */
  readonly subbandGrids: Record<SubbandName, Float32Array>;
  /** Level-1 absolute detail magnitudes at (workSize / 2) x (workSize / 2). */
  readonly level1Details: {
    readonly LH1: Float32Array;
    readonly HL1: Float32Array;
    readonly HH1: Float32Array;
  };
}

export function bilinearResample2D(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  if (srcW === dstW && srcH === dstH) {
    return new Float32Array(src);
  }
  const out = new Float32Array(dstW * dstH);
  const scaleY = srcH / dstH;
  const scaleX = srcW / dstW;

  for (let dy = 0; dy < dstH; dy++) {
    // align_corners=False convention matching PyTorch F.interpolate
    const fy = Math.max(0, Math.min(srcH - 1, (dy + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const outRow = dy * dstW;

    for (let dx = 0; dx < dstW; dx++) {
      const fx = Math.max(0, Math.min(srcW - 1, (dx + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;

      const v00 = src[row0 + x0];
      const v01 = src[row0 + x1];
      const v10 = src[row1 + x0];
      const v11 = src[row1 + x1];
      const top = v00 + (v01 - v00) * wx;
      const bot = v10 + (v11 - v10) * wx;
      out[outRow + dx] = top + (bot - top) * wy;
    }
  }
  return out;
}

export function resizeRgbBilinear(
  img: RgbImage,
  outSize: number,
): { r: Float32Array; g: Float32Array; b: Float32Array; gray: Float32Array } {
  const { width: srcW, height: srcH, data } = img;
  const dstLen = outSize * outSize;
  const r = new Float32Array(dstLen);
  const g = new Float32Array(dstLen);
  const b = new Float32Array(dstLen);
  const gray = new Float32Array(dstLen);

  const scaleY = srcH / outSize;
  const scaleX = srcW / outSize;
  const inv255 = 1 / 255;

  for (let dy = 0; dy < outSize; dy++) {
    const fy = Math.max(0, Math.min(srcH - 1, (dy + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    const outRow = dy * outSize;

    for (let dx = 0; dx < outSize; dx++) {
      const fx = Math.max(0, Math.min(srcW - 1, (dx + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;

      const i00 = (y0 * srcW + x0) * 4;
      const i01 = (y0 * srcW + x1) * 4;
      const i10 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;

      const w00 = (1 - wy) * (1 - wx);
      const w01 = (1 - wy) * wx;
      const w10 = wy * (1 - wx);
      const w11 = wy * wx;

      const rv =
        (data[i00] * w00 + data[i01] * w01 + data[i10] * w10 + data[i11] * w11) * inv255;
      const gv =
        (data[i00 + 1] * w00 + data[i01 + 1] * w01 + data[i10 + 1] * w10 + data[i11 + 1] * w11) *
        inv255;
      const bv =
        (data[i00 + 2] * w00 + data[i01 + 2] * w01 + data[i10 + 2] * w10 + data[i11 + 2] * w11) *
        inv255;

      const o = outRow + dx;
      r[o] = rv;
      g[o] = gv;
      b[o] = bv;
      gray[o] = Math.max(0, Math.min(1, 0.299 * rv + 0.587 * gv + 0.114 * bv));
    }
  }

  return { r, g, b, gray };
}

export function resizeToGray(img: RgbImage, outSize: number): Float32Array {
  return resizeRgbBilinear(img, outSize).gray;
}

export function quantileSorted(sorted: Float32Array, q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = Math.max(0, Math.min(n - 1, q * (n - 1)));
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

function quickSelectInPlace(arr: Float32Array, k: number, left = 0, right = arr.length - 1): number {
  let lo = left;
  let hi = right;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const pivot = arr[mid];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (arr[i] < pivot) i++;
      while (arr[j] > pivot) j--;
      if (i <= j) {
        const tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
        i++;
        j--;
      }
    }
    if (j < k) lo = i;
    if (k < i) hi = j;
  }
  return arr[k];
}

/** Exact O(N) quantile without sorting the entire array (does not mutate src). */
export function quantileFast(src: Float32Array, q: number): number {
  const n = src.length;
  if (n === 0) return 0;
  if (n === 1) return src[0];
  const copy = new Float32Array(src);
  return quantileFastInPlace(copy, q);
}

function quantileFastInPlace(arr: Float32Array, q: number): number {
  const n = arr.length;
  const pos = Math.max(0, Math.min(n - 1, q * (n - 1)));
  const loIdx = Math.floor(pos);
  const hiIdx = Math.min(n - 1, loIdx + 1);
  const loVal = quickSelectInPlace(arr, loIdx, 0, n - 1);
  if (hiIdx === loIdx) return loVal;
  let hiVal = Infinity;
  for (let i = loIdx + 1; i < n; i++) {
    if (arr[i] < hiVal) hiVal = arr[i];
  }
  return loVal + (hiVal - loVal) * (pos - loIdx);
}

export function robustStandardize(
  x: Float32Array,
  clipVal = 3.5,
  eps = 1e-6,
): Float32Array {
  const n = x.length;
  const scratch = new Float32Array(x);

  // Partition progressively around median, q25, q75 in O(N) total time
  const medPos = Math.max(0, Math.min(n - 1, 0.5 * (n - 1)));
  const medLo = Math.floor(medPos);
  const medVal = quickSelectInPlace(scratch, medLo, 0, n - 1);
  let median = medVal;
  if (medLo + 1 < n && medPos > medLo) {
    let nextMin = Infinity;
    for (let i = medLo + 1; i < n; i++) if (scratch[i] < nextMin) nextMin = scratch[i];
    median = medVal + (nextMin - medVal) * (medPos - medLo);
  }

  const q25Pos = Math.max(0, Math.min(n - 1, 0.25 * (n - 1)));
  const q25Lo = Math.floor(q25Pos);
  const q25Val = quickSelectInPlace(scratch, q25Lo, 0, medLo);
  let q25 = q25Val;
  if (q25Lo + 1 <= medLo && q25Pos > q25Lo) {
    let nextMin = Infinity;
    for (let i = q25Lo + 1; i <= medLo; i++) if (scratch[i] < nextMin) nextMin = scratch[i];
    q25 = q25Val + (nextMin - q25Val) * (q25Pos - q25Lo);
  }

  const q75Pos = Math.max(0, Math.min(n - 1, 0.75 * (n - 1)));
  const q75Lo = Math.floor(q75Pos);
  const q75Val = quickSelectInPlace(scratch, q75Lo, medLo, n - 1);
  let q75 = q75Val;
  if (q75Lo + 1 < n && q75Pos > q75Lo) {
    let nextMin = Infinity;
    for (let i = q75Lo + 1; i < n; i++) if (scratch[i] < nextMin) nextMin = scratch[i];
    q75 = q75Val + (nextMin - q75Val) * (q75Pos - q75Lo);
  }

  let scale = (q75 - q25) / 1.349;

  if (scale < 1e-4) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= Math.max(1, n);
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = x[i] - mean;
      sq += d * d;
    }
    scale = Math.sqrt(sq / Math.max(1, n));
  }

  const denom = scale + eps;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const z = (x[i] - median) / denom;
    out[i] = z > clipVal ? clipVal : z < -clipVal ? -clipVal : z;
  }
  return out;
}

function boxBlur1DPass(
  src: Float32Array,
  dst: Float32Array,
  w: number,
  h: number,
  radius: number,
  temp: Float32Array,
): void {
  if (radius <= 0) {
    dst.set(src);
    return;
  }
  const maxR = Math.min(radius, Math.max(1, Math.min(w, h) - 1));
  const invK = 1 / (2 * maxR + 1);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = src[row] * (maxR + 1);
    for (let x = 1; x <= maxR; x++) {
      sum += src[row + x];
    }
    temp[row] = sum * invK;
    for (let x = 1; x < w; x++) {
      const addX = x + maxR < w ? x + maxR : w - 1;
      const subX = x - maxR - 1 >= 0 ? x - maxR - 1 : 0;
      sum += src[row + addX] - src[row + subX];
      temp[row + x] = sum * invK;
    }
  }

  for (let x = 0; x < w; x++) {
    let sum = temp[x] * (maxR + 1);
    for (let y = 1; y <= maxR; y++) {
      sum += temp[y * w + x];
    }
    dst[x] = sum * invK;
    for (let y = 1; y < h; y++) {
      const addY = y + maxR < h ? y + maxR : h - 1;
      const subY = y - maxR - 1 >= 0 ? y - maxR - 1 : 0;
      sum += temp[addY * w + x] - temp[subY * w + x];
      dst[y * w + x] = sum * invK;
    }
  }
}

/** O(N) Kovesi 3-pass separable box-Gaussian blur (sigma-independent runtime, replicate borders). */
export function fastGaussianBlur2D(
  src: Float32Array,
  w: number,
  h: number,
  sigma: number,
): Float32Array {
  if (sigma <= 0) {
    return new Float32Array(src);
  }

  if (sigma <= 1.25) {
    // Fast unrolled separable 3-tap binomial [0.25, 0.5, 0.25] passes (sigma=0.71 per pass, 1.0 for 2 passes)
    const passes = sigma >= 0.88 ? 2 : 1;
    let read = new Float32Array(src);
    let write = new Float32Array(w * h);
    const temp = new Float32Array(w * h);

    for (let p = 0; p < passes; p++) {
      for (let y = 0; y < h; y++) {
        const row = y * w;
        if (w === 1) {
          temp[row] = read[row];
          continue;
        }
        temp[row] = read[row] * 0.75 + read[row + 1] * 0.25;
        for (let x = 1; x < w - 1; x++) {
          temp[row + x] = (read[row + x - 1] + read[row + x + 1]) * 0.25 + read[row + x] * 0.5;
        }
        temp[row + w - 1] = read[row + w - 2] * 0.25 + read[row + w - 1] * 0.75;
      }

      for (let x = 0; x < w; x++) {
        if (h === 1) {
          write[x] = temp[x];
          continue;
        }
        write[x] = temp[x] * 0.75 + temp[w + x] * 0.25;
        for (let y = 1; y < h - 1; y++) {
          const i = y * w + x;
          write[i] = (temp[i - w] + temp[i + w]) * 0.25 + temp[i] * 0.5;
        }
        const last = (h - 1) * w + x;
        write[last] = temp[last - w] * 0.25 + temp[last] * 0.75;
      }

      const swap = read;
      read = write;
      write = swap;
    }
    return read;
  }

  // Exact Kovesi boxesForGauss(sigma, 3) radii
  const n = 3;
  const wIdeal = Math.sqrt((12 * sigma * sigma) / n + 1);
  let wl = Math.floor(wIdeal);
  if (wl % 2 === 0) wl--;
  const wu = wl + 2;
  const mIdeal = (12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4);
  const m = Math.round(mIdeal);

  const bufA = new Float32Array(src);
  const bufB = new Float32Array(w * h);
  const temp = new Float32Array(w * h);

  let read = bufA;
  let write = bufB;
  for (let i = 0; i < n; i++) {
    const r = ((i < m ? wl : wu) - 1) >> 1;
    boxBlur1DPass(read, write, w, h, r, temp);
    const swap = read;
    read = write;
    write = swap;
  }
  return read;
}

/** Multi-Scale Retinex illumination normalization returning robust-standardized reflectance in [-3.5, 3.5]. */
export function multiScaleRetinex(
  lum: Float32Array,
  w: number,
  h: number,
  sigmas: readonly [number, number, number] = [4, 16, 48],
  eps = 0.05,
): Float32Array {
  const n = w * h;
  const logLum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const clamped = lum[i] < 0 ? 0 : lum[i] > 1 ? 1 : lum[i];
    logLum[i] = Math.log(clamped + eps);
  }

  const msr = new Float32Array(n);
  const weight = 1 / sigmas.length;
  for (let s = 0; s < sigmas.length; s++) {
    const illum = fastGaussianBlur2D(lum, w, h, sigmas[s]);
    for (let i = 0; i < n; i++) {
      const il = illum[i] < 0 ? 0 : illum[i];
      msr[i] += weight * (logLum[i] - Math.log(il + eps));
    }
  }

  return robustStandardize(msr, 3.5, 1e-6);
}

/** Unit-L1 2D Haar Discrete Wavelet Transform (factor 0.25 across all four filters). */
export function haarDwt2D(src: Float32Array, w: number, h: number): HaarSubbands {
  const outW = w >> 1;
  const outH = h >> 1;
  const outLen = outW * outH;
  const ll = new Float32Array(outLen);
  const lh = new Float32Array(outLen);
  const hl = new Float32Array(outLen);
  const hh = new Float32Array(outLen);

  for (let y = 0; y < outH; y++) {
    const row0 = (y * 2) * w;
    const row1 = row0 + w;
    const outRow = y * outW;
    for (let x = 0; x < outW; x++) {
      const x0 = x * 2;
      const a = src[row0 + x0];
      const b = src[row0 + x0 + 1];
      const c = src[row1 + x0];
      const d = src[row1 + x0 + 1];
      const idx = outRow + x;
      ll[idx] = (a + b + c + d) * 0.25;
      lh[idx] = (a - b + c - d) * 0.25;
      hl[idx] = (a + b - c - d) * 0.25;
      hh[idx] = (a - b - c + d) * 0.25;
    }
  }

  return { width: outW, height: outH, ll, lh, hl, hh };
}

function poolSubbandToGrid(
  subband: Float32Array,
  subW: number,
  subH: number,
  gridSize: number,
  signedMean: boolean,
): Float32Array {
  const bh = Math.floor(subH / gridSize);
  const bw = Math.floor(subW / gridSize);
  const blockCount = bh * bw;
  const kPeak = blockCount >= 4 ? 2 : 1;
  const out = new Float32Array(gridSize * gridSize * 3);

  for (let gy = 0; gy < gridSize; gy++) {
    for (let gx = 0; gx < gridSize; gx++) {
      let signedSum = 0;
      let absSum = 0;
      let top1 = 0;
      let top2 = 0;

      for (let by = 0; by < bh; by++) {
        const row = (gy * bh + by) * subW + gx * bw;
        for (let bx = 0; bx < bw; bx++) {
          const val = subband[row + bx];
          const absVal = Math.abs(val);
          signedSum += val;
          absSum += absVal;
          if (absVal >= top1) {
            top2 = top1;
            top1 = absVal;
          } else if (absVal > top2) {
            top2 = absVal;
          }
        }
      }

      const absMean = absSum / blockCount;
      let varSum = 0;
      for (let by = 0; by < bh; by++) {
        const row = (gy * bh + by) * subW + gx * bw;
        for (let bx = 0; bx < bw; bx++) {
          const diff = Math.abs(subband[row + bx]) - absMean;
          varSum += diff * diff;
        }
      }

      const base = (gy * gridSize + gx) * 3;
      out[base] = signedMean ? signedSum / blockCount : absMean;
      out[base + 1] = kPeak === 2 ? 0.5 * (top1 + top2) : top1;
      out[base + 2] = Math.sqrt(varSum / blockCount);
    }
  }

  return out;
}

function absArray(src: Float32Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = Math.abs(src[i]);
  }
  return out;
}

export function extractSpectralFeatures(
  img: RgbImage,
  opts: SpectralExtractionOptions,
): SpectralFeatures {
  const { workSize, gridSize, retinexSigmas, retinexEps, useRetinex } = opts;
  if (workSize % (gridSize * 8) !== 0) {
    throw new Error(
      `workSize (${workSize}) must be divisible by gridSize * 8 (${gridSize * 8}) for 3-level dyadic Haar alignment.`,
    );
  }

  const { r, g, b, gray } = resizeRgbBilinear(img, workSize);
  const reflectance = useRetinex
    ? multiScaleRetinex(gray, workSize, workSize, retinexSigmas, retinexEps)
    : robustStandardize(gray, 3.5, 1e-6);

  const l1 = haarDwt2D(reflectance, workSize, workSize);
  const l2 = haarDwt2D(l1.ll, l1.width, l1.height);
  const l3 = haarDwt2D(l2.ll, l2.width, l2.height);

  const rawMap: Record<SubbandName, { data: Float32Array; w: number; h: number; signed: boolean }> = {
    LH1: { data: l1.lh, w: l1.width, h: l1.height, signed: false },
    HL1: { data: l1.hl, w: l1.width, h: l1.height, signed: false },
    HH1: { data: l1.hh, w: l1.width, h: l1.height, signed: false },
    LH2: { data: l2.lh, w: l2.width, h: l2.height, signed: false },
    HL2: { data: l2.hl, w: l2.width, h: l2.height, signed: false },
    HH2: { data: l2.hh, w: l2.width, h: l2.height, signed: false },
    LL3: { data: l3.ll, w: l3.width, h: l3.height, signed: true },
    LH3: { data: l3.lh, w: l3.width, h: l3.height, signed: false },
    HL3: { data: l3.hl, w: l3.width, h: l3.height, signed: false },
    HH3: { data: l3.hh, w: l3.width, h: l3.height, signed: false },
  };

  const subbandGrids = {} as Record<SubbandName, Float32Array>;
  for (const name of SUBBAND_NAMES) {
    const entry = rawMap[name];
    subbandGrids[name] = poolSubbandToGrid(entry.data, entry.w, entry.h, gridSize, entry.signed);
  }

  return {
    workSize,
    gridSize,
    r,
    g,
    b,
    gray,
    reflectance,
    subbandGrids,
    level1Details: {
      LH1: absArray(l1.lh),
      HL1: absArray(l1.hl),
      HH1: absArray(l1.hh),
    },
  };
}

/**
 * Trim `insetPct` (0..60) symmetrically from total width/height around the center
 * and bilinearly resample back to `outSize` (defaults to `img.width`).
 * Useful for excluding bezels, table edges, or shifting frame borders on uploaded photos.
 */
export function cropCenterZoom(
  img: RgbImage,
  insetPct: number,
  outSize?: number,
): RgbImage {
  const clamped = Math.max(0, Math.min(60, Number.isFinite(insetPct) ? insetPct : 0));
  const targetW = outSize ?? img.width;
  const targetH = outSize ?? img.height;

  if (clamped <= 0.001 && targetW === img.width && targetH === img.height) {
    return {
      width: img.width,
      height: img.height,
      data: new Uint8ClampedArray(img.data),
    };
  }

  const keepFrac = 1 - clamped / 100;
  const cropW = Math.max(1, img.width * keepFrac);
  const cropH = Math.max(1, img.height * keepFrac);
  const x0 = (img.width - cropW) * 0.5;
  const y0 = (img.height - cropH) * 0.5;

  const out = new Uint8ClampedArray(targetW * targetH * 4);
  const scaleX = targetW > 1 ? (cropW - 1) / (targetW - 1) : 0;
  const scaleY = targetH > 1 ? (cropH - 1) / (targetH - 1) : 0;
  const maxX = img.width - 1;
  const maxY = img.height - 1;

  for (let y = 0; y < targetH; y++) {
    const sy = Math.max(0, Math.min(maxY, y0 + y * scaleY));
    const yLo = Math.floor(sy);
    const yHi = Math.min(maxY, yLo + 1);
    const fy = sy - yLo;
    const invFy = 1 - fy;

    for (let x = 0; x < targetW; x++) {
      const sx = Math.max(0, Math.min(maxX, x0 + x * scaleX));
      const xLo = Math.floor(sx);
      const xHi = Math.min(maxX, xLo + 1);
      const fx = sx - xLo;
      const invFx = 1 - fx;

      const i00 = (yLo * img.width + xLo) * 4;
      const i01 = (yLo * img.width + xHi) * 4;
      const i10 = (yHi * img.width + xLo) * 4;
      const i11 = (yHi * img.width + xHi) * 4;
      const o = (y * targetW + x) * 4;

      const w00 = invFy * invFx;
      const w01 = invFy * fx;
      const w10 = fy * invFx;
      const w11 = fy * fx;

      out[o] = Math.round(
        img.data[i00] * w00 + img.data[i01] * w01 + img.data[i10] * w10 + img.data[i11] * w11,
      );
      out[o + 1] = Math.round(
        img.data[i00 + 1] * w00 + img.data[i01 + 1] * w01 + img.data[i10 + 1] * w10 + img.data[i11 + 1] * w11,
      );
      out[o + 2] = Math.round(
        img.data[i00 + 2] * w00 + img.data[i01 + 2] * w01 + img.data[i10 + 2] * w10 + img.data[i11 + 2] * w11,
      );
      out[o + 3] = 255;
    }
  }

  return { width: targetW, height: targetH, data: out };
}

function medianNumber(values: number[]): number {
  if (values.length === 0) return 128;
  values.sort((a, b) => a - b);
  const mid = values.length >> 1;
  return values.length % 2 === 1
    ? values[mid]
    : Math.round(0.5 * (values[mid - 1] + values[mid]));
}

/**
 * Frame any rectangular RgbImage into a square `targetSize x targetSize` image:
 * - `"crop"` performs a square center-crop (maximizes pixel detail on centered objects).
 * - `"fit"` preserves the entire image (zero edge-defect loss) and pads remaining margins
 *   with the image's own median border RGB color (avoids harsh black-bar edge spikes).
 */
export function frameRgbImageToSquare(
  img: RgbImage,
  mode: "crop" | "fit",
  targetSize = 512,
): RgbImage {
  const { width, height, data } = img;
  if (mode === "crop") {
    const side = Math.min(width, height);
    const x0 = (width - side) * 0.5;
    const y0 = (height - side) * 0.5;
    const out = new Uint8ClampedArray(targetSize * targetSize * 4);
    const scale = targetSize > 1 ? (side - 1) / (targetSize - 1) : 0;
    const maxX = width - 1;
    const maxY = height - 1;
    for (let y = 0; y < targetSize; y++) {
      const sy = Math.max(0, Math.min(maxY, y0 + y * scale));
      const yLo = Math.floor(sy);
      const yHi = Math.min(maxY, yLo + 1);
      const fy = sy - yLo;
      const invFy = 1 - fy;
      for (let x = 0; x < targetSize; x++) {
        const sx = Math.max(0, Math.min(maxX, x0 + x * scale));
        const xLo = Math.floor(sx);
        const xHi = Math.min(maxX, xLo + 1);
        const fx = sx - xLo;
        const invFx = 1 - fx;
        const i00 = (yLo * width + xLo) * 4;
        const i01 = (yLo * width + xHi) * 4;
        const i10 = (yHi * width + xLo) * 4;
        const i11 = (yHi * width + xHi) * 4;
        const o = (y * targetSize + x) * 4;
        out[o] = Math.round(data[i00] * invFy * invFx + data[i01] * invFy * fx + data[i10] * fy * invFx + data[i11] * fy * fx);
        out[o + 1] = Math.round(data[i00 + 1] * invFy * invFx + data[i01 + 1] * invFy * fx + data[i10 + 1] * fy * invFx + data[i11 + 1] * fy * fx);
        out[o + 2] = Math.round(data[i00 + 2] * invFy * invFx + data[i01 + 2] * invFy * fx + data[i10 + 2] * fy * invFx + data[i11 + 2] * fy * fx);
        out[o + 3] = 255;
      }
    }
    return { width: targetSize, height: targetSize, data: out };
  }

  // "fit" mode: compute median RGB along the 1-px perimeter for natural border padding
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  for (let x = 0; x < width; x++) {
    const t = x * 4;
    const b = ((height - 1) * width + x) * 4;
    rs.push(data[t], data[b]);
    gs.push(data[t + 1], data[b + 1]);
    bs.push(data[t + 2], data[b + 2]);
  }
  for (let y = 1; y < height - 1; y++) {
    const l = (y * width) * 4;
    const r = (y * width + (width - 1)) * 4;
    rs.push(data[l], data[r]);
    gs.push(data[l + 1], data[r + 1]);
    bs.push(data[l + 2], data[r + 2]);
  }
  const padR = medianNumber(rs);
  const padG = medianNumber(gs);
  const padB = medianNumber(bs);

  const out = new Uint8ClampedArray(targetSize * targetSize * 4);
  for (let i = 0; i < out.length; i += 4) {
    out[i] = padR;
    out[i + 1] = padG;
    out[i + 2] = padB;
    out[i + 3] = 255;
  }

  const ratio = Math.min(targetSize / width, targetSize / height);
  const dstW = Math.max(1, Math.round(width * ratio));
  const dstH = Math.max(1, Math.round(height * ratio));
  const offX = Math.floor((targetSize - dstW) * 0.5);
  const offY = Math.floor((targetSize - dstH) * 0.5);
  const scaleX = dstW > 1 ? (width - 1) / (dstW - 1) : 0;
  const scaleY = dstH > 1 ? (height - 1) / (dstH - 1) : 0;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < dstH; y++) {
    const sy = Math.max(0, Math.min(maxY, y * scaleY));
    const yLo = Math.floor(sy);
    const yHi = Math.min(maxY, yLo + 1);
    const fy = sy - yLo;
    const invFy = 1 - fy;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.max(0, Math.min(maxX, x * scaleX));
      const xLo = Math.floor(sx);
      const xHi = Math.min(maxX, xLo + 1);
      const fx = sx - xLo;
      const invFx = 1 - fx;
      const i00 = (yLo * width + xLo) * 4;
      const i01 = (yLo * width + xHi) * 4;
      const i10 = (yHi * width + xLo) * 4;
      const i11 = (yHi * width + xHi) * 4;
      const o = ((offY + y) * targetSize + (offX + x)) * 4;
      out[o] = Math.round(data[i00] * invFy * invFx + data[i01] * invFy * fx + data[i10] * fy * invFx + data[i11] * fy * fx);
      out[o + 1] = Math.round(data[i00 + 1] * invFy * invFx + data[i01 + 1] * invFy * fx + data[i10 + 1] * fy * invFx + data[i11 + 1] * fy * fx);
      out[o + 2] = Math.round(data[i00 + 2] * invFy * invFx + data[i01 + 2] * invFy * fx + data[i10 + 2] * fy * invFx + data[i11 + 2] * fy * fx);
      out[o + 3] = 255;
    }
  }

  return { width: targetSize, height: targetSize, data: out };
}
