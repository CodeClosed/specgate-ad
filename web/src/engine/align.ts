import { resizeToGray } from "./spectral";
import type { RgbImage } from "./types";

export interface AlignmentResult {
  readonly image: RgbImage;
  /** Applied horizontal shift in pixels of `target` (positive = shifted right to match ref). */
  readonly dx: number;
  /** Applied vertical shift in pixels of `target` (positive = shifted down to match ref). */
  readonly dy: number;
  readonly applied: boolean;
  /** Zero-mean normalized cross-correlation (ZNCC) score of Sobel edge magnitude at the chosen shift. */
  readonly confidence: number;
}

function sobelMagnitude(gray: Float32Array, size: number): Float32Array {
  const mag = new Float32Array(size * size);
  for (let y = 1; y < size - 1; y++) {
    const r0 = (y - 1) * size;
    const r1 = y * size;
    const r2 = (y + 1) * size;
    for (let x = 1; x < size - 1; x++) {
      const tl = gray[r0 + x - 1];
      const tc = gray[r0 + x];
      const tr = gray[r0 + x + 1];
      const ml = gray[r1 + x - 1];
      const mr = gray[r1 + x + 1];
      const bl = gray[r2 + x - 1];
      const bc = gray[r2 + x];
      const br = gray[r2 + x + 1];
      const gx = tr + 2 * mr + br - (tl + 2 * ml + bl);
      const gy = bl + 2 * bc + br - (tl + 2 * tc + tr);
      mag[r1 + x] = Math.hypot(gx, gy);
    }
  }
  return mag;
}

function znccAtShift(
  ref: Float32Array,
  tgt: Float32Array,
  size: number,
  dx: number,
  dy: number,
  margin: number,
): number {
  // Compare ref[y, x] against tgt[y - dy, x - dx] inside safe inner window
  const yStart = margin;
  const yEnd = size - margin;
  const xStart = margin;
  const xEnd = size - margin;
  let sumR = 0;
  let sumT = 0;
  let count = 0;

  for (let y = yStart; y < yEnd; y++) {
    const ry = y * size;
    const ty = (y - dy) * size;
    for (let x = xStart; x < xEnd; x++) {
      sumR += ref[ry + x];
      sumT += tgt[ty + (x - dx)];
      count++;
    }
  }
  if (count <= 0) return 0;
  const meanR = sumR / count;
  const meanT = sumT / count;

  let num = 0;
  let denR = 0;
  let denT = 0;
  for (let y = yStart; y < yEnd; y++) {
    const ry = y * size;
    const ty = (y - dy) * size;
    for (let x = xStart; x < xEnd; x++) {
      const dr = ref[ry + x] - meanR;
      const dt = tgt[ty + (x - dx)] - meanT;
      num += dr * dt;
      denR += dr * dr;
      denT += dt * dt;
    }
  }
  const denom = Math.sqrt(denR * denT);
  if (denom < 1e-6) return 0;
  return num / denom;
}

function translateImageBilinear(img: RgbImage, dx: number, dy: number): RgbImage {
  const { width, height, data } = img;
  const out = new Uint8ClampedArray(width * height * 4);
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < height; y++) {
    const sy = Math.max(0, Math.min(maxY, y - dy));
    const yLo = Math.floor(sy);
    const yHi = Math.min(maxY, yLo + 1);
    const fy = sy - yLo;
    const invFy = 1 - fy;

    for (let x = 0; x < width; x++) {
      const sx = Math.max(0, Math.min(maxX, x - dx));
      const xLo = Math.floor(sx);
      const xHi = Math.min(maxX, xLo + 1);
      const fx = sx - xLo;
      const invFx = 1 - fx;

      const i00 = (yLo * width + xLo) * 4;
      const i01 = (yLo * width + xHi) * 4;
      const i10 = (yHi * width + xLo) * 4;
      const i11 = (yHi * width + xHi) * 4;
      const o = (y * width + x) * 4;

      const w00 = invFy * invFx;
      const w01 = invFy * fx;
      const w10 = fy * invFx;
      const w11 = fy * fx;

      out[o] = Math.round(
        data[i00] * w00 + data[i01] * w01 + data[i10] * w10 + data[i11] * w11,
      );
      out[o + 1] = Math.round(
        data[i00 + 1] * w00 + data[i01 + 1] * w01 + data[i10 + 1] * w10 + data[i11 + 1] * w11,
      );
      out[o + 2] = Math.round(
        data[i00 + 2] * w00 + data[i01 + 2] * w01 + data[i10 + 2] * w10 + data[i11 + 2] * w11,
      );
      out[o + 3] = 255;
    }
  }

  return { width, height, data: out };
}

/**
 * Illumination-invariant coarse-to-fine 2D translation alignment (pure TS, <5 ms).
 * Matches Sobel edge magnitude maps via ZNCC so harsh glare / darkening does not break alignment.
 */
export function alignToReference(
  ref: RgbImage,
  target: RgbImage,
  maxShiftPct = 10,
): AlignmentResult {
  const clampedPct = Math.max(2, Math.min(20, maxShiftPct));

  // Coarse 64x64 Sobel edge-magnitude search
  const coarseSize = 64;
  const maxShift64 = Math.max(2, Math.round((coarseSize * clampedPct) / 100));
  const margin64 = maxShift64 + 2;
  const ref64 = sobelMagnitude(resizeToGray(ref, coarseSize), coarseSize);
  const tgt64 = sobelMagnitude(resizeToGray(target, coarseSize), coarseSize);

  let bestDx64 = 0;
  let bestDy64 = 0;
  let bestScore64 = znccAtShift(ref64, tgt64, coarseSize, 0, 0, margin64);

  for (let dy = -maxShift64; dy <= maxShift64; dy++) {
    for (let dx = -maxShift64; dx <= maxShift64; dx++) {
      if (dx === 0 && dy === 0) continue;
      const sc = znccAtShift(ref64, tgt64, coarseSize, dx, dy, margin64);
      if (sc > bestScore64) {
        bestScore64 = sc;
        bestDx64 = dx;
        bestDy64 = dy;
      }
    }
  }

  // Fine 128x128 Sobel refinement over +-2 px around coarse peak
  const fineSize = 128;
  const maxShift128 = Math.max(4, Math.round((fineSize * clampedPct) / 100));
  const margin128 = maxShift128 + 2;
  const ref128 = sobelMagnitude(resizeToGray(ref, fineSize), fineSize);
  const tgt128 = sobelMagnitude(resizeToGray(target, fineSize), fineSize);

  const zeroScore = znccAtShift(ref128, tgt128, fineSize, 0, 0, margin128);
  let bestDx128 = 0;
  let bestDy128 = 0;
  let bestScore = zeroScore;

  const cx = bestDx64 * 2;
  const cy = bestDy64 * 2;
  for (let dy = cy - 2; dy <= cy + 2; dy++) {
    if (Math.abs(dy) > maxShift128) continue;
    for (let dx = cx - 2; dx <= cx + 2; dx++) {
      if (Math.abs(dx) > maxShift128) continue;
      const sc = znccAtShift(ref128, tgt128, fineSize, dx, dy, margin128);
      if (sc > bestScore) {
        bestScore = sc;
        bestDx128 = dx;
        bestDy128 = dy;
      }
    }
  }

  // Safety gate: only shift when edge structure clearly aligns better than zero shift
  const gain = bestScore - zeroScore;
  if (
    (bestDx128 === 0 && bestDy128 === 0) ||
    bestScore < 0.25 ||
    gain < 0.03
  ) {
    return {
      image: target,
      dx: 0,
      dy: 0,
      applied: false,
      confidence: Math.round(Math.max(0, zeroScore) * 1000) / 1000,
    };
  }

  const dxOut = Math.round((bestDx128 * target.width) / fineSize);
  const dyOut = Math.round((bestDy128 * target.height) / fineSize);
  if (dxOut === 0 && dyOut === 0) {
    return {
      image: target,
      dx: 0,
      dy: 0,
      applied: false,
      confidence: Math.round(Math.max(0, zeroScore) * 1000) / 1000,
    };
  }

  return {
    image: translateImageBilinear(target, dxOut, dyOut),
    dx: dxOut,
    dy: dyOut,
    applied: true,
    confidence: Math.round(Math.max(0, bestScore) * 1000) / 1000,
  };
}
