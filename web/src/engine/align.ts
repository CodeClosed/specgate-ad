import { resizeToGray } from "./spectral";
import type { RgbImage } from "./types";

export interface AlignmentResult {
  readonly image: RgbImage;
  /** Applied horizontal shift in pixels of `target` (positive = shifted right to match ref). */
  readonly dx: number;
  /** Applied vertical shift in pixels of `target` (positive = shifted down to match ref). */
  readonly dy: number;
  /** Applied rotation angle in degrees around image center (positive = counter-clockwise). */
  readonly angleDeg: number;
  /** Recommended symmetric outer-margin trim % (0..22) to exclude shifted/rotated border pixels. */
  readonly borderTrimPct: number;
  readonly applied: boolean;
  /** Zero-mean normalized cross-correlation (ZNCC) score of Sobel edge magnitude at the chosen transform. */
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

function znccRigid(
  ref: Float32Array,
  tgt: Float32Array,
  size: number,
  dx: number,
  dy: number,
  angleDeg: number,
  margin: number,
): number {
  const yStart = margin;
  const yEnd = size - margin;
  const xStart = margin;
  const xEnd = size - margin;
  const cx = (size - 1) * 0.5;
  const cy = (size - 1) * 0.5;
  const rad = (angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  const maxIdx = size - 1;

  // Fast pure-translation path
  if (angleDeg === 0) {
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
    return denom < 1e-6 ? 0 : num / denom;
  }

  // Inverse rigid mapping: for each output pixel (x, y), sample tgt at rotated-back (sx, sy)
  let sumR = 0;
  let sumT = 0;
  let count = 0;
  const sampled = new Float32Array((yEnd - yStart) * (xEnd - xStart));
  let sIdx = 0;

  for (let y = yStart; y < yEnd; y++) {
    const ry = y * size;
    const uy = y - dy - cy;
    for (let x = xStart; x < xEnd; x++) {
      const ux = x - dx - cx;
      const sx = Math.max(0, Math.min(maxIdx, cx + ux * cosA - uy * sinA));
      const sy = Math.max(0, Math.min(maxIdx, cy + ux * sinA + uy * cosA));
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(maxIdx, x0 + 1);
      const y1 = Math.min(maxIdx, y0 + 1);
      const fx = sx - x0;
      const fy = sy - y0;
      const tv =
        tgt[y0 * size + x0] * (1 - fy) * (1 - fx) +
        tgt[y0 * size + x1] * (1 - fy) * fx +
        tgt[y1 * size + x0] * fy * (1 - fx) +
        tgt[y1 * size + x1] * fy * fx;
      sampled[sIdx++] = tv;
      sumR += ref[ry + x];
      sumT += tv;
      count++;
    }
  }
  if (count <= 0) return 0;
  const meanR = sumR / count;
  const meanT = sumT / count;
  let num = 0;
  let denR = 0;
  let denT = 0;
  sIdx = 0;
  for (let y = yStart; y < yEnd; y++) {
    const ry = y * size;
    for (let x = xStart; x < xEnd; x++) {
      const dr = ref[ry + x] - meanR;
      const dt = sampled[sIdx++] - meanT;
      num += dr * dt;
      denR += dr * dr;
      denT += dt * dt;
    }
  }
  const denom = Math.sqrt(denR * denT);
  return denom < 1e-6 ? 0 : num / denom;
}

function transformRigidBilinear(
  img: RgbImage,
  dx: number,
  dy: number,
  angleDeg: number,
): RgbImage {
  const { width, height, data } = img;
  const out = new Uint8ClampedArray(width * height * 4);
  const maxX = width - 1;
  const maxY = height - 1;
  const cx = (width - 1) * 0.5;
  const cy = (height - 1) * 0.5;
  const rad = (angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  for (let y = 0; y < height; y++) {
    const uy = y - dy - cy;
    for (let x = 0; x < width; x++) {
      let sx: number;
      let sy: number;
      if (angleDeg === 0) {
        sx = x - dx;
        sy = y - dy;
      } else {
        const ux = x - dx - cx;
        sx = cx + ux * cosA - uy * sinA;
        sy = cy + ux * sinA + uy * cosA;
      }
      sx = Math.max(0, Math.min(maxX, sx));
      sy = Math.max(0, Math.min(maxY, sy));
      const xLo = Math.floor(sx);
      const yLo = Math.floor(sy);
      const xHi = Math.min(maxX, xLo + 1);
      const yHi = Math.min(maxY, yLo + 1);
      const fx = sx - xLo;
      const fy = sy - yLo;
      const invFx = 1 - fx;
      const invFy = 1 - fy;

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

function computeBorderTrimPct(
  dx: number,
  dy: number,
  angleDeg: number,
  width: number,
  height: number,
): number {
  const shiftFrac = Math.max(Math.abs(dx) / Math.max(1, width), Math.abs(dy) / Math.max(1, height));
  const rotFrac = Math.abs(Math.sin((angleDeg * Math.PI) / 180)) * 0.5;
  // Total symmetric trim percentage covers both sides (x2) with a small 1% safety buffer
  const rawPct = Math.ceil((shiftFrac + rotFrac) * 200 + (shiftFrac + rotFrac > 0 ? 1 : 0));
  return Math.max(0, Math.min(22, rawPct));
}

/**
 * Illumination-invariant coarse-to-fine 2D rigid alignment (translation + small rotation).
 * Matches Sobel edge magnitude maps via ZNCC so glare/darkness shifts do not break alignment,
 * and reports `borderTrimPct` so replicated edge pixels can be auto-trimmed cleanly.
 */
export function alignToReference(
  ref: RgbImage,
  target: RgbImage,
  maxShiftPct = 10,
  maxAngleDeg = 12,
): AlignmentResult {
  const clampedPct = Math.max(2, Math.min(20, maxShiftPct));
  const clampedAngle = Math.max(0, Math.min(20, maxAngleDeg));

  const coarseSize = 64;
  const maxShift64 = Math.max(2, Math.round((coarseSize * clampedPct) / 100));
  const margin64 = maxShift64 + 3;
  const ref64 = sobelMagnitude(resizeToGray(ref, coarseSize), coarseSize);
  const tgt64 = sobelMagnitude(resizeToGray(target, coarseSize), coarseSize);

  // 1) Coarse pure-translation search
  let transDx64 = 0;
  let transDy64 = 0;
  let transScore64 = znccRigid(ref64, tgt64, coarseSize, 0, 0, 0, margin64);
  for (let dy = -maxShift64; dy <= maxShift64; dy++) {
    for (let dx = -maxShift64; dx <= maxShift64; dx++) {
      if (dx === 0 && dy === 0) continue;
      const sc = znccRigid(ref64, tgt64, coarseSize, dx, dy, 0, margin64);
      if (sc > transScore64) {
        transScore64 = sc;
        transDx64 = dx;
        transDy64 = dy;
      }
    }
  }

  // 2) Coarse rotation search only if angle=0 isn't already strongly aligned (keeps fast path <4ms)
  let rotDx64 = transDx64;
  let rotDy64 = transDy64;
  let rotAngle64 = 0;
  let rotScore64 = transScore64;

  if (clampedAngle > 0 && transScore64 < 0.85) {
    for (let ang = -clampedAngle; ang <= clampedAngle; ang += 3) {
      if (ang === 0) continue;
      // Search +-maxShift64 in steps of 2 for speed, then refine +-1 around peak
      let localBestDx = transDx64;
      let localBestDy = transDy64;
      let localBestSc = -1;
      for (let dy = -maxShift64; dy <= maxShift64; dy += 2) {
        for (let dx = -maxShift64; dx <= maxShift64; dx += 2) {
          const sc = znccRigid(ref64, tgt64, coarseSize, dx, dy, ang, margin64);
          if (sc > localBestSc) {
            localBestSc = sc;
            localBestDx = dx;
            localBestDy = dy;
          }
        }
      }
      if (localBestSc > rotScore64) {
        rotScore64 = localBestSc;
        rotDx64 = localBestDx;
        rotDy64 = localBestDy;
        rotAngle64 = ang;
      }
    }
  }

  // 3) Fine 128x128 Sobel refinement
  const fineSize = 128;
  const maxShift128 = Math.max(4, Math.round((fineSize * clampedPct) / 100));
  const margin128 = maxShift128 + 3;
  const ref128 = sobelMagnitude(resizeToGray(ref, fineSize), fineSize);
  const tgt128 = sobelMagnitude(resizeToGray(target, fineSize), fineSize);
  const zeroScore = znccRigid(ref128, tgt128, fineSize, 0, 0, 0, margin128);

  // Best pure translation at 128x128
  let bestTransDx = 0;
  let bestTransDy = 0;
  let bestTransScore = zeroScore;
  const tcx = transDx64 * 2;
  const tcy = transDy64 * 2;
  for (let dy = tcy - 2; dy <= tcy + 2; dy++) {
    if (Math.abs(dy) > maxShift128) continue;
    for (let dx = tcx - 2; dx <= tcx + 2; dx++) {
      if (Math.abs(dx) > maxShift128) continue;
      const sc = znccRigid(ref128, tgt128, fineSize, dx, dy, 0, margin128);
      if (sc > bestTransScore) {
        bestTransScore = sc;
        bestTransDx = dx;
        bestTransDy = dy;
      }
    }
  }

  let bestDx128 = bestTransDx;
  let bestDy128 = bestTransDy;
  let bestAngle = 0;
  let bestScore = bestTransScore;

  // Fine rotation refinement only if coarse rotation beat pure translation
  if (rotAngle64 !== 0 && rotScore64 >= transScore64 + 0.01) {
    let bestRotDx = rotDx64 * 2;
    let bestRotDy = rotDy64 * 2;
    let bestRotAng = rotAngle64;
    let bestRotSc = bestTransScore;
    for (let ang = rotAngle64 - 2; ang <= rotAngle64 + 2; ang += 1) {
      if (ang === 0 || Math.abs(ang) > clampedAngle) continue;
      for (let dy = rotDy64 * 2 - 2; dy <= rotDy64 * 2 + 2; dy += 1) {
        if (Math.abs(dy) > maxShift128) continue;
        for (let dx = rotDx64 * 2 - 2; dx <= rotDx64 * 2 + 2; dx += 1) {
          if (Math.abs(dx) > maxShift128) continue;
          const sc = znccRigid(ref128, tgt128, fineSize, dx, dy, ang, margin128);
          if (sc > bestRotSc) {
            bestRotSc = sc;
            bestRotDx = dx;
            bestRotDy = dy;
            bestRotAng = ang;
          }
        }
      }
    }
    // Only apply rotation when it clearly improves over pure translation
    if (bestRotSc >= bestTransScore + 0.025) {
      bestDx128 = bestRotDx;
      bestDy128 = bestRotDy;
      bestAngle = bestRotAng;
      bestScore = bestRotSc;
    }
  }

  const gain = bestScore - zeroScore;
  if (
    (bestDx128 === 0 && bestDy128 === 0 && bestAngle === 0) ||
    bestScore < 0.25 ||
    gain < 0.03
  ) {
    return {
      image: target,
      dx: 0,
      dy: 0,
      angleDeg: 0,
      borderTrimPct: 0,
      applied: false,
      confidence: Math.round(Math.max(0, zeroScore) * 1000) / 1000,
    };
  }

  const dxOut = Math.round((bestDx128 * target.width) / fineSize);
  const dyOut = Math.round((bestDy128 * target.height) / fineSize);
  if (dxOut === 0 && dyOut === 0 && bestAngle === 0) {
    return {
      image: target,
      dx: 0,
      dy: 0,
      angleDeg: 0,
      borderTrimPct: 0,
      applied: false,
      confidence: Math.round(Math.max(0, zeroScore) * 1000) / 1000,
    };
  }

  return {
    image: transformRigidBilinear(target, dxOut, dyOut, bestAngle),
    dx: dxOut,
    dy: dyOut,
    angleDeg: bestAngle,
    borderTrimPct: computeBorderTrimPct(dxOut, dyOut, bestAngle, target.width, target.height),
    applied: true,
    confidence: Math.round(Math.max(0, bestScore) * 1000) / 1000,
  };
}
