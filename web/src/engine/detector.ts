import {
  bilinearResample2D,
  extractSpectralFeatures,
  fastGaussianBlur2D,
  quantileFast,
  quantileSorted,
  type SpectralFeatures,
} from "./spectral";
import {
  DEFAULT_ENGINE_CONFIG,
  SUBBAND_NAMES,
  type EngineConfig,
  type InspectionResult,
  type NormalStats,
  type RgbImage,
  type SubbandName,
  type SupportBank,
} from "./types";

const SEM_DIM = 16;
const RGB_DIM = 12;

function resolveConfig(config?: Partial<EngineConfig>): EngineConfig {
  return config ? { ...DEFAULT_ENGINE_CONFIG, ...config } : DEFAULT_ENGINE_CONFIG;
}

function knnCosineDistances(
  query: Float32Array,
  qCount: number,
  bank: Float32Array,
  bCount: number,
  dim: number,
  k: number,
  excludeGridSize = 0,
): Float32Array {
  const out = new Float32Array(qCount);
  const kEff = Math.min(k, excludeGridSize > 0 ? Math.max(1, bCount - 9) : bCount);
  const best = kEff > 3 ? new Float64Array(kEff) : null;

  for (let qi = 0; qi < qCount; qi++) {
    const qOff = qi * dim;
    const qy = excludeGridSize > 0 ? (qi / excludeGridSize) | 0 : 0;
    const qx = excludeGridSize > 0 ? qi - qy * excludeGridSize : 0;

    if (kEff <= 3) {
      let b0 = Infinity;
      let b1 = Infinity;
      let b2 = Infinity;
      for (let bi = 0; bi < bCount; bi++) {
        if (excludeGridSize > 0) {
          const by = (bi / excludeGridSize) | 0;
          const bx = bi - by * excludeGridSize;
          if (Math.abs(qy - by) <= 1 && Math.abs(qx - bx) <= 1) continue;
        }
        const bOff = bi * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += query[qOff + d] * bank[bOff + d];
        const dist = 1 - dot;
        if (dist < b0) {
          b2 = b1;
          b1 = b0;
          b0 = dist;
        } else if (dist < b1) {
          b2 = b1;
          b1 = dist;
        } else if (dist < b2) {
          b2 = dist;
        }
      }
      const sum = kEff === 1 ? b0 : kEff === 2 ? b0 + b1 : b0 + b1 + b2;
      out[qi] = Math.max(0, sum / kEff);
      continue;
    }

    best!.fill(Infinity);
    for (let bi = 0; bi < bCount; bi++) {
      if (excludeGridSize > 0) {
        const by = (bi / excludeGridSize) | 0;
        const bx = bi - by * excludeGridSize;
        if (Math.abs(qy - by) <= 1 && Math.abs(qx - bx) <= 1) continue;
      }
      const bOff = bi * dim;
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += query[qOff + d] * bank[bOff + d];
      const dist = 1 - dot;
      if (dist >= best![kEff - 1]) continue;
      let p = kEff - 1;
      while (p > 0 && dist < best![p - 1]) {
        best![p] = best![p - 1];
        p--;
      }
      best![p] = dist;
    }
    let sum = 0;
    for (let t = 0; t < kEff; t++) sum += best![t];
    out[qi] = Math.max(0, sum / kEff);
  }

  return out;
}

function knnL2Distances(
  query: Float32Array,
  qCount: number,
  bank: Float32Array,
  bCount: number,
  dim: number,
  k: number,
  excludeGridSize = 0,
): Float32Array {
  const out = new Float32Array(qCount);
  const kEff = Math.min(k, excludeGridSize > 0 ? Math.max(1, bCount - 9) : bCount);
  const best = kEff > 3 ? new Float64Array(kEff) : null;

  for (let qi = 0; qi < qCount; qi++) {
    const qOff = qi * dim;
    const qy = excludeGridSize > 0 ? (qi / excludeGridSize) | 0 : 0;
    const qx = excludeGridSize > 0 ? qi - qy * excludeGridSize : 0;

    if (kEff <= 3) {
      let b0 = Infinity;
      let b1 = Infinity;
      let b2 = Infinity;
      if (dim === 3) {
        const q0 = query[qOff];
        const q1 = query[qOff + 1];
        const q2 = query[qOff + 2];
        for (let bi = 0; bi < bCount; bi++) {
          if (excludeGridSize > 0) {
            const by = (bi / excludeGridSize) | 0;
            const bx = bi - by * excludeGridSize;
            if (Math.abs(qy - by) <= 1 && Math.abs(qx - bx) <= 1) continue;
          }
          const bOff = bi * 3;
          const d0 = q0 - bank[bOff];
          const d1 = q1 - bank[bOff + 1];
          const d2 = q2 - bank[bOff + 2];
          const sq = d0 * d0 + d1 * d1 + d2 * d2;
          if (sq < b0) {
            b2 = b1;
            b1 = b0;
            b0 = sq;
          } else if (sq < b1) {
            b2 = b1;
            b1 = sq;
          } else if (sq < b2) {
            b2 = sq;
          }
        }
      } else {
        for (let bi = 0; bi < bCount; bi++) {
          if (excludeGridSize > 0) {
            const by = (bi / excludeGridSize) | 0;
            const bx = bi - by * excludeGridSize;
            if (Math.abs(qy - by) <= 1 && Math.abs(qx - bx) <= 1) continue;
          }
          const bOff = bi * dim;
          let sq = 0;
          for (let d = 0; d < dim; d++) {
            const diff = query[qOff + d] - bank[bOff + d];
            sq += diff * diff;
          }
          if (sq < b0) {
            b2 = b1;
            b1 = b0;
            b0 = sq;
          } else if (sq < b1) {
            b2 = b1;
            b1 = sq;
          } else if (sq < b2) {
            b2 = sq;
          }
        }
      }
      const sum =
        kEff === 1
          ? Math.sqrt(b0)
          : kEff === 2
            ? Math.sqrt(b0) + Math.sqrt(b1)
            : Math.sqrt(b0) + Math.sqrt(b1) + Math.sqrt(b2);
      out[qi] = sum / kEff;
      continue;
    }

    best!.fill(Infinity);
    for (let bi = 0; bi < bCount; bi++) {
      if (excludeGridSize > 0) {
        const by = (bi / excludeGridSize) | 0;
        const bx = bi - by * excludeGridSize;
        if (Math.abs(qy - by) <= 1 && Math.abs(qx - bx) <= 1) continue;
      }
      const bOff = bi * dim;
      let sq = 0;
      for (let d = 0; d < dim; d++) {
        const diff = query[qOff + d] - bank[bOff + d];
        sq += diff * diff;
      }
      if (sq >= best![kEff - 1]) continue;
      let p = kEff - 1;
      while (p > 0 && sq < best![p - 1]) {
        best![p] = best![p - 1];
        p--;
      }
      best![p] = sq;
    }

    let sum = 0;
    for (let t = 0; t < kEff; t++) sum += Math.sqrt(best![t]);
    out[qi] = sum / kEff;
  }

  return out;
}

/** Tail-robust internal self-match calibration: LOSO (K>=2) or 3x3-excluded non-local self-match (K=1). */
function internalSelfMatch(
  perShot: readonly Float32Array[],
  patchCount: number,
  dim: number,
  metric: "cosine" | "l2",
  knnK: number,
  gridSize: number,
): NormalStats {
  const kShots = perShot.length;
  const allResiduals = new Float32Array(kShots * patchCount);

  if (kShots >= 2) {
    const othersCount = (kShots - 1) * patchCount;
    const others = new Float32Array(othersCount * dim);

    for (let idx = 0; idx < kShots; idx++) {
      let writeOff = 0;
      for (let j = 0; j < kShots; j++) {
        if (j === idx) continue;
        others.set(perShot[j], writeOff);
        writeOff += patchCount * dim;
      }
      const r =
        metric === "cosine"
          ? knnCosineDistances(perShot[idx], patchCount, others, othersCount, dim, knnK)
          : knnL2Distances(perShot[idx], patchCount, others, othersCount, dim, knnK);
      allResiduals.set(r, idx * patchCount);
    }
  } else {
    const r =
      metric === "cosine"
        ? knnCosineDistances(perShot[0], patchCount, perShot[0], patchCount, dim, knnK, gridSize)
        : knnL2Distances(perShot[0], patchCount, perShot[0], patchCount, dim, knnK, gridSize);
    allResiduals.set(r, 0);
  }

  const n = allResiduals.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += allResiduals[i];
  const mu = sum / Math.max(1, n);

  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = allResiduals[i] - mu;
    sq += d * d;
  }
  const std = Math.sqrt(sq / Math.max(1, n));

  const sorted = new Float32Array(allResiduals);
  sorted.sort();
  const q95 = quantileSorted(sorted, 0.95);
  const sigma = Math.max(std, (q95 - mu) / 1.645);
  return { mu, sigma };
}

function computeSobel(gray: Float32Array, size: number): {
  gx: Float32Array;
  gy: Float32Array;
  mag: Float32Array;
} {
  const gx = new Float32Array(size * size);
  const gy = new Float32Array(size * size);
  const mag = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const ym1 = y > 0 ? y - 1 : 0;
    const yp1 = y + 1 < size ? y + 1 : size - 1;
    for (let x = 0; x < size; x++) {
      const xm1 = x > 0 ? x - 1 : 0;
      const xp1 = x + 1 < size ? x + 1 : size - 1;

      const tl = gray[ym1 * size + xm1];
      const tc = gray[ym1 * size + x];
      const tr = gray[ym1 * size + xp1];
      const ml = gray[y * size + xm1];
      const mr = gray[y * size + xp1];
      const bl = gray[yp1 * size + xm1];
      const bc = gray[yp1 * size + x];
      const br = gray[yp1 * size + xp1];

      const dx = (tr + 2 * mr + br - (tl + 2 * ml + bl)) * 0.25;
      const dy = (bl + 2 * bc + br - (tl + 2 * tc + tr)) * 0.25;
      const idx = y * size + x;
      gx[idx] = Math.abs(dx);
      gy[idx] = Math.abs(dy);
      mag[idx] = Math.hypot(dx, dy);
    }
  }

  return { gx, gy, mag };
}

/** Browser-native L2-normalized multi-scale color + gradient semantic patch descriptor (16x16 grid). */
function extractSemanticGrid(
  r: Float32Array,
  g: Float32Array,
  b: Float32Array,
  gray: Float32Array,
  workSize: number,
  gridSize: number,
): Float32Array {
  const { gx, gy, mag } = computeSobel(gray, workSize);
  const cell = Math.floor(workSize / gridSize);
  const halfCtx = cell;
  const out = new Float32Array(gridSize * gridSize * SEM_DIM);

  for (let py = 0; py < gridSize; py++) {
    const y0 = py * cell;
    const y1 = y0 + cell;
    const cy0 = Math.max(0, y0 - (halfCtx >> 1));
    const cy1 = Math.min(workSize, y1 + (halfCtx >> 1));

    for (let px = 0; px < gridSize; px++) {
      const x0 = px * cell;
      const x1 = x0 + cell;
      const cx0 = Math.max(0, x0 - (halfCtx >> 1));
      const cx1 = Math.min(workSize, x1 + (halfCtx >> 1));

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let sumL = 0;
      let sumL2 = 0;
      let sumGx = 0;
      let sumGy = 0;
      let sumMag = 0;
      let top1Mag = 0;
      let top2Mag = 0;

      const innerCount = (y1 - y0) * (x1 - x0);
      for (let y = y0; y < y1; y++) {
        const row = y * workSize;
        for (let x = x0; x < x1; x++) {
          const idx = row + x;
          sumR += r[idx];
          sumG += g[idx];
          sumB += b[idx];
          const lv = gray[idx];
          sumL += lv;
          sumL2 += lv * lv;
          sumGx += gx[idx];
          sumGy += gy[idx];
          const mv = mag[idx];
          sumMag += mv;
          if (mv >= top1Mag) {
            top2Mag = top1Mag;
            top1Mag = mv;
          } else if (mv > top2Mag) {
            top2Mag = mv;
          }
        }
      }

      const mr = sumR / innerCount;
      const mg = sumG / innerCount;
      const mb = sumB / innerCount;
      const ml = sumL / innerCount;
      const stdL = Math.sqrt(Math.max(0, sumL2 / innerCount - ml * ml));

      let cR = 0;
      let cG = 0;
      let cB = 0;
      let cMag = 0;
      let cMag2 = 0;
      let cCount = 0;
      for (let y = cy0; y < cy1; y++) {
        const row = y * workSize;
        for (let x = cx0; x < cx1; x++) {
          const idx = row + x;
          cR += r[idx];
          cG += g[idx];
          cB += b[idx];
          const mv = mag[idx];
          cMag += mv;
          cMag2 += mv * mv;
          cCount++;
        }
      }

      const cmr = cR / cCount;
      const cmg = cG / cCount;
      const cmb = cB / cCount;
      const cmMag = cMag / cCount;
      const cStdMag = Math.sqrt(Math.max(0, cMag2 / cCount - cmMag * cmMag));

      const o = (py * gridSize + px) * SEM_DIM;
      // Add small stable anchor so flat dark backgrounds stay well-conditioned under L2 norm
      out[o] = mr;
      out[o + 1] = mg;
      out[o + 2] = mb;
      out[o + 3] = cmr * 0.75;
      out[o + 4] = cmg * 0.75;
      out[o + 5] = cmb * 0.75;
      out[o + 6] = ml * 0.85;
      out[o + 7] = stdL * 2.2;
      out[o + 8] = (sumGx / innerCount) * 2.6;
      out[o + 9] = (sumGy / innerCount) * 2.6;
      out[o + 10] = (sumMag / innerCount) * 2.4;
      out[o + 11] = 0.5 * (top1Mag + top2Mag) * 1.4;
      out[o + 12] = cmMag * 1.6;
      out[o + 13] = cStdMag * 1.8;
      out[o + 14] = (mr - ml) * 1.8;
      out[o + 15] = (mb - ml) * 1.8;

      let normSq = 0;
      for (let d = 0; d < SEM_DIM; d++) normSq += out[o + d] * out[o + d];
      const invNorm = 1 / Math.sqrt(normSq + 1e-6);
      for (let d = 0; d < SEM_DIM; d++) out[o + d] *= invNorm;
    }
  }

  return out;
}

/** Raw 2x2 sub-quadrant RGB patch descriptor (baseline with zero Retinex/wavelet invariance). */
function extractRgbGrid(
  r: Float32Array,
  g: Float32Array,
  b: Float32Array,
  workSize: number,
  gridSize: number,
): Float32Array {
  const cell = Math.floor(workSize / gridSize);
  const sub = Math.max(1, cell >> 1);
  const out = new Float32Array(gridSize * gridSize * RGB_DIM);

  for (let py = 0; py < gridSize; py++) {
    for (let px = 0; px < gridSize; px++) {
      const o = (py * gridSize + px) * RGB_DIM;
      let qIdx = 0;
      for (let qy = 0; qy < 2; qy++) {
        for (let qx = 0; qx < 2; qx++) {
          const y0 = py * cell + qy * sub;
          const x0 = px * cell + qx * sub;
          let sr = 0;
          let sg = 0;
          let sb = 0;
          let cnt = 0;
          for (let y = y0; y < y0 + sub && y < workSize; y++) {
            const row = y * workSize;
            for (let x = x0; x < x0 + sub && x < workSize; x++) {
              sr += r[row + x];
              sg += g[row + x];
              sb += b[row + x];
              cnt++;
            }
          }
          const inv = 1 / Math.max(1, cnt);
          out[o + qIdx * 3] = sr * inv;
          out[o + qIdx * 3 + 1] = sg * inv;
          out[o + qIdx * 3 + 2] = sb * inv;
          qIdx++;
        }
      }
    }
  }

  return out;
}

function concatFloatArrays(arrays: readonly Float32Array[]): Float32Array {
  let total = 0;
  for (const a of arrays) total += a.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

function computeBandSpread(bank: Float32Array, patchCount: number): number {
  let m0 = 0;
  let m1 = 0;
  let m2 = 0;
  for (let i = 0; i < patchCount; i++) {
    const o = i * 3;
    m0 += bank[o];
    m1 += bank[o + 1];
    m2 += bank[o + 2];
  }
  const inv = 1 / Math.max(1, patchCount);
  m0 *= inv;
  m1 *= inv;
  m2 *= inv;

  let sqSum = 0;
  for (let i = 0; i < patchCount; i++) {
    const o = i * 3;
    const d0 = bank[o] - m0;
    const d1 = bank[o + 1] - m1;
    const d2 = bank[o + 2] - m2;
    sqSum += d0 * d0 + d1 * d1 + d2 * d2;
  }
  return Math.sqrt(sqSum * inv + 1e-12);
}

function computeBoxFilter(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  if (radius <= 0) return new Float32Array(src);
  const k = 2 * radius + 1;
  const invK = 1 / k;

  const reflectIdx = (i: number, limit: number): number => {
    if (i < 0) return Math.min(limit - 1, -i);
    if (i >= limit) return Math.max(0, 2 * (limit - 1) - i);
    return i;
  };

  // Horizontal pass
  const horiz = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let t = -radius; t <= radius; t++) {
      sum += src[row + reflectIdx(t, w)];
    }
    horiz[row] = sum * invK;
    for (let x = 1; x < w; x++) {
      const addIdx = reflectIdx(x + radius, w);
      const subIdx = reflectIdx(x - radius - 1, w);
      sum += src[row + addIdx] - src[row + subIdx];
      horiz[row + x] = sum * invK;
    }
  }

  // Vertical pass
  const out = new Float32Array(w * h);
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let t = -radius; t <= radius; t++) {
      sum += horiz[reflectIdx(t, h) * w + x];
    }
    out[x] = sum * invK;
    for (let y = 1; y < h; y++) {
      const addRow = reflectIdx(y + radius, h) * w;
      const subRow = reflectIdx(y - radius - 1, h) * w;
      sum += horiz[addRow + x] - horiz[subRow + x];
      out[y * w + x] = sum * invK;
    }
  }

  return out;
}

/** Closed-form O(N) edge-preserving Guided Filter (He et al., TPAMI 2013). */
function fastGuidedFilter(
  guide: Float32Array,
  src: Float32Array,
  w: number,
  h: number,
  radius: number,
  eps: number,
): Float32Array {
  const n = w * h;
  const meanI = computeBoxFilter(guide, w, h, radius);
  const meanP = computeBoxFilter(src, w, h, radius);

  const ip = new Float32Array(n);
  const ii = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    ip[i] = guide[i] * src[i];
    ii[i] = guide[i] * guide[i];
  }
  const meanIP = computeBoxFilter(ip, w, h, radius);
  const meanII = computeBoxFilter(ii, w, h, radius);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const covIP = meanIP[i] - meanI[i] * meanP[i];
    const varI = Math.max(0, meanII[i] - meanI[i] * meanI[i]);
    const ai = covIP / (varI + eps);
    a[i] = ai;
    b[i] = meanP[i] - ai * meanI[i];
  }

  const meanA = computeBoxFilter(a, w, h, radius);
  const meanB = computeBoxFilter(b, w, h, radius);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = meanA[i] * guide[i] + meanB[i];
    out[i] = v > 0 ? v : 0;
  }
  return out;
}

function morphExtremum(
  src: Float32Array,
  w: number,
  h: number,
  kernelSize: number,
  isMax: boolean,
): Float32Array {
  if (kernelSize <= 1) return new Float32Array(src);
  const r = kernelSize >> 1;
  const temp = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  // Fast interior horizontal pass without Math.min/max branching
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < r; x++) {
      let best = src[row + x];
      const x1 = Math.min(w - 1, x + r);
      for (let sx = 0; sx <= x1; sx++) {
        const v = src[row + sx];
        if (isMax ? v > best : v < best) best = v;
      }
      temp[row + x] = best;
    }
    if (r === 1) {
      for (let x = 1; x < w - 1; x++) {
        const a = src[row + x - 1];
        const b = src[row + x];
        const c = src[row + x + 1];
        temp[row + x] = isMax ? Math.max(a, b, c) : Math.min(a, b, c);
      }
    } else if (r === 2) {
      for (let x = 2; x < w - 2; x++) {
        const a = src[row + x - 2];
        const b = src[row + x - 1];
        const c = src[row + x];
        const d = src[row + x + 1];
        const e = src[row + x + 2];
        temp[row + x] = isMax ? Math.max(a, b, c, d, e) : Math.min(a, b, c, d, e);
      }
    } else {
      for (let x = r; x < w - r; x++) {
        let best = src[row + x - r];
        for (let sx = x - r + 1; sx <= x + r; sx++) {
          const v = src[row + sx];
          if (isMax ? v > best : v < best) best = v;
        }
        temp[row + x] = best;
      }
    }
    for (let x = Math.max(r, w - r); x < w; x++) {
      let best = src[row + x];
      const x0 = Math.max(0, x - r);
      for (let sx = x0; sx < w; sx++) {
        const v = src[row + sx];
        if (isMax ? v > best : v < best) best = v;
      }
      temp[row + x] = best;
    }
  }

  // Fast interior vertical pass
  for (let y = 0; y < r; y++) {
    const outRow = y * w;
    const y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      let best = temp[x];
      for (let sy = 1; sy <= y1; sy++) {
        const v = temp[sy * w + x];
        if (isMax ? v > best : v < best) best = v;
      }
      out[outRow + x] = best;
    }
  }
  if (r === 1) {
    for (let y = 1; y < h - 1; y++) {
      const r0 = (y - 1) * w;
      const r1 = y * w;
      const r2 = (y + 1) * w;
      for (let x = 0; x < w; x++) {
        const a = temp[r0 + x];
        const b = temp[r1 + x];
        const c = temp[r2 + x];
        out[r1 + x] = isMax ? Math.max(a, b, c) : Math.min(a, b, c);
      }
    }
  } else if (r === 2) {
    for (let y = 2; y < h - 2; y++) {
      const r0 = (y - 2) * w;
      const r1 = (y - 1) * w;
      const r2 = y * w;
      const r3 = (y + 1) * w;
      const r4 = (y + 2) * w;
      for (let x = 0; x < w; x++) {
        const a = temp[r0 + x];
        const b = temp[r1 + x];
        const c = temp[r2 + x];
        const d = temp[r3 + x];
        const e = temp[r4 + x];
        out[r2 + x] = isMax ? Math.max(a, b, c, d, e) : Math.min(a, b, c, d, e);
      }
    }
  } else {
    for (let y = r; y < h - r; y++) {
      const outRow = y * w;
      for (let x = 0; x < w; x++) {
        let best = temp[(y - r) * w + x];
        for (let sy = y - r + 1; sy <= y + r; sy++) {
          const v = temp[sy * w + x];
          if (isMax ? v > best : v < best) best = v;
        }
        out[outRow + x] = best;
      }
    }
  }
  for (let y = Math.max(r, h - r); y < h; y++) {
    const outRow = y * w;
    const y0 = Math.max(0, y - r);
    for (let x = 0; x < w; x++) {
      let best = temp[y0 * w + x];
      for (let sy = y0 + 1; sy < h; sy++) {
        const v = temp[sy * w + x];
        if (isMax ? v > best : v < best) best = v;
      }
      out[outRow + x] = best;
    }
  }

  return out;
}

function morphDilate(src: Float32Array, w: number, h: number, kernelSize: number): Float32Array {
  return morphExtremum(src, w, h, kernelSize, true);
}

function morphErode(src: Float32Array, w: number, h: number, kernelSize: number): Float32Array {
  return morphExtremum(src, w, h, kernelSize, false);
}

function morphOpen(src: Float32Array, w: number, h: number, k: number): Float32Array {
  return morphDilate(morphErode(src, w, h, k), w, h, k);
}

function morphClose(src: Float32Array, w: number, h: number, k: number): Float32Array {
  return morphErode(morphDilate(src, w, h, k), w, h, k);
}

function combinedTopHat(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  const k = 2 * radius + 1;
  const opened = morphOpen(src, w, h, k);
  const closed = morphClose(src, w, h, k);
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const wth = Math.max(0, src[i] - opened[i]);
    const bth = Math.max(0, closed[i] - src[i]);
    out[i] = wth + bth;
  }
  return out;
}

function robust01Norm(src: Float32Array, eps = 1e-6): Float32Array {
  const hi = quantileFast(src, 0.99);
  const denom = hi + eps;
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const v = src[i] / denom;
    out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return out;
}

function topQMean(map: Float32Array, topQ: number): number {
  const k = Math.max(1, Math.round(map.length * topQ));
  const thr = quantileFast(map, Math.max(0, 1 - k / map.length));
  let sum = 0;
  let count = 0;
  for (let i = 0; i < map.length; i++) {
    if (map[i] >= thr) {
      sum += map[i];
      count++;
    }
  }
  return count > 0 ? sum / count : thr;
}

function softmaxNegative(floors: Record<SubbandName, number>, tau: number): Record<SubbandName, number> {
  const vals = SUBBAND_NAMES.map((n) => floors[n]);
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const logits = vals.map((v) => -tau * (v / (mean + 1e-6)));
  const maxLogit = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const out = {} as Record<SubbandName, number>;
  SUBBAND_NAMES.forEach((n, idx) => {
    out[n] = exps[idx] / sumExp;
  });
  return out;
}

function scoreSpectralGrid(
  subbandGrids: Record<SubbandName, Float32Array>,
  specBanks: Record<SubbandName, Float32Array>,
  specStats: Record<SubbandName, NormalStats>,
  gateWeights: Record<SubbandName, number>,
  patchCount: number,
  totalBankCount: number,
  cfg: EngineConfig,
  excludeGridSize = 0,
): Float32Array {
  const zSpec = new Float32Array(patchCount);
  for (const name of SUBBAND_NAMES) {
    const wb = gateWeights[name];
    if (wb <= 0) continue;
    const d = knnL2Distances(
      subbandGrids[name],
      patchCount,
      specBanks[name],
      totalBankCount,
      3,
      cfg.knnK,
      excludeGridSize,
    );
    const { mu, sigma } = specStats[name];
    const denom = Math.max(sigma, cfg.zscoreSigmaFloor);
    for (let i = 0; i < patchCount; i++) {
      let zb = Math.max(0, (d[i] - mu) / denom);
      if (cfg.spectralZCap > 0) {
        zb = cfg.spectralZCap * Math.tanh(zb / cfg.spectralZCap);
      }
      zSpec[i] += wb * zb;
    }
  }
  return zSpec;
}

function computeUniformWeights(): Record<SubbandName, number> {
  const w = {} as Record<SubbandName, number>;
  const val = 1 / SUBBAND_NAMES.length;
  for (const n of SUBBAND_NAMES) w[n] = val;
  return w;
}

function computeZeroWeights(): Record<SubbandName, number> {
  const w = {} as Record<SubbandName, number>;
  for (const n of SUBBAND_NAMES) w[n] = 0;
  return w;
}

function median9(a0: number, a1: number, a2: number, a3: number, a4: number, a5: number, a6: number, a7: number, a8: number): number {
  const arr = [a0, a1, a2, a3, a4, a5, a6, a7, a8];
  arr.sort((x, y) => x - y);
  return arr[4];
}

function measureImpulseRate(img: RgbImage): number {
  const { width, height, data } = img;
  if (width < 3 || height < 3) return 0;
  let spikes = 0;
  // Fast stride-2 check keeps overhead <0.3ms on 256x256 images
  let total = 0;
  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const o = (y * width + x) * 4;
      const r = data[o];
      const g = data[o + 1];
      const b = data[o + 2];
      total++;
      const isRail = r <= 8 || r >= 247 || g <= 8 || g >= 247 || b <= 8 || b >= 247;
      if (!isRail) continue;
      // Check against luminance of 4-neighborhood median estimate quickly
      const cL = 0.299 * r + 0.587 * g + 0.114 * b;
      const nb = (nx: number, ny: number) => {
        const i = (ny * width + nx) * 4;
        return 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      };
      const m = median9(
        nb(x - 1, y - 1), nb(x, y - 1), nb(x + 1, y - 1),
        nb(x - 1, y),     cL,           nb(x + 1, y),
        nb(x - 1, y + 1), nb(x, y + 1), nb(x + 1, y + 1),
      );
      if (Math.abs(cL - m) > 18) spikes++;
    }
  }
  return total > 0 ? spikes / total : 0;
}

/** v0.4 Selective 3x3 impulse denoiser: touches ONLY isolated rail-spike pixels when rate spikes. */
function selectiveImpulseDenoise(img: RgbImage, refImpulseRate: number): RgbImage {
  const rate = measureImpulseRate(img);
  if (rate <= refImpulseRate + 0.004) return img;
  const { width, height, data } = img;
  const out = new Uint8ClampedArray(data);
  for (let y = 0; y < height; y++) {
    const ym1 = y > 0 ? y - 1 : 0;
    const yp1 = y + 1 < height ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const xm1 = x > 0 ? x - 1 : 0;
      const xp1 = x + 1 < width ? x + 1 : width - 1;
      const o = (y * width + x) * 4;
      const r = data[o];
      const g = data[o + 1];
      const b = data[o + 2];
      const isRail = r <= 8 || r >= 247 || g <= 8 || g >= 247 || b <= 8 || b >= 247;
      if (!isRail) continue;
      for (let c = 0; c < 3; c++) {
        const m = median9(
          data[(ym1 * width + xm1) * 4 + c],
          data[(ym1 * width + x) * 4 + c],
          data[(ym1 * width + xp1) * 4 + c],
          data[(y * width + xm1) * 4 + c],
          data[o + c],
          data[(y * width + xp1) * 4 + c],
          data[(yp1 * width + xm1) * 4 + c],
          data[(yp1 * width + x) * 4 + c],
          data[(yp1 * width + xp1) * 4 + c],
        );
        if (Math.abs(data[o + c] - m) > 18) out[o + c] = m;
      }
    }
  }
  return { width, height, data: out };
}

function computeHh1Mad(hh1: Float32Array): number {
  if (hh1.length === 0) return 0.02;
  const med = quantileFast(hh1, 0.5);
  const absDev = new Float32Array(hh1.length);
  for (let i = 0; i < hh1.length; i++) absDev[i] = Math.abs(hh1[i] - med);
  return 1.4826 * quantileFast(absDev, 0.5);
}

/** v0.4 Anomaly-edge coherence confidence in [0, 1] (keeps diffuse/translucent anomalies smooth). */
function computeSharpnessConfidence(
  reflectance: Float32Array,
  smoothUp: Float32Array,
  size: number,
): number {
  const { mag } = computeSobel(reflectance, size);
  const edgeNorm = robust01Norm(mag);
  const coreNorm = robust01Norm(smoothUp);
  let num = 0;
  let den = 0;
  let bgSum = 0;
  for (let i = 0; i < edgeNorm.length; i++) {
    const w = coreNorm[i] * coreNorm[i];
    num += edgeNorm[i] * w;
    den += w;
    bgSum += edgeNorm[i];
  }
  const anomEdge = num / (den + 1e-5);
  const bgEdge = bgSum / Math.max(1, edgeNorm.length) + 1e-5;
  return Math.max(0, Math.min(1, (anomEdge / bgEdge - 0.65) / 0.65));
}

/** Outlier-resistant LOSO cutoff calibration shared across SpecGate-AD and both baselines. */
function calibrateThresholdFromScores(scores: readonly number[], kShots: number): number {
  if (scores.length === 0) return 1.85;
  const s = [...scores].sort((a, b) => a - b);
  if (kShots <= 1 || s.length === 1) {
    return Math.max(1.85, s[0] * 1.15 + 0.35);
  }
  if (kShots === 2 || s.length === 2) {
    return Math.max(1.2, s[s.length - 1] * 1.18 + 0.25);
  }
  if (kShots === 3 || s.length === 3) {
    const robust = 0.5 * (s[1] + s[2]);
    return Math.max(0.75, robust * 1.18 + 0.22);
  }
  // K >= 4: drop the single noisiest outlier reference shot
  const robust = s[s.length - 2];
  return Math.max(0.55, robust * 1.18 + 0.2);
}

/** Enroll 1..K normal Reference Photos and calibrate Self-Check Baseline + Smart Volume Knobs.
 * Optionally accepts pre-computed L2-normalized semantic grids (e.g. 16x16x384 DINOv2 ViT-S/14).
 */
export function enrollSupport(
  normals: readonly RgbImage[],
  config?: Partial<EngineConfig>,
  externalSemGrids?: readonly Float32Array[],
): SupportBank {
  if (normals.length === 0) {
    throw new Error("enrollSupport requires at least one normal reference image.");
  }

  const cfg = resolveConfig(config);
  const { workSize, gridSize } = cfg;
  const patchCount = gridSize * gridSize;
  const kShots = normals.length;
  const totalBankCount = kShots * patchCount;
  const useExternalSem = Boolean(externalSemGrids && externalSemGrids.length === kShots);
  const semDim = useExternalSem
    ? Math.floor(externalSemGrids![0].length / patchCount)
    : SEM_DIM;

  const semShots: Float32Array[] = [];
  const rgbShots: Float32Array[] = [];
  const specShotsByBand = {} as Record<SubbandName, Float32Array[]>;
  const naiveShotsByBand = {} as Record<SubbandName, Float32Array[]>;
  let refImpulseRate = 0;
  let refHh1MadSum = 0;
  for (const name of SUBBAND_NAMES) {
    specShotsByBand[name] = [];
    naiveShotsByBand[name] = [];
  }

  for (let i = 0; i < kShots; i++) {
    const img = normals[i];
    const impRate = measureImpulseRate(img);
    if (impRate > refImpulseRate) refImpulseRate = impRate;
    const specMain = extractSpectralFeatures(img, {
      workSize,
      gridSize,
      retinexSigmas: cfg.retinexSigmas,
      retinexEps: cfg.retinexEps,
      useRetinex: cfg.useRetinex,
    });
    refHh1MadSum += computeHh1Mad(specMain.level1Details.HH1);
    const specNoRet = cfg.useRetinex
      ? extractSpectralFeatures(img, {
          workSize,
          gridSize,
          retinexSigmas: cfg.retinexSigmas,
          retinexEps: cfg.retinexEps,
          useRetinex: false,
        })
      : specMain;

    semShots.push(
      useExternalSem
        ? externalSemGrids![i]
        : extractSemanticGrid(specMain.r, specMain.g, specMain.b, specMain.gray, workSize, gridSize),
    );
    rgbShots.push(extractRgbGrid(specMain.r, specMain.g, specMain.b, workSize, gridSize));
    for (const name of SUBBAND_NAMES) {
      specShotsByBand[name].push(specMain.subbandGrids[name]);
      naiveShotsByBand[name].push(specNoRet.subbandGrids[name]);
    }
  }

  const semBank = concatFloatArrays(semShots);
  const semStats = internalSelfMatch(semShots, patchCount, semDim, "cosine", cfg.knnK, gridSize);

  const rgbBank = concatFloatArrays(rgbShots);
  const rgbStats = internalSelfMatch(rgbShots, patchCount, RGB_DIM, "l2", cfg.knnK, gridSize);

  const specBanks = {} as Record<SubbandName, Float32Array>;
  const specStats = {} as Record<SubbandName, NormalStats>;
  const naiveWaveletBanks = {} as Record<SubbandName, Float32Array>;
  const naiveWaveletStats = {} as Record<SubbandName, NormalStats>;
  const noiseFloors = {} as Record<SubbandName, number>;

  for (const name of SUBBAND_NAMES) {
    specBanks[name] = concatFloatArrays(specShotsByBand[name]);
    const stats = internalSelfMatch(specShotsByBand[name], patchCount, 3, "l2", cfg.knnK, gridSize);
    specStats[name] = stats;
    const spread = computeBandSpread(specBanks[name], totalBankCount);
    noiseFloors[name] = (stats.mu + stats.sigma) / (spread + 0.05);

    naiveWaveletBanks[name] = concatFloatArrays(naiveShotsByBand[name]);
    naiveWaveletStats[name] = internalSelfMatch(
      naiveShotsByBand[name],
      patchCount,
      3,
      "l2",
      cfg.knnK,
      gridSize,
    );
  }

  const gateWeights = !cfg.useSpectral
    ? computeZeroWeights()
    : cfg.useVarianceGate
      ? softmaxNegative(noiseFloors, cfg.gateTemperature)
      : computeUniformWeights();

  // Calibrate decoupled imageScore threshold directly from internal normal self-check residuals
  const uniformWeights = computeUniformWeights();
  const normalScores: number[] = [];
  const naiveScores: number[] = [];
  const rgbScores: number[] = [];

  // Use robust 95th percentile for K=1 non-local self-match so a unique landmark
  // (e.g., an IC pin-1 dot or isolated PCB pad) does not distort normal threshold calibration.
  const selfScore = (map: Float32Array): number => {
    if (kShots === 1) {
      return quantileFast(map, 0.95);
    }
    return topQMean(map, cfg.imageScoreTopQ);
  };

  for (let i = 0; i < kShots; i++) {
    const exclude = kShots === 1 ? gridSize : 0;
    const otherSem = kShots === 1 ? semBank : concatFloatArrays(semShots.filter((_, j) => j !== i));
    const otherRgb = kShots === 1 ? rgbBank : concatFloatArrays(rgbShots.filter((_, j) => j !== i));
    const otherCount = kShots === 1 ? patchCount : (kShots - 1) * patchCount;

    const dSem = knnCosineDistances(semShots[i], patchCount, otherSem, otherCount, semDim, cfg.knnK, exclude);
    const zSem = new Float32Array(patchCount);
    const semDenom = Math.max(semStats.sigma, cfg.zscoreSigmaFloor);
    for (let p = 0; p < patchCount; p++) zSem[p] = Math.max(0, (dSem[p] - semStats.mu) / semDenom);

    const coarse = new Float32Array(patchCount);
    if (cfg.useSpectral) {
      const otherSpec = {} as Record<SubbandName, Float32Array>;
      const qSpec = {} as Record<SubbandName, Float32Array>;
      for (const n of SUBBAND_NAMES) {
        qSpec[n] = specShotsByBand[n][i];
        otherSpec[n] =
          kShots === 1
            ? specBanks[n]
            : concatFloatArrays(specShotsByBand[n].filter((_, j) => j !== i));
      }
      const zSpec = scoreSpectralGrid(
        qSpec,
        otherSpec,
        specStats,
        gateWeights,
        patchCount,
        otherCount,
        cfg,
        exclude,
      );
      for (let p = 0; p < patchCount; p++) {
        coarse[p] = cfg.fusionAlpha * zSem[p] + (1 - cfg.fusionAlpha) * zSpec[p];
      }
    } else {
      coarse.set(zSem);
    }

    const coarseUp = bilinearResample2D(coarse, gridSize, gridSize, workSize, workSize);
    const smooth = fastGaussianBlur2D(coarseUp, workSize, workSize, Math.max(1.0, cfg.gaussianSigmaFallback));
    normalScores.push(selfScore(smooth));

    // Naive wavelet baseline self-score
    const otherNaive = {} as Record<SubbandName, Float32Array>;
    const qNaive = {} as Record<SubbandName, Float32Array>;
    for (const n of SUBBAND_NAMES) {
      qNaive[n] = naiveShotsByBand[n][i];
      otherNaive[n] =
        kShots === 1
          ? naiveWaveletBanks[n]
          : concatFloatArrays(naiveShotsByBand[n].filter((_, j) => j !== i));
    }
    const zNaiveSpec = scoreSpectralGrid(
      qNaive,
      otherNaive,
      naiveWaveletStats,
      uniformWeights,
      patchCount,
      otherCount,
      cfg,
      exclude,
    );
    const naiveGrid = new Float32Array(patchCount);
    for (let p = 0; p < patchCount; p++) {
      naiveGrid[p] = 0.75 * zSem[p] + 0.25 * zNaiveSpec[p];
    }
    const naiveSmooth = fastGaussianBlur2D(
      bilinearResample2D(naiveGrid, gridSize, gridSize, workSize, workSize),
      workSize,
      workSize,
      Math.max(1.0, cfg.gaussianSigmaFallback),
    );
    naiveScores.push(selfScore(naiveSmooth));

    const dRgb = knnL2Distances(rgbShots[i], patchCount, otherRgb, otherCount, RGB_DIM, cfg.knnK, exclude);
    const zRgb = new Float32Array(patchCount);
    const rgbDenom = Math.max(rgbStats.sigma, cfg.zscoreSigmaFloor);
    for (let p = 0; p < patchCount; p++) zRgb[p] = Math.max(0, (dRgb[p] - rgbStats.mu) / rgbDenom);
    const rgbSmooth = fastGaussianBlur2D(
      bilinearResample2D(zRgb, gridSize, gridSize, workSize, workSize),
      workSize,
      workSize,
      Math.max(1.0, cfg.gaussianSigmaFallback),
    );
    rgbScores.push(selfScore(rgbSmooth));
  }

  const threshold = calibrateThresholdFromScores(normalScores, kShots);
  const naiveThreshold = calibrateThresholdFromScores(naiveScores, kShots);
  const rgbThreshold = calibrateThresholdFromScores(rgbScores, kShots);

  return {
    config: cfg,
    shotCount: kShots,
    workSize,
    gridSize,
    semDim,
    semBank,
    semStats,
    specBanks,
    specStats,
    noiseFloors,
    gateWeights,
    threshold,
    naiveWaveletBanks,
    naiveWaveletStats,
    naiveSemStats: semStats,
    rgbBank,
    rgbStats,
    rgbThreshold,
    naiveThreshold,
    refImpulseRate,
    refHh1Mad: refHh1MadSum / Math.max(1, kShots),
  };
}

function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function normalizeRetinexForDisplay(reflectance: Float32Array): Float32Array {
  const out = new Float32Array(reflectance.length);
  const inv7 = 1 / 7;
  for (let i = 0; i < reflectance.length; i++) {
    const v = (reflectance[i] + 3.5) * inv7;
    out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return out;
}

function buildPlainSummary(
  verdict: "PASS" | "DEFECT",
  defectAreaPct: number,
  l1Share: number,
  l2Share: number,
  l3Share: number,
  cfg: EngineConfig,
): string {
  if (verdict === "PASS") {
    return "No unusual scratches, cracks, or stains exceeded normal variation across the reference photos.";
  }
  const areaText = defectAreaPct < 1 ? "under 1%" : `${defectAreaPct.toFixed(1)}%`;
  const scope = defectAreaPct < 5 ? "Localized defect" : "Wide surface anomaly";
  if (!cfg.useSpectral) {
    return `${scope} detected (${areaText} affected) using look-and-color matching alone.`;
  }
  if (l1Share >= l2Share && l1Share >= l3Share) {
    return `${scope} detected (${areaText} affected); Smart Volume Knobs emphasized crisp Level-1 detail bands.`;
  }
  if (l3Share >= l2Share) {
    return `${scope} detected (${areaText} affected); coarse Level-3 bands carried the strongest weight to suppress normal fine grain.`;
  }
  return `${scope} detected (${areaText} affected), localized cleanly by mid-scale bands and edge tracing.`;
}

function computeLevelShares(weights: Record<SubbandName, number>): {
  l1Share: number;
  l2Share: number;
  l3Share: number;
} {
  return {
    l1Share: weights.LH1 + weights.HL1 + weights.HH1,
    l2Share: weights.LH2 + weights.HL2 + weights.HH2,
    l3Share: weights.LL3 + weights.LH3 + weights.HL3 + weights.HH3,
  };
}

/** Inspect a single query image against an enrolled SupportBank (pure, deterministic).
 * Optionally accepts a pre-computed L2-normalized semantic grid matching `bank.semDim`.
 */
export function inspectImage(
  bank: SupportBank,
  query: RgbImage,
  configOverride?: Partial<EngineConfig>,
  externalSemGrid?: Float32Array,
): InspectionResult {
  const t0 = nowMs();
  const cfg = configOverride ? { ...bank.config, ...configOverride } : bank.config;
  const { workSize, gridSize } = bank;
  const patchCount = gridSize * gridSize;
  const totalBankCount = bank.shotCount * patchCount;

  const cleanQuery = selectiveImpulseDenoise(query, bank.refImpulseRate ?? 0);

  const specMain: SpectralFeatures = extractSpectralFeatures(cleanQuery, {
    workSize,
    gridSize,
    retinexSigmas: cfg.retinexSigmas,
    retinexEps: cfg.retinexEps,
    useRetinex: cfg.useRetinex,
  });

  // Un-guarded baseline features see the raw query so stress comparisons stay honest
  const specNoRet = cfg.useRetinex || cleanQuery !== query
    ? extractSpectralFeatures(query, {
        workSize,
        gridSize,
        retinexSigmas: cfg.retinexSigmas,
        retinexEps: cfg.retinexEps,
        useRetinex: false,
      })
    : specMain;

  const useExternal = Boolean(
    externalSemGrid && externalSemGrid.length === patchCount * bank.semDim,
  );
  const semGrid = useExternal
    ? externalSemGrid!
    : extractSemanticGrid(specMain.r, specMain.g, specMain.b, specMain.gray, workSize, gridSize);
  const dSem = knnCosineDistances(
    semGrid,
    patchCount,
    bank.semBank,
    totalBankCount,
    useExternal ? bank.semDim : SEM_DIM,
    cfg.knnK,
  );
  const zSemGrid = new Float32Array(patchCount);
  const semDenom = Math.max(bank.semStats.sigma, cfg.zscoreSigmaFloor);
  for (let i = 0; i < patchCount; i++) {
    zSemGrid[i] = Math.max(0, (dSem[i] - bank.semStats.mu) / semDenom);
  }

  let gateWeights = !cfg.useSpectral
    ? computeZeroWeights()
    : cfg.useVarianceGate
      ? softmaxNegative(bank.noiseFloors, cfg.gateTemperature)
      : computeUniformWeights();

  // v0.4 Test-time noise-aware NSR gate damping (fires ONLY when query HH1 MAD spikes >1.6x ref)
  if (cfg.useSpectral && cfg.useVarianceGate && bank.refHh1Mad !== undefined) {
    const qMad = computeHh1Mad(specMain.level1Details.HH1);
    const noiseRatio = qMad / (bank.refHh1Mad + 0.015);
    if (noiseRatio > 1.6) {
      const damp = 1 / Math.pow(noiseRatio, 1.5);
      const damped = { ...gateWeights };
      damped.LH1 *= damp;
      damped.HL1 *= damp;
      damped.HH1 *= damp;
      let sumW = 0;
      for (const n of SUBBAND_NAMES) sumW += damped[n];
      if (sumW > 1e-8) {
        for (const n of SUBBAND_NAMES) damped[n] /= sumW;
        gateWeights = damped;
      }
    }
  }

  const zSpecGrid = cfg.useSpectral
    ? scoreSpectralGrid(
        specMain.subbandGrids,
        bank.specBanks,
        bank.specStats,
        gateWeights,
        patchCount,
        totalBankCount,
        cfg,
      )
    : new Float32Array(patchCount);

  const coarseGrid = new Float32Array(patchCount);
  if (cfg.useSpectral) {
    for (let i = 0; i < patchCount; i++) {
      coarseGrid[i] = cfg.fusionAlpha * zSemGrid[i] + (1 - cfg.fusionAlpha) * zSpecGrid[i];
    }
  } else {
    coarseGrid.set(zSemGrid);
  }

  const semanticMap = bilinearResample2D(zSemGrid, gridSize, gridSize, workSize, workSize);
  const spectralMap = bilinearResample2D(zSpecGrid, gridSize, gridSize, workSize, workSize);
  const coarseMap = bilinearResample2D(coarseGrid, gridSize, gridSize, workSize, workSize);

  const smoothSigma = Math.max(1.0, cfg.gaussianSigmaFallback);
  const smoothUp = fastGaussianBlur2D(coarseMap, workSize, workSize, smoothSigma);

  // v0.4 Anomaly-edge coherence confidence keeps diffuse/translucent defects smooth
  const sharpConf =
    cfg.useGuidedUpsample || cfg.useMorphRefinement
      ? computeSharpnessConfidence(specMain.reflectance, smoothUp, workSize)
      : 1.0;

  // Stage 4A: Residual Edge-Preserving Guided Upsampling
  let guidedMap: Float32Array;
  if (cfg.useGuidedUpsample) {
    let minRef = Infinity;
    for (let i = 0; i < specMain.reflectance.length; i++) {
      if (specMain.reflectance[i] < minRef) minRef = specMain.reflectance[i];
    }
    const shifted = new Float32Array(specMain.reflectance.length);
    for (let i = 0; i < shifted.length; i++) shifted[i] = specMain.reflectance[i] - minRef;
    const guide = robust01Norm(shifted);
    const filtered = fastGuidedFilter(guide, smoothUp, workSize, workSize, cfg.guidedRadius, cfg.guidedEps);
    const effBlend = cfg.guidedBlend * sharpConf;
    guidedMap = new Float32Array(workSize * workSize);
    for (let i = 0; i < guidedMap.length; i++) {
      guidedMap[i] = (1 - effBlend) * smoothUp[i] + effBlend * filtered[i];
    }
  } else {
    guidedMap = new Float32Array(smoothUp);
  }

  // Weighted Level-1 energy visualization map
  const halfSize = workSize >> 1;
  const e1Raw = new Float32Array(halfSize * halfSize);
  const gL1Sum = gateWeights.LH1 + gateWeights.HL1 + gateWeights.HH1;
  const wLH1 = cfg.useSpectral ? gateWeights.LH1 : 1 / 3;
  const wHL1 = cfg.useSpectral ? gateWeights.HL1 : 1 / 3;
  const wHH1 = cfg.useSpectral ? gateWeights.HH1 : 1 / 3;
  for (let i = 0; i < e1Raw.length; i++) {
    e1Raw[i] =
      wLH1 * specMain.level1Details.LH1[i] +
      wHL1 * specMain.level1Details.HL1[i] +
      wHH1 * specMain.level1Details.HH1[i];
  }
  const e1Up = bilinearResample2D(e1Raw, halfSize, halfSize, workSize, workSize);
  const level1Energy = robust01Norm(e1Up);

  // Stage 4B & 4C: Gated Top-Hat Micro-Defect Boost + Close-Open Cleanup
  let finalMap: Float32Array;
  if (cfg.useMorphRefinement) {
    const tophat = combinedTopHat(specMain.reflectance, workSize, workSize, cfg.morphTophatRadius);
    const thNorm = robust01Norm(tophat);
    const priorMix = new Float32Array(workSize * workSize);
    for (let i = 0; i < priorMix.length; i++) priorMix[i] = 0.5 * thNorm[i] + 0.5 * level1Energy[i];
    const priorHr = robust01Norm(priorMix);
    const priorSmooth = fastGaussianBlur2D(priorHr, workSize, workSize, 1.5);

    const refNorm = robust01Norm(guidedMap);
    const l1Conf = Math.min(1, Math.max(0, (gL1Sum - 0.15) / 0.25)) ** 2;
    const boostScale = cfg.morphBoostBeta * l1Conf * sharpConf;

    const boosted = new Float32Array(workSize * workSize);
    for (let i = 0; i < boosted.length; i++) {
      const coreGate = refNorm[i] * refNorm[i];
      boosted[i] = guidedMap[i] * (1 + boostScale * coreGate * priorSmooth[i]);
    }
    const closed = morphClose(boosted, workSize, workSize, cfg.morphCleanupKernel);
    const opened = morphOpen(closed, workSize, workSize, cfg.morphCleanupKernel);
    const cleaned = fastGaussianBlur2D(opened, workSize, workSize, 1.0);
    const smoothOnly = fastGaussianBlur2D(boosted, workSize, workSize, 1.0);
    finalMap = new Float32Array(workSize * workSize);
    for (let i = 0; i < finalMap.length; i++) {
      finalMap[i] = (1 - sharpConf) * smoothOnly[i] + sharpConf * cleaned[i];
    }
  } else {
    finalMap = new Float32Array(guidedMap);
  }

  // Decoupled image-level score computed from coarse_smooth (top 0.5%)
  const thresholdScale = Math.min(
    2.0,
    Math.max(0.25, Number.isFinite(cfg.thresholdScale) ? cfg.thresholdScale : 1.0),
  );
  const effectiveThreshold = bank.threshold * thresholdScale;
  const imageScore = topQMean(smoothUp, cfg.imageScoreTopQ);
  const verdict: "PASS" | "DEFECT" = imageScore >= effectiveThreshold ? "DEFECT" : "PASS";

  // Smooth bounded confidence around the threshold boundary
  const margin = (imageScore - effectiveThreshold) / Math.max(0.5, effectiveThreshold * 0.45);
  const probDefect = 1 / (1 + Math.exp(-3.2 * margin));
  const rawConf = verdict === "DEFECT" ? probDefect : 1 - probDefect;
  const confidencePct = Math.round(Math.max(50, Math.min(99.9, rawConf * 100)) * 10) / 10;

  // Defect area percentage from refined final map
  const areaThreshold = effectiveThreshold * 0.78;
  let hotCount = 0;
  for (let i = 0; i < finalMap.length; i++) {
    if (finalMap[i] >= areaThreshold) hotCount++;
  }
  const defectAreaPct = Math.round((hotCount / finalMap.length) * 1000) / 10;

  // Side-by-side comparison 1: V1 Naive Wavelet (no Retinex, uniform gates, plain blur)
  const uniformWeights = computeUniformWeights();
  const zNaiveSpec = scoreSpectralGrid(
    specNoRet.subbandGrids,
    bank.naiveWaveletBanks,
    bank.naiveWaveletStats,
    uniformWeights,
    patchCount,
    totalBankCount,
    cfg,
  );
  const naiveGrid = new Float32Array(patchCount);
  for (let i = 0; i < patchCount; i++) naiveGrid[i] = 0.75 * zSemGrid[i] + 0.25 * zNaiveSpec[i];
  const naiveWavelet = fastGaussianBlur2D(
    bilinearResample2D(naiveGrid, gridSize, gridSize, workSize, workSize),
    workSize,
    workSize,
    smoothSigma,
  );
  const naiveScore = topQMean(naiveWavelet, cfg.imageScoreTopQ);

  // Side-by-side comparison 2: Raw RGB Patch Baseline (uses raw un-denoised query for honest comparison)
  const rgbGrid = extractRgbGrid(specNoRet.r, specNoRet.g, specNoRet.b, workSize, gridSize);
  const dRgb = knnL2Distances(rgbGrid, patchCount, bank.rgbBank, totalBankCount, RGB_DIM, cfg.knnK);
  const zRgbGrid = new Float32Array(patchCount);
  const rgbDenom = Math.max(bank.rgbStats.sigma, cfg.zscoreSigmaFloor);
  for (let i = 0; i < patchCount; i++) zRgbGrid[i] = Math.max(0, (dRgb[i] - bank.rgbStats.mu) / rgbDenom);
  const rgbBaseline = fastGaussianBlur2D(
    bilinearResample2D(zRgbGrid, gridSize, gridSize, workSize, workSize),
    workSize,
    workSize,
    smoothSigma,
  );
  const rgbScore = topQMean(rgbBaseline, cfg.imageScoreTopQ);

  const { l1Share, l2Share, l3Share } = computeLevelShares(gateWeights);
  const elapsedMs = Math.round((nowMs() - t0) * 100) / 100;

  return {
    verdict,
    confidencePct,
    imageScore,
    threshold: effectiveThreshold,
    defectAreaPct,
    plainSummary: buildPlainSummary(verdict, defectAreaPct, l1Share, l2Share, l3Share, cfg),
    gateWeights,
    l1Share,
    l2Share,
    l3Share,
    elapsedMs,
    workSize,
    gridSize,
    maps: {
      retinex: normalizeRetinexForDisplay(specMain.reflectance),
      level1Energy,
      semantic: semanticMap,
      spectral: spectralMap,
      coarse: coarseMap,
      guided: guidedMap,
      final: finalMap,
      naiveWavelet,
      rgbBaseline,
    },
    baselineScores: {
      naiveWavelet: naiveScore,
      rgbBaseline: rgbScore,
    },
  };
}
