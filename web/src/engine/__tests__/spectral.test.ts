import { describe, expect, it } from "vitest";
import {
  cropCenterZoom,
  extractSpectralFeatures,
  frameRgbImageToSquare,
  haarDwt2D,
  multiScaleRetinex,
  resizeToGray,
} from "../spectral";
import { SUBBAND_NAMES, type RgbImage } from "../types";

function makeSolidImage(w: number, h: number, r: number, g: number, b: number): RgbImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  return { width: w, height: h, data };
}

function makePatternImage(w: number, h: number, gain: number): RgbImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const gradX = 0.6 + 0.4 * (x / (w - 1));
      const stripe = Math.sin((x / 6) * Math.PI * 2) * 0.25 + 0.5;
      const checker = ((Math.floor(x / 8) + Math.floor(y / 8)) % 2 === 0 ? 1 : -1) * 0.1;
      const v = Math.max(0.02, Math.min(1, (stripe + checker) * gradX * gain));
      const byte = Math.round(v * 255);
      const i = (y * w + x) * 4;
      data[i] = byte;
      data[i + 1] = byte;
      data[i + 2] = byte;
      data[i + 3] = 255;
    }
  }
  return { width: w, height: h, data };
}

describe("spectral stream (unit-L1 Haar DWT & MSR)", () => {
  it("preserves exact unit-L1 DC gain across 3 Haar DWT levels (no 2x/4x/8x LL inflation)", () => {
    const size = 128;
    const constantVal = 2.0;
    const input = new Float32Array(size * size).fill(constantVal);

    const l1 = haarDwt2D(input, size, size);
    const l2 = haarDwt2D(l1.ll, l1.width, l1.height);
    const l3 = haarDwt2D(l2.ll, l2.width, l2.height);

    expect(l1.width).toBe(64);
    expect(l2.width).toBe(32);
    expect(l3.width).toBe(16);

    expect(l1.ll[0]).toBeCloseTo(constantVal, 5);
    expect(l2.ll[0]).toBeCloseTo(constantVal, 5);
    expect(l3.ll[0]).toBeCloseTo(constantVal, 5);
    expect(l1.lh[0]).toBeCloseTo(0, 5);
    expect(l1.hl[0]).toBeCloseTo(0, 5);
    expect(l1.hh[0]).toBeCloseTo(0, 5);
  });

  it("separates vertical, horizontal, and diagonal high-frequency patterns into LH/HL/HH", () => {
    const size = 16;
    const vertical = new Float32Array(size * size);
    const horizontal = new Float32Array(size * size);
    const diagonal = new Float32Array(size * size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        vertical[y * size + x] = x % 2 === 0 ? 1 : -1;
        horizontal[y * size + x] = y % 2 === 0 ? 1 : -1;
        diagonal[y * size + x] = (x + y) % 2 === 0 ? 1 : -1;
      }
    }

    const dV = haarDwt2D(vertical, size, size);
    const dH = haarDwt2D(horizontal, size, size);
    const dD = haarDwt2D(diagonal, size, size);

    expect(Math.abs(dV.lh[0])).toBeCloseTo(1, 5);
    expect(Math.abs(dV.hl[0])).toBeCloseTo(0, 5);
    expect(Math.abs(dV.hh[0])).toBeCloseTo(0, 5);

    expect(Math.abs(dH.hl[0])).toBeCloseTo(1, 5);
    expect(Math.abs(dH.lh[0])).toBeCloseTo(0, 5);
    expect(Math.abs(dH.hh[0])).toBeCloseTo(0, 5);

    expect(Math.abs(dD.hh[0])).toBeCloseTo(1, 5);
    expect(Math.abs(dD.lh[0])).toBeCloseTo(0, 5);
    expect(Math.abs(dD.hl[0])).toBeCloseTo(0, 5);
  });

  it("suppresses global illumination scaling with Multi-Scale Retinex and clips to [-3.5, 3.5]", () => {
    const bright = resizeToGray(makePatternImage(128, 128, 1.0), 128);
    const dark = resizeToGray(makePatternImage(128, 128, 0.35), 128);

    const rBright = multiScaleRetinex(bright, 128, 128, [4, 16, 48], 0.05);
    const rDark = multiScaleRetinex(dark, 128, 128, [4, 16, 48], 0.05);

    let maxAbs = 0;
    let diffSum = 0;
    for (let i = 0; i < rBright.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(rBright[i]), Math.abs(rDark[i]));
      diffSum += Math.abs(rBright[i] - rDark[i]);
    }
    const meanAbsDiff = diffSum / rBright.length;

    expect(maxAbs).toBeLessThanOrEqual(3.5001);
    expect(meanAbsDiff).toBeLessThan(0.25);
  });

  it("handles flat solid image without NaN or Infinity", () => {
    const flat = resizeToGray(makeSolidImage(64, 64, 128, 128, 128), 128);
    const msr = multiScaleRetinex(flat, 128, 128);
    for (let i = 0; i < msr.length; i++) {
      expect(Number.isFinite(msr[i])).toBe(true);
    }
  });

  it("pools all 10 sub-bands to an exact 16x16x3 grid using impulse-resistant top-k peak pooling", () => {
    const img = makePatternImage(128, 128, 0.9);
    const out = extractSpectralFeatures(img, {
      workSize: 128,
      gridSize: 16,
      retinexSigmas: [4, 16, 48],
      retinexEps: 0.05,
      useRetinex: true,
    });

    expect(out.reflectance.length).toBe(128 * 128);
    expect(out.level1Details.LH1.length).toBe(64 * 64);
    for (const name of SUBBAND_NAMES) {
      expect(out.subbandGrids[name].length).toBe(16 * 16 * 3);
    }

    // Inject a single hot dead pixel in a 4x4 LH1 block and ensure top-2 peak pooling halves it vs raw max
    const singleSpike = makeSolidImage(128, 128, 120, 120, 120);
    // Bright pixel at (8, 8) creates localized L1 responses inside block (1, 1)
    const idx = (8 * 128 + 8) * 4;
    singleSpike.data[idx] = 255;
    singleSpike.data[idx + 1] = 255;
    singleSpike.data[idx + 2] = 255;

    const spikeOut = extractSpectralFeatures(singleSpike, {
      workSize: 128,
      gridSize: 16,
      retinexSigmas: [4, 16, 48],
      retinexEps: 0.05,
      useRetinex: false,
    });

    // Block (1, 1) in 16x16 corresponds to 4x4 region [4..7, 4..7] of 64x64 LH1
    let maxInBlock = 0;
    for (let y = 4; y < 8; y++) {
      for (let x = 4; x < 8; x++) {
        maxInBlock = Math.max(maxInBlock, spikeOut.level1Details.LH1[y * 64 + x]);
      }
    }
    const pooledPeak = spikeOut.subbandGrids.LH1[(1 * 16 + 1) * 3 + 1];
    // Top-2 mean of a single isolated impulse must be strictly smaller than the raw max
    expect(maxInBlock).toBeGreaterThan(0);
    expect(pooledPeak).toBeLessThan(maxInBlock);
    expect(pooledPeak).toBeCloseTo(maxInBlock * 0.5, 4);
  });

  it("trims outer margins symmetrically with cropCenterZoom while preserving center content", () => {
    const size = 100;
    const img = makeSolidImage(size, size, 10, 10, 10);
    // White frame border (should be trimmed out at 50% zoom)
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (x < 10 || x >= 90 || y < 10 || y >= 90) {
          const o = (y * size + x) * 4;
          img.data[o] = 250;
          img.data[o + 1] = 250;
          img.data[o + 2] = 250;
        }
      }
    }
    // Red square centered at (50, 50)
    for (let y = 44; y < 56; y++) {
      for (let x = 44; x < 56; x++) {
        const o = (y * size + x) * 4;
        img.data[o] = 230;
        img.data[o + 1] = 20;
        img.data[o + 2] = 20;
      }
    }

    const unchanged = cropCenterZoom(img, 0, 100);
    expect(unchanged.data[0]).toBe(250);

    const zoomed = cropCenterZoom(img, 50, 64);
    expect(zoomed.width).toBe(64);
    expect(zoomed.height).toBe(64);
    // Corner pixel of zoomed output should now be inside the dark inner surface (no white border)
    expect(zoomed.data[0]).toBeLessThan(30);
    // Center pixel should remain red
    const mid = (32 * 64 + 32) * 4;
    expect(zoomed.data[mid]).toBeGreaterThan(200);
    expect(zoomed.data[mid + 1]).toBeLessThan(40);
  });

  it("preserves far-edge markers on rectangular strips in fit mode that center-crop clips off", () => {
    const wide = makeSolidImage(200, 80, 180, 180, 180);
    // Bright red marker near far-left edge (x=8..20)
    for (let y = 25; y < 55; y++) {
      for (let x = 8; x < 20; x++) {
        const o = (y * 200 + x) * 4;
        wide.data[o] = 240;
        wide.data[o + 1] = 20;
        wide.data[o + 2] = 20;
      }
    }

    const cropped = frameRgbImageToSquare(wide, "crop", 128);
    const fitted = frameRgbImageToSquare(wide, "fit", 128);

    const hasRed = (img: RgbImage): boolean => {
      for (let i = 0; i < img.data.length; i += 4) {
        if (img.data[i] > 200 && img.data[i + 1] < 80) return true;
      }
      return false;
    };

    expect(hasRed(cropped)).toBe(false);
    expect(hasRed(fitted)).toBe(true);
    // Top padded margin should match neutral gray border median (~180), not black (0)
    expect(fitted.data[0]).toBeGreaterThan(150);
  });
});
