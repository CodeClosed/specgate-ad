import { describe, expect, it } from "vitest";
import { applyCorruption } from "../corruptions";
import type { RgbImage } from "../types";

function makeMidGray(w: number, h: number, value = 128): RgbImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = value;
    data[i * 4 + 1] = value;
    data[i * 4 + 2] = value;
    data[i * 4 + 3] = 255;
  }
  return { width: w, height: h, data };
}

function meanBrightness(img: RgbImage): number {
  let sum = 0;
  const px = img.width * img.height;
  for (let i = 0; i < px; i++) {
    sum += (img.data[i * 4] + img.data[i * 4 + 1] + img.data[i * 4 + 2]) / 3;
  }
  return sum / px;
}

describe("applyCorruption (deterministic Stress Test)", () => {
  it("returns an exact copy when clean with zero noise without mutating input", () => {
    const src = makeMidGray(32, 32, 120);
    const out = applyCorruption(src, { lighting: "clean", gaussianSigma: 0, saltPepperPct: 0 });
    expect(out.data).toEqual(src.data);
    expect(out.data).not.toBe(src.data);
  });

  it("is strictly deterministic for a fixed seed and differs across seeds", () => {
    const src = makeMidGray(64, 64, 128);
    const a = applyCorruption(src, {
      lighting: "clean",
      gaussianSigma: 18,
      saltPepperPct: 2,
      seed: 42,
    });
    const b = applyCorruption(src, {
      lighting: "clean",
      gaussianSigma: 18,
      saltPepperPct: 2,
      seed: 42,
    });
    const c = applyCorruption(src, {
      lighting: "clean",
      gaussianSigma: 18,
      saltPepperPct: 2,
      seed: 7,
    });

    expect(a.data).toEqual(b.data);
    expect(a.data).not.toEqual(c.data);
  });

  it("applies dark, glare, and gradient lighting shifts accurately", () => {
    const src = makeMidGray(64, 64, 140);
    const dark = applyCorruption(src, { lighting: "dark", gaussianSigma: 0, saltPepperPct: 0 });
    const glare = applyCorruption(src, { lighting: "glare", gaussianSigma: 0, saltPepperPct: 0 });
    const grad = applyCorruption(src, {
      lighting: "gradient",
      gaussianSigma: 0,
      saltPepperPct: 0,
    });

    expect(meanBrightness(dark)).toBeLessThan(meanBrightness(src) * 0.55);
    expect(meanBrightness(glare)).toBeGreaterThan(meanBrightness(src) * 1.15);

    const leftIdx = (32 * 64 + 4) * 4;
    const rightIdx = (32 * 64 + 59) * 4;
    expect(Math.abs(grad.data[rightIdx] - grad.data[leftIdx])).toBeGreaterThan(45);
  });

  it("matches target Gaussian std dev and salt-and-pepper dead pixel fraction", () => {
    const src = makeMidGray(128, 128, 128);
    const gauss = applyCorruption(src, {
      lighting: "clean",
      gaussianSigma: 20,
      saltPepperPct: 0,
      seed: 123,
    });
    let sq = 0;
    const n = 128 * 128;
    for (let i = 0; i < n; i++) {
      const diff = gauss.data[i * 4] - 128;
      sq += diff * diff;
    }
    const empiricalSigma = Math.sqrt(sq / n);
    expect(empiricalSigma).toBeGreaterThan(16);
    expect(empiricalSigma).toBeLessThan(24);

    const sp = applyCorruption(src, {
      lighting: "clean",
      gaussianSigma: 0,
      saltPepperPct: 5,
      seed: 99,
    });
    let extremeCount = 0;
    for (let i = 0; i < n; i++) {
      const v = sp.data[i * 4];
      if (v === 0 || v === 255) extremeCount++;
    }
    const pct = (extremeCount / n) * 100;
    expect(pct).toBeGreaterThan(3.8);
    expect(pct).toBeLessThan(6.2);
  });
});
