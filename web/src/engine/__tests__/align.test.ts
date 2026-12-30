import { describe, expect, it } from "vitest";
import { alignToReference } from "../align";
import type { RgbImage } from "../types";

function makeBoxImage(
  w: number,
  h: number,
  cx: number,
  cy: number,
  brightness = 1.0,
  angleDeg = 0,
): RgbImage {
  const data = new Uint8ClampedArray(w * h * 4);
  const bg = Math.round(180 * brightness);
  const fg = Math.round(25 * brightness);
  const rim = Math.round(230 * brightness);
  const rad = (-angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const ux = x - cx;
      const uy = y - cy;
      const rx = ux * cosA - uy * sinA;
      const ry = ux * sinA + uy * cosA;
      const inOuter = Math.abs(rx) <= 44 && Math.abs(ry) <= 72;
      const inInner = Math.abs(rx) <= 38 && Math.abs(ry) <= 66;
      const v = inInner ? fg : inOuter ? rim : bg;
      const o = (y * w + x) * 4;
      data[o] = v;
      data[o + 1] = v;
      data[o + 2] = v;
      data[o + 3] = 255;
    }
  }
  return { width: w, height: h, data };
}

function makeFlatImage(w: number, h: number, v: number): RgbImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = v;
    data[i * 4 + 1] = v;
    data[i * 4 + 2] = v;
    data[i * 4 + 3] = 255;
  }
  return { width: w, height: h, data };
}

describe("illumination-invariant 2D rigid auto-alignment", () => {
  it("recovers a known handheld shift even under severe darkening and reports borderTrimPct", () => {
    const ref = makeBoxImage(256, 256, 128, 128, 1.0);
    const shiftedDark = makeBoxImage(256, 256, 116, 136, 0.5);

    const res = alignToReference(ref, shiftedDark, 10, 12);
    expect(res.applied).toBe(true);
    expect(Math.abs(res.dx - 12)).toBeLessThanOrEqual(2);
    expect(Math.abs(res.dy - -8)).toBeLessThanOrEqual(2);
    expect(res.borderTrimPct).toBeGreaterThan(0);
    expect(res.confidence).toBeGreaterThan(0.7);
  });

  it("recovers a combined 8-degree rotation and shift under darkening", () => {
    const ref = makeBoxImage(256, 256, 128, 128, 1.0, 0);
    const rotShift = makeBoxImage(256, 256, 120, 132, 0.55, 8);

    const res = alignToReference(ref, rotShift, 10, 12);
    expect(res.applied).toBe(true);
    expect(Math.abs(res.angleDeg - 8)).toBeLessThanOrEqual(2);
    expect(Math.abs(res.dx - 8)).toBeLessThanOrEqual(3);
    expect(Math.abs(res.dy + 4)).toBeLessThanOrEqual(3);
    expect(res.borderTrimPct).toBeGreaterThan(0);
  });

  it("leaves already-aligned and flat images untouched", () => {
    const ref = makeBoxImage(256, 256, 128, 128, 1.0);
    const same = makeBoxImage(256, 256, 128, 128, 1.0);
    const rSame = alignToReference(ref, same, 10, 12);
    expect(rSame.applied).toBe(false);
    expect(rSame.dx).toBe(0);
    expect(rSame.dy).toBe(0);
    expect(rSame.angleDeg).toBe(0);
    expect(rSame.borderTrimPct).toBe(0);

    const flatA = makeFlatImage(256, 256, 120);
    const flatB = makeFlatImage(256, 256, 130);
    const rFlat = alignToReference(flatA, flatB, 10, 12);
    expect(rFlat.applied).toBe(false);
    expect(rFlat.borderTrimPct).toBe(0);
  });
});
