import { describe, expect, it } from "vitest";
import { alignToReference } from "../align";
import type { RgbImage } from "../types";

function makeBoxImage(
  w: number,
  h: number,
  cx: number,
  cy: number,
  brightness = 1.0,
): RgbImage {
  const data = new Uint8ClampedArray(w * h * 4);
  const bg = Math.round(180 * brightness);
  const fg = Math.round(25 * brightness);
  const rim = Math.round(230 * brightness);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const inOuter = Math.abs(x - cx) <= 44 && Math.abs(y - cy) <= 72;
      const inInner = Math.abs(x - cx) <= 38 && Math.abs(y - cy) <= 66;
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

describe("illumination-invariant 2D shift auto-alignment", () => {
  it("recovers a known handheld shift even under severe darkening", () => {
    const ref = makeBoxImage(256, 256, 128, 128, 1.0);
    // Target object shifted by (-12, +8), so alignment should shift (+12, -8)
    const shiftedDark = makeBoxImage(256, 256, 116, 136, 0.5);

    const res = alignToReference(ref, shiftedDark, 10);
    expect(res.applied).toBe(true);
    expect(Math.abs(res.dx - 12)).toBeLessThanOrEqual(2);
    expect(Math.abs(res.dy - -8)).toBeLessThanOrEqual(2);
    expect(res.confidence).toBeGreaterThan(0.7);
  });

  it("leaves already-aligned and flat images untouched", () => {
    const ref = makeBoxImage(256, 256, 128, 128, 1.0);
    const same = makeBoxImage(256, 256, 128, 128, 1.0);
    const rSame = alignToReference(ref, same, 10);
    expect(rSame.applied).toBe(false);
    expect(rSame.dx).toBe(0);
    expect(rSame.dy).toBe(0);

    const flatA = makeFlatImage(256, 256, 120);
    const flatB = makeFlatImage(256, 256, 130);
    const rFlat = alignToReference(flatA, flatB, 10);
    expect(rFlat.applied).toBe(false);
    expect(rFlat.dx).toBe(0);
    expect(rFlat.dy).toBe(0);
  });
});
