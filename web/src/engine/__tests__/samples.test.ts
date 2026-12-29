import { describe, expect, it } from "vitest";
import { applyBrushStrokes, generateFactorySample } from "../samples";
import { SAMPLE_PRESET_IDS, type RgbImage } from "../types";

function meanAbsDiff(a: RgbImage, b: RgbImage): number {
  let sum = 0;
  const px = a.width * a.height;
  for (let i = 0; i < px; i++) {
    const o = i * 4;
    sum +=
      Math.abs(a.data[o] - b.data[o]) +
      Math.abs(a.data[o + 1] - b.data[o + 1]) +
      Math.abs(a.data[o + 2] - b.data[o + 2]);
  }
  return sum / (px * 3);
}

describe("procedural factory samples and defect brush", () => {
  it("generates crisp 256x256 deterministic samples for all 6 presets", () => {
    for (const preset of SAMPLE_PRESET_IDS) {
      const s0a = generateFactorySample(preset, { variant: "normal", seed: 0 });
      const s0b = generateFactorySample(preset, { variant: "normal", seed: 0 });
      const s1 = generateFactorySample(preset, { variant: "normal", seed: 1 });
      const def = generateFactorySample(preset, { variant: "defective", seed: 0 });

      expect(s0a.width).toBe(256);
      expect(s0a.height).toBe(256);
      expect(s0a.data.length).toBe(256 * 256 * 4);
      expect(s0a.data).toEqual(s0b.data);
      // Seed variation creates realistic non-identical normal shots
      expect(meanAbsDiff(s0a, s1)).toBeGreaterThan(0.15);
      // Defective variant clearly differs from normal shot at same seed
      expect(meanAbsDiff(s0a, def)).toBeGreaterThan(0.5);
    }
  }, 15000);

  it("composites scratch, crack, and stain strokes without mutating the source image", () => {
    const base = generateFactorySample("sheet_metal", { variant: "normal", seed: 0 });
    const snapshot = new Uint8ClampedArray(base.data);

    const scratched = applyBrushStrokes(base, [
      {
        kind: "scratch",
        radius: 3,
        points: [
          [60, 80],
          [180, 170],
        ],
      },
      {
        kind: "crack",
        radius: 3,
        points: [
          [120, 40],
          [140, 90],
        ],
      },
      {
        kind: "stain",
        radius: 10,
        points: [[190, 60]],
      },
    ]);

    expect(base.data).toEqual(snapshot);
    expect(meanAbsDiff(base, scratched)).toBeGreaterThan(1.0);
  });
});
