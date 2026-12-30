import { describe, expect, it } from "vitest";
import { applyCorruption } from "../corruptions";
import { enrollSupport, inspectImage } from "../detector";
import { applyBrushStrokes, generateFactorySample } from "../samples";
import {
  ABLATION_PRESETS,
  DEFAULT_ENGINE_CONFIG,
  SAMPLE_PRESET_IDS,
  SUBBAND_NAMES,
  type AblationPresetId,
} from "../types";

describe("SpecGate-AD v0.3 browser detector", () => {
  it("throws when enrolling zero normal support images", () => {
    expect(() => enrollSupport([])).toThrow(/at least one/i);
  });

  it("passes unseen clean normal parts and detects default defects across all 6 presets (K=3)", () => {
    for (const preset of SAMPLE_PRESET_IDS) {
      const normals = [0, 1, 2].map((seed) =>
        generateFactorySample(preset, { variant: "normal", seed }),
      );
      const bank = enrollSupport(normals, DEFAULT_ENGINE_CONFIG);

      const cleanUnseen = generateFactorySample(preset, { variant: "normal", seed: 4 });
      const defective = generateFactorySample(preset, { variant: "defective", seed: 4 });

      const passRes = inspectImage(bank, cleanUnseen);
      const failRes = inspectImage(bank, defective);

      expect(passRes.verdict, `${preset} clean normal should PASS (score=${passRes.imageScore.toFixed(3)}, thr=${passRes.threshold.toFixed(3)})`).toBe("PASS");
      expect(failRes.verdict, `${preset} defective should DEFECT (score=${failRes.imageScore.toFixed(3)}, thr=${failRes.threshold.toFixed(3)})`).toBe("DEFECT");
      expect(failRes.imageScore).toBeGreaterThan(passRes.imageScore);
      expect(failRes.defectAreaPct).toBeGreaterThan(passRes.defectAreaPct);
      expect(passRes.plainSummary.length).toBeGreaterThan(10);
      expect(failRes.plainSummary.length).toBeGreaterThan(10);
      if (failRes.defectAreaPct < 5) {
        expect(failRes.plainSummary.toLowerCase()).not.toContain("broad stain");
      }
    }
  }, 15_000);

  it("works in true 1-shot mode (K=1 non-local self-match) for normal, defective, and user-drawn scratches", () => {
    for (const preset of SAMPLE_PRESET_IDS) {
      const support = [generateFactorySample(preset, { variant: "normal", seed: 0 })];
      const bank = enrollSupport(support, DEFAULT_ENGINE_CONFIG);

      const clean = generateFactorySample(preset, { variant: "normal", seed: 3 });
      const scratched = applyBrushStrokes(clean, [
        {
          kind: "scratch",
          radius: 3.5,
          points: [
            [76, 128],
            [180, 112],
          ],
        },
      ]);

      const passRes = inspectImage(bank, clean);
      const scratchRes = inspectImage(bank, scratched);

      expect(passRes.verdict, `${preset} K=1 clean should PASS (score=${passRes.imageScore.toFixed(3)}, thr=${passRes.threshold.toFixed(3)})`).toBe("PASS");
      expect(scratchRes.verdict, `${preset} K=1 scratched should DEFECT (score=${scratchRes.imageScore.toFixed(3)}, thr=${scratchRes.threshold.toFixed(3)})`).toBe("DEFECT");
    }
  });

  it("maintains valid Variance Gate weights across V0..V5 ablation presets and map invariants", () => {
    const normals = [0, 1, 2].map((seed) =>
      generateFactorySample("sheet_metal", { variant: "normal", seed }),
    );
    const query = generateFactorySample("sheet_metal", { variant: "defective", seed: 3 });
    const presetIds: AblationPresetId[] = ["V0", "V1", "V2", "V3", "V4", "V5"];

    for (const id of presetIds) {
      const bank = enrollSupport(normals, ABLATION_PRESETS[id]);
      const res = inspectImage(bank, query);
      const weightSum = SUBBAND_NAMES.reduce((acc, name) => acc + res.gateWeights[name], 0);

      if (id === "V0") {
        expect(weightSum).toBeCloseTo(0, 5);
        expect(res.l1Share + res.l2Share + res.l3Share).toBeCloseTo(0, 5);
      } else {
        expect(weightSum).toBeCloseTo(1, 5);
        expect(res.l1Share + res.l2Share + res.l3Share).toBeCloseTo(1, 5);
        if (id === "V1" || id === "V2") {
          for (const name of SUBBAND_NAMES) {
            expect(res.gateWeights[name]).toBeCloseTo(0.1, 5);
          }
        }
      }

      const expectedLen = 128 * 128;
      for (const mapKey of Object.keys(res.maps) as (keyof typeof res.maps)[]) {
        const arr = res.maps[mapKey];
        expect(arr.length).toBe(expectedLen);
        for (let i = 0; i < arr.length; i += 64) {
          expect(Number.isFinite(arr[i])).toBe(true);
          if (mapKey !== "retinex") {
            expect(arr[i]).toBeGreaterThanOrEqual(0);
          }
        }
      }
      expect(Number.isFinite(res.baselineScores.naiveWavelet)).toBe(true);
      expect(Number.isFinite(res.baselineScores.rgbBaseline)).toBe(true);
    }
  });

  it("assigns distinct adaptive Variance Gate distributions on woven carpet vs smooth brushed sheet metal", () => {
    const carpetBank = enrollSupport(
      [0, 1, 2].map((seed) => generateFactorySample("carpet", { variant: "normal", seed })),
      DEFAULT_ENGINE_CONFIG,
    );
    const metalBank = enrollSupport(
      [0, 1, 2].map((seed) => generateFactorySample("sheet_metal", { variant: "normal", seed })),
      DEFAULT_ENGINE_CONFIG,
    );

    let l1Diff = 0;
    for (const name of SUBBAND_NAMES) {
      l1Diff += Math.abs(carpetBank.gateWeights[name] - metalBank.gateWeights[name]);
    }
    // Non-uniform gates must adapt differently to different surface statistics
    expect(l1Diff).toBeGreaterThan(0.05);
  });

  it("resists severe illumination gradient better than the raw RGB baseline", () => {
    const normals = [0, 1, 2].map((seed) =>
      generateFactorySample("metal_nut", { variant: "normal", seed }),
    );
    const bank = enrollSupport(normals, DEFAULT_ENGINE_CONFIG);
    const clean = generateFactorySample("metal_nut", { variant: "normal", seed: 4 });
    const shaded = applyCorruption(clean, {
      lighting: "gradient",
      gaussianSigma: 0,
      saltPepperPct: 0,
      seed: 1,
    });

    const resClean = inspectImage(bank, clean);
    const resShaded = inspectImage(bank, shaded);
    const specDelta = resShaded.imageScore - resClean.imageScore;
    const rgbDelta = resShaded.baselineScores.rgbBaseline - resClean.baselineScores.rgbBaseline;

    expect(resShaded.imageScore).toBeLessThan(resShaded.baselineScores.rgbBaseline + 1e-6);
    expect(specDelta).toBeLessThan(rgbDelta);
  });

  it("keeps single-image inference snappy (<40ms nominal, <250ms CI/throttled guard)", () => {
    const bank = enrollSupport(
      [0, 1, 2].map((seed) => generateFactorySample("pcb", { variant: "normal", seed })),
      DEFAULT_ENGINE_CONFIG,
    );
    const query = generateFactorySample("pcb", { variant: "defective", seed: 4 });
    // Warm-up
    inspectImage(bank, query);
    const runs = 5;
    let totalMs = 0;
    for (let i = 0; i < runs; i++) {
      totalMs += inspectImage(bank, query).elapsedMs;
    }
    const avgMs = totalMs / runs;
    expect(avgMs).toBeLessThan(250);
  });

  it("scales cutoff threshold cleanly via thresholdScale without changing imageScore", () => {
    const normals = [0, 1, 2].map((seed) =>
      generateFactorySample("metal_nut", { variant: "normal", seed }),
    );
    const bank = enrollSupport(normals, DEFAULT_ENGINE_CONFIG);
    const defective = generateFactorySample("metal_nut", { variant: "defective", seed: 4 });

    const baseRes = inspectImage(bank, defective);
    const autoRes = inspectImage(bank, defective, { thresholdScale: 1.0 });
    const halfRes = inspectImage(bank, defective, { thresholdScale: 0.5 });
    const strictRes = inspectImage(bank, defective, { thresholdScale: 2.0 });

    expect(autoRes.threshold).toBeCloseTo(baseRes.threshold, 6);
    expect(autoRes.imageScore).toBeCloseTo(baseRes.imageScore, 6);
    expect(halfRes.threshold).toBeCloseTo(baseRes.threshold * 0.5, 6);
    expect(strictRes.threshold).toBeCloseTo(baseRes.threshold * 2.0, 6);
    expect(halfRes.imageScore).toBeCloseTo(baseRes.imageScore, 6);
    expect(halfRes.verdict).toBe("DEFECT");
  });

  it("uses outlier-resistant LOSO cutoff calibration for K>=4 reference shots", () => {
    const normals = [0, 1, 2, 3].map((seed) =>
      generateFactorySample("pill", { variant: "normal", seed }),
    );
    // Inject one noisy outlier shot (should not blow up the K=5 cutoff threshold)
    const outlier = applyCorruption(
      generateFactorySample("pill", { variant: "normal", seed: 4 }),
      { lighting: "glare", gaussianSigma: 28, saltPepperPct: 3, seed: 99 },
    );
    const cleanBank = enrollSupport(normals, DEFAULT_ENGINE_CONFIG);
    const noisyBank = enrollSupport([...normals, outlier], DEFAULT_ENGINE_CONFIG);

    expect(cleanBank.threshold).toBeLessThan(1.85);
    expect(noisyBank.threshold).toBeLessThan(2.5);
    const cleanTest = generateFactorySample("pill", { variant: "normal", seed: 5 });
    expect(inspectImage(noisyBank, cleanTest).verdict).toBe("PASS");
  });

  it("supports external 384-D semantic patch embeddings (e.g. DINOv2 ViT-S/14) cleanly", () => {
    const normals = [0, 1, 2].map((seed) =>
      generateFactorySample("metal_nut", { variant: "normal", seed }),
    );
    const dim = 384;
    const patches = 16 * 16;
    const makeVec = (hotIdx = -1): Float32Array => {
      const out = new Float32Array(patches * dim);
      for (let p = 0; p < patches; p++) {
        out[p * dim + (p === hotIdx ? 1 : 0)] = 1;
      }
      return out;
    };
    const bank = enrollSupport(normals, DEFAULT_ENGINE_CONFIG, [makeVec(), makeVec(), makeVec()]);
    expect(bank.semDim).toBe(384);

    const testImg = generateFactorySample("metal_nut", { variant: "normal", seed: 4 });
    const cleanRes = inspectImage(bank, testImg, undefined, makeVec());
    const anomRes = inspectImage(bank, testImg, undefined, makeVec(120));
    expect(anomRes.maps.semantic.length).toBe(128 * 128);
    expect(anomRes.imageScore).toBeGreaterThan(cleanRes.imageScore);
    expect(cleanRes.verdict).toBe("PASS");
  });

  it("activates v0.4 impulse guard and noise-aware gate damping under heavy Step-2 noise", () => {
    const normals = [0, 1, 2].map((seed) =>
      generateFactorySample("metal_nut", { variant: "normal", seed }),
    );
    const bank = enrollSupport(normals, DEFAULT_ENGINE_CONFIG);
    const clean = generateFactorySample("metal_nut", { variant: "normal", seed: 4 });
    const spNoisy = applyCorruption(clean, {
      lighting: "clean",
      gaussianSigma: 0,
      saltPepperPct: 5,
      seed: 12,
    });
    const gaussNoisy = applyCorruption(clean, {
      lighting: "clean",
      gaussianSigma: 28,
      saltPepperPct: 0,
      seed: 12,
    });

    const resClean = inspectImage(bank, clean);
    const resSp = inspectImage(bank, spNoisy);
    const resGauss = inspectImage(bank, gaussNoisy);

    // Clean stays untouched & passes cleanly
    expect(resClean.verdict).toBe("PASS");
    // Salt-and-pepper guard drastically beats un-guarded Naive Wavelet baseline
    expect(resSp.imageScore).toBeLessThan(resSp.baselineScores.naiveWavelet);
    expect(resSp.imageScore).toBeLessThan(1.85);
    // Heavy Gaussian noise automatically damps Level-1 gate share vs clean
    expect(resGauss.l1Share).toBeLessThan(resClean.l1Share);
  });
});
