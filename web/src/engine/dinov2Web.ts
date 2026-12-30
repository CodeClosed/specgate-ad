/**
 * Lazy-loaded real DINOv2 ViT-S/14 semantic patch extractor running 100% in-browser
 * via @huggingface/transformers (ONNX Runtime WebGPU with automatic WASM fallback).
 *
 * IMPORTANT: Never statically import this module from `engine/index.ts`.
 * Import it dynamically (`await import("../../engine/dinov2Web")`) only when the user
 * switches to "Real DINOv2 ViT-S/14" so the initial website bundle stays ultra-lean.
 */
import type { RgbImage } from "./types";

const MODEL_ID = "Xenova/dinov2-small";
const INPUT_SIZE = 224;
const GRID_SIZE = 16;
const PATCH_COUNT = GRID_SIZE * GRID_SIZE; // 256
const EMBED_DIM = 384;
const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

export type DinoDevice = "webgpu" | "wasm";

export interface DinoLoadProgress {
  readonly status: string;
  readonly progressPct: number | null;
  readonly device: DinoDevice;
}

interface LoadedDinoHandle {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  model: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  TensorCtor: any;
  device: DinoDevice;
}

let cachedHandle: LoadedDinoHandle | null = null;
let loadingPromise: Promise<LoadedDinoHandle> | null = null;
const embeddingCache = new WeakMap<RgbImage, Float32Array>();

async function detectDevice(): Promise<DinoDevice> {
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const adapter = await (navigator as any).gpu?.requestAdapter?.();
      if (adapter) return "webgpu";
    } catch {
      // Fall back cleanly to WASM
    }
  }
  return "wasm";
}

function preprocessToChw(img: RgbImage): Float32Array {
  const { width, height, data } = img;
  const out = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const planeSize = INPUT_SIZE * INPUT_SIZE;
  const scaleX = INPUT_SIZE > 1 ? (width - 1) / (INPUT_SIZE - 1) : 0;
  const scaleY = INPUT_SIZE > 1 ? (height - 1) / (INPUT_SIZE - 1) : 0;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < INPUT_SIZE; y++) {
    const sy = Math.max(0, Math.min(maxY, y * scaleY));
    const y0 = Math.floor(sy);
    const y1 = Math.min(maxY, y0 + 1);
    const fy = sy - y0;
    const invFy = 1 - fy;

    for (let x = 0; x < INPUT_SIZE; x++) {
      const sx = Math.max(0, Math.min(maxX, x * scaleX));
      const x0 = Math.floor(sx);
      const x1 = Math.min(maxX, x0 + 1);
      const fx = sx - x0;
      const invFx = 1 - fx;

      const i00 = (y0 * width + x0) * 4;
      const i01 = (y0 * width + x1) * 4;
      const i10 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;

      const w00 = invFy * invFx;
      const w01 = invFy * fx;
      const w10 = fy * invFx;
      const w11 = fy * fx;

      const r =
        (data[i00] * w00 + data[i01] * w01 + data[i10] * w10 + data[i11] * w11) / 255;
      const g =
        (data[i00 + 1] * w00 + data[i01 + 1] * w01 + data[i10 + 1] * w10 + data[i11 + 1] * w11) /
        255;
      const b =
        (data[i00 + 2] * w00 + data[i01 + 2] * w01 + data[i10 + 2] * w10 + data[i11 + 2] * w11) /
        255;

      const idx = y * INPUT_SIZE + x;
      out[idx] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      out[planeSize + idx] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      out[2 * planeSize + idx] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
  }
  return out;
}

export async function loadDinov2Web(
  onProgress?: (p: DinoLoadProgress) => void,
): Promise<DinoDevice> {
  if (cachedHandle) return cachedHandle.device;
  if (!loadingPromise) {
    loadingPromise = (async () => {
      const device = await detectDevice();
      onProgress?.({ status: `Initializing ${device.toUpperCase()} runtime…`, progressPct: 0, device });
      const { AutoModel, Tensor, env } = await import("@huggingface/transformers");
      env.allowLocalModels = false;

      const model = await AutoModel.from_pretrained(MODEL_ID, {
        dtype: "q8",
        device,
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          const pct = typeof info.progress === "number" ? Math.round(info.progress) : null;
          const label =
            info.status === "progress" && pct !== null
              ? `Downloading DINOv2 ViT-S/14 (${pct}%)…`
              : info.status === "done"
                ? "Finalizing ONNX model…"
                : "Loading DINOv2 ViT-S/14…";
          onProgress?.({ status: label, progressPct: pct, device });
        },
      });

      const handle: LoadedDinoHandle = { model, TensorCtor: Tensor, device };
      cachedHandle = handle;
      return handle;
    })().catch((err) => {
      loadingPromise = null;
      throw err;
    });
  }
  const h = await loadingPromise;
  return h.device;
}

/**
 * Extract an L2-normalized 16x16x384 DINOv2 ViT-S/14 patch grid for an `RgbImage`.
 * Results are memoized per-image object via WeakMap so slider tweaks stay instantaneous.
 */
export async function extractDinov2PatchGrid(
  img: RgbImage,
  onProgress?: (p: DinoLoadProgress) => void,
): Promise<{ grid: Float32Array; device: DinoDevice }> {
  if (!cachedHandle) {
    await loadDinov2Web(onProgress);
  }
  const handle = cachedHandle!;
  const hit = embeddingCache.get(img);
  if (hit) return { grid: hit, device: handle.device };

  const chw = preprocessToChw(img);
  const pixelValues = new handle.TensorCtor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await handle.model({ pixel_values: pixelValues });
  const hidden = outputs.last_hidden_state;
  const dims: number[] = hidden.dims;
  const raw = hidden.data as Float32Array;

  if (dims.length !== 3 || dims[1] < PATCH_COUNT + 1 || dims[2] !== EMBED_DIM) {
    throw new Error(`Unexpected DINOv2 output shape: [${dims.join(", ")}]`);
  }

  // Skip [CLS] token (index 0) and L2-normalize all 256 spatial patch tokens
  const grid = new Float32Array(PATCH_COUNT * EMBED_DIM);
  for (let p = 0; p < PATCH_COUNT; p++) {
    const srcOff = (p + 1) * EMBED_DIM;
    const dstOff = p * EMBED_DIM;
    let sq = 0;
    for (let d = 0; d < EMBED_DIM; d++) {
      const v = raw[srcOff + d];
      sq += v * v;
    }
    const inv = 1 / Math.sqrt(sq + 1e-8);
    for (let d = 0; d < EMBED_DIM; d++) {
      grid[dstOff + d] = raw[srcOff + d] * inv;
    }
  }

  embeddingCache.set(img, grid);
  return { grid, device: handle.device };
}
