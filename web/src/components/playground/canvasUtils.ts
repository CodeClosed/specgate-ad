import type { RgbImage } from "../../engine";

export interface HeatmapRenderOptions {
  /** 'overlay' blends heat onto baseImage; 'heat' draws heat on light lab ground; 'gray' renders [0,1] scalar; 'cobalt' renders [0,1] micro-detail energy. */
  mode: "overlay" | "heat" | "gray" | "cobalt";
  baseImage?: RgbImage;
  /** Shared Z-score anchor threshold for honest apples-to-apples heat scaling. */
  threshold?: number;
  /** Fixed max Z-score for consistent multi-method heat comparison. */
  maxScore?: number;
  /** Overlay strength in [0, 1]. */
  opacity?: number;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

/**
 * Editorial Precision Lab thermal ramp:
 * quiet cool-cobalt -> teal/amber transition -> crisp vermilion.
 * Returns [r, g, b] in 0..255.
 */
export function heatRampColor(tRaw: number): [number, number, number] {
  const t = clamp01(tRaw);
  const stops: readonly [number, number, number, number][] = [
    [0.0, 29, 78, 216], // cobalt (#1D4ED8)
    [0.32, 14, 165, 233], // sky-cyan
    [0.55, 245, 158, 11], // amber (#F59E0B)
    [0.8, 234, 88, 12], // deep orange
    [1.0, 220, 38, 38], // vermilion (#DC2626)
  ];

  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (t >= a[0] && t <= b[0]) {
      const f = (t - a[0]) / Math.max(1e-6, b[0] - a[0]);
      return [
        Math.round(a[1] + (b[1] - a[1]) * f),
        Math.round(a[2] + (b[2] - a[2]) * f),
        Math.round(a[3] + (b[3] - a[3]) * f),
      ];
    }
  }
  return [220, 38, 38];
}

let scratchCanvas: HTMLCanvasElement | null = null;

function getScratchCanvas(width: number, height: number): HTMLCanvasElement {
  if (!scratchCanvas) {
    scratchCanvas = document.createElement("canvas");
  }
  if (scratchCanvas.width !== width || scratchCanvas.height !== height) {
    scratchCanvas.width = width;
    scratchCanvas.height = height;
  }
  return scratchCanvas;
}

/** Paint an RgbImage directly onto a target canvas (resizing backing buffer if needed). */
export function drawRgbImageToCanvas(img: RgbImage, canvas: HTMLCanvasElement): void {
  if (canvas.width !== img.width || canvas.height !== img.height) {
    canvas.width = img.width;
    canvas.height = img.height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const imageData = ctx.createImageData(img.width, img.height);
  imageData.data.set(img.data);
  ctx.putImageData(imageData, 0, 0);
}

/**
 * Draw a 128x128 Float32Array engine map onto a display canvas (e.g. 256x256),
 * optionally composited smoothly over an RgbImage.
 */
export function drawMapToCanvas(
  map: Float32Array,
  mapWidth: number,
  mapHeight: number,
  canvas: HTMLCanvasElement,
  options: HeatmapRenderOptions,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const targetW = options.baseImage ? options.baseImage.width : canvas.width || mapWidth;
  const targetH = options.baseImage ? options.baseImage.height : canvas.height || mapHeight;
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  ctx.clearRect(0, 0, targetW, targetH);

  if (options.mode === "overlay" && options.baseImage) {
    const baseData = ctx.createImageData(options.baseImage.width, options.baseImage.height);
    baseData.data.set(options.baseImage.data);
    ctx.putImageData(baseData, 0, 0);
  }

  const opacity = clamp01(options.opacity ?? 0.72);
  if (options.mode === "overlay" && opacity <= 0.001) {
    return;
  }

  const scratch = getScratchCanvas(mapWidth, mapHeight);
  const sCtx = scratch.getContext("2d");
  if (!sCtx) return;

  const out = sCtx.createImageData(mapWidth, mapHeight);
  const px = out.data;

  const thr = Math.max(0.5, options.threshold ?? 2.0);
  const maxVal = Math.max(options.maxScore ?? thr * 2.1, thr * 1.4, 3.6);
  const lowGate = thr * 0.36;

  for (let i = 0; i < map.length; i++) {
    const v = Number.isFinite(map[i]) ? map[i] : 0;
    const o = i * 4;

    if (options.mode === "gray") {
      const g = Math.round(clamp01(v) * 255);
      px[o] = g;
      px[o + 1] = g;
      px[o + 2] = g;
      px[o + 3] = 255;
      continue;
    }

    if (options.mode === "cobalt") {
      const t = clamp01(v);
      // Warm cream/paper background -> crisp cobalt -> deep navy ink
      px[o] = Math.round(248 - t * (248 - 17));
      px[o + 1] = Math.round(247 - t * (247 - 56));
      px[o + 2] = Math.round(244 - t * (244 - 168));
      px[o + 3] = 255;
      continue;
    }

    if (options.mode === "heat") {
      const t = clamp01(v / maxVal);
      if (t < 0.08) {
        px[o] = 242;
        px[o + 1] = 240;
        px[o + 2] = 234;
        px[o + 3] = 255;
      } else {
        const [r, g, b] = heatRampColor(t);
        px[o] = r;
        px[o + 1] = g;
        px[o + 2] = b;
        px[o + 3] = 255;
      }
      continue;
    }

    // overlay mode: stay crystal clear on healthy regions, light up near/above threshold
    if (v <= lowGate) {
      px[o + 3] = 0;
      continue;
    }
    const tNorm = clamp01((v - lowGate) / Math.max(1e-4, maxVal - lowGate));
    const [r, g, b] = heatRampColor(tNorm);
    const alphaCurve = Math.min(1, Math.pow(tNorm, 0.72) * 1.15);
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = Math.round(alphaCurve * opacity * 255);
  }

  sCtx.putImageData(out, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(scratch, 0, 0, targetW, targetH);
  ctx.restore();
}

/**
 * Decode any user-uploaded image File onto a center-cropped square RGBA RgbImage.
 * Works cleanly across JPEG, PNG, and WebP without leaving object URLs dangling.
 */
export async function decodeImageFileToRgb(file: File, targetSize = 256): Promise<RgbImage> {
  if (!file.type.startsWith("image/")) {
    throw new Error(`"${file.name}" is not a supported image file (use PNG, JPG, or WebP).`);
  }
  if (file.size > 20 * 1024 * 1024) {
    throw new Error(`"${file.name}" is larger than 20 MB. Please choose a smaller photo.`);
  }

  const canvas = document.createElement("canvas");
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Could not initialize browser canvas to decode image.");
  }

  let source: CanvasImageSource;
  let srcW: number;
  let srcH: number;
  let cleanup: () => void = () => {};

  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      source = bitmap;
      srcW = bitmap.width;
      srcH = bitmap.height;
      cleanup = () => bitmap.close();
    } catch {
      const fallback = await loadViaHtmlImage(file);
      source = fallback.img;
      srcW = fallback.img.naturalWidth;
      srcH = fallback.img.naturalHeight;
      cleanup = fallback.cleanup;
    }
  } else {
    const fallback = await loadViaHtmlImage(file);
    source = fallback.img;
    srcW = fallback.img.naturalWidth;
    srcH = fallback.img.naturalHeight;
    cleanup = fallback.cleanup;
  }

  try {
    if (srcW <= 0 || srcH <= 0) {
      throw new Error(`"${file.name}" decoded with empty dimensions.`);
    }
    // Cover center-crop so rectangular phone photos keep aspect ratio cleanly
    const side = Math.min(srcW, srcH);
    const sx = (srcW - side) / 2;
    const sy = (srcH - side) / 2;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, sx, sy, side, side, 0, 0, targetSize, targetSize);
    const data = new Uint8ClampedArray(ctx.getImageData(0, 0, targetSize, targetSize).data);
    return { width: targetSize, height: targetSize, data };
  } finally {
    cleanup();
  }
}

function loadViaHtmlImage(
  file: File,
): Promise<{ img: HTMLImageElement; cleanup: () => void }> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve({ img, cleanup: () => URL.revokeObjectURL(url) });
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not read "${file.name}". Please try another PNG or JPG image.`));
    };
    img.src = url;
  });
}

/** Generate a tiny data URL thumbnail preview for an uploaded RgbImage. */
export function rgbImageToDataUrl(img: RgbImage, thumbSize = 96): string {
  const srcCanvas = getScratchCanvas(img.width, img.height);
  drawRgbImageToCanvas(img, srcCanvas);
  const dst = document.createElement("canvas");
  dst.width = thumbSize;
  dst.height = thumbSize;
  const ctx = dst.getContext("2d");
  if (!ctx) return "";
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(srcCanvas, 0, 0, thumbSize, thumbSize);
  return dst.toDataURL("image/png");
}
