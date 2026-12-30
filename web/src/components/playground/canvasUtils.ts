import type { InspectionResult, RgbImage } from "../../engine";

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

/**
 * Decode an uploaded image file preserving its full natural aspect ratio
 * (resized so max(width, height) <= maxSide). Lets the UI switch freely between
 * "Center Crop" and "Fit Whole Photo" without re-decoding files.
 */
export async function decodeImageFilePreserveAspect(
  file: File,
  maxSide = 512,
): Promise<RgbImage> {
  if (!file.type.startsWith("image/")) {
    throw new Error(`"${file.name}" is not a supported image file (use PNG, JPG, or WebP).`);
  }
  if (file.size > 20 * 1024 * 1024) {
    throw new Error(`"${file.name}" is larger than 20 MB. Please choose a smaller photo.`);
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
    const scale = Math.min(1, maxSide / Math.max(srcW, srcH));
    const dstW = Math.max(16, Math.round(srcW * scale));
    const dstH = Math.max(16, Math.round(srcH * scale));
    const canvas = document.createElement("canvas");
    canvas.width = dstW;
    canvas.height = dstH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Could not initialize browser canvas to decode image.");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, 0, 0, srcW, srcH, 0, 0, dstW, dstH);
    const data = new Uint8ClampedArray(ctx.getImageData(0, 0, dstW, dstH).data);
    return { width: dstW, height: dstH, data };
  } finally {
    cleanup();
  }
}

/**
 * Render and trigger download of a crisp 1240x660 light Editorial Precision Lab
 * inspection report PNG (Input | Heatmap Overlay | Verdict, metrics & Smart Gates).
 */
export function exportInspectionReportPng(
  queryImage: RgbImage,
  result: InspectionResult,
  shotCount: number,
  backboneLabel: string,
  overlayOpacity = 0.72,
): void {
  const W = 1240;
  const H = 660;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d");
  if (!ctx) return;

  // Background
  ctx.fillStyle = "#F8F7F4";
  ctx.fillRect(0, 0, W, H);

  // Header strip
  ctx.fillStyle = "#111827";
  ctx.fillRect(0, 0, W, 74);
  ctx.fillStyle = "#1D4ED8";
  ctx.fillRect(0, 74, W, 4);
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "bold 24px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("SpecGate-AD (v0.4 Guards) — Inspection Report", 36, 46);
  ctx.fillStyle = "#93C5FD";
  ctx.font = "600 14px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.textAlign = "right";
  ctx.fillText("specgate-ad.vercel.app", W - 36, 44);
  ctx.textAlign = "left";

  const drawPanelCard = (x: number, y: number, w: number, h: number) => {
    ctx.fillStyle = "#FFFFFF";
    ctx.strokeStyle = "#E2DFD7";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 12);
    ctx.fill();
    ctx.stroke();
  };

  // Left: Input Query
  const panelY = 108;
  const imgSize = 340;
  drawPanelCard(36, panelY, 372, 420);
  ctx.fillStyle = "#111827";
  ctx.font = "bold 15px system-ui, Segoe UI, sans-serif";
  ctx.fillText("Input Query", 52, panelY + 32);
  const srcCv = document.createElement("canvas");
  drawRgbImageToCanvas(queryImage, srcCv);
  ctx.drawImage(srcCv, 52, panelY + 48, imgSize, imgSize);
  ctx.fillStyle = "#64748B";
  ctx.font = "500 12px system-ui, Segoe UI, sans-serif";
  ctx.fillText(`${shotCount} normal reference${shotCount === 1 ? "" : "s"} · ${backboneLabel}`, 52, panelY + 406);

  // Middle: Heatmap Overlay
  drawPanelCard(428, panelY, 372, 420);
  ctx.fillStyle = "#111827";
  ctx.font = "bold 15px system-ui, Segoe UI, sans-serif";
  ctx.fillText("SpecGate-AD Heatmap Overlay", 444, panelY + 32);
  const ovCv = document.createElement("canvas");
  drawMapToCanvas(result.maps.final, result.workSize, result.workSize, ovCv, {
    mode: "overlay",
    baseImage: queryImage,
    threshold: result.threshold,
    opacity: overlayOpacity,
  });
  ctx.drawImage(ovCv, 444, panelY + 48, imgSize, imgSize);
  ctx.fillStyle = "#64748B";
  ctx.font = "500 12px system-ui, Segoe UI, sans-serif";
  ctx.fillText(`Guided + Morph Top-Hat · Cutoff ${result.threshold.toFixed(2)}`, 444, panelY + 406);

  // Right: Verdict & Metrics
  const isDefect = result.verdict === "DEFECT";
  drawPanelCard(820, panelY, 384, 420);
  ctx.fillStyle = isDefect ? "#FEF2F2" : "#ECFDF5";
  ctx.strokeStyle = isDefect ? "#FECACA" : "#A7F3D0";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(840, panelY + 20, 344, 86, 10);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = isDefect ? "#B91C1C" : "#047857";
  ctx.font = "bold 26px system-ui, Segoe UI, sans-serif";
  ctx.fillText(isDefect ? "DEFECT DETECTED" : "PASS — NORMAL", 860, panelY + 60);
  ctx.fillStyle = "#334155";
  ctx.font = "500 13px system-ui, Segoe UI, sans-serif";
  ctx.fillText(
    `Confidence ${result.confidencePct.toFixed(1)}% · Area ${result.defectAreaPct.toFixed(1)}%`,
    860,
    panelY + 86,
  );

  const metrics: readonly [string, string][] = [
    ["Image Score", result.imageScore.toFixed(2)],
    ["Cutoff Threshold", result.threshold.toFixed(2)],
    ["Inference Time", `${result.elapsedMs.toFixed(1)} ms`],
    ["Raw RGB Baseline", result.baselineScores.rgbBaseline.toFixed(2)],
  ];
  metrics.forEach(([lbl, val], i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const mx = 840 + col * 176;
    const my = panelY + 124 + row * 72;
    ctx.fillStyle = "#F8F7F4";
    ctx.strokeStyle = "#E2DFD7";
    ctx.beginPath();
    ctx.roundRect(mx, my, 168, 60, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#64748B";
    ctx.font = "600 11px system-ui, Segoe UI, sans-serif";
    ctx.fillText(lbl, mx + 12, my + 22);
    ctx.fillStyle = "#111827";
    ctx.font = "bold 20px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillText(val, mx + 12, my + 48);
  });

  // Smart Gate level shares
  ctx.fillStyle = "#111827";
  ctx.font = "bold 13px system-ui, Segoe UI, sans-serif";
  ctx.fillText("Smart Volume Knobs (NSR Gate Shares)", 840, panelY + 294);
  const gates: readonly [string, number, string][] = [
    ["Level 1 (Fine detail)", result.l1Share, "#1D4ED8"],
    ["Level 2 (Mid texture)", result.l2Share, "#0284C7"],
    ["Level 3 (Coarse structure)", result.l3Share, "#475569"],
  ];
  gates.forEach(([lbl, share, color], i) => {
    const gy = panelY + 312 + i * 32;
    ctx.fillStyle = "#475569";
    ctx.font = "500 12px system-ui, Segoe UI, sans-serif";
    ctx.fillText(lbl, 840, gy + 12);
    ctx.fillStyle = "#E2E8F0";
    ctx.fillRect(1002, gy + 2, 132, 12);
    ctx.fillStyle = color;
    ctx.fillRect(1002, gy + 2, Math.max(2, Math.round(share * 132)), 12);
    ctx.fillStyle = "#111827";
    ctx.font = "bold 12px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(share * 100)}%`, 1182, gy + 12);
    ctx.textAlign = "left";
  });

  // Footer
  ctx.fillStyle = "#64748B";
  ctx.font = "500 13px system-ui, Segoe UI, sans-serif";
  const ts = new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
  ctx.fillText(`Generated locally in-browser (zero image upload) · ${ts}`, 36, 580);
  ctx.fillText("Summary: " + result.plainSummary.slice(0, 118), 36, 610);

  const link = document.createElement("a");
  link.download = `specgate-ad-${result.verdict.toLowerCase()}-${Date.now()}.png`;
  link.href = c.toDataURL("image/png");
  link.click();
}
