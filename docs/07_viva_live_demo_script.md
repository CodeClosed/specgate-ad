# Step 7: 90-Second Live Viva Demo Script (BCSE417P)

Use this click-by-click walkthrough during your faculty review or final viva to demonstrate **SpecGate-AD v0.3** live on **https://specgate-ad.vercel.app** — no GPU or Colab session required during the presentation.

> **Before walking in (30 seconds prep):**
> - Open `https://specgate-ad.vercel.app` in Chrome/Edge at 100% zoom, already scrolled near the Live Playground.
> - Keep `external_stress_samples/05_phone_screen_guard_cropped/` (or your raw `Downloads/phone_screen_guard_dataset/`) open in a side File Explorer window.
> - Keep `presentation/SpecGate_AD_BCSE417P.pptx` ready on Slide 14 (Smartphone Case Study) and Slide 15 (QR Code).

---

## Timed Walkthrough (90 Seconds Total)

### `0:00 – 0:20` | Hook: Factory Scratch + Harsh Glare Stress Test
1. Leave Step 1 on **Factory Samples → Metal Nut → Defective**.
2. Point at the **Instant Inspection Verdict** (`DEFECT DETECTED`) and say:
   > *"This runs our exact SpecGate-AD v0.3 pipeline live in your browser from just 3 healthy photos — zero training, zero GPU, zero defects seen."*
3. Click **Harsh Glare** (then **Dark Room**) in Step 2.
   > *"When factory lighting breaks, raw RGB pixel matching degrades and triggers false alarms. Our Multi-Scale Retinex branch strips away lighting drift while keeping the defect locked right onto the scratch."*
4. Click the **Side-by-Side Comparison** tab in Step 3 (`Raw RGB` vs `Naive Wavelet` vs `SpecGate-AD`).

### `0:20 – 0:40` | Core Novelty: Smart Volume Knobs (NSR Variance Gate)
1. Switch Step 1 from **Metal Nut** (smooth machined metal) to **Carpet** (noisy woven texture).
2. Point at the **Live Smart Volume Knobs** chart:
   > *"A professor always asks: won't wavelets amplify noise on carpet? Watch — without seeing a single defect, our dimensionless NSR Variance Gate automatically turns up fine Level-1 bands on smooth metal nuts and turns down noisy `HH1` on chaotic carpet."*
3. Briefly click **Plain English ↔ Math & Research** in the top bar:
   > *"Faculty can view the exact equations, while non-technical reviewers read plain English."*

### `0:40 – 1:10` | Live Unseen Real-World Stress Test (Smartphone Screen Guard)
1. Switch Step 1 to **Upload Your Own**.
2. Drop your 5 normal phone photos (`normal_1..5.jpg`) and `damaged_1.jpg` (from `phone_screen_guard_dataset`).
   - Show the **bezel edge challenge** first at `Full frame` (`0%`).
   - Now drag **Surface Focus (Trim Outer Margins)** up to **`30–40%`** so the bezel disappears live in front of the panel!
   > *"Because real phone photos shift slightly between shots, dragging Surface Focus trims the outer bezel in-browser — watch the heatmap lock dead-center onto the diagonal glass crack."*
3. Toggle **Dark Room** — show SpecGate-AD stays locked on the crack while Raw RGB misses it.
4. Optional bonus: drag **Cutoff Sensitivity** slightly left/right to explain how QA engineers trade precision vs. recall interactively without retraining.

### `1:10 – 1:30` | Closing Numbers & QR Handout
1. Switch back to your slides on **Slide 14** (Full PyTorch DINOv2 ViT-B/14 GPU run on the *full uncropped* phone frame!) and **Slide 15** (Conclusion + QR code):
   > *"That browser demo used a lightweight 128×128 engine so anyone can test it anywhere. On our Tesla T4 GPU with frozen DINOv2 ViT-B/14, SpecGate-AD sweeps 15/15 MVTec AD metrics, wins 10/10 stress-test conditions on strict AUPRO@0.05, leads MVTec AD 2, and runs up to 32.5 FPS in just 4.34 MB. Scan the QR code to try it on your own phone right now."*

---

## 5 Rapid-Fire Follow-Up Questions (Cheat Sheet)

| Question | 15-Second Answer |
| :--- | :--- |
| **"Is the website running DINOv2 in my browser?"** | *"By default, it runs our fast MSR + unit-L1 Haar + NSR Gate + Guided/Top-Hat + 2D Auto-Align + v0.4 noise-guard engine on lightweight 16-D color/Sobel patches for instant zero-GPU use. You can also toggle on real lazy-loaded DINOv2 ViT-S/14 (`q8` ONNX via WebGPU/WASM). All published paper tables use full DINOv2 ViT-B/14 & ViT-S/14 on Tesla T4 / L4."* |
| **"Does it upload my photos to a server?"** | *"Never. Images are decoded locally via HTML5 Canvas (`createImageBitmap`), scored in TypeScript memory, and discarded on refresh."* |
| **"Why add a Surface Focus crop slider?"** | *"Real handheld photos often have 10–20 px alignment jitter along high-contrast borders like phone bezels. Trimming outer margins focuses the local patch bank purely on the inspection surface."* |
| **"How fast is the real GPU model on a factory line?"** | *"ViT-S/14 runs at **30.75 ms (32.5 FPS)** in **4.34 MB**; ViT-B/14 runs at **40.44 ms (24.7 FPS)** in **8.09 MB** — 31.8× smaller than PaDiM (257 MB)."* |
| **"Where is the reproducible code and data?"** | *"Full PyTorch source in `src/specgate_ad/`, GitHub at `https://github.com/CodeClosed/specgate-ad`, Kaggle source dataset `specgate-ad-src v9`, and raw verified CSVs in `outputs/` and `outputs/v04_experiments/`."* |
| **"How did your opt-in v0.4 upgrades perform?"** | *"Verified head-to-head on Colab Pro L4: selective 3×3 impulse guard + monotonic tone alignment + HH1-MAD damping recovered 5% salt-and-pepper AUPRO@0.05 by **+20.79 pts** (57.53→78.32%, I-AUROC +6.40) and dark lighting by **+1.66 pts**, while staying neutral on clean MVTec AD and AD 2."* |
