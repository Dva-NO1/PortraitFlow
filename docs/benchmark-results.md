# PortraitFlow Benchmark Report

> **Important Methodology & Scope Disclosure (`ENGINE-SPEC.md` Section 5.1)**
> - All measurements use a **programmatically generated synthetic portrait image** (`generate_synthetic_portrait`), intended solely for algorithmic correctness, tiling, and performance benchmarking — **NOT photographic visual-quality sign-off**.
> - Multi-effect scaling (**0 / 1 / 2 / 3 / 5 / 9 / 15 effects**) uses `make_p2_effect_specs`, combining up to **10 distinct implemented operators** across Texture (`SkinSmoothing`, `TextureEnhance`, `Hydration`), Color (`SkinTone`, `Whitening`, `Rosiness`, `Brightening`), and Geometry (`FaceSlim`, `FacialFeature`, `BodySlim`). The **15-effect** tier adds 5 parameterized extra passes across existing operators to exercise large-graph scaling.
> - Fixed one-time setup (synthetic image generation, preview resize) and steady-state source GPU upload are separated from graph compute so independent vs. shared paths are compared without double-counting fixed preparation costs.

## Environment & Backend Summary

| Item | Value |
| --- | --- |
| CPU Backend | Multi-threaded CPU (32 worker threads) (hardware threads: 32) |
| OpenCL Backend | Available — NVIDIA GeForce RTX 5060 Laptop GPU (NVIDIA CUDA, 26 CUs, 8150 MB VRAM, OpenCL 3.0 CUDA) |
| Vulkan Backend | Available — NVIDIA GeForce RTX 5060 Laptop GPU (Vulkan 1.4.329, DEVICE_LOCAL 7899 MB) |
| Preview Tier | 1920x1280 (2.46 MP) |
| 100% Original-Pixel ROI | 1280x720 centered at (2864, 1976) on 7008x4672 |
| Full-Resolution Export | 7008x4672 (32.74 MP) |
| Tile Size / Steady Iters | 256 px / 3 timed runs (median reported) |
| One-Time Prep (excluded from compute) | Generate full synthetic: 267.22 ms; Resize preview: 14.07 ms |

## Table 1 — Cold vs Warm Cache & Resolution Tiers (3-Effect Diverse Pipeline: Texture + Color + Geometry)

| Backend | Tier | Cold First Run (ms) | Warm Cache Hit (ms) | Steady Full w/ D2H (ms) | Steady GPU-Only (ms) | Incremental w/ D2H (ms) | Incremental GPU-Only (ms) | Steady D2H |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) | 250.59 | 0.018 | 262.66 | — | 19.21 | — | 0 |
| CPU | 100% ROI (1280x720 on 7008x4672) | 128.40 | — | 124.65 | — | 9.63 | — | 0 |
| CPU | Full Export (7008x4672) | 3190.43 | — | 3014.52 | — | 215.68 | — | 0 |
| OpenCL | Preview (1920x1280) | 26.75 | 0.021 | 13.80 | 7.34 | 7.90 | 1.20 | 1 (37.5 MB) |
| OpenCL | 100% ROI (1280x720 on 7008x4672) | 120.61 | — | 11.84 | 3.41 | 6.53 | 0.468 | 1 (14.1 MB) |
| OpenCL | Full Export (7008x4672) | 320.09 | — | 202.85 | 118.43 | 92.50 | 18.40 | 1 (499.6 MB) |
| Vulkan | Preview (1920x1280) | 27.81 | 0.022 | 13.43 | 3.56 | 8.83 | 0.442 | 1 (37.5 MB) |
| Vulkan | 100% ROI (1280x720 on 7008x4672) | 159.52 | — | 13.01 | 4.09 | 7.51 | 0.158 | 1 (14.1 MB) |
| Vulkan | Full Export (7008x4672) | 291.04 | — | 212.08 | 80.71 | 114.77 | 4.34 | 1 (499.6 MB) |

*Measured standalone source H2D upload (included in Cold First Run, excluded from steady-state scaling):* OpenCL Preview (1920x1280) = 4.88 ms; OpenCL 100% ROI (1280x720 on 7008x4672) = 51.04 ms; OpenCL Full Export (7008x4672) = 48.64 ms; Vulkan Preview (1920x1280) = 6.42 ms; Vulkan 100% ROI (1280x720 on 7008x4672) = 88.43 ms; Vulkan Full Export (7008x4672) = 77.04 ms.

## Table 2 — Effect Scaling Curve & Shared Frequency-Basis Savings (Preview 1920x1280)

*Note: Marginal (ms/eff) = `(T(N) - T(N_prev)) / (N - N_prev)`. Source image is pre-uploaded once before timing so fixed setup/upload is not double-counted. Counts `0..9` use strictly distinct P2 operators (shared mode reuses one `FrequencySplit`/`FrequencyMerge` across all Texture operators); count `15` adds 5 parameterized extra passes.*

### CPU

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.005 | — | 0.005 | — | 1.00x | 0.0% |
| 1 | 201.47 | 201.47 | 183.58 | 183.58 | 0.91x | -9.7% |
| 2 | 205.83 | 4.36 | 202.96 | 19.38 | 0.99x | -1.4% |
| 3 | 249.85 | 44.02 | 265.81 | 62.85 | 1.06x | 6.0% |
| 5 | 285.61 | 17.88 | 371.82 | 53.00 | 1.30x | 23.2% |
| 9 | 398.73 | 28.28 | 584.29 | 53.12 | 1.47x | 31.8% |
| 15 | 605.60 | 34.48 | 921.28 | 56.16 | 1.52x | 34.3% |

### OpenCL

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.008 | — | 0.008 | — | 1.00x | 0.0% |
| 1 | 10.23 | 10.22 | 10.37 | 10.36 | 1.01x | 1.4% |
| 2 | 12.51 | 2.28 | 11.92 | 1.55 | 0.95x | -4.9% |
| 3 | 11.40 | -1.108 | 11.38 | -0.540 | 1.00x | -0.2% |
| 5 | 13.82 | 1.21 | 17.08 | 2.85 | 1.24x | 19.1% |
| 9 | 18.89 | 1.27 | 23.36 | 1.57 | 1.24x | 19.1% |
| 15 | 25.13 | 1.04 | 35.31 | 1.99 | 1.40x | 28.8% |

### Vulkan

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.005 | — | 0.005 | — | 1.00x | 0.0% |
| 1 | 10.47 | 10.47 | 10.70 | 10.70 | 1.02x | 2.1% |
| 2 | 11.23 | 0.755 | 10.68 | -0.016 | 0.95x | -5.1% |
| 3 | 11.03 | -0.193 | 10.84 | 0.153 | 0.98x | -1.8% |
| 5 | 12.61 | 0.789 | 13.18 | 1.17 | 1.04x | 4.3% |
| 9 | 13.60 | 0.248 | 16.25 | 0.769 | 1.20x | 16.3% |
| 15 | 17.13 | 0.588 | 22.37 | 1.02 | 1.31x | 23.4% |

## Table 3 — Incremental Recompute vs Full Recompute (Shared Graph, Preview 1920x1280)

| Backend | Graph | Edited Node | Executed / Total | Incremental (ms) | Full Recompute (ms) | Speedup (x) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | 3-effect | Last Color (SkinTone) | 1 / 6 | 17.82 | 255.41 | 14.33x |
| CPU | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 129.84 | 255.41 | 1.97x |
| CPU | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 262.39 | 255.41 | 0.97x |
| CPU | 15-effect | Last Color (Brightening_2) | 1 / 18 | 19.57 | 563.83 | 28.81x |
| CPU | 15-effect | Middle Texture (Hydration) | 10 / 18 | 161.56 | 563.83 | 3.49x |
| CPU | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 548.59 | 563.83 | 1.03x |
| OpenCL (w/ D2H) | 3-effect | Last Color (SkinTone) | 1 / 6 | 6.60 | 14.46 | 2.19x |
| OpenCL (w/ D2H) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 8.92 | 14.46 | 1.62x |
| OpenCL (w/ D2H) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 11.98 | 14.46 | 1.21x |
| OpenCL (w/ D2H) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 6.33 | 27.89 | 4.41x |
| OpenCL (w/ D2H) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 16.91 | 27.89 | 1.65x |
| OpenCL (w/ D2H) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 24.88 | 27.89 | 1.12x |
| OpenCL (GPU-Resident) | 3-effect | Last Color (SkinTone) | 1 / 6 | 1.14 | 6.29 | 5.54x |
| OpenCL (GPU-Resident) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 3.61 | 6.29 | 1.74x |
| OpenCL (GPU-Resident) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 6.36 | 6.29 | 0.99x |
| OpenCL (GPU-Resident) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 1.16 | 21.04 | 18.19x |
| OpenCL (GPU-Resident) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 11.57 | 21.04 | 1.82x |
| OpenCL (GPU-Resident) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 22.27 | 21.04 | 0.94x |
| Vulkan (w/ D2H) | 3-effect | Last Color (SkinTone) | 1 / 6 | 7.98 | 11.66 | 1.46x |
| Vulkan (w/ D2H) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 9.34 | 11.66 | 1.25x |
| Vulkan (w/ D2H) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 10.38 | 11.66 | 1.12x |
| Vulkan (w/ D2H) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 7.97 | 16.04 | 2.01x |
| Vulkan (w/ D2H) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 11.98 | 16.04 | 1.34x |
| Vulkan (w/ D2H) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 15.08 | 16.04 | 1.06x |
| Vulkan (GPU-Resident) | 3-effect | Last Color (SkinTone) | 1 / 6 | 0.342 | 3.03 | 8.86x |
| Vulkan (GPU-Resident) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 1.41 | 3.03 | 2.14x |
| Vulkan (GPU-Resident) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 2.63 | 3.03 | 1.15x |
| Vulkan (GPU-Resident) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 0.375 | 7.20 | 19.20x |
| Vulkan (GPU-Resident) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 4.15 | 7.20 | 1.74x |
| Vulkan (GPU-Resident) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 7.53 | 7.20 | 0.96x |

## Table 4 — Resource Pooling & GPU Residency Stats (5-Effect Shared Chain, Preview 1920x1280)

| Backend | Host Pool (Hits / Misses / Peak MB) | Device Pool (Hits / Misses / Peak MB) | 5-Effect Readback (H2D / D2H) | 5-Effect Device-Only (D2H) |
| --- | --- | --- | --- | ---: |
| CPU | 22 / 10 / 375.0 MB | 0 / 0 / 0.0 MB | 0 (0.0 MB) / 0 (0.0 MB) | 0 |
| OpenCL | 0 / 0 / 0.0 MB | 25 / 11 / 412.5 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |
| Vulkan | 0 / 0 / 0.0 MB | 25 / 11 / 412.5 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |

## Table 5 — P0 Critical Path Segmented Breakdown (3-Effect Diverse P2 Pipeline)

*Split into wall-clock phases (`Total = H2D + Compute + Composite + Sync Wait + D2H + Graph Overhead`); `GPU Kernel HW` reports hardware device kernel time measured via GPU device profiling (OpenCL `clGetEventProfilingInfo` / Vulkan `VkQueryPool` timestamps).*

| Backend | Scenario | Total (ms) | H2D (ms) | Compute (ms) | Composite (ms) | Sync Wait (ms) | D2H (ms) | Overhead (ms) | GPU Kernel HW (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) — Cold | 250.59 | 0.000 | 242.81 | 7.60 | 0.000 | 0.000 | 0.179 | — |
| CPU | Preview (1920x1280) — Steady Full | 262.66 | 0.000 | 256.15 | 6.21 | 0.000 | 0.000 | 0.163 | — |
| CPU | Preview (1920x1280) — Inc Last Node | 19.21 | 0.000 | 19.15 | 0.000 | 0.000 | 0.000 | 0.062 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Cold | 128.40 | 0.000 | 124.37 | 3.91 | 0.000 | 0.000 | 0.126 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Steady Full | 124.65 | 0.000 | 122.27 | 3.00 | 0.000 | 0.000 | 0.146 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 9.63 | 0.000 | 9.57 | 0.000 | 0.000 | 0.000 | 0.059 | — |
| CPU | Full Export (7008x4672) — Cold | 3190.43 | 0.000 | 3022.85 | 167.42 | 0.000 | 0.000 | 0.165 | — |
| CPU | Full Export (7008x4672) — Steady Full | 3014.52 | 0.000 | 2935.02 | 79.30 | 0.000 | 0.000 | 0.207 | — |
| CPU | Full Export (7008x4672) — Inc Last Node | 215.68 | 0.000 | 215.58 | 0.000 | 0.000 | 0.000 | 0.102 | — |
| OpenCL | Preview (1920x1280) — Cold | 26.75 | 4.90 | 8.56 | 3.57 | 1.16 | 8.32 | 0.244 | 6.23 |
| OpenCL | Preview (1920x1280) — Steady Full | 13.80 | 0.000 | 4.65 | 1.55 | 0.232 | 6.63 | 1.25 | 6.09 |
| OpenCL | Preview (1920x1280) — Steady GPU-Only | 7.34 | 0.000 | 5.03 | 1.43 | 0.251 | 0.000 | 0.142 | 6.29 |
| OpenCL | Preview (1920x1280) — Inc Last Node | 7.90 | 0.000 | 1.02 | 0.000 | 0.273 | 6.62 | 0.073 | 0.613 |
| OpenCL | Preview (1920x1280) — Inc Last GPU-Only | 1.20 | 0.000 | 1.14 | 0.000 | 0.005 | 0.000 | 0.041 | 0.687 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Cold | 120.61 | 48.77 | 11.01 | 1.79 | 52.62 | 6.20 | 0.229 | 2.94 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady Full | 11.84 | 0.000 | 3.76 | 0.458 | 0.287 | 5.92 | 2.16 | 2.56 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 3.41 | 0.000 | 2.45 | 0.619 | 0.009 | 0.000 | 0.087 | 2.71 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 6.53 | 0.000 | 0.662 | 0.000 | 0.125 | 5.58 | 0.081 | 0.248 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 0.468 | 0.000 | 0.434 | 0.000 | 0.004 | 0.000 | 0.034 | 0.213 |
| OpenCL | Full Export (7008x4672) — Cold | 320.09 | 67.54 | 144.95 | 33.23 | 0.012 | 72.59 | 1.78 | 84.16 |
| OpenCL | Full Export (7008x4672) — Steady Full | 202.85 | 0.000 | 76.55 | 16.88 | 0.298 | 72.94 | 28.34 | 74.24 |
| OpenCL | Full Export (7008x4672) — Steady GPU-Only | 118.43 | 0.000 | 86.50 | 20.41 | 0.014 | 0.000 | 1.83 | 82.10 |
| OpenCL | Full Export (7008x4672) — Inc Last Node | 92.50 | 0.000 | 16.10 | 0.000 | 0.013 | 75.05 | 0.348 | 9.58 |
| OpenCL | Full Export (7008x4672) — Inc Last GPU-Only | 18.40 | 0.000 | 17.97 | 0.000 | 0.013 | 0.000 | 0.424 | 11.06 |
| Vulkan | Preview (1920x1280) — Cold | 27.81 | 8.37 | 2.78 | 0.923 | 7.08 | 8.54 | 0.121 | 2.94 |
| Vulkan | Preview (1920x1280) — Steady Full | 13.43 | 0.000 | 0.213 | 0.024 | 3.54 | 8.54 | 1.34 | 3.37 |
| Vulkan | Preview (1920x1280) — Steady GPU-Only | 3.56 | 0.000 | 0.133 | 0.024 | 3.18 | 0.000 | 0.067 | 2.89 |
| Vulkan | Preview (1920x1280) — Inc Last Node | 8.83 | 0.000 | 0.092 | 0.000 | 0.484 | 7.98 | 0.077 | 0.273 |
| Vulkan | Preview (1920x1280) — Inc Last GPU-Only | 0.442 | 0.000 | 0.036 | 0.000 | 0.369 | 0.000 | 0.036 | 0.298 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Cold | 159.52 | 86.42 | 12.07 | 1.78 | 51.55 | 7.54 | 0.161 | 0.741 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Steady Full | 13.01 | 0.000 | 0.207 | 0.015 | 3.73 | 7.55 | 1.56 | 3.55 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 4.09 | 0.000 | 0.111 | 0.015 | 3.89 | 0.000 | 0.072 | 3.73 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 7.51 | 0.000 | 0.058 | 0.000 | 0.241 | 7.21 | 0.098 | 0.048 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 0.158 | 0.000 | 0.023 | 0.000 | 0.102 | 0.000 | 0.037 | 0.039 |
| Vulkan | Full Export (7008x4672) — Cold | 291.04 | 81.93 | 12.20 | 2.18 | 86.03 | 108.56 | 0.136 | 32.37 |
| Vulkan | Full Export (7008x4672) — Steady Full | 212.08 | 0.000 | 1.50 | 0.251 | 79.14 | 112.88 | 16.86 | 78.66 |
| Vulkan | Full Export (7008x4672) — Steady GPU-Only | 80.71 | 0.000 | 1.14 | 0.242 | 79.24 | 0.000 | 0.103 | 79.05 |
| Vulkan | Full Export (7008x4672) — Inc Last Node | 114.77 | 0.000 | 0.340 | 0.000 | 4.10 | 109.69 | 0.122 | 3.81 |
| Vulkan | Full Export (7008x4672) — Inc Last GPU-Only | 4.34 | 0.000 | 0.260 | 0.000 | 3.94 | 0.000 | 0.043 | 3.58 |

## Table 6 — P1.5 Operator Fusion Speedup (Preview 1920x1280)

*Compares default fine-grained execution (`enable_fusion=false`) against contiguous kernel fusion (`enable_fusion=true`, collapsing fusible Frequency+Merge chains and Color chains into single passes).*

| Backend | Workload | Fused Passes / Nodes | Unfused (ms) | Fused (ms) | Speedup (x) | Saved (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 217.41 | 197.69 | 1.10x | 9.1% |
| CPU | 10-Op Diverse P2 Pipeline | 2 / 7 | 424.94 | 417.14 | 1.02x | 1.8% |
| OpenCL (w/ D2H) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 17.70 | 9.52 | 1.86x | 46.2% |
| OpenCL (w/ D2H) | 10-Op Diverse P2 Pipeline | 2 / 7 | 19.85 | 13.65 | 1.45x | 31.2% |
| OpenCL (GPU-Resident) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 11.79 | 3.54 | 3.33x | 70.0% |
| OpenCL (GPU-Resident) | 10-Op Diverse P2 Pipeline | 2 / 7 | 14.13 | 8.12 | 1.74x | 42.5% |
| Vulkan (w/ D2H) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 13.89 | 10.43 | 1.33x | 24.9% |
| Vulkan (w/ D2H) | 10-Op Diverse P2 Pipeline | 2 / 7 | 14.50 | 12.15 | 1.19x | 16.2% |
| Vulkan (GPU-Resident) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 4.79 | 1.79 | 2.67x | 62.6% |
| Vulkan (GPU-Resident) | 10-Op Diverse P2 Pipeline | 2 / 7 | 5.44 | 3.57 | 1.52x | 34.4% |

