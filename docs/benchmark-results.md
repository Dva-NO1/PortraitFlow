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
| One-Time Prep (excluded from compute) | Generate full synthetic: 277.92 ms; Resize preview: 15.43 ms |

## Table 1 — Cold vs Warm Cache & Resolution Tiers (3-Effect Diverse Pipeline: Texture + Color + Geometry)

| Backend | Tier | Cold First Run (ms) | Warm Cache Hit (ms) | Steady Full w/ D2H (ms) | Steady GPU-Only (ms) | Incremental w/ D2H (ms) | Incremental GPU-Only (ms) | Steady D2H |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) | 281.29 | 0.020 | 256.49 | — | 18.11 | — | 0 |
| CPU | 100% ROI (1280x720 on 7008x4672) | 132.13 | — | 127.02 | — | 9.38 | — | 0 |
| CPU | Full Export (7008x4672) | 3014.41 | — | 2832.38 | — | 209.20 | — | 0 |
| OpenCL | Preview (1920x1280) | 22.96 | 0.028 | 10.96 | 4.80 | 4.02 | 1.03 | 1 (37.5 MB) |
| OpenCL | 100% ROI (1280x720 on 7008x4672) | 126.58 | — | 9.07 | 2.25 | 1.62 | 0.525 | 1 (14.1 MB) |
| OpenCL | Full Export (7008x4672) | 257.81 | — | 135.72 | 62.43 | 50.03 | 12.44 | 1 (499.6 MB) |
| Vulkan | Preview (1920x1280) | 26.70 | 0.019 | 9.52 | 2.92 | 6.01 | 0.577 | 1 (37.5 MB) |
| Vulkan | 100% ROI (1280x720 on 7008x4672) | 166.49 | — | 7.85 | 1.12 | 3.03 | 0.164 | 1 (14.1 MB) |
| Vulkan | Full Export (7008x4672) | 286.04 | — | 140.21 | 45.71 | 69.21 | 3.68 | 1 (499.6 MB) |

*Measured standalone source H2D upload (included in Cold First Run, excluded from steady-state scaling):* OpenCL Preview (1920x1280) = 4.88 ms; OpenCL 100% ROI (1280x720 on 7008x4672) = 52.27 ms; OpenCL Full Export (7008x4672) = 50.23 ms; Vulkan Preview (1920x1280) = 6.32 ms; Vulkan 100% ROI (1280x720 on 7008x4672) = 79.21 ms; Vulkan Full Export (7008x4672) = 70.71 ms.

## Table 2 — Effect Scaling Curve & Shared Frequency-Basis Savings (Preview 1920x1280)

*Note: Marginal (ms/eff) = `(T(N) - T(N_prev)) / (N - N_prev)`. Source image is pre-uploaded once before timing so fixed setup/upload is not double-counted. Counts `0..9` use strictly distinct P2 operators (shared mode reuses one `FrequencySplit`/`FrequencyMerge` across all Texture operators); count `15` adds 5 parameterized extra passes.*

### CPU

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.005 | — | 0.005 | — | 1.00x | 0.0% |
| 1 | 183.46 | 183.46 | 183.20 | 183.19 | 1.00x | -0.1% |
| 2 | 205.60 | 22.14 | 202.07 | 18.87 | 0.98x | -1.7% |
| 3 | 252.05 | 46.45 | 253.80 | 51.73 | 1.01x | 0.7% |
| 5 | 300.98 | 24.46 | 386.80 | 66.50 | 1.29x | 22.2% |
| 9 | 402.22 | 25.31 | 568.86 | 45.51 | 1.41x | 29.3% |
| 15 | 560.71 | 26.42 | 936.79 | 61.32 | 1.67x | 40.1% |

### OpenCL

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.007 | — | 0.007 | — | 1.00x | 0.0% |
| 1 | 7.53 | 7.52 | 7.14 | 7.14 | 0.95x | -5.4% |
| 2 | 9.20 | 1.67 | 8.83 | 1.69 | 0.96x | -4.2% |
| 3 | 10.37 | 1.17 | 9.37 | 0.543 | 0.90x | -10.7% |
| 5 | 12.97 | 1.30 | 16.04 | 3.33 | 1.24x | 19.1% |
| 9 | 17.02 | 1.01 | 23.47 | 1.86 | 1.38x | 27.5% |
| 15 | 25.27 | 1.37 | 31.39 | 1.32 | 1.24x | 19.5% |

### Vulkan

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.005 | — | 0.005 | — | 1.00x | 0.0% |
| 1 | 7.98 | 7.97 | 7.56 | 7.55 | 0.95x | -5.6% |
| 2 | 8.62 | 0.639 | 7.86 | 0.297 | 0.91x | -9.7% |
| 3 | 8.76 | 0.142 | 9.15 | 1.29 | 1.04x | 4.3% |
| 5 | 10.49 | 0.867 | 11.29 | 1.07 | 1.08x | 7.0% |
| 9 | 12.21 | 0.428 | 15.80 | 1.13 | 1.29x | 22.7% |
| 15 | 16.35 | 0.691 | 23.60 | 1.30 | 1.44x | 30.7% |

## Table 3 — Incremental Recompute vs Full Recompute (Shared Graph, Preview 1920x1280)

| Backend | Graph | Edited Node | Executed / Total | Incremental (ms) | Full Recompute (ms) | Speedup (x) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | 3-effect | Last Color (SkinTone) | 1 / 6 | 19.66 | 265.29 | 13.49x |
| CPU | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 131.31 | 265.29 | 2.02x |
| CPU | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 283.27 | 265.29 | 0.94x |
| CPU | 15-effect | Last Color (Brightening_2) | 1 / 18 | 17.52 | 544.97 | 31.10x |
| CPU | 15-effect | Middle Texture (Hydration) | 10 / 18 | 156.90 | 544.97 | 3.47x |
| CPU | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 538.64 | 544.97 | 1.01x |
| OpenCL (w/ D2H) | 3-effect | Last Color (SkinTone) | 1 / 6 | 4.07 | 8.71 | 2.14x |
| OpenCL (w/ D2H) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 5.96 | 8.71 | 1.46x |
| OpenCL (w/ D2H) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 8.50 | 8.71 | 1.02x |
| OpenCL (w/ D2H) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 3.71 | 18.90 | 5.10x |
| OpenCL (w/ D2H) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 12.04 | 18.90 | 1.57x |
| OpenCL (w/ D2H) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 18.37 | 18.90 | 1.03x |
| OpenCL (GPU-Resident) | 3-effect | Last Color (SkinTone) | 1 / 6 | 0.836 | 5.26 | 6.29x |
| OpenCL (GPU-Resident) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 2.76 | 5.26 | 1.91x |
| OpenCL (GPU-Resident) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 5.04 | 5.26 | 1.04x |
| OpenCL (GPU-Resident) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 0.805 | 15.94 | 19.80x |
| OpenCL (GPU-Resident) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 8.57 | 15.94 | 1.86x |
| OpenCL (GPU-Resident) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 16.37 | 15.94 | 0.97x |
| Vulkan (w/ D2H) | 3-effect | Last Color (SkinTone) | 1 / 6 | 5.91 | 8.64 | 1.46x |
| Vulkan (w/ D2H) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 6.94 | 8.64 | 1.24x |
| Vulkan (w/ D2H) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 8.36 | 8.64 | 1.03x |
| Vulkan (w/ D2H) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 5.60 | 14.51 | 2.59x |
| Vulkan (w/ D2H) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 10.23 | 14.51 | 1.42x |
| Vulkan (w/ D2H) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 14.85 | 14.51 | 0.98x |
| Vulkan (GPU-Resident) | 3-effect | Last Color (SkinTone) | 1 / 6 | 0.416 | 3.32 | 7.98x |
| Vulkan (GPU-Resident) | 3-effect | Middle Texture (SkinSmoothing) | 3 / 6 | 1.92 | 3.32 | 1.73x |
| Vulkan (GPU-Resident) | 3-effect | First Geometry (FaceSlim) | 5 / 6 | 3.50 | 3.32 | 0.95x |
| Vulkan (GPU-Resident) | 15-effect | Last Color (Brightening_2) | 1 / 18 | 0.528 | 9.87 | 18.68x |
| Vulkan (GPU-Resident) | 15-effect | Middle Texture (Hydration) | 10 / 18 | 5.33 | 9.87 | 1.85x |
| Vulkan (GPU-Resident) | 15-effect | First Geometry (FaceSlim) | 17 / 18 | 9.51 | 9.87 | 1.04x |

## Table 4 — Resource Pooling & GPU Residency Stats (5-Effect Shared Chain, Preview 1920x1280)

| Backend | Host Pool (Hits / Misses / Peak MB) | Device Pool (Hits / Misses / Peak MB) | 5-Effect Readback (H2D / D2H) | 5-Effect Device-Only (D2H) |
| --- | --- | --- | --- | ---: |
| CPU | 22 / 10 / 375.0 MB | 0 / 0 / 0.0 MB | 0 (0.0 MB) / 0 (0.0 MB) | 0 |
| OpenCL | 4 / 1 / 37.5 MB | 25 / 11 / 412.5 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |
| Vulkan | 4 / 1 / 37.5 MB | 25 / 11 / 412.5 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |

## Table 5 — P0 Critical Path Segmented Breakdown (3-Effect Diverse P2 Pipeline)

*Split into wall-clock phases (`Total = H2D + Compute + Composite + Sync Wait + D2H + Graph Overhead`); `GPU Kernel HW` reports hardware device kernel time measured via GPU device profiling (OpenCL `clGetEventProfilingInfo` / Vulkan `VkQueryPool` timestamps).*

| Backend | Scenario | Total (ms) | H2D (ms) | Compute (ms) | Composite (ms) | Sync Wait (ms) | D2H (ms) | Overhead (ms) | GPU Kernel HW (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) — Cold | 281.29 | 0.000 | 272.72 | 8.37 | 0.000 | 0.000 | 0.197 | — |
| CPU | Preview (1920x1280) — Steady Full | 256.49 | 0.000 | 250.68 | 5.65 | 0.000 | 0.000 | 0.151 | — |
| CPU | Preview (1920x1280) — Inc Last Node | 18.11 | 0.000 | 18.06 | 0.000 | 0.000 | 0.000 | 0.057 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Cold | 132.13 | 0.000 | 128.08 | 3.92 | 0.000 | 0.000 | 0.126 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Steady Full | 127.02 | 0.000 | 124.05 | 2.99 | 0.000 | 0.000 | 0.159 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 9.38 | 0.000 | 9.32 | 0.000 | 0.000 | 0.000 | 0.057 | — |
| CPU | Full Export (7008x4672) — Cold | 3014.41 | 0.000 | 2853.24 | 161.02 | 0.000 | 0.000 | 0.156 | — |
| CPU | Full Export (7008x4672) — Steady Full | 2832.38 | 0.000 | 2762.29 | 69.85 | 0.000 | 0.000 | 0.240 | — |
| CPU | Full Export (7008x4672) — Inc Last Node | 209.20 | 0.000 | 209.12 | 0.000 | 0.000 | 0.000 | 0.084 | — |
| OpenCL | Preview (1920x1280) — Cold | 22.96 | 4.45 | 7.65 | 3.11 | 0.982 | 6.54 | 0.224 | 5.26 |
| OpenCL | Preview (1920x1280) — Steady Full | 10.96 | 0.000 | 4.80 | 1.38 | 0.037 | 2.99 | 0.256 | 5.03 |
| OpenCL | Preview (1920x1280) — Steady GPU-Only | 4.80 | 0.000 | 3.86 | 0.935 | 0.035 | 0.000 | 0.122 | 4.04 |
| OpenCL | Preview (1920x1280) — Inc Last Node | 4.02 | 0.000 | 0.998 | 0.000 | 0.006 | 2.95 | 0.048 | 0.577 |
| OpenCL | Preview (1920x1280) — Inc Last GPU-Only | 1.03 | 0.000 | 0.975 | 0.000 | 0.006 | 0.000 | 0.047 | 0.601 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Cold | 126.58 | 49.12 | 12.14 | 5.20 | 53.42 | 6.47 | 0.224 | 2.24 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady Full | 9.07 | 0.000 | 2.37 | 0.590 | 0.021 | 1.30 | 0.148 | 2.04 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 2.25 | 0.000 | 1.83 | 0.323 | 0.006 | 0.000 | 0.081 | 1.83 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 1.62 | 0.000 | 0.323 | 0.000 | 0.005 | 1.26 | 0.041 | 0.193 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 0.525 | 0.000 | 0.472 | 0.000 | 0.035 | 0.000 | 0.046 | 0.214 |
| OpenCL | Full Export (7008x4672) — Cold | 257.81 | 49.13 | 115.04 | 26.27 | 0.010 | 65.63 | 1.74 | 61.17 |
| OpenCL | Full Export (7008x4672) — Steady Full | 135.72 | 0.000 | 58.26 | 12.18 | 0.013 | 38.45 | 1.60 | 58.10 |
| OpenCL | Full Export (7008x4672) — Steady GPU-Only | 62.43 | 0.000 | 50.13 | 11.07 | 0.011 | 0.000 | 1.28 | 51.85 |
| OpenCL | Full Export (7008x4672) — Inc Last Node | 50.03 | 0.000 | 11.54 | 0.000 | 0.009 | 38.19 | 0.231 | 7.95 |
| OpenCL | Full Export (7008x4672) — Inc Last GPU-Only | 12.44 | 0.000 | 12.09 | 0.000 | 0.133 | 0.000 | 0.269 | 8.16 |
| Vulkan | Preview (1920x1280) — Cold | 26.70 | 8.05 | 3.12 | 1.14 | 6.07 | 8.18 | 0.136 | 2.02 |
| Vulkan | Preview (1920x1280) — Steady Full | 9.52 | 0.000 | 0.172 | 0.022 | 2.50 | 5.26 | 0.115 | 2.30 |
| Vulkan | Preview (1920x1280) — Steady GPU-Only | 2.92 | 0.000 | 0.129 | 0.025 | 2.58 | 0.000 | 0.070 | 2.45 |
| Vulkan | Preview (1920x1280) — Inc Last Node | 6.01 | 0.000 | 0.071 | 0.000 | 0.389 | 5.46 | 0.071 | 0.214 |
| Vulkan | Preview (1920x1280) — Inc Last GPU-Only | 0.577 | 0.000 | 0.055 | 0.000 | 0.462 | 0.000 | 0.043 | 0.219 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Cold | 166.49 | 91.39 | 11.96 | 1.33 | 54.80 | 6.86 | 0.144 | 0.781 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Steady Full | 7.85 | 0.000 | 0.142 | 0.014 | 0.965 | 2.82 | 0.122 | 0.773 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 1.12 | 0.000 | 0.096 | 0.014 | 0.937 | 0.000 | 0.065 | 0.745 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 3.03 | 0.000 | 0.030 | 0.000 | 0.221 | 2.74 | 0.054 | 0.083 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 0.164 | 0.000 | 0.022 | 0.000 | 0.107 | 0.000 | 0.035 | 0.049 |
| Vulkan | Full Export (7008x4672) — Cold | 286.04 | 84.05 | 12.23 | 2.48 | 87.84 | 99.30 | 0.136 | 36.18 |
| Vulkan | Full Export (7008x4672) — Steady Full | 140.21 | 0.000 | 1.02 | 0.215 | 44.24 | 66.87 | 0.122 | 44.08 |
| Vulkan | Full Export (7008x4672) — Steady GPU-Only | 45.71 | 0.000 | 1.14 | 0.224 | 44.36 | 0.000 | 0.101 | 44.17 |
| Vulkan | Full Export (7008x4672) — Inc Last Node | 69.21 | 0.000 | 0.270 | 0.000 | 3.73 | 65.17 | 0.063 | 3.56 |
| Vulkan | Full Export (7008x4672) — Inc Last GPU-Only | 3.68 | 0.000 | 0.220 | 0.000 | 3.43 | 0.000 | 0.041 | 3.32 |

## Table 6 — P1.5 Operator Fusion Speedup (Preview 1920x1280)

*Compares default fine-grained execution (`enable_fusion=false`) against contiguous kernel fusion (`enable_fusion=true`, collapsing fusible Frequency+Merge chains and Color chains into single passes).*

| Backend | Workload | Fused Passes / Nodes | Unfused (ms) | Fused (ms) | Speedup (x) | Saved (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 208.99 | 200.01 | 1.04x | 4.3% |
| CPU | 10-Op Diverse P2 Pipeline | 2 / 7 | 423.31 | 426.17 | 0.99x | -0.7% |
| OpenCL (w/ D2H) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 14.48 | 6.86 | 2.11x | 52.7% |
| OpenCL (w/ D2H) | 10-Op Diverse P2 Pipeline | 2 / 7 | 15.09 | 10.78 | 1.40x | 28.5% |
| OpenCL (GPU-Resident) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 9.53 | 3.19 | 2.99x | 66.5% |
| OpenCL (GPU-Resident) | 10-Op Diverse P2 Pipeline | 2 / 7 | 11.86 | 7.14 | 1.66x | 39.8% |
| Vulkan (w/ D2H) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 10.61 | 6.89 | 1.54x | 35.0% |
| Vulkan (w/ D2H) | 10-Op Diverse P2 Pipeline | 2 / 7 | 11.11 | 8.62 | 1.29x | 22.3% |
| Vulkan (GPU-Resident) | 8-Op Fusible Chain (Freq+Color) | 2 / 9 | 5.30 | 1.82 | 2.91x | 65.6% |
| Vulkan (GPU-Resident) | 10-Op Diverse P2 Pipeline | 2 / 7 | 5.93 | 3.45 | 1.72x | 41.9% |

## Table 7 — P3 Batch Queue, L1/L2 Prefetch, Preemption & Memory Watermarks (12x 1280x854 10-Op + DisplayP3 ICC)

| Backend | Wall (ms) | Throughput (img/s) | Host Pool (Peak / Hit%) | Device Pool (Peak / Hit%) | Prefetch Hits (L1 / L2) | Concurrent Interactive Mean / Max (ms) | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 5645.47 | 2.13 | 183.5 MB / 91.7% | 0.0 MB / 0.0% | 12 / 12 | 324.02 / 453.95 | 4 |
| OpenCL | 3726.12 | 3.22 | 16.7 MB / 91.7% | 483.7 MB / 83.6% | 12 / 12 | 217.75 / 389.88 | 4 |
| Vulkan | 3780.70 | 3.17 | 16.7 MB / 91.7% | 483.7 MB / 83.6% | 12 / 12 | 228.88 / 400.09 | 4 |

