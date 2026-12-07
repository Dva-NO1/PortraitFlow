# PortraitFlow Benchmark Report

> **Important Methodology & Scope Disclosure (`ENGINE-SPEC.md` Section 5.1)**
> - All measurements use a **programmatically generated synthetic portrait image** (`generate_synthetic_portrait`), intended solely for algorithmic correctness, tiling, and performance benchmarking — **NOT photographic visual-quality sign-off**.
> - Multi-effect scaling runs (**5 / 9 / 15 effects**) reuse parameterized instances of the **3 P1.5 operators** (`SkinSmoothing`, `TextureEnhance`, `Hydration`) to simulate architectural scalability — **NOT 15 distinct retouching algorithms** (remaining P2 effects are not yet migrated).
> - Fixed one-time setup (synthetic image generation, preview resize) and steady-state source GPU upload are separated from graph compute so independent vs. shared paths are compared without double-counting fixed preparation costs.

## Environment & Backend Summary

| Item | Value |
| --- | --- |
| CPU Backend | Multi-threaded CPU (32 worker threads) (hardware threads: 32) |
| OpenCL Backend | Available — NVIDIA GeForce RTX 5060 Laptop GPU (NVIDIA CUDA, 26 CUs, 8150 MB VRAM, OpenCL 3.0 CUDA) |
| Vulkan Backend | Unavailable — Vulkan Compute backend is unavailable: Vulkan SDK headers (vulkan/vulkan.h) and SPIR-V shader compiler (glslc) are not installed in this build environment. |
| Preview Tier | 1920x1280 (2.46 MP) |
| 100% Original-Pixel ROI | 1280x720 centered at (2864, 1976) on 7008x4672 |
| Full-Resolution Export | 7008x4672 (32.74 MP) |
| Tile Size / Steady Iters | 256 px / 3 timed runs (median reported) |
| One-Time Prep (excluded from compute) | Generate full synthetic: 75.31 ms; Resize preview: 12.20 ms |

## Table 1 — Cold vs Warm Cache & Resolution Tiers (3-Effect Shared Pipeline)

| Backend | Tier | Cold First Run (ms) | Warm Cache Hit (ms) | Steady Full w/ D2H (ms) | Steady GPU-Only (ms) | Incremental w/ D2H (ms) | Incremental GPU-Only (ms) | Steady D2H |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) | 76.19 | 0.002 | 59.21 | — | 8.72 | — | 0 |
| CPU | 100% ROI (1280x720 on 7008x4672) | 38.54 | — | 27.58 | — | 2.41 | — | 0 |
| CPU | Full Export (7008x4672) | 961.53 | — | 832.64 | — | 126.50 | — | 0 |
| OpenCL | Preview (1920x1280) | 21.76 | 0.004 | 10.21 | 4.05 | 6.43 | 1.32 | 1 (37.5 MB) |
| OpenCL | 100% ROI (1280x720 on 7008x4672) | 147.76 | — | 7.44 | 1.93 | 4.78 | 0.581 | 1 (14.1 MB) |
| OpenCL | Full Export (7008x4672) | 309.47 | — | 136.29 | 60.13 | 80.53 | 20.47 | 1 (499.6 MB) |

*Measured standalone source H2D upload (included in Cold First Run, excluded from steady-state scaling):* Preview (1920x1280) = 4.27 ms; 100% ROI (1280x720 on 7008x4672) = 79.86 ms; Full Export (7008x4672) = 48.91 ms.

## Table 2 — Effect Scaling Curve & Shared Frequency-Basis Savings (Preview 1920x1280)

*Note: Marginal (ms/eff) = `(T(N) - T(N_prev)) / (N - N_prev)`. Source image is pre-uploaded once before timing so fixed setup/upload is not double-counted. 5/9/15 runs repeat parameterized P1.5 operators for architectural scalability simulation.*

### CPU

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.001 | — | 0.001 | — | 1.00x | 0.0% |
| 1 | 46.90 | 46.89 | 47.38 | 47.38 | 1.01x | 1.0% |
| 2 | 52.00 | 5.11 | 72.34 | 24.96 | 1.39x | 28.1% |
| 3 | 59.06 | 7.05 | 96.20 | 23.87 | 1.63x | 38.6% |
| 5 | 92.35 | 16.65 | 165.03 | 34.41 | 1.79x | 44.0% |
| 9 | 118.33 | 6.50 | 260.70 | 23.92 | 2.20x | 54.6% |
| 15 | 180.80 | 10.41 | 453.29 | 32.10 | 2.51x | 60.1% |

### OpenCL

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.003 | — | 0.003 | — | 1.00x | 0.0% |
| 1 | 10.01 | 10.00 | 8.97 | 8.97 | 0.90x | -11.5% |
| 2 | 11.53 | 1.52 | 12.58 | 3.60 | 1.09x | 8.3% |
| 3 | 11.55 | 0.017 | 15.84 | 3.27 | 1.37x | 27.1% |
| 5 | 13.67 | 1.06 | 23.07 | 3.62 | 1.69x | 40.8% |
| 9 | 18.55 | 1.22 | 37.26 | 3.55 | 2.01x | 50.2% |
| 15 | 26.57 | 1.34 | 59.37 | 3.69 | 2.23x | 55.2% |

## Table 3 — Incremental Recompute vs Full Recompute (Shared Graph, Preview 1920x1280)

| Backend | Graph | Edited Node | Executed / Total | Incremental (ms) | Full Recompute (ms) | Speedup (x) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | 3-effect | Last node (Hydration) | 2 / 6 | 8.69 | 57.87 | 6.66x |
| CPU | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 14.30 | 57.87 | 4.05x |
| CPU | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 42.66 | 57.87 | 1.36x |
| CPU | 15-effect | Last node (Hydration) | 2 / 18 | 9.17 | 192.51 | 21.00x |
| CPU | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 80.18 | 192.51 | 2.40x |
| CPU | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 170.45 | 192.51 | 1.13x |
| OpenCL (w/ D2H) | 3-effect | Last node (Hydration) | 2 / 6 | 7.37 | 11.61 | 1.58x |
| OpenCL (w/ D2H) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 8.23 | 11.61 | 1.41x |
| OpenCL (w/ D2H) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 8.76 | 11.61 | 1.33x |
| OpenCL (w/ D2H) | 15-effect | Last node (Hydration) | 2 / 18 | 7.10 | 23.80 | 3.35x |
| OpenCL (w/ D2H) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 13.61 | 23.80 | 1.75x |
| OpenCL (w/ D2H) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 21.49 | 23.80 | 1.11x |
| OpenCL (GPU-Resident) | 3-effect | Last node (Hydration) | 2 / 6 | 1.38 | 4.07 | 2.96x |
| OpenCL (GPU-Resident) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 2.43 | 4.07 | 1.68x |
| OpenCL (GPU-Resident) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 2.99 | 4.07 | 1.36x |
| OpenCL (GPU-Resident) | 15-effect | Last node (Hydration) | 2 / 18 | 1.67 | 13.39 | 8.03x |
| OpenCL (GPU-Resident) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 6.77 | 13.39 | 1.98x |
| OpenCL (GPU-Resident) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 13.03 | 13.39 | 1.03x |

## Table 4 — Resource Pooling & GPU Residency Stats (5-Effect Shared Chain, Preview 1920x1280)

| Backend | Host Pool (Hits / Misses / Peak MB) | Device Pool (Hits / Misses / Peak MB) | 5-Effect Readback (H2D / D2H) | 5-Effect Device-Only (D2H) |
| --- | --- | --- | --- | ---: |
| CPU | 20 / 13 / 487.5 MB | 0 / 0 / 0.0 MB | 0 (0.0 MB) / 0 (0.0 MB) | 0 |
| OpenCL | 0 / 0 / 0.0 MB | 21 / 14 / 525.0 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |

## Table 5 — P0 Critical Path Segmented Breakdown (3-Effect Shared Pipeline)

*Split into wall-clock phases (`Total = H2D + Compute + Composite + Sync Wait + D2H + Graph Overhead`); `GPU Kernel HW` reports hardware device kernel time measured via OpenCL event profiling (`clGetEventProfilingInfo`).*

| Backend | Scenario | Total (ms) | H2D (ms) | Compute (ms) | Composite (ms) | Sync Wait (ms) | D2H (ms) | Overhead (ms) | GPU Kernel HW (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) — Cold | 76.19 | 0.000 | 70.21 | 5.92 | 0.000 | 0.000 | 0.067 | — |
| CPU | Preview (1920x1280) — Steady Full | 59.21 | 0.000 | 55.35 | 3.81 | 0.000 | 0.000 | 0.044 | — |
| CPU | Preview (1920x1280) — Inc Last Node | 8.72 | 0.000 | 5.12 | 3.59 | 0.000 | 0.000 | 0.016 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Cold | 38.54 | 0.000 | 35.70 | 2.81 | 0.000 | 0.000 | 0.036 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Steady Full | 27.58 | 0.000 | 25.56 | 1.32 | 0.000 | 0.000 | 0.030 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 2.41 | 0.000 | 1.49 | 0.927 | 0.000 | 0.000 | 0.012 | — |
| CPU | Full Export (7008x4672) — Cold | 961.53 | 0.000 | 822.65 | 138.83 | 0.000 | 0.000 | 0.047 | — |
| CPU | Full Export (7008x4672) — Steady Full | 832.64 | 0.000 | 637.71 | 194.88 | 0.000 | 0.000 | 0.055 | — |
| CPU | Full Export (7008x4672) — Inc Last Node | 126.50 | 0.000 | 75.17 | 51.31 | 0.000 | 0.000 | 0.026 | — |
| OpenCL | Preview (1920x1280) — Cold | 21.76 | 4.67 | 9.56 | 0.945 | 1.03 | 5.43 | 0.126 | 4.60 |
| OpenCL | Preview (1920x1280) — Steady Full | 10.21 | 0.000 | 3.82 | 0.706 | 0.007 | 5.22 | 1.00 | 3.82 |
| OpenCL | Preview (1920x1280) — Steady GPU-Only | 4.05 | 0.000 | 3.24 | 0.678 | 0.008 | 0.000 | 0.051 | 3.56 |
| OpenCL | Preview (1920x1280) — Inc Last Node | 6.43 | 0.000 | 0.755 | 0.649 | 0.038 | 4.98 | 0.028 | 1.20 |
| OpenCL | Preview (1920x1280) — Inc Last GPU-Only | 1.32 | 0.000 | 0.667 | 0.637 | 0.007 | 0.000 | 0.019 | 1.16 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Cold | 147.76 | 49.85 | 13.13 | 1.09 | 78.86 | 4.72 | 0.110 | 3.53 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady Full | 7.44 | 0.000 | 1.84 | 0.293 | 0.023 | 4.59 | 0.874 | 1.75 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 1.93 | 0.000 | 1.65 | 0.311 | 0.009 | 0.000 | 0.029 | 1.66 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 4.78 | 0.000 | 0.267 | 0.321 | 0.008 | 4.15 | 0.022 | 0.496 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 0.581 | 0.000 | 0.264 | 0.316 | 0.008 | 0.000 | 0.010 | 0.475 |
| OpenCL | Full Export (7008x4672) — Cold | 309.47 | 51.22 | 156.83 | 30.81 | 0.010 | 69.19 | 1.40 | 70.07 |
| OpenCL | Full Export (7008x4672) — Steady Full | 136.29 | 0.000 | 58.27 | 9.50 | 0.010 | 61.47 | 16.95 | 51.43 |
| OpenCL | Full Export (7008x4672) — Steady GPU-Only | 60.13 | 0.000 | 47.93 | 11.04 | 0.024 | 0.000 | 1.15 | 52.94 |
| OpenCL | Full Export (7008x4672) — Inc Last Node | 80.53 | 0.000 | 10.01 | 9.67 | 0.030 | 59.65 | 0.305 | 17.02 |
| OpenCL | Full Export (7008x4672) — Inc Last GPU-Only | 20.47 | 0.000 | 10.31 | 9.89 | 0.008 | 0.000 | 0.245 | 17.86 |

