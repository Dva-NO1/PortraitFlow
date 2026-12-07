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
| Vulkan Backend | Available — NVIDIA GeForce RTX 5060 Laptop GPU (Vulkan 1.4.329, DEVICE_LOCAL 7899 MB) |
| Preview Tier | 1920x1280 (2.46 MP) |
| 100% Original-Pixel ROI | 1280x720 centered at (2864, 1976) on 7008x4672 |
| Full-Resolution Export | 7008x4672 (32.74 MP) |
| Tile Size / Steady Iters | 256 px / 3 timed runs (median reported) |
| One-Time Prep (excluded from compute) | Generate full synthetic: 94.58 ms; Resize preview: 13.99 ms |

## Table 1 — Cold vs Warm Cache & Resolution Tiers (3-Effect Shared Pipeline)

| Backend | Tier | Cold First Run (ms) | Warm Cache Hit (ms) | Steady Full w/ D2H (ms) | Steady GPU-Only (ms) | Incremental w/ D2H (ms) | Incremental GPU-Only (ms) | Steady D2H |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) | 87.53 | 0.002 | 68.59 | — | 10.78 | — | 0 |
| CPU | 100% ROI (1280x720 on 7008x4672) | 50.13 | — | 61.67 | — | 4.04 | — | 0 |
| CPU | Full Export (7008x4672) | 1434.86 | — | 901.17 | — | 131.26 | — | 0 |
| OpenCL | Preview (1920x1280) | 24.63 | 0.006 | 15.38 | 7.98 | 9.74 | 3.47 | 1 (37.5 MB) |
| OpenCL | 100% ROI (1280x720 on 7008x4672) | 128.40 | — | 9.60 | 3.56 | 6.43 | 1.03 | 1 (14.1 MB) |
| OpenCL | Full Export (7008x4672) | 299.99 | — | 169.33 | 89.67 | 104.46 | 35.23 | 1 (499.6 MB) |
| Vulkan | Preview (1920x1280) | 30.49 | 0.003 | 12.81 | 3.13 | 9.44 | 1.17 | 1 (37.5 MB) |
| Vulkan | 100% ROI (1280x720 on 7008x4672) | 172.33 | — | 15.35 | 6.19 | 8.33 | 0.539 | 1 (14.1 MB) |
| Vulkan | Full Export (7008x4672) | 345.75 | — | 325.02 | 167.39 | 152.02 | 29.35 | 1 (499.6 MB) |

*Measured standalone source H2D upload (included in Cold First Run, excluded from steady-state scaling):* OpenCL Preview (1920x1280) = 4.81 ms; OpenCL 100% ROI (1280x720 on 7008x4672) = 48.63 ms; OpenCL Full Export (7008x4672) = 47.53 ms; Vulkan Preview (1920x1280) = 5.97 ms; Vulkan 100% ROI (1280x720 on 7008x4672) = 99.41 ms; Vulkan Full Export (7008x4672) = 81.92 ms.

## Table 2 — Effect Scaling Curve & Shared Frequency-Basis Savings (Preview 1920x1280)

*Note: Marginal (ms/eff) = `(T(N) - T(N_prev)) / (N - N_prev)`. Source image is pre-uploaded once before timing so fixed setup/upload is not double-counted. 5/9/15 runs repeat parameterized P1.5 operators for architectural scalability simulation.*

### CPU

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.002 | — | 0.002 | — | 1.00x | 0.0% |
| 1 | 57.97 | 57.97 | 53.98 | 53.98 | 0.93x | -7.4% |
| 2 | 62.89 | 4.92 | 83.45 | 29.47 | 1.33x | 24.6% |
| 3 | 69.34 | 6.45 | 115.34 | 31.89 | 1.66x | 39.9% |
| 5 | 128.33 | 29.49 | 215.16 | 49.91 | 1.68x | 40.4% |
| 9 | 160.61 | 8.07 | 355.37 | 35.05 | 2.21x | 54.8% |
| 15 | 229.21 | 11.43 | 551.05 | 32.61 | 2.40x | 58.4% |

### OpenCL

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.004 | — | 0.004 | — | 1.00x | 0.0% |
| 1 | 11.36 | 11.35 | 14.02 | 14.02 | 1.23x | 19.0% |
| 2 | 13.43 | 2.07 | 15.21 | 1.19 | 1.13x | 11.7% |
| 3 | 16.03 | 2.61 | 22.47 | 7.26 | 1.40x | 28.7% |
| 5 | 16.78 | 0.374 | 24.15 | 0.841 | 1.44x | 30.5% |
| 9 | 19.32 | 0.634 | 37.42 | 3.32 | 1.94x | 48.4% |
| 15 | 24.68 | 0.894 | 72.62 | 5.87 | 2.94x | 66.0% |

### Vulkan

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.002 | — | 0.002 | — | 1.00x | 0.0% |
| 1 | 12.56 | 12.56 | 12.58 | 12.58 | 1.00x | 0.1% |
| 2 | 13.41 | 0.852 | 15.14 | 2.55 | 1.13x | 11.4% |
| 3 | 14.05 | 0.640 | 17.25 | 2.11 | 1.23x | 18.5% |
| 5 | 15.37 | 0.657 | 20.22 | 1.49 | 1.32x | 24.0% |
| 9 | 17.95 | 0.644 | 28.56 | 2.08 | 1.59x | 37.2% |
| 15 | 20.56 | 0.436 | 40.02 | 1.91 | 1.95x | 48.6% |

## Table 3 — Incremental Recompute vs Full Recompute (Shared Graph, Preview 1920x1280)

| Backend | Graph | Edited Node | Executed / Total | Incremental (ms) | Full Recompute (ms) | Speedup (x) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | 3-effect | Last node (Hydration) | 2 / 6 | 10.14 | 80.42 | 7.93x |
| CPU | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 16.64 | 80.42 | 4.83x |
| CPU | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 57.38 | 80.42 | 1.40x |
| CPU | 15-effect | Last node (Hydration) | 2 / 18 | 10.40 | 243.29 | 23.39x |
| CPU | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 95.13 | 243.29 | 2.56x |
| CPU | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 249.34 | 243.29 | 0.98x |
| OpenCL (w/ D2H) | 3-effect | Last node (Hydration) | 2 / 6 | 9.85 | 16.32 | 1.66x |
| OpenCL (w/ D2H) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 12.04 | 16.32 | 1.35x |
| OpenCL (w/ D2H) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 11.65 | 16.32 | 1.40x |
| OpenCL (w/ D2H) | 15-effect | Last node (Hydration) | 2 / 18 | 8.62 | 26.22 | 3.04x |
| OpenCL (w/ D2H) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 19.18 | 26.22 | 1.37x |
| OpenCL (w/ D2H) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 29.73 | 26.22 | 0.88x |
| OpenCL (GPU-Resident) | 3-effect | Last node (Hydration) | 2 / 6 | 2.76 | 7.26 | 2.63x |
| OpenCL (GPU-Resident) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 4.46 | 7.26 | 1.63x |
| OpenCL (GPU-Resident) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 5.81 | 7.26 | 1.25x |
| OpenCL (GPU-Resident) | 15-effect | Last node (Hydration) | 2 / 18 | 2.56 | 24.07 | 9.40x |
| OpenCL (GPU-Resident) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 12.35 | 24.07 | 1.95x |
| OpenCL (GPU-Resident) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 21.33 | 24.07 | 1.13x |
| Vulkan (w/ D2H) | 3-effect | Last node (Hydration) | 2 / 6 | 9.84 | 13.35 | 1.36x |
| Vulkan (w/ D2H) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 10.55 | 13.35 | 1.27x |
| Vulkan (w/ D2H) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 10.91 | 13.35 | 1.22x |
| Vulkan (w/ D2H) | 15-effect | Last node (Hydration) | 2 / 18 | 9.90 | 20.68 | 2.09x |
| Vulkan (w/ D2H) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 15.85 | 20.68 | 1.30x |
| Vulkan (w/ D2H) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 18.67 | 20.68 | 1.11x |
| Vulkan (GPU-Resident) | 3-effect | Last node (Hydration) | 2 / 6 | 1.19 | 3.56 | 3.00x |
| Vulkan (GPU-Resident) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 1.60 | 3.56 | 2.23x |
| Vulkan (GPU-Resident) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 2.38 | 3.56 | 1.50x |
| Vulkan (GPU-Resident) | 15-effect | Last node (Hydration) | 2 / 18 | 1.08 | 10.67 | 9.87x |
| Vulkan (GPU-Resident) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 5.25 | 10.67 | 2.03x |
| Vulkan (GPU-Resident) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 9.38 | 10.67 | 1.14x |

## Table 4 — Resource Pooling & GPU Residency Stats (5-Effect Shared Chain, Preview 1920x1280)

| Backend | Host Pool (Hits / Misses / Peak MB) | Device Pool (Hits / Misses / Peak MB) | 5-Effect Readback (H2D / D2H) | 5-Effect Device-Only (D2H) |
| --- | --- | --- | --- | ---: |
| CPU | 20 / 13 / 487.5 MB | 0 / 0 / 0.0 MB | 0 (0.0 MB) / 0 (0.0 MB) | 0 |
| OpenCL | 0 / 0 / 0.0 MB | 21 / 14 / 525.0 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |
| Vulkan | 0 / 0 / 0.0 MB | 21 / 14 / 525.0 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |

## Table 5 — P0 Critical Path Segmented Breakdown (3-Effect Shared Pipeline)

*Split into wall-clock phases (`Total = H2D + Compute + Composite + Sync Wait + D2H + Graph Overhead`); `GPU Kernel HW` reports hardware device kernel time measured via GPU device profiling (OpenCL `clGetEventProfilingInfo` / Vulkan `VkQueryPool` timestamps).*

| Backend | Scenario | Total (ms) | H2D (ms) | Compute (ms) | Composite (ms) | Sync Wait (ms) | D2H (ms) | Overhead (ms) | GPU Kernel HW (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) — Cold | 87.53 | 0.000 | 81.10 | 6.37 | 0.000 | 0.000 | 0.062 | — |
| CPU | Preview (1920x1280) — Steady Full | 68.59 | 0.000 | 63.62 | 4.97 | 0.000 | 0.000 | 0.063 | — |
| CPU | Preview (1920x1280) — Inc Last Node | 10.78 | 0.000 | 6.61 | 4.18 | 0.000 | 0.000 | 0.031 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Cold | 50.13 | 0.000 | 46.14 | 3.91 | 0.000 | 0.000 | 0.068 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Steady Full | 61.67 | 0.000 | 58.32 | 2.01 | 0.000 | 0.000 | 0.068 | — |
| CPU | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 4.04 | 0.000 | 2.29 | 1.80 | 0.000 | 0.000 | 0.030 | — |
| CPU | Full Export (7008x4672) — Cold | 1434.86 | 0.000 | 1269.13 | 165.66 | 0.000 | 0.000 | 0.067 | — |
| CPU | Full Export (7008x4672) — Steady Full | 901.17 | 0.000 | 751.56 | 149.53 | 0.000 | 0.000 | 0.089 | — |
| CPU | Full Export (7008x4672) — Inc Last Node | 131.26 | 0.000 | 77.79 | 53.43 | 0.000 | 0.000 | 0.045 | — |
| OpenCL | Preview (1920x1280) — Cold | 24.63 | 4.86 | 9.93 | 2.69 | 0.218 | 6.74 | 0.196 | 6.15 |
| OpenCL | Preview (1920x1280) — Steady Full | 15.38 | 0.000 | 6.68 | 1.45 | 0.195 | 6.72 | 1.17 | 5.76 |
| OpenCL | Preview (1920x1280) — Steady GPU-Only | 7.98 | 0.000 | 5.83 | 1.53 | 0.012 | 0.000 | 0.109 | 6.47 |
| OpenCL | Preview (1920x1280) — Inc Last Node | 9.74 | 0.000 | 1.34 | 1.15 | 0.561 | 6.82 | 0.065 | 2.37 |
| OpenCL | Preview (1920x1280) — Inc Last GPU-Only | 3.47 | 0.000 | 1.72 | 1.64 | 0.010 | 0.000 | 0.055 | 1.99 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Cold | 128.40 | 47.90 | 11.48 | 1.91 | 61.51 | 5.46 | 0.133 | 2.93 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady Full | 9.60 | 0.000 | 2.53 | 0.389 | 0.853 | 5.34 | 1.42 | 2.82 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 3.56 | 0.000 | 2.48 | 0.486 | 0.009 | 0.000 | 0.031 | 2.19 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 6.43 | 0.000 | 0.443 | 0.463 | 0.008 | 5.46 | 0.026 | 0.593 |
| OpenCL | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 1.03 | 0.000 | 0.522 | 0.438 | 0.007 | 0.000 | 0.018 | 0.613 |
| OpenCL | Full Export (7008x4672) — Cold | 299.99 | 50.40 | 149.09 | 27.56 | 0.276 | 70.94 | 1.72 | 68.28 |
| OpenCL | Full Export (7008x4672) — Steady Full | 169.33 | 0.000 | 71.04 | 16.55 | 0.608 | 66.50 | 18.47 | 69.05 |
| OpenCL | Full Export (7008x4672) — Steady GPU-Only | 89.67 | 0.000 | 70.03 | 17.35 | 0.014 | 0.000 | 1.78 | 70.95 |
| OpenCL | Full Export (7008x4672) — Inc Last Node | 104.46 | 0.000 | 17.33 | 16.36 | 0.270 | 72.80 | 0.652 | 24.89 |
| OpenCL | Full Export (7008x4672) — Inc Last GPU-Only | 35.23 | 0.000 | 17.48 | 16.77 | 0.341 | 0.000 | 0.674 | 25.33 |
| Vulkan | Preview (1920x1280) — Cold | 30.49 | 9.09 | 3.65 | 0.235 | 9.26 | 8.21 | 0.052 | 2.89 |
| Vulkan | Preview (1920x1280) — Steady Full | 12.81 | 0.000 | 0.247 | 0.026 | 2.99 | 8.32 | 1.18 | 2.82 |
| Vulkan | Preview (1920x1280) — Steady GPU-Only | 3.13 | 0.000 | 0.077 | 0.014 | 3.03 | 0.000 | 0.014 | 2.78 |
| Vulkan | Preview (1920x1280) — Inc Last Node | 9.44 | 0.000 | 0.088 | 0.024 | 1.06 | 8.22 | 0.040 | 0.807 |
| Vulkan | Preview (1920x1280) — Inc Last GPU-Only | 1.17 | 0.000 | 0.026 | 0.017 | 0.992 | 0.000 | 0.009 | 0.801 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Cold | 172.33 | 90.01 | 14.94 | 1.12 | 58.73 | 7.46 | 0.068 | 1.06 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Steady Full | 15.35 | 0.000 | 0.228 | 0.026 | 6.15 | 7.47 | 1.46 | 5.96 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Steady GPU-Only | 6.19 | 0.000 | 0.100 | 0.011 | 5.84 | 0.000 | 0.037 | 5.67 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Inc Last Node | 8.33 | 0.000 | 0.053 | 0.013 | 0.495 | 7.80 | 0.050 | 0.286 |
| Vulkan | 100% ROI (1280x720 on 7008x4672) — Inc Last GPU-Only | 0.539 | 0.000 | 0.021 | 0.010 | 0.458 | 0.000 | 0.011 | 0.280 |
| Vulkan | Full Export (7008x4672) — Cold | 345.75 | 103.51 | 22.04 | 2.60 | 95.59 | 121.93 | 0.071 | 42.73 |
| Vulkan | Full Export (7008x4672) — Steady Full | 325.02 | 0.000 | 1.14 | 0.241 | 163.86 | 127.78 | 22.85 | 163.60 |
| Vulkan | Full Export (7008x4672) — Steady GPU-Only | 167.39 | 0.000 | 1.05 | 0.276 | 165.72 | 0.000 | 0.042 | 165.49 |
| Vulkan | Full Export (7008x4672) — Inc Last Node | 152.02 | 0.000 | 0.285 | 0.200 | 28.47 | 125.60 | 0.046 | 28.31 |
| Vulkan | Full Export (7008x4672) — Inc Last GPU-Only | 29.35 | 0.000 | 0.306 | 0.294 | 28.58 | 0.000 | 0.031 | 28.39 |

