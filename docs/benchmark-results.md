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
| One-Time Prep (excluded from compute) | Generate full synthetic: 83.31 ms; Resize preview: 12.31 ms |

## Table 1 — Cold vs Warm Cache & Resolution Tiers (3-Effect Shared Pipeline)

| Backend | Tier | Cold First Run (ms) | Warm Cache Hit (ms) | Steady Full w/ D2H (ms) | Steady GPU-Only (ms) | Incremental w/ D2H (ms) | Incremental GPU-Only (ms) | Steady D2H |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Preview (1920x1280) | 82.66 | 0.002 | 61.05 | — | 8.74 | — | 0 |
| CPU | 100% ROI (1280x720 on 7008x4672) | 37.52 | — | 28.80 | — | 3.08 | — | 0 |
| CPU | Full Export (7008x4672) | 1343.34 | — | 845.54 | — | 131.00 | — | 0 |
| OpenCL | Preview (1920x1280) | 17.57 | 0.004 | 10.51 | 2.99 | 6.72 | 1.24 | 1 (37.5 MB) |
| OpenCL | 100% ROI (1280x720 on 7008x4672) | 148.92 | — | 9.08 | 1.23 | 5.01 | 0.335 | 1 (14.1 MB) |
| OpenCL | Full Export (7008x4672) | 223.81 | — | 135.09 | 43.20 | 82.13 | 14.72 | 1 (499.6 MB) |

*Measured standalone source H2D upload (included in Cold First Run, excluded from steady-state scaling):* Preview (1920x1280) = 5.52 ms; 100% ROI (1280x720 on 7008x4672) = 92.31 ms; Full Export (7008x4672) = 55.91 ms.

## Table 2 — Effect Scaling Curve & Shared Frequency-Basis Savings (Preview 1920x1280)

*Note: Marginal (ms/eff) = `(T(N) - T(N_prev)) / (N - N_prev)`. Source image is pre-uploaded once before timing so fixed setup/upload is not double-counted. 5/9/15 runs repeat parameterized P1.5 operators for architectural scalability simulation.*

### CPU

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.001 | — | 0.001 | — | 1.00x | 0.0% |
| 1 | 52.50 | 52.50 | 53.36 | 53.36 | 1.02x | 1.6% |
| 2 | 56.02 | 3.52 | 77.66 | 24.29 | 1.39x | 27.9% |
| 3 | 65.93 | 9.91 | 101.70 | 24.04 | 1.54x | 35.2% |
| 5 | 101.58 | 17.83 | 176.82 | 37.56 | 1.74x | 42.5% |
| 9 | 129.76 | 7.04 | 289.28 | 28.12 | 2.23x | 55.1% |
| 15 | 198.81 | 11.51 | 477.07 | 31.30 | 2.40x | 58.3% |

### OpenCL

| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.003 | — | 0.003 | — | 1.00x | 0.0% |
| 1 | 8.90 | 8.90 | 9.43 | 9.42 | 1.06x | 5.5% |
| 2 | 9.88 | 0.971 | 9.92 | 0.492 | 1.00x | 0.4% |
| 3 | 9.26 | -0.618 | 11.72 | 1.80 | 1.27x | 21.0% |
| 5 | 10.36 | 0.553 | 16.32 | 2.30 | 1.58x | 36.5% |
| 9 | 13.97 | 0.901 | 25.38 | 2.26 | 1.82x | 45.0% |
| 15 | 17.71 | 0.623 | 38.23 | 2.14 | 2.16x | 53.7% |

## Table 3 — Incremental Recompute vs Full Recompute (Shared Graph, Preview 1920x1280)

| Backend | Graph | Edited Node | Executed / Total | Incremental (ms) | Full Recompute (ms) | Speedup (x) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | 3-effect | Last node (Hydration) | 2 / 6 | 9.43 | 63.00 | 6.68x |
| CPU | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 15.14 | 63.00 | 4.16x |
| CPU | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 46.06 | 63.00 | 1.37x |
| CPU | 15-effect | Last node (Hydration) | 2 / 18 | 9.01 | 195.04 | 21.64x |
| CPU | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 77.81 | 195.04 | 2.51x |
| CPU | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 175.54 | 195.04 | 1.11x |
| OpenCL (w/ D2H) | 3-effect | Last node (Hydration) | 2 / 6 | 6.43 | 8.82 | 1.37x |
| OpenCL (w/ D2H) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 7.70 | 8.82 | 1.15x |
| OpenCL (w/ D2H) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 7.95 | 8.82 | 1.11x |
| OpenCL (w/ D2H) | 15-effect | Last node (Hydration) | 2 / 18 | 6.80 | 19.47 | 2.86x |
| OpenCL (w/ D2H) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 11.43 | 19.47 | 1.70x |
| OpenCL (w/ D2H) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 14.91 | 19.47 | 1.31x |
| OpenCL (GPU-Resident) | 3-effect | Last node (Hydration) | 2 / 6 | 1.09 | 4.16 | 3.83x |
| OpenCL (GPU-Resident) | 3-effect | Middle node (TextureEnhance) | 3 / 6 | 1.58 | 4.16 | 2.63x |
| OpenCL (GPU-Resident) | 3-effect | First effect (SkinSmoothing) | 4 / 6 | 2.49 | 4.16 | 1.67x |
| OpenCL (GPU-Resident) | 15-effect | Last node (Hydration) | 2 / 18 | 0.907 | 10.15 | 11.19x |
| OpenCL (GPU-Resident) | 15-effect | Middle node (TextureEnhance) | 9 / 18 | 4.99 | 10.15 | 2.04x |
| OpenCL (GPU-Resident) | 15-effect | First effect (SkinSmoothing) | 16 / 18 | 9.21 | 10.15 | 1.10x |

## Table 4 — Resource Pooling & GPU Residency Stats (5-Effect Shared Chain, Preview 1920x1280)

| Backend | Host Pool (Hits / Misses / Peak MB) | Device Pool (Hits / Misses / Peak MB) | 5-Effect Readback (H2D / D2H) | 5-Effect Device-Only (D2H) |
| --- | --- | --- | --- | ---: |
| CPU | 20 / 13 / 487.5 MB | 0 / 0 / 0.0 MB | 0 (0.0 MB) / 0 (0.0 MB) | 0 |
| OpenCL | 0 / 0 / 0.0 MB | 21 / 14 / 525.0 MB | 1 (37.5 MB) / 1 (37.5 MB) | 0 |

