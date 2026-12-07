# Changelog

All notable changes to **PortraitFlow** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Release Maintenance Rule:** Every future release **must** append its release notes cleanly to this file. Add in-flight changes under `## [Unreleased]` during development, and promote them into a dated `## [X.Y.Z] - YYYY-MM-DD` section (using standard `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, and `Security` subsections) before cutting or tagging a release.

## [Unreleased]

## [1.1.1] - 2026-12-07

### Added
- **VRAM Budget Discovery & Pressure-Aware Intermediate Recycling** (`include/portraitflow/backend.hpp`, `src/backend/vulkan_backend.cpp`, `src/backend/opencl_backend.cpp`, `src/graph/graph.cpp`, `src/graph/hybrid_executor.cpp`):
  - Added `ComputeBackend::device_memory_budget_bytes()` reporting dedicated VRAM budget on Vulkan (`DEVICE_LOCAL` heap) and OpenCL (`CL_DEVICE_GLOBAL_MEM_SIZE`), returning `0` on CPU.
  - Added reference-counted (`remaining_uses`) transient intermediate cache recycling in `ComputeGraph::execute` (triggering only when live GPU allocations exceed 55% of VRAM budget, leaving interactive `<= 4K` caching untouched) and VRAM-pressure stage-buffer ping-pong aliasing in `HybridExecutor` (activating above 45% of VRAM budget), while dropping oversized (`>= 64 MB`) `FaceAnalysisNode` GPU mask handles after consumption without disturbing host mask caches.
- **Automated Regression Test, CI Workflow & Repo Hygiene**:
  - Added `memory_pool/vram_budget_and_multistage_reuse` in `tests/test_memory_pool.cpp` (registered in `tests/test_main.cpp`, bringing `PortraitFlowUnitTests` to `33/33`), verifying VRAM budget reporting, 10-operator + `FaceAnalysis` GPU/HYBRID pool reuse, clean teardown (`in_use_buffers == 0`), and numerical parity (`max_abs < 1e-3`, `rmse < 1e-4`).
  - Added `.github/workflows/ci.yml` (Ubuntu GCC + Windows MSVC automated build, C11 header isolation check, CTest, pure install-prefix verification, and standalone `examples/minimal-host` + `examples/hybrid-host` consumer builds) and `.gitattributes` for consistent LF/binary line endings.
  - Added measured before/after optimization report [`docs/v1.1.1-optimization-report.md`](docs/v1.1.1-optimization-report.md).

### Changed
- **CPU Hot-Kernel Optimizations** (`src/backend/cpu_backend.cpp`):
  - Optimized `frequency_split` (symmetric Gaussian tap pair-folding, branchless interior X pass, precomputed vertical row pointer table), `skin_smoothing` (precomputed spatial weight table, 2049-entry linearly-interpolated range Gaussian LUT, early skip when `alpha <= 1e-6f`, branchless interior X loop), and `warp_bicubic` (per-tile control-point bounding-box culling, squared-distance rejection before `std::sqrt`, exact direct copy on zero displacement, branchless interior 4x4 Catmull-Rom loop).
  - Delivered **1.20x–1.29x** faster CPU execution across `512x512` through `7008x4672` with `< 1e-4` RMSE parity preserved, and lifted 33MP OpenCL `HYBRID` texture throughput from `101.55 ms` to **`87.37 ms`** (**1.17x** faster than single OpenCL GPU).
- **Pure SDK Install Packaging** (`CMakeLists.txt`):
  - Replaced upstream `lcms2` CMake subproject build with `FetchContent ... SOURCE_SUBDIR cmake_disabled` and a private `portraitflow_lcms2 STATIC` library target so `cmake --install` installs **zero** third-party `lcms2` headers, static archives, or `pkg-config` files into the host prefix.
- **Version & Benchmark Report Metadata** (`CMakeLists.txt`, `include/portraitflow/export.h`, `include/portraitflow/session_io.hpp`, `src/session/session_io.cpp`, `bench/benchmark_main.cpp`):
  - Bumped project version to `1.1.1` (`PORTRAITFLOW_VERSION_PATCH=1`, `PORTRAITFLOW_VERSION_STRING="1.1.1"`) while preserving `PORTRAITFLOW_ABI_VERSION=1U`, `SOVERSION 1`, and `SameMajorVersion` CMake compatibility (`find_package(PortraitFlow 1.0)` and `1.1`).
  - Switched `SessionDocumentMetadata::engine_version` default/fallback from stale `"0.1.0"` to `PORTRAITFLOW_VERSION_STRING` (asserted in `p3_pipeline/json_session_roundtrip`) and used `PORTRAITFLOW_VERSION_STRING` in `--hybrid-benchmark` report headers.

### Fixed
- **33MP (`7008x4672`) Unfused 10-Operator Vulkan `VK_ERROR_OUT_OF_DEVICE_MEMORY`**:
  - Eliminated out-of-VRAM failures on 8 GB GPUs across Warm and Cold `GPU` / `HYBRID (default)` / `HYBRID (forced)` paths (`618.02 ms` / `607.80 ms` / `680.83 ms` warm, `729.56 ms` / `721.30 ms` / `815.36 ms` cold on RTX 5060 Laptop 7899 MB), hardened Vulkan intra-batch compute barriers (`VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT`) for safe buffer aliasing, and added `clear_free()` retry + `HOST_VISIBLE | HOST_COHERENT` OOM fallback in `VulkanPoolState` (and `clear_free()` retry in `OpenCLPoolState`).
  - As a direct benefit of eliminating WDDM VRAM oversubscription paging, 33MP unfused 10-operator OpenCL GPU latency dropped from `1024.54 ms` to **`579.67 ms`** (**1.77x faster**) and OpenCL HYBRID default dropped from `1204.53 ms` to **`570.63 ms`** (**2.11x faster**).
- **`HybridCostModel` Non-Spatial Node Timing Pollution** (`src/graph/hybrid_executor.cpp`):
  - Excluded CPU-bound non-spatial nodes (`FaceAnalysisNode` / `SourceNode`) from spatial `pure_compute_ms` and preferred hardware `gpu_kernel_ms` during `observe_single_execution` EMA updates, fixing false-positive hybrid launches on small `FaceAnalysis` graphs (e.g., `512x512 Full Portrait Preset` now accurately predicts `-1.574 ms` benefit and cleanly falls back to single GPU).

## [1.1.0] - 2026-12-07

### Added
- **Three-Mode Execution (`CPU`, `GPU`, `HYBRID`, default `AUTO`) Across Engine, C11 ABI, C++17 RAII, and CLIs**:
  - **Core C++ DAG & Session** (`include/portraitflow/types.hpp`, `include/portraitflow/graph.hpp`, `include/portraitflow/pipeline.hpp`, `src/graph/graph.cpp`, `src/graph/pipeline.cpp`, `src/graph/hybrid_executor.{hpp,cpp}`): Added `ExecutionMode` (`Auto`, `CPU`, `GPU`, `Hybrid`), `execution_mode_name`, `HybridStats` (`ExecutionStats::hybrid`), `ExecuteOptions::execution_mode` & `hybrid_min_benefit_ms`, `ComputeGraph::execute_hybrid`, and `PortraitSession::render_export_with_mode` / `render_roi_with_mode` / `render_preview_with_mode`. Default `Auto` preserves v1.0.1 single-device routing unchanged, while explicit `GPU` throws/returns unavailable when no GPU backend is present.
  - **Pure-C11 Stable ABI** (`include/portraitflow/c_api.h`, `src/c_api/portraitflow_c_api.cpp`): Added `pf_execution_mode_t` (`PF_EXECUTION_MODE_AUTO=0`, `CPU=1`, `GPU=2`, `HYBRID=3`), `pf_execution_mode_name`, tail-appended `execution_mode` and `hybrid_min_benefit_ms` to `pf_context_options_t` and `pf_process_options_t` (with lazy GPU probing on per-call `PF_BACKEND_AUTO` overrides and `PF_STATUS_BACKEND_UNAVAILABLE` guard for unavailable `PF_EXECUTION_MODE_GPU`), and added `pf_hybrid_stats_t`, `pf_hybrid_stats_init`, and `pf_context_last_hybrid_stats` (expanding exported `PF_API` entry points from 27 to 30).
  - **Header-Only C++17 RAII Wrapper** (`include/portraitflow/embed.hpp`): Added `embed::ExecutionMode` (`Auto`, `Cpu`, `Gpu`, `Hybrid`), `embed::execution_mode_name`, `embed::HybridStats`, `execution_mode` & `hybrid_min_benefit_ms` on `ContextOptions` & `ProcessOptions`, and `Context::last_hybrid_stats()`.
  - **CLI Mode Controls** (`examples/demo_main.cpp`, `examples/batch_main.cpp`, `bench/benchmark_main.cpp`): Added `--mode auto|cpu|gpu|hybrid` and `--hybrid-threshold <float_ms>` across demo, batch, and benchmark CLIs (preserving existing defaults when omitted), plus `portraitflow_bench --hybrid-benchmark <markdown-path>`.
- **Cost-Aware Dynamic Tile Scheduler & Adaptive Cost Model** (`src/graph/hybrid_executor.{hpp,cpp}`, `include/portraitflow/graph.hpp`):
  - Implemented `HybridExecutor` dynamic atomic work queue at `TileScheduler` granularity with adaptive contiguous same-row GPU row-batching, concurrent CPU tile stealing (`CpuBackend` with 32 px sub-tiling), and **Straggler Tail-Guard** (preventing the CPU worker from pulling additional tiles when predicted CPU tile latency exceeds remaining GPU queue duration — no static percentage splits).
  - Implemented **Measured Operator Profile Seed + Runtime EMA Calibration** (`HybridCostModel`, instance-owned on `ComputeGraph` with zero mutable globals, seeded from `docs/benchmark-results.md` priors and updated via `observe_execution` / `observe_tile_rate`).
  - Enforced the `1.5 ms` default net-benefit gate (`ExecuteOptions::kDefaultHybridMinBenefitMs = 1.5f`; `0.0f` = default `1.5 ms`, `< 0.0f` = forced `0.0 ms` barrier, `> 0.0f` = custom threshold via `resolve_hybrid_threshold_ms`) and the `ensure_host_output = false` single-GPU device-resident rule, automatically falling back to the fastest single device (`used_fallback`, `fallback_reason`) when splitting yields negative or sub-threshold gain.
- **Zero-Seam Cross-Device Tiling & Dual-Residency Incremental Cache Reconciliation**:
  - Extended reverse-topological `halo_radius` / `halo_radius_for_size` propagation and Case A/B operator fusion (`enable_fusion`) to hybrid spatial stages.
  - Added per-node dual-residency tracking in `ComputeGraph::CacheEntry` (`is_hybrid`, `hybrid_gpu_backend_type`, `cpu_outputs`, `gpu_outputs`, `cpu_rects`, `gpu_rects`, `host_valid_roi`, `gpu_valid_roi`, `reset()`), coalesced 2D rect boundary synchronization (`coalesce_2d_rects` + pooled `ensure_host` / `ensure_host_region`), and upstream `execution_count()` preservation across dirty-propagation and mode switches.
- **Tests, Standalone Consumer Example & Benchmark Report**:
  - Added `tests/test_hybrid_execution.cpp` (4 unit tests: `hybrid/three_mode_output_parity`, `hybrid/zero_seam_cross_device_tiling`, `hybrid/dirty_propagation_and_cache_reuse`, `hybrid/threshold_fallback_and_cost_model`), bringing `portraitflow_tests` (`PortraitFlowUnitTests`) to `32/32`.
  - Extended `tests/test_embed_api.cpp` with 3 tests (`v101_abi_backward_compatibility`, `execution_modes_and_parity`, `hybrid_auto_fallback_and_concurrent_split`), bringing `portraitflow_embed_tests` (`PortraitFlowEmbedTests`) to `10/10`.
  - Added standalone external CMake consumer example (`examples/hybrid-host/CMakeLists.txt`, `examples/hybrid-host/main.cpp`) using `find_package(PortraitFlow 1.1 CONFIG REQUIRED)` and `PortraitFlow::portraitflow`.
  - Generated measured three-mode benchmark report [`docs/v1.1.0-hybrid-benchmark.md`](docs/v1.1.0-hybrid-benchmark.md) via `portraitflow_bench --hybrid-benchmark`.

### Changed
- **Version & Packaging (`CMakeLists.txt`, `include/portraitflow/export.h`)**: Bumped project version from `1.0.1` to `1.1.0` (`PORTRAITFLOW_VERSION_MINOR=1`, `PORTRAITFLOW_VERSION_PATCH=0`, `PORTRAITFLOW_VERSION_STRING="1.1.0"`), wired `src/graph/hybrid_executor.cpp` into `PORTRAITFLOW_CORE_SOURCES` and `tests/test_hybrid_execution.cpp` into `portraitflow_tests`, while preserving `SOVERSION 1` and `SameMajorVersion` CMake package compatibility (`find_package(PortraitFlow 1.0)` continues to resolve).
- **Backward-Compatible ABI Preservation**: Kept `PORTRAITFLOW_ABI_VERSION=1U` and `pf_process_stats_t` (32 bytes) unchanged; `pf_context_create` and `pf_context_process` accept pre-v1.1.0 truncated `struct_size` values in `[offsetof(..., execution_mode), sizeof(...)]`, applying `PF_EXECUTION_MODE_AUTO` and `0.0f` defaults to omitted tail fields.
- **Documentation (`README.md`, `EMBEDDING.md`)**: Updated integration docs, directory layout, CLI mode flags, hybrid decision guidelines, and measured benchmark summaries for `v1.1.0`.

## [1.0.1] - 2026-12-07

### Added
- **Pure-C11 Embeddable C ABI** (`include/portraitflow/export.h`, `include/portraitflow/c_api.h`, `src/c_api/portraitflow_c_api.cpp`):
  - Added version and ABI macros (`PORTRAITFLOW_VERSION_MAJOR=1`, `PORTRAITFLOW_VERSION_MINOR=0`, `PORTRAITFLOW_VERSION_PATCH=1`, `PORTRAITFLOW_VERSION_STRING="1.0.1"`, `PORTRAITFLOW_ABI_VERSION=1U`) and symbol export macro `PF_API` (`PORTRAITFLOW_SHARED` / `PORTRAITFLOW_EXPORTS` for `dllexport`/`dllimport` on Windows and `visibility("default")` on ELF/Mach-O).
  - Exported 27 `PF_API` entry points with pure `<stddef.h>` / `<stdint.h>` C11 header isolation:
    - Version & ABI inspection: `pf_version_string`, `pf_version_numbers`, `pf_abi_version`.
    - Status & per-context diagnostics: `pf_status_name`, `pf_context_last_error`, `pf_context_last_status` over `pf_status_t` (`PF_STATUS_OK` through `PF_STATUS_INTERNAL_ERROR`, including `PF_STATUS_CANCELLED` and `PF_STATUS_OUT_OF_MEMORY`).
    - Opaque `pf_context_t` lifecycle & backend inspection: `pf_context_options_init`, `pf_context_create`, `pf_context_destroy`, `pf_context_backend_info`, `pf_context_active_backend`, `pf_context_set_progress_callback`.
    - Session JSON & preset graph loading/persistence: `pf_context_load_session_json`, `pf_context_load_session_file`, `pf_context_load_preset_graph` (`PF_PRESET_P15_TEXTURE`, `PF_PRESET_P2_PORTRAIT`), `pf_context_save_session_json`, `pf_context_serialize_session_json` (including two-step capacity query).
    - Effect enumeration, parameter & bypass mutation: `pf_context_effect_count`, `pf_context_effect_name`, `pf_context_set_param_float`, `pf_context_set_param_int`, `pf_context_set_param_bool`, `pf_context_set_param_string`, `pf_context_set_effect_enabled` (resolving by exact effect name or index).
    - Zero-takeover caller-owned pixel views & execution: `pf_process_options_init`, `pf_context_process`, `pf_context_last_stats` using `pf_image_view_t` / `pf_image_mut_view_t` supporting `PF_PIXEL_FORMAT_RGBA8_UNORM`, `RGB8_UNORM`, `BGRA8_UNORM`, `RGBA32F`, color spaces `PF_COLOR_SPACE_LINEAR_SRGB`, `SRGB`, `DISPLAY_P3`, arbitrary row `stride_bytes` (preserving row padding bytes untouched), full-frame / ROI (crop or full-canvas) / scaled preview execution, and input content-hash caching to preserve incremental DAG recomputation across parameter edits.
- **Header-Only RAII C++17 Wrapper** (`include/portraitflow/embed.hpp`):
  - Layered strictly above `portraitflow/c_api.h` and standard C++17 headers without including internal headers or leaking internal engine types.
  - Added `portraitflow::embed::Context` (move-only RAII wrapper with throwing constructor/methods and non-throwing `Context::create` / `try_process`), `Error` (`std::runtime_error` + `status()`), scoped enums (`Status`, `LogLevel`, `BackendKind`, `PresetKind`, `PixelFormat`, `ColorSpace`), value descriptors (`Rect`, `ImageView`, `ImageMutView`, `ProcessOptions`, `ProcessStats`, `ContextOptions`), `std::function` callback trampolines, and `set_param` / `set_param_*` overloads.
- **Per-Context Host Injection & Concurrency Contract**:
  - Wired per-context `pf_allocator_t` (`alloc`, `free`, `user_data`) into `HostAllocator`, `ImageBuffer`, and `HostBufferPool` (`include/portraitflow/image.hpp`, `src/core/image.cpp`, `src/core/buffer_pool.cpp`) as well as C API host buffers, enforcing matching `(size, alignment)` on allocation and deallocation.
  - Added per-context `pf_log_fn` (`PF_LOG_TRACE`..`PF_LOG_ERROR`) and cancellable `pf_progress_fn` (non-zero return cancels with `PF_STATUS_CANCELLED`; `embed::Context` `progress_callback` returns `true` to cancel).
  - Eliminated mutable global singleton state across `pf_context_t` instances and codified the thread-safety contract in `c_api.h` and `embed.hpp`: distinct contexts are safe to use concurrently across threads, while calls on the same context must be serialized.
- **Shared + Static CMake Packaging & Distribution** (`CMakeLists.txt`, `cmake/PortraitFlowConfig.cmake.in`, `cmake/portraitflow.pc.in`):
  - Added `PORTRAITFLOW_BUILD_SHARED=ON` default producing both shared (`PortraitFlow::portraitflow`, `PortraitFlow`) and static (`PortraitFlow::portraitflow_static`, `PortraitFlowStatic`) targets alongside `CMAKE_POSITION_INDEPENDENT_CODE ON`.
  - Enabled default hidden symbol visibility (`CXX_VISIBILITY_PRESET hidden`, `C_VISIBILITY_PRESET hidden`, `VISIBILITY_INLINES_HIDDEN ON`, and `-Wl,--exclude-libs,ALL` on Linux) so only `PF_API` symbols are exported from the shared library.
  - Added `install()` rules for libraries, headers under `include/portraitflow/`, CMake package config (`find_package(PortraitFlow 1.0)` with `SameMajorVersion` compatibility exporting `PortraitFlow::portraitflow` and `PortraitFlow::portraitflow_static`), and `pkg-config` metadata (`portraitflow.pc`).
- **Consumer Example, Embedding Tests & Documentation**:
  - Added standalone external consumer CMake project (`examples/minimal-host/CMakeLists.txt`, `examples/minimal-host/main.cpp`) using `find_package(PortraitFlow 1.0 CONFIG REQUIRED)` and `PortraitFlow::portraitflow`.
  - Added embedding C ABI / DLL / RAII C++ unit test suite (`tests/test_embed_api.cpp`, CTest target `PortraitFlowEmbedTests` / `portraitflow_embed_tests`).
  - Added host integration guide (`EMBEDDING.md`) and established this `CHANGELOG.md`.

### Changed
- Bumped project version in `CMakeLists.txt` from unversioned baseline to `1.0.1` while keeping internal CLI/test targets (`portraitflow_tests`, `portraitflow_bench`, `portraitflow_demo`, `portraitflow_batch`) linked against `PortraitFlow::PortraitFlow` (`portraitflow_static` when shared build is enabled).
- Updated `README.md` with v1.0.1 embedding quickstart, installation instructions, updated directory layout, and links to `EMBEDDING.md` and `CHANGELOG.md` while preserving external-dependency boundary disclosures.

## [1.0.0] - 2026-12-07

Baseline P0–P4 engine release spanning initial commit `5a274cc` through `556d3da` (internal C++17 `libPortraitFlow` core library, CLI benchmark/demo/batch tools, and CTest verification suite).

### Added
- **Core DAG Graph, Tiling & Resource Pooling** (`5a274cc`):
  - Implemented `ComputeGraph` with cycle detection, Kahn topological sorting, dead-branch pruning (`required_subgraph`), fine-grained dirty propagation, zero-copy `set_enabled` bypass, dynamic node reordering, and immutable read-only `SourceNode`.
  - Implemented `TileScheduler` with reverse-topological `halo_radius` ROI propagation for zero-seam arbitrary-tile execution and 100% original-pixel ROI rendering.
  - Implemented `HostBufferPool`, `ImageBuffer` (`HostOnly` / `DeviceOnly` / `Synced` residency), `ThreadPool`, and `PortraitSession` unifying preview, ROI, and full-resolution export semantics.
- **P0 Critical-Path Profiling & Bottleneck Analysis** (`b5c6a88`):
  - Added segmented timing accounting (`H2D`, `Compute`, `Composite`, `Sync Wait`, `D2H`, `Graph Overhead`) and OpenCL `CL_QUEUE_PROFILING_ENABLE` hardware kernel timers (`docs/p0-bottleneck-analysis.md`).
- **P1 Heterogeneous Compute Backends** (`5a274cc`, `43aab67`):
  - Implemented multi-threaded CPU reference backend, runtime-loaded OpenCL GPU backend (`OpenCL.dll` / `libOpenCL.so.1`, `OpenCLBufferPool`, zero intermediate readback, `clEnqueueReadBufferRect` ROI readback), and runtime-loaded Vulkan Compute backend (`vulkan-1.dll` / `libvulkan.so.1`, `FetchContent` `Vulkan-Headers`, pre-validated SPIR-V shaders, `HOST_CACHED` staging, `VkQueryPool` timestamps) with 3-backend numerical parity.
- **P1.5 & P2 Operators, Fusion, Image I/O & CNN Face Analysis** (`5a274cc`, `ba87fae`):
  - Implemented shared `FrequencySplitNode` / `FrequencyMergeNode` texture chain (`SkinSmoothing`, `TextureEnhance`, `Hydration`), 4 mask-aware color operators (`SkinTone`, `Whitening`, `Rosiness`, `Brightening`), and 3 Wendland C2 + Catmull-Rom bicubic geometry warp operators (`FaceSlim`, `FacialFeature`, `BodySlim`).
  - Added contiguous kernel operator fusion (`ExecuteOptions::enable_fusion`) across CPU, OpenCL, and Vulkan.
  - Integrated `stb` (JPEG/PNG/BMP/TGA), `libtiff v4.7.1`, `LibRaw 0.22.3` (16-bit RAW/DNG decode), and `ShiqiYu/libfacedetection` CNN face/5-landmark detection and semantic mask generation (`FaceAnalysisNode`).
- **P3 Production Pipeline Features** (`7f3f360`):
  - Added lossless `nlohmann/json` (`v3.12.0`) session serialization and deserialization (`serialize_session_json` / `deserialize_session_json`).
  - Integrated static `Little-CMS` (`lcms2.20`) `LinearSRGB` / `sRGB` / `DisplayP3` color management with PNG (`iCCP`), JPEG (`APP2`), and TIFF (`TIFFTAG_ICCPROFILE`) ICC profile embedding and parsing.
  - Added `MultiLevelCache` (L1 decoded source / L2 face analysis & masks / L3 rendered outputs) with Spec 4.3 upstream revision invalidation (`l3_stale_rejects`).
  - Added `AsyncTaskScheduler` (`InteractivePreview > Thumbnail > BatchExport` priority preemption + `supersede_key` cancellation), `BatchProcessor` with L1/L2 prefetching (`examples/batch_main.cpp`), and `HostBufferPool::ensure_host_backing` pooled readback optimization.
- **P4 Evaluation & Clean-Clone Verification** (`556d3da`):
  - Completed isolated Halide `22.1.0` benchmark evaluation (`docs/p4-halide-evaluation.md`), documenting why native Vulkan/OpenCL backends remain preferred over Halide.
  - Verified clean-clone zero-preinstall `FetchContent` build and `28/28` CTest suite (`docs/clean-build-verification.md`), full benchmark report (`docs/benchmark-results.md`), and autonomous engineering decisions (`docs/decisions.md`).

---

> **Reminder for Future Maintainers:** Never skip updating `CHANGELOG.md` when bumping `PORTRAITFLOW_VERSION_*` in `include/portraitflow/export.h` and `CMakeLists.txt`. Every release commit must leave `CHANGELOG.md` complete and dated in Keep a Changelog format.
