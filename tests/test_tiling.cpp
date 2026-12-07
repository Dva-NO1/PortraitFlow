#include "portraitflow/backend.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/tiling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace portraitflow_tests {

namespace {

using namespace portraitflow;

[[noreturn]] void fail_check(const char* file, int line, const std::string& msg) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define PF_EXPECT(cond, msg)                                  \
    do {                                                      \
        if (!(cond)) {                                        \
            std::ostringstream _pf_oss;                       \
            _pf_oss << #cond << " | " << msg;                 \
            fail_check(__FILE__, __LINE__, _pf_oss.str());    \
        }                                                     \
    } while (false)

ImageDiffMetrics compare_roi_against_full(const ImageBuffer& full_img,
                                          const ImageBuffer& roi_img,
                                          const Rect& roi) {
    if (roi_img.width() == full_img.width() && roi_img.height() == full_img.height()) {
        return compare_images(full_img, roi_img, roi);
    }

    PF_EXPECT(roi_img.width() == roi.width && roi_img.height() == roi.height,
              "ROI image dimensions (" + std::to_string(roi_img.width()) + "x" +
                  std::to_string(roi_img.height()) + ") match neither full image nor ROI rect");

    ImageDiffMetrics m;
    const float* full_ptr = full_img.host_data();
    const float* roi_ptr = roi_img.host_data();
    const int32_t ch = full_img.channels();
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    uint64_t count = 0;

    for (int32_t y = 0; y < roi.height; ++y) {
        const size_t full_row =
            static_cast<size_t>(roi.y + y) * static_cast<size_t>(full_img.width()) * static_cast<size_t>(ch);
        const size_t roi_row =
            static_cast<size_t>(y) * static_cast<size_t>(roi.width) * static_cast<size_t>(ch);
        for (int32_t x = 0; x < roi.width; ++x) {
            for (int32_t c = 0; c < ch; ++c) {
                const float a = full_ptr[full_row + static_cast<size_t>(roi.x + x) * static_cast<size_t>(ch) +
                                         static_cast<size_t>(c)];
                const float b = roi_ptr[roi_row + static_cast<size_t>(x) * static_cast<size_t>(ch) +
                                        static_cast<size_t>(c)];
                const float d = std::fabs(a - b);
                if (d > m.max_abs_diff) m.max_abs_diff = d;
                sum_abs += static_cast<double>(d);
                sum_sq += static_cast<double>(d) * static_cast<double>(d);
                ++count;
            }
        }
    }

    if (count > 0) {
        m.mean_abs_diff = sum_abs / static_cast<double>(count);
        m.rmse = std::sqrt(sum_sq / static_cast<double>(count));
        m.psnr_db = (m.rmse > 0.0) ? (20.0 * std::log10(1.0 / m.rmse)) : 999.0;
    }
    return m;
}

void verify_gpu_roi_crop_consistency(ComputeBackend& gpu,
                                     const ImagePtr& base_src,
                                     const std::vector<EffectSpec>& specs,
                                     const Rect& roi,
                                     float sigma,
                                     HostBufferPool& host_pool,
                                     const std::string& label) {
    auto gpu_src = base_src->clone();
    PortraitSession gpu_full_session(gpu_src, specs, true, sigma);
    auto gpu_full = gpu_full_session.render_export(gpu, host_pool, 0, true);
    PF_EXPECT(gpu_full != nullptr, label + " full export output null");
    auto gpu_full_copy = gpu_full->clone();

    const uint64_t expected_roi_bytes =
        static_cast<uint64_t>(roi.width) * static_cast<uint64_t>(roi.height) * 4ULL * sizeof(float);

    for (int32_t ts : {128, 97}) {
        auto roi_src = base_src->clone();
        PortraitSession gpu_roi_session(roi_src, specs, true, sigma);
        gpu.reset_stats();
        ExecutionStats gpu_roi_stats;
        auto gpu_roi = gpu_roi_session.render_roi(roi, gpu, host_pool, ts, true, &gpu_roi_stats);
        PF_EXPECT(gpu_roi != nullptr, label + " ROI render output null for tile_size=" + std::to_string(ts));
        const auto gpu_diff = compare_roi_against_full(*gpu_full_copy, *gpu_roi, roi);
        PF_EXPECT(gpu_diff.max_abs_diff < 1e-5f,
                  label + " ROI crop (tile_size=" + std::to_string(ts) + ") vs " + label +
                      " full export max_abs_diff=" + std::to_string(gpu_diff.max_abs_diff) +
                      " (expected < 1e-5)");
        PF_EXPECT(gpu_roi_stats.transfers.d2h_transfers == 1,
                  label + " ROI render should perform exactly 1 partial D2H transfer");
        PF_EXPECT(gpu_roi_stats.transfers.d2h_bytes == expected_roi_bytes,
                  label + " ROI readback transferred " + std::to_string(gpu_roi_stats.transfers.d2h_bytes) +
                      " bytes, expected partial ROI " + std::to_string(expected_roi_bytes) + " bytes");
    }
}

void run_gpu_tiling_zero_seam(ComputeBackend& gpu, const std::string& label) {
    constexpr int32_t W = 384;
    constexpr int32_t H = 288;
    constexpr float kSigma = 4.5f;

    auto src = generate_synthetic_portrait(W, H, 2026);
    HostBufferPool host_pool;
    const auto specs = make_p15_effect_specs(3);

    auto pipe_full = build_portrait_pipeline(src, specs, true, kSigma);
    ExecuteOptions full_opts;
    full_opts.tile_size = 0;
    full_opts.ensure_host_output = true;
    full_opts.force_full_recompute = true;

    auto full_out = pipe_full.graph.execute(pipe_full.output_id, pipe_full.output_port,
                                            gpu, host_pool, full_opts);
    PF_EXPECT(full_out != nullptr, label + " full-frame output null");
    auto full_copy = full_out->clone();

    for (int32_t ts : {128, 97}) {
        auto pipe_tiled = build_portrait_pipeline(src, specs, true, kSigma);
        ExecuteOptions tiled_opts;
        tiled_opts.tile_size = ts;
        tiled_opts.ensure_host_output = true;
        tiled_opts.force_full_recompute = true;

        auto tiled_out = pipe_tiled.graph.execute(pipe_tiled.output_id, pipe_tiled.output_port,
                                                  gpu, host_pool, tiled_opts);
        PF_EXPECT(tiled_out != nullptr,
                  label + " tiled output null for tile_size=" + std::to_string(ts));

        const auto diff = compare_images(*full_copy, *tiled_out);
        PF_EXPECT(diff.max_abs_diff < 1e-5f,
                  label + " tile_size=" + std::to_string(ts) + " vs full-frame max_abs_diff=" +
                      std::to_string(diff.max_abs_diff) + " (expected < 1e-5)");

        const float seam_full = measure_tile_seam_discontinuity(*full_copy, ts);
        const float seam_tiled = measure_tile_seam_discontinuity(*tiled_out, ts);
        PF_EXPECT(std::isfinite(seam_full) && std::isfinite(seam_tiled),
                  label + " seam discontinuity metric must be finite for tile_size=" + std::to_string(ts));
        PF_EXPECT(std::fabs(seam_tiled - seam_full) < 1e-3f,
                  label + " tile_size=" + std::to_string(ts) + " introduced seam spike: tiled=" +
                      std::to_string(seam_tiled) + " full=" + std::to_string(seam_full));
    }
}

}  // namespace

void test_tile_scheduler_partition() {
    const int32_t W = 384;
    const int32_t H = 288;

    // tile_size == 0 => single tile covering full image.
    {
        const auto tiles = TileScheduler::partition(W, H, 0, 12);
        PF_EXPECT(tiles.size() == 1, "tile_size=0 should yield 1 tile");
        PF_EXPECT(tiles[0].output_rect == (Rect{0, 0, W, H}), "full tile output_rect mismatch");
        PF_EXPECT(tiles[0].input_rect == (Rect{0, 0, W, H}), "full tile input_rect mismatch");
    }

    // Uneven tile_size == 97 with ROI and halo: verify exact non-overlapping union and halo clamping.
    {
        const Rect roi{73, 51, 140, 110};
        const int32_t halo = 14;
        const auto tiles = TileScheduler::partition(W, H, 97, halo, roi);
        PF_EXPECT(tiles.size() == 4, "expected 2x2=4 tiles for 140x110 ROI at tile_size=97");

        std::vector<int32_t> cover(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
        for (const auto& t : tiles) {
            PF_EXPECT(!t.output_rect.empty(), "tile output_rect must not be empty");
            PF_EXPECT(t.input_rect == t.output_rect.expanded(halo, W, H),
                      "tile input_rect must equal output_rect expanded by halo and clamped");
            for (int32_t y = t.output_rect.y; y < t.output_rect.bottom(); ++y) {
                for (int32_t x = t.output_rect.x; x < t.output_rect.right(); ++x) {
                    ++cover[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)];
                }
            }
        }

        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < W; ++x) {
                const bool in_roi = (x >= roi.x && x < roi.right() && y >= roi.y && y < roi.bottom());
                const int32_t c = cover[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)];
                PF_EXPECT(c == (in_roi ? 1 : 0), "ROI tile coverage mismatch at (" + std::to_string(x) + "," +
                                                     std::to_string(y) + ")");
            }
        }
    }
}

void test_cpu_tiling_zero_seam() {
    constexpr int32_t W = 384;
    constexpr int32_t H = 288;
    constexpr float kSigma = 4.5f;

    auto src = generate_synthetic_portrait(W, H, 2026);
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;

    const auto specs = make_p15_effect_specs(3);

    // Full-frame baseline (tile_size = 0).
    auto pipe_full = build_portrait_pipeline(src, specs, true, kSigma);
    ExecuteOptions full_opts;
    full_opts.tile_size = 0;
    full_opts.ensure_host_output = true;
    full_opts.force_full_recompute = true;

    ExecutionStats full_stats;
    auto full_out = pipe_full.graph.execute(pipe_full.output_id, pipe_full.output_port,
                                            *cpu, host_pool, full_opts, &full_stats);
    PF_EXPECT(full_out != nullptr, "full-frame CPU output null");
    PF_EXPECT(full_stats.nodes_executed == 6, "full-frame pass must execute all 6 nodes");
    auto full_copy = full_out->clone();

    // Test power-of-two AND non-power-of-two uneven tile sizes.
    const std::vector<int32_t> tile_sizes = {64, 128, 97};
    for (int32_t ts : tile_sizes) {
        auto pipe_tiled = build_portrait_pipeline(src, specs, true, kSigma);
        ExecuteOptions tiled_opts;
        tiled_opts.tile_size = ts;
        tiled_opts.ensure_host_output = true;
        tiled_opts.force_full_recompute = true;

        ExecutionStats tiled_stats;
        auto tiled_out = pipe_tiled.graph.execute(pipe_tiled.output_id, pipe_tiled.output_port,
                                                  *cpu, host_pool, tiled_opts, &tiled_stats);
        PF_EXPECT(tiled_out != nullptr, "tiled CPU output null for tile_size=" + std::to_string(ts));
        PF_EXPECT(tiled_stats.nodes_executed == 6,
                  "tiled pass must execute all 6 nodes for tile_size=" + std::to_string(ts));

        const auto diff = compare_images(*full_copy, *tiled_out);
        PF_EXPECT(diff.max_abs_diff < 1e-5f,
                  "CPU tile_size=" + std::to_string(ts) + " vs full-frame max_abs_diff=" +
                      std::to_string(diff.max_abs_diff) + " (expected < 1e-5)");

        const float seam_full = measure_tile_seam_discontinuity(*full_copy, ts);
        const float seam_tiled = measure_tile_seam_discontinuity(*tiled_out, ts);
        PF_EXPECT(std::isfinite(seam_full) && std::isfinite(seam_tiled),
                  "seam discontinuity metric must be finite for tile_size=" + std::to_string(ts));
        PF_EXPECT(std::fabs(seam_tiled - seam_full) < 1e-3f,
                  "tile_size=" + std::to_string(ts) + " introduced seam spike: tiled=" +
                      std::to_string(seam_tiled) + " full=" + std::to_string(seam_full));
        PF_EXPECT(seam_tiled < 2.5f,
                  "unexpected high seam ratio for tile_size=" + std::to_string(ts) + ": " +
                      std::to_string(seam_tiled));
    }
}

void test_roi_crop_consistency() {
    constexpr int32_t W = 384;
    constexpr int32_t H = 288;
    constexpr float kSigma = 4.5f;
    const Rect roi{73, 51, 140, 110};

    auto src = generate_synthetic_portrait(W, H, 31415);
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;
    const auto specs = make_p15_effect_specs(3);

    PortraitSession full_session(src, specs, true, kSigma);
    auto full_out = full_session.render_export(*cpu, host_pool, 0, true);
    PF_EXPECT(full_out != nullptr, "full export output null");
    auto full_copy = full_out->clone();

    // Fresh sessions for ROI rendering to guarantee full-frame cache is NOT reused.
    for (int32_t ts : {64, 97, 128}) {
        PortraitSession roi_session(src, specs, true, kSigma);
        ExecutionStats roi_stats;
        auto roi_out = roi_session.render_roi(roi, *cpu, host_pool, ts, true, &roi_stats);
        PF_EXPECT(roi_out != nullptr, "ROI render output null for tile_size=" + std::to_string(ts));
        PF_EXPECT(roi_stats.nodes_executed == 6,
                  "fresh ROI render should execute all 6 nodes, got " +
                      std::to_string(roi_stats.nodes_executed));

        const auto diff = compare_roi_against_full(*full_copy, *roi_out, roi);
        PF_EXPECT(diff.max_abs_diff < 1e-5f,
                  "CPU ROI crop (tile_size=" + std::to_string(ts) + ") vs full export max_abs_diff=" +
                      std::to_string(diff.max_abs_diff) + " (expected < 1e-5)");
    }

    // Also verify ROI consistency on OpenCL and Vulkan GPUs when available.
    auto ocl = create_opencl_backend();
    if (ocl && ocl->is_available()) {
        verify_gpu_roi_crop_consistency(*ocl, src, specs, roi, kSigma, host_pool, "OpenCL");
    }

    auto vk = create_vulkan_backend();
    if (vk && vk->is_available()) {
        verify_gpu_roi_crop_consistency(*vk, src, specs, roi, kSigma, host_pool, "Vulkan");
    } else {
        PF_EXPECT(vk != nullptr && !vk->unavailability_reason().empty(),
                  "unavailable Vulkan backend must provide unavailability_reason()");
    }
}

void test_opencl_tiling_zero_seam() {
    auto ocl = create_opencl_backend();
    if (!ocl || !ocl->is_available()) {
        std::cout << "  [SKIP] OpenCL unavailable: "
                  << (ocl ? ocl->unavailability_reason() : "backend creation failed") << "\n";
        return;
    }
    run_gpu_tiling_zero_seam(*ocl, "OpenCL");
}

void test_vulkan_tiling_zero_seam() {
    auto vk = create_vulkan_backend();
    if (!vk || !vk->is_available()) {
        PF_EXPECT(vk != nullptr && !vk->unavailability_reason().empty(),
                  "unavailable Vulkan backend must provide unavailability_reason()");
        std::cout << "  [SKIP] Vulkan unavailable: "
                  << (vk ? vk->unavailability_reason() : "backend creation failed") << "\n";
        return;
    }
    run_gpu_tiling_zero_seam(*vk, "Vulkan");
}

}  // namespace portraitflow_tests
