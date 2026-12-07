#include "portraitflow/backend.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/pipeline.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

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

void run_gpu_pool_reuse_and_residency_test(ComputeBackend& gpu, const std::string& label) {
    HostBufferPool host_pool;

    // Part 1: Verify GPU device memory pool hits > 0 and bounded peak_bytes across repeated iterations.
    {
        gpu.clear_pool();
        gpu.reset_stats();

        uint64_t peak_after_3 = 0;
        uint64_t peak_after_8 = 0;
        {
            auto src = generate_synthetic_portrait(256, 192, 99);
            auto pipe = build_portrait_pipeline(src, make_p15_effect_specs(3), true, 4.0f);

            ExecuteOptions opts;
            opts.tile_size = 128;
            opts.ensure_host_output = true;
            opts.force_full_recompute = false;

            for (int iter = 0; iter < 8; ++iter) {
                if (iter > 0) {
                    const float hyd_s = 0.25f + 0.08f * static_cast<float>(iter);
                    pipe.graph.set_param(pipe.effect_ids[2], "strength", hyd_s);
                    if (iter % 2 == 0) {
                        pipe.graph.set_param(pipe.effect_ids[1], "strength",
                                             0.30f + 0.06f * static_cast<float>(iter));
                    }
                }
                auto out = pipe.graph.execute(pipe.output_id, pipe.output_port, gpu, host_pool, opts);
                PF_EXPECT(out != nullptr, label + " execute failed at iter " + std::to_string(iter));

                if (iter == 2) {
                    peak_after_3 = gpu.device_memory_stats().peak_bytes;
                } else if (iter == 7) {
                    peak_after_8 = gpu.device_memory_stats().peak_bytes;
                }
            }

            const auto dev_stats = gpu.device_memory_stats();
            PF_EXPECT(dev_stats.pool_hits > 0,
                      "expected " + label + " device pool_hits > 0 across repeated iterations, got 0");
            PF_EXPECT(peak_after_3 > 0 && peak_after_8 == peak_after_3,
                      label + " device pool peak_bytes grew unboundedly: after_3=" +
                          std::to_string(peak_after_3) + " after_8=" + std::to_string(peak_after_8));
        }

        const auto after_release = gpu.device_memory_stats();
        PF_EXPECT(after_release.in_use_buffers == 0,
                  "expected 0 in-use " + label + " buffers after pipeline & source destruction, got " +
                      std::to_string(after_release.in_use_buffers));
    }

    // Part 2: Verify full GPU residency (ZERO intermediate CPU readbacks) for 3-effect and 5-effect chains.
    for (size_t effect_count : {static_cast<size_t>(3), static_cast<size_t>(5)}) {
        auto src = generate_synthetic_portrait(256, 192, 123 + static_cast<uint32_t>(effect_count));
        auto pipe = build_portrait_pipeline(src, make_p15_effect_specs(effect_count), true, 4.0f);

        // 2a. ensure_host_output = false => ZERO D2H transfers!
        gpu.reset_stats();
        ExecuteOptions dev_only_opts;
        dev_only_opts.tile_size = 128;
        dev_only_opts.ensure_host_output = false;
        dev_only_opts.force_full_recompute = true;

        ExecutionStats dev_only_stats;
        auto dev_out = pipe.graph.execute(pipe.output_id, pipe.output_port,
                                          gpu, host_pool, dev_only_opts, &dev_only_stats);
        PF_EXPECT(dev_out != nullptr, label + " GPU-resident output null");
        PF_EXPECT(dev_only_stats.transfers.d2h_transfers == 0,
                  label + " expected 0 D2H transfers with ensure_host_output=false (" +
                      std::to_string(effect_count) + " effects), got " +
                      std::to_string(dev_only_stats.transfers.d2h_transfers));
        PF_EXPECT(dev_out->sync_state() == SyncState::DeviceOnly,
                  label + " expected output sync_state == DeviceOnly when ensure_host_output=false");

        // 2b. ensure_host_output = true => EXACTLY 1 D2H transfer (final output only, zero intermediates)!
        gpu.reset_stats();
        ExecuteOptions readback_opts;
        readback_opts.tile_size = 128;
        readback_opts.ensure_host_output = true;
        readback_opts.force_full_recompute = true;

        ExecutionStats readback_stats;
        auto host_out = pipe.graph.execute(pipe.output_id, pipe.output_port,
                                           gpu, host_pool, readback_opts, &readback_stats);
        PF_EXPECT(host_out != nullptr && host_out->has_host_memory(),
                  label + " readback output missing host memory");
        PF_EXPECT(readback_stats.transfers.d2h_transfers == 1,
                  label + " expected exactly 1 D2H transfer for final readback (" +
                      std::to_string(effect_count) + " effects), got " +
                      std::to_string(readback_stats.transfers.d2h_transfers));

        // Sanity-check final readback pixel values.
        const float* px = host_out->host_data();
        for (size_t i = 0; i < host_out->float_count(); ++i) {
            PF_EXPECT(std::isfinite(px[i]) && px[i] >= -1e-5f && px[i] <= 1.0f + 1e-5f,
                      label + " invalid pixel value after GPU readback at index " + std::to_string(i));
        }
    }
}

}  // namespace

void test_host_buffer_pool_reuse() {
    HostBufferPool pool;
    constexpr int32_t W = 256;
    constexpr int32_t H = 192;
    constexpr size_t kBufBytes = static_cast<size_t>(W) * static_cast<size_t>(H) * 4ULL * sizeof(float);

    for (int iter = 0; iter < 10; ++iter) {
        {
            auto a = pool.acquire(W, H, 4, true);
            auto b = pool.acquire(W, H, 4, true);
            PF_EXPECT(a != nullptr && a->has_host_memory(), "acquired buffer a missing host memory");
            PF_EXPECT(b != nullptr && b->has_host_memory(), "acquired buffer b missing host memory");
            a->host_data()[0] = static_cast<float>(iter);
            b->host_data()[0] = static_cast<float>(iter + 1);

            const auto mid_stats = pool.stats();
            PF_EXPECT(mid_stats.in_use_buffers == 2,
                      "expected 2 in-use buffers inside scope, got " +
                          std::to_string(mid_stats.in_use_buffers));
        }
        const auto after_stats = pool.stats();
        PF_EXPECT(after_stats.in_use_buffers == 0,
                  "expected 0 in-use buffers after release, got " +
                      std::to_string(after_stats.in_use_buffers));
    }

    const auto final_stats = pool.stats();
    PF_EXPECT(final_stats.total_allocations == 2,
              "expected bounded total_allocations == 2, got " +
                  std::to_string(final_stats.total_allocations));
    PF_EXPECT(final_stats.pool_misses == 2,
              "expected pool_misses == 2, got " + std::to_string(final_stats.pool_misses));
    PF_EXPECT(final_stats.pool_hits == 18,
              "expected pool_hits == 18, got " + std::to_string(final_stats.pool_hits));
    PF_EXPECT(final_stats.in_use_buffers == 0, "expected 0 in-use buffers at end");
    PF_EXPECT(final_stats.peak_bytes == 2 * kBufBytes,
              "unexpected peak_bytes=" + std::to_string(final_stats.peak_bytes));

    // Lifetime safety: buffer outliving HostBufferPool must destruct cleanly without crash.
    ImagePtr survivor;
    {
        HostBufferPool transient_pool;
        survivor = transient_pool.acquire(64, 48, 4, true);
        PF_EXPECT(survivor != nullptr && survivor->has_host_memory(), "transient acquire failed");
        survivor->host_data()[0] = 0.5f;
    }
    PF_EXPECT(std::fabs(survivor->host_data()[0] - 0.5f) < 1e-6f, "surviving buffer memory corrupted");
    survivor.reset();
}

void test_graph_host_pool_reuse_and_bounded_peak() {
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;

    uint64_t peak_after_3 = 0;
    uint64_t peak_after_8 = 0;

    {
        auto src = generate_synthetic_portrait(256, 192, 55);
        auto pipe = build_portrait_pipeline(src, make_p15_effect_specs(3), true, 4.0f);

        ExecuteOptions opts;
        opts.tile_size = 128;
        opts.ensure_host_output = true;
        opts.force_full_recompute = false;

        // Cold pass + repeated parameter tweaks across downstream and midstream nodes.
        for (int iter = 0; iter < 8; ++iter) {
            if (iter > 0) {
                const float hyd_s = 0.30f + 0.07f * static_cast<float>(iter);
                const float tex_s = 0.25f + 0.05f * static_cast<float>(iter % 3);
                pipe.graph.set_param(pipe.effect_ids[2], "strength", hyd_s);
                if (iter % 2 == 0) {
                    pipe.graph.set_param(pipe.effect_ids[1], "strength", tex_s);
                }
            }
            auto out = pipe.graph.execute(pipe.output_id, pipe.output_port, *cpu, host_pool, opts);
            PF_EXPECT(out != nullptr, "CPU graph execution failed at iter " + std::to_string(iter));

            if (iter == 2) {
                peak_after_3 = host_pool.stats().peak_bytes;
            } else if (iter == 7) {
                peak_after_8 = host_pool.stats().peak_bytes;
            }
        }

        const auto stats = host_pool.stats();
        PF_EXPECT(stats.pool_hits > 0,
                  "expected host buffer pool reuse (pool_hits > 0), got 0");
        PF_EXPECT(peak_after_3 > 0 && peak_after_8 == peak_after_3,
                  "host pool peak_bytes grew unboundedly: after_3=" + std::to_string(peak_after_3) +
                      " after_8=" + std::to_string(peak_after_8));
    }

    // Once pipeline and its cache are destroyed, all pooled buffers must be returned.
    const auto post_stats = host_pool.stats();
    PF_EXPECT(post_stats.in_use_buffers == 0,
              "expected 0 in-use host buffers after graph destruction, got " +
                  std::to_string(post_stats.in_use_buffers));
}

void test_opencl_pool_reuse_and_gpu_residency() {
    auto ocl = create_opencl_backend();
    if (!ocl || !ocl->is_available()) {
        std::cout << "  [SKIP] OpenCL unavailable: "
                  << (ocl ? ocl->unavailability_reason() : "backend creation failed") << "\n";
        return;
    }
    run_gpu_pool_reuse_and_residency_test(*ocl, "OpenCL");
}

void test_vulkan_pool_reuse_and_gpu_residency() {
    auto vk = create_vulkan_backend();
    if (!vk || !vk->is_available()) {
        PF_EXPECT(vk != nullptr && !vk->unavailability_reason().empty(),
                  "unavailable Vulkan backend must provide unavailability_reason()");
        std::cout << "  [SKIP] Vulkan unavailable: "
                  << (vk ? vk->unavailability_reason() : "backend creation failed") << "\n";
        return;
    }
    run_gpu_pool_reuse_and_residency_test(*vk, "Vulkan");
}

void test_vram_budget_and_multistage_reuse() {
    auto cpu = create_cpu_backend(0);
    PF_EXPECT(cpu->device_memory_budget_bytes() == 0,
              "CPU backend should report 0 device_memory_budget_bytes()");

    auto src = generate_detectable_synthetic_portrait(384, 256, 777);
    const auto specs = make_p2_effect_specs(10);
    HostBufferPool host_pool;

    // CPU reference output for numerical parity verification.
    auto cpu_pipe = build_portrait_pipeline(src->clone(), specs, true, 4.0f, true);
    ExecuteOptions cpu_opts;
    cpu_opts.tile_size = 128;
    cpu_opts.ensure_host_output = true;
    cpu_opts.force_full_recompute = true;
    auto cpu_ref = cpu_pipe.graph.execute(
        cpu_pipe.output_id, cpu_pipe.output_port, *cpu, host_pool, cpu_opts);
    PF_EXPECT(cpu_ref != nullptr && cpu_ref->has_host_memory(), "CPU 10-op reference failed");
    auto cpu_ref_copy = cpu_ref->clone();

    auto check_gpu = [&](std::unique_ptr<ComputeBackend> gpu, const std::string& label) {
        if (!gpu || !gpu->is_available()) {
            std::cout << "  [SKIP] " << label << " unavailable for VRAM budget test\n";
            return;
        }
        const uint64_t budget = gpu->device_memory_budget_bytes();
        PF_EXPECT(budget >= 128ULL * 1024ULL * 1024ULL,
                  label + " expected device_memory_budget_bytes >= 128 MB, got " +
                      std::to_string(budget));

        gpu->clear_pool();
        gpu->reset_stats();

        {
            auto pipe = build_portrait_pipeline(src->clone(), specs, true, 4.0f, true);

            // GPU mode (unfused 10-op + FaceAnalysis, 2 runs to verify pool reuse and clean cleanup).
            ExecuteOptions gpu_opts;
            gpu_opts.tile_size = 128;
            gpu_opts.ensure_host_output = true;
            gpu_opts.force_full_recompute = true;
            gpu_opts.execution_mode = ExecutionMode::GPU;
            auto gpu_out = pipe.graph.execute_hybrid(
                pipe.output_id, pipe.output_port, *cpu, gpu.get(), host_pool, gpu_opts);
            PF_EXPECT(gpu_out != nullptr && gpu_out->has_host_memory(), label + " GPU 10-op null");
            const ImageDiffMetrics gpu_diff = compare_images(*cpu_ref_copy, *gpu_out);
            PF_EXPECT(gpu_diff.max_abs_diff < 1e-3f && gpu_diff.rmse < 1e-4f,
                      label + " GPU 10-op parity drift: max_abs=" +
                          std::to_string(gpu_diff.max_abs_diff) + " rmse=" +
                          std::to_string(gpu_diff.rmse));

            // Forced HYBRID mode on the same 10-op + FaceAnalysis graph.
            ExecuteOptions hyb_opts = gpu_opts;
            hyb_opts.execution_mode = ExecutionMode::Hybrid;
            hyb_opts.hybrid_min_benefit_ms = -1.0f;
            ExecutionStats hyb_stats;
            auto hyb_out = pipe.graph.execute_hybrid(
                pipe.output_id, pipe.output_port, *cpu, gpu.get(), host_pool, hyb_opts, &hyb_stats);
            PF_EXPECT(hyb_out != nullptr && hyb_out->has_host_memory(), label + " Hybrid 10-op null");
            PF_EXPECT(!hyb_stats.hybrid.used_fallback &&
                          hyb_stats.hybrid.effective_mode == ExecutionMode::Hybrid,
                      label + " forced Hybrid 10-op fell back: " + hyb_stats.hybrid.fallback_reason);
            const ImageDiffMetrics hyb_diff = compare_images(*cpu_ref_copy, *hyb_out);
            PF_EXPECT(hyb_diff.max_abs_diff < 1e-3f && hyb_diff.rmse < 1e-4f,
                      label + " Hybrid 10-op parity drift: max_abs=" +
                          std::to_string(hyb_diff.max_abs_diff) + " rmse=" +
                          std::to_string(hyb_diff.rmse));

            const auto dev_stats = gpu->device_memory_stats();
            PF_EXPECT(dev_stats.pool_hits > 0,
                      label + " expected device pool_hits > 0 across 10-op runs");
        }

        const auto post_stats = gpu->device_memory_stats();
        PF_EXPECT(post_stats.in_use_buffers == 0,
                  label + " expected 0 in_use_buffers after 10-op graph teardown, got " +
                      std::to_string(post_stats.in_use_buffers));
    };

    check_gpu(create_vulkan_backend(), "Vulkan");
    check_gpu(create_opencl_backend(), "OpenCL");
}

}  // namespace portraitflow_tests
