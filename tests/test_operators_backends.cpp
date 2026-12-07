#include "portraitflow/backend.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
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

void assert_valid_rgba01(const ImageBuffer& img, const std::string& label) {
    PF_EXPECT(img.has_host_memory(), label + " missing host memory");
    const float* px = img.host_data();
    const size_t n = img.float_count();
    for (size_t i = 0; i < n; ++i) {
        const float v = px[i];
        PF_EXPECT(std::isfinite(v), label + " has non-finite float at index " + std::to_string(i));
        PF_EXPECT(v >= -1e-5f && v <= 1.0f + 1e-5f,
                  label + " out of [0,1] range: " + std::to_string(v));
    }
}

EffectSpec make_single_spec(EffectKind kind) {
    EffectSpec spec;
    spec.kind = kind;
    spec.enabled = true;
    switch (kind) {
        case EffectKind::SkinSmoothing:
            spec.name = "SkinSmoothing";
            spec.params["strength"] = 0.65f;
            spec.params["detail_preserve"] = 0.60f;
            spec.params["skin_protect"] = 0.70f;
            spec.params["radius"] = static_cast<int32_t>(2);
            spec.params["range_sigma"] = 0.08f;
            break;
        case EffectKind::TextureEnhance:
            spec.name = "TextureEnhance";
            spec.params["strength"] = 0.50f;
            spec.params["micro_contrast"] = 0.30f;
            spec.params["halo_limit"] = 0.50f;
            break;
        case EffectKind::Hydration:
            spec.name = "Hydration";
            spec.params["strength"] = 0.55f;
            spec.params["glow"] = 0.40f;
            spec.params["warmth"] = 0.15f;
            break;
    }
    return spec;
}

}  // namespace

void test_p15_operators_effect_and_identity() {
    auto src = generate_synthetic_portrait(192, 144, 42);
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;

    const std::vector<EffectKind> kinds = {
        EffectKind::SkinSmoothing,
        EffectKind::TextureEnhance,
        EffectKind::Hydration,
    };

    ExecuteOptions opts;
    opts.tile_size = 64;
    opts.ensure_host_output = true;

    for (EffectKind kind : kinds) {
        const EffectSpec spec = make_single_spec(kind);

        // 1. Shared mode enabled vs disabled.
        auto pipe_shared = build_portrait_pipeline(src, {spec}, true, 4.0f);
        auto out_shared = pipe_shared.graph.execute(pipe_shared.output_id, pipe_shared.output_port,
                                                    *cpu, host_pool, opts);
        PF_EXPECT(out_shared != nullptr, spec.name + " shared enabled output null");
        assert_valid_rgba01(*out_shared, spec.name + " (shared enabled)");
        auto out_shared_copy = out_shared->clone();

        const auto diff_enabled = compare_images(*src, *out_shared_copy);
        PF_EXPECT(diff_enabled.max_abs_diff > 1e-3f && diff_enabled.rmse > 1e-4f,
                  spec.name + " produced negligible change when enabled: max_abs=" +
                      std::to_string(diff_enabled.max_abs_diff) + " rmse=" +
                      std::to_string(diff_enabled.rmse));

        PF_EXPECT(pipe_shared.graph.set_enabled(pipe_shared.effect_ids[0], false),
                  spec.name + " set_enabled(false) should return true");
        auto out_shared_disabled = pipe_shared.graph.execute(pipe_shared.output_id, pipe_shared.output_port,
                                                             *cpu, host_pool, opts);
        assert_valid_rgba01(*out_shared_disabled, spec.name + " (shared disabled)");
        const auto diff_shared_id = compare_images(*src, *out_shared_disabled);
        PF_EXPECT(diff_shared_id.max_abs_diff < 1e-5f,
                  spec.name + " disabled (shared) should match identity, max_abs=" +
                      std::to_string(diff_shared_id.max_abs_diff));

        // 2. Standalone unshared mode enabled vs disabled (exact bit-for-bit identity on bypass).
        auto pipe_unshared = build_portrait_pipeline(src, {spec}, false, 4.0f);
        auto out_unshared = pipe_unshared.graph.execute(pipe_unshared.output_id, pipe_unshared.output_port,
                                                        *cpu, host_pool, opts);
        PF_EXPECT(out_unshared != nullptr, spec.name + " unshared enabled output null");
        assert_valid_rgba01(*out_unshared, spec.name + " (unshared enabled)");

        // Single-effect shared and unshared paths must produce identical math.
        const auto diff_modes = compare_images(*out_shared_copy, *out_unshared);
        PF_EXPECT(diff_modes.max_abs_diff < 1e-5f,
                  spec.name + " shared vs standalone mismatch: max_abs=" +
                      std::to_string(diff_modes.max_abs_diff));

        PF_EXPECT(pipe_unshared.graph.set_enabled(pipe_unshared.effect_ids[0], false),
                  spec.name + " standalone set_enabled(false) should return true");
        auto out_unshared_disabled = pipe_unshared.graph.execute(pipe_unshared.output_id, pipe_unshared.output_port,
                                                                 *cpu, host_pool, opts);
        const auto diff_exact_id = compare_images(*src, *out_unshared_disabled);
        PF_EXPECT(diff_exact_id.max_abs_diff == 0.0f,
                  spec.name + " standalone disabled must be exact identity, max_abs=" +
                      std::to_string(diff_exact_id.max_abs_diff));
    }
}

void test_vulkan_honest_stub() {
    auto vk1 = create_vulkan_backend();
    PF_EXPECT(vk1 != nullptr, "create_vulkan_backend() returned nullptr");
    PF_EXPECT(vk1->type() == BackendType::Vulkan, "Vulkan backend type mismatch");
    PF_EXPECT(!vk1->is_available(), "Vulkan stub must report is_available() == false");
    PF_EXPECT(!vk1->unavailability_reason().empty(),
              "Vulkan stub must provide a clear non-empty unavailability_reason()");
    PF_EXPECT(!vk1->name().empty(), "Vulkan stub name must be non-empty");

    auto vk2 = create_backend(BackendType::Vulkan);
    PF_EXPECT(vk2 != nullptr && !vk2->is_available() && !vk2->unavailability_reason().empty(),
              "create_backend(BackendType::Vulkan) must return consistent unavailable stub");
}

void test_session_preview_and_export_consistency() {
    constexpr int32_t kFullW = 512;
    constexpr int32_t kFullH = 384;
    constexpr int32_t kPrevW = 256;
    constexpr int32_t kPrevH = 192;

    auto src = generate_synthetic_portrait(kFullW, kFullH, 777);
    auto src_snapshot = src->clone();
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;

    PortraitSession session(src, make_p15_effect_specs(3), true, 4.0f);

    // Preview render 1.
    ExecutionStats prev_stats;
    auto prev1 = session.render_preview(kPrevW, kPrevH, *cpu, host_pool, 128, true, &prev_stats);
    PF_EXPECT(prev1 != nullptr, "render_preview returned null");
    PF_EXPECT(prev1->width() == kPrevW && prev1->height() == kPrevH, "preview dimensions mismatch");
    assert_valid_rgba01(*prev1, "render_preview");
    auto prev1_copy = prev1->clone();

    auto src_resized = resize_bilinear_cpu(*src, kPrevW, kPrevH);
    PF_EXPECT(compare_images(*src_resized, *prev1_copy).max_abs_diff > 1e-3f,
              "preview render produced no measurable retouching effect");

    // Full export render 1.
    ExecutionStats exp_stats;
    auto exp1 = session.render_export(*cpu, host_pool, 128, true, &exp_stats);
    PF_EXPECT(exp1 != nullptr, "render_export returned null");
    PF_EXPECT(exp1->width() == kFullW && exp1->height() == kFullH, "export dimensions mismatch");
    assert_valid_rgba01(*exp1, "render_export");
    auto exp1_copy = exp1->clone();

    PF_EXPECT(compare_images(*src, *exp1_copy).max_abs_diff > 1e-3f,
              "export render produced no measurable retouching effect");

    // Switching back to preview and then export again must remain consistent with no stale cache bleed.
    auto prev2 = session.render_preview(kPrevW, kPrevH, *cpu, host_pool, 128, true);
    PF_EXPECT(prev2 != nullptr && prev2->width() == kPrevW && prev2->height() == kPrevH,
              "second render_preview dimensions mismatch");
    PF_EXPECT(compare_images(*prev1_copy, *prev2).max_abs_diff < 1e-6f,
              "second render_preview diverged from first preview");

    auto exp2 = session.render_export(*cpu, host_pool, 128, true);
    PF_EXPECT(exp2 != nullptr && exp2->width() == kFullW && exp2->height() == kFullH,
              "second render_export dimensions mismatch");
    PF_EXPECT(compare_images(*exp1_copy, *exp2).max_abs_diff < 1e-6f,
              "second render_export diverged from first export");

    // Cross-resolution consistency: preview should closely match downscaled full export.
    auto exp_downscaled = resize_bilinear_cpu(*exp1_copy, kPrevW, kPrevH);
    const auto cross_diff = compare_images(*prev1_copy, *exp_downscaled);
    PF_EXPECT(cross_diff.rmse < 0.05,
              "preview vs downscaled export RMSE too high: " + std::to_string(cross_diff.rmse));

    // Verify original source was never mutated.
    PF_EXPECT(std::memcmp(src->host_data(), src_snapshot->host_data(), src->byte_size()) == 0,
              "PortraitSession mutated original full-resolution source image");
}

void test_opencl_cpu_numerical_parity() {
    auto ocl = create_opencl_backend();
    if (!ocl || !ocl->is_available()) {
        std::cout << "  [SKIP] OpenCL unavailable: "
                  << (ocl ? ocl->unavailability_reason() : "backend creation failed") << "\n";
        return;
    }

    constexpr int32_t W = 256;
    constexpr int32_t H = 192;
    auto src_cpu = generate_synthetic_portrait(W, H, 1337);
    auto src_ocl = src_cpu->clone();

    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;

    // 1. Direct FrequencySplit parity (both low and high frequency bands).
    {
        FrequencySplitParams sp;
        sp.sigma = 4.0f;
        sp.radius = 12;

        auto cpu_low = cpu->create_buffer(W, H, host_pool, false);
        auto cpu_high = cpu->create_buffer(W, H, host_pool, false);
        cpu->frequency_split(*src_cpu, *cpu_low, *cpu_high, sp, 128, {});
        cpu->synchronize();

        auto ocl_low = ocl->create_buffer(W, H, host_pool, true);
        auto ocl_high = ocl->create_buffer(W, H, host_pool, true);
        ocl->ensure_device(*src_ocl);
        ocl->frequency_split(*src_ocl, *ocl_low, *ocl_high, sp, 128, {});
        ocl->ensure_host(*ocl_low);
        ocl->ensure_host(*ocl_high);
        ocl->synchronize();

        const auto diff_low = compare_images(*cpu_low, *ocl_low);
        const auto diff_high = compare_images(*cpu_high, *ocl_high);
        PF_EXPECT(diff_low.max_abs_diff < 1e-3f && diff_low.rmse < 1e-4f,
                  "FrequencySplit(low) CPU vs OpenCL parity failed: max_abs=" +
                      std::to_string(diff_low.max_abs_diff) + " rmse=" + std::to_string(diff_low.rmse));
        PF_EXPECT(diff_high.max_abs_diff < 1e-3f && diff_high.rmse < 1e-4f,
                  "FrequencySplit(high) CPU vs OpenCL parity failed: max_abs=" +
                      std::to_string(diff_high.max_abs_diff) + " rmse=" + std::to_string(diff_high.rmse));
    }

    ExecuteOptions opts;
    opts.tile_size = 128;
    opts.ensure_host_output = true;
    opts.force_full_recompute = true;

    // 2. Each individual P1.5 operator parity.
    for (EffectKind kind : {EffectKind::SkinSmoothing, EffectKind::TextureEnhance, EffectKind::Hydration}) {
        const EffectSpec spec = make_single_spec(kind);
        auto pipe_cpu = build_portrait_pipeline(src_cpu, {spec}, true, 4.0f);
        auto pipe_ocl = build_portrait_pipeline(src_ocl, {spec}, true, 4.0f);

        auto out_cpu = pipe_cpu.graph.execute(pipe_cpu.output_id, pipe_cpu.output_port, *cpu, host_pool, opts);
        auto out_ocl = pipe_ocl.graph.execute(pipe_ocl.output_id, pipe_ocl.output_port, *ocl, host_pool, opts);

        const auto diff = compare_images(*out_cpu, *out_ocl);
        PF_EXPECT(diff.max_abs_diff < 1e-3f && diff.rmse < 1e-4f,
                  spec.name + " CPU vs OpenCL parity failed: max_abs=" +
                      std::to_string(diff.max_abs_diff) + " rmse=" + std::to_string(diff.rmse));
    }

    // 3. Full 3-effect shared AND unshared pipeline parity.
    const auto specs3 = make_p15_effect_specs(3);
    for (bool shared : {true, false}) {
        auto pipe_cpu = build_portrait_pipeline(src_cpu, specs3, shared, 4.0f);
        auto pipe_ocl = build_portrait_pipeline(src_ocl, specs3, shared, 4.0f);

        auto out_cpu = pipe_cpu.graph.execute(pipe_cpu.output_id, pipe_cpu.output_port, *cpu, host_pool, opts);
        auto out_ocl = pipe_ocl.graph.execute(pipe_ocl.output_id, pipe_ocl.output_port, *ocl, host_pool, opts);

        const auto diff = compare_images(*out_cpu, *out_ocl);
        const std::string mode = shared ? "3-effect shared" : "3-effect unshared";
        PF_EXPECT(diff.max_abs_diff < 1e-3f && diff.rmse < 1e-4f,
                  mode + " CPU vs OpenCL parity failed: max_abs=" +
                      std::to_string(diff.max_abs_diff) + " rmse=" + std::to_string(diff.rmse));
    }
}

}  // namespace portraitflow_tests
