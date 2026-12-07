#include "portraitflow/backend.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/tiling.hpp"
#include "portraitflow/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace portraitflow_tests {

namespace {

using namespace portraitflow;

[[noreturn]] void fail_hybrid(const char* file, int line, const std::string& msg) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define PF_H_EXPECT(cond, msg)                                  \
    do {                                                        \
        if (!(cond)) {                                          \
            std::ostringstream _pf_oss;                         \
            _pf_oss << #cond << " | " << msg;                   \
            fail_hybrid(__FILE__, __LINE__, _pf_oss.str());     \
        }                                                       \
    } while (false)

void assert_valid_rgba01_hybrid(const ImageBuffer& img, const std::string& label) {
    PF_H_EXPECT(img.has_host_memory(), label + " missing host memory");
    const float* px = img.host_data();
    const size_t n = img.float_count();
    for (size_t i = 0; i < n; ++i) {
        const float v = px[i];
        PF_H_EXPECT(std::isfinite(v), label + " has non-finite float at index " + std::to_string(i));
        PF_H_EXPECT(v >= -1e-4f && v <= 1.0f + 1e-4f,
                    label + " out of [0,1] range: " + std::to_string(v));
    }
}

void assert_parity_hybrid(const ImageBuffer& a,
                          const ImageBuffer& b,
                          const std::string& label,
                          const Rect& region = {},
                          float max_tol = 1e-3f,
                          double rmse_tol = 1e-4) {
    const auto diff = compare_images(a, b, region);
    PF_H_EXPECT(diff.max_abs_diff < max_tol && diff.rmse < rmse_tol,
                label + " parity failed: max_abs=" + std::to_string(diff.max_abs_diff) +
                    " rmse=" + std::to_string(diff.rmse));
}

std::vector<EffectSpec> make_color_4op_specs() {
    const auto all = make_p2_effect_specs(10);
    return {
        all[1],  // SkinTone
        all[4],  // Whitening
        all[8],  // Rosiness
        all[6],  // Brightening
    };
}

class UnavailableMockBackend final : public ComputeBackend {
public:
    BackendType type() const override { return BackendType::Vulkan; }
    std::string name() const override { return "MockUnavailableVulkan"; }
    std::string device_info() const override { return "Unavailable Mock Device"; }
    bool is_available() const override { return false; }
    std::string unavailability_reason() const override { return "Simulated unavailable GPU"; }

    ImagePtr create_buffer(int32_t, int32_t, HostBufferPool&, bool) override { return nullptr; }
    void ensure_device(const ImageBuffer&) override {}
    void ensure_host(const ImageBuffer&) override {}
    MemoryStats device_memory_stats() const override { return {}; }
    TransferStats transfer_stats() const override { return {}; }
    void reset_stats() override {}
    void clear_pool() override {}
    void synchronize() override {}
    void frequency_split(const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                         const FrequencySplitParams&, int32_t, const Rect&) override {}
    void skin_smoothing(const ImageBuffer&, const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                        const SkinSmoothingParams&, int32_t, const Rect&) override {}
    void texture_enhance(const ImageBuffer&, const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                         const TextureEnhanceParams&, int32_t, const Rect&) override {}
    void hydration(const ImageBuffer&, const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                   const HydrationParams&, int32_t, const Rect&) override {}
    void frequency_merge(const ImageBuffer&, const ImageBuffer&, ImageBuffer&,
                         const FrequencyMergeParams&, int32_t, const Rect&) override {}
    void skin_tone(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                   const SkinToneParams&, int32_t, const Rect&) override {}
    void whitening(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                   const WhiteningParams&, int32_t, const Rect&) override {}
    void rosiness(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                  const RosinessParams&, int32_t, const Rect&) override {}
    void brightening(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                     const BrighteningParams&, int32_t, const Rect&) override {}
    void warp_bicubic(const ImageBuffer&, ImageBuffer&,
                      const WarpParams&, int32_t, const Rect&) override {}
    void fused_freq_pipeline(const ImageBuffer&, const ImageBuffer&,
                             const std::vector<FusedFreqOp>&, const FrequencyMergeParams*,
                             ImageBuffer*, ImageBuffer*, ImageBuffer*,
                             int32_t, const Rect&) override {}
    void fused_color_pipeline(const ImageBuffer&, const ImageBuffer*,
                              const std::vector<FusedColorOp>&, ImageBuffer&,
                              int32_t, const Rect&) override {}
};

std::vector<ComputeBackend*> collect_gpu_backends(
    std::unique_ptr<ComputeBackend>& vk_out,
    std::unique_ptr<ComputeBackend>& ocl_out) {
    vk_out = create_vulkan_backend();
    ocl_out = create_opencl_backend();
    std::vector<ComputeBackend*> gpus;
    if (vk_out && vk_out->is_available()) {
        gpus.push_back(vk_out.get());
    }
    if (ocl_out && ocl_out->is_available()) {
        gpus.push_back(ocl_out.get());
    }
    return gpus;
}

}  // namespace

void test_hybrid_three_mode_output_parity() {
    constexpr int32_t kFullW = 768;
    constexpr int32_t kFullH = 512;
    constexpr int32_t kPrevW = 384;
    constexpr int32_t kPrevH = 256;
    const Rect kRoi{96, 64, 512, 384};

    auto base_src = generate_detectable_synthetic_portrait(kFullW, kFullH, 42);
    auto cpu = create_cpu_backend(0);
    HostBufferPool host_pool;

    std::unique_ptr<ComputeBackend> vk, ocl;
    const std::vector<ComputeBackend*> gpus = collect_gpu_backends(vk, ocl);

    struct GraphConfig {
        std::string label;
        std::vector<EffectSpec> specs;
        bool with_face_analysis;
    };
    const std::vector<GraphConfig> configs = {
        {"P15_Texture_3op", make_p15_effect_specs(3), false},
        {"P2_Color_4op", make_color_4op_specs(), false},
        {"P2_Full_Portrait", make_p2_effect_specs(10), true},
    };

    for (const auto& cfg : configs) {
        // 1. CPU reference baseline across full export, ROI crop, and preview.
        PortraitSession cpu_sess(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
        ExecutionStats cpu_exp_st, cpu_roi_st, cpu_prev_st;
        auto cpu_exp = cpu_sess.render_export_with_mode(
            *cpu, nullptr, host_pool, 128, ExecutionMode::CPU, 0.0f, true, &cpu_exp_st);
        PF_H_EXPECT(cpu_exp != nullptr, cfg.label + " CPU export null");
        PF_H_EXPECT(cpu_exp_st.hybrid.effective_mode == ExecutionMode::CPU,
                    cfg.label + " CPU effective_mode mismatch");
        assert_valid_rgba01_hybrid(*cpu_exp, cfg.label + " CPU export");
        auto cpu_exp_copy = cpu_exp->clone();

        auto cpu_roi = cpu_sess.render_roi_with_mode(
            kRoi, *cpu, nullptr, host_pool, 128, ExecutionMode::CPU, 0.0f, true, &cpu_roi_st);
        PF_H_EXPECT(cpu_roi != nullptr, cfg.label + " CPU ROI null");
        auto cpu_roi_copy = cpu_roi->clone();

        auto cpu_prev = cpu_sess.render_preview_with_mode(
            kPrevW, kPrevH, *cpu, nullptr, host_pool, 96, ExecutionMode::CPU, 0.0f, true, &cpu_prev_st);
        PF_H_EXPECT(cpu_prev != nullptr, cfg.label + " CPU preview null");
        assert_valid_rgba01_hybrid(*cpu_prev, cfg.label + " CPU preview");
        auto cpu_prev_copy = cpu_prev->clone();

        // When no GPU exists at all, verify Hybrid falls back cleanly to CPU with parity.
        if (gpus.empty()) {
            PortraitSession hyb_sess(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
            ExecutionStats st;
            auto hyb_exp = hyb_sess.render_export_with_mode(
                *cpu, nullptr, host_pool, 128, ExecutionMode::Hybrid, -1.0f, true, &st);
            PF_H_EXPECT(hyb_exp != nullptr && st.hybrid.used_fallback &&
                            st.hybrid.effective_mode == ExecutionMode::CPU,
                        cfg.label + " CPU-only Hybrid fallback mismatch");
            assert_parity_hybrid(*cpu_exp_copy, *hyb_exp, cfg.label + " CPU vs Hybrid-fallback");
            continue;
        }

        for (ComputeBackend* gpu : gpus) {
            const std::string tag = cfg.label + " [" + gpu->name() + "]";

            // 2. GPU mode across export, ROI, preview.
            PortraitSession gpu_sess(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
            ExecutionStats gpu_exp_st, gpu_roi_st, gpu_prev_st;
            auto gpu_exp = gpu_sess.render_export_with_mode(
                *cpu, gpu, host_pool, 128, ExecutionMode::GPU, 0.0f, true, &gpu_exp_st);
            PF_H_EXPECT(gpu_exp != nullptr && gpu_exp_st.hybrid.effective_mode == ExecutionMode::GPU,
                        tag + " GPU export failed");
            assert_valid_rgba01_hybrid(*gpu_exp, tag + " GPU export");
            auto gpu_exp_copy = gpu_exp->clone();

            auto gpu_roi = gpu_sess.render_roi_with_mode(
                kRoi, *cpu, gpu, host_pool, 128, ExecutionMode::GPU, 0.0f, true, &gpu_roi_st);
            PF_H_EXPECT(gpu_roi != nullptr, tag + " GPU ROI failed");
            auto gpu_roi_copy = gpu_roi->clone();

            auto gpu_prev = gpu_sess.render_preview_with_mode(
                kPrevW, kPrevH, *cpu, gpu, host_pool, 96, ExecutionMode::GPU, 0.0f, true, &gpu_prev_st);
            PF_H_EXPECT(gpu_prev != nullptr, tag + " GPU preview failed");
            auto gpu_prev_copy = gpu_prev->clone();

            // 3. Forced concurrent HYBRID mode (hybrid_min_benefit_ms = -1.0f) across export, ROI, preview.
            // Use fresh sessions with cloned HostOnly sources so H2D overlaps CPU tile execution cleanly.
            ExecutionStats hyb_exp_st, hyb_roi_st, hyb_prev_st;
            ConstImagePtr hyb_exp_copy, hyb_roi_copy, hyb_prev_copy;
            {
                PortraitSession hs(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
                auto out = hs.render_export_with_mode(
                    *cpu, gpu, host_pool, 128, ExecutionMode::Hybrid, -1.0f, true, &hyb_exp_st);
                PF_H_EXPECT(out != nullptr, tag + " forced Hybrid export null");
                PF_H_EXPECT(!hyb_exp_st.hybrid.used_fallback &&
                                hyb_exp_st.hybrid.effective_mode == ExecutionMode::Hybrid,
                            tag + " forced Hybrid export unexpectedly fell back: " +
                                hyb_exp_st.hybrid.fallback_reason);
                PF_H_EXPECT(hyb_exp_st.hybrid.cpu_tiles > 0 && hyb_exp_st.hybrid.gpu_tiles > 0,
                            tag + " forced Hybrid export expected cpu_tiles>0 && gpu_tiles>0, got cpu=" +
                                std::to_string(hyb_exp_st.hybrid.cpu_tiles) + " gpu=" +
                                std::to_string(hyb_exp_st.hybrid.gpu_tiles));
                PF_H_EXPECT(hyb_exp_st.hybrid.cpu_tiles + hyb_exp_st.hybrid.gpu_tiles ==
                                hyb_exp_st.hybrid.total_tiles,
                            tag + " forced Hybrid export tile sum mismatch");
                assert_valid_rgba01_hybrid(*out, tag + " forced Hybrid export");
                hyb_exp_copy = out->clone();
            }
            {
                PortraitSession hs(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
                auto out = hs.render_roi_with_mode(
                    kRoi, *cpu, gpu, host_pool, 128, ExecutionMode::Hybrid, -1.0f, true, &hyb_roi_st);
                PF_H_EXPECT(out != nullptr, tag + " forced Hybrid ROI null");
                PF_H_EXPECT(!hyb_roi_st.hybrid.used_fallback &&
                                hyb_roi_st.hybrid.effective_mode == ExecutionMode::Hybrid,
                            tag + " forced Hybrid ROI fell back: " + hyb_roi_st.hybrid.fallback_reason);
                PF_H_EXPECT(hyb_roi_st.hybrid.cpu_tiles > 0 && hyb_roi_st.hybrid.gpu_tiles > 0,
                            tag + " forced Hybrid ROI expected cpu_tiles>0 && gpu_tiles>0, got cpu=" +
                                std::to_string(hyb_roi_st.hybrid.cpu_tiles) + " gpu=" +
                                std::to_string(hyb_roi_st.hybrid.gpu_tiles));
                hyb_roi_copy = out->clone();
            }
            {
                PortraitSession hs(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
                auto out = hs.render_preview_with_mode(
                    kPrevW, kPrevH, *cpu, gpu, host_pool, 96, ExecutionMode::Hybrid, -1.0f, true, &hyb_prev_st);
                PF_H_EXPECT(out != nullptr, tag + " forced Hybrid preview null");
                PF_H_EXPECT(!hyb_prev_st.hybrid.used_fallback &&
                                hyb_prev_st.hybrid.effective_mode == ExecutionMode::Hybrid,
                            tag + " forced Hybrid preview fell back: " + hyb_prev_st.hybrid.fallback_reason);
                PF_H_EXPECT(hyb_prev_st.hybrid.cpu_tiles > 0 && hyb_prev_st.hybrid.gpu_tiles > 0,
                            tag + " forced Hybrid preview expected cpu_tiles>0 && gpu_tiles>0, got cpu=" +
                                std::to_string(hyb_prev_st.hybrid.cpu_tiles) + " gpu=" +
                                std::to_string(hyb_prev_st.hybrid.gpu_tiles));
                assert_valid_rgba01_hybrid(*out, tag + " forced Hybrid preview");
                hyb_prev_copy = out->clone();
            }

            // 4. Default HYBRID mode (hybrid_min_benefit_ms = 0.0f -> 1.5ms cost-model gate).
            ExecutionStats def_exp_st, def_roi_st, def_prev_st;
            PortraitSession def_sess(base_src->clone(), cfg.specs, true, 4.0f, cfg.with_face_analysis);
            auto def_exp = def_sess.render_export_with_mode(
                *cpu, gpu, host_pool, 128, ExecutionMode::Hybrid, 0.0f, true, &def_exp_st);
            PF_H_EXPECT(def_exp != nullptr && def_exp_st.hybrid.requested_mode == ExecutionMode::Hybrid,
                        tag + " default Hybrid export failed");
            auto def_exp_copy = def_exp->clone();

            auto def_roi = def_sess.render_roi_with_mode(
                kRoi, *cpu, gpu, host_pool, 128, ExecutionMode::Hybrid, 0.0f, true, &def_roi_st);
            PF_H_EXPECT(def_roi != nullptr && def_roi_st.hybrid.requested_mode == ExecutionMode::Hybrid,
                        tag + " default Hybrid ROI failed");
            auto def_roi_copy = def_roi->clone();

            auto def_prev = def_sess.render_preview_with_mode(
                kPrevW, kPrevH, *cpu, gpu, host_pool, 96, ExecutionMode::Hybrid, 0.0f, true, &def_prev_st);
            PF_H_EXPECT(def_prev != nullptr && def_prev_st.hybrid.requested_mode == ExecutionMode::Hybrid,
                        tag + " default Hybrid preview failed");
            auto def_prev_copy = def_prev->clone();

            // Pairwise parity assertions (< 1e-3f max_abs, < 1e-4 rmse) across all modes & render tiers.
            assert_parity_hybrid(*cpu_exp_copy, *gpu_exp_copy, tag + " export CPU vs GPU");
            assert_parity_hybrid(*cpu_exp_copy, *hyb_exp_copy, tag + " export CPU vs Hybrid(forced)");
            assert_parity_hybrid(*gpu_exp_copy, *hyb_exp_copy, tag + " export GPU vs Hybrid(forced)");
            assert_parity_hybrid(*cpu_exp_copy, *def_exp_copy, tag + " export CPU vs Hybrid(default)");
            assert_parity_hybrid(*gpu_exp_copy, *def_exp_copy, tag + " export GPU vs Hybrid(default)");

            assert_parity_hybrid(*cpu_roi_copy, *gpu_roi_copy, tag + " ROI CPU vs GPU", kRoi);
            assert_parity_hybrid(*cpu_roi_copy, *hyb_roi_copy, tag + " ROI CPU vs Hybrid(forced)", kRoi);
            assert_parity_hybrid(*gpu_roi_copy, *hyb_roi_copy, tag + " ROI GPU vs Hybrid(forced)", kRoi);
            assert_parity_hybrid(*cpu_roi_copy, *def_roi_copy, tag + " ROI CPU vs Hybrid(default)", kRoi);
            assert_parity_hybrid(*gpu_roi_copy, *def_roi_copy, tag + " ROI GPU vs Hybrid(default)", kRoi);

            assert_parity_hybrid(*cpu_prev_copy, *gpu_prev_copy, tag + " preview CPU vs GPU");
            assert_parity_hybrid(*cpu_prev_copy, *hyb_prev_copy, tag + " preview CPU vs Hybrid(forced)");
            assert_parity_hybrid(*gpu_prev_copy, *hyb_prev_copy, tag + " preview GPU vs Hybrid(forced)");
            assert_parity_hybrid(*cpu_prev_copy, *def_prev_copy, tag + " preview CPU vs Hybrid(default)");
            assert_parity_hybrid(*gpu_prev_copy, *def_prev_copy, tag + " preview GPU vs Hybrid(default)");
        }
    }
}

void test_hybrid_zero_seam_cross_device_tiling() {
    // Dimensions intentionally non-divisible by 97, 128, and 256.
    constexpr int32_t kW = 777;
    constexpr int32_t kH = 523;
    constexpr float kSigma = 4.5f;

    auto base_src = generate_detectable_synthetic_portrait(kW, kH, 2026);
    const PortraitLandmarks lm = generate_synthetic_landmarks(kW, kH);
    auto cpu = create_cpu_backend(0);
    HostBufferPool host_pool;

    std::unique_ptr<ComputeBackend> vk, ocl;
    const std::vector<ComputeBackend*> gpus = collect_gpu_backends(vk, ocl);

    // Multi-node halo chain: Source -> FrequencySplit -> SkinSmoothing -> FrequencyMerge -> FaceSlim.
    auto build_halo_chain = [&](const ImagePtr& src_img) -> BuiltPipeline {
        BuiltPipeline p;
        p.shared_basis = true;
        p.output_port = "image";
        p.source_id = p.graph.add_node(std::make_shared<SourceNode>("Source", src_img));
        p.split_id = p.graph.add_node(std::make_shared<FrequencySplitNode>("FrequencySplit", kSigma));
        auto skin_node = std::make_shared<SkinSmoothingNode>("SkinSmoothing", 0.65f, 0.60f, 0.72f, 2, kSigma);
        const NodeId skin_id = p.graph.add_node(skin_node);
        p.merge_id = p.graph.add_node(std::make_shared<FrequencyMergeNode>("FrequencyMerge", 1.0f));
        auto slim_node = std::make_shared<FaceSlimNode>("FaceSlim", 0.45f, 0.38f, 0.25f);
        slim_node->set_explicit_landmarks(lm);
        const NodeId slim_id = p.graph.add_node(slim_node);

        PF_H_EXPECT(p.graph.connect(p.source_id, "image", p.split_id, "image"), "connect src->split");
        PF_H_EXPECT(p.graph.connect(p.split_id, "low", skin_id, "low"), "connect split->skin low");
        PF_H_EXPECT(p.graph.connect(p.split_id, "high", skin_id, "high"), "connect split->skin high");
        PF_H_EXPECT(p.graph.connect(skin_id, "low", p.merge_id, "low"), "connect skin->merge low");
        PF_H_EXPECT(p.graph.connect(skin_id, "high", p.merge_id, "high"), "connect skin->merge high");
        PF_H_EXPECT(p.graph.connect(p.merge_id, "image", slim_id, "image"), "connect merge->slim");

        p.effect_ids = {skin_id, slim_id};
        p.output_id = slim_id;
        return p;
    };

    // Single-backend CPU full-frame reference (tile_size = 0).
    auto cpu_pipe = build_halo_chain(base_src->clone());
    ExecuteOptions full_cpu_opts;
    full_cpu_opts.tile_size = 0;
    full_cpu_opts.ensure_host_output = true;
    full_cpu_opts.execution_mode = ExecutionMode::CPU;
    auto cpu_full = cpu_pipe.graph.execute_hybrid(
        cpu_pipe.output_id, cpu_pipe.output_port, *cpu, nullptr, host_pool, full_cpu_opts);
    PF_H_EXPECT(cpu_full != nullptr, "CPU full-frame halo chain output null");
    auto cpu_full_copy = cpu_full->clone();

    const std::vector<int32_t> tile_sizes = {97, 128, 256};

    if (gpus.empty()) {
        for (int32_t ts : tile_sizes) {
            auto pipe = build_halo_chain(base_src->clone());
            ExecuteOptions opts;
            opts.tile_size = ts;
            opts.execution_mode = ExecutionMode::Hybrid;
            opts.hybrid_min_benefit_ms = -1.0f;
            auto out = pipe.graph.execute_hybrid(
                pipe.output_id, pipe.output_port, *cpu, nullptr, host_pool, opts);
            assert_parity_hybrid(*cpu_full_copy, *out, "CPU-only tiling ts=" + std::to_string(ts));
        }
        return;
    }

    for (ComputeBackend* gpu : gpus) {
        auto gpu_pipe = build_halo_chain(base_src->clone());
        ExecuteOptions full_gpu_opts;
        full_gpu_opts.tile_size = 0;
        full_gpu_opts.ensure_host_output = true;
        full_gpu_opts.execution_mode = ExecutionMode::GPU;
        auto gpu_full = gpu_pipe.graph.execute_hybrid(
            gpu_pipe.output_id, gpu_pipe.output_port, *cpu, gpu, host_pool, full_gpu_opts);
        PF_H_EXPECT(gpu_full != nullptr, gpu->name() + " full-frame halo chain output null");
        auto gpu_full_copy = gpu_full->clone();

        for (int32_t ts : tile_sizes) {
            auto hyb_pipe = build_halo_chain(base_src->clone());
            ExecuteOptions hyb_opts;
            hyb_opts.tile_size = ts;
            hyb_opts.ensure_host_output = true;
            hyb_opts.force_full_recompute = true;
            hyb_opts.execution_mode = ExecutionMode::Hybrid;
            hyb_opts.hybrid_min_benefit_ms = -1.0f;

            ExecutionStats st;
            auto hyb_out = hyb_pipe.graph.execute_hybrid(
                hyb_pipe.output_id, hyb_pipe.output_port, *cpu, gpu, host_pool, hyb_opts, &st);
            const std::string tag = gpu->name() + " ts=" + std::to_string(ts);

            PF_H_EXPECT(hyb_out != nullptr, tag + " output null");
            PF_H_EXPECT(!st.hybrid.used_fallback && st.hybrid.effective_mode == ExecutionMode::Hybrid,
                        tag + " fell back unexpectedly: " + st.hybrid.fallback_reason);
            PF_H_EXPECT(st.hybrid.cpu_tiles > 0 && st.hybrid.gpu_tiles > 0,
                        tag + " expected cross-device tiles (cpu>0 && gpu>0), got cpu=" +
                            std::to_string(st.hybrid.cpu_tiles) + " gpu=" +
                            std::to_string(st.hybrid.gpu_tiles));
            PF_H_EXPECT(st.hybrid.cpu_tiles + st.hybrid.gpu_tiles == st.hybrid.total_tiles,
                        tag + " tile sum mismatch");

            assert_valid_rgba01_hybrid(*hyb_out, tag);
            assert_parity_hybrid(*cpu_full_copy, *hyb_out, tag + " vs CPU full-frame");
            assert_parity_hybrid(*gpu_full_copy, *hyb_out, tag + " vs GPU full-frame");

            const float seam_cpu_full = measure_tile_seam_discontinuity(*cpu_full_copy, ts);
            const float seam_gpu_full = measure_tile_seam_discontinuity(*gpu_full_copy, ts);
            const float seam_hybrid = measure_tile_seam_discontinuity(*hyb_out, ts);
            PF_H_EXPECT(std::isfinite(seam_hybrid) && seam_hybrid < 2.5f,
                        tag + " invalid/high seam metric=" + std::to_string(seam_hybrid));
            PF_H_EXPECT(std::fabs(seam_hybrid - seam_gpu_full) < 5e-3f &&
                            std::fabs(seam_hybrid - seam_cpu_full) < 5e-3f,
                        tag + " introduced cross-device seam spike: hybrid=" +
                            std::to_string(seam_hybrid) + " gpu_full=" +
                            std::to_string(seam_gpu_full) + " cpu_full=" +
                            std::to_string(seam_cpu_full));
        }
    }
}

void test_hybrid_dirty_propagation_and_cache_reuse() {
    constexpr int32_t kW = 768;
    constexpr int32_t kH = 512;

    auto base_src = generate_detectable_synthetic_portrait(kW, kH, 123);
    auto cpu = create_cpu_backend(0);
    HostBufferPool host_pool;

    std::unique_ptr<ComputeBackend> vk, ocl;
    const std::vector<ComputeBackend*> gpus = collect_gpu_backends(vk, ocl);
    ComputeBackend* gpu = gpus.empty() ? nullptr : gpus.front();

    ComputeGraph g;
    auto src_node = std::make_shared<SourceNode>("Source", base_src->clone());
    auto fa_node = std::make_shared<FaceAnalysisNode>("FaceAnalysis", true);
    auto split_node = std::make_shared<FrequencySplitNode>("FrequencySplit", 4.0f);
    auto skin_node = std::make_shared<SkinSmoothingNode>("SkinSmoothing", 0.60f, 0.65f, 0.70f, 2, 4.0f);
    auto tex_node = std::make_shared<TextureEnhanceNode>("TextureEnhance", 0.40f, 0.25f, 0.50f, 4.0f);
    auto hyd_node = std::make_shared<HydrationNode>("Hydration", 0.45f, 0.35f, 0.15f, 4.0f);
    auto merge_node = std::make_shared<FrequencyMergeNode>("FrequencyMerge", 1.0f);
    auto bright_node = std::make_shared<BrighteningNode>("Brightening", 0.30f, 0.20f, 0.65f, 0.30f);

    // Parallel sibling branch sharing Source & FrequencySplit.
    auto sib_hyd_node = std::make_shared<HydrationNode>("SiblingHydration", 0.50f, 0.30f, 0.10f, 4.0f);
    auto sib_merge_node = std::make_shared<FrequencyMergeNode>("SiblingMerge", 1.0f);

    const NodeId src_id = g.add_node(src_node);
    const NodeId fa_id = g.add_node(fa_node);
    const NodeId split_id = g.add_node(split_node);
    const NodeId skin_id = g.add_node(skin_node);
    const NodeId tex_id = g.add_node(tex_node);
    const NodeId hyd_id = g.add_node(hyd_node);
    const NodeId merge_id = g.add_node(merge_node);
    const NodeId bright_id = g.add_node(bright_node);
    const NodeId sib_hyd_id = g.add_node(sib_hyd_node);
    const NodeId sib_merge_id = g.add_node(sib_merge_node);

    PF_H_EXPECT(g.connect(src_id, "image", fa_id, "image"), "connect src->fa");
    PF_H_EXPECT(g.connect(src_id, "image", split_id, "image"), "connect src->split");
    PF_H_EXPECT(g.connect(split_id, "low", skin_id, "low"), "connect split->skin low");
    PF_H_EXPECT(g.connect(split_id, "high", skin_id, "high"), "connect split->skin high");
    PF_H_EXPECT(g.connect(skin_id, "low", tex_id, "low"), "connect skin->tex low");
    PF_H_EXPECT(g.connect(skin_id, "high", tex_id, "high"), "connect skin->tex high");
    PF_H_EXPECT(g.connect(tex_id, "low", hyd_id, "low"), "connect tex->hyd low");
    PF_H_EXPECT(g.connect(tex_id, "high", hyd_id, "high"), "connect tex->hyd high");
    PF_H_EXPECT(g.connect(hyd_id, "low", merge_id, "low"), "connect hyd->merge low");
    PF_H_EXPECT(g.connect(hyd_id, "high", merge_id, "high"), "connect hyd->merge high");
    PF_H_EXPECT(g.connect(merge_id, "image", bright_id, "image"), "connect merge->bright");
    PF_H_EXPECT(g.connect(fa_id, "skin_mask", bright_id, "mask"), "connect fa->bright mask");

    PF_H_EXPECT(g.connect(split_id, "low", sib_hyd_id, "low"), "connect split->sib_hyd low");
    PF_H_EXPECT(g.connect(split_id, "high", sib_hyd_id, "high"), "connect split->sib_hyd high");
    PF_H_EXPECT(g.connect(sib_hyd_id, "low", sib_merge_id, "low"), "connect sib_hyd->sib_merge low");
    PF_H_EXPECT(g.connect(sib_hyd_id, "high", sib_merge_id, "high"), "connect sib_hyd->sib_merge high");

    ExecuteOptions opts;
    opts.tile_size = 128;
    opts.ensure_host_output = true;
    opts.force_full_recompute = false;
    opts.execution_mode = ExecutionMode::Hybrid;
    opts.hybrid_min_benefit_ms = -1.0f;

    // 1. Cold Hybrid pass on main branch (8 nodes executed, 0 cached, sibling untouched).
    ExecutionStats cold_st;
    auto cold_out = g.execute_hybrid(bright_id, "image", *cpu, gpu, host_pool, opts, &cold_st);
    PF_H_EXPECT(cold_out != nullptr, "cold Hybrid pass output null");
    PF_H_EXPECT(cold_st.nodes_executed == 8 && cold_st.nodes_cached == 0,
                "cold Hybrid pass expected 8 executed / 0 cached, got exec=" +
                    std::to_string(cold_st.nodes_executed) + " cached=" +
                    std::to_string(cold_st.nodes_cached));
    PF_H_EXPECT(src_node->execution_count() == 1 && fa_node->execution_count() == 1 &&
                    split_node->execution_count() == 1 && skin_node->execution_count() == 1 &&
                    tex_node->execution_count() == 1 && hyd_node->execution_count() == 1 &&
                    merge_node->execution_count() == 1 && bright_node->execution_count() == 1,
                "every main node should execute exactly once on cold pass");
    PF_H_EXPECT(sib_hyd_node->execution_count() == 0 && sib_merge_node->execution_count() == 0,
                "sibling branch should not execute on main cold pass");
    if (gpu != nullptr) {
        PF_H_EXPECT(!cold_st.hybrid.used_fallback &&
                        cold_st.hybrid.effective_mode == ExecutionMode::Hybrid &&
                        cold_st.hybrid.cpu_tiles > 0 && cold_st.hybrid.gpu_tiles > 0,
                    "cold pass expected concurrent Hybrid execution");
    }
    auto cold_copy = cold_out->clone();

    // 2. Warm Hybrid pass: 0 executed, 8 cached, bit-identical output.
    ExecutionStats warm_st;
    auto warm_out = g.execute_hybrid(bright_id, "image", *cpu, gpu, host_pool, opts, &warm_st);
    PF_H_EXPECT(warm_out != nullptr, "warm Hybrid pass output null");
    PF_H_EXPECT(warm_st.nodes_executed == 0 && warm_st.nodes_cached == 8,
                "warm Hybrid pass expected 0 executed / 8 cached, got exec=" +
                    std::to_string(warm_st.nodes_executed) + " cached=" +
                    std::to_string(warm_st.nodes_cached));
    PF_H_EXPECT(compare_images(*cold_copy, *warm_out).max_abs_diff == 0.0f,
                "warm Hybrid pass output must be bit-identical to cold pass");

    // 3. Populate sibling branch cache (must reuse cached Source & FrequencySplit!).
    ExecutionStats sib_cold_st;
    auto sib_out = g.execute_hybrid(sib_merge_id, "image", *cpu, gpu, host_pool, opts, &sib_cold_st);
    PF_H_EXPECT(sib_out != nullptr, "sibling cold Hybrid pass output null");
    PF_H_EXPECT(sib_cold_st.nodes_executed == 2 && sib_cold_st.nodes_cached == 2,
                "sibling cold pass expected 2 executed / 2 cached, got exec=" +
                    std::to_string(sib_cold_st.nodes_executed) + " cached=" +
                    std::to_string(sib_cold_st.nodes_cached));
    PF_H_EXPECT(src_node->execution_count() == 1 && split_node->execution_count() == 1 &&
                    sib_hyd_node->execution_count() == 1 && sib_merge_node->execution_count() == 1,
                "sibling cold pass must keep Source & FrequencySplit cached");
    auto sib_copy = sib_out->clone();

    // 4. Edit tail Brightening.strength: ONLY Brightening executes; all 7 upstream & 2 sibling nodes stay cached!
    PF_H_EXPECT(g.set_param(bright_id, "strength", 0.78f), "set_param Brightening.strength failed");
    PF_H_EXPECT(!g.is_dirty(src_id) && !g.is_dirty(fa_id) && !g.is_dirty(split_id) &&
                    !g.is_dirty(skin_id) && !g.is_dirty(tex_id) && !g.is_dirty(hyd_id) &&
                    !g.is_dirty(merge_id) && !g.is_dirty(sib_hyd_id) && !g.is_dirty(sib_merge_id),
                "upstream and sibling nodes must remain clean after Brightening edit");
    PF_H_EXPECT(g.is_dirty(bright_id), "Brightening must be marked dirty");

    ExecutionStats inc_bright_st;
    auto inc_bright_out = g.execute_hybrid(bright_id, "image", *cpu, gpu, host_pool, opts, &inc_bright_st);
    PF_H_EXPECT(inc_bright_out != nullptr, "incremental Brightening Hybrid pass output null");
    PF_H_EXPECT(inc_bright_st.nodes_executed == 1 && inc_bright_st.nodes_cached == 7,
                "Brightening edit expected 1 executed / 7 cached, got exec=" +
                    std::to_string(inc_bright_st.nodes_executed) + " cached=" +
                    std::to_string(inc_bright_st.nodes_cached));
    PF_H_EXPECT(inc_bright_st.executed_nodes.size() == 1 &&
                    inc_bright_st.executed_nodes[0] == bright_id,
                "only Brightening should appear in executed_nodes");
    PF_H_EXPECT(src_node->execution_count() == 1 && fa_node->execution_count() == 1 &&
                    split_node->execution_count() == 1 && skin_node->execution_count() == 1 &&
                    tex_node->execution_count() == 1 && hyd_node->execution_count() == 1 &&
                    merge_node->execution_count() == 1 && bright_node->execution_count() == 2,
                "upstream execution_count must remain 1 after Brightening edit");
    auto inc_bright_copy = inc_bright_out->clone();
    PF_H_EXPECT(compare_images(*cold_copy, *inc_bright_copy).max_abs_diff > 1e-3f,
                "Brightening edit produced negligible pixel change");

    auto run_fresh_reference = [&](float bright_strength, float hyd_strength) -> ConstImagePtr {
        ComputeGraph ref_g;
        auto r_src = std::make_shared<SourceNode>("Source", base_src->clone());
        auto r_fa = std::make_shared<FaceAnalysisNode>("FaceAnalysis", true);
        auto r_split = std::make_shared<FrequencySplitNode>("FrequencySplit", 4.0f);
        auto r_skin = std::make_shared<SkinSmoothingNode>("SkinSmoothing", 0.60f, 0.65f, 0.70f, 2, 4.0f);
        auto r_tex = std::make_shared<TextureEnhanceNode>("TextureEnhance", 0.40f, 0.25f, 0.50f, 4.0f);
        auto r_hyd = std::make_shared<HydrationNode>("Hydration", hyd_strength, 0.35f, 0.15f, 4.0f);
        auto r_merge = std::make_shared<FrequencyMergeNode>("FrequencyMerge", 1.0f);
        auto r_bright = std::make_shared<BrighteningNode>("Brightening", bright_strength, 0.20f, 0.65f, 0.30f);

        const NodeId id_src = ref_g.add_node(r_src);
        const NodeId id_fa = ref_g.add_node(r_fa);
        const NodeId id_split = ref_g.add_node(r_split);
        const NodeId id_skin = ref_g.add_node(r_skin);
        const NodeId id_tex = ref_g.add_node(r_tex);
        const NodeId id_hyd = ref_g.add_node(r_hyd);
        const NodeId id_merge = ref_g.add_node(r_merge);
        const NodeId id_bright = ref_g.add_node(r_bright);

        ref_g.connect(id_src, "image", id_fa, "image");
        ref_g.connect(id_src, "image", id_split, "image");
        ref_g.connect(id_split, "low", id_skin, "low");
        ref_g.connect(id_split, "high", id_skin, "high");
        ref_g.connect(id_skin, "low", id_tex, "low");
        ref_g.connect(id_skin, "high", id_tex, "high");
        ref_g.connect(id_tex, "low", id_hyd, "low");
        ref_g.connect(id_tex, "high", id_hyd, "high");
        ref_g.connect(id_hyd, "low", id_merge, "low");
        ref_g.connect(id_hyd, "high", id_merge, "high");
        ref_g.connect(id_merge, "image", id_bright, "image");
        ref_g.connect(id_fa, "skin_mask", id_bright, "mask");

        ExecuteOptions ref_opts = opts;
        ref_opts.force_full_recompute = true;
        return ref_g.execute_hybrid(id_bright, "image", *cpu, gpu, host_pool, ref_opts);
    };

    auto fresh_bright = run_fresh_reference(0.78f, 0.45f);
    const auto diff_bright = compare_images(*inc_bright_copy, *fresh_bright);
    PF_H_EXPECT(diff_bright.max_abs_diff < 1e-4f,
                "Brightening incremental Hybrid vs fresh Hybrid max_abs_diff=" +
                    std::to_string(diff_bright.max_abs_diff));

    // 5. Edit Hydration.strength: Source, FaceAnalysis, FrequencySplit, SkinSmoothing, TextureEnhance stay at count 1!
    PF_H_EXPECT(g.set_param(hyd_id, "strength", 0.88f), "set_param Hydration.strength failed");
    PF_H_EXPECT(!g.is_dirty(src_id) && !g.is_dirty(fa_id) && !g.is_dirty(split_id) &&
                    !g.is_dirty(skin_id) && !g.is_dirty(tex_id) &&
                    !g.is_dirty(sib_hyd_id) && !g.is_dirty(sib_merge_id),
                "upstream and sibling nodes must stay clean after Hydration edit");
    PF_H_EXPECT(g.is_dirty(hyd_id) && g.is_dirty(merge_id) && g.is_dirty(bright_id),
                "Hydration, Merge, and Brightening must be dirty");

    ExecutionStats inc_hyd_st;
    auto inc_hyd_out = g.execute_hybrid(bright_id, "image", *cpu, gpu, host_pool, opts, &inc_hyd_st);
    PF_H_EXPECT(inc_hyd_out != nullptr, "incremental Hydration Hybrid pass output null");
    PF_H_EXPECT(inc_hyd_st.nodes_executed == 3 && inc_hyd_st.nodes_cached == 5,
                "Hydration edit expected 3 executed / 5 cached, got exec=" +
                    std::to_string(inc_hyd_st.nodes_executed) + " cached=" +
                    std::to_string(inc_hyd_st.nodes_cached));
    PF_H_EXPECT(src_node->execution_count() == 1 && fa_node->execution_count() == 1 &&
                    split_node->execution_count() == 1 && skin_node->execution_count() == 1 &&
                    tex_node->execution_count() == 1 && sib_hyd_node->execution_count() == 1 &&
                    sib_merge_node->execution_count() == 1,
                "Source, FaceAnalysis, FrequencySplit, SkinSmoothing, TextureEnhance, and Sibling must stay cached");
    PF_H_EXPECT(hyd_node->execution_count() == 2 &&
                    merge_node->execution_count() == 2 &&
                    bright_node->execution_count() == 3,
                "Hydration, Merge, and Brightening execution counts mismatch");
    auto inc_hyd_copy = inc_hyd_out->clone();

    auto fresh_hyd = run_fresh_reference(0.78f, 0.88f);
    const auto diff_hyd = compare_images(*inc_hyd_copy, *fresh_hyd);
    PF_H_EXPECT(diff_hyd.max_abs_diff < 1e-4f,
                "Hydration incremental Hybrid vs fresh Hybrid max_abs_diff=" +
                    std::to_string(diff_hyd.max_abs_diff));

    // 6. Verify sibling branch remains 100% cached after downstream main-branch edits.
    ExecutionStats sib_warm_st;
    auto sib_after = g.execute_hybrid(sib_merge_id, "image", *cpu, gpu, host_pool, opts, &sib_warm_st);
    PF_H_EXPECT(sib_warm_st.nodes_executed == 0 && sib_warm_st.nodes_cached == 4,
                "sibling branch must stay 100% cached after main-branch edits");
    PF_H_EXPECT(compare_images(*sib_copy, *sib_after).max_abs_diff == 0.0f,
                "sibling branch output changed unexpectedly");

    // 7. Finally verify force_full_recompute on g itself matches incremental Hydration output.
    ExecuteOptions full_opts = opts;
    full_opts.force_full_recompute = true;
    auto forced_full = g.execute_hybrid(bright_id, "image", *cpu, gpu, host_pool, full_opts);
    const auto diff_forced = compare_images(*inc_hyd_copy, *forced_full);
    PF_H_EXPECT(diff_forced.max_abs_diff < 1e-4f,
                "Hydration incremental Hybrid vs same-graph force_full_recompute max_abs_diff=" +
                    std::to_string(diff_forced.max_abs_diff));
}

void test_hybrid_threshold_fallback_and_cost_model() {
    auto cpu = create_cpu_backend(0);
    HostBufferPool host_pool;

    std::unique_ptr<ComputeBackend> vk, ocl;
    const std::vector<ComputeBackend*> gpus = collect_gpu_backends(vk, ocl);
    ComputeBackend* gpu = gpus.empty() ? nullptr : gpus.front();

    // 1. Direct HybridCostModel threshold resolution & EMA calibration unit checks.
    {
        PF_H_EXPECT(std::fabs(resolve_hybrid_threshold_ms(0.0f) - 1.5f) < 1e-6f,
                    "0.0f must resolve to default 1.5ms threshold");
        PF_H_EXPECT(std::fabs(resolve_hybrid_threshold_ms(-1.0f) - 0.0f) < 1e-6f,
                    "negative hybrid_min_benefit_ms must resolve to 0.0ms");
        PF_H_EXPECT(std::fabs(resolve_hybrid_threshold_ms(3.25f) - 3.25f) < 1e-6f,
                    "positive hybrid_min_benefit_ms must be preserved");

        HybridCostModel cm;
        PF_H_EXPECT(std::fabs(cm.compute_scale(BackendType::CPU) - 1.0) < 1e-9,
                    "initial CPU compute_scale must be 1.0");
        cm.observe_tile_rate(BackendType::CPU, 0.25, 10.0, 20.0);
        PF_H_EXPECT(cm.observation_count(BackendType::CPU) == 1 &&
                        cm.compute_scale(BackendType::CPU) > 1.0,
                    "observe_tile_rate must update CPU observation count and scale");
        cm.observe_execution(BackendType::Vulkan, 2.0, 1.0, 2.0, 8.0, 2.0, 8.0, 2.0);
        PF_H_EXPECT(cm.observation_count(BackendType::Vulkan) >= 1,
                    "observe_execution must record Vulkan observations");
        cm.reset();
        PF_H_EXPECT(cm.observation_count(BackendType::CPU) == 0 &&
                        std::fabs(cm.compute_scale(BackendType::CPU) - 1.0) < 1e-9,
                    "reset() must clear observations and restore scale=1.0");
    }

    // 2. Explicit ExecutionMode::GPU fails cleanly when GPU ptr is null or unavailable.
    {
        auto small_src = generate_synthetic_portrait(256, 256, 7);
        auto pipe = build_portrait_pipeline(small_src, make_p15_effect_specs(3), true, 4.0f);

        ExecuteOptions gpu_opts;
        gpu_opts.execution_mode = ExecutionMode::GPU;

        bool threw_null = false;
        try {
            pipe.graph.execute_hybrid(pipe.output_id, pipe.output_port, *cpu, nullptr, host_pool, gpu_opts);
        } catch (const std::runtime_error&) {
            threw_null = true;
        }
        PF_H_EXPECT(threw_null, "ExecutionMode::GPU with null GPU pointer must throw std::runtime_error");

        UnavailableMockBackend unavail;
        bool threw_unavail = false;
        try {
            pipe.graph.execute_hybrid(pipe.output_id, pipe.output_port, *cpu, &unavail, host_pool, gpu_opts);
        } catch (const std::runtime_error&) {
            threw_unavail = true;
        }
        PF_H_EXPECT(threw_unavail, "ExecutionMode::GPU with unavailable GPU backend must throw std::runtime_error");

        // Hybrid with null/unavailable GPU must fall back cleanly to CPU.
        ExecuteOptions hyb_opts;
        hyb_opts.execution_mode = ExecutionMode::Hybrid;
        hyb_opts.tile_size = 128;
        ExecutionStats fb_st;
        auto fb_out = pipe.graph.execute_hybrid(
            pipe.output_id, pipe.output_port, *cpu, &unavail, host_pool, hyb_opts, &fb_st);
        PF_H_EXPECT(fb_out != nullptr && fb_st.hybrid.used_fallback &&
                        fb_st.hybrid.effective_mode == ExecutionMode::CPU &&
                        !fb_st.hybrid.fallback_reason.empty(),
                    "Hybrid with unavailable GPU must fall back cleanly to CPU with reason");
    }

    if (gpu == nullptr) {
        std::cout << "  [SKIP] No GPU backend available for hardware fallback/work-queue checks\n";
        return;
    }

    // 3. Small images (256x256 and 512x512) automatically fall back under default threshold.
    for (int32_t dim : {256, 512}) {
        auto small_src = generate_synthetic_portrait(dim, dim, 19);
        auto pipe = build_portrait_pipeline(small_src, make_p15_effect_specs(3), true, 4.0f);

        ExecuteOptions opts;
        opts.tile_size = 128;
        opts.ensure_host_output = true;
        opts.execution_mode = ExecutionMode::Hybrid;
        opts.hybrid_min_benefit_ms = 0.0f;  // default 1.5ms threshold

        ExecutionStats st;
        auto out = pipe.graph.execute_hybrid(
            pipe.output_id, pipe.output_port, *cpu, gpu, host_pool, opts, &st);
        PF_H_EXPECT(out != nullptr, "small image Hybrid fallback output null");
        PF_H_EXPECT(st.hybrid.used_fallback,
                    "small image (" + std::to_string(dim) + "x" + std::to_string(dim) +
                        ") should automatically fall back under default threshold, benefit=" +
                        std::to_string(st.hybrid.predicted_benefit_ms));
        PF_H_EXPECT(!st.hybrid.fallback_reason.empty(), "fallback_reason must be non-empty");
        PF_H_EXPECT(st.hybrid.effective_mode == ExecutionMode::GPU ||
                        st.hybrid.effective_mode == ExecutionMode::CPU,
                    "fallback effective_mode must be single device");
    }

    // 4. Single-tile (tile_size=0) falls back even when threshold is bypassed (-1.0f).
    {
        auto src = generate_synthetic_portrait(512, 512, 23);
        auto pipe = build_portrait_pipeline(src, make_p15_effect_specs(3), true, 4.0f);
        ExecuteOptions opts;
        opts.tile_size = 0;
        opts.ensure_host_output = true;
        opts.execution_mode = ExecutionMode::Hybrid;
        opts.hybrid_min_benefit_ms = -1.0f;

        ExecutionStats st;
        auto out = pipe.graph.execute_hybrid(pipe.output_id, pipe.output_port, *cpu, gpu, host_pool, opts, &st);
        PF_H_EXPECT(out != nullptr && st.hybrid.used_fallback && st.hybrid.total_tiles == 1 &&
                        !st.hybrid.fallback_reason.empty(),
                    "single-tile Hybrid must fall back with valid fallback_reason");
    }

    // 5. ensure_host_output=false falls back to single GPU even on a large image & -1.0f threshold.
    {
        auto large_src = generate_synthetic_portrait(1536, 1024, 31);
        auto pipe = build_portrait_pipeline(large_src, make_p15_effect_specs(3), true, 4.0f);

        ExecuteOptions opts;
        opts.tile_size = 128;
        opts.ensure_host_output = false;
        opts.execution_mode = ExecutionMode::Hybrid;
        opts.hybrid_min_benefit_ms = -1.0f;

        ExecutionStats st;
        auto out = pipe.graph.execute_hybrid(
            pipe.output_id, pipe.output_port, *cpu, gpu, host_pool, opts, &st);
        PF_H_EXPECT(out != nullptr, "ensure_host_output=false Hybrid output null");
        PF_H_EXPECT(st.hybrid.used_fallback && st.hybrid.effective_mode == ExecutionMode::GPU &&
                        !st.hybrid.fallback_reason.empty(),
                    "ensure_host_output=false must fall back to GPU with reason");
    }

    // 6. Dynamic concurrent work queue on large image + asymmetric CPU/GPU speed check.
    {
        auto large_src = generate_synthetic_portrait(1536, 1024, 99);
        const auto heavy_specs = make_p15_effect_specs(6);

        // Throttled 2-thread CPU vs fast GPU so speeds clearly differ.
        auto slow_cpu = create_cpu_backend(2);
        auto pipe = build_portrait_pipeline(large_src->clone(), heavy_specs, true, 4.0f);

        ExecuteOptions opts;
        opts.tile_size = 128;  // 12x8 = 96 tiles
        opts.ensure_host_output = true;
        opts.execution_mode = ExecutionMode::Hybrid;
        opts.hybrid_min_benefit_ms = -1.0f;

        ExecutionStats st;
        auto out = pipe.graph.execute_hybrid(
            pipe.output_id, pipe.output_port, *slow_cpu, gpu, host_pool, opts, &st);
        PF_H_EXPECT(out != nullptr, "large concurrent Hybrid output null");
        PF_H_EXPECT(!st.hybrid.used_fallback && st.hybrid.effective_mode == ExecutionMode::Hybrid,
                    "large concurrent Hybrid fell back: " + st.hybrid.fallback_reason);
        PF_H_EXPECT(st.hybrid.total_tiles == 96,
                    "expected 96 tiles for 1536x1024 @ 128px, got " + std::to_string(st.hybrid.total_tiles));
        PF_H_EXPECT(st.hybrid.cpu_tiles > 0 && st.hybrid.gpu_tiles > 0,
                    "expected both devices to process tiles, got cpu=" +
                        std::to_string(st.hybrid.cpu_tiles) + " gpu=" +
                        std::to_string(st.hybrid.gpu_tiles));
        PF_H_EXPECT(st.hybrid.cpu_tiles + st.hybrid.gpu_tiles == st.hybrid.total_tiles,
                    "cpu_tiles + gpu_tiles must equal total_tiles");
        PF_H_EXPECT(st.hybrid.cpu_tiles != st.hybrid.gpu_tiles,
                    "dynamic work queue should adapt to asymmetric speeds rather than 50/50 split (got " +
                        std::to_string(st.hybrid.cpu_tiles) + "/" +
                        std::to_string(st.hybrid.gpu_tiles) + ")");
        PF_H_EXPECT(st.hybrid.gpu_tiles > st.hybrid.cpu_tiles,
                    "fast GPU should complete majority of tiles vs 2-thread CPU (gpu=" +
                        std::to_string(st.hybrid.gpu_tiles) + " cpu=" +
                        std::to_string(st.hybrid.cpu_tiles) + ")");
        PF_H_EXPECT(st.hybrid.work_queue_pops > 0 && st.hybrid.work_queue_pops < st.hybrid.total_tiles,
                    "GPU contiguous batching should use fewer queue pops than total_tiles");

        // Compare against pure single-GPU reference for correctness on 1536x1024.
        auto ref_pipe = build_portrait_pipeline(large_src->clone(), heavy_specs, true, 4.0f);
        ExecuteOptions ref_opts;
        ref_opts.tile_size = 128;
        ref_opts.ensure_host_output = true;
        ref_opts.execution_mode = ExecutionMode::GPU;
        auto gpu_ref = ref_pipe.graph.execute_hybrid(
            ref_pipe.output_id, ref_pipe.output_port, *slow_cpu, gpu, host_pool, ref_opts);
        assert_parity_hybrid(*gpu_ref, *out, "1536x1024 dynamic Hybrid vs GPU");
    }
}

}  // namespace portraitflow_tests
