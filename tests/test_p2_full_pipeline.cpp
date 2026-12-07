#include "portraitflow/backend.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace portraitflow_tests {

namespace {

using namespace portraitflow;

[[noreturn]] void fail_p2(const char* file, int line, const std::string& msg) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define PF_P2_EXPECT(cond, msg)                                  \
    do {                                                         \
        if (!(cond)) {                                           \
            std::ostringstream _pf_oss;                          \
            _pf_oss << #cond << " | " << msg;                    \
            fail_p2(__FILE__, __LINE__, _pf_oss.str());          \
        }                                                        \
    } while (false)

void assert_valid_rgba01_p2(const ImageBuffer& img, const std::string& label) {
    PF_P2_EXPECT(img.has_host_memory(), label + " missing host memory");
    const float* px = img.host_data();
    const size_t n = img.float_count();
    for (size_t i = 0; i < n; ++i) {
        const float v = px[i];
        PF_P2_EXPECT(std::isfinite(v), label + " has non-finite float at index " + std::to_string(i));
        PF_P2_EXPECT(v >= -1e-4f && v <= 1.0f + 1e-4f,
                     label + " out of [0,1] range: " + std::to_string(v));
    }
}

void assert_parity_p2(const ImageBuffer& a,
                      const ImageBuffer& b,
                      const std::string& label,
                      float max_tol = 1e-3f,
                      double rmse_tol = 1.5e-4) {
    const auto diff = compare_images(a, b);
    PF_P2_EXPECT(diff.max_abs_diff < max_tol && diff.rmse < rmse_tol,
                 label + " parity failed: max_abs=" + std::to_string(diff.max_abs_diff) +
                     " rmse=" + std::to_string(diff.rmse));
}

ImagePtr make_half_plane_mask(int32_t w, int32_t h) {
    auto mask = ImageBuffer::create(w, h);
    float* px = mask->host_data();
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const float m = (x >= w / 2) ? 1.0f : 0.0f;
            float* p = px + (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            p[0] = m;
            p[1] = m;
            p[2] = m;
            p[3] = 1.0f;
        }
    }
    return mask;
}

std::vector<ComputeBackend*> gather_available_backends(
    std::unique_ptr<ComputeBackend>& cpu_out,
    std::unique_ptr<ComputeBackend>& ocl_out,
    std::unique_ptr<ComputeBackend>& vk_out) {
    cpu_out = create_cpu_backend(4);
    ocl_out = create_opencl_backend();
    vk_out = create_vulkan_backend();

    std::vector<ComputeBackend*> list;
    list.push_back(cpu_out.get());
    if (ocl_out && ocl_out->is_available()) {
        list.push_back(ocl_out.get());
    }
    if (vk_out && vk_out->is_available()) {
        list.push_back(vk_out.get());
    }
    return list;
}

}  // namespace

void test_p2_color_ops_and_masks() {
    auto src = generate_synthetic_portrait(192, 144, 42);
    auto mask = make_half_plane_mask(192, 144);
    std::unique_ptr<ComputeBackend> cpu, ocl, vk;
    auto backends = gather_available_backends(cpu, ocl, vk);
    HostBufferPool host_pool;

    ExecuteOptions opts;
    opts.tile_size = 64;
    opts.ensure_host_output = true;

    struct ColorCase {
        EffectKind kind;
        std::string label;
        std::string primary_param;
    };
    const std::vector<ColorCase> cases = {
        {EffectKind::SkinTone, "SkinTone", "warmth"},
        {EffectKind::Whitening, "Whitening", "strength"},
        {EffectKind::Rosiness, "Rosiness", "strength"},
        {EffectKind::Brightening, "Brightening", "strength"},
    };

    for (const auto& cc : cases) {
        // 1. Zero-strength identity check.
        {
            ComputeGraph g;
            auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
            NodeId op_id = kInvalidNodeId;
            if (cc.kind == EffectKind::SkinTone) {
                op_id = g.add_node(std::make_shared<SkinToneNode>("SkinTone", 0.0f, 0.0f, 0.0f, 0.0f, 0.85f));
            } else if (cc.kind == EffectKind::Whitening) {
                op_id = g.add_node(std::make_shared<WhiteningNode>("Whitening", 0.0f, 0.0f, 0.85f));
            } else if (cc.kind == EffectKind::Rosiness) {
                op_id = g.add_node(std::make_shared<RosinessNode>("Rosiness", 0.0f, 0.0f, 0.85f));
            } else {
                op_id = g.add_node(std::make_shared<BrighteningNode>("Brightening", 0.0f, 0.0f, 0.65f, 0.30f));
            }
            g.connect(src_id, "image", op_id, "image");
            auto out_zero = g.execute(op_id, "image", *cpu, host_pool, opts);
            PF_P2_EXPECT(compare_images(*src, *out_zero).max_abs_diff < 1e-5f,
                         cc.label + " zero-param identity failed");
        }

        // 2. Monotonicity across 0.2 -> 0.55 -> 0.9 + Mask gating + 3-backend parity.
        double prev_rmse = -1.0;
        for (float val : {0.20f, 0.55f, 0.90f}) {
            std::vector<ConstImagePtr> backend_outs;
            for (ComputeBackend* b : backends) {
                ComputeGraph g;
                auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
                auto mask_id = g.add_node(std::make_shared<SourceNode>("Mask", mask));
                NodeId op_id = kInvalidNodeId;
                if (cc.kind == EffectKind::SkinTone) {
                    op_id = g.add_node(std::make_shared<SkinToneNode>("SkinTone", 0.02f, val, 0.05f, 0.20f, 0.60f));
                } else if (cc.kind == EffectKind::Whitening) {
                    op_id = g.add_node(std::make_shared<WhiteningNode>("Whitening", val, 0.25f, 0.60f));
                } else if (cc.kind == EffectKind::Rosiness) {
                    op_id = g.add_node(std::make_shared<RosinessNode>("Rosiness", val, 0.35f, 0.60f));
                } else {
                    op_id = g.add_node(std::make_shared<BrighteningNode>("Brightening", val, 0.20f, 0.65f, 0.30f));
                }
                g.connect(src_id, "image", op_id, "image");
                g.connect(mask_id, "image", op_id, "mask");

                auto out = g.execute(op_id, "image", *b, host_pool, opts);
                assert_valid_rgba01_p2(*out, cc.label + " [" + b->name() + "]");

                // Unmasked left region (x < 96) must be strictly untouched!
                const auto left_diff = compare_images(*src, *out, Rect{0, 0, 88, 144});
                PF_P2_EXPECT(left_diff.max_abs_diff < 1e-5f,
                             cc.label + " mask=0 region modified on " + b->name());

                // Masked right region (x >= 104) must show real effect!
                const auto right_diff = compare_images(*src, *out, Rect{104, 0, 88, 144});
                PF_P2_EXPECT(right_diff.rmse > 1e-3,
                             cc.label + " mask=1 region had negligible effect on " + b->name());

                if (b == cpu.get()) {
                    PF_P2_EXPECT(right_diff.rmse > prev_rmse,
                                 cc.label + " monotonicity failed at val=" + std::to_string(val));
                    prev_rmse = right_diff.rmse;
                } else {
                    assert_parity_p2(*backend_outs[0], *out,
                                     cc.label + " CPU vs " + b->name() + " (val=" + std::to_string(val) + ")");
                }
                backend_outs.push_back(out);
            }
        }
    }

    // 3. Incremental recomputation across chained Color DAG.
    {
        ComputeGraph g;
        auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
        auto st_id = g.add_node(std::make_shared<SkinToneNode>("SkinTone", 0.01f, 0.20f, 0.05f, 0.20f, 0.80f));
        auto wh_id = g.add_node(std::make_shared<WhiteningNode>("Whitening", 0.30f, 0.20f, 0.80f));
        auto rs_id = g.add_node(std::make_shared<RosinessNode>("Rosiness", 0.30f, 0.35f, 0.80f));
        auto br_id = g.add_node(std::make_shared<BrighteningNode>("Brightening", 0.25f, 0.20f, 0.65f, 0.30f));

        g.connect(src_id, "image", st_id, "image");
        g.connect(st_id, "image", wh_id, "image");
        g.connect(wh_id, "image", rs_id, "image");
        g.connect(rs_id, "image", br_id, "image");

        auto first = g.execute(br_id, "image", *cpu, host_pool, opts);
        PF_P2_EXPECT(first != nullptr, "Color DAG initial run null");

        g.set_param(br_id, "strength", 0.65f);
        auto inc = g.execute(br_id, "image", *cpu, host_pool, opts);

        PF_P2_EXPECT(g.get_node(st_id)->execution_count() == 1, "SkinTone should stay cached");
        PF_P2_EXPECT(g.get_node(wh_id)->execution_count() == 1, "Whitening should stay cached");
        PF_P2_EXPECT(g.get_node(rs_id)->execution_count() == 1, "Rosiness should stay cached");
        PF_P2_EXPECT(g.get_node(br_id)->execution_count() == 2, "Brightening should re-execute");

        ExecuteOptions full_opts = opts;
        full_opts.force_full_recompute = true;
        auto full = g.execute(br_id, "image", *cpu, host_pool, full_opts);
        PF_P2_EXPECT(compare_images(*inc, *full).max_abs_diff < 1e-6f,
                     "Color DAG incremental vs full recompute mismatch");
    }
}

void test_p2_geometry_warp_tiling_and_backends() {
    auto src = generate_synthetic_portrait(192, 160, 42);
    const PortraitLandmarks lm = generate_synthetic_landmarks(192, 160);
    ConstImagePtr encoded_lm = encode_landmarks_buffer(lm);

    PortraitLandmarks decoded_lm = decode_landmarks_buffer(*encoded_lm);
    PF_P2_EXPECT(decoded_lm.valid && std::fabs(decoded_lm.left_eye.x - lm.left_eye.x) < 1e-5f,
                 "Landmarks encode/decode round-trip mismatch");

    std::unique_ptr<ComputeBackend> cpu, ocl, vk;
    auto backends = gather_available_backends(cpu, ocl, vk);
    HostBufferPool host_pool;

    struct GeomCase {
        EffectKind kind;
        std::string label;
        std::string primary_param;
    };
    const std::vector<GeomCase> cases = {
        {EffectKind::FaceSlim, "FaceSlim", "strength"},
        {EffectKind::FacialFeature, "FacialFeature", "eye_enlarge"},
        {EffectKind::BodySlim, "BodySlim", "waist_slim"},
    };

    for (const auto& gc : cases) {
        // 1. Zero-param identity check.
        {
            ComputeGraph g;
            auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
            auto lm_id = g.add_node(std::make_shared<SourceNode>("Landmarks", encoded_lm));
            NodeId op_id = kInvalidNodeId;
            if (gc.kind == EffectKind::FaceSlim) {
                op_id = g.add_node(std::make_shared<FaceSlimNode>("FaceSlim", 0.0f, 0.0f, 0.0f));
            } else if (gc.kind == EffectKind::FacialFeature) {
                op_id = g.add_node(std::make_shared<FacialFeatureNode>("FacialFeature", 0.0f, 0.0f, 0.0f));
            } else {
                op_id = g.add_node(std::make_shared<BodySlimNode>("BodySlim", 0.0f, 0.0f, 0.0f));
            }
            g.connect(src_id, "image", op_id, "image");
            g.connect(lm_id, "image", op_id, "landmarks");
            ExecuteOptions opts;
            opts.tile_size = 64;
            opts.ensure_host_output = true;
            auto out_zero = g.execute(op_id, "image", *cpu, host_pool, opts);
            PF_P2_EXPECT(compare_images(*src, *out_zero).max_abs_diff < 1e-5f,
                         gc.label + " zero-param identity failed");
        }

        // 2. Monotonicity across 0.2 -> 0.55 -> 0.9.
        double prev_rmse = -1.0;
        for (float val : {0.20f, 0.55f, 0.90f}) {
            ComputeGraph g;
            auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
            auto lm_id = g.add_node(std::make_shared<SourceNode>("Landmarks", encoded_lm));
            NodeId op_id = kInvalidNodeId;
            if (gc.kind == EffectKind::FaceSlim) {
                op_id = g.add_node(std::make_shared<FaceSlimNode>("FaceSlim", val, val * 0.8f, val * 0.6f));
            } else if (gc.kind == EffectKind::FacialFeature) {
                op_id = g.add_node(std::make_shared<FacialFeatureNode>("FacialFeature", val, val * 0.7f, val * 0.6f));
            } else {
                op_id = g.add_node(std::make_shared<BodySlimNode>("BodySlim", val, val * 0.7f, val * 0.5f));
            }
            g.connect(src_id, "image", op_id, "image");
            g.connect(lm_id, "image", op_id, "landmarks");

            ExecuteOptions opts;
            opts.tile_size = 64;
            opts.ensure_host_output = true;
            auto out = g.execute(op_id, "image", *cpu, host_pool, opts);
            assert_valid_rgba01_p2(*out, gc.label + " monotonicity");
            const auto diff = compare_images(*src, *out);
            PF_P2_EXPECT(diff.rmse > 1e-3 && diff.rmse > prev_rmse,
                         gc.label + " non-identity / monotonicity failed at val=" + std::to_string(val));
            prev_rmse = diff.rmse;
        }

        // 3. Tiling zero-seam invariance (untiled=0 vs 64 vs 97) + 3-backend parity.
        ConstImagePtr cpu_untiled;
        for (ComputeBackend* b : backends) {
            auto run_tiled = [&](int32_t ts) -> ConstImagePtr {
                ComputeGraph g;
                auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
                auto lm_id = g.add_node(std::make_shared<SourceNode>("Landmarks", encoded_lm));
                NodeId op_id = kInvalidNodeId;
                if (gc.kind == EffectKind::FaceSlim) {
                    op_id = g.add_node(std::make_shared<FaceSlimNode>("FaceSlim", 0.50f, 0.40f, 0.30f));
                } else if (gc.kind == EffectKind::FacialFeature) {
                    op_id = g.add_node(std::make_shared<FacialFeatureNode>("FacialFeature", 0.45f, 0.40f, 0.35f));
                } else {
                    op_id = g.add_node(std::make_shared<BodySlimNode>("BodySlim", 0.50f, 0.35f, 0.25f));
                }
                g.connect(src_id, "image", op_id, "image");
                g.connect(lm_id, "image", op_id, "landmarks");

                ExecuteOptions opts;
                opts.tile_size = ts;
                opts.ensure_host_output = true;
                return g.execute(op_id, "image", *b, host_pool, opts);
            };

            auto out0 = run_tiled(0);
            auto out64 = run_tiled(64);
            auto out97 = run_tiled(97);

            assert_valid_rgba01_p2(*out0, gc.label + " [" + b->name() + "] ts=0");
            PF_P2_EXPECT(compare_images(*out0, *out64).max_abs_diff < 1e-5f,
                         gc.label + " tiling 64 seam mismatch on " + b->name());
            PF_P2_EXPECT(compare_images(*out0, *out97).max_abs_diff < 1e-5f,
                         gc.label + " tiling 97 seam mismatch on " + b->name());

            if (b == cpu.get()) {
                cpu_untiled = out0;
            } else {
                assert_parity_p2(*cpu_untiled, *out0, gc.label + " CPU vs " + b->name(), 2e-3f, 3e-4);
            }
        }
    }

    // 4. Landmark-driven spatial shift verification (moving landmarks shifts warp field).
    {
        PortraitLandmarks shifted = lm;
        shifted.face.x += 0.12f;
        shifted.left_eye.x += 0.12f;
        shifted.right_eye.x += 0.12f;
        shifted.nose_tip.x += 0.12f;
        shifted.mouth_left.x += 0.12f;
        shifted.mouth_right.x += 0.12f;
        for (auto& pt : shifted.jaw_contour) {
            pt.x += 0.12f;
        }
        ConstImagePtr encoded_shifted = encode_landmarks_buffer(shifted);

        auto run_with_lm = [&](const ConstImagePtr& lm_buf) -> ConstImagePtr {
            ComputeGraph g;
            auto src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
            auto lm_id = g.add_node(std::make_shared<SourceNode>("Landmarks", lm_buf));
            auto fs_id = g.add_node(std::make_shared<FaceSlimNode>("FaceSlim", 0.55f, 0.45f, 0.30f));
            g.connect(src_id, "image", fs_id, "image");
            g.connect(lm_id, "image", fs_id, "landmarks");
            ExecuteOptions opts;
            opts.tile_size = 64;
            opts.ensure_host_output = true;
            return g.execute(fs_id, "image", *cpu, host_pool, opts);
        };

        auto out_orig = run_with_lm(encoded_lm);
        auto out_shift = run_with_lm(encoded_shifted);
        PF_P2_EXPECT(compare_images(*out_orig, *out_shift).rmse > 2e-3,
                     "Shifting input landmarks did not shift FaceSlim warp output");
    }

    // 5. Incremental recompute test in mixed Geometry + Texture + Color pipeline.
    {
        std::vector<EffectSpec> mixed_specs = {
            make_p2_effect_specs(3)[2],  // FaceSlim
            make_p2_effect_specs(3)[0],  // SkinSmoothing
            make_p2_effect_specs(3)[1],  // SkinTone
        };
        auto pipe = build_portrait_pipeline(src, mixed_specs, true, 4.0f, false);
        ExecuteOptions opts;
        opts.tile_size = 64;
        opts.ensure_host_output = true;
        pipe.graph.execute(pipe.output_id, pipe.output_port, *cpu, host_pool, opts);

        // Mutate SkinTone (last in execution order): FaceSlim, Split, SkinSmoothing, Merge MUST NOT re-run.
        pipe.graph.set_param(pipe.effect_ids[2], "warmth", 0.35f);
        auto inc = pipe.graph.execute(pipe.output_id, pipe.output_port, *cpu, host_pool, opts);
        PF_P2_EXPECT(pipe.graph.get_node(pipe.effect_ids[0])->execution_count() == 1,
                     "FaceSlim should stay cached when downstream SkinTone changes");
        PF_P2_EXPECT(pipe.graph.get_node(pipe.effect_ids[1])->execution_count() == 1,
                     "SkinSmoothing should stay cached when downstream SkinTone changes");
        PF_P2_EXPECT(pipe.graph.get_node(pipe.effect_ids[2])->execution_count() == 2,
                     "SkinTone should re-execute on param change");

        ExecuteOptions full_opts = opts;
        full_opts.force_full_recompute = true;
        auto full = pipe.graph.execute(pipe.output_id, pipe.output_port, *cpu, host_pool, full_opts);
        PF_P2_EXPECT(compare_images(*inc, *full).max_abs_diff < 1e-6f,
                     "Mixed P2 pipeline incremental vs full mismatch");
    }
}

void test_p2_operator_fusion_parity() {
    auto src = generate_synthetic_portrait(192, 144, 42);
    std::unique_ptr<ComputeBackend> cpu, ocl, vk;
    auto backends = gather_available_backends(cpu, ocl, vk);
    HostBufferPool host_pool;

    // Chain containing both a fusible Frequency run (2x TextureEnhance + 2x Hydration + Merge = 5 nodes)
    // and a fusible Color run (SkinTone + Whitening + Rosiness + Brightening = 4 nodes).
    std::vector<EffectSpec> specs;
    const auto all_specs = make_p2_effect_specs(10);
    specs.push_back(all_specs[3]);  // TextureEnhance
    specs.push_back(all_specs[5]);  // Hydration
    specs.push_back(all_specs[3]);  // TextureEnhance (#2)
    specs.back().name = "TextureEnhance_2";
    specs.push_back(all_specs[1]);  // SkinTone
    specs.push_back(all_specs[4]);  // Whitening
    specs.push_back(all_specs[8]);  // Rosiness
    specs.push_back(all_specs[6]);  // Brightening

    for (ComputeBackend* b : backends) {
        auto pipe_unfused = build_portrait_pipeline(src, specs, true, 4.0f, false);
        auto pipe_fused = build_portrait_pipeline(src, specs, true, 4.0f, false);

        ExecuteOptions unfused_opts;
        unfused_opts.tile_size = 64;
        unfused_opts.ensure_host_output = true;
        unfused_opts.enable_fusion = false;

        ExecuteOptions fused_opts = unfused_opts;
        fused_opts.enable_fusion = true;

        ExecutionStats unfused_st;
        ExecutionStats fused_st;
        auto out_unfused = pipe_unfused.graph.execute(
            pipe_unfused.output_id, pipe_unfused.output_port, *b, host_pool, unfused_opts, &unfused_st);
        auto out_fused = pipe_fused.graph.execute(
            pipe_fused.output_id, pipe_fused.output_port, *b, host_pool, fused_opts, &fused_st);

        assert_valid_rgba01_p2(*out_fused, "Fused output [" + b->name() + "]");
        PF_P2_EXPECT(fused_st.fused_passes >= 2,
                     "Expected >=2 fused passes (freq + color) on " + b->name() +
                         ", got " + std::to_string(fused_st.fused_passes));
        PF_P2_EXPECT(fused_st.nodes_fused >= 7,
                     "Expected >=7 fused nodes on " + b->name() +
                         ", got " + std::to_string(fused_st.nodes_fused));

        assert_parity_p2(*out_unfused, *out_fused,
                         "Fusion parity [" + b->name() + "]", 5e-4f, 1e-4);

        // Warm pass with enable_fusion=true must hit cache with 0 nodes executed.
        ExecutionStats warm_st;
        auto out_warm = pipe_fused.graph.execute(
            pipe_fused.output_id, pipe_fused.output_port, *b, host_pool, fused_opts, &warm_st);
        PF_P2_EXPECT(warm_st.nodes_executed == 0,
                     "Fused graph warm cache should execute 0 nodes on " + b->name());
        PF_P2_EXPECT(compare_images(*out_fused, *out_warm).max_abs_diff < 1e-6f,
                     "Fused warm cache output mismatch on " + b->name());
    }
}

void test_p2_image_io_and_raw_dng() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "portraitflow_p2_io_tests";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    PF_P2_EXPECT(!ec, "Failed to create temporary I/O test directory: " + tmp_dir.string());

    struct CleanupGuard {
        fs::path dir;
        ~CleanupGuard() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } guard{tmp_dir};

    auto src = generate_synthetic_portrait(96, 72, 42);

    struct FormatCase {
        std::string filename;
        DecodedFormat expected_fmt;
        float max_tol;
        double rmse_tol;
    };
    const std::vector<FormatCase> format_cases = {
        {"test.png", DecodedFormat::PNG, 0.01f, 0.004},
        {"test.bmp", DecodedFormat::BMP, 0.01f, 0.004},
        {"test.tga", DecodedFormat::TGA, 0.01f, 0.004},
        {"test.ppm", DecodedFormat::PPM, 0.01f, 0.004},
        {"test.tif", DecodedFormat::TIFF, 0.01f, 0.004},
        {"test.jpg", DecodedFormat::JPEG, 0.12f, 0.020},
    };

    for (const auto& fc : format_cases) {
        const std::string path = (tmp_dir / fc.filename).string();
        PF_P2_EXPECT(save_image_file(path, *src, ColorSpace::SRGB, {}, 95),
                     "Failed to save " + fc.filename);
        DecodedImage loaded = load_image_file(path, ColorSpace::LinearSRGB);
        PF_P2_EXPECT(loaded.image != nullptr, "Failed to load " + fc.filename);
        PF_P2_EXPECT(loaded.format == fc.expected_fmt, "Unexpected DecodedFormat for " + fc.filename);
        PF_P2_EXPECT(loaded.image->width() == 96 && loaded.image->height() == 72,
                     "Dimension mismatch after round-trip for " + fc.filename);
        assert_parity_p2(*src, *loaded.image, "I/O round-trip " + fc.filename, fc.max_tol, fc.rmse_tol);
    }

    // Synthetic 16-bit Bayer RGGB DNG -> real LibRaw decode verification.
    const std::string dng_path = (tmp_dir / "synthetic_test.dng").string();
    PF_P2_EXPECT(write_synthetic_bayer_dng(dng_path, 128, 96, 42),
                 "write_synthetic_bayer_dng failed");

    DecodedImage raw = load_image_file(dng_path, ColorSpace::LinearSRGB);
    PF_P2_EXPECT(raw.image != nullptr, "LibRaw DNG load returned null image");
    PF_P2_EXPECT(raw.format == DecodedFormat::RAW, "DNG should report DecodedFormat::RAW");
    PF_P2_EXPECT(raw.source_bit_depth == 16,
                 "Expected 16-bit DNG decode, got " + std::to_string(raw.source_bit_depth));
    PF_P2_EXPECT(raw.camera_model.find("PortraitFlow") != std::string::npos,
                 "Unexpected DNG camera model: " + raw.camera_model);
    PF_P2_EXPECT(raw.decoder_backend.find("LibRaw") != std::string::npos,
                 "Expected LibRaw decoder backend, got: " + raw.decoder_backend);
    PF_P2_EXPECT(raw.image->width() == 128 && raw.image->height() == 96,
                 "Unexpected LibRaw DNG decoded dimensions");
    assert_valid_rgba01_p2(*raw.image, "LibRaw DNG decoded output");
}

void test_p2_cnn_face_detection_and_end_to_end() {
    PF_P2_EXPECT(FaceAnalyzer::is_cnn_detector_available(),
                 "CNN face detector (libfacedetection) must be available");

    // 1. Real CNN detection on detectable synthetic portrait (fallback_synthetic = false).
    auto portrait = generate_detectable_synthetic_portrait(384, 384, 42);
    FaceAnalysisResult res = FaceAnalyzer::analyze(*portrait, false);
    PF_P2_EXPECT(res.detected_by_cnn,
                 "CNN detector failed to detect face on detectable synthetic portrait");
    PF_P2_EXPECT(res.landmarks.valid && res.landmarks.detected_by_model,
                 "CNN landmarks should be valid and marked detected_by_model");
    PF_P2_EXPECT(res.landmarks.face.width > 0.15f && res.landmarks.face.height > 0.15f,
                 "Detected face box implausibly small");
    PF_P2_EXPECT(res.landmarks.left_eye.x < res.landmarks.right_eye.x,
                 "Left eye should be left of right eye");
    PF_P2_EXPECT(res.landmarks.left_eye.y < res.landmarks.mouth_left.y,
                 "Eyes should be above mouth");
    PF_P2_EXPECT(res.skin_mask && res.face_mask && res.cheek_mask,
                 "Semantic masks missing from FaceAnalysisResult");

    // Confirm masks are non-empty and properly normalized in [0, 1].
    double skin_sum = 0.0;
    const float* sp = res.skin_mask->host_data();
    const size_t px_count = static_cast<size_t>(384) * 384u;
    for (size_t i = 0; i < px_count; ++i) {
        skin_sum += sp[i * 4u];
    }
    const double skin_cov = skin_sum / static_cast<double>(px_count);
    PF_P2_EXPECT(skin_cov > 0.02 && skin_cov < 0.85,
                 "Skin mask coverage out of plausible range: " + std::to_string(skin_cov));

    // 2. Negative check: uniform blank image must NOT false-trigger CNN detector.
    auto blank = ImageBuffer::create(128, 128);
    std::fill(blank->host_data(), blank->host_data() + blank->float_count(), 0.5f);
    FaceAnalysisResult blank_res = FaceAnalyzer::analyze(*blank, false);
    PF_P2_EXPECT(!blank_res.detected_by_cnn && !blank_res.landmarks.valid,
                 "Uniform blank gray should not detect a face");

    // 3. End-to-end 10-effect P2 PortraitSession with FaceAnalysisNode across all backends.
    std::unique_ptr<ComputeBackend> cpu, ocl, vk;
    auto backends = gather_available_backends(cpu, ocl, vk);
    HostBufferPool host_pool;

    const auto specs10 = make_p2_effect_specs(10);
    ConstImagePtr cpu_out;
    for (ComputeBackend* b : backends) {
        PortraitSession session(portrait, specs10, true, 4.0f, true);
        ExecutionStats st;
        auto out = session.render_export(*b, host_pool, 128, true, &st);
        PF_P2_EXPECT(out != nullptr, "10-effect export null on " + b->name());
        assert_valid_rgba01_p2(*out, "10-effect P2 export [" + b->name() + "]");

        // Incremental tweak on Rosiness (index 8).
        session.set_effect_param(8, "strength", 0.45f);
        ExecutionStats inc_st;
        auto inc_out = session.render_export(*b, host_pool, 128, true, &inc_st);
        PF_P2_EXPECT(inc_st.nodes_executed == 1,
                     "Tweaking tail Rosiness in 10-effect DAG should execute only 1 node on " + b->name() +
                         ", ran " + std::to_string(inc_st.nodes_executed));
        PF_P2_EXPECT(compare_images(*out, *inc_out).rmse > 1e-4,
                     "Rosiness param tweak produced no visible delta");

        if (b == cpu.get()) {
            cpu_out = out;
        } else {
            assert_parity_p2(*cpu_out, *out, "10-effect P2 end-to-end CPU vs " + b->name(), 3e-3f, 4e-4);
        }
    }
}

}  // namespace portraitflow_tests
