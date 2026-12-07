#include "portraitflow/pipeline.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/image_utils.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace portraitflow {

namespace {

std::shared_ptr<Node> create_effect_node(const EffectSpec& spec, float default_split_sigma) {
    const float split_sigma = get_param_float(spec.params, "split_sigma", default_split_sigma);
    switch (spec.kind) {
        case EffectKind::SkinSmoothing: {
            const std::string name = spec.name.empty() ? "SkinSmoothing" : spec.name;
            return std::make_shared<SkinSmoothingNode>(
                name,
                get_param_float(spec.params, "strength", 0.6f),
                get_param_float(spec.params, "detail_preserve", 0.65f),
                get_param_float(spec.params, "skin_protect", 0.7f),
                get_param_int(spec.params, "radius", 2),
                split_sigma);
        }
        case EffectKind::TextureEnhance: {
            const std::string name = spec.name.empty() ? "TextureEnhance" : spec.name;
            return std::make_shared<TextureEnhanceNode>(
                name,
                get_param_float(spec.params, "strength", 0.4f),
                get_param_float(spec.params, "micro_contrast", 0.25f),
                get_param_float(spec.params, "halo_limit", 0.5f),
                split_sigma);
        }
        case EffectKind::Hydration: {
            const std::string name = spec.name.empty() ? "Hydration" : spec.name;
            return std::make_shared<HydrationNode>(
                name,
                get_param_float(spec.params, "strength", 0.45f),
                get_param_float(spec.params, "glow", 0.35f),
                get_param_float(spec.params, "warmth", 0.15f),
                split_sigma);
        }
        case EffectKind::SkinTone: {
            const std::string name = spec.name.empty() ? "SkinTone" : spec.name;
            return std::make_shared<SkinToneNode>(
                name,
                get_param_float(spec.params, "hue_shift", 0.0f),
                get_param_float(spec.params, "warmth", 0.15f),
                get_param_float(spec.params, "saturation", 0.05f),
                get_param_float(spec.params, "evenness", 0.25f),
                get_param_float(spec.params, "skin_protect", 0.85f));
        }
        case EffectKind::Whitening: {
            const std::string name = spec.name.empty() ? "Whitening" : spec.name;
            return std::make_shared<WhiteningNode>(
                name,
                get_param_float(spec.params, "strength", 0.35f),
                get_param_float(spec.params, "deyellow", 0.25f),
                get_param_float(spec.params, "skin_protect", 0.85f));
        }
        case EffectKind::Rosiness: {
            const std::string name = spec.name.empty() ? "Rosiness" : spec.name;
            return std::make_shared<RosinessNode>(
                name,
                get_param_float(spec.params, "strength", 0.30f),
                get_param_float(spec.params, "cheek_focus", 0.40f),
                get_param_float(spec.params, "skin_protect", 0.85f));
        }
        case EffectKind::Brightening: {
            const std::string name = spec.name.empty() ? "Brightening" : spec.name;
            return std::make_shared<BrighteningNode>(
                name,
                get_param_float(spec.params, "strength", 0.30f),
                get_param_float(spec.params, "shadow_lift", 0.20f),
                get_param_float(spec.params, "highlight_protect", 0.65f),
                get_param_float(spec.params, "skin_protect", 0.30f));
        }
        case EffectKind::FaceSlim: {
            const std::string name = spec.name.empty() ? "FaceSlim" : spec.name;
            return std::make_shared<FaceSlimNode>(
                name,
                get_param_float(spec.params, "strength", 0.35f),
                get_param_float(spec.params, "jaw_contour", 0.30f),
                get_param_float(spec.params, "chin_taper", 0.20f));
        }
        case EffectKind::FacialFeature: {
            const std::string name = spec.name.empty() ? "FacialFeature" : spec.name;
            return std::make_shared<FacialFeatureNode>(
                name,
                get_param_float(spec.params, "eye_enlarge", 0.25f),
                get_param_float(spec.params, "nose_slim", 0.25f),
                get_param_float(spec.params, "mouth_smile", 0.20f));
        }
        case EffectKind::BodySlim: {
            const std::string name = spec.name.empty() ? "BodySlim" : spec.name;
            return std::make_shared<BodySlimNode>(
                name,
                get_param_float(spec.params, "waist_slim", 0.30f),
                get_param_float(spec.params, "shoulder_narrow", 0.20f),
                get_param_float(spec.params, "hip_curve", 0.15f));
        }
    }
    return nullptr;
}

NodeId add_configured_effect(ComputeGraph& graph, const EffectSpec& spec, float default_split_sigma) {
    auto effect_node = create_effect_node(spec, default_split_sigma);
    const NodeId effect_id = graph.add_node(std::move(effect_node));
    for (const auto& kv : spec.params) {
        graph.set_param(effect_id, kv.first, kv.second);
    }
    if (!spec.enabled) {
        graph.set_enabled(effect_id, false);
    }
    return effect_id;
}

void connect_face_analysis_hints(ComputeGraph& graph,
                                 NodeId face_analysis_id,
                                 NodeId effect_id,
                                 EffectKind kind) {
    if (face_analysis_id == kInvalidNodeId) {
        return;
    }
    if (is_geometry_effect(kind)) {
        graph.connect(face_analysis_id, "landmarks", effect_id, "landmarks");
    } else if (kind == EffectKind::Rosiness) {
        graph.connect(face_analysis_id, "cheek_mask", effect_id, "mask");
    } else if (kind == EffectKind::SkinTone || kind == EffectKind::Whitening) {
        graph.connect(face_analysis_id, "skin_mask", effect_id, "mask");
    }
}

EffectSpec make_p2_preset_slot(size_t index) {
    EffectSpec spec;
    spec.enabled = true;

    switch (index) {
        case 0:
            spec.kind = EffectKind::SkinSmoothing;
            spec.name = "SkinSmoothing";
            spec.params["strength"] = 0.58f;
            spec.params["detail_preserve"] = 0.68f;
            spec.params["skin_protect"] = 0.72f;
            spec.params["radius"] = static_cast<int32_t>(2);
            break;
        case 1:
            spec.kind = EffectKind::SkinTone;
            spec.name = "SkinTone";
            spec.params["hue_shift"] = 0.02f;
            spec.params["warmth"] = 0.14f;
            spec.params["saturation"] = 0.06f;
            spec.params["evenness"] = 0.25f;
            spec.params["skin_protect"] = 0.85f;
            break;
        case 2:
            spec.kind = EffectKind::FaceSlim;
            spec.name = "FaceSlim";
            spec.params["strength"] = 0.35f;
            spec.params["jaw_contour"] = 0.30f;
            spec.params["chin_taper"] = 0.20f;
            break;
        case 3:
            spec.kind = EffectKind::TextureEnhance;
            spec.name = "TextureEnhance";
            spec.params["strength"] = 0.38f;
            spec.params["micro_contrast"] = 0.22f;
            spec.params["halo_limit"] = 0.50f;
            break;
        case 4:
            spec.kind = EffectKind::Whitening;
            spec.name = "Whitening";
            spec.params["strength"] = 0.32f;
            spec.params["deyellow"] = 0.22f;
            spec.params["skin_protect"] = 0.85f;
            break;
        case 5:
            spec.kind = EffectKind::Hydration;
            spec.name = "Hydration";
            spec.params["strength"] = 0.42f;
            spec.params["glow"] = 0.32f;
            spec.params["warmth"] = 0.12f;
            break;
        case 6:
            spec.kind = EffectKind::Brightening;
            spec.name = "Brightening";
            spec.params["strength"] = 0.26f;
            spec.params["shadow_lift"] = 0.18f;
            spec.params["highlight_protect"] = 0.65f;
            spec.params["skin_protect"] = 0.30f;
            break;
        case 7:
            spec.kind = EffectKind::FacialFeature;
            spec.name = "FacialFeature";
            spec.params["eye_enlarge"] = 0.24f;
            spec.params["nose_slim"] = 0.22f;
            spec.params["mouth_smile"] = 0.18f;
            break;
        case 8:
            spec.kind = EffectKind::Rosiness;
            spec.name = "Rosiness";
            spec.params["strength"] = 0.28f;
            spec.params["cheek_focus"] = 0.40f;
            spec.params["skin_protect"] = 0.85f;
            break;
        case 9:
            spec.kind = EffectKind::BodySlim;
            spec.name = "BodySlim";
            spec.params["waist_slim"] = 0.28f;
            spec.params["shoulder_narrow"] = 0.18f;
            spec.params["hip_curve"] = 0.14f;
            break;
        default: {
            const size_t extra = index - 10u;
            const size_t cycle = (extra / 5u) + 2u;
            const std::string suffix = "_" + std::to_string(cycle);
            const size_t slot = extra % 5u;
            if (slot == 0) {
                spec.kind = EffectKind::TextureEnhance;
                spec.name = "TextureEnhance" + suffix;
                spec.params["strength"] = 0.20f;
                spec.params["micro_contrast"] = 0.12f;
                spec.params["halo_limit"] = 0.60f;
            } else if (slot == 1) {
                spec.kind = EffectKind::Hydration;
                spec.name = "Hydration" + suffix;
                spec.params["strength"] = 0.22f;
                spec.params["glow"] = 0.18f;
                spec.params["warmth"] = 0.05f;
            } else if (slot == 2) {
                spec.kind = EffectKind::Whitening;
                spec.name = "Whitening" + suffix;
                spec.params["strength"] = 0.16f;
                spec.params["deyellow"] = 0.12f;
                spec.params["skin_protect"] = 0.85f;
            } else if (slot == 3) {
                spec.kind = EffectKind::Brightening;
                spec.name = "Brightening" + suffix;
                spec.params["strength"] = 0.14f;
                spec.params["shadow_lift"] = 0.10f;
                spec.params["highlight_protect"] = 0.70f;
                spec.params["skin_protect"] = 0.35f;
            } else {
                spec.kind = EffectKind::FaceSlim;
                spec.name = "FaceSlim" + suffix;
                spec.params["strength"] = 0.16f;
                spec.params["jaw_contour"] = 0.14f;
                spec.params["chin_taper"] = 0.10f;
            }
            break;
        }
    }
    return spec;
}

}  // namespace

std::vector<EffectSpec> make_p15_effect_specs(size_t count) {
    std::vector<EffectSpec> specs;
    specs.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        const size_t cycle = i / 3u;
        const size_t mod = i % 3u;
        const std::string suffix = (cycle == 0) ? "" : ("_" + std::to_string(cycle + 1u));

        EffectSpec spec;
        spec.enabled = true;

        if (mod == 0) {
            spec.kind = EffectKind::SkinSmoothing;
            spec.name = "SkinSmoothing" + suffix;
            if (cycle == 0) {
                spec.params["strength"] = 0.60f;
                spec.params["detail_preserve"] = 0.65f;
                spec.params["skin_protect"] = 0.70f;
                spec.params["radius"] = static_cast<int32_t>(2);
            } else {
                const float decay = static_cast<float>(cycle - 1u) * 0.05f;
                spec.params["strength"] = std::max(0.15f, 0.38f - decay);
                spec.params["detail_preserve"] = 0.72f;
                spec.params["skin_protect"] = 0.75f;
                spec.params["radius"] = static_cast<int32_t>((cycle % 2u == 1u) ? 2 : 1);
            }
        } else if (mod == 1) {
            spec.kind = EffectKind::TextureEnhance;
            spec.name = "TextureEnhance" + suffix;
            if (cycle == 0) {
                spec.params["strength"] = 0.40f;
                spec.params["micro_contrast"] = 0.25f;
                spec.params["halo_limit"] = 0.50f;
            } else {
                const float decay = static_cast<float>(cycle - 1u) * 0.03f;
                spec.params["strength"] = std::max(0.10f, 0.24f - decay);
                spec.params["micro_contrast"] = 0.12f;
                spec.params["halo_limit"] = 0.60f;
            }
        } else {
            spec.kind = EffectKind::Hydration;
            spec.name = "Hydration" + suffix;
            if (cycle == 0) {
                spec.params["strength"] = 0.45f;
                spec.params["glow"] = 0.35f;
                spec.params["warmth"] = 0.15f;
            } else {
                const float decay = static_cast<float>(cycle - 1u) * 0.03f;
                spec.params["strength"] = std::max(0.12f, 0.26f - decay);
                spec.params["glow"] = 0.20f;
                spec.params["warmth"] = (cycle % 2u == 1u) ? 0.06f : -0.04f;
            }
        }

        specs.push_back(std::move(spec));
    }

    return specs;
}

std::vector<EffectSpec> make_p2_effect_specs(size_t count) {
    std::vector<EffectSpec> specs;
    specs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        specs.push_back(make_p2_preset_slot(i));
    }
    return specs;
}

BuiltPipeline build_portrait_pipeline(ConstImagePtr source_image,
                                      const std::vector<EffectSpec>& effects,
                                      bool shared_basis,
                                      float split_sigma,
                                      bool with_face_analysis) {
    BuiltPipeline built;
    built.shared_basis = shared_basis;
    built.output_port = "image";

    auto source_node = std::make_shared<SourceNode>("Source", std::move(source_image));
    built.source_id = built.graph.add_node(std::move(source_node));

    if (with_face_analysis) {
        auto fa_node = std::make_shared<FaceAnalysisNode>("FaceAnalysis", true);
        built.face_analysis_id = built.graph.add_node(std::move(fa_node));
        built.graph.connect(built.source_id, "image", built.face_analysis_id, "image");
    }

    if (effects.empty()) {
        built.output_id = built.source_id;
        return built;
    }

    built.effect_ids.reserve(effects.size());

    if (shared_basis) {
        std::vector<size_t> geom_indices;
        std::vector<size_t> tex_indices;
        std::vector<size_t> color_indices;

        for (size_t i = 0; i < effects.size(); ++i) {
            const NodeId effect_id = add_configured_effect(built.graph, effects[i], split_sigma);
            built.effect_ids.push_back(effect_id);

            if (is_geometry_effect(effects[i].kind)) {
                geom_indices.push_back(i);
            } else if (is_texture_effect(effects[i].kind)) {
                tex_indices.push_back(i);
            } else {
                color_indices.push_back(i);
            }
        }

        NodeId curr_img_node = built.source_id;

        // 1. Geometry warps execute early on full detail.
        for (size_t idx : geom_indices) {
            const NodeId eid = built.effect_ids[idx];
            built.graph.connect(curr_img_node, "image", eid, "image");
            connect_face_analysis_hints(built.graph, built.face_analysis_id, eid, effects[idx].kind);
            curr_img_node = eid;
        }

        // 2. Texture effects share a single FrequencySplit / FrequencyMerge pair.
        if (!tex_indices.empty()) {
            auto split_node = std::make_shared<FrequencySplitNode>("FrequencySplit", split_sigma);
            built.split_id = built.graph.add_node(std::move(split_node));
            built.graph.connect(curr_img_node, "image", built.split_id, "image");

            NodeId prev_band = built.split_id;
            for (size_t idx : tex_indices) {
                const NodeId eid = built.effect_ids[idx];
                built.graph.connect(prev_band, "low", eid, "low");
                built.graph.connect(prev_band, "high", eid, "high");
                prev_band = eid;
            }

            auto merge_node = std::make_shared<FrequencyMergeNode>("FrequencyMerge", 1.0f);
            built.merge_id = built.graph.add_node(std::move(merge_node));
            built.graph.connect(prev_band, "low", built.merge_id, "low");
            built.graph.connect(prev_band, "high", built.merge_id, "high");
            curr_img_node = built.merge_id;
        }

        // 3. Color grading ops follow on the retouched image (with optional semantic masks).
        for (size_t idx : color_indices) {
            const NodeId eid = built.effect_ids[idx];
            built.graph.connect(curr_img_node, "image", eid, "image");
            connect_face_analysis_hints(built.graph, built.face_analysis_id, eid, effects[idx].kind);
            curr_img_node = eid;
        }

        built.output_id = curr_img_node;
    } else {
        NodeId prev_id = built.source_id;
        for (const auto& spec : effects) {
            const NodeId effect_id = add_configured_effect(built.graph, spec, split_sigma);
            built.graph.connect(prev_id, "image", effect_id, "image");
            connect_face_analysis_hints(built.graph, built.face_analysis_id, effect_id, spec.kind);
            built.effect_ids.push_back(effect_id);
            prev_id = effect_id;
        }
        built.output_id = prev_id;
    }

    return built;
}

PortraitSession::PortraitSession(ConstImagePtr full_res_source,
                                 const std::vector<EffectSpec>& effects,
                                 bool shared_basis,
                                 float split_sigma,
                                 bool with_face_analysis)
    : full_source_(std::move(full_res_source)),
      split_sigma_(split_sigma),
      with_face_analysis_(with_face_analysis),
      pipeline_(build_portrait_pipeline(
          full_source_, effects, shared_basis, split_sigma, with_face_analysis)) {}

void PortraitSession::set_full_source(ConstImagePtr source) {
    full_source_ = std::move(source);
    cached_preview_source_.reset();
    cached_preview_w_ = 0;
    cached_preview_h_ = 0;
    using_preview_source_ = false;
    if (auto src_node = std::dynamic_pointer_cast<SourceNode>(pipeline_.graph.get_node(pipeline_.source_id))) {
        src_node->set_image(full_source_);
        pipeline_.graph.invalidate_node(pipeline_.source_id);
    }
}

bool PortraitSession::set_effect_param(size_t effect_index, const std::string& key, ParamValue value) {
    if (effect_index >= pipeline_.effect_ids.size()) {
        return false;
    }
    return pipeline_.graph.set_param(pipeline_.effect_ids[effect_index], key, std::move(value));
}

bool PortraitSession::set_effect_enabled(size_t effect_index, bool enabled) {
    if (effect_index >= pipeline_.effect_ids.size()) {
        return false;
    }
    return pipeline_.graph.set_enabled(pipeline_.effect_ids[effect_index], enabled);
}

void PortraitSession::activate_full_source() {
    if (using_preview_source_) {
        if (auto src_node = std::dynamic_pointer_cast<SourceNode>(pipeline_.graph.get_node(pipeline_.source_id))) {
            src_node->set_image(full_source_);
            pipeline_.graph.invalidate_node(pipeline_.source_id);
        }
        using_preview_source_ = false;
    }
}

void PortraitSession::activate_preview_source(int32_t preview_width, int32_t preview_height) {
    bool source_changed = false;
    if (!cached_preview_source_ || cached_preview_w_ != preview_width || cached_preview_h_ != preview_height) {
        if (preview_width == full_source_->width() && preview_height == full_source_->height()) {
            cached_preview_source_ = full_source_;
        } else {
            cached_preview_source_ = resize_bilinear_cpu(*full_source_, preview_width, preview_height);
        }
        cached_preview_w_ = preview_width;
        cached_preview_h_ = preview_height;
        source_changed = true;
    }

    if (!using_preview_source_ || source_changed) {
        if (auto src_node = std::dynamic_pointer_cast<SourceNode>(pipeline_.graph.get_node(pipeline_.source_id))) {
            src_node->set_image(cached_preview_source_);
            pipeline_.graph.invalidate_node(pipeline_.source_id);
        }
        using_preview_source_ = true;
    }
}

ConstImagePtr PortraitSession::render_export(ComputeBackend& backend, HostBufferPool& host_pool,
                                             int32_t tile_size, bool ensure_host,
                                             ExecutionStats* stats, bool enable_fusion) {
    if (!full_source_) {
        return nullptr;
    }
    activate_full_source();

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = Rect{};
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = ensure_host;
    opts.enable_fusion = enable_fusion;
    return pipeline_.graph.execute(pipeline_.output_id, pipeline_.output_port, backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_roi(const Rect& roi, ComputeBackend& backend, HostBufferPool& host_pool,
                                          int32_t tile_size, bool ensure_host,
                                          ExecutionStats* stats, bool enable_fusion) {
    if (!full_source_) {
        return nullptr;
    }
    activate_full_source();

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = roi;
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = ensure_host;
    opts.enable_fusion = enable_fusion;
    return pipeline_.graph.execute(pipeline_.output_id, pipeline_.output_port, backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_preview(int32_t preview_width, int32_t preview_height,
                                              ComputeBackend& backend, HostBufferPool& host_pool,
                                              int32_t tile_size, bool ensure_host,
                                              ExecutionStats* stats, bool enable_fusion) {
    if (!full_source_ || preview_width <= 0 || preview_height <= 0) {
        return nullptr;
    }
    activate_preview_source(preview_width, preview_height);

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = Rect{};
    opts.resolution_scale =
        static_cast<float>(preview_width) / static_cast<float>(std::max<int32_t>(1, full_source_->width()));
    opts.ensure_host_output = ensure_host;
    opts.enable_fusion = enable_fusion;
    return pipeline_.graph.execute(pipeline_.output_id, pipeline_.output_port, backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_export_with_mode(ComputeBackend& cpu_backend,
                                                       ComputeBackend* gpu_backend,
                                                       HostBufferPool& host_pool,
                                                       int32_t tile_size,
                                                       ExecutionMode mode,
                                                       float hybrid_min_benefit_ms,
                                                       bool ensure_host,
                                                       ExecutionStats* stats,
                                                       bool enable_fusion) {
    if (!full_source_) {
        return nullptr;
    }
    activate_full_source();

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = Rect{};
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = ensure_host;
    opts.enable_fusion = enable_fusion;
    opts.execution_mode = mode;
    opts.hybrid_min_benefit_ms = hybrid_min_benefit_ms;
    return pipeline_.graph.execute_hybrid(
        pipeline_.output_id, pipeline_.output_port, cpu_backend, gpu_backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_roi_with_mode(const Rect& roi,
                                                    ComputeBackend& cpu_backend,
                                                    ComputeBackend* gpu_backend,
                                                    HostBufferPool& host_pool,
                                                    int32_t tile_size,
                                                    ExecutionMode mode,
                                                    float hybrid_min_benefit_ms,
                                                    bool ensure_host,
                                                    ExecutionStats* stats,
                                                    bool enable_fusion) {
    if (!full_source_) {
        return nullptr;
    }
    activate_full_source();

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = roi;
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = ensure_host;
    opts.enable_fusion = enable_fusion;
    opts.execution_mode = mode;
    opts.hybrid_min_benefit_ms = hybrid_min_benefit_ms;
    return pipeline_.graph.execute_hybrid(
        pipeline_.output_id, pipeline_.output_port, cpu_backend, gpu_backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_preview_with_mode(int32_t preview_width,
                                                        int32_t preview_height,
                                                        ComputeBackend& cpu_backend,
                                                        ComputeBackend* gpu_backend,
                                                        HostBufferPool& host_pool,
                                                        int32_t tile_size,
                                                        ExecutionMode mode,
                                                        float hybrid_min_benefit_ms,
                                                        bool ensure_host,
                                                        ExecutionStats* stats,
                                                        bool enable_fusion) {
    if (!full_source_ || preview_width <= 0 || preview_height <= 0) {
        return nullptr;
    }
    activate_preview_source(preview_width, preview_height);

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = Rect{};
    opts.resolution_scale =
        static_cast<float>(preview_width) / static_cast<float>(std::max<int32_t>(1, full_source_->width()));
    opts.ensure_host_output = ensure_host;
    opts.enable_fusion = enable_fusion;
    opts.execution_mode = mode;
    opts.hybrid_min_benefit_ms = hybrid_min_benefit_ms;
    return pipeline_.graph.execute_hybrid(
        pipeline_.output_id, pipeline_.output_port, cpu_backend, gpu_backend, host_pool, opts, stats);
}

}  // namespace portraitflow
