#include "portraitflow/pipeline.hpp"
#include "portraitflow/image_utils.hpp"

#include <algorithm>
#include <memory>
#include <string>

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
    }
    return nullptr;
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

BuiltPipeline build_portrait_pipeline(ConstImagePtr source_image,
                                      const std::vector<EffectSpec>& effects,
                                      bool shared_basis,
                                      float split_sigma) {
    BuiltPipeline built;
    built.shared_basis = shared_basis;
    built.output_port = "image";

    auto source_node = std::make_shared<SourceNode>("Source", std::move(source_image));
    built.source_id = built.graph.add_node(source_node);

    if (effects.empty()) {
        built.output_id = built.source_id;
        return built;
    }

    built.effect_ids.reserve(effects.size());

    if (shared_basis) {
        auto split_node = std::make_shared<FrequencySplitNode>("FrequencySplit", split_sigma);
        built.split_id = built.graph.add_node(split_node);
        built.graph.connect(built.source_id, "image", built.split_id, "image");

        NodeId prev_id = built.split_id;
        for (const auto& spec : effects) {
            auto effect_node = create_effect_node(spec, split_sigma);
            const NodeId effect_id = built.graph.add_node(effect_node);
            for (const auto& kv : spec.params) {
                built.graph.set_param(effect_id, kv.first, kv.second);
            }
            if (!spec.enabled) {
                built.graph.set_enabled(effect_id, false);
            }
            built.graph.connect(prev_id, "low", effect_id, "low");
            built.graph.connect(prev_id, "high", effect_id, "high");
            built.effect_ids.push_back(effect_id);
            prev_id = effect_id;
        }

        auto merge_node = std::make_shared<FrequencyMergeNode>("FrequencyMerge", 1.0f);
        built.merge_id = built.graph.add_node(merge_node);
        built.graph.connect(prev_id, "low", built.merge_id, "low");
        built.graph.connect(prev_id, "high", built.merge_id, "high");
        built.output_id = built.merge_id;
    } else {
        NodeId prev_id = built.source_id;
        for (const auto& spec : effects) {
            auto effect_node = create_effect_node(spec, split_sigma);
            const NodeId effect_id = built.graph.add_node(effect_node);
            for (const auto& kv : spec.params) {
                built.graph.set_param(effect_id, kv.first, kv.second);
            }
            if (!spec.enabled) {
                built.graph.set_enabled(effect_id, false);
            }
            built.graph.connect(prev_id, "image", effect_id, "image");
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
                                 float split_sigma)
    : full_source_(std::move(full_res_source)),
      pipeline_(build_portrait_pipeline(full_source_, effects, shared_basis, split_sigma)) {}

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

ConstImagePtr PortraitSession::render_export(ComputeBackend& backend, HostBufferPool& host_pool,
                                             int32_t tile_size, bool ensure_host,
                                             ExecutionStats* stats) {
    if (!full_source_) {
        return nullptr;
    }
    if (using_preview_source_) {
        if (auto src_node = std::dynamic_pointer_cast<SourceNode>(pipeline_.graph.get_node(pipeline_.source_id))) {
            src_node->set_image(full_source_);
            pipeline_.graph.invalidate_node(pipeline_.source_id);
        }
        using_preview_source_ = false;
    }

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = Rect{};
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = ensure_host;
    return pipeline_.graph.execute(pipeline_.output_id, pipeline_.output_port, backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_roi(const Rect& roi, ComputeBackend& backend, HostBufferPool& host_pool,
                                          int32_t tile_size, bool ensure_host,
                                          ExecutionStats* stats) {
    if (!full_source_) {
        return nullptr;
    }
    if (using_preview_source_) {
        if (auto src_node = std::dynamic_pointer_cast<SourceNode>(pipeline_.graph.get_node(pipeline_.source_id))) {
            src_node->set_image(full_source_);
            pipeline_.graph.invalidate_node(pipeline_.source_id);
        }
        using_preview_source_ = false;
    }

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = roi;
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = ensure_host;
    return pipeline_.graph.execute(pipeline_.output_id, pipeline_.output_port, backend, host_pool, opts, stats);
}

ConstImagePtr PortraitSession::render_preview(int32_t preview_width, int32_t preview_height,
                                              ComputeBackend& backend, HostBufferPool& host_pool,
                                              int32_t tile_size, bool ensure_host,
                                              ExecutionStats* stats) {
    if (!full_source_ || preview_width <= 0 || preview_height <= 0) {
        return nullptr;
    }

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

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.roi = Rect{};
    opts.resolution_scale =
        static_cast<float>(preview_width) / static_cast<float>(std::max<int32_t>(1, full_source_->width()));
    opts.ensure_host_output = ensure_host;
    return pipeline_.graph.execute(pipeline_.output_id, pipeline_.output_port, backend, host_pool, opts, stats);
}

}  // namespace portraitflow
