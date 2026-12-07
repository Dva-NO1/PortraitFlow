#pragma once

#include "portraitflow/backend.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/operators.hpp"

#include <memory>
#include <string>
#include <vector>

namespace portraitflow {

enum class EffectKind {
    // Texture group (P1.5)
    SkinSmoothing = 0,
    TextureEnhance = 1,
    Hydration = 2,
    // Color group (P2)
    SkinTone = 3,
    Whitening = 4,
    Rosiness = 5,
    Brightening = 6,
    // Geometry group (P2)
    FaceSlim = 7,
    FacialFeature = 8,
    BodySlim = 9
};

inline bool is_texture_effect(EffectKind k) {
    return k == EffectKind::SkinSmoothing || k == EffectKind::TextureEnhance || k == EffectKind::Hydration;
}

inline bool is_color_effect(EffectKind k) {
    return k == EffectKind::SkinTone || k == EffectKind::Whitening ||
           k == EffectKind::Rosiness || k == EffectKind::Brightening;
}

inline bool is_geometry_effect(EffectKind k) {
    return k == EffectKind::FaceSlim || k == EffectKind::FacialFeature || k == EffectKind::BodySlim;
}

struct EffectSpec {
    EffectKind kind = EffectKind::SkinSmoothing;
    std::string name;
    ParamMap params;
    bool enabled = true;
};

struct BuiltPipeline {
    ComputeGraph graph;
    NodeId source_id = kInvalidNodeId;
    NodeId face_analysis_id = kInvalidNodeId;
    NodeId split_id = kInvalidNodeId;  // kInvalidNodeId in unshared mode or when no texture effects
    NodeId merge_id = kInvalidNodeId;  // kInvalidNodeId in unshared mode or when no texture effects
    NodeId output_id = kInvalidNodeId;
    std::string output_port = "image";
    std::vector<NodeId> effect_ids;
    bool shared_basis = true;
};

// Builds a unified PortraitFlow DAG for any combination of Texture, Color, and Geometry effects.
// shared_basis=true shares a single FrequencySplit/Merge across texture effects and optionally connects
// FaceAnalysisNode semantic masks & landmarks to Color/Geometry effects.
BuiltPipeline build_portrait_pipeline(ConstImagePtr source_image,
                                      const std::vector<EffectSpec>& effects,
                                      bool shared_basis = true,
                                      float split_sigma = 4.0f,
                                      bool with_face_analysis = false);

// Standard 3-effect P1.5 preset (SkinSmoothing + TextureEnhance + Hydration, cycling for >3).
std::vector<EffectSpec> make_p15_effect_specs(size_t count);

// Diverse P2 preset drawing distinct operators across Texture + Color + Geometry (up to 10 distinct +
// parameterized extra passes for 15-effect scaling).
std::vector<EffectSpec> make_p2_effect_specs(size_t count);

// High-level session sharing one unified graph & algorithm semantics across preview, ROI, and full export.
class PortraitSession {
public:
    PortraitSession(ConstImagePtr full_res_source,
                    const std::vector<EffectSpec>& effects,
                    bool shared_basis = true,
                    float split_sigma = 4.0f,
                    bool with_face_analysis = false);

    ComputeGraph& graph() { return pipeline_.graph; }
    const ComputeGraph& graph() const { return pipeline_.graph; }
    const BuiltPipeline& pipeline() const { return pipeline_; }

    ConstImagePtr full_source() const { return full_source_; }
    void set_full_source(ConstImagePtr source);
    float split_sigma() const { return split_sigma_; }
    bool with_face_analysis() const { return with_face_analysis_; }
    ColorSpace working_color_space() const { return working_color_space_; }
    ColorSpace export_color_space() const { return export_color_space_; }
    void set_export_color_space(ColorSpace cs) { export_color_space_ = cs; }

    // Mutate parameters or toggle effects non-destructively (source image is never modified).
    bool set_effect_param(size_t effect_index, const std::string& key, ParamValue value);
    bool set_effect_enabled(size_t effect_index, bool enabled);

    ConstImagePtr render_export(ComputeBackend& backend, HostBufferPool& host_pool,
                                int32_t tile_size = 256, bool ensure_host = true,
                                ExecutionStats* stats = nullptr, bool enable_fusion = false);

    ConstImagePtr render_roi(const Rect& roi, ComputeBackend& backend, HostBufferPool& host_pool,
                             int32_t tile_size = 256, bool ensure_host = true,
                             ExecutionStats* stats = nullptr, bool enable_fusion = false);

    ConstImagePtr render_preview(int32_t preview_width, int32_t preview_height,
                                 ComputeBackend& backend, HostBufferPool& host_pool,
                                 int32_t tile_size = 256, bool ensure_host = true,
                                 ExecutionStats* stats = nullptr, bool enable_fusion = false);

    ConstImagePtr render_export_with_mode(ComputeBackend& cpu_backend,
                                          ComputeBackend* gpu_backend,
                                          HostBufferPool& host_pool,
                                          int32_t tile_size = 256,
                                          ExecutionMode mode = ExecutionMode::Auto,
                                          float hybrid_min_benefit_ms = 0.0f,
                                          bool ensure_host = true,
                                          ExecutionStats* stats = nullptr,
                                          bool enable_fusion = false);

    ConstImagePtr render_roi_with_mode(const Rect& roi,
                                       ComputeBackend& cpu_backend,
                                       ComputeBackend* gpu_backend,
                                       HostBufferPool& host_pool,
                                       int32_t tile_size = 256,
                                       ExecutionMode mode = ExecutionMode::Auto,
                                       float hybrid_min_benefit_ms = 0.0f,
                                       bool ensure_host = true,
                                       ExecutionStats* stats = nullptr,
                                       bool enable_fusion = false);

    ConstImagePtr render_preview_with_mode(int32_t preview_width,
                                           int32_t preview_height,
                                           ComputeBackend& cpu_backend,
                                           ComputeBackend* gpu_backend,
                                           HostBufferPool& host_pool,
                                           int32_t tile_size = 256,
                                           ExecutionMode mode = ExecutionMode::Auto,
                                           float hybrid_min_benefit_ms = 0.0f,
                                           bool ensure_host = true,
                                           ExecutionStats* stats = nullptr,
                                           bool enable_fusion = false);

private:
    void activate_full_source();
    void activate_preview_source(int32_t preview_width, int32_t preview_height);
    ConstImagePtr full_source_;
    ConstImagePtr cached_preview_source_;
    int32_t cached_preview_w_ = 0;
    int32_t cached_preview_h_ = 0;
    bool using_preview_source_ = false;
    float split_sigma_ = 4.0f;
    bool with_face_analysis_ = false;
    ColorSpace working_color_space_ = ColorSpace::LinearSRGB;
    ColorSpace export_color_space_ = ColorSpace::SRGB;
    BuiltPipeline pipeline_;
};

}  // namespace portraitflow
