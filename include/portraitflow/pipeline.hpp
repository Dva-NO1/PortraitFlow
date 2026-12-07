#pragma once

#include "portraitflow/backend.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/operators.hpp"

#include <memory>
#include <string>
#include <vector>

namespace portraitflow {

enum class EffectKind {
    SkinSmoothing = 0,
    TextureEnhance = 1,
    Hydration = 2
};

struct EffectSpec {
    EffectKind kind = EffectKind::SkinSmoothing;
    std::string name;
    ParamMap params;
    bool enabled = true;
};

struct BuiltPipeline {
    ComputeGraph graph;
    NodeId source_id = kInvalidNodeId;
    NodeId split_id = kInvalidNodeId;  // kInvalidNodeId in unshared mode or 0-effect graph
    NodeId merge_id = kInvalidNodeId;  // kInvalidNodeId in unshared mode or 0-effect graph
    NodeId output_id = kInvalidNodeId;
    std::string output_port = "image";
    std::vector<NodeId> effect_ids;
    bool shared_basis = true;
};

// Builds a unified PortraitFlow DAG for the given list of effects.
// shared_basis=true:  Source -> FrequencySplit -> Effect_1(L,H) -> ... -> Effect_N(L,H) -> FrequencyMerge
// shared_basis=false: Source -> Effect_1(image) -> ... -> Effect_N(image)  (each runs its own split+merge)
BuiltPipeline build_portrait_pipeline(ConstImagePtr source_image,
                                      const std::vector<EffectSpec>& effects,
                                      bool shared_basis = true,
                                      float split_sigma = 4.0f);

// Standard 3-effect P1.5 preset (SkinSmoothing + TextureEnhance + Hydration).
std::vector<EffectSpec> make_p15_effect_specs(size_t count);

// High-level session sharing one unified graph & algorithm semantics across preview, ROI, and full export.
class PortraitSession {
public:
    PortraitSession(ConstImagePtr full_res_source,
                    const std::vector<EffectSpec>& effects,
                    bool shared_basis = true,
                    float split_sigma = 4.0f);

    ComputeGraph& graph() { return pipeline_.graph; }
    const ComputeGraph& graph() const { return pipeline_.graph; }
    const BuiltPipeline& pipeline() const { return pipeline_; }

    // Mutate parameters or toggle effects non-destructively (source image is never modified).
    bool set_effect_param(size_t effect_index, const std::string& key, ParamValue value);
    bool set_effect_enabled(size_t effect_index, bool enabled);

    // Renders at full resolution through the unified graph.
    ConstImagePtr render_export(ComputeBackend& backend, HostBufferPool& host_pool,
                                int32_t tile_size = 256, bool ensure_host = true,
                                ExecutionStats* stats = nullptr);

    // Renders a 100% original-pixel ROI crop (only tiles intersecting ROI are computed).
    ConstImagePtr render_roi(const Rect& roi, ComputeBackend& backend, HostBufferPool& host_pool,
                             int32_t tile_size = 256, bool ensure_host = true,
                             ExecutionStats* stats = nullptr);

    // Renders a downscaled preview using the EXACT same graph and scaled spatial parameters.
    ConstImagePtr render_preview(int32_t preview_width, int32_t preview_height,
                                 ComputeBackend& backend, HostBufferPool& host_pool,
                                 int32_t tile_size = 256, bool ensure_host = true,
                                 ExecutionStats* stats = nullptr);

private:
    ConstImagePtr full_source_;
    ConstImagePtr cached_preview_source_;
    int32_t cached_preview_w_ = 0;
    int32_t cached_preview_h_ = 0;
    bool using_preview_source_ = false;
    BuiltPipeline pipeline_;
};

}  // namespace portraitflow
