#include "portraitflow/operators.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace portraitflow {

SourceNode::SourceNode(std::string name, ConstImagePtr image)
    : Node(std::move(name), "Source"), image_(std::move(image)) {}

void SourceNode::execute(const NodeExecutionContext& ctx) {
    if (!image_) {
        throw std::runtime_error("SourceNode '" + name_ + "': source image is null");
    }
    ctx.outputs["image"] = image_;
}

FrequencySplitNode::FrequencySplitNode(std::string name, float sigma)
    : Node(std::move(name), "FrequencySplit") {
    params_["sigma"] = sigma;
    params_["radius"] = int32_t{0};
}

int32_t FrequencySplitNode::halo_radius(float resolution_scale) const {
    if (!is_enabled()) return 0;
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const float sigma = std::max(0.0f, get_param_float(params_, "sigma", 4.0f)) * scale;
    const int32_t base_r = get_param_int(params_, "radius", 0);
    const int32_t scaled_r =
        base_r > 0
            ? std::max<int32_t>(1, static_cast<int32_t>(std::lround(static_cast<float>(base_r) * scale)))
            : 0;
    return std::min<int32_t>(48, resolve_gaussian_radius(sigma, scaled_r));
}

void FrequencySplitNode::execute(const NodeExecutionContext& ctx) {
    ConstImagePtr src = ctx.get_input("image");
    if (!src) {
        throw std::runtime_error("FrequencySplitNode '" + name_ + "': missing 'image' input");
    }

    const float scale = ctx.resolution_scale > 0.0f ? ctx.resolution_scale : 1.0f;
    const float sigma = std::max(0.0f, get_param_float(params_, "sigma", 4.0f)) * scale;
    const int32_t base_r = get_param_int(params_, "radius", 0);
    const int32_t scaled_r =
        base_r > 0
            ? std::max<int32_t>(1, static_cast<int32_t>(std::lround(static_cast<float>(base_r) * scale)))
            : 0;
    const int32_t radius = std::min<int32_t>(48, resolve_gaussian_radius(sigma, scaled_r));

    FrequencySplitParams params;
    params.sigma = sigma;
    params.radius = radius;

    ImagePtr out_low = ctx.allocate_output(src->width(), src->height());
    ImagePtr out_high = ctx.allocate_output(src->width(), src->height());
    ctx.backend.frequency_split(*src, *out_low, *out_high, params, ctx.tile_size, ctx.roi);

    ctx.outputs["low"] = std::move(out_low);
    ctx.outputs["high"] = std::move(out_high);
}

}  // namespace portraitflow
