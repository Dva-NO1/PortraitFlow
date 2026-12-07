#include "portraitflow/operators.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace portraitflow {
namespace {

int32_t resolve_bilateral_radius(int32_t base_radius, float resolution_scale) {
    if (base_radius <= 0) return 0;
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const int32_t scaled = static_cast<int32_t>(std::lround(static_cast<float>(base_radius) * scale));
    return std::clamp<int32_t>(scaled, 1, 6);
}

}  // namespace

SkinSmoothingNode::SkinSmoothingNode(std::string name,
                                     float strength,
                                     float detail_preserve,
                                     float skin_protect,
                                     int32_t radius,
                                     float split_sigma)
    : Node(std::move(name), "SkinSmoothing") {
    params_["strength"] = strength;
    params_["detail_preserve"] = detail_preserve;
    params_["skin_protect"] = skin_protect;
    params_["radius"] = radius;
    params_["range_sigma"] = 0.08f;
    params_["split_sigma"] = split_sigma;
}

int32_t SkinSmoothingNode::halo_radius(float resolution_scale) const {
    if (!is_enabled()) return 0;
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const int32_t bilat_r = resolve_bilateral_radius(get_param_int(params_, "radius", 2), scale);
    const float split_sigma = std::max(0.0f, get_param_float(params_, "split_sigma", 4.0f)) * scale;
    const int32_t split_r = std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));
    return bilat_r + split_r;
}

void SkinSmoothingNode::bypass(const NodeExecutionContext& ctx) const {
    ConstImagePtr in_low = ctx.get_input("low");
    ConstImagePtr in_high = ctx.get_input("high");
    if (in_low && in_high) {
        ctx.outputs["low"] = std::move(in_low);
        ctx.outputs["high"] = std::move(in_high);
        return;
    }
    ConstImagePtr in_img = ctx.get_input("image");
    if (in_img) {
        ctx.outputs["image"] = std::move(in_img);
    }
}

void SkinSmoothingNode::execute(const NodeExecutionContext& ctx) {
    const float scale = ctx.resolution_scale > 0.0f ? ctx.resolution_scale : 1.0f;
    const int32_t bilat_r = resolve_bilateral_radius(get_param_int(params_, "radius", 2), scale);

    SkinSmoothingParams params;
    params.strength = get_param_float(params_, "strength", 0.6f);
    params.detail_preserve = get_param_float(params_, "detail_preserve", 0.65f);
    params.skin_protect = get_param_float(params_, "skin_protect", 0.7f);
    params.radius = bilat_r;
    params.range_sigma = get_param_float(params_, "range_sigma", 0.08f);

    // Shared frequency mode: operates directly on shared low/high bands.
    ConstImagePtr in_low = ctx.get_input("low");
    ConstImagePtr in_high = ctx.get_input("high");
    if (in_low && in_high) {
        if (in_low->width() != in_high->width() || in_low->height() != in_high->height()) {
            throw std::runtime_error("SkinSmoothingNode '" + name_ + "': low/high dimensions mismatch");
        }
        ImagePtr out_low = ctx.allocate_output(in_low->width(), in_low->height());
        ImagePtr out_high = ctx.allocate_output(in_low->width(), in_low->height());
        ctx.backend.skin_smoothing(*in_low, *in_high, *out_low, *out_high, params, ctx.tile_size, ctx.roi);
        ctx.outputs["low"] = std::move(out_low);
        ctx.outputs["high"] = std::move(out_high);
        return;
    }

    // Standalone image mode: runs internal frequency split -> smoothing -> merge.
    ConstImagePtr in_img = ctx.get_input("image");
    if (!in_img) {
        throw std::runtime_error("SkinSmoothingNode '" + name_ + "': missing ('low','high') or 'image' input");
    }

    const int32_t W = in_img->width();
    const int32_t H = in_img->height();
    const float split_sigma = std::max(0.0f, get_param_float(params_, "split_sigma", 4.0f)) * scale;
    const int32_t split_r = std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));

    FrequencySplitParams split_params;
    split_params.sigma = split_sigma;
    split_params.radius = split_r;

    const Rect split_roi = ctx.roi.empty() ? Rect{} : ctx.roi.expanded(bilat_r, W, H);
    ImagePtr tmp_low = ctx.allocate_output(W, H);
    ImagePtr tmp_high = ctx.allocate_output(W, H);
    ctx.backend.frequency_split(*in_img, *tmp_low, *tmp_high, split_params, ctx.tile_size, split_roi);

    ImagePtr proc_low = ctx.allocate_output(W, H);
    ImagePtr proc_high = ctx.allocate_output(W, H);
    ctx.backend.skin_smoothing(*tmp_low, *tmp_high, *proc_low, *proc_high, params, ctx.tile_size, ctx.roi);

    // Release temporary split buffers before allocating merge output so buffer pools reuse them immediately.
    tmp_low.reset();
    tmp_high.reset();

    ImagePtr out_img = ctx.allocate_output(W, H);
    FrequencyMergeParams merge_params;
    merge_params.opacity = 1.0f;
    ctx.backend.frequency_merge(*proc_low, *proc_high, *out_img, merge_params, ctx.tile_size, ctx.roi);

    ctx.outputs["image"] = std::move(out_img);
}

}  // namespace portraitflow
