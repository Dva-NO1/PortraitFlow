#include "portraitflow/operators.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace portraitflow {

namespace detail {
void blend_with_mask(const NodeExecutionContext& ctx,
                     const ImageBuffer& unmodified,
                     ImageBuffer& modified,
                     const ImageBuffer& mask,
                     const std::string& node_name);
}  // namespace detail

HydrationNode::HydrationNode(std::string name,
                             float strength,
                             float glow,
                             float warmth,
                             float split_sigma)
    : Node(std::move(name), "Hydration") {
    params_["strength"] = strength;
    params_["glow"] = glow;
    params_["warmth"] = warmth;
    params_["split_sigma"] = split_sigma;
}

int32_t HydrationNode::halo_radius(float resolution_scale) const {
    if (!is_enabled()) return 0;
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const float split_sigma = std::max(0.0f, get_param_float(params_, "split_sigma", 4.0f)) * scale;
    return std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));
}

void HydrationNode::bypass(const NodeExecutionContext& ctx) const {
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

FusedFreqOp HydrationNode::to_fused_op() const {
    FusedFreqOp op;
    op.kind = FusedFreqOp::Kind::Hydration;
    op.hydration.strength = get_param_float(params_, "strength", 0.45f);
    op.hydration.glow = get_param_float(params_, "glow", 0.35f);
    op.hydration.warmth = get_param_float(params_, "warmth", 0.15f);
    return op;
}

void HydrationNode::execute(const NodeExecutionContext& ctx) {
    const HydrationParams params = to_fused_op().hydration;
    ConstImagePtr mask = ctx.get_input("mask");

    // Shared frequency mode.
    ConstImagePtr in_low = ctx.get_input("low");
    ConstImagePtr in_high = ctx.get_input("high");
    if (in_low && in_high) {
        if (in_low->width() != in_high->width() || in_low->height() != in_high->height()) {
            throw std::runtime_error("HydrationNode '" + name_ + "': low/high dimensions mismatch");
        }
        if (in_low->width() <= 0 || in_low->height() <= 0) {
            return;
        }
        ImagePtr out_low = ctx.allocate_output(in_low->width(), in_low->height());
        ImagePtr out_high = ctx.allocate_output(in_low->width(), in_low->height());
        ctx.backend.hydration(*in_low, *in_high, *out_low, *out_high, params, ctx.tile_size, ctx.roi);
        if (mask) {
            detail::blend_with_mask(ctx, *in_low, *out_low, *mask, "HydrationNode '" + name_ + "'");
            detail::blend_with_mask(ctx, *in_high, *out_high, *mask, "HydrationNode '" + name_ + "'");
        }
        ctx.outputs["low"] = std::move(out_low);
        ctx.outputs["high"] = std::move(out_high);
        return;
    }

    // Standalone image mode.
    ConstImagePtr in_img = ctx.get_input("image");
    if (!in_img) {
        throw std::runtime_error("HydrationNode '" + name_ + "': missing ('low','high') or 'image' input");
    }

    const int32_t W = in_img->width();
    const int32_t H = in_img->height();
    if (W <= 0 || H <= 0) {
        return;
    }
    if (mask && (mask->width() != W || mask->height() != H)) {
        throw std::runtime_error("HydrationNode '" + name_ + "': mask dimensions mismatch");
    }
    if (params.strength <= 0.0f) {
        ctx.outputs["image"] = std::move(in_img);
        return;
    }

    const float scale = ctx.resolution_scale > 0.0f ? ctx.resolution_scale : 1.0f;
    const float split_sigma = std::max(0.0f, get_param_float(params_, "split_sigma", 4.0f)) * scale;
    const int32_t split_r = std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));

    FrequencySplitParams split_params;
    split_params.sigma = split_sigma;
    split_params.radius = split_r;

    ImagePtr tmp_low = ctx.allocate_output(W, H);
    ImagePtr tmp_high = ctx.allocate_output(W, H);
    ctx.backend.frequency_split(*in_img, *tmp_low, *tmp_high, split_params, ctx.tile_size, ctx.roi);

    ImagePtr proc_low = ctx.allocate_output(W, H);
    ImagePtr proc_high = ctx.allocate_output(W, H);
    ctx.backend.hydration(*tmp_low, *tmp_high, *proc_low, *proc_high, params, ctx.tile_size, ctx.roi);

    tmp_low.reset();
    tmp_high.reset();

    ImagePtr out_img = ctx.allocate_output(W, H);
    FrequencyMergeParams merge_params;
    merge_params.opacity = 1.0f;
    ctx.backend.frequency_merge(*proc_low, *proc_high, *out_img, merge_params, ctx.tile_size, ctx.roi);
    if (mask) {
        detail::blend_with_mask(ctx, *in_img, *out_img, *mask, "HydrationNode '" + name_ + "'");
    }

    ctx.outputs["image"] = std::move(out_img);
}

}  // namespace portraitflow
