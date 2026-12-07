#include "portraitflow/operators.hpp"

#include <algorithm>
#include <cmath>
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

TextureEnhanceNode::TextureEnhanceNode(std::string name,
                                       float strength,
                                       float micro_contrast,
                                       float halo_limit,
                                       float split_sigma)
    : Node(std::move(name), "TextureEnhance") {
    params_["strength"] = strength;
    params_["micro_contrast"] = micro_contrast;
    params_["halo_limit"] = halo_limit;
    params_["split_sigma"] = split_sigma;
}

int32_t TextureEnhanceNode::halo_radius(float resolution_scale) const {
    if (!is_enabled()) return 0;
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const float split_sigma = std::max(0.0f, get_param_float(params_, "split_sigma", 4.0f)) * scale;
    return std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));
}

void TextureEnhanceNode::bypass(const NodeExecutionContext& ctx) const {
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

FusedFreqOp TextureEnhanceNode::to_fused_op() const {
    FusedFreqOp op;
    op.kind = FusedFreqOp::Kind::TextureEnhance;
    op.texture.strength = get_param_float(params_, "strength", 0.4f);
    op.texture.micro_contrast = get_param_float(params_, "micro_contrast", 0.25f);
    op.texture.halo_limit = get_param_float(params_, "halo_limit", 0.5f);
    return op;
}

void TextureEnhanceNode::execute(const NodeExecutionContext& ctx) {
    const TextureEnhanceParams params = to_fused_op().texture;
    ConstImagePtr mask = ctx.get_input("mask");

    // Shared frequency mode.
    ConstImagePtr in_low = ctx.get_input("low");
    ConstImagePtr in_high = ctx.get_input("high");
    if (in_low && in_high) {
        if (in_low->width() != in_high->width() || in_low->height() != in_high->height()) {
            throw std::runtime_error("TextureEnhanceNode '" + name_ + "': low/high dimensions mismatch");
        }
        if (in_low->width() <= 0 || in_low->height() <= 0) {
            return;
        }
        ImagePtr out_low = ctx.allocate_output(in_low->width(), in_low->height());
        ImagePtr out_high = ctx.allocate_output(in_low->width(), in_low->height());
        ctx.backend.texture_enhance(*in_low, *in_high, *out_low, *out_high, params, ctx.tile_size, ctx.roi);
        if (mask) {
            detail::blend_with_mask(ctx, *in_low, *out_low, *mask, "TextureEnhanceNode '" + name_ + "'");
            detail::blend_with_mask(ctx, *in_high, *out_high, *mask, "TextureEnhanceNode '" + name_ + "'");
        }
        ctx.outputs["low"] = std::move(out_low);
        ctx.outputs["high"] = std::move(out_high);
        return;
    }

    // Standalone image mode.
    ConstImagePtr in_img = ctx.get_input("image");
    if (!in_img) {
        throw std::runtime_error("TextureEnhanceNode '" + name_ + "': missing ('low','high') or 'image' input");
    }

    const int32_t W = in_img->width();
    const int32_t H = in_img->height();
    if (W <= 0 || H <= 0) {
        return;
    }
    if (mask && (mask->width() != W || mask->height() != H)) {
        throw std::runtime_error("TextureEnhanceNode '" + name_ + "': mask dimensions mismatch");
    }
    if (std::fabs(params.strength) <= 1e-7f && std::fabs(params.micro_contrast) <= 1e-7f) {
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
    ctx.backend.texture_enhance(*tmp_low, *tmp_high, *proc_low, *proc_high, params, ctx.tile_size, ctx.roi);

    tmp_low.reset();
    tmp_high.reset();

    ImagePtr out_img = ctx.allocate_output(W, H);
    FrequencyMergeParams merge_params;
    merge_params.opacity = 1.0f;
    ctx.backend.frequency_merge(*proc_low, *proc_high, *out_img, merge_params, ctx.tile_size, ctx.roi);
    if (mask) {
        detail::blend_with_mask(ctx, *in_img, *out_img, *mask, "TextureEnhanceNode '" + name_ + "'");
    }

    ctx.outputs["image"] = std::move(out_img);
}

}  // namespace portraitflow
