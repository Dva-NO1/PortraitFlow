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
                     const std::string& node_name) {
    if (unmodified.width() != modified.width() || unmodified.height() != modified.height() ||
        mask.width() != modified.width() || mask.height() != modified.height()) {
        throw std::runtime_error(node_name + ": mask dimensions mismatch");
    }
    if (unmodified.channels() != 4 || modified.channels() != 4 || mask.channels() < 1) {
        throw std::runtime_error(node_name + ": invalid image/mask channel count");
    }

    const int32_t W = modified.width();
    const int32_t H = modified.height();
    if (W <= 0 || H <= 0) {
        return;
    }

    const Rect region = ctx.roi.empty() ? Rect{0, 0, W, H} : ctx.roi.clamped(W, H);
    if (region.empty()) {
        return;
    }

    if (unmodified.sync_state() == SyncState::DeviceOnly) {
        ctx.backend.ensure_host_region(unmodified, region);
    }
    if (mask.sync_state() == SyncState::DeviceOnly) {
        ctx.backend.ensure_host_region(mask, region);
    }
    if (modified.sync_state() == SyncState::DeviceOnly) {
        ctx.backend.ensure_host_region(modified, region);
    }

    if (!unmodified.has_host_memory() || !modified.has_host_memory() || !mask.has_host_memory()) {
        throw std::runtime_error(node_name + ": missing host memory during mask blend");
    }

    const int32_t mask_ch = mask.channels();
    const float* in_ptr = unmodified.host_data();
    const float* mask_ptr = mask.host_data();
    float* out_ptr = modified.host_data();

    for (int32_t y = region.y; y < region.bottom(); ++y) {
        const size_t row_px = static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int32_t x = region.x; x < region.right(); ++x) {
            const size_t px = row_px + static_cast<size_t>(x);
            const size_t idx4 = px * 4u;
            const float raw_m = mask_ptr[px * static_cast<size_t>(mask_ch)];
            const float m = std::max(0.0f, std::min(1.0f, raw_m));
            const float inv_m = 1.0f - m;
            out_ptr[idx4 + 0] = in_ptr[idx4 + 0] * inv_m + out_ptr[idx4 + 0] * m;
            out_ptr[idx4 + 1] = in_ptr[idx4 + 1] * inv_m + out_ptr[idx4 + 1] * m;
            out_ptr[idx4 + 2] = in_ptr[idx4 + 2] * inv_m + out_ptr[idx4 + 2] * m;
            out_ptr[idx4 + 3] = in_ptr[idx4 + 3];
        }
    }
    modified.mark_host_modified();
}

}  // namespace detail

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

    ConstImagePtr mask = ctx.get_input("mask");

    // Shared frequency mode: operates directly on shared low/high bands.
    ConstImagePtr in_low = ctx.get_input("low");
    ConstImagePtr in_high = ctx.get_input("high");
    if (in_low && in_high) {
        if (in_low->width() != in_high->width() || in_low->height() != in_high->height()) {
            throw std::runtime_error("SkinSmoothingNode '" + name_ + "': low/high dimensions mismatch");
        }
        if (in_low->width() <= 0 || in_low->height() <= 0) {
            return;
        }
        ImagePtr out_low = ctx.allocate_output(in_low->width(), in_low->height());
        ImagePtr out_high = ctx.allocate_output(in_low->width(), in_low->height());
        ctx.backend.skin_smoothing(*in_low, *in_high, *out_low, *out_high, params, ctx.tile_size, ctx.roi);
        if (mask) {
            detail::blend_with_mask(ctx, *in_low, *out_low, *mask, "SkinSmoothingNode '" + name_ + "'");
            detail::blend_with_mask(ctx, *in_high, *out_high, *mask, "SkinSmoothingNode '" + name_ + "'");
        }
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
    if (W <= 0 || H <= 0) {
        return;
    }
    if (mask && (mask->width() != W || mask->height() != H)) {
        throw std::runtime_error("SkinSmoothingNode '" + name_ + "': mask dimensions mismatch");
    }
    if (params.strength <= 0.0f) {
        ctx.outputs["image"] = std::move(in_img);
        return;
    }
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
    if (mask) {
        detail::blend_with_mask(ctx, *in_img, *out_img, *mask, "SkinSmoothingNode '" + name_ + "'");
    }

    ctx.outputs["image"] = std::move(out_img);
}

}  // namespace portraitflow
