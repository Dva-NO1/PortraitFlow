#include "portraitflow/operators.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace portraitflow {
namespace {

template <typename DispatchFn>
void execute_color_node(const NodeExecutionContext& ctx,
                        const std::string& type_name,
                        const std::string& node_name,
                        DispatchFn&& dispatch) {
    ConstImagePtr src = ctx.get_input("image");
    if (!src) {
        throw std::runtime_error(type_name + " '" + node_name + "': missing 'image' input");
    }

    const int32_t W = src->width();
    const int32_t H = src->height();
    if (W <= 0 || H <= 0) {
        return;
    }

    ConstImagePtr mask = ctx.get_input("mask");
    if (mask) {
        if (mask->width() != W || mask->height() != H) {
            throw std::runtime_error(type_name + " '" + node_name + "': mask dimensions mismatch");
        }
        if (mask->channels() != 4) {
            throw std::runtime_error(type_name + " '" + node_name + "': mask must have 4 channels (RGBA32F)");
        }
    }

    ImagePtr out_img = ctx.allocate_output(W, H);
    dispatch(*src, mask.get(), *out_img);
    ctx.outputs["image"] = std::move(out_img);
}

}  // namespace

SkinToneNode::SkinToneNode(std::string name,
                           float hue_shift,
                           float warmth,
                           float saturation,
                           float evenness,
                           float skin_protect)
    : Node(std::move(name), "SkinTone") {
    params_["hue_shift"] = hue_shift;
    params_["warmth"] = warmth;
    params_["saturation"] = saturation;
    params_["evenness"] = evenness;
    params_["skin_protect"] = skin_protect;
}

FusedColorOp SkinToneNode::to_fused_op() const {
    FusedColorOp op;
    op.kind = FusedColorOp::Kind::SkinTone;
    op.skin_tone.hue_shift = get_param_float(params_, "hue_shift", 0.0f);
    op.skin_tone.warmth = get_param_float(params_, "warmth", 0.15f);
    op.skin_tone.saturation = get_param_float(params_, "saturation", 0.05f);
    op.skin_tone.evenness = get_param_float(params_, "evenness", 0.25f);
    op.skin_tone.skin_protect = get_param_float(params_, "skin_protect", 0.85f);
    return op;
}

void SkinToneNode::execute(const NodeExecutionContext& ctx) {
    const SkinToneParams params = to_fused_op().skin_tone;
    execute_color_node(ctx, type_name_, name_,
                       [&](const ImageBuffer& src, const ImageBuffer* mask, ImageBuffer& out) {
                           ctx.backend.skin_tone(src, mask, out, params, ctx.tile_size, ctx.roi);
                       });
}

WhiteningNode::WhiteningNode(std::string name,
                             float strength,
                             float deyellow,
                             float skin_protect)
    : Node(std::move(name), "Whitening") {
    params_["strength"] = strength;
    params_["deyellow"] = deyellow;
    params_["skin_protect"] = skin_protect;
}

FusedColorOp WhiteningNode::to_fused_op() const {
    FusedColorOp op;
    op.kind = FusedColorOp::Kind::Whitening;
    op.whitening.strength = get_param_float(params_, "strength", 0.35f);
    op.whitening.deyellow = get_param_float(params_, "deyellow", 0.25f);
    op.whitening.skin_protect = get_param_float(params_, "skin_protect", 0.85f);
    return op;
}

void WhiteningNode::execute(const NodeExecutionContext& ctx) {
    const WhiteningParams params = to_fused_op().whitening;
    execute_color_node(ctx, type_name_, name_,
                       [&](const ImageBuffer& src, const ImageBuffer* mask, ImageBuffer& out) {
                           ctx.backend.whitening(src, mask, out, params, ctx.tile_size, ctx.roi);
                       });
}

RosinessNode::RosinessNode(std::string name,
                           float strength,
                           float cheek_focus,
                           float skin_protect)
    : Node(std::move(name), "Rosiness") {
    params_["strength"] = strength;
    params_["cheek_focus"] = cheek_focus;
    params_["skin_protect"] = skin_protect;
}

FusedColorOp RosinessNode::to_fused_op() const {
    FusedColorOp op;
    op.kind = FusedColorOp::Kind::Rosiness;
    op.rosiness.strength = get_param_float(params_, "strength", 0.30f);
    op.rosiness.cheek_focus = get_param_float(params_, "cheek_focus", 0.40f);
    op.rosiness.skin_protect = get_param_float(params_, "skin_protect", 0.85f);
    return op;
}

void RosinessNode::execute(const NodeExecutionContext& ctx) {
    const RosinessParams params = to_fused_op().rosiness;
    execute_color_node(ctx, type_name_, name_,
                       [&](const ImageBuffer& src, const ImageBuffer* mask, ImageBuffer& out) {
                           ctx.backend.rosiness(src, mask, out, params, ctx.tile_size, ctx.roi);
                       });
}

BrighteningNode::BrighteningNode(std::string name,
                                 float strength,
                                 float shadow_lift,
                                 float highlight_protect,
                                 float skin_protect)
    : Node(std::move(name), "Brightening") {
    params_["strength"] = strength;
    params_["shadow_lift"] = shadow_lift;
    params_["highlight_protect"] = highlight_protect;
    params_["skin_protect"] = skin_protect;
}

FusedColorOp BrighteningNode::to_fused_op() const {
    FusedColorOp op;
    op.kind = FusedColorOp::Kind::Brightening;
    op.brightening.strength = get_param_float(params_, "strength", 0.30f);
    op.brightening.shadow_lift = get_param_float(params_, "shadow_lift", 0.20f);
    op.brightening.highlight_protect = get_param_float(params_, "highlight_protect", 0.65f);
    op.brightening.skin_protect = get_param_float(params_, "skin_protect", 0.30f);
    return op;
}

void BrighteningNode::execute(const NodeExecutionContext& ctx) {
    const BrighteningParams params = to_fused_op().brightening;
    execute_color_node(ctx, type_name_, name_,
                       [&](const ImageBuffer& src, const ImageBuffer* mask, ImageBuffer& out) {
                           ctx.backend.brightening(src, mask, out, params, ctx.tile_size, ctx.roi);
                       });
}

}  // namespace portraitflow
