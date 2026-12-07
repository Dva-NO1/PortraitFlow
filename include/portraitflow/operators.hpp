#pragma once

#include "portraitflow/graph.hpp"

#include <memory>
#include <string>
#include <vector>

namespace portraitflow {

// Immutable original source image node (non-destructive root).
class SourceNode : public Node {
public:
    explicit SourceNode(std::string name = "Source", ConstImagePtr image = nullptr);

    void set_image(ConstImagePtr image) { image_ = std::move(image); }
    ConstImagePtr image() const { return image_; }

    std::vector<std::string> input_ports() const override { return {}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    void execute(const NodeExecutionContext& ctx) override;

private:
    ConstImagePtr image_;
};

// Shared multi-scale frequency decomposition: outputs "low" and "high" frequency bands.
class FrequencySplitNode : public Node {
public:
    explicit FrequencySplitNode(std::string name = "FrequencySplit", float sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"image"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high"}; }
    int32_t halo_radius(float resolution_scale) const override;
    void execute(const NodeExecutionContext& ctx) override;
};

// High-low frequency skin smoothing (shared low/high mode + standalone image mode + optional mask).
class SkinSmoothingNode : public Node {
public:
    explicit SkinSmoothingNode(std::string name = "SkinSmoothing",
                               float strength = 0.6f,
                               float detail_preserve = 0.65f,
                               float skin_protect = 0.7f,
                               int32_t radius = 2,
                               float split_sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high", "image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high", "image"}; }
    int32_t halo_radius(float resolution_scale) const override;
    void execute(const NodeExecutionContext& ctx) override;
    void bypass(const NodeExecutionContext& ctx) const override;
};

// Texture enhancement (micro-contrast & halo-suppressed high-frequency detail shaping).
class TextureEnhanceNode : public Node {
public:
    explicit TextureEnhanceNode(std::string name = "TextureEnhance",
                                float strength = 0.4f,
                                float micro_contrast = 0.25f,
                                float halo_limit = 0.5f,
                                float split_sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high", "image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high", "image"}; }
    int32_t halo_radius(float resolution_scale) const override;
    bool is_fusible_freq_op() const override { return true; }
    FusedFreqOp to_fused_op() const;
    void execute(const NodeExecutionContext& ctx) override;
    void bypass(const NodeExecutionContext& ctx) const override;
};

// Skin hydration / moisture glow operator.
class HydrationNode : public Node {
public:
    explicit HydrationNode(std::string name = "Hydration",
                           float strength = 0.45f,
                           float glow = 0.35f,
                           float warmth = 0.15f,
                           float split_sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high", "image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high", "image"}; }
    int32_t halo_radius(float resolution_scale) const override;
    bool is_fusible_freq_op() const override { return true; }
    FusedFreqOp to_fused_op() const;
    void execute(const NodeExecutionContext& ctx) override;
    void bypass(const NodeExecutionContext& ctx) const override;
};

// Reconstructs final RGBA image from ("low", "high") frequency bands.
class FrequencyMergeNode : public Node {
public:
    explicit FrequencyMergeNode(std::string name = "FrequencyMerge", float opacity = 1.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high"}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    bool is_composite_node() const override { return true; }
    FrequencyMergeParams to_merge_params() const;
    void execute(const NodeExecutionContext& ctx) override;
};

// === P2 Color Group Operators (all support optional "mask" input port) ===

class SkinToneNode : public Node {
public:
    explicit SkinToneNode(std::string name = "SkinTone",
                          float hue_shift = 0.0f,
                          float warmth = 0.15f,
                          float saturation = 0.05f,
                          float evenness = 0.25f,
                          float skin_protect = 0.85f);

    std::vector<std::string> input_ports() const override { return {"image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    bool is_fusible_color_op() const override { return true; }
    FusedColorOp to_fused_op() const;
    void execute(const NodeExecutionContext& ctx) override;
};

class WhiteningNode : public Node {
public:
    explicit WhiteningNode(std::string name = "Whitening",
                           float strength = 0.35f,
                           float deyellow = 0.25f,
                           float skin_protect = 0.85f);

    std::vector<std::string> input_ports() const override { return {"image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    bool is_fusible_color_op() const override { return true; }
    FusedColorOp to_fused_op() const;
    void execute(const NodeExecutionContext& ctx) override;
};

class RosinessNode : public Node {
public:
    explicit RosinessNode(std::string name = "Rosiness",
                          float strength = 0.30f,
                          float cheek_focus = 0.40f,
                          float skin_protect = 0.85f);

    std::vector<std::string> input_ports() const override { return {"image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    bool is_fusible_color_op() const override { return true; }
    FusedColorOp to_fused_op() const;
    void execute(const NodeExecutionContext& ctx) override;
};

class BrighteningNode : public Node {
public:
    explicit BrighteningNode(std::string name = "Brightening",
                             float strength = 0.30f,
                             float shadow_lift = 0.20f,
                             float highlight_protect = 0.65f,
                             float skin_protect = 0.30f);

    std::vector<std::string> input_ports() const override { return {"image", "mask"}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    bool is_fusible_color_op() const override { return true; }
    FusedColorOp to_fused_op() const;
    void execute(const NodeExecutionContext& ctx) override;
};

// === P2 Geometry Group Operators (Generic Control-Point Warp + Catmull-Rom Bicubic) ===

// Encode/decode PortraitLandmarks into a compact 1D RGBA32F ImageBuffer for zero-friction DAG port passing.
ImagePtr encode_landmarks_buffer(const PortraitLandmarks& landmarks);
PortraitLandmarks decode_landmarks_buffer(const ImageBuffer& buffer);

class GeometryWarpBase : public Node {
public:
    using Node::Node;

    void set_explicit_landmarks(const PortraitLandmarks& landmarks);
    bool has_explicit_landmarks() const { return has_explicit_landmarks_; }
    const PortraitLandmarks& explicit_landmarks() const { return explicit_landmarks_; }

    std::vector<std::string> input_ports() const override { return {"image", "landmarks"}; }
    std::vector<std::string> output_ports() const override { return {"image"}; }
    int32_t halo_radius(float resolution_scale) const override;
    int32_t halo_radius_for_size(int32_t width, int32_t height, float resolution_scale) const override;
    void execute(const NodeExecutionContext& ctx) override;

    virtual std::vector<WarpControlPoint> build_control_points(const PortraitLandmarks& lm) const = 0;

protected:
    PortraitLandmarks resolve_landmarks(const NodeExecutionContext& ctx, int32_t w, int32_t h) const;

    bool has_explicit_landmarks_ = false;
    PortraitLandmarks explicit_landmarks_;
};

class FaceSlimNode : public GeometryWarpBase {
public:
    explicit FaceSlimNode(std::string name = "FaceSlim",
                          float strength = 0.35f,
                          float jaw_contour = 0.30f,
                          float chin_taper = 0.20f);

    std::vector<WarpControlPoint> build_control_points(const PortraitLandmarks& lm) const override;
};

class FacialFeatureNode : public GeometryWarpBase {
public:
    explicit FacialFeatureNode(std::string name = "FacialFeature",
                               float eye_enlarge = 0.25f,
                               float nose_slim = 0.25f,
                               float mouth_smile = 0.20f);

    std::vector<WarpControlPoint> build_control_points(const PortraitLandmarks& lm) const override;
};

class BodySlimNode : public GeometryWarpBase {
public:
    explicit BodySlimNode(std::string name = "BodySlim",
                          float waist_slim = 0.30f,
                          float shoulder_narrow = 0.20f,
                          float hip_curve = 0.15f);

    std::vector<WarpControlPoint> build_control_points(const PortraitLandmarks& lm) const override;
};

}  // namespace portraitflow
