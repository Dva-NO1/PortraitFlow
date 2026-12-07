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

// High-low frequency skin smoothing.
// Supports BOTH shared frequency mode (in: "low", "high" -> out: "low", "high")
// AND standalone image mode (in: "image" -> out: "image") for unshared baseline comparison.
class SkinSmoothingNode : public Node {
public:
    explicit SkinSmoothingNode(std::string name = "SkinSmoothing",
                               float strength = 0.6f,
                               float detail_preserve = 0.65f,
                               float skin_protect = 0.7f,
                               int32_t radius = 2,
                               float split_sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high", "image"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high", "image"}; }
    int32_t halo_radius(float resolution_scale) const override;
    void execute(const NodeExecutionContext& ctx) override;
    void bypass(const NodeExecutionContext& ctx) const override;
};

// Texture enhancement (micro-contrast & halo-suppressed high-frequency detail shaping).
// Supports shared frequency mode ("low", "high") and standalone mode ("image").
class TextureEnhanceNode : public Node {
public:
    explicit TextureEnhanceNode(std::string name = "TextureEnhance",
                                float strength = 0.4f,
                                float micro_contrast = 0.25f,
                                float halo_limit = 0.5f,
                                float split_sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high", "image"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high", "image"}; }
    int32_t halo_radius(float resolution_scale) const override;
    void execute(const NodeExecutionContext& ctx) override;
    void bypass(const NodeExecutionContext& ctx) const override;
};

// Skin hydration / moisture glow operator.
// Supports shared frequency mode ("low", "high") and standalone mode ("image").
class HydrationNode : public Node {
public:
    explicit HydrationNode(std::string name = "Hydration",
                           float strength = 0.45f,
                           float glow = 0.35f,
                           float warmth = 0.15f,
                           float split_sigma = 4.0f);

    std::vector<std::string> input_ports() const override { return {"low", "high", "image"}; }
    std::vector<std::string> output_ports() const override { return {"low", "high", "image"}; }
    int32_t halo_radius(float resolution_scale) const override;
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
    void execute(const NodeExecutionContext& ctx) override;
};

}  // namespace portraitflow
