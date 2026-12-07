#pragma once

#include "portraitflow/image.hpp"
#include "portraitflow/types.hpp"

#include <memory>
#include <string>

namespace portraitflow {

struct FrequencySplitParams {
    float sigma = 4.0f;
    int32_t radius = 12;  // 0 => automatically derived as ceil(3 * sigma)
};

struct SkinSmoothingParams {
    float strength = 0.6f;          // [0, 1] smoothing intensity
    float detail_preserve = 0.65f;  // [0, 1] fine pore preservation
    float skin_protect = 0.7f;      // [0, 1] restrict smoothing to skin-like tones
    int32_t radius = 2;             // bilateral spatial radius in pixels
    float range_sigma = 0.08f;      // edge-preserving color range sigma
};

struct TextureEnhanceParams {
    float strength = 0.4f;        // [-1, 1.5] detail boost / soften
    float micro_contrast = 0.25f; // [0, 1] midtone local contrast lift
    float halo_limit = 0.5f;      // [0, 2] soft-knee edge halo suppression
};

struct HydrationParams {
    float strength = 0.45f;  // [0, 1] overall hydration intensity
    float glow = 0.35f;      // [0, 1] mid-highlight specular sheen
    float warmth = 0.15f;    // [-0.5, 0.5] subtle skin warmth/rosiness
};

struct FrequencyMergeParams {
    float opacity = 1.0f;  // [0, 1]
};

struct SkinToneParams {
    float hue_shift = 0.0f;     // [-0.5, 0.5]
    float warmth = 0.15f;       // [-0.5, 0.5]
    float saturation = 0.05f;   // [-0.5, 0.5]
    float evenness = 0.25f;     // [0, 1]
    float skin_protect = 0.85f; // [0, 1]
};

struct WhiteningParams {
    float strength = 0.35f;     // [0, 1]
    float deyellow = 0.25f;     // [0, 1]
    float skin_protect = 0.85f; // [0, 1]
};

struct RosinessParams {
    float strength = 0.30f;     // [0, 1]
    float cheek_focus = 0.40f;  // [0, 1]
    float skin_protect = 0.85f; // [0, 1]
};

struct BrighteningParams {
    float strength = 0.30f;          // [-1, 1]
    float shadow_lift = 0.20f;       // [0, 1]
    float highlight_protect = 0.65f; // [0, 1]
    float skin_protect = 0.30f;      // [0, 1]
};

struct WarpParams {
    std::vector<WarpControlPoint> control_points;
};

struct FusedFreqOp {
    enum class Kind { TextureEnhance = 0, Hydration = 1 };
    Kind kind = Kind::TextureEnhance;
    TextureEnhanceParams texture;
    HydrationParams hydration;
};

struct FusedColorOp {
    enum class Kind { SkinTone = 0, Whitening = 1, Rosiness = 2, Brightening = 3 };
    Kind kind = Kind::SkinTone;
    SkinToneParams skin_tone;
    WhiteningParams whitening;
    RosinessParams rosiness;
    BrighteningParams brightening;
};

inline int32_t resolve_gaussian_radius(float sigma, int32_t explicit_radius) {
    if (sigma <= 0.05f) return 0;
    if (explicit_radius > 0) return explicit_radius;
    return std::max<int32_t>(1, static_cast<int32_t>(std::ceil(3.0f * sigma)));
}

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual BackendType type() const = 0;
    virtual std::string name() const = 0;
    virtual std::string device_info() const = 0;
    virtual bool is_available() const = 0;
    virtual std::string unavailability_reason() const { return ""; }

    virtual ImagePtr create_buffer(int32_t width, int32_t height, HostBufferPool& host_pool,
                                   bool device_only = false) = 0;

    virtual void ensure_device(const ImageBuffer& buffer) = 0;
    virtual void ensure_host(const ImageBuffer& buffer) = 0;
    virtual void ensure_host_region(const ImageBuffer& buffer, const Rect& roi) {
        (void)roi;
        ensure_host(buffer);
    }

    virtual MemoryStats device_memory_stats() const = 0;
    virtual uint64_t device_memory_budget_bytes() const { return 0; }
    virtual TransferStats transfer_stats() const = 0;
    virtual PhaseTimingStats timing_stats() const { return PhaseTimingStats{}; }
    virtual void reset_stats() = 0;
    virtual void clear_pool() = 0;
    virtual void synchronize() = 0;

    // Core primitives: all support arbitrary tile_size (0 = full-frame) and ROI region.
    // All implementations MUST match exact global boundary clamp semantics so tiling produces zero seams.
    virtual void frequency_split(const ImageBuffer& src,
                                 ImageBuffer& out_low,
                                 ImageBuffer& out_high,
                                 const FrequencySplitParams& params,
                                 int32_t tile_size,
                                 const Rect& roi) = 0;

    virtual void skin_smoothing(const ImageBuffer& in_low,
                                const ImageBuffer& in_high,
                                ImageBuffer& out_low,
                                ImageBuffer& out_high,
                                const SkinSmoothingParams& params,
                                int32_t tile_size,
                                const Rect& roi) = 0;

    virtual void texture_enhance(const ImageBuffer& in_low,
                                 const ImageBuffer& in_high,
                                 ImageBuffer& out_low,
                                 ImageBuffer& out_high,
                                 const TextureEnhanceParams& params,
                                 int32_t tile_size,
                                 const Rect& roi) = 0;

    virtual void hydration(const ImageBuffer& in_low,
                           const ImageBuffer& in_high,
                           ImageBuffer& out_low,
                           ImageBuffer& out_high,
                           const HydrationParams& params,
                           int32_t tile_size,
                           const Rect& roi) = 0;

    virtual void frequency_merge(const ImageBuffer& in_low,
                                 const ImageBuffer& in_high,
                                 ImageBuffer& out_image,
                                 const FrequencyMergeParams& params,
                                 int32_t tile_size,
                                 const Rect& roi) = 0;

    // P2 Color group primitives (optional semantic mask; nullptr falls back to skin_weight).
    virtual void skin_tone(const ImageBuffer& src,
                           const ImageBuffer* mask,
                           ImageBuffer& out_image,
                           const SkinToneParams& params,
                           int32_t tile_size,
                           const Rect& roi) = 0;

    virtual void whitening(const ImageBuffer& src,
                           const ImageBuffer* mask,
                           ImageBuffer& out_image,
                           const WhiteningParams& params,
                           int32_t tile_size,
                           const Rect& roi) = 0;

    virtual void rosiness(const ImageBuffer& src,
                          const ImageBuffer* mask,
                          ImageBuffer& out_image,
                          const RosinessParams& params,
                          int32_t tile_size,
                          const Rect& roi) = 0;

    virtual void brightening(const ImageBuffer& src,
                             const ImageBuffer* mask,
                             ImageBuffer& out_image,
                             const BrighteningParams& params,
                             int32_t tile_size,
                             const Rect& roi) = 0;

    // P2 Generic Geometry displacement-field + Catmull-Rom bicubic resample engine.
    virtual void warp_bicubic(const ImageBuffer& src,
                              ImageBuffer& out_image,
                              const WarpParams& params,
                              int32_t tile_size,
                              const Rect& roi) = 0;

    // P1.5 Operator Fusion: executes contiguous pixel-wise frequency ops (+ optional merge) in 1 pass.
    // When merge_params != nullptr, writes out_image; otherwise writes out_low and out_high.
    virtual void fused_freq_pipeline(const ImageBuffer& in_low,
                                     const ImageBuffer& in_high,
                                     const std::vector<FusedFreqOp>& ops,
                                     const FrequencyMergeParams* merge_params,
                                     ImageBuffer* out_low,
                                     ImageBuffer* out_high,
                                     ImageBuffer* out_image,
                                     int32_t tile_size,
                                     const Rect& roi) = 0;

    // P1.5/P2 Operator Fusion: executes contiguous pixel-wise color ops in 1 pass.
    virtual void fused_color_pipeline(const ImageBuffer& src,
                                      const ImageBuffer* mask,
                                      const std::vector<FusedColorOp>& ops,
                                      ImageBuffer& out_image,
                                      int32_t tile_size,
                                      const Rect& roi) = 0;
};

std::unique_ptr<ComputeBackend> create_cpu_backend(uint32_t num_threads = 0);
std::unique_ptr<ComputeBackend> create_opencl_backend();
std::unique_ptr<ComputeBackend> create_vulkan_backend();
std::unique_ptr<ComputeBackend> create_backend(BackendType type, uint32_t cpu_threads = 0);

}  // namespace portraitflow
