#include "portraitflow/backend.hpp"
#include "portraitflow/tiling.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace portraitflow {
namespace {

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int32_t clampi(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float skin_weight(float r, float g, float b) {
    float rg = smoothstep(0.01f, 0.14f, r - g);
    float gb = smoothstep(-0.02f, 0.10f, g - b);
    float rb = smoothstep(0.03f, 0.22f, r - b);
    float lum = luma(r, g, b);
    float lum_w = smoothstep(0.05f, 0.18f, lum) * (1.0f - smoothstep(0.88f, 0.99f, lum));
    return clampf(rg * gb * rb * lum_w, 0.0f, 1.0f);
}

inline float protect_mask(float r, float g, float b, bool has_mask, float mask_val, float skin_protect) {
    const float sw = skin_weight(r, g, b);
    const float sp = clampf(skin_protect, 0.0f, 1.0f);
    if (has_mask) {
        const float gate = clampf(mask_val, 0.0f, 1.0f);
        return gate * ((1.0f - sp) + sp * (0.35f + 0.65f * sw));
    }
    return (1.0f - sp) + sp * sw;
}

inline void apply_texture_enhance_pixel(float& lr, float& lg, float& lb,
                                        float& hr, float& hg, float& hb,
                                        float strength, float micro_contrast, float halo_k) {
    const float h_mag = std::sqrt(hr * hr + hg * hg + hb * hb);
    const float knee = 1.0f / (1.0f + h_mag * halo_k);
    const float gain = std::max(0.0f, 1.0f + strength * knee);
    hr *= gain;
    hg *= gain;
    hb *= gain;

    const float lum = luma(lr, lg, lb);
    const float lc = clampf(lum, 0.0f, 1.0f);
    const float mid = 4.0f * lc * (1.0f - lc);
    const float s_curve = (lum - 0.5f) * mid * micro_contrast * 0.25f;
    const float chroma = micro_contrast * 0.08f * mid;

    lr = clampf(lr + s_curve + (lr - lum) * chroma, 0.0f, 1.0f);
    lg = clampf(lg + s_curve + (lg - lum) * chroma, 0.0f, 1.0f);
    lb = clampf(lb + s_curve + (lb - lum) * chroma, 0.0f, 1.0f);
}

inline void apply_hydration_pixel(float& lr, float& lg, float& lb,
                                  float& hr, float& hg, float& hb,
                                  float strength, float glow, float warmth) {
    const float lum = luma(lr, lg, lb);
    const float mask = 0.25f + 0.75f * skin_weight(lr, lg, lb);
    const float s = strength * mask;
    const float sheen = smoothstep(0.22f, 0.72f, lum) * (1.0f - smoothstep(0.78f, 0.99f, lum));
    const float glow_add = s * glow * sheen * 0.14f;

    lr = clampf(lr + glow_add + warmth * 0.06f * s, 0.0f, 1.0f);
    lg = clampf(lg + glow_add * 0.96f + warmth * 0.015f * s, 0.0f, 1.0f);
    lb = clampf(lb + glow_add * 0.94f - warmth * 0.03f * s, 0.0f, 1.0f);

    const float pos_h = std::max(0.0f, luma(hr, hg, hb));
    const float spec_boost = 1.0f + s * glow * smoothstep(0.005f, 0.05f, pos_h) * 0.35f;
    hr *= spec_boost;
    hg *= spec_boost;
    hb *= spec_boost;
}

inline void apply_skin_tone_pixel(float& r, float& g, float& b,
                                  bool has_mask, float mask_val,
                                  const SkinToneParams& params) {
    const float mw = protect_mask(r, g, b, has_mask, mask_val, params.skin_protect);
    const float lum = luma(r, g, b);
    const float even_k = clampf(params.evenness, 0.0f, 1.0f) * mw * 0.35f;
    const float er = r + (clampf(lum * 1.12f, 0.0f, 1.0f) - r) * even_k;
    const float eg = g + (clampf(lum * 0.96f, 0.0f, 1.0f) - g) * even_k;
    const float eb = b + (clampf(lum * 0.84f, 0.0f, 1.0f) - b) * even_k;

    const float h = params.hue_shift * mw * 0.16f;
    const float w = params.warmth * mw * 0.14f;
    const float sat = 1.0f + params.saturation * mw * 0.55f;

    const float r1 = er + w * 0.85f + h * 0.50f;
    const float g1 = eg + w * 0.10f - h * 0.45f;
    const float b1 = eb - w * 0.75f + h * 0.15f;
    const float l1 = luma(r1, g1, b1);

    r = clampf(l1 + (r1 - l1) * sat, 0.0f, 1.0f);
    g = clampf(l1 + (g1 - l1) * sat, 0.0f, 1.0f);
    b = clampf(l1 + (b1 - l1) * sat, 0.0f, 1.0f);
}

inline void apply_whitening_pixel(float& r, float& g, float& b,
                                  bool has_mask, float mask_val,
                                  const WhiteningParams& params) {
    const float mw = protect_mask(r, g, b, has_mask, mask_val, params.skin_protect);
    const float s = clampf(params.strength, 0.0f, 1.0f) * mw;
    const float dy = clampf(params.deyellow, 0.0f, 1.0f) * mw;
    const float lum = luma(r, g, b);
    const float lift = s * 0.22f * (1.0f - clampf(lum, 0.0f, 1.0f)) *
                       (0.35f + 0.65f * smoothstep(0.04f, 0.25f, lum));
    const float y_ex = std::max(0.0f, 0.5f * (r + g) - b);
    const float de_y = dy * 0.28f * y_ex;

    r = clampf(r + lift * 0.96f - de_y * 0.25f, 0.0f, 1.0f);
    g = clampf(g + lift * 0.98f - de_y * 0.15f, 0.0f, 1.0f);
    b = clampf(b + lift * 1.08f + de_y * 0.75f, 0.0f, 1.0f);
}

inline void apply_rosiness_pixel(float& r, float& g, float& b,
                                 bool has_mask, float mask_val,
                                 const RosinessParams& params) {
    const float mw = protect_mask(r, g, b, has_mask, mask_val, params.skin_protect);
    const float lc = clampf(luma(r, g, b), 0.0f, 1.0f);
    const float mid = 4.0f * lc * (1.0f - lc);
    const float s = clampf(params.strength, 0.0f, 1.0f) * mw *
                    (0.55f + 0.45f * mid) *
                    (1.0f + 0.35f * clampf(params.cheek_focus, 0.0f, 1.0f));

    r = clampf(r + s * 0.12f * (1.0f - r * 0.5f), 0.0f, 1.0f);
    g = clampf(g - s * 0.025f * g, 0.0f, 1.0f);
    b = clampf(b + s * 0.030f * (1.0f - b * 0.5f), 0.0f, 1.0f);
}

inline void apply_brightening_pixel(float& r, float& g, float& b,
                                    bool has_mask, float mask_val,
                                    const BrighteningParams& params) {
    const float mw = protect_mask(r, g, b, has_mask, mask_val, params.skin_protect);
    const float lum = clampf(luma(r, g, b), 0.0f, 1.0f);
    const float s = clampf(params.strength, -1.0f, 1.0f) * mw;
    const float sh = clampf(params.shadow_lift, 0.0f, 1.0f) * mw;
    const float hp = clampf(params.highlight_protect, 0.0f, 1.0f);
    const float hl_damp = 1.0f - hp * smoothstep(0.55f, 0.98f, lum);
    const float sh_boost = sh * 0.24f * (1.0f - lum) * (1.0f - lum);
    const float ev_gain = (s >= 0.0f) ? (1.0f + s * 0.55f * hl_damp) : (1.0f / (1.0f - s * 0.65f));

    r = clampf(r * ev_gain + sh_boost, 0.0f, 1.0f);
    g = clampf(g * ev_gain + sh_boost, 0.0f, 1.0f);
    b = clampf(b * ev_gain + sh_boost, 0.0f, 1.0f);
}

std::vector<float> build_gaussian_weights(float sigma, int32_t radius) {
    std::vector<float> weights(static_cast<size_t>(2 * radius + 1), 0.0f);
    if (radius <= 0) {
        weights[0] = 1.0f;
        return weights;
    }
    const float safe_sigma = std::max(0.1f, sigma);
    const float inv_2sigma2 = 0.5f / (safe_sigma * safe_sigma);
    double sum = 0.0;
    for (int32_t k = -radius; k <= radius; ++k) {
        float w = std::exp(-static_cast<float>(k * k) * inv_2sigma2);
        weights[static_cast<size_t>(k + radius)] = w;
        sum += static_cast<double>(w);
    }
    const double inv_sum = sum > 0.0 ? (1.0 / sum) : 1.0;
    for (float& w : weights) {
        w = static_cast<float>(static_cast<double>(w) * inv_sum);
    }
    return weights;
}

void validate_rgba(const ImageBuffer& buf, const char* op, const char* role) {
    if (buf.channels() != 4) {
        throw std::runtime_error(std::string(op) + ": " + role + " must have 4 channels (RGBA32F)");
    }
    if (!buf.has_host_memory()) {
        throw std::runtime_error(std::string(op) + ": " + role + " has no host memory");
    }
}

void validate_same_size(const ImageBuffer& a, const ImageBuffer& b, const char* op) {
    if (a.width() != b.width() || a.height() != b.height()) {
        throw std::runtime_error(std::string(op) + ": image dimensions mismatch");
    }
}

class CpuBackend final : public ComputeBackend {
public:
    explicit CpuBackend(uint32_t num_threads)
        : pool_(std::make_unique<ThreadPool>(num_threads)) {
        device_info_ = "Multi-threaded CPU (" + std::to_string(pool_->thread_count()) + " worker threads)";
    }

    BackendType type() const override { return BackendType::CPU; }
    std::string name() const override { return "CPU"; }
    std::string device_info() const override { return device_info_; }
    bool is_available() const override { return true; }

    ImagePtr create_buffer(int32_t width, int32_t height, HostBufferPool& host_pool,
                           bool device_only) override {
        (void)device_only;
        return host_pool.acquire(width, height, 4, true);
    }

    void ensure_device(const ImageBuffer& buffer) override {
        if (!buffer.has_host_memory()) {
            buffer.allocate_host_memory();
        }
    }

    void ensure_host(const ImageBuffer& buffer) override {
        if (!buffer.has_host_memory()) {
            buffer.allocate_host_memory();
        }
    }

    MemoryStats device_memory_stats() const override { return MemoryStats{}; }
    TransferStats transfer_stats() const override { return TransferStats{}; }
    void reset_stats() override {}
    void clear_pool() override {}
    void synchronize() override {}

    void frequency_split(const ImageBuffer& src,
                         ImageBuffer& out_low,
                         ImageBuffer& out_high,
                         const FrequencySplitParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        if (!out_low.has_host_memory()) out_low.allocate_host_memory();
        if (!out_high.has_host_memory()) out_high.allocate_host_memory();
        validate_rgba(src, "CpuBackend::frequency_split", "src");
        validate_rgba(out_low, "CpuBackend::frequency_split", "out_low");
        validate_rgba(out_high, "CpuBackend::frequency_split", "out_high");
        validate_same_size(src, out_low, "CpuBackend::frequency_split");
        validate_same_size(src, out_high, "CpuBackend::frequency_split");

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const int32_t r = std::min<int32_t>(48, resolve_gaussian_radius(params.sigma, params.radius));
        const float* src_ptr = src.host_data();
        float* low_ptr = out_low.host_data();
        float* high_ptr = out_high.host_data();

        if (r <= 0) {
            pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
                const Rect& rect = tiles[t_idx].output_rect;
                for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                    for (int32_t x = rect.x; x < rect.right(); ++x) {
                        const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                        low_ptr[idx + 0] = src_ptr[idx + 0];
                        low_ptr[idx + 1] = src_ptr[idx + 1];
                        low_ptr[idx + 2] = src_ptr[idx + 2];
                        low_ptr[idx + 3] = src_ptr[idx + 3];
                        high_ptr[idx + 0] = 0.0f;
                        high_ptr[idx + 1] = 0.0f;
                        high_ptr[idx + 2] = 0.0f;
                        high_ptr[idx + 3] = src_ptr[idx + 3];
                    }
                }
            });
            out_low.mark_host_modified();
            out_high.mark_host_modified();
            return;
        }

        const std::vector<float> weights = build_gaussian_weights(params.sigma, r);
        const float* w_ptr = weights.data();

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            const int32_t x0 = rect.x;
            const int32_t x1 = rect.right();
            const int32_t y0 = rect.y;
            const int32_t y1 = rect.bottom();
            const int32_t tile_w = x1 - x0;

            const int32_t y_start = std::max<int32_t>(0, y0 - r);
            const int32_t y_end = std::min<int32_t>(H, y1 + r);
            const int32_t scratch_h = y_end - y_start;

            // Per-thread scratch reuse to avoid per-tile heap allocation churn.
            thread_local std::vector<float> scratch;
            const size_t needed = static_cast<size_t>(tile_w) * static_cast<size_t>(scratch_h) * 4;
            if (scratch.size() < needed) {
                scratch.resize(needed);
            }
            float* s_ptr = scratch.data();

            // Pass H: horizontal Gaussian blur with symmetric pair folding and branchless interior.
            const float w0 = w_ptr[r];
            const int32_t inner_x0 = std::max(x0, r);
            const int32_t inner_x1 = std::min(x1, W - r);
            for (int32_t y = y_start; y < y_end; ++y) {
                const float* src_row = src_ptr + static_cast<size_t>(y) * static_cast<size_t>(W) * 4;
                float* dst_row = s_ptr + static_cast<size_t>(y - y_start) * static_cast<size_t>(tile_w) * 4;
                auto blur_h_clamped = [&](int32_t x) {
                    const float* p0 = src_row + static_cast<size_t>(x) * 4;
                    float sr = p0[0] * w0;
                    float sg = p0[1] * w0;
                    float sb = p0[2] * w0;
                    for (int32_t k = 1; k <= r; ++k) {
                        const float wk = w_ptr[r + k];
                        const float* pn = src_row + static_cast<size_t>(clampi(x - k, 0, W - 1)) * 4;
                        const float* pp = src_row + static_cast<size_t>(clampi(x + k, 0, W - 1)) * 4;
                        sr += (pn[0] + pp[0]) * wk;
                        sg += (pn[1] + pp[1]) * wk;
                        sb += (pn[2] + pp[2]) * wk;
                    }
                    float* d = dst_row + static_cast<size_t>(x - x0) * 4;
                    d[0] = sr;
                    d[1] = sg;
                    d[2] = sb;
                    d[3] = p0[3];
                };
                if (inner_x0 < inner_x1) {
                    for (int32_t x = x0; x < inner_x0; ++x) {
                        blur_h_clamped(x);
                    }
                    for (int32_t x = inner_x0; x < inner_x1; ++x) {
                        const float* p0 = src_row + static_cast<size_t>(x) * 4;
                        float sr = p0[0] * w0;
                        float sg = p0[1] * w0;
                        float sb = p0[2] * w0;
                        for (int32_t k = 1; k <= r; ++k) {
                            const float wk = w_ptr[r + k];
                            const float* pn = p0 - static_cast<size_t>(k) * 4;
                            const float* pp = p0 + static_cast<size_t>(k) * 4;
                            sr += (pn[0] + pp[0]) * wk;
                            sg += (pn[1] + pp[1]) * wk;
                            sb += (pn[2] + pp[2]) * wk;
                        }
                        float* d = dst_row + static_cast<size_t>(x - x0) * 4;
                        d[0] = sr;
                        d[1] = sg;
                        d[2] = sb;
                        d[3] = p0[3];
                    }
                    for (int32_t x = inner_x1; x < x1; ++x) {
                        blur_h_clamped(x);
                    }
                } else {
                    for (int32_t x = x0; x < x1; ++x) {
                        blur_h_clamped(x);
                    }
                }
            }

            // Pass V: vertical Gaussian blur over [y0, y1) with precomputed row pointers & symmetric pairs.
            const float* v_rows[97];  // 2 * 48 + 1 max
            for (int32_t y = y0; y < y1; ++y) {
                for (int32_t k = -r; k <= r; ++k) {
                    const int32_t sy = clampi(y + k, 0, H - 1);
                    v_rows[k + r] = s_ptr + static_cast<size_t>(sy - y_start) * static_cast<size_t>(tile_w) * 4;
                }
                const float* row_c = v_rows[r];
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = x0; x < x1; ++x) {
                    const size_t lx4 = static_cast<size_t>(x - x0) * 4;
                    float br = row_c[lx4 + 0] * w0;
                    float bg = row_c[lx4 + 1] * w0;
                    float bb = row_c[lx4 + 2] * w0;
                    for (int32_t k = 1; k <= r; ++k) {
                        const float wk = w_ptr[r + k];
                        const float* rn = v_rows[r - k] + lx4;
                        const float* rp = v_rows[r + k] + lx4;
                        br += (rn[0] + rp[0]) * wk;
                        bg += (rn[1] + rp[1]) * wk;
                        bb += (rn[2] + rp[2]) * wk;
                    }
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                    const float sr = src_ptr[idx + 0];
                    const float sg = src_ptr[idx + 1];
                    const float sb = src_ptr[idx + 2];
                    const float sa = src_ptr[idx + 3];

                    low_ptr[idx + 0] = br;
                    low_ptr[idx + 1] = bg;
                    low_ptr[idx + 2] = bb;
                    low_ptr[idx + 3] = sa;

                    high_ptr[idx + 0] = sr - br;
                    high_ptr[idx + 1] = sg - bg;
                    high_ptr[idx + 2] = sb - bb;
                    high_ptr[idx + 3] = sa;
                }
            }
        });

        out_low.mark_host_modified();
        out_high.mark_host_modified();
    }

    void skin_smoothing(const ImageBuffer& in_low,
                        const ImageBuffer& in_high,
                        ImageBuffer& out_low,
                        ImageBuffer& out_high,
                        const SkinSmoothingParams& params,
                        int32_t tile_size,
                        const Rect& roi) override {
        if (!out_low.has_host_memory()) out_low.allocate_host_memory();
        if (!out_high.has_host_memory()) out_high.allocate_host_memory();
        validate_rgba(in_low, "CpuBackend::skin_smoothing", "in_low");
        validate_rgba(in_high, "CpuBackend::skin_smoothing", "in_high");
        validate_rgba(out_low, "CpuBackend::skin_smoothing", "out_low");
        validate_rgba(out_high, "CpuBackend::skin_smoothing", "out_high");
        validate_same_size(in_low, in_high, "CpuBackend::skin_smoothing");
        validate_same_size(in_low, out_low, "CpuBackend::skin_smoothing");
        validate_same_size(in_low, out_high, "CpuBackend::skin_smoothing");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const int32_t r = clampi(params.radius, 0, 6);
        const float spatial_sigma = std::max(1.0f, 0.75f * static_cast<float>(r));
        const float inv_2sp = 0.5f / (spatial_sigma * spatial_sigma);
        const float rs = std::max(0.005f, params.range_sigma);
        const float inv_2rg = 0.5f / (rs * rs);
        const float strength = clampf(params.strength, 0.0f, 1.0f);
        const float detail_preserve = clampf(params.detail_preserve, 0.0f, 1.0f);
        const float skin_protect = clampf(params.skin_protect, 0.0f, 1.0f);

        const float* in_low_ptr = in_low.host_data();
        const float* in_high_ptr = in_high.host_data();
        float* out_low_ptr = out_low.host_data();
        float* out_high_ptr = out_high.host_data();

        // Precompute (2r+1)x(2r+1) spatial Gaussian kernel & 2049-entry range LUT (max err < 8e-6).
        const int32_t diam = 2 * r + 1;
        float spatial_w[13 * 13]{};
        for (int32_t dy = -r; dy <= r; ++dy) {
            for (int32_t dx = -r; dx <= r; ++dx) {
                const float dist2 = static_cast<float>(dx * dx + dy * dy);
                spatial_w[(dy + r) * diam + (dx + r)] = std::exp(-dist2 * inv_2sp);
            }
        }
        constexpr int32_t kRangeLutN = 2048;
        constexpr float kRangeLutMax = 16.0f;
        constexpr float kRangeLutScale = static_cast<float>(kRangeLutN) / kRangeLutMax;
        constexpr float kRangeLutStep = kRangeLutMax / static_cast<float>(kRangeLutN);
        float range_lut[kRangeLutN + 1];
        for (int32_t i = 0; i <= kRangeLutN; ++i) {
            range_lut[i] = std::exp(-static_cast<float>(i) * kRangeLutStep);
        }

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            const float* s_rows[13]{};
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                for (int32_t dy = -r; dy <= r; ++dy) {
                    const int32_t sy = clampi(y + dy, 0, H - 1);
                    s_rows[dy + r] = in_low_ptr + static_cast<size_t>(sy) * static_cast<size_t>(W) * 4;
                }
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                    const float cr = in_low_ptr[idx + 0];
                    const float cg = in_low_ptr[idx + 1];
                    const float cb = in_low_ptr[idx + 2];
                    const float ca = in_low_ptr[idx + 3];

                    const float mask = (1.0f - skin_protect) + skin_protect * skin_weight(cr, cg, cb);
                    const float alpha = strength * mask;

                    if (alpha <= 1e-6f) {
                        out_low_ptr[idx + 0] = cr;
                        out_low_ptr[idx + 1] = cg;
                        out_low_ptr[idx + 2] = cb;
                        out_low_ptr[idx + 3] = ca;
                        out_high_ptr[idx + 0] = in_high_ptr[idx + 0];
                        out_high_ptr[idx + 1] = in_high_ptr[idx + 1];
                        out_high_ptr[idx + 2] = in_high_ptr[idx + 2];
                        out_high_ptr[idx + 3] = in_high_ptr[idx + 3];
                        continue;
                    }

                    float sum_r = 0.0f;
                    float sum_g = 0.0f;
                    float sum_b = 0.0f;
                    float sum_w = 0.0f;

                    const bool x_interior = (x >= r && x + r < W);
                    if (x_interior) {
                        for (int32_t dy = 0; dy < diam; ++dy) {
                            const float* p_row = s_rows[dy] + static_cast<size_t>(x - r) * 4;
                            const float* sw_row = spatial_w + dy * diam;
                            for (int32_t dx = 0; dx < diam; ++dx) {
                                const float* p = p_row + static_cast<size_t>(dx) * 4;
                                const float nr = p[0];
                                const float ng = p[1];
                                const float nb = p[2];
                                const float dr = nr - cr;
                                const float dg = ng - cg;
                                const float db = nb - cb;
                                const float u = (dr * dr + dg * dg + db * db) * inv_2rg;
                                float rw = 0.0f;
                                if (u < kRangeLutMax) {
                                    const float fidx = u * kRangeLutScale;
                                    const int32_t i0 = static_cast<int32_t>(fidx);
                                    rw = range_lut[i0] + (range_lut[i0 + 1] - range_lut[i0]) * (fidx - static_cast<float>(i0));
                                }
                                const float w = sw_row[dx] * rw;
                                sum_r += nr * w;
                                sum_g += ng * w;
                                sum_b += nb * w;
                                sum_w += w;
                            }
                        }
                    } else {
                        for (int32_t dy = 0; dy < diam; ++dy) {
                            const float* s_row = s_rows[dy];
                            const float* sw_row = spatial_w + dy * diam;
                            for (int32_t dx = -r; dx <= r; ++dx) {
                                const int32_t sx = clampi(x + dx, 0, W - 1);
                                const float* p = s_row + static_cast<size_t>(sx) * 4;
                                const float nr = p[0];
                                const float ng = p[1];
                                const float nb = p[2];
                                const float dr = nr - cr;
                                const float dg = ng - cg;
                                const float db = nb - cb;
                                const float u = (dr * dr + dg * dg + db * db) * inv_2rg;
                                float rw = 0.0f;
                                if (u < kRangeLutMax) {
                                    const float fidx = u * kRangeLutScale;
                                    const int32_t i0 = static_cast<int32_t>(fidx);
                                    rw = range_lut[i0] + (range_lut[i0 + 1] - range_lut[i0]) * (fidx - static_cast<float>(i0));
                                }
                                const float w = sw_row[dx + r] * rw;
                                sum_r += nr * w;
                                sum_g += ng * w;
                                sum_b += nb * w;
                                sum_w += w;
                            }
                        }
                    }

                    const float inv_w = sum_w > 1e-8f ? (1.0f / sum_w) : 1.0f;
                    const float br = sum_w > 1e-8f ? (sum_r * inv_w) : cr;
                    const float bg = sum_w > 1e-8f ? (sum_g * inv_w) : cg;
                    const float bb = sum_w > 1e-8f ? (sum_b * inv_w) : cb;

                    out_low_ptr[idx + 0] = cr + (br - cr) * alpha;
                    out_low_ptr[idx + 1] = cg + (bg - cg) * alpha;
                    out_low_ptr[idx + 2] = cb + (bb - cb) * alpha;
                    out_low_ptr[idx + 3] = ca;

                    const float hr = in_high_ptr[idx + 0];
                    const float hg = in_high_ptr[idx + 1];
                    const float hb = in_high_ptr[idx + 2];
                    const float ha = in_high_ptr[idx + 3];

                    const float h_mag = std::sqrt(hr * hr + hg * hg + hb * hb);
                    const float blemish = smoothstep(0.015f, 0.09f, h_mag);
                    const float h_atten = alpha * (1.0f - detail_preserve * (1.0f - 0.65f * blemish));
                    const float h_scale = 1.0f - clampf(h_atten, 0.0f, 0.9f);

                    out_high_ptr[idx + 0] = hr * h_scale;
                    out_high_ptr[idx + 1] = hg * h_scale;
                    out_high_ptr[idx + 2] = hb * h_scale;
                    out_high_ptr[idx + 3] = ha;
                }
            }
        });

        out_low.mark_host_modified();
        out_high.mark_host_modified();
    }

    void texture_enhance(const ImageBuffer& in_low,
                         const ImageBuffer& in_high,
                         ImageBuffer& out_low,
                         ImageBuffer& out_high,
                         const TextureEnhanceParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        if (!out_low.has_host_memory()) out_low.allocate_host_memory();
        if (!out_high.has_host_memory()) out_high.allocate_host_memory();
        validate_rgba(in_low, "CpuBackend::texture_enhance", "in_low");
        validate_rgba(in_high, "CpuBackend::texture_enhance", "in_high");
        validate_rgba(out_low, "CpuBackend::texture_enhance", "out_low");
        validate_rgba(out_high, "CpuBackend::texture_enhance", "out_high");
        validate_same_size(in_low, in_high, "CpuBackend::texture_enhance");
        validate_same_size(in_low, out_low, "CpuBackend::texture_enhance");
        validate_same_size(in_low, out_high, "CpuBackend::texture_enhance");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float strength = params.strength;
        const float micro_contrast = params.micro_contrast;
        const float halo_k = std::max(0.0f, params.halo_limit) * 8.0f;

        const float* in_low_ptr = in_low.host_data();
        const float* in_high_ptr = in_high.host_data();
        float* out_low_ptr = out_low.host_data();
        float* out_high_ptr = out_high.host_data();

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;

                    float lr = in_low_ptr[idx + 0];
                    float lg = in_low_ptr[idx + 1];
                    float lb = in_low_ptr[idx + 2];
                    const float la = in_low_ptr[idx + 3];

                    float hr = in_high_ptr[idx + 0];
                    float hg = in_high_ptr[idx + 1];
                    float hb = in_high_ptr[idx + 2];
                    const float ha = in_high_ptr[idx + 3];

                    apply_texture_enhance_pixel(lr, lg, lb, hr, hg, hb,
                                                strength, micro_contrast, halo_k);

                    out_low_ptr[idx + 0] = lr;
                    out_low_ptr[idx + 1] = lg;
                    out_low_ptr[idx + 2] = lb;
                    out_low_ptr[idx + 3] = la;

                    out_high_ptr[idx + 0] = hr;
                    out_high_ptr[idx + 1] = hg;
                    out_high_ptr[idx + 2] = hb;
                    out_high_ptr[idx + 3] = ha;
                }
            }
        });

        out_low.mark_host_modified();
        out_high.mark_host_modified();
    }

    void hydration(const ImageBuffer& in_low,
                   const ImageBuffer& in_high,
                   ImageBuffer& out_low,
                   ImageBuffer& out_high,
                   const HydrationParams& params,
                   int32_t tile_size,
                   const Rect& roi) override {
        if (!out_low.has_host_memory()) out_low.allocate_host_memory();
        if (!out_high.has_host_memory()) out_high.allocate_host_memory();
        validate_rgba(in_low, "CpuBackend::hydration", "in_low");
        validate_rgba(in_high, "CpuBackend::hydration", "in_high");
        validate_rgba(out_low, "CpuBackend::hydration", "out_low");
        validate_rgba(out_high, "CpuBackend::hydration", "out_high");
        validate_same_size(in_low, in_high, "CpuBackend::hydration");
        validate_same_size(in_low, out_low, "CpuBackend::hydration");
        validate_same_size(in_low, out_high, "CpuBackend::hydration");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float strength = clampf(params.strength, 0.0f, 1.0f);
        const float glow = clampf(params.glow, 0.0f, 1.0f);
        const float warmth = params.warmth;

        const float* in_low_ptr = in_low.host_data();
        const float* in_high_ptr = in_high.host_data();
        float* out_low_ptr = out_low.host_data();
        float* out_high_ptr = out_high.host_data();

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;

                    float lr = in_low_ptr[idx + 0];
                    float lg = in_low_ptr[idx + 1];
                    float lb = in_low_ptr[idx + 2];
                    const float la = in_low_ptr[idx + 3];

                    float hr = in_high_ptr[idx + 0];
                    float hg = in_high_ptr[idx + 1];
                    float hb = in_high_ptr[idx + 2];
                    const float ha = in_high_ptr[idx + 3];

                    apply_hydration_pixel(lr, lg, lb, hr, hg, hb, strength, glow, warmth);

                    out_low_ptr[idx + 0] = lr;
                    out_low_ptr[idx + 1] = lg;
                    out_low_ptr[idx + 2] = lb;
                    out_low_ptr[idx + 3] = la;

                    out_high_ptr[idx + 0] = hr;
                    out_high_ptr[idx + 1] = hg;
                    out_high_ptr[idx + 2] = hb;
                    out_high_ptr[idx + 3] = ha;
                }
            }
        });

        out_low.mark_host_modified();
        out_high.mark_host_modified();
    }

    void frequency_merge(const ImageBuffer& in_low,
                         const ImageBuffer& in_high,
                         ImageBuffer& out_image,
                         const FrequencyMergeParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        if (!out_image.has_host_memory()) out_image.allocate_host_memory();
        validate_rgba(in_low, "CpuBackend::frequency_merge", "in_low");
        validate_rgba(in_high, "CpuBackend::frequency_merge", "in_high");
        validate_rgba(out_image, "CpuBackend::frequency_merge", "out_image");
        validate_same_size(in_low, in_high, "CpuBackend::frequency_merge");
        validate_same_size(in_low, out_image, "CpuBackend::frequency_merge");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float op = clampf(params.opacity, 0.0f, 1.0f);
        const float inv_op = 1.0f - op;

        const float* in_low_ptr = in_low.host_data();
        const float* in_high_ptr = in_high.host_data();
        float* out_ptr = out_image.host_data();

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;

                    const float lr = in_low_ptr[idx + 0];
                    const float lg = in_low_ptr[idx + 1];
                    const float lb = in_low_ptr[idx + 2];
                    const float la = in_low_ptr[idx + 3];

                    const float hr = in_high_ptr[idx + 0];
                    const float hg = in_high_ptr[idx + 1];
                    const float hb = in_high_ptr[idx + 2];

                    const float rr = clampf(lr + hr, 0.0f, 1.0f);
                    const float rg = clampf(lg + hg, 0.0f, 1.0f);
                    const float rb = clampf(lb + hb, 0.0f, 1.0f);

                    out_ptr[idx + 0] = clampf(lr * inv_op + rr * op, 0.0f, 1.0f);
                    out_ptr[idx + 1] = clampf(lg * inv_op + rg * op, 0.0f, 1.0f);
                    out_ptr[idx + 2] = clampf(lb * inv_op + rb * op, 0.0f, 1.0f);
                    out_ptr[idx + 3] = la;
                }
            }
        });

        out_image.mark_host_modified();
    }

    void skin_tone(const ImageBuffer& src,
                   const ImageBuffer* mask,
                   ImageBuffer& out_image,
                   const SkinToneParams& params,
                   int32_t tile_size,
                   const Rect& roi) override {
        run_color_op(src, mask, out_image, "CpuBackend::skin_tone", tile_size, roi,
                     [&](float& r, float& g, float& b, bool has_mask, float mask_val) {
                         apply_skin_tone_pixel(r, g, b, has_mask, mask_val, params);
                     });
    }

    void whitening(const ImageBuffer& src,
                   const ImageBuffer* mask,
                   ImageBuffer& out_image,
                   const WhiteningParams& params,
                   int32_t tile_size,
                   const Rect& roi) override {
        run_color_op(src, mask, out_image, "CpuBackend::whitening", tile_size, roi,
                     [&](float& r, float& g, float& b, bool has_mask, float mask_val) {
                         apply_whitening_pixel(r, g, b, has_mask, mask_val, params);
                     });
    }

    void rosiness(const ImageBuffer& src,
                  const ImageBuffer* mask,
                  ImageBuffer& out_image,
                  const RosinessParams& params,
                  int32_t tile_size,
                  const Rect& roi) override {
        run_color_op(src, mask, out_image, "CpuBackend::rosiness", tile_size, roi,
                     [&](float& r, float& g, float& b, bool has_mask, float mask_val) {
                         apply_rosiness_pixel(r, g, b, has_mask, mask_val, params);
                     });
    }

    void brightening(const ImageBuffer& src,
                     const ImageBuffer* mask,
                     ImageBuffer& out_image,
                     const BrighteningParams& params,
                     int32_t tile_size,
                     const Rect& roi) override {
        run_color_op(src, mask, out_image, "CpuBackend::brightening", tile_size, roi,
                     [&](float& r, float& g, float& b, bool has_mask, float mask_val) {
                         apply_brightening_pixel(r, g, b, has_mask, mask_val, params);
                     });
    }

    void warp_bicubic(const ImageBuffer& src,
                      ImageBuffer& out_image,
                      const WarpParams& params,
                      int32_t tile_size,
                      const Rect& roi) override {
        if (!out_image.has_host_memory()) out_image.allocate_host_memory();
        validate_rgba(src, "CpuBackend::warp_bicubic", "src");
        validate_rgba(out_image, "CpuBackend::warp_bicubic", "out_image");
        validate_same_size(src, out_image, "CpuBackend::warp_bicubic");

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float* src_ptr = src.host_data();
        float* out_ptr = out_image.host_data();

        if (params.control_points.empty()) {
            pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
                const Rect& rect = tiles[t_idx].output_rect;
                for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                    for (int32_t x = rect.x; x < rect.right(); ++x) {
                        const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                        out_ptr[idx + 0] = src_ptr[idx + 0];
                        out_ptr[idx + 1] = src_ptr[idx + 1];
                        out_ptr[idx + 2] = src_ptr[idx + 2];
                        out_ptr[idx + 3] = src_ptr[idx + 3];
                    }
                }
            });
            out_image.mark_host_modified();
            return;
        }

        const float inv_w = 1.0f / static_cast<float>(W);
        const float inv_h = 1.0f / static_cast<float>(H);
        const float fw = static_cast<float>(W);
        const float fh = static_cast<float>(H);
        const float aspect = fw / static_cast<float>(std::max<int32_t>(1, H));

        struct PrecompWarpPoint {
            float dst_x;
            float dst_y;
            float disp_x;
            float disp_y;
            float r2;
            float inv_r;
            float weight;
        };
        std::vector<PrecompWarpPoint> precomp_pts;
        precomp_pts.reserve(params.control_points.size());
        for (const WarpControlPoint& c : params.control_points) {
            if (c.radius > 1e-6f && std::fabs(c.weight) > 0.0f) {
                precomp_pts.push_back(PrecompWarpPoint{
                    c.dst_x,
                    c.dst_y,
                    c.src_x - c.dst_x,
                    c.src_y - c.dst_y,
                    c.radius * c.radius,
                    1.0f / c.radius,
                    c.weight
                });
            }
        }

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            const float u_min = (static_cast<float>(rect.x) + 0.5f) * inv_w;
            const float u_max = (static_cast<float>(rect.right() - 1) + 0.5f) * inv_w;
            const float v_min = (static_cast<float>(rect.y) + 0.5f) * inv_h;
            const float v_max = (static_cast<float>(rect.bottom() - 1) + 0.5f) * inv_h;

            // Cull control points whose influence circle cannot intersect this tile.
            std::vector<PrecompWarpPoint> active_pts;
            active_pts.reserve(precomp_pts.size());
            for (const PrecompWarpPoint& c : precomp_pts) {
                const float cu = clampf(c.dst_x, u_min, u_max);
                const float cv = clampf(c.dst_y, v_min, v_max);
                const float dx = (cu - c.dst_x) * aspect;
                const float dy = cv - c.dst_y;
                if (dx * dx + dy * dy < c.r2) {
                    active_pts.push_back(c);
                }
            }

            // Fast path: tile completely outside every control point's influence radius.
            if (active_pts.empty()) {
                for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                    for (int32_t x = rect.x; x < rect.right(); ++x) {
                        const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                        out_ptr[idx + 0] = clampf(src_ptr[idx + 0], 0.0f, 1.0f);
                        out_ptr[idx + 1] = clampf(src_ptr[idx + 1], 0.0f, 1.0f);
                        out_ptr[idx + 2] = clampf(src_ptr[idx + 2], 0.0f, 1.0f);
                        out_ptr[idx + 3] = clampf(src_ptr[idx + 3], 0.0f, 1.0f);
                    }
                }
                return;
            }

            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                const float v = (static_cast<float>(y) + 0.5f) * inv_h;
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) * inv_w;
                    float du = 0.0f;
                    float dv = 0.0f;
                    for (const PrecompWarpPoint& c : active_pts) {
                        const float dx = (u - c.dst_x) * aspect;
                        const float dy = v - c.dst_y;
                        const float d2 = dx * dx + dy * dy;
                        if (d2 < c.r2) {
                            const float rn = std::sqrt(d2) * c.inv_r;
                            const float t = 1.0f - rn;
                            const float t2 = t * t;
                            const float w = t2 * t2 * (4.0f * rn + 1.0f) * c.weight;
                            du += w * c.disp_x;
                            dv += w * c.disp_y;
                        }
                    }

                    const size_t out_idx = (row_off + static_cast<size_t>(x)) * 4;
                    if (du == 0.0f && dv == 0.0f) {
                        out_ptr[out_idx + 0] = clampf(src_ptr[out_idx + 0], 0.0f, 1.0f);
                        out_ptr[out_idx + 1] = clampf(src_ptr[out_idx + 1], 0.0f, 1.0f);
                        out_ptr[out_idx + 2] = clampf(src_ptr[out_idx + 2], 0.0f, 1.0f);
                        out_ptr[out_idx + 3] = clampf(src_ptr[out_idx + 3], 0.0f, 1.0f);
                        continue;
                    }

                    const float sx = (u + du) * fw - 0.5f;
                    const float sy = (v + dv) * fh - 0.5f;
                    const float fx = std::floor(sx);
                    const float fy = std::floor(sy);
                    const float tx = sx - fx;
                    const float ty = sy - fy;
                    const int32_t ix = static_cast<int32_t>(fx);
                    const int32_t iy = static_cast<int32_t>(fy);

                    const float tx2 = tx * tx;
                    const float tx3 = tx2 * tx;
                    const float wx[4] = {
                        -0.5f * tx + tx2 - 0.5f * tx3,
                        1.0f - 2.5f * tx2 + 1.5f * tx3,
                        0.5f * tx + 2.0f * tx2 - 1.5f * tx3,
                        -0.5f * tx2 + 0.5f * tx3
                    };

                    const float ty2 = ty * ty;
                    const float ty3 = ty2 * ty;
                    const float wy[4] = {
                        -0.5f * ty + ty2 - 0.5f * ty3,
                        1.0f - 2.5f * ty2 + 1.5f * ty3,
                        0.5f * ty + 2.0f * ty2 - 1.5f * ty3,
                        -0.5f * ty2 + 0.5f * ty3
                    };

                    float sr = 0.0f;
                    float sg = 0.0f;
                    float sb = 0.0f;
                    float sa = 0.0f;
                    if (ix >= 1 && ix + 2 < W && iy >= 1 && iy + 2 < H) {
                        for (int32_t ky = 0; ky < 4; ++ky) {
                            const float* s_row = src_ptr +
                                (static_cast<size_t>(iy + ky - 1) * static_cast<size_t>(W) +
                                 static_cast<size_t>(ix - 1)) * 4;
                            const float w_y = wy[ky];
                            for (int32_t kx = 0; kx < 4; ++kx) {
                                const float w = wx[kx] * w_y;
                                const float* p = s_row + static_cast<size_t>(kx) * 4;
                                sr += p[0] * w;
                                sg += p[1] * w;
                                sb += p[2] * w;
                                sa += p[3] * w;
                            }
                        }
                    } else {
                        for (int32_t ky = 0; ky < 4; ++ky) {
                            const int32_t sy_k = clampi(iy + ky - 1, 0, H - 1);
                            const float* s_row = src_ptr + static_cast<size_t>(sy_k) * static_cast<size_t>(W) * 4;
                            const float w_y = wy[ky];
                            for (int32_t kx = 0; kx < 4; ++kx) {
                                const int32_t sx_k = clampi(ix + kx - 1, 0, W - 1);
                                const float w = wx[kx] * w_y;
                                const float* p = s_row + static_cast<size_t>(sx_k) * 4;
                                sr += p[0] * w;
                                sg += p[1] * w;
                                sb += p[2] * w;
                                sa += p[3] * w;
                            }
                        }
                    }

                    out_ptr[out_idx + 0] = clampf(sr, 0.0f, 1.0f);
                    out_ptr[out_idx + 1] = clampf(sg, 0.0f, 1.0f);
                    out_ptr[out_idx + 2] = clampf(sb, 0.0f, 1.0f);
                    out_ptr[out_idx + 3] = clampf(sa, 0.0f, 1.0f);
                }
            }
        });

        out_image.mark_host_modified();
    }

    void fused_freq_pipeline(const ImageBuffer& in_low,
                             const ImageBuffer& in_high,
                             const std::vector<FusedFreqOp>& ops,
                             const FrequencyMergeParams* merge_params,
                             ImageBuffer* out_low,
                             ImageBuffer* out_high,
                             ImageBuffer* out_image,
                             int32_t tile_size,
                             const Rect& roi) override {
        validate_rgba(in_low, "CpuBackend::fused_freq_pipeline", "in_low");
        validate_rgba(in_high, "CpuBackend::fused_freq_pipeline", "in_high");
        validate_same_size(in_low, in_high, "CpuBackend::fused_freq_pipeline");

        const bool do_merge = (merge_params != nullptr);
        float* out_img_ptr = nullptr;
        float* out_low_ptr = nullptr;
        float* out_high_ptr = nullptr;

        if (do_merge) {
            if (!out_image) {
                throw std::runtime_error("CpuBackend::fused_freq_pipeline: out_image is null when merge_params != nullptr");
            }
            if (!out_image->has_host_memory()) out_image->allocate_host_memory();
            validate_rgba(*out_image, "CpuBackend::fused_freq_pipeline", "out_image");
            validate_same_size(in_low, *out_image, "CpuBackend::fused_freq_pipeline");
            out_img_ptr = out_image->host_data();
        } else {
            if (!out_low || !out_high) {
                throw std::runtime_error("CpuBackend::fused_freq_pipeline: out_low/out_high must be non-null when merge_params == nullptr");
            }
            if (!out_low->has_host_memory()) out_low->allocate_host_memory();
            if (!out_high->has_host_memory()) out_high->allocate_host_memory();
            validate_rgba(*out_low, "CpuBackend::fused_freq_pipeline", "out_low");
            validate_rgba(*out_high, "CpuBackend::fused_freq_pipeline", "out_high");
            validate_same_size(in_low, *out_low, "CpuBackend::fused_freq_pipeline");
            validate_same_size(in_low, *out_high, "CpuBackend::fused_freq_pipeline");
            out_low_ptr = out_low->host_data();
            out_high_ptr = out_high->host_data();
        }

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float merge_op = do_merge ? clampf(merge_params->opacity, 0.0f, 1.0f) : 0.0f;
        const float merge_inv_op = 1.0f - merge_op;

        const float* in_low_ptr = in_low.host_data();
        const float* in_high_ptr = in_high.host_data();

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;

                    float lr = in_low_ptr[idx + 0];
                    float lg = in_low_ptr[idx + 1];
                    float lb = in_low_ptr[idx + 2];
                    const float la = in_low_ptr[idx + 3];

                    float hr = in_high_ptr[idx + 0];
                    float hg = in_high_ptr[idx + 1];
                    float hb = in_high_ptr[idx + 2];
                    const float ha = in_high_ptr[idx + 3];

                    for (const FusedFreqOp& op : ops) {
                        if (op.kind == FusedFreqOp::Kind::TextureEnhance) {
                            const float halo_k = std::max(0.0f, op.texture.halo_limit) * 8.0f;
                            apply_texture_enhance_pixel(lr, lg, lb, hr, hg, hb,
                                                        op.texture.strength,
                                                        op.texture.micro_contrast,
                                                        halo_k);
                        } else if (op.kind == FusedFreqOp::Kind::Hydration) {
                            apply_hydration_pixel(lr, lg, lb, hr, hg, hb,
                                                  clampf(op.hydration.strength, 0.0f, 1.0f),
                                                  clampf(op.hydration.glow, 0.0f, 1.0f),
                                                  op.hydration.warmth);
                        }
                    }

                    if (do_merge) {
                        const float rr = clampf(lr + hr, 0.0f, 1.0f);
                        const float rg = clampf(lg + hg, 0.0f, 1.0f);
                        const float rb = clampf(lb + hb, 0.0f, 1.0f);
                        out_img_ptr[idx + 0] = clampf(lr * merge_inv_op + rr * merge_op, 0.0f, 1.0f);
                        out_img_ptr[idx + 1] = clampf(lg * merge_inv_op + rg * merge_op, 0.0f, 1.0f);
                        out_img_ptr[idx + 2] = clampf(lb * merge_inv_op + rb * merge_op, 0.0f, 1.0f);
                        out_img_ptr[idx + 3] = la;
                    } else {
                        out_low_ptr[idx + 0] = lr;
                        out_low_ptr[idx + 1] = lg;
                        out_low_ptr[idx + 2] = lb;
                        out_low_ptr[idx + 3] = la;

                        out_high_ptr[idx + 0] = hr;
                        out_high_ptr[idx + 1] = hg;
                        out_high_ptr[idx + 2] = hb;
                        out_high_ptr[idx + 3] = ha;
                    }
                }
            }
        });

        if (do_merge) {
            out_image->mark_host_modified();
        } else {
            out_low->mark_host_modified();
            out_high->mark_host_modified();
        }
    }

    void fused_color_pipeline(const ImageBuffer& src,
                              const ImageBuffer* mask,
                              const std::vector<FusedColorOp>& ops,
                              ImageBuffer& out_image,
                              int32_t tile_size,
                              const Rect& roi) override {
        run_color_op(src, mask, out_image, "CpuBackend::fused_color_pipeline", tile_size, roi,
                     [&](float& r, float& g, float& b, bool has_mask, float mask_val) {
                         for (const FusedColorOp& op : ops) {
                             switch (op.kind) {
                                 case FusedColorOp::Kind::SkinTone:
                                     apply_skin_tone_pixel(r, g, b, has_mask, mask_val, op.skin_tone);
                                     break;
                                 case FusedColorOp::Kind::Whitening:
                                     apply_whitening_pixel(r, g, b, has_mask, mask_val, op.whitening);
                                     break;
                                 case FusedColorOp::Kind::Rosiness:
                                     apply_rosiness_pixel(r, g, b, has_mask, mask_val, op.rosiness);
                                     break;
                                 case FusedColorOp::Kind::Brightening:
                                     apply_brightening_pixel(r, g, b, has_mask, mask_val, op.brightening);
                                     break;
                             }
                         }
                     });
    }

private:
    template <typename PixelFn>
    void run_color_op(const ImageBuffer& src,
                      const ImageBuffer* mask,
                      ImageBuffer& out_image,
                      const char* op_name,
                      int32_t tile_size,
                      const Rect& roi,
                      PixelFn&& fn) {
        if (!out_image.has_host_memory()) out_image.allocate_host_memory();
        validate_rgba(src, op_name, "src");
        validate_rgba(out_image, op_name, "out_image");
        validate_same_size(src, out_image, op_name);
        if (mask != nullptr) {
            validate_rgba(*mask, op_name, "mask");
            validate_same_size(src, *mask, op_name);
        }

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float* src_ptr = src.host_data();
        const float* mask_ptr = (mask != nullptr) ? mask->host_data() : nullptr;
        const bool has_mask = (mask_ptr != nullptr);
        float* out_ptr = out_image.host_data();

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                    float r = src_ptr[idx + 0];
                    float g = src_ptr[idx + 1];
                    float b = src_ptr[idx + 2];
                    const float a = src_ptr[idx + 3];
                    const float mask_val = has_mask ? mask_ptr[idx + 0] : 0.0f;

                    fn(r, g, b, has_mask, mask_val);

                    out_ptr[idx + 0] = r;
                    out_ptr[idx + 1] = g;
                    out_ptr[idx + 2] = b;
                    out_ptr[idx + 3] = a;
                }
            }
        });

        out_image.mark_host_modified();
    }
    std::unique_ptr<ThreadPool> pool_;
    std::string device_info_;
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_backend(uint32_t num_threads) {
    return std::make_unique<CpuBackend>(num_threads);
}

}  // namespace portraitflow
