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

            // Pass H: horizontal Gaussian blur with global X boundary clamping.
            for (int32_t y = y_start; y < y_end; ++y) {
                const float* src_row = src_ptr + static_cast<size_t>(y) * static_cast<size_t>(W) * 4;
                float* dst_row = s_ptr + static_cast<size_t>(y - y_start) * static_cast<size_t>(tile_w) * 4;
                for (int32_t x = x0; x < x1; ++x) {
                    float sr = 0.0f;
                    float sg = 0.0f;
                    float sb = 0.0f;
                    for (int32_t k = -r; k <= r; ++k) {
                        const int32_t sx = clampi(x + k, 0, W - 1);
                        const float wk = w_ptr[k + r];
                        const float* p = src_row + static_cast<size_t>(sx) * 4;
                        sr += p[0] * wk;
                        sg += p[1] * wk;
                        sb += p[2] * wk;
                    }
                    float* d = dst_row + static_cast<size_t>(x - x0) * 4;
                    d[0] = sr;
                    d[1] = sg;
                    d[2] = sb;
                    d[3] = src_row[static_cast<size_t>(x) * 4 + 3];
                }
            }

            // Pass V: vertical Gaussian blur over [y0, y1) with global Y clamping, writing low & high.
            for (int32_t y = y0; y < y1; ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = x0; x < x1; ++x) {
                    const size_t lx = static_cast<size_t>(x - x0);
                    float br = 0.0f;
                    float bg = 0.0f;
                    float bb = 0.0f;
                    for (int32_t k = -r; k <= r; ++k) {
                        const int32_t sy = clampi(y + k, 0, H - 1);
                        const float wk = w_ptr[k + r];
                        const float* sp = s_ptr +
                                          (static_cast<size_t>(sy - y_start) * static_cast<size_t>(tile_w) + lx) * 4;
                        br += sp[0] * wk;
                        bg += sp[1] * wk;
                        bb += sp[2] * wk;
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

        pool_->parallel_for(tiles.size(), [&](size_t t_idx) {
            const Rect& rect = tiles[t_idx].output_rect;
            for (int32_t y = rect.y; y < rect.bottom(); ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int32_t x = rect.x; x < rect.right(); ++x) {
                    const size_t idx = (row_off + static_cast<size_t>(x)) * 4;
                    const float cr = in_low_ptr[idx + 0];
                    const float cg = in_low_ptr[idx + 1];
                    const float cb = in_low_ptr[idx + 2];
                    const float ca = in_low_ptr[idx + 3];

                    float sum_r = 0.0f;
                    float sum_g = 0.0f;
                    float sum_b = 0.0f;
                    float sum_w = 0.0f;

                    for (int32_t dy = -r; dy <= r; ++dy) {
                        const int32_t sy = clampi(y + dy, 0, H - 1);
                        const float* s_row = in_low_ptr + static_cast<size_t>(sy) * static_cast<size_t>(W) * 4;
                        const float dy2 = static_cast<float>(dy * dy);
                        for (int32_t dx = -r; dx <= r; ++dx) {
                            const int32_t sx = clampi(x + dx, 0, W - 1);
                            const float* p = s_row + static_cast<size_t>(sx) * 4;
                            const float nr = p[0];
                            const float ng = p[1];
                            const float nb = p[2];
                            const float dr = nr - cr;
                            const float dg = ng - cg;
                            const float db = nb - cb;
                            const float dist2 = static_cast<float>(dx * dx) + dy2;
                            const float color2 = dr * dr + dg * dg + db * db;
                            const float w = std::exp(-dist2 * inv_2sp - color2 * inv_2rg);
                            sum_r += nr * w;
                            sum_g += ng * w;
                            sum_b += nb * w;
                            sum_w += w;
                        }
                    }

                    const float inv_w = sum_w > 1e-8f ? (1.0f / sum_w) : 1.0f;
                    const float br = sum_w > 1e-8f ? (sum_r * inv_w) : cr;
                    const float bg = sum_w > 1e-8f ? (sum_g * inv_w) : cg;
                    const float bb = sum_w > 1e-8f ? (sum_b * inv_w) : cb;

                    const float mask = (1.0f - skin_protect) + skin_protect * skin_weight(cr, cg, cb);
                    const float alpha = strength * mask;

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

                    const float hr = in_high_ptr[idx + 0];
                    const float hg = in_high_ptr[idx + 1];
                    const float hb = in_high_ptr[idx + 2];
                    const float ha = in_high_ptr[idx + 3];

                    const float h_mag = std::sqrt(hr * hr + hg * hg + hb * hb);
                    const float knee = 1.0f / (1.0f + h_mag * halo_k);
                    const float gain = std::max(0.0f, 1.0f + strength * knee);

                    out_high_ptr[idx + 0] = hr * gain;
                    out_high_ptr[idx + 1] = hg * gain;
                    out_high_ptr[idx + 2] = hb * gain;
                    out_high_ptr[idx + 3] = ha;

                    const float lr = in_low_ptr[idx + 0];
                    const float lg = in_low_ptr[idx + 1];
                    const float lb = in_low_ptr[idx + 2];
                    const float la = in_low_ptr[idx + 3];

                    const float lum = luma(lr, lg, lb);
                    const float lc = clampf(lum, 0.0f, 1.0f);
                    const float mid = 4.0f * lc * (1.0f - lc);
                    const float s_curve = (lum - 0.5f) * mid * micro_contrast * 0.25f;
                    const float chroma = micro_contrast * 0.08f * mid;

                    out_low_ptr[idx + 0] = clampf(lr + s_curve + (lr - lum) * chroma, 0.0f, 1.0f);
                    out_low_ptr[idx + 1] = clampf(lg + s_curve + (lg - lum) * chroma, 0.0f, 1.0f);
                    out_low_ptr[idx + 2] = clampf(lb + s_curve + (lb - lum) * chroma, 0.0f, 1.0f);
                    out_low_ptr[idx + 3] = la;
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

                    const float lr = in_low_ptr[idx + 0];
                    const float lg = in_low_ptr[idx + 1];
                    const float lb = in_low_ptr[idx + 2];
                    const float la = in_low_ptr[idx + 3];

                    const float lum = luma(lr, lg, lb);
                    const float mask = 0.25f + 0.75f * skin_weight(lr, lg, lb);
                    const float s = strength * mask;
                    const float sheen = smoothstep(0.22f, 0.72f, lum) * (1.0f - smoothstep(0.78f, 0.99f, lum));
                    const float glow_add = s * glow * sheen * 0.14f;

                    out_low_ptr[idx + 0] = clampf(lr + glow_add + warmth * 0.06f * s, 0.0f, 1.0f);
                    out_low_ptr[idx + 1] = clampf(lg + glow_add * 0.96f + warmth * 0.015f * s, 0.0f, 1.0f);
                    out_low_ptr[idx + 2] = clampf(lb + glow_add * 0.94f - warmth * 0.03f * s, 0.0f, 1.0f);
                    out_low_ptr[idx + 3] = la;

                    const float hr = in_high_ptr[idx + 0];
                    const float hg = in_high_ptr[idx + 1];
                    const float hb = in_high_ptr[idx + 2];
                    const float ha = in_high_ptr[idx + 3];

                    const float pos_h = std::max(0.0f, luma(hr, hg, hb));
                    const float spec_boost = 1.0f + s * glow * smoothstep(0.005f, 0.05f, pos_h) * 0.35f;

                    out_high_ptr[idx + 0] = hr * spec_boost;
                    out_high_ptr[idx + 1] = hg * spec_boost;
                    out_high_ptr[idx + 2] = hb * spec_boost;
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

private:
    std::unique_ptr<ThreadPool> pool_;
    std::string device_info_;
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_backend(uint32_t num_threads) {
    return std::make_unique<CpuBackend>(num_threads);
}

}  // namespace portraitflow
