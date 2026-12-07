#include "portraitflow/image_utils.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace portraitflow {

namespace {

inline float clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

inline float smoothstep_f(float e0, float e1, float x) {
    if (e1 <= e0) {
        return x >= e1 ? 1.0f : 0.0f;
    }
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float hash_signed(int32_t x, int32_t y, uint32_t seed) {
    const uint32_t h = hash_u32(static_cast<uint32_t>(x) * 374761393u +
                                static_cast<uint32_t>(y) * 668265263u +
                                seed * 1442695041u);
    return (static_cast<float>(h & 0x00FFFFFFu) / 8388608.0f) - 1.0f;  // [-1, 1)
}

inline float fast_gauss(float dist2, float inv_radius2) {
    const float u = dist2 * inv_radius2;
    if (u >= 1.0f) {
        return 0.0f;
    }
    const float t = 1.0f - u;
    return t * t * t;
}

struct BlemishSpot {
    float cx = 0.0f;
    float cy = 0.0f;
    float inv_r2 = 1.0f;
    float r = 0.0f;
    float darken = 0.0f;
};

}  // namespace

ImagePtr generate_synthetic_portrait(int32_t width, int32_t height, uint32_t seed) {
    auto img = ImageBuffer::create(width, height, 4);
    if (width <= 0 || height <= 0 || !img->has_host_memory()) {
        return img;
    }

    // Deterministic synthetic localized blemishes inside the face ellipse.
    constexpr int32_t kNumBlemishes = 18;
    std::vector<BlemishSpot> blemishes;
    blemishes.reserve(kNumBlemishes);
    uint32_t rng = hash_u32(seed ^ 0xA511E9B3u);
    auto next_unit = [&rng]() -> float {
        rng = hash_u32(rng + 0x9E3779B9u);
        return static_cast<float>(rng & 0x00FFFFFFu) / 16777216.0f;
    };

    for (int32_t i = 0; i < kNumBlemishes; ++i) {
        const float angle = next_unit() * 6.2831853f;
        const float rad = std::sqrt(next_unit()) * 0.78f;
        const float bx = 0.50f + std::cos(angle) * rad * 0.165f;
        const float by = 0.45f + std::sin(angle) * rad * 0.255f;
        const float br = 0.0065f + next_unit() * 0.0085f;
        const float darken = 0.14f + next_unit() * 0.12f;
        blemishes.push_back(BlemishSpot{bx, by, 1.0f / (br * br), br, darken});
    }

    float* data = img->host_data();
    const float inv_w = 1.0f / static_cast<float>(std::max<int32_t>(1, width));
    const float inv_h = 1.0f / static_cast<float>(std::max<int32_t>(1, height));
    const float aspect = static_cast<float>(width) * inv_h;

    auto render_rows = [&](int32_t y_begin, int32_t y_end) {
        for (int32_t y = y_begin; y < y_end; ++y) {
            const float ny = (static_cast<float>(y) + 0.5f) * inv_h;
            float* row = data + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;

            for (int32_t x = 0; x < width; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f) * inv_w;

                // 1. Soft studio backdrop gradient (cool neutral-slate, non-skin).
                const float bg_dx = (nx - 0.50f) * 1.15f;
                const float bg_dy = (ny - 0.40f) * 1.15f;
                const float vig = clamp01(1.0f - (bg_dx * bg_dx + bg_dy * bg_dy) * 0.85f);
                float r = 0.10f + 0.16f * vig + 0.04f * (1.0f - ny);
                float g = 0.13f + 0.19f * vig + 0.04f * (1.0f - ny);
                float b = 0.18f + 0.24f * vig + 0.05f * (1.0f - ny);

                // Sharp high-contrast diagonal geometric studio element for seam & edge testing.
                if ((nx * 0.92f + ny * 0.28f) > 0.86f && (nx * 0.92f - ny * 0.22f) < 0.84f) {
                    const float stripe = (std::fmod(nx * 23.0f + ny * 7.0f, 1.0f) < 0.5f) ? 0.08f : 0.76f;
                    r = stripe * 0.90f;
                    g = stripe * 0.95f;
                    b = stripe;
                }

                // 2. Crisp dark shoulders / collar silhouette (high-contrast geometric contour).
                const float sh_dx = (nx - 0.50f) / 0.36f;
                const float sh_dy = (ny - 1.04f) / 0.30f;
                const bool in_shoulders = (sh_dx * sh_dx + sh_dy * sh_dy) < 1.0f;
                if (in_shoulders) {
                    const float fold = 0.03f * (1.0f - std::fabs(nx - 0.50f) * 2.5f);
                    r = 0.07f + fold;
                    g = 0.09f + fold;
                    b = 0.14f + fold;
                }

                // 3. Hair crown silhouette behind face (sharp contour edge against backdrop).
                const float hair_dx = (nx - 0.50f) / 0.245f;
                const float hair_dy = (ny - 0.41f) / 0.345f;
                const bool in_hair = (hair_dx * hair_dx + hair_dy * hair_dy) < 1.0f && ny < 0.64f;
                if (in_hair) {
                    const float sheen = 0.05f * fast_gauss((nx - 0.44f) * (nx - 0.44f) + (ny - 0.18f) * (ny - 0.18f), 16.0f);
                    r = 0.11f + sheen;
                    g = 0.08f + sheen * 0.8f;
                    b = 0.07f + sheen * 0.6f;
                }

                // 4. Neck ellipse with warm skin shading.
                const float neck_dx = (nx - 0.50f) / 0.085f;
                const float neck_dy = (ny - 0.74f) / 0.15f;
                const float neck_d2 = neck_dx * neck_dx + neck_dy * neck_dy;
                bool is_skin = false;
                if (neck_d2 < 1.0f && ny > 0.60f && ny < 0.86f) {
                    const float shade = 0.78f + 0.18f * (1.0f - neck_dx * neck_dx) - 0.12f * smoothstep_f(0.62f, 0.72f, 1.32f - ny);
                    r = 0.64f * shade;
                    g = 0.41f * shade;
                    b = 0.29f * shade;
                    is_skin = true;
                }

                // 5. Face ellipse with smooth 3D key-light shading & crisp contour edge.
                const float face_dx = (nx - 0.50f) / 0.195f;
                const float face_dy = (ny - 0.45f) / 0.305f;
                const float face_d2 = face_dx * face_dx + face_dy * face_dy;
                const bool in_face = face_d2 < 1.0f;

                if (in_face) {
                    is_skin = true;
                    const float nz = std::sqrt(std::max(0.0f, 1.0f - face_d2));
                    // Key light slightly upper-left + ambient fill.
                    const float lambert = clamp01(0.45f + 0.55f * (nz * 0.85f - face_dx * 0.32f - face_dy * 0.25f));
                    // Subtle nose bridge ridge.
                    const float nose = fast_gauss((nx - 0.50f) * (nx - 0.50f) * 4.0f + (ny - 0.47f) * (ny - 0.47f), 65.0f);

                    r = 0.74f * lambert + 0.05f * nose;
                    g = 0.49f * lambert + 0.035f * nose;
                    b = 0.35f * lambert + 0.025f * nose;

                    // 6. Specular highlight patches on forehead and cheeks (triggers Hydration sheen).
                    const float forehead_spec = fast_gauss((nx - 0.48f) * (nx - 0.48f) + (ny - 0.28f) * (ny - 0.28f), 110.0f);
                    const float lcheek_spec = fast_gauss((nx - 0.41f) * (nx - 0.41f) + (ny - 0.50f) * (ny - 0.50f), 150.0f);
                    const float rcheek_spec = fast_gauss((nx - 0.59f) * (nx - 0.59f) + (ny - 0.50f) * (ny - 0.50f), 150.0f);
                    const float spec = 0.18f * forehead_spec + 0.14f * lcheek_spec + 0.12f * rcheek_spec;
                    r += spec;
                    g += spec * 0.88f;
                    b += spec * 0.78f;

                    // 7. Localized dark blemishes.
                    for (const auto& spot : blemishes) {
                        const float dx = (nx - spot.cx) * aspect;
                        const float dy = (ny - spot.cy);
                        if (std::fabs(dx) < spot.r && std::fabs(dy) < spot.r) {
                            const float b_w = fast_gauss(dx * dx + dy * dy, spot.inv_r2);
                            if (b_w > 0.0f) {
                                const float atten = 1.0f - spot.darken * b_w;
                                r *= atten;
                                g *= atten * (1.0f - 0.08f * b_w);
                                b *= atten * (1.0f - 0.10f * b_w);
                            }
                        }
                    }

                    // 8. Sharp facial features (eyes, eyebrows, lips) for bilateral edge-preservation verification.
                    const float leye_d2 = ((nx - 0.43f) / 0.034f) * ((nx - 0.43f) / 0.034f) +
                                          ((ny - 0.40f) / 0.017f) * ((ny - 0.40f) / 0.017f);
                    const float reye_d2 = ((nx - 0.57f) / 0.034f) * ((nx - 0.57f) / 0.034f) +
                                          ((ny - 0.40f) / 0.017f) * ((ny - 0.40f) / 0.017f);
                    if (leye_d2 < 1.0f || reye_d2 < 1.0f) {
                        const float cx = (leye_d2 < 1.0f) ? 0.43f : 0.57f;
                        const float iris_d2 = ((nx - cx) / 0.014f) * ((nx - cx) / 0.014f) +
                                              ((ny - 0.40f) / 0.015f) * ((ny - 0.40f) / 0.015f);
                        if (iris_d2 < 1.0f) {
                            r = 0.08f;
                            g = 0.06f;
                            b = 0.05f;
                        } else {
                            r = 0.86f;
                            g = 0.84f;
                            b = 0.82f;
                        }
                        is_skin = false;
                    }

                    // Eyebrows (crisp dark curved arcs).
                    const float lb_arc = 0.352f + (nx - 0.43f) * (nx - 0.43f) * 3.5f;
                    const float rb_arc = 0.352f + (nx - 0.57f) * (nx - 0.57f) * 3.5f;
                    const bool left_brow = (nx > 0.39f && nx < 0.47f && std::fabs(ny - lb_arc) < 0.008f);
                    const bool right_brow = (nx > 0.53f && nx < 0.61f && std::fabs(ny - rb_arc) < 0.008f);
                    if (left_brow || right_brow) {
                        r = 0.12f;
                        g = 0.09f;
                        b = 0.07f;
                        is_skin = false;
                    }

                    // Lips.
                    const float lip_d2 = ((nx - 0.50f) / 0.058f) * ((nx - 0.50f) / 0.058f) +
                                         ((ny - 0.595f) / 0.022f) * ((ny - 0.595f) / 0.022f);
                    if (lip_d2 < 1.0f) {
                        r = 0.68f;
                        g = 0.24f;
                        b = 0.23f;
                        is_skin = false;
                    }
                }

                // 9. High-frequency pore & micro-texture noise on skin regions (grid-unbiased).
                if (is_skin) {
                    const float fine_pore = hash_signed(x, y, seed) * 0.030f;
                    const float fx = static_cast<float>(x);
                    const float fy = static_cast<float>(y);
                    const float coarse_tex =
                        std::sin(fx * 0.41f + fy * 0.29f) * std::cos(fx * 0.23f - fy * 0.37f) * 0.016f;
                    const float pore = fine_pore + coarse_tex;
                    r += pore;
                    g += pore * 0.85f;
                    b += pore * 0.72f;
                }

                const size_t base = static_cast<size_t>(x) * 4u;
                row[base + 0] = clamp01(r);
                row[base + 1] = clamp01(g);
                row[base + 2] = clamp01(b);
                row[base + 3] = 1.0f;
            }
        }
    };

    if (static_cast<size_t>(width) * static_cast<size_t>(height) >= 524288u) {
        ThreadPool pool;
        constexpr int32_t kRowBlock = 64;
        const size_t num_blocks = static_cast<size_t>((height + kRowBlock - 1) / kRowBlock);
        pool.parallel_for(num_blocks, [&](size_t b) {
            const int32_t y0 = static_cast<int32_t>(b) * kRowBlock;
            const int32_t y1 = std::min(height, y0 + kRowBlock);
            render_rows(y0, y1);
        });
    } else {
        render_rows(0, height);
    }

    img->mark_host_modified();
    return img;
}

ImagePtr resize_bilinear_cpu(const ImageBuffer& src, int32_t dst_w, int32_t dst_h) {
    const int32_t src_w = src.width();
    const int32_t src_h = src.height();
    const int32_t ch = src.channels();

    if (dst_w <= 0 || dst_h <= 0 || src_w <= 0 || src_h <= 0 || ch <= 0 || !src.has_host_memory()) {
        return ImageBuffer::create(std::max<int32_t>(0, dst_w), std::max<int32_t>(0, dst_h), std::max<int32_t>(1, ch));
    }

    if (dst_w == src_w && dst_h == src_h) {
        return src.clone();
    }

    auto dst = ImageBuffer::create(dst_w, dst_h, ch);
    const float* src_data = src.host_data();
    float* dst_data = dst->host_data();

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    std::vector<int32_t> x0_lut(static_cast<size_t>(dst_w));
    std::vector<int32_t> x1_lut(static_cast<size_t>(dst_w));
    std::vector<float> fx_lut(static_cast<size_t>(dst_w));
    for (int32_t x = 0; x < dst_w; ++x) {
        float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        sx = std::max(0.0f, std::min(static_cast<float>(src_w - 1), sx));
        const int32_t x0 = static_cast<int32_t>(std::floor(sx));
        x0_lut[static_cast<size_t>(x)] = x0;
        x1_lut[static_cast<size_t>(x)] = std::min(x0 + 1, src_w - 1);
        fx_lut[static_cast<size_t>(x)] = sx - static_cast<float>(x0);
    }

    const size_t src_stride = static_cast<size_t>(src_w) * static_cast<size_t>(ch);
    const size_t dst_stride = static_cast<size_t>(dst_w) * static_cast<size_t>(ch);

    auto resize_rows = [&](int32_t y_begin, int32_t y_end) {
        for (int32_t y = y_begin; y < y_end; ++y) {
            float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
            sy = std::max(0.0f, std::min(static_cast<float>(src_h - 1), sy));
            const int32_t y0 = static_cast<int32_t>(std::floor(sy));
            const int32_t y1 = std::min(y0 + 1, src_h - 1);
            const float fy = sy - static_cast<float>(y0);
            const float one_minus_fy = 1.0f - fy;

            const float* row0 = src_data + static_cast<size_t>(y0) * src_stride;
            const float* row1 = src_data + static_cast<size_t>(y1) * src_stride;
            float* out_row = dst_data + static_cast<size_t>(y) * dst_stride;

            for (int32_t x = 0; x < dst_w; ++x) {
                const size_t i0 = static_cast<size_t>(x0_lut[static_cast<size_t>(x)]) * static_cast<size_t>(ch);
                const size_t i1 = static_cast<size_t>(x1_lut[static_cast<size_t>(x)]) * static_cast<size_t>(ch);
                const float fx = fx_lut[static_cast<size_t>(x)];
                const float one_minus_fx = 1.0f - fx;

                const float w00 = one_minus_fx * one_minus_fy;
                const float w10 = fx * one_minus_fy;
                const float w01 = one_minus_fx * fy;
                const float w11 = fx * fy;

                float* out_px = out_row + static_cast<size_t>(x) * static_cast<size_t>(ch);
                for (int32_t c = 0; c < ch; ++c) {
                    const size_t cs = static_cast<size_t>(c);
                    out_px[cs] = row0[i0 + cs] * w00 +
                                 row0[i1 + cs] * w10 +
                                 row1[i0 + cs] * w01 +
                                 row1[i1 + cs] * w11;
                }
            }
        }
    };

    if (static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) >= 262144u) {
        ThreadPool pool;
        constexpr int32_t kRowBlock = 64;
        const size_t num_blocks = static_cast<size_t>((dst_h + kRowBlock - 1) / kRowBlock);
        pool.parallel_for(num_blocks, [&](size_t b) {
            const int32_t y0 = static_cast<int32_t>(b) * kRowBlock;
            const int32_t y1 = std::min(dst_h, y0 + kRowBlock);
            resize_rows(y0, y1);
        });
    } else {
        resize_rows(0, dst_h);
    }

    dst->mark_host_modified();
    return dst;
}

bool write_ppm(const std::string& path, const ImageBuffer& img) {
    if (img.width() <= 0 || img.height() <= 0 || img.channels() < 3 || !img.has_host_memory()) {
        return false;
    }

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        return false;
    }

    out << "P6\n" << img.width() << " " << img.height() << "\n255\n";
    if (!out.good()) {
        return false;
    }

    const int32_t w = img.width();
    const int32_t h = img.height();
    const int32_t ch = img.channels();
    const float* data = img.host_data();
    constexpr float kInvGamma = 1.0f / 2.2f;

    std::vector<uint8_t> row_bytes(static_cast<size_t>(w) * 3u);
    for (int32_t y = 0; y < h; ++y) {
        const float* row = data + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(ch);
        for (int32_t x = 0; x < w; ++x) {
            const float* px = row + static_cast<size_t>(x) * static_cast<size_t>(ch);
            for (int32_t c = 0; c < 3; ++c) {
                const float lin = clamp01(px[c]);
                const float srgb = std::pow(lin, kInvGamma);
                const int32_t q = std::max<int32_t>(0, std::min<int32_t>(255, static_cast<int32_t>(std::lround(srgb * 255.0f))));
                row_bytes[static_cast<size_t>(x) * 3u + static_cast<size_t>(c)] = static_cast<uint8_t>(q);
            }
        }
        out.write(reinterpret_cast<const char*>(row_bytes.data()), static_cast<std::streamsize>(row_bytes.size()));
    }

    return out.good();
}

ImageDiffMetrics compare_images(const ImageBuffer& a, const ImageBuffer& b, const Rect& region) {
    if (a.width() != b.width() || a.height() != b.height() || a.channels() != b.channels()) {
        throw std::invalid_argument("compare_images: image dimensions or channels do not match");
    }
    if (!a.has_host_memory() || !b.has_host_memory()) {
        throw std::runtime_error("compare_images: both images must have host memory available");
    }

    const Rect r = region.empty()
                       ? Rect{0, 0, a.width(), a.height()}
                       : region.clamped(a.width(), a.height());
    ImageDiffMetrics metrics;
    if (r.empty() || a.channels() <= 0) {
        metrics.psnr_db = std::numeric_limits<double>::infinity();
        return metrics;
    }

    const int32_t w = a.width();
    const int32_t ch = a.channels();
    const float* pa = a.host_data();
    const float* pb = b.host_data();

    float max_abs = 0.0f;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    uint64_t sample_count = 0;

    for (int32_t y = r.y; y < r.bottom(); ++y) {
        const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(ch);
        for (int32_t x = r.x; x < r.right(); ++x) {
            const size_t px_off = row_off + static_cast<size_t>(x) * static_cast<size_t>(ch);
            for (int32_t c = 0; c < ch; ++c) {
                const float va = pa[px_off + static_cast<size_t>(c)];
                const float vb = pb[px_off + static_cast<size_t>(c)];
                const float diff = std::fabs(va - vb);
                if (std::isnan(diff) || diff > max_abs) {
                    max_abs = diff;
                }
                const double dd = static_cast<double>(diff);
                sum_abs += dd;
                sum_sq += dd * dd;
                ++sample_count;
            }
        }
    }

    metrics.max_abs_diff = max_abs;
    if (sample_count > 0) {
        metrics.mean_abs_diff = sum_abs / static_cast<double>(sample_count);
        const double mse = sum_sq / static_cast<double>(sample_count);
        metrics.rmse = std::sqrt(mse);
        if (mse <= 0.0) {
            metrics.psnr_db = std::numeric_limits<double>::infinity();
        } else {
            metrics.psnr_db = 20.0 * std::log10(1.0 / metrics.rmse);
        }
    }
    return metrics;
}

float measure_tile_seam_discontinuity(const ImageBuffer& img, int32_t tile_size) {
    const int32_t w = img.width();
    const int32_t h = img.height();
    const int32_t ch = img.channels();
    if (tile_size <= 1 || w <= 0 || h <= 0 || ch < 3 || !img.has_host_memory()) {
        return 1.0f;
    }

    const float* data = img.host_data();
    const int32_t cmp_ch = std::min<int32_t>(3, ch);
    auto adj_diff = [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2) -> double {
        const size_t i1 = (static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x1)) * static_cast<size_t>(ch);
        const size_t i2 = (static_cast<size_t>(y2) * static_cast<size_t>(w) + static_cast<size_t>(x2)) * static_cast<size_t>(ch);
        double s = 0.0;
        for (int32_t c = 0; c < cmp_ch; ++c) {
            s += std::fabs(static_cast<double>(data[i1 + static_cast<size_t>(c)]) -
                           static_cast<double>(data[i2 + static_cast<size_t>(c)]));
        }
        return s / static_cast<double>(cmp_ch);
    };

    constexpr double kEps = 1e-4;
    double max_ratio = 0.0;
    bool has_border = false;

    // Vertical interior tile boundaries x = k * tile_size.
    for (int32_t bx = tile_size; bx < w; bx += tile_size) {
        double border_sum = 0.0;
        double interior_sum = 0.0;
        int32_t interior_sides = 0;
        const bool has_left = (bx - 2 >= 0);
        const bool has_right = (bx + 1 < w);
        if (!has_left && !has_right) {
            continue;
        }
        if (has_left) ++interior_sides;
        if (has_right) ++interior_sides;

        for (int32_t y = 0; y < h; ++y) {
            border_sum += adj_diff(bx - 1, y, bx, y);
            if (has_left) {
                interior_sum += adj_diff(bx - 2, y, bx - 1, y);
            }
            if (has_right) {
                interior_sum += adj_diff(bx, y, bx + 1, y);
            }
        }
        const double border_mean = border_sum / static_cast<double>(h);
        const double interior_mean = interior_sum / static_cast<double>(h * interior_sides);
        const double ratio = (border_mean + kEps) / (interior_mean + kEps);
        if (ratio > max_ratio) {
            max_ratio = ratio;
        }
        has_border = true;
    }

    // Horizontal interior tile boundaries y = k * tile_size.
    for (int32_t by = tile_size; by < h; by += tile_size) {
        double border_sum = 0.0;
        double interior_sum = 0.0;
        int32_t interior_sides = 0;
        const bool has_top = (by - 2 >= 0);
        const bool has_bottom = (by + 1 < h);
        if (!has_top && !has_bottom) {
            continue;
        }
        if (has_top) ++interior_sides;
        if (has_bottom) ++interior_sides;

        for (int32_t x = 0; x < w; ++x) {
            border_sum += adj_diff(x, by - 1, x, by);
            if (has_top) {
                interior_sum += adj_diff(x, by - 2, x, by - 1);
            }
            if (has_bottom) {
                interior_sum += adj_diff(x, by, x, by + 1);
            }
        }
        const double border_mean = border_sum / static_cast<double>(w);
        const double interior_mean = interior_sum / static_cast<double>(w * interior_sides);
        const double ratio = (border_mean + kEps) / (interior_mean + kEps);
        if (ratio > max_ratio) {
            max_ratio = ratio;
        }
        has_border = true;
    }

    return has_border ? static_cast<float>(max_ratio) : 1.0f;
}

}  // namespace portraitflow
