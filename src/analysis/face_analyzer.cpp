#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "portraitflow/face_analysis.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/operators.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if PORTRAITFLOW_ENABLE_FACEDETECT
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267)
#endif

#include "facedetectcnn.h"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
#endif

namespace portraitflow {
namespace {

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline float smoothstep_f(float e0, float e1, float x) {
    if (e1 <= e0) {
        return x >= e1 ? 1.0f : 0.0f;
    }
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

inline float luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

inline float skin_weight(float r, float g, float b) {
    const float rg = smoothstep_f(0.01f, 0.14f, r - g);
    const float gb = smoothstep_f(-0.02f, 0.10f, g - b);
    const float rb = smoothstep_f(0.03f, 0.22f, r - b);
    const float lum = luma(r, g, b);
    const float lum_w = smoothstep_f(0.05f, 0.18f, lum) * (1.0f - smoothstep_f(0.88f, 0.99f, lum));
    return clamp01(rg * gb * rb * lum_w);
}

inline float linear_to_srgb(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline float srgb_to_linear(float c) {
    c = clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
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
    return (static_cast<float>(h & 0x00FFFFFFu) / 8388608.0f) - 1.0f;
}

inline float gaussian2d(float dx, float dy, float rx, float ry) {
    const float u = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
    return std::exp(-u);
}

inline float ellipse_soft(float dx, float dy, float rx, float ry, float edge = 0.06f) {
    const float d = std::sqrt((dx * dx) / (rx * rx) + (dy * dy) / (ry * ry));
    return 1.0f - smoothstep_f(1.0f - edge, 1.0f + edge, d);
}

inline void blend_rgb(float& r, float& g, float& b,
                      float tr, float tg, float tb, float alpha) {
    alpha = clamp01(alpha);
    const float inv = 1.0f - alpha;
    r = r * inv + tr * alpha;
    g = g * inv + tg * alpha;
    b = b * inv + tb * alpha;
}

void build_jaw_and_body_from_face(PortraitLandmarks& lm) {
    const float fx = lm.face.x;
    const float fy = lm.face.y;
    const float fw = std::max(0.05f, lm.face.width);
    const float fh = std::max(0.05f, lm.face.height);
    const float cx = fx + 0.5f * fw;
    const float half_w = 0.5f * fw;
    const float bottom_y = clamp01(fy + fh);
    const float eye_mid_y = 0.5f * (lm.left_eye.y + lm.right_eye.y);
    const float cheek_y = clamp01(std::max(fy + 0.48f * fh, 0.5f * (eye_mid_y + lm.nose_tip.y)));

    constexpr int kJawPoints = 7;
    constexpr float kHalfPi = 1.57079632679f;
    lm.jaw_contour.clear();
    lm.jaw_contour.reserve(kJawPoints);
    for (int i = 0; i < kJawPoints; ++i) {
        const float t = -1.0f + (2.0f * static_cast<float>(i)) / static_cast<float>(kJawPoints - 1);
        const float theta = t * kHalfPi;
        const float px = clamp01(cx + std::sin(theta) * half_w);
        const float py = clamp01(cheek_y + std::cos(theta) * (bottom_y - cheek_y));
        lm.jaw_contour.push_back(LandmarkPoint{px, py});
    }

    const float shoulder_y = clamp01(bottom_y + fh * 0.22f);
    const float waist_y = clamp01(bottom_y + fh * 0.68f);
    const float hip_y = clamp01(bottom_y + fh * 0.96f);

    lm.body_left_shoulder = LandmarkPoint{clamp01(cx - fw * 0.78f), shoulder_y};
    lm.body_right_shoulder = LandmarkPoint{clamp01(cx + fw * 0.78f), shoulder_y};
    lm.body_left_waist = LandmarkPoint{clamp01(cx - fw * 0.55f), waist_y};
    lm.body_right_waist = LandmarkPoint{clamp01(cx + fw * 0.55f), waist_y};
    lm.body_left_hip = LandmarkPoint{clamp01(cx - fw * 0.65f), hip_y};
    lm.body_right_hip = LandmarkPoint{clamp01(cx + fw * 0.65f), hip_y};
}

}  // namespace

PortraitLandmarks generate_synthetic_landmarks(int32_t width, int32_t height) {
    PortraitLandmarks lm;
    if (width <= 0 || height <= 0) {
        return lm;
    }

    lm.valid = true;
    lm.detected_by_model = false;
    lm.face = FaceBox{0.34f, 0.16f, 0.32f, 0.44f, 0.99f};
    lm.left_eye = LandmarkPoint{0.43f, 0.33f};
    lm.right_eye = LandmarkPoint{0.57f, 0.33f};
    lm.nose_tip = LandmarkPoint{0.50f, 0.41f};
    lm.mouth_left = LandmarkPoint{0.45f, 0.49f};
    lm.mouth_right = LandmarkPoint{0.55f, 0.49f};
    lm.jaw_contour = {
        {0.34f, 0.38f},
        {0.36f, 0.48f},
        {0.41f, 0.56f},
        {0.50f, 0.60f},
        {0.59f, 0.56f},
        {0.64f, 0.48f},
        {0.66f, 0.38f}
    };
    lm.body_left_shoulder = LandmarkPoint{0.26f, 0.68f};
    lm.body_right_shoulder = LandmarkPoint{0.74f, 0.68f};
    lm.body_left_waist = LandmarkPoint{0.33f, 0.84f};
    lm.body_right_waist = LandmarkPoint{0.67f, 0.84f};
    lm.body_left_hip = LandmarkPoint{0.30f, 0.96f};
    lm.body_right_hip = LandmarkPoint{0.70f, 0.96f};
    return lm;
}

ImagePtr generate_detectable_synthetic_portrait(int32_t width, int32_t height, uint32_t seed) {
    auto img = ImageBuffer::create(width, height, 4);
    if (width <= 0 || height <= 0 || !img->has_host_memory()) {
        return img;
    }

    float* data = img->host_data();
    const float inv_w = 1.0f / static_cast<float>(width);
    const float inv_h = 1.0f / static_cast<float>(height);

    auto render_rows = [&](int32_t y_begin, int32_t y_end) {
        for (int32_t y = y_begin; y < y_end; ++y) {
            const float ny = (static_cast<float>(y) + 0.5f) * inv_h;
            float* row = data + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;

            for (int32_t x = 0; x < width; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f) * inv_w;

                // Soft studio backdrop gradient.
                const float bg_dx = nx - 0.50f;
                const float bg_dy = ny - 0.38f;
                const float bg_glow = std::exp(-(bg_dx * bg_dx * 3.5f + bg_dy * bg_dy * 3.0f));
                float sr = 0.34f + 0.24f * bg_glow;
                float sg = 0.37f + 0.24f * bg_glow;
                float sb = 0.43f + 0.22f * bg_glow;

                // Hair crown and framing behind the face.
                const float hair_crown = ellipse_soft(nx - 0.50f, ny - 0.34f, 0.205f, 0.255f, 0.08f);
                const float hair_sides = ellipse_soft(nx - 0.50f, ny - 0.44f, 0.195f, 0.220f, 0.08f) *
                                         (1.0f - smoothstep_f(0.54f, 0.68f, ny));
                const float back_hair = std::max(hair_crown, hair_sides);
                if (back_hair > 0.001f) {
                    const float strand = 0.04f * std::sin(nx * 140.0f + ny * 18.0f);
                    const float sheen = 0.08f * gaussian2d(nx - 0.44f, ny - 0.17f, 0.09f, 0.05f);
                    blend_rgb(sr, sg, sb,
                              0.13f + sheen + strand * 0.3f,
                              0.09f + sheen * 0.8f,
                              0.08f + sheen * 0.6f,
                              back_hair);
                }

                // Torso / shoulders / waist silhouette.
                const float torso_w = 0.33f - 0.07f * smoothstep_f(0.68f, 0.85f, ny) +
                                      0.04f * smoothstep_f(0.85f, 0.98f, ny);
                const float sh_dx = (nx - 0.50f) / std::max(0.10f, torso_w);
                const float sh_dy = (ny - 0.90f) / 0.28f;
                const float sh_d = std::sqrt(sh_dx * sh_dx + sh_dy * sh_dy);
                const float shoulders = 1.0f - smoothstep_f(0.92f, 1.06f, sh_d);
                if (shoulders > 0.001f && ny > 0.60f) {
                    const float shade = 0.85f + 0.15f * (1.0f - std::fabs(nx - 0.50f) * 2.5f);
                    blend_rgb(sr, sg, sb, 0.18f * shade, 0.22f * shade, 0.30f * shade, shoulders);
                }

                // Neck with soft chin shadow.
                const float neck_w = 0.072f + 0.012f * smoothstep_f(0.56f, 0.72f, ny);
                const float neck = ellipse_soft(nx - 0.50f, ny - 0.64f, neck_w, 0.13f, 0.10f) *
                                   smoothstep_f(0.50f, 0.56f, ny);
                if (neck > 0.001f) {
                    const float cyl = 0.82f + 0.18f * std::cos((nx - 0.50f) / neck_w * 1.2f);
                    const float jaw_sh = 1.0f - 0.32f * std::exp(-((ny - 0.59f) * (ny - 0.59f)) / 0.0012f);
                    blend_rgb(sr, sg, sb,
                              0.79f * cyl * jaw_sh,
                              0.60f * cyl * jaw_sh,
                              0.50f * cyl * jaw_sh,
                              neck);
                }

                // Ears beside temples.
                const float lear = ellipse_soft(nx - 0.338f, ny - 0.37f, 0.024f, 0.052f, 0.18f);
                const float rear = ellipse_soft(nx - 0.662f, ny - 0.37f, 0.024f, 0.052f, 0.18f);
                const float ear = std::max(lear, rear);
                if (ear > 0.001f) {
                    blend_rgb(sr, sg, sb, 0.73f, 0.54f, 0.44f, ear);
                }

                // Face oval with natural jaw taper and 3D luminance shading.
                const float taper = 1.0f - 0.18f * smoothstep_f(0.38f, 0.60f, ny);
                const float fdx = (nx - 0.50f) / (0.160f * taper);
                const float fdy = (ny - 0.38f) / 0.220f;
                const float fd = std::sqrt(fdx * fdx + fdy * fdy);
                const float face_alpha = 1.0f - smoothstep_f(0.94f, 1.03f, fd);

                if (face_alpha > 0.001f) {
                    const float nz = std::sqrt(std::max(0.0f, 1.0f - std::min(0.99f, fd * fd)));
                    const float light = 0.66f + 0.34f * (nz * 0.90f - fdx * 0.16f - fdy * 0.22f);
                    float fr = 0.87f * light;
                    float fg = 0.68f * light;
                    float fb = 0.57f * light;

                    // Subtle natural cheek rosiness.
                    const float lcheek = gaussian2d(nx - 0.405f, ny - 0.415f, 0.048f, 0.036f);
                    const float rcheek = gaussian2d(nx - 0.595f, ny - 0.415f, 0.048f, 0.036f);
                    const float cheek = lcheek + rcheek;
                    fr += cheek * 0.05f;
                    fg -= cheek * 0.025f;
                    fb -= cheek * 0.020f;

                    // Forehead specular highlight.
                    const float fh_hi = gaussian2d(nx - 0.50f, ny - 0.255f, 0.065f, 0.030f);
                    fr += fh_hi * 0.07f;
                    fg += fh_hi * 0.065f;
                    fb += fh_hi * 0.055f;

                    // Soft orbital eye-socket shading.
                    const float lsocket = gaussian2d(nx - 0.43f, ny - 0.335f, 0.046f, 0.026f);
                    const float rsocket = gaussian2d(nx - 0.57f, ny - 0.335f, 0.046f, 0.026f);
                    const float socket_sh = 1.0f - 0.16f * std::max(lsocket, rsocket);
                    fr *= socket_sh;
                    fg *= socket_sh;
                    fb *= socket_sh;

                    // Nose bridge highlight, lateral shading, nostrils, and philtrum shadow.
                    const float nose_bridge = gaussian2d(nx - 0.50f, ny - 0.375f, 0.013f, 0.045f);
                    const float nose_side_l = gaussian2d(nx - 0.476f, ny - 0.395f, 0.014f, 0.036f);
                    const float nose_side_r = gaussian2d(nx - 0.524f, ny - 0.395f, 0.014f, 0.036f);
                    const float nose_tip_hi = gaussian2d(nx - 0.50f, ny - 0.412f, 0.016f, 0.012f);
                    const float under_nose = gaussian2d(nx - 0.50f, ny - 0.433f, 0.026f, 0.010f);
                    const float lnostril = gaussian2d(nx - 0.483f, ny - 0.425f, 0.008f, 0.006f);
                    const float rnostril = gaussian2d(nx - 0.517f, ny - 0.425f, 0.008f, 0.006f);

                    const float nose_hi = 0.09f * nose_bridge + 0.08f * nose_tip_hi;
                    const float nose_sh = 1.0f - 0.14f * std::max(nose_side_l, nose_side_r) - 0.18f * under_nose;
                    fr = fr * nose_sh + nose_hi;
                    fg = fg * nose_sh + nose_hi * 0.92f;
                    fb = fb * nose_sh + nose_hi * 0.85f;
                    blend_rgb(fr, fg, fb, 0.25f, 0.16f, 0.14f, std::max(lnostril, rnostril) * 0.85f);

                    // Eyebrows.
                    for (int side = -1; side <= 1; side += 2) {
                        const float ex = 0.50f + static_cast<float>(side) * 0.070f;
                        const float bx = (nx - ex) / 0.044f;
                        if (std::fabs(bx) < 1.15f) {
                            const float arch_y = 0.294f + 0.011f * bx * bx;
                            const float thick = 0.0085f * (1.0f - 0.35f * std::fabs(bx));
                            const float by = (ny - arch_y) / std::max(0.002f, thick);
                            const float bw = (1.0f - smoothstep_f(0.55f, 1.15f, std::fabs(bx))) *
                                             (1.0f - smoothstep_f(0.50f, 1.15f, std::fabs(by)));
                            blend_rgb(fr, fg, fb, 0.16f, 0.11f, 0.09f, bw * 0.88f);
                        }
                    }

                    // Eyes: sclera, iris, pupil, corneal catchlight, upper lash line.
                    for (int side = -1; side <= 1; side += 2) {
                        const float ex = 0.50f + static_cast<float>(side) * 0.070f;
                        const float ey = 0.332f;
                        const float dx = (nx - ex) / 0.032f;
                        const float dy = (ny - ey) / 0.015f;
                        const float ed = std::sqrt(dx * dx + dy * dy);
                        if (ed < 1.35f) {
                            const float sclera_a = 1.0f - smoothstep_f(0.72f, 1.05f, ed);
                            const float lid_sh = 0.78f + 0.22f * smoothstep_f(-0.5f, 0.4f, dy);
                            blend_rgb(fr, fg, fb,
                                      0.92f * lid_sh, 0.90f * lid_sh, 0.89f * lid_sh,
                                      sclera_a);

                            const float idx_x = (nx - ex) / 0.0145f;
                            const float idx_y = (ny - ey) / 0.0145f;
                            const float id = std::sqrt(idx_x * idx_x + idx_y * idx_y);
                            const float iris_a = sclera_a * (1.0f - smoothstep_f(0.78f, 1.05f, id));
                            if (iris_a > 0.001f) {
                                blend_rgb(fr, fg, fb, 0.24f, 0.16f, 0.11f, iris_a);
                                const float pupil_a = sclera_a * (1.0f - smoothstep_f(0.32f, 0.52f, id));
                                blend_rgb(fr, fg, fb, 0.05f, 0.04f, 0.04f, pupil_a);
                                const float catch_a =
                                    gaussian2d(nx - (ex - 0.004f), ny - (ey - 0.004f), 0.003f, 0.003f);
                                blend_rgb(fr, fg, fb, 0.98f, 0.98f, 0.98f, sclera_a * catch_a * 0.9f);
                            }

                            const float upper_arc =
                                ey - 0.013f * std::sqrt(std::max(0.0f, 1.0f - std::min(1.0f, dx * dx)));
                            const float lash_a =
                                (1.0f - smoothstep_f(0.75f, 1.15f, std::fabs(dx))) *
                                std::exp(-((ny - upper_arc) * (ny - upper_arc)) / 0.000010f);
                            blend_rgb(fr, fg, fb, 0.11f, 0.08f, 0.07f, lash_a * 0.90f);
                        }
                    }

                    // Shaded lips + lip parting line.
                    const float mx = (nx - 0.50f) / 0.054f;
                    if (std::fabs(mx) < 1.2f) {
                        const float mouth_y = 0.492f;
                        const float bow = 0.003f * std::cos(mx * 3.14159265f) *
                                          (1.0f - smoothstep_f(0.0f, 0.7f, std::fabs(mx)));
                        const float upper_top = mouth_y - 0.011f * (1.0f - 0.6f * mx * mx) + bow;
                        const float lower_bot = mouth_y + 0.014f * (1.0f - 0.7f * mx * mx);
                        const float mid_line = mouth_y + 0.001f * mx * mx;
                        const float lip_x_mask = 1.0f - smoothstep_f(0.72f, 1.05f, std::fabs(mx));
                        const float in_upper = smoothstep_f(upper_top - 0.003f, upper_top + 0.003f, ny) *
                                               (1.0f - smoothstep_f(mid_line - 0.002f, mid_line + 0.002f, ny));
                        const float in_lower = smoothstep_f(mid_line - 0.002f, mid_line + 0.002f, ny) *
                                               (1.0f - smoothstep_f(lower_bot - 0.003f, lower_bot + 0.003f, ny));
                        const float lip_part =
                            std::exp(-((ny - mid_line) * (ny - mid_line)) / 0.0000045f) * lip_x_mask;
                        blend_rgb(fr, fg, fb, 0.62f, 0.30f, 0.30f, in_upper * lip_x_mask * 0.85f);
                        blend_rgb(fr, fg, fb, 0.73f, 0.36f, 0.35f, in_lower * lip_x_mask * 0.85f);
                        blend_rgb(fr, fg, fb, 0.28f, 0.13f, 0.13f, lip_part * 0.85f);
                    }

                    // Subtle skin micro-texture.
                    const float pore = hash_signed(x, y, seed) * 0.012f;
                    fr = clamp01(fr + pore);
                    fg = clamp01(fg + pore * 0.9f);
                    fb = clamp01(fb + pore * 0.8f);

                    blend_rgb(sr, sg, sb, fr, fg, fb, face_alpha);
                }

                // Hairline / bangs framing top of forehead.
                const float bang_d = ((nx - 0.50f) / 0.175f) * ((nx - 0.50f) / 0.175f) +
                                     ((ny - 0.165f) / 0.075f) * ((ny - 0.165f) / 0.075f);
                const float bang_a = (1.0f - smoothstep_f(0.80f, 1.05f, std::sqrt(bang_d))) *
                                     (1.0f - smoothstep_f(0.18f, 0.225f, ny));
                if (bang_a > 0.001f) {
                    blend_rgb(sr, sg, sb, 0.14f, 0.10f, 0.085f, bang_a);
                }

                const size_t base = static_cast<size_t>(x) * 4u;
                row[base + 0] = srgb_to_linear(sr);
                row[base + 1] = srgb_to_linear(sg);
                row[base + 2] = srgb_to_linear(sb);
                row[base + 3] = 1.0f;
            }
        }
    };

    if (static_cast<size_t>(width) * static_cast<size_t>(height) >= 262144u) {
        ThreadPool pool;
        constexpr int32_t kRowBlock = 64;
        const size_t num_blocks = static_cast<size_t>((height + kRowBlock - 1) / kRowBlock);
        pool.parallel_for(num_blocks, [&](size_t b) {
            const int32_t y0 = static_cast<int32_t>(b) * kRowBlock;
            render_rows(y0, std::min(height, y0 + kRowBlock));
        });
    } else {
        render_rows(0, height);
    }

    img->mark_host_modified();
    return img;
}

bool FaceAnalyzer::is_cnn_detector_available() {
#if PORTRAITFLOW_ENABLE_FACEDETECT
    return true;
#else
    return false;
#endif
}

std::string FaceAnalyzer::detector_backend_info() {
#if PORTRAITFLOW_ENABLE_FACEDETECT
    return "libfacedetection CNN";
#else
    return "Synthetic Geometry Fallback";
#endif
}

FaceAnalysisResult FaceAnalyzer::analyze(const ImageBuffer& linear_img, bool fallback_synthetic) {
    const int32_t W = linear_img.width();
    const int32_t H = linear_img.height();
    const int32_t ch = linear_img.channels();
    if (W <= 0 || H <= 0 || ch < 3) {
        throw std::invalid_argument("FaceAnalyzer::analyze: invalid image dimensions or channel count");
    }
    if (!linear_img.has_host_memory()) {
        throw std::runtime_error("FaceAnalyzer::analyze: input ImageBuffer has no host memory");
    }

    FaceAnalysisResult result;
    bool found_cnn = false;

#if PORTRAITFLOW_ENABLE_FACEDETECT
    constexpr int32_t kMaxDetDim = 640;
    const int32_t max_dim = std::max(W, H);
    int32_t det_w = W;
    int32_t det_h = H;
    if (max_dim > kMaxDetDim) {
        const float scale = static_cast<float>(kMaxDetDim) / static_cast<float>(max_dim);
        det_w = std::max<int32_t>(1, static_cast<int32_t>(std::lround(static_cast<float>(W) * scale)));
        det_h = std::max<int32_t>(1, static_cast<int32_t>(std::lround(static_cast<float>(H) * scale)));
    }

    if (det_w >= 16 && det_h >= 16) {
        ImagePtr det_img_owned;
        const ImageBuffer* det_src = &linear_img;
        if (det_w != W || det_h != H) {
            det_img_owned = resize_bilinear_cpu(linear_img, det_w, det_h);
            det_src = det_img_owned.get();
        }

        const float* src_ptr = det_src->host_data();
        const int32_t src_ch = det_src->channels();
        const size_t npix = static_cast<size_t>(det_w) * static_cast<size_t>(det_h);
        std::vector<uint8_t> bgr(npix * 3u);
        for (size_t i = 0; i < npix; ++i) {
            const float* px = src_ptr + i * static_cast<size_t>(src_ch);
            const auto to_u8 = [](float lin) -> uint8_t {
                const int32_t q = static_cast<int32_t>(std::lround(linear_to_srgb(lin) * 255.0f));
                return static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, q)));
            };
            // libfacedetection expects 3-channel BGR byte order.
            bgr[i * 3u + 0u] = to_u8(px[2]);
            bgr[i * 3u + 1u] = to_u8(px[1]);
            bgr[i * 3u + 2u] = to_u8(px[0]);
        }

        // 8-byte aligned result buffer of FACEDETECTION_RESULT_BUFFER_SIZE bytes.
        std::vector<uint64_t> result_buf((FACEDETECTION_RESULT_BUFFER_SIZE + 7u) / 8u, 0u);
        int* det_results = nullptr;
        {
            // facedetect_cnn initializes shared global weights lazily on first invocation.
            static std::mutex s_fdt_mutex;
            std::lock_guard<std::mutex> lock(s_fdt_mutex);
            det_results = facedetect_cnn(
                reinterpret_cast<unsigned char*>(result_buf.data()),
                bgr.data(),
                det_w,
                det_h,
                det_w * 3);
        }

        const int count = (det_results != nullptr) ? det_results[0] : 0;
        int best_score = 44;
        const short* best_face = nullptr;
        for (int i = 0; i < count; ++i) {
            const short* p = reinterpret_cast<const short*>(det_results + 1) +
                             static_cast<size_t>(FACEDETECTION_RESULT_STRIDE_SHORTS) * static_cast<size_t>(i);
            const int score = static_cast<int>(p[0]);
            if (score >= 45 && score > best_score && p[3] > 0 && p[4] > 0) {
                best_score = score;
                best_face = p;
            }
        }

        if (best_face != nullptr) {
            const float inv_dw = 1.0f / static_cast<float>(det_w);
            const float inv_dh = 1.0f / static_cast<float>(det_h);

            PortraitLandmarks& lm = result.landmarks;
            lm.valid = true;
            lm.detected_by_model = true;
            lm.face.x = clamp01(static_cast<float>(best_face[1]) * inv_dw);
            lm.face.y = clamp01(static_cast<float>(best_face[2]) * inv_dh);
            lm.face.width = clamp01(static_cast<float>(best_face[3]) * inv_dw);
            lm.face.height = clamp01(static_cast<float>(best_face[4]) * inv_dh);
            lm.face.confidence = clamp01(static_cast<float>(best_face[0]) * 0.01f);

            lm.left_eye = LandmarkPoint{
                clamp01(static_cast<float>(best_face[5]) * inv_dw),
                clamp01(static_cast<float>(best_face[6]) * inv_dh)
            };
            lm.right_eye = LandmarkPoint{
                clamp01(static_cast<float>(best_face[7]) * inv_dw),
                clamp01(static_cast<float>(best_face[8]) * inv_dh)
            };
            if (lm.left_eye.x > lm.right_eye.x) {
                std::swap(lm.left_eye, lm.right_eye);
            }

            lm.nose_tip = LandmarkPoint{
                clamp01(static_cast<float>(best_face[9]) * inv_dw),
                clamp01(static_cast<float>(best_face[10]) * inv_dh)
            };
            lm.mouth_left = LandmarkPoint{
                clamp01(static_cast<float>(best_face[11]) * inv_dw),
                clamp01(static_cast<float>(best_face[12]) * inv_dh)
            };
            lm.mouth_right = LandmarkPoint{
                clamp01(static_cast<float>(best_face[13]) * inv_dw),
                clamp01(static_cast<float>(best_face[14]) * inv_dh)
            };
            if (lm.mouth_left.x > lm.mouth_right.x) {
                std::swap(lm.mouth_left, lm.mouth_right);
            }

            build_jaw_and_body_from_face(lm);
            found_cnn = true;
            result.detected_by_cnn = true;
            result.detector_backend = "libfacedetection CNN";
        }
    }
#endif

    if (!found_cnn) {
        result.detected_by_cnn = false;
        result.detector_backend = is_cnn_detector_available()
                                      ? "libfacedetection CNN (fallback)"
                                      : "Synthetic Geometry Fallback";
        if (fallback_synthetic) {
            result.landmarks = generate_synthetic_landmarks(W, H);
            result.landmarks.detected_by_model = false;
        }
    }

    // Rasterize soft anti-aliased skin_mask, face_mask, and cheek_mask (RGBA32F [0, 1]).
    result.skin_mask = ImageBuffer::create(W, H, 4);
    result.face_mask = ImageBuffer::create(W, H, 4);
    result.cheek_mask = ImageBuffer::create(W, H, 4);

    const float* src_data = linear_img.host_data();
    float* skin_data = result.skin_mask->host_data();
    float* face_data = result.face_mask->host_data();
    float* cheek_data = result.cheek_mask->host_data();

    const PortraitLandmarks& lm = result.landmarks;
    const bool has_lm = lm.valid;

    const float f_cx = lm.face.x + 0.5f * lm.face.width;
    const float f_cy = lm.face.y + 0.5f * lm.face.height;
    const float f_rx = std::max(0.02f, 0.52f * lm.face.width);
    const float f_ry = std::max(0.02f, 0.55f * lm.face.height);

    const float neck_cx = f_cx;
    const float neck_cy = lm.face.y + lm.face.height * 1.18f;
    const float neck_rx = std::max(0.02f, 0.28f * lm.face.width);
    const float neck_ry = std::max(0.02f, 0.36f * lm.face.height);

    const float eye_mid_y = 0.5f * (lm.left_eye.y + lm.right_eye.y);
    const float mouth_mid_y = 0.5f * (lm.mouth_left.y + lm.mouth_right.y);
    const float cheek_y = eye_mid_y + 0.52f * (mouth_mid_y - eye_mid_y);
    const float lcheek_x = lm.left_eye.x - 0.06f * lm.face.width;
    const float rcheek_x = lm.right_eye.x + 0.06f * lm.face.width;
    const float cheek_rx = std::max(0.015f, 0.17f * lm.face.width);
    const float cheek_ry = std::max(0.015f, 0.13f * lm.face.height);

    const float inv_w = 1.0f / static_cast<float>(W);
    const float inv_h = 1.0f / static_cast<float>(H);

    auto rasterize_rows = [&](int32_t y_begin, int32_t y_end) {
        for (int32_t y = y_begin; y < y_end; ++y) {
            const float ny = (static_cast<float>(y) + 0.5f) * inv_h;
            const float* s_row = src_data + static_cast<size_t>(y) * static_cast<size_t>(W) * static_cast<size_t>(ch);
            float* sk_row = skin_data + static_cast<size_t>(y) * static_cast<size_t>(W) * 4u;
            float* fc_row = face_data + static_cast<size_t>(y) * static_cast<size_t>(W) * 4u;
            float* ck_row = cheek_data + static_cast<size_t>(y) * static_cast<size_t>(W) * 4u;

            for (int32_t x = 0; x < W; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f) * inv_w;
                const float* sp = s_row + static_cast<size_t>(x) * static_cast<size_t>(ch);
                const float skin_p = skin_weight(sp[0], sp[1], sp[2]);

                float face_val = 0.0f;
                float skin_val = skin_p;
                float cheek_val = 0.0f;

                if (has_lm) {
                    const float fd = std::sqrt(((nx - f_cx) / f_rx) * ((nx - f_cx) / f_rx) +
                                               ((ny - f_cy) / f_ry) * ((ny - f_cy) / f_ry));
                    face_val = 1.0f - smoothstep_f(0.75f, 1.05f, fd);

                    const float face_region = 1.0f - smoothstep_f(0.85f, 1.25f, fd);
                    const float nd = std::sqrt(((nx - neck_cx) / neck_rx) * ((nx - neck_cx) / neck_rx) +
                                               ((ny - neck_cy) / neck_ry) * ((ny - neck_cy) / neck_ry));
                    const float neck_region = 1.0f - smoothstep_f(0.80f, 1.20f, nd);
                    const float region_w = std::max(face_region, neck_region);

                    skin_val = clamp01(skin_p * (0.20f + 0.80f * region_w));

                    const float ld2 = ((nx - lcheek_x) / cheek_rx) * ((nx - lcheek_x) / cheek_rx) +
                                      ((ny - cheek_y) / cheek_ry) * ((ny - cheek_y) / cheek_ry);
                    const float rd2 = ((nx - rcheek_x) / cheek_rx) * ((nx - rcheek_x) / cheek_rx) +
                                      ((ny - cheek_y) / cheek_ry) * ((ny - cheek_y) / cheek_ry);
                    const float lc = ld2 < 1.0f ? (1.0f - ld2) * (1.0f - ld2) : 0.0f;
                    const float rc = rd2 < 1.0f ? (1.0f - rd2) * (1.0f - rd2) : 0.0f;
                    cheek_val = clamp01(std::max(lc, rc) * (0.30f + 0.70f * skin_val) *
                                        (1.0f - smoothstep_f(0.85f, 1.10f, fd)));
                }

                const size_t di = static_cast<size_t>(x) * 4u;
                sk_row[di + 0] = skin_val;
                sk_row[di + 1] = skin_val;
                sk_row[di + 2] = skin_val;
                sk_row[di + 3] = skin_val;

                fc_row[di + 0] = face_val;
                fc_row[di + 1] = face_val;
                fc_row[di + 2] = face_val;
                fc_row[di + 3] = face_val;

                ck_row[di + 0] = cheek_val;
                ck_row[di + 1] = cheek_val;
                ck_row[di + 2] = cheek_val;
                ck_row[di + 3] = cheek_val;
            }
        }
    };

    if (static_cast<size_t>(W) * static_cast<size_t>(H) >= 262144u) {
        ThreadPool pool;
        constexpr int32_t kRowBlock = 64;
        const size_t num_blocks = static_cast<size_t>((H + kRowBlock - 1) / kRowBlock);
        pool.parallel_for(num_blocks, [&](size_t b) {
            const int32_t y0 = static_cast<int32_t>(b) * kRowBlock;
            rasterize_rows(y0, std::min(H, y0 + kRowBlock));
        });
    } else {
        rasterize_rows(0, H);
    }

    result.skin_mask->mark_host_modified();
    result.face_mask->mark_host_modified();
    result.cheek_mask->mark_host_modified();
    return result;
}

FaceAnalysisNode::FaceAnalysisNode(std::string name, bool fallback_synthetic)
    : Node(std::move(name), "FaceAnalysis") {
    params_["fallback_synthetic"] = fallback_synthetic;
}

void FaceAnalysisNode::execute(const NodeExecutionContext& ctx) {
    ConstImagePtr src_img = ctx.get_input("image");
    if (!src_img) {
        throw std::runtime_error("FaceAnalysisNode '" + name_ + "': missing 'image' input");
    }

    ctx.backend.ensure_host(*src_img);

    const bool fallback = get_param_bool(params_, "fallback_synthetic", true);
    FaceAnalysisResult res = FaceAnalyzer::analyze(*src_img, fallback);

    ctx.outputs["landmarks"] = encode_landmarks_buffer(res.landmarks);
    ctx.outputs["skin_mask"] = std::move(res.skin_mask);
    ctx.outputs["face_mask"] = std::move(res.face_mask);
    ctx.outputs["cheek_mask"] = std::move(res.cheek_mask);
}

}  // namespace portraitflow
