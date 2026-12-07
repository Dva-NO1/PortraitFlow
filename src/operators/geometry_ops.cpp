#include "portraitflow/operators.hpp"
#include "portraitflow/face_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace portraitflow {
namespace {

// Exact < 2^24 integer value ("PFL") so IEEE-754 binary32 encodes it with zero rounding error.
constexpr float kLandmarkBufferMagic = 5260876.0f;
constexpr float kLandmarkBufferVersion = 1.0f;
constexpr int32_t kFixedLandmarkPixels = 8;
constexpr size_t kMaxJawContourPoints = 512;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline void push_point_if_nonempty(std::vector<WarpControlPoint>& pts,
                                     float src_x, float src_y,
                                     float dst_x, float dst_y,
                                     float radius, float weight = 1.0f) {
    const float disp = std::hypot(src_x - dst_x, src_y - dst_y) * std::fabs(weight);
    if (disp > 1e-6f && radius > 1e-6f) {
        pts.push_back(WarpControlPoint{src_x, src_y, dst_x, dst_y, radius, weight});
    }
}

bool valid_body_pair(const LandmarkPoint& left, const LandmarkPoint& right) {
    return std::isfinite(left.x) && std::isfinite(left.y) &&
           std::isfinite(right.x) && std::isfinite(right.y) &&
           right.x > left.x + 1e-3f &&
           left.x >= -0.5f && right.x <= 1.5f &&
           left.y > 0.0f && right.y > 0.0f;
}

}  // namespace

ImagePtr encode_landmarks_buffer(const PortraitLandmarks& landmarks) {
    const size_t jaw_count = std::min<size_t>(landmarks.jaw_contour.size(), kMaxJawContourPoints);
    const int32_t width = kFixedLandmarkPixels + static_cast<int32_t>(jaw_count);
    ImagePtr buf = ImageBuffer::create(width, 1, 4);
    float* p = buf->host_data();

    // Pixel 0: magic, valid, detected_by_model, jaw_count
    p[0] = kLandmarkBufferMagic;
    p[1] = landmarks.valid ? 1.0f : 0.0f;
    p[2] = landmarks.detected_by_model ? 1.0f : 0.0f;
    p[3] = static_cast<float>(jaw_count);

    // Pixel 1: face box rect
    p[4] = landmarks.face.x;
    p[5] = landmarks.face.y;
    p[6] = landmarks.face.width;
    p[7] = landmarks.face.height;

    // Pixel 2: face confidence, left_eye, right_eye.x
    p[8] = landmarks.face.confidence;
    p[9] = landmarks.left_eye.x;
    p[10] = landmarks.left_eye.y;
    p[11] = landmarks.right_eye.x;

    // Pixel 3: right_eye.y, nose_tip, mouth_left.x
    p[12] = landmarks.right_eye.y;
    p[13] = landmarks.nose_tip.x;
    p[14] = landmarks.nose_tip.y;
    p[15] = landmarks.mouth_left.x;

    // Pixel 4: mouth_left.y, mouth_right, body_left_shoulder.x
    p[16] = landmarks.mouth_left.y;
    p[17] = landmarks.mouth_right.x;
    p[18] = landmarks.mouth_right.y;
    p[19] = landmarks.body_left_shoulder.x;

    // Pixel 5: body_left_shoulder.y, body_right_shoulder, body_left_waist.x
    p[20] = landmarks.body_left_shoulder.y;
    p[21] = landmarks.body_right_shoulder.x;
    p[22] = landmarks.body_right_shoulder.y;
    p[23] = landmarks.body_left_waist.x;

    // Pixel 6: body_left_waist.y, body_right_waist, body_left_hip.x
    p[24] = landmarks.body_left_waist.y;
    p[25] = landmarks.body_right_waist.x;
    p[26] = landmarks.body_right_waist.y;
    p[27] = landmarks.body_left_hip.x;

    // Pixel 7: body_left_hip.y, body_right_hip, version
    p[28] = landmarks.body_left_hip.y;
    p[29] = landmarks.body_right_hip.x;
    p[30] = landmarks.body_right_hip.y;
    p[31] = kLandmarkBufferVersion;

    for (size_t i = 0; i < jaw_count; ++i) {
        const size_t base = static_cast<size_t>(kFixedLandmarkPixels + static_cast<int32_t>(i)) * 4u;
        p[base + 0] = landmarks.jaw_contour[i].x;
        p[base + 1] = landmarks.jaw_contour[i].y;
        p[base + 2] = 0.0f;
        p[base + 3] = 1.0f;
    }

    buf->mark_host_modified();
    return buf;
}

PortraitLandmarks decode_landmarks_buffer(const ImageBuffer& buffer) {
    PortraitLandmarks lm;
    if (buffer.height() != 1 || buffer.channels() != 4 ||
        buffer.width() < kFixedLandmarkPixels || !buffer.has_host_memory()) {
        return lm;
    }

    const float* p = buffer.host_data();
    const size_t fixed_floats = static_cast<size_t>(kFixedLandmarkPixels) * 4u;
    for (size_t i = 0; i < fixed_floats; ++i) {
        if (!std::isfinite(p[i])) {
            return lm;
        }
    }

    if (std::fabs(p[0] - kLandmarkBufferMagic) > 0.5f ||
        std::fabs(p[31] - kLandmarkBufferVersion) > 0.5f) {
        return lm;
    }
    if (p[3] < 0.0f || p[3] > static_cast<float>(kMaxJawContourPoints)) {
        return lm;
    }

    const size_t jaw_count = static_cast<size_t>(std::lround(p[3]));
    if (std::fabs(p[3] - static_cast<float>(jaw_count)) > 0.1f ||
        buffer.width() < kFixedLandmarkPixels + static_cast<int32_t>(jaw_count)) {
        return lm;
    }

    for (size_t i = 0; i < jaw_count; ++i) {
        const size_t base = static_cast<size_t>(kFixedLandmarkPixels + static_cast<int32_t>(i)) * 4u;
        if (!std::isfinite(p[base + 0]) || !std::isfinite(p[base + 1])) {
            return lm;
        }
    }

    lm.valid = (p[1] >= 0.5f);
    lm.detected_by_model = (p[2] >= 0.5f);

    lm.face.x = p[4];
    lm.face.y = p[5];
    lm.face.width = p[6];
    lm.face.height = p[7];
    lm.face.confidence = p[8];

    lm.left_eye = LandmarkPoint{p[9], p[10]};
    lm.right_eye = LandmarkPoint{p[11], p[12]};
    lm.nose_tip = LandmarkPoint{p[13], p[14]};
    lm.mouth_left = LandmarkPoint{p[15], p[16]};
    lm.mouth_right = LandmarkPoint{p[17], p[18]};

    lm.body_left_shoulder = LandmarkPoint{p[19], p[20]};
    lm.body_right_shoulder = LandmarkPoint{p[21], p[22]};
    lm.body_left_waist = LandmarkPoint{p[23], p[24]};
    lm.body_right_waist = LandmarkPoint{p[25], p[26]};
    lm.body_left_hip = LandmarkPoint{p[27], p[28]};
    lm.body_right_hip = LandmarkPoint{p[29], p[30]};

    lm.jaw_contour.reserve(jaw_count);
    for (size_t i = 0; i < jaw_count; ++i) {
        const size_t base = static_cast<size_t>(kFixedLandmarkPixels + static_cast<int32_t>(i)) * 4u;
        lm.jaw_contour.push_back(LandmarkPoint{p[base + 0], p[base + 1]});
    }

    return lm;
}

void GeometryWarpBase::set_explicit_landmarks(const PortraitLandmarks& landmarks) {
    explicit_landmarks_ = landmarks;
    has_explicit_landmarks_ = true;
}

PortraitLandmarks GeometryWarpBase::resolve_landmarks(const NodeExecutionContext& ctx,
                                                      int32_t w,
                                                      int32_t h) const {
    if (has_explicit_landmarks_) {
        return explicit_landmarks_;
    }

    ConstImagePtr lm_buf = ctx.get_input("landmarks");
    if (lm_buf) {
        if (lm_buf->sync_state() == SyncState::DeviceOnly) {
            ctx.backend.ensure_host(*lm_buf);
        }
        PortraitLandmarks decoded = decode_landmarks_buffer(*lm_buf);
        if (decoded.valid) {
            return decoded;
        }
    }

    return generate_synthetic_landmarks(std::max<int32_t>(1, w), std::max<int32_t>(1, h));
}

int32_t GeometryWarpBase::halo_radius(float resolution_scale) const {
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const int32_t ref_dim = std::max<int32_t>(1, static_cast<int32_t>(std::lround(1024.0f * scale)));
    return halo_radius_for_size(ref_dim, ref_dim, scale);
}

int32_t GeometryWarpBase::halo_radius_for_size(int32_t width,
                                                int32_t height,
                                                float resolution_scale) const {
    (void)resolution_scale;
    if (!is_enabled() || width <= 0 || height <= 0) {
        return 0;
    }

    const PortraitLandmarks lm =
        has_explicit_landmarks_ ? explicit_landmarks_ : generate_synthetic_landmarks(width, height);
    const std::vector<WarpControlPoint> pts = build_control_points(lm);
    if (pts.empty()) {
        return 0;
    }

    const float aspect = static_cast<float>(width) / static_cast<float>(std::max<int32_t>(1, height));
    float max_disp_norm = 0.0f;
    for (const WarpControlPoint& c : pts) {
        const float single_disp = std::hypot(c.src_x - c.dst_x, c.src_y - c.dst_y) * std::fabs(c.weight);
        max_disp_norm = std::max(max_disp_norm, single_disp);

        // Evaluate overlapping Wendland sum at control point target so nearby points never under-bound halo.
        float du = 0.0f;
        float dv = 0.0f;
        for (const WarpControlPoint& o : pts) {
            if (o.radius <= 1e-6f) continue;
            const float ox = (c.dst_x - o.dst_x) * aspect;
            const float oy = c.dst_y - o.dst_y;
            const float d = std::sqrt(ox * ox + oy * oy);
            if (d < o.radius) {
                const float rn = d / o.radius;
                const float t = 1.0f - rn;
                const float w = t * t * t * t * (4.0f * rn + 1.0f) * o.weight;
                du += w * (o.src_x - o.dst_x);
                dv += w * (o.src_y - o.dst_y);
            }
        }
        max_disp_norm = std::max(max_disp_norm, std::hypot(du, dv));
    }

    if (max_disp_norm <= 1e-7f) {
        return 0;
    }
    if (!has_explicit_landmarks_) {
        // Conservative safety factor in case runtime CNN face detection spans wider than synthetic face.
        const float margin = std::max(1.5f, 0.85f / std::max(0.15f, lm.face.width));
        max_disp_norm *= margin;
    }

    const int32_t max_dim = std::max(width, height);
    return static_cast<int32_t>(std::ceil(max_disp_norm * static_cast<float>(max_dim))) + 4;
}

void GeometryWarpBase::execute(const NodeExecutionContext& ctx) {
    ConstImagePtr src_img = ctx.get_input("image");
    if (!src_img) {
        throw std::runtime_error(type_name_ + " '" + name_ + "': missing 'image' input");
    }

    const int32_t W = src_img->width();
    const int32_t H = src_img->height();
    if (W <= 0 || H <= 0) {
        return;
    }

    const PortraitLandmarks lm = resolve_landmarks(ctx, W, H);
    WarpParams params;
    params.control_points = build_control_points(lm);

    ImagePtr out_img = ctx.allocate_output(W, H);
    ctx.backend.warp_bicubic(*src_img, *out_img, params, ctx.tile_size, ctx.roi);
    ctx.outputs["image"] = std::move(out_img);
}

FaceSlimNode::FaceSlimNode(std::string name,
                           float strength,
                           float jaw_contour,
                           float chin_taper)
    : GeometryWarpBase(std::move(name), "FaceSlim") {
    params_["strength"] = strength;
    params_["jaw_contour"] = jaw_contour;
    params_["chin_taper"] = chin_taper;
}

std::vector<WarpControlPoint> FaceSlimNode::build_control_points(const PortraitLandmarks& lm) const {
    const float strength = clampf(get_param_float(params_, "strength", 0.35f), -0.5f, 1.0f);
    const float jaw_contour = clampf(get_param_float(params_, "jaw_contour", 0.30f), -0.5f, 1.0f);
    const float chin_taper = clampf(get_param_float(params_, "chin_taper", 0.20f), -0.5f, 1.0f);

    if (std::fabs(strength) <= 1e-6f &&
        std::fabs(jaw_contour) <= 1e-6f &&
        std::fabs(chin_taper) <= 1e-6f) {
        return {};
    }
    if (!lm.valid || lm.face.width <= 1e-4f || lm.face.height <= 1e-4f) {
        return {};
    }

    const float fw = lm.face.width;
    const float fh = lm.face.height;
    const float cx = lm.face.x + 0.5f * fw;
    const float face_dim = std::max(fw, fh);

    std::vector<WarpControlPoint> pts;
    pts.reserve(12);

    // Mid-cheek inward sculpting controlled by strength.
    if (std::fabs(strength) > 1e-6f) {
        const float cheek_y = lm.face.y + 0.56f * fh;
        const float cheek_dx = 0.060f * fw * strength;
        const float cheek_r = std::max(0.05f, 0.34f * face_dim);
        const float lx = lm.face.x + 0.08f * fw;
        const float rx = lm.face.x + 0.92f * fw;
        push_point_if_nonempty(pts, lx, cheek_y, lx + cheek_dx, cheek_y, cheek_r);
        push_point_if_nonempty(pts, rx, cheek_y, rx - cheek_dx, cheek_y, cheek_r);
    }

    // Jawline contour & chin tapering along jaw contour (capped well below 64 points).
    std::vector<LandmarkPoint> jaw_pts = lm.jaw_contour;
    if (jaw_pts.size() < 3) {
        jaw_pts = {
            LandmarkPoint{lm.face.x + 0.12f * fw, lm.face.y + 0.70f * fh},
            LandmarkPoint{lm.face.x + 0.28f * fw, lm.face.y + 0.88f * fh},
            LandmarkPoint{cx, lm.face.y + 0.98f * fh},
            LandmarkPoint{lm.face.x + 0.72f * fw, lm.face.y + 0.88f * fh},
            LandmarkPoint{lm.face.x + 0.88f * fw, lm.face.y + 0.70f * fh},
        };
    }

    const size_t max_jaw = 9;
    const size_t step = jaw_pts.size() > max_jaw ? ((jaw_pts.size() + max_jaw - 1) / max_jaw) : 1;
    for (size_t i = 0; i < jaw_pts.size(); i += step) {
        const LandmarkPoint& p = jaw_pts[i];
        const float rel_x = (p.x - cx) / std::max(1e-4f, 0.5f * fw);
        const float abs_rx = std::min(1.2f, std::fabs(rel_x));
        if (abs_rx < 0.18f) {
            const float chin_lift = chin_taper * 0.045f * fh;
            const float chin_r = std::max(0.04f, 0.26f * face_dim);
            push_point_if_nonempty(pts, p.x, p.y, p.x, p.y - chin_lift, chin_r);
        } else {
            const float pull_ratio =
                0.075f * jaw_contour + 0.050f * strength + 0.025f * chin_taper * (1.0f - 0.5f * abs_rx);
            const float dx = (cx - p.x) * pull_ratio;
            const float dy = -chin_taper * 0.015f * fh * (1.0f - std::min(1.0f, abs_rx));
            const float jaw_r = std::max(0.05f, 0.30f * face_dim);
            push_point_if_nonempty(pts, p.x, p.y, p.x + dx, p.y + dy, jaw_r);
        }
    }

    return pts;
}

FacialFeatureNode::FacialFeatureNode(std::string name,
                                     float eye_enlarge,
                                     float nose_slim,
                                     float mouth_smile)
    : GeometryWarpBase(std::move(name), "FacialFeature") {
    params_["eye_enlarge"] = eye_enlarge;
    params_["nose_slim"] = nose_slim;
    params_["mouth_smile"] = mouth_smile;
}

std::vector<WarpControlPoint> FacialFeatureNode::build_control_points(const PortraitLandmarks& lm) const {
    const float eye_enlarge = clampf(get_param_float(params_, "eye_enlarge", 0.25f), -0.5f, 1.0f);
    const float nose_slim = clampf(get_param_float(params_, "nose_slim", 0.25f), -0.5f, 1.0f);
    const float mouth_smile = clampf(get_param_float(params_, "mouth_smile", 0.20f), -0.5f, 1.0f);

    if (std::fabs(eye_enlarge) <= 1e-6f &&
        std::fabs(nose_slim) <= 1e-6f &&
        std::fabs(mouth_smile) <= 1e-6f) {
        return {};
    }
    if (!lm.valid || lm.face.width <= 1e-4f || lm.face.height <= 1e-4f) {
        return {};
    }

    const float fw = lm.face.width;
    const float fh = lm.face.height;
    const float face_dim = std::max(fw, fh);

    std::vector<WarpControlPoint> pts;
    pts.reserve(12);

    // Radial outward eye enlargement (in backward warp: dst is farther out than src).
    if (std::fabs(eye_enlarge) > 1e-6f) {
        const float ring_rx = 0.085f * fw;
        const float ring_ry = 0.055f * fh;
        const float eye_r = std::max(0.035f, 0.16f * face_dim);
        const float k = 0.24f * eye_enlarge;
        constexpr float kDirs[4][2] = {{1.0f, 0.0f}, {-1.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, -1.0f}};

        for (const LandmarkPoint& eye : {lm.left_eye, lm.right_eye}) {
            for (const auto& dir : kDirs) {
                const float dx = dir[0] * ring_rx;
                const float dy = dir[1] * ring_ry;
                const float dst_x = eye.x + dx;
                const float dst_y = eye.y + dy;
                const float src_x = eye.x + dx * (1.0f - k);
                const float src_y = eye.y + dy * (1.0f - k);
                push_point_if_nonempty(pts, src_x, src_y, dst_x, dst_y, eye_r);
            }
        }
    }

    // Inward nose-wing slimming toward nose tip X.
    if (std::fabs(nose_slim) > 1e-6f) {
        const float wing_dx = 0.075f * fw;
        const float slim_dx = wing_dx * (0.28f * nose_slim);
        const float nose_r = std::max(0.03f, 0.13f * face_dim);
        const float lw_x = lm.nose_tip.x - wing_dx;
        const float rw_x = lm.nose_tip.x + wing_dx;
        push_point_if_nonempty(pts, lw_x, lm.nose_tip.y, lw_x + slim_dx, lm.nose_tip.y, nose_r);
        push_point_if_nonempty(pts, rw_x, lm.nose_tip.y, rw_x - slim_dx, lm.nose_tip.y, nose_r);
    }

    // Upward & outward mouth-corner smile lift.
    if (std::fabs(mouth_smile) > 1e-6f) {
        const float smile_r = std::max(0.03f, 0.12f * face_dim);
        const float out_dx = 0.018f * fw * mouth_smile;
        const float lift_dy = 0.035f * fh * mouth_smile;
        push_point_if_nonempty(pts,
                               lm.mouth_left.x, lm.mouth_left.y,
                               lm.mouth_left.x - out_dx, lm.mouth_left.y - lift_dy,
                               smile_r);
        push_point_if_nonempty(pts,
                               lm.mouth_right.x, lm.mouth_right.y,
                               lm.mouth_right.x + out_dx, lm.mouth_right.y - lift_dy,
                               smile_r);
    }

    return pts;
}

BodySlimNode::BodySlimNode(std::string name,
                           float waist_slim,
                           float shoulder_narrow,
                           float hip_curve)
    : GeometryWarpBase(std::move(name), "BodySlim") {
    params_["waist_slim"] = waist_slim;
    params_["shoulder_narrow"] = shoulder_narrow;
    params_["hip_curve"] = hip_curve;
}

std::vector<WarpControlPoint> BodySlimNode::build_control_points(const PortraitLandmarks& lm) const {
    const float waist_slim = clampf(get_param_float(params_, "waist_slim", 0.30f), -0.5f, 1.0f);
    const float shoulder_narrow = clampf(get_param_float(params_, "shoulder_narrow", 0.20f), -0.5f, 1.0f);
    const float hip_curve = clampf(get_param_float(params_, "hip_curve", 0.15f), -0.5f, 1.0f);

    if (std::fabs(waist_slim) <= 1e-6f &&
        std::fabs(shoulder_narrow) <= 1e-6f &&
        std::fabs(hip_curve) <= 1e-6f) {
        return {};
    }
    if (!lm.valid || lm.face.width <= 1e-4f || lm.face.height <= 1e-4f) {
        return {};
    }

    const float fw = lm.face.width;
    const float fh = lm.face.height;
    const float cx = lm.face.x + 0.5f * fw;
    const float cy = lm.face.y + 0.5f * fh;

    LandmarkPoint ls = lm.body_left_shoulder;
    LandmarkPoint rs = lm.body_right_shoulder;
    if (!valid_body_pair(ls, rs)) {
        const float sy = clampf(cy + 1.05f * fh, 0.10f, 0.92f);
        const float sh_half = std::min(0.42f, 0.95f * fw);
        ls = LandmarkPoint{cx - sh_half, sy};
        rs = LandmarkPoint{cx + sh_half, sy};
    }

    LandmarkPoint lw = lm.body_left_waist;
    LandmarkPoint rw = lm.body_right_waist;
    if (!valid_body_pair(lw, rw)) {
        const float wy = clampf(cy + 1.45f * fh, 0.15f, 0.96f);
        const float w_half = std::min(0.34f, 0.72f * fw);
        lw = LandmarkPoint{cx - w_half, wy};
        rw = LandmarkPoint{cx + w_half, wy};
    }

    LandmarkPoint lh = lm.body_left_hip;
    LandmarkPoint rh = lm.body_right_hip;
    if (!valid_body_pair(lh, rh)) {
        const float hy = clampf(cy + 1.75f * fh, 0.20f, 0.99f);
        const float h_half = std::min(0.38f, 0.82f * fw);
        lh = LandmarkPoint{cx - h_half, hy};
        rh = LandmarkPoint{cx + h_half, hy};
    }

    std::vector<WarpControlPoint> pts;
    pts.reserve(6);

    if (std::fabs(shoulder_narrow) > 1e-6f) {
        const float span = rs.x - ls.x;
        const float pull = 0.5f * span * (0.12f * shoulder_narrow);
        const float r = std::max(0.08f, 0.55f * span);
        push_point_if_nonempty(pts, ls.x, ls.y, ls.x + pull, ls.y, r);
        push_point_if_nonempty(pts, rs.x, rs.y, rs.x - pull, rs.y, r);
    }

    if (std::fabs(waist_slim) > 1e-6f) {
        const float span = rw.x - lw.x;
        const float pull = 0.5f * span * (0.16f * waist_slim);
        const float r = std::max(0.08f, 0.55f * span);
        push_point_if_nonempty(pts, lw.x, lw.y, lw.x + pull, lw.y, r);
        push_point_if_nonempty(pts, rw.x, rw.y, rw.x - pull, rw.y, r);
    }

    if (std::fabs(hip_curve) > 1e-6f) {
        const float span = rh.x - lh.x;
        const float push_out = 0.5f * span * (0.07f * hip_curve);
        const float r = std::max(0.08f, 0.55f * span);
        push_point_if_nonempty(pts, lh.x, lh.y, lh.x - push_out, lh.y, r);
        push_point_if_nonempty(pts, rh.x, rh.y, rh.x + push_out, rh.y, r);
    }

    return pts;
}

}  // namespace portraitflow
