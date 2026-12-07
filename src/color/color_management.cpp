#include "portraitflow/color_management.hpp"
#include "portraitflow/io.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#if PORTRAITFLOW_ENABLE_LCMS2
#include <lcms2.h>
#endif

namespace portraitflow {
namespace {

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline float srgb_to_linear_fallback(float c) {
    c = clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linear_to_srgb_fallback(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline void linear_srgb_to_linear_p3_fallback(float r, float g, float b,
                                              float& out_r, float& out_g, float& out_b) {
    out_r = clamp01(0.8224621f * r + 0.1775380f * g);
    out_g = clamp01(0.0331941f * r + 0.9668058f * g);
    out_b = clamp01(0.0170827f * r + 0.0723974f * g + 0.9105199f * b);
}

inline void linear_p3_to_linear_srgb_fallback(float r, float g, float b,
                                              float& out_r, float& out_g, float& out_b) {
    out_r = clamp01(1.2249401f * r - 0.2249402f * g);
    out_g = clamp01(-0.0420569f * r + 1.0420571f * g);
    out_b = clamp01(-0.0196376f * r - 0.0786361f * g + 1.0982737f * b);
}

ImagePtr convert_color_space_fallback(const ImageBuffer& src,
                                      ColorSpace src_space,
                                      ColorSpace dst_space) {
    const int32_t w = src.width();
    const int32_t h = src.height();
    const int32_t ch = src.channels();
    auto dst = ImageBuffer::create(w, h, ch);
    const float* sdata = src.host_data();
    float* ddata = dst->host_data();
    const size_t pixels = src.pixel_count();

    for (size_t i = 0; i < pixels; ++i) {
        const float* sp = sdata + i * static_cast<size_t>(ch);
        float* dp = ddata + i * static_cast<size_t>(ch);

        float lr = clamp01(sp[0]);
        float lg = clamp01(sp[1]);
        float lb = clamp01(sp[2]);
        if (src_space == ColorSpace::SRGB) {
            lr = srgb_to_linear_fallback(lr);
            lg = srgb_to_linear_fallback(lg);
            lb = srgb_to_linear_fallback(lb);
        } else if (src_space == ColorSpace::DisplayP3) {
            const float pr = srgb_to_linear_fallback(lr);
            const float pg = srgb_to_linear_fallback(lg);
            const float pb = srgb_to_linear_fallback(lb);
            linear_p3_to_linear_srgb_fallback(pr, pg, pb, lr, lg, lb);
        }

        if (dst_space == ColorSpace::SRGB) {
            dp[0] = linear_to_srgb_fallback(lr);
            dp[1] = linear_to_srgb_fallback(lg);
            dp[2] = linear_to_srgb_fallback(lb);
        } else if (dst_space == ColorSpace::DisplayP3) {
            float pr = 0.0f;
            float pg = 0.0f;
            float pb = 0.0f;
            linear_srgb_to_linear_p3_fallback(lr, lg, lb, pr, pg, pb);
            dp[0] = linear_to_srgb_fallback(pr);
            dp[1] = linear_to_srgb_fallback(pg);
            dp[2] = linear_to_srgb_fallback(pb);
        } else {
            dp[0] = lr;
            dp[1] = lg;
            dp[2] = lb;
        }

        for (int32_t c = 3; c < ch; ++c) {
            dp[c] = clamp01(sp[c]);
        }
    }
    dst->mark_host_modified();
    return dst;
}

#if PORTRAITFLOW_ENABLE_LCMS2

struct CmsProfileDeleter {
    void operator()(cmsHPROFILE p) const {
        if (p != nullptr) {
            cmsCloseProfile(p);
        }
    }
};
using CmsProfilePtr = std::unique_ptr<std::remove_pointer_t<cmsHPROFILE>, CmsProfileDeleter>;

struct CmsTransformDeleter {
    void operator()(cmsHTRANSFORM x) const {
        if (x != nullptr) {
            cmsDeleteTransform(x);
        }
    }
};
using CmsTransformPtr = std::unique_ptr<std::remove_pointer_t<cmsHTRANSFORM>, CmsTransformDeleter>;

struct CmsToneCurveDeleter {
    void operator()(cmsToneCurve* t) const {
        if (t != nullptr) {
            cmsFreeToneCurve(t);
        }
    }
};
using CmsToneCurvePtr = std::unique_ptr<cmsToneCurve, CmsToneCurveDeleter>;

struct CmsMluDeleter {
    void operator()(cmsMLU* m) const {
        if (m != nullptr) {
            cmsMLUfree(m);
        }
    }
};
using CmsMluPtr = std::unique_ptr<cmsMLU, CmsMluDeleter>;

void set_profile_description(cmsHPROFILE profile, const char* text) {
    if (profile == nullptr || text == nullptr) {
        return;
    }
    CmsMluPtr mlu(cmsMLUalloc(nullptr, 1));
    if (!mlu) {
        return;
    }
    if (cmsMLUsetASCII(mlu.get(), "en", "US", text)) {
        cmsWriteTag(profile, cmsSigProfileDescriptionTag, mlu.get());
    }
}

std::string read_profile_description(cmsHPROFILE profile) {
    if (profile == nullptr) {
        return "";
    }
    const cmsUInt32Number needed =
        cmsGetProfileInfoASCII(profile, cmsInfoDescription, "en", "US", nullptr, 0);
    if (needed == 0) {
        return "";
    }
    std::string out(needed, '\0');
    const cmsUInt32Number written =
        cmsGetProfileInfoASCII(profile, cmsInfoDescription, "en", "US", out.data(), needed);
    if (written == 0) {
        return "";
    }
    while (!out.empty() && out.back() == '\0') {
        out.pop_back();
    }
    return out;
}

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

CmsProfilePtr create_cms_profile(ColorSpace space) {
    if (space == ColorSpace::SRGB) {
        return CmsProfilePtr(cmsCreate_sRGBProfile());
    }

    const cmsCIExyY d65{0.3127, 0.3290, 1.0};

    if (space == ColorSpace::DisplayP3) {
        const cmsCIExyYTRIPLE p3_primaries{
            {0.680, 0.320, 1.0},
            {0.265, 0.690, 1.0},
            {0.150, 0.060, 1.0}
        };
        const cmsFloat64Number srgb_params[5] = {
            2.4,
            1.0 / 1.055,
            0.055 / 1.055,
            1.0 / 12.92,
            0.04045
        };
        CmsToneCurvePtr trc(cmsBuildParametricToneCurve(nullptr, 4, srgb_params));
        if (!trc) {
            return nullptr;
        }
        cmsToneCurve* curves[3] = {trc.get(), trc.get(), trc.get()};
        CmsProfilePtr prof(cmsCreateRGBProfile(&d65, &p3_primaries, curves));
        if (!prof) {
            return nullptr;
        }
        cmsSetProfileVersion(prof.get(), 2.1);
        set_profile_description(prof.get(), "Display P3 (PortraitFlow)");
        return prof;
    }

    // ColorSpace::LinearSRGB
    const cmsCIExyYTRIPLE srgb_primaries{
        {0.6400, 0.3300, 1.0},
        {0.3000, 0.6000, 1.0},
        {0.1500, 0.0600, 1.0}
    };
    CmsToneCurvePtr trc(cmsBuildGamma(nullptr, 1.0));
    if (!trc) {
        return nullptr;
    }
    cmsToneCurve* curves[3] = {trc.get(), trc.get(), trc.get()};
    CmsProfilePtr prof(cmsCreateRGBProfile(&d65, &srgb_primaries, curves));
    if (!prof) {
        return nullptr;
    }
    cmsSetProfileVersion(prof.get(), 2.1);
    set_profile_description(prof.get(), "Linear sRGB (PortraitFlow)");
    return prof;
}

ImagePtr execute_rgba_transform(const ImageBuffer& src, cmsHTRANSFORM xform) {
    const int32_t w = src.width();
    const int32_t h = src.height();
    const int32_t ch = src.channels();
    auto dst = ImageBuffer::create(w, h, ch);
    const float* sdata = src.host_data();
    float* ddata = dst->host_data();

    auto transform_rows = [&](int32_t y_begin, int32_t y_end) {
        const size_t row_floats = static_cast<size_t>(w) * static_cast<size_t>(ch);
        for (int32_t y = y_begin; y < y_end; ++y) {
            const float* srow = sdata + static_cast<size_t>(y) * row_floats;
            float* drow = ddata + static_cast<size_t>(y) * row_floats;
            cmsDoTransform(xform, srow, drow, static_cast<cmsUInt32Number>(w));
            for (int32_t x = 0; x < w; ++x) {
                const float* sp = srow + static_cast<size_t>(x) * static_cast<size_t>(ch);
                float* dp = drow + static_cast<size_t>(x) * static_cast<size_t>(ch);
                dp[0] = clamp01(dp[0]);
                dp[1] = clamp01(dp[1]);
                dp[2] = clamp01(dp[2]);
                if (ch >= 4) {
                    dp[3] = clamp01(sp[3]);
                }
            }
        }
    };

    if (static_cast<size_t>(w) * static_cast<size_t>(h) >= 262144u) {
        ThreadPool pool;
        constexpr int32_t kBlock = 64;
        const size_t nblocks = static_cast<size_t>((h + kBlock - 1) / kBlock);
        pool.parallel_for(nblocks, [&](size_t b) {
            const int32_t y0 = static_cast<int32_t>(b) * kBlock;
            transform_rows(y0, std::min(h, y0 + kBlock));
        });
    } else {
        transform_rows(0, h);
    }

    dst->mark_host_modified();
    return dst;
}

ImagePtr execute_gray_to_rgba_transform(const ImageBuffer& src, cmsHTRANSFORM xform) {
    const int32_t w = src.width();
    const int32_t h = src.height();
    const int32_t ch = src.channels();
    auto dst = ImageBuffer::create(w, h, ch);
    const float* sdata = src.host_data();
    float* ddata = dst->host_data();

    std::vector<float> gray_row(static_cast<size_t>(w));
    std::vector<float> rgb_row(static_cast<size_t>(w) * 3u);

    for (int32_t y = 0; y < h; ++y) {
        const float* srow = sdata + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(ch);
        float* drow = ddata + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(ch);
        for (int32_t x = 0; x < w; ++x) {
            gray_row[static_cast<size_t>(x)] = clamp01(srow[static_cast<size_t>(x) * static_cast<size_t>(ch)]);
        }
        cmsDoTransform(xform, gray_row.data(), rgb_row.data(), static_cast<cmsUInt32Number>(w));
        for (int32_t x = 0; x < w; ++x) {
            const float* sp = srow + static_cast<size_t>(x) * static_cast<size_t>(ch);
            float* dp = drow + static_cast<size_t>(x) * static_cast<size_t>(ch);
            const size_t ri = static_cast<size_t>(x) * 3u;
            dp[0] = clamp01(rgb_row[ri + 0]);
            dp[1] = clamp01(rgb_row[ri + 1]);
            dp[2] = clamp01(rgb_row[ri + 2]);
            if (ch >= 4) {
                dp[3] = clamp01(sp[3]);
            }
        }
    }

    dst->mark_host_modified();
    return dst;
}

ImagePtr run_rgb_cms_transform(const ImageBuffer& src, cmsHPROFILE src_prof, cmsHPROFILE dst_prof) {
    if (src_prof == nullptr || dst_prof == nullptr ||
        (src.channels() != 3 && src.channels() != 4)) {
        return nullptr;
    }
    const cmsUInt32Number fmt = (src.channels() == 4) ? TYPE_RGBA_FLT : TYPE_RGB_FLT;
    const cmsUInt32Number alpha_flag =
        (src.channels() == 4) ? static_cast<cmsUInt32Number>(cmsFLAGS_COPY_ALPHA) : 0u;
    const cmsUInt32Number flags =
        alpha_flag |
        static_cast<cmsUInt32Number>(cmsFLAGS_NOOPTIMIZE) |
        static_cast<cmsUInt32Number>(cmsFLAGS_NOCACHE);
    CmsTransformPtr xform(cmsCreateTransform(
        src_prof, fmt,
        dst_prof, fmt,
        INTENT_RELATIVE_COLORIMETRIC, flags));
    if (!xform) {
        return nullptr;
    }
    return execute_rgba_transform(src, xform.get());
}

#endif  // PORTRAITFLOW_ENABLE_LCMS2

}  // namespace

bool ColorManager::is_lcms_available() {
#if PORTRAITFLOW_ENABLE_LCMS2
    return true;
#else
    return false;
#endif
}

std::string ColorManager::lcms_version() {
#if PORTRAITFLOW_ENABLE_LCMS2
    const int ver = cmsGetEncodedCMMversion();
    return "LittleCMS " + std::to_string(ver / 1000) + "." + std::to_string((ver % 1000) / 10);
#else
    return "Disabled";
#endif
}

std::vector<uint8_t> ColorManager::create_icc_profile(ColorSpace space) {
#if PORTRAITFLOW_ENABLE_LCMS2
    CmsProfilePtr prof = create_cms_profile(space);
    if (!prof) {
        return {};
    }
    cmsUInt32Number bytes_needed = 0;
    if (!cmsSaveProfileToMem(prof.get(), nullptr, &bytes_needed) || bytes_needed == 0) {
        return {};
    }
    std::vector<uint8_t> bytes(bytes_needed);
    if (!cmsSaveProfileToMem(prof.get(), bytes.data(), &bytes_needed)) {
        return {};
    }
    bytes.resize(bytes_needed);
    return bytes;
#else
    (void)space;
    return {};
#endif
}

bool ColorManager::identify_icc_profile(const std::vector<uint8_t>& icc_profile,
                                        ColorSpace& out_space,
                                        std::string* out_description) {
    if (out_description != nullptr) {
        out_description->clear();
    }
#if PORTRAITFLOW_ENABLE_LCMS2
    if (icc_profile.size() < 128u ||
        icc_profile.size() > static_cast<size_t>(std::numeric_limits<cmsUInt32Number>::max())) {
        return false;
    }

    CmsProfilePtr prof(cmsOpenProfileFromMem(
        icc_profile.data(), static_cast<cmsUInt32Number>(icc_profile.size())));
    if (!prof) {
        return false;
    }

    const std::string desc = read_profile_description(prof.get());
    if (out_description != nullptr) {
        *out_description = desc;
    }

    if (cmsGetColorSpace(prof.get()) != cmsSigRgbData) {
        return false;
    }

    const auto* red_xyz = static_cast<const cmsCIEXYZ*>(cmsReadTag(prof.get(), cmsSigRedColorantTag));
    const auto* red_trc = static_cast<const cmsToneCurve*>(cmsReadTag(prof.get(), cmsSigRedTRCTag));
    const std::string desc_lower = to_lower_copy(desc);

    bool is_linear_trc = false;
    if (red_trc != nullptr) {
        is_linear_trc = (cmsIsToneCurveLinear(red_trc) != 0) ||
                        (std::fabs(cmsEvalToneCurveFloat(red_trc, 0.5f) - 0.5f) < 0.05f);
    } else {
        is_linear_trc = (desc_lower.find("linear") != std::string::npos);
    }

    if (red_xyz != nullptr) {
        // D50 PCS Display P3 red primary is ~(0.5151, 0.2412, -0.0011).
        if (std::fabs(red_xyz->X - 0.5151) < 0.035 &&
            std::fabs(red_xyz->Y - 0.2412) < 0.025 &&
            std::fabs(red_xyz->Z) < 0.025) {
            out_space = ColorSpace::DisplayP3;
            return true;
        }
        // D50 PCS sRGB red primary is ~(0.4361, 0.2225, 0.0139).
        if (std::fabs(red_xyz->X - 0.4361) < 0.035 &&
            std::fabs(red_xyz->Y - 0.2225) < 0.025) {
            out_space = is_linear_trc ? ColorSpace::LinearSRGB : ColorSpace::SRGB;
            return true;
        }
    }

    if (desc_lower.find("display p3") != std::string::npos ||
        desc_lower.find("displayp3") != std::string::npos ||
        desc_lower.find("dci-p3") != std::string::npos) {
        out_space = ColorSpace::DisplayP3;
        return true;
    }
    if (is_linear_trc && desc_lower.find("srgb") != std::string::npos) {
        out_space = ColorSpace::LinearSRGB;
        return true;
    }

    out_space = ColorSpace::SRGB;
    return true;
#else
    (void)icc_profile;
    (void)out_space;
    return false;
#endif
}

ImagePtr ColorManager::convert_color_space(const ImageBuffer& src,
                                           ColorSpace src_space,
                                           ColorSpace dst_space) {
    if (src.width() <= 0 || src.height() <= 0 || src.channels() < 3 || !src.has_host_memory()) {
        return nullptr;
    }
    if (src_space == dst_space) {
        return src.clone();
    }

#if PORTRAITFLOW_ENABLE_LCMS2
    if (src.channels() == 3 || src.channels() == 4) {
        CmsProfilePtr src_prof = create_cms_profile(src_space);
        CmsProfilePtr dst_prof = create_cms_profile(dst_space);
        if (ImagePtr out = run_rgb_cms_transform(src, src_prof.get(), dst_prof.get())) {
            return out;
        }
    }
#endif
    return convert_color_space_fallback(src, src_space, dst_space);
}

ImagePtr ColorManager::transform_with_icc_to_linear(const ImageBuffer& src_01,
                                                    const std::vector<uint8_t>& src_icc,
                                                    ColorSpace fallback_space) {
    if (src_01.width() <= 0 || src_01.height() <= 0 || src_01.channels() < 3 || !src_01.has_host_memory()) {
        return nullptr;
    }

#if PORTRAITFLOW_ENABLE_LCMS2
    if (src_icc.size() >= 128u &&
        src_icc.size() <= static_cast<size_t>(std::numeric_limits<cmsUInt32Number>::max())) {
        CmsProfilePtr src_prof(cmsOpenProfileFromMem(
            src_icc.data(), static_cast<cmsUInt32Number>(src_icc.size())));
        CmsProfilePtr dst_prof = create_cms_profile(ColorSpace::LinearSRGB);
        if (src_prof && dst_prof) {
            const cmsColorSpaceSignature cs = cmsGetColorSpace(src_prof.get());
            if (cs == cmsSigRgbData) {
                if (ImagePtr out = run_rgb_cms_transform(src_01, src_prof.get(), dst_prof.get())) {
                    return out;
                }
            } else if (cs == cmsSigGrayData) {
                const cmsUInt32Number flags =
                    static_cast<cmsUInt32Number>(cmsFLAGS_NOOPTIMIZE) |
                    static_cast<cmsUInt32Number>(cmsFLAGS_NOCACHE);
                CmsTransformPtr xform(cmsCreateTransform(
                    src_prof.get(), TYPE_GRAY_FLT,
                    dst_prof.get(), TYPE_RGB_FLT,
                    INTENT_RELATIVE_COLORIMETRIC, flags));
                if (xform) {
                    return execute_gray_to_rgba_transform(src_01, xform.get());
                }
            }
        }
    }
#else
    (void)src_icc;
#endif

    return convert_color_space(src_01, fallback_space, ColorSpace::LinearSRGB);
}

ImagePtr ColorManager::prepare_for_export(const ImageBuffer& linear_working,
                                          ColorSpace export_space,
                                          std::vector<uint8_t>* out_icc_profile) {
    if (out_icc_profile != nullptr) {
        *out_icc_profile = create_icc_profile(export_space);
    }
    return convert_color_space(linear_working, ColorSpace::LinearSRGB, export_space);
}

bool ColorManager::export_session_to_file(PortraitSession& session,
                                          ComputeBackend& backend,
                                          HostBufferPool& host_pool,
                                          const std::string& path,
                                          ColorSpace export_space,
                                          int32_t tile_size,
                                          bool embed_icc,
                                          bool enable_fusion,
                                          int jpeg_quality,
                                          ExecutionStats* stats) {
    ConstImagePtr rendered = session.render_export(
        backend, host_pool, tile_size, true, stats, enable_fusion);
    if (!rendered || !rendered->has_host_memory()) {
        return false;
    }

    std::vector<uint8_t> icc;
    if (embed_icc) {
        icc = create_icc_profile(export_space);
    }
    return save_image_file(path, *rendered, export_space, icc, jpeg_quality);
}

}  // namespace portraitflow
