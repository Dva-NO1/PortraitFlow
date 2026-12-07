#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "portraitflow/io.hpp"
#include "portraitflow/image_utils.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4996)
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#if PORTRAITFLOW_ENABLE_LIBTIFF
#include "tiffio.h"
#endif

#if PORTRAITFLOW_ENABLE_LIBRAW
#include "libraw/libraw.h"
#endif

namespace portraitflow {
namespace {

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline float srgb_to_linear(float c) {
    c = clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linear_to_srgb(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline void linear_srgb_to_linear_p3(float r, float g, float b,
                                     float& out_r, float& out_g, float& out_b) {
    out_r = clamp01(0.8224621f * r + 0.1775380f * g);
    out_g = clamp01(0.0331941f * r + 0.9668058f * g);
    out_b = clamp01(0.0170827f * r + 0.0723974f * g + 0.9105199f * b);
}

inline uint8_t float_to_u8(float v) {
    const int32_t q = static_cast<int32_t>(std::lround(clamp01(v) * 255.0f));
    return static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, q)));
}

void convert_linear_srgb_buffer(ImageBuffer& img, ColorSpace target_space) {
    if (target_space == ColorSpace::LinearSRGB || !img.has_host_memory()) {
        return;
    }
    const size_t pixels = img.pixel_count();
    const int32_t ch = img.channels();
    if (pixels == 0 || ch < 3) {
        return;
    }
    float* data = img.host_data();
    if (target_space == ColorSpace::SRGB) {
        for (size_t i = 0; i < pixels; ++i) {
            float* px = data + i * static_cast<size_t>(ch);
            px[0] = linear_to_srgb(px[0]);
            px[1] = linear_to_srgb(px[1]);
            px[2] = linear_to_srgb(px[2]);
        }
    } else if (target_space == ColorSpace::DisplayP3) {
        for (size_t i = 0; i < pixels; ++i) {
            float* px = data + i * static_cast<size_t>(ch);
            float pr = 0.0f;
            float pg = 0.0f;
            float pb = 0.0f;
            linear_srgb_to_linear_p3(px[0], px[1], px[2], pr, pg, pb);
            px[0] = linear_to_srgb(pr);
            px[1] = linear_to_srgb(pg);
            px[2] = linear_to_srgb(pb);
        }
    }
    img.mark_host_modified();
}

std::string lowercase_extension(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return "";
    }
    std::string ext = path.substr(dot);
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext;
}

bool is_raw_extension(const std::string& ext) {
    static const char* const kRawExts[] = {
        ".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2",
        ".raf", ".orf", ".rw2", ".pef", ".dcr", ".kdc", ".srw", ".3fr",
        ".fff", ".iiq", ".mef", ".mos", ".mrw", ".erf", ".raw"
    };
    for (const char* candidate : kRawExts) {
        if (ext == candidate) {
            return true;
        }
    }
    return false;
}

std::string trim_copy(const char* s, size_t max_len) {
    if (!s) return "";
    size_t len = 0;
    while (len < max_len && s[len] != '\0') {
        ++len;
    }
    std::string out(s, len);
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) {
        out.pop_back();
    }
    size_t start = 0;
    while (start < out.size() && std::isspace(static_cast<unsigned char>(out[start]))) {
        ++start;
    }
    return out.substr(start);
}

std::string format_camera_model(const std::string& make,
                                const std::string& model,
                                const std::string& unique_model = "") {
    if (!unique_model.empty() && (make.empty() || model.empty())) {
        return unique_model;
    }
    if (!make.empty() && !model.empty()) {
        // Avoid duplicating vendor prefix if model already starts with make.
        if (model.size() >= make.size()) {
            bool prefix_match = true;
            for (size_t i = 0; i < make.size(); ++i) {
                if (std::tolower(static_cast<unsigned char>(model[i])) !=
                    std::tolower(static_cast<unsigned char>(make[i]))) {
                    prefix_match = false;
                    break;
                }
            }
            if (prefix_match) {
                return model;
            }
        }
        return make + " " + model;
    }
    if (!model.empty()) return model;
    if (!make.empty()) return make;
    return unique_model;
}

DecodedImage decode_ppm_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("load_image_file: cannot open PPM file '" + path + "'");
    }

    auto read_token = [&in]() -> std::string {
        std::string tok;
        char c = 0;
        while (in.get(c)) {
            if (c == '#') {
                while (in.get(c) && c != '\n') {
                }
                continue;
            }
            if (!std::isspace(static_cast<unsigned char>(c))) {
                tok.push_back(c);
                break;
            }
        }
        while (in.get(c)) {
            if (std::isspace(static_cast<unsigned char>(c))) {
                break;
            }
            if (c == '#') {
                while (in.get(c) && c != '\n') {
                }
                break;
            }
            tok.push_back(c);
        }
        return tok;
    };

    const std::string magic = read_token();
    if (magic != "P6" && magic != "P3") {
        throw std::runtime_error("load_image_file: invalid PPM magic '" + magic + "' in '" + path + "'");
    }

    const int32_t w = std::stoi(read_token());
    const int32_t h = std::stoi(read_token());
    const int32_t maxval = std::stoi(read_token());
    if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 65535) {
        throw std::runtime_error("load_image_file: invalid PPM dimensions or maxval in '" + path + "'");
    }

    auto img = ImageBuffer::create(w, h, 4);
    float* dst = img->host_data();
    const float inv_max = 1.0f / static_cast<float>(maxval);
    const size_t num_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);

    if (magic == "P6") {
        const size_t bytes_per_sample = (maxval > 255) ? 2u : 1u;
        const size_t total_bytes = num_pixels * 3u * bytes_per_sample;
        std::vector<uint8_t> raw(total_bytes);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total_bytes));
        if (static_cast<size_t>(in.gcount()) != total_bytes) {
            throw std::runtime_error("load_image_file: truncated PPM data in '" + path + "'");
        }
        if (bytes_per_sample == 1u) {
            for (size_t i = 0; i < num_pixels; ++i) {
                const size_t si = i * 3u;
                const size_t di = i * 4u;
                dst[di + 0] = srgb_to_linear(static_cast<float>(raw[si + 0]) * inv_max);
                dst[di + 1] = srgb_to_linear(static_cast<float>(raw[si + 1]) * inv_max);
                dst[di + 2] = srgb_to_linear(static_cast<float>(raw[si + 2]) * inv_max);
                dst[di + 3] = 1.0f;
            }
        } else {
            for (size_t i = 0; i < num_pixels; ++i) {
                const size_t si = i * 6u;
                const size_t di = i * 4u;
                const uint16_t r = static_cast<uint16_t>((raw[si + 0] << 8) | raw[si + 1]);
                const uint16_t g = static_cast<uint16_t>((raw[si + 2] << 8) | raw[si + 3]);
                const uint16_t b = static_cast<uint16_t>((raw[si + 4] << 8) | raw[si + 5]);
                dst[di + 0] = srgb_to_linear(static_cast<float>(r) * inv_max);
                dst[di + 1] = srgb_to_linear(static_cast<float>(g) * inv_max);
                dst[di + 2] = srgb_to_linear(static_cast<float>(b) * inv_max);
                dst[di + 3] = 1.0f;
            }
        }
    } else {
        for (size_t i = 0; i < num_pixels; ++i) {
            const int32_t r = std::stoi(read_token());
            const int32_t g = std::stoi(read_token());
            const int32_t b = std::stoi(read_token());
            const size_t di = i * 4u;
            dst[di + 0] = srgb_to_linear(static_cast<float>(r) * inv_max);
            dst[di + 1] = srgb_to_linear(static_cast<float>(g) * inv_max);
            dst[di + 2] = srgb_to_linear(static_cast<float>(b) * inv_max);
            dst[di + 3] = 1.0f;
        }
    }

    img->mark_host_modified();
    DecodedImage result;
    result.image = std::move(img);
    result.format = DecodedFormat::PPM;
    result.source_color_space = ColorSpace::SRGB;
    result.source_bit_depth = (maxval > 255) ? 16 : 8;
    result.decoder_backend = "PortraitFlow PPM";
    return result;
}

#if PORTRAITFLOW_ENABLE_LIBRAW
DecodedImage decode_raw_libraw(const std::string& path) {
    LibRaw raw;
    int rc = raw.open_file(path.c_str());
    if (rc != LIBRAW_SUCCESS) {
        throw std::runtime_error("load_image_file (LibRaw): open_file failed for '" + path +
                                 "': " + libraw_strerror(rc));
    }

    rc = raw.unpack();
    if (rc != LIBRAW_SUCCESS) {
        throw std::runtime_error("load_image_file (LibRaw): unpack failed for '" + path +
                                 "': " + libraw_strerror(rc));
    }

    raw.imgdata.params.output_bps = 16;
    raw.imgdata.params.use_camera_wb = 1;
    raw.imgdata.params.no_auto_bright = 1;
    raw.imgdata.params.gamm[0] = 1.0;
    raw.imgdata.params.gamm[1] = 1.0;
    raw.imgdata.params.output_color = 1;  // Linear sRGB primaries

    rc = raw.dcraw_process();
    if (rc != LIBRAW_SUCCESS) {
        throw std::runtime_error("load_image_file (LibRaw): dcraw_process failed for '" + path +
                                 "': " + libraw_strerror(rc));
    }

    int mem_err = LIBRAW_SUCCESS;
    libraw_processed_image_t* mem_img = raw.dcraw_make_mem_image(&mem_err);
    struct MemGuard {
        libraw_processed_image_t* ptr = nullptr;
        ~MemGuard() {
            if (ptr != nullptr) {
                LibRaw::dcraw_clear_mem(ptr);
            }
        }
    } guard{mem_img};

    if (mem_img == nullptr || mem_err != LIBRAW_SUCCESS || mem_img->type != LIBRAW_IMAGE_BITMAP) {
        throw std::runtime_error("load_image_file (LibRaw): dcraw_make_mem_image failed for '" + path +
                                 "': " + libraw_strerror(mem_err));
    }

    const int32_t w = static_cast<int32_t>(mem_img->width);
    const int32_t h = static_cast<int32_t>(mem_img->height);
    const int32_t colors = static_cast<int32_t>(mem_img->colors);
    const int32_t bits = static_cast<int32_t>(mem_img->bits);
    if (w <= 0 || h <= 0 || colors <= 0) {
        throw std::runtime_error("load_image_file (LibRaw): invalid processed dimensions for '" + path + "'");
    }

    auto out = ImageBuffer::create(w, h, 4);
    float* dst = out->host_data();
    const size_t num_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);

    if (bits == 16) {
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(mem_img->data);
        constexpr float kInv16 = 1.0f / 65535.0f;
        for (size_t i = 0; i < num_pixels; ++i) {
            const size_t si = i * static_cast<size_t>(colors);
            const size_t di = i * 4u;
            if (colors == 1) {
                const float v = clamp01(static_cast<float>(src16[si]) * kInv16);
                dst[di + 0] = v;
                dst[di + 1] = v;
                dst[di + 2] = v;
                dst[di + 3] = 1.0f;
            } else {
                dst[di + 0] = clamp01(static_cast<float>(src16[si + 0]) * kInv16);
                dst[di + 1] = clamp01(static_cast<float>(src16[si + 1]) * kInv16);
                dst[di + 2] = clamp01(static_cast<float>(src16[si + 2]) * kInv16);
                dst[di + 3] = (colors >= 4) ? clamp01(static_cast<float>(src16[si + 3]) * kInv16) : 1.0f;
            }
        }
    } else {
        const uint8_t* src8 = mem_img->data;
        constexpr float kInv8 = 1.0f / 255.0f;
        for (size_t i = 0; i < num_pixels; ++i) {
            const size_t si = i * static_cast<size_t>(colors);
            const size_t di = i * 4u;
            if (colors == 1) {
                const float v = clamp01(static_cast<float>(src8[si]) * kInv8);
                dst[di + 0] = v;
                dst[di + 1] = v;
                dst[di + 2] = v;
                dst[di + 3] = 1.0f;
            } else {
                dst[di + 0] = clamp01(static_cast<float>(src8[si + 0]) * kInv8);
                dst[di + 1] = clamp01(static_cast<float>(src8[si + 1]) * kInv8);
                dst[di + 2] = clamp01(static_cast<float>(src8[si + 2]) * kInv8);
                dst[di + 3] = (colors >= 4) ? clamp01(static_cast<float>(src8[si + 3]) * kInv8) : 1.0f;
            }
        }
    }

    out->mark_host_modified();

    DecodedImage result;
    result.image = std::move(out);
    result.format = DecodedFormat::RAW;
    result.source_color_space = ColorSpace::LinearSRGB;
    result.source_bit_depth = (raw.imgdata.color.raw_bps > 0 && raw.imgdata.color.raw_bps <= 32)
                                  ? static_cast<int32_t>(raw.imgdata.color.raw_bps)
                                  : bits;

    const std::string make = trim_copy(raw.imgdata.idata.make, sizeof(raw.imgdata.idata.make));
    const std::string model = trim_copy(raw.imgdata.idata.model, sizeof(raw.imgdata.idata.model));
    const std::string unique_model =
        trim_copy(raw.imgdata.color.UniqueCameraModel, sizeof(raw.imgdata.color.UniqueCameraModel));
    result.camera_model = !unique_model.empty() ? unique_model : format_camera_model(make, model);
    result.decoder_backend = std::string("LibRaw ") + LibRaw::version();
    return result;
}
#endif

#if PORTRAITFLOW_ENABLE_LIBTIFF
int tiff_silent_handler(TIFF* /*tif*/, void* user_data, const char* /*module*/, const char* fmt, va_list ap) {
    if (user_data != nullptr) {
        auto* out_msg = static_cast<std::string*>(user_data);
        char buf[512];
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        if (!out_msg->empty()) {
            out_msg->append("; ");
        }
        out_msg->append(buf);
    }
    return 1;
}

int tiff_ignore_warning(TIFF* /*tif*/, void* /*user_data*/, const char* /*module*/, const char* /*fmt*/, va_list /*ap*/) {
    return 1;
}

struct TiffOptionsGuard {
    TIFFOpenOptions* opts = nullptr;
    TiffOptionsGuard() : opts(TIFFOpenOptionsAlloc()) {}
    ~TiffOptionsGuard() {
        if (opts != nullptr) {
            TIFFOpenOptionsFree(opts);
        }
    }
};

struct TiffCloseGuard {
    TIFF* tif = nullptr;
    ~TiffCloseGuard() {
        if (tif != nullptr) {
            TIFFClose(tif);
        }
    }
};

DecodedImage decode_tiff_libtiff(const std::string& path) {
    std::string err_msg;
    TiffOptionsGuard opt_guard;
    if (opt_guard.opts != nullptr) {
        TIFFOpenOptionsSetErrorHandlerExtR(opt_guard.opts, tiff_silent_handler, &err_msg);
        TIFFOpenOptionsSetWarningHandlerExtR(opt_guard.opts, tiff_ignore_warning, nullptr);
    }

    TIFF* tif = opt_guard.opts ? TIFFOpenExt(path.c_str(), "rm", opt_guard.opts) : TIFFOpen(path.c_str(), "rm");
    if (tif == nullptr) {
        throw std::runtime_error("load_image_file (libtiff): failed to open '" + path + "'" +
                                 (err_msg.empty() ? "" : ": " + err_msg));
    }
    TiffCloseGuard tif_guard{tif};

    uint16_t photometric = PHOTOMETRIC_RGB;
    TIFFGetFieldDefaulted(tif, TIFFTAG_PHOTOMETRIC, &photometric);
#if PORTRAITFLOW_ENABLE_LIBRAW
    if (photometric == PHOTOMETRIC_CFA) {
        tif_guard.tif = nullptr;
        TIFFClose(tif);
        return decode_raw_libraw(path);
    }
#endif

    uint32_t w = 0;
    uint32_t h = 0;
    if (!TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w) || !TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h) ||
        w == 0 || h == 0) {
        throw std::runtime_error("load_image_file (libtiff): invalid image dimensions in '" + path + "'");
    }

    uint16_t bps = 8;
    uint16_t spp = 3;
    uint16_t planar = PLANARCONFIG_CONTIG;
    uint16_t sample_fmt = SAMPLEFORMAT_UINT;
    uint16_t orientation = ORIENTATION_TOPLEFT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_fmt);
    TIFFGetFieldDefaulted(tif, TIFFTAG_ORIENTATION, &orientation);

    char* raw_make = nullptr;
    char* raw_model = nullptr;
    TIFFGetField(tif, TIFFTAG_MAKE, &raw_make);
    TIFFGetField(tif, TIFFTAG_MODEL, &raw_model);
    const std::string camera_model =
        format_camera_model(raw_make ? trim_copy(raw_make, 128) : "",
                            raw_model ? trim_copy(raw_model, 128) : "");

    auto out = ImageBuffer::create(static_cast<int32_t>(w), static_cast<int32_t>(h), 4);
    float* dst = out->host_data();

    const bool fast_scanline =
        !TIFFIsTiled(tif) &&
        planar == PLANARCONFIG_CONTIG &&
        (bps == 8 || bps == 16) &&
        (spp == 1 || spp == 3 || spp == 4) &&
        (photometric == PHOTOMETRIC_RGB || photometric == PHOTOMETRIC_MINISBLACK) &&
        sample_fmt == SAMPLEFORMAT_UINT;

    if (fast_scanline) {
        const tmsize_t scan_bytes = TIFFScanlineSize(tif);
        if (scan_bytes <= 0) {
            throw std::runtime_error("load_image_file (libtiff): invalid scanline size in '" + path + "'");
        }
        std::vector<uint8_t> scanline(static_cast<size_t>(scan_bytes));
        const bool flip_y = (orientation == ORIENTATION_BOTLEFT);

        for (uint32_t y = 0; y < h; ++y) {
            if (TIFFReadScanline(tif, scanline.data(), y, 0) < 0) {
                throw std::runtime_error("load_image_file (libtiff): TIFFReadScanline failed at row " +
                                         std::to_string(y) + " in '" + path + "'");
            }
            const uint32_t dst_y = flip_y ? (h - 1u - y) : y;
            float* out_row = dst + static_cast<size_t>(dst_y) * static_cast<size_t>(w) * 4u;

            if (bps == 16) {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(scanline.data());
                constexpr float kInv16 = 1.0f / 65535.0f;
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t si = static_cast<size_t>(x) * static_cast<size_t>(spp);
                    const size_t di = static_cast<size_t>(x) * 4u;
                    if (spp == 1) {
                        const float lin = srgb_to_linear(static_cast<float>(s16[si]) * kInv16);
                        out_row[di + 0] = lin;
                        out_row[di + 1] = lin;
                        out_row[di + 2] = lin;
                        out_row[di + 3] = 1.0f;
                    } else {
                        out_row[di + 0] = srgb_to_linear(static_cast<float>(s16[si + 0]) * kInv16);
                        out_row[di + 1] = srgb_to_linear(static_cast<float>(s16[si + 1]) * kInv16);
                        out_row[di + 2] = srgb_to_linear(static_cast<float>(s16[si + 2]) * kInv16);
                        out_row[di + 3] = (spp >= 4) ? clamp01(static_cast<float>(s16[si + 3]) * kInv16) : 1.0f;
                    }
                }
            } else {
                const uint8_t* s8 = scanline.data();
                constexpr float kInv8 = 1.0f / 255.0f;
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t si = static_cast<size_t>(x) * static_cast<size_t>(spp);
                    const size_t di = static_cast<size_t>(x) * 4u;
                    if (spp == 1) {
                        const float lin = srgb_to_linear(static_cast<float>(s8[si]) * kInv8);
                        out_row[di + 0] = lin;
                        out_row[di + 1] = lin;
                        out_row[di + 2] = lin;
                        out_row[di + 3] = 1.0f;
                    } else {
                        out_row[di + 0] = srgb_to_linear(static_cast<float>(s8[si + 0]) * kInv8);
                        out_row[di + 1] = srgb_to_linear(static_cast<float>(s8[si + 1]) * kInv8);
                        out_row[di + 2] = srgb_to_linear(static_cast<float>(s8[si + 2]) * kInv8);
                        out_row[di + 3] = (spp >= 4) ? clamp01(static_cast<float>(s8[si + 3]) * kInv8) : 1.0f;
                    }
                }
            }
        }
    } else {
        std::vector<uint32_t> raster(static_cast<size_t>(w) * static_cast<size_t>(h));
        if (!TIFFReadRGBAImageOriented(tif, w, h, raster.data(), ORIENTATION_TOPLEFT, 0)) {
            throw std::runtime_error("load_image_file (libtiff): TIFFReadRGBAImageOriented failed for '" +
                                     path + "'");
        }
        constexpr float kInv8 = 1.0f / 255.0f;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t abgr = raster[i];
            const size_t di = i * 4u;
            dst[di + 0] = srgb_to_linear(static_cast<float>(TIFFGetR(abgr)) * kInv8);
            dst[di + 1] = srgb_to_linear(static_cast<float>(TIFFGetG(abgr)) * kInv8);
            dst[di + 2] = srgb_to_linear(static_cast<float>(TIFFGetB(abgr)) * kInv8);
            dst[di + 3] = clamp01(static_cast<float>(TIFFGetA(abgr)) * kInv8);
        }
    }

    out->mark_host_modified();

    DecodedImage result;
    result.image = std::move(out);
    result.format = DecodedFormat::TIFF;
    result.source_color_space = ColorSpace::SRGB;
    result.source_bit_depth = static_cast<int32_t>(bps);
    result.camera_model = camera_model;
    result.decoder_backend = std::string("libtiff ") + TIFFLIB_VERSION_STR_MAJ_MIN_MIC;
    return result;
}

bool save_tiff_libtiff(const std::string& path,
                       int32_t w,
                       int32_t h,
                       int32_t ch,
                       const uint8_t* pixels,
                       const std::vector<uint8_t>& icc_profile) {
    TiffOptionsGuard opt_guard;
    if (opt_guard.opts != nullptr) {
        TIFFOpenOptionsSetErrorHandlerExtR(opt_guard.opts, tiff_ignore_warning, nullptr);
        TIFFOpenOptionsSetWarningHandlerExtR(opt_guard.opts, tiff_ignore_warning, nullptr);
    }

    TIFF* tif = opt_guard.opts ? TIFFOpenExt(path.c_str(), "wm", opt_guard.opts) : TIFFOpen(path.c_str(), "wm");
    if (tif == nullptr) {
        return false;
    }
    TiffCloseGuard tif_guard{tif};

    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<uint32_t>(w));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<uint32_t>(h));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(ch));
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<uint16_t>(8));
    TIFFSetField(tif, TIFFTAG_ORIENTATION, static_cast<uint16_t>(ORIENTATION_TOPLEFT));
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, static_cast<uint16_t>(PLANARCONFIG_CONTIG));
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, static_cast<uint16_t>(PHOTOMETRIC_RGB));
    TIFFSetField(tif, TIFFTAG_COMPRESSION, static_cast<uint16_t>(COMPRESSION_LZW));
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP,
                 TIFFDefaultStripSize(tif, static_cast<uint32_t>(w * ch)));

    if (ch == 4) {
        uint16_t extra[1] = {EXTRASAMPLE_UNASSALPHA};
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, static_cast<uint16_t>(1), extra);
    }
    if (!icc_profile.empty()) {
        TIFFSetField(tif, TIFFTAG_ICCPROFILE,
                     static_cast<uint32_t>(icc_profile.size()),
                     icc_profile.data());
    }

    const size_t row_bytes = static_cast<size_t>(w) * static_cast<size_t>(ch);
    std::vector<uint8_t> row_buf(row_bytes);
    for (int32_t y = 0; y < h; ++y) {
        std::memcpy(row_buf.data(), pixels + static_cast<size_t>(y) * row_bytes, row_bytes);
        if (TIFFWriteScanline(tif, row_buf.data(), static_cast<uint32_t>(y), 0) < 0) {
            return false;
        }
    }
    return true;
}
#endif

DecodedFormat format_from_stbi_type(int stbi_type, const std::string& ext) {
    switch (stbi_type) {
        case STBI_type_jpeg: return DecodedFormat::JPEG;
        case STBI_type_png: return DecodedFormat::PNG;
        case STBI_type_bmp: return DecodedFormat::BMP;
        case STBI_type_tga: return DecodedFormat::TGA;
        case STBI_type_pnm: return DecodedFormat::PPM;
        default: break;
    }
    if (ext == ".jpg" || ext == ".jpeg") return DecodedFormat::JPEG;
    if (ext == ".png") return DecodedFormat::PNG;
    if (ext == ".bmp") return DecodedFormat::BMP;
    if (ext == ".tga") return DecodedFormat::TGA;
    if (ext == ".ppm") return DecodedFormat::PPM;
    return DecodedFormat::Unknown;
}

DecodedImage decode_stb_file(const std::string& path, const std::string& ext) {
    const stbi_info_res info = stbi_info2(path.c_str());
    if (info.type == STBI_type_unsupported) {
        // Fallback: check TIFF or RAW magic bytes in case extension was non-standard.
        std::ifstream f(path, std::ios::binary);
        std::array<uint8_t, 4> hdr{};
        f.read(reinterpret_cast<char*>(hdr.data()), 4);
        const bool is_tiff_magic =
            f.gcount() == 4 &&
            ((hdr[0] == 'I' && hdr[1] == 'I' && hdr[2] == 42 && hdr[3] == 0) ||
             (hdr[0] == 'M' && hdr[1] == 'M' && hdr[2] == 0 && hdr[3] == 42));
        if (is_tiff_magic) {
#if PORTRAITFLOW_ENABLE_LIBTIFF
            return decode_tiff_libtiff(path);
#elif PORTRAITFLOW_ENABLE_LIBRAW
            return decode_raw_libraw(path);
#endif
        }
        throw std::runtime_error("load_image_file (stb_image): unsupported or unreadable image '" +
                                 path + "'");
    }

    int w = 0;
    int h = 0;
    int comp = 0;
    ImagePtr img;
    int32_t bit_depth = 8;

    if (info.is_16_bit) {
        stbi_us* pixels = stbi_load_16(path.c_str(), &w, &h, &comp, 4);
        if (pixels == nullptr || w <= 0 || h <= 0) {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error("load_image_file (stb_image): failed to decode 16-bit '" +
                                     path + "': " + (reason ? reason : "unknown error"));
        }
        struct StbiGuard16 {
            stbi_us* p = nullptr;
            ~StbiGuard16() {
                if (p != nullptr) stbi_image_free(p);
            }
        } guard{pixels};

        img = ImageBuffer::create(w, h, 4);
        float* dst = img->host_data();
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        constexpr float kInv16 = 1.0f / 65535.0f;
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = i * 4u;
            dst[idx + 0] = srgb_to_linear(static_cast<float>(pixels[idx + 0]) * kInv16);
            dst[idx + 1] = srgb_to_linear(static_cast<float>(pixels[idx + 1]) * kInv16);
            dst[idx + 2] = srgb_to_linear(static_cast<float>(pixels[idx + 2]) * kInv16);
            dst[idx + 3] = clamp01(static_cast<float>(pixels[idx + 3]) * kInv16);
        }
        bit_depth = 16;
    } else {
        stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &comp, 4);
        if (pixels == nullptr || w <= 0 || h <= 0) {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error("load_image_file (stb_image): failed to decode '" +
                                     path + "': " + (reason ? reason : "unknown error"));
        }
        struct StbiGuard8 {
            stbi_uc* p = nullptr;
            ~StbiGuard8() {
                if (p != nullptr) stbi_image_free(p);
            }
        } guard{pixels};

        img = ImageBuffer::create(w, h, 4);
        float* dst = img->host_data();
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        constexpr float kInv8 = 1.0f / 255.0f;
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = i * 4u;
            dst[idx + 0] = srgb_to_linear(static_cast<float>(pixels[idx + 0]) * kInv8);
            dst[idx + 1] = srgb_to_linear(static_cast<float>(pixels[idx + 1]) * kInv8);
            dst[idx + 2] = srgb_to_linear(static_cast<float>(pixels[idx + 2]) * kInv8);
            dst[idx + 3] = clamp01(static_cast<float>(pixels[idx + 3]) * kInv8);
        }
        bit_depth = 8;
    }

    img->mark_host_modified();

    DecodedImage result;
    result.image = std::move(img);
    result.format = format_from_stbi_type(info.type, ext);
    result.source_color_space = ColorSpace::SRGB;
    result.source_bit_depth = bit_depth;
    result.decoder_backend = "stb_image";
    return result;
}

// Binary writer helpers for strict TIFF/DNG IFD layout.
struct BinaryWriter {
    std::vector<uint8_t> buf;

    void write_u8(uint8_t v) { buf.push_back(v); }
    void write_u16(uint16_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    }
    void write_u32(uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    }
    void write_i32(int32_t v) { write_u32(static_cast<uint32_t>(v)); }
    void write_bytes(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + n);
    }
    void align2() {
        if ((buf.size() & 1u) != 0u) {
            buf.push_back(0);
        }
    }
};

struct DngIfdEntry {
    uint16_t tag = 0;
    uint16_t type = 0;
    uint32_t count = 0;
    std::array<uint8_t, 4> inline_bytes{};
    std::vector<uint8_t> ext_bytes;
};

DngIfdEntry make_inline_u16(uint16_t tag, uint16_t val) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 3;  // SHORT
    e.count = 1;
    e.inline_bytes[0] = static_cast<uint8_t>(val & 0xFFu);
    e.inline_bytes[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    return e;
}

DngIfdEntry make_inline_u16x2(uint16_t tag, uint16_t v0, uint16_t v1) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 3;  // SHORT
    e.count = 2;
    e.inline_bytes[0] = static_cast<uint8_t>(v0 & 0xFFu);
    e.inline_bytes[1] = static_cast<uint8_t>((v0 >> 8) & 0xFFu);
    e.inline_bytes[2] = static_cast<uint8_t>(v1 & 0xFFu);
    e.inline_bytes[3] = static_cast<uint8_t>((v1 >> 8) & 0xFFu);
    return e;
}

DngIfdEntry make_inline_u32(uint16_t tag, uint32_t val) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 4;  // LONG
    e.count = 1;
    e.inline_bytes[0] = static_cast<uint8_t>(val & 0xFFu);
    e.inline_bytes[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    e.inline_bytes[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
    e.inline_bytes[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
    return e;
}

DngIfdEntry make_inline_bytes(uint16_t tag, uint32_t count, std::array<uint8_t, 4> bytes) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 1;  // BYTE
    e.count = count;
    e.inline_bytes = bytes;
    return e;
}

DngIfdEntry make_ascii(uint16_t tag, const std::string& text) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 2;  // ASCII
    e.count = static_cast<uint32_t>(text.size() + 1u);
    if (e.count <= 4u) {
        std::memcpy(e.inline_bytes.data(), text.data(), text.size());
    } else {
        e.ext_bytes.assign(text.begin(), text.end());
        e.ext_bytes.push_back('\0');
    }
    return e;
}

DngIfdEntry make_u32_array(uint16_t tag, const std::vector<uint32_t>& vals) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 4;  // LONG
    e.count = static_cast<uint32_t>(vals.size());
    BinaryWriter w;
    for (uint32_t v : vals) {
        w.write_u32(v);
    }
    if (w.buf.size() <= 4u) {
        std::memcpy(e.inline_bytes.data(), w.buf.data(), w.buf.size());
    } else {
        e.ext_bytes = std::move(w.buf);
    }
    return e;
}

DngIfdEntry make_rational_array(uint16_t tag, const std::vector<std::pair<uint32_t, uint32_t>>& vals) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 5;  // RATIONAL
    e.count = static_cast<uint32_t>(vals.size());
    BinaryWriter w;
    for (const auto& p : vals) {
        w.write_u32(p.first);
        w.write_u32(p.second);
    }
    e.ext_bytes = std::move(w.buf);
    return e;
}

DngIfdEntry make_srational_array(uint16_t tag, const std::vector<std::pair<int32_t, int32_t>>& vals) {
    DngIfdEntry e;
    e.tag = tag;
    e.type = 10;  // SRATIONAL
    e.count = static_cast<uint32_t>(vals.size());
    BinaryWriter w;
    for (const auto& p : vals) {
        w.write_i32(p.first);
        w.write_i32(p.second);
    }
    e.ext_bytes = std::move(w.buf);
    return e;
}

}  // namespace

DecodedImage load_image_file(const std::string& path, ColorSpace target_space) {
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe.is_open()) {
            throw std::runtime_error("load_image_file: file does not exist or cannot be opened: '" + path + "'");
        }
    }

    const std::string ext = lowercase_extension(path);
    DecodedImage decoded;

    if (is_raw_extension(ext)) {
#if PORTRAITFLOW_ENABLE_LIBRAW
        decoded = decode_raw_libraw(path);
#else
        throw std::runtime_error("load_image_file: LibRaw support is disabled in this build for '" + path + "'");
#endif
    } else if (ext == ".tif" || ext == ".tiff") {
#if PORTRAITFLOW_ENABLE_LIBTIFF
        decoded = decode_tiff_libtiff(path);
#else
        throw std::runtime_error("load_image_file: libtiff support is disabled in this build for '" + path + "'");
#endif
    } else if (ext == ".ppm") {
        decoded = decode_ppm_file(path);
    } else {
        decoded = decode_stb_file(path, ext);
    }

    if (decoded.image) {
        convert_linear_srgb_buffer(*decoded.image, target_space);
    }
    return decoded;
}

bool save_image_file(const std::string& path,
                     const ImageBuffer& linear_img,
                     ColorSpace output_space,
                     const std::vector<uint8_t>& icc_profile,
                     int jpeg_quality) {
    if (linear_img.width() <= 0 || linear_img.height() <= 0 ||
        linear_img.channels() < 3 || !linear_img.has_host_memory()) {
        return false;
    }

    const std::string ext = lowercase_extension(path);
    int32_t out_ch = 3;
    if (ext == ".png" || ext == ".tga" || ext == ".tif" || ext == ".tiff") {
        out_ch = (linear_img.channels() >= 4) ? 4 : 3;
    } else if (ext != ".jpg" && ext != ".jpeg" && ext != ".bmp" && ext != ".ppm") {
        return false;
    }

    const int32_t w = linear_img.width();
    const int32_t h = linear_img.height();
    const int32_t src_ch = linear_img.channels();
    const float* src = linear_img.host_data();

    std::vector<uint8_t> bytes(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(out_ch));
    auto encode_rows = [&](int32_t y_begin, int32_t y_end) {
        for (int32_t y = y_begin; y < y_end; ++y) {
            const float* src_row = src + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(src_ch);
            uint8_t* dst_row = bytes.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(out_ch);
            for (int32_t x = 0; x < w; ++x) {
                const float* sp = src_row + static_cast<size_t>(x) * static_cast<size_t>(src_ch);
                uint8_t* dp = dst_row + static_cast<size_t>(x) * static_cast<size_t>(out_ch);
                float r = clamp01(sp[0]);
                float g = clamp01(sp[1]);
                float b = clamp01(sp[2]);
                if (output_space == ColorSpace::SRGB) {
                    r = linear_to_srgb(r);
                    g = linear_to_srgb(g);
                    b = linear_to_srgb(b);
                } else if (output_space == ColorSpace::DisplayP3) {
                    float pr = 0.0f;
                    float pg = 0.0f;
                    float pb = 0.0f;
                    linear_srgb_to_linear_p3(r, g, b, pr, pg, pb);
                    r = linear_to_srgb(pr);
                    g = linear_to_srgb(pg);
                    b = linear_to_srgb(pb);
                }
                dp[0] = float_to_u8(r);
                dp[1] = float_to_u8(g);
                dp[2] = float_to_u8(b);
                if (out_ch == 4) {
                    dp[3] = float_to_u8(sp[3]);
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
            encode_rows(y0, std::min(h, y0 + kBlock));
        });
    } else {
        encode_rows(0, h);
    }

    if (ext == ".jpg" || ext == ".jpeg") {
        const int q = std::max(1, std::min(100, jpeg_quality));
        return stbi_write_jpg(path.c_str(), w, h, 3, bytes.data(), q) != 0;
    }
    if (ext == ".png") {
        (void)icc_profile;
        return stbi_write_png(path.c_str(), w, h, out_ch, bytes.data(), w * out_ch) != 0;
    }
    if (ext == ".bmp") {
        return stbi_write_bmp(path.c_str(), w, h, 3, bytes.data()) != 0;
    }
    if (ext == ".tga") {
        return stbi_write_tga(path.c_str(), w, h, out_ch, bytes.data()) != 0;
    }
    if (ext == ".ppm") {
        std::ofstream out(path, std::ios::binary);
        if (!out.is_open()) return false;
        out << "P6\n" << w << " " << h << "\n255\n";
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return out.good();
    }
    if (ext == ".tif" || ext == ".tiff") {
#if PORTRAITFLOW_ENABLE_LIBTIFF
        return save_tiff_libtiff(path, w, h, out_ch, bytes.data(), icc_profile);
#else
        (void)icc_profile;
        return false;
#endif
    }
    return false;
}

bool write_synthetic_bayer_dng(const std::string& path, int32_t width, int32_t height, uint32_t seed) {
    if (width <= 0 || height <= 0) {
        return false;
    }

    ImagePtr portrait = generate_synthetic_portrait(width, height, seed);
    if (!portrait || !portrait->has_host_memory()) {
        return false;
    }

    const float* src = portrait->host_data();
    const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint16_t> bayer(num_pixels);
    for (int32_t y = 0; y < height; ++y) {
        const float* row = src + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        uint16_t* brow = bayer.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int32_t x = 0; x < width; ++x) {
            const float* px = row + static_cast<size_t>(x) * 4u;
            // RGGB Bayer CFA pattern:
            // (even, even) -> R, (even, odd) -> G, (odd, even) -> G, (odd, odd) -> B
            const int c = ((y & 1) == 0) ? ((x & 1) == 0 ? 0 : 1) : ((x & 1) == 0 ? 1 : 2);
            const int32_t q = static_cast<int32_t>(std::lround(clamp01(px[c]) * 65535.0f));
            brow[x] = static_cast<uint16_t>(std::max<int32_t>(0, std::min<int32_t>(65535, q)));
        }
    }

    const uint32_t uw = static_cast<uint32_t>(width);
    const uint32_t uh = static_cast<uint32_t>(height);
    const uint32_t strip_bytes = uw * uh * 2u;

    // XYZ(D65) -> linear sRGB 3x3 ColorMatrix1 (scaled by 10,000,000 as SRATIONAL).
    const std::vector<std::pair<int32_t, int32_t>> color_matrix1 = {
        {32404542, 10000000}, {-15371385, 10000000}, {-4985314, 10000000},
        {-9692660, 10000000}, {18760108, 10000000},  {415560, 10000000},
        {556434, 10000000},   {-2040259, 10000000},  {10572252, 10000000}
    };

    // Build IFD0 entries. StripOffsets (tag 273) will be patched once layout offsets are known.
    std::vector<DngIfdEntry> entries;
    entries.push_back(make_inline_u32(254, 0));                                   // NewSubfileType = full-res
    entries.push_back(make_inline_u32(256, uw));                                  // ImageWidth
    entries.push_back(make_inline_u32(257, uh));                                  // ImageLength
    entries.push_back(make_inline_u16(258, 16));                                  // BitsPerSample = 16
    entries.push_back(make_inline_u16(259, 1));                                   // Compression = Uncompressed
    entries.push_back(make_inline_u16(262, 32803));                               // PhotometricInterpretation = CFA
    entries.push_back(make_ascii(271, "PortraitFlow"));                           // Make
    entries.push_back(make_ascii(272, "Synthetic DNG"));                          // Model
    entries.push_back(make_inline_u32(273, 0));                                   // StripOffsets (patched below)
    entries.push_back(make_inline_u16(274, 1));                                   // Orientation = TopLeft
    entries.push_back(make_inline_u16(277, 1));                                   // SamplesPerPixel = 1
    entries.push_back(make_inline_u32(278, uh));                                  // RowsPerStrip
    entries.push_back(make_inline_u32(279, strip_bytes));                         // StripByteCounts
    entries.push_back(make_inline_u16(284, 1));                                   // PlanarConfiguration = Chunky
    entries.push_back(make_inline_u16x2(33421, 2, 2));                            // CFARepeatPatternDim = {2, 2}
    entries.push_back(make_inline_bytes(33422, 4, {0, 1, 1, 2}));                 // CFAPattern = RGGB
    entries.push_back(make_inline_bytes(50706, 4, {1, 4, 0, 0}));                 // DNGVersion = 1.4.0.0
    entries.push_back(make_inline_bytes(50707, 4, {1, 4, 0, 0}));                 // DNGBackwardVersion = 1.4.0.0
    entries.push_back(make_ascii(50708, "PortraitFlow Synthetic DNG"));           // UniqueCameraModel
    entries.push_back(make_inline_bytes(50710, 3, {0, 1, 2, 0}));                 // CFAPlaneColor = RGB
    entries.push_back(make_inline_u16(50711, 1));                                 // CFALayout = Rectangular
    entries.push_back(make_inline_u16x2(50713, 1, 1));                            // BlackLevelRepeatDim = {1, 1}
    entries.push_back(make_rational_array(50714, {{0u, 1u}}));                    // BlackLevel = 0
    entries.push_back(make_inline_u32(50717, 65535u));                            // WhiteLevel = 65535
    entries.push_back(make_u32_array(50719, {0u, 0u}));                           // DefaultCropOrigin = {0, 0}
    entries.push_back(make_u32_array(50720, {uw, uh}));                           // DefaultCropSize = {W, H}
    entries.push_back(make_srational_array(50721, color_matrix1));                // ColorMatrix1 (D65)
    entries.push_back(make_rational_array(50728, {{1u, 1u}, {1u, 1u}, {1u, 1u}}));// AsShotNeutral = {1, 1, 1}
    entries.push_back(make_inline_u16(50778, 21));                                // CalibrationIlluminant1 = D65
    entries.push_back(make_u32_array(50829, {0u, 0u, uh, uw}));                   // ActiveArea = {0, 0, H, W}

    // Strict ascending tag order is required by TIFF 6.0 / DNG / LibRaw.
    std::sort(entries.begin(), entries.end(),
              [](const DngIfdEntry& a, const DngIfdEntry& b) { return a.tag < b.tag; });

    const uint32_t ifd_offset = 8u;
    const uint32_t entry_count = static_cast<uint32_t>(entries.size());
    const uint32_t ifd_size = 2u + entry_count * 12u + 4u;
    uint32_t cursor = ifd_offset + ifd_size;

    // Assign out-of-line data offsets.
    std::vector<uint32_t> ext_offsets(entries.size(), 0u);
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].ext_bytes.empty()) {
            if ((cursor & 1u) != 0u) {
                ++cursor;
            }
            ext_offsets[i] = cursor;
            cursor += static_cast<uint32_t>(entries[i].ext_bytes.size());
        }
    }
    if ((cursor & 1u) != 0u) {
        ++cursor;
    }
    const uint32_t strip_data_offset = cursor;

    // Patch StripOffsets (tag 273) now that strip_data_offset is finalized.
    for (auto& e : entries) {
        if (e.tag == 273) {
            e = make_inline_u32(273, strip_data_offset);
            break;
        }
    }

    BinaryWriter file;
    file.buf.reserve(static_cast<size_t>(strip_data_offset) + strip_bytes);

    // Classic Little-Endian TIFF Header ('II', 42, IFD0=8).
    file.write_u8('I');
    file.write_u8('I');
    file.write_u16(42);
    file.write_u32(ifd_offset);

    // IFD0 entries.
    file.write_u16(static_cast<uint16_t>(entry_count));
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        file.write_u16(e.tag);
        file.write_u16(e.type);
        file.write_u32(e.count);
        if (!e.ext_bytes.empty()) {
            file.write_u32(ext_offsets[i]);
        } else {
            file.write_bytes(e.inline_bytes.data(), 4);
        }
    }
    file.write_u32(0u);  // Next IFD = none

    // Out-of-line tag payloads.
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].ext_bytes.empty()) {
            file.align2();
            file.write_bytes(entries[i].ext_bytes.data(), entries[i].ext_bytes.size());
        }
    }
    file.align2();

    // Contiguous little-endian 16-bit Bayer CFA strip.
    for (uint16_t sample : bayer) {
        file.write_u16(sample);
    }

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(file.buf.data()),
              static_cast<std::streamsize>(file.buf.size()));
    return out.good();
}

}  // namespace portraitflow
