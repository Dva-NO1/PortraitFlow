#pragma once

#include "portraitflow/image.hpp"
#include "portraitflow/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace portraitflow {

enum class DecodedFormat {
    Unknown = 0,
    JPEG = 1,
    PNG = 2,
    BMP = 3,
    TGA = 4,
    PPM = 5,
    TIFF = 6,
    RAW = 7
};

inline const char* decoded_format_name(DecodedFormat fmt) {
    switch (fmt) {
        case DecodedFormat::Unknown: return "Unknown";
        case DecodedFormat::JPEG: return "JPEG";
        case DecodedFormat::PNG: return "PNG";
        case DecodedFormat::BMP: return "BMP";
        case DecodedFormat::TGA: return "TGA";
        case DecodedFormat::PPM: return "PPM";
        case DecodedFormat::TIFF: return "TIFF";
        case DecodedFormat::RAW: return "RAW";
    }
    return "Unknown";
}

struct DecodedImage {
    ImagePtr image;  // RGBA32F in working linear space
    DecodedFormat format = DecodedFormat::Unknown;
    ColorSpace source_color_space = ColorSpace::SRGB;
    int32_t source_bit_depth = 8;
    std::string camera_model;
    std::string decoder_backend;
    std::vector<uint8_t> icc_profile;
};

// Decodes JPEG, PNG, BMP, TGA, PPM, TIFF (8/16-bit), or camera RAW/DNG (LibRaw) into RGBA32F.
DecodedImage load_image_file(const std::string& path,
                             ColorSpace target_space = ColorSpace::LinearSRGB);

// Encodes RGBA32F working image to JPEG, PNG, BMP, TGA, PPM, or TIFF.
// (ICC profile embedding hook is wired for Stage P3 color management.)
bool save_image_file(const std::string& path,
                     const ImageBuffer& linear_img,
                     ColorSpace output_space = ColorSpace::SRGB,
                     const std::vector<uint8_t>& icc_profile = {},
                     int jpeg_quality = 92);

// Generates a valid uncompressed 16-bit Bayer RGGB DNG file for automated LibRaw testing.
bool write_synthetic_bayer_dng(const std::string& path, int32_t width, int32_t height, uint32_t seed = 42);

}  // namespace portraitflow
