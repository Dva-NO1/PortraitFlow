#pragma once

#include "portraitflow/image.hpp"

#include <cstdint>
#include <string>

namespace portraitflow {

struct ImageDiffMetrics {
    float max_abs_diff = 0.0f;
    double mean_abs_diff = 0.0;
    double rmse = 0.0;
    double psnr_db = 0.0;
};

// Generates a deterministic synthetic portrait-like test image (RGBA32F linear [0, 1]).
// Intended for algorithmic, tiling, and performance verification, NOT photographic quality sign-off.
ImagePtr generate_synthetic_portrait(int32_t width, int32_t height, uint32_t seed = 42);

// Bilinear resize on CPU (used for preparing preview-tier input or reference comparison).
ImagePtr resize_bilinear_cpu(const ImageBuffer& src, int32_t dst_w, int32_t dst_h);

// Writes an RGBA32F image to binary PPM (P6, 8-bit sRGB) for visual inspection.
bool write_ppm(const std::string& path, const ImageBuffer& img);

// Computes numerical difference metrics between two identically sized RGBA32F images.
ImageDiffMetrics compare_images(const ImageBuffer& a, const ImageBuffer& b, const Rect& region = {});

// Measures max border discontinuity along tile boundaries relative to interior gradients.
float measure_tile_seam_discontinuity(const ImageBuffer& img, int32_t tile_size);

}  // namespace portraitflow
