#pragma once

#include "portraitflow/backend.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace portraitflow {

class ColorManager {
public:
    static bool is_lcms_available();
    static std::string lcms_version();

    // Creates standard ICC v2 profiles (via LittleCMS) matching PortraitFlow's ColorSpace enum.
    static std::vector<uint8_t> create_icc_profile(ColorSpace space);

    // Parses an embedded ICC profile byte buffer using LittleCMS and classifies it.
    static bool identify_icc_profile(const std::vector<uint8_t>& icc_profile,
                                     ColorSpace& out_space,
                                     std::string* out_description = nullptr);

    // Converts RGBA32F pixels between LinearSRGB, SRGB, and DisplayP3.
    static ImagePtr convert_color_space(const ImageBuffer& src,
                                        ColorSpace src_space,
                                        ColorSpace dst_space);

    // Transforms encoded [0, 1] RGBA32F pixels described by src_icc into PortraitFlow's LinearSRGB working space.
    static ImagePtr transform_with_icc_to_linear(const ImageBuffer& src_01,
                                                 const std::vector<uint8_t>& src_icc,
                                                 ColorSpace fallback_space = ColorSpace::SRGB);

    // Converts PortraitFlow LinearSRGB working image into target export ColorSpace and optionally
    // generates its matching ICC profile bytes.
    static ImagePtr prepare_for_export(const ImageBuffer& linear_working,
                                       ColorSpace export_space,
                                       std::vector<uint8_t>* out_icc_profile = nullptr);

    // High-level color-managed export: executes unified DAG in LinearSRGB working space, converts
    // to export_space, embeds ICC profile when embed_icc==true, and writes JPEG/PNG/TIFF/etc.
    static bool export_session_to_file(PortraitSession& session,
                                       ComputeBackend& backend,
                                       HostBufferPool& host_pool,
                                       const std::string& path,
                                       ColorSpace export_space = ColorSpace::SRGB,
                                       int32_t tile_size = 256,
                                       bool embed_icc = true,
                                       bool enable_fusion = false,
                                       int jpeg_quality = 94,
                                       ExecutionStats* stats = nullptr);
};

}  // namespace portraitflow
