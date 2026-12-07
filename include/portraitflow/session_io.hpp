#pragma once

#include "portraitflow/export.h"
#include "portraitflow/image.hpp"
#include "portraitflow/pipeline.hpp"

#include <memory>
#include <string>

namespace portraitflow {

struct SessionDocumentMetadata {
    std::string engine_version = PORTRAITFLOW_VERSION_STRING;
    std::string source_path;
    int32_t source_width = 0;
    int32_t source_height = 0;
    ColorSpace working_color_space = ColorSpace::LinearSRGB;
    ColorSpace export_color_space = ColorSpace::SRGB;
};

// Serializes full non-destructive session state (DAG topology, parameters, enabled flags,
// explicit landmarks, color space settings, shared basis config) into deterministic JSON text.
std::string serialize_session_json(const PortraitSession& session,
                                   const SessionDocumentMetadata& meta = {});

bool save_session_json(const std::string& path,
                       const PortraitSession& session,
                       const SessionDocumentMetadata& meta = {});

// Reconstructs a full PortraitSession bound to full_res_source (non-destructively).
std::unique_ptr<PortraitSession> deserialize_session_json(
    const std::string& json_text,
    ConstImagePtr full_res_source,
    SessionDocumentMetadata* out_meta = nullptr);

std::unique_ptr<PortraitSession> load_session_json(
    const std::string& path,
    ConstImagePtr full_res_source,
    SessionDocumentMetadata* out_meta = nullptr);

}  // namespace portraitflow
