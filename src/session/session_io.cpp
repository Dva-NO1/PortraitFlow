#include "portraitflow/session_io.hpp"

#include "portraitflow/graph.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/types.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace portraitflow {
namespace {

using json = nlohmann::json;

constexpr const char* kSessionSchemaName = "portraitflow.session";
constexpr int32_t kSessionSchemaVersion = 1;

struct EffectKindMapping {
    EffectKind kind;
    const char* type_name;
};

constexpr EffectKindMapping kEffectMappings[] = {
    {EffectKind::SkinSmoothing, "SkinSmoothing"},
    {EffectKind::TextureEnhance, "TextureEnhance"},
    {EffectKind::Hydration, "Hydration"},
    {EffectKind::SkinTone, "SkinTone"},
    {EffectKind::Whitening, "Whitening"},
    {EffectKind::Rosiness, "Rosiness"},
    {EffectKind::Brightening, "Brightening"},
    {EffectKind::FaceSlim, "FaceSlim"},
    {EffectKind::FacialFeature, "FacialFeature"},
    {EffectKind::BodySlim, "BodySlim"},
};

bool effect_kind_from_type_name(const std::string& type_name, EffectKind& out_kind) {
    for (const auto& m : kEffectMappings) {
        if (type_name == m.type_name) {
            out_kind = m.kind;
            return true;
        }
    }
    return false;
}

std::string normalize_token(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool color_space_from_string(const std::string& text, ColorSpace& out_cs) {
    const std::string norm = normalize_token(text);
    if (norm == "linearsrgb" || norm == "linear_srgb" || norm == "linear srgb") {
        out_cs = ColorSpace::LinearSRGB;
        return true;
    }
    if (norm == "srgb") {
        out_cs = ColorSpace::SRGB;
        return true;
    }
    if (norm == "displayp3" || norm == "display_p3" || norm == "display p3") {
        out_cs = ColorSpace::DisplayP3;
        return true;
    }
    return false;
}

double checked_finite_double(float v, const char* field_name) {
    if (!std::isfinite(v)) {
        throw std::runtime_error(std::string("Non-finite float value for field: ") + field_name);
    }
    return static_cast<double>(v);
}

bool parse_int32(const json& j, int32_t& out_val) {
    if (!j.is_number_integer()) {
        return false;
    }
    if (j.is_number_unsigned()) {
        const uint64_t u = j.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
        out_val = static_cast<int32_t>(u);
        return true;
    }
    const int64_t s = j.get<int64_t>();
    if (s < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        s > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out_val = static_cast<int32_t>(s);
    return true;
}

bool parse_float(const json& j, float& out_val) {
    if (!j.is_number()) {
        return false;
    }
    const double d = j.get<double>();
    if (!std::isfinite(d)) {
        return false;
    }
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        return false;
    }
    out_val = f;
    return true;
}

json serialize_landmark_point(const LandmarkPoint& pt, const char* context) {
    return json{
        {"x", checked_finite_double(pt.x, context)},
        {"y", checked_finite_double(pt.y, context)},
    };
}

bool parse_landmark_point(const json& j, LandmarkPoint& out_pt) {
    if (!j.is_object()) {
        return false;
    }
    auto x_it = j.find("x");
    auto y_it = j.find("y");
    if (x_it == j.end() || y_it == j.end()) {
        return false;
    }
    return parse_float(*x_it, out_pt.x) && parse_float(*y_it, out_pt.y);
}

json serialize_face_box(const FaceBox& box) {
    return json{
        {"x", checked_finite_double(box.x, "face.x")},
        {"y", checked_finite_double(box.y, "face.y")},
        {"width", checked_finite_double(box.width, "face.width")},
        {"height", checked_finite_double(box.height, "face.height")},
        {"confidence", checked_finite_double(box.confidence, "face.confidence")},
    };
}

bool parse_face_box(const json& j, FaceBox& out_box) {
    if (!j.is_object()) {
        return false;
    }
    const char* keys[] = {"x", "y", "width", "height", "confidence"};
    float* targets[] = {&out_box.x, &out_box.y, &out_box.width, &out_box.height, &out_box.confidence};
    for (size_t i = 0; i < 5; ++i) {
        auto it = j.find(keys[i]);
        if (it == j.end() || !parse_float(*it, *targets[i])) {
            return false;
        }
    }
    return true;
}

json serialize_landmarks(const PortraitLandmarks& lm) {
    json jaw = json::array();
    for (const LandmarkPoint& pt : lm.jaw_contour) {
        jaw.push_back(serialize_landmark_point(pt, "jaw_contour"));
    }
    return json{
        {"valid", lm.valid},
        {"detected_by_model", lm.detected_by_model},
        {"face", serialize_face_box(lm.face)},
        {"left_eye", serialize_landmark_point(lm.left_eye, "left_eye")},
        {"right_eye", serialize_landmark_point(lm.right_eye, "right_eye")},
        {"nose_tip", serialize_landmark_point(lm.nose_tip, "nose_tip")},
        {"mouth_left", serialize_landmark_point(lm.mouth_left, "mouth_left")},
        {"mouth_right", serialize_landmark_point(lm.mouth_right, "mouth_right")},
        {"jaw_contour", std::move(jaw)},
        {"body_left_shoulder", serialize_landmark_point(lm.body_left_shoulder, "body_left_shoulder")},
        {"body_right_shoulder", serialize_landmark_point(lm.body_right_shoulder, "body_right_shoulder")},
        {"body_left_waist", serialize_landmark_point(lm.body_left_waist, "body_left_waist")},
        {"body_right_waist", serialize_landmark_point(lm.body_right_waist, "body_right_waist")},
        {"body_left_hip", serialize_landmark_point(lm.body_left_hip, "body_left_hip")},
        {"body_right_hip", serialize_landmark_point(lm.body_right_hip, "body_right_hip")},
    };
}

bool parse_landmarks(const json& j, PortraitLandmarks& out_lm) {
    if (!j.is_object()) {
        return false;
    }
    auto valid_it = j.find("valid");
    auto det_it = j.find("detected_by_model");
    auto face_it = j.find("face");
    auto jaw_it = j.find("jaw_contour");
    if (valid_it == j.end() || !valid_it->is_boolean() ||
        det_it == j.end() || !det_it->is_boolean() ||
        face_it == j.end() || !parse_face_box(*face_it, out_lm.face) ||
        jaw_it == j.end() || !jaw_it->is_array()) {
        return false;
    }

    out_lm.valid = valid_it->get<bool>();
    out_lm.detected_by_model = det_it->get<bool>();

    struct PointField {
        const char* key;
        LandmarkPoint* target;
    };
    const PointField point_fields[] = {
        {"left_eye", &out_lm.left_eye},
        {"right_eye", &out_lm.right_eye},
        {"nose_tip", &out_lm.nose_tip},
        {"mouth_left", &out_lm.mouth_left},
        {"mouth_right", &out_lm.mouth_right},
        {"body_left_shoulder", &out_lm.body_left_shoulder},
        {"body_right_shoulder", &out_lm.body_right_shoulder},
        {"body_left_waist", &out_lm.body_left_waist},
        {"body_right_waist", &out_lm.body_right_waist},
        {"body_left_hip", &out_lm.body_left_hip},
        {"body_right_hip", &out_lm.body_right_hip},
    };
    for (const auto& pf : point_fields) {
        auto it = j.find(pf.key);
        if (it == j.end() || !parse_landmark_point(*it, *pf.target)) {
            return false;
        }
    }

    out_lm.jaw_contour.clear();
    out_lm.jaw_contour.reserve(jaw_it->size());
    for (const json& item : *jaw_it) {
        LandmarkPoint pt;
        if (!parse_landmark_point(item, pt)) {
            return false;
        }
        out_lm.jaw_contour.push_back(pt);
    }

    return true;
}

json serialize_param_value(const std::string& key, const ParamValue& val) {
    return std::visit(
        [&](const auto& typed_val) -> json {
            using T = std::decay_t<decltype(typed_val)>;
            if constexpr (std::is_same_v<T, float>) {
                return json{{"type", "float"}, {"value", checked_finite_double(typed_val, key.c_str())}};
            } else if constexpr (std::is_same_v<T, int32_t>) {
                return json{{"type", "int"}, {"value", typed_val}};
            } else if constexpr (std::is_same_v<T, bool>) {
                return json{{"type", "bool"}, {"value", typed_val}};
            } else {
                return json{{"type", "string"}, {"value", typed_val}};
            }
        },
        val);
}

bool parse_param_value(const json& j, ParamValue& out_val) {
    if (!j.is_object()) {
        return false;
    }
    auto type_it = j.find("type");
    auto val_it = j.find("value");
    if (type_it == j.end() || !type_it->is_string() || val_it == j.end()) {
        return false;
    }
    const std::string type_tag = type_it->get<std::string>();
    if (type_tag == "float") {
        float f = 0.0f;
        if (!parse_float(*val_it, f)) {
            return false;
        }
        out_val = f;
        return true;
    }
    if (type_tag == "int") {
        int32_t iv = 0;
        if (!parse_int32(*val_it, iv)) {
            return false;
        }
        out_val = iv;
        return true;
    }
    if (type_tag == "bool") {
        if (!val_it->is_boolean()) {
            return false;
        }
        out_val = val_it->get<bool>();
        return true;
    }
    if (type_tag == "string") {
        if (!val_it->is_string()) {
            return false;
        }
        out_val = val_it->get<std::string>();
        return true;
    }
    return false;
}

struct ParsedEffectEntry {
    EffectSpec spec;
    bool has_landmarks = false;
    PortraitLandmarks landmarks;
};

}  // namespace

std::string serialize_session_json(const PortraitSession& session,
                                   const SessionDocumentMetadata& meta) {
    const BuiltPipeline& pipeline = session.pipeline();
    const ComputeGraph& graph = session.graph();

    int32_t source_width = meta.source_width;
    int32_t source_height = meta.source_height;
    if (const ConstImagePtr full_src = session.full_source()) {
        if (source_width == 0) {
            source_width = full_src->width();
        }
        if (source_height == 0) {
            source_height = full_src->height();
        }
    }
    if (source_width < 0) {
        source_width = 0;
    }
    if (source_height < 0) {
        source_height = 0;
    }

    const ColorSpace effective_working_cs =
        (meta.working_color_space != ColorSpace::LinearSRGB)
            ? meta.working_color_space
            : session.working_color_space();
    const ColorSpace effective_export_cs =
        (meta.export_color_space != ColorSpace::SRGB)
            ? meta.export_color_space
            : session.export_color_space();

    float split_sigma = session.split_sigma();
    int32_t split_radius = 0;
    bool split_enabled = true;
    if (pipeline.split_id != kInvalidNodeId) {
        if (const auto split_node = graph.get_node(pipeline.split_id)) {
            split_sigma = get_param_float(split_node->params(), "sigma", split_sigma);
            split_radius = get_param_int(split_node->params(), "radius", 0);
            split_enabled = split_node->is_enabled();
        }
    }

    float merge_opacity = 1.0f;
    bool merge_enabled = true;
    if (pipeline.merge_id != kInvalidNodeId) {
        if (const auto merge_node = graph.get_node(pipeline.merge_id)) {
            merge_opacity = get_param_float(merge_node->params(), "opacity", 1.0f);
            merge_enabled = merge_node->is_enabled();
        }
    }

    json metadata_json = {
        {"engine_version", meta.engine_version.empty() ? std::string(PORTRAITFLOW_VERSION_STRING) : meta.engine_version},
        {"source_path", meta.source_path},
        {"source_width", source_width},
        {"source_height", source_height},
        {"working_color_space", color_space_name(effective_working_cs)},
        {"export_color_space", color_space_name(effective_export_cs)},
    };

    json pipeline_json = {
        {"shared_basis", pipeline.shared_basis},
        {"split_sigma", checked_finite_double(split_sigma, "split_sigma")},
        {"merge_opacity", checked_finite_double(merge_opacity, "merge_opacity")},
        {"with_face_analysis", session.with_face_analysis()},
        {"export_color_space", color_space_name(session.export_color_space())},
    };
    if (split_radius != 0) {
        pipeline_json["split_radius"] = split_radius;
    }
    if (!split_enabled) {
        pipeline_json["split_enabled"] = false;
    }
    if (!merge_enabled) {
        pipeline_json["merge_enabled"] = false;
    }

    json effects_json = json::array();
    for (NodeId eid : pipeline.effect_ids) {
        const auto node = graph.get_node(eid);
        if (!node) {
            throw std::runtime_error("PortraitSession contains null effect node in pipeline.effect_ids");
        }
        EffectKind kind = EffectKind::SkinSmoothing;
        if (!effect_kind_from_type_name(node->type_name(), kind)) {
            throw std::runtime_error("Unsupported effect node type in session serialization: " +
                                     node->type_name());
        }

        // Sort keys explicitly for deterministic output regardless of ParamMap iteration order.
        std::vector<std::string> param_keys;
        param_keys.reserve(node->params().size());
        for (const auto& kv : node->params()) {
            param_keys.push_back(kv.first);
        }
        std::sort(param_keys.begin(), param_keys.end());

        json params_json = json::object();
        for (const std::string& key : param_keys) {
            params_json[key] = serialize_param_value(key, node->params().at(key));
        }

        json effect_entry = {
            {"type", node->type_name()},
            {"name", node->name()},
            {"enabled", node->is_enabled()},
            {"params", std::move(params_json)},
        };

        if (const auto geom = std::dynamic_pointer_cast<const GeometryWarpBase>(node)) {
            if (geom->has_explicit_landmarks()) {
                effect_entry["explicit_landmarks"] = serialize_landmarks(geom->explicit_landmarks());
            }
        }

        effects_json.push_back(std::move(effect_entry));
    }

    json root = {
        {"schema", kSessionSchemaName},
        {"schema_version", kSessionSchemaVersion},
        {"metadata", std::move(metadata_json)},
        {"pipeline", std::move(pipeline_json)},
        {"effects", std::move(effects_json)},
    };

    return root.dump(2);
}

bool save_session_json(const std::string& path,
                       const PortraitSession& session,
                       const SessionDocumentMetadata& meta) {
    if (path.empty()) {
        return false;
    }

    std::string payload;
    try {
        payload = serialize_session_json(session, meta);
    } catch (...) {
        return false;
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }

    if (!payload.empty()) {
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    ofs.put('\n');
    ofs.flush();
    if (!ofs.good()) {
        return false;
    }
    ofs.close();
    return !ofs.fail();
}

std::unique_ptr<PortraitSession> deserialize_session_json(
    const std::string& json_text,
    ConstImagePtr full_res_source,
    SessionDocumentMetadata* out_meta) {
    if (json_text.empty()) {
        return nullptr;
    }

    json root;
    try {
        root = json::parse(json_text);
    } catch (const std::exception&) {
        return nullptr;
    }

    if (!root.is_object()) {
        return nullptr;
    }

    auto schema_it = root.find("schema");
    if (schema_it != root.end()) {
        if (!schema_it->is_string() || schema_it->get<std::string>() != kSessionSchemaName) {
            return nullptr;
        }
    }

    auto ver_it = root.find("schema_version");
    int32_t schema_version = 0;
    if (ver_it == root.end() || !parse_int32(*ver_it, schema_version) ||
        schema_version != kSessionSchemaVersion) {
        return nullptr;
    }

    auto meta_it = root.find("metadata");
    auto pipe_it = root.find("pipeline");
    auto fx_it = root.find("effects");
    if (meta_it == root.end() || !meta_it->is_object() ||
        pipe_it == root.end() || !pipe_it->is_object() ||
        fx_it == root.end() || !fx_it->is_array()) {
        return nullptr;
    }

    SessionDocumentMetadata parsed_meta;
    {
        const json& mj = *meta_it;
        if (auto it = mj.find("engine_version"); it != mj.end()) {
            if (!it->is_string()) return nullptr;
            parsed_meta.engine_version = it->get<std::string>();
        }
        if (auto it = mj.find("source_path"); it != mj.end()) {
            if (!it->is_string()) return nullptr;
            parsed_meta.source_path = it->get<std::string>();
        }
        if (auto it = mj.find("source_width"); it != mj.end()) {
            if (!parse_int32(*it, parsed_meta.source_width) || parsed_meta.source_width < 0) {
                return nullptr;
            }
        }
        if (auto it = mj.find("source_height"); it != mj.end()) {
            if (!parse_int32(*it, parsed_meta.source_height) || parsed_meta.source_height < 0) {
                return nullptr;
            }
        }
        if (auto it = mj.find("working_color_space"); it != mj.end()) {
            if (!it->is_string() ||
                !color_space_from_string(it->get<std::string>(), parsed_meta.working_color_space)) {
                return nullptr;
            }
        }
        if (auto it = mj.find("export_color_space"); it != mj.end()) {
            if (!it->is_string() ||
                !color_space_from_string(it->get<std::string>(), parsed_meta.export_color_space)) {
                return nullptr;
            }
        }
    }

    bool shared_basis = true;
    float split_sigma = 4.0f;
    float merge_opacity = 1.0f;
    bool with_face_analysis = false;
    ColorSpace session_export_cs = parsed_meta.export_color_space;
    int32_t split_radius = 0;
    bool has_split_radius = false;
    bool split_enabled = true;
    bool merge_enabled = true;
    {
        const json& pj = *pipe_it;
        auto sb_it = pj.find("shared_basis");
        auto ss_it = pj.find("split_sigma");
        auto fa_it = pj.find("with_face_analysis");
        if (sb_it == pj.end() || !sb_it->is_boolean() ||
            ss_it == pj.end() || !parse_float(*ss_it, split_sigma) || split_sigma < 0.0f ||
            fa_it == pj.end() || !fa_it->is_boolean()) {
            return nullptr;
        }
        shared_basis = sb_it->get<bool>();
        with_face_analysis = fa_it->get<bool>();

        if (auto mo_it = pj.find("merge_opacity"); mo_it != pj.end()) {
            if (!parse_float(*mo_it, merge_opacity)) {
                return nullptr;
            }
        }
        if (auto ecs_it = pj.find("export_color_space"); ecs_it != pj.end()) {
            if (!ecs_it->is_string() ||
                !color_space_from_string(ecs_it->get<std::string>(), session_export_cs)) {
                return nullptr;
            }
        }
        if (auto sr_it = pj.find("split_radius"); sr_it != pj.end()) {
            if (!parse_int32(*sr_it, split_radius) || split_radius < 0) {
                return nullptr;
            }
            has_split_radius = true;
        }
        if (auto se_it = pj.find("split_enabled"); se_it != pj.end()) {
            if (!se_it->is_boolean()) return nullptr;
            split_enabled = se_it->get<bool>();
        }
        if (auto me_it = pj.find("merge_enabled"); me_it != pj.end()) {
            if (!me_it->is_boolean()) return nullptr;
            merge_enabled = me_it->get<bool>();
        }
    }

    std::vector<ParsedEffectEntry> parsed_entries;
    parsed_entries.reserve(fx_it->size());
    std::vector<EffectSpec> effect_specs;
    effect_specs.reserve(fx_it->size());

    for (const json& ej : *fx_it) {
        if (!ej.is_object()) {
            return nullptr;
        }
        auto type_it = ej.find("type");
        auto enabled_it = ej.find("enabled");
        auto params_it = ej.find("params");
        if (type_it == ej.end() || !type_it->is_string() ||
            enabled_it == ej.end() || !enabled_it->is_boolean() ||
            params_it == ej.end() || !params_it->is_object()) {
            return nullptr;
        }

        ParsedEffectEntry entry;
        if (!effect_kind_from_type_name(type_it->get<std::string>(), entry.spec.kind)) {
            return nullptr;
        }

        if (auto name_it = ej.find("name"); name_it != ej.end()) {
            if (!name_it->is_string()) {
                return nullptr;
            }
            entry.spec.name = name_it->get<std::string>();
        }

        entry.spec.enabled = enabled_it->get<bool>();

        for (auto p_it = params_it->begin(); p_it != params_it->end(); ++p_it) {
            ParamValue val;
            if (!parse_param_value(p_it.value(), val)) {
                return nullptr;
            }
            entry.spec.params[p_it.key()] = std::move(val);
        }

        if (auto lm_it = ej.find("explicit_landmarks"); lm_it != ej.end()) {
            if (!is_geometry_effect(entry.spec.kind)) {
                return nullptr;
            }
            if (!parse_landmarks(*lm_it, entry.landmarks)) {
                return nullptr;
            }
            entry.has_landmarks = true;
        }

        effect_specs.push_back(entry.spec);
        parsed_entries.push_back(std::move(entry));
    }

    auto session = std::make_unique<PortraitSession>(
        std::move(full_res_source), effect_specs, shared_basis, split_sigma, with_face_analysis);
    session->set_export_color_space(session_export_cs);

    if (session->pipeline().split_id != kInvalidNodeId) {
        if (has_split_radius) {
            session->graph().set_param(session->pipeline().split_id, "radius", split_radius);
        }
        if (!split_enabled) {
            session->graph().set_enabled(session->pipeline().split_id, false);
        }
    }

    if (session->pipeline().merge_id != kInvalidNodeId) {
        session->graph().set_param(session->pipeline().merge_id, "opacity", merge_opacity);
        if (!merge_enabled) {
            session->graph().set_enabled(session->pipeline().merge_id, false);
        }
    }

    const auto& effect_ids = session->pipeline().effect_ids;
    if (effect_ids.size() != parsed_entries.size()) {
        return nullptr;
    }
    for (size_t i = 0; i < parsed_entries.size(); ++i) {
        if (!parsed_entries[i].has_landmarks) {
            continue;
        }
        auto geom = std::dynamic_pointer_cast<GeometryWarpBase>(
            session->graph().get_node(effect_ids[i]));
        if (!geom) {
            return nullptr;
        }
        geom->set_explicit_landmarks(parsed_entries[i].landmarks);
    }

    if (out_meta != nullptr) {
        *out_meta = std::move(parsed_meta);
    }
    return session;
}

std::unique_ptr<PortraitSession> load_session_json(
    const std::string& path,
    ConstImagePtr full_res_source,
    SessionDocumentMetadata* out_meta) {
    if (path.empty()) {
        return nullptr;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return nullptr;
    }

    std::string content;
    char buf[4096];
    while (ifs.read(buf, sizeof(buf))) {
        content.append(buf, sizeof(buf));
    }
    if (ifs.bad()) {
        return nullptr;
    }
    const std::streamsize rem = ifs.gcount();
    if (rem > 0) {
        content.append(buf, static_cast<size_t>(rem));
    }

    return deserialize_session_json(content, std::move(full_res_source), out_meta);
}

}  // namespace portraitflow
