#include "portraitflow/cache.hpp"
#include "portraitflow/operators.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <utility>
#include <vector>

namespace portraitflow {
namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline void fnv1a_bytes(uint64_t& h, const void* data, size_t len) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= kFnvPrime;
    }
}

inline void fnv1a_u8(uint64_t& h, uint8_t v) {
    fnv1a_bytes(h, &v, sizeof(v));
}

inline void fnv1a_u32(uint64_t& h, uint32_t v) {
    const uint8_t buf[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    fnv1a_bytes(h, buf, sizeof(buf));
}

inline void fnv1a_i32(uint64_t& h, int32_t v) {
    fnv1a_u32(h, static_cast<uint32_t>(v));
}

inline void fnv1a_u64(uint64_t& h, uint64_t v) {
    uint8_t buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
    fnv1a_bytes(h, buf, sizeof(buf));
}

inline void fnv1a_f32_exact(uint64_t& h, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    fnv1a_u32(h, bits);
}

inline void fnv1a_string(uint64_t& h, const std::string& s) {
    fnv1a_u64(h, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        fnv1a_bytes(h, s.data(), s.size());
    }
}

inline void fnv1a_param(uint64_t& h, const ParamValue& val) {
    fnv1a_u8(h, static_cast<uint8_t>(val.index()));
    if (const auto* f = std::get_if<float>(&val)) {
        fnv1a_f32_exact(h, *f);
    } else if (const auto* iv = std::get_if<int32_t>(&val)) {
        fnv1a_i32(h, *iv);
    } else if (const auto* b = std::get_if<bool>(&val)) {
        fnv1a_u8(h, *b ? 1u : 0u);
    } else if (const auto* s = std::get_if<std::string>(&val)) {
        fnv1a_string(h, *s);
    }
}

inline void fnv1a_point(uint64_t& h, const LandmarkPoint& pt) {
    fnv1a_f32_exact(h, pt.x);
    fnv1a_f32_exact(h, pt.y);
}

void fnv1a_landmarks(uint64_t& h, const PortraitLandmarks& lm) {
    fnv1a_u8(h, lm.valid ? 1u : 0u);
    fnv1a_u8(h, lm.detected_by_model ? 1u : 0u);
    fnv1a_f32_exact(h, lm.face.x);
    fnv1a_f32_exact(h, lm.face.y);
    fnv1a_f32_exact(h, lm.face.width);
    fnv1a_f32_exact(h, lm.face.height);
    fnv1a_f32_exact(h, lm.face.confidence);
    fnv1a_point(h, lm.left_eye);
    fnv1a_point(h, lm.right_eye);
    fnv1a_point(h, lm.nose_tip);
    fnv1a_point(h, lm.mouth_left);
    fnv1a_point(h, lm.mouth_right);
    fnv1a_u64(h, static_cast<uint64_t>(lm.jaw_contour.size()));
    for (const auto& pt : lm.jaw_contour) {
        fnv1a_point(h, pt);
    }
    fnv1a_point(h, lm.body_left_shoulder);
    fnv1a_point(h, lm.body_right_shoulder);
    fnv1a_point(h, lm.body_left_waist);
    fnv1a_point(h, lm.body_right_waist);
    fnv1a_point(h, lm.body_left_hip);
    fnv1a_point(h, lm.body_right_hip);
}

std::string make_l3_slot_key(const MultiLevelCache::L3Key& k) {
    std::ostringstream oss;
    oss << k.source_key.size() << ':' << k.source_key
        << "|w=" << k.width
        << "|h=" << k.height
        << "|rx=" << k.roi.x
        << "|ry=" << k.roi.y
        << "|rw=" << k.roi.width
        << "|rh=" << k.roi.height
        << "|cs=" << static_cast<int32_t>(k.output_color_space);
    return oss.str();
}

size_t compute_l2_bytes(const FaceAnalysisResult& res) {
    size_t total = 0;
    if (res.skin_mask) total += res.skin_mask->byte_size();
    if (res.face_mask) total += res.face_mask->byte_size();
    if (res.cheek_mask) total += res.cheek_mask->byte_size();
    return total;
}

}  // namespace

uint64_t compute_session_fingerprint(const PortraitSession& session, const std::string& extra_tag) {
    uint64_t h = kFnvOffsetBasis;

    fnv1a_string(h, extra_tag);

    const BuiltPipeline& pipe = session.pipeline();
    fnv1a_u8(h, pipe.shared_basis ? 1u : 0u);
    fnv1a_f32_exact(h, session.split_sigma());
    fnv1a_u8(h, session.with_face_analysis() ? 1u : 0u);
    fnv1a_i32(h, static_cast<int32_t>(session.working_color_space()));
    fnv1a_i32(h, static_cast<int32_t>(session.export_color_space()));
    fnv1a_string(h, pipe.output_port);

    const ComputeGraph& graph = session.graph();
    const std::vector<NodeId> node_ids = graph.node_ids();
    fnv1a_u64(h, static_cast<uint64_t>(node_ids.size()));

    for (NodeId nid : node_ids) {
        fnv1a_u64(h, nid);
        auto node = graph.get_node(nid);
        if (!node) {
            fnv1a_u8(h, 0u);
            continue;
        }
        fnv1a_u8(h, 1u);
        fnv1a_string(h, node->type_name());
        fnv1a_string(h, node->name());
        fnv1a_u8(h, node->is_enabled() ? 1u : 0u);

        // Sort parameter keys so unordered_map iteration order never perturbs the fingerprint.
        const ParamMap& params = node->params();
        std::vector<std::string> keys;
        keys.reserve(params.size());
        for (const auto& kv : params) {
            keys.push_back(kv.first);
        }
        std::sort(keys.begin(), keys.end());

        fnv1a_u64(h, static_cast<uint64_t>(keys.size()));
        for (const std::string& key : keys) {
            fnv1a_string(h, key);
            fnv1a_param(h, params.at(key));
        }

        if (const auto* warp = dynamic_cast<const GeometryWarpBase*>(node.get())) {
            const bool has_lm = warp->has_explicit_landmarks();
            fnv1a_u8(h, has_lm ? 1u : 0u);
            if (has_lm) {
                fnv1a_landmarks(h, warp->explicit_landmarks());
            }
        } else {
            fnv1a_u8(h, 0u);
        }
    }

    const std::vector<Edge> edges = graph.edges();
    fnv1a_u64(h, static_cast<uint64_t>(edges.size()));
    for (const Edge& e : edges) {
        fnv1a_u64(h, e.src_node);
        fnv1a_string(h, e.src_port);
        fnv1a_u64(h, e.dst_node);
        fnv1a_string(h, e.dst_port);
    }

    return h;
}

bool effect_invalidates_face_analysis(EffectKind kind) {
    switch (kind) {
        case EffectKind::Brightening:
        case EffectKind::FaceSlim:
        case EffectKind::FacialFeature:
        case EffectKind::BodySlim:
            return true;
        case EffectKind::SkinSmoothing:
        case EffectKind::TextureEnhance:
        case EffectKind::Hydration:
        case EffectKind::SkinTone:
        case EffectKind::Whitening:
        case EffectKind::Rosiness:
            return false;
    }
    return false;
}

MultiLevelCache::MultiLevelCache(MultiLevelCacheConfig cfg) : cfg_(cfg) {}

std::string MultiLevelCache::make_l1_key(const std::string& src, ColorSpace cs, uint64_t rev) {
    std::ostringstream oss;
    oss << src.size() << ':' << src
        << "|cs=" << static_cast<int32_t>(cs)
        << "|rev=" << rev;
    return oss.str();
}

std::string MultiLevelCache::make_l2_key(const std::string& src, int32_t w, int32_t h, uint64_t rev) {
    std::ostringstream oss;
    oss << src.size() << ':' << src
        << "|w=" << w
        << "|h=" << h
        << "|rev=" << rev;
    return oss.str();
}

std::string MultiLevelCache::make_l3_key(const L3Key& k) {
    std::ostringstream oss;
    oss << k.source_key.size() << ':' << k.source_key
        << "|rev=" << k.upstream_revision
        << "|fp=" << k.graph_fingerprint
        << "|be=" << static_cast<int32_t>(k.backend_type)
        << "|w=" << k.width
        << "|h=" << k.height
        << "|rx=" << k.roi.x
        << "|ry=" << k.roi.y
        << "|rw=" << k.roi.width
        << "|rh=" << k.roi.height
        << "|cs=" << static_cast<int32_t>(k.output_color_space)
        << "|fu=" << (k.fusion_enabled ? 1 : 0);
    return oss.str();
}

void MultiLevelCache::put_l1(const std::string& source_key,
                             ColorSpace color_space,
                             uint64_t upstream_revision,
                             const DecodedImage& decoded) {
    const std::string key = make_l1_key(source_key, color_space, upstream_revision);
    const size_t bytes = decoded.image ? decoded.image->byte_size() : 0;

    std::lock_guard<std::mutex> lock(mutex_);

    auto existing = l1_map_.find(key);
    if (existing != l1_map_.end()) {
        auto it = existing->second;
        if (stats_.l1_bytes >= it->bytes) {
            stats_.l1_bytes -= it->bytes;
        } else {
            stats_.l1_bytes = 0;
        }
        l1_lru_.erase(it);
        l1_map_.erase(existing);
    }

    if (bytes > cfg_.max_l1_bytes) {
        while (!l1_lru_.empty()) {
            const L1Entry& victim = l1_lru_.back();
            stats_.l1_bytes = (stats_.l1_bytes >= victim.bytes) ? (stats_.l1_bytes - victim.bytes) : 0;
            l1_map_.erase(victim.key);
            l1_lru_.pop_back();
            ++stats_.l1_evictions;
        }
        return;
    }

    while (!l1_lru_.empty() && (stats_.l1_bytes + bytes) > cfg_.max_l1_bytes) {
        const L1Entry& victim = l1_lru_.back();
        stats_.l1_bytes = (stats_.l1_bytes >= victim.bytes) ? (stats_.l1_bytes - victim.bytes) : 0;
        l1_map_.erase(victim.key);
        l1_lru_.pop_back();
        ++stats_.l1_evictions;
    }

    L1Entry entry;
    entry.key = key;
    entry.source_key = source_key;
    entry.decoded = decoded;
    entry.bytes = bytes;
    l1_lru_.push_front(std::move(entry));
    l1_map_[key] = l1_lru_.begin();
    stats_.l1_bytes += bytes;
}

bool MultiLevelCache::get_l1(const std::string& source_key,
                             ColorSpace color_space,
                             uint64_t upstream_revision,
                             DecodedImage& out_decoded) {
    const std::string key = make_l1_key(source_key, color_space, upstream_revision);

    std::lock_guard<std::mutex> lock(mutex_);
    auto it = l1_map_.find(key);
    if (it == l1_map_.end()) {
        ++stats_.l1_misses;
        return false;
    }

    l1_lru_.splice(l1_lru_.begin(), l1_lru_, it->second);
    ++stats_.l1_hits;
    out_decoded = it->second->decoded;
    return true;
}

DecodedImage MultiLevelCache::load_or_get_l1(const std::string& path,
                                              ColorSpace target_space,
                                              uint64_t upstream_revision) {
    DecodedImage cached;
    if (get_l1(path, target_space, upstream_revision, cached)) {
        return cached;
    }

    DecodedImage decoded = load_image_file(path, target_space);
    put_l1(path, target_space, upstream_revision, decoded);
    return decoded;
}

void MultiLevelCache::put_l2(const std::string& source_key,
                             int32_t width,
                             int32_t height,
                             uint64_t upstream_analysis_rev,
                             const FaceAnalysisResult& result) {
    const std::string key = make_l2_key(source_key, width, height, upstream_analysis_rev);
    const size_t bytes = compute_l2_bytes(result);

    std::lock_guard<std::mutex> lock(mutex_);

    auto existing = l2_map_.find(key);
    if (existing != l2_map_.end()) {
        auto it = existing->second;
        stats_.l2_bytes = (stats_.l2_bytes >= it->bytes) ? (stats_.l2_bytes - it->bytes) : 0;
        l2_lru_.erase(it);
        l2_map_.erase(existing);
    }

    if (bytes > cfg_.max_l2_bytes) {
        while (!l2_lru_.empty()) {
            const L2Entry& victim = l2_lru_.back();
            stats_.l2_bytes = (stats_.l2_bytes >= victim.bytes) ? (stats_.l2_bytes - victim.bytes) : 0;
            l2_map_.erase(victim.key);
            l2_lru_.pop_back();
            ++stats_.l2_evictions;
        }
        return;
    }

    while (!l2_lru_.empty() && (stats_.l2_bytes + bytes) > cfg_.max_l2_bytes) {
        const L2Entry& victim = l2_lru_.back();
        stats_.l2_bytes = (stats_.l2_bytes >= victim.bytes) ? (stats_.l2_bytes - victim.bytes) : 0;
        l2_map_.erase(victim.key);
        l2_lru_.pop_back();
        ++stats_.l2_evictions;
    }

    L2Entry entry;
    entry.key = key;
    entry.source_key = source_key;
    entry.width = width;
    entry.height = height;
    entry.rev = upstream_analysis_rev;
    entry.result = result;
    entry.bytes = bytes;
    l2_lru_.push_front(std::move(entry));
    l2_map_[key] = l2_lru_.begin();
    stats_.l2_bytes += bytes;
}

bool MultiLevelCache::get_l2(const std::string& source_key,
                             int32_t width,
                             int32_t height,
                             uint64_t upstream_analysis_rev,
                             FaceAnalysisResult& out_result) {
    const std::string key = make_l2_key(source_key, width, height, upstream_analysis_rev);

    std::lock_guard<std::mutex> lock(mutex_);
    auto it = l2_map_.find(key);
    if (it == l2_map_.end()) {
        ++stats_.l2_misses;
        return false;
    }

    l2_lru_.splice(l2_lru_.begin(), l2_lru_, it->second);
    ++stats_.l2_hits;
    out_result = it->second->result;
    return true;
}

FaceAnalysisResult MultiLevelCache::analyze_or_get_l2(const std::string& source_key,
                                                      const ImageBuffer& linear_img,
                                                      uint64_t upstream_analysis_rev,
                                                      bool fallback_synthetic) {
    FaceAnalysisResult cached;
    if (get_l2(source_key, linear_img.width(), linear_img.height(), upstream_analysis_rev, cached)) {
        return cached;
    }

    FaceAnalysisResult res = FaceAnalyzer::analyze(linear_img, fallback_synthetic);
    put_l2(source_key, linear_img.width(), linear_img.height(), upstream_analysis_rev, res);
    return res;
}

uint64_t MultiLevelCache::current_analysis_revision(const std::string& source_key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = source_analysis_revs_.find(source_key);
    return it == source_analysis_revs_.end() ? 0 : it->second;
}

uint64_t MultiLevelCache::invalidate_upstream_dependency(const std::string& source_key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t new_rev = ++source_analysis_revs_[source_key];

    for (auto it = l2_lru_.begin(); it != l2_lru_.end();) {
        if (it->source_key == source_key) {
            stats_.l2_bytes = (stats_.l2_bytes >= it->bytes) ? (stats_.l2_bytes - it->bytes) : 0;
            l2_map_.erase(it->key);
            it = l2_lru_.erase(it);
            ++stats_.l2_invalidations;
        } else {
            ++it;
        }
    }

    return new_rev;
}

void MultiLevelCache::put_l3(const L3Key& key, ConstImagePtr image) {
    const std::string l3_key = make_l3_key(key);
    const std::string slot_key = make_l3_slot_key(key);
    const size_t bytes = image ? image->byte_size() : 0;

    std::lock_guard<std::mutex> lock(mutex_);

    auto erase_victim_from_slot = [&](const std::string& victim_key) {
        for (auto sit = l3_slot_latest_key_.begin(); sit != l3_slot_latest_key_.end();) {
            if (sit->second == victim_key) {
                sit = l3_slot_latest_key_.erase(sit);
            } else {
                ++sit;
            }
        }
    };

    auto existing = l3_map_.find(l3_key);
    if (existing != l3_map_.end()) {
        auto it = existing->second;
        stats_.l3_bytes = (stats_.l3_bytes >= it->bytes) ? (stats_.l3_bytes - it->bytes) : 0;
        l3_lru_.erase(it);
        l3_map_.erase(existing);
    }

    if (bytes > cfg_.max_l3_bytes) {
        while (!l3_lru_.empty()) {
            const L3Entry& victim = l3_lru_.back();
            stats_.l3_bytes = (stats_.l3_bytes >= victim.bytes) ? (stats_.l3_bytes - victim.bytes) : 0;
            erase_victim_from_slot(victim.key);
            l3_map_.erase(victim.key);
            l3_lru_.pop_back();
            ++stats_.l3_evictions;
        }
        return;
    }

    while (!l3_lru_.empty() && (stats_.l3_bytes + bytes) > cfg_.max_l3_bytes) {
        const L3Entry& victim = l3_lru_.back();
        stats_.l3_bytes = (stats_.l3_bytes >= victim.bytes) ? (stats_.l3_bytes - victim.bytes) : 0;
        erase_victim_from_slot(victim.key);
        l3_map_.erase(victim.key);
        l3_lru_.pop_back();
        ++stats_.l3_evictions;
    }

    L3Entry entry;
    entry.key = l3_key;
    entry.source_key = key.source_key;
    entry.upstream_rev = key.upstream_revision;
    entry.image = std::move(image);
    entry.bytes = bytes;
    l3_lru_.push_front(std::move(entry));
    l3_map_[l3_key] = l3_lru_.begin();
    stats_.l3_bytes += bytes;

    auto slot_it = l3_slot_latest_key_.find(slot_key);
    if (slot_it == l3_slot_latest_key_.end()) {
        l3_slot_latest_key_[slot_key] = l3_key;
    } else {
        auto prev_it = l3_map_.find(slot_it->second);
        if (prev_it == l3_map_.end() || key.upstream_revision >= prev_it->second->upstream_rev) {
            slot_it->second = l3_key;
        }
    }
}

bool MultiLevelCache::get_l3(const L3Key& key, ConstImagePtr& out_image) {
    const std::string l3_key = make_l3_key(key);
    const std::string slot_key = make_l3_slot_key(key);

    std::lock_guard<std::mutex> lock(mutex_);

    const auto rev_it = source_analysis_revs_.find(key.source_key);
    const uint64_t current_rev = (rev_it == source_analysis_revs_.end()) ? 0 : rev_it->second;

    if (key.upstream_revision < current_rev) {
        ++stats_.l3_misses;
        ++stats_.l3_stale_rejects;
        return false;
    }

    auto slot_it = l3_slot_latest_key_.find(slot_key);
    if (slot_it != l3_slot_latest_key_.end()) {
        auto latest_it = l3_map_.find(slot_it->second);
        if (latest_it != l3_map_.end() && latest_it->second->upstream_rev > key.upstream_revision) {
            ++stats_.l3_misses;
            ++stats_.l3_stale_rejects;
            return false;
        }
    }

    auto it = l3_map_.find(l3_key);
    if (it != l3_map_.end()) {
        l3_lru_.splice(l3_lru_.begin(), l3_lru_, it->second);
        ++stats_.l3_hits;
        out_image = it->second->image;
        return true;
    }

    ++stats_.l3_misses;
    if (slot_it != l3_slot_latest_key_.end()) {
        auto prev_it = l3_map_.find(slot_it->second);
        if (prev_it != l3_map_.end() && prev_it->second->upstream_rev != key.upstream_revision) {
            ++stats_.l3_stale_rejects;
        }
    }
    return false;
}

void MultiLevelCache::invalidate_source(const std::string& source_key) {
    std::lock_guard<std::mutex> lock(mutex_);

    for (auto it = l1_lru_.begin(); it != l1_lru_.end();) {
        if (it->source_key == source_key) {
            stats_.l1_bytes = (stats_.l1_bytes >= it->bytes) ? (stats_.l1_bytes - it->bytes) : 0;
            l1_map_.erase(it->key);
            it = l1_lru_.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = l2_lru_.begin(); it != l2_lru_.end();) {
        if (it->source_key == source_key) {
            stats_.l2_bytes = (stats_.l2_bytes >= it->bytes) ? (stats_.l2_bytes - it->bytes) : 0;
            l2_map_.erase(it->key);
            it = l2_lru_.erase(it);
            ++stats_.l2_invalidations;
        } else {
            ++it;
        }
    }

    for (auto it = l3_lru_.begin(); it != l3_lru_.end();) {
        if (it->source_key == source_key) {
            stats_.l3_bytes = (stats_.l3_bytes >= it->bytes) ? (stats_.l3_bytes - it->bytes) : 0;
            for (auto sit = l3_slot_latest_key_.begin(); sit != l3_slot_latest_key_.end();) {
                if (sit->second == it->key) {
                    sit = l3_slot_latest_key_.erase(sit);
                } else {
                    ++sit;
                }
            }
            l3_map_.erase(it->key);
            it = l3_lru_.erase(it);
        } else {
            ++it;
        }
    }

    source_analysis_revs_.erase(source_key);
}

void MultiLevelCache::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    l1_lru_.clear();
    l1_map_.clear();
    l2_lru_.clear();
    l2_map_.clear();
    l3_lru_.clear();
    l3_map_.clear();
    l3_slot_latest_key_.clear();
    source_analysis_revs_.clear();
    stats_.l1_bytes = 0;
    stats_.l2_bytes = 0;
    stats_.l3_bytes = 0;
}

MultiLevelCacheStats MultiLevelCache::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

}  // namespace portraitflow
