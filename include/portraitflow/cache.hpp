#pragma once

#include "portraitflow/face_analysis.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/types.hpp"

#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

namespace portraitflow {

// Computes a deterministic fingerprint over all effects/parameters & topology in a session.
uint64_t compute_session_fingerprint(const PortraitSession& session, const std::string& extra_tag = "");

// Spec 4.3 classifier: true if changing/inserting this effect upstream alters pixel luminance,
// chroma baseline, or geometry in ways that invalidate downstream skin segmentation or landmarks.
bool effect_invalidates_face_analysis(EffectKind kind);

struct MultiLevelCacheStats {
    uint64_t l1_hits = 0;
    uint64_t l1_misses = 0;
    uint64_t l1_evictions = 0;
    uint64_t l1_bytes = 0;

    uint64_t l2_hits = 0;
    uint64_t l2_misses = 0;
    uint64_t l2_evictions = 0;
    uint64_t l2_invalidations = 0;
    uint64_t l2_bytes = 0;

    uint64_t l3_hits = 0;
    uint64_t l3_misses = 0;
    uint64_t l3_evictions = 0;
    uint64_t l3_stale_rejects = 0;
    uint64_t l3_bytes = 0;
};

struct MultiLevelCacheConfig {
    size_t max_l1_bytes = 512ULL * 1024ULL * 1024ULL;  // Decoded images
    size_t max_l2_bytes = 128ULL * 1024ULL * 1024ULL;  // Face analysis + semantic masks
    size_t max_l3_bytes = 512ULL * 1024ULL * 1024ULL;  // Rendered tier / node outputs
};

class MultiLevelCache {
public:
    explicit MultiLevelCache(MultiLevelCacheConfig cfg = {});

    // === L1: Decoded source images (keyed by source_key + target ColorSpace + upstream_rev) ===
    void put_l1(const std::string& source_key,
                ColorSpace color_space,
                uint64_t upstream_revision,
                const DecodedImage& decoded);

    bool get_l1(const std::string& source_key,
                ColorSpace color_space,
                uint64_t upstream_revision,
                DecodedImage& out_decoded);

    // Helper: fetch from L1 or decode from disk and populate L1 under color_space conversion.
    DecodedImage load_or_get_l1(const std::string& path,
                                ColorSpace target_space = ColorSpace::LinearSRGB,
                                uint64_t upstream_revision = 0);

    // === L2: Face landmarks + semantic masks (keyed by source_key + dims + upstream_analysis_rev) ===
    void put_l2(const std::string& source_key,
                int32_t width,
                int32_t height,
                uint64_t upstream_analysis_rev,
                const FaceAnalysisResult& result);

    bool get_l2(const std::string& source_key,
                int32_t width,
                int32_t height,
                uint64_t upstream_analysis_rev,
                FaceAnalysisResult& out_result);

    FaceAnalysisResult analyze_or_get_l2(const std::string& source_key,
                                         const ImageBuffer& linear_img,
                                         uint64_t upstream_analysis_rev,
                                         bool fallback_synthetic = true);

    // === Spec 4.3 Upstream Dependency Versioning ===
    // Modifying upstream exposure/tone/geometry bumps the analysis revision for source_key,
    // preventing stale L2 skin masks & L3 renders from being falsely reused.
    uint64_t current_analysis_revision(const std::string& source_key) const;
    uint64_t invalidate_upstream_dependency(const std::string& source_key);

    // === L3: Rendered outputs keyed strictly by (source, upstream_rev, graph_fingerprint, backend, tier, cs) ===
    struct L3Key {
        std::string source_key;
        uint64_t upstream_revision = 0;
        uint64_t graph_fingerprint = 0;
        BackendType backend_type = BackendType::CPU;
        int32_t width = 0;
        int32_t height = 0;
        Rect roi{};
        ColorSpace output_color_space = ColorSpace::LinearSRGB;
        bool fusion_enabled = false;
    };

    void put_l3(const L3Key& key, ConstImagePtr image);
    bool get_l3(const L3Key& key, ConstImagePtr& out_image);

    // Explicitly invalidate all L1/L2/L3 entries belonging to source_key.
    void invalidate_source(const std::string& source_key);
    void clear();
    MultiLevelCacheStats stats() const;

private:
    static std::string make_l1_key(const std::string& src, ColorSpace cs, uint64_t rev);
    static std::string make_l2_key(const std::string& src, int32_t w, int32_t h, uint64_t rev);
    static std::string make_l3_key(const L3Key& k);

    MultiLevelCacheConfig cfg_;
    mutable std::mutex mutex_;
    MultiLevelCacheStats stats_;

    std::unordered_map<std::string, uint64_t> source_analysis_revs_;

    struct L1Entry {
        std::string key;
        std::string source_key;
        DecodedImage decoded;
        size_t bytes = 0;
    };
    std::list<L1Entry> l1_lru_;
    std::unordered_map<std::string, std::list<L1Entry>::iterator> l1_map_;

    struct L2Entry {
        std::string key;
        std::string source_key;
        int32_t width = 0;
        int32_t height = 0;
        uint64_t rev = 0;
        FaceAnalysisResult result;
        size_t bytes = 0;
    };
    std::list<L2Entry> l2_lru_;
    std::unordered_map<std::string, std::list<L2Entry>::iterator> l2_map_;

    struct L3Entry {
        std::string key;
        std::string source_key;
        uint64_t upstream_rev = 0;
        ConstImagePtr image;
        size_t bytes = 0;
    };
    std::list<L3Entry> l3_lru_;
    std::unordered_map<std::string, std::list<L3Entry>::iterator> l3_map_;
    std::unordered_map<std::string, std::string> l3_slot_latest_key_;
};

}  // namespace portraitflow
