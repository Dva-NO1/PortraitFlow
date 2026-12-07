#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace portraitflow {

enum class BackendType {
    CPU = 0,
    OpenCL = 1,
    Vulkan = 2
};

inline const char* backend_type_name(BackendType type) {
    switch (type) {
        case BackendType::CPU: return "CPU";
        case BackendType::OpenCL: return "OpenCL";
        case BackendType::Vulkan: return "Vulkan";
    }
    return "Unknown";
}

enum class ExecutionMode {
    Auto = 0,
    CPU = 1,
    GPU = 2,
    Hybrid = 3
};

inline const char* execution_mode_name(ExecutionMode m) {
    switch (m) {
        case ExecutionMode::Auto: return "Auto";
        case ExecutionMode::CPU: return "CPU";
        case ExecutionMode::GPU: return "GPU";
        case ExecutionMode::Hybrid: return "Hybrid";
    }
    return "Unknown";
}

enum class PixelFormat {
    RGBA32F = 0
};

enum class ColorSpace {
    LinearSRGB = 0,
    SRGB = 1,
    DisplayP3 = 2
};

inline const char* color_space_name(ColorSpace cs) {
    switch (cs) {
        case ColorSpace::LinearSRGB: return "LinearSRGB";
        case ColorSpace::SRGB: return "sRGB";
        case ColorSpace::DisplayP3: return "DisplayP3";
    }
    return "Unknown";
}

struct LandmarkPoint {
    float x = 0.0f;  // Normalized [0, 1] image width coordinate
    float y = 0.0f;  // Normalized [0, 1] image height coordinate
};

struct FaceBox {
    float x = 0.0f;       // Normalized [0, 1]
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float confidence = 0.0f;
};

struct PortraitLandmarks {
    bool valid = false;
    bool detected_by_model = false;
    FaceBox face;
    LandmarkPoint left_eye;
    LandmarkPoint right_eye;
    LandmarkPoint nose_tip;
    LandmarkPoint mouth_left;
    LandmarkPoint mouth_right;
    std::vector<LandmarkPoint> jaw_contour;
    LandmarkPoint body_left_shoulder;
    LandmarkPoint body_right_shoulder;
    LandmarkPoint body_left_waist;
    LandmarkPoint body_right_waist;
    LandmarkPoint body_left_hip;
    LandmarkPoint body_right_hip;
};

struct WarpControlPoint {
    float src_x = 0.0f;   // Normalized [0, 1]
    float src_y = 0.0f;
    float dst_x = 0.0f;
    float dst_y = 0.0f;
    float radius = 0.1f;  // Normalized influence radius
    float weight = 1.0f;
};

struct Rect {
    int32_t x = 0;
    int32_t y = 0;
    int32_t width = 0;
    int32_t height = 0;

    bool empty() const { return width <= 0 || height <= 0; }
    int32_t right() const { return x + width; }
    int32_t bottom() const { return y + height; }

    bool operator==(const Rect& other) const {
        return x == other.x && y == other.y && width == other.width && height == other.height;
    }
    bool operator!=(const Rect& other) const { return !(*this == other); }

    Rect clamped(int32_t max_w, int32_t max_h) const {
        int32_t x0 = std::max<int32_t>(0, std::min(x, max_w));
        int32_t y0 = std::max<int32_t>(0, std::min(y, max_h));
        int32_t x1 = std::max<int32_t>(x0, std::min(x + width, max_w));
        int32_t y1 = std::max<int32_t>(y0, std::min(y + height, max_h));
        return Rect{x0, y0, x1 - x0, y1 - y0};
    }

    Rect expanded(int32_t halo, int32_t max_w, int32_t max_h) const {
        int32_t x0 = std::max<int32_t>(0, x - halo);
        int32_t y0 = std::max<int32_t>(0, y - halo);
        int32_t x1 = std::min<int32_t>(max_w, x + width + halo);
        int32_t y1 = std::min<int32_t>(max_h, y + height + halo);
        return Rect{x0, y0, std::max<int32_t>(0, x1 - x0), std::max<int32_t>(0, y1 - y0)};
    }
};

using NodeId = uint64_t;
constexpr NodeId kInvalidNodeId = 0;

struct PortRef {
    NodeId node = kInvalidNodeId;
    std::string port;

    bool valid() const { return node != kInvalidNodeId && !port.empty(); }
    bool operator==(const PortRef& other) const { return node == other.node && port == other.port; }
};

using ParamValue = std::variant<float, int32_t, bool, std::string>;
using ParamMap = std::unordered_map<std::string, ParamValue>;

inline bool param_value_equal(const ParamValue& a, const ParamValue& b) {
    if (a.index() != b.index()) return false;
    if (std::holds_alternative<float>(a)) {
        return std::fabs(std::get<float>(a) - std::get<float>(b)) <= 1e-7f;
    }
    return a == b;
}

inline float get_param_float(const ParamMap& params, const std::string& key, float fallback) {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (auto* v = std::get_if<float>(&it->second)) return *v;
    if (auto* v = std::get_if<int32_t>(&it->second)) return static_cast<float>(*v);
    return fallback;
}

inline int32_t get_param_int(const ParamMap& params, const std::string& key, int32_t fallback) {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (auto* v = std::get_if<int32_t>(&it->second)) return *v;
    if (auto* v = std::get_if<float>(&it->second)) return static_cast<int32_t>(*v);
    return fallback;
}

inline bool get_param_bool(const ParamMap& params, const std::string& key, bool fallback) {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (auto* v = std::get_if<bool>(&it->second)) return *v;
    return fallback;
}

inline std::string get_param_string(const ParamMap& params, const std::string& key, const std::string& fallback) {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (auto* v = std::get_if<std::string>(&it->second)) return *v;
    return fallback;
}

struct MemoryStats {
    uint64_t total_allocations = 0;
    uint64_t pool_hits = 0;
    uint64_t pool_misses = 0;
    uint64_t peak_bytes = 0;
    uint64_t current_bytes = 0;
    uint64_t in_use_buffers = 0;
};

struct TransferStats {
    uint64_t h2d_transfers = 0;
    uint64_t d2h_transfers = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
};

struct PhaseTimingStats {
    double h2d_ms = 0.0;             // Host-to-device upload wall time
    double compute_ms = 0.0;         // Operator compute/dispatch time (excluding composite & transfers)
    double composite_ms = 0.0;       // Final merge/composite node time
    double d2h_ms = 0.0;             // Device-to-host readback wall time
    double sync_wait_ms = 0.0;       // Explicit device synchronization wait (clFinish / vkWait)
    double graph_overhead_ms = 0.0;  // DAG scheduling, ROI/halo propagation, cache checks
    double gpu_kernel_ms = 0.0;      // Device-side hardware kernel duration (if supported by backend)
    bool has_gpu_kernel_timing = false;
};

struct HybridStats {
    ExecutionMode requested_mode = ExecutionMode::Auto;
    ExecutionMode effective_mode = ExecutionMode::Auto;
    bool used_fallback = false;
    std::string fallback_reason;
    uint32_t total_tiles = 0;
    uint32_t cpu_tiles = 0;
    uint32_t gpu_tiles = 0;
    uint32_t work_queue_pops = 0;
    double predicted_single_ms = 0.0;
    double predicted_hybrid_ms = 0.0;
    double predicted_benefit_ms = 0.0;
    double threshold_ms = 0.0;
    double cpu_worker_ms = 0.0;
    double gpu_worker_ms = 0.0;
    double coord_sync_ms = 0.0;
};

struct ExecutionStats {
    double total_ms = 0.0;
    uint32_t nodes_total = 0;
    uint32_t nodes_executed = 0;
    uint32_t nodes_cached = 0;
    uint32_t nodes_bypassed = 0;
    uint32_t fused_passes = 0;
    uint32_t nodes_fused = 0;
    std::vector<NodeId> executed_nodes;
    std::unordered_map<NodeId, double> node_ms;
    MemoryStats host_memory;
    MemoryStats device_memory;
    TransferStats transfers;
    PhaseTimingStats phases;
    HybridStats hybrid;
};

}  // namespace portraitflow
