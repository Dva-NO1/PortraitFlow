#pragma once

#include "portraitflow/backend.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/types.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace portraitflow {

struct NodeExecutionContext {
    ComputeBackend& backend;
    HostBufferPool& host_pool;
    int32_t tile_size = 256;
    Rect roi{};
    float resolution_scale = 1.0f;  // preview_width / full_width for resolution-consistent radii
    const std::unordered_map<std::string, ConstImagePtr>& inputs;
    std::unordered_map<std::string, ConstImagePtr>& outputs;

    ImagePtr allocate_output(int32_t width, int32_t height) const {
        bool device_only = (backend.type() != BackendType::CPU);
        return backend.create_buffer(width, height, host_pool, device_only);
    }

    ConstImagePtr get_input(const std::string& port) const {
        auto it = inputs.find(port);
        return it == inputs.end() ? nullptr : it->second;
    }
};

class Node {
public:
    Node(std::string name, std::string type_name)
        : name_(std::move(name)), type_name_(std::move(type_name)) {}
    virtual ~Node() = default;

    NodeId id() const { return id_; }
    const std::string& name() const { return name_; }
    const std::string& type_name() const { return type_name_; }

    bool is_enabled() const { return enabled_; }
    const ParamMap& params() const { return params_; }
    uint64_t execution_count() const { return execution_count_; }
    void reset_execution_count() { execution_count_ = 0; }

    virtual std::vector<std::string> input_ports() const = 0;
    virtual std::vector<std::string> output_ports() const = 0;

    // Halo radius (at scale=1.0) required by this node for seamless ROI/tile expansion.
    virtual int32_t halo_radius(float resolution_scale) const {
        (void)resolution_scale;
        return 0;
    }

    // Image-dimension-aware halo radius (used by geometry warps with normalized displacements).
    virtual int32_t halo_radius_for_size(int32_t width, int32_t height, float resolution_scale) const {
        (void)width;
        (void)height;
        return halo_radius(resolution_scale);
    }

    // Marks merge/composite nodes so P0 segmented profiling tracks composite latency separately.
    virtual bool is_composite_node() const { return false; }

    // Operator fusion classification helpers (used when ExecuteOptions::enable_fusion == true).
    virtual bool is_fusible_freq_op() const { return false; }
    virtual bool is_fusible_color_op() const { return false; }

    virtual void execute(const NodeExecutionContext& ctx) = 0;

    // Optional bypass behavior when enabled_ == false. Default forwards matching input ports to outputs.
    virtual void bypass(const NodeExecutionContext& ctx) const;

protected:
    friend class ComputeGraph;
    friend class HybridExecutor;

    void set_id(NodeId id) { id_ = id; }
    bool set_enabled_internal(bool enabled) {
        if (enabled_ == enabled) return false;
        enabled_ = enabled;
        return true;
    }
    bool set_param_internal(const std::string& key, ParamValue value) {
        auto it = params_.find(key);
        if (it != params_.end() && param_value_equal(it->second, value)) {
            return false;
        }
        params_[key] = std::move(value);
        return true;
    }
    void increment_execution_count() { ++execution_count_; }

    NodeId id_ = kInvalidNodeId;
    std::string name_;
    std::string type_name_;
    bool enabled_ = true;
    ParamMap params_;
    uint64_t execution_count_ = 0;
};

struct Edge {
    NodeId src_node = kInvalidNodeId;
    std::string src_port;
    NodeId dst_node = kInvalidNodeId;
    std::string dst_port;
};

struct ExecuteOptions {
    static constexpr float kDefaultHybridMinBenefitMs = 1.5f;

    int32_t tile_size = 256;       // 0 = single full-frame pass
    Rect roi{};                    // empty = full image
    float resolution_scale = 1.0f; // 1.0 for full resolution, <1.0 for preview tier
    bool ensure_host_output = true;
    bool force_full_recompute = false;
    bool enable_fusion = false;    // True fuses contiguous pixel-wise ops into 1 pass
    ExecutionMode execution_mode = ExecutionMode::Auto;
    float hybrid_min_benefit_ms = 0.0f;  // 0=default(1.5ms), <0=forced(0ms), >0=explicit ms
};

inline float resolve_hybrid_threshold_ms(float hybrid_min_benefit_ms) {
    if (std::isnan(hybrid_min_benefit_ms) || hybrid_min_benefit_ms == 0.0f) {
        return ExecuteOptions::kDefaultHybridMinBenefitMs;
    }
    if (hybrid_min_benefit_ms < 0.0f) {
        return 0.0f;
    }
    return hybrid_min_benefit_ms;
}

struct HybridWorkloadEstimate {
    int32_t image_width = 0;
    int32_t image_height = 0;
    Rect target_roi{};
    size_t tile_count = 0;
    int32_t tile_size = 256;
    float resolution_scale = 1.0f;
    bool ensure_host_output = true;
    bool enable_fusion = false;
    float hybrid_min_benefit_ms = 0.0f;
    bool gpu_available = false;
    BackendType gpu_backend_type = BackendType::Vulkan;
    uint32_t cpu_threads = 0;
    bool has_unsupported_custom_node = false;
    bool needs_source_h2d = false;
    size_t h2d_bytes = 0;
    size_t boundary_d2h_bytes = 0;
    uint32_t boundary_sync_count = 0;
    int32_t max_chain_halo = 0;
    uint32_t freq_split_count = 0;
    uint32_t skin_smooth_count = 0;
    uint32_t freq_pixel_passes = 0;
    uint32_t freq_merge_count = 0;
    uint32_t color_passes = 0;
    uint32_t geometry_warp_count = 0;
    uint32_t total_unfused_ops = 0;
    uint32_t fused_saved_launches = 0;
};

struct HybridCostPrediction {
    double predicted_cpu_only_ms = 0.0;
    double predicted_gpu_only_ms = 0.0;
    double predicted_single_ms = 0.0;
    double predicted_hybrid_ms = 0.0;
    double predicted_benefit_ms = 0.0;
    double threshold_ms = 0.0;
    double predicted_cpu_tile_ms = 0.0;
    double predicted_gpu_tile_ms = 0.0;
    double predicted_gpu_h2d_ms = 0.0;
    double predicted_gpu_d2h_ms = 0.0;
    bool use_hybrid = false;
    ExecutionMode recommended_mode = ExecutionMode::CPU;
    bool used_fallback = false;
    std::string fallback_reason;
};

class HybridCostModel {
public:
    HybridCostModel();

    HybridCostPrediction evaluate(const HybridWorkloadEstimate& workload) const;

    double baseline_compute_ms(BackendType backend,
                               const HybridWorkloadEstimate& workload,
                               double output_mp) const;

    void observe_execution(BackendType backend,
                           double output_mp,
                           double pure_compute_ms,
                           double baseline_compute_ms,
                           double h2d_mb,
                           double h2d_ms,
                           double d2h_mb,
                           double d2h_ms);

    void observe_tile_rate(BackendType backend,
                           double tile_mp,
                           double baseline_compute_ms,
                           double actual_compute_ms);

    void reset();

    double compute_scale(BackendType backend) const;
    double h2d_scale(BackendType backend) const;
    double d2h_scale(BackendType backend) const;
    uint64_t observation_count(BackendType backend) const;

private:
    static size_t backend_index(BackendType backend);

    std::array<double, 3> compute_scale_{1.0, 1.0, 1.0};
    std::array<double, 3> h2d_scale_{1.0, 1.0, 1.0};
    std::array<double, 3> d2h_scale_{1.0, 1.0, 1.0};
    std::array<uint64_t, 3> compute_obs_{0, 0, 0};
    std::array<uint64_t, 3> h2d_obs_{0, 0, 0};
    std::array<uint64_t, 3> d2h_obs_{0, 0, 0};
};

class HybridExecutor;

class ComputeGraph {
public:
    ComputeGraph() = default;

    NodeId add_node(std::shared_ptr<Node> node);
    bool remove_node(NodeId id);
    std::shared_ptr<Node> get_node(NodeId id) const;
    std::vector<NodeId> node_ids() const;
    size_t node_count() const { return nodes_.size(); }

    // Connects src_node:src_port -> dst_node:dst_port. Rejects cycles and invalid nodes/ports.
    bool connect(NodeId src_node, const std::string& src_port,
                 NodeId dst_node, const std::string& dst_port);
    bool disconnect(NodeId dst_node, const std::string& dst_port);
    std::vector<Edge> edges() const;

    // Parameter and state mutation with fine-grained downstream cache invalidation.
    bool set_param(NodeId id, const std::string& key, ParamValue value);
    bool set_enabled(NodeId id, bool enabled);
    void invalidate_node(NodeId id);
    void invalidate_all();

    bool is_dirty(NodeId id) const;
    std::vector<NodeId> topological_order() const;
    std::vector<NodeId> required_subgraph(NodeId target_node) const;

    void clear_cache();
    ConstImagePtr cached_output(NodeId id, const std::string& port) const;

    ConstImagePtr execute(NodeId output_node,
                          const std::string& output_port,
                          ComputeBackend& backend,
                          HostBufferPool& host_pool,
                          const ExecuteOptions& opts = {},
                          ExecutionStats* out_stats = nullptr);

    ConstImagePtr execute_hybrid(NodeId output_node,
                                 const std::string& output_port,
                                 ComputeBackend& cpu_backend,
                                 ComputeBackend* gpu_backend,
                                 HostBufferPool& host_pool,
                                 const ExecuteOptions& opts = {},
                                 ExecutionStats* out_stats = nullptr);

    const HybridCostModel& cost_model() const { return cost_model_; }
    HybridCostModel& cost_model() { return cost_model_; }

private:
    friend class HybridExecutor;

    struct CacheEntry {
        std::unordered_map<std::string, ConstImagePtr> outputs;
        BackendType backend_type = BackendType::CPU;
        Rect roi{};
        float resolution_scale = 1.0f;
        bool valid = false;

        // Hybrid CPU+GPU per-node dual-buffer residency tracking.
        bool is_hybrid = false;
        BackendType hybrid_gpu_backend_type = BackendType::CPU;
        std::unordered_map<std::string, ConstImagePtr> cpu_outputs;
        std::unordered_map<std::string, ConstImagePtr> gpu_outputs;
        std::vector<Rect> cpu_rects;
        std::vector<Rect> gpu_rects;
        Rect host_valid_roi{};
        Rect gpu_valid_roi{};

        void reset() {
            outputs.clear();
            cpu_outputs.clear();
            gpu_outputs.clear();
            cpu_rects.clear();
            gpu_rects.clear();
            roi = Rect{};
            host_valid_roi = Rect{};
            gpu_valid_roi = Rect{};
            is_hybrid = false;
            valid = false;
        }
    };

    bool would_create_cycle(NodeId src_node, NodeId dst_node) const;
    void propagate_dirty(NodeId start_node);

    NodeId next_id_ = 1;
    std::unordered_map<NodeId, std::shared_ptr<Node>> nodes_;
    // dst_node -> (dst_port -> PortRef(src_node, src_port))
    std::unordered_map<NodeId, std::unordered_map<std::string, PortRef>> incoming_;
    // src_node -> set of downstream dst_nodes
    std::unordered_map<NodeId, std::unordered_set<NodeId>> outgoing_;

    std::unordered_set<NodeId> dirty_nodes_;
    std::unordered_map<NodeId, CacheEntry> cache_;
    HybridCostModel cost_model_;
};

}  // namespace portraitflow
