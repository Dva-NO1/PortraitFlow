#pragma once

#include "portraitflow/backend.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/types.hpp"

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
    int32_t tile_size = 256;       // 0 = single full-frame pass
    Rect roi{};                    // empty = full image
    float resolution_scale = 1.0f; // 1.0 for full resolution, <1.0 for preview tier
    bool ensure_host_output = true;
    bool force_full_recompute = false;
    bool enable_fusion = false;    // True fuses contiguous pixel-wise ops into 1 pass
};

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

private:
    struct CacheEntry {
        std::unordered_map<std::string, ConstImagePtr> outputs;
        BackendType backend_type = BackendType::CPU;
        Rect roi{};
        float resolution_scale = 1.0f;
        bool valid = false;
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
};

}  // namespace portraitflow
