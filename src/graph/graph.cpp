#include "portraitflow/graph.hpp"
#include "portraitflow/operators.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <queue>
#include <stack>

namespace portraitflow {

namespace {

bool has_port(const std::vector<std::string>& ports, const std::string& target) {
    return std::find(ports.begin(), ports.end(), target) != ports.end();
}

Rect bounding_union(const Rect& a, const Rect& b) {
    if (a.empty()) {
        return b;
    }
    if (b.empty()) {
        return a;
    }
    const int32_t x0 = std::min(a.x, b.x);
    const int32_t y0 = std::min(a.y, b.y);
    const int32_t x1 = std::max(a.right(), b.right());
    const int32_t y1 = std::max(a.bottom(), b.bottom());
    return Rect{x0, y0, x1 - x0, y1 - y0};
}

bool rect_contains(const Rect& outer, const Rect& inner) {
    if (inner.empty()) {
        return true;
    }
    if (outer.empty()) {
        return false;
    }
    return inner.x >= outer.x &&
           inner.y >= outer.y &&
           inner.right() <= outer.right() &&
           inner.bottom() <= outer.bottom();
}

}  // namespace

void Node::bypass(const NodeExecutionContext& ctx) const {
    const auto out_ports = output_ports();
    for (const auto& port : out_ports) {
        auto it = ctx.inputs.find(port);
        if (it != ctx.inputs.end() && it->second != nullptr) {
            ctx.outputs[port] = it->second;
        }
    }
    if (ctx.outputs.empty() && ctx.inputs.size() == 1 && out_ports.size() == 1) {
        ctx.outputs[out_ports.front()] = ctx.inputs.begin()->second;
    }
}

NodeId ComputeGraph::add_node(std::shared_ptr<Node> node) {
    if (!node) {
        return kInvalidNodeId;
    }
    const NodeId id = next_id_++;
    node->set_id(id);
    nodes_[id] = std::move(node);
    dirty_nodes_.insert(id);
    return id;
}

bool ComputeGraph::remove_node(NodeId id) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return false;
    }

    // Detach incoming edges from upstream sources.
    auto inc_it = incoming_.find(id);
    if (inc_it != incoming_.end()) {
        for (const auto& binding : inc_it->second) {
            auto out_it = outgoing_.find(binding.second.node);
            if (out_it != outgoing_.end()) {
                out_it->second.erase(id);
            }
        }
        incoming_.erase(inc_it);
    }

    // Detach outgoing edges and mark downstream nodes dirty.
    std::vector<NodeId> downstream;
    auto out_it = outgoing_.find(id);
    if (out_it != outgoing_.end()) {
        downstream.assign(out_it->second.begin(), out_it->second.end());
        outgoing_.erase(out_it);
    }

    for (NodeId dst : downstream) {
        auto dst_inc = incoming_.find(dst);
        if (dst_inc != incoming_.end()) {
            for (auto port_it = dst_inc->second.begin(); port_it != dst_inc->second.end();) {
                if (port_it->second.node == id) {
                    port_it = dst_inc->second.erase(port_it);
                } else {
                    ++port_it;
                }
            }
        }
        propagate_dirty(dst);
    }

    dirty_nodes_.erase(id);
    cache_.erase(id);
    nodes_.erase(it);
    return true;
}

std::shared_ptr<Node> ComputeGraph::get_node(NodeId id) const {
    auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : it->second;
}

bool ComputeGraph::would_create_cycle(NodeId src_node, NodeId dst_node) const {
    if (src_node == dst_node) {
        return true;
    }
    // Adding src -> dst forms a cycle iff src is reachable from dst.
    std::unordered_set<NodeId> visited;
    std::stack<NodeId> work;
    work.push(dst_node);
    visited.insert(dst_node);

    while (!work.empty()) {
        const NodeId curr = work.top();
        work.pop();
        auto out_it = outgoing_.find(curr);
        if (out_it == outgoing_.end()) {
            continue;
        }
        for (NodeId next : out_it->second) {
            if (next == src_node) {
                return true;
            }
            if (visited.insert(next).second) {
                work.push(next);
            }
        }
    }
    return false;
}

bool ComputeGraph::connect(NodeId src_node, const std::string& src_port,
                           NodeId dst_node, const std::string& dst_port) {
    if (src_node == kInvalidNodeId || dst_node == kInvalidNodeId || src_node == dst_node) {
        return false;
    }
    auto src_it = nodes_.find(src_node);
    auto dst_it = nodes_.find(dst_node);
    if (src_it == nodes_.end() || dst_it == nodes_.end()) {
        return false;
    }
    if (!has_port(src_it->second->output_ports(), src_port) ||
        !has_port(dst_it->second->input_ports(), dst_port)) {
        return false;
    }

    auto& dst_inputs = incoming_[dst_node];
    auto existing_it = dst_inputs.find(dst_port);
    if (existing_it != dst_inputs.end() &&
        existing_it->second.node == src_node &&
        existing_it->second.port == src_port) {
        return true;
    }

    if (would_create_cycle(src_node, dst_node)) {
        return false;
    }

    // Replace previous binding on dst_node:dst_port if present.
    if (existing_it != dst_inputs.end()) {
        const NodeId old_src = existing_it->second.node;
        existing_it->second = PortRef{src_node, src_port};

        bool still_connected_to_old = false;
        for (const auto& binding : dst_inputs) {
            if (binding.second.node == old_src) {
                still_connected_to_old = true;
                break;
            }
        }
        if (!still_connected_to_old) {
            auto old_out = outgoing_.find(old_src);
            if (old_out != outgoing_.end()) {
                old_out->second.erase(dst_node);
            }
        }
    } else {
        dst_inputs[dst_port] = PortRef{src_node, src_port};
    }

    outgoing_[src_node].insert(dst_node);
    propagate_dirty(dst_node);
    return true;
}

bool ComputeGraph::disconnect(NodeId dst_node, const std::string& dst_port) {
    auto inc_it = incoming_.find(dst_node);
    if (inc_it == incoming_.end()) {
        return false;
    }
    auto port_it = inc_it->second.find(dst_port);
    if (port_it == inc_it->second.end()) {
        return false;
    }

    const NodeId old_src = port_it->second.node;
    inc_it->second.erase(port_it);

    bool still_connected = false;
    for (const auto& binding : inc_it->second) {
        if (binding.second.node == old_src) {
            still_connected = true;
            break;
        }
    }
    if (!still_connected) {
        auto out_it = outgoing_.find(old_src);
        if (out_it != outgoing_.end()) {
            out_it->second.erase(dst_node);
        }
    }

    propagate_dirty(dst_node);
    return true;
}

std::vector<Edge> ComputeGraph::edges() const {
    std::vector<Edge> result;
    for (const auto& dst_entry : incoming_) {
        const NodeId dst_node = dst_entry.first;
        for (const auto& port_entry : dst_entry.second) {
            result.push_back(Edge{
                port_entry.second.node,
                port_entry.second.port,
                dst_node,
                port_entry.first
            });
        }
    }
    std::sort(result.begin(), result.end(), [](const Edge& a, const Edge& b) {
        if (a.src_node != b.src_node) return a.src_node < b.src_node;
        if (a.src_port != b.src_port) return a.src_port < b.src_port;
        if (a.dst_node != b.dst_node) return a.dst_node < b.dst_node;
        return a.dst_port < b.dst_port;
    });
    return result;
}

void ComputeGraph::propagate_dirty(NodeId start_node) {
    if (nodes_.find(start_node) == nodes_.end()) {
        return;
    }
    std::queue<NodeId> q;
    std::unordered_set<NodeId> visited;
    q.push(start_node);
    visited.insert(start_node);

    while (!q.empty()) {
        const NodeId curr = q.front();
        q.pop();
        dirty_nodes_.insert(curr);
        auto cache_it = cache_.find(curr);
        if (cache_it != cache_.end()) {
            cache_it->second.outputs.clear();
            cache_it->second.valid = false;
        }

        auto out_it = outgoing_.find(curr);
        if (out_it == outgoing_.end()) {
            continue;
        }
        for (NodeId next : out_it->second) {
            if (visited.insert(next).second) {
                q.push(next);
            }
        }
    }
}

bool ComputeGraph::set_param(NodeId id, const std::string& key, ParamValue value) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return false;
    }
    if (it->second->set_param_internal(key, std::move(value))) {
        propagate_dirty(id);
    }
    return true;
}

bool ComputeGraph::set_enabled(NodeId id, bool enabled) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return false;
    }
    if (it->second->set_enabled_internal(enabled)) {
        propagate_dirty(id);
    }
    return true;
}

void ComputeGraph::invalidate_node(NodeId id) {
    propagate_dirty(id);
}

void ComputeGraph::invalidate_all() {
    for (const auto& kv : nodes_) {
        dirty_nodes_.insert(kv.first);
    }
    for (auto& kv : cache_) {
        kv.second.outputs.clear();
        kv.second.valid = false;
    }
}

bool ComputeGraph::is_dirty(NodeId id) const {
    return dirty_nodes_.find(id) != dirty_nodes_.end();
}

std::vector<NodeId> ComputeGraph::topological_order() const {
    std::unordered_map<NodeId, size_t> in_degree;
    in_degree.reserve(nodes_.size());
    for (const auto& kv : nodes_) {
        in_degree[kv.first] = 0;
    }
    for (const auto& kv : outgoing_) {
        if (nodes_.find(kv.first) == nodes_.end()) {
            continue;
        }
        for (NodeId dst : kv.second) {
            auto deg_it = in_degree.find(dst);
            if (deg_it != in_degree.end()) {
                ++deg_it->second;
            }
        }
    }

    std::priority_queue<NodeId, std::vector<NodeId>, std::greater<NodeId>> ready;
    for (const auto& kv : in_degree) {
        if (kv.second == 0) {
            ready.push(kv.first);
        }
    }

    std::vector<NodeId> order;
    order.reserve(nodes_.size());
    while (!ready.empty()) {
        const NodeId u = ready.top();
        ready.pop();
        order.push_back(u);

        auto out_it = outgoing_.find(u);
        if (out_it == outgoing_.end()) {
            continue;
        }
        for (NodeId v : out_it->second) {
            auto deg_it = in_degree.find(v);
            if (deg_it != in_degree.end() && deg_it->second > 0) {
                --deg_it->second;
                if (deg_it->second == 0) {
                    ready.push(v);
                }
            }
        }
    }
    return order;
}

std::vector<NodeId> ComputeGraph::required_subgraph(NodeId target_node) const {
    if (nodes_.find(target_node) == nodes_.end()) {
        return {};
    }

    std::unordered_set<NodeId> needed;
    std::queue<NodeId> q;
    q.push(target_node);
    needed.insert(target_node);

    while (!q.empty()) {
        const NodeId curr = q.front();
        q.pop();
        auto inc_it = incoming_.find(curr);
        if (inc_it == incoming_.end()) {
            continue;
        }
        for (const auto& binding : inc_it->second) {
            const NodeId src = binding.second.node;
            if (nodes_.find(src) != nodes_.end() && needed.insert(src).second) {
                q.push(src);
            }
        }
    }

    const auto full_order = topological_order();
    std::vector<NodeId> result;
    result.reserve(needed.size());
    for (NodeId id : full_order) {
        if (needed.find(id) != needed.end()) {
            result.push_back(id);
        }
    }
    return result;
}

void ComputeGraph::clear_cache() {
    cache_.clear();
    for (const auto& kv : nodes_) {
        dirty_nodes_.insert(kv.first);
    }
}

ConstImagePtr ComputeGraph::cached_output(NodeId id, const std::string& port) const {
    auto it = cache_.find(id);
    if (it == cache_.end() || !it->second.valid) {
        return nullptr;
    }
    auto port_it = it->second.outputs.find(port);
    return port_it == it->second.outputs.end() ? nullptr : port_it->second;
}

ConstImagePtr ComputeGraph::execute(NodeId output_node,
                                    const std::string& output_port,
                                    ComputeBackend& backend,
                                    HostBufferPool& host_pool,
                                    const ExecuteOptions& opts,
                                    ExecutionStats* out_stats) {
    const auto t_start = std::chrono::steady_clock::now();
    const PhaseTimingStats start_bt = backend.timing_stats();
    ExecutionStats stats;

    const std::vector<NodeId> order = required_subgraph(output_node);
    stats.nodes_total = static_cast<uint32_t>(order.size());

    if (order.empty()) {
        if (out_stats != nullptr) {
            *out_stats = stats;
        }
        return nullptr;
    }

    // Determine source image dimensions for accurate reverse ROI + halo propagation.
    int32_t img_w = 0;
    int32_t img_h = 0;
    for (NodeId id : order) {
        const auto& node = nodes_.at(id);
        if (const auto* src_node = dynamic_cast<const SourceNode*>(node.get())) {
            if (auto src_img = src_node->image()) {
                img_w = src_img->width();
                img_h = src_img->height();
                break;
            }
        }
    }
    if (img_w <= 0 || img_h <= 0) {
        for (NodeId id : order) {
            auto c_it = cache_.find(id);
            if (c_it != cache_.end() && c_it->second.valid) {
                for (const auto& out_kv : c_it->second.outputs) {
                    if (out_kv.second != nullptr) {
                        img_w = out_kv.second->width();
                        img_h = out_kv.second->height();
                        break;
                    }
                }
                if (img_w > 0 && img_h > 0) {
                    break;
                }
            }
        }
    }

    // Back-propagate required ROI with per-node halo expansion in reverse topological order.
    std::unordered_map<NodeId, Rect> node_roi;
    node_roi.reserve(order.size());
    if (img_w > 0 && img_h > 0) {
        const Rect target_roi = opts.roi.empty()
                                    ? Rect{0, 0, img_w, img_h}
                                    : opts.roi.clamped(img_w, img_h);
        node_roi[output_node] = target_roi;

        for (auto rit = order.rbegin(); rit != order.rend(); ++rit) {
            const NodeId dst_id = *rit;
            const auto& dst_node = nodes_.at(dst_id);
            const Rect dst_req = node_roi[dst_id];
            const int32_t halo =
                dst_node->is_enabled() ? std::max<int32_t>(0, dst_node->halo_radius(opts.resolution_scale)) : 0;
            const Rect upstream_req =
                dst_req.empty() ? Rect{} : dst_req.expanded(halo, img_w, img_h);

            auto inc_it = incoming_.find(dst_id);
            if (inc_it == incoming_.end()) {
                continue;
            }
            for (const auto& binding : inc_it->second) {
                const NodeId src_id = binding.second.node;
                node_roi[src_id] = bounding_union(node_roi[src_id], upstream_req);
            }
        }
    } else {
        for (NodeId id : order) {
            node_roi[id] = opts.roi;
        }
    }

    // Execute required nodes in deterministic topological order with fine-grained caching.
    for (NodeId id : order) {
        const auto& node = nodes_.at(id);
        const Rect req_roi = node_roi[id];

        auto cache_it = cache_.find(id);
        bool cache_hit = false;
        if (!opts.force_full_recompute &&
            !is_dirty(id) &&
            cache_it != cache_.end() &&
            cache_it->second.valid &&
            cache_it->second.backend_type == backend.type() &&
            std::fabs(cache_it->second.resolution_scale - opts.resolution_scale) <= 1e-6f) {
            if (req_roi.empty()) {
                cache_hit = cache_it->second.roi.empty() ||
                            (img_w > 0 && img_h > 0 &&
                             rect_contains(cache_it->second.roi, Rect{0, 0, img_w, img_h}));
            } else {
                cache_hit = rect_contains(cache_it->second.roi, req_roi);
            }
        }

        if (cache_hit) {
            ++stats.nodes_cached;
            stats.node_ms[id] = 0.0;
            continue;
        }

        // Gather upstream outputs before releasing this node's own previous cache buffers.
        std::unordered_map<std::string, ConstImagePtr> inputs;
        auto inc_it = incoming_.find(id);
        if (inc_it != incoming_.end()) {
            for (const auto& binding : inc_it->second) {
                const std::string& dst_port = binding.first;
                const PortRef& src_ref = binding.second;
                auto src_cache = cache_.find(src_ref.node);
                if (src_cache != cache_.end() && src_cache->second.valid) {
                    auto out_it = src_cache->second.outputs.find(src_ref.port);
                    if (out_it != src_cache->second.outputs.end()) {
                        inputs[dst_port] = out_it->second;
                    }
                }
            }
        }

        if (cache_it != cache_.end()) {
            cache_it->second.outputs.clear();
            cache_it->second.valid = false;
        }

        std::unordered_map<std::string, ConstImagePtr> outputs;
        NodeExecutionContext ctx{
            backend,
            host_pool,
            opts.tile_size,
            req_roi,
            opts.resolution_scale,
            inputs,
            outputs
        };

        const PhaseTimingStats before_bt = backend.timing_stats();
        const auto node_t0 = std::chrono::steady_clock::now();
        if (!node->is_enabled()) {
            node->bypass(ctx);
            ++stats.nodes_bypassed;
        } else {
            node->execute(ctx);
            node->increment_execution_count();
            ++stats.nodes_executed;
            stats.executed_nodes.push_back(id);
        }
        const auto node_t1 = std::chrono::steady_clock::now();
        const PhaseTimingStats after_bt = backend.timing_stats();
        const double node_ms = std::chrono::duration<double, std::milli>(node_t1 - node_t0).count();
        stats.node_ms[id] = node_ms;

        if (node->is_enabled()) {
            const double transfer_delta = std::max(
                0.0,
                (after_bt.h2d_ms - before_bt.h2d_ms) +
                    (after_bt.d2h_ms - before_bt.d2h_ms) +
                    (after_bt.sync_wait_ms - before_bt.sync_wait_ms));
            const double pure_compute = std::max(0.0, node_ms - transfer_delta);
            if (node->is_composite_node()) {
                stats.phases.composite_ms += pure_compute;
            } else {
                stats.phases.compute_ms += pure_compute;
            }
        }

        CacheEntry entry;
        entry.outputs = std::move(outputs);
        entry.backend_type = backend.type();
        entry.resolution_scale = opts.resolution_scale;
        if (dynamic_cast<const SourceNode*>(node.get()) != nullptr && img_w > 0 && img_h > 0) {
            entry.roi = Rect{0, 0, img_w, img_h};
        } else {
            entry.roi = req_roi;
        }
        entry.valid = true;
        cache_[id] = std::move(entry);
        dirty_nodes_.erase(id);
    }

    // Drain async GPU/worker queue BEFORE host readback so sync_wait_ms and d2h_ms are measured separately.
    backend.synchronize();

    ConstImagePtr result = cached_output(output_node, output_port);
    if (result && opts.ensure_host_output) {
        if (opts.roi.empty()) {
            backend.ensure_host(*result);
        } else {
            backend.ensure_host_region(*result, opts.roi);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const PhaseTimingStats end_bt = backend.timing_stats();
    stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    stats.phases.h2d_ms = std::max(0.0, end_bt.h2d_ms - start_bt.h2d_ms);
    stats.phases.d2h_ms = std::max(0.0, end_bt.d2h_ms - start_bt.d2h_ms);
    stats.phases.sync_wait_ms = std::max(0.0, end_bt.sync_wait_ms - start_bt.sync_wait_ms);
    stats.phases.gpu_kernel_ms = std::max(0.0, end_bt.gpu_kernel_ms - start_bt.gpu_kernel_ms);
    stats.phases.has_gpu_kernel_timing = end_bt.has_gpu_kernel_timing;
    const double accounted = stats.phases.h2d_ms + stats.phases.compute_ms +
                             stats.phases.composite_ms + stats.phases.d2h_ms +
                             stats.phases.sync_wait_ms;
    stats.phases.graph_overhead_ms = std::max(0.0, stats.total_ms - accounted);
    stats.host_memory = host_pool.stats();
    stats.device_memory = backend.device_memory_stats();
    stats.transfers = backend.transfer_stats();

    if (out_stats != nullptr) {
        *out_stats = std::move(stats);
    }
    return result;
}

}  // namespace portraitflow
