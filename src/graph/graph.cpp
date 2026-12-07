#include "portraitflow/graph.hpp"
#include "graph/hybrid_executor.hpp"
#include "portraitflow/face_analysis.hpp"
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

std::vector<NodeId> ComputeGraph::node_ids() const {
    std::vector<NodeId> ids;
    ids.reserve(nodes_.size());
    for (const auto& kv : nodes_) {
        ids.push_back(kv.first);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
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
            cache_it->second.reset();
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
        kv.second.reset();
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
                dst_node->is_enabled()
                    ? std::max<int32_t>(0, dst_node->halo_radius_for_size(img_w, img_h, opts.resolution_scale))
                    : 0;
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

    auto is_cache_hit = [&](NodeId id) -> bool {
        if (opts.force_full_recompute || is_dirty(id)) {
            return false;
        }
        auto cache_it = cache_.find(id);
        if (cache_it == cache_.end() || !cache_it->second.valid ||
            (cache_it->second.is_hybrid && cache_it->second.outputs.empty()) ||
            cache_it->second.backend_type != backend.type() ||
            std::fabs(cache_it->second.resolution_scale - opts.resolution_scale) > 1e-6f) {
            return false;
        }
        const Rect& req_roi = node_roi[id];
        if (req_roi.empty()) {
            return cache_it->second.roi.empty() ||
                   (img_w > 0 && img_h > 0 &&
                    rect_contains(cache_it->second.roi, Rect{0, 0, img_w, img_h}));
        }
        return rect_contains(cache_it->second.roi, req_roi);
    };

    // Determine which un-cached nodes are actually required to compute output_node
    // (critical so warm passes skip intermediate nodes whose buffers were fused away).
    std::unordered_set<NodeId> needed;
    if (!is_cache_hit(output_node)) {
        needed.insert(output_node);
        for (auto rit = order.rbegin(); rit != order.rend(); ++rit) {
            const NodeId dst_id = *rit;
            if (needed.find(dst_id) == needed.end()) {
                continue;
            }
            auto inc_it = incoming_.find(dst_id);
            if (inc_it == incoming_.end()) {
                continue;
            }
            for (const auto& binding : inc_it->second) {
                const NodeId src_id = binding.second.node;
                if (!is_cache_hit(src_id)) {
                    needed.insert(src_id);
                }
            }
        }
    }

    auto get_binding = [&](NodeId dst_id, const std::string& port, PortRef& out_ref) -> bool {
        auto inc_it = incoming_.find(dst_id);
        if (inc_it == incoming_.end()) {
            return false;
        }
        auto p_it = inc_it->second.find(port);
        if (p_it == inc_it->second.end()) {
            return false;
        }
        out_ref = p_it->second;
        return true;
    };

    auto has_port_bound = [&](NodeId dst_id, const std::string& port) -> bool {
        PortRef dummy;
        return get_binding(dst_id, port, dummy);
    };

    auto has_single_outgoing = [&](NodeId src_id, NodeId expected_dst) -> bool {
        auto out_it = outgoing_.find(src_id);
        return out_it != outgoing_.end() &&
               out_it->second.size() == 1 &&
               out_it->second.find(expected_dst) != out_it->second.end();
    };

    auto extract_freq_op = [](const Node* n, FusedFreqOp& out_op) -> bool {
        if (const auto* tex = dynamic_cast<const TextureEnhanceNode*>(n)) {
            out_op = tex->to_fused_op();
            return true;
        }
        if (const auto* hyd = dynamic_cast<const HydrationNode*>(n)) {
            out_op = hyd->to_fused_op();
            return true;
        }
        return false;
    };

    auto extract_color_op = [](const Node* n, FusedColorOp& out_op) -> bool {
        if (const auto* st = dynamic_cast<const SkinToneNode*>(n)) {
            out_op = st->to_fused_op();
            return true;
        }
        if (const auto* wh = dynamic_cast<const WhiteningNode*>(n)) {
            out_op = wh->to_fused_op();
            return true;
        }
        if (const auto* rs = dynamic_cast<const RosinessNode*>(n)) {
            out_op = rs->to_fused_op();
            return true;
        }
        if (const auto* br = dynamic_cast<const BrighteningNode*>(n)) {
            out_op = br->to_fused_op();
            return true;
        }
        return false;
    };

    auto gather_inputs = [&](NodeId id) {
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
        return inputs;
    };

    auto clear_cache_range = [&](size_t start_idx, size_t end_idx) {
        for (size_t k = start_idx; k <= end_idx; ++k) {
            auto c_it = cache_.find(order[k]);
            if (c_it != cache_.end()) {
                c_it->second.reset();
            }
        }
    };

    auto commit_fused_pass = [&](size_t start_idx,
                                 size_t end_idx,
                                 double pass_ms,
                                 const Rect& fused_roi,
                                 std::unordered_map<std::string, ConstImagePtr> outputs) {
        const size_t run_len = end_idx - start_idx + 1;
        ++stats.fused_passes;
        stats.nodes_fused += static_cast<uint32_t>(run_len);
        stats.nodes_executed += static_cast<uint32_t>(run_len);
        for (size_t k = start_idx; k <= end_idx; ++k) {
            const NodeId nid = order[k];
            nodes_.at(nid)->increment_execution_count();
            stats.executed_nodes.push_back(nid);
            stats.node_ms[nid] = (k == end_idx) ? pass_ms : 0.0;
            dirty_nodes_.erase(nid);
        }

        CacheEntry entry;
        entry.outputs = std::move(outputs);
        entry.backend_type = backend.type();
        entry.resolution_scale = opts.resolution_scale;
        entry.roi = fused_roi;
        entry.valid = true;
        cache_[order[end_idx]] = std::move(entry);
    };

    // Track remaining downstream consumers per node so large GPU graphs can recycle dead
    // intermediate VRAM buffers back to the device pool when approaching the device budget.
    std::unordered_map<NodeId, uint32_t> remaining_uses;
    for (NodeId dst_id : order) {
        if (needed.find(dst_id) == needed.end()) {
            continue;
        }
        auto inc_it = incoming_.find(dst_id);
        if (inc_it == incoming_.end()) {
            continue;
        }
        std::unordered_set<NodeId> seen_up;
        for (const auto& binding : inc_it->second) {
            if (seen_up.insert(binding.second.node).second) {
                ++remaining_uses[binding.second.node];
            }
        }
    }

    const uint64_t vram_budget = backend.device_memory_budget_bytes();
    const uint64_t vram_soft_limit =
        (backend.type() != BackendType::CPU && vram_budget > 0)
            ? (vram_budget * 55ULL / 100ULL)
            : 0ULL;
    std::vector<NodeId> recyclable_nodes;
    std::unordered_set<NodeId> recyclable_seen;

    auto release_dead_vram_if_needed = [&](size_t range_start, size_t range_end) {
        std::unordered_set<NodeId> range_nodes;
        for (size_t k = range_start; k <= range_end; ++k) {
            range_nodes.insert(order[k]);
        }
        for (size_t k = range_start; k <= range_end; ++k) {
            auto inc_it = incoming_.find(order[k]);
            if (inc_it == incoming_.end()) continue;
            std::unordered_set<NodeId> seen_up;
            for (const auto& binding : inc_it->second) {
                const NodeId src_id = binding.second.node;
                if (!seen_up.insert(src_id).second) continue;
                auto ru_it = remaining_uses.find(src_id);
                if (ru_it != remaining_uses.end() && ru_it->second > 0) {
                    --ru_it->second;
                    if (ru_it->second == 0 && src_id != output_node &&
                        range_nodes.find(src_id) == range_nodes.end() &&
                        recyclable_seen.insert(src_id).second) {
                        recyclable_nodes.push_back(src_id);
                    }
                }
            }
        }

        if (vram_soft_limit == 0ULL || recyclable_nodes.empty()) {
            return;
        }

        size_t write_idx = 0;
        for (size_t idx = 0; idx < recyclable_nodes.size(); ++idx) {
            const NodeId dead_id = recyclable_nodes[idx];
            if (backend.device_memory_stats().current_bytes < vram_soft_limit) {
                recyclable_nodes[write_idx++] = dead_id;
                continue;
            }
            auto node_it = nodes_.find(dead_id);
            auto c_it = cache_.find(dead_id);
            if (node_it == nodes_.end() || c_it == cache_.end() || !c_it->second.valid) {
                continue;
            }
            if (dynamic_cast<const SourceNode*>(node_it->second.get()) != nullptr) {
                continue;
            }
            if (dynamic_cast<const FaceAnalysisNode*>(node_it->second.get()) != nullptr) {
                // Keep host masks/landmarks intact so FaceAnalysis remains a 100% cache hit,
                // while returning large multi-hundred-MB GPU mask buffers to the VRAM pool.
                for (const auto& kv : c_it->second.outputs) {
                    if (kv.first == "landmarks" || !kv.second) continue;
                    if (kv.second->has_host_memory() && kv.second->device_handle() != nullptr &&
                        kv.second->byte_size() >= (64ULL * 1024ULL * 1024ULL)) {
                        kv.second->set_device_handle(nullptr);
                        kv.second->mark_host_modified();
                    }
                }
                continue;
            }
            c_it->second.reset();
        }
        recyclable_nodes.resize(write_idx);
    };

    // Execute required nodes in deterministic topological order with fine-grained caching & optional fusion.
    constexpr size_t kMaxFusedOps = 64;
    for (size_t i = 0; i < order.size(); ++i) {
        const NodeId id = order[i];
        const auto& node = nodes_.at(id);
        const Rect req_roi = node_roi[id];

        if (needed.find(id) == needed.end()) {
            ++stats.nodes_cached;
            stats.node_ms[id] = 0.0;
            continue;
        }

        // === P1.5 Operator Fusion: Case A (Contiguous shared-band frequency ops + optional Merge) ===
        if (opts.enable_fusion && node->is_enabled() && node->is_fusible_freq_op() &&
            !has_port_bound(id, "mask") && !has_port_bound(id, "image")) {
            FusedFreqOp first_op;
            if (has_port_bound(id, "low") && has_port_bound(id, "high") &&
                extract_freq_op(node.get(), first_op)) {
                std::vector<FusedFreqOp> ops;
                ops.push_back(first_op);
                size_t end_idx = i;
                bool has_merge = false;
                FrequencyMergeParams merge_params;

                for (size_t j = i + 1; j < order.size(); ++j) {
                    const NodeId prev_id = order[j - 1];
                    const NodeId curr_id = order[j];
                    const auto& curr_node = nodes_.at(curr_id);
                    if (!curr_node->is_enabled() || needed.find(curr_id) == needed.end() ||
                        !has_single_outgoing(prev_id, curr_id)) {
                        break;
                    }

                    PortRef c_low;
                    PortRef c_high;
                    if (!get_binding(curr_id, "low", c_low) || !get_binding(curr_id, "high", c_high) ||
                        c_low.node != prev_id || c_low.port != "low" ||
                        c_high.node != prev_id || c_high.port != "high") {
                        break;
                    }

                    if (curr_node->is_fusible_freq_op() && ops.size() < kMaxFusedOps &&
                        !has_port_bound(curr_id, "mask") && !has_port_bound(curr_id, "image")) {
                        FusedFreqOp next_op;
                        if (!extract_freq_op(curr_node.get(), next_op)) {
                            break;
                        }
                        ops.push_back(next_op);
                        end_idx = j;
                    } else if (const auto* merge_node = dynamic_cast<const FrequencyMergeNode*>(curr_node.get())) {
                        has_merge = true;
                        merge_params = merge_node->to_merge_params();
                        end_idx = j;
                        break;
                    } else {
                        break;
                    }
                }

                const size_t run_len = end_idx - i + 1;
                if (run_len >= 2) {
                    auto head_inputs = gather_inputs(id);
                    ConstImagePtr in_low = head_inputs["low"];
                    ConstImagePtr in_high = head_inputs["high"];
                    if (!in_low || !in_high) {
                        throw std::runtime_error("ComputeGraph::execute (fused freq): missing 'low' or 'high' input");
                    }
                    if (in_low->width() != in_high->width() || in_low->height() != in_high->height()) {
                        throw std::runtime_error("ComputeGraph::execute (fused freq): low/high dimensions mismatch");
                    }

                    clear_cache_range(i, end_idx);

                    const int32_t W = in_low->width();
                    const int32_t H = in_low->height();
                    const NodeId tail_id = order[end_idx];
                    const Rect fused_roi = node_roi[tail_id];
                    const bool device_only = (backend.type() != BackendType::CPU);

                    ImagePtr out_img;
                    ImagePtr out_low;
                    ImagePtr out_high;
                    if (has_merge) {
                        out_img = backend.create_buffer(W, H, host_pool, device_only);
                    } else {
                        out_low = backend.create_buffer(W, H, host_pool, device_only);
                        out_high = backend.create_buffer(W, H, host_pool, device_only);
                    }

                    const PhaseTimingStats before_bt = backend.timing_stats();
                    const auto pass_t0 = std::chrono::steady_clock::now();
                    if (W > 0 && H > 0) {
                        backend.fused_freq_pipeline(*in_low,
                                                    *in_high,
                                                    ops,
                                                    has_merge ? &merge_params : nullptr,
                                                    out_low.get(),
                                                    out_high.get(),
                                                    out_img.get(),
                                                    opts.tile_size,
                                                    fused_roi);
                    }
                    const auto pass_t1 = std::chrono::steady_clock::now();
                    const PhaseTimingStats after_bt = backend.timing_stats();
                    const double pass_ms = std::chrono::duration<double, std::milli>(pass_t1 - pass_t0).count();
                    const double transfer_delta = std::max(
                        0.0,
                        (after_bt.h2d_ms - before_bt.h2d_ms) +
                            (after_bt.d2h_ms - before_bt.d2h_ms) +
                            (after_bt.sync_wait_ms - before_bt.sync_wait_ms));
                    const double pure_compute = std::max(0.0, pass_ms - transfer_delta);
                    if (has_merge) {
                        const double comp_frac = 1.0 / static_cast<double>(ops.size() + 1u);
                        stats.phases.composite_ms += pure_compute * comp_frac;
                        stats.phases.compute_ms += pure_compute * (1.0 - comp_frac);
                    } else {
                        stats.phases.compute_ms += pure_compute;
                    }

                    std::unordered_map<std::string, ConstImagePtr> fused_outputs;
                    if (has_merge) {
                        fused_outputs["image"] = std::move(out_img);
                    } else {
                        fused_outputs["low"] = std::move(out_low);
                        fused_outputs["high"] = std::move(out_high);
                    }
                    commit_fused_pass(i, end_idx, pass_ms, fused_roi, std::move(fused_outputs));
                    release_dead_vram_if_needed(i, end_idx);

                    i = end_idx;
                    continue;
                }
            }
        }

        // === P1.5/P2 Operator Fusion: Case B (Contiguous color ops sharing optional mask) ===
        if (opts.enable_fusion && node->is_enabled() && node->is_fusible_color_op()) {
            PortRef first_mask_ref;
            const bool has_first_mask = get_binding(id, "mask", first_mask_ref);
            FusedColorOp first_op;
            if (has_port_bound(id, "image") && extract_color_op(node.get(), first_op)) {
                std::vector<FusedColorOp> ops;
                ops.push_back(first_op);
                size_t end_idx = i;

                for (size_t j = i + 1; j < order.size() && ops.size() < kMaxFusedOps; ++j) {
                    const NodeId prev_id = order[j - 1];
                    const NodeId curr_id = order[j];
                    const auto& curr_node = nodes_.at(curr_id);
                    if (!curr_node->is_enabled() || needed.find(curr_id) == needed.end() ||
                        !curr_node->is_fusible_color_op() || !has_single_outgoing(prev_id, curr_id)) {
                        break;
                    }

                    PortRef c_img;
                    if (!get_binding(curr_id, "image", c_img) ||
                        c_img.node != prev_id || c_img.port != "image") {
                        break;
                    }

                    PortRef c_mask;
                    const bool has_curr_mask = get_binding(curr_id, "mask", c_mask);
                    if (has_curr_mask != has_first_mask ||
                        (has_first_mask && !(c_mask == first_mask_ref))) {
                        break;
                    }

                    FusedColorOp next_op;
                    if (!extract_color_op(curr_node.get(), next_op)) {
                        break;
                    }
                    ops.push_back(next_op);
                    end_idx = j;
                }

                const size_t run_len = end_idx - i + 1;
                if (run_len >= 2) {
                    auto head_inputs = gather_inputs(id);
                    ConstImagePtr in_img = head_inputs["image"];
                    ConstImagePtr in_mask = has_first_mask ? head_inputs["mask"] : nullptr;
                    if (!in_img) {
                        throw std::runtime_error("ComputeGraph::execute (fused color): missing 'image' input");
                    }
                    if (in_mask && (in_mask->width() != in_img->width() || in_mask->height() != in_img->height())) {
                        throw std::runtime_error("ComputeGraph::execute (fused color): mask dimensions mismatch");
                    }

                    clear_cache_range(i, end_idx);

                    const int32_t W = in_img->width();
                    const int32_t H = in_img->height();
                    const NodeId tail_id = order[end_idx];
                    const Rect fused_roi = node_roi[tail_id];
                    const bool device_only = (backend.type() != BackendType::CPU);
                    ImagePtr out_img = backend.create_buffer(W, H, host_pool, device_only);

                    const PhaseTimingStats before_bt = backend.timing_stats();
                    const auto pass_t0 = std::chrono::steady_clock::now();
                    if (W > 0 && H > 0) {
                        backend.fused_color_pipeline(
                            *in_img, in_mask.get(), ops, *out_img, opts.tile_size, fused_roi);
                    }
                    const auto pass_t1 = std::chrono::steady_clock::now();
                    const PhaseTimingStats after_bt = backend.timing_stats();
                    const double pass_ms = std::chrono::duration<double, std::milli>(pass_t1 - pass_t0).count();
                    const double transfer_delta = std::max(
                        0.0,
                        (after_bt.h2d_ms - before_bt.h2d_ms) +
                            (after_bt.d2h_ms - before_bt.d2h_ms) +
                            (after_bt.sync_wait_ms - before_bt.sync_wait_ms));
                    stats.phases.compute_ms += std::max(0.0, pass_ms - transfer_delta);

                    std::unordered_map<std::string, ConstImagePtr> fused_outputs;
                    fused_outputs["image"] = std::move(out_img);
                    commit_fused_pass(i, end_idx, pass_ms, fused_roi, std::move(fused_outputs));
                    release_dead_vram_if_needed(i, end_idx);

                    i = end_idx;
                    continue;
                }
            }
        }

        // Gather upstream outputs before releasing this node's own previous cache buffers.
        std::unordered_map<std::string, ConstImagePtr> inputs = gather_inputs(id);

        auto cache_it = cache_.find(id);
        if (cache_it != cache_.end()) {
            cache_it->second.reset();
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
        release_dead_vram_if_needed(i, i);
    }

    // Drain async GPU/worker queue BEFORE host readback so sync_wait_ms and d2h_ms are measured separately.
    backend.synchronize();

    ConstImagePtr result = cached_output(output_node, output_port);
    if (result && opts.ensure_host_output) {
        if (!result->has_host_memory()) {
            host_pool.ensure_host_backing(*result);
        }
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

    HybridExecutor::observe_single_execution(*this, order, backend, opts, stats);

    if (out_stats != nullptr) {
        *out_stats = std::move(stats);
    }
    return result;
}

}  // namespace portraitflow
