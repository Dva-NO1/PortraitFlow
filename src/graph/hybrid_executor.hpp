#pragma once

#include "portraitflow/graph.hpp"

#include <cstdint>
#include <vector>

namespace portraitflow {

class HybridExecutor {
public:
    static ConstImagePtr execute(ComputeGraph& graph,
                                 NodeId output_node,
                                 const std::string& output_port,
                                 ComputeBackend& cpu_backend,
                                 ComputeBackend* gpu_backend,
                                 HostBufferPool& host_pool,
                                 const ExecuteOptions& opts,
                                 ExecutionStats* out_stats);

    static void observe_single_execution(ComputeGraph& graph,
                                         const std::vector<NodeId>& order,
                                         ComputeBackend& backend,
                                         const ExecuteOptions& opts,
                                         const ExecutionStats& stats);

    static void reconcile_hybrid_entries_for_single_backend(
        ComputeGraph& graph,
        const std::vector<NodeId>& order,
        ComputeBackend& target_backend,
        ComputeBackend* gpu_backend,
        HostBufferPool& host_pool,
        const std::unordered_map<NodeId, Rect>& node_roi);
};

}  // namespace portraitflow
