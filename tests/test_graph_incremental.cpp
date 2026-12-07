#include "portraitflow/backend.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace portraitflow_tests {

namespace {

using namespace portraitflow;

[[noreturn]] void fail_check(const char* file, int line, const std::string& msg) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define PF_EXPECT(cond, msg)                                  \
    do {                                                      \
        if (!(cond)) {                                        \
            std::ostringstream _pf_oss;                       \
            _pf_oss << #cond << " | " << msg;                 \
            fail_check(__FILE__, __LINE__, _pf_oss.str());    \
        }                                                     \
    } while (false)

uint64_t hash_image_bytes(const ImageBuffer& img) {
    PF_EXPECT(img.has_host_memory(), "image has no host memory to hash");
    const auto* bytes = reinterpret_cast<const uint8_t*>(img.host_data());
    const size_t n = img.byte_size();
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void assert_image_valid_rgba01(const ImageBuffer& img, const char* label) {
    PF_EXPECT(img.has_host_memory(), std::string(label) + " missing host data");
    const float* data = img.host_data();
    const size_t count = img.float_count();
    for (size_t i = 0; i < count; ++i) {
        const float v = data[i];
        PF_EXPECT(std::isfinite(v), std::string(label) + " contains NaN/Inf at float index " + std::to_string(i));
        PF_EXPECT(v >= -1e-5f && v <= 1.0f + 1e-5f,
                  std::string(label) + " out of [0,1] range: " + std::to_string(v));
    }
}

size_t find_index(const std::vector<NodeId>& order, NodeId id) {
    for (size_t i = 0; i < order.size(); ++i) {
        if (order[i] == id) return i;
    }
    return order.size();
}

void verify_gpu_segmented_timing(ComputeBackend& gpu,
                                 const ImagePtr& src,
                                 const std::vector<EffectSpec>& specs,
                                 HostBufferPool& host_pool,
                                 const std::string& label) {
    ImagePtr cold_src = src->clone();
    auto pipe = build_portrait_pipeline(cold_src, specs, true, 4.0f);

    ExecuteOptions cold_opts;
    cold_opts.tile_size = 128;
    cold_opts.ensure_host_output = true;
    ExecutionStats cold_st;
    auto cold_out = pipe.graph.execute(pipe.output_id, pipe.output_port, gpu, host_pool, cold_opts, &cold_st);
    PF_EXPECT(cold_out != nullptr, label + " cold segmented timing output null");
    PF_EXPECT(cold_st.total_ms > 0.0, label + " cold total_ms must be > 0");
    PF_EXPECT(cold_st.phases.h2d_ms > 0.0, label + " cold run must record positive h2d_ms");
    PF_EXPECT(cold_st.phases.d2h_ms > 0.0, label + " readback run must record positive d2h_ms");
    PF_EXPECT(cold_st.phases.sync_wait_ms >= 0.0, label + " sync_wait_ms must be >= 0");
    if (cold_st.phases.has_gpu_kernel_timing) {
        PF_EXPECT(cold_st.phases.gpu_kernel_ms > 0.0,
                  label + " profiling-enabled backend must record positive gpu_kernel_ms");
    }
    const double cold_sum = cold_st.phases.h2d_ms + cold_st.phases.compute_ms +
                            cold_st.phases.composite_ms + cold_st.phases.d2h_ms +
                            cold_st.phases.sync_wait_ms + cold_st.phases.graph_overhead_ms;
    PF_EXPECT(std::fabs(cold_sum - cold_st.total_ms) < 0.05,
              label + " cold phase sum (" + std::to_string(cold_sum) + ") must match total_ms (" +
                  std::to_string(cold_st.total_ms) + ")");

    // GPU-only full recompute (source already on device, no D2H readback).
    ExecuteOptions dev_opts = cold_opts;
    dev_opts.ensure_host_output = false;
    dev_opts.force_full_recompute = true;
    ExecutionStats dev_st;
    auto dev_out = pipe.graph.execute(pipe.output_id, pipe.output_port, gpu, host_pool, dev_opts, &dev_st);
    PF_EXPECT(dev_out != nullptr, label + " GPU-only segmented timing output null");
    PF_EXPECT(dev_st.total_ms > 0.0, label + " GPU-only total_ms must be > 0");
    PF_EXPECT(dev_st.phases.h2d_ms == 0.0, label + " warm source should have zero h2d_ms");
    PF_EXPECT(dev_st.phases.d2h_ms == 0.0, label + " GPU-only run must have zero d2h_ms");
    PF_EXPECT(dev_st.phases.compute_ms + dev_st.phases.sync_wait_ms > 0.0,
              label + " GPU-only run must record compute/sync time");
    if (dev_st.phases.has_gpu_kernel_timing) {
        PF_EXPECT(dev_st.phases.gpu_kernel_ms > 0.0,
                  label + " GPU-only run with kernel profiling must record positive gpu_kernel_ms");
    }
    const double dev_sum = dev_st.phases.h2d_ms + dev_st.phases.compute_ms +
                           dev_st.phases.composite_ms + dev_st.phases.d2h_ms +
                           dev_st.phases.sync_wait_ms + dev_st.phases.graph_overhead_ms;
    PF_EXPECT(std::fabs(dev_sum - dev_st.total_ms) < 0.05,
              label + " GPU-only phase sum (" + std::to_string(dev_sum) + ") must match total_ms (" +
                  std::to_string(dev_st.total_ms) + ")");
}

}  // namespace

void test_dag_cycle_detection_and_topological_order() {
    auto src_img = generate_synthetic_portrait(64, 48, 7);
    ComputeGraph g;

    const NodeId src_id = g.add_node(std::make_shared<SourceNode>("Source", src_img));
    const NodeId split_id = g.add_node(std::make_shared<FrequencySplitNode>("Split", 3.0f));
    const NodeId skin_id = g.add_node(std::make_shared<SkinSmoothingNode>("Skin"));
    const NodeId tex_id = g.add_node(std::make_shared<TextureEnhanceNode>("Texture"));
    const NodeId hyd_id = g.add_node(std::make_shared<HydrationNode>("Hydration"));
    const NodeId merge_id = g.add_node(std::make_shared<FrequencyMergeNode>("Merge"));
    const NodeId dead_id = g.add_node(std::make_shared<HydrationNode>("UnconnectedBranch"));

    PF_EXPECT(g.connect(src_id, "image", split_id, "image"), "connect src->split");
    PF_EXPECT(g.connect(split_id, "low", skin_id, "low"), "connect split->skin low");
    PF_EXPECT(g.connect(split_id, "high", skin_id, "high"), "connect split->skin high");
    PF_EXPECT(g.connect(skin_id, "low", tex_id, "low"), "connect skin->tex low");
    PF_EXPECT(g.connect(skin_id, "high", tex_id, "high"), "connect skin->tex high");
    PF_EXPECT(g.connect(tex_id, "low", hyd_id, "low"), "connect tex->hyd low");
    PF_EXPECT(g.connect(tex_id, "high", hyd_id, "high"), "connect tex->hyd high");
    PF_EXPECT(g.connect(hyd_id, "low", merge_id, "low"), "connect hyd->merge low");
    PF_EXPECT(g.connect(hyd_id, "high", merge_id, "high"), "connect hyd->merge high");

    // Self-loop must be rejected.
    PF_EXPECT(!g.connect(skin_id, "low", skin_id, "low"), "self-loop must be rejected");
    // Direct 2-node cycle must be rejected.
    PF_EXPECT(!g.connect(tex_id, "low", skin_id, "low"), "direct 2-node cycle must be rejected");
    // Multi-hop cycle must be rejected.
    PF_EXPECT(!g.connect(hyd_id, "high", skin_id, "high"), "multi-hop cycle must be rejected");
    PF_EXPECT(!g.connect(merge_id, "image", split_id, "image"), "merge->split cycle must be rejected");
    // Invalid nodes and ports must be rejected.
    PF_EXPECT(!g.connect(999999ULL, "image", split_id, "image"), "invalid src node must be rejected");
    PF_EXPECT(!g.connect(src_id, "bad_port", split_id, "image"), "invalid src port must be rejected");
    PF_EXPECT(!g.connect(src_id, "image", split_id, "bad_port"), "invalid dst port must be rejected");

    // Topological order must include all nodes and satisfy every edge u -> v.
    const auto topo = g.topological_order();
    PF_EXPECT(topo.size() == g.node_count(), "topological_order size mismatch");
    std::unordered_map<NodeId, size_t> pos;
    for (size_t i = 0; i < topo.size(); ++i) {
        pos[topo[i]] = i;
    }
    for (const auto& e : g.edges()) {
        PF_EXPECT(pos.count(e.src_node) == 1 && pos.count(e.dst_node) == 1, "edge endpoint missing in topo");
        PF_EXPECT(pos[e.src_node] < pos[e.dst_node], "edge violates topological order");
    }

    // Required subgraph for merge_id must contain exactly the 6 active nodes and exclude dead_id.
    const auto req = g.required_subgraph(merge_id);
    PF_EXPECT(req.size() == 6, "required_subgraph expected 6 nodes, got " + std::to_string(req.size()));
    PF_EXPECT(find_index(req, dead_id) == req.size(), "dead branch should not be in required_subgraph");
    PF_EXPECT(find_index(req, src_id) < find_index(req, split_id), "src before split");
    PF_EXPECT(find_index(req, split_id) < find_index(req, skin_id), "split before skin");
    PF_EXPECT(find_index(req, skin_id) < find_index(req, tex_id), "skin before tex");
    PF_EXPECT(find_index(req, tex_id) < find_index(req, hyd_id), "tex before hyd");
    PF_EXPECT(find_index(req, hyd_id) < find_index(req, merge_id), "hyd before merge");
}

void test_non_destructive_source_immutability() {
    auto src = generate_synthetic_portrait(160, 120, 101);
    auto snapshot = src->clone();
    const uint64_t hash_before = hash_image_bytes(*src);

    auto backend = create_cpu_backend(4);
    HostBufferPool host_pool;

    // Exercise both PortraitSession and direct ComputeGraph parameter edits.
    PortraitSession session(src, make_p15_effect_specs(3), true, 4.0f);
    ExecutionStats stats;
    auto exp1 = session.render_export(*backend, host_pool, 64, true, &stats);
    PF_EXPECT(exp1 != nullptr, "export 1 returned null");
    assert_image_valid_rgba01(*exp1, "export 1");

    session.set_effect_param(0, "strength", 0.9f);
    session.set_effect_param(1, "strength", 0.8f);
    session.set_effect_param(2, "strength", 0.95f);
    auto prev1 = session.render_preview(80, 60, *backend, host_pool, 64, true, &stats);
    PF_EXPECT(prev1 != nullptr, "preview 1 returned null");

    session.set_effect_enabled(1, false);
    auto exp2 = session.render_export(*backend, host_pool, 64, true, &stats);
    PF_EXPECT(exp2 != nullptr, "export 2 returned null");

    // Verify source buffer remained bit-for-bit identical.
    const uint64_t hash_after = hash_image_bytes(*src);
    PF_EXPECT(hash_before == hash_after, "source image hash changed after pipeline edits");
    PF_EXPECT(std::memcmp(src->host_data(), snapshot->host_data(), src->byte_size()) == 0,
              "source image pixels mutated (non-destructive guarantee violated)");
}

void test_incremental_recomputation_and_sibling_isolation() {
    auto src = generate_synthetic_portrait(192, 144, 42);
    auto backend = create_cpu_backend(4);
    HostBufferPool host_pool;

    ComputeGraph g;
    auto src_node = std::make_shared<SourceNode>("Source", src);
    auto split_node = std::make_shared<FrequencySplitNode>("FrequencySplit", 4.0f);
    auto skin_node = std::make_shared<SkinSmoothingNode>("SkinSmoothing", 0.6f, 0.65f, 0.7f, 2, 4.0f);
    auto tex_node = std::make_shared<TextureEnhanceNode>("TextureEnhance", 0.4f, 0.25f, 0.5f, 4.0f);
    auto hyd_node = std::make_shared<HydrationNode>("Hydration", 0.45f, 0.35f, 0.15f, 4.0f);
    auto merge_node = std::make_shared<FrequencyMergeNode>("FrequencyMerge", 1.0f);

    // Parallel sibling branch off FrequencySplit to verify sibling isolation.
    auto sib_hyd_node = std::make_shared<HydrationNode>("SiblingHydration", 0.55f, 0.40f, 0.20f, 4.0f);
    auto sib_merge_node = std::make_shared<FrequencyMergeNode>("SiblingMerge", 1.0f);

    const NodeId src_id = g.add_node(src_node);
    const NodeId split_id = g.add_node(split_node);
    const NodeId skin_id = g.add_node(skin_node);
    const NodeId tex_id = g.add_node(tex_node);
    const NodeId hyd_id = g.add_node(hyd_node);
    const NodeId merge_id = g.add_node(merge_node);
    const NodeId sib_hyd_id = g.add_node(sib_hyd_node);
    const NodeId sib_merge_id = g.add_node(sib_merge_node);

    PF_EXPECT(g.connect(src_id, "image", split_id, "image"), "connect src->split");
    PF_EXPECT(g.connect(split_id, "low", skin_id, "low"), "connect split->skin low");
    PF_EXPECT(g.connect(split_id, "high", skin_id, "high"), "connect split->skin high");
    PF_EXPECT(g.connect(skin_id, "low", tex_id, "low"), "connect skin->tex low");
    PF_EXPECT(g.connect(skin_id, "high", tex_id, "high"), "connect skin->tex high");
    PF_EXPECT(g.connect(tex_id, "low", hyd_id, "low"), "connect tex->hyd low");
    PF_EXPECT(g.connect(tex_id, "high", hyd_id, "high"), "connect tex->hyd high");
    PF_EXPECT(g.connect(hyd_id, "low", merge_id, "low"), "connect hyd->merge low");
    PF_EXPECT(g.connect(hyd_id, "high", merge_id, "high"), "connect hyd->merge high");

    PF_EXPECT(g.connect(split_id, "low", sib_hyd_id, "low"), "connect split->sib_hyd low");
    PF_EXPECT(g.connect(split_id, "high", sib_hyd_id, "high"), "connect split->sib_hyd high");
    PF_EXPECT(g.connect(sib_hyd_id, "low", sib_merge_id, "low"), "connect sib_hyd->sib_merge low");
    PF_EXPECT(g.connect(sib_hyd_id, "high", sib_merge_id, "high"), "connect sib_hyd->sib_merge high");

    ExecuteOptions opts;
    opts.tile_size = 64;
    opts.ensure_host_output = true;
    opts.force_full_recompute = false;

    // 1. Cold pass on main branch: all 6 required nodes execute once, sibling branch stays 0.
    ExecutionStats cold_stats;
    auto cold_out = g.execute(merge_id, "image", *backend, host_pool, opts, &cold_stats);
    PF_EXPECT(cold_out != nullptr, "cold pass output null");
    PF_EXPECT(cold_stats.nodes_executed == 6,
              "cold pass expected 6 executed nodes, got " + std::to_string(cold_stats.nodes_executed));
    PF_EXPECT(cold_stats.nodes_cached == 0, "cold pass expected 0 cached nodes");
    PF_EXPECT(src_node->execution_count() == 1 && split_node->execution_count() == 1 &&
                  skin_node->execution_count() == 1 && tex_node->execution_count() == 1 &&
                  hyd_node->execution_count() == 1 && merge_node->execution_count() == 1,
              "each main node should have executed exactly once");
    PF_EXPECT(sib_hyd_node->execution_count() == 0 && sib_merge_node->execution_count() == 0,
              "unrequested sibling branch should not execute");
    auto cold_copy = cold_out->clone();

    // Populate sibling branch cache (reuses cached Source & FrequencySplit!).
    ExecutionStats sib_cold_stats;
    auto sib_out = g.execute(sib_merge_id, "image", *backend, host_pool, opts, &sib_cold_stats);
    PF_EXPECT(sib_out != nullptr, "sibling output null");
    PF_EXPECT(sib_cold_stats.nodes_executed == 2 && sib_cold_stats.nodes_cached == 2,
              "sibling cold pass should reuse Source & FrequencySplit and execute only 2 sibling nodes");
    PF_EXPECT(sib_hyd_node->execution_count() == 1 && sib_merge_node->execution_count() == 1,
              "sibling nodes should have executed once");
    auto sib_copy = sib_out->clone();

    // 2. Warm pass with NO parameter change: 0 nodes executed, bit-identical output.
    ExecutionStats warm_stats;
    auto warm_out = g.execute(merge_id, "image", *backend, host_pool, opts, &warm_stats);
    PF_EXPECT(warm_out != nullptr, "warm pass output null");
    PF_EXPECT(warm_stats.nodes_executed == 0,
              "warm pass expected 0 executed nodes, got " + std::to_string(warm_stats.nodes_executed));
    PF_EXPECT(warm_stats.nodes_cached == 6,
              "warm pass expected 6 cached nodes, got " + std::to_string(warm_stats.nodes_cached));
    PF_EXPECT(std::memcmp(cold_copy->host_data(), warm_out->host_data(), cold_copy->byte_size()) == 0,
              "warm pass output must be bit-identical to cold pass output");

    // Setting same param value must succeed on valid node without marking anything dirty.
    PF_EXPECT(g.set_param(hyd_id, "strength", 0.45f), "set_param on valid node should succeed");
    PF_EXPECT(!g.set_param(999999ULL, "strength", 0.45f), "set_param on invalid node should return false");
    PF_EXPECT(!g.is_dirty(hyd_id) && !g.is_dirty(merge_id), "identical param value should not dirty nodes");

    // 3. Modify ONLY Hydration.strength: ONLY Hydration + FrequencyMerge execute; upstream & sibling untouched!
    PF_EXPECT(g.set_param(hyd_id, "strength", 0.85f), "modifying Hydration.strength should return true");
    PF_EXPECT(!g.is_dirty(src_id) && !g.is_dirty(split_id) && !g.is_dirty(skin_id) && !g.is_dirty(tex_id),
              "upstream nodes must stay clean after Hydration edit");
    PF_EXPECT(!g.is_dirty(sib_hyd_id) && !g.is_dirty(sib_merge_id),
              "parallel sibling branch must stay clean after Hydration edit");
    PF_EXPECT(g.is_dirty(hyd_id) && g.is_dirty(merge_id),
              "Hydration and FrequencyMerge must be marked dirty");

    ExecutionStats inc_hyd_stats;
    auto inc_hyd_out = g.execute(merge_id, "image", *backend, host_pool, opts, &inc_hyd_stats);
    PF_EXPECT(inc_hyd_out != nullptr, "incremental hydration output null");
    PF_EXPECT(inc_hyd_stats.nodes_executed == 2,
              "Hydration edit expected 2 executed nodes, got " + std::to_string(inc_hyd_stats.nodes_executed));
    PF_EXPECT(inc_hyd_stats.nodes_cached == 4,
              "Hydration edit expected 4 cached nodes, got " + std::to_string(inc_hyd_stats.nodes_cached));
    PF_EXPECT(inc_hyd_stats.executed_nodes.size() == 2 &&
                  inc_hyd_stats.executed_nodes[0] == hyd_id &&
                  inc_hyd_stats.executed_nodes[1] == merge_id,
              "only Hydration and FrequencyMerge should appear in executed_nodes");
    PF_EXPECT(src_node->execution_count() == 1 && split_node->execution_count() == 1 &&
                  skin_node->execution_count() == 1 && tex_node->execution_count() == 1 &&
                  sib_hyd_node->execution_count() == 1 && sib_merge_node->execution_count() == 1,
              "upstream and sibling execution_count must remain unchanged");
    PF_EXPECT(hyd_node->execution_count() == 2 && merge_node->execution_count() == 2,
              "Hydration and FrequencyMerge execution_count must be 2");

    // Re-running sibling branch must remain 100% cached.
    ExecutionStats sib_warm_stats;
    auto sib_after = g.execute(sib_merge_id, "image", *backend, host_pool, opts, &sib_warm_stats);
    PF_EXPECT(sib_warm_stats.nodes_executed == 0 && sib_warm_stats.nodes_cached == 4,
              "sibling branch should remain completely cached");
    PF_EXPECT(compare_images(*sib_copy, *sib_after).max_abs_diff == 0.0f,
              "sibling branch output changed unexpectedly");

    // Incremental output must actually differ from cold output and match fresh full recompute (< 1e-6f).
    auto inc_hyd_copy = inc_hyd_out->clone();
    PF_EXPECT(compare_images(*cold_copy, *inc_hyd_copy).max_abs_diff > 1e-4f,
              "Hydration edit produced no measurable output change");

    ExecuteOptions full_opts = opts;
    full_opts.force_full_recompute = true;
    auto full_hyd_out = g.execute(merge_id, "image", *backend, host_pool, full_opts, nullptr);
    const auto diff_hyd = compare_images(*inc_hyd_copy, *full_hyd_out);
    PF_EXPECT(diff_hyd.max_abs_diff < 1e-6f,
              "Hydration incremental vs full recompute max_abs_diff=" + std::to_string(diff_hyd.max_abs_diff));

    // 4. Modify TextureEnhance.strength: Source, Split, Skin, and Sibling stay cached; only Tex, Hyd, Merge run.
    const uint64_t base_src = src_node->execution_count();
    const uint64_t base_split = split_node->execution_count();
    const uint64_t base_skin = skin_node->execution_count();
    const uint64_t base_tex = tex_node->execution_count();
    const uint64_t base_hyd = hyd_node->execution_count();
    const uint64_t base_merge = merge_node->execution_count();
    const uint64_t base_sib_hyd = sib_hyd_node->execution_count();
    const uint64_t base_sib_merge = sib_merge_node->execution_count();

    PF_EXPECT(g.set_param(tex_id, "strength", 0.95f), "modifying TextureEnhance.strength should return true");
    PF_EXPECT(!g.is_dirty(src_id) && !g.is_dirty(split_id) && !g.is_dirty(skin_id) &&
                  !g.is_dirty(sib_hyd_id) && !g.is_dirty(sib_merge_id),
              "upstream & sibling nodes must stay clean after TextureEnhance edit");
    PF_EXPECT(g.is_dirty(tex_id) && g.is_dirty(hyd_id) && g.is_dirty(merge_id),
              "TextureEnhance, Hydration, and Merge must be dirty");

    ExecutionStats inc_tex_stats;
    auto inc_tex_out = g.execute(merge_id, "image", *backend, host_pool, opts, &inc_tex_stats);
    PF_EXPECT(inc_tex_out != nullptr, "incremental texture output null");
    PF_EXPECT(inc_tex_stats.nodes_executed == 3 && inc_tex_stats.nodes_cached == 3,
              "TextureEnhance edit expected 3 executed and 3 cached nodes, got exec=" +
                  std::to_string(inc_tex_stats.nodes_executed) + " cached=" +
                  std::to_string(inc_tex_stats.nodes_cached));
    PF_EXPECT(src_node->execution_count() == base_src &&
                  split_node->execution_count() == base_split &&
                  skin_node->execution_count() == base_skin &&
                  sib_hyd_node->execution_count() == base_sib_hyd &&
                  sib_merge_node->execution_count() == base_sib_merge,
              "Source, Split, Skin, and Sibling must NOT re-execute on TextureEnhance edit");
    PF_EXPECT(tex_node->execution_count() == base_tex + 1 &&
                  hyd_node->execution_count() == base_hyd + 1 &&
                  merge_node->execution_count() == base_merge + 1,
              "TextureEnhance, Hydration, and Merge must each execute +1");

    auto inc_tex_copy = inc_tex_out->clone();
    auto full_tex_out = g.execute(merge_id, "image", *backend, host_pool, full_opts, nullptr);
    const auto diff_tex = compare_images(*inc_tex_copy, *full_tex_out);
    PF_EXPECT(diff_tex.max_abs_diff < 1e-6f,
              "TextureEnhance incremental vs full recompute max_abs_diff=" + std::to_string(diff_tex.max_abs_diff));
}

void test_enable_disable_bypass() {
    auto src = generate_synthetic_portrait(160, 120, 77);
    auto backend = create_cpu_backend(4);
    HostBufferPool host_pool;

    const auto specs3 = make_p15_effect_specs(3);
    auto pipe3 = build_portrait_pipeline(src, specs3, true, 4.0f);

    // Reference 2-effect pipeline without TextureEnhance (index 1).
    std::vector<EffectSpec> specs2 = {specs3[0], specs3[2]};
    auto pipe2 = build_portrait_pipeline(src, specs2, true, 4.0f);

    ExecuteOptions opts;
    opts.tile_size = 64;
    opts.ensure_host_output = true;

    auto out_all = pipe3.graph.execute(pipe3.output_id, pipe3.output_port, *backend, host_pool, opts);
    auto out_all_copy = out_all->clone();

    auto out_ref2 = pipe2.graph.execute(pipe2.output_id, pipe2.output_port, *backend, host_pool, opts);
    auto out_ref2_copy = out_ref2->clone();

    // Disable TextureEnhance and execute incrementally.
    const NodeId tex_id = pipe3.effect_ids[1];
    PF_EXPECT(pipe3.graph.set_enabled(tex_id, false), "disabling TextureEnhance should return true");
    ExecutionStats bypass_stats;
    auto out_disabled = pipe3.graph.execute(pipe3.output_id, pipe3.output_port, *backend, host_pool, opts, &bypass_stats);
    auto out_disabled_copy = out_disabled->clone();

    PF_EXPECT(bypass_stats.nodes_bypassed == 1,
              "expected 1 bypassed node, got " + std::to_string(bypass_stats.nodes_bypassed));
    const auto diff_vs_2 = compare_images(*out_disabled_copy, *out_ref2_copy);
    PF_EXPECT(diff_vs_2.max_abs_diff < 1e-6f,
              "bypassed 3-effect graph must equal 2-effect graph, max_abs_diff=" +
                  std::to_string(diff_vs_2.max_abs_diff));
    PF_EXPECT(compare_images(*out_disabled_copy, *out_all_copy).max_abs_diff > 1e-4f,
              "disabling TextureEnhance should produce measurable difference from all-enabled");

    // Re-enable TextureEnhance and verify exact restoration.
    PF_EXPECT(pipe3.graph.set_enabled(tex_id, true), "re-enabling TextureEnhance should return true");
    auto out_reenabled = pipe3.graph.execute(pipe3.output_id, pipe3.output_port, *backend, host_pool, opts);
    const auto diff_restored = compare_images(*out_reenabled, *out_all_copy);
    PF_EXPECT(diff_restored.max_abs_diff < 1e-6f,
              "re-enabled graph must match original output, max_abs_diff=" +
                  std::to_string(diff_restored.max_abs_diff));
}

void test_node_reordering() {
    auto src = generate_synthetic_portrait(160, 120, 88);
    auto backend = create_cpu_backend(4);
    HostBufferPool host_pool;

    // Initial order: Source -> Split -> SkinSmoothing -> TextureEnhance -> Merge
    ComputeGraph g;
    const NodeId src_id = g.add_node(std::make_shared<SourceNode>("Source", src));
    const NodeId split_id = g.add_node(std::make_shared<FrequencySplitNode>("Split", 4.0f));
    const NodeId skin_id = g.add_node(std::make_shared<SkinSmoothingNode>("Skin", 0.7f, 0.55f, 0.7f, 2, 4.0f));
    const NodeId tex_id = g.add_node(std::make_shared<TextureEnhanceNode>("Texture", 0.6f, 0.35f, 0.5f, 4.0f));
    const NodeId merge_id = g.add_node(std::make_shared<FrequencyMergeNode>("Merge", 1.0f));

    PF_EXPECT(g.connect(src_id, "image", split_id, "image"), "connect src->split");
    PF_EXPECT(g.connect(split_id, "low", skin_id, "low"), "connect split->skin low");
    PF_EXPECT(g.connect(split_id, "high", skin_id, "high"), "connect split->skin high");
    PF_EXPECT(g.connect(skin_id, "low", tex_id, "low"), "connect skin->tex low");
    PF_EXPECT(g.connect(skin_id, "high", tex_id, "high"), "connect skin->tex high");
    PF_EXPECT(g.connect(tex_id, "low", merge_id, "low"), "connect tex->merge low");
    PF_EXPECT(g.connect(tex_id, "high", merge_id, "high"), "connect tex->merge high");

    ExecuteOptions opts;
    opts.tile_size = 64;
    opts.ensure_host_output = true;

    ExecutionStats st1;
    auto out_skin_then_tex = g.execute(merge_id, "image", *backend, host_pool, opts, &st1);
    PF_EXPECT(out_skin_then_tex != nullptr, "order 1 output null");
    assert_image_valid_rgba01(*out_skin_then_tex, "skin->tex output");
    PF_EXPECT(find_index(st1.executed_nodes, skin_id) < find_index(st1.executed_nodes, tex_id),
              "order 1 must execute SkinSmoothing before TextureEnhance");

    // Rewire order: Source -> Split -> TextureEnhance -> SkinSmoothing -> Merge
    PF_EXPECT(g.disconnect(skin_id, "low") && g.disconnect(skin_id, "high"), "disconnect skin");
    PF_EXPECT(g.disconnect(tex_id, "low") && g.disconnect(tex_id, "high"), "disconnect tex");
    PF_EXPECT(g.disconnect(merge_id, "low") && g.disconnect(merge_id, "high"), "disconnect merge");

    PF_EXPECT(g.connect(split_id, "low", tex_id, "low"), "rewire split->tex low");
    PF_EXPECT(g.connect(split_id, "high", tex_id, "high"), "rewire split->tex high");
    PF_EXPECT(g.connect(tex_id, "low", skin_id, "low"), "rewire tex->skin low");
    PF_EXPECT(g.connect(tex_id, "high", skin_id, "high"), "rewire tex->skin high");
    PF_EXPECT(g.connect(skin_id, "low", merge_id, "low"), "rewire skin->merge low");
    PF_EXPECT(g.connect(skin_id, "high", merge_id, "high"), "rewire skin->merge high");

    const auto topo = g.topological_order();
    PF_EXPECT(find_index(topo, tex_id) < find_index(topo, skin_id),
              "reordered topological_order must place TextureEnhance before SkinSmoothing");

    ExecutionStats st2;
    auto out_tex_then_skin = g.execute(merge_id, "image", *backend, host_pool, opts, &st2);
    PF_EXPECT(out_tex_then_skin != nullptr, "order 2 output null");
    assert_image_valid_rgba01(*out_tex_then_skin, "tex->skin output");
    PF_EXPECT(find_index(st2.executed_nodes, tex_id) < find_index(st2.executed_nodes, skin_id),
              "order 2 must execute TextureEnhance before SkinSmoothing");
    PF_EXPECT(find_index(st2.executed_nodes, skin_id) < find_index(st2.executed_nodes, merge_id),
              "order 2 must execute SkinSmoothing before Merge");

    // Confirm reordered graph matches a freshly constructed Texture -> Skin graph.
    ComputeGraph ref_g;
    const NodeId r_src = ref_g.add_node(std::make_shared<SourceNode>("Source", src));
    const NodeId r_split = ref_g.add_node(std::make_shared<FrequencySplitNode>("Split", 4.0f));
    const NodeId r_tex = ref_g.add_node(std::make_shared<TextureEnhanceNode>("Texture", 0.6f, 0.35f, 0.5f, 4.0f));
    const NodeId r_skin = ref_g.add_node(std::make_shared<SkinSmoothingNode>("Skin", 0.7f, 0.55f, 0.7f, 2, 4.0f));
    const NodeId r_merge = ref_g.add_node(std::make_shared<FrequencyMergeNode>("Merge", 1.0f));
    ref_g.connect(r_src, "image", r_split, "image");
    ref_g.connect(r_split, "low", r_tex, "low");
    ref_g.connect(r_split, "high", r_tex, "high");
    ref_g.connect(r_tex, "low", r_skin, "low");
    ref_g.connect(r_tex, "high", r_skin, "high");
    ref_g.connect(r_skin, "low", r_merge, "low");
    ref_g.connect(r_skin, "high", r_merge, "high");

    auto ref_out = ref_g.execute(r_merge, "image", *backend, host_pool, opts);
    const auto diff_reordered = compare_images(*out_tex_then_skin, *ref_out);
    PF_EXPECT(diff_reordered.max_abs_diff < 1e-6f,
              "rewired graph must match fresh Texture->Skin graph, max_abs_diff=" +
                  std::to_string(diff_reordered.max_abs_diff));
}

void test_p0_segmented_timing_accounting() {
    auto src = generate_synthetic_portrait(256, 192, 99);
    HostBufferPool host_pool;
    const auto specs = make_p15_effect_specs(3);

    // 1. CPU backend segmented timing check.
    {
        auto cpu = create_cpu_backend(4);
        auto pipe = build_portrait_pipeline(src, specs, true, 4.0f);
        ExecuteOptions opts;
        opts.tile_size = 128;
        opts.ensure_host_output = true;
        ExecutionStats st;
        auto out = pipe.graph.execute(pipe.output_id, pipe.output_port, *cpu, host_pool, opts, &st);
        PF_EXPECT(out != nullptr, "CPU segmented timing output null");
        PF_EXPECT(st.total_ms > 0.0, "CPU total_ms must be > 0");
        PF_EXPECT(st.phases.compute_ms > 0.0, "CPU compute_ms must be > 0");
        PF_EXPECT(st.phases.composite_ms >= 0.0, "CPU composite_ms must be >= 0");
        PF_EXPECT(st.phases.h2d_ms == 0.0 && st.phases.d2h_ms == 0.0 && st.phases.sync_wait_ms == 0.0,
                  "CPU should report zero device transfer/sync phases");
        const double sum = st.phases.h2d_ms + st.phases.compute_ms + st.phases.composite_ms +
                           st.phases.d2h_ms + st.phases.sync_wait_ms + st.phases.graph_overhead_ms;
        PF_EXPECT(std::fabs(sum - st.total_ms) < 0.05,
                  "CPU phase sum (" + std::to_string(sum) + ") must match total_ms (" +
                      std::to_string(st.total_ms) + ")");
    }

    // 2. OpenCL backend segmented timing check (cold upload, GPU-only no D2H, and readback D2H).
    auto ocl = create_opencl_backend();
    if (ocl && ocl->is_available()) {
        verify_gpu_segmented_timing(*ocl, src, specs, host_pool, "OpenCL");
    }

    // 3. Vulkan backend segmented timing check (cold upload, GPU-only no D2H, and readback D2H).
    auto vk = create_vulkan_backend();
    if (vk && vk->is_available()) {
        verify_gpu_segmented_timing(*vk, src, specs, host_pool, "Vulkan");
    } else {
        PF_EXPECT(vk != nullptr && !vk->unavailability_reason().empty(),
                  "unavailable Vulkan backend must provide unavailability_reason()");
    }
}

}  // namespace portraitflow_tests
