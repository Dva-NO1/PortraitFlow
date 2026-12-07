#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace portraitflow_tests {

// tests/test_graph_incremental.cpp
void test_dag_cycle_detection_and_topological_order();
void test_non_destructive_source_immutability();
void test_incremental_recomputation_and_sibling_isolation();
void test_enable_disable_bypass();
void test_node_reordering();
void test_p0_segmented_timing_accounting();

// tests/test_tiling.cpp
void test_tile_scheduler_partition();
void test_cpu_tiling_zero_seam();
void test_roi_crop_consistency();
void test_opencl_tiling_zero_seam();
void test_vulkan_tiling_zero_seam();

// tests/test_memory_pool.cpp
void test_host_buffer_pool_reuse();
void test_graph_host_pool_reuse_and_bounded_peak();
void test_opencl_pool_reuse_and_gpu_residency();
void test_vulkan_pool_reuse_and_gpu_residency();
void test_vram_budget_and_multistage_reuse();

// tests/test_operators_backends.cpp
void test_p15_operators_effect_and_identity();
void test_vulkan_backend_and_three_way_parity();
void test_session_preview_and_export_consistency();
void test_opencl_cpu_numerical_parity();

// tests/test_p2_full_pipeline.cpp
void test_p2_color_ops_and_masks();
void test_p2_geometry_warp_tiling_and_backends();
void test_p2_operator_fusion_parity();
void test_p2_image_io_and_raw_dng();
void test_p2_cnn_face_detection_and_end_to_end();

// tests/test_p3_pipeline.cpp
void test_p3_json_session_roundtrip();
void test_p3_color_management_and_icc_roundtrip();
void test_p3_multi_level_cache_and_invalidation();
void test_p3_priority_async_scheduler_and_batch_pool_watermarks();

// tests/test_hybrid_execution.cpp
void test_hybrid_three_mode_output_parity();
void test_hybrid_zero_seam_cross_device_tiling();
void test_hybrid_dirty_propagation_and_cache_reuse();
void test_hybrid_threshold_fallback_and_cost_model();

}  // namespace portraitflow_tests

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };

    const std::vector<TestCase> tests = {
        {"graph/dag_cycle_detection_and_topological_order",
         &portraitflow_tests::test_dag_cycle_detection_and_topological_order},
        {"graph/non_destructive_source_immutability",
         &portraitflow_tests::test_non_destructive_source_immutability},
        {"graph/incremental_recomputation_and_sibling_isolation",
         &portraitflow_tests::test_incremental_recomputation_and_sibling_isolation},
        {"graph/enable_disable_bypass",
         &portraitflow_tests::test_enable_disable_bypass},
        {"graph/node_reordering",
         &portraitflow_tests::test_node_reordering},
        {"graph/p0_segmented_timing_accounting",
         &portraitflow_tests::test_p0_segmented_timing_accounting},

        {"tiling/tile_scheduler_partition",
         &portraitflow_tests::test_tile_scheduler_partition},
        {"tiling/cpu_tiling_zero_seam",
         &portraitflow_tests::test_cpu_tiling_zero_seam},
        {"tiling/roi_crop_consistency",
         &portraitflow_tests::test_roi_crop_consistency},
        {"tiling/opencl_tiling_zero_seam",
         &portraitflow_tests::test_opencl_tiling_zero_seam},
        {"tiling/vulkan_tiling_zero_seam",
         &portraitflow_tests::test_vulkan_tiling_zero_seam},

        {"memory_pool/host_buffer_pool_reuse",
         &portraitflow_tests::test_host_buffer_pool_reuse},
        {"memory_pool/graph_host_pool_reuse_and_bounded_peak",
         &portraitflow_tests::test_graph_host_pool_reuse_and_bounded_peak},
        {"memory_pool/opencl_pool_reuse_and_gpu_residency",
         &portraitflow_tests::test_opencl_pool_reuse_and_gpu_residency},
        {"memory_pool/vulkan_pool_reuse_and_gpu_residency",
         &portraitflow_tests::test_vulkan_pool_reuse_and_gpu_residency},
        {"memory_pool/vram_budget_and_multistage_reuse",
         &portraitflow_tests::test_vram_budget_and_multistage_reuse},

        {"operators_backends/p15_operators_effect_and_identity",
         &portraitflow_tests::test_p15_operators_effect_and_identity},
        {"operators_backends/vulkan_backend_and_three_way_parity",
         &portraitflow_tests::test_vulkan_backend_and_three_way_parity},
        {"operators_backends/session_preview_and_export_consistency",
         &portraitflow_tests::test_session_preview_and_export_consistency},
        {"operators_backends/opencl_cpu_numerical_parity",
         &portraitflow_tests::test_opencl_cpu_numerical_parity},

        {"p2_full/color_ops_and_masks",
         &portraitflow_tests::test_p2_color_ops_and_masks},
        {"p2_full/geometry_warp_tiling_and_backends",
         &portraitflow_tests::test_p2_geometry_warp_tiling_and_backends},
        {"p2_full/operator_fusion_parity",
         &portraitflow_tests::test_p2_operator_fusion_parity},
        {"p2_full/image_io_and_raw_dng",
         &portraitflow_tests::test_p2_image_io_and_raw_dng},
        {"p2_full/cnn_face_detection_and_end_to_end",
         &portraitflow_tests::test_p2_cnn_face_detection_and_end_to_end},

        {"p3_pipeline/json_session_roundtrip",
         &portraitflow_tests::test_p3_json_session_roundtrip},
        {"p3_pipeline/color_management_and_icc_roundtrip",
         &portraitflow_tests::test_p3_color_management_and_icc_roundtrip},
        {"p3_pipeline/multi_level_cache_and_invalidation",
         &portraitflow_tests::test_p3_multi_level_cache_and_invalidation},
        {"p3_pipeline/priority_async_scheduler_and_batch_pool_watermarks",
         &portraitflow_tests::test_p3_priority_async_scheduler_and_batch_pool_watermarks},

        {"hybrid/three_mode_output_parity",
         &portraitflow_tests::test_hybrid_three_mode_output_parity},
        {"hybrid/zero_seam_cross_device_tiling",
         &portraitflow_tests::test_hybrid_zero_seam_cross_device_tiling},
        {"hybrid/dirty_propagation_and_cache_reuse",
         &portraitflow_tests::test_hybrid_dirty_propagation_and_cache_reuse},
        {"hybrid/threshold_fallback_and_cost_model",
         &portraitflow_tests::test_hybrid_threshold_fallback_and_cost_model},
    };

    std::cout << "=== PortraitFlow Unit Test Suite (" << tests.size() << " tests) ===\n";

    int passed = 0;
    int failed = 0;
    const auto suite_start = std::chrono::steady_clock::now();

    for (const auto& tc : tests) {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            tc.fn();
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[PASS] " << tc.name << " (" << std::fixed << std::setprecision(2)
                      << ms << " ms)\n";
            ++passed;
        } catch (const std::exception& ex) {
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cerr << "[FAIL] " << tc.name << " (" << std::fixed << std::setprecision(2)
                      << ms << " ms): " << ex.what() << "\n";
            ++failed;
        } catch (...) {
            std::cerr << "[FAIL] " << tc.name << ": unknown non-std exception\n";
            ++failed;
        }
    }

    const auto suite_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(suite_end - suite_start).count();

    std::cout << "=== Summary: " << passed << " passed, " << failed << " failed, "
              << tests.size() << " total (" << std::fixed << std::setprecision(2)
              << total_ms << " ms) ===\n";

    return failed == 0 ? 0 : 1;
}
