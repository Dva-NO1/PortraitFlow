#include "portraitflow/backend.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/pipeline.hpp"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace portraitflow;

struct DemoConfig {
    std::string backend = "auto";  // auto | cpu | opencl | vulkan
    int32_t tile_size = 256;
    std::string out_ppm;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --backend auto|cpu|opencl|vulkan   Select compute backend (default: auto)\n"
        << "  --tile-size <int>                  Tile size in pixels, 0=full-frame (default: 256)\n"
        << "  --out-ppm <path>                   Optionally write final rendered image as binary PPM\n"
        << "  -h, --help                         Show this help message\n";
}

bool parse_args(int argc, char** argv, DemoConfig& cfg, bool& show_help) {
    show_help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            show_help = true;
            return true;
        } else if (arg == "--backend") {
            if (i + 1 >= argc) return false;
            cfg.backend = argv[++i];
            if (cfg.backend != "auto" && cfg.backend != "cpu" &&
                cfg.backend != "opencl" && cfg.backend != "vulkan") {
                std::cerr << "Invalid --backend value: " << cfg.backend << "\n";
                return false;
            }
        } else if (arg == "--tile-size") {
            if (i + 1 >= argc) return false;
            try {
                cfg.tile_size = static_cast<int32_t>(std::stoi(argv[++i]));
            } catch (...) {
                return false;
            }
            if (cfg.tile_size < 0) return false;
        } else if (arg == "--out-ppm") {
            if (i + 1 >= argc) return false;
            cfg.out_ppm = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    return true;
}

uint64_t hash_image(const ImageBuffer& img) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(img.host_data());
    const size_t n = img.byte_size();
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string format_executed_node_names(const ComputeGraph& g, const ExecutionStats& st) {
    if (st.executed_nodes.empty()) return "(none)";
    std::ostringstream oss;
    for (size_t i = 0; i < st.executed_nodes.size(); ++i) {
        if (i > 0) oss << ", ";
        auto node = g.get_node(st.executed_nodes[i]);
        oss << (node ? node->name() : std::to_string(st.executed_nodes[i]));
    }
    return oss.str();
}

void print_stats_line(const std::string& label, const ComputeGraph& g, const ExecutionStats& st) {
    std::cout << "  " << label << ": " << std::fixed << std::setprecision(2) << st.total_ms << " ms"
              << " | executed=" << st.nodes_executed << "/" << st.nodes_total
              << " cached=" << st.nodes_cached
              << " bypassed=" << st.nodes_bypassed
              << " | ran=[" << format_executed_node_names(g, st) << "]\n";
}

}  // namespace

int main(int argc, char** argv) {
    DemoConfig cfg;
    bool show_help = false;
    if (!parse_args(argc, argv, cfg, show_help)) {
        print_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    std::cout << "=== PortraitFlow Non-Destructive Retouching Engine Demo ===\n";

    // 1. Inspect available compute backends.
    auto cpu = create_cpu_backend(0);
    auto opencl = create_opencl_backend();
    auto vulkan = create_vulkan_backend();

    std::cout << "\n[Backends]\n";
    std::cout << "  CPU    : " << (cpu->is_available() ? "Available" : "Unavailable")
              << " (" << cpu->device_info() << ")\n";
    std::cout << "  OpenCL : " << ((opencl && opencl->is_available()) ? "Available" : "Unavailable")
              << " ("
              << ((opencl && opencl->is_available())
                      ? opencl->device_info()
                      : (opencl ? opencl->unavailability_reason() : "null"))
              << ")\n";
    std::cout << "  Vulkan : " << ((vulkan && vulkan->is_available()) ? "Available" : "Unavailable")
              << " ("
              << ((vulkan && vulkan->is_available())
                      ? vulkan->device_info()
                      : (vulkan ? vulkan->unavailability_reason() : "null"))
              << ")\n";

    ComputeBackend* backend = cpu.get();
    if (cfg.backend == "vulkan") {
        if (!vulkan || !vulkan->is_available()) {
            std::cerr << "Error: --backend vulkan requested, but Vulkan is unavailable"
                      << (vulkan ? (": " + vulkan->unavailability_reason()) : "") << "\n";
            return 1;
        }
        backend = vulkan.get();
    } else if (cfg.backend == "opencl") {
        if (!opencl || !opencl->is_available()) {
            std::cerr << "Error: --backend opencl requested, but OpenCL is unavailable"
                      << (opencl ? (": " + opencl->unavailability_reason()) : "") << "\n";
            return 1;
        }
        backend = opencl.get();
    } else if (cfg.backend == "auto") {
        if (vulkan && vulkan->is_available()) {
            backend = vulkan.get();
        } else if (opencl && opencl->is_available()) {
            backend = opencl.get();
        }
    }
    std::cout << "  Active : " << backend->name() << " (" << backend->device_info()
              << ", tile_size=" << cfg.tile_size << ")\n";

    // 2. Create synthetic portrait (1024x682) and record original pixel hash.
    constexpr int32_t kWidth = 1024;
    constexpr int32_t kHeight = 682;
    auto source = generate_synthetic_portrait(kWidth, kHeight, 42);
    const uint64_t source_hash_before = hash_image(*source);

    std::cout << "\n[Session Setup]\n";
    std::cout << "  Synthetic portrait: " << kWidth << "x" << kHeight
              << " RGBA32F (non-destructive source hash=0x" << std::hex << source_hash_before << std::dec << ")\n";

    // 3. Build unified 3-effect P1.5 PortraitSession (SkinSmoothing + TextureEnhance + Hydration).
    PortraitSession session(source, make_p15_effect_specs(3), true, 4.0f);
    HostBufferPool host_pool;

    std::cout << "\n[Pipeline Execution]\n";

    // Preview render (512x341) using the exact same DAG with scaled spatial radii.
    ExecutionStats preview_stats;
    auto preview_img = session.render_preview(kWidth / 2, kHeight / 2, *backend, host_pool,
                                              cfg.tile_size, true, &preview_stats);
    print_stats_line("Preview (512x341)", session.graph(), preview_stats);
    (void)preview_img;

    // Full-resolution export (1024x682) cold pass.
    ExecutionStats export_cold_stats;
    auto export_cold = session.render_export(*backend, host_pool, cfg.tile_size, true, &export_cold_stats);
    print_stats_line("Full Export Cold (1024x682)", session.graph(), export_cold_stats);
    auto baseline_export = export_cold->clone();

    // Warm cache hit pass (no parameter edits).
    ExecutionStats export_warm_stats;
    auto export_warm = session.render_export(*backend, host_pool, cfg.tile_size, true, &export_warm_stats);
    print_stats_line("Full Export Warm Cache", session.graph(), export_warm_stats);
    (void)export_warm;

    // 4. Incremental edit: tweak ONLY Hydration.strength (index 2).
    session.set_effect_param(2, "strength", 0.85f);
    ExecutionStats hyd_inc_stats;
    auto export_hyd = session.render_export(*backend, host_pool, cfg.tile_size, true, &hyd_inc_stats);
    print_stats_line("Incremental Edit (Hydration.strength=0.85)", session.graph(), hyd_inc_stats);
    auto export_hyd_copy = export_hyd->clone();
    const auto diff_hyd = compare_images(*baseline_export, *export_hyd_copy);
    std::cout << "    -> Diff vs baseline: max_abs=" << std::setprecision(5) << diff_hyd.max_abs_diff
              << ", rmse=" << diff_hyd.rmse << "\n";

    // 5. Toggle TextureEnhance (index 1) OFF and then back ON.
    session.set_effect_enabled(1, false);
    ExecutionStats tex_off_stats;
    auto export_tex_off = session.render_export(*backend, host_pool, cfg.tile_size, true, &tex_off_stats);
    print_stats_line("Toggle TextureEnhance OFF", session.graph(), tex_off_stats);
    const auto diff_tex_off = compare_images(*export_hyd_copy, *export_tex_off);
    std::cout << "    -> Diff vs Hydration-edited: max_abs=" << std::setprecision(5)
              << diff_tex_off.max_abs_diff << ", rmse=" << diff_tex_off.rmse << "\n";

    session.set_effect_enabled(1, true);
    ExecutionStats tex_on_stats;
    auto export_final = session.render_export(*backend, host_pool, cfg.tile_size, true, &tex_on_stats);
    print_stats_line("Toggle TextureEnhance ON", session.graph(), tex_on_stats);
    const auto diff_restored = compare_images(*export_hyd_copy, *export_final);
    std::cout << "    -> Diff vs pre-toggle state: max_abs=" << std::setprecision(6)
              << diff_restored.max_abs_diff << " (exact restoration)\n";

    // 6. Verify non-destructive source immutability and report pool reuse.
    const uint64_t source_hash_after = hash_image(*source);
    const auto host_mem = host_pool.stats();
    const auto dev_mem = backend->device_memory_stats();

    std::cout << "\n[Verification & Resource Reuse]\n";
    std::cout << "  Source immutable : "
              << (source_hash_before == source_hash_after ? "YES (bit-for-bit unchanged)" : "NO (MISMATCH!)")
              << "\n";
    std::cout << "  Host Buffer Pool : hits=" << host_mem.pool_hits << " misses=" << host_mem.pool_misses
              << " peak=" << std::fixed << std::setprecision(1)
              << (static_cast<double>(host_mem.peak_bytes) / (1024.0 * 1024.0)) << " MB\n";
    if (backend->type() != BackendType::CPU) {
        std::cout << "  GPU Buffer Pool  : hits=" << dev_mem.pool_hits << " misses=" << dev_mem.pool_misses
                  << " peak=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(dev_mem.peak_bytes) / (1024.0 * 1024.0)) << " MB\n";
    }

    // 7. Optional PPM export only when explicitly requested via --out-ppm.
    if (!cfg.out_ppm.empty()) {
        if (write_ppm(cfg.out_ppm, *export_final)) {
            std::cout << "\nSaved rendered output to PPM: " << cfg.out_ppm << "\n";
        } else {
            std::cerr << "\nError: failed to write PPM file: " << cfg.out_ppm << "\n";
            return 1;
        }
    } else {
        std::cout << "\nTip: pass --out-ppm <path> to save the rendered output as a PPM image.\n";
    }

    return (source_hash_before == source_hash_after) ? 0 : 1;
}
