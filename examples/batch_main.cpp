#include "portraitflow/backend.hpp"
#include "portraitflow/cache.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace portraitflow;
namespace fs = std::filesystem;

struct BatchCliConfig {
    int32_t count = 8;
    int32_t width = 1280;
    int32_t height = 854;
    std::string backend = "auto";
    int32_t prefetch = 2;
    int32_t inject_previews = 4;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --count <N>                   Number of synthetic batch images (default: 8)\n"
        << "  --w <W>                       Image width in pixels (default: 1280)\n"
        << "  --h <H>                       Image height in pixels (default: 854)\n"
        << "  --backend auto|cpu|opencl|vulkan\n"
        << "                                Compute backend selection (default: auto)\n"
        << "  --prefetch <K>                Prefetch-ahead window in items (default: 2)\n"
        << "  --inject-previews <M>         Concurrent InteractivePreview tasks to inject (default: 4)\n"
        << "  -h, --help                    Show this help message\n";
}

bool parse_int32_arg(int argc, char** argv, int& idx, int32_t& out) {
    if (idx + 1 >= argc) {
        return false;
    }
    try {
        out = static_cast<int32_t>(std::stoi(argv[++idx]));
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_args(int argc, char** argv, BatchCliConfig& cfg, bool& show_help) {
    show_help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            show_help = true;
            return true;
        } else if (arg == "--count") {
            if (!parse_int32_arg(argc, argv, i, cfg.count)) return false;
        } else if (arg == "--w") {
            if (!parse_int32_arg(argc, argv, i, cfg.width)) return false;
        } else if (arg == "--h") {
            if (!parse_int32_arg(argc, argv, i, cfg.height)) return false;
        } else if (arg == "--backend") {
            if (i + 1 >= argc) return false;
            cfg.backend = argv[++i];
            if (cfg.backend != "auto" && cfg.backend != "cpu" &&
                cfg.backend != "opencl" && cfg.backend != "vulkan") {
                std::cerr << "Invalid --backend value: " << cfg.backend << "\n";
                return false;
            }
        } else if (arg == "--prefetch") {
            if (!parse_int32_arg(argc, argv, i, cfg.prefetch)) return false;
        } else if (arg == "--inject-previews") {
            if (!parse_int32_arg(argc, argv, i, cfg.inject_previews)) return false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }

    if (cfg.count <= 0 || cfg.width <= 0 || cfg.height <= 0 ||
        cfg.prefetch < 0 || cfg.inject_previews < 0) {
        std::cerr << "Invalid parameters: --count/--w/--h must be > 0, --prefetch/--inject-previews >= 0.\n";
        return false;
    }
    return true;
}

double bytes_to_mb(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    BatchCliConfig cfg;
    bool show_help = false;
    if (!parse_args(argc, argv, cfg, show_help)) {
        print_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    auto cpu = create_cpu_backend(0);
    auto opencl = create_opencl_backend();
    auto vulkan = create_vulkan_backend();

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

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("portraitflow_batch_" + std::to_string(stamp));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    if (!fs::create_directories(tmp_dir, ec)) {
        std::cerr << "Error: failed to create temporary directory '" << tmp_dir.string() << "'\n";
        return 1;
    }
    TempDirGuard tmp_guard{tmp_dir};

    std::cout << "=== PortraitFlow Batch Processor & Priority Scheduler CLI ===\n";
    std::cout << "  Backend          : " << backend->name() << " (" << backend->device_info() << ")\n";
    std::cout << "  Batch Config     : count=" << cfg.count
              << ", resolution=" << cfg.width << "x" << cfg.height
              << ", prefetch=" << cfg.prefetch
              << ", inject_previews=" << cfg.inject_previews << "\n";

    const auto gen_t0 = std::chrono::steady_clock::now();
    ImagePtr base_portrait = generate_detectable_synthetic_portrait(cfg.width, cfg.height, 42);
    if (!base_portrait) {
        std::cerr << "Error: failed to generate synthetic portrait.\n";
        return 1;
    }

    const bool can_write_dng =
#if PORTRAITFLOW_ENABLE_LIBRAW
        (cfg.width >= 16 && cfg.height >= 16 && (cfg.width % 2 == 0) && (cfg.height % 2 == 0));
#else
        false;
#endif

    std::vector<BatchItemSpec> items;
    items.reserve(static_cast<size_t>(cfg.count));
    size_t png_count = 0;
    size_t dng_count = 0;

    for (int32_t i = 0; i < cfg.count; ++i) {
        BatchItemSpec spec;
        const bool use_dng = can_write_dng && (i % 4 == 0);
        if (use_dng) {
            spec.input_path = (tmp_dir / ("input_" + std::to_string(i) + ".dng")).string();
            if (!write_synthetic_bayer_dng(spec.input_path, cfg.width, cfg.height,
                                           42u + static_cast<uint32_t>(i))) {
                std::cerr << "Error: failed to write synthetic DNG '" << spec.input_path << "'\n";
                return 1;
            }
            ++dng_count;
        } else {
            spec.input_path = (tmp_dir / ("input_" + std::to_string(i) + ".png")).string();
            if (!save_image_file(spec.input_path, *base_portrait, ColorSpace::SRGB)) {
                std::cerr << "Error: failed to write synthetic PNG '" << spec.input_path << "'\n";
                return 1;
            }
            ++png_count;
        }
        spec.output_path = (tmp_dir / ("output_" + std::to_string(i) + ".jpg")).string();
        items.push_back(std::move(spec));
    }
    const double prep_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_t0).count();
    std::cout << "  Synthetic Inputs : " << png_count << " PNG + " << dng_count << " DNG"
              << " prepared in " << std::fixed << std::setprecision(1) << prep_ms << " ms\n";

    const std::vector<EffectSpec> effects = make_p2_effect_specs(10);
    MultiLevelCache cache;
    AsyncTaskScheduler scheduler(2);

    const int32_t prev_w = std::max<int32_t>(1, cfg.width / 2);
    const int32_t prev_h = std::max<int32_t>(1, cfg.height / 2);
    ImagePtr preview_src = resize_bilinear_cpu(*base_portrait, prev_w, prev_h);
    HostBufferPool fg_pool;

    std::atomic<bool> batch_done{false};
    std::vector<double> preview_e2e_ms;
    std::mutex preview_mutex;

    std::thread preview_injector([&]() {
        if (cfg.inject_previews <= 0) {
            return;
        }
        for (int32_t p = 0; p < cfg.inject_previews && !batch_done.load(std::memory_order_acquire); ++p) {
            std::this_thread::sleep_for(std::chrono::milliseconds(p == 0 ? 4 : 12));
            if (batch_done.load(std::memory_order_acquire)) {
                break;
            }
            const auto t0 = std::chrono::steady_clock::now();
            auto task_pair = scheduler.submit(
                TaskPriority::InteractivePreview,
                [&](const CancellationToken&) {
                    PortraitSession sess(preview_src, make_p2_effect_specs(3), true, 4.0f, false);
                    sess.set_effect_param(1, "warmth", 0.14f + 0.03f * static_cast<float>(p));
                    sess.render_export(*backend, fg_pool, 256, true, nullptr, false);
                });
            task_pair.first.wait();
            const double elapsed =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::lock_guard<std::mutex> lock(preview_mutex);
            preview_e2e_ms.push_back(elapsed);
        }
    });

    const BatchReport report = BatchProcessor::run_batch(
        items,
        effects,
        *backend,
        cache,
        &scheduler,
        ColorSpace::DisplayP3,
        true,
        true,
        256,
        static_cast<size_t>(cfg.prefetch),
        true);

    batch_done.store(true, std::memory_order_release);
    preview_injector.join();
    scheduler.wait_all();

    const SchedulerStats sstats = scheduler.stats();
    const MultiLevelCacheStats cstats = cache.stats();

    const double throughput_ips = (report.total_wall_ms > 1e-6)
                                      ? (static_cast<double>(report.succeeded) * 1000.0 / report.total_wall_ms)
                                      : 0.0;

    double e2e_mean_ms = 0.0;
    double e2e_max_ms = 0.0;
    if (!preview_e2e_ms.empty()) {
        double sum = 0.0;
        for (double v : preview_e2e_ms) {
            sum += v;
            if (v > e2e_max_ms) {
                e2e_max_ms = v;
            }
        }
        e2e_mean_ms = sum / static_cast<double>(preview_e2e_ms.size());
    }

    std::cout << "\n+----------------------------------+--------------------------------+\n";
    std::cout << "| Telemetry Metric                 | Value                          |\n";
    std::cout << "+----------------------------------+--------------------------------+\n";
    auto print_row = [](const std::string& name, const std::string& val) {
        std::cout << "| " << std::left << std::setw(32) << name
                  << " | " << std::right << std::setw(30) << val << " |\n";
    };

    auto fmt_d = [](double v, int prec) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(prec) << v;
        return oss.str();
    };

    print_row("Processed (ok / fail / total)",
              std::to_string(report.succeeded) + " / " + std::to_string(report.failed) +
                  " / " + std::to_string(report.total_items));
    print_row("Wall Time", fmt_d(report.total_wall_ms, 2) + " ms");
    print_row("Throughput", fmt_d(throughput_ips, 2) + " img/s");
    print_row("L1 Prefetch Hits (cache hits)",
              std::to_string(report.l1_prefetch_hits) + " (" + std::to_string(cstats.l1_hits) + ")");
    print_row("L2 Prefetch Hits (cache hits)",
              std::to_string(report.l2_prefetch_hits) + " (" + std::to_string(cstats.l2_hits) + ")");
    print_row("Host Pool Peak / Hit Rate",
              fmt_d(bytes_to_mb(report.peak_host_pool_bytes), 2) + " MB / " +
                  fmt_d(report.host_pool_hit_rate * 100.0, 1) + "%");
    print_row("Device Pool Peak / Hit Rate",
              fmt_d(bytes_to_mb(report.peak_device_pool_bytes), 2) + " MB / " +
                  fmt_d(report.device_pool_hit_rate * 100.0, 1) + "%");
    print_row("Interactive Queue Wait (mean)", fmt_d(sstats.mean_interactive_wait_ms, 2) + " ms");
    print_row("Interactive Queue Wait (max)", fmt_d(report.max_interactive_wait_ms, 2) + " ms");
    print_row("Interactive Preemptions", std::to_string(sstats.high_priority_preemptions));
    if (!preview_e2e_ms.empty()) {
        print_row("Preview E2E (mean / max)",
                  fmt_d(e2e_mean_ms, 2) + " / " + fmt_d(e2e_max_ms, 2) + " ms (" +
                      std::to_string(preview_e2e_ms.size()) + "x)");
    }
    std::cout << "+----------------------------------+--------------------------------+\n";

    if (!report.errors.empty()) {
        std::cerr << "\nBatch errors:\n";
        for (const std::string& err : report.errors) {
            std::cerr << "  - " << err << "\n";
        }
    }

    fg_pool.clear();
    backend->clear_pool();
    return (report.failed == 0 && report.succeeded == report.total_items) ? 0 : 1;
}
