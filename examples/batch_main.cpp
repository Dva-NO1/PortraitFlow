#include "portraitflow/backend.hpp"
#include "portraitflow/cache.hpp"
#include "portraitflow/color_management.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <future>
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
    std::string mode = "auto";
    float hybrid_threshold_ms = 0.0f;
    bool mode_explicit = false;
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
        << "  --mode auto|cpu|gpu|hybrid    Execution mode (default: auto)\n"
        << "  --hybrid-threshold <float_ms> Hybrid min benefit ms (0=1.5ms default, <0=0ms forced)\n"
        << "  --prefetch <K>                Prefetch-ahead window in items (default: 2)\n"
        << "  --inject-previews <M>         Concurrent InteractivePreview tasks to inject (default: 4)\n"
        << "  -h, --help                    Show this help message\n";
}

ExecutionMode parse_execution_mode(const std::string& mode) {
    if (mode == "cpu") return ExecutionMode::CPU;
    if (mode == "gpu") return ExecutionMode::GPU;
    if (mode == "hybrid") return ExecutionMode::Hybrid;
    return ExecutionMode::Auto;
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

bool parse_float_arg(int argc, char** argv, int& idx, float& out) {
    if (idx + 1 >= argc) {
        return false;
    }
    const std::string val = argv[++idx];
    try {
        size_t pos = 0;
        out = std::stof(val, &pos);
        return pos == val.size() && std::isfinite(out);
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
        } else if (arg == "--mode") {
            if (i + 1 >= argc) return false;
            cfg.mode = argv[++i];
            if (cfg.mode != "auto" && cfg.mode != "cpu" &&
                cfg.mode != "gpu" && cfg.mode != "hybrid") {
                std::cerr << "Invalid --mode value: " << cfg.mode << "\n";
                return false;
            }
            cfg.mode_explicit = true;
        } else if (arg == "--hybrid-threshold") {
            if (!parse_float_arg(argc, argv, i, cfg.hybrid_threshold_ms)) {
                std::cerr << "Invalid --hybrid-threshold value.\n";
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

    ComputeBackend* gpu_backend = nullptr;
    if (cfg.backend == "vulkan") {
        if (!vulkan || !vulkan->is_available()) {
            std::cerr << "Error: --backend vulkan requested, but Vulkan is unavailable"
                      << (vulkan ? (": " + vulkan->unavailability_reason()) : "") << "\n";
            return 1;
        }
        gpu_backend = vulkan.get();
    } else if (cfg.backend == "opencl") {
        if (!opencl || !opencl->is_available()) {
            std::cerr << "Error: --backend opencl requested, but OpenCL is unavailable"
                      << (opencl ? (": " + opencl->unavailability_reason()) : "") << "\n";
            return 1;
        }
        gpu_backend = opencl.get();
    } else if (cfg.backend == "auto") {
        if (vulkan && vulkan->is_available()) {
            gpu_backend = vulkan.get();
        } else if (opencl && opencl->is_available()) {
            gpu_backend = opencl.get();
        }
    }

    const ExecutionMode exec_mode = parse_execution_mode(cfg.mode);
    if (exec_mode == ExecutionMode::GPU && (!gpu_backend || !gpu_backend->is_available())) {
        std::cerr << "Error: --mode gpu requested, but no GPU backend is available"
                  << (cfg.backend == "cpu" ? " (--backend cpu was specified)" : "") << "\n";
        return 1;
    }

    ComputeBackend* backend =
        (exec_mode == ExecutionMode::CPU || !gpu_backend) ? cpu.get() : gpu_backend;
    const bool show_hybrid_stats = (cfg.mode_explicit || exec_mode != ExecutionMode::Auto);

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
    if (exec_mode == ExecutionMode::Hybrid && gpu_backend) {
        std::cout << "  Backend          : " << cpu->name() << " + " << gpu_backend->name()
                  << " (" << gpu_backend->device_info() << ")\n";
    } else {
        std::cout << "  Backend          : " << backend->name() << " (" << backend->device_info() << ")\n";
    }
    if (show_hybrid_stats) {
        std::cout << "  Execution Mode   : " << execution_mode_name(exec_mode)
                  << " (hybrid_threshold=" << std::fixed << std::setprecision(2)
                  << resolve_hybrid_threshold_ms(cfg.hybrid_threshold_ms) << " ms"
                  << (cfg.hybrid_threshold_ms < 0.0f ? " [forced]" : "") << ")\n";
    }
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
    std::vector<HybridStats> preview_hybrid_stats;
    std::mutex preview_mutex;
    std::mutex compute_mutex;
    std::atomic<double> max_interactive_wait_ms{0.0};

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
                [&, p, t0](const CancellationToken&) {
                    const double wait_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    double prev_max = max_interactive_wait_ms.load(std::memory_order_relaxed);
                    while (wait_ms > prev_max &&
                           !max_interactive_wait_ms.compare_exchange_weak(prev_max, wait_ms)) {
                    }
                    PortraitSession sess(preview_src, make_p2_effect_specs(3), true, 4.0f, false);
                    sess.set_effect_param(1, "warmth", 0.14f + 0.03f * static_cast<float>(p));
                    ExecutionStats st;
                    if (exec_mode == ExecutionMode::Auto) {
                        sess.render_export_with_mode(*cpu, gpu_backend, fg_pool, 256,
                                                     exec_mode, cfg.hybrid_threshold_ms, true, &st, false);
                    } else {
                        std::lock_guard<std::mutex> clk(compute_mutex);
                        sess.render_export_with_mode(*cpu, gpu_backend, fg_pool, 256,
                                                     exec_mode, cfg.hybrid_threshold_ms, true, &st, false);
                    }
                    std::lock_guard<std::mutex> lock(preview_mutex);
                    preview_hybrid_stats.push_back(std::move(st.hybrid));
                });
            task_pair.first.wait();
            const double elapsed =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::lock_guard<std::mutex> lock(preview_mutex);
            preview_e2e_ms.push_back(elapsed);
        }
    });

    BatchReport report;
    std::vector<HybridStats> batch_hybrid_stats;

    if (exec_mode == ExecutionMode::Auto) {
        report = BatchProcessor::run_batch(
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
    } else {
        HostBufferPool batch_pool;
        if (gpu_backend) {
            gpu_backend->reset_stats();
        }
        const std::vector<uint8_t> display_p3_icc = ColorManager::create_icc_profile(ColorSpace::DisplayP3);
        const size_t n_items = items.size();
        batch_hybrid_stats.resize(n_items);
        std::vector<bool> item_ok(n_items, false);
        std::vector<std::shared_future<void>> prefetch_futs(n_items);
        std::vector<std::future<void>> batch_futs;
        batch_futs.reserve(n_items);
        std::mutex err_mutex;

        const size_t prefetch_win = static_cast<size_t>(std::max<int32_t>(0, cfg.prefetch));
        std::mutex prefetch_mutex;
        auto launch_prefetch = [&](size_t idx) {
            std::lock_guard<std::mutex> plk(prefetch_mutex);
            if (idx >= n_items || prefetch_futs[idx].valid()) {
                return;
            }
            auto pair = scheduler.submit(TaskPriority::Thumbnail, [&, idx](const CancellationToken&) {
                DecodedImage dec = cache.load_or_get_l1(items[idx].input_path, ColorSpace::LinearSRGB, 0);
                if (dec.image) {
                    cache.analyze_or_get_l2(items[idx].input_path, *dec.image, 0, true);
                }
            });
            prefetch_futs[idx] = pair.first.share();
        };

        for (size_t k = 0; k < std::min(n_items, prefetch_win); ++k) {
            launch_prefetch(k);
        }

        const auto batch_t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n_items; ++i) {
            auto pair = scheduler.submit(TaskPriority::BatchExport, [&, i, prefetch_win](const CancellationToken&) {
                try {
                    std::shared_future<void> pf;
                    {
                        std::lock_guard<std::mutex> plk(prefetch_mutex);
                        pf = prefetch_futs[i];
                    }
                    if (pf.valid()) {
                        pf.wait();
                    }
                    if (prefetch_win > 0 && i + prefetch_win < n_items) {
                        launch_prefetch(i + prefetch_win);
                    }
                    DecodedImage dec = cache.load_or_get_l1(items[i].input_path, ColorSpace::LinearSRGB, 0);
                    if (!dec.image) {
                        std::lock_guard<std::mutex> elk(err_mutex);
                        report.errors.push_back("Failed to load input: " + items[i].input_path);
                        return;
                    }
                    cache.analyze_or_get_l2(items[i].input_path, *dec.image, 0, true);

                    PortraitSession sess(dec.image, effects, true, 4.0f, true);
                    ExecutionStats st;
                    ConstImagePtr rendered;
                    {
                        std::lock_guard<std::mutex> clk(compute_mutex);
                        rendered = sess.render_export_with_mode(
                            *cpu, gpu_backend, batch_pool, 256,
                            exec_mode, cfg.hybrid_threshold_ms, true, &st, true);
                    }
                    if (!rendered) {
                        std::lock_guard<std::mutex> elk(err_mutex);
                        report.errors.push_back("Render returned null: " + items[i].input_path);
                        return;
                    }
                    if (!save_image_file(items[i].output_path, *rendered, ColorSpace::DisplayP3, display_p3_icc)) {
                        std::lock_guard<std::mutex> elk(err_mutex);
                        report.errors.push_back("Failed to save output: " + items[i].output_path);
                        return;
                    }
                    batch_hybrid_stats[i] = std::move(st.hybrid);
                    item_ok[i] = true;
                } catch (const std::exception& ex) {
                    std::lock_guard<std::mutex> elk(err_mutex);
                    report.errors.push_back(std::string("Item ") + std::to_string(i) + ": " + ex.what());
                }
            });
            batch_futs.push_back(std::move(pair.first));
        }

        for (auto& fut : batch_futs) {
            fut.wait();
        }
        report.total_wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - batch_t0).count();
        report.total_items = n_items;
        for (size_t i = 0; i < n_items; ++i) {
            if (item_ok[i]) {
                ++report.succeeded;
            } else {
                ++report.failed;
            }
        }
        const MemoryStats hmem = batch_pool.stats();
        report.peak_host_pool_bytes = hmem.peak_bytes;
        const uint64_t h_total = hmem.pool_hits + hmem.pool_misses;
        report.host_pool_hit_rate = h_total > 0 ? static_cast<double>(hmem.pool_hits) / static_cast<double>(h_total) : 0.0;

        if (exec_mode != ExecutionMode::CPU && gpu_backend) {
            const MemoryStats dmem = gpu_backend->device_memory_stats();
            report.peak_device_pool_bytes = dmem.peak_bytes;
            const uint64_t d_total = dmem.pool_hits + dmem.pool_misses;
            report.device_pool_hit_rate = d_total > 0 ? static_cast<double>(dmem.pool_hits) / static_cast<double>(d_total) : 0.0;
        }
        const MultiLevelCacheStats mode_cstats = cache.stats();
        report.l1_prefetch_hits = mode_cstats.l1_hits;
        report.l2_prefetch_hits = mode_cstats.l2_hits;
        report.max_interactive_wait_ms = max_interactive_wait_ms.load(std::memory_order_acquire);

        batch_pool.clear();
    }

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

    if (show_hybrid_stats && !batch_hybrid_stats.empty()) {
        size_t concurrent_items = 0;
        size_t fallback_items = 0;
        uint64_t sum_cpu_tiles = 0;
        uint64_t sum_gpu_tiles = 0;
        uint64_t sum_total_tiles = 0;
        double sum_benefit_ms = 0.0;
        double sum_cpu_ms = 0.0;
        double sum_gpu_ms = 0.0;
        double sum_sync_ms = 0.0;
        std::string last_fallback_reason;
        ExecutionMode rep_effective = exec_mode;
        double threshold_ms = resolve_hybrid_threshold_ms(cfg.hybrid_threshold_ms);
        for (const auto& hs : batch_hybrid_stats) {
            if (hs.used_fallback) {
                ++fallback_items;
                if (!hs.fallback_reason.empty()) {
                    last_fallback_reason = hs.fallback_reason;
                }
            } else if (hs.effective_mode == ExecutionMode::Hybrid) {
                ++concurrent_items;
            }
            rep_effective = hs.effective_mode;
            threshold_ms = hs.threshold_ms;
            sum_cpu_tiles += hs.cpu_tiles;
            sum_gpu_tiles += hs.gpu_tiles;
            sum_total_tiles += hs.total_tiles;
            sum_benefit_ms += hs.predicted_benefit_ms;
            sum_cpu_ms += hs.cpu_worker_ms;
            sum_gpu_ms += hs.gpu_worker_ms;
            sum_sync_ms += hs.coord_sync_ms;
        }
        const double inv_n = 1.0 / static_cast<double>(batch_hybrid_stats.size());
        std::cout << "\n[Hybrid Execution Stats]\n";
        std::cout << "  Requested / Effective : " << execution_mode_name(exec_mode)
                  << " / " << execution_mode_name(rep_effective)
                  << " (threshold=" << fmt_d(threshold_ms, 2) << " ms)\n";
        std::cout << "  Batch Hybrid / Fallbk : " << concurrent_items << " concurrent / "
                  << fallback_items << " fallback (of " << batch_hybrid_stats.size() << " items)\n";
        std::cout << "  Batch Tiles (C/G/Tot) : " << sum_cpu_tiles << " / " << sum_gpu_tiles
                  << " / " << sum_total_tiles << "\n";
        std::cout << "  Mean Predicted Benefit: " << fmt_d(sum_benefit_ms * inv_n, 2) << " ms\n";
        std::cout << "  Mean Workers (C/G/Syc): " << fmt_d(sum_cpu_ms * inv_n, 2) << " / "
                  << fmt_d(sum_gpu_ms * inv_n, 2) << " / " << fmt_d(sum_sync_ms * inv_n, 2) << " ms\n";
        if (!last_fallback_reason.empty()) {
            std::cout << "  Fallback Reason       : " << last_fallback_reason << "\n";
        }
        if (!preview_hybrid_stats.empty()) {
            uint64_t p_cpu = 0;
            uint64_t p_gpu = 0;
            uint64_t p_tot = 0;
            size_t p_fb = 0;
            for (const auto& ps : preview_hybrid_stats) {
                p_cpu += ps.cpu_tiles;
                p_gpu += ps.gpu_tiles;
                p_tot += ps.total_tiles;
                if (ps.used_fallback) ++p_fb;
            }
            std::cout << "  Preview Tasks (" << preview_hybrid_stats.size() << "x)   : "
                      << "tiles(cpu/gpu/total)=" << p_cpu << "/" << p_gpu << "/" << p_tot
                      << ", fallback=" << p_fb << "/" << preview_hybrid_stats.size() << "\n";
        }
    }

    if (!report.errors.empty()) {
        std::cerr << "\nBatch errors:\n";
        for (const std::string& err : report.errors) {
            std::cerr << "  - " << err << "\n";
        }
    }

    fg_pool.clear();
    cpu->clear_pool();
    if (gpu_backend) {
        gpu_backend->clear_pool();
    }
    backend->clear_pool();
    return (report.failed == 0 && report.succeeded == report.total_items) ? 0 : 1;
}
