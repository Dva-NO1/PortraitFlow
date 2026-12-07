#include "portraitflow/backend.hpp"
#include "portraitflow/cache.hpp"
#include "portraitflow/color_management.hpp"
#include "portraitflow/export.h"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/scheduler.hpp"
#include "portraitflow/tiling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace {

using namespace portraitflow;

struct BenchConfig {
    std::string backend = "all";  // cpu | opencl | vulkan | both | all
    std::string mode = "auto";    // auto | cpu | gpu | hybrid
    float hybrid_threshold_ms = 0.0f;
    std::string hybrid_benchmark_path;
    int32_t preview_w = 1920;
    int32_t preview_h = 1280;
    int32_t full_w = 7008;
    int32_t full_h = 4672;
    int32_t roi_w = 1280;
    int32_t roi_h = 720;
    int32_t tile_size = 256;
    int32_t iters = 3;
    std::string output_path;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --backend cpu|opencl|vulkan|all      Compute backends to benchmark (default: all; 'both'=cpu+opencl)\n"
        << "  --mode auto|cpu|gpu|hybrid           Execution mode for P0-P4 suite (default: auto)\n"
        << "  --hybrid-threshold <float_ms>        Hybrid min benefit ms (0=1.5ms default, <0=0ms forced)\n"
        << "  --hybrid-benchmark <markdown-path>   Run Three-Mode Hybrid benchmark suite and write report\n"
        << "  --preview-w <int>                    Preview width (default: 1920)\n"
        << "  --preview-h <int>                    Preview height (default: 1280)\n"
        << "  --full-w <int>                       Full-resolution width (default: 7008)\n"
        << "  --full-h <int>                       Full-resolution height (default: 4672)\n"
        << "  --roi-w <int>                        100% ROI width (default: 1280)\n"
        << "  --roi-h <int>                        100% ROI height (default: 720)\n"
        << "  --tile-size <int>                    Tile size in pixels, 0=full-frame (default: 256)\n"
        << "  --iters <int>                        Timed iterations per steady benchmark (default: 3)\n"
        << "  --output <markdown-path>             Write full Markdown benchmark report to file\n"
        << "  -h, --help                           Show this help message\n";
}

ExecutionMode parse_execution_mode(const std::string& mode) {
    if (mode == "cpu") return ExecutionMode::CPU;
    if (mode == "gpu") return ExecutionMode::GPU;
    if (mode == "hybrid") return ExecutionMode::Hybrid;
    return ExecutionMode::Auto;
}

bool parse_int_arg(int argc, char** argv, int& i, int32_t& out) {
    if (i + 1 >= argc) return false;
    try {
        out = static_cast<int32_t>(std::stoi(argv[++i]));
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_float_arg(int argc, char** argv, int& i, float& out) {
    if (i + 1 >= argc) return false;
    const std::string val = argv[++i];
    try {
        size_t pos = 0;
        out = std::stof(val, &pos);
        return pos == val.size() && std::isfinite(out);
    } catch (...) {
        return false;
    }
}

bool parse_args(int argc, char** argv, BenchConfig& cfg, bool& show_help) {
    show_help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            show_help = true;
            return true;
        } else if (arg == "--backend") {
            if (i + 1 >= argc) return false;
            cfg.backend = argv[++i];
            if (cfg.backend != "cpu" && cfg.backend != "opencl" && cfg.backend != "vulkan" &&
                cfg.backend != "both" && cfg.backend != "all") {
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
        } else if (arg == "--hybrid-threshold") {
            if (!parse_float_arg(argc, argv, i, cfg.hybrid_threshold_ms)) {
                std::cerr << "Invalid --hybrid-threshold value.\n";
                return false;
            }
        } else if (arg == "--hybrid-benchmark") {
            if (i + 1 >= argc) return false;
            cfg.hybrid_benchmark_path = argv[++i];
            if (cfg.hybrid_benchmark_path.empty()) {
                std::cerr << "Empty path passed to --hybrid-benchmark.\n";
                return false;
            }
        } else if (arg == "--preview-w") {
            if (!parse_int_arg(argc, argv, i, cfg.preview_w)) return false;
        } else if (arg == "--preview-h") {
            if (!parse_int_arg(argc, argv, i, cfg.preview_h)) return false;
        } else if (arg == "--full-w") {
            if (!parse_int_arg(argc, argv, i, cfg.full_w)) return false;
        } else if (arg == "--full-h") {
            if (!parse_int_arg(argc, argv, i, cfg.full_h)) return false;
        } else if (arg == "--roi-w") {
            if (!parse_int_arg(argc, argv, i, cfg.roi_w)) return false;
        } else if (arg == "--roi-h") {
            if (!parse_int_arg(argc, argv, i, cfg.roi_h)) return false;
        } else if (arg == "--tile-size") {
            if (!parse_int_arg(argc, argv, i, cfg.tile_size)) return false;
        } else if (arg == "--iters") {
            if (!parse_int_arg(argc, argv, i, cfg.iters)) return false;
        } else if (arg == "--output") {
            if (i + 1 >= argc) return false;
            cfg.output_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }

    if (cfg.preview_w <= 0 || cfg.preview_h <= 0 || cfg.full_w <= 0 || cfg.full_h <= 0 ||
        cfg.roi_w <= 0 || cfg.roi_h <= 0 || cfg.tile_size < 0 || cfg.iters <= 0) {
        std::cerr << "Invalid numeric parameters: dimensions and --iters must be > 0, --tile-size >= 0.\n";
        return false;
    }
    cfg.roi_w = std::min(cfg.roi_w, cfg.full_w);
    cfg.roi_h = std::min(cfg.roi_h, cfg.full_h);
    return true;
}

double median_value(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

std::string fmt_ms(double ms) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(ms < 1.0 ? 3 : 2) << ms;
    return oss.str();
}

std::string fmt_num(double v, int prec = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

double bytes_to_mb(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

struct TierResult {
    std::string backend_name;
    std::string tier_label;
    bool ok = true;
    std::string error_msg;
    double cold_ms = 0.0;
    double warm_cache_ms = -1.0;  // negative => N/A
    double steady_full_ms = 0.0;
    double steady_device_only_ms = -1.0;  // GPU compute without PCIe D2H readback
    double incremental_last_ms = 0.0;
    double incremental_device_only_ms = -1.0;
    uint64_t d2h_transfers = 0;
    uint64_t d2h_bytes = 0;
    double source_upload_ms = -1.0;
};

struct PhaseProfileRow {
    std::string backend_name;
    std::string scenario;
    double total_ms = 0.0;
    PhaseTimingStats phases;
};

PhaseTimingStats median_phases(const std::vector<ExecutionStats>& runs) {
    PhaseTimingStats out;
    if (runs.empty()) return out;
    auto med = [&](auto getter) {
        std::vector<double> v;
        v.reserve(runs.size());
        for (const auto& r : runs) v.push_back(getter(r));
        return median_value(v);
    };
    out.h2d_ms = med([](const ExecutionStats& r) { return r.phases.h2d_ms; });
    out.compute_ms = med([](const ExecutionStats& r) { return r.phases.compute_ms; });
    out.composite_ms = med([](const ExecutionStats& r) { return r.phases.composite_ms; });
    out.sync_wait_ms = med([](const ExecutionStats& r) { return r.phases.sync_wait_ms; });
    out.d2h_ms = med([](const ExecutionStats& r) { return r.phases.d2h_ms; });
    out.graph_overhead_ms = med([](const ExecutionStats& r) { return r.phases.graph_overhead_ms; });
    out.gpu_kernel_ms = med([](const ExecutionStats& r) { return r.phases.gpu_kernel_ms; });
    out.has_gpu_kernel_timing = runs.front().phases.has_gpu_kernel_timing;
    return out;
}

struct BenchExecTarget {
    std::string display_name;
    ComputeBackend* primary = nullptr;
    ComputeBackend* cpu = nullptr;
    ComputeBackend* gpu = nullptr;
    ExecutionMode mode = ExecutionMode::Auto;
    float threshold_ms = 0.0f;
};

ConstImagePtr run_graph_with_target(ComputeGraph& graph,
                                    NodeId output_node,
                                    const std::string& output_port,
                                    const BenchExecTarget& target,
                                    HostBufferPool& host_pool,
                                    const ExecuteOptions& opts,
                                    ExecutionStats* out_stats) {
    if (target.mode == ExecutionMode::Auto) {
        return graph.execute(output_node, output_port, *target.primary, host_pool, opts, out_stats);
    }
    ExecuteOptions m_opts = opts;
    m_opts.execution_mode = target.mode;
    m_opts.hybrid_min_benefit_ms = target.threshold_ms;
    return graph.execute_hybrid(output_node, output_port, *target.cpu, target.gpu, host_pool, m_opts, out_stats);
}

std::string trim_whitespace(std::string s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

std::string query_cpu_brand_string() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4]{};
    __cpuid(info, static_cast<int>(0x80000000u));
    const unsigned int max_ext = static_cast<unsigned int>(info[0]);
    if (max_ext >= 0x80000004u) {
        char brand[49]{};
        for (unsigned int i = 0; i < 3; ++i) {
            __cpuid(info, static_cast<int>(0x80000002u + i));
            std::memcpy(brand + i * 16, info, 16);
        }
        brand[48] = '\0';
        std::string trimmed = trim_whitespace(brand);
        if (!trimmed.empty()) return trimmed;
    }
#elif defined(__x86_64__) || defined(__i386__)
    const unsigned int max_ext = __get_cpuid_max(0x80000000u, nullptr);
    if (max_ext >= 0x80000004u) {
        char brand[49]{};
        unsigned int regs[4]{};
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &regs[0], &regs[1], &regs[2], &regs[3]);
            std::memcpy(brand + i * 16, regs, 16);
        }
        brand[48] = '\0';
        std::string trimmed = trim_whitespace(brand);
        if (!trimmed.empty()) return trimmed;
    }
#endif
    return "x86_64/Host CPU";
}

std::string query_os_version_string() {
#ifdef _WIN32
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (ntdll) {
        using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
        FARPROC proc = GetProcAddress(ntdll, "RtlGetVersion");
        if (proc) {
            RtlGetVersionFn rtl_get_version = nullptr;
            static_assert(sizeof(rtl_get_version) == sizeof(proc), "Function pointer size mismatch");
            std::memcpy(&rtl_get_version, &proc, sizeof(proc));
            OSVERSIONINFOW osvi{};
            osvi.dwOSVersionInfoSize = sizeof(osvi);
            if (rtl_get_version && rtl_get_version(&osvi) == 0) {
                if (osvi.dwMajorVersion == 10 && osvi.dwBuildNumber >= 22000) {
                    return "Windows 11 (Build " + std::to_string(osvi.dwBuildNumber) + ")";
                }
                return "Windows " + std::to_string(osvi.dwMajorVersion) + "." +
                       std::to_string(osvi.dwMinorVersion) + " (Build " +
                       std::to_string(osvi.dwBuildNumber) + ")";
            }
        }
    }
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#else
    return "Linux";
#endif
}

std::string sanitize_md_cell(std::string s) {
    for (char& c : s) {
        if (c == '|') c = '/';
        if (c == '\n' || c == '\r') c = ' ';
    }
    return s;
}

std::vector<EffectSpec> make_color_chain_specs() {
    return {
        {EffectKind::SkinTone, "SkinTone", {{"warmth", 0.15f}, {"evenness", 0.25f}, {"skin_protect", 0.85f}}, true},
        {EffectKind::Whitening, "Whitening", {{"strength", 0.35f}, {"deyellow", 0.25f}, {"skin_protect", 0.85f}}, true},
        {EffectKind::Rosiness, "Rosiness", {{"strength", 0.30f}, {"cheek_focus", 0.40f}, {"skin_protect", 0.85f}}, true},
        {EffectKind::Brightening, "Brightening", {{"strength", 0.30f}, {"shadow_lift", 0.20f}, {"highlight_protect", 0.65f}, {"skin_protect", 0.30f}}, true},
    };
}

const char* primary_param_key(EffectKind kind) {
    switch (kind) {
        case EffectKind::SkinTone: return "warmth";
        case EffectKind::FacialFeature: return "eye_enlarge";
        case EffectKind::BodySlim: return "waist_slim";
        default: return "strength";
    }
}

TierResult benchmark_tier(const BenchExecTarget& target,
                          const ImagePtr& base_source,
                          const std::string& tier_label,
                          const Rect& roi,
                          int32_t tile_size,
                          int32_t steady_iters,
                          bool measure_warm_cache,
                          std::vector<PhaseProfileRow>* out_phases = nullptr) {
    ComputeBackend& backend = *target.primary;
    const bool is_cpu = (target.mode == ExecutionMode::CPU) ||
                        (target.mode == ExecutionMode::Auto && backend.type() == BackendType::CPU);
    const bool has_gpu_only_probe = !is_cpu && (target.mode != ExecutionMode::Hybrid);

    TierResult res;
    res.backend_name = target.display_name;
    res.tier_label = tier_label;

    try {
        HostBufferPool host_pool;
        backend.clear_pool();
        backend.reset_stats();

        const auto specs = make_p2_effect_specs(3);
        // Clone source so cold run genuinely begins from HostOnly with no prior device buffer.
        ImagePtr cold_src = base_source->clone();
        auto pipe = build_portrait_pipeline(cold_src, specs, true, 4.0f);

        ExecuteOptions opts;
        opts.tile_size = tile_size;
        opts.roi = roi;
        opts.resolution_scale = 1.0f;
        opts.ensure_host_output = true;
        opts.force_full_recompute = false;

        // 1. Cold first run (includes pool misses, initial H2D upload, compute, D2H readback).
        ExecutionStats cold_stats;
        auto cold_out = run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port,
                                              target, host_pool, opts, &cold_stats);
        (void)cold_out;
        res.cold_ms = cold_stats.total_ms;
        if (out_phases != nullptr) {
            out_phases->push_back({target.display_name, tier_label + " — Cold", cold_stats.total_ms, cold_stats.phases});
        }

        // 2. Warm cache hit (optional; zero nodes executed).
        if (measure_warm_cache) {
            const int32_t warm_runs = std::max<int32_t>(steady_iters, 5);
            std::vector<double> warm_samples;
            warm_samples.reserve(static_cast<size_t>(warm_runs));
            for (int32_t k = 0; k < warm_runs; ++k) {
                ExecutionStats ws;
                run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port,
                                      target, host_pool, opts, &ws);
                warm_samples.push_back(ws.total_ms);
            }
            res.warm_cache_ms = median_value(warm_samples);
        }

        // Measure standalone H2D source upload on GPU separately for transparent reporting.
        if (!is_cpu) {
            ImagePtr upload_probe = base_source->clone();
            const auto t0 = std::chrono::steady_clock::now();
            backend.ensure_device(*upload_probe);
            backend.synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            res.source_upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        // 3. Steady-state full recompute (source already on device, pools already warm).
        ExecuteOptions full_opts = opts;
        full_opts.force_full_recompute = true;

        std::vector<double> steady_samples;
        std::vector<ExecutionStats> steady_runs;
        steady_samples.reserve(static_cast<size_t>(steady_iters));
        steady_runs.reserve(static_cast<size_t>(steady_iters));
        uint64_t steady_d2h = 0;
        uint64_t steady_d2h_bytes = 0;
        for (int32_t k = 0; k < steady_iters; ++k) {
            backend.reset_stats();
            ExecutionStats st;
            run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port,
                                  target, host_pool, full_opts, &st);
            steady_samples.push_back(st.total_ms);
            steady_d2h = st.transfers.d2h_transfers;
            steady_d2h_bytes = st.transfers.d2h_bytes;
            steady_runs.push_back(std::move(st));
        }
        res.steady_full_ms = median_value(steady_samples);
        res.d2h_transfers = steady_d2h;
        res.d2h_bytes = steady_d2h_bytes;
        if (out_phases != nullptr) {
            out_phases->push_back({target.display_name, tier_label + " — Steady Full",
                                   res.steady_full_ms, median_phases(steady_runs)});
        }

        // 3b. On GPU, also measure pure device-resident compute (synchronized, zero D2H readback).
        if (has_gpu_only_probe) {
            ExecuteOptions dev_full_opts = full_opts;
            dev_full_opts.ensure_host_output = false;
            std::vector<double> dev_samples;
            std::vector<ExecutionStats> dev_runs;
            dev_samples.reserve(static_cast<size_t>(steady_iters));
            dev_runs.reserve(static_cast<size_t>(steady_iters));
            for (int32_t k = 0; k < steady_iters; ++k) {
                ExecutionStats st;
                run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port,
                                      target, host_pool, dev_full_opts, &st);
                dev_samples.push_back(st.total_ms);
                dev_runs.push_back(std::move(st));
            }
            res.steady_device_only_ms = median_value(dev_samples);
            if (out_phases != nullptr) {
                out_phases->push_back({target.display_name, tier_label + " — Steady GPU-Only",
                                       res.steady_device_only_ms, median_phases(dev_runs)});
            }
        }

        // 4. Incremental tweak of last executing node (Color op SkinTone.warmth).
        const NodeId last_effect = pipe.effect_ids[1];
        const char* last_key = primary_param_key(specs[1].kind);
        std::vector<double> inc_samples;
        std::vector<ExecutionStats> inc_runs;
        inc_samples.reserve(static_cast<size_t>(steady_iters));
        inc_runs.reserve(static_cast<size_t>(steady_iters));
        for (int32_t k = 0; k < steady_iters; ++k) {
            const float val = (k % 2 == 0) ? 0.25f : 0.10f;
            pipe.graph.set_param(last_effect, last_key, val);
            ExecutionStats st;
            run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port,
                                  target, host_pool, opts, &st);
            inc_samples.push_back(st.total_ms);
            inc_runs.push_back(std::move(st));
        }
        res.incremental_last_ms = median_value(inc_samples);
        if (out_phases != nullptr) {
            out_phases->push_back({target.display_name, tier_label + " — Inc Last Node",
                                   res.incremental_last_ms, median_phases(inc_runs)});
        }

        if (has_gpu_only_probe) {
            ExecuteOptions dev_inc_opts = opts;
            dev_inc_opts.ensure_host_output = false;
            std::vector<double> dev_inc_samples;
            std::vector<ExecutionStats> dev_inc_runs;
            dev_inc_samples.reserve(static_cast<size_t>(steady_iters));
            dev_inc_runs.reserve(static_cast<size_t>(steady_iters));
            for (int32_t k = 0; k < steady_iters; ++k) {
                const float val = (k % 2 == 0) ? 0.30f : 0.14f;
                pipe.graph.set_param(last_effect, last_key, val);
                ExecutionStats st;
                run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port,
                                      target, host_pool, dev_inc_opts, &st);
                dev_inc_samples.push_back(st.total_ms);
                dev_inc_runs.push_back(std::move(st));
            }
            res.incremental_device_only_ms = median_value(dev_inc_samples);
            if (out_phases != nullptr) {
                out_phases->push_back({target.display_name, tier_label + " — Inc Last GPU-Only",
                                       res.incremental_device_only_ms, median_phases(dev_inc_runs)});
            }
        }

        // Release all graph buffers before clearing pools.
        pipe.graph.clear_cache();
        cold_src.reset();
        host_pool.clear();
        backend.clear_pool();
    } catch (const std::exception& ex) {
        res.ok = false;
        res.error_msg = ex.what();
        backend.clear_pool();
    }

    return res;
}

struct ScalingRow {
    size_t effects = 0;
    double shared_ms = 0.0;
    double shared_marginal_ms = 0.0;
    double unshared_ms = 0.0;
    double unshared_marginal_ms = 0.0;
    double speedup = 1.0;
    double saved_pct = 0.0;
    bool has_marginal = false;
};

std::vector<ScalingRow> benchmark_scaling_curve(const BenchExecTarget& target,
                                                const ImagePtr& preview_src,
                                                int32_t tile_size,
                                                int32_t iters) {
    ComputeBackend& backend = *target.primary;
    const std::vector<size_t> counts = {0, 1, 2, 3, 5, 9, 15};
    std::vector<ScalingRow> rows;
    rows.reserve(counts.size());

    HostBufferPool host_pool;
    backend.clear_pool();
    backend.reset_stats();

    // Pre-upload source image once so fixed H2D upload cost is excluded from Shared vs Unshared compute.
    ImagePtr src_ready = preview_src->clone();
    backend.ensure_device(*src_ready);
    backend.synchronize();

    ExecuteOptions opts;
    opts.tile_size = tile_size;
    opts.resolution_scale = 1.0f;
    opts.ensure_host_output = true;
    opts.force_full_recompute = true;

    const bool is_cpu = (target.mode == ExecutionMode::CPU) ||
                        (target.mode == ExecutionMode::Auto && backend.type() == BackendType::CPU);

    auto measure_pipeline = [&](size_t count, bool shared) -> double {
        const auto specs = make_p2_effect_specs(count);
        auto pipe = build_portrait_pipeline(src_ready, specs, shared, 4.0f);

        int32_t run_iters = iters;
        bool do_warmup = true;
        if (is_cpu) {
            if (!shared && count >= 9) {
                run_iters = 1;
                do_warmup = false;
            } else if (!shared && count >= 5) {
                run_iters = std::min<int32_t>(iters, 2);
            } else if (shared && count >= 15) {
                run_iters = std::min<int32_t>(iters, 2);
            }
        }

        if (do_warmup) {
            run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, opts, nullptr);
        }

        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(run_iters));
        for (int32_t k = 0; k < run_iters; ++k) {
            ExecutionStats st;
            run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, opts, &st);
            samples.push_back(st.total_ms);
        }
        return median_value(samples);
    };

    size_t prev_n = 0;
    double prev_shared = 0.0;
    double prev_unshared = 0.0;

    for (size_t idx = 0; idx < counts.size(); ++idx) {
        const size_t n = counts[idx];
        ScalingRow row;
        row.effects = n;
        row.shared_ms = measure_pipeline(n, true);
        row.unshared_ms = (n == 0) ? row.shared_ms : measure_pipeline(n, false);

        if (n > 0) {
            const double dn = static_cast<double>(n - prev_n);
            row.has_marginal = true;
            row.shared_marginal_ms = (row.shared_ms - prev_shared) / dn;
            row.unshared_marginal_ms = (row.unshared_ms - prev_unshared) / dn;
            row.speedup = (row.shared_ms > 1e-6) ? (row.unshared_ms / row.shared_ms) : 1.0;
            row.saved_pct = (row.unshared_ms > 1e-6)
                                ? ((1.0 - row.shared_ms / row.unshared_ms) * 100.0)
                                : 0.0;
        } else {
            row.has_marginal = false;
            row.speedup = 1.0;
            row.saved_pct = 0.0;
        }

        prev_n = n;
        prev_shared = row.shared_ms;
        prev_unshared = row.unshared_ms;
        rows.push_back(row);
    }

    src_ready.reset();
    host_pool.clear();
    backend.clear_pool();
    return rows;
}

struct IncrementalRow {
    std::string backend_name;
    size_t effect_count = 0;
    std::string scenario;
    uint32_t nodes_executed = 0;
    uint32_t nodes_total = 0;
    double inc_ms = 0.0;
    double full_ms = 0.0;
    double speedup = 1.0;
};

std::vector<IncrementalRow> benchmark_incremental(const BenchExecTarget& target,
                                                  const ImagePtr& preview_src,
                                                  int32_t tile_size,
                                                  int32_t iters,
                                                  bool ensure_host_output = true,
                                                  const std::string& label_suffix = "") {
    ComputeBackend& backend = *target.primary;
    std::vector<IncrementalRow> rows;
    HostBufferPool host_pool;
    backend.clear_pool();

    ImagePtr src_ready = preview_src->clone();
    backend.ensure_device(*src_ready);
    backend.synchronize();

    ExecuteOptions inc_opts;
    inc_opts.tile_size = tile_size;
    inc_opts.resolution_scale = 1.0f;
    inc_opts.ensure_host_output = ensure_host_output;
    inc_opts.force_full_recompute = false;

    ExecuteOptions full_opts = inc_opts;
    full_opts.force_full_recompute = true;

    for (size_t count : {static_cast<size_t>(3), static_cast<size_t>(15)}) {
        const auto specs = make_p2_effect_specs(count);
        auto pipe = build_portrait_pipeline(src_ready, specs, true, 4.0f);

        // Warm-up cold pass.
        run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, inc_opts, nullptr);

        // Full recompute baseline.
        std::vector<double> full_samples;
        full_samples.reserve(static_cast<size_t>(iters));
        for (int32_t k = 0; k < iters; ++k) {
            ExecutionStats st;
            run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, full_opts, &st);
            full_samples.push_back(st.total_ms);
        }
        const double full_ms = median_value(full_samples);

        struct ScenarioSpec {
            std::string label;
            size_t effect_index;
            float val_a;
            float val_b;
        };
        const std::vector<ScenarioSpec> scenarios = (count == 3)
            ? std::vector<ScenarioSpec>{
                  {"Last Color (SkinTone)", 1, 0.25f, 0.10f},
                  {"Middle Texture (SkinSmoothing)", 0, 0.65f, 0.50f},
                  {"First Geometry (FaceSlim)", 2, 0.45f, 0.30f},
              }
            : std::vector<ScenarioSpec>{
                  {"Last Color (Brightening_2)", 13, 0.28f, 0.14f},
                  {"Middle Texture (Hydration)", 5, 0.50f, 0.38f},
                  {"First Geometry (FaceSlim)", 2, 0.45f, 0.30f},
              };

        for (const auto& sc : scenarios) {
            const NodeId target_id = pipe.effect_ids[sc.effect_index];
            const char* param_key = primary_param_key(specs[sc.effect_index].kind);
            std::vector<double> inc_samples;
            inc_samples.reserve(static_cast<size_t>(iters));
            uint32_t exec_nodes = 0;
            uint32_t total_nodes = 0;

            for (int32_t k = 0; k < iters; ++k) {
                pipe.graph.set_param(target_id, param_key, (k % 2 == 0) ? sc.val_a : sc.val_b);
                ExecutionStats st;
                run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, inc_opts, &st);
                inc_samples.push_back(st.total_ms);
                exec_nodes = st.nodes_executed;
                total_nodes = st.nodes_total;
            }

            IncrementalRow row;
            row.backend_name = target.display_name + label_suffix;
            row.effect_count = count;
            row.scenario = sc.label;
            row.nodes_executed = exec_nodes;
            row.nodes_total = total_nodes;
            row.inc_ms = median_value(inc_samples);
            row.full_ms = full_ms;
            row.speedup = (row.inc_ms > 1e-6) ? (full_ms / row.inc_ms) : 1.0;
            rows.push_back(row);
        }
    }

    src_ready.reset();
    host_pool.clear();
    backend.clear_pool();
    return rows;
}

struct PoolResidencyRow {
    std::string backend_name;
    MemoryStats host_stats;
    MemoryStats device_stats;
    TransferStats single_pass_host_out;
    TransferStats single_pass_device_only;
};

PoolResidencyRow benchmark_pool_and_residency(const BenchExecTarget& target,
                                              const ImagePtr& preview_src,
                                              int32_t tile_size) {
    ComputeBackend& backend = *target.primary;
    PoolResidencyRow row;
    row.backend_name = target.display_name;

    HostBufferPool host_pool;
    backend.clear_pool();
    backend.reset_stats();

    // 1. Multi-iteration workload (5 passes on 5-effect shared graph) to exercise buffer pool reuse.
    {
        ImagePtr src = preview_src->clone();
        auto pipe = build_portrait_pipeline(src, make_p2_effect_specs(5), true, 4.0f);

        ExecuteOptions opts;
        opts.tile_size = tile_size;
        opts.resolution_scale = 1.0f;
        opts.ensure_host_output = true;
        opts.force_full_recompute = false;

        for (int iter = 0; iter < 5; ++iter) {
            if (iter > 0) {
                pipe.graph.set_param(pipe.effect_ids[4], "strength", 0.35f + 0.08f * static_cast<float>(iter));
                if (iter % 2 == 0) {
                    pipe.graph.set_param(pipe.effect_ids[2], "strength",
                                         0.40f + 0.06f * static_cast<float>(iter));
                }
            }
            run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, opts, nullptr);
        }

        row.host_stats = host_pool.stats();
        row.device_stats = backend.device_memory_stats();
    }

    // 2. Single-pass 5-effect residency probe (fresh source clone -> exact H2D & D2H transfer counts).
    {
        ImagePtr src = preview_src->clone();
        auto pipe = build_portrait_pipeline(src, make_p2_effect_specs(5), true, 4.0f);

        // 2a. With final host readback (ensure_host_output = true): expects H2D=1, D2H=1 on GPU.
        backend.reset_stats();
        ExecuteOptions readback_opts;
        readback_opts.tile_size = tile_size;
        readback_opts.resolution_scale = 1.0f;
        readback_opts.ensure_host_output = true;
        readback_opts.force_full_recompute = true;

        ExecutionStats st_readback;
        run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, readback_opts, &st_readback);
        row.single_pass_host_out = st_readback.transfers;

        // 2b. Staying GPU-resident (ensure_host_output = false): expects D2H=0 on GPU.
        backend.reset_stats();
        ExecuteOptions dev_only_opts = readback_opts;
        dev_only_opts.ensure_host_output = false;

        ExecutionStats st_dev_only;
        run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, dev_only_opts, &st_dev_only);
        row.single_pass_device_only = st_dev_only.transfers;
    }

    host_pool.clear();
    backend.clear_pool();
    return row;
}

struct FusionRow {
    std::string backend_name;
    std::string workload;
    uint32_t fused_passes = 0;
    uint32_t nodes_fused = 0;
    double unfused_ms = 0.0;
    double fused_ms = 0.0;
    double speedup = 1.0;
    double saved_pct = 0.0;
};

std::vector<FusionRow> benchmark_fusion(const BenchExecTarget& target,
                                        const ImagePtr& preview_src,
                                        int32_t tile_size,
                                        int32_t iters) {
    ComputeBackend& backend = *target.primary;
    std::vector<FusionRow> rows;
    HostBufferPool host_pool;
    backend.clear_pool();

    ImagePtr src_ready = preview_src->clone();
    backend.ensure_device(*src_ready);
    backend.synchronize();

    const auto all10 = make_p2_effect_specs(10);
    std::vector<EffectSpec> pix_chain = {
        all10[3], all10[5], all10[3], all10[5],
        all10[1], all10[4], all10[8], all10[6],
    };
    pix_chain[2].name = "TextureEnhance_2";
    pix_chain[3].name = "Hydration_2";

    struct WorkloadDef {
        std::string name;
        std::vector<EffectSpec> specs;
    };
    const std::vector<WorkloadDef> workloads = {
        {"8-Op Fusible Chain (Freq+Color)", pix_chain},
        {"10-Op Diverse P2 Pipeline", all10},
    };

    const bool is_cpu = (target.mode == ExecutionMode::CPU) ||
                        (target.mode == ExecutionMode::Auto && backend.type() == BackendType::CPU);
    const bool has_gpu_modes = !is_cpu && (target.mode != ExecutionMode::Hybrid);
    const std::vector<std::pair<bool, std::string>> readback_modes =
        has_gpu_modes
            ? std::vector<std::pair<bool, std::string>>{{true, " (w/ D2H)"}, {false, " (GPU-Resident)"}}
            : std::vector<std::pair<bool, std::string>>{{true, ""}};

    for (const auto& mode : readback_modes) {
        for (const auto& wl : workloads) {
            auto run_mode = [&](bool enable_fusion, uint32_t& out_passes, uint32_t& out_nodes) -> double {
                auto pipe = build_portrait_pipeline(src_ready, wl.specs, true, 4.0f, false);
                ExecuteOptions opts;
                opts.tile_size = tile_size;
                opts.resolution_scale = 1.0f;
                opts.ensure_host_output = mode.first;
                opts.force_full_recompute = true;
                opts.enable_fusion = enable_fusion;

                ExecutionStats warm_st;
                run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, opts, &warm_st);
                out_passes = warm_st.fused_passes;
                out_nodes = warm_st.nodes_fused;

                std::vector<double> samples;
                samples.reserve(static_cast<size_t>(iters));
                for (int32_t k = 0; k < iters; ++k) {
                    ExecutionStats st;
                    run_graph_with_target(pipe.graph, pipe.output_id, pipe.output_port, target, host_pool, opts, &st);
                    samples.push_back(st.total_ms);
                }
                return median_value(samples);
            };

            uint32_t u_passes = 0, u_nodes = 0;
            uint32_t f_passes = 0, f_nodes = 0;
            const double unfused_ms = run_mode(false, u_passes, u_nodes);
            const double fused_ms = run_mode(true, f_passes, f_nodes);

            FusionRow row;
            row.backend_name = target.display_name + mode.second;
            row.workload = wl.name;
            row.fused_passes = f_passes;
            row.nodes_fused = f_nodes;
            row.unfused_ms = unfused_ms;
            row.fused_ms = fused_ms;
            row.speedup = (fused_ms > 1e-6) ? (unfused_ms / fused_ms) : 1.0;
            row.saved_pct = (unfused_ms > 1e-6) ? ((1.0 - fused_ms / unfused_ms) * 100.0) : 0.0;
            rows.push_back(row);
        }
    }

    src_ready.reset();
    host_pool.clear();
    backend.clear_pool();
    return rows;
}

struct BatchWatermarkRow {
    std::string backend_name;
    size_t items = 0;
    double wall_ms = 0.0;
    double throughput_ips = 0.0;
    double host_peak_mb = 0.0;
    double host_hit_pct = 0.0;
    double device_peak_mb = 0.0;
    double device_hit_pct = 0.0;
    uint64_t l1_hits = 0;
    uint64_t l2_hits = 0;
    double interactive_mean_ms = 0.0;
    double interactive_max_ms = 0.0;
    uint64_t preemptions = 0;
};

BatchWatermarkRow benchmark_batch_and_watermarks(ComputeBackend& backend, int32_t tile_size) {
    namespace fs = std::filesystem;
    BatchWatermarkRow row;
    row.backend_name = backend.name();
    constexpr size_t kBatchCount = 12;
    constexpr int32_t kW = 1280;
    constexpr int32_t kH = 854;
    row.items = kBatchCount;

    const fs::path tmp_dir = fs::temp_directory_path() / "portraitflow_bench_batch_p3";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    struct DirGuard {
        fs::path d;
        ~DirGuard() {
            std::error_code e;
            fs::remove_all(d, e);
        }
    } guard{tmp_dir};

    auto sample_src = generate_detectable_synthetic_portrait(kW, kH, 42);
    std::vector<BatchItemSpec> items;
    items.reserve(kBatchCount);
    for (size_t i = 0; i < kBatchCount; ++i) {
        BatchItemSpec it;
        it.input_path = (tmp_dir / ("src_" + std::to_string(i) + ".png")).string();
        it.output_path = (tmp_dir / ("dst_" + std::to_string(i) + ".jpg")).string();
        save_image_file(it.input_path, *sample_src, ColorSpace::SRGB);
        items.push_back(it);
    }

    const auto specs10 = make_p2_effect_specs(10);
    MultiLevelCache cache;
    AsyncTaskScheduler sched(2);

    // Run foreground InteractivePreview probes alongside the BatchExport run on a shared scheduler.
    // Separate thread injects 4 high-priority preview ticks across the first 120ms so preemption is measured.
    std::vector<double> preview_latencies;
    std::mutex lat_m;
    std::atomic<bool> batch_done{false};
    auto preview_src_img = resize_bilinear_cpu(*sample_src, 640, 427);
    HostBufferPool fg_pool;

    std::thread fg_injector([&]() {
        for (int p = 0; p < 4 && !batch_done.load(); ++p) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            const auto t0 = std::chrono::steady_clock::now();
            auto fut_pair = sched.submit(TaskPriority::InteractivePreview, [&](const CancellationToken&) {
                PortraitSession sess(preview_src_img, make_p2_effect_specs(3), true, 4.0f, false);
                sess.set_effect_param(1, "warmth", 0.15f + 0.04f * static_cast<float>(p));
                sess.render_export(backend, fg_pool, tile_size, true, nullptr, false);
            });
            fut_pair.first.wait();
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            std::lock_guard<std::mutex> lk(lat_m);
            preview_latencies.push_back(ms);
        }
    });

    const BatchReport rep = BatchProcessor::run_batch(
        items, specs10, backend, cache, &sched, ColorSpace::DisplayP3, true, true, tile_size, 2, true);
    batch_done.store(true);
    fg_injector.join();
    sched.wait_all();

    const SchedulerStats sst = sched.stats();
    row.wall_ms = rep.total_wall_ms;
    row.throughput_ips =
        (rep.total_wall_ms > 1e-6) ? (static_cast<double>(rep.succeeded) * 1000.0 / rep.total_wall_ms) : 0.0;
    row.host_peak_mb = bytes_to_mb(rep.peak_host_pool_bytes);
    row.host_hit_pct = rep.host_pool_hit_rate * 100.0;
    row.device_peak_mb = bytes_to_mb(rep.peak_device_pool_bytes);
    row.device_hit_pct = rep.device_pool_hit_rate * 100.0;
    row.l1_hits = rep.l1_prefetch_hits;
    row.l2_hits = rep.l2_prefetch_hits;
    row.preemptions = sst.high_priority_preemptions;
    if (!preview_latencies.empty()) {
        double sum = 0.0;
        double mx = 0.0;
        for (double v : preview_latencies) {
            sum += v;
            if (v > mx) mx = v;
        }
        row.interactive_mean_ms = sum / static_cast<double>(preview_latencies.size());
        row.interactive_max_ms = mx;
    }

    backend.clear_pool();
    fg_pool.clear();
    return row;
}

struct HybridBenchRow {
    std::string workload;
    std::string resolution;
    std::string mode_label;
    bool ok = true;
    std::string error_msg;
    double median_ms = 0.0;
    double cpu_ref_ms = 0.0;
    double gpu_ref_ms = 0.0;
    uint32_t cpu_tiles = 0;
    uint32_t gpu_tiles = 0;
    uint32_t total_tiles = 0;
    bool is_hybrid_row = false;
    bool used_fallback = false;
    std::string fallback_reason;
    HybridStats hybrid_stats;
};

struct HybridProbeResult {
    bool ok = true;
    std::string error_msg;
    double median_ms = 0.0;
    ExecutionStats rep_stats;
    uint32_t full_tile_count = 0;
};

HybridProbeResult measure_hybrid_point(const std::vector<EffectSpec>& specs,
                                       bool with_face_analysis,
                                       const ImagePtr& base_src,
                                       ComputeBackend& cpu_backend,
                                       ComputeBackend* gpu_backend,
                                       int32_t tile_size,
                                       int32_t iters,
                                       ExecutionMode mode,
                                       float threshold_ms,
                                       bool warm_source,
                                       bool ensure_host_output = true,
                                       bool enable_fusion = false) {
    HybridProbeResult out;
    out.full_tile_count = static_cast<uint32_t>(
        TileScheduler::partition(base_src->width(), base_src->height(), tile_size, 0, Rect{}).size());

    std::vector<double> times;
    std::vector<ExecutionStats> runs;
    times.reserve(static_cast<size_t>(iters));
    runs.reserve(static_cast<size_t>(iters));

    try {
        if (warm_source) {
            HostBufferPool host_pool;
            if (gpu_backend) {
                gpu_backend->clear_pool();
                gpu_backend->reset_stats();
            }
            ImagePtr src = base_src->clone();
            if (gpu_backend && mode != ExecutionMode::CPU) {
                gpu_backend->ensure_device(*src);
                gpu_backend->synchronize();
            }
            auto pipe = build_portrait_pipeline(src, specs, true, 4.0f, with_face_analysis);

            ExecuteOptions opts;
            opts.tile_size = tile_size;
            opts.resolution_scale = 1.0f;
            opts.ensure_host_output = ensure_host_output;
            opts.force_full_recompute = true;
            opts.enable_fusion = enable_fusion;
            opts.execution_mode = mode;
            opts.hybrid_min_benefit_ms = threshold_ms;

            // Warmup pass: warms buffer pools and calibrates HybridCostModel EMA.
            pipe.graph.execute_hybrid(pipe.output_id, pipe.output_port,
                                      cpu_backend, gpu_backend, host_pool, opts, nullptr);

            for (int32_t k = 0; k < iters; ++k) {
                ExecutionStats st;
                pipe.graph.execute_hybrid(pipe.output_id, pipe.output_port,
                                          cpu_backend, gpu_backend, host_pool, opts, &st);
                times.push_back(st.total_ms);
                runs.push_back(std::move(st));
            }

            pipe.graph.clear_cache();
            src.reset();
            host_pool.clear();
            if (gpu_backend) {
                gpu_backend->clear_pool();
            }
        } else {
            for (int32_t k = 0; k < iters; ++k) {
                HostBufferPool cold_pool;
                if (gpu_backend) {
                    gpu_backend->clear_pool();
                    gpu_backend->reset_stats();
                }
                ImagePtr src = base_src->clone();  // Fresh HostOnly buffer
                auto pipe = build_portrait_pipeline(src, specs, true, 4.0f, with_face_analysis);

                ExecuteOptions opts;
                opts.tile_size = tile_size;
                opts.resolution_scale = 1.0f;
                opts.ensure_host_output = ensure_host_output;
                opts.force_full_recompute = false;
                opts.enable_fusion = enable_fusion;
                opts.execution_mode = mode;
                opts.hybrid_min_benefit_ms = threshold_ms;

                ExecutionStats st;
                pipe.graph.execute_hybrid(pipe.output_id, pipe.output_port,
                                          cpu_backend, gpu_backend, cold_pool, opts, &st);
                times.push_back(st.total_ms);
                runs.push_back(std::move(st));

                pipe.graph.clear_cache();
                src.reset();
                cold_pool.clear();
                if (gpu_backend) {
                    gpu_backend->clear_pool();
                }
            }
        }

        std::vector<size_t> order(times.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return times[a] < times[b]; });

        out.median_ms = median_value(times);
        out.rep_stats = runs[order[order.size() / 2]];
    } catch (const std::exception& ex) {
        out.ok = false;
        out.error_msg = ex.what();
        if (gpu_backend) {
            gpu_backend->clear_pool();
        }
        std::cerr << "[HybridBench]   ERROR (" << execution_mode_name(mode)
                  << (gpu_backend ? (" " + gpu_backend->name()) : "")
                  << "): " << ex.what() << "\n";
    }
    return out;
}

std::string make_res_label(int32_t w, int32_t h) {
    const double mp = (static_cast<double>(w) * static_cast<double>(h)) / 1e6;
    return std::to_string(w) + "x" + std::to_string(h) + " (" + fmt_num(mp, 2) + " MP)";
}

void append_hybrid_table_rows(std::ostringstream& md, const std::vector<HybridBenchRow>& rows) {
    md << "| Workload | Resolution | Mode | Median Time (ms) | Speedup vs CPU | Speedup vs GPU | "
       << "Tiles (CPU / GPU / Total) | Fallback / Reason |\n"
       << "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |\n";
    for (const auto& r : rows) {
        if (!r.ok) {
            md << "| " << r.workload << " | " << r.resolution << " | " << r.mode_label
               << " | N/A | — | — | — | Error: " << sanitize_md_cell(r.error_msg) << " |\n";
            continue;
        }
        const std::string vs_cpu = (r.cpu_ref_ms > 1e-6 && r.median_ms > 1e-6)
                                       ? (fmt_num(r.cpu_ref_ms / r.median_ms, 2) + "x")
                                       : "—";
        const std::string vs_gpu = (r.gpu_ref_ms > 1e-6 && r.median_ms > 1e-6)
                                       ? (fmt_num(r.gpu_ref_ms / r.median_ms, 2) + "x")
                                       : "—";
        const std::string tiles_str = std::to_string(r.cpu_tiles) + " / " +
                                      std::to_string(r.gpu_tiles) + " / " +
                                      std::to_string(r.total_tiles);
        std::string fb_str = "—";
        if (r.is_hybrid_row) {
            if (r.used_fallback) {
                fb_str = r.fallback_reason.empty()
                             ? "Yes"
                             : ("Yes: " + sanitize_md_cell(r.fallback_reason));
            } else {
                fb_str = "No";
            }
        }
        md << "| " << r.workload << " | " << r.resolution << " | " << r.mode_label << " | "
           << fmt_ms(r.median_ms) << " | " << vs_cpu << " | " << vs_gpu << " | "
           << tiles_str << " | " << fb_str << " |\n";
    }
}

int run_hybrid_benchmark_suite(const BenchConfig& cfg,
                               ComputeBackend& cpu_backend,
                               ComputeBackend* opencl_backend,
                               ComputeBackend* vulkan_backend,
                               uint32_t hw_threads) {
    const bool has_vulkan = (vulkan_backend && vulkan_backend->is_available());
    const bool has_opencl = (opencl_backend && opencl_backend->is_available());

    ComputeBackend* primary_gpu = nullptr;
    if (cfg.backend == "vulkan") {
        if (!has_vulkan) {
            std::cerr << "Error: --backend vulkan requested, but Vulkan is unavailable.\n";
            return 1;
        }
        primary_gpu = vulkan_backend;
    } else if (cfg.backend == "opencl") {
        if (!has_opencl) {
            std::cerr << "Error: --backend opencl requested, but OpenCL is unavailable.\n";
            return 1;
        }
        primary_gpu = opencl_backend;
    } else {
        primary_gpu = has_vulkan ? vulkan_backend : (has_opencl ? opencl_backend : nullptr);
    }

    if (!primary_gpu) {
        std::cerr << "Error: no GPU backend available for Three-Mode Hybrid benchmark.\n";
        return 1;
    }

    const std::string cpu_brand = query_cpu_brand_string();
    const std::string os_version = query_os_version_string();

    struct WorkloadDef {
        std::string name;
        std::vector<EffectSpec> specs;
        bool with_face_analysis = false;
        bool enable_fusion = false;
    };
    const std::vector<WorkloadDef> workloads = {
        {"Texture Chain (3-op P1.5)", make_p15_effect_specs(3), false, false},
        {"Color Grading Chain (4-op P2)", make_color_chain_specs(), false, false},
        {"Full Portrait Preset (10-op P2 + FaceAnalysis)", make_p2_effect_specs(10), true, false},
    };
    const WorkloadDef fused_10op_workload{
        "Full Portrait Preset Fused (10-op P2 + FaceAnalysis)", make_p2_effect_specs(10), true, true};

    struct ResDef {
        int32_t w = 0;
        int32_t h = 0;
        std::string label;
        bool is_large = false;
    };
    const std::vector<ResDef> resolutions = {
        {512, 512, make_res_label(512, 512), false},
        {1920, 1280, make_res_label(1920, 1280), false},
        {3840, 2160, make_res_label(3840, 2160), true},
        {7008, 4672, make_res_label(7008, 4672), true},
    };

    std::vector<HybridBenchRow> warm_rows;
    std::vector<HybridBenchRow> cold_rows;
    std::vector<HybridBenchRow> telemetry_rows;

    auto make_row = [](const std::string& wl,
                       const std::string& res_label,
                       const std::string& mode_label,
                       const HybridProbeResult& probe,
                       double cpu_ms,
                       double gpu_ms,
                       ExecutionMode mode) {
        HybridBenchRow row;
        row.workload = wl;
        row.resolution = res_label;
        row.mode_label = mode_label;
        row.ok = probe.ok;
        row.error_msg = probe.error_msg;
        row.median_ms = probe.median_ms;
        row.cpu_ref_ms = cpu_ms;
        row.gpu_ref_ms = gpu_ms;
        if (mode == ExecutionMode::CPU) {
            row.cpu_tiles = probe.full_tile_count;
            row.gpu_tiles = 0;
            row.total_tiles = probe.full_tile_count;
            row.is_hybrid_row = false;
        } else if (mode == ExecutionMode::GPU) {
            row.cpu_tiles = 0;
            row.gpu_tiles = probe.full_tile_count;
            row.total_tiles = probe.full_tile_count;
            row.is_hybrid_row = false;
        } else {
            row.cpu_tiles = probe.rep_stats.hybrid.cpu_tiles;
            row.gpu_tiles = probe.rep_stats.hybrid.gpu_tiles;
            row.total_tiles = probe.rep_stats.hybrid.total_tiles;
            row.is_hybrid_row = true;
            row.used_fallback = probe.rep_stats.hybrid.used_fallback;
            row.fallback_reason = probe.rep_stats.hybrid.fallback_reason;
            row.hybrid_stats = probe.rep_stats.hybrid;
        }
        return row;
    };

    const bool has_custom_threshold = (cfg.hybrid_threshold_ms > 0.0f);

    for (const auto& res : resolutions) {
        std::cerr << "[HybridBench] Generating synthetic portrait " << res.label << "...\n";
        ImagePtr base_src = generate_synthetic_portrait(res.w, res.h, 42);

        std::vector<WorkloadDef> res_workloads = workloads;
        if (res.w >= 7000) {
            res_workloads.push_back(fused_10op_workload);
        }

        for (const auto& wl : res_workloads) {
            std::cerr << "[HybridBench]   Warm-Source " << res.label << " | " << wl.name << "...\n";
            const auto p_cpu = measure_hybrid_point(
                wl.specs, wl.with_face_analysis, base_src, cpu_backend, nullptr,
                cfg.tile_size, cfg.iters, ExecutionMode::CPU, 0.0f, true, true, wl.enable_fusion);
            const auto p_gpu = measure_hybrid_point(
                wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                cfg.tile_size, cfg.iters, ExecutionMode::GPU, 0.0f, true, true, wl.enable_fusion);
            const auto p_hyb_def = measure_hybrid_point(
                wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, 0.0f, true, true, wl.enable_fusion);
            const auto p_hyb_frc = measure_hybrid_point(
                wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, -1.0f, true, true, wl.enable_fusion);

            const std::string gpu_label = "GPU (" + primary_gpu->name() + ")";
            warm_rows.push_back(make_row(wl.name, res.label, "CPU", p_cpu, p_cpu.median_ms, p_gpu.median_ms, ExecutionMode::CPU));
            warm_rows.push_back(make_row(wl.name, res.label, gpu_label, p_gpu, p_cpu.median_ms, p_gpu.median_ms, ExecutionMode::GPU));
            auto row_def = make_row(wl.name, res.label, "HYBRID (default)", p_hyb_def, p_cpu.median_ms, p_gpu.median_ms, ExecutionMode::Hybrid);
            auto row_frc = make_row(wl.name, res.label, "HYBRID (forced)", p_hyb_frc, p_cpu.median_ms, p_gpu.median_ms, ExecutionMode::Hybrid);
            warm_rows.push_back(row_def);
            warm_rows.push_back(row_frc);
            telemetry_rows.push_back(row_def);
            telemetry_rows.push_back(row_frc);

            if (has_custom_threshold) {
                const auto p_hyb_cst = measure_hybrid_point(
                    wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                    cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, cfg.hybrid_threshold_ms, true, true, wl.enable_fusion);
                auto row_cst = make_row(
                    wl.name, res.label,
                    "HYBRID (threshold=" + fmt_num(cfg.hybrid_threshold_ms, 2) + "ms)",
                    p_hyb_cst, p_cpu.median_ms, p_gpu.median_ms, ExecutionMode::Hybrid);
                warm_rows.push_back(row_cst);
            }

            if (res.is_large) {
                std::cerr << "[HybridBench]   Cold First Run " << res.label << " | " << wl.name << "...\n";
                const auto c_cpu = measure_hybrid_point(
                    wl.specs, wl.with_face_analysis, base_src, cpu_backend, nullptr,
                    cfg.tile_size, cfg.iters, ExecutionMode::CPU, 0.0f, false, true, wl.enable_fusion);
                const auto c_gpu = measure_hybrid_point(
                    wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                    cfg.tile_size, cfg.iters, ExecutionMode::GPU, 0.0f, false, true, wl.enable_fusion);
                const auto c_hyb_def = measure_hybrid_point(
                    wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                    cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, 0.0f, false, true, wl.enable_fusion);
                const auto c_hyb_frc = measure_hybrid_point(
                    wl.specs, wl.with_face_analysis, base_src, cpu_backend, primary_gpu,
                    cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, -1.0f, false, true, wl.enable_fusion);

                cold_rows.push_back(make_row(wl.name, res.label, "CPU", c_cpu, c_cpu.median_ms, c_gpu.median_ms, ExecutionMode::CPU));
                cold_rows.push_back(make_row(wl.name, res.label, gpu_label, c_gpu, c_cpu.median_ms, c_gpu.median_ms, ExecutionMode::GPU));
                cold_rows.push_back(make_row(wl.name, res.label, "HYBRID (default)", c_hyb_def, c_cpu.median_ms, c_gpu.median_ms, ExecutionMode::Hybrid));
                cold_rows.push_back(make_row(wl.name, res.label, "HYBRID (forced)", c_hyb_frc, c_cpu.median_ms, c_gpu.median_ms, ExecutionMode::Hybrid));
            }
        }
    }

    // Vulkan vs OpenCL comparison when both GPU backends are available.
    std::vector<HybridBenchRow> gpu_cmp_rows;
    if (has_vulkan && has_opencl && cfg.backend != "vulkan" && cfg.backend != "opencl") {
        const std::vector<ResDef> cmp_resolutions = {
            {1920, 1280, make_res_label(1920, 1280), false},
            {3840, 2160, make_res_label(3840, 2160), true},
            {7008, 4672, make_res_label(7008, 4672), true},
        };
        const std::vector<WorkloadDef> cmp_workloads = {
            workloads[0],
            workloads[2],
        };
        for (const auto& res : cmp_resolutions) {
            ImagePtr base_src = generate_synthetic_portrait(res.w, res.h, 42);
            std::vector<WorkloadDef> res_cmp_wls = cmp_workloads;
            if (res.w >= 7000) {
                res_cmp_wls.push_back(fused_10op_workload);
            }
            for (const auto& wl : res_cmp_wls) {
                std::cerr << "[HybridBench]   Vulkan vs OpenCL " << res.label << " | " << wl.name << "...\n";
                double cpu_ref = 0.0;
                for (const auto& wr : warm_rows) {
                    if (wr.workload == wl.name && wr.resolution == res.label && wr.mode_label == "CPU") {
                        cpu_ref = wr.median_ms;
                        break;
                    }
                }
                for (ComputeBackend* gpu : {vulkan_backend, opencl_backend}) {
                    const auto g_only = measure_hybrid_point(
                        wl.specs, wl.with_face_analysis, base_src, cpu_backend, gpu,
                        cfg.tile_size, cfg.iters, ExecutionMode::GPU, 0.0f, true, true, wl.enable_fusion);
                    const auto g_def = measure_hybrid_point(
                        wl.specs, wl.with_face_analysis, base_src, cpu_backend, gpu,
                        cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, 0.0f, true, true, wl.enable_fusion);
                    const auto g_frc = measure_hybrid_point(
                        wl.specs, wl.with_face_analysis, base_src, cpu_backend, gpu,
                        cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, -1.0f, true, true, wl.enable_fusion);

                    gpu_cmp_rows.push_back(make_row(
                        wl.name, res.label, "GPU (" + gpu->name() + ")",
                        g_only, cpu_ref, g_only.median_ms, ExecutionMode::GPU));
                    gpu_cmp_rows.push_back(make_row(
                        wl.name, res.label, "HYBRID (default, " + gpu->name() + ")",
                        g_def, cpu_ref, g_only.median_ms, ExecutionMode::Hybrid));
                    gpu_cmp_rows.push_back(make_row(
                        wl.name, res.label, "HYBRID (forced, " + gpu->name() + ")",
                        g_frc, cpu_ref, g_only.median_ms, ExecutionMode::Hybrid));
                }
            }
        }
    }

    // Device-resident (ensure_host_output = false) single-GPU fallback verification probe.
    std::vector<HybridBenchRow> device_resident_rows;
    {
        std::cerr << "[HybridBench]   Device-Resident (ensure_host_output=false) probe on 3840x2160...\n";
        ImagePtr src_4k = generate_synthetic_portrait(3840, 2160, 42);
        const auto& wl = workloads[2];
        const std::string res_4k = make_res_label(3840, 2160);
        const auto p_gpu_dev = measure_hybrid_point(
            wl.specs, wl.with_face_analysis, src_4k, cpu_backend, primary_gpu,
            cfg.tile_size, cfg.iters, ExecutionMode::GPU, 0.0f, true, false);
        const auto p_hyb_dev_def = measure_hybrid_point(
            wl.specs, wl.with_face_analysis, src_4k, cpu_backend, primary_gpu,
            cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, 0.0f, true, false);
        const auto p_hyb_dev_frc = measure_hybrid_point(
            wl.specs, wl.with_face_analysis, src_4k, cpu_backend, primary_gpu,
            cfg.tile_size, cfg.iters, ExecutionMode::Hybrid, -1.0f, true, false);

        double cpu_ref = 0.0;
        for (const auto& wr : warm_rows) {
            if (wr.workload == wl.name && wr.resolution == res_4k && wr.mode_label == "CPU") {
                cpu_ref = wr.median_ms;
                break;
            }
        }
        device_resident_rows.push_back(make_row(
            wl.name + " [ensure_host=false]", res_4k, "GPU (" + primary_gpu->name() + ")",
            p_gpu_dev, cpu_ref, p_gpu_dev.median_ms, ExecutionMode::GPU));
        device_resident_rows.push_back(make_row(
            wl.name + " [ensure_host=false]", res_4k, "HYBRID (default)",
            p_hyb_dev_def, cpu_ref, p_gpu_dev.median_ms, ExecutionMode::Hybrid));
        device_resident_rows.push_back(make_row(
            wl.name + " [ensure_host=false]", res_4k, "HYBRID (forced)",
            p_hyb_dev_frc, cpu_ref, p_gpu_dev.median_ms, ExecutionMode::Hybrid));
    }

    // Format Markdown Report.
    std::ostringstream md;
    md << "# PortraitFlow v" << PORTRAITFLOW_VERSION_STRING << " Three-Mode Hybrid Benchmark Report\n\n";
    md << "> **Methodology & Synthetic Generator Disclosure**\n"
       << "> - All measurements were executed directly by `portraitflow_bench --hybrid-benchmark` on this host; "
       << "zero figures are estimated or interpolated.\n"
       << "> - Inputs use PortraitFlow's deterministic synthetic portrait generator (`generate_synthetic_portrait`), "
       << "which exercises skin smoothing, frequency separation, color grading, and face/body geometry warps — "
       << "**NOT photographic visual-quality sign-off**.\n"
       << "> - Every steady-state and cold-start timing is the **median of " << cfg.iters
       << " real execution runs** (`tile_size=" << cfg.tile_size << " px`).\n"
       << "> - **Warm-Source Steady Export** pre-uploads the source buffer to GPU VRAM once and runs 1 warmup pass "
       << "(warming pools and calibrating the runtime EMA cost model) before timing `force_full_recompute=true` "
       << "with `ensure_host_output=true`.\n"
       << "> - **Cold First Run** starts each iteration from a fresh `HostOnly` source clone, fresh `ComputeGraph` "
       << "(cold cost-model seed), and cleared buffer pools (`force_full_recompute=false`).\n\n";

    md << "## 1. Host Hardware & Environment\n\n"
       << "| Component | Measured Configuration |\n"
       << "| --- | --- |\n"
       << "| Operating System | " << os_version << " |\n"
       << "| Host CPU | " << cpu_brand << " (hardware threads: " << hw_threads << ") |\n"
       << "| CPU Backend (`cpu->device_info()`) | " << cpu_backend.device_info() << " |\n"
       << "| Vulkan Backend (`vulkan->device_info()`) | "
       << (has_vulkan ? vulkan_backend->device_info()
                      : ("Unavailable — " + (vulkan_backend ? vulkan_backend->unavailability_reason() : "null")))
       << " |\n"
       << "| OpenCL Backend (`opencl->device_info()`) | "
       << (has_opencl ? opencl_backend->device_info()
                      : ("Unavailable — " + (opencl_backend ? opencl_backend->unavailability_reason() : "null")))
       << " |\n"
       << "| Primary GPU for Matrix | " << primary_gpu->name() << " |\n"
       << "| Tile Size / Timed Runs | " << cfg.tile_size << " px / median of " << cfg.iters << " runs |\n"
       << "| Hybrid Default Threshold | " << fmt_num(ExecuteOptions::kDefaultHybridMinBenefitMs, 2)
       << " ms net predicted savings (`hybrid_min_benefit_ms = 0.0f`) |\n\n";

    md << "## 2. Hybrid Cost Model & Threshold Architecture\n\n"
       << "- **Cost Model Selected**: **Measured Operator Profile Seed + Runtime EMA Calibration** (`HybridCostModel`, "
       << "instance-owned by `ComputeGraph`).\n"
       << "- **Why This Model**: Pure offline static tables fail across different host CPU/GPU hardware ratios, while "
       << "pure online probing stalls Frame 1 on small or negative-gain images. Seeding `HybridCostModel` with measured "
       << "operator `ms/MP`, dispatch launch, and H2D/D2H bandwidth priors enables accurate **Frame-1 cold-start gating**, "
       << "while runtime Exponential Moving Average (EMA) updates (`observe_execution`, `observe_tile_rate`) automatically "
       << "calibrate compute and PCIe transfer scales to the actual host hardware at runtime.\n"
       << "- **Default Net-Benefit Threshold (`1.5 ms`)**: `HybridCostModel::evaluate` predicts `T_cpu_only`, `T_gpu_only`, "
       << "`T_single = min(T_cpu_only, T_gpu_only)`, and concurrent `T_hybrid_est`. Hybrid execution is activated only when "
       << "`predicted_benefit_ms = T_single - T_hybrid_est >= 1.5 ms` (`ExecuteOptions::kDefaultHybridMinBenefitMs`), "
       << "falling back cleanly to single-device execution when synchronization/readback overhead outweighs splitting.\n"
       << "- **Straggler Tail-Guard**: During concurrent work-queue execution, the CPU worker refuses to pull another tile "
       << "when predicted CPU tile duration exceeds estimated GPU remaining queue duration, preventing slow CPU tail tiles "
       << "from delaying frame completion.\n"
       << "- **`ensure_host_output = false` Single-GPU Rule**: When callers request device-resident output without host "
       << "readback, splitting tiles to the CPU would require re-uploading CPU tiles across PCIe to VRAM. `HybridCostModel` "
       << "routes `ensure_host_output = false` directly to single GPU (`used_fallback = true`).\n\n";

    md << "## 3. Three-Mode Performance Matrix — Warm-Source Steady Export\n\n"
       << "*Compares `CPU`, `GPU (" << primary_gpu->name() << ")`, `HYBRID (default)` (`1.5 ms` benefit gate), "
       << "and `HYBRID (forced)` (`hybrid_min_benefit_ms = -1.0`, `0.0 ms` barrier) across small and large images.*\n\n";
    append_hybrid_table_rows(md, warm_rows);
    md << "\n";

    md << "## 4. Cold First Run — Large Images (`HostOnly` Source & Cleared Pools)\n\n"
       << "*Includes initial GPU H2D upload (occurring inside the GPU worker while the CPU worker starts immediately at `t = 0`) "
       << "and cold-start `HybridCostModel` gating.*\n\n";
    append_hybrid_table_rows(md, cold_rows);
    md << "\n";

    if (!gpu_cmp_rows.empty()) {
        md << "## 5. Vulkan vs OpenCL Hybrid Comparison (Warm-Source Steady Export)\n\n"
           << "*Evaluates both GPU backends individually and paired with CPU (`" << cpu_brand << "`) in Hybrid mode.*\n\n";
        append_hybrid_table_rows(md, gpu_cmp_rows);
        md << "\n";
    }

    md << "## " << (gpu_cmp_rows.empty() ? "5" : "6")
       << ". Hybrid Worker Telemetry & Device-Residency Verification\n\n"
       << "### Device-Resident Output (`ensure_host_output = false`) Single-GPU Rule\n\n";
    append_hybrid_table_rows(md, device_resident_rows);
    md << "\n";

    md << "### Per-Workload Cost-Model Predictions & Worker Timings (Warm-Source Steady Export)\n\n"
       << "| Workload | Resolution | Mode | Pred Single (ms) | Pred Hybrid (ms) | Pred Benefit (ms) | "
       << "CPU Worker (ms) | GPU Worker (ms) | Coord Sync (ms) | Queue Pops |\n"
       << "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& r : telemetry_rows) {
        if (!r.ok) {
            md << "| " << r.workload << " | " << r.resolution << " | " << r.mode_label
               << " | N/A | N/A | N/A | N/A | N/A | N/A | — |\n";
            continue;
        }
        const auto& hs = r.hybrid_stats;
        md << "| " << r.workload << " | " << r.resolution << " | " << r.mode_label << " | "
           << fmt_ms(hs.predicted_single_ms) << " | " << fmt_ms(hs.predicted_hybrid_ms) << " | "
           << fmt_ms(hs.predicted_benefit_ms) << " | " << fmt_ms(hs.cpu_worker_ms) << " | "
           << fmt_ms(hs.gpu_worker_ms) << " | " << fmt_ms(hs.coord_sync_ms) << " | "
           << hs.work_queue_pops << " |\n";
    }
    md << "\n";

    const std::string report_text = md.str();
    std::cout << report_text;

    namespace fs = std::filesystem;
    const fs::path out_path(cfg.hybrid_benchmark_path);
    if (out_path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(cfg.hybrid_benchmark_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Error: failed to open --hybrid-benchmark file for writing: "
                  << cfg.hybrid_benchmark_path << "\n";
        return 1;
    }
    ofs << report_text;
    ofs.close();
    std::cerr << "Wrote Hybrid benchmark report to: " << cfg.hybrid_benchmark_path << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    bool show_help = false;
    if (!parse_args(argc, argv, cfg, show_help)) {
        print_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    const uint32_t hw_threads = std::max<uint32_t>(1, std::thread::hardware_concurrency());
    auto cpu_backend = create_cpu_backend(0);
    auto opencl_backend = create_opencl_backend();
    auto vulkan_backend = create_vulkan_backend();

    if (!cfg.hybrid_benchmark_path.empty()) {
        return run_hybrid_benchmark_suite(
            cfg, *cpu_backend, opencl_backend.get(), vulkan_backend.get(), hw_threads);
    }

    const ExecutionMode exec_mode = parse_execution_mode(cfg.mode);
    const bool want_cpu = (cfg.backend == "cpu" || cfg.backend == "both" || cfg.backend == "all");
    const bool want_opencl = (cfg.backend == "opencl" || cfg.backend == "both" || cfg.backend == "all");
    const bool want_vulkan = (cfg.backend == "vulkan" || cfg.backend == "all");

    std::vector<BenchExecTarget> active_targets;
    if (exec_mode == ExecutionMode::Hybrid) {
        ComputeBackend* gpu = nullptr;
        if (cfg.backend == "vulkan") {
            if (!vulkan_backend || !vulkan_backend->is_available()) {
                std::cerr << "Vulkan backend requested but unavailable.\n";
                return 1;
            }
            gpu = vulkan_backend.get();
        } else if (cfg.backend == "opencl") {
            if (!opencl_backend || !opencl_backend->is_available()) {
                std::cerr << "OpenCL backend requested but unavailable.\n";
                return 1;
            }
            gpu = opencl_backend.get();
        } else if (cfg.backend != "cpu") {
            if (vulkan_backend && vulkan_backend->is_available()) {
                gpu = vulkan_backend.get();
            } else if (opencl_backend && opencl_backend->is_available()) {
                gpu = opencl_backend.get();
            }
        }
        ComputeBackend* primary = gpu ? gpu : cpu_backend.get();
        active_targets.push_back({
            gpu ? ("Hybrid (" + gpu->name() + "+CPU)") : "Hybrid (CPU fallback)",
            primary, cpu_backend.get(), gpu, ExecutionMode::Hybrid, cfg.hybrid_threshold_ms
        });
    } else if (exec_mode == ExecutionMode::CPU) {
        active_targets.push_back({
            cpu_backend->name(), cpu_backend.get(), cpu_backend.get(), nullptr,
            ExecutionMode::CPU, cfg.hybrid_threshold_ms
        });
    } else if (exec_mode == ExecutionMode::GPU) {
        if (want_opencl && opencl_backend && opencl_backend->is_available()) {
            active_targets.push_back({
                opencl_backend->name(), opencl_backend.get(), cpu_backend.get(), opencl_backend.get(),
                ExecutionMode::GPU, cfg.hybrid_threshold_ms
            });
        } else if (cfg.backend == "opencl") {
            std::cerr << "OpenCL backend requested but unavailable.\n";
            return 1;
        }
        if (want_vulkan && vulkan_backend && vulkan_backend->is_available()) {
            active_targets.push_back({
                vulkan_backend->name(), vulkan_backend.get(), cpu_backend.get(), vulkan_backend.get(),
                ExecutionMode::GPU, cfg.hybrid_threshold_ms
            });
        } else if (cfg.backend == "vulkan") {
            std::cerr << "Vulkan backend requested but unavailable.\n";
            return 1;
        }
    } else {
        if (want_cpu) {
            active_targets.push_back({
                cpu_backend->name(), cpu_backend.get(), cpu_backend.get(), nullptr,
                ExecutionMode::Auto, cfg.hybrid_threshold_ms
            });
        }
        if (want_opencl) {
            if (opencl_backend && opencl_backend->is_available()) {
                active_targets.push_back({
                    opencl_backend->name(), opencl_backend.get(), cpu_backend.get(), opencl_backend.get(),
                    ExecutionMode::Auto, cfg.hybrid_threshold_ms
                });
            } else if (cfg.backend == "opencl") {
                std::cerr << "OpenCL backend requested but unavailable: "
                          << (opencl_backend ? opencl_backend->unavailability_reason() : "null") << "\n";
                return 1;
            }
        }
        if (want_vulkan) {
            if (vulkan_backend && vulkan_backend->is_available()) {
                active_targets.push_back({
                    vulkan_backend->name(), vulkan_backend.get(), cpu_backend.get(), vulkan_backend.get(),
                    ExecutionMode::Auto, cfg.hybrid_threshold_ms
                });
            } else if (cfg.backend == "vulkan") {
                std::cerr << "Vulkan backend requested but unavailable: "
                          << (vulkan_backend ? vulkan_backend->unavailability_reason() : "null") << "\n";
                return 1;
            }
        }
    }

    if (active_targets.empty()) {
        std::cerr << "No active compute backends available to benchmark.\n";
        return 1;
    }

    // One-time synthetic input preparation (measured and reported separately from compute).
    const auto prep_t0 = std::chrono::steady_clock::now();
    ImagePtr full_src = generate_synthetic_portrait(cfg.full_w, cfg.full_h, 42);
    const auto prep_t1 = std::chrono::steady_clock::now();
    ImagePtr preview_src = (cfg.preview_w == cfg.full_w && cfg.preview_h == cfg.full_h)
                               ? full_src->clone()
                               : resize_bilinear_cpu(*full_src, cfg.preview_w, cfg.preview_h);
    const auto prep_t2 = std::chrono::steady_clock::now();

    const double gen_full_ms = std::chrono::duration<double, std::milli>(prep_t1 - prep_t0).count();
    const double resize_preview_ms = std::chrono::duration<double, std::milli>(prep_t2 - prep_t1).count();

    const Rect roi_rect{
        (cfg.full_w - cfg.roi_w) / 2,
        (cfg.full_h - cfg.roi_h) / 2,
        cfg.roi_w,
        cfg.roi_h,
    };

    // === Table 1 & Table 5: Cold vs Warm Cache, Resolution Tiers, and Segmented Critical Path ===
    std::vector<TierResult> tier_results;
    std::vector<PhaseProfileRow> phase_rows;
    for (const auto& target : active_targets) {
        const bool is_cpu = (target.mode == ExecutionMode::CPU) ||
                            (target.mode == ExecutionMode::Auto && target.primary->type() == BackendType::CPU);
        const bool large_full = (static_cast<int64_t>(cfg.full_w) * static_cast<int64_t>(cfg.full_h) >= 16000000LL);
        const int32_t full_iters = (is_cpu && large_full) ? 1 : cfg.iters;

        tier_results.push_back(benchmark_tier(
            target, preview_src,
            "Preview (" + std::to_string(cfg.preview_w) + "x" + std::to_string(cfg.preview_h) + ")",
            Rect{}, cfg.tile_size, cfg.iters, true, &phase_rows));

        tier_results.push_back(benchmark_tier(
            target, full_src,
            "100% ROI (" + std::to_string(cfg.roi_w) + "x" + std::to_string(cfg.roi_h) + " on " +
                std::to_string(cfg.full_w) + "x" + std::to_string(cfg.full_h) + ")",
            roi_rect, cfg.tile_size, cfg.iters, false, &phase_rows));

        tier_results.push_back(benchmark_tier(
            target, full_src,
            "Full Export (" + std::to_string(cfg.full_w) + "x" + std::to_string(cfg.full_h) + ")",
            Rect{}, cfg.tile_size, full_iters, false, &phase_rows));
    }

    // Free ~524 MB full-res synthetic source before Preview-tier Tables 2-4 to keep RAM/VRAM lean.
    full_src.reset();

    // === Table 2: Effect Scaling Curve & Sharing Savings ===
    struct BackendScaling {
        std::string backend_name;
        std::vector<ScalingRow> rows;
    };
    std::vector<BackendScaling> scaling_results;
    for (const auto& target : active_targets) {
        scaling_results.push_back(
            {target.display_name, benchmark_scaling_curve(target, preview_src, cfg.tile_size, cfg.iters)});
    }

    // === Table 3: Incremental Recompute vs Full Recompute ===
    std::vector<IncrementalRow> incremental_results;
    for (const auto& target : active_targets) {
        const bool is_cpu = (target.mode == ExecutionMode::CPU) ||
                            (target.mode == ExecutionMode::Auto && target.primary->type() == BackendType::CPU);
        if (!is_cpu && target.mode != ExecutionMode::Hybrid) {
            auto host_rows = benchmark_incremental(target, preview_src, cfg.tile_size, cfg.iters,
                                                   true, " (w/ D2H)");
            incremental_results.insert(incremental_results.end(), host_rows.begin(), host_rows.end());
            auto dev_rows = benchmark_incremental(target, preview_src, cfg.tile_size, cfg.iters,
                                                  false, " (GPU-Resident)");
            incremental_results.insert(incremental_results.end(), dev_rows.begin(), dev_rows.end());
        } else {
            auto rows = benchmark_incremental(target, preview_src, cfg.tile_size, cfg.iters, true, "");
            incremental_results.insert(incremental_results.end(), rows.begin(), rows.end());
        }
    }

    // === Table 4: Resource Pooling & GPU Residency Stats ===
    std::vector<PoolResidencyRow> pool_results;
    for (const auto& target : active_targets) {
        pool_results.push_back(benchmark_pool_and_residency(target, preview_src, cfg.tile_size));
    }

    // === Table 6: P1.5 Operator Fusion Benchmark ===
    std::vector<FusionRow> fusion_results;
    for (const auto& target : active_targets) {
        auto frows = benchmark_fusion(target, preview_src, cfg.tile_size, cfg.iters);
        fusion_results.insert(fusion_results.end(), frows.begin(), frows.end());
    }

    // === Table 7: P3 Batch Processing, L1/L2 Prefetch, Preemption & Resource Watermarks ===
    std::vector<BatchWatermarkRow> batch_results;
    for (const auto& target : active_targets) {
        batch_results.push_back(benchmark_batch_and_watermarks(*target.primary, cfg.tile_size));
    }

    // === Format Markdown Report ===
    const double preview_mp = (static_cast<double>(cfg.preview_w) * static_cast<double>(cfg.preview_h)) / 1e6;
    const double full_mp = (static_cast<double>(cfg.full_w) * static_cast<double>(cfg.full_h)) / 1e6;

    std::ostringstream md;
    md << "# PortraitFlow Benchmark Report\n\n";
    md << "> **Important Methodology & Scope Disclosure (`ENGINE-SPEC.md` Section 5.1)**\n"
       << "> - All measurements use a **programmatically generated synthetic portrait image** "
       << "(`generate_synthetic_portrait`), intended solely for algorithmic correctness, tiling, and performance "
       << "benchmarking — **NOT photographic visual-quality sign-off**.\n"
       << "> - Multi-effect scaling (**0 / 1 / 2 / 3 / 5 / 9 / 15 effects**) uses `make_p2_effect_specs`, "
       << "combining up to **10 distinct implemented operators** across Texture (`SkinSmoothing`, "
       << "`TextureEnhance`, `Hydration`), Color (`SkinTone`, `Whitening`, `Rosiness`, `Brightening`), "
       << "and Geometry (`FaceSlim`, `FacialFeature`, `BodySlim`). The **15-effect** tier adds 5 "
       << "parameterized extra passes across existing operators to exercise large-graph scaling.\n"
       << "> - Fixed one-time setup (synthetic image generation, preview resize) and steady-state source GPU upload "
       << "are separated from graph compute so independent vs. shared paths are compared without double-counting "
       << "fixed preparation costs.\n\n";

    md << "## Environment & Backend Summary\n\n"
       << "| Item | Value |\n"
       << "| --- | --- |\n"
       << "| CPU Backend | " << cpu_backend->device_info() << " (hardware threads: " << hw_threads << ") |\n"
       << "| OpenCL Backend | "
       << ((opencl_backend && opencl_backend->is_available())
               ? ("Available — " + opencl_backend->device_info())
               : ("Unavailable — " + (opencl_backend ? opencl_backend->unavailability_reason() : "not created")))
       << " |\n"
       << "| Vulkan Backend | "
       << ((vulkan_backend && vulkan_backend->is_available())
               ? ("Available — " + vulkan_backend->device_info())
               : ("Unavailable — " + (vulkan_backend ? vulkan_backend->unavailability_reason() : "not created")))
       << " |\n"
       << "| Preview Tier | " << cfg.preview_w << "x" << cfg.preview_h << " (" << fmt_num(preview_mp, 2)
       << " MP) |\n"
       << "| 100% Original-Pixel ROI | " << cfg.roi_w << "x" << cfg.roi_h << " centered at (" << roi_rect.x << ", "
       << roi_rect.y << ") on " << cfg.full_w << "x" << cfg.full_h << " |\n"
       << "| Full-Resolution Export | " << cfg.full_w << "x" << cfg.full_h << " (" << fmt_num(full_mp, 2)
       << " MP) |\n"
       << "| Tile Size / Steady Iters | " << cfg.tile_size << " px / " << cfg.iters
       << " timed runs (median reported) |\n"
       << "| One-Time Prep (excluded from compute) | Generate full synthetic: " << fmt_ms(gen_full_ms)
       << " ms; Resize preview: " << fmt_ms(resize_preview_ms) << " ms |\n\n";

    md << "## Table 1 — Cold vs Warm Cache & Resolution Tiers (3-Effect Diverse Pipeline: Texture + Color + Geometry)\n\n"
       << "| Backend | Tier | Cold First Run (ms) | Warm Cache Hit (ms) | Steady Full w/ D2H (ms) | "
       << "Steady GPU-Only (ms) | Incremental w/ D2H (ms) | Incremental GPU-Only (ms) | Steady D2H |\n"
       << "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& r : tier_results) {
        if (!r.ok) {
            md << "| " << r.backend_name << " | " << r.tier_label << " | N/A | N/A | N/A | N/A | N/A | N/A | Error: "
               << r.error_msg << " |\n";
            continue;
        }
        std::string d2h_str = (r.d2h_transfers == 0)
                                  ? "0"
                                  : (std::to_string(r.d2h_transfers) + " (" +
                                     fmt_num(bytes_to_mb(r.d2h_bytes), 1) + " MB)");
        md << "| " << r.backend_name << " | " << r.tier_label << " | " << fmt_ms(r.cold_ms) << " | "
           << (r.warm_cache_ms >= 0.0 ? fmt_ms(r.warm_cache_ms) : "—") << " | " << fmt_ms(r.steady_full_ms) << " | "
           << (r.steady_device_only_ms >= 0.0 ? fmt_ms(r.steady_device_only_ms) : "—") << " | "
           << fmt_ms(r.incremental_last_ms) << " | "
           << (r.incremental_device_only_ms >= 0.0 ? fmt_ms(r.incremental_device_only_ms) : "—") << " | "
           << d2h_str << " |\n";
    }

    // Report measured one-time GPU source H2D upload times transparently if any GPU backend ran.
    bool printed_upload_note = false;
    for (const auto& r : tier_results) {
        if (r.ok && r.source_upload_ms >= 0.0) {
            if (!printed_upload_note) {
                md << "\n*Measured standalone source H2D upload (included in Cold First Run, excluded from steady-state "
                   << "scaling):* ";
                printed_upload_note = true;
            } else {
                md << "; ";
            }
            md << r.backend_name << " " << r.tier_label << " = " << fmt_ms(r.source_upload_ms) << " ms";
        }
    }
    if (printed_upload_note) {
        md << ".\n";
    }
    md << "\n";

    md << "## Table 2 — Effect Scaling Curve & Shared Frequency-Basis Savings (Preview " << cfg.preview_w << "x"
       << cfg.preview_h << ")\n\n";
    md << "*Note: Marginal (ms/eff) = `(T(N) - T(N_prev)) / (N - N_prev)`. Source image is pre-uploaded once before "
       << "timing so fixed setup/upload is not double-counted. Counts `0..9` use strictly distinct P2 operators "
       << "(shared mode reuses one `FrequencySplit`/`FrequencyMerge` across all Texture operators); count `15` adds 5 "
       << "parameterized extra passes.*\n\n";

    for (const auto& bs : scaling_results) {
        md << "### " << bs.backend_name << "\n\n"
           << "| Effects N | Shared Total (ms) | Shared Marginal (ms/eff) | Unshared Total (ms) | "
           << "Unshared Marginal (ms/eff) | Sharing Speedup (x) | Time Saved (%) |\n"
           << "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
        for (const auto& row : bs.rows) {
            md << "| " << row.effects << " | " << fmt_ms(row.shared_ms) << " | "
               << (row.has_marginal ? fmt_ms(row.shared_marginal_ms) : "—") << " | " << fmt_ms(row.unshared_ms)
               << " | " << (row.has_marginal ? fmt_ms(row.unshared_marginal_ms) : "—") << " | "
               << fmt_num(row.speedup, 2) << "x | " << fmt_num(row.saved_pct, 1) << "% |\n";
        }
        md << "\n";
    }

    md << "## Table 3 — Incremental Recompute vs Full Recompute (Shared Graph, Preview " << cfg.preview_w << "x"
       << cfg.preview_h << ")\n\n"
       << "| Backend | Graph | Edited Node | Executed / Total | Incremental (ms) | Full Recompute (ms) | "
       << "Speedup (x) |\n"
       << "| --- | --- | --- | ---: | ---: | ---: | ---: |\n";
    for (const auto& r : incremental_results) {
        md << "| " << r.backend_name << " | " << r.effect_count << "-effect | " << r.scenario << " | "
           << r.nodes_executed << " / " << r.nodes_total << " | " << fmt_ms(r.inc_ms) << " | " << fmt_ms(r.full_ms)
           << " | " << fmt_num(r.speedup, 2) << "x |\n";
    }
    md << "\n";

    md << "## Table 4 — Resource Pooling & GPU Residency Stats (5-Effect Shared Chain, Preview " << cfg.preview_w
       << "x" << cfg.preview_h << ")\n\n"
       << "| Backend | Host Pool (Hits / Misses / Peak MB) | Device Pool (Hits / Misses / Peak MB) | "
       << "5-Effect Readback (H2D / D2H) | 5-Effect Device-Only (D2H) |\n"
       << "| --- | --- | --- | --- | ---: |\n";
    for (const auto& r : pool_results) {
        md << "| " << r.backend_name << " | " << r.host_stats.pool_hits << " / " << r.host_stats.pool_misses
           << " / " << fmt_num(bytes_to_mb(r.host_stats.peak_bytes), 1) << " MB | " << r.device_stats.pool_hits
           << " / " << r.device_stats.pool_misses << " / " << fmt_num(bytes_to_mb(r.device_stats.peak_bytes), 1)
           << " MB | " << r.single_pass_host_out.h2d_transfers << " ("
           << fmt_num(bytes_to_mb(r.single_pass_host_out.h2d_bytes), 1) << " MB) / "
           << r.single_pass_host_out.d2h_transfers << " ("
           << fmt_num(bytes_to_mb(r.single_pass_host_out.d2h_bytes), 1) << " MB) | "
           << r.single_pass_device_only.d2h_transfers << " |\n";
    }
    md << "\n";

    md << "## Table 5 — P0 Critical Path Segmented Breakdown (3-Effect Diverse P2 Pipeline)\n\n"
       << "*Split into wall-clock phases (`Total = H2D + Compute + Composite + Sync Wait + D2H + Graph Overhead`); "
       << "`GPU Kernel HW` reports hardware device kernel time measured via GPU device profiling "
       << "(OpenCL `clGetEventProfilingInfo` / Vulkan `VkQueryPool` timestamps).*\n\n"
       << "| Backend | Scenario | Total (ms) | H2D (ms) | Compute (ms) | Composite (ms) | Sync Wait (ms) | D2H (ms) | Overhead (ms) | GPU Kernel HW (ms) |\n"
       << "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& p : phase_rows) {
        md << "| " << p.backend_name << " | " << p.scenario << " | " << fmt_ms(p.total_ms) << " | "
           << fmt_ms(p.phases.h2d_ms) << " | " << fmt_ms(p.phases.compute_ms) << " | "
           << fmt_ms(p.phases.composite_ms) << " | " << fmt_ms(p.phases.sync_wait_ms) << " | "
           << fmt_ms(p.phases.d2h_ms) << " | " << fmt_ms(p.phases.graph_overhead_ms) << " | "
           << (p.phases.has_gpu_kernel_timing ? fmt_ms(p.phases.gpu_kernel_ms) : "—") << " |\n";
    }
    md << "\n";

    md << "## Table 6 — P1.5 Operator Fusion Speedup (Preview " << cfg.preview_w << "x" << cfg.preview_h << ")\n\n"
       << "*Compares default fine-grained execution (`enable_fusion=false`) against contiguous kernel fusion "
       << "(`enable_fusion=true`, collapsing fusible Frequency+Merge chains and Color chains into single passes).*\n\n"
       << "| Backend | Workload | Fused Passes / Nodes | Unfused (ms) | Fused (ms) | Speedup (x) | Saved (%) |\n"
       << "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& f : fusion_results) {
        md << "| " << f.backend_name << " | " << f.workload << " | " << f.fused_passes << " / " << f.nodes_fused
           << " | " << fmt_ms(f.unfused_ms) << " | " << fmt_ms(f.fused_ms) << " | " << fmt_num(f.speedup, 2)
           << "x | " << fmt_num(f.saved_pct, 1) << "% |\n";
    }
    md << "\n";

    md << "## Table 7 — P3 Batch Queue, L1/L2 Prefetch, Preemption & Memory Watermarks (12x 1280x854 10-Op + DisplayP3 ICC)\n\n"
       << "| Backend | Wall (ms) | Throughput (img/s) | Host Pool (Peak / Hit%) | Device Pool (Peak / Hit%) | "
       << "Prefetch Hits (L1 / L2) | Concurrent Interactive Mean / Max (ms) | Preemptions |\n"
       << "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& b : batch_results) {
        md << "| " << b.backend_name << " | " << fmt_ms(b.wall_ms) << " | " << fmt_num(b.throughput_ips, 2) << " | "
           << fmt_num(b.host_peak_mb, 1) << " MB / " << fmt_num(b.host_hit_pct, 1) << "% | "
           << fmt_num(b.device_peak_mb, 1) << " MB / " << fmt_num(b.device_hit_pct, 1) << "% | "
           << b.l1_hits << " / " << b.l2_hits << " | " << fmt_ms(b.interactive_mean_ms) << " / "
           << fmt_ms(b.interactive_max_ms) << " | " << b.preemptions << " |\n";
    }
    md << "\n";

    const std::string report_text = md.str();
    std::cout << report_text;

    if (!cfg.output_path.empty()) {
        std::ofstream ofs(cfg.output_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::cerr << "Error: failed to open --output file for writing: " << cfg.output_path << "\n";
            return 1;
        }
        ofs << report_text;
        ofs.close();
        std::cerr << "Wrote benchmark report to: " << cfg.output_path << "\n";
    }

    return 0;
}
