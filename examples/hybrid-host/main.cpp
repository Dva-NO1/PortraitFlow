#include <portraitflow/c_api.h>
#include <portraitflow/embed.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace pf = portraitflow::embed;

struct DiffMetrics {
    float max_abs_diff = 0.0f;
    double rmse = 0.0;
};

float clamp01(double v) {
    if (v <= 0.0) return 0.0f;
    if (v >= 1.0) return 1.0f;
    return static_cast<float>(v);
}

uint8_t float_to_u8(float v) {
    const double clamped = std::max(0.0, std::min(1.0, static_cast<double>(v)));
    return static_cast<uint8_t>(std::lround(clamped * 255.0));
}

// Deterministic large synthetic RGBA32F sRGB portrait with smooth backdrop, skin tones,
// pores, facial contrast features, and sharp contour edges for multi-tile execution.
std::vector<float> generate_synthetic_rgba32f_portrait(int32_t width, int32_t height) {
    std::vector<float> buf(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);

    const double cx = static_cast<double>(width) * 0.5;
    const double cy = static_cast<double>(height) * 0.44;
    const double rx = static_cast<double>(width) * 0.24;
    const double ry = static_cast<double>(height) * 0.34;

    for (int32_t y = 0; y < height; ++y) {
        const double ny = static_cast<double>(y) / static_cast<double>(std::max<int32_t>(1, height - 1));
        for (int32_t x = 0; x < width; ++x) {
            const double nx = static_cast<double>(x) / static_cast<double>(std::max<int32_t>(1, width - 1));

            double r = 0.19 + 0.15 * (1.0 - ny) + 0.07 * nx;
            double g = 0.22 + 0.16 * (1.0 - ny) + 0.04 * (1.0 - nx);
            double b = 0.31 + 0.20 * (1.0 - ny);

            const double neck_dx = (static_cast<double>(x) - cx) / (rx * 0.48);
            const double neck_dy = (static_cast<double>(y) - (cy + ry * 1.05)) / (ry * 0.58);
            const bool in_neck = (neck_dx * neck_dx + neck_dy * neck_dy) <= 1.0 &&
                                 y >= static_cast<int32_t>(cy + ry * 0.45);

            const double face_dx = (static_cast<double>(x) - cx) / rx;
            const double face_dy = (static_cast<double>(y) - cy) / ry;
            const double face_d2 = face_dx * face_dx + face_dy * face_dy;
            const bool in_face = face_d2 <= 1.0;

            if (in_neck || in_face) {
                const double shade = in_face
                                         ? (1.04 - 0.18 * std::sqrt(std::min(1.0, face_d2)) - 0.08 * face_dx)
                                         : 0.90;
                const double pore = std::sin(static_cast<double>(x) * 0.85 + static_cast<double>(y) * 0.65) *
                                    std::cos(static_cast<double>(x) * 0.45 - static_cast<double>(y) * 0.95) *
                                    0.022;
                r = 0.88 * shade + pore;
                g = 0.66 * shade + pore * 0.8;
                b = 0.54 * shade + pore * 0.65;

                const double le_dx = (static_cast<double>(x) - (cx - rx * 0.36)) / (rx * 0.14);
                const double le_dy = (static_cast<double>(y) - (cy - ry * 0.18)) / (ry * 0.08);
                const double re_dx = (static_cast<double>(x) - (cx + rx * 0.36)) / (rx * 0.14);
                const double re_dy = (static_cast<double>(y) - (cy - ry * 0.18)) / (ry * 0.08);
                if (le_dx * le_dx + le_dy * le_dy <= 1.0 || re_dx * re_dx + re_dy * re_dy <= 1.0) {
                    r *= 0.45;
                    g *= 0.42;
                    b *= 0.40;
                }

                const double m_dx = (static_cast<double>(x) - cx) / (rx * 0.24);
                const double m_dy = (static_cast<double>(y) - (cy + ry * 0.44)) / (ry * 0.07);
                if (m_dx * m_dx + m_dy * m_dy <= 1.0) {
                    r = 0.74;
                    g = 0.41;
                    b = 0.42;
                }

                const double bl_dx = static_cast<double>(x) - (cx - rx * 0.38);
                const double bl_dy = static_cast<double>(y) - (cy + ry * 0.12);
                if (bl_dx * bl_dx + bl_dy * bl_dy <= 24.0) {
                    r *= 0.72;
                    g *= 0.66;
                    b *= 0.64;
                }
            }

            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) +
                                static_cast<size_t>(x)) *
                               4u;
            buf[idx + 0] = clamp01(r);
            buf[idx + 1] = clamp01(g);
            buf[idx + 2] = clamp01(b);
            buf[idx + 3] = 1.0f;
        }
    }
    return buf;
}

DiffMetrics compare_rgba32f(const std::vector<float>& a, const std::vector<float>& b) {
    DiffMetrics m;
    const size_t n = std::min(a.size(), b.size());
    if (n == 0u) return m;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m.max_abs_diff) {
            m.max_abs_diff = d;
        }
        sum_sq += static_cast<double>(d) * static_cast<double>(d);
    }
    m.rmse = std::sqrt(sum_sq / static_cast<double>(n));
    return m;
}

bool write_rgba32f_srgb_as_ppm(const std::string& path,
                               const std::vector<float>& rgba,
                               int32_t width,
                               int32_t height) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgb_row(static_cast<size_t>(width) * 3u);
    for (int32_t y = 0; y < height; ++y) {
        const float* src_row = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        for (int32_t x = 0; x < width; ++x) {
            rgb_row[static_cast<size_t>(x) * 3u + 0] = float_to_u8(src_row[static_cast<size_t>(x) * 4u + 0]);
            rgb_row[static_cast<size_t>(x) * 3u + 1] = float_to_u8(src_row[static_cast<size_t>(x) * 4u + 1]);
            rgb_row[static_cast<size_t>(x) * 3u + 2] = float_to_u8(src_row[static_cast<size_t>(x) * 4u + 2]);
        }
        ofs.write(reinterpret_cast<const char*>(rgb_row.data()),
                  static_cast<std::streamsize>(rgb_row.size()));
    }
    ofs.flush();
    return ofs.good();
}

void print_hybrid_stats(const std::string& label,
                        double wall_ms,
                        const pf::ProcessStats& pstats,
                        const pf::HybridStats& hstats) {
    std::cout << "  [" << label << "]\n"
              << "    Wall / Graph ms     : " << std::fixed << std::setprecision(2)
              << wall_ms << " ms / " << pstats.total_ms << " ms"
              << " (executed=" << pstats.nodes_executed << "/" << pstats.nodes_total << ")\n"
              << "    Mode                : requested=" << pf::execution_mode_name(hstats.requested_mode)
              << ", effective=" << pf::execution_mode_name(hstats.effective_mode)
              << ", fallback=" << (hstats.used_fallback ? "yes" : "no");
    if (hstats.used_fallback && !hstats.fallback_reason.empty()) {
        std::cout << " (" << hstats.fallback_reason << ")";
    }
    std::cout << "\n"
              << "    Tile Split          : cpu=" << hstats.cpu_tiles
              << ", gpu=" << hstats.gpu_tiles
              << ", total=" << hstats.total_tiles
              << ", queue_pops=" << hstats.work_queue_pops << "\n"
              << "    Cost Model (ms)     : single=" << hstats.predicted_single_ms
              << ", hybrid=" << hstats.predicted_hybrid_ms
              << ", benefit=" << hstats.predicted_benefit_ms
              << ", threshold=" << hstats.threshold_ms << "\n"
              << "    Worker Timing (ms)  : cpu=" << hstats.cpu_worker_ms
              << ", gpu=" << hstats.gpu_worker_ms
              << ", coord_sync=" << hstats.coord_sync_ms << "\n";
}

struct ModeRunResult {
    bool available = false;
    double wall_ms = 0.0;
    pf::ProcessStats process_stats{};
    pf::HybridStats hybrid_stats{};
    std::vector<float> output_rgba;
    std::string backend_info;
};

ModeRunResult run_mode(const std::vector<float>& input_rgba,
                       int32_t width,
                       int32_t height,
                       int32_t tile_size,
                       pf::ExecutionMode mode,
                       float hybrid_min_benefit_ms) {
    ModeRunResult res;

    pf::ContextOptions ctx_opts;
    ctx_opts.backend = (mode == pf::ExecutionMode::Cpu) ? pf::BackendKind::Cpu : pf::BackendKind::Auto;
    ctx_opts.tile_size = tile_size;
    ctx_opts.execution_mode = mode;
    ctx_opts.hybrid_min_benefit_ms = hybrid_min_benefit_ms;

    pf::Context ctx(nullptr);
    std::string err_msg;
    const pf::Status create_st = pf::Context::create(ctx_opts, ctx, &err_msg);
    if (create_st == pf::Status::BackendUnavailable) {
        return res;
    }
    if (create_st != pf::Status::Ok) {
        throw pf::Error(create_st, err_msg);
    }

    res.backend_info = ctx.backend_info();

    // Load a multi-op P2 portrait pipeline (texture + color + geometry with face analysis).
    ctx.load_preset_graph(pf::PresetKind::P2Portrait, 6, true, true);
    ctx.set_param("SkinSmoothing", "strength", 0.68f);
    ctx.set_param("Whitening", "strength", 0.36f);

    res.output_rgba.assign(input_rgba.size(), 0.0f);

    pf::ImageView in_view;
    in_view.data = input_rgba.data();
    in_view.width = width;
    in_view.height = height;
    in_view.stride_bytes = static_cast<size_t>(width) * 4u * sizeof(float);
    in_view.format = pf::PixelFormat::Rgba32F;
    in_view.color_space = pf::ColorSpace::Srgb;

    pf::ImageMutView out_view;
    out_view.data = res.output_rgba.data();
    out_view.width = width;
    out_view.height = height;
    out_view.stride_bytes = static_cast<size_t>(width) * 4u * sizeof(float);
    out_view.format = pf::PixelFormat::Rgba32F;
    out_view.color_space = pf::ColorSpace::Srgb;

    pf::ProcessOptions proc_opts;
    proc_opts.tile_size = tile_size;
    proc_opts.execution_mode = mode;
    proc_opts.hybrid_min_benefit_ms = hybrid_min_benefit_ms;

    const auto t0 = std::chrono::steady_clock::now();
    const pf::Status st = ctx.try_process(in_view, out_view, proc_opts);
    const auto t1 = std::chrono::steady_clock::now();

    if (st == pf::Status::BackendUnavailable) {
        res.output_rgba.clear();
        return res;
    }
    if (st != pf::Status::Ok) {
        throw pf::Error(st, ctx.last_error().empty() ? pf::status_name(st) : ctx.last_error());
    }

    res.available = true;
    res.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.process_stats = ctx.last_stats();
    res.hybrid_stats = ctx.last_hybrid_stats();
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::string output_path = "hybrid_host_output.ppm";
    if (argc > 1) {
        const std::string arg1 = argv[1];
        if (arg1 == "-h" || arg1 == "--help") {
            std::cout << "Usage: " << argv[0] << " [output_ppm_path]\n";
            return 0;
        }
        output_path = arg1;
    }

    try {
        int ver_major = 0;
        int ver_minor = 0;
        int ver_patch = 0;
        pf::version_numbers(ver_major, ver_minor, ver_patch);

        std::cout << "PortraitFlow Hybrid Host Example — v" << pf::version_string()
                  << " (" << ver_major << "." << ver_minor << "." << ver_patch << ")"
                  << ", ABI v" << pf::abi_version() << "\n";

        constexpr int32_t kWidth = 2048;
        constexpr int32_t kHeight = 1360;
        constexpr int32_t kTileSize = 128;

        std::cout << "Generating synthetic " << kWidth << "x" << kHeight
                  << " RGBA32F portrait (tile_size=" << kTileSize << ")...\n";
        const std::vector<float> input_rgba = generate_synthetic_rgba32f_portrait(kWidth, kHeight);

        const ModeRunResult cpu_res =
            run_mode(input_rgba, kWidth, kHeight, kTileSize, pf::ExecutionMode::Cpu, 0.0f);
        const ModeRunResult gpu_res =
            run_mode(input_rgba, kWidth, kHeight, kTileSize, pf::ExecutionMode::Gpu, 0.0f);
        const ModeRunResult hybrid_def_res =
            run_mode(input_rgba, kWidth, kHeight, kTileSize, pf::ExecutionMode::Hybrid, 0.0f);
        const ModeRunResult hybrid_forced_res =
            run_mode(input_rgba, kWidth, kHeight, kTileSize, pf::ExecutionMode::Hybrid, -1.0f);

        std::cout << "\n[Three-Mode Execution Telemetry]\n";
        if (cpu_res.available) {
            std::cout << "  CPU Backend: " << cpu_res.backend_info << "\n";
            print_hybrid_stats("CPU", cpu_res.wall_ms, cpu_res.process_stats, cpu_res.hybrid_stats);
        }
        if (gpu_res.available) {
            std::cout << "  GPU Backend: " << gpu_res.backend_info << "\n";
            print_hybrid_stats("GPU", gpu_res.wall_ms, gpu_res.process_stats, gpu_res.hybrid_stats);
        } else {
            std::cout << "  [GPU] Unavailable on this host (Hybrid falls back cleanly to CPU)\n";
        }
        if (hybrid_def_res.available) {
            print_hybrid_stats("HYBRID (default threshold)", hybrid_def_res.wall_ms,
                               hybrid_def_res.process_stats, hybrid_def_res.hybrid_stats);
        }
        if (hybrid_forced_res.available) {
            print_hybrid_stats("HYBRID (forced concurrent, -1.0f)", hybrid_forced_res.wall_ms,
                               hybrid_forced_res.process_stats, hybrid_forced_res.hybrid_stats);
        }

        // Verify cross-mode pixel delta < 1e-3 across all available modes.
        bool parity_ok = true;
        std::cout << "\n[Cross-Mode Numerical Parity]\n";
        if (cpu_res.available && gpu_res.available) {
            const DiffMetrics d = compare_rgba32f(cpu_res.output_rgba, gpu_res.output_rgba);
            std::cout << "  CPU vs GPU            : max_abs=" << std::scientific << std::setprecision(3)
                      << d.max_abs_diff << ", rmse=" << d.rmse << "\n";
            if (d.max_abs_diff >= 1e-3f) parity_ok = false;
        }
        if (cpu_res.available && hybrid_def_res.available) {
            const DiffMetrics d = compare_rgba32f(cpu_res.output_rgba, hybrid_def_res.output_rgba);
            std::cout << "  CPU vs Hybrid(default): max_abs=" << std::scientific << std::setprecision(3)
                      << d.max_abs_diff << ", rmse=" << d.rmse << "\n";
            if (d.max_abs_diff >= 1e-3f) parity_ok = false;
        }
        if (cpu_res.available && hybrid_forced_res.available) {
            const DiffMetrics d = compare_rgba32f(cpu_res.output_rgba, hybrid_forced_res.output_rgba);
            std::cout << "  CPU vs Hybrid(forced) : max_abs=" << std::scientific << std::setprecision(3)
                      << d.max_abs_diff << ", rmse=" << d.rmse << "\n";
            if (d.max_abs_diff >= 1e-3f) parity_ok = false;
        }
        if (gpu_res.available && hybrid_forced_res.available) {
            const DiffMetrics d = compare_rgba32f(gpu_res.output_rgba, hybrid_forced_res.output_rgba);
            std::cout << "  GPU vs Hybrid(forced) : max_abs=" << std::scientific << std::setprecision(3)
                      << d.max_abs_diff << ", rmse=" << d.rmse << "\n";
            if (d.max_abs_diff >= 1e-3f) parity_ok = false;
        }

        const std::vector<float>& final_img =
            hybrid_forced_res.available ? hybrid_forced_res.output_rgba : cpu_res.output_rgba;
        const DiffMetrics effect_delta = compare_rgba32f(input_rgba, final_img);
        std::cout << "  Input vs Output delta : max_abs=" << std::fixed << std::setprecision(4)
                  << effect_delta.max_abs_diff << ", rmse=" << effect_delta.rmse << "\n";

        if (!write_rgba32f_srgb_as_ppm(output_path, final_img, kWidth, kHeight)) {
            std::cerr << "Error: failed to write PPM output image: " << output_path << "\n";
            return 1;
        }
        std::cout << "  Output PPM written    : " << output_path << "\n";

        if (!parity_ok) {
            std::cerr << "Error: cross-mode pixel delta exceeded 1e-3 threshold!\n";
            return 1;
        }
        if (effect_delta.max_abs_diff <= 1e-3f) {
            std::cerr << "Error: rendered output is unexpectedly identical to input!\n";
            return 1;
        }
        return 0;
    } catch (const pf::Error& e) {
        std::cerr << "PortraitFlow error [" << pf::status_name(e.status()) << "]: "
                  << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Unhandled std::exception: " << e.what() << "\n";
        return 1;
    }
}
