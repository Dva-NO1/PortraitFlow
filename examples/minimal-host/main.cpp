#include <portraitflow/c_api.h>
#include <portraitflow/embed.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace pf = portraitflow::embed;

const char* log_level_label(pf::LogLevel level) {
    switch (level) {
        case pf::LogLevel::Trace: return "TRACE";
        case pf::LogLevel::Debug: return "DEBUG";
        case pf::LogLevel::Info:  return "INFO";
        case pf::LogLevel::Warn:  return "WARN";
        case pf::LogLevel::Error: return "ERROR";
    }
    return "UNKNOWN";
}

uint8_t clamp_u8(double v) {
    if (v <= 0.0) {
        return 0;
    }
    if (v >= 255.0) {
        return 255;
    }
    return static_cast<uint8_t>(std::lround(v));
}

// Deterministic synthetic 320x240 sRGB RGBA8 portrait with backdrop gradient,
// warm skin-toned face/neck region, subtle facial landmarks, pores, and blemishes.
std::vector<uint8_t> generate_synthetic_rgba8_portrait(int32_t width, int32_t height) {
    std::vector<uint8_t> buf(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);

    const double cx = static_cast<double>(width) * 0.5;
    const double cy = static_cast<double>(height) * 0.44;
    const double rx = static_cast<double>(width) * 0.24;
    const double ry = static_cast<double>(height) * 0.34;

    for (int32_t y = 0; y < height; ++y) {
        const double ny = static_cast<double>(y) / static_cast<double>(std::max<int32_t>(1, height - 1));
        for (int32_t x = 0; x < width; ++x) {
            const double nx = static_cast<double>(x) / static_cast<double>(std::max<int32_t>(1, width - 1));

            // Studio backdrop gradient.
            double r = 48.0 + 38.0 * (1.0 - ny) + 18.0 * nx;
            double g = 56.0 + 42.0 * (1.0 - ny) + 10.0 * (1.0 - nx);
            double b = 78.0 + 52.0 * (1.0 - ny);

            // Neck & shoulders silhouette.
            const double neck_dx = (static_cast<double>(x) - cx) / (rx * 0.48);
            const double neck_dy = (static_cast<double>(y) - (cy + ry * 1.05)) / (ry * 0.58);
            const bool in_neck = (neck_dx * neck_dx + neck_dy * neck_dy) <= 1.0 &&
                                 y >= static_cast<int32_t>(cy + ry * 0.45);

            // Face ellipse.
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
                                    5.5;
                r = 224.0 * shade + pore;
                g = 169.0 * shade + pore * 0.8;
                b = 139.0 * shade + pore * 0.65;

                // Subtle eyes and mouth contrast features.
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
                    r = 188.0;
                    g = 104.0;
                    b = 106.0;
                }

                // Localized cheek blemish to exercise smoothing & texture operators.
                const double bl_dx = static_cast<double>(x) - (cx - rx * 0.38);
                const double bl_dy = static_cast<double>(y) - (cy + ry * 0.12);
                if (bl_dx * bl_dx + bl_dy * bl_dy <= 12.0) {
                    r *= 0.72;
                    g *= 0.66;
                    b *= 0.64;
                }
            }

            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) +
                                static_cast<size_t>(x)) *
                               4u;
            buf[idx + 0] = clamp_u8(r);
            buf[idx + 1] = clamp_u8(g);
            buf[idx + 2] = clamp_u8(b);
            buf[idx + 3] = 255u;
        }
    }

    return buf;
}

bool write_rgba8_as_ppm(const std::string& path,
                        const std::vector<uint8_t>& rgba,
                        int32_t width,
                        int32_t height) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgb_row(static_cast<size_t>(width) * 3u);
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* src_row = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        for (int32_t x = 0; x < width; ++x) {
            rgb_row[static_cast<size_t>(x) * 3u + 0] = src_row[static_cast<size_t>(x) * 4u + 0];
            rgb_row[static_cast<size_t>(x) * 3u + 1] = src_row[static_cast<size_t>(x) * 4u + 1];
            rgb_row[static_cast<size_t>(x) * 3u + 2] = src_row[static_cast<size_t>(x) * 4u + 2];
        }
        ofs.write(reinterpret_cast<const char*>(rgb_row.data()),
                  static_cast<std::streamsize>(rgb_row.size()));
    }
    ofs.flush();
    return ofs.good();
}

}  // namespace

int main(int argc, char** argv) {
    std::string output_path = "minimal_host_output.ppm";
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

        std::cout << "PortraitFlow version: " << pf::version_string()
                  << " (" << ver_major << "." << ver_minor << "." << ver_patch << ")"
                  << ", ABI v" << pf::abi_version()
                  << " [C API: " << pf_version_string() << "]\n";

        size_t log_count = 0;
        std::vector<std::string> progress_stages;

        pf::ContextOptions ctx_opts;
        ctx_opts.backend = pf::BackendKind::Auto;
        ctx_opts.tile_size = 256;
        ctx_opts.enable_fusion = false;
        ctx_opts.log_callback = [&log_count](pf::LogLevel level, const char* msg) {
            ++log_count;
            std::cout << "  [HostLog][" << log_level_label(level) << "] "
                      << (msg ? msg : "") << "\n";
        };
        ctx_opts.progress_callback = [&progress_stages](float progress, const char* stage) -> bool {
            const std::string stage_name = stage ? stage : "";
            progress_stages.push_back(stage_name);
            std::cout << "  [HostProgress] " << std::fixed << std::setprecision(0)
                      << (progress * 100.0f) << "% (" << stage_name << ")\n";
            return false;  // false = continue, true = cancel
        };

        pf::Context ctx(ctx_opts);
        std::cout << "Active backend: " << ctx.backend_info() << "\n";

        // Load a 5-effect P2 portrait pipeline with shared frequency basis and face analysis.
        ctx.load_preset_graph(pf::PresetKind::P2Portrait, 5, true, true);
        std::cout << "Loaded P2Portrait graph with " << ctx.effect_count() << " effects:";
        for (size_t i = 0; i < ctx.effect_count(); ++i) {
            std::cout << (i == 0 ? " " : ", ") << ctx.effect_name(i);
        }
        std::cout << "\n";

        // Tune parameters non-destructively via the RAII wrapper.
        ctx.set_param("SkinSmoothing", "strength", 0.72f);
        ctx.set_param("Whitening", "strength", 0.42f);

        constexpr int32_t kWidth = 320;
        constexpr int32_t kHeight = 240;
        const std::vector<uint8_t> input_rgba = generate_synthetic_rgba8_portrait(kWidth, kHeight);
        std::vector<uint8_t> output_rgba(input_rgba.size(), 0u);

        pf::ImageView in_view;
        in_view.data = input_rgba.data();
        in_view.width = kWidth;
        in_view.height = kHeight;
        in_view.stride_bytes = static_cast<size_t>(kWidth) * 4u;
        in_view.format = pf::PixelFormat::Rgba8Unorm;
        in_view.color_space = pf::ColorSpace::Srgb;

        pf::ImageMutView out_view;
        out_view.data = output_rgba.data();
        out_view.width = kWidth;
        out_view.height = kHeight;
        out_view.stride_bytes = static_cast<size_t>(kWidth) * 4u;
        out_view.format = pf::PixelFormat::Rgba8Unorm;
        out_view.color_space = pf::ColorSpace::Srgb;

        ctx.process(in_view, out_view);

        const pf::ProcessStats stats = ctx.last_stats();

        uint64_t sum_abs_rgb_diff = 0;
        uint32_t max_abs_rgb_diff = 0;
        size_t changed_pixels = 0;
        const size_t total_pixels = static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight);
        for (size_t i = 0; i < total_pixels; ++i) {
            bool px_changed = false;
            for (size_t c = 0; c < 3u; ++c) {
                const uint32_t a = input_rgba[i * 4u + c];
                const uint32_t b = output_rgba[i * 4u + c];
                const uint32_t diff = (a > b) ? (a - b) : (b - a);
                sum_abs_rgb_diff += diff;
                max_abs_rgb_diff = std::max(max_abs_rgb_diff, diff);
                if (diff > 0u) {
                    px_changed = true;
                }
            }
            if (px_changed) {
                ++changed_pixels;
            }
        }

        const double mean_abs_rgb_diff =
            static_cast<double>(sum_abs_rgb_diff) / static_cast<double>(total_pixels * 3u);

        if (!write_rgba8_as_ppm(output_path, output_rgba, kWidth, kHeight)) {
            std::cerr << "Failed to write PPM output image: " << output_path << "\n";
            return 1;
        }

        std::cout << "\n[Completion Summary]\n"
                  << "  Processed dimensions : " << kWidth << "x" << kHeight << " RGBA8 (sRGB)\n"
                  << "  Graph execution      : " << std::fixed << std::setprecision(2)
                  << stats.total_ms << " ms (executed=" << stats.nodes_executed
                  << "/" << stats.nodes_total << ", cached=" << stats.nodes_cached
                  << ", bypassed=" << stats.nodes_bypassed << ")\n"
                  << "  Pixel delta stats    : mean_abs_rgb=" << std::setprecision(3)
                  << mean_abs_rgb_diff << "/255, max_abs_rgb=" << max_abs_rgb_diff
                  << "/255, changed_pixels=" << changed_pixels << "/" << total_pixels << "\n"
                  << "  Host callbacks       : logs=" << log_count
                  << ", progress_stages=" << progress_stages.size() << "\n"
                  << "  Output PPM written   : " << output_path << "\n";

        if (max_abs_rgb_diff == 0u || changed_pixels == 0u) {
            std::cerr << "Error: output image is identical to input!\n";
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
