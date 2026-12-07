#include <portraitflow/c_api.h>
#include <portraitflow/embed.hpp>
#include <portraitflow/export.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {

namespace pf = portraitflow::embed;

#define PF_CHECK(cond)                                                                           \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::ostringstream pf_err_oss_;                                                      \
            pf_err_oss_ << __FILE__ << ":" << __LINE__ << ": assertion failed: " << #cond;       \
            throw std::runtime_error(pf_err_oss_.str());                                         \
        }                                                                                        \
    } while (false)

struct TrackingAllocator {
    std::mutex mutex;
    std::unordered_map<void*, std::pair<size_t, size_t>> live_blocks;
    std::atomic<uint64_t> alloc_calls{0};
    std::atomic<uint64_t> free_calls{0};
    std::atomic<uint64_t> active_bytes{0};
    std::atomic<uint64_t> peak_bytes{0};
    std::atomic<uint64_t> bad_alignment{0};
    std::atomic<uint64_t> mismatch_frees{0};

    static void* c_alloc(void* user_data, size_t size, size_t alignment) {
        auto* self = static_cast<TrackingAllocator*>(user_data);
        if (self == nullptr || size == 0u || alignment == 0u ||
            (alignment & (alignment - 1u)) != 0u) {
            if (self != nullptr) {
                ++self->bad_alignment;
            }
            return nullptr;
        }
        const size_t effective_align = std::max(alignment, sizeof(void*));
        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(size, effective_align);
#else
        if (posix_memalign(&ptr, effective_align, size) != 0) {
            ptr = nullptr;
        }
#endif
        if (ptr == nullptr) {
            return nullptr;
        }
        if ((reinterpret_cast<uintptr_t>(ptr) % alignment) != 0u) {
            ++self->bad_alignment;
        }
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->live_blocks[ptr] = {size, alignment};
            const uint64_t now_bytes = self->active_bytes.fetch_add(size) + size;
            uint64_t prev_peak = self->peak_bytes.load();
            while (now_bytes > prev_peak &&
                   !self->peak_bytes.compare_exchange_weak(prev_peak, now_bytes)) {
            }
        }
        ++self->alloc_calls;
        return ptr;
    }

    static void c_free(void* user_data, void* ptr, size_t size, size_t alignment) {
        if (ptr == nullptr) {
            return;
        }
        auto* self = static_cast<TrackingAllocator*>(user_data);
        if (self == nullptr) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            auto it = self->live_blocks.find(ptr);
            if (it == self->live_blocks.end() ||
                it->second.first != size ||
                it->second.second != alignment) {
                ++self->mismatch_frees;
            } else {
                self->active_bytes.fetch_sub(it->second.first);
                self->live_blocks.erase(it);
            }
        }
        ++self->free_calls;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    pf_allocator_t to_c() {
        pf_allocator_t a;
        a.alloc = &TrackingAllocator::c_alloc;
        a.free = &TrackingAllocator::c_free;
        a.user_data = this;
        return a;
    }
};

void* always_fail_alloc(void* /*user_data*/, size_t /*size*/, size_t /*alignment*/) {
    return nullptr;
}

void noop_free(void* /*user_data*/, void* /*ptr*/, size_t /*size*/, size_t /*alignment*/) {}

struct LogEntry {
    pf_log_level_t level;
    std::string message;
};

struct LogCapture {
    std::mutex mutex;
    std::vector<LogEntry> entries;

    static void c_log(void* user_data, pf_log_level_t level, const char* message) {
        auto* self = static_cast<LogCapture*>(user_data);
        if (self == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(self->mutex);
        self->entries.push_back(LogEntry{level, message ? message : ""});
    }

    bool has_level(pf_log_level_t lvl) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& e : entries) {
            if (e.level == lvl) {
                return true;
            }
        }
        return false;
    }

    bool contains_text(const std::string& needle) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& e : entries) {
            if (e.message.find(needle) != std::string::npos) {
                return true;
            }
        }
        return false;
    }
};

struct ProgressCapture {
    std::vector<std::pair<float, std::string>> steps;
    float cancel_at_or_above = 2.0f;

    static int c_progress(void* user_data, float progress_0_1, const char* stage) {
        auto* self = static_cast<ProgressCapture*>(user_data);
        if (self == nullptr) {
            return 0;
        }
        self->steps.emplace_back(progress_0_1, stage ? stage : "");
        return (progress_0_1 >= self->cancel_at_or_above) ? 1 : 0;
    }
};

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        if (!path.empty()) {
            std::filesystem::remove(path, ec);
        }
    }
};

uint8_t clamp_u8(double v) {
    if (v <= 0.0) {
        return 0u;
    }
    if (v >= 255.0) {
        return 255u;
    }
    return static_cast<uint8_t>(std::lround(v));
}

size_t bytes_per_pixel(pf_pixel_format_t fmt) {
    switch (fmt) {
        case PF_PIXEL_FORMAT_RGBA8_UNORM: return 4u;
        case PF_PIXEL_FORMAT_RGB8_UNORM:  return 3u;
        case PF_PIXEL_FORMAT_BGRA8_UNORM: return 4u;
        case PF_PIXEL_FORMAT_RGBA32F:     return 16u;
    }
    return 0u;
}

uint8_t canary_byte(int32_t y, size_t offset, uint8_t seed) {
    return static_cast<uint8_t>(seed ^ static_cast<uint8_t>((y * 37 + static_cast<int32_t>(offset) * 13) & 0xFF));
}

// Deterministic synthetic portrait populated into an arbitrary pixel format and stride,
// preserving and writing canary bytes into any row padding [width*bpp, stride_bytes).
std::vector<uint8_t> make_synthetic_image(int32_t width,
                                          int32_t height,
                                          pf_pixel_format_t fmt,
                                          size_t stride_bytes,
                                          uint8_t variant_seed,
                                          uint8_t pad_canary_seed) {
    const size_t bpp = bytes_per_pixel(fmt);
    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    const size_t eff_stride = (stride_bytes == 0u) ? row_bytes : stride_bytes;
    // Include one extra trailing guard row to verify no OOB writes past height.
    std::vector<uint8_t> buf(eff_stride * static_cast<size_t>(height + 1), 0u);

    const double cx = static_cast<double>(width) * 0.5;
    const double cy = static_cast<double>(height) * 0.45;
    const double rx = static_cast<double>(width) * 0.25;
    const double ry = static_cast<double>(height) * 0.34;
    const double phase = static_cast<double>(variant_seed) * 0.31;

    for (int32_t y = 0; y < height; ++y) {
        uint8_t* row = buf.data() + static_cast<size_t>(y) * eff_stride;
        const double ny = static_cast<double>(y) / static_cast<double>(std::max<int32_t>(1, height - 1));
        for (int32_t x = 0; x < width; ++x) {
            const double nx = static_cast<double>(x) / static_cast<double>(std::max<int32_t>(1, width - 1));

            double r = 45.0 + 40.0 * (1.0 - ny) + 12.0 * nx + static_cast<double>(variant_seed % 7u) * 3.0;
            double g = 55.0 + 36.0 * (1.0 - ny) + 14.0 * (1.0 - nx);
            double b = 76.0 + 48.0 * (1.0 - ny);

            const double dx = (static_cast<double>(x) - cx) / rx;
            const double dy = (static_cast<double>(y) - cy) / ry;
            const double d2 = dx * dx + dy * dy;
            if (d2 <= 1.0) {
                const double shade = 1.02 - 0.16 * std::sqrt(d2) - 0.06 * dx;
                const double pore = std::sin(static_cast<double>(x) * 0.9 + phase) *
                                    std::cos(static_cast<double>(y) * 0.8 - phase) * 7.0;
                r = 222.0 * shade + pore;
                g = 166.0 * shade + pore * 0.8;
                b = 136.0 * shade + pore * 0.65;

                // Small dark blemish + eye regions so operators respond strongly.
                const double ex_l = (static_cast<double>(x) - (cx - rx * 0.35)) / (rx * 0.14);
                const double ey_l = (static_cast<double>(y) - (cy - ry * 0.18)) / (ry * 0.08);
                const double ex_r = (static_cast<double>(x) - (cx + rx * 0.35)) / (rx * 0.14);
                const double ey_r = (static_cast<double>(y) - (cy - ry * 0.18)) / (ry * 0.08);
                if (ex_l * ex_l + ey_l * ey_l <= 1.0 || ex_r * ex_r + ey_r * ey_r <= 1.0) {
                    r *= 0.45;
                    g *= 0.42;
                    b *= 0.40;
                }
                const double bx = static_cast<double>(x) - (cx - rx * 0.32);
                const double by = static_cast<double>(y) - (cy + ry * 0.16);
                if (bx * bx + by * by <= 9.0) {
                    r *= 0.70;
                    g *= 0.65;
                    b *= 0.62;
                }
            }

            if (fmt == PF_PIXEL_FORMAT_RGBA8_UNORM) {
                uint8_t* px = row + static_cast<size_t>(x) * 4u;
                px[0] = clamp_u8(r);
                px[1] = clamp_u8(g);
                px[2] = clamp_u8(b);
                px[3] = 255u;
            } else if (fmt == PF_PIXEL_FORMAT_RGB8_UNORM) {
                uint8_t* px = row + static_cast<size_t>(x) * 3u;
                px[0] = clamp_u8(r);
                px[1] = clamp_u8(g);
                px[2] = clamp_u8(b);
            } else if (fmt == PF_PIXEL_FORMAT_BGRA8_UNORM) {
                uint8_t* px = row + static_cast<size_t>(x) * 4u;
                px[0] = clamp_u8(b);
                px[1] = clamp_u8(g);
                px[2] = clamp_u8(r);
                px[3] = 255u;
            } else {
                float rgba[4] = {
                    static_cast<float>(std::clamp(r / 255.0, 0.0, 1.0)),
                    static_cast<float>(std::clamp(g / 255.0, 0.0, 1.0)),
                    static_cast<float>(std::clamp(b / 255.0, 0.0, 1.0)),
                    1.0f,
                };
                std::memcpy(row + static_cast<size_t>(x) * 16u, rgba, sizeof(rgba));
            }
        }
        for (size_t k = row_bytes; k < eff_stride; ++k) {
            row[k] = canary_byte(y, k, pad_canary_seed);
        }
    }
    uint8_t* guard_row = buf.data() + static_cast<size_t>(height) * eff_stride;
    for (size_t k = 0; k < eff_stride; ++k) {
        guard_row[k] = canary_byte(height, k, pad_canary_seed);
    }
    return buf;
}

std::vector<uint8_t> make_canary_output_buffer(int32_t width,
                                               int32_t height,
                                               pf_pixel_format_t fmt,
                                               size_t stride_bytes,
                                               uint8_t canary_seed) {
    const size_t bpp = bytes_per_pixel(fmt);
    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    const size_t eff_stride = (stride_bytes == 0u) ? row_bytes : stride_bytes;
    std::vector<uint8_t> buf(eff_stride * static_cast<size_t>(height + 1), 0u);
    for (int32_t y = 0; y <= height; ++y) {
        uint8_t* row = buf.data() + static_cast<size_t>(y) * eff_stride;
        for (size_t k = 0; k < eff_stride; ++k) {
            row[k] = canary_byte(y, k, canary_seed);
        }
    }
    return buf;
}

void verify_padding_canaries(const std::vector<uint8_t>& buf,
                             int32_t width,
                             int32_t height,
                             pf_pixel_format_t fmt,
                             size_t stride_bytes,
                             uint8_t canary_seed) {
    const size_t bpp = bytes_per_pixel(fmt);
    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* row = buf.data() + static_cast<size_t>(y) * stride_bytes;
        for (size_t k = row_bytes; k < stride_bytes; ++k) {
            PF_CHECK(row[k] == canary_byte(y, k, canary_seed));
        }
    }
    const uint8_t* guard_row = buf.data() + static_cast<size_t>(height) * stride_bytes;
    for (size_t k = 0; k < stride_bytes; ++k) {
        PF_CHECK(guard_row[k] == canary_byte(height, k, canary_seed));
    }
}

bool active_pixels_differ(const std::vector<uint8_t>& a,
                          const std::vector<uint8_t>& b,
                          int32_t width,
                          int32_t height,
                          pf_pixel_format_t fmt,
                          size_t stride_bytes) {
    const size_t bpp = bytes_per_pixel(fmt);
    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* ra = a.data() + static_cast<size_t>(y) * stride_bytes;
        const uint8_t* rb = b.data() + static_cast<size_t>(y) * stride_bytes;
        if (std::memcmp(ra, rb, row_bytes) != 0) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// a) Version & ABI checks
// ============================================================================
void test_version_and_abi() {
    PF_CHECK(PORTRAITFLOW_VERSION_MAJOR == 1);
    PF_CHECK(PORTRAITFLOW_VERSION_MINOR == 1);
    PF_CHECK(PORTRAITFLOW_VERSION_PATCH == 1);
    PF_CHECK(std::strcmp(PORTRAITFLOW_VERSION_STRING, "1.1.1") == 0);
    PF_CHECK(PORTRAITFLOW_ABI_VERSION == 1U);

    PF_CHECK(std::strcmp(pf_version_string(), "1.1.1") == 0);
    int maj = -1, min = -1, pat = -1;
    pf_version_numbers(&maj, &min, &pat);
    PF_CHECK(maj == 1 && min == 1 && pat == 1);
    pf_version_numbers(nullptr, nullptr, nullptr);
    int only_maj = 0;
    pf_version_numbers(&only_maj, nullptr, nullptr);
    PF_CHECK(only_maj == 1);
    PF_CHECK(pf_abi_version() == 1U);

    PF_CHECK(std::strcmp(pf_status_name(PF_STATUS_OK), "OK") == 0);
    PF_CHECK(std::strcmp(pf_status_name(PF_STATUS_INVALID_ARGUMENT), "INVALID_ARGUMENT") == 0);
    PF_CHECK(std::strcmp(pf_status_name(PF_STATUS_PARSE_ERROR), "PARSE_ERROR") == 0);
    PF_CHECK(std::strcmp(pf_status_name(PF_STATUS_CANCELLED), "CANCELLED") == 0);

    PF_CHECK(std::strcmp(pf_execution_mode_name(PF_EXECUTION_MODE_AUTO), "AUTO") == 0);
    PF_CHECK(std::strcmp(pf_execution_mode_name(PF_EXECUTION_MODE_CPU), "CPU") == 0);
    PF_CHECK(std::strcmp(pf_execution_mode_name(PF_EXECUTION_MODE_GPU), "GPU") == 0);
    PF_CHECK(std::strcmp(pf_execution_mode_name(PF_EXECUTION_MODE_HYBRID), "HYBRID") == 0);

    PF_CHECK(pf::version_string() == "1.1.1");
    int cpp_maj = 0, cpp_min = 0, cpp_pat = 0;
    pf::version_numbers(cpp_maj, cpp_min, cpp_pat);
    PF_CHECK(cpp_maj == 1 && cpp_min == 1 && cpp_pat == 1);
    PF_CHECK(pf::abi_version() == 1U);
    PF_CHECK(std::string(pf::status_name(pf::Status::NotFound)) == "NOT_FOUND");
    PF_CHECK(std::string(pf::execution_mode_name(pf::ExecutionMode::Hybrid)) == "HYBRID");
}

// ============================================================================
// b) Error handling & per-context diagnostics
// ============================================================================
void test_error_handling_and_diagnostics() {
    // Null & invalid creation arguments.
    PF_CHECK(pf_context_create(nullptr, nullptr) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_last_status(nullptr) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(std::strcmp(pf_context_last_error(nullptr), "") == 0);
    pf_context_destroy(nullptr);

    pf_context_options_t bad_opts;
    pf_context_options_init(&bad_opts);
    bad_opts.struct_size = 4u;
    pf_context_t* bad_ctx = nullptr;
    PF_CHECK(pf_context_create(&bad_opts, &bad_ctx) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(bad_ctx == nullptr);

    pf_context_options_init(&bad_opts);
    bad_opts.tile_size = -1;
    PF_CHECK(pf_context_create(&bad_opts, &bad_ctx) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(bad_ctx == nullptr);

    pf_context_options_init(&bad_opts);
    bad_opts.allocator.alloc = &always_fail_alloc;
    bad_opts.allocator.free = nullptr;
    PF_CHECK(pf_context_create(&bad_opts, &bad_ctx) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(bad_ctx == nullptr);

    // Create two independent contexts to prove per-context diagnostic isolation.
    pf_context_options_t opts;
    pf_context_options_init(&opts);
    opts.backend = PF_BACKEND_CPU;

    pf_context_t* ctx_a = nullptr;
    pf_context_t* ctx_b = nullptr;
    PF_CHECK(pf_context_create(&opts, &ctx_a) == PF_STATUS_OK);
    PF_CHECK(pf_context_create(&opts, &ctx_b) == PF_STATUS_OK);
    PF_CHECK(ctx_a != nullptr && ctx_b != nullptr);
    PF_CHECK(pf_context_last_status(ctx_a) == PF_STATUS_OK);
    PF_CHECK(pf_context_last_status(ctx_b) == PF_STATUS_OK);

    // Process before loading a graph/session -> PF_STATUS_INVALID_STATE.
    std::vector<uint8_t> dummy_in(16u * 16u * 4u, 128u);
    std::vector<uint8_t> dummy_out(16u * 16u * 4u, 0u);
    pf_image_view_t in_view{dummy_in.data(), 16, 16, 0, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    pf_image_mut_view_t out_view{dummy_out.data(), 16, 16, 0, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    PF_CHECK(pf_context_process(ctx_a, &in_view, &out_view, nullptr) == PF_STATUS_INVALID_STATE);
    PF_CHECK(pf_context_last_status(ctx_a) == PF_STATUS_INVALID_STATE);
    PF_CHECK(std::strlen(pf_context_last_error(ctx_a)) > 0u);
    PF_CHECK(pf_context_last_status(ctx_b) == PF_STATUS_OK);

    // NULL / invalid arguments & invalid JSON on ctx_a while ctx_b remains untouched.
    PF_CHECK(pf_context_load_session_json(ctx_a, nullptr, 0) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_last_status(ctx_a) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_last_status(ctx_b) == PF_STATUS_OK);

    PF_CHECK(pf_context_load_session_json(ctx_a, "{not-valid-json", 0) == PF_STATUS_PARSE_ERROR);
    PF_CHECK(pf_context_last_status(ctx_a) == PF_STATUS_PARSE_ERROR);
    const std::string err_a_parse = pf_context_last_error(ctx_a);
    PF_CHECK(!err_a_parse.empty());
    PF_CHECK(pf_context_last_status(ctx_b) == PF_STATUS_OK);
    PF_CHECK(std::strcmp(pf_context_last_error(ctx_b), "") == 0);

    PF_CHECK(pf_context_load_session_json(ctx_a, "{\"schema\":\"wrong\",\"schema_version\":9}", 0) ==
             PF_STATUS_PARSE_ERROR);

    // Load preset on ctx_b and trigger PF_STATUS_NOT_FOUND via out-of-range effect index.
    PF_CHECK(pf_context_load_preset_graph(ctx_b, PF_PRESET_P15_TEXTURE, 3, 1, 0) == PF_STATUS_OK);
    PF_CHECK(pf_context_effect_count(ctx_b) == 3u);
    PF_CHECK(pf_context_effect_name(ctx_b, 3u) == nullptr);
    PF_CHECK(pf_context_set_param_float(ctx_b, nullptr, 99u, "strength", 0.5f) == PF_STATUS_NOT_FOUND);
    PF_CHECK(pf_context_last_status(ctx_b) == PF_STATUS_NOT_FOUND);
    const std::string err_b_not_found = pf_context_last_error(ctx_b);
    PF_CHECK(!err_b_not_found.empty());

    // ctx_a error state must still retain its own PF_STATUS_PARSE_ERROR message.
    PF_CHECK(pf_context_last_status(ctx_a) == PF_STATUS_PARSE_ERROR);
    PF_CHECK(pf_context_set_param_float(ctx_b, "MissingEffectName", 0u, "strength", 0.5f) ==
             PF_STATUS_NOT_FOUND);
    PF_CHECK(pf_context_set_effect_enabled(ctx_b, nullptr, 10u, 0) == PF_STATUS_NOT_FOUND);
    PF_CHECK(pf_context_set_param_float(ctx_b, nullptr, 0u, "strength",
                                        std::numeric_limits<float>::quiet_NaN()) ==
             PF_STATUS_INVALID_ARGUMENT);

    // Invalid process calls on ctx_b.
    PF_CHECK(pf_context_process(ctx_b, nullptr, &out_view, nullptr) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_process(ctx_b, &in_view, nullptr, nullptr) == PF_STATUS_INVALID_ARGUMENT);
    pf_image_mut_view_t bad_dims_out = out_view;
    bad_dims_out.width = 8;
    PF_CHECK(pf_context_process(ctx_b, &in_view, &bad_dims_out, nullptr) == PF_STATUS_INVALID_ARGUMENT);
    pf_image_mut_view_t bad_stride_out = out_view;
    bad_stride_out.stride_bytes = 4u;
    PF_CHECK(pf_context_process(ctx_b, &in_view, &bad_stride_out, nullptr) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_last_stats(ctx_b, nullptr) == PF_STATUS_INVALID_ARGUMENT);

    // Successful operation on ctx_a clears ctx_a error without affecting ctx_b.
    PF_CHECK(pf_context_load_preset_graph(ctx_a, PF_PRESET_P15_TEXTURE, 2, 1, 0) == PF_STATUS_OK);
    PF_CHECK(pf_context_last_status(ctx_a) == PF_STATUS_OK);
    PF_CHECK(std::strcmp(pf_context_last_error(ctx_a), "") == 0);
    PF_CHECK(pf_context_last_status(ctx_b) == PF_STATUS_INVALID_ARGUMENT);

    pf_context_destroy(ctx_a);
    pf_context_destroy(ctx_b);
}

// ============================================================================
// c) Host injection callbacks (allocator, logger, progress + cancellation)
// ============================================================================
void test_host_injection_callbacks() {
    TrackingAllocator alloc;
    LogCapture logs;
    ProgressCapture progress;

    pf_context_options_t opts;
    pf_context_options_init(&opts);
    opts.backend = PF_BACKEND_CPU;
    opts.tile_size = 64;
    opts.allocator = alloc.to_c();
    opts.log_fn = &LogCapture::c_log;
    opts.log_user_data = &logs;
    opts.progress_fn = &ProgressCapture::c_progress;
    opts.progress_user_data = &progress;

    pf_context_t* ctx = nullptr;
    PF_CHECK(pf_context_create(&opts, &ctx) == PF_STATUS_OK);
    PF_CHECK(ctx != nullptr);
    PF_CHECK(pf_context_active_backend(ctx) == PF_BACKEND_CPU);
    PF_CHECK(std::strlen(pf_context_backend_info(ctx)) > 0u);

    PF_CHECK(pf_context_load_preset_graph(ctx, PF_PRESET_P15_TEXTURE, 3, 1, 0) == PF_STATUS_OK);

    // Trigger an error intentionally to verify PF_LOG_ERROR capture.
    PF_CHECK(pf_context_load_session_json(ctx, "{invalid", 0) == PF_STATUS_PARSE_ERROR);
    PF_CHECK(logs.has_level(PF_LOG_INFO));
    PF_CHECK(logs.has_level(PF_LOG_ERROR));

    constexpr int32_t kW = 96;
    constexpr int32_t kH = 72;
    const auto in_buf = make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, 1u, 0xA5u);
    std::vector<uint8_t> out_buf(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 4u, 0u);
    const pf_image_view_t in_view{
        in_buf.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    const pf_image_mut_view_t out_view{
        out_buf.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};

    PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);
    PF_CHECK(logs.has_level(PF_LOG_DEBUG));

    // Verify monotonic progress 0.0 -> 1.0.
    PF_CHECK(progress.steps.size() >= 2u);
    PF_CHECK(progress.steps.front().first >= 0.0f);
    PF_CHECK(std::fabs(progress.steps.back().first - 1.0f) < 1e-5f);
    for (size_t i = 0; i < progress.steps.size(); ++i) {
        PF_CHECK(progress.steps[i].first >= 0.0f && progress.steps[i].first <= 1.0f);
        PF_CHECK(!progress.steps[i].second.empty());
        if (i > 0u) {
            PF_CHECK(progress.steps[i].first >= progress.steps[i - 1u].first);
        }
    }

    // Re-run after tweaking a parameter to exercise HostBufferPool reuse & incremental cache.
    PF_CHECK(pf_context_set_param_float(ctx, "SkinSmoothing", 0u, "strength", 0.8f) == PF_STATUS_OK);
    progress.steps.clear();
    progress.cancel_at_or_above = 0.25f;
    PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_CANCELLED);
    PF_CHECK(pf_context_last_status(ctx) == PF_STATUS_CANCELLED);
    PF_CHECK(!progress.steps.empty());
    PF_CHECK(progress.steps.back().first < 1.0f);

    // Replace progress callback via pf_context_set_progress_callback and complete cleanly.
    ProgressCapture progress2;
    progress2.cancel_at_or_above = 2.0f;
    PF_CHECK(pf_context_set_progress_callback(ctx, &ProgressCapture::c_progress, &progress2) == PF_STATUS_OK);
    PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);
    PF_CHECK(progress2.steps.size() >= 2u);
    PF_CHECK(std::fabs(progress2.steps.back().first - 1.0f) < 1e-5f);

    pf_context_destroy(ctx);

    PF_CHECK(alloc.alloc_calls.load() > 0u);
    PF_CHECK(alloc.free_calls.load() == alloc.alloc_calls.load());
    PF_CHECK(alloc.active_bytes.load() == 0u);
    PF_CHECK(alloc.peak_bytes.load() > 0u);
    PF_CHECK(alloc.bad_alignment.load() == 0u);
    PF_CHECK(alloc.mismatch_frees.load() == 0u);
    PF_CHECK(alloc.live_blocks.empty());

    // OOM handling when custom allocator returns nullptr.
    pf_context_options_t oom_opts;
    pf_context_options_init(&oom_opts);
    oom_opts.backend = PF_BACKEND_CPU;
    oom_opts.allocator.alloc = &always_fail_alloc;
    oom_opts.allocator.free = &noop_free;
    pf_context_t* oom_ctx = nullptr;
    PF_CHECK(pf_context_create(&oom_opts, &oom_ctx) == PF_STATUS_OK);
    PF_CHECK(pf_context_load_preset_graph(oom_ctx, PF_PRESET_P15_TEXTURE, 1, 0, 0) == PF_STATUS_OK);
    PF_CHECK(pf_context_process(oom_ctx, &in_view, &out_view, nullptr) == PF_STATUS_OUT_OF_MEMORY);
    PF_CHECK(pf_context_last_status(oom_ctx) == PF_STATUS_OUT_OF_MEMORY);
    pf_context_destroy(oom_ctx);
}

// ============================================================================
// d) Graph / Session JSON load + save round-trip via C API
// ============================================================================
void test_json_session_roundtrip() {
    pf_context_options_t opts;
    pf_context_options_init(&opts);
    opts.backend = PF_BACKEND_CPU;
    opts.tile_size = 128;

    pf_context_t* ctx1 = nullptr;
    PF_CHECK(pf_context_create(&opts, &ctx1) == PF_STATUS_OK);
    PF_CHECK(pf_context_load_preset_graph(ctx1, PF_PRESET_P2_PORTRAIT, 5, 1, 1) == PF_STATUS_OK);
    PF_CHECK(pf_context_effect_count(ctx1) == 5u);

    // Mutate parameters across float/int/bool/string + enabled state.
    PF_CHECK(pf_context_set_param_float(ctx1, "SkinSmoothing", 0u, "strength", 0.85f) == PF_STATUS_OK);
    PF_CHECK(pf_context_set_param_int(ctx1, nullptr, 0u, "radius", 3) == PF_STATUS_OK);
    PF_CHECK(pf_context_set_param_float(ctx1, nullptr, 3u, "strength", 0.55f) == PF_STATUS_OK);
    PF_CHECK(pf_context_set_param_bool(ctx1, "Whitening", 0u, "host_flag", 1) == PF_STATUS_OK);
    PF_CHECK(pf_context_set_param_string(ctx1, "Whitening", 0u, "host_tag", "roundtrip_v101") ==
             PF_STATUS_OK);
    PF_CHECK(pf_context_set_effect_enabled(ctx1, "FaceSlim", 0u, 0) == PF_STATUS_OK);

    constexpr int32_t kW = 128;
    constexpr int32_t kH = 96;
    const auto in_buf = make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, 3u, 0xA5u);
    std::vector<uint8_t> out_before(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 4u, 0u);
    const pf_image_view_t in_view{
        in_buf.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    const pf_image_mut_view_t out_view_before{
        out_before.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};

    PF_CHECK(pf_context_process(ctx1, &in_view, &out_view_before, nullptr) == PF_STATUS_OK);
    PF_CHECK(active_pixels_differ(in_buf, out_before, kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM,
                                  static_cast<size_t>(kW) * 4u));

    // Query required buffer size, verify short buffer rejection, then serialize JSON.
    size_t req_bytes = 0;
    PF_CHECK(pf_context_serialize_session_json(ctx1, nullptr, 0u, &req_bytes) == PF_STATUS_OK);
    PF_CHECK(req_bytes > 100u);

    std::vector<char> short_buf(req_bytes - 1u, 'X');
    PF_CHECK(pf_context_serialize_session_json(ctx1, short_buf.data(), short_buf.size(), nullptr) ==
             PF_STATUS_INVALID_ARGUMENT);

    std::vector<char> json_buf(req_bytes, '\0');
    size_t written_bytes = 0;
    PF_CHECK(pf_context_serialize_session_json(ctx1, json_buf.data(), json_buf.size(), &written_bytes) ==
             PF_STATUS_OK);
    PF_CHECK(written_bytes == req_bytes);
    PF_CHECK(json_buf.back() == '\0');
    const std::string json_text(json_buf.data());
    PF_CHECK(json_text.find("roundtrip_v101") != std::string::npos);

    // Reload from memory JSON into a fresh context and compare rendered output.
    pf_context_t* ctx2 = nullptr;
    PF_CHECK(pf_context_create(&opts, &ctx2) == PF_STATUS_OK);
    PF_CHECK(pf_context_load_session_json(ctx2, json_buf.data(), 0u) == PF_STATUS_OK);
    PF_CHECK(pf_context_effect_count(ctx2) == pf_context_effect_count(ctx1));
    for (size_t i = 0; i < pf_context_effect_count(ctx1); ++i) {
        PF_CHECK(std::strcmp(pf_context_effect_name(ctx2, i), pf_context_effect_name(ctx1, i)) == 0);
    }

    std::vector<uint8_t> out_after_mem(out_before.size(), 0u);
    const pf_image_mut_view_t out_view_mem{
        out_after_mem.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    PF_CHECK(pf_context_process(ctx2, &in_view, &out_view_mem, nullptr) == PF_STATUS_OK);
    PF_CHECK(out_after_mem == out_before);

    // Also test file save + file load round-trip.
    TempFileGuard tmp_guard;
    tmp_guard.path = std::filesystem::temp_directory_path() / "pf_embed_roundtrip_test.json";
    const std::string tmp_path_utf8 = tmp_guard.path.u8string();
    PF_CHECK(pf_context_save_session_json(ctx1, tmp_path_utf8.c_str()) == PF_STATUS_OK);

    pf_context_t* ctx3 = nullptr;
    PF_CHECK(pf_context_create(&opts, &ctx3) == PF_STATUS_OK);
    PF_CHECK(pf_context_load_session_file(ctx3, tmp_path_utf8.c_str()) == PF_STATUS_OK);
    std::vector<uint8_t> out_after_file(out_before.size(), 0u);
    const pf_image_mut_view_t out_view_file{
        out_after_file.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    PF_CHECK(pf_context_process(ctx3, &in_view, &out_view_file, nullptr) == PF_STATUS_OK);
    PF_CHECK(out_after_file == out_before);

    pf_context_destroy(ctx3);
    pf_context_destroy(ctx2);
    pf_context_destroy(ctx1);
}

// ============================================================================
// e) Pixel formats & arbitrary stride_bytes (canary preservation)
// ============================================================================
void test_pixel_formats_and_strides() {
    pf_context_options_t opts;
    pf_context_options_init(&opts);
    opts.backend = PF_BACKEND_CPU;
    opts.tile_size = 48;

    pf_context_t* ctx = nullptr;
    PF_CHECK(pf_context_create(&opts, &ctx) == PF_STATUS_OK);
    PF_CHECK(pf_context_load_preset_graph(ctx, PF_PRESET_P15_TEXTURE, 3, 1, 0) == PF_STATUS_OK);
    PF_CHECK(pf_context_set_param_float(ctx, "SkinSmoothing", 0u, "strength", 0.85f) == PF_STATUS_OK);

    constexpr int32_t kW = 97;
    constexpr int32_t kH = 65;
    constexpr size_t kPadBytes = 32u;

    struct FormatCase {
        pf_pixel_format_t fmt;
        pf_color_space_t cs;
    };
    const FormatCase cases[] = {
        {PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB},
        {PF_PIXEL_FORMAT_RGB8_UNORM,  PF_COLOR_SPACE_SRGB},
        {PF_PIXEL_FORMAT_BGRA8_UNORM, PF_COLOR_SPACE_SRGB},
        {PF_PIXEL_FORMAT_RGBA32F,     PF_COLOR_SPACE_LINEAR_SRGB},
    };

    std::vector<uint8_t> rgba8_ref_out;
    std::vector<uint8_t> bgra8_ref_out;

    for (const auto& fc : cases) {
        const size_t bpp = bytes_per_pixel(fc.fmt);
        const size_t stride = static_cast<size_t>(kW) * bpp + kPadBytes;

        constexpr uint8_t kInCanary = 0xA5u;
        constexpr uint8_t kOutCanary = 0x5Au;
        const std::vector<uint8_t> in_buf =
            make_synthetic_image(kW, kH, fc.fmt, stride, 2u, kInCanary);
        std::vector<uint8_t> out_buf =
            make_canary_output_buffer(kW, kH, fc.fmt, stride, kOutCanary);

        const pf_image_view_t in_view{in_buf.data(), kW, kH, stride, fc.fmt, fc.cs};
        const pf_image_mut_view_t out_view{out_buf.data(), kW, kH, stride, fc.fmt, fc.cs};

        PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);

        verify_padding_canaries(in_buf, kW, kH, fc.fmt, stride, kInCanary);
        verify_padding_canaries(out_buf, kW, kH, fc.fmt, stride, kOutCanary);
        PF_CHECK(active_pixels_differ(in_buf, out_buf, kW, kH, fc.fmt, stride));

        if (fc.fmt == PF_PIXEL_FORMAT_RGBA8_UNORM) {
            rgba8_ref_out = out_buf;
        } else if (fc.fmt == PF_PIXEL_FORMAT_BGRA8_UNORM) {
            bgra8_ref_out = out_buf;
        }
    }

    // Verify RGBA8 vs BGRA8 channel swap equivalence.
    const size_t rgba_stride = static_cast<size_t>(kW) * 4u + kPadBytes;
    PF_CHECK(!rgba8_ref_out.empty() && !bgra8_ref_out.empty());
    for (int32_t y = 0; y < kH; ++y) {
        const uint8_t* r_row = rgba8_ref_out.data() + static_cast<size_t>(y) * rgba_stride;
        const uint8_t* b_row = bgra8_ref_out.data() + static_cast<size_t>(y) * rgba_stride;
        for (int32_t x = 0; x < kW; ++x) {
            const uint8_t* rp = r_row + static_cast<size_t>(x) * 4u;
            const uint8_t* bp = b_row + static_cast<size_t>(x) * 4u;
            PF_CHECK(rp[0] == bp[2]);
            PF_CHECK(rp[1] == bp[1]);
            PF_CHECK(rp[2] == bp[0]);
            PF_CHECK(rp[3] == 255u && bp[3] == 255u);
        }
    }

    // Verify ROI mode (cropped and full-canvas) + Preview mode with non-zero stride padding.
    const std::vector<uint8_t> in_rgba =
        make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, rgba_stride, 2u, 0xA5u);
    const pf_image_view_t in_rgba_view{
        in_rgba.data(), kW, kH, rgba_stride, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};

    pf_process_options_t roi_opts;
    pf_process_options_init(&roi_opts);
    roi_opts.roi = pf_rect_t{16, 12, 48, 36};

    const size_t roi_stride = 48u * 4u + kPadBytes;
    std::vector<uint8_t> roi_crop_out =
        make_canary_output_buffer(48, 36, PF_PIXEL_FORMAT_RGBA8_UNORM, roi_stride, 0x6Cu);
    const pf_image_mut_view_t roi_crop_view{
        roi_crop_out.data(), 48, 36, roi_stride, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    PF_CHECK(pf_context_process(ctx, &in_rgba_view, &roi_crop_view, &roi_opts) == PF_STATUS_OK);
    verify_padding_canaries(roi_crop_out, 48, 36, PF_PIXEL_FORMAT_RGBA8_UNORM, roi_stride, 0x6Cu);

    std::vector<uint8_t> roi_canvas_out =
        make_canary_output_buffer(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, rgba_stride, 0x3Cu);
    const pf_image_mut_view_t roi_canvas_view{
        roi_canvas_out.data(), kW, kH, rgba_stride, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    PF_CHECK(pf_context_process(ctx, &in_rgba_view, &roi_canvas_view, &roi_opts) == PF_STATUS_OK);
    verify_padding_canaries(roi_canvas_out, kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, rgba_stride, 0x3Cu);

    for (int32_t y = 0; y < kH; ++y) {
        const uint8_t* canvas_row = roi_canvas_out.data() + static_cast<size_t>(y) * rgba_stride;
        for (int32_t x = 0; x < kW; ++x) {
            const uint8_t* cp = canvas_row + static_cast<size_t>(x) * 4u;
            if (x >= 16 && x < 64 && y >= 12 && y < 48) {
                const uint8_t* crop_p = roi_crop_out.data() +
                                        static_cast<size_t>(y - 12) * roi_stride +
                                        static_cast<size_t>(x - 16) * 4u;
                PF_CHECK(std::memcmp(cp, crop_p, 4u) == 0);
            } else {
                for (size_t c = 0; c < 4u; ++c) {
                    PF_CHECK(cp[c] == canary_byte(y, static_cast<size_t>(x) * 4u + c, 0x3Cu));
                }
            }
        }
    }

    // Preview mode scaling.
    pf_process_options_t prev_opts;
    pf_process_options_init(&prev_opts);
    prev_opts.preview_mode = 1;
    std::vector<uint8_t> prev_out =
        make_canary_output_buffer(48, 32, PF_PIXEL_FORMAT_RGBA8_UNORM, roi_stride, 0x7Eu);
    const pf_image_mut_view_t prev_view{
        prev_out.data(), 48, 32, roi_stride, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    PF_CHECK(pf_context_process(ctx, &in_rgba_view, &prev_view, &prev_opts) == PF_STATUS_OK);
    verify_padding_canaries(prev_out, 48, 32, PF_PIXEL_FORMAT_RGBA8_UNORM, roi_stride, 0x7Eu);

    pf_context_destroy(ctx);
}

// ============================================================================
// f) Multi-context concurrency & no-global-singleton proof
// ============================================================================
void test_multi_context_concurrency() {
    constexpr size_t kThreads = 4u;
    constexpr size_t kIters = 4u;
    static constexpr int32_t kW = 96;
    static constexpr int32_t kH = 72;

    struct ThreadSpec {
        pf_backend_kind_t backend;
        pf_preset_kind_t preset;
        float smooth_strength;
        float third_strength;
        uint8_t seed;
    };
    const ThreadSpec specs[kThreads] = {
        {PF_BACKEND_CPU,  PF_PRESET_P15_TEXTURE, 0.30f, 0.20f, 11u},
        {PF_BACKEND_AUTO, PF_PRESET_P2_PORTRAIT, 0.65f, 0.45f, 23u},
        {PF_BACKEND_CPU,  PF_PRESET_P15_TEXTURE, 0.90f, 0.55f, 37u},
        {PF_BACKEND_AUTO, PF_PRESET_P2_PORTRAIT, 0.45f, 0.30f, 51u},
    };

    auto run_single_context = [](const ThreadSpec& spec,
                                       size_t iterations,
                                       TrackingAllocator& alloc,
                                       LogCapture& logs,
                                       std::vector<std::vector<uint8_t>>& out_iters) {
        pf_context_options_t opts;
        pf_context_options_init(&opts);
        opts.backend = spec.backend;
        opts.tile_size = 64;
        opts.allocator = alloc.to_c();
        opts.log_fn = &LogCapture::c_log;
        opts.log_user_data = &logs;

        pf_context_t* ctx = nullptr;
        PF_CHECK(pf_context_create(&opts, &ctx) == PF_STATUS_OK);
        PF_CHECK(pf_context_load_preset_graph(ctx, spec.preset, 3u, 1, 0) == PF_STATUS_OK);
        PF_CHECK(pf_context_set_param_float(ctx, "SkinSmoothing", 0u, "strength", spec.smooth_strength) ==
                 PF_STATUS_OK);
        PF_CHECK(pf_context_set_param_float(ctx, nullptr, 2u,
                                            spec.preset == PF_PRESET_P15_TEXTURE ? "glow" : "jaw_contour",
                                            spec.third_strength) == PF_STATUS_OK);

        const auto in_buf =
            make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, spec.seed, 0xA5u);
        const pf_image_view_t in_view{
            in_buf.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};

        out_iters.resize(iterations);
        for (size_t it = 0; it < iterations; ++it) {
            out_iters[it].assign(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 4u, 0u);
            const pf_image_mut_view_t out_view{
                out_iters[it].data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
            PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);
        }

        pf_context_destroy(ctx);
    };

    // Compute deterministic serial baseline outputs for each thread configuration.
    std::vector<std::vector<uint8_t>> expected_outputs(kThreads);
    for (size_t t = 0; t < kThreads; ++t) {
        TrackingAllocator ref_alloc;
        LogCapture ref_logs;
        std::vector<std::vector<uint8_t>> ref_iters;
        run_single_context(specs[t], 1u, ref_alloc, ref_logs, ref_iters);
        expected_outputs[t] = std::move(ref_iters[0]);
        PF_CHECK(ref_alloc.free_calls.load() == ref_alloc.alloc_calls.load());
    }

    // Launch all 4 threads simultaneously behind a start barrier.
    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    size_t ready_count = 0u;
    bool go = false;

    std::vector<std::string> thread_errors(kThreads);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (size_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            try {
                {
                    std::unique_lock<std::mutex> lk(barrier_mu);
                    ++ready_count;
                    if (ready_count == kThreads) {
                        go = true;
                        barrier_cv.notify_all();
                    } else {
                        barrier_cv.wait(lk, [&]() { return go; });
                    }
                }

                TrackingAllocator alloc;
                LogCapture logs;
                std::vector<std::vector<uint8_t>> actual_iters;
                run_single_context(specs[t], kIters, alloc, logs, actual_iters);

                PF_CHECK(alloc.alloc_calls.load() > 0u);
                PF_CHECK(alloc.free_calls.load() == alloc.alloc_calls.load());
                PF_CHECK(alloc.active_bytes.load() == 0u);
                PF_CHECK(alloc.bad_alignment.load() == 0u);
                PF_CHECK(alloc.mismatch_frees.load() == 0u);

                // Verify per-context logger received only this thread's preset logs.
                if (specs[t].preset == PF_PRESET_P15_TEXTURE) {
                    PF_CHECK(logs.contains_text("P15_TEXTURE"));
                    PF_CHECK(!logs.contains_text("P2_PORTRAIT"));
                } else {
                    PF_CHECK(logs.contains_text("P2_PORTRAIT"));
                    PF_CHECK(!logs.contains_text("P15_TEXTURE"));
                }

                for (size_t it = 0; it < kIters; ++it) {
                    PF_CHECK(actual_iters[it] == expected_outputs[t]);
                }
            } catch (const std::exception& e) {
                thread_errors[t] = e.what();
            } catch (...) {
                thread_errors[t] = "unknown thread exception";
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }
    for (size_t t = 0; t < kThreads; ++t) {
        if (!thread_errors[t].empty()) {
            throw std::runtime_error("Thread " + std::to_string(t) + " failed: " + thread_errors[t]);
        }
    }
}

// ============================================================================
// g) RAII embed::Context lifecycle, move semantics, Error & try_process
// ============================================================================
void test_cpp_raii_wrapper() {
    static_assert(!std::is_copy_constructible_v<pf::Context>, "Context must be move-only");
    static_assert(!std::is_copy_assignable_v<pf::Context>, "Context must be move-only");
    static_assert(std::is_move_constructible_v<pf::Context>, "Context must be movable");
    static_assert(std::is_move_assignable_v<pf::Context>, "Context must be move-assignable");

    constexpr int32_t kW = 64;
    constexpr int32_t kH = 48;
    const auto in_buf = make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, 7u, 0xA5u);
    std::vector<uint8_t> out_buf(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 4u, 0u);
    const pf::ImageView in_view{
        in_buf.data(), kW, kH, 0u, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
    const pf::ImageMutView out_view{
        out_buf.data(), kW, kH, 0u, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};

    // Null context & exception vs noexcept try_process.
    pf::Context null_ctx(nullptr);
    PF_CHECK(!static_cast<bool>(null_ctx));
    PF_CHECK(null_ctx.handle() == nullptr);
    PF_CHECK(null_ctx.try_process(in_view, out_view) == pf::Status::InvalidState);

    bool threw_null = false;
    try {
        null_ctx.load_preset_graph(pf::PresetKind::P15Texture, 2);
    } catch (const pf::Error& e) {
        threw_null = (e.status() == pf::Status::InvalidState);
    }
    PF_CHECK(threw_null);

    // Context::create non-throwing factory on invalid options.
    {
        pf::ContextOptions bad_opts;
        bad_opts.tile_size = -10;
        pf::Context created(nullptr);
        std::string err_msg;
        PF_CHECK(pf::Context::create(bad_opts, created, &err_msg) == pf::Status::InvalidArgument);
        PF_CHECK(!static_cast<bool>(created));
        PF_CHECK(!err_msg.empty());
    }

    // Move construction and move assignment preserve handle and callback state.
    size_t moved_log_hits = 0u;
    size_t moved_progress_hits = 0u;
    bool cancel_next = false;

    pf::ContextOptions opts;
    opts.backend = pf::BackendKind::Cpu;
    opts.tile_size = 64;
    opts.log_callback = [&moved_log_hits](pf::LogLevel, const char*) {
        ++moved_log_hits;
    };
    opts.progress_callback = [&moved_progress_hits, &cancel_next](float, const char*) -> bool {
        ++moved_progress_hits;
        return cancel_next;  // true = cancel, false = continue
    };

    pf::Context c1(opts);
    PF_CHECK(static_cast<bool>(c1));
    c1.load_preset_graph(pf::PresetKind::P15Texture, 3, true, false);
    c1.set_param("SkinSmoothing", "strength", 0.7f);
    c1.set_param(static_cast<size_t>(0), "radius", static_cast<int32_t>(2));
    c1.set_effect_enabled("Hydration", false);

    pf::Context c2(std::move(c1));
    PF_CHECK(!static_cast<bool>(c1));
    PF_CHECK(c1.try_process(in_view, out_view) == pf::Status::InvalidState);
    PF_CHECK(static_cast<bool>(c2));
    PF_CHECK(c2.effect_count() == 3u);
    PF_CHECK(c2.effect_name(0u) == "SkinSmoothing");

    pf::Context c3(nullptr);
    c3 = std::move(c2);
    PF_CHECK(!static_cast<bool>(c2));
    PF_CHECK(static_cast<bool>(c3));

    const size_t logs_before = moved_log_hits;
    const size_t prog_before = moved_progress_hits;
    PF_CHECK(c3.try_process(in_view, out_view) == pf::Status::Ok);
    PF_CHECK(moved_log_hits > logs_before);
    PF_CHECK(moved_progress_hits > prog_before);
    PF_CHECK(c3.last_stats().nodes_total > 0u);
    PF_CHECK(c3.last_stats().nodes_bypassed >= 1u);

    // JSON serialize/deserialize through C++ wrapper.
    const std::string session_json = c3.serialize_session_json();
    PF_CHECK(!session_json.empty());
    c3.load_session_json(session_json);

    // Cancellation via try_process vs throwing process().
    cancel_next = true;
    PF_CHECK(c3.try_process(in_view, out_view) == pf::Status::Cancelled);
    PF_CHECK(c3.last_status() == pf::Status::Cancelled);

    bool threw_cancelled = false;
    try {
        c3.process(in_view, out_view);
    } catch (const pf::Error& e) {
        threw_cancelled = (e.status() == pf::Status::Cancelled);
    }
    PF_CHECK(threw_cancelled);

    cancel_next = false;
    c3.set_progress_callback(nullptr);
    c3.process(in_view, out_view);

    // Error propagation checks.
    bool threw_parse = false;
    try {
        c3.load_session_json("{bad");
    } catch (const pf::Error& e) {
        threw_parse = (e.status() == pf::Status::ParseError && std::strlen(e.what()) > 0u);
    }
    PF_CHECK(threw_parse);

    bool threw_not_found = false;
    try {
        c3.set_param("NonExistentEffect", "strength", 0.5f);
    } catch (const pf::Error& e) {
        threw_not_found = (e.status() == pf::Status::NotFound);
    }
    PF_CHECK(threw_not_found);

    bool threw_bad_dims = false;
    try {
        pf::ImageMutView bad_out = out_view;
        bad_out.width = kW / 2;
        c3.process(in_view, bad_out);
    } catch (const pf::Error& e) {
        threw_bad_dims = (e.status() == pf::Status::InvalidArgument);
    }
    PF_CHECK(threw_bad_dims);

    c3.reset();
    c3.reset();
    PF_CHECK(!static_cast<bool>(c3));
    PF_CHECK(c3.handle() == nullptr);
}

// ============================================================================
// h) Strict v1.0.1 binary ABI backward compatibility
// ============================================================================
void test_v101_abi_backward_compatibility() {
    constexpr size_t kV101CtxSize = offsetof(pf_context_options_t, execution_mode);
    constexpr size_t kV101ProcSize = offsetof(pf_process_options_t, execution_mode);
    static_assert(offsetof(pf_context_options_t, execution_mode) > 0u,
                  "execution_mode must follow v1.0.1 fields");
    static_assert(offsetof(pf_process_options_t, execution_mode) > 0u,
                  "execution_mode must follow v1.0.1 fields");
    PF_CHECK(sizeof(pf_context_options_t) > kV101CtxSize);
    PF_CHECK(sizeof(pf_process_options_t) > kV101ProcSize);

    // Simulate a v1.0.1 binary caller whose struct ends at `execution_mode`
    // and whose tail bytes after `struct_size` contain arbitrary garbage.
    pf_context_options_t v101_ctx_opts;
    pf_context_options_init(&v101_ctx_opts);
    v101_ctx_opts.struct_size = static_cast<uint32_t>(kV101CtxSize);
    v101_ctx_opts.backend = PF_BACKEND_CPU;
    v101_ctx_opts.tile_size = 64;
    v101_ctx_opts.execution_mode = static_cast<pf_execution_mode_t>(999);
    v101_ctx_opts.hybrid_min_benefit_ms = 987.5f;

    pf_context_t* ctx = nullptr;
    PF_CHECK(pf_context_create(&v101_ctx_opts, &ctx) == PF_STATUS_OK);
    PF_CHECK(ctx != nullptr);
    PF_CHECK(pf_context_load_preset_graph(ctx, PF_PRESET_P15_TEXTURE, 3u, 1, 0) == PF_STATUS_OK);

    // Invalid smaller or larger struct_size values must still be rejected.
    pf_context_options_t too_small = v101_ctx_opts;
    too_small.struct_size = static_cast<uint32_t>(kV101CtxSize - 4u);
    pf_context_t* bad_ctx = nullptr;
    PF_CHECK(pf_context_create(&too_small, &bad_ctx) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(bad_ctx == nullptr);

    pf_context_options_t too_large = v101_ctx_opts;
    too_large.struct_size = static_cast<uint32_t>(sizeof(pf_context_options_t) + 4u);
    PF_CHECK(pf_context_create(&too_large, &bad_ctx) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(bad_ctx == nullptr);

    constexpr int32_t kW = 128;
    constexpr int32_t kH = 96;
    const auto in_buf = make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, 9u, 0xA5u);
    std::vector<uint8_t> out_buf(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 4u, 0u);
    const pf_image_view_t in_view{
        in_buf.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};
    const pf_image_mut_view_t out_view{
        out_buf.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA8_UNORM, PF_COLOR_SPACE_SRGB};

    pf_process_options_t v101_proc_opts;
    pf_process_options_init(&v101_proc_opts);
    v101_proc_opts.struct_size = static_cast<uint32_t>(kV101ProcSize);
    v101_proc_opts.tile_size = 64;
    v101_proc_opts.execution_mode = static_cast<pf_execution_mode_t>(999);
    v101_proc_opts.hybrid_min_benefit_ms = 555.0f;

    PF_CHECK(pf_context_process(ctx, &in_view, &out_view, &v101_proc_opts) == PF_STATUS_OK);
    PF_CHECK(active_pixels_differ(in_buf, out_buf, kW, kH, PF_PIXEL_FORMAT_RGBA8_UNORM,
                                  static_cast<size_t>(kW) * 4u));

    pf_process_options_t bad_proc = v101_proc_opts;
    bad_proc.struct_size = static_cast<uint32_t>(kV101ProcSize - 4u);
    PF_CHECK(pf_context_process(ctx, &in_view, &out_view, &bad_proc) == PF_STATUS_INVALID_ARGUMENT);

    // pf_context_last_hybrid_stats must accept struct_size == 0 and sizeof(pf_hybrid_stats_t),
    // and reject invalid small non-zero struct_size values.
    pf_hybrid_stats_t hs_zero{};
    hs_zero.struct_size = 0u;
    PF_CHECK(pf_context_last_hybrid_stats(ctx, &hs_zero) == PF_STATUS_OK);
    PF_CHECK(hs_zero.struct_size == sizeof(pf_hybrid_stats_t));
    PF_CHECK(hs_zero.requested_mode == PF_EXECUTION_MODE_AUTO);

    pf_hybrid_stats_t hs_init;
    pf_hybrid_stats_init(&hs_init);
    PF_CHECK(hs_init.struct_size == sizeof(pf_hybrid_stats_t));
    PF_CHECK(pf_context_last_hybrid_stats(ctx, &hs_init) == PF_STATUS_OK);
    PF_CHECK(hs_init.requested_mode == PF_EXECUTION_MODE_AUTO);
    PF_CHECK(hs_init.effective_mode == PF_EXECUTION_MODE_CPU);

    pf_hybrid_stats_t hs_bad{};
    hs_bad.struct_size = 4u;
    PF_CHECK(pf_context_last_hybrid_stats(ctx, &hs_bad) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_last_hybrid_stats(ctx, nullptr) == PF_STATUS_INVALID_ARGUMENT);
    PF_CHECK(pf_context_last_hybrid_stats(nullptr, &hs_init) == PF_STATUS_INVALID_ARGUMENT);

    pf_context_destroy(ctx);
}

// ============================================================================
// i) Context-level & per-call CPU / GPU / HYBRID modes + parity
// ============================================================================
void test_execution_modes_and_parity() {
    constexpr int32_t kW = 768;
    constexpr int32_t kH = 512;
    constexpr int32_t kTileSize = 128;

    const auto in_rgba32f = make_synthetic_image(kW, kH, PF_PIXEL_FORMAT_RGBA32F, 0u, 17u, 0xA5u);
    const pf_image_view_t in_view{
        in_rgba32f.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA32F, PF_COLOR_SPACE_LINEAR_SRGB};

    auto max_diff_rgba32f = [](const std::vector<uint8_t>& a_bytes,
                               const std::vector<uint8_t>& b_bytes) -> float {
        const size_t n_floats = a_bytes.size() / sizeof(float);
        const auto* a = reinterpret_cast<const float*>(a_bytes.data());
        const auto* b = reinterpret_cast<const float*>(b_bytes.data());
        float mx = 0.0f;
        for (size_t i = 0; i < n_floats; ++i) {
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        return mx;
    };

    const size_t out_bytes = static_cast<size_t>(kW) * static_cast<size_t>(kH) * 16u;

    // 1. C API context-level CPU run.
    std::vector<uint8_t> c_cpu_out(out_bytes, 0u);
    {
        pf_context_options_t opts;
        pf_context_options_init(&opts);
        opts.backend = PF_BACKEND_AUTO;
        opts.tile_size = kTileSize;
        opts.execution_mode = PF_EXECUTION_MODE_CPU;

        pf_context_t* ctx = nullptr;
        PF_CHECK(pf_context_create(&opts, &ctx) == PF_STATUS_OK);
        PF_CHECK(pf_context_load_preset_graph(ctx, PF_PRESET_P2_PORTRAIT, 6u, 1, 1) == PF_STATUS_OK);

        const pf_image_mut_view_t out_view{
            c_cpu_out.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA32F, PF_COLOR_SPACE_LINEAR_SRGB};
        PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);

        pf_hybrid_stats_t hs;
        pf_hybrid_stats_init(&hs);
        PF_CHECK(pf_context_last_hybrid_stats(ctx, &hs) == PF_STATUS_OK);
        PF_CHECK(hs.requested_mode == PF_EXECUTION_MODE_CPU);
        PF_CHECK(hs.effective_mode == PF_EXECUTION_MODE_CPU);
        PF_CHECK(hs.total_tiles == 24u);
        PF_CHECK(hs.cpu_tiles == 24u && hs.gpu_tiles == 0u);
        pf_context_destroy(ctx);
    }

    // Check whether a GPU backend is available on this host.
    bool gpu_available = false;
    {
        pf_context_options_t probe_opts;
        pf_context_options_init(&probe_opts);
        probe_opts.backend = PF_BACKEND_AUTO;
        probe_opts.execution_mode = PF_EXECUTION_MODE_GPU;
        pf_context_t* probe_ctx = nullptr;
        const pf_status_t pst = pf_context_create(&probe_opts, &probe_ctx);
        if (pst == PF_STATUS_OK && probe_ctx != nullptr) {
            gpu_available = true;
            pf_context_destroy(probe_ctx);
        } else {
            PF_CHECK(pst == PF_STATUS_BACKEND_UNAVAILABLE);
        }
    }

    if (gpu_available) {
        // 2. C API context-level GPU & HYBRID runs.
        std::vector<uint8_t> c_gpu_out(out_bytes, 0u);
        {
            pf_context_options_t opts;
            pf_context_options_init(&opts);
            opts.backend = PF_BACKEND_AUTO;
            opts.tile_size = kTileSize;
            opts.execution_mode = PF_EXECUTION_MODE_GPU;

            pf_context_t* ctx = nullptr;
            PF_CHECK(pf_context_create(&opts, &ctx) == PF_STATUS_OK);
            PF_CHECK(pf_context_load_preset_graph(ctx, PF_PRESET_P2_PORTRAIT, 6u, 1, 1) == PF_STATUS_OK);

            const pf_image_mut_view_t out_view{
                c_gpu_out.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA32F, PF_COLOR_SPACE_LINEAR_SRGB};
            PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);

            pf_hybrid_stats_t hs;
            pf_hybrid_stats_init(&hs);
            PF_CHECK(pf_context_last_hybrid_stats(ctx, &hs) == PF_STATUS_OK);
            PF_CHECK(hs.requested_mode == PF_EXECUTION_MODE_GPU);
            PF_CHECK(hs.effective_mode == PF_EXECUTION_MODE_GPU);
            PF_CHECK(hs.total_tiles == 24u);
            PF_CHECK(hs.gpu_tiles == 24u && hs.cpu_tiles == 0u);
            pf_context_destroy(ctx);
        }

        std::vector<uint8_t> c_hyb_out(out_bytes, 0u);
        {
            pf_context_options_t opts;
            pf_context_options_init(&opts);
            opts.backend = PF_BACKEND_AUTO;
            opts.tile_size = kTileSize;
            opts.execution_mode = PF_EXECUTION_MODE_HYBRID;
            opts.hybrid_min_benefit_ms = -1.0f;

            pf_context_t* ctx = nullptr;
            PF_CHECK(pf_context_create(&opts, &ctx) == PF_STATUS_OK);
            PF_CHECK(pf_context_load_preset_graph(ctx, PF_PRESET_P2_PORTRAIT, 6u, 1, 1) == PF_STATUS_OK);

            const pf_image_mut_view_t out_view{
                c_hyb_out.data(), kW, kH, 0u, PF_PIXEL_FORMAT_RGBA32F, PF_COLOR_SPACE_LINEAR_SRGB};
            PF_CHECK(pf_context_process(ctx, &in_view, &out_view, nullptr) == PF_STATUS_OK);

            pf_hybrid_stats_t hs;
            pf_hybrid_stats_init(&hs);
            PF_CHECK(pf_context_last_hybrid_stats(ctx, &hs) == PF_STATUS_OK);
            PF_CHECK(hs.requested_mode == PF_EXECUTION_MODE_HYBRID);
            PF_CHECK(hs.effective_mode == PF_EXECUTION_MODE_HYBRID);
            PF_CHECK(hs.used_fallback == 0);
            PF_CHECK(hs.total_tiles == 24u);
            PF_CHECK(hs.cpu_tiles > 0u && hs.gpu_tiles > 0u);
            PF_CHECK(hs.cpu_tiles + hs.gpu_tiles == hs.total_tiles);
            pf_context_destroy(ctx);
        }

        PF_CHECK(max_diff_rgba32f(c_cpu_out, c_gpu_out) < 1e-3f);
        PF_CHECK(max_diff_rgba32f(c_cpu_out, c_hyb_out) < 1e-3f);
        PF_CHECK(max_diff_rgba32f(c_gpu_out, c_hyb_out) < 1e-3f);

        // 3. C++ RAII per-call ProcessOptions::execution_mode override on a single Context.
        pf::ContextOptions cpp_opts;
        cpp_opts.backend = pf::BackendKind::Auto;
        cpp_opts.tile_size = kTileSize;
        cpp_opts.execution_mode = pf::ExecutionMode::Auto;
        pf::Context cpp_ctx(cpp_opts);

        const pf::ImageView cpp_in{
            in_rgba32f.data(), kW, kH, 0u, pf::PixelFormat::Rgba32F, pf::ColorSpace::LinearSrgb};

        auto run_per_call = [&](pf::ExecutionMode mode, float threshold_ms, pf::HybridStats& out_hs) {
            cpp_ctx.load_preset_graph(pf::PresetKind::P2Portrait, 6u, true, true);
            std::vector<uint8_t> out(out_bytes, 0u);
            const pf::ImageMutView cpp_out{
                out.data(), kW, kH, 0u, pf::PixelFormat::Rgba32F, pf::ColorSpace::LinearSrgb};
            pf::ProcessOptions po;
            po.tile_size = kTileSize;
            po.execution_mode = mode;
            po.hybrid_min_benefit_ms = threshold_ms;
            cpp_ctx.process(cpp_in, cpp_out, po);
            out_hs = cpp_ctx.last_hybrid_stats();
            return out;
        };

        pf::HybridStats hs_cpu{}, hs_gpu{}, hs_hyb{};
        const auto cpp_cpu_out = run_per_call(pf::ExecutionMode::Cpu, 0.0f, hs_cpu);
        const auto cpp_gpu_out = run_per_call(pf::ExecutionMode::Gpu, 0.0f, hs_gpu);
        const auto cpp_hyb_out = run_per_call(pf::ExecutionMode::Hybrid, -1.0f, hs_hyb);

        PF_CHECK(hs_cpu.requested_mode == pf::ExecutionMode::Cpu &&
                 hs_cpu.effective_mode == pf::ExecutionMode::Cpu);
        PF_CHECK(hs_gpu.requested_mode == pf::ExecutionMode::Gpu &&
                 hs_gpu.effective_mode == pf::ExecutionMode::Gpu);
        PF_CHECK(hs_hyb.requested_mode == pf::ExecutionMode::Hybrid &&
                 hs_hyb.effective_mode == pf::ExecutionMode::Hybrid &&
                 !hs_hyb.used_fallback && hs_hyb.cpu_tiles > 0u && hs_hyb.gpu_tiles > 0u);

        PF_CHECK(max_diff_rgba32f(c_cpu_out, cpp_cpu_out) < 1e-5f);
        PF_CHECK(max_diff_rgba32f(c_gpu_out, cpp_gpu_out) < 1e-5f);
        PF_CHECK(max_diff_rgba32f(cpp_cpu_out, cpp_hyb_out) < 1e-3f);
        PF_CHECK(max_diff_rgba32f(cpp_gpu_out, cpp_hyb_out) < 1e-3f);
    } else {
        // CPU-only host: Hybrid must fall back to CPU cleanly with parity, and explicit GPU must fail.
        pf::ContextOptions cpp_opts;
        cpp_opts.backend = pf::BackendKind::Cpu;
        cpp_opts.tile_size = kTileSize;
        cpp_opts.execution_mode = pf::ExecutionMode::Hybrid;
        cpp_opts.hybrid_min_benefit_ms = -1.0f;
        pf::Context hyb_ctx(cpp_opts);
        hyb_ctx.load_preset_graph(pf::PresetKind::P2Portrait, 6u, true, true);

        std::vector<uint8_t> hyb_out(out_bytes, 0u);
        const pf::ImageView cpp_in{
            in_rgba32f.data(), kW, kH, 0u, pf::PixelFormat::Rgba32F, pf::ColorSpace::LinearSrgb};
        const pf::ImageMutView cpp_out{
            hyb_out.data(), kW, kH, 0u, pf::PixelFormat::Rgba32F, pf::ColorSpace::LinearSrgb};
        hyb_ctx.process(cpp_in, cpp_out);

        const pf::HybridStats hs = hyb_ctx.last_hybrid_stats();
        PF_CHECK(hs.used_fallback && hs.effective_mode == pf::ExecutionMode::Cpu);
        PF_CHECK(max_diff_rgba32f(c_cpu_out, hyb_out) < 1e-5f);

        pf::ProcessOptions gpu_po;
        gpu_po.execution_mode = pf::ExecutionMode::Gpu;
        hyb_ctx.load_preset_graph(pf::PresetKind::P2Portrait, 6u, true, true);
        PF_CHECK(hyb_ctx.try_process(cpp_in, cpp_out, gpu_po) == pf::Status::BackendUnavailable);
    }
}

// ============================================================================
// j) Negative-benefit auto-fallback vs concurrent execution via C++ RAII
// ============================================================================
void test_hybrid_auto_fallback_and_concurrent_split() {
    // 1. Small 512x512 buffer with default threshold -> automatic fallback.
    {
        constexpr int32_t kSmallW = 512;
        constexpr int32_t kSmallH = 512;
        const auto in_buf =
            make_synthetic_image(kSmallW, kSmallH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, 21u, 0xA5u);
        std::vector<uint8_t> out_buf(
            static_cast<size_t>(kSmallW) * static_cast<size_t>(kSmallH) * 4u, 0u);

        pf::ContextOptions opts;
        opts.backend = pf::BackendKind::Auto;
        opts.tile_size = 128;
        opts.execution_mode = pf::ExecutionMode::Hybrid;
        opts.hybrid_min_benefit_ms = 0.0f;  // default 1.5ms benefit threshold

        pf::Context ctx(opts);
        ctx.load_preset_graph(pf::PresetKind::P15Texture, 3u, true, false);
        const pf::ImageView in_v{
            in_buf.data(), kSmallW, kSmallH, 0u, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
        const pf::ImageMutView out_v{
            out_buf.data(), kSmallW, kSmallH, 0u, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
        ctx.process(in_v, out_v);

        const pf::HybridStats hs = ctx.last_hybrid_stats();
        PF_CHECK(hs.requested_mode == pf::ExecutionMode::Hybrid);
        PF_CHECK(hs.used_fallback);
        PF_CHECK(!hs.fallback_reason.empty());
        PF_CHECK(hs.effective_mode == pf::ExecutionMode::Gpu ||
                 hs.effective_mode == pf::ExecutionMode::Cpu);
    }

    // 2. Large 1536x1024 buffer with -1.0f threshold -> concurrent CPU+GPU split when GPU available.
    {
        constexpr int32_t kLargeW = 1536;
        constexpr int32_t kLargeH = 1024;
        const auto in_buf =
            make_synthetic_image(kLargeW, kLargeH, PF_PIXEL_FORMAT_RGBA8_UNORM, 0u, 33u, 0xA5u);
        std::vector<uint8_t> out_buf(
            static_cast<size_t>(kLargeW) * static_cast<size_t>(kLargeH) * 4u, 0u);

        pf::ContextOptions opts;
        opts.backend = pf::BackendKind::Auto;
        opts.tile_size = 128;
        opts.execution_mode = pf::ExecutionMode::Hybrid;
        opts.hybrid_min_benefit_ms = -1.0f;

        pf::Context ctx(opts);
        ctx.load_preset_graph(pf::PresetKind::P15Texture, 6u, true, false);
        const pf::ImageView in_v{
            in_buf.data(), kLargeW, kLargeH, 0u, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
        const pf::ImageMutView out_v{
            out_buf.data(), kLargeW, kLargeH, 0u, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
        ctx.process(in_v, out_v);

        const pf::HybridStats hs = ctx.last_hybrid_stats();
        PF_CHECK(hs.requested_mode == pf::ExecutionMode::Hybrid);
        PF_CHECK(hs.total_tiles == 96u);
        if (ctx.active_backend() != pf::BackendKind::Cpu) {
            PF_CHECK(!hs.used_fallback);
            PF_CHECK(hs.effective_mode == pf::ExecutionMode::Hybrid);
            PF_CHECK(hs.cpu_tiles > 0u && hs.gpu_tiles > 0u);
            PF_CHECK(hs.cpu_tiles + hs.gpu_tiles == hs.total_tiles);
            PF_CHECK(hs.work_queue_pops > 0u);
        } else {
            PF_CHECK(hs.used_fallback && hs.effective_mode == pf::ExecutionMode::Cpu);
            PF_CHECK(!hs.fallback_reason.empty());
        }
    }
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };

    const std::vector<TestCase> tests = {
        {"version_and_abi", &test_version_and_abi},
        {"error_handling_and_diagnostics", &test_error_handling_and_diagnostics},
        {"host_injection_callbacks", &test_host_injection_callbacks},
        {"json_session_roundtrip", &test_json_session_roundtrip},
        {"pixel_formats_and_strides", &test_pixel_formats_and_strides},
        {"multi_context_concurrency", &test_multi_context_concurrency},
        {"cpp_raii_wrapper", &test_cpp_raii_wrapper},
        {"v101_abi_backward_compatibility", &test_v101_abi_backward_compatibility},
        {"execution_modes_and_parity", &test_execution_modes_and_parity},
        {"hybrid_auto_fallback_and_concurrent_split", &test_hybrid_auto_fallback_and_concurrent_split},
    };

    int failed = 0;
    std::cout << "PortraitFlow Embed API Test Suite (v" << pf_version_string()
              << ", ABI " << pf_abi_version() << ")\n";
    for (const auto& t : tests) {
        try {
            t.fn();
            std::cout << "  [PASS] " << t.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cerr << "  [FAIL] " << t.name << ": " << e.what() << "\n";
        } catch (...) {
            ++failed;
            std::cerr << "  [FAIL] " << t.name << ": unknown exception\n";
        }
    }

    if (failed != 0) {
        std::cerr << failed << " / " << tests.size() << " test(s) failed.\n";
        return 1;
    }
    std::cout << "All " << tests.size() << " embed API test cases passed.\n";
    return 0;
}
