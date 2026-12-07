#include "portraitflow/c_api.h"

#include "portraitflow/backend.hpp"
#include "portraitflow/color_management.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/session_io.hpp"
#include "portraitflow/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace portraitflow;

struct PixelFingerprint {
    uint64_t h1 = 0;
    uint64_t h2 = 0;

    bool operator==(const PixelFingerprint& other) const {
        return h1 == other.h1 && h2 == other.h2;
    }
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

PixelFingerprint hash_input_pixels(const uint8_t* data,
                                   int32_t width,
                                   int32_t height,
                                   size_t row_bytes,
                                   size_t stride_bytes) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x243f6a8885a308d3ULL;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* row = data + static_cast<size_t>(y) * stride_bytes;
        size_t i = 0;
        for (; i + 8u <= row_bytes; i += 8u) {
            uint64_t word = 0;
            std::memcpy(&word, row + i, sizeof(word));
            h1 ^= word;
            h1 *= 1099511628211ULL;
            h2 = splitmix64(h2 ^ word);
        }
        for (; i < row_bytes; ++i) {
            const uint64_t b = row[i];
            h1 ^= b;
            h1 *= 1099511628211ULL;
            h2 = splitmix64(h2 ^ (b + (static_cast<uint64_t>(i) << 8)));
        }
        h2 ^= static_cast<uint64_t>(y) * 0x9e3779b97f4a7c15ULL;
    }
    h1 ^= static_cast<uint64_t>(width) ^ (static_cast<uint64_t>(height) << 32);
    h2 = splitmix64(h2 ^ h1);
    return PixelFingerprint{h1, h2};
}

size_t format_bytes_per_pixel(pf_pixel_format_t fmt) {
    switch (fmt) {
        case PF_PIXEL_FORMAT_RGBA8_UNORM: return 4u;
        case PF_PIXEL_FORMAT_RGB8_UNORM: return 3u;
        case PF_PIXEL_FORMAT_BGRA8_UNORM: return 4u;
        case PF_PIXEL_FORMAT_RGBA32F: return 16u;
    }
    return 0u;
}

bool to_cpp_color_space(pf_color_space_t cs, ColorSpace& out_cs) {
    switch (cs) {
        case PF_COLOR_SPACE_LINEAR_SRGB:
            out_cs = ColorSpace::LinearSRGB;
            return true;
        case PF_COLOR_SPACE_SRGB:
            out_cs = ColorSpace::SRGB;
            return true;
        case PF_COLOR_SPACE_DISPLAY_P3:
            out_cs = ColorSpace::DisplayP3;
            return true;
    }
    return false;
}

pf_backend_kind_t from_cpp_backend(BackendType type) {
    switch (type) {
        case BackendType::CPU: return PF_BACKEND_CPU;
        case BackendType::OpenCL: return PF_BACKEND_OPENCL;
        case BackendType::Vulkan: return PF_BACKEND_VULKAN;
    }
    return PF_BACKEND_CPU;
}

bool is_valid_execution_mode(pf_execution_mode_t mode) {
    return mode == PF_EXECUTION_MODE_AUTO ||
           mode == PF_EXECUTION_MODE_CPU ||
           mode == PF_EXECUTION_MODE_GPU ||
           mode == PF_EXECUTION_MODE_HYBRID;
}

ExecutionMode to_cpp_execution_mode(pf_execution_mode_t mode) {
    switch (mode) {
        case PF_EXECUTION_MODE_AUTO: return ExecutionMode::Auto;
        case PF_EXECUTION_MODE_CPU: return ExecutionMode::CPU;
        case PF_EXECUTION_MODE_GPU: return ExecutionMode::GPU;
        case PF_EXECUTION_MODE_HYBRID: return ExecutionMode::Hybrid;
    }
    return ExecutionMode::Auto;
}

pf_execution_mode_t from_cpp_execution_mode(ExecutionMode mode) {
    switch (mode) {
        case ExecutionMode::Auto: return PF_EXECUTION_MODE_AUTO;
        case ExecutionMode::CPU: return PF_EXECUTION_MODE_CPU;
        case ExecutionMode::GPU: return PF_EXECUTION_MODE_GPU;
        case ExecutionMode::Hybrid: return PF_EXECUTION_MODE_HYBRID;
    }
    return PF_EXECUTION_MODE_AUTO;
}

HostAllocator to_cpp_allocator(const pf_allocator_t& raw) {
    HostAllocator a;
    a.alloc = raw.alloc;
    a.free = raw.free;
    a.user_data = raw.user_data;
    return a;
}

inline float clamp01_finite(float v) {
    if (!(v > 0.0f)) {
        return 0.0f;
    }
    if (v >= 1.0f) {
        return 1.0f;
    }
    return v;
}

inline uint8_t float_to_u8(float v) {
    const int32_t q = static_cast<int32_t>(std::lround(clamp01_finite(v) * 255.0f));
    return static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, q)));
}

void unpack_to_rgba32f(const pf_image_view_t& src, size_t src_stride, ImageBuffer& dst) {
    const int32_t w = src.width;
    const int32_t h = src.height;
    const auto* sbase = static_cast<const uint8_t*>(src.data);
    float* dbase = dst.host_data();
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* srow = sbase + static_cast<size_t>(y) * src_stride;
        float* drow = dbase + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
        switch (src.format) {
            case PF_PIXEL_FORMAT_RGBA8_UNORM:
                for (int32_t x = 0; x < w; ++x) {
                    const uint8_t* sp = srow + static_cast<size_t>(x) * 4u;
                    float* dp = drow + static_cast<size_t>(x) * 4u;
                    dp[0] = static_cast<float>(sp[0]) * kInv255;
                    dp[1] = static_cast<float>(sp[1]) * kInv255;
                    dp[2] = static_cast<float>(sp[2]) * kInv255;
                    dp[3] = static_cast<float>(sp[3]) * kInv255;
                }
                break;
            case PF_PIXEL_FORMAT_RGB8_UNORM:
                for (int32_t x = 0; x < w; ++x) {
                    const uint8_t* sp = srow + static_cast<size_t>(x) * 3u;
                    float* dp = drow + static_cast<size_t>(x) * 4u;
                    dp[0] = static_cast<float>(sp[0]) * kInv255;
                    dp[1] = static_cast<float>(sp[1]) * kInv255;
                    dp[2] = static_cast<float>(sp[2]) * kInv255;
                    dp[3] = 1.0f;
                }
                break;
            case PF_PIXEL_FORMAT_BGRA8_UNORM:
                for (int32_t x = 0; x < w; ++x) {
                    const uint8_t* sp = srow + static_cast<size_t>(x) * 4u;
                    float* dp = drow + static_cast<size_t>(x) * 4u;
                    dp[0] = static_cast<float>(sp[2]) * kInv255;
                    dp[1] = static_cast<float>(sp[1]) * kInv255;
                    dp[2] = static_cast<float>(sp[0]) * kInv255;
                    dp[3] = static_cast<float>(sp[3]) * kInv255;
                }
                break;
            case PF_PIXEL_FORMAT_RGBA32F:
                std::memcpy(drow, srow, static_cast<size_t>(w) * 4u * sizeof(float));
                break;
        }
    }
    dst.mark_host_modified();
}

void copy_rgba32f_subrect(const ImageBuffer& src,
                         int32_t src_x0,
                         int32_t src_y0,
                         int32_t copy_w,
                         int32_t copy_h,
                         ImageBuffer& dst) {
    const float* sbase = src.host_data();
    float* dbase = dst.host_data();
    const int32_t src_w = src.width();
    const size_t row_bytes = static_cast<size_t>(copy_w) * 4u * sizeof(float);
    for (int32_t y = 0; y < copy_h; ++y) {
        const float* srow =
            sbase + (static_cast<size_t>(src_y0 + y) * static_cast<size_t>(src_w) +
                     static_cast<size_t>(src_x0)) *
                        4u;
        float* drow = dbase + static_cast<size_t>(y) * static_cast<size_t>(copy_w) * 4u;
        std::memcpy(drow, srow, row_bytes);
    }
    dst.mark_host_modified();
}

void pack_from_rgba32f(const ImageBuffer& src,
                       int32_t src_x0,
                       int32_t src_y0,
                       int32_t copy_w,
                       int32_t copy_h,
                       const pf_image_mut_view_t& dst,
                       size_t dst_stride,
                       int32_t dst_x0,
                       int32_t dst_y0) {
    const float* sbase = src.host_data();
    auto* dbase = static_cast<uint8_t*>(dst.data);
    const int32_t src_w = src.width();
    const size_t dst_bpp = format_bytes_per_pixel(dst.format);

    for (int32_t y = 0; y < copy_h; ++y) {
        const float* srow =
            sbase + (static_cast<size_t>(src_y0 + y) * static_cast<size_t>(src_w) +
                     static_cast<size_t>(src_x0)) *
                        4u;
        uint8_t* drow = dbase + static_cast<size_t>(dst_y0 + y) * dst_stride +
                        static_cast<size_t>(dst_x0) * dst_bpp;

        switch (dst.format) {
            case PF_PIXEL_FORMAT_RGBA8_UNORM:
                for (int32_t x = 0; x < copy_w; ++x) {
                    const float* sp = srow + static_cast<size_t>(x) * 4u;
                    uint8_t* dp = drow + static_cast<size_t>(x) * 4u;
                    dp[0] = float_to_u8(sp[0]);
                    dp[1] = float_to_u8(sp[1]);
                    dp[2] = float_to_u8(sp[2]);
                    dp[3] = float_to_u8(sp[3]);
                }
                break;
            case PF_PIXEL_FORMAT_RGB8_UNORM:
                for (int32_t x = 0; x < copy_w; ++x) {
                    const float* sp = srow + static_cast<size_t>(x) * 4u;
                    uint8_t* dp = drow + static_cast<size_t>(x) * 3u;
                    dp[0] = float_to_u8(sp[0]);
                    dp[1] = float_to_u8(sp[1]);
                    dp[2] = float_to_u8(sp[2]);
                }
                break;
            case PF_PIXEL_FORMAT_BGRA8_UNORM:
                for (int32_t x = 0; x < copy_w; ++x) {
                    const float* sp = srow + static_cast<size_t>(x) * 4u;
                    uint8_t* dp = drow + static_cast<size_t>(x) * 4u;
                    dp[0] = float_to_u8(sp[2]);
                    dp[1] = float_to_u8(sp[1]);
                    dp[2] = float_to_u8(sp[0]);
                    dp[3] = float_to_u8(sp[3]);
                }
                break;
            case PF_PIXEL_FORMAT_RGBA32F:
                std::memcpy(drow, srow, static_cast<size_t>(copy_w) * 4u * sizeof(float));
                break;
        }
    }
}

}  // namespace

struct pf_context_t {
    explicit pf_context_t(const pf_context_options_t& opts)
        : allocator(to_cpp_allocator(opts.allocator)),
          log_fn(opts.log_fn),
          log_user_data(opts.log_user_data),
          progress_fn(opts.progress_fn),
          progress_user_data(opts.progress_user_data),
          requested_backend(opts.backend),
          cpu_threads(opts.cpu_threads),
          default_tile_size(opts.tile_size),
          default_enable_fusion(opts.enable_fusion != 0),
          default_execution_mode(opts.execution_mode),
          default_hybrid_min_benefit_ms(opts.hybrid_min_benefit_ms),
          host_pool(allocator) {
        std::memset(&last_hybrid_stats, 0, sizeof(last_hybrid_stats));
        last_hybrid_stats.struct_size = static_cast<uint32_t>(sizeof(last_hybrid_stats));
        last_hybrid_stats.requested_mode = PF_EXECUTION_MODE_AUTO;
        last_hybrid_stats.effective_mode = PF_EXECUTION_MODE_AUTO;
    }

    HostAllocator allocator;
    pf_log_fn log_fn = nullptr;
    void* log_user_data = nullptr;
    pf_progress_fn progress_fn = nullptr;
    void* progress_user_data = nullptr;

    pf_backend_kind_t requested_backend = PF_BACKEND_AUTO;
    pf_backend_kind_t active_backend = PF_BACKEND_CPU;
    uint32_t cpu_threads = 0;
    int32_t default_tile_size = 256;
    bool default_enable_fusion = false;
    pf_execution_mode_t default_execution_mode = PF_EXECUTION_MODE_AUTO;
    float default_hybrid_min_benefit_ms = 0.0f;
    bool gpu_probe_attempted = false;

    // Declared BEFORE backends, session, and cached_source so host_pool outlives all pooled buffers.
    HostBufferPool host_pool;
    std::unique_ptr<ComputeBackend> cpu_backend;
    std::unique_ptr<ComputeBackend> gpu_backend;
    std::unique_ptr<PortraitSession> session;
    SessionDocumentMetadata session_meta;

    ConstImagePtr cached_source;
    int32_t cached_input_w = 0;
    int32_t cached_input_h = 0;
    pf_pixel_format_t cached_input_fmt = PF_PIXEL_FORMAT_RGBA8_UNORM;
    pf_color_space_t cached_input_cs = PF_COLOR_SPACE_LINEAR_SRGB;
    PixelFingerprint cached_input_hash{};
    bool has_cached_input = false;

    pf_status_t last_status = PF_STATUS_OK;
    std::string last_error;
    std::string backend_info_str;
    pf_process_stats_t last_stats{};
    pf_hybrid_stats_t last_hybrid_stats{};
};

namespace {

void log_with(pf_log_fn fn, void* user_data, pf_log_level_t level, const std::string& msg) {
    if (fn != nullptr) {
        fn(user_data, level, msg.c_str());
    }
}

void log_ctx(const pf_context_t* ctx, pf_log_level_t level, const std::string& msg) {
    if (ctx != nullptr) {
        log_with(ctx->log_fn, ctx->log_user_data, level, msg);
    }
}

pf_status_t set_ok(pf_context_t* ctx) {
    if (ctx != nullptr) {
        ctx->last_status = PF_STATUS_OK;
        ctx->last_error.clear();
    }
    return PF_STATUS_OK;
}

pf_status_t set_error(pf_context_t* ctx, pf_status_t status, const std::string& msg) {
    if (ctx != nullptr) {
        ctx->last_status = status;
        ctx->last_error = msg;
        log_ctx(ctx, PF_LOG_ERROR, msg);
    }
    return status;
}

bool report_progress(pf_context_t* ctx, float progress_0_1, const char* stage) {
    if (ctx != nullptr && ctx->progress_fn != nullptr) {
        if (ctx->progress_fn(ctx->progress_user_data, progress_0_1, stage) != 0) {
            ctx->last_status = PF_STATUS_CANCELLED;
            ctx->last_error = std::string("Operation cancelled during stage: ") +
                              (stage ? stage : "");
            log_ctx(ctx, PF_LOG_WARN, ctx->last_error);
            return false;
        }
    }
    return true;
}

pf_status_t resolve_effect_index(pf_context_t* ctx,
                                 const char* effect_name_or_null,
                                 size_t effect_index,
                                 size_t& out_index) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (!ctx->session) {
        return set_error(ctx, PF_STATUS_INVALID_STATE, "No session or preset graph loaded");
    }

    const auto& effect_ids = ctx->session->pipeline().effect_ids;
    if (effect_name_or_null != nullptr) {
        const auto& graph = ctx->session->graph();
        for (size_t i = 0; i < effect_ids.size(); ++i) {
            if (const auto node = graph.get_node(effect_ids[i])) {
                if (node->name() == effect_name_or_null) {
                    out_index = i;
                    return PF_STATUS_OK;
                }
            }
        }
        return set_error(ctx, PF_STATUS_NOT_FOUND,
                         std::string("Effect not found: ") + effect_name_or_null);
    }

    if (effect_index >= effect_ids.size()) {
        return set_error(ctx, PF_STATUS_NOT_FOUND,
                         "Effect index out of range: " + std::to_string(effect_index));
    }
    out_index = effect_index;
    return PF_STATUS_OK;
}

SessionDocumentMetadata build_effective_meta(const pf_context_t& ctx) {
    SessionDocumentMetadata meta = ctx.session_meta;
    meta.engine_version = PORTRAITFLOW_VERSION_STRING;
    if (ctx.cached_source) {
        meta.source_width = ctx.cached_source->width();
        meta.source_height = ctx.cached_source->height();
    }
    return meta;
}

std::unique_ptr<ComputeBackend> create_cpu_backend_checked(uint32_t cpu_threads,
                                                            std::string& out_error) {
    try {
        auto b = create_backend(BackendType::CPU, cpu_threads);
        if (b && b->is_available()) {
            return b;
        }
        out_error = b ? b->unavailability_reason() : "CPU backend unavailable";
    } catch (const std::exception& e) {
        out_error = e.what();
    } catch (...) {
        out_error = "Unknown CPU backend initialization failure";
    }
    return nullptr;
}

std::unique_ptr<ComputeBackend> try_gpu_backend(BackendType type, std::string& out_reason) {
    try {
        auto b = create_backend(type, 0);
        if (b && b->is_available()) {
            return b;
        }
        if (b) {
            out_reason = b->unavailability_reason();
        }
    } catch (const std::exception& e) {
        out_reason = e.what();
    } catch (...) {
        out_reason = "Unknown GPU backend initialization failure";
    }
    return nullptr;
}

std::unique_ptr<ComputeBackend> try_auto_gpu_backend(std::string& out_reason) {
    std::string vk_reason;
    if (auto vk = try_gpu_backend(BackendType::Vulkan, vk_reason)) {
        return vk;
    }
    std::string cl_reason;
    if (auto cl = try_gpu_backend(BackendType::OpenCL, cl_reason)) {
        return cl;
    }
    out_reason = vk_reason.empty() ? cl_reason : vk_reason;
    return nullptr;
}

}  // namespace

extern "C" {

PF_API const char* pf_version_string(void) {
    return PORTRAITFLOW_VERSION_STRING;
}

PF_API void pf_version_numbers(int* major, int* minor, int* patch) {
    if (major != nullptr) {
        *major = PORTRAITFLOW_VERSION_MAJOR;
    }
    if (minor != nullptr) {
        *minor = PORTRAITFLOW_VERSION_MINOR;
    }
    if (patch != nullptr) {
        *patch = PORTRAITFLOW_VERSION_PATCH;
    }
}

PF_API uint32_t pf_abi_version(void) {
    return PORTRAITFLOW_ABI_VERSION;
}

PF_API const char* pf_execution_mode_name(pf_execution_mode_t mode) {
    switch (mode) {
        case PF_EXECUTION_MODE_AUTO: return "AUTO";
        case PF_EXECUTION_MODE_CPU: return "CPU";
        case PF_EXECUTION_MODE_GPU: return "GPU";
        case PF_EXECUTION_MODE_HYBRID: return "HYBRID";
    }
    return "UNKNOWN";
}

PF_API const char* pf_status_name(pf_status_t status) {
    switch (status) {
        case PF_STATUS_OK: return "OK";
        case PF_STATUS_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case PF_STATUS_OUT_OF_MEMORY: return "OUT_OF_MEMORY";
        case PF_STATUS_NOT_FOUND: return "NOT_FOUND";
        case PF_STATUS_INVALID_STATE: return "INVALID_STATE";
        case PF_STATUS_PARSE_ERROR: return "PARSE_ERROR";
        case PF_STATUS_IO_ERROR: return "IO_ERROR";
        case PF_STATUS_BACKEND_UNAVAILABLE: return "BACKEND_UNAVAILABLE";
        case PF_STATUS_CANCELLED: return "CANCELLED";
        case PF_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
    }
    return "UNKNOWN";
}

PF_API const char* pf_context_last_error(const pf_context_t* ctx) {
    if (ctx == nullptr) {
        return "";
    }
    return ctx->last_error.c_str();
}

PF_API pf_status_t pf_context_last_status(const pf_context_t* ctx) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    return ctx->last_status;
}

PF_API void pf_context_options_init(pf_context_options_t* opts) {
    if (opts == nullptr) {
        return;
    }
    std::memset(opts, 0, sizeof(*opts));
    opts->struct_size = static_cast<uint32_t>(sizeof(*opts));
    opts->backend = PF_BACKEND_AUTO;
    opts->cpu_threads = 0u;
    opts->tile_size = 256;
    opts->enable_fusion = 0;
}

PF_API pf_status_t pf_context_create(const pf_context_options_t* opts, pf_context_t** out_ctx) {
    if (out_ctx != nullptr) {
        *out_ctx = nullptr;
    }

    constexpr uint32_t kCtxOptsV101Size =
        static_cast<uint32_t>(offsetof(pf_context_options_t, execution_mode));

    pf_log_fn log_fn = nullptr;
    void* log_ud = nullptr;
    if (opts != nullptr && opts->struct_size >= kCtxOptsV101Size) {
        log_fn = opts->log_fn;
        log_ud = opts->log_user_data;
    }

    if (out_ctx == nullptr) {
        log_with(log_fn, log_ud, PF_LOG_ERROR, "pf_context_create: out_ctx is null");
        return PF_STATUS_INVALID_ARGUMENT;
    }

    pf_context_options_t effective_opts;
    pf_context_options_init(&effective_opts);
    if (opts != nullptr) {
        if (opts->struct_size < kCtxOptsV101Size ||
            opts->struct_size > sizeof(pf_context_options_t)) {
            log_with(log_fn, log_ud, PF_LOG_ERROR,
                     "pf_context_create: invalid options struct_size");
            return PF_STATUS_INVALID_ARGUMENT;
        }
        std::memcpy(&effective_opts, opts, opts->struct_size);
        effective_opts.struct_size = static_cast<uint32_t>(sizeof(effective_opts));
    }

    log_fn = effective_opts.log_fn;
    log_ud = effective_opts.log_user_data;

    if (effective_opts.tile_size < 0) {
        log_with(log_fn, log_ud, PF_LOG_ERROR,
                 "pf_context_create: tile_size must be >= 0");
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if ((effective_opts.allocator.alloc != nullptr) != (effective_opts.allocator.free != nullptr)) {
        log_with(log_fn, log_ud, PF_LOG_ERROR,
                 "pf_context_create: custom allocator must provide both alloc and free");
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (effective_opts.backend != PF_BACKEND_AUTO &&
        effective_opts.backend != PF_BACKEND_CPU &&
        effective_opts.backend != PF_BACKEND_OPENCL &&
        effective_opts.backend != PF_BACKEND_VULKAN) {
        log_with(log_fn, log_ud, PF_LOG_ERROR,
                 "pf_context_create: invalid backend kind");
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (!is_valid_execution_mode(effective_opts.execution_mode)) {
        log_with(log_fn, log_ud, PF_LOG_ERROR,
                 "pf_context_create: invalid execution_mode");
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (std::isnan(effective_opts.hybrid_min_benefit_ms)) {
        log_with(log_fn, log_ud, PF_LOG_ERROR,
                 "pf_context_create: hybrid_min_benefit_ms must not be NaN");
        return PF_STATUS_INVALID_ARGUMENT;
    }

    try {
        std::string cpu_err;
        auto cpu_backend = create_cpu_backend_checked(effective_opts.cpu_threads, cpu_err);
        if (!cpu_backend) {
            log_with(log_fn, log_ud, PF_LOG_ERROR,
                     "pf_context_create: " + cpu_err);
            return PF_STATUS_BACKEND_UNAVAILABLE;
        }

        std::unique_ptr<ComputeBackend> gpu_backend;
        std::string gpu_err;
        bool gpu_probed = false;

        if (effective_opts.backend == PF_BACKEND_OPENCL) {
            gpu_probed = true;
            gpu_backend = try_gpu_backend(BackendType::OpenCL, gpu_err);
            if (!gpu_backend) {
                log_with(log_fn, log_ud, PF_LOG_ERROR,
                         "pf_context_create: " +
                             (gpu_err.empty() ? std::string("OpenCL backend unavailable") : gpu_err));
                return PF_STATUS_BACKEND_UNAVAILABLE;
            }
        } else if (effective_opts.backend == PF_BACKEND_VULKAN) {
            gpu_probed = true;
            gpu_backend = try_gpu_backend(BackendType::Vulkan, gpu_err);
            if (!gpu_backend) {
                log_with(log_fn, log_ud, PF_LOG_ERROR,
                         "pf_context_create: " +
                             (gpu_err.empty() ? std::string("Vulkan backend unavailable") : gpu_err));
                return PF_STATUS_BACKEND_UNAVAILABLE;
            }
        } else if (effective_opts.backend == PF_BACKEND_CPU) {
            gpu_probed = true;
        } else if (effective_opts.execution_mode != PF_EXECUTION_MODE_CPU) {
            gpu_probed = true;
            gpu_backend = try_auto_gpu_backend(gpu_err);
        }

        if (effective_opts.execution_mode == PF_EXECUTION_MODE_GPU &&
            (!gpu_backend || !gpu_backend->is_available())) {
            log_with(log_fn, log_ud, PF_LOG_ERROR,
                     "pf_context_create: PF_EXECUTION_MODE_GPU requested but GPU backend is unavailable" +
                         (gpu_err.empty() ? std::string() : (": " + gpu_err)));
            return PF_STATUS_BACKEND_UNAVAILABLE;
        }

        auto ctx = std::make_unique<pf_context_t>(effective_opts);
        ctx->gpu_probe_attempted = gpu_probed;
        ctx->cpu_backend = std::move(cpu_backend);
        ctx->gpu_backend = std::move(gpu_backend);

        const bool has_gpu = (ctx->gpu_backend && ctx->gpu_backend->is_available());
        if (effective_opts.execution_mode == PF_EXECUTION_MODE_CPU) {
            ctx->active_backend = PF_BACKEND_CPU;
            ctx->backend_info_str =
                ctx->cpu_backend->name() + ": " + ctx->cpu_backend->device_info();
        } else if (effective_opts.execution_mode == PF_EXECUTION_MODE_HYBRID) {
            if (has_gpu) {
                ctx->active_backend = from_cpp_backend(ctx->gpu_backend->type());
                ctx->backend_info_str = "Hybrid (" + ctx->cpu_backend->name() + " + " +
                                        ctx->gpu_backend->name() + ": " +
                                        ctx->gpu_backend->device_info() + ")";
            } else {
                ctx->active_backend = PF_BACKEND_CPU;
                ctx->backend_info_str = ctx->cpu_backend->name() + ": " +
                                        ctx->cpu_backend->device_info() +
                                        " (hybrid CPU fallback)";
            }
        } else {
            if (has_gpu) {
                ctx->active_backend = from_cpp_backend(ctx->gpu_backend->type());
                ctx->backend_info_str =
                    ctx->gpu_backend->name() + ": " + ctx->gpu_backend->device_info();
            } else {
                ctx->active_backend = PF_BACKEND_CPU;
                ctx->backend_info_str =
                    ctx->cpu_backend->name() + ": " + ctx->cpu_backend->device_info();
            }
        }

        ctx->session_meta.engine_version = PORTRAITFLOW_VERSION_STRING;

        std::ostringstream oss;
        oss << "Created PortraitFlow context v" << PORTRAITFLOW_VERSION_STRING
            << " [backend=" << ctx->backend_info_str
            << ", mode=" << pf_execution_mode_name(ctx->default_execution_mode)
            << ", tile_size=" << ctx->default_tile_size
            << ", fusion=" << (ctx->default_enable_fusion ? "on" : "off")
            << ", custom_alloc=" << (ctx->allocator.is_custom() ? "yes" : "no") << "]";
        log_ctx(ctx.get(), PF_LOG_INFO, oss.str());

        *out_ctx = ctx.release();
        return PF_STATUS_OK;
    } catch (const std::bad_alloc&) {
        log_with(log_fn, log_ud, PF_LOG_ERROR, "pf_context_create: out of memory");
        return PF_STATUS_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        log_with(log_fn, log_ud, PF_LOG_ERROR,
                 std::string("pf_context_create failed: ") + e.what());
        return PF_STATUS_INTERNAL_ERROR;
    } catch (...) {
        log_with(log_fn, log_ud, PF_LOG_ERROR, "pf_context_create: unknown internal error");
        return PF_STATUS_INTERNAL_ERROR;
    }
}

PF_API void pf_context_destroy(pf_context_t* ctx) {
    if (ctx == nullptr) {
        return;
    }
    try {
        log_ctx(ctx, PF_LOG_INFO, "Destroying PortraitFlow context");
    } catch (...) {
    }
    delete ctx;
}

PF_API const char* pf_context_backend_info(const pf_context_t* ctx) {
    if (ctx == nullptr) {
        return "";
    }
    return ctx->backend_info_str.c_str();
}

PF_API pf_backend_kind_t pf_context_active_backend(const pf_context_t* ctx) {
    if (ctx == nullptr) {
        return PF_BACKEND_AUTO;
    }
    return ctx->active_backend;
}

PF_API pf_status_t pf_context_set_progress_callback(pf_context_t* ctx,
                                                    pf_progress_fn fn,
                                                    void* user_data) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    ctx->progress_fn = fn;
    ctx->progress_user_data = user_data;
    return set_ok(ctx);
}

PF_API pf_status_t pf_context_load_session_json(pf_context_t* ctx,
                                                const char* json_utf8,
                                                size_t json_len) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (json_utf8 == nullptr) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "json_utf8 is null");
    }

    try {
        const size_t actual_len = (json_len == 0u) ? std::strlen(json_utf8) : json_len;
        if (actual_len == 0u) {
            return set_error(ctx, PF_STATUS_PARSE_ERROR, "Session JSON text is empty");
        }

        std::string payload(json_utf8, actual_len);
        SessionDocumentMetadata parsed_meta;
        auto session = deserialize_session_json(payload, ctx->cached_source, &parsed_meta);
        if (!session) {
            return set_error(ctx, PF_STATUS_PARSE_ERROR, "Failed to parse PortraitFlow session JSON");
        }

        ctx->session = std::move(session);
        ctx->session_meta = std::move(parsed_meta);
        log_ctx(ctx, PF_LOG_INFO,
                "Loaded JSON session (effects=" +
                    std::to_string(ctx->session->pipeline().effect_ids.size()) + ")");
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory loading session JSON");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error loading session JSON: ") + e.what());
    } catch (...) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR, "Unknown error loading session JSON");
    }
}

PF_API pf_status_t pf_context_load_session_file(pf_context_t* ctx, const char* path_utf8) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "path_utf8 is null or empty");
    }

    try {
        const std::filesystem::path file_path = std::filesystem::u8path(path_utf8);
        std::error_code ec;
        if (!std::filesystem::exists(file_path, ec)) {
            return set_error(ctx, PF_STATUS_NOT_FOUND,
                             std::string("Session file not found: ") + path_utf8);
        }

        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs.is_open()) {
            return set_error(ctx, PF_STATUS_IO_ERROR,
                             std::string("Failed to open session file: ") + path_utf8);
        }

        std::string content;
        char buf[4096];
        while (ifs.read(buf, sizeof(buf))) {
            content.append(buf, sizeof(buf));
        }
        if (ifs.bad()) {
            return set_error(ctx, PF_STATUS_IO_ERROR,
                             std::string("Failed while reading session file: ") + path_utf8);
        }
        const std::streamsize rem = ifs.gcount();
        if (rem > 0) {
            content.append(buf, static_cast<size_t>(rem));
        }

        if (content.empty()) {
            return set_error(ctx, PF_STATUS_PARSE_ERROR,
                             std::string("Session file is empty: ") + path_utf8);
        }

        SessionDocumentMetadata parsed_meta;
        auto session = deserialize_session_json(content, ctx->cached_source, &parsed_meta);
        if (!session) {
            return set_error(ctx, PF_STATUS_PARSE_ERROR,
                             std::string("Invalid session JSON in file: ") + path_utf8);
        }

        ctx->session = std::move(session);
        ctx->session_meta = std::move(parsed_meta);
        if (ctx->session_meta.source_path.empty()) {
            ctx->session_meta.source_path = path_utf8;
        }
        log_ctx(ctx, PF_LOG_INFO,
                std::string("Loaded session file: ") + path_utf8 +
                    " (effects=" + std::to_string(ctx->session->pipeline().effect_ids.size()) + ")");
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory loading session file");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error loading session file: ") + e.what());
    } catch (...) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR, "Unknown error loading session file");
    }
}

PF_API pf_status_t pf_context_load_preset_graph(pf_context_t* ctx,
                                                pf_preset_kind_t preset,
                                                size_t effect_count,
                                                int shared_basis,
                                                int with_face_analysis) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (preset != PF_PRESET_P15_TEXTURE && preset != PF_PRESET_P2_PORTRAIT) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "Invalid preset kind");
    }

    try {
        std::vector<EffectSpec> specs = (preset == PF_PRESET_P15_TEXTURE)
                                            ? make_p15_effect_specs(effect_count)
                                            : make_p2_effect_specs(effect_count);
        auto session = std::make_unique<PortraitSession>(
            ctx->cached_source, specs, shared_basis != 0, 4.0f, with_face_analysis != 0);

        ctx->session = std::move(session);
        ctx->session_meta = SessionDocumentMetadata{};
        ctx->session_meta.engine_version = PORTRAITFLOW_VERSION_STRING;
        if (ctx->cached_source) {
            ctx->session_meta.source_width = ctx->cached_source->width();
            ctx->session_meta.source_height = ctx->cached_source->height();
        }

        log_ctx(ctx, PF_LOG_INFO,
                std::string("Loaded preset graph ") +
                    (preset == PF_PRESET_P15_TEXTURE ? "P15_TEXTURE" : "P2_PORTRAIT") +
                    " (effects=" + std::to_string(effect_count) +
                    ", shared_basis=" + (shared_basis ? "1" : "0") +
                    ", face_analysis=" + (with_face_analysis ? "1" : "0") + ")");
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory loading preset graph");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error loading preset graph: ") + e.what());
    } catch (...) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR, "Unknown error loading preset graph");
    }
}

PF_API pf_status_t pf_context_save_session_json(pf_context_t* ctx, const char* path_utf8) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (!ctx->session) {
        return set_error(ctx, PF_STATUS_INVALID_STATE, "No session or preset graph loaded");
    }
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "path_utf8 is null or empty");
    }

    try {
        const SessionDocumentMetadata meta = build_effective_meta(*ctx);
        const std::string payload = serialize_session_json(*ctx->session, meta);
        const std::filesystem::path file_path = std::filesystem::u8path(path_utf8);

        std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return set_error(ctx, PF_STATUS_IO_ERROR,
                             std::string("Failed to open output session file: ") + path_utf8);
        }
        if (!payload.empty()) {
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        }
        ofs.put('\n');
        ofs.flush();
        if (!ofs.good()) {
            return set_error(ctx, PF_STATUS_IO_ERROR,
                             std::string("Failed while writing session file: ") + path_utf8);
        }
        ofs.close();
        if (ofs.fail()) {
            return set_error(ctx, PF_STATUS_IO_ERROR,
                             std::string("Failed to close session file: ") + path_utf8);
        }

        log_ctx(ctx, PF_LOG_INFO, std::string("Saved session file: ") + path_utf8);
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory saving session JSON");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error saving session JSON: ") + e.what());
    } catch (...) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR, "Unknown error saving session JSON");
    }
}

PF_API pf_status_t pf_context_serialize_session_json(pf_context_t* ctx,
                                                     char* out_buf,
                                                     size_t cap,
                                                     size_t* out_required_size) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (!ctx->session) {
        return set_error(ctx, PF_STATUS_INVALID_STATE, "No session or preset graph loaded");
    }
    if (out_buf == nullptr && (cap != 0u || out_required_size == nullptr)) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         "out_buf is null without size-query arguments");
    }

    try {
        const SessionDocumentMetadata meta = build_effective_meta(*ctx);
        const std::string payload = serialize_session_json(*ctx->session, meta);
        const size_t required = payload.size() + 1u;

        if (out_required_size != nullptr) {
            *out_required_size = required;
        }
        if (out_buf == nullptr) {
            return set_ok(ctx);
        }
        if (cap < required) {
            if (cap > 0u) {
                out_buf[0] = '\0';
            }
            return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                             "Output buffer too small for serialized session JSON (required " +
                                 std::to_string(required) + " bytes, got " +
                                 std::to_string(cap) + ")");
        }

        if (!payload.empty()) {
            std::memcpy(out_buf, payload.data(), payload.size());
        }
        out_buf[payload.size()] = '\0';
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory serializing session JSON");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error serializing session JSON: ") + e.what());
    } catch (...) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR, "Unknown error serializing session JSON");
    }
}

PF_API size_t pf_context_effect_count(const pf_context_t* ctx) {
    if (ctx == nullptr || !ctx->session) {
        return 0u;
    }
    return ctx->session->pipeline().effect_ids.size();
}

PF_API const char* pf_context_effect_name(const pf_context_t* ctx, size_t index) {
    if (ctx == nullptr || !ctx->session) {
        return nullptr;
    }
    const auto& effect_ids = ctx->session->pipeline().effect_ids;
    if (index >= effect_ids.size()) {
        return nullptr;
    }
    const auto node = ctx->session->graph().get_node(effect_ids[index]);
    return node ? node->name().c_str() : nullptr;
}

PF_API pf_status_t pf_context_set_param_float(pf_context_t* ctx,
                                              const char* effect_name_or_null,
                                              size_t effect_index,
                                              const char* param_key,
                                              float value) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (param_key == nullptr || param_key[0] == '\0') {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "param_key is null or empty");
    }
    if (!std::isfinite(value)) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         std::string("Non-finite float value for parameter: ") + param_key);
    }

    try {
        size_t resolved_idx = 0;
        const pf_status_t st =
            resolve_effect_index(ctx, effect_name_or_null, effect_index, resolved_idx);
        if (st != PF_STATUS_OK) {
            return st;
        }
        if (!ctx->session->set_effect_param(resolved_idx, param_key, value)) {
            return set_error(ctx, PF_STATUS_NOT_FOUND, "Target effect node unavailable");
        }
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory updating parameter");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error updating float parameter: ") + e.what());
    }
}

PF_API pf_status_t pf_context_set_param_int(pf_context_t* ctx,
                                            const char* effect_name_or_null,
                                            size_t effect_index,
                                            const char* param_key,
                                            int32_t value) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (param_key == nullptr || param_key[0] == '\0') {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "param_key is null or empty");
    }

    try {
        size_t resolved_idx = 0;
        const pf_status_t st =
            resolve_effect_index(ctx, effect_name_or_null, effect_index, resolved_idx);
        if (st != PF_STATUS_OK) {
            return st;
        }
        if (!ctx->session->set_effect_param(resolved_idx, param_key, value)) {
            return set_error(ctx, PF_STATUS_NOT_FOUND, "Target effect node unavailable");
        }
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory updating parameter");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error updating int parameter: ") + e.what());
    }
}

PF_API pf_status_t pf_context_set_param_bool(pf_context_t* ctx,
                                             const char* effect_name_or_null,
                                             size_t effect_index,
                                             const char* param_key,
                                             int value) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (param_key == nullptr || param_key[0] == '\0') {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "param_key is null or empty");
    }

    try {
        size_t resolved_idx = 0;
        const pf_status_t st =
            resolve_effect_index(ctx, effect_name_or_null, effect_index, resolved_idx);
        if (st != PF_STATUS_OK) {
            return st;
        }
        if (!ctx->session->set_effect_param(resolved_idx, param_key, value != 0)) {
            return set_error(ctx, PF_STATUS_NOT_FOUND, "Target effect node unavailable");
        }
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory updating parameter");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error updating bool parameter: ") + e.what());
    }
}

PF_API pf_status_t pf_context_set_param_string(pf_context_t* ctx,
                                               const char* effect_name_or_null,
                                               size_t effect_index,
                                               const char* param_key,
                                               const char* value) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (param_key == nullptr || param_key[0] == '\0') {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "param_key is null or empty");
    }
    if (value == nullptr) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "string parameter value is null");
    }

    try {
        size_t resolved_idx = 0;
        const pf_status_t st =
            resolve_effect_index(ctx, effect_name_or_null, effect_index, resolved_idx);
        if (st != PF_STATUS_OK) {
            return st;
        }
        if (!ctx->session->set_effect_param(resolved_idx, param_key, std::string(value))) {
            return set_error(ctx, PF_STATUS_NOT_FOUND, "Target effect node unavailable");
        }
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory updating parameter");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error updating string parameter: ") + e.what());
    }
}

PF_API pf_status_t pf_context_set_effect_enabled(pf_context_t* ctx,
                                                 const char* effect_name_or_null,
                                                 size_t effect_index,
                                                 int enabled) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }

    try {
        size_t resolved_idx = 0;
        const pf_status_t st =
            resolve_effect_index(ctx, effect_name_or_null, effect_index, resolved_idx);
        if (st != PF_STATUS_OK) {
            return st;
        }
        if (!ctx->session->set_effect_enabled(resolved_idx, enabled != 0)) {
            return set_error(ctx, PF_STATUS_NOT_FOUND, "Target effect node unavailable");
        }
        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory toggling effect");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Error toggling effect enabled: ") + e.what());
    }
}

PF_API void pf_process_options_init(pf_process_options_t* opts) {
    if (opts == nullptr) {
        return;
    }
    std::memset(opts, 0, sizeof(*opts));
    opts->struct_size = static_cast<uint32_t>(sizeof(*opts));
    opts->preview_mode = 0;
    opts->tile_size = -1;
    opts->enable_fusion = -1;
}

PF_API void pf_hybrid_stats_init(pf_hybrid_stats_t* stats) {
    if (stats == nullptr) {
        return;
    }
    std::memset(stats, 0, sizeof(*stats));
    stats->struct_size = static_cast<uint32_t>(sizeof(*stats));
    stats->requested_mode = PF_EXECUTION_MODE_AUTO;
    stats->effective_mode = PF_EXECUTION_MODE_AUTO;
}

PF_API pf_status_t pf_context_process(pf_context_t* ctx,
                                      const pf_image_view_t* input,
                                      const pf_image_mut_view_t* output,
                                      const pf_process_options_t* opts) {
    if (ctx == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (!ctx->session || !ctx->cpu_backend) {
        return set_error(ctx, PF_STATUS_INVALID_STATE, "No session or preset graph loaded");
    }
    if (input == nullptr || output == nullptr) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "input or output view is null");
    }
    if (input->data == nullptr || output->data == nullptr) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "input or output pixel data is null");
    }
    if (input->width <= 0 || input->height <= 0 || output->width <= 0 || output->height <= 0) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         "input and output dimensions must be > 0");
    }

    const size_t in_bpp = format_bytes_per_pixel(input->format);
    const size_t out_bpp = format_bytes_per_pixel(output->format);
    if (in_bpp == 0u || out_bpp == 0u) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "Unsupported pixel format");
    }

    ColorSpace in_cs = ColorSpace::SRGB;
    ColorSpace out_cs = ColorSpace::SRGB;
    if (!to_cpp_color_space(input->color_space, in_cs) ||
        !to_cpp_color_space(output->color_space, out_cs)) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "Unsupported color space");
    }

    if (static_cast<uint64_t>(input->width) >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / in_bpp ||
        static_cast<uint64_t>(output->width) >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / out_bpp) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "Image row byte size overflow");
    }

    const size_t min_in_row_bytes = static_cast<size_t>(input->width) * in_bpp;
    const size_t min_out_row_bytes = static_cast<size_t>(output->width) * out_bpp;
    const size_t in_stride = (input->stride_bytes == 0u) ? min_in_row_bytes : input->stride_bytes;
    const size_t out_stride = (output->stride_bytes == 0u) ? min_out_row_bytes : output->stride_bytes;
    if (in_stride < min_in_row_bytes || out_stride < min_out_row_bytes) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         "stride_bytes is smaller than tightly packed row size");
    }

    constexpr uint32_t kProcOptsV101Size =
        static_cast<uint32_t>(offsetof(pf_process_options_t, execution_mode));

    pf_process_options_t eff_opts;
    pf_process_options_init(&eff_opts);
    if (opts != nullptr) {
        if (opts->struct_size < kProcOptsV101Size ||
            opts->struct_size > sizeof(pf_process_options_t)) {
            return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                             "Invalid pf_process_options_t struct_size");
        }
        std::memcpy(&eff_opts, opts, opts->struct_size);
        eff_opts.struct_size = static_cast<uint32_t>(sizeof(eff_opts));
    }

    if (!is_valid_execution_mode(eff_opts.execution_mode)) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         "Invalid execution_mode in pf_process_options_t");
    }
    if (std::isnan(eff_opts.hybrid_min_benefit_ms)) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         "hybrid_min_benefit_ms must not be NaN");
    }

    const bool preview_mode = (eff_opts.preview_mode != 0);
    if (eff_opts.roi.width < 0 || eff_opts.roi.height < 0 ||
        ((eff_opts.roi.width == 0) != (eff_opts.roi.height == 0))) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT, "Invalid ROI dimensions");
    }
    const bool has_roi = (eff_opts.roi.width > 0 && eff_opts.roi.height > 0);
    if (preview_mode && has_roi) {
        return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                         "ROI cannot be combined with preview_mode");
    }

    if (has_roi) {
        if (eff_opts.roi.x < 0 || eff_opts.roi.y < 0 ||
            static_cast<int64_t>(eff_opts.roi.x) + static_cast<int64_t>(eff_opts.roi.width) >
                static_cast<int64_t>(input->width) ||
            static_cast<int64_t>(eff_opts.roi.y) + static_cast<int64_t>(eff_opts.roi.height) >
                static_cast<int64_t>(input->height)) {
            return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                             "ROI rectangle exceeds input image bounds");
        }
        const bool matches_roi =
            (output->width == eff_opts.roi.width && output->height == eff_opts.roi.height);
        const bool matches_full =
            (output->width == input->width && output->height == input->height);
        if (!matches_roi && !matches_full) {
            return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                             "ROI output dimensions must match either ROI or full input dimensions");
        }
    } else if (!preview_mode) {
        if (output->width != input->width || output->height != input->height) {
            return set_error(ctx, PF_STATUS_INVALID_ARGUMENT,
                             "Full-mode output dimensions must match input dimensions");
        }
    }

    const int32_t tile_size =
        (eff_opts.tile_size < 0) ? ctx->default_tile_size : eff_opts.tile_size;
    const bool enable_fusion =
        (eff_opts.enable_fusion < 0) ? ctx->default_enable_fusion : (eff_opts.enable_fusion != 0);
    const pf_execution_mode_t effective_mode =
        (eff_opts.execution_mode != PF_EXECUTION_MODE_AUTO)
            ? eff_opts.execution_mode
            : ctx->default_execution_mode;
    const float effective_min_benefit_ms =
        (eff_opts.hybrid_min_benefit_ms != 0.0f)
            ? eff_opts.hybrid_min_benefit_ms
            : ctx->default_hybrid_min_benefit_ms;

    try {
        if ((effective_mode == PF_EXECUTION_MODE_GPU ||
             effective_mode == PF_EXECUTION_MODE_HYBRID) &&
            ctx->requested_backend == PF_BACKEND_AUTO &&
            !ctx->gpu_backend &&
            !ctx->gpu_probe_attempted) {
            ctx->gpu_probe_attempted = true;
            std::string unused_gpu_err;
            ctx->gpu_backend = try_auto_gpu_backend(unused_gpu_err);
        }

        if (effective_mode == PF_EXECUTION_MODE_GPU &&
            (!ctx->gpu_backend || !ctx->gpu_backend->is_available())) {
            return set_error(ctx, PF_STATUS_BACKEND_UNAVAILABLE,
                             "PF_EXECUTION_MODE_GPU requested but no GPU backend is available");
        }

        if (!report_progress(ctx, 0.0f, "start")) {
            return PF_STATUS_CANCELLED;
        }

        // Preserve incremental DAG cache if input dims, format, color space, and pixels match.
        const PixelFingerprint input_hash = hash_input_pixels(
            static_cast<const uint8_t*>(input->data),
            input->width,
            input->height,
            min_in_row_bytes,
            in_stride);

        const bool input_matches =
            ctx->has_cached_input &&
            ctx->cached_source != nullptr &&
            ctx->cached_input_w == input->width &&
            ctx->cached_input_h == input->height &&
            ctx->cached_input_fmt == input->format &&
            ctx->cached_input_cs == input->color_space &&
            ctx->cached_input_hash == input_hash;

        if (!input_matches) {
            ImagePtr working_src = ctx->host_pool.acquire(input->width, input->height, 4, true);
            unpack_to_rgba32f(*input, in_stride, *working_src);
            if (in_cs != ColorSpace::LinearSRGB) {
                ImagePtr converted = ColorManager::convert_color_space(
                    *working_src, in_cs, ColorSpace::LinearSRGB);
                if (!converted || !converted->has_host_memory()) {
                    return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                                     "Failed to convert input image to LinearSRGB");
                }
                copy_rgba32f_subrect(*converted, 0, 0, input->width, input->height, *working_src);
            }

            ctx->cached_source = working_src;
            ctx->cached_input_w = input->width;
            ctx->cached_input_h = input->height;
            ctx->cached_input_fmt = input->format;
            ctx->cached_input_cs = input->color_space;
            ctx->cached_input_hash = input_hash;
            ctx->has_cached_input = true;
            ctx->session->set_full_source(ctx->cached_source);
        } else if (ctx->session->full_source() != ctx->cached_source) {
            ctx->session->set_full_source(ctx->cached_source);
        }

        ctx->session_meta.source_width = input->width;
        ctx->session_meta.source_height = input->height;

        if (!report_progress(ctx, 0.25f, "prepare_input")) {
            return PF_STATUS_CANCELLED;
        }

        const ExecutionMode cpp_mode = to_cpp_execution_mode(effective_mode);
        ComputeBackend* gpu_ptr =
            (ctx->gpu_backend && ctx->gpu_backend->is_available())
                ? ctx->gpu_backend.get()
                : nullptr;

        ExecutionStats exec_stats;
        ConstImagePtr rendered;
        if (preview_mode) {
            rendered = ctx->session->render_preview_with_mode(
                output->width, output->height,
                *ctx->cpu_backend, gpu_ptr, ctx->host_pool,
                tile_size, cpp_mode, effective_min_benefit_ms,
                true, &exec_stats, enable_fusion);
        } else if (has_roi) {
            const Rect roi_rect{
                eff_opts.roi.x, eff_opts.roi.y, eff_opts.roi.width, eff_opts.roi.height};
            rendered = ctx->session->render_roi_with_mode(
                roi_rect, *ctx->cpu_backend, gpu_ptr, ctx->host_pool,
                tile_size, cpp_mode, effective_min_benefit_ms,
                true, &exec_stats, enable_fusion);
        } else {
            rendered = ctx->session->render_export_with_mode(
                *ctx->cpu_backend, gpu_ptr, ctx->host_pool,
                tile_size, cpp_mode, effective_min_benefit_ms,
                true, &exec_stats, enable_fusion);
        }

        if (!rendered || !rendered->has_host_memory()) {
            return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                             "Session execution returned empty or non-host image");
        }

        if (!report_progress(ctx, 0.75f, "convert_output")) {
            return PF_STATUS_CANCELLED;
        }

        const int32_t copy_x0 = has_roi ? eff_opts.roi.x : 0;
        const int32_t copy_y0 = has_roi ? eff_opts.roi.y : 0;
        const int32_t copy_w = has_roi ? eff_opts.roi.width : rendered->width();
        const int32_t copy_h = has_roi ? eff_opts.roi.height : rendered->height();
        const bool dst_is_full_canvas =
            has_roi && (output->width == input->width && output->height == input->height);
        const int32_t dst_x0 = dst_is_full_canvas ? eff_opts.roi.x : 0;
        const int32_t dst_y0 = dst_is_full_canvas ? eff_opts.roi.y : 0;

        if (out_cs == ColorSpace::LinearSRGB) {
            pack_from_rgba32f(*rendered, copy_x0, copy_y0, copy_w, copy_h,
                              *output, out_stride, dst_x0, dst_y0);
        } else {
            ConstImagePtr linear_region = rendered;
            int32_t region_x0 = copy_x0;
            int32_t region_y0 = copy_y0;
            if (has_roi) {
                ImagePtr roi_tmp = ctx->host_pool.acquire(copy_w, copy_h, 4, true);
                copy_rgba32f_subrect(*rendered, copy_x0, copy_y0, copy_w, copy_h, *roi_tmp);
                linear_region = roi_tmp;
                region_x0 = 0;
                region_y0 = 0;
            }
            ImagePtr converted_out = ColorManager::convert_color_space(
                *linear_region, ColorSpace::LinearSRGB, out_cs);
            if (!converted_out || !converted_out->has_host_memory()) {
                return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                                 "Failed to convert rendered output to target color space");
            }
            pack_from_rgba32f(*converted_out, region_x0, region_y0, copy_w, copy_h,
                              *output, out_stride, dst_x0, dst_y0);
        }

        if (!report_progress(ctx, 1.0f, "complete")) {
            return PF_STATUS_CANCELLED;
        }

        ctx->last_stats.total_ms = exec_stats.total_ms;
        ctx->last_stats.nodes_total = exec_stats.nodes_total;
        ctx->last_stats.nodes_executed = exec_stats.nodes_executed;
        ctx->last_stats.nodes_cached = exec_stats.nodes_cached;
        ctx->last_stats.nodes_bypassed = exec_stats.nodes_bypassed;
        ctx->last_stats.fused_passes = exec_stats.fused_passes;
        ctx->last_stats.nodes_fused = exec_stats.nodes_fused;

        pf_hybrid_stats_init(&ctx->last_hybrid_stats);
        ctx->last_hybrid_stats.requested_mode =
            from_cpp_execution_mode(exec_stats.hybrid.requested_mode);
        ctx->last_hybrid_stats.effective_mode =
            from_cpp_execution_mode(exec_stats.hybrid.effective_mode);
        ctx->last_hybrid_stats.used_fallback = exec_stats.hybrid.used_fallback ? 1 : 0;
        ctx->last_hybrid_stats.total_tiles = exec_stats.hybrid.total_tiles;
        ctx->last_hybrid_stats.cpu_tiles = exec_stats.hybrid.cpu_tiles;
        ctx->last_hybrid_stats.gpu_tiles = exec_stats.hybrid.gpu_tiles;
        ctx->last_hybrid_stats.work_queue_pops = exec_stats.hybrid.work_queue_pops;
        ctx->last_hybrid_stats.predicted_single_ms = exec_stats.hybrid.predicted_single_ms;
        ctx->last_hybrid_stats.predicted_hybrid_ms = exec_stats.hybrid.predicted_hybrid_ms;
        ctx->last_hybrid_stats.predicted_benefit_ms = exec_stats.hybrid.predicted_benefit_ms;
        ctx->last_hybrid_stats.threshold_ms = exec_stats.hybrid.threshold_ms;
        ctx->last_hybrid_stats.cpu_worker_ms = exec_stats.hybrid.cpu_worker_ms;
        ctx->last_hybrid_stats.gpu_worker_ms = exec_stats.hybrid.gpu_worker_ms;
        ctx->last_hybrid_stats.coord_sync_ms = exec_stats.hybrid.coord_sync_ms;
        if (!exec_stats.hybrid.fallback_reason.empty()) {
            const size_t max_copy = sizeof(ctx->last_hybrid_stats.fallback_reason) - 1u;
            const size_t copy_len =
                std::min(max_copy, exec_stats.hybrid.fallback_reason.size());
            std::memcpy(ctx->last_hybrid_stats.fallback_reason,
                        exec_stats.hybrid.fallback_reason.data(),
                        copy_len);
            ctx->last_hybrid_stats.fallback_reason[copy_len] = '\0';
        }

        std::ostringstream log_oss;
        log_oss << "Processed " << input->width << "x" << input->height
                << " -> " << output->width << "x" << output->height
                << " [mode=" << (preview_mode ? "preview" : (has_roi ? "roi" : "full"))
                << ", exec=" << pf_execution_mode_name(ctx->last_hybrid_stats.effective_mode)
                << ", cached_input=" << (input_matches ? "hit" : "miss")
                << ", executed=" << exec_stats.nodes_executed
                << ", cached_nodes=" << exec_stats.nodes_cached
                << ", ms=" << exec_stats.total_ms << "]";
        log_ctx(ctx, PF_LOG_DEBUG, log_oss.str());

        return set_ok(ctx);
    } catch (const std::bad_alloc&) {
        return set_error(ctx, PF_STATUS_OUT_OF_MEMORY, "Out of memory during pf_context_process");
    } catch (const std::exception& e) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR,
                         std::string("Processing error: ") + e.what());
    } catch (...) {
        return set_error(ctx, PF_STATUS_INTERNAL_ERROR, "Unknown error during pf_context_process");
    }
}

PF_API pf_status_t pf_context_last_stats(const pf_context_t* ctx, pf_process_stats_t* out_stats) {
    if (ctx == nullptr || out_stats == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    *out_stats = ctx->last_stats;
    return PF_STATUS_OK;
}

PF_API pf_status_t pf_context_last_hybrid_stats(const pf_context_t* ctx,
                                                pf_hybrid_stats_t* out_stats) {
    if (ctx == nullptr || out_stats == nullptr) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (out_stats->struct_size != 0u &&
        out_stats->struct_size != sizeof(pf_hybrid_stats_t)) {
        return PF_STATUS_INVALID_ARGUMENT;
    }
    if (out_stats->struct_size == 0u) {
        pf_hybrid_stats_init(out_stats);
    }
    *out_stats = ctx->last_hybrid_stats;
    out_stats->struct_size = static_cast<uint32_t>(sizeof(*out_stats));
    return PF_STATUS_OK;
}

}  // extern "C"
