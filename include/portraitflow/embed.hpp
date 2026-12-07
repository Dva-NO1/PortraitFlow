#ifndef PORTRAITFLOW_EMBED_HPP
#define PORTRAITFLOW_EMBED_HPP

#include "portraitflow/c_api.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace portraitflow {
namespace embed {

enum class Status : int {
    Ok = PF_STATUS_OK,
    InvalidArgument = PF_STATUS_INVALID_ARGUMENT,
    OutOfMemory = PF_STATUS_OUT_OF_MEMORY,
    NotFound = PF_STATUS_NOT_FOUND,
    InvalidState = PF_STATUS_INVALID_STATE,
    ParseError = PF_STATUS_PARSE_ERROR,
    IoError = PF_STATUS_IO_ERROR,
    BackendUnavailable = PF_STATUS_BACKEND_UNAVAILABLE,
    Cancelled = PF_STATUS_CANCELLED,
    InternalError = PF_STATUS_INTERNAL_ERROR
};

inline Status from_c_status(pf_status_t s) noexcept {
    return static_cast<Status>(static_cast<int>(s));
}

inline pf_status_t to_c_status(Status s) noexcept {
    return static_cast<pf_status_t>(static_cast<int>(s));
}

inline const char* status_name(Status s) noexcept {
    return pf_status_name(to_c_status(s));
}

inline std::string version_string() {
    const char* s = pf_version_string();
    return s ? std::string(s) : std::string();
}

inline void version_numbers(int& major, int& minor, int& patch) noexcept {
    pf_version_numbers(&major, &minor, &patch);
}

inline uint32_t abi_version() noexcept {
    return pf_abi_version();
}

enum class LogLevel : int {
    Trace = PF_LOG_TRACE,
    Debug = PF_LOG_DEBUG,
    Info = PF_LOG_INFO,
    Warn = PF_LOG_WARN,
    Error = PF_LOG_ERROR
};

enum class BackendKind : int {
    Auto = PF_BACKEND_AUTO,
    Cpu = PF_BACKEND_CPU,
    OpenCL = PF_BACKEND_OPENCL,
    Vulkan = PF_BACKEND_VULKAN
};

enum class ExecutionMode : int {
    Auto = PF_EXECUTION_MODE_AUTO,
    Cpu = PF_EXECUTION_MODE_CPU,
    Gpu = PF_EXECUTION_MODE_GPU,
    Hybrid = PF_EXECUTION_MODE_HYBRID
};

inline const char* execution_mode_name(ExecutionMode mode) noexcept {
    return pf_execution_mode_name(static_cast<pf_execution_mode_t>(static_cast<int>(mode)));
}

enum class PresetKind : int {
    P15Texture = PF_PRESET_P15_TEXTURE,
    P2Portrait = PF_PRESET_P2_PORTRAIT
};

enum class PixelFormat : int {
    Rgba8Unorm = PF_PIXEL_FORMAT_RGBA8_UNORM,
    Rgb8Unorm = PF_PIXEL_FORMAT_RGB8_UNORM,
    Bgra8Unorm = PF_PIXEL_FORMAT_BGRA8_UNORM,
    Rgba32F = PF_PIXEL_FORMAT_RGBA32F
};

enum class ColorSpace : int {
    LinearSrgb = PF_COLOR_SPACE_LINEAR_SRGB,
    Srgb = PF_COLOR_SPACE_SRGB,
    DisplayP3 = PF_COLOR_SPACE_DISPLAY_P3
};

class Error : public std::runtime_error {
public:
    Error(Status status, const std::string& message)
        : std::runtime_error(message), status_(status) {}

    Status status() const noexcept { return status_; }

private:
    Status status_;
};

struct Rect {
    int32_t x = 0;
    int32_t y = 0;
    int32_t width = 0;
    int32_t height = 0;

    pf_rect_t to_c() const noexcept {
        pf_rect_t r;
        r.x = x;
        r.y = y;
        r.width = width;
        r.height = height;
        return r;
    }
};

struct ImageView {
    const void* data = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    size_t stride_bytes = 0;
    PixelFormat format = PixelFormat::Rgba8Unorm;
    ColorSpace color_space = ColorSpace::Srgb;

    pf_image_view_t to_c() const noexcept {
        pf_image_view_t v;
        v.data = data;
        v.width = width;
        v.height = height;
        v.stride_bytes = stride_bytes;
        v.format = static_cast<pf_pixel_format_t>(static_cast<int>(format));
        v.color_space = static_cast<pf_color_space_t>(static_cast<int>(color_space));
        return v;
    }
};

struct ImageMutView {
    void* data = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    size_t stride_bytes = 0;
    PixelFormat format = PixelFormat::Rgba8Unorm;
    ColorSpace color_space = ColorSpace::Srgb;

    pf_image_mut_view_t to_c() const noexcept {
        pf_image_mut_view_t v;
        v.data = data;
        v.width = width;
        v.height = height;
        v.stride_bytes = stride_bytes;
        v.format = static_cast<pf_pixel_format_t>(static_cast<int>(format));
        v.color_space = static_cast<pf_color_space_t>(static_cast<int>(color_space));
        return v;
    }
};

struct ProcessOptions {
    bool preview_mode = false;
    Rect roi{};
    int32_t tile_size = -1;
    int enable_fusion = -1;
    ExecutionMode execution_mode = ExecutionMode::Auto;
    float hybrid_min_benefit_ms = 0.0f;

    pf_process_options_t to_c() const noexcept {
        pf_process_options_t opts;
        pf_process_options_init(&opts);
        opts.preview_mode = preview_mode ? 1 : 0;
        opts.roi = roi.to_c();
        opts.tile_size = tile_size;
        opts.enable_fusion = enable_fusion;
        opts.execution_mode = static_cast<pf_execution_mode_t>(static_cast<int>(execution_mode));
        opts.hybrid_min_benefit_ms = hybrid_min_benefit_ms;
        return opts;
    }
};

struct ProcessStats {
    double total_ms = 0.0;
    uint32_t nodes_total = 0;
    uint32_t nodes_executed = 0;
    uint32_t nodes_cached = 0;
    uint32_t nodes_bypassed = 0;
    uint32_t fused_passes = 0;
    uint32_t nodes_fused = 0;
};

struct HybridStats {
    ExecutionMode requested_mode = ExecutionMode::Auto;
    ExecutionMode effective_mode = ExecutionMode::Auto;
    bool used_fallback = false;
    uint32_t total_tiles = 0;
    uint32_t cpu_tiles = 0;
    uint32_t gpu_tiles = 0;
    uint32_t work_queue_pops = 0;
    double predicted_single_ms = 0.0;
    double predicted_hybrid_ms = 0.0;
    double predicted_benefit_ms = 0.0;
    double threshold_ms = 0.0;
    double cpu_worker_ms = 0.0;
    double gpu_worker_ms = 0.0;
    double coord_sync_ms = 0.0;
    std::string fallback_reason;
};

struct ContextOptions {
    BackendKind backend = BackendKind::Auto;
    uint32_t cpu_threads = 0;
    int32_t tile_size = 256;
    bool enable_fusion = false;
    pf_allocator_t allocator{nullptr, nullptr, nullptr};
    std::function<void(LogLevel, const char*)> log_callback;
    std::function<bool(float, const char*)> progress_callback;
    ExecutionMode execution_mode = ExecutionMode::Auto;
    float hybrid_min_benefit_ms = 0.0f;
};

/**
 * RAII wrapper around `pf_context_t`.
 * Move-only; distinct `Context` instances may execute concurrently on separate
 * threads, while a single `Context` must not be shared without external locking.
 */
class Context {
public:
    explicit Context(const ContextOptions& opts = ContextOptions{}) {
        std::string err;
        const Status st = create(opts, *this, &err);
        if (st != Status::Ok) {
            throw Error(st, err);
        }
    }

    explicit Context(std::nullptr_t) noexcept {}

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    Context(Context&& other) noexcept
        : ctx_(other.ctx_), callbacks_(std::move(other.callbacks_)) {
        other.ctx_ = nullptr;
    }

    Context& operator=(Context&& other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = other.ctx_;
            callbacks_ = std::move(other.callbacks_);
            other.ctx_ = nullptr;
        }
        return *this;
    }

    ~Context() noexcept { reset(); }

    static Status create(const ContextOptions& opts,
                         Context& out_ctx,
                         std::string* out_error = nullptr) noexcept {
        try {
            auto cb_state = std::make_unique<CallbackState>();
            cb_state->log_cb = opts.log_callback;
            cb_state->progress_cb = opts.progress_callback;

            pf_context_options_t c_opts;
            pf_context_options_init(&c_opts);
            c_opts.backend = static_cast<pf_backend_kind_t>(static_cast<int>(opts.backend));
            c_opts.cpu_threads = opts.cpu_threads;
            c_opts.tile_size = opts.tile_size;
            c_opts.enable_fusion = opts.enable_fusion ? 1 : 0;
            c_opts.allocator = opts.allocator;
            c_opts.execution_mode =
                static_cast<pf_execution_mode_t>(static_cast<int>(opts.execution_mode));
            c_opts.hybrid_min_benefit_ms = opts.hybrid_min_benefit_ms;

            std::string captured_err;
            cb_state->creation_error = &captured_err;
            if (cb_state->log_cb) {
                c_opts.log_fn = &CallbackState::log_trampoline;
                c_opts.log_user_data = cb_state.get();
            } else {
                c_opts.log_fn = &CallbackState::capture_error_trampoline;
                c_opts.log_user_data = cb_state.get();
            }
            if (cb_state->progress_cb) {
                c_opts.progress_fn = &CallbackState::progress_trampoline;
                c_opts.progress_user_data = cb_state.get();
            }

            pf_context_t* raw = nullptr;
            const pf_status_t st = pf_context_create(&c_opts, &raw);
            cb_state->creation_error = nullptr;
            if (st != PF_STATUS_OK || raw == nullptr) {
                const Status cpp_st = from_c_status(st);
                if (out_error) {
                    *out_error = captured_err.empty()
                                     ? std::string("pf_context_create failed: ") + pf_status_name(st)
                                     : captured_err;
                }
                return cpp_st;
            }

            out_ctx.reset();
            out_ctx.ctx_ = raw;
            out_ctx.callbacks_ = std::move(cb_state);
            return Status::Ok;
        } catch (const std::bad_alloc&) {
            if (out_error) {
                *out_error = "Out of memory creating PortraitFlow context";
            }
            return Status::OutOfMemory;
        } catch (const std::exception& e) {
            if (out_error) {
                *out_error = e.what();
            }
            return Status::InternalError;
        } catch (...) {
            if (out_error) {
                *out_error = "Unknown error creating PortraitFlow context";
            }
            return Status::InternalError;
        }
    }

    void reset() noexcept {
        if (ctx_ != nullptr) {
            pf_context_destroy(ctx_);
            ctx_ = nullptr;
        }
        callbacks_.reset();
    }

    pf_context_t* handle() noexcept { return ctx_; }
    const pf_context_t* handle() const noexcept { return ctx_; }
    explicit operator bool() const noexcept { return ctx_ != nullptr; }

    BackendKind active_backend() const noexcept {
        return static_cast<BackendKind>(static_cast<int>(pf_context_active_backend(ctx_)));
    }

    std::string backend_info() const {
        const char* info = pf_context_backend_info(ctx_);
        return info ? std::string(info) : std::string();
    }

    Status last_status() const noexcept {
        return from_c_status(pf_context_last_status(ctx_));
    }

    std::string last_error() const {
        const char* err = pf_context_last_error(ctx_);
        return err ? std::string(err) : std::string();
    }

    ProcessStats last_stats() const noexcept {
        pf_process_stats_t raw{};
        ProcessStats out{};
        if (pf_context_last_stats(ctx_, &raw) == PF_STATUS_OK) {
            out.total_ms = raw.total_ms;
            out.nodes_total = raw.nodes_total;
            out.nodes_executed = raw.nodes_executed;
            out.nodes_cached = raw.nodes_cached;
            out.nodes_bypassed = raw.nodes_bypassed;
            out.fused_passes = raw.fused_passes;
            out.nodes_fused = raw.nodes_fused;
        }
        return out;
    }

    HybridStats last_hybrid_stats() const {
        pf_hybrid_stats_t raw;
        pf_hybrid_stats_init(&raw);
        HybridStats out{};
        if (pf_context_last_hybrid_stats(ctx_, &raw) == PF_STATUS_OK) {
            out.requested_mode = static_cast<ExecutionMode>(static_cast<int>(raw.requested_mode));
            out.effective_mode = static_cast<ExecutionMode>(static_cast<int>(raw.effective_mode));
            out.used_fallback = (raw.used_fallback != 0);
            out.total_tiles = raw.total_tiles;
            out.cpu_tiles = raw.cpu_tiles;
            out.gpu_tiles = raw.gpu_tiles;
            out.work_queue_pops = raw.work_queue_pops;
            out.predicted_single_ms = raw.predicted_single_ms;
            out.predicted_hybrid_ms = raw.predicted_hybrid_ms;
            out.predicted_benefit_ms = raw.predicted_benefit_ms;
            out.threshold_ms = raw.threshold_ms;
            out.cpu_worker_ms = raw.cpu_worker_ms;
            out.gpu_worker_ms = raw.gpu_worker_ms;
            out.coord_sync_ms = raw.coord_sync_ms;
            raw.fallback_reason[sizeof(raw.fallback_reason) - 1] = '\0';
            out.fallback_reason = raw.fallback_reason;
        }
        return out;
    }

    void set_progress_callback(std::function<bool(float, const char*)> cb) {
        ensure_open();
        if (!callbacks_) {
            callbacks_ = std::make_unique<CallbackState>();
        }
        callbacks_->progress_cb = std::move(cb);
        const pf_status_t st = callbacks_->progress_cb
                                   ? pf_context_set_progress_callback(
                                         ctx_, &CallbackState::progress_trampoline, callbacks_.get())
                                   : pf_context_set_progress_callback(ctx_, nullptr, nullptr);
        check_status(st);
    }

    void load_session_json(const std::string& json_utf8) {
        ensure_open();
        check_status(pf_context_load_session_json(
            ctx_, json_utf8.c_str(), json_utf8.size()));
    }

    void load_session_file(const std::string& path_utf8) {
        ensure_open();
        check_status(pf_context_load_session_file(ctx_, path_utf8.c_str()));
    }

    void load_preset_graph(PresetKind preset,
                           size_t effect_count,
                           bool shared_basis = true,
                           bool with_face_analysis = false) {
        ensure_open();
        check_status(pf_context_load_preset_graph(
            ctx_,
            static_cast<pf_preset_kind_t>(static_cast<int>(preset)),
            effect_count,
            shared_basis ? 1 : 0,
            with_face_analysis ? 1 : 0));
    }

    void save_session_json(const std::string& path_utf8) {
        ensure_open();
        check_status(pf_context_save_session_json(ctx_, path_utf8.c_str()));
    }

    std::string serialize_session_json() {
        ensure_open();
        size_t req = 0;
        check_status(pf_context_serialize_session_json(ctx_, nullptr, 0, &req));
        if (req <= 1) {
            return std::string();
        }
        std::string buf(req, '\0');
        size_t written = req;
        check_status(pf_context_serialize_session_json(ctx_, &buf[0], buf.size(), &written));
        while (!buf.empty() && buf.back() == '\0') {
            buf.pop_back();
        }
        return buf;
    }

    size_t effect_count() const noexcept {
        return pf_context_effect_count(ctx_);
    }

    std::string effect_name(size_t index) const {
        const char* name = pf_context_effect_name(ctx_, index);
        return name ? std::string(name) : std::string();
    }

    void set_param_float(const std::string& effect_name,
                         const std::string& param_key,
                         float value) {
        ensure_open();
        check_status(pf_context_set_param_float(
            ctx_, effect_name.c_str(), 0, param_key.c_str(), value));
    }

    void set_param_float(size_t effect_index,
                         const std::string& param_key,
                         float value) {
        ensure_open();
        check_status(pf_context_set_param_float(
            ctx_, nullptr, effect_index, param_key.c_str(), value));
    }

    void set_param_int(const std::string& effect_name,
                       const std::string& param_key,
                       int32_t value) {
        ensure_open();
        check_status(pf_context_set_param_int(
            ctx_, effect_name.c_str(), 0, param_key.c_str(), value));
    }

    void set_param_int(size_t effect_index,
                       const std::string& param_key,
                       int32_t value) {
        ensure_open();
        check_status(pf_context_set_param_int(
            ctx_, nullptr, effect_index, param_key.c_str(), value));
    }

    void set_param_bool(const std::string& effect_name,
                        const std::string& param_key,
                        bool value) {
        ensure_open();
        check_status(pf_context_set_param_bool(
            ctx_, effect_name.c_str(), 0, param_key.c_str(), value ? 1 : 0));
    }

    void set_param_bool(size_t effect_index,
                        const std::string& param_key,
                        bool value) {
        ensure_open();
        check_status(pf_context_set_param_bool(
            ctx_, nullptr, effect_index, param_key.c_str(), value ? 1 : 0));
    }

    void set_param_string(const std::string& effect_name,
                          const std::string& param_key,
                          const std::string& value) {
        ensure_open();
        check_status(pf_context_set_param_string(
            ctx_, effect_name.c_str(), 0, param_key.c_str(), value.c_str()));
    }

    void set_param_string(size_t effect_index,
                          const std::string& param_key,
                          const std::string& value) {
        ensure_open();
        check_status(pf_context_set_param_string(
            ctx_, nullptr, effect_index, param_key.c_str(), value.c_str()));
    }

    void set_param(const std::string& effect_name, const std::string& param_key, float value) {
        set_param_float(effect_name, param_key, value);
    }

    void set_param(size_t effect_index, const std::string& param_key, float value) {
        set_param_float(effect_index, param_key, value);
    }

    void set_param(const std::string& effect_name, const std::string& param_key, int32_t value) {
        set_param_int(effect_name, param_key, value);
    }

    void set_param(size_t effect_index, const std::string& param_key, int32_t value) {
        set_param_int(effect_index, param_key, value);
    }

    template <typename BoolT, std::enable_if_t<std::is_same_v<BoolT, bool>, int> = 0>
    void set_param(const std::string& effect_name, const std::string& param_key, BoolT value) {
        set_param_bool(effect_name, param_key, value);
    }

    template <typename BoolT, std::enable_if_t<std::is_same_v<BoolT, bool>, int> = 0>
    void set_param(size_t effect_index, const std::string& param_key, BoolT value) {
        set_param_bool(effect_index, param_key, value);
    }

    void set_param(const std::string& effect_name,
                   const std::string& param_key,
                   const std::string& value) {
        set_param_string(effect_name, param_key, value);
    }

    void set_param(size_t effect_index,
                   const std::string& param_key,
                   const std::string& value) {
        set_param_string(effect_index, param_key, value);
    }

    void set_effect_enabled(const std::string& effect_name, bool enabled) {
        ensure_open();
        check_status(pf_context_set_effect_enabled(
            ctx_, effect_name.c_str(), 0, enabled ? 1 : 0));
    }

    void set_effect_enabled(size_t effect_index, bool enabled) {
        ensure_open();
        check_status(pf_context_set_effect_enabled(
            ctx_, nullptr, effect_index, enabled ? 1 : 0));
    }

    void process(const ImageView& input,
                 const ImageMutView& output,
                 const ProcessOptions& opts = ProcessOptions{}) {
        ensure_open();
        const Status st = try_process(input, output, opts);
        if (st != Status::Ok) {
            throw Error(st, build_error_message(to_c_status(st)));
        }
    }

    Status try_process(const ImageView& input,
                       const ImageMutView& output,
                       const ProcessOptions& opts = ProcessOptions{}) noexcept {
        if (ctx_ == nullptr) {
            return Status::InvalidState;
        }
        const pf_image_view_t c_in = input.to_c();
        const pf_image_mut_view_t c_out = output.to_c();
        const pf_process_options_t c_opts = opts.to_c();
        return from_c_status(pf_context_process(ctx_, &c_in, &c_out, &c_opts));
    }

private:
    struct CallbackState {
        std::function<void(LogLevel, const char*)> log_cb;
        std::function<bool(float, const char*)> progress_cb;
        std::string* creation_error = nullptr;

        static void log_trampoline(void* user_data, pf_log_level_t level, const char* message) {
            auto* self = static_cast<CallbackState*>(user_data);
            if (!self) {
                return;
            }
            if (self->creation_error && level == PF_LOG_ERROR && message) {
                *self->creation_error = message;
            }
            if (self->log_cb) {
                try {
                    self->log_cb(static_cast<LogLevel>(static_cast<int>(level)),
                                 message ? message : "");
                } catch (...) {
                }
            }
        }

        static void capture_error_trampoline(void* user_data,
                                             pf_log_level_t level,
                                             const char* message) {
            auto* self = static_cast<CallbackState*>(user_data);
            if (self && self->creation_error && level == PF_LOG_ERROR && message) {
                *self->creation_error = message;
            }
        }

        static int progress_trampoline(void* user_data, float progress_0_1, const char* stage) {
            auto* self = static_cast<CallbackState*>(user_data);
            if (!self || !self->progress_cb) {
                return 0;
            }
            try {
                return self->progress_cb(progress_0_1, stage ? stage : "") ? 1 : 0;
            } catch (...) {
                return 1;
            }
        }
    };

    void ensure_open() const {
        if (ctx_ == nullptr) {
            throw Error(Status::InvalidState, "PortraitFlow Context is null or destroyed");
        }
    }

    std::string build_error_message(pf_status_t st) const {
        const char* detail = pf_context_last_error(ctx_);
        if (detail != nullptr && detail[0] != '\0') {
            return std::string(detail);
        }
        return std::string("PortraitFlow error: ") + pf_status_name(st);
    }

    void check_status(pf_status_t st) const {
        if (st != PF_STATUS_OK) {
            throw Error(from_c_status(st), build_error_message(st));
        }
    }

    pf_context_t* ctx_ = nullptr;
    std::unique_ptr<CallbackState> callbacks_;
};

}  // namespace embed
}  // namespace portraitflow

#endif /* PORTRAITFLOW_EMBED_HPP */
