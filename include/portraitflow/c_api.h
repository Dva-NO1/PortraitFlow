#ifndef PORTRAITFLOW_C_API_H
#define PORTRAITFLOW_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "portraitflow/export.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * PortraitFlow Embeddable C11 ABI (v1.1.0)
 *
 * Thread-Safety & Lifetime Contract:
 *  - Global read-only queries (`pf_version_string`, `pf_version_numbers`,
 *    `pf_abi_version`, `pf_status_name`) and option initializers are reentrant
 *    and safe to call concurrently from any thread.
 *  - Each `pf_context_t` instance owns its own backend, host buffer pool,
 *    graph/session, source cache, and error state with ZERO shared mutable
 *    global state.
 *  - Distinct `pf_context_t*` handles are safe to create, configure, execute,
 *    and destroy concurrently on separate threads without external locking.
 *  - A single `pf_context_t*` handle MUST NOT be accessed concurrently from
 *    multiple threads without external synchronization.
 *  - Returned `const char*` strings from `pf_context_*` remain valid until the
 *    next mutating call on that same context or `pf_context_destroy(ctx)`.
 */

/* === Versioning === */

PF_API const char* pf_version_string(void);
PF_API void pf_version_numbers(int* major, int* minor, int* patch);
PF_API uint32_t pf_abi_version(void);

/* === Status & Error Reporting === */

typedef enum pf_status_t {
    PF_STATUS_OK = 0,
    PF_STATUS_INVALID_ARGUMENT = 1,
    PF_STATUS_OUT_OF_MEMORY = 2,
    PF_STATUS_NOT_FOUND = 3,
    PF_STATUS_INVALID_STATE = 4,
    PF_STATUS_PARSE_ERROR = 5,
    PF_STATUS_IO_ERROR = 6,
    PF_STATUS_BACKEND_UNAVAILABLE = 7,
    PF_STATUS_CANCELLED = 8,
    PF_STATUS_INTERNAL_ERROR = 9
} pf_status_t;

typedef struct pf_context_t pf_context_t;

PF_API const char* pf_status_name(pf_status_t status);
PF_API const char* pf_context_last_error(const pf_context_t* ctx);
PF_API pf_status_t pf_context_last_status(const pf_context_t* ctx);

/* === Host Injection Hooks & Context Configuration === */

typedef enum pf_log_level_t {
    PF_LOG_TRACE = 0,
    PF_LOG_DEBUG = 1,
    PF_LOG_INFO = 2,
    PF_LOG_WARN = 3,
    PF_LOG_ERROR = 4
} pf_log_level_t;

typedef enum pf_backend_kind_t {
    PF_BACKEND_AUTO = 0,
    PF_BACKEND_CPU = 1,
    PF_BACKEND_OPENCL = 2,
    PF_BACKEND_VULKAN = 3
} pf_backend_kind_t;

typedef enum pf_execution_mode_t {
    PF_EXECUTION_MODE_AUTO = 0,
    PF_EXECUTION_MODE_CPU = 1,
    PF_EXECUTION_MODE_GPU = 2,
    PF_EXECUTION_MODE_HYBRID = 3
} pf_execution_mode_t;

PF_API const char* pf_execution_mode_name(pf_execution_mode_t mode);

/**
 * Custom aligned host memory allocator hook.
 * Every non-null pointer returned by `alloc(user_data, size, alignment)` will be
 * released via `free(user_data, ptr, size, alignment)` with exact matching
 * `size` and `alignment`. Returning NULL signals out-of-memory.
 * Leave `alloc` and `free` both NULL to use the built-in aligned allocator.
 */
typedef void* (*pf_alloc_fn)(void* user_data, size_t size, size_t alignment);
typedef void (*pf_free_fn)(void* user_data, void* ptr, size_t size, size_t alignment);

typedef struct pf_allocator_t {
    pf_alloc_fn alloc;
    pf_free_fn free;
    void* user_data;
} pf_allocator_t;

/**
 * Optional host logging callback (safe no-op if NULL).
 * Messages are UTF-8 NUL-terminated and valid only for the duration of the call.
 */
typedef void (*pf_log_fn)(void* user_data, pf_log_level_t level, const char* message);

/**
 * Optional progress / cancellation callback invoked across processing stages.
 * Return 0 to continue, or non-zero to cancel (`PF_STATUS_CANCELLED`).
 */
typedef int (*pf_progress_fn)(void* user_data, float progress_0_1, const char* stage);

typedef struct pf_context_options_t {
    uint32_t struct_size;
    pf_backend_kind_t backend;
    uint32_t cpu_threads;        /* 0 = automatic hardware concurrency */
    int32_t tile_size;           /* 0 = full-frame, > 0 = tile dimension in pixels */
    int enable_fusion;           /* 0 = disabled, non-zero = fuse eligible ops */
    pf_allocator_t allocator;
    pf_log_fn log_fn;
    void* log_user_data;
    pf_progress_fn progress_fn;
    void* progress_user_data;
    pf_execution_mode_t execution_mode; /* 0 = PF_EXECUTION_MODE_AUTO (v1.0.1 default) */
    float hybrid_min_benefit_ms;        /* 0.0f = default (1.5ms), < 0.0f = bypass (0ms), > 0.0f = custom ms */
} pf_context_options_t;

PF_API void pf_context_options_init(pf_context_options_t* opts);

/* === Context Lifecycle & Backend Inspection === */

PF_API pf_status_t pf_context_create(const pf_context_options_t* opts, pf_context_t** out_ctx);
PF_API void pf_context_destroy(pf_context_t* ctx);
PF_API const char* pf_context_backend_info(const pf_context_t* ctx);
PF_API pf_backend_kind_t pf_context_active_backend(const pf_context_t* ctx);
PF_API pf_status_t pf_context_set_progress_callback(pf_context_t* ctx,
                                                    pf_progress_fn fn,
                                                    void* user_data);

/* === Graph / Session Loading, Serialization & Parameter Control === */

typedef enum pf_preset_kind_t {
    PF_PRESET_P15_TEXTURE = 0,
    PF_PRESET_P2_PORTRAIT = 1
} pf_preset_kind_t;

/**
 * Loads a serialized PortraitFlow JSON session from memory.
 * `json_len` is the byte length of `json_utf8`, or 0 if `json_utf8` is NUL-terminated.
 */
PF_API pf_status_t pf_context_load_session_json(pf_context_t* ctx,
                                                const char* json_utf8,
                                                size_t json_len);

PF_API pf_status_t pf_context_load_session_file(pf_context_t* ctx, const char* path_utf8);

PF_API pf_status_t pf_context_load_preset_graph(pf_context_t* ctx,
                                                pf_preset_kind_t preset,
                                                size_t effect_count,
                                                int shared_basis,
                                                int with_face_analysis);

PF_API pf_status_t pf_context_save_session_json(pf_context_t* ctx, const char* path_utf8);

/**
 * Serializes the active session to UTF-8 JSON.
 * `out_required_size` receives the required byte capacity including NUL terminator.
 * Pass `out_buf = NULL, cap = 0, out_required_size != NULL` to query the required size.
 */
PF_API pf_status_t pf_context_serialize_session_json(pf_context_t* ctx,
                                                     char* out_buf,
                                                     size_t cap,
                                                     size_t* out_required_size);

PF_API size_t pf_context_effect_count(const pf_context_t* ctx);
PF_API const char* pf_context_effect_name(const pf_context_t* ctx, size_t index);

/**
 * Parameter & toggle setters resolve the target effect by exact `effect_name_or_null`
 * if non-NULL, otherwise by `effect_index`.
 */
PF_API pf_status_t pf_context_set_param_float(pf_context_t* ctx,
                                              const char* effect_name_or_null,
                                              size_t effect_index,
                                              const char* param_key,
                                              float value);

PF_API pf_status_t pf_context_set_param_int(pf_context_t* ctx,
                                            const char* effect_name_or_null,
                                            size_t effect_index,
                                            const char* param_key,
                                            int32_t value);

PF_API pf_status_t pf_context_set_param_bool(pf_context_t* ctx,
                                             const char* effect_name_or_null,
                                             size_t effect_index,
                                             const char* param_key,
                                             int value);

PF_API pf_status_t pf_context_set_param_string(pf_context_t* ctx,
                                               const char* effect_name_or_null,
                                               size_t effect_index,
                                               const char* param_key,
                                               const char* value);

PF_API pf_status_t pf_context_set_effect_enabled(pf_context_t* ctx,
                                                 const char* effect_name_or_null,
                                                 size_t effect_index,
                                                 int enabled);

/* === Image Buffer Views & Processing === */

typedef enum pf_pixel_format_t {
    PF_PIXEL_FORMAT_RGBA8_UNORM = 0,
    PF_PIXEL_FORMAT_RGB8_UNORM = 1,
    PF_PIXEL_FORMAT_BGRA8_UNORM = 2,
    PF_PIXEL_FORMAT_RGBA32F = 3
} pf_pixel_format_t;

typedef enum pf_color_space_t {
    PF_COLOR_SPACE_LINEAR_SRGB = 0,
    PF_COLOR_SPACE_SRGB = 1,
    PF_COLOR_SPACE_DISPLAY_P3 = 2
} pf_color_space_t;

typedef struct pf_image_view_t {
    const void* data;
    int32_t width;
    int32_t height;
    size_t stride_bytes;         /* 0 = tightly packed (width * bytes_per_pixel) */
    pf_pixel_format_t format;
    pf_color_space_t color_space;
} pf_image_view_t;

typedef struct pf_image_mut_view_t {
    void* data;
    int32_t width;
    int32_t height;
    size_t stride_bytes;         /* 0 = tightly packed (width * bytes_per_pixel) */
    pf_pixel_format_t format;
    pf_color_space_t color_space;
} pf_image_mut_view_t;

typedef struct pf_rect_t {
    int32_t x;
    int32_t y;
    int32_t width;
    int32_t height;
} pf_rect_t;

typedef struct pf_process_options_t {
    uint32_t struct_size;
    int preview_mode;            /* 0 = full/ROI export, non-zero = preview scaled to output dims */
    pf_rect_t roi;               /* empty (width <= 0 || height <= 0) = full image (preview_mode == 0) */
    int32_t tile_size;           /* < 0 = use context default, 0 = full-frame, > 0 = tile size */
    int enable_fusion;           /* < 0 = use context default, 0 = off, > 0 = on */
    pf_execution_mode_t execution_mode; /* 0 = PF_EXECUTION_MODE_AUTO (inherit context mode) */
    float hybrid_min_benefit_ms;        /* 0.0f = inherit context threshold, < 0.0f = bypass (0ms), > 0.0f = custom ms */
} pf_process_options_t;

typedef struct pf_process_stats_t {
    double total_ms;
    uint32_t nodes_total;
    uint32_t nodes_executed;
    uint32_t nodes_cached;
    uint32_t nodes_bypassed;
    uint32_t fused_passes;
    uint32_t nodes_fused;
} pf_process_stats_t;

typedef struct pf_hybrid_stats_t {
    uint32_t struct_size;
    pf_execution_mode_t requested_mode;
    pf_execution_mode_t effective_mode;
    int used_fallback;
    uint32_t total_tiles;
    uint32_t cpu_tiles;
    uint32_t gpu_tiles;
    uint32_t work_queue_pops;
    double predicted_single_ms;
    double predicted_hybrid_ms;
    double predicted_benefit_ms;
    double threshold_ms;
    double cpu_worker_ms;
    double gpu_worker_ms;
    double coord_sync_ms;
    char fallback_reason[128];
} pf_hybrid_stats_t;

PF_API void pf_process_options_init(pf_process_options_t* opts);
PF_API void pf_hybrid_stats_init(pf_hybrid_stats_t* stats);

/**
 * Executes the loaded session graph on `input` and writes the result to `output`.
 *  - Full mode (`preview_mode == 0`, empty `roi`): `output` dimensions must match `input`.
 *  - ROI mode (`preview_mode == 0`, non-empty `roi` within `input`): `output` dimensions
 *    must match either `(roi.width, roi.height)` (cropped output) or `(input->width, input->height)`
 *    (full canvas with only pixels inside `roi` written).
 *  - Preview mode (`preview_mode != 0`, empty `roi`): `output` may have any positive dimensions.
 *  - Row padding bytes beyond `width * bytes_per_pixel` when `stride_bytes > 0` are never
 *    read or modified.
 */
PF_API pf_status_t pf_context_process(pf_context_t* ctx,
                                      const pf_image_view_t* input,
                                      const pf_image_mut_view_t* output,
                                      const pf_process_options_t* opts);

PF_API pf_status_t pf_context_last_stats(const pf_context_t* ctx, pf_process_stats_t* out_stats);
PF_API pf_status_t pf_context_last_hybrid_stats(const pf_context_t* ctx, pf_hybrid_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* PORTRAITFLOW_C_API_H */
