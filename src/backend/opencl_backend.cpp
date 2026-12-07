#include "portraitflow/backend.hpp"
#include "portraitflow/tiling.hpp"

#if !defined(PORTRAITFLOW_ENABLE_OPENCL)
#define PORTRAITFLOW_ENABLE_OPENCL 1
#endif

#if PORTRAITFLOW_ENABLE_OPENCL
#include "backend/opencl_loader.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace portraitflow {
namespace {

#if PORTRAITFLOW_ENABLE_OPENCL

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int32_t clampi(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string trim_nulls_and_spaces(std::string s) {
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ' || s.back() == '\t' ||
                          s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) {
        ++start;
    }
    return s.substr(start);
}

std::vector<float> build_gaussian_weights(float sigma, int32_t radius) {
    std::vector<float> weights(static_cast<size_t>(2 * radius + 1), 0.0f);
    if (radius <= 0) {
        weights[0] = 1.0f;
        return weights;
    }
    const float safe_sigma = std::max(0.1f, sigma);
    const float inv_2sigma2 = 0.5f / (safe_sigma * safe_sigma);
    double sum = 0.0;
    for (int32_t k = -radius; k <= radius; ++k) {
        float w = std::exp(-static_cast<float>(k * k) * inv_2sigma2);
        weights[static_cast<size_t>(k + radius)] = w;
        sum += static_cast<double>(w);
    }
    const double inv_sum = sum > 0.0 ? (1.0 / sum) : 1.0;
    for (float& w : weights) {
        w = static_cast<float>(static_cast<double>(w) * inv_sum);
    }
    return weights;
}

std::string query_platform_string(const cl::OpenCLLoader& loader, cl::cl_platform_id plat,
                                  cl::cl_platform_info param) {
    size_t size = 0;
    if (loader.clGetPlatformInfo(plat, param, 0, nullptr, &size) != cl::CL_SUCCESS || size == 0) {
        return "";
    }
    std::string buf(size, '\0');
    if (loader.clGetPlatformInfo(plat, param, size, &buf[0], nullptr) != cl::CL_SUCCESS) {
        return "";
    }
    return trim_nulls_and_spaces(std::move(buf));
}

std::string query_device_string(const cl::OpenCLLoader& loader, cl::cl_device_id dev,
                                cl::cl_device_info param) {
    size_t size = 0;
    if (loader.clGetDeviceInfo(dev, param, 0, nullptr, &size) != cl::CL_SUCCESS || size == 0) {
        return "";
    }
    std::string buf(size, '\0');
    if (loader.clGetDeviceInfo(dev, param, size, &buf[0], nullptr) != cl::CL_SUCCESS) {
        return "";
    }
    return trim_nulls_and_spaces(std::move(buf));
}

// Holds OpenCL runtime, context, and command queue so live DeviceBufferHandles can safely
// release cl_mem even if an ImageBuffer outlives OpenCLBackend.
struct OpenCLContextHolder {
    cl::OpenCLLoader loader;
    cl::cl_platform_id platform = nullptr;
    cl::cl_device_id device = nullptr;
    cl::cl_context context = nullptr;
    cl::cl_command_queue queue = nullptr;

    ~OpenCLContextHolder() {
        if (loader.is_loaded()) {
            if (queue) {
                loader.clFinish(queue);
                loader.clReleaseCommandQueue(queue);
                queue = nullptr;
            }
            if (context) {
                loader.clReleaseContext(context);
                context = nullptr;
            }
        }
    }
};

struct OpenCLPoolState {
    explicit OpenCLPoolState(std::shared_ptr<OpenCLContextHolder> ctx_in)
        : ctx(std::move(ctx_in)) {}

    ~OpenCLPoolState() { stop_and_clear(); }

    cl::cl_mem acquire_raw(size_t bytes) {
        if (bytes == 0 || !ctx || !ctx->context) {
            return nullptr;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = free_lists.find(bytes);
            if (it != free_lists.end() && !it->second.empty()) {
                cl::cl_mem mem = it->second.back();
                it->second.pop_back();
                ++stats.pool_hits;
                ++stats.in_use_buffers;
                return mem;
            }
        }

        cl::cl_int err = cl::CL_SUCCESS;
        cl::cl_mem mem = ctx->loader.clCreateBuffer(
            ctx->context, cl::CL_MEM_READ_WRITE, bytes, nullptr, &err);
        if (err != cl::CL_SUCCESS || !mem) {
            throw std::runtime_error(std::string("OpenCL clCreateBuffer failed: ") +
                                     cl::error_name(err) + " (" + std::to_string(err) + ")");
        }

        std::lock_guard<std::mutex> lock(mutex);
        ++stats.pool_misses;
        ++stats.total_allocations;
        ++stats.in_use_buffers;
        stats.current_bytes += bytes;
        if (stats.current_bytes > stats.peak_bytes) {
            stats.peak_bytes = stats.current_bytes;
        }
        return mem;
    }

    void release_raw(cl::cl_mem mem, size_t bytes) {
        if (!mem) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (stats.in_use_buffers > 0) {
            --stats.in_use_buffers;
        }
        if (accepting_returns) {
            free_lists[bytes].push_back(mem);
            return;
        }
        if (ctx && ctx->loader.is_loaded() && ctx->loader.clReleaseMemObject) {
            ctx->loader.clReleaseMemObject(mem);
        }
        if (stats.current_bytes >= bytes) {
            stats.current_bytes -= bytes;
        } else {
            stats.current_bytes = 0;
        }
    }

    void clear_free() {
        std::lock_guard<std::mutex> lock(mutex);
        if (ctx && ctx->queue && ctx->loader.is_loaded() && ctx->loader.clFinish) {
            ctx->loader.clFinish(ctx->queue);
        }
        for (auto& kv : free_lists) {
            for (cl::cl_mem mem : kv.second) {
                if (mem && ctx && ctx->loader.is_loaded() && ctx->loader.clReleaseMemObject) {
                    ctx->loader.clReleaseMemObject(mem);
                }
                if (stats.current_bytes >= kv.first) {
                    stats.current_bytes -= kv.first;
                } else {
                    stats.current_bytes = 0;
                }
            }
        }
        free_lists.clear();
    }

    void stop_and_clear() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            accepting_returns = false;
        }
        clear_free();
    }

    MemoryStats get_stats() const {
        std::lock_guard<std::mutex> lock(mutex);
        return stats;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lock(mutex);
        stats.total_allocations = 0;
        stats.pool_hits = 0;
        stats.pool_misses = 0;
        stats.peak_bytes = stats.current_bytes;
    }

    std::shared_ptr<OpenCLContextHolder> ctx;
    mutable std::mutex mutex;
    std::unordered_map<size_t, std::vector<cl::cl_mem>> free_lists;
    MemoryStats stats;
    bool accepting_returns = true;
};

class OpenCLBufferHandle final : public DeviceBufferHandle {
public:
    OpenCLBufferHandle(cl::cl_mem mem, size_t bytes,
                       std::weak_ptr<OpenCLPoolState> pool,
                       std::shared_ptr<OpenCLContextHolder> ctx)
        : mem_(mem), bytes_(bytes), pool_(std::move(pool)), ctx_(std::move(ctx)) {}

    ~OpenCLBufferHandle() override {
        if (!mem_) return;
        if (auto p = pool_.lock()) {
            p->release_raw(mem_, bytes_);
        } else if (ctx_ && ctx_->loader.is_loaded() && ctx_->loader.clReleaseMemObject) {
            ctx_->loader.clReleaseMemObject(mem_);
        }
        mem_ = nullptr;
    }

    size_t byte_size() const override { return bytes_; }
    BackendType backend() const override { return BackendType::OpenCL; }

    cl::cl_mem mem() const { return mem_; }
    cl::cl_context context() const { return ctx_ ? ctx_->context : nullptr; }

private:
    cl::cl_mem mem_ = nullptr;
    size_t bytes_ = 0;
    std::weak_ptr<OpenCLPoolState> pool_;
    std::shared_ptr<OpenCLContextHolder> ctx_;
};

// Embedded OpenCL C kernels split into compact chunks (< 16 KB each for MSVC compatibility).
static const char* kKernelSourceCommon = R"CL(
static inline float pf_clamp(float x, float lo, float hi) {
    return fmin(fmax(x, lo), hi);
}

static inline int pf_clampi(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float pf_luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

static inline float pf_smoothstep(float e0, float e1, float x) {
    float t = pf_clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float pf_skin_weight(float r, float g, float b) {
    float rg = pf_smoothstep(0.01f, 0.14f, r - g);
    float gb = pf_smoothstep(-0.02f, 0.10f, g - b);
    float rb = pf_smoothstep(0.03f, 0.22f, r - b);
    float lum = pf_luma(r, g, b);
    float lum_w = pf_smoothstep(0.05f, 0.18f, lum) * (1.0f - pf_smoothstep(0.88f, 0.99f, lum));
    return pf_clamp(rg * gb * rb * lum_w, 0.0f, 1.0f);
}

__kernel void copy_zero_high(
    __global const float4* src,
    __global float4* out_low,
    __global float4* out_high,
    int width,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    int idx = y * width + x;
    float4 s = src[idx];
    out_low[idx] = s;
    out_high[idx] = (float4)(0.0f, 0.0f, 0.0f, s.w);
}

__kernel void gaussian_blur_h(
    __global const float4* src,
    __global float4* tmp,
    __constant const float* weights,
    int width,
    int radius,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    int row_off = y * width;
    float sr = 0.0f;
    float sg = 0.0f;
    float sb = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int sx = pf_clampi(x + k, 0, width - 1);
        float wk = weights[k + radius];
        float4 p = src[row_off + sx];
        sr += p.x * wk;
        sg += p.y * wk;
        sb += p.z * wk;
    }
    float sa = src[row_off + x].w;
    tmp[row_off + x] = (float4)(sr, sg, sb, sa);
}

__kernel void gaussian_blur_v_split(
    __global const float4* src,
    __global const float4* tmp,
    __global float4* out_low,
    __global float4* out_high,
    __constant const float* weights,
    int width,
    int height,
    int radius,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    float br = 0.0f;
    float bg = 0.0f;
    float bb = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int sy = pf_clampi(y + k, 0, height - 1);
        float wk = weights[k + radius];
        float4 p = tmp[sy * width + x];
        br += p.x * wk;
        bg += p.y * wk;
        bb += p.z * wk;
    }
    int idx = y * width + x;
    float4 s = src[idx];
    out_low[idx] = (float4)(br, bg, bb, s.w);
    out_high[idx] = (float4)(s.x - br, s.y - bg, s.z - bb, s.w);
}
)CL";

static const char* kKernelSourceEffects = R"CL(
__kernel void skin_smoothing(
    __global const float4* in_low,
    __global const float4* in_high,
    __global float4* out_low,
    __global float4* out_high,
    int width,
    int height,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h,
    int radius,
    float inv_2sp,
    float inv_2rg,
    float strength,
    float detail_preserve,
    float skin_protect)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    int idx = y * width + x;

    float4 c = in_low[idx];
    float sum_r = 0.0f;
    float sum_g = 0.0f;
    float sum_b = 0.0f;
    float sum_w = 0.0f;

    for (int dy = -radius; dy <= radius; ++dy) {
        int sy = pf_clampi(y + dy, 0, height - 1);
        int srow = sy * width;
        float dy2 = (float)(dy * dy);
        for (int dx = -radius; dx <= radius; ++dx) {
            int sx = pf_clampi(x + dx, 0, width - 1);
            float4 n = in_low[srow + sx];
            float dr = n.x - c.x;
            float dg = n.y - c.y;
            float db = n.z - c.z;
            float dist2 = (float)(dx * dx) + dy2;
            float color2 = dr * dr + dg * dg + db * db;
            float w = exp(-dist2 * inv_2sp - color2 * inv_2rg);
            sum_r += n.x * w;
            sum_g += n.y * w;
            sum_b += n.z * w;
            sum_w += w;
        }
    }

    float inv_w = sum_w > 1e-8f ? (1.0f / sum_w) : 1.0f;
    float br = sum_w > 1e-8f ? (sum_r * inv_w) : c.x;
    float bg = sum_w > 1e-8f ? (sum_g * inv_w) : c.y;
    float bb = sum_w > 1e-8f ? (sum_b * inv_w) : c.z;

    float mask = (1.0f - skin_protect) + skin_protect * pf_skin_weight(c.x, c.y, c.z);
    float alpha = strength * mask;
    out_low[idx] = (float4)(
        c.x + (br - c.x) * alpha,
        c.y + (bg - c.y) * alpha,
        c.z + (bb - c.z) * alpha,
        c.w);

    float4 h = in_high[idx];
    float h_mag = sqrt(h.x * h.x + h.y * h.y + h.z * h.z);
    float blemish = pf_smoothstep(0.015f, 0.09f, h_mag);
    float h_atten = alpha * (1.0f - detail_preserve * (1.0f - 0.65f * blemish));
    float h_scale = 1.0f - pf_clamp(h_atten, 0.0f, 0.9f);
    out_high[idx] = (float4)(h.x * h_scale, h.y * h_scale, h.z * h_scale, h.w);
}

__kernel void texture_enhance(
    __global const float4* in_low,
    __global const float4* in_high,
    __global float4* out_low,
    __global float4* out_high,
    int width,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h,
    float strength,
    float micro_contrast,
    float halo_k)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    int idx = y * width + x;

    float4 h = in_high[idx];
    float h_mag = sqrt(h.x * h.x + h.y * h.y + h.z * h.z);
    float knee = 1.0f / (1.0f + h_mag * halo_k);
    float gain = fmax(0.0f, 1.0f + strength * knee);
    out_high[idx] = (float4)(h.x * gain, h.y * gain, h.z * gain, h.w);

    float4 l = in_low[idx];
    float lum = pf_luma(l.x, l.y, l.z);
    float lc = pf_clamp(lum, 0.0f, 1.0f);
    float mid = 4.0f * lc * (1.0f - lc);
    float s_curve = (lum - 0.5f) * mid * micro_contrast * 0.25f;
    float chroma = micro_contrast * 0.08f * mid;
    out_low[idx] = (float4)(
        pf_clamp(l.x + s_curve + (l.x - lum) * chroma, 0.0f, 1.0f),
        pf_clamp(l.y + s_curve + (l.y - lum) * chroma, 0.0f, 1.0f),
        pf_clamp(l.z + s_curve + (l.z - lum) * chroma, 0.0f, 1.0f),
        l.w);
}

__kernel void hydration(
    __global const float4* in_low,
    __global const float4* in_high,
    __global float4* out_low,
    __global float4* out_high,
    int width,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h,
    float strength,
    float glow,
    float warmth)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    int idx = y * width + x;

    float4 l = in_low[idx];
    float lum = pf_luma(l.x, l.y, l.z);
    float mask = 0.25f + 0.75f * pf_skin_weight(l.x, l.y, l.z);
    float s = strength * mask;
    float sheen = pf_smoothstep(0.22f, 0.72f, lum) * (1.0f - pf_smoothstep(0.78f, 0.99f, lum));
    float glow_add = s * glow * sheen * 0.14f;
    out_low[idx] = (float4)(
        pf_clamp(l.x + glow_add + warmth * 0.06f * s, 0.0f, 1.0f),
        pf_clamp(l.y + glow_add * 0.96f + warmth * 0.015f * s, 0.0f, 1.0f),
        pf_clamp(l.z + glow_add * 0.94f - warmth * 0.03f * s, 0.0f, 1.0f),
        l.w);

    float4 h = in_high[idx];
    float pos_h = fmax(0.0f, pf_luma(h.x, h.y, h.z));
    float spec_boost = 1.0f + s * glow * pf_smoothstep(0.005f, 0.05f, pos_h) * 0.35f;
    out_high[idx] = (float4)(h.x * spec_boost, h.y * spec_boost, h.z * spec_boost, h.w);
}

__kernel void frequency_merge(
    __global const float4* in_low,
    __global const float4* in_high,
    __global float4* out_image,
    int width,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h,
    float opacity)
{
    int lx = (int)get_global_id(0);
    int ly = (int)get_global_id(1);
    if (lx >= roi_w || ly >= roi_h) return;
    int x = roi_x + lx;
    int y = roi_y + ly;
    int idx = y * width + x;

    float4 l = in_low[idx];
    float4 h = in_high[idx];
    float rr = pf_clamp(l.x + h.x, 0.0f, 1.0f);
    float rg = pf_clamp(l.y + h.y, 0.0f, 1.0f);
    float rb = pf_clamp(l.z + h.z, 0.0f, 1.0f);
    float inv_op = 1.0f - opacity;
    out_image[idx] = (float4)(
        pf_clamp(l.x * inv_op + rr * opacity, 0.0f, 1.0f),
        pf_clamp(l.y * inv_op + rg * opacity, 0.0f, 1.0f),
        pf_clamp(l.z * inv_op + rb * opacity, 0.0f, 1.0f),
        l.w);
}
)CL";

class OpenCLBackend final : public ComputeBackend {
public:
    OpenCLBackend() { initialize(); }

    ~OpenCLBackend() override {
        if (pool_) {
            pool_->stop_and_clear();
        }
        if (ctx_ && ctx_->loader.is_loaded()) {
            if (ctx_->queue) {
                ctx_->loader.clFinish(ctx_->queue);
            }
            for (cl::cl_event ev : pending_events_) {
                if (ev && ctx_->loader.clReleaseEvent) {
                    ctx_->loader.clReleaseEvent(ev);
                }
            }
            pending_events_.clear();
            if (weight_buf_) {
                ctx_->loader.clReleaseMemObject(weight_buf_);
                weight_buf_ = nullptr;
            }
            release_kernel(k_copy_zero_high_);
            release_kernel(k_blur_h_);
            release_kernel(k_blur_v_split_);
            release_kernel(k_skin_smoothing_);
            release_kernel(k_texture_enhance_);
            release_kernel(k_hydration_);
            release_kernel(k_frequency_merge_);
            if (program_) {
                ctx_->loader.clReleaseProgram(program_);
                program_ = nullptr;
            }
        }
    }

    BackendType type() const override { return BackendType::OpenCL; }
    std::string name() const override { return "OpenCL"; }
    std::string device_info() const override { return device_info_; }
    bool is_available() const override { return available_; }
    std::string unavailability_reason() const override { return unavailability_reason_; }

    ImagePtr create_buffer(int32_t width, int32_t height, HostBufferPool& host_pool,
                           bool device_only) override {
        require_available("create_buffer");
        ImagePtr buf = host_pool.acquire(width, height, 4, !device_only);
        const size_t bytes = buf->byte_size();
        if (bytes > 0) {
            auto handle = acquire_device_handle(bytes);
            buf->set_device_handle(std::move(handle));
            if (device_only) {
                buf->mark_device_modified();
            } else {
                buf->mark_host_modified();
            }
        }
        return buf;
    }

    void ensure_device(const ImageBuffer& buffer) override {
        require_available("ensure_device");
        std::lock_guard<std::mutex> lock(exec_mutex_);
        ensure_device_locked(buffer);
    }

    void ensure_host(const ImageBuffer& buffer) override {
        require_available("ensure_host");
        std::lock_guard<std::mutex> lock(exec_mutex_);
        ensure_host_locked(buffer);
    }

    void ensure_host_region(const ImageBuffer& buffer, const Rect& roi) override {
        require_available("ensure_host_region");
        std::lock_guard<std::mutex> lock(exec_mutex_);
        ensure_host_region_locked(buffer, roi);
    }

    MemoryStats device_memory_stats() const override {
        return pool_ ? pool_->get_stats() : MemoryStats{};
    }

    TransferStats transfer_stats() const override {
        std::lock_guard<std::mutex> lock(exec_mutex_);
        return transfers_;
    }

    PhaseTimingStats timing_stats() const override {
        std::lock_guard<std::mutex> lock(exec_mutex_);
        return timing_;
    }

    void reset_stats() override {
        std::lock_guard<std::mutex> lock(exec_mutex_);
        transfers_ = TransferStats{};
        timing_ = PhaseTimingStats{};
        timing_.has_gpu_kernel_timing = profiling_enabled_;
        if (pool_) {
            pool_->reset_stats();
        }
    }

    void clear_pool() override {
        std::lock_guard<std::mutex> lock(exec_mutex_);
        release_pending_events_locked();
        if (pool_) {
            pool_->clear_free();
        }
    }

    void synchronize() override {
        if (!available_ || !ctx_ || !ctx_->queue) return;
        std::lock_guard<std::mutex> lock(exec_mutex_);
        const auto t0 = std::chrono::steady_clock::now();
        cl::cl_int err = ctx_->loader.clFinish(ctx_->queue);
        const auto t1 = std::chrono::steady_clock::now();
        timing_.sync_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        collect_pending_events_locked();
        if (err != cl::CL_SUCCESS) {
            throw std::runtime_error(std::string("OpenCL clFinish failed: ") + cl::error_name(err));
        }
    }

    void frequency_split(const ImageBuffer& src,
                         ImageBuffer& out_low,
                         ImageBuffer& out_high,
                         const FrequencySplitParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        require_available("frequency_split");
        validate_dimensions(src, out_low, "OpenCLBackend::frequency_split");
        validate_dimensions(src, out_high, "OpenCLBackend::frequency_split");

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const Rect target_roi = roi.empty() ? Rect{0, 0, W, H} : roi.clamped(W, H);
        if (target_roi.empty()) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, target_roi);
        if (tiles.empty()) return;

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto src_h = ensure_device_locked(src);
        auto low_h = ensure_device_output_locked(out_low);
        auto high_h = ensure_device_output_locked(out_high);

        const int32_t r = std::min<int32_t>(48, resolve_gaussian_radius(params.sigma, params.radius));
        cl::cl_mem src_mem = src_h->mem();
        cl::cl_mem low_mem = low_h->mem();
        cl::cl_mem high_mem = high_h->mem();

        if (r <= 0) {
            set_arg(k_copy_zero_high_, 0, src_mem);
            set_arg(k_copy_zero_high_, 1, low_mem);
            set_arg(k_copy_zero_high_, 2, high_mem);
            set_arg(k_copy_zero_high_, 3, W);
            for (const Tile& tile : tiles) {
                const Rect& rect = tile.output_rect;
                set_arg(k_copy_zero_high_, 4, rect.x);
                set_arg(k_copy_zero_high_, 5, rect.y);
                set_arg(k_copy_zero_high_, 6, rect.width);
                set_arg(k_copy_zero_high_, 7, rect.height);
                dispatch_2d(k_copy_zero_high_, rect.width, rect.height);
            }
            out_low.mark_device_modified();
            out_high.mark_device_modified();
            return;
        }

        upload_weights_if_needed(params.sigma, r);

        // Acquire a pooled temporary cl_mem matching image byte_size for maximum pool bucket reuse.
        auto tmp_h = acquire_device_handle(src.byte_size());
        cl::cl_mem tmp_mem = tmp_h->mem();

        // Pass H over full ROI expanded vertically by radius so Pass V reads valid neighbors for every tile.
        const int32_t y_start = std::max<int32_t>(0, target_roi.y - r);
        const int32_t y_end = std::min<int32_t>(H, target_roi.bottom() + r);
        const int32_t h_pass_h = y_end - y_start;

        set_arg(k_blur_h_, 0, src_mem);
        set_arg(k_blur_h_, 1, tmp_mem);
        set_arg(k_blur_h_, 2, weight_buf_);
        set_arg(k_blur_h_, 3, W);
        set_arg(k_blur_h_, 4, r);
        set_arg(k_blur_h_, 5, target_roi.x);
        set_arg(k_blur_h_, 6, y_start);
        set_arg(k_blur_h_, 7, target_roi.width);
        set_arg(k_blur_h_, 8, h_pass_h);
        dispatch_2d(k_blur_h_, target_roi.width, h_pass_h);

        // Pass V tiled over target_roi: exact global Y clamp guarantees bit-exact zero seams.
        set_arg(k_blur_v_split_, 0, src_mem);
        set_arg(k_blur_v_split_, 1, tmp_mem);
        set_arg(k_blur_v_split_, 2, low_mem);
        set_arg(k_blur_v_split_, 3, high_mem);
        set_arg(k_blur_v_split_, 4, weight_buf_);
        set_arg(k_blur_v_split_, 5, W);
        set_arg(k_blur_v_split_, 6, H);
        set_arg(k_blur_v_split_, 7, r);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            set_arg(k_blur_v_split_, 8, rect.x);
            set_arg(k_blur_v_split_, 9, rect.y);
            set_arg(k_blur_v_split_, 10, rect.width);
            set_arg(k_blur_v_split_, 11, rect.height);
            dispatch_2d(k_blur_v_split_, rect.width, rect.height);
        }

        // tmp_h returns to pool safely: in-order queue guarantees Pass V completes before any reuse.
        out_low.mark_device_modified();
        out_high.mark_device_modified();
    }

    void skin_smoothing(const ImageBuffer& in_low,
                        const ImageBuffer& in_high,
                        ImageBuffer& out_low,
                        ImageBuffer& out_high,
                        const SkinSmoothingParams& params,
                        int32_t tile_size,
                        const Rect& roi) override {
        require_available("skin_smoothing");
        validate_dimensions(in_low, in_high, "OpenCLBackend::skin_smoothing");
        validate_dimensions(in_low, out_low, "OpenCLBackend::skin_smoothing");
        validate_dimensions(in_low, out_high, "OpenCLBackend::skin_smoothing");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const int32_t r = clampi(params.radius, 0, 6);
        const float spatial_sigma = std::max(1.0f, 0.75f * static_cast<float>(r));
        const float inv_2sp = 0.5f / (spatial_sigma * spatial_sigma);
        const float rs = std::max(0.005f, params.range_sigma);
        const float inv_2rg = 0.5f / (rs * rs);
        const float strength = clampf(params.strength, 0.0f, 1.0f);
        const float detail_preserve = clampf(params.detail_preserve, 0.0f, 1.0f);
        const float skin_protect = clampf(params.skin_protect, 0.0f, 1.0f);

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto in_low_h = ensure_device_locked(in_low);
        auto in_high_h = ensure_device_locked(in_high);
        auto out_low_h = ensure_device_output_locked(out_low);
        auto out_high_h = ensure_device_output_locked(out_high);

        cl::cl_mem m_in_low = in_low_h->mem();
        cl::cl_mem m_in_high = in_high_h->mem();
        cl::cl_mem m_out_low = out_low_h->mem();
        cl::cl_mem m_out_high = out_high_h->mem();

        set_arg(k_skin_smoothing_, 0, m_in_low);
        set_arg(k_skin_smoothing_, 1, m_in_high);
        set_arg(k_skin_smoothing_, 2, m_out_low);
        set_arg(k_skin_smoothing_, 3, m_out_high);
        set_arg(k_skin_smoothing_, 4, W);
        set_arg(k_skin_smoothing_, 5, H);
        set_arg(k_skin_smoothing_, 10, r);
        set_arg(k_skin_smoothing_, 11, inv_2sp);
        set_arg(k_skin_smoothing_, 12, inv_2rg);
        set_arg(k_skin_smoothing_, 13, strength);
        set_arg(k_skin_smoothing_, 14, detail_preserve);
        set_arg(k_skin_smoothing_, 15, skin_protect);

        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            set_arg(k_skin_smoothing_, 6, rect.x);
            set_arg(k_skin_smoothing_, 7, rect.y);
            set_arg(k_skin_smoothing_, 8, rect.width);
            set_arg(k_skin_smoothing_, 9, rect.height);
            dispatch_2d(k_skin_smoothing_, rect.width, rect.height);
        }

        out_low.mark_device_modified();
        out_high.mark_device_modified();
    }

    void texture_enhance(const ImageBuffer& in_low,
                         const ImageBuffer& in_high,
                         ImageBuffer& out_low,
                         ImageBuffer& out_high,
                         const TextureEnhanceParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        require_available("texture_enhance");
        validate_dimensions(in_low, in_high, "OpenCLBackend::texture_enhance");
        validate_dimensions(in_low, out_low, "OpenCLBackend::texture_enhance");
        validate_dimensions(in_low, out_high, "OpenCLBackend::texture_enhance");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float strength = params.strength;
        const float micro_contrast = params.micro_contrast;
        const float halo_k = std::max(0.0f, params.halo_limit) * 8.0f;

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto in_low_h = ensure_device_locked(in_low);
        auto in_high_h = ensure_device_locked(in_high);
        auto out_low_h = ensure_device_output_locked(out_low);
        auto out_high_h = ensure_device_output_locked(out_high);

        cl::cl_mem m_in_low = in_low_h->mem();
        cl::cl_mem m_in_high = in_high_h->mem();
        cl::cl_mem m_out_low = out_low_h->mem();
        cl::cl_mem m_out_high = out_high_h->mem();

        set_arg(k_texture_enhance_, 0, m_in_low);
        set_arg(k_texture_enhance_, 1, m_in_high);
        set_arg(k_texture_enhance_, 2, m_out_low);
        set_arg(k_texture_enhance_, 3, m_out_high);
        set_arg(k_texture_enhance_, 4, W);
        set_arg(k_texture_enhance_, 9, strength);
        set_arg(k_texture_enhance_, 10, micro_contrast);
        set_arg(k_texture_enhance_, 11, halo_k);

        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            set_arg(k_texture_enhance_, 5, rect.x);
            set_arg(k_texture_enhance_, 6, rect.y);
            set_arg(k_texture_enhance_, 7, rect.width);
            set_arg(k_texture_enhance_, 8, rect.height);
            dispatch_2d(k_texture_enhance_, rect.width, rect.height);
        }

        out_low.mark_device_modified();
        out_high.mark_device_modified();
    }

    void hydration(const ImageBuffer& in_low,
                   const ImageBuffer& in_high,
                   ImageBuffer& out_low,
                   ImageBuffer& out_high,
                   const HydrationParams& params,
                   int32_t tile_size,
                   const Rect& roi) override {
        require_available("hydration");
        validate_dimensions(in_low, in_high, "OpenCLBackend::hydration");
        validate_dimensions(in_low, out_low, "OpenCLBackend::hydration");
        validate_dimensions(in_low, out_high, "OpenCLBackend::hydration");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float strength = clampf(params.strength, 0.0f, 1.0f);
        const float glow = clampf(params.glow, 0.0f, 1.0f);
        const float warmth = params.warmth;

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto in_low_h = ensure_device_locked(in_low);
        auto in_high_h = ensure_device_locked(in_high);
        auto out_low_h = ensure_device_output_locked(out_low);
        auto out_high_h = ensure_device_output_locked(out_high);

        cl::cl_mem m_in_low = in_low_h->mem();
        cl::cl_mem m_in_high = in_high_h->mem();
        cl::cl_mem m_out_low = out_low_h->mem();
        cl::cl_mem m_out_high = out_high_h->mem();

        set_arg(k_hydration_, 0, m_in_low);
        set_arg(k_hydration_, 1, m_in_high);
        set_arg(k_hydration_, 2, m_out_low);
        set_arg(k_hydration_, 3, m_out_high);
        set_arg(k_hydration_, 4, W);
        set_arg(k_hydration_, 9, strength);
        set_arg(k_hydration_, 10, glow);
        set_arg(k_hydration_, 11, warmth);

        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            set_arg(k_hydration_, 5, rect.x);
            set_arg(k_hydration_, 6, rect.y);
            set_arg(k_hydration_, 7, rect.width);
            set_arg(k_hydration_, 8, rect.height);
            dispatch_2d(k_hydration_, rect.width, rect.height);
        }

        out_low.mark_device_modified();
        out_high.mark_device_modified();
    }

    void frequency_merge(const ImageBuffer& in_low,
                         const ImageBuffer& in_high,
                         ImageBuffer& out_image,
                         const FrequencyMergeParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        require_available("frequency_merge");
        validate_dimensions(in_low, in_high, "OpenCLBackend::frequency_merge");
        validate_dimensions(in_low, out_image, "OpenCLBackend::frequency_merge");

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const float opacity = clampf(params.opacity, 0.0f, 1.0f);

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto in_low_h = ensure_device_locked(in_low);
        auto in_high_h = ensure_device_locked(in_high);
        auto out_h = ensure_device_output_locked(out_image);

        cl::cl_mem m_in_low = in_low_h->mem();
        cl::cl_mem m_in_high = in_high_h->mem();
        cl::cl_mem m_out = out_h->mem();

        set_arg(k_frequency_merge_, 0, m_in_low);
        set_arg(k_frequency_merge_, 1, m_in_high);
        set_arg(k_frequency_merge_, 2, m_out);
        set_arg(k_frequency_merge_, 3, W);
        set_arg(k_frequency_merge_, 8, opacity);

        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            set_arg(k_frequency_merge_, 4, rect.x);
            set_arg(k_frequency_merge_, 5, rect.y);
            set_arg(k_frequency_merge_, 6, rect.width);
            set_arg(k_frequency_merge_, 7, rect.height);
            dispatch_2d(k_frequency_merge_, rect.width, rect.height);
        }

        out_image.mark_device_modified();
    }

private:
    void initialize() {
        ctx_ = std::make_shared<OpenCLContextHolder>();
        std::string load_err;
        if (!ctx_->loader.load(&load_err)) {
            unavailability_reason_ = load_err;
            device_info_ = "Unavailable (" + load_err + ")";
            return;
        }

        cl::cl_uint num_platforms = 0;
        cl::cl_int err = ctx_->loader.clGetPlatformIDs(0, nullptr, &num_platforms);
        if (err != cl::CL_SUCCESS || num_platforms == 0) {
            unavailability_reason_ = "No OpenCL platforms found";
            device_info_ = "Unavailable (No OpenCL platforms)";
            return;
        }

        std::vector<cl::cl_platform_id> platforms(num_platforms, nullptr);
        err = ctx_->loader.clGetPlatformIDs(num_platforms, platforms.data(), nullptr);
        if (err != cl::CL_SUCCESS) {
            unavailability_reason_ = std::string("clGetPlatformIDs failed: ") + cl::error_name(err);
            device_info_ = "Unavailable";
            return;
        }

        struct Candidate {
            cl::cl_platform_id platform = nullptr;
            cl::cl_device_id device = nullptr;
            std::string platform_name;
            std::string device_name;
            std::string device_version;
            cl::cl_uint compute_units = 0;
            cl::cl_ulong global_mem_bytes = 0;
            int64_t score = -1;
        };

        Candidate best;
        for (cl::cl_platform_id plat : platforms) {
            cl::cl_uint num_devs = 0;
            if (ctx_->loader.clGetDeviceIDs(plat, cl::CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devs) != cl::CL_SUCCESS ||
                num_devs == 0) {
                continue;
            }
            std::vector<cl::cl_device_id> devs(num_devs, nullptr);
            if (ctx_->loader.clGetDeviceIDs(plat, cl::CL_DEVICE_TYPE_GPU, num_devs, devs.data(), nullptr) !=
                cl::CL_SUCCESS) {
                continue;
            }

            std::string plat_name = query_platform_string(ctx_->loader, plat, cl::CL_PLATFORM_NAME);
            for (cl::cl_device_id dev : devs) {
                cl::cl_bool dev_avail = cl::CL_FALSE;
                cl::cl_bool comp_avail = cl::CL_FALSE;
                ctx_->loader.clGetDeviceInfo(dev, cl::CL_DEVICE_AVAILABLE, sizeof(dev_avail), &dev_avail, nullptr);
                ctx_->loader.clGetDeviceInfo(dev, cl::CL_DEVICE_COMPILER_AVAILABLE, sizeof(comp_avail), &comp_avail,
                                             nullptr);
                if (!dev_avail || !comp_avail) continue;

                std::string dev_name = query_device_string(ctx_->loader, dev, cl::CL_DEVICE_NAME);
                std::string dev_vendor = query_device_string(ctx_->loader, dev, cl::CL_DEVICE_VENDOR);
                std::string dev_ver = query_device_string(ctx_->loader, dev, cl::CL_DEVICE_VERSION);

                cl::cl_uint cus = 0;
                cl::cl_ulong mem_bytes = 0;
                ctx_->loader.clGetDeviceInfo(dev, cl::CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, nullptr);
                ctx_->loader.clGetDeviceInfo(dev, cl::CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem_bytes), &mem_bytes,
                                             nullptr);

                std::string tag = to_lower_ascii(dev_vendor + " " + dev_name + " " + plat_name);
                int64_t score = 0;
                if (tag.find("nvidia") != std::string::npos) {
                    score += 10000;
                } else if (tag.find("amd") != std::string::npos || tag.find("radeon") != std::string::npos) {
                    score += 5000;
                } else if (tag.find("intel") != std::string::npos) {
                    score += (tag.find("arc") != std::string::npos) ? 4000 : 1000;
                }
                score += static_cast<int64_t>(cus) * 10;
                score += static_cast<int64_t>(mem_bytes / (256ULL * 1024ULL * 1024ULL));

                if (score > best.score) {
                    best.platform = plat;
                    best.device = dev;
                    best.platform_name = plat_name;
                    best.device_name = dev_name;
                    best.device_version = dev_ver;
                    best.compute_units = cus;
                    best.global_mem_bytes = mem_bytes;
                    best.score = score;
                }
            }
        }

        if (!best.device) {
            unavailability_reason_ = "No OpenCL GPU device found";
            device_info_ = "Unavailable (No OpenCL GPU device)";
            return;
        }

        ctx_->platform = best.platform;
        ctx_->device = best.device;

        // Query work-group limits for optimal padded 2D dispatch.
        size_t max_wg_size = 0;
        cl::cl_uint max_dims = 0;
        ctx_->loader.clGetDeviceInfo(best.device, cl::CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                     sizeof(max_wg_size), &max_wg_size, nullptr);
        ctx_->loader.clGetDeviceInfo(best.device, cl::CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,
                                     sizeof(max_dims), &max_dims, nullptr);
        std::vector<size_t> max_item_sizes(std::max<cl::cl_uint>(3, max_dims), 0);
        if (max_dims >= 2) {
            ctx_->loader.clGetDeviceInfo(best.device, cl::CL_DEVICE_MAX_WORK_ITEM_SIZES,
                                         max_dims * sizeof(size_t), max_item_sizes.data(), nullptr);
        }
        if (max_wg_size >= 256 && max_item_sizes[0] >= 16 && max_item_sizes[1] >= 16) {
            wg_x_ = 16;
            wg_y_ = 16;
        } else if (max_wg_size >= 64 && max_item_sizes[0] >= 8 && max_item_sizes[1] >= 8) {
            wg_x_ = 8;
            wg_y_ = 8;
        } else {
            wg_x_ = 0;
            wg_y_ = 0;
        }

        ctx_->context = ctx_->loader.clCreateContext(nullptr, 1, &ctx_->device, nullptr, nullptr, &err);
        if (err != cl::CL_SUCCESS || !ctx_->context) {
            unavailability_reason_ = std::string("clCreateContext failed: ") + cl::error_name(err);
            device_info_ = "Unavailable";
            return;
        }

        // Prefer in-order queue with hardware event profiling; fall back to 0 if unsupported.
        const bool can_profile = (ctx_->loader.clGetEventProfilingInfo != nullptr &&
                                  ctx_->loader.clReleaseEvent != nullptr);
        if (can_profile) {
            ctx_->queue = ctx_->loader.clCreateCommandQueue(
                ctx_->context, ctx_->device, cl::CL_QUEUE_PROFILING_ENABLE, &err);
            if (err == cl::CL_SUCCESS && ctx_->queue) {
                profiling_enabled_ = true;
            } else {
                ctx_->queue = nullptr;
            }
        }
        if (!ctx_->queue) {
            ctx_->queue = ctx_->loader.clCreateCommandQueue(ctx_->context, ctx_->device, 0, &err);
            profiling_enabled_ = false;
        }
        timing_.has_gpu_kernel_timing = profiling_enabled_;
        if (err != cl::CL_SUCCESS || !ctx_->queue) {
            unavailability_reason_ = std::string("clCreateCommandQueue failed: ") + cl::error_name(err);
            device_info_ = "Unavailable";
            return;
        }

        const char* sources[2] = {kKernelSourceCommon, kKernelSourceEffects};
        program_ = ctx_->loader.clCreateProgramWithSource(ctx_->context, 2, sources, nullptr, &err);
        if (err != cl::CL_SUCCESS || !program_) {
            unavailability_reason_ = std::string("clCreateProgramWithSource failed: ") + cl::error_name(err);
            device_info_ = "Unavailable";
            return;
        }

        err = ctx_->loader.clBuildProgram(program_, 1, &ctx_->device, "", nullptr, nullptr);
        if (err != cl::CL_SUCCESS) {
            size_t log_size = 0;
            ctx_->loader.clGetProgramBuildInfo(program_, ctx_->device, cl::CL_PROGRAM_BUILD_LOG,
                                               0, nullptr, &log_size);
            std::string build_log(log_size, '\0');
            if (log_size > 0) {
                ctx_->loader.clGetProgramBuildInfo(program_, ctx_->device, cl::CL_PROGRAM_BUILD_LOG,
                                                   log_size, &build_log[0], nullptr);
                build_log = trim_nulls_and_spaces(std::move(build_log));
            }
            unavailability_reason_ = std::string("clBuildProgram failed (") + cl::error_name(err) + "): " + build_log;
            device_info_ = "Unavailable (OpenCL kernel build failed)";
            return;
        }

        if (!create_kernel("copy_zero_high", k_copy_zero_high_) ||
            !create_kernel("gaussian_blur_h", k_blur_h_) ||
            !create_kernel("gaussian_blur_v_split", k_blur_v_split_) ||
            !create_kernel("skin_smoothing", k_skin_smoothing_) ||
            !create_kernel("texture_enhance", k_texture_enhance_) ||
            !create_kernel("hydration", k_hydration_) ||
            !create_kernel("frequency_merge", k_frequency_merge_)) {
            device_info_ = "Unavailable (OpenCL kernel creation failed)";
            return;
        }

        constexpr size_t kMaxWeightCount = 2 * 48 + 1;
        weight_buf_ = ctx_->loader.clCreateBuffer(
            ctx_->context, cl::CL_MEM_READ_ONLY, kMaxWeightCount * sizeof(float), nullptr, &err);
        if (err != cl::CL_SUCCESS || !weight_buf_) {
            unavailability_reason_ = std::string("Failed to allocate OpenCL weight buffer: ") + cl::error_name(err);
            device_info_ = "Unavailable";
            return;
        }

        pool_ = std::make_shared<OpenCLPoolState>(ctx_);

        const uint64_t mem_mb = best.global_mem_bytes / (1024ULL * 1024ULL);
        std::ostringstream oss;
        oss << best.device_name << " (" << best.platform_name << ", "
            << best.compute_units << " CUs, " << mem_mb << " MB VRAM";
        if (!best.device_version.empty()) {
            oss << ", " << best.device_version;
        }
        oss << ")";
        device_info_ = oss.str();
        available_ = true;
    }

    bool create_kernel(const char* kernel_name, cl::cl_kernel& out_kernel) {
        cl::cl_int err = cl::CL_SUCCESS;
        out_kernel = ctx_->loader.clCreateKernel(program_, kernel_name, &err);
        if (err != cl::CL_SUCCESS || !out_kernel) {
            unavailability_reason_ = std::string("clCreateKernel('") + kernel_name + "') failed: " +
                                     cl::error_name(err);
            return false;
        }
        return true;
    }

    void release_kernel(cl::cl_kernel& kernel) {
        if (kernel && ctx_ && ctx_->loader.is_loaded() && ctx_->loader.clReleaseKernel) {
            ctx_->loader.clReleaseKernel(kernel);
            kernel = nullptr;
        }
    }

    void require_available(const char* op) const {
        if (!available_) {
            throw std::runtime_error(std::string("OpenCLBackend::") + op + " unavailable: " +
                                     unavailability_reason_);
        }
    }

    static void validate_dimensions(const ImageBuffer& a, const ImageBuffer& b, const char* op) {
        if (a.channels() != 4 || b.channels() != 4) {
            throw std::runtime_error(std::string(op) + ": only 4-channel RGBA32F images are supported");
        }
        if (a.width() != b.width() || a.height() != b.height()) {
            throw std::runtime_error(std::string(op) + ": image dimensions mismatch");
        }
    }

    std::shared_ptr<OpenCLBufferHandle> acquire_device_handle(size_t bytes) {
        cl::cl_mem mem = pool_->acquire_raw(bytes);
        return std::make_shared<OpenCLBufferHandle>(mem, bytes, pool_, ctx_);
    }

    std::shared_ptr<OpenCLBufferHandle> match_existing_handle(const ImageBuffer& buffer) const {
        auto base = buffer.device_handle();
        if (!base || base->backend() != BackendType::OpenCL) return nullptr;
        auto handle = std::dynamic_pointer_cast<OpenCLBufferHandle>(base);
        if (!handle || handle->context() != ctx_->context || handle->byte_size() != buffer.byte_size()) {
            return nullptr;
        }
        return handle;
    }

    std::shared_ptr<OpenCLBufferHandle> ensure_device_locked(const ImageBuffer& buffer) {
        const size_t bytes = buffer.byte_size();
        auto handle = match_existing_handle(buffer);
        const SyncState state = buffer.sync_state();

        if (handle && (state == SyncState::DeviceOnly || state == SyncState::Synced)) {
            return handle;
        }

        if (!handle) {
            handle = acquire_device_handle(bytes);
            buffer.set_device_handle(handle);
        }

        if (bytes > 0 && buffer.has_host_memory() && state != SyncState::DeviceOnly) {
            const auto t0 = std::chrono::steady_clock::now();
            cl::cl_int err = ctx_->loader.clEnqueueWriteBuffer(
                ctx_->queue, handle->mem(), cl::CL_TRUE, 0, bytes, buffer.host_data(),
                0, nullptr, nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            if (err != cl::CL_SUCCESS) {
                throw std::runtime_error(std::string("OpenCL clEnqueueWriteBuffer failed: ") +
                                         cl::error_name(err));
            }
            timing_.h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++transfers_.h2d_transfers;
            transfers_.h2d_bytes += bytes;
            buffer.mark_synced();
        } else {
            buffer.mark_device_modified();
        }
        return handle;
    }

    std::shared_ptr<OpenCLBufferHandle> ensure_device_output_locked(ImageBuffer& buffer) {
        auto handle = match_existing_handle(buffer);
        if (!handle) {
            handle = acquire_device_handle(buffer.byte_size());
            buffer.set_device_handle(handle);
        }
        return handle;
    }

    void ensure_host_locked(const ImageBuffer& buffer) {
        const SyncState state = buffer.sync_state();
        if (state != SyncState::DeviceOnly) {
            if (!buffer.has_host_memory() && buffer.byte_size() > 0) {
                buffer.allocate_host_memory();
            }
            return;
        }

        auto handle = match_existing_handle(buffer);
        if (!handle) {
            throw std::runtime_error("OpenCLBackend::ensure_host: buffer is DeviceOnly without valid OpenCL handle");
        }

        const size_t bytes = buffer.byte_size();
        float* host_dst = buffer.has_host_memory()
                              ? const_cast<float*>(buffer.host_data())
                              : buffer.allocate_host_memory();
        if (bytes > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            cl::cl_int err = ctx_->loader.clEnqueueReadBuffer(
                ctx_->queue, handle->mem(), cl::CL_TRUE, 0, bytes, host_dst,
                0, nullptr, nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            if (err != cl::CL_SUCCESS) {
                throw std::runtime_error(std::string("OpenCL clEnqueueReadBuffer failed: ") +
                                         cl::error_name(err));
            }
            timing_.d2h_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++transfers_.d2h_transfers;
            transfers_.d2h_bytes += bytes;
        }
        buffer.mark_synced();
    }

    void ensure_host_region_locked(const ImageBuffer& buffer, const Rect& roi) {
        const int32_t W = buffer.width();
        const int32_t H = buffer.height();
        const Rect clamped = roi.empty() ? Rect{0, 0, W, H} : roi.clamped(W, H);
        if (clamped.empty()) {
            return;
        }
        const bool is_full = (clamped.x == 0 && clamped.y == 0 &&
                              clamped.width == W && clamped.height == H);
        if (is_full || !ctx_->loader.clEnqueueReadBufferRect) {
            ensure_host_locked(buffer);
            return;
        }

        const SyncState state = buffer.sync_state();
        if (state != SyncState::DeviceOnly) {
            if (!buffer.has_host_memory() && buffer.byte_size() > 0) {
                buffer.allocate_host_memory();
            }
            return;
        }

        auto handle = match_existing_handle(buffer);
        if (!handle) {
            throw std::runtime_error(
                "OpenCLBackend::ensure_host_region: buffer is DeviceOnly without valid OpenCL handle");
        }

        float* host_dst = buffer.has_host_memory()
                              ? const_cast<float*>(buffer.host_data())
                              : buffer.allocate_host_memory();
        const size_t pixel_bytes = static_cast<size_t>(buffer.channels()) * sizeof(float);
        const size_t row_pitch = static_cast<size_t>(W) * pixel_bytes;
        const size_t origin[3] = {
            static_cast<size_t>(clamped.x) * pixel_bytes,
            static_cast<size_t>(clamped.y),
            0
        };
        const size_t region[3] = {
            static_cast<size_t>(clamped.width) * pixel_bytes,
            static_cast<size_t>(clamped.height),
            1
        };

        const auto t0 = std::chrono::steady_clock::now();
        cl::cl_int err = ctx_->loader.clEnqueueReadBufferRect(
            ctx_->queue, handle->mem(), cl::CL_TRUE,
            origin, origin, region,
            row_pitch, 0, row_pitch, 0,
            host_dst, 0, nullptr, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        if (err != cl::CL_SUCCESS) {
            throw std::runtime_error(std::string("OpenCL clEnqueueReadBufferRect failed: ") +
                                     cl::error_name(err));
        }

        timing_.d2h_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++transfers_.d2h_transfers;
        transfers_.d2h_bytes += static_cast<size_t>(clamped.width) *
                                static_cast<size_t>(clamped.height) * pixel_bytes;
        // Keep SyncState::DeviceOnly since only the requested sub-rect was copied to host.
    }

    void upload_weights_if_needed(float sigma, int32_t radius) {
        const float safe_sigma = std::max(0.1f, sigma);
        if (cached_weight_radius_ == radius &&
            std::fabs(cached_weight_sigma_ - safe_sigma) <= 1e-6f) {
            return;
        }
        const std::vector<float> weights = build_gaussian_weights(safe_sigma, radius);
        const size_t bytes = weights.size() * sizeof(float);
        cl::cl_int err = ctx_->loader.clEnqueueWriteBuffer(
            ctx_->queue, weight_buf_, cl::CL_TRUE, 0, bytes, weights.data(),
            0, nullptr, nullptr);
        if (err != cl::CL_SUCCESS) {
            throw std::runtime_error(std::string("OpenCL weight upload failed: ") + cl::error_name(err));
        }
        cached_weight_radius_ = radius;
        cached_weight_sigma_ = safe_sigma;
    }

    template <typename T>
    void set_arg(cl::cl_kernel kernel, cl::cl_uint index, const T& value) {
        cl::cl_int err = ctx_->loader.clSetKernelArg(kernel, index, sizeof(T), &value);
        if (err != cl::CL_SUCCESS) {
            throw std::runtime_error(std::string("OpenCL clSetKernelArg(idx=") + std::to_string(index) +
                                     ") failed: " + cl::error_name(err));
        }
    }

    void dispatch_2d(cl::cl_kernel kernel, int32_t roi_w, int32_t roi_h) {
        if (roi_w <= 0 || roi_h <= 0) return;
        cl::cl_int err = cl::CL_SUCCESS;
        cl::cl_event ev = nullptr;
        cl::cl_event* ev_ptr = profiling_enabled_ ? &ev : nullptr;
        if (wg_x_ > 0 && wg_y_ > 0) {
            const size_t local[2] = {wg_x_, wg_y_};
            const size_t global[2] = {
                ((static_cast<size_t>(roi_w) + wg_x_ - 1) / wg_x_) * wg_x_,
                ((static_cast<size_t>(roi_h) + wg_y_ - 1) / wg_y_) * wg_y_
            };
            err = ctx_->loader.clEnqueueNDRangeKernel(
                ctx_->queue, kernel, 2, nullptr, global, local, 0, nullptr, ev_ptr);
        } else {
            const size_t global[2] = {static_cast<size_t>(roi_w), static_cast<size_t>(roi_h)};
            err = ctx_->loader.clEnqueueNDRangeKernel(
                ctx_->queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, ev_ptr);
        }
        if (err != cl::CL_SUCCESS) {
            if (ev && ctx_->loader.clReleaseEvent) {
                ctx_->loader.clReleaseEvent(ev);
            }
            throw std::runtime_error(std::string("OpenCL clEnqueueNDRangeKernel failed: ") +
                                     cl::error_name(err));
        }
        if (ev) {
            pending_events_.push_back(ev);
        }
    }

    void collect_pending_events_locked() {
        if (pending_events_.empty()) return;
        for (cl::cl_event ev : pending_events_) {
            if (!ev) continue;
            if (profiling_enabled_ && ctx_->loader.clGetEventProfilingInfo) {
                cl::cl_ulong t_start = 0;
                cl::cl_ulong t_end = 0;
                if (ctx_->loader.clGetEventProfilingInfo(
                        ev, cl::CL_PROFILING_COMMAND_START, sizeof(t_start), &t_start, nullptr) == cl::CL_SUCCESS &&
                    ctx_->loader.clGetEventProfilingInfo(
                        ev, cl::CL_PROFILING_COMMAND_END, sizeof(t_end), &t_end, nullptr) == cl::CL_SUCCESS &&
                    t_end >= t_start) {
                    timing_.gpu_kernel_ms += static_cast<double>(t_end - t_start) * 1e-6;
                }
            }
            if (ctx_->loader.clReleaseEvent) {
                ctx_->loader.clReleaseEvent(ev);
            }
        }
        pending_events_.clear();
    }

    void release_pending_events_locked() {
        for (cl::cl_event ev : pending_events_) {
            if (ev && ctx_ && ctx_->loader.is_loaded() && ctx_->loader.clReleaseEvent) {
                ctx_->loader.clReleaseEvent(ev);
            }
        }
        pending_events_.clear();
    }

    bool available_ = false;
    bool profiling_enabled_ = false;
    std::string device_info_ = "Unavailable";
    std::string unavailability_reason_;

    std::shared_ptr<OpenCLContextHolder> ctx_;
    std::shared_ptr<OpenCLPoolState> pool_;

    cl::cl_program program_ = nullptr;
    cl::cl_kernel k_copy_zero_high_ = nullptr;
    cl::cl_kernel k_blur_h_ = nullptr;
    cl::cl_kernel k_blur_v_split_ = nullptr;
    cl::cl_kernel k_skin_smoothing_ = nullptr;
    cl::cl_kernel k_texture_enhance_ = nullptr;
    cl::cl_kernel k_hydration_ = nullptr;
    cl::cl_kernel k_frequency_merge_ = nullptr;

    cl::cl_mem weight_buf_ = nullptr;
    int32_t cached_weight_radius_ = -1;
    float cached_weight_sigma_ = -1.0f;

    size_t wg_x_ = 16;
    size_t wg_y_ = 16;

    mutable std::mutex exec_mutex_;
    TransferStats transfers_;
    PhaseTimingStats timing_;
    std::vector<cl::cl_event> pending_events_;
};

#else

class DisabledOpenCLBackend final : public ComputeBackend {
public:
    BackendType type() const override { return BackendType::OpenCL; }
    std::string name() const override { return "OpenCL"; }
    std::string device_info() const override { return "Unavailable (disabled at build time)"; }
    bool is_available() const override { return false; }
    std::string unavailability_reason() const override {
        return "OpenCL backend was disabled at build time (PORTRAITFLOW_ENABLE_OPENCL=0).";
    }

    ImagePtr create_buffer(int32_t, int32_t, HostBufferPool&, bool) override {
        throw std::runtime_error(unavailability_reason());
    }
    void ensure_device(const ImageBuffer&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void ensure_host(const ImageBuffer&) override {
        throw std::runtime_error(unavailability_reason());
    }
    MemoryStats device_memory_stats() const override { return MemoryStats{}; }
    TransferStats transfer_stats() const override { return TransferStats{}; }
    void reset_stats() override {}
    void clear_pool() override {}
    void synchronize() override {}

    void frequency_split(const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                         const FrequencySplitParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void skin_smoothing(const ImageBuffer&, const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                        const SkinSmoothingParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void texture_enhance(const ImageBuffer&, const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                         const TextureEnhanceParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void hydration(const ImageBuffer&, const ImageBuffer&, ImageBuffer&, ImageBuffer&,
                   const HydrationParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void frequency_merge(const ImageBuffer&, const ImageBuffer&, ImageBuffer&,
                         const FrequencyMergeParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
};

#endif

}  // namespace

std::unique_ptr<ComputeBackend> create_opencl_backend() {
#if PORTRAITFLOW_ENABLE_OPENCL
    return std::make_unique<OpenCLBackend>();
#else
    return std::make_unique<DisabledOpenCLBackend>();
#endif
}

}  // namespace portraitflow
