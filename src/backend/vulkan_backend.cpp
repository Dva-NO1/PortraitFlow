#include "portraitflow/backend.hpp"
#include "portraitflow/tiling.hpp"

#if !defined(PORTRAITFLOW_ENABLE_VULKAN)
#define PORTRAITFLOW_ENABLE_VULKAN 1
#endif

#if PORTRAITFLOW_ENABLE_VULKAN
#include "backend/shaders/vulkan_spv_shaders.hpp"
#include "backend/vulkan_loader.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace portraitflow {
namespace {

#if PORTRAITFLOW_ENABLE_VULKAN

#ifndef VK_API_VERSION_1_1
#define VK_API_VERSION_1_1 VK_MAKE_VERSION(1, 1, 0)
#endif
#ifndef VK_API_VERSION_1_2
#define VK_API_VERSION_1_2 VK_MAKE_VERSION(1, 2, 0)
#endif
#ifndef VK_API_VERSION_MAJOR
#define VK_API_VERSION_MAJOR(version) VK_VERSION_MAJOR(version)
#endif
#ifndef VK_API_VERSION_MINOR
#define VK_API_VERSION_MINOR(version) VK_VERSION_MINOR(version)
#endif
#ifndef VK_API_VERSION_PATCH
#define VK_API_VERSION_PATCH(version) VK_VERSION_PATCH(version)
#endif

constexpr uint32_t kMaxGaussianRadius = 48;
constexpr size_t kMaxWeightCount = 2 * kMaxGaussianRadius + 1;
constexpr size_t kMaxParamEntries = 512;
constexpr size_t kParamEntryFloats = 8;
constexpr size_t kParamBufBytes = kMaxParamEntries * kParamEntryFloats * sizeof(float);
constexpr uint32_t kMaxStageBuffers = 6;
constexpr uint32_t kDescriptorPoolMaxSets = 4096;
constexpr uint32_t kDescriptorPoolMaxStorageBuffers = 16384;
constexpr uint32_t kTimestampQueryPoolSize = 512;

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

// Push-constant blocks matching GLSL std430 layouts byte-for-byte.
struct PushCopyZeroHigh {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
};
static_assert(sizeof(PushCopyZeroHigh) == 20, "PushCopyZeroHigh size mismatch");

struct PushGaussianBlurH {
    int32_t width;
    int32_t radius;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
};
static_assert(sizeof(PushGaussianBlurH) == 24, "PushGaussianBlurH size mismatch");

struct PushGaussianBlurVSplit {
    int32_t width;
    int32_t height;
    int32_t radius;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
};
static_assert(sizeof(PushGaussianBlurVSplit) == 28, "PushGaussianBlurVSplit size mismatch");

struct PushSkinSmoothing {
    int32_t width;
    int32_t height;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    int32_t radius;
    float inv_2sp;
    float inv_2rg;
    float strength;
    float detail_preserve;
    float skin_protect;
};
static_assert(sizeof(PushSkinSmoothing) == 48, "PushSkinSmoothing size mismatch");

struct PushTextureEnhance {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    float strength;
    float micro_contrast;
    float halo_k;
};
static_assert(sizeof(PushTextureEnhance) == 32, "PushTextureEnhance size mismatch");

struct PushHydration {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    float strength;
    float glow;
    float warmth;
};
static_assert(sizeof(PushHydration) == 32, "PushHydration size mismatch");

struct PushFrequencyMerge {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    float opacity;
};
static_assert(sizeof(PushFrequencyMerge) == 24, "PushFrequencyMerge size mismatch");

struct PushColorOp {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    int32_t kind;
    int32_t has_mask;
    float p0;
    float p1;
    float p2;
    float p3;
    float p4;
};
static_assert(sizeof(PushColorOp) == 48, "PushColorOp size mismatch");

struct PushWarpBicubic {
    int32_t width;
    int32_t height;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    int32_t num_pts;
};
static_assert(sizeof(PushWarpBicubic) == 28, "PushWarpBicubic size mismatch");

struct PushFusedFreq {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    int32_t num_ops;
    int32_t do_merge;
    float merge_opacity;
};
static_assert(sizeof(PushFusedFreq) == 32, "PushFusedFreq size mismatch");

struct PushFusedColor {
    int32_t width;
    int32_t roi_x;
    int32_t roi_y;
    int32_t roi_w;
    int32_t roi_h;
    int32_t num_ops;
    int32_t has_mask;
};
static_assert(sizeof(PushFusedColor) == 28, "PushFusedColor size mismatch");

// Holds Vulkan loader, instance, physical device, and logical device so live
// DeviceBufferHandles can safely free VkBuffer/VkDeviceMemory even if an ImageBuffer
// outlives VulkanBackend.
struct VulkanContextHolder {
    vk::VulkanLoader loader;  // Declared first so it unloads last.
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue compute_queue = VK_NULL_HANDLE;
    uint32_t compute_queue_family = UINT32_MAX;
    VkPhysicalDeviceMemoryProperties mem_props{};

    ~VulkanContextHolder() {
        if (device != VK_NULL_HANDLE && loader.is_device_loaded()) {
            if (loader.vkDeviceWaitIdle) {
                loader.vkDeviceWaitIdle(device);
            }
            if (loader.vkDestroyDevice) {
                loader.vkDestroyDevice(device, nullptr);
            }
            device = VK_NULL_HANDLE;
            loader.clear_device_procs();
        }
        if (instance != VK_NULL_HANDLE && loader.is_instance_loaded()) {
            if (loader.vkDestroyInstance) {
                loader.vkDestroyInstance(instance, nullptr);
            }
            instance = VK_NULL_HANDLE;
        }
    }

    uint32_t find_memory_type(uint32_t type_filter,
                              VkMemoryPropertyFlags required_flags,
                              VkMemoryPropertyFlags avoid_flags) const {
        // First pass: match required_flags and avoid unwanted flags (e.g. avoid BAR for pure VRAM).
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_filter & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
            if ((flags & required_flags) == required_flags && (flags & avoid_flags) == 0) {
                return i;
            }
        }
        // Second pass: match required_flags without avoiding flags (e.g. UMA/iGPU/CPU).
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_filter & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
            if ((flags & required_flags) == required_flags) {
                return i;
            }
        }
        return UINT32_MAX;
    }
};

struct VulkanRawBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    size_t requested_bytes = 0;
};

struct VulkanPoolState {
    explicit VulkanPoolState(std::shared_ptr<VulkanContextHolder> ctx_in)
        : ctx(std::move(ctx_in)) {}

    ~VulkanPoolState() { stop_and_clear(); }

    VulkanRawBuffer acquire_raw(size_t bytes) {
        if (bytes == 0 || !ctx || ctx->device == VK_NULL_HANDLE) {
            return {};
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = free_lists.find(bytes);
            if (it != free_lists.end() && !it->second.empty()) {
                VulkanRawBuffer buf = it->second.back();
                it->second.pop_back();
                ++stats.pool_hits;
                ++stats.in_use_buffers;
                return buf;
            }
        }

        VkBufferCreateInfo buf_ci{};
        buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_ci.size = static_cast<VkDeviceSize>(bytes);
        buf_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buffer = VK_NULL_HANDLE;
        VkResult res = ctx->loader.vkCreateBuffer(ctx->device, &buf_ci, nullptr, &buffer);
        if (res != VK_SUCCESS || buffer == VK_NULL_HANDLE) {
            throw std::runtime_error(std::string("Vulkan vkCreateBuffer failed: ") +
                                     vk::vk_result_name(res));
        }

        VkMemoryRequirements mem_req{};
        ctx->loader.vkGetBufferMemoryRequirements(ctx->device, buffer, &mem_req);
        const uint32_t mem_type = ctx->find_memory_type(
            mem_req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (mem_type == UINT32_MAX) {
            ctx->loader.vkDestroyBuffer(ctx->device, buffer, nullptr);
            throw std::runtime_error("Vulkan failed to find DEVICE_LOCAL memory type for buffer");
        }

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.allocationSize = mem_req.size;
        alloc_info.memoryTypeIndex = mem_type;

        VkDeviceMemory memory = VK_NULL_HANDLE;
        res = ctx->loader.vkAllocateMemory(ctx->device, &alloc_info, nullptr, &memory);
        if (res != VK_SUCCESS || memory == VK_NULL_HANDLE) {
            // Evict idle pooled buffers of other sizes and retry DEVICE_LOCAL first.
            clear_free();
            res = ctx->loader.vkAllocateMemory(ctx->device, &alloc_info, nullptr, &memory);
        }
        if (res != VK_SUCCESS || memory == VK_NULL_HANDLE) {
            // Graceful fallback to shared HOST_VISIBLE | HOST_COHERENT heap if dedicated VRAM is full.
            const uint32_t fallback_type = ctx->find_memory_type(
                mem_req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (fallback_type != UINT32_MAX && fallback_type != mem_type) {
                alloc_info.memoryTypeIndex = fallback_type;
                res = ctx->loader.vkAllocateMemory(ctx->device, &alloc_info, nullptr, &memory);
            }
        }
        if (res != VK_SUCCESS || memory == VK_NULL_HANDLE) {
            ctx->loader.vkDestroyBuffer(ctx->device, buffer, nullptr);
            throw std::runtime_error(std::string("Vulkan vkAllocateMemory failed: ") +
                                     vk::vk_result_name(res));
        }

        res = ctx->loader.vkBindBufferMemory(ctx->device, buffer, memory, 0);
        if (res != VK_SUCCESS) {
            ctx->loader.vkDestroyBuffer(ctx->device, buffer, nullptr);
            ctx->loader.vkFreeMemory(ctx->device, memory, nullptr);
            throw std::runtime_error(std::string("Vulkan vkBindBufferMemory failed: ") +
                                     vk::vk_result_name(res));
        }

        std::lock_guard<std::mutex> lock(mutex);
        ++stats.pool_misses;
        ++stats.total_allocations;
        ++stats.in_use_buffers;
        stats.current_bytes += bytes;
        if (stats.current_bytes > stats.peak_bytes) {
            stats.peak_bytes = stats.current_bytes;
        }
        return VulkanRawBuffer{buffer, memory, bytes};
    }

    void release_raw(VulkanRawBuffer raw) {
        if (raw.buffer == VK_NULL_HANDLE && raw.memory == VK_NULL_HANDLE) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (stats.in_use_buffers > 0) {
            --stats.in_use_buffers;
        }
        if (accepting_returns) {
            free_lists[raw.requested_bytes].push_back(raw);
            return;
        }
        destroy_raw_locked(raw);
        if (stats.current_bytes >= raw.requested_bytes) {
            stats.current_bytes -= raw.requested_bytes;
        } else {
            stats.current_bytes = 0;
        }
    }

    void clear_free() {
        std::lock_guard<std::mutex> lock(mutex);
        if (ctx && ctx->device != VK_NULL_HANDLE && ctx->loader.is_device_loaded() &&
            ctx->loader.vkDeviceWaitIdle) {
            ctx->loader.vkDeviceWaitIdle(ctx->device);
        }
        for (auto& kv : free_lists) {
            for (const VulkanRawBuffer& raw : kv.second) {
                destroy_raw_locked(raw);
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

    void destroy_raw_locked(const VulkanRawBuffer& raw) const {
        if (!ctx || ctx->device == VK_NULL_HANDLE || !ctx->loader.is_device_loaded()) return;
        if (raw.buffer != VK_NULL_HANDLE && ctx->loader.vkDestroyBuffer) {
            ctx->loader.vkDestroyBuffer(ctx->device, raw.buffer, nullptr);
        }
        if (raw.memory != VK_NULL_HANDLE && ctx->loader.vkFreeMemory) {
            ctx->loader.vkFreeMemory(ctx->device, raw.memory, nullptr);
        }
    }

    std::shared_ptr<VulkanContextHolder> ctx;
    mutable std::mutex mutex;
    std::unordered_map<size_t, std::vector<VulkanRawBuffer>> free_lists;
    MemoryStats stats;
    bool accepting_returns = true;
};

class VulkanBufferHandle final : public DeviceBufferHandle {
public:
    VulkanBufferHandle(VulkanRawBuffer raw,
                       std::weak_ptr<VulkanPoolState> pool,
                       std::shared_ptr<VulkanContextHolder> ctx)
        : raw_(raw), pool_(std::move(pool)), ctx_(std::move(ctx)) {}

    ~VulkanBufferHandle() override {
        if (raw_.buffer == VK_NULL_HANDLE && raw_.memory == VK_NULL_HANDLE) return;
        if (auto p = pool_.lock()) {
            p->release_raw(raw_);
        } else if (ctx_ && ctx_->device != VK_NULL_HANDLE && ctx_->loader.is_device_loaded()) {
            if (raw_.buffer != VK_NULL_HANDLE && ctx_->loader.vkDestroyBuffer) {
                ctx_->loader.vkDestroyBuffer(ctx_->device, raw_.buffer, nullptr);
            }
            if (raw_.memory != VK_NULL_HANDLE && ctx_->loader.vkFreeMemory) {
                ctx_->loader.vkFreeMemory(ctx_->device, raw_.memory, nullptr);
            }
        }
        raw_ = {};
    }

    size_t byte_size() const override { return raw_.requested_bytes; }
    BackendType backend() const override { return BackendType::Vulkan; }

    VkBuffer buffer() const { return raw_.buffer; }
    VkDevice device() const { return ctx_ ? ctx_->device : VK_NULL_HANDLE; }

private:
    VulkanRawBuffer raw_;
    std::weak_ptr<VulkanPoolState> pool_;
    std::shared_ptr<VulkanContextHolder> ctx_;
};

struct ComputePipelineEntry {
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_buffers = 0;
    uint32_t push_size = 0;
};

class VulkanBackend final : public ComputeBackend {
public:
    VulkanBackend() { initialize(); }

    ~VulkanBackend() override { cleanup_resources(); }

    BackendType type() const override { return BackendType::Vulkan; }
    std::string name() const override { return "Vulkan"; }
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

    uint64_t device_memory_budget_bytes() const override {
        return device_local_bytes_;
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
        timing_.has_gpu_kernel_timing = timestamp_enabled_;
        if (pool_) {
            pool_->reset_stats();
        }
    }

    void clear_pool() override {
        std::lock_guard<std::mutex> lock(exec_mutex_);
        if (available_ && ctx_ && ctx_->device != VK_NULL_HANDLE) {
            if (batch_active_) {
                flush_and_wait_locked();
            }
            if (ctx_->loader.vkDeviceWaitIdle) {
                ctx_->loader.vkDeviceWaitIdle(ctx_->device);
            }
            release_staging_buffer_locked();
        }
        if (pool_) {
            pool_->clear_free();
        }
    }

    void synchronize() override {
        if (!available_ || !ctx_ || ctx_->device == VK_NULL_HANDLE) return;
        std::lock_guard<std::mutex> lock(exec_mutex_);
        if (batch_active_) {
            flush_and_wait_locked();
        }
    }

    void frequency_split(const ImageBuffer& src,
                         ImageBuffer& out_low,
                         ImageBuffer& out_high,
                         const FrequencySplitParams& params,
                         int32_t tile_size,
                         const Rect& roi) override {
        require_available("frequency_split");
        validate_dimensions(src, out_low, "VulkanBackend::frequency_split");
        validate_dimensions(src, out_high, "VulkanBackend::frequency_split");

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

        const int32_t r = std::min<int32_t>(
            static_cast<int32_t>(kMaxGaussianRadius),
            resolve_gaussian_radius(params.sigma, params.radius));

        if (r <= 0) {
            const VkDescriptorBufferInfo bufs[3] = {
                make_buf_info(src_h->buffer()),
                make_buf_info(low_h->buffer()),
                make_buf_info(high_h->buffer())
            };
            begin_stage_locked(pipe_copy_zero_high_, bufs, 3);
            for (const Tile& tile : tiles) {
                const Rect& rect = tile.output_rect;
                const PushCopyZeroHigh pc{W, rect.x, rect.y, rect.width, rect.height};
                dispatch_tile_locked(pipe_copy_zero_high_, &pc, sizeof(pc), rect.width, rect.height);
            }
            out_low.mark_device_modified();
            out_high.mark_device_modified();
            return;
        }

        upload_weights_if_needed_locked(params.sigma, r);

        auto tmp_h = acquire_device_handle(src.byte_size());

        const int32_t y_start = std::max<int32_t>(0, target_roi.y - r);
        const int32_t y_end = std::min<int32_t>(H, target_roi.bottom() + r);
        const int32_t h_pass_h = y_end - y_start;

        const VkDescriptorBufferInfo bufs_h[3] = {
            make_buf_info(src_h->buffer()),
            make_buf_info(tmp_h->buffer()),
            make_buf_info(weight_buf_)
        };
        const PushGaussianBlurH pc_h{W, r, target_roi.x, y_start, target_roi.width, h_pass_h};
        begin_stage_locked(pipe_blur_h_, bufs_h, 3);
        dispatch_tile_locked(pipe_blur_h_, &pc_h, sizeof(pc_h), target_roi.width, h_pass_h);

        const VkDescriptorBufferInfo bufs_v[5] = {
            make_buf_info(src_h->buffer()),
            make_buf_info(tmp_h->buffer()),
            make_buf_info(low_h->buffer()),
            make_buf_info(high_h->buffer()),
            make_buf_info(weight_buf_)
        };
        begin_stage_locked(pipe_blur_v_split_, bufs_v, 5);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushGaussianBlurVSplit pc_v{W, H, r, rect.x, rect.y, rect.width, rect.height};
            dispatch_tile_locked(pipe_blur_v_split_, &pc_v, sizeof(pc_v), rect.width, rect.height);
        }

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
        validate_dimensions(in_low, in_high, "VulkanBackend::skin_smoothing");
        validate_dimensions(in_low, out_low, "VulkanBackend::skin_smoothing");
        validate_dimensions(in_low, out_high, "VulkanBackend::skin_smoothing");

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

        const VkDescriptorBufferInfo bufs[4] = {
            make_buf_info(in_low_h->buffer()),
            make_buf_info(in_high_h->buffer()),
            make_buf_info(out_low_h->buffer()),
            make_buf_info(out_high_h->buffer())
        };
        begin_stage_locked(pipe_skin_smoothing_, bufs, 4);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushSkinSmoothing pc{
                W, H, rect.x, rect.y, rect.width, rect.height,
                r, inv_2sp, inv_2rg, strength, detail_preserve, skin_protect
            };
            dispatch_tile_locked(pipe_skin_smoothing_, &pc, sizeof(pc), rect.width, rect.height);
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
        validate_dimensions(in_low, in_high, "VulkanBackend::texture_enhance");
        validate_dimensions(in_low, out_low, "VulkanBackend::texture_enhance");
        validate_dimensions(in_low, out_high, "VulkanBackend::texture_enhance");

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

        const VkDescriptorBufferInfo bufs[4] = {
            make_buf_info(in_low_h->buffer()),
            make_buf_info(in_high_h->buffer()),
            make_buf_info(out_low_h->buffer()),
            make_buf_info(out_high_h->buffer())
        };
        begin_stage_locked(pipe_texture_enhance_, bufs, 4);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushTextureEnhance pc{
                W, rect.x, rect.y, rect.width, rect.height,
                strength, micro_contrast, halo_k
            };
            dispatch_tile_locked(pipe_texture_enhance_, &pc, sizeof(pc), rect.width, rect.height);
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
        validate_dimensions(in_low, in_high, "VulkanBackend::hydration");
        validate_dimensions(in_low, out_low, "VulkanBackend::hydration");
        validate_dimensions(in_low, out_high, "VulkanBackend::hydration");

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

        const VkDescriptorBufferInfo bufs[4] = {
            make_buf_info(in_low_h->buffer()),
            make_buf_info(in_high_h->buffer()),
            make_buf_info(out_low_h->buffer()),
            make_buf_info(out_high_h->buffer())
        };
        begin_stage_locked(pipe_hydration_, bufs, 4);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushHydration pc{
                W, rect.x, rect.y, rect.width, rect.height,
                strength, glow, warmth
            };
            dispatch_tile_locked(pipe_hydration_, &pc, sizeof(pc), rect.width, rect.height);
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
        validate_dimensions(in_low, in_high, "VulkanBackend::frequency_merge");
        validate_dimensions(in_low, out_image, "VulkanBackend::frequency_merge");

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

        const VkDescriptorBufferInfo bufs[3] = {
            make_buf_info(in_low_h->buffer()),
            make_buf_info(in_high_h->buffer()),
            make_buf_info(out_h->buffer())
        };
        begin_stage_locked(pipe_frequency_merge_, bufs, 3);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushFrequencyMerge pc{W, rect.x, rect.y, rect.width, rect.height, opacity};
            dispatch_tile_locked(pipe_frequency_merge_, &pc, sizeof(pc), rect.width, rect.height);
        }

        out_image.mark_device_modified();
    }

    void skin_tone(const ImageBuffer& src,
                   const ImageBuffer* mask,
                   ImageBuffer& out_image,
                   const SkinToneParams& params,
                   int32_t tile_size,
                   const Rect& roi) override {
        execute_color_op("skin_tone", src, mask, out_image, 0,
                         params.hue_shift, params.warmth, params.saturation,
                         params.evenness, params.skin_protect, tile_size, roi);
    }

    void whitening(const ImageBuffer& src,
                   const ImageBuffer* mask,
                   ImageBuffer& out_image,
                   const WhiteningParams& params,
                   int32_t tile_size,
                   const Rect& roi) override {
        execute_color_op("whitening", src, mask, out_image, 1,
                         params.strength, params.deyellow, params.skin_protect,
                         0.0f, 0.0f, tile_size, roi);
    }

    void rosiness(const ImageBuffer& src,
                  const ImageBuffer* mask,
                  ImageBuffer& out_image,
                  const RosinessParams& params,
                  int32_t tile_size,
                  const Rect& roi) override {
        execute_color_op("rosiness", src, mask, out_image, 2,
                         params.strength, params.cheek_focus, params.skin_protect,
                         0.0f, 0.0f, tile_size, roi);
    }

    void brightening(const ImageBuffer& src,
                     const ImageBuffer* mask,
                     ImageBuffer& out_image,
                     const BrighteningParams& params,
                     int32_t tile_size,
                     const Rect& roi) override {
        execute_color_op("brightening", src, mask, out_image, 3,
                         params.strength, params.shadow_lift, params.highlight_protect,
                         params.skin_protect, 0.0f, tile_size, roi);
    }

    void warp_bicubic(const ImageBuffer& src,
                      ImageBuffer& out_image,
                      const WarpParams& params,
                      int32_t tile_size,
                      const Rect& roi) override {
        require_available("warp_bicubic");
        validate_dimensions(src, out_image, "VulkanBackend::warp_bicubic");

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const int32_t num_pts = static_cast<int32_t>(params.control_points.size());
        std::vector<float> ctrl_data;
        if (num_pts > 0) {
            ctrl_data.resize(static_cast<size_t>(num_pts) * kParamEntryFloats, 0.0f);
            for (int32_t i = 0; i < num_pts; ++i) {
                const WarpControlPoint& cp = params.control_points[static_cast<size_t>(i)];
                const size_t base = static_cast<size_t>(i) * kParamEntryFloats;
                ctrl_data[base + 0] = cp.src_x;
                ctrl_data[base + 1] = cp.src_y;
                ctrl_data[base + 2] = cp.dst_x;
                ctrl_data[base + 3] = cp.dst_y;
                ctrl_data[base + 4] = cp.radius;
                ctrl_data[base + 5] = cp.weight;
            }
        }

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto src_h = ensure_device_locked(src);
        auto out_h = ensure_device_output_locked(out_image);
        ParamBinding param_binding = upload_param_data_locked(
            ctrl_data.empty() ? nullptr : ctrl_data.data(),
            ctrl_data.size() * sizeof(float));

        const VkDescriptorBufferInfo bufs[3] = {
            make_buf_info(src_h->buffer()),
            make_buf_info(out_h->buffer()),
            make_buf_info(param_binding.buffer)
        };
        begin_stage_locked(pipe_warp_bicubic_, bufs, 3);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushWarpBicubic pc{W, H, rect.x, rect.y, rect.width, rect.height, num_pts};
            dispatch_tile_locked(pipe_warp_bicubic_, &pc, sizeof(pc), rect.width, rect.height);
        }
        if (param_binding.oversized_handle && batch_active_) {
            flush_and_wait_locked();
        }

        out_image.mark_device_modified();
    }

    void fused_freq_pipeline(const ImageBuffer& in_low,
                             const ImageBuffer& in_high,
                             const std::vector<FusedFreqOp>& ops,
                             const FrequencyMergeParams* merge_params,
                             ImageBuffer* out_low,
                             ImageBuffer* out_high,
                             ImageBuffer* out_image,
                             int32_t tile_size,
                             const Rect& roi) override {
        require_available("fused_freq_pipeline");
        validate_dimensions(in_low, in_high, "VulkanBackend::fused_freq_pipeline");

        const bool do_merge = (merge_params != nullptr);
        if (do_merge) {
            if (!out_image) {
                throw std::runtime_error(
                    "VulkanBackend::fused_freq_pipeline: out_image is null when merge_params is set");
            }
            validate_dimensions(in_low, *out_image, "VulkanBackend::fused_freq_pipeline");
        } else {
            if (!out_low || !out_high) {
                throw std::runtime_error(
                    "VulkanBackend::fused_freq_pipeline: out_low/out_high is null when merge_params is null");
            }
            validate_dimensions(in_low, *out_low, "VulkanBackend::fused_freq_pipeline");
            validate_dimensions(in_low, *out_high, "VulkanBackend::fused_freq_pipeline");
        }

        const int32_t W = in_low.width();
        const int32_t H = in_low.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const int32_t num_ops = static_cast<int32_t>(ops.size());
        std::vector<float> op_data;
        if (num_ops > 0) {
            op_data.resize(static_cast<size_t>(num_ops) * kParamEntryFloats, 0.0f);
            for (int32_t i = 0; i < num_ops; ++i) {
                const FusedFreqOp& op = ops[static_cast<size_t>(i)];
                const size_t base = static_cast<size_t>(i) * kParamEntryFloats;
                op_data[base + 0] = static_cast<float>(static_cast<int32_t>(op.kind));
                if (op.kind == FusedFreqOp::Kind::TextureEnhance) {
                    op_data[base + 1] = op.texture.strength;
                    op_data[base + 2] = op.texture.micro_contrast;
                    op_data[base + 3] = std::max(0.0f, op.texture.halo_limit) * 8.0f;
                } else {
                    op_data[base + 1] = clampf(op.hydration.strength, 0.0f, 1.0f);
                    op_data[base + 2] = clampf(op.hydration.glow, 0.0f, 1.0f);
                    op_data[base + 3] = op.hydration.warmth;
                }
            }
        }

        const float merge_opacity = do_merge ? clampf(merge_params->opacity, 0.0f, 1.0f) : 0.0f;

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto in_low_h = ensure_device_locked(in_low);
        auto in_high_h = ensure_device_locked(in_high);

        std::shared_ptr<VulkanBufferHandle> out_low_h;
        std::shared_ptr<VulkanBufferHandle> out_high_h;
        std::shared_ptr<VulkanBufferHandle> out_img_h;
        if (do_merge) {
            out_img_h = ensure_device_output_locked(*out_image);
        } else {
            out_low_h = ensure_device_output_locked(*out_low);
            out_high_h = ensure_device_output_locked(*out_high);
        }

        ParamBinding param_binding = upload_param_data_locked(
            op_data.empty() ? nullptr : op_data.data(),
            op_data.size() * sizeof(float));

        const VkBuffer low_buf = out_low_h ? out_low_h->buffer() : out_img_h->buffer();
        const VkBuffer high_buf = out_high_h ? out_high_h->buffer() : out_img_h->buffer();
        const VkBuffer img_buf = out_img_h ? out_img_h->buffer() : out_low_h->buffer();

        const VkDescriptorBufferInfo bufs[6] = {
            make_buf_info(in_low_h->buffer()),
            make_buf_info(in_high_h->buffer()),
            make_buf_info(low_buf),
            make_buf_info(high_buf),
            make_buf_info(img_buf),
            make_buf_info(param_binding.buffer)
        };
        begin_stage_locked(pipe_fused_freq_, bufs, 6);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushFusedFreq pc{
                W, rect.x, rect.y, rect.width, rect.height,
                num_ops, do_merge ? 1 : 0, merge_opacity
            };
            dispatch_tile_locked(pipe_fused_freq_, &pc, sizeof(pc), rect.width, rect.height);
        }
        if (param_binding.oversized_handle && batch_active_) {
            flush_and_wait_locked();
        }

        if (do_merge) {
            out_image->mark_device_modified();
        } else {
            out_low->mark_device_modified();
            out_high->mark_device_modified();
        }
    }

    void fused_color_pipeline(const ImageBuffer& src,
                              const ImageBuffer* mask,
                              const std::vector<FusedColorOp>& ops,
                              ImageBuffer& out_image,
                              int32_t tile_size,
                              const Rect& roi) override {
        require_available("fused_color_pipeline");
        validate_dimensions(src, out_image, "VulkanBackend::fused_color_pipeline");
        if (mask != nullptr) {
            validate_dimensions(src, *mask, "VulkanBackend::fused_color_pipeline");
        }

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        const int32_t num_ops = static_cast<int32_t>(ops.size());
        std::vector<float> op_data;
        if (num_ops > 0) {
            op_data.resize(static_cast<size_t>(num_ops) * kParamEntryFloats, 0.0f);
            for (int32_t i = 0; i < num_ops; ++i) {
                const FusedColorOp& op = ops[static_cast<size_t>(i)];
                const size_t base = static_cast<size_t>(i) * kParamEntryFloats;
                op_data[base + 0] = static_cast<float>(static_cast<int32_t>(op.kind));
                switch (op.kind) {
                    case FusedColorOp::Kind::SkinTone:
                        op_data[base + 1] = op.skin_tone.hue_shift;
                        op_data[base + 2] = op.skin_tone.warmth;
                        op_data[base + 3] = op.skin_tone.saturation;
                        op_data[base + 4] = op.skin_tone.evenness;
                        op_data[base + 5] = op.skin_tone.skin_protect;
                        break;
                    case FusedColorOp::Kind::Whitening:
                        op_data[base + 1] = op.whitening.strength;
                        op_data[base + 2] = op.whitening.deyellow;
                        op_data[base + 3] = op.whitening.skin_protect;
                        break;
                    case FusedColorOp::Kind::Rosiness:
                        op_data[base + 1] = op.rosiness.strength;
                        op_data[base + 2] = op.rosiness.cheek_focus;
                        op_data[base + 3] = op.rosiness.skin_protect;
                        break;
                    case FusedColorOp::Kind::Brightening:
                        op_data[base + 1] = op.brightening.strength;
                        op_data[base + 2] = op.brightening.shadow_lift;
                        op_data[base + 3] = op.brightening.highlight_protect;
                        op_data[base + 4] = op.brightening.skin_protect;
                        break;
                }
            }
        }

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto src_h = ensure_device_locked(src);
        std::shared_ptr<VulkanBufferHandle> mask_h;
        if (mask != nullptr) {
            mask_h = ensure_device_locked(*mask);
        }
        auto out_h = ensure_device_output_locked(out_image);

        ParamBinding param_binding = upload_param_data_locked(
            op_data.empty() ? nullptr : op_data.data(),
            op_data.size() * sizeof(float));

        const int32_t has_mask = mask_h ? 1 : 0;
        const VkDescriptorBufferInfo bufs[4] = {
            make_buf_info(src_h->buffer()),
            make_buf_info(mask_h ? mask_h->buffer() : src_h->buffer()),
            make_buf_info(out_h->buffer()),
            make_buf_info(param_binding.buffer)
        };
        begin_stage_locked(pipe_fused_color_, bufs, 4);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushFusedColor pc{W, rect.x, rect.y, rect.width, rect.height, num_ops, has_mask};
            dispatch_tile_locked(pipe_fused_color_, &pc, sizeof(pc), rect.width, rect.height);
        }
        if (param_binding.oversized_handle && batch_active_) {
            flush_and_wait_locked();
        }

        out_image.mark_device_modified();
    }

private:
    static VkDescriptorBufferInfo make_buf_info(VkBuffer buffer) {
        VkDescriptorBufferInfo info{};
        info.buffer = buffer;
        info.offset = 0;
        info.range = VK_WHOLE_SIZE;
        return info;
    }

    static void check_vk(VkResult res, const char* op) {
        if (res != VK_SUCCESS) {
            throw std::runtime_error(std::string("Vulkan ") + op + " failed: " +
                                     vk::vk_result_name(res) + " (" + std::to_string(res) + ")");
        }
    }

    void fail_init(const std::string& reason) {
        unavailability_reason_ = reason;
        device_info_ = "Unavailable (" + reason + ")";
        available_ = false;
        cleanup_resources();
    }

    void initialize() {
        ctx_ = std::make_shared<VulkanContextHolder>();

        std::string load_err;
        if (!ctx_->loader.load_global(&load_err)) {
            fail_init(load_err);
            return;
        }

        uint32_t loader_api_version = VK_API_VERSION_1_0;
        if (ctx_->loader.vkEnumerateInstanceVersion) {
            VkResult ver_res = ctx_->loader.vkEnumerateInstanceVersion(&loader_api_version);
            if (ver_res != VK_SUCCESS) {
                loader_api_version = VK_API_VERSION_1_0;
            }
        }

        uint32_t target_api_version = VK_API_VERSION_1_1;
        if (loader_api_version >= VK_API_VERSION_1_2) {
            target_api_version = VK_API_VERSION_1_2;
        } else if (loader_api_version < VK_API_VERSION_1_1) {
            fail_init("Vulkan loader version < 1.1 is unsupported for compute SPIR-V");
            return;
        }

        std::vector<const char*> instance_exts;
        VkInstanceCreateFlags instance_flags = 0;
#if defined(__APPLE__)
        if (ctx_->loader.vkEnumerateInstanceExtensionProperties) {
            uint32_t ext_count = 0;
            if (ctx_->loader.vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr) == VK_SUCCESS &&
                ext_count > 0) {
                std::vector<VkExtensionProperties> exts(ext_count);
                if (ctx_->loader.vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, exts.data()) == VK_SUCCESS) {
                    for (const auto& ep : exts) {
                        if (std::strcmp(ep.extensionName, "VK_KHR_portability_enumeration") == 0) {
                            instance_exts.push_back("VK_KHR_portability_enumeration");
                            instance_flags |= 0x00000001u;  // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
                            break;
                        }
                    }
                }
            }
        }
#endif

        VkApplicationInfo app_info{};
        app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = "PortraitFlow";
        app_info.applicationVersion = 1;
        app_info.pEngineName = "PortraitFlow";
        app_info.engineVersion = 1;
        app_info.apiVersion = target_api_version;

        VkInstanceCreateInfo inst_ci{};
        inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        inst_ci.flags = instance_flags;
        inst_ci.pApplicationInfo = &app_info;
        inst_ci.enabledExtensionCount = static_cast<uint32_t>(instance_exts.size());
        inst_ci.ppEnabledExtensionNames = instance_exts.empty() ? nullptr : instance_exts.data();

        VkResult res = ctx_->loader.vkCreateInstance(&inst_ci, nullptr, &ctx_->instance);
        if (res == VK_ERROR_INCOMPATIBLE_DRIVER && target_api_version > VK_API_VERSION_1_1) {
            app_info.apiVersion = VK_API_VERSION_1_1;
            res = ctx_->loader.vkCreateInstance(&inst_ci, nullptr, &ctx_->instance);
        }
        if (res != VK_SUCCESS || ctx_->instance == VK_NULL_HANDLE) {
            fail_init(std::string("vkCreateInstance failed: ") + vk::vk_result_name(res));
            return;
        }

        if (!ctx_->loader.load_instance_procs(ctx_->instance, &load_err)) {
            fail_init(load_err);
            return;
        }

        uint32_t phys_count = 0;
        res = ctx_->loader.vkEnumeratePhysicalDevices(ctx_->instance, &phys_count, nullptr);
        if (res != VK_SUCCESS || phys_count == 0) {
            fail_init("No Vulkan physical devices found");
            return;
        }
        std::vector<VkPhysicalDevice> phys_devices(phys_count, VK_NULL_HANDLE);
        res = ctx_->loader.vkEnumeratePhysicalDevices(ctx_->instance, &phys_count, phys_devices.data());
        if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
            fail_init(std::string("vkEnumeratePhysicalDevices failed: ") + vk::vk_result_name(res));
            return;
        }

        struct Candidate {
            VkPhysicalDevice device = VK_NULL_HANDLE;
            VkPhysicalDeviceProperties props{};
            VkPhysicalDeviceMemoryProperties mem_props{};
            uint32_t compute_qf = UINT32_MAX;
            uint32_t timestamp_valid_bits = 0;
            uint64_t device_local_bytes = 0;
            int64_t score = -1;
        };

        std::vector<Candidate> candidates;
        for (VkPhysicalDevice pdev : phys_devices) {
            if (pdev == VK_NULL_HANDLE) continue;
            VkPhysicalDeviceProperties props{};
            ctx_->loader.vkGetPhysicalDeviceProperties(pdev, &props);

            uint32_t qf_count = 0;
            ctx_->loader.vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, nullptr);
            if (qf_count == 0) continue;
            std::vector<VkQueueFamilyProperties> qfs(qf_count);
            ctx_->loader.vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qfs.data());

            uint32_t best_qf = UINT32_MAX;
            int best_qf_score = -1;
            uint32_t best_ts_bits = 0;
            for (uint32_t i = 0; i < qf_count; ++i) {
                if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 || qfs[i].queueCount == 0) continue;
                int qscore = 0;
                if (qfs[i].timestampValidBits > 0) qscore += 100;
                if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) qscore += 10;
                if ((qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) qscore += 5;
                if (qscore > best_qf_score) {
                    best_qf_score = qscore;
                    best_qf = i;
                    best_ts_bits = qfs[i].timestampValidBits;
                }
            }
            if (best_qf == UINT32_MAX) continue;

            VkPhysicalDeviceMemoryProperties mem_props{};
            ctx_->loader.vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
            uint64_t device_local_bytes = 0;
            for (uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
                if ((mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    device_local_bytes = std::max<uint64_t>(device_local_bytes, mem_props.memoryHeaps[h].size);
                }
            }

            int64_t score = 0;
            switch (props.deviceType) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   score += 100000; break;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score += 20000; break;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    score += 5000; break;
                case VK_PHYSICAL_DEVICE_TYPE_CPU:            score += 1000; break;
                default:                                     score += 100; break;
            }

            const std::string lower_name = to_lower_ascii(trim_nulls_and_spaces(props.deviceName));
            if (props.vendorID == 0x10DEu || lower_name.find("nvidia") != std::string::npos) {
                score += 10000;
            } else if (props.vendorID == 0x1002u || lower_name.find("amd") != std::string::npos ||
                       lower_name.find("radeon") != std::string::npos) {
                score += 5000;
            } else if (props.vendorID == 0x8086u || lower_name.find("intel") != std::string::npos) {
                score += (lower_name.find("arc") != std::string::npos) ? 4000 : 1000;
            }

            if (props.apiVersion >= VK_API_VERSION_1_2) {
                score += 2000;
            } else if (props.apiVersion >= VK_API_VERSION_1_1) {
                score += 500;
            }
            score += static_cast<int64_t>(device_local_bytes / (256ULL * 1024ULL * 1024ULL));

            Candidate c;
            c.device = pdev;
            c.props = props;
            c.mem_props = mem_props;
            c.compute_qf = best_qf;
            c.timestamp_valid_bits = best_ts_bits;
            c.device_local_bytes = device_local_bytes;
            c.score = score;
            candidates.push_back(c);
        }

        if (candidates.empty()) {
            fail_init("No Vulkan physical device with a compute queue (VK_QUEUE_COMPUTE_BIT) found");
            return;
        }

        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.score > b.score;
        });

        const Candidate& chosen = candidates.front();
        ctx_->physical_device = chosen.device;
        ctx_->compute_queue_family = chosen.compute_qf;
        ctx_->mem_props = chosen.mem_props;

        std::vector<const char*> device_exts;
        if (ctx_->loader.vkEnumerateDeviceExtensionProperties) {
            uint32_t dev_ext_count = 0;
            if (ctx_->loader.vkEnumerateDeviceExtensionProperties(
                    chosen.device, nullptr, &dev_ext_count, nullptr) == VK_SUCCESS &&
                dev_ext_count > 0) {
                std::vector<VkExtensionProperties> dev_exts(dev_ext_count);
                if (ctx_->loader.vkEnumerateDeviceExtensionProperties(
                        chosen.device, nullptr, &dev_ext_count, dev_exts.data()) == VK_SUCCESS) {
                    for (const auto& ep : dev_exts) {
                        if (std::strcmp(ep.extensionName, "VK_KHR_portability_subset") == 0) {
                            device_exts.push_back("VK_KHR_portability_subset");
                            break;
                        }
                    }
                }
            }
        }

        const float queue_priority = 1.0f;
        VkDeviceQueueCreateInfo q_ci{};
        q_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        q_ci.queueFamilyIndex = chosen.compute_qf;
        q_ci.queueCount = 1;
        q_ci.pQueuePriorities = &queue_priority;

        VkDeviceCreateInfo dev_ci{};
        dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dev_ci.queueCreateInfoCount = 1;
        dev_ci.pQueueCreateInfos = &q_ci;
        dev_ci.enabledExtensionCount = static_cast<uint32_t>(device_exts.size());
        dev_ci.ppEnabledExtensionNames = device_exts.empty() ? nullptr : device_exts.data();

        res = ctx_->loader.vkCreateDevice(chosen.device, &dev_ci, nullptr, &ctx_->device);
        if (res != VK_SUCCESS || ctx_->device == VK_NULL_HANDLE) {
            fail_init(std::string("vkCreateDevice failed: ") + vk::vk_result_name(res));
            return;
        }

        if (!ctx_->loader.load_device_procs(ctx_->device, &load_err)) {
            fail_init(load_err);
            return;
        }

        ctx_->loader.vkGetDeviceQueue(ctx_->device, chosen.compute_qf, 0, &ctx_->compute_queue);
        if (ctx_->compute_queue == VK_NULL_HANDLE) {
            fail_init("vkGetDeviceQueue returned null compute queue");
            return;
        }

        // Command pools & command buffers
        VkCommandPoolCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp_ci.queueFamilyIndex = chosen.compute_qf;

        res = ctx_->loader.vkCreateCommandPool(ctx_->device, &cp_ci, nullptr, &compute_cmd_pool_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkCreateCommandPool(compute) failed: ") + vk::vk_result_name(res));
            return;
        }
        res = ctx_->loader.vkCreateCommandPool(ctx_->device, &cp_ci, nullptr, &transfer_cmd_pool_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkCreateCommandPool(transfer) failed: ") + vk::vk_result_name(res));
            return;
        }

        VkCommandBufferAllocateInfo cb_ai{};
        cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;

        cb_ai.commandPool = compute_cmd_pool_;
        res = ctx_->loader.vkAllocateCommandBuffers(ctx_->device, &cb_ai, &compute_cmd_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkAllocateCommandBuffers(compute) failed: ") + vk::vk_result_name(res));
            return;
        }

        cb_ai.commandPool = transfer_cmd_pool_;
        res = ctx_->loader.vkAllocateCommandBuffers(ctx_->device, &cb_ai, &transfer_cmd_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkAllocateCommandBuffers(transfer) failed: ") + vk::vk_result_name(res));
            return;
        }

        VkFenceCreateInfo fence_ci{};
        fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        res = ctx_->loader.vkCreateFence(ctx_->device, &fence_ci, nullptr, &compute_fence_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkCreateFence(compute) failed: ") + vk::vk_result_name(res));
            return;
        }
        res = ctx_->loader.vkCreateFence(ctx_->device, &fence_ci, nullptr, &transfer_fence_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkCreateFence(transfer) failed: ") + vk::vk_result_name(res));
            return;
        }

        // Descriptor pool
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = kDescriptorPoolMaxStorageBuffers;

        VkDescriptorPoolCreateInfo dp_ci{};
        dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_ci.maxSets = kDescriptorPoolMaxSets;
        dp_ci.poolSizeCount = 1;
        dp_ci.pPoolSizes = &pool_size;
        res = ctx_->loader.vkCreateDescriptorPool(ctx_->device, &dp_ci, nullptr, &descriptor_pool_);
        if (res != VK_SUCCESS) {
            fail_init(std::string("vkCreateDescriptorPool failed: ") + vk::vk_result_name(res));
            return;
        }

        // Optional hardware timestamp query pool
        if (chosen.timestamp_valid_bits > 0 && chosen.props.limits.timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo qp_ci{};
            qp_ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qp_ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp_ci.queryCount = kTimestampQueryPoolSize;
            if (ctx_->loader.vkCreateQueryPool(ctx_->device, &qp_ci, nullptr, &query_pool_) == VK_SUCCESS &&
                query_pool_ != VK_NULL_HANDLE) {
                timestamp_enabled_ = true;
                timestamp_valid_bits_ = chosen.timestamp_valid_bits;
                timestamp_period_ns_ = chosen.props.limits.timestampPeriod;
            }
        }
        timing_.has_gpu_kernel_timing = timestamp_enabled_;

        // Create all 11 compute pipelines
        std::string pipe_err;
        if (!create_pipeline_entry(vk_spv::kSpvCopyZeroHigh, vk_spv::kSpvCopyZeroHighWords,
                                   3, sizeof(PushCopyZeroHigh), pipe_copy_zero_high_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvGaussianBlurH, vk_spv::kSpvGaussianBlurHWords,
                                   3, sizeof(PushGaussianBlurH), pipe_blur_h_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvGaussianBlurVSplit, vk_spv::kSpvGaussianBlurVSplitWords,
                                   5, sizeof(PushGaussianBlurVSplit), pipe_blur_v_split_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvSkinSmoothing, vk_spv::kSpvSkinSmoothingWords,
                                   4, sizeof(PushSkinSmoothing), pipe_skin_smoothing_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvTextureEnhance, vk_spv::kSpvTextureEnhanceWords,
                                   4, sizeof(PushTextureEnhance), pipe_texture_enhance_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvHydration, vk_spv::kSpvHydrationWords,
                                   4, sizeof(PushHydration), pipe_hydration_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvFrequencyMerge, vk_spv::kSpvFrequencyMergeWords,
                                   3, sizeof(PushFrequencyMerge), pipe_frequency_merge_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvColorOp, vk_spv::kSpvColorOpWords,
                                   3, sizeof(PushColorOp), pipe_color_op_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvWarpBicubic, vk_spv::kSpvWarpBicubicWords,
                                   3, sizeof(PushWarpBicubic), pipe_warp_bicubic_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvFusedFreq, vk_spv::kSpvFusedFreqWords,
                                   6, sizeof(PushFusedFreq), pipe_fused_freq_, &pipe_err) ||
            !create_pipeline_entry(vk_spv::kSpvFusedColor, vk_spv::kSpvFusedColorWords,
                                   4, sizeof(PushFusedColor), pipe_fused_color_, &pipe_err)) {
            fail_init(pipe_err);
            return;
        }

        // Device-local Gaussian weights & parameter buffers
        if (!create_device_storage_buffer(static_cast<VkDeviceSize>(kMaxWeightCount * sizeof(float)),
                                          "weights", weight_buf_, weight_mem_, &pipe_err) ||
            !create_device_storage_buffer(static_cast<VkDeviceSize>(kParamBufBytes),
                                          "params", param_buf_, param_mem_, &pipe_err)) {
            fail_init(pipe_err);
            return;
        }

        pool_ = std::make_shared<VulkanPoolState>(ctx_);
        device_local_bytes_ = chosen.device_local_bytes;

        const uint32_t ver_major = VK_API_VERSION_MAJOR(chosen.props.apiVersion);
        const uint32_t ver_minor = VK_API_VERSION_MINOR(chosen.props.apiVersion);
        const uint32_t ver_patch = VK_API_VERSION_PATCH(chosen.props.apiVersion);
        const uint64_t vram_mb = chosen.device_local_bytes / (1024ULL * 1024ULL);

        std::ostringstream oss;
        oss << trim_nulls_and_spaces(chosen.props.deviceName)
            << " (Vulkan " << ver_major << "." << ver_minor << "." << ver_patch
            << ", DEVICE_LOCAL " << vram_mb << " MB)";
        device_info_ = oss.str();
        available_ = true;
    }

    bool create_pipeline_entry(const uint32_t* spv_words,
                               size_t word_count,
                               uint32_t num_buffers,
                               uint32_t push_size,
                               ComputePipelineEntry& out_entry,
                               std::string* err_out) {
        out_entry.num_buffers = num_buffers;
        out_entry.push_size = push_size;

        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = word_count * sizeof(uint32_t);
        sm_ci.pCode = spv_words;
        VkResult res = ctx_->loader.vkCreateShaderModule(ctx_->device, &sm_ci, nullptr, &out_entry.shader);
        if (res != VK_SUCCESS) {
            if (err_out) *err_out = std::string("vkCreateShaderModule failed: ") + vk::vk_result_name(res);
            return false;
        }

        std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
        for (uint32_t i = 0; i < num_buffers; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].pImmutableSamplers = nullptr;
        }

        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = num_buffers;
        dsl_ci.pBindings = bindings.data();
        res = ctx_->loader.vkCreateDescriptorSetLayout(ctx_->device, &dsl_ci, nullptr, &out_entry.set_layout);
        if (res != VK_SUCCESS) {
            if (err_out) *err_out = std::string("vkCreateDescriptorSetLayout failed: ") + vk::vk_result_name(res);
            return false;
        }

        VkPushConstantRange pc_range{};
        pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0;
        pc_range.size = push_size;

        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &out_entry.set_layout;
        pl_ci.pushConstantRangeCount = push_size > 0 ? 1u : 0u;
        pl_ci.pPushConstantRanges = push_size > 0 ? &pc_range : nullptr;
        res = ctx_->loader.vkCreatePipelineLayout(ctx_->device, &pl_ci, nullptr, &out_entry.pipeline_layout);
        if (res != VK_SUCCESS) {
            if (err_out) *err_out = std::string("vkCreatePipelineLayout failed: ") + vk::vk_result_name(res);
            return false;
        }

        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = out_entry.shader;
        cp_ci.stage.pName = "main";
        cp_ci.layout = out_entry.pipeline_layout;
        res = ctx_->loader.vkCreateComputePipelines(
            ctx_->device, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out_entry.pipeline);
        if (res != VK_SUCCESS) {
            if (err_out) *err_out = std::string("vkCreateComputePipelines failed: ") + vk::vk_result_name(res);
            return false;
        }

        return true;
    }

    void destroy_pipeline_entry(ComputePipelineEntry& entry) {
        if (!ctx_ || ctx_->device == VK_NULL_HANDLE || !ctx_->loader.is_device_loaded()) {
            entry = {};
            return;
        }
        if (entry.pipeline != VK_NULL_HANDLE && ctx_->loader.vkDestroyPipeline) {
            ctx_->loader.vkDestroyPipeline(ctx_->device, entry.pipeline, nullptr);
        }
        if (entry.pipeline_layout != VK_NULL_HANDLE && ctx_->loader.vkDestroyPipelineLayout) {
            ctx_->loader.vkDestroyPipelineLayout(ctx_->device, entry.pipeline_layout, nullptr);
        }
        if (entry.set_layout != VK_NULL_HANDLE && ctx_->loader.vkDestroyDescriptorSetLayout) {
            ctx_->loader.vkDestroyDescriptorSetLayout(ctx_->device, entry.set_layout, nullptr);
        }
        if (entry.shader != VK_NULL_HANDLE && ctx_->loader.vkDestroyShaderModule) {
            ctx_->loader.vkDestroyShaderModule(ctx_->device, entry.shader, nullptr);
        }
        entry = {};
    }

    bool create_device_storage_buffer(VkDeviceSize size,
                                      const char* label,
                                      VkBuffer& out_buf,
                                      VkDeviceMemory& out_mem,
                                      std::string* err_out) {
        VkBufferCreateInfo buf_ci{};
        buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_ci.size = size;
        buf_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult res = ctx_->loader.vkCreateBuffer(ctx_->device, &buf_ci, nullptr, &out_buf);
        if (res != VK_SUCCESS) {
            if (err_out) {
                *err_out = std::string("vkCreateBuffer(") + label + ") failed: " + vk::vk_result_name(res);
            }
            return false;
        }

        VkMemoryRequirements mem_req{};
        ctx_->loader.vkGetBufferMemoryRequirements(ctx_->device, out_buf, &mem_req);
        const uint32_t mem_type = ctx_->find_memory_type(
            mem_req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (mem_type == UINT32_MAX) {
            if (err_out) {
                *err_out = std::string("No DEVICE_LOCAL memory type for Vulkan ") + label + " buffer";
            }
            return false;
        }

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.allocationSize = mem_req.size;
        alloc_info.memoryTypeIndex = mem_type;
        res = ctx_->loader.vkAllocateMemory(ctx_->device, &alloc_info, nullptr, &out_mem);
        if (res != VK_SUCCESS) {
            if (err_out) {
                *err_out = std::string("vkAllocateMemory(") + label + ") failed: " + vk::vk_result_name(res);
            }
            return false;
        }

        res = ctx_->loader.vkBindBufferMemory(ctx_->device, out_buf, out_mem, 0);
        if (res != VK_SUCCESS) {
            if (err_out) {
                *err_out = std::string("vkBindBufferMemory(") + label + ") failed: " + vk::vk_result_name(res);
            }
            return false;
        }
        return true;
    }

    void destroy_device_buffer(VkBuffer& buf, VkDeviceMemory& mem) {
        if (buf != VK_NULL_HANDLE && ctx_->loader.vkDestroyBuffer) {
            ctx_->loader.vkDestroyBuffer(ctx_->device, buf, nullptr);
            buf = VK_NULL_HANDLE;
        }
        if (mem != VK_NULL_HANDLE && ctx_->loader.vkFreeMemory) {
            ctx_->loader.vkFreeMemory(ctx_->device, mem, nullptr);
            mem = VK_NULL_HANDLE;
        }
    }

    void release_staging_buffer_locked() {
        if (!ctx_ || ctx_->device == VK_NULL_HANDLE || !ctx_->loader.is_device_loaded()) {
            staging_buffer_ = VK_NULL_HANDLE;
            staging_memory_ = VK_NULL_HANDLE;
            staging_mapped_ = nullptr;
            staging_capacity_ = 0;
            return;
        }
        if (staging_mapped_ && staging_memory_ != VK_NULL_HANDLE && ctx_->loader.vkUnmapMemory) {
            ctx_->loader.vkUnmapMemory(ctx_->device, staging_memory_);
        }
        staging_mapped_ = nullptr;
        if (staging_buffer_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyBuffer) {
            ctx_->loader.vkDestroyBuffer(ctx_->device, staging_buffer_, nullptr);
            staging_buffer_ = VK_NULL_HANDLE;
        }
        if (staging_memory_ != VK_NULL_HANDLE && ctx_->loader.vkFreeMemory) {
            ctx_->loader.vkFreeMemory(ctx_->device, staging_memory_, nullptr);
            staging_memory_ = VK_NULL_HANDLE;
        }
        staging_capacity_ = 0;
    }

    void ensure_staging_capacity_locked(size_t needed_bytes) {
        if (needed_bytes == 0) return;
        if (staging_buffer_ != VK_NULL_HANDLE && staging_capacity_ >= needed_bytes &&
            staging_mapped_ != nullptr) {
            return;
        }
        release_staging_buffer_locked();

        const size_t alloc_bytes = std::max<size_t>(needed_bytes, 65536u);
        VkBufferCreateInfo buf_ci{};
        buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_ci.size = static_cast<VkDeviceSize>(alloc_bytes);
        buf_ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult res = ctx_->loader.vkCreateBuffer(ctx_->device, &buf_ci, nullptr, &staging_buffer_);
        if (res != VK_SUCCESS) {
            release_staging_buffer_locked();
            check_vk(res, "vkCreateBuffer(staging)");
        }

        VkMemoryRequirements mem_req{};
        ctx_->loader.vkGetBufferMemoryRequirements(ctx_->device, staging_buffer_, &mem_req);
        // Prefer HOST_CACHED | HOST_COHERENT (fast CPU reads & writes); avoid BAR DEVICE_LOCAL.
        uint32_t mem_type = ctx_->find_memory_type(
            mem_req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bool is_coherent = true;
        if (mem_type == UINT32_MAX) {
            mem_type = ctx_->find_memory_type(
                mem_req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mem_type != UINT32_MAX) {
                is_coherent = false;
            }
        }
        if (mem_type == UINT32_MAX) {
            mem_type = ctx_->find_memory_type(
                mem_req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            is_coherent = true;
        }
        if (mem_type == UINT32_MAX) {
            release_staging_buffer_locked();
            throw std::runtime_error("Vulkan failed to find HOST_VISIBLE staging memory type");
        }
        staging_is_coherent_ = is_coherent;

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.allocationSize = mem_req.size;
        alloc_info.memoryTypeIndex = mem_type;
        res = ctx_->loader.vkAllocateMemory(ctx_->device, &alloc_info, nullptr, &staging_memory_);
        if (res != VK_SUCCESS) {
            release_staging_buffer_locked();
            check_vk(res, "vkAllocateMemory(staging)");
        }

        res = ctx_->loader.vkBindBufferMemory(ctx_->device, staging_buffer_, staging_memory_, 0);
        if (res != VK_SUCCESS) {
            release_staging_buffer_locked();
            check_vk(res, "vkBindBufferMemory(staging)");
        }

        res = ctx_->loader.vkMapMemory(ctx_->device, staging_memory_, 0, VK_WHOLE_SIZE, 0, &staging_mapped_);
        if (res != VK_SUCCESS || staging_mapped_ == nullptr) {
            release_staging_buffer_locked();
            check_vk(res, "vkMapMemory(staging)");
        }
        staging_capacity_ = alloc_bytes;
    }

    void cleanup_resources() {
        if (pool_) {
            pool_->stop_and_clear();
        }
        if (ctx_ && ctx_->device != VK_NULL_HANDLE && ctx_->loader.is_device_loaded()) {
            if (ctx_->loader.vkDeviceWaitIdle) {
                ctx_->loader.vkDeviceWaitIdle(ctx_->device);
            }
            release_staging_buffer_locked();
            destroy_device_buffer(weight_buf_, weight_mem_);
            destroy_device_buffer(param_buf_, param_mem_);
            destroy_pipeline_entry(pipe_copy_zero_high_);
            destroy_pipeline_entry(pipe_blur_h_);
            destroy_pipeline_entry(pipe_blur_v_split_);
            destroy_pipeline_entry(pipe_skin_smoothing_);
            destroy_pipeline_entry(pipe_texture_enhance_);
            destroy_pipeline_entry(pipe_hydration_);
            destroy_pipeline_entry(pipe_frequency_merge_);
            destroy_pipeline_entry(pipe_color_op_);
            destroy_pipeline_entry(pipe_warp_bicubic_);
            destroy_pipeline_entry(pipe_fused_freq_);
            destroy_pipeline_entry(pipe_fused_color_);
            if (query_pool_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyQueryPool) {
                ctx_->loader.vkDestroyQueryPool(ctx_->device, query_pool_, nullptr);
                query_pool_ = VK_NULL_HANDLE;
            }
            if (descriptor_pool_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyDescriptorPool) {
                ctx_->loader.vkDestroyDescriptorPool(ctx_->device, descriptor_pool_, nullptr);
                descriptor_pool_ = VK_NULL_HANDLE;
            }
            if (compute_fence_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyFence) {
                ctx_->loader.vkDestroyFence(ctx_->device, compute_fence_, nullptr);
                compute_fence_ = VK_NULL_HANDLE;
            }
            if (transfer_fence_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyFence) {
                ctx_->loader.vkDestroyFence(ctx_->device, transfer_fence_, nullptr);
                transfer_fence_ = VK_NULL_HANDLE;
            }
            if (compute_cmd_pool_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyCommandPool) {
                ctx_->loader.vkDestroyCommandPool(ctx_->device, compute_cmd_pool_, nullptr);
                compute_cmd_pool_ = VK_NULL_HANDLE;
                compute_cmd_ = VK_NULL_HANDLE;
            }
            if (transfer_cmd_pool_ != VK_NULL_HANDLE && ctx_->loader.vkDestroyCommandPool) {
                ctx_->loader.vkDestroyCommandPool(ctx_->device, transfer_cmd_pool_, nullptr);
                transfer_cmd_pool_ = VK_NULL_HANDLE;
                transfer_cmd_ = VK_NULL_HANDLE;
            }
        }
        pool_.reset();
        ctx_.reset();
    }

    void require_available(const char* op) const {
        if (!available_) {
            throw std::runtime_error(std::string("VulkanBackend::") + op + " unavailable: " +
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

    std::shared_ptr<VulkanBufferHandle> acquire_device_handle(size_t bytes) {
        VulkanRawBuffer raw = pool_->acquire_raw(bytes);
        return std::make_shared<VulkanBufferHandle>(raw, pool_, ctx_);
    }

    std::shared_ptr<VulkanBufferHandle> match_existing_handle(const ImageBuffer& buffer) const {
        auto base = buffer.device_handle();
        if (!base || base->backend() != BackendType::Vulkan) return nullptr;
        auto handle = std::dynamic_pointer_cast<VulkanBufferHandle>(base);
        if (!handle || handle->device() != ctx_->device || handle->byte_size() != buffer.byte_size()) {
            return nullptr;
        }
        return handle;
    }

    template <typename RecordFn>
    void submit_transfer_and_wait_locked(RecordFn&& record_fn) {
        check_vk(ctx_->loader.vkResetCommandBuffer(transfer_cmd_, 0), "vkResetCommandBuffer(transfer)");

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check_vk(ctx_->loader.vkBeginCommandBuffer(transfer_cmd_, &begin_info), "vkBeginCommandBuffer(transfer)");

        record_fn(transfer_cmd_);

        check_vk(ctx_->loader.vkEndCommandBuffer(transfer_cmd_), "vkEndCommandBuffer(transfer)");

        VkSubmitInfo submit_info{};
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &transfer_cmd_;
        check_vk(ctx_->loader.vkQueueSubmit(ctx_->compute_queue, 1, &submit_info, transfer_fence_),
                 "vkQueueSubmit(transfer)");
        check_vk(ctx_->loader.vkWaitForFences(ctx_->device, 1, &transfer_fence_, VK_TRUE, UINT64_MAX),
                 "vkWaitForFences(transfer)");
        check_vk(ctx_->loader.vkResetFences(ctx_->device, 1, &transfer_fence_),
                 "vkResetFences(transfer)");
    }

    std::shared_ptr<VulkanBufferHandle> ensure_device_locked(const ImageBuffer& buffer) {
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
            // If a compute batch is currently recording, flush it first so any reused
            // pooled VkBuffer cannot be overwritten out-of-order by the prior batch.
            if (batch_active_) {
                flush_and_wait_locked();
            }
            const auto t0 = std::chrono::steady_clock::now();
            upload_to_device_buffer_locked(handle->buffer(), buffer.host_data(), bytes);
            const auto t1 = std::chrono::steady_clock::now();
            timing_.h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++transfers_.h2d_transfers;
            transfers_.h2d_bytes += bytes;
            buffer.mark_synced();
        } else {
            buffer.mark_device_modified();
        }
        return handle;
    }

    std::shared_ptr<VulkanBufferHandle> ensure_device_output_locked(ImageBuffer& buffer) {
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
            throw std::runtime_error(
                "VulkanBackend::ensure_host: buffer is DeviceOnly without valid Vulkan handle");
        }

        if (batch_active_) {
            flush_and_wait_locked();
        }

        const size_t bytes = buffer.byte_size();
        float* host_dst = buffer.has_host_memory()
                              ? const_cast<float*>(buffer.host_data())
                              : buffer.allocate_host_memory();
        if (bytes > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            ensure_staging_capacity_locked(bytes);
            const VkBuffer src_buf = handle->buffer();
            submit_transfer_and_wait_locked([&](VkCommandBuffer cmd) {
                VkBufferCopy region{};
                region.srcOffset = 0;
                region.dstOffset = 0;
                region.size = static_cast<VkDeviceSize>(bytes);
                ctx_->loader.vkCmdCopyBuffer(cmd, src_buf, staging_buffer_, 1, &region);

                VkMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                ctx_->loader.vkCmdPipelineBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0, 1, &barrier, 0, nullptr, 0, nullptr);
            });
            if (!staging_is_coherent_ && ctx_->loader.vkInvalidateMappedMemoryRanges) {
                VkMappedMemoryRange range{};
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = staging_memory_;
                range.offset = 0;
                range.size = VK_WHOLE_SIZE;
                ctx_->loader.vkInvalidateMappedMemoryRanges(ctx_->device, 1, &range);
            }
            std::memcpy(host_dst, staging_mapped_, bytes);
            const auto t1 = std::chrono::steady_clock::now();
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
        if (is_full) {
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
                "VulkanBackend::ensure_host_region: buffer is DeviceOnly without valid Vulkan handle");
        }

        if (batch_active_) {
            flush_and_wait_locked();
        }

        float* host_dst = buffer.has_host_memory()
                              ? const_cast<float*>(buffer.host_data())
                              : buffer.allocate_host_memory();
        const size_t pixel_bytes = static_cast<size_t>(buffer.channels()) * sizeof(float);
        const size_t roi_row_bytes = static_cast<size_t>(clamped.width) * pixel_bytes;
        const size_t total_roi_bytes = roi_row_bytes * static_cast<size_t>(clamped.height);

        std::vector<VkBufferCopy> regions(static_cast<size_t>(clamped.height));
        for (int32_t row = 0; row < clamped.height; ++row) {
            const int32_t y = clamped.y + row;
            VkBufferCopy& r = regions[static_cast<size_t>(row)];
            r.srcOffset = (static_cast<VkDeviceSize>(y) * static_cast<VkDeviceSize>(W) +
                           static_cast<VkDeviceSize>(clamped.x)) *
                          static_cast<VkDeviceSize>(pixel_bytes);
            r.dstOffset = static_cast<VkDeviceSize>(row) * static_cast<VkDeviceSize>(roi_row_bytes);
            r.size = static_cast<VkDeviceSize>(roi_row_bytes);
        }

        const auto t0 = std::chrono::steady_clock::now();
        ensure_staging_capacity_locked(total_roi_bytes);
        const VkBuffer src_buf = handle->buffer();
        submit_transfer_and_wait_locked([&](VkCommandBuffer cmd) {
            ctx_->loader.vkCmdCopyBuffer(
                cmd, src_buf, staging_buffer_,
                static_cast<uint32_t>(regions.size()), regions.data());

            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            ctx_->loader.vkCmdPipelineBarrier(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &barrier, 0, nullptr, 0, nullptr);
        });
        if (!staging_is_coherent_ && ctx_->loader.vkInvalidateMappedMemoryRanges) {
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = staging_memory_;
            range.offset = 0;
            range.size = VK_WHOLE_SIZE;
            ctx_->loader.vkInvalidateMappedMemoryRanges(ctx_->device, 1, &range);
        }

        uint8_t* dst_base = reinterpret_cast<uint8_t*>(host_dst);
        const uint8_t* src_base = static_cast<const uint8_t*>(staging_mapped_);
        for (int32_t row = 0; row < clamped.height; ++row) {
            const size_t dst_off =
                (static_cast<size_t>(clamped.y + row) * static_cast<size_t>(W) +
                 static_cast<size_t>(clamped.x)) *
                pixel_bytes;
            const size_t src_off = static_cast<size_t>(row) * roi_row_bytes;
            std::memcpy(dst_base + dst_off, src_base + src_off, roi_row_bytes);
        }
        const auto t1 = std::chrono::steady_clock::now();

        timing_.d2h_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++transfers_.d2h_transfers;
        transfers_.d2h_bytes += total_roi_bytes;
        // Keep SyncState::DeviceOnly since only the requested sub-rect was copied to host.
    }

    void begin_batch_if_needed_locked() {
        if (batch_active_) return;

        check_vk(ctx_->loader.vkResetCommandBuffer(compute_cmd_, 0), "vkResetCommandBuffer(compute)");

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check_vk(ctx_->loader.vkBeginCommandBuffer(compute_cmd_, &begin_info), "vkBeginCommandBuffer(compute)");

        batch_active_ = true;
        has_dispatched_in_batch_ = false;
        sets_used_in_batch_ = 0;
        buffers_used_in_batch_ = 0;

        if (timestamp_enabled_) {
            ctx_->loader.vkCmdResetQueryPool(compute_cmd_, query_pool_, 0, 2);
            ctx_->loader.vkCmdWriteTimestamp(
                compute_cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
        }
    }

    void flush_and_wait_locked() {
        if (!batch_active_) return;

        const bool timed_dispatches = (timestamp_enabled_ && has_dispatched_in_batch_);
        const auto t0 = std::chrono::steady_clock::now();

        auto reset_batch_flags = [&]() {
            batch_active_ = false;
            has_dispatched_in_batch_ = false;
            sets_used_in_batch_ = 0;
            buffers_used_in_batch_ = 0;
        };

        try {
            if (timed_dispatches) {
                ctx_->loader.vkCmdWriteTimestamp(
                    compute_cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
            }
            check_vk(ctx_->loader.vkEndCommandBuffer(compute_cmd_), "vkEndCommandBuffer(compute)");

            VkSubmitInfo submit_info{};
            submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit_info.commandBufferCount = 1;
            submit_info.pCommandBuffers = &compute_cmd_;
            check_vk(ctx_->loader.vkQueueSubmit(ctx_->compute_queue, 1, &submit_info, compute_fence_),
                     "vkQueueSubmit(compute)");
            check_vk(ctx_->loader.vkWaitForFences(ctx_->device, 1, &compute_fence_, VK_TRUE, UINT64_MAX),
                     "vkWaitForFences(compute)");
            check_vk(ctx_->loader.vkResetFences(ctx_->device, 1, &compute_fence_),
                     "vkResetFences(compute)");

            if (timed_dispatches) {
                uint64_t timestamps[2] = {0, 0};
                VkResult qres = ctx_->loader.vkGetQueryPoolResults(
                    ctx_->device, query_pool_, 0, 2, sizeof(timestamps), timestamps,
                    sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (qres == VK_SUCCESS) {
                    const uint64_t mask = (timestamp_valid_bits_ >= 64)
                                              ? ~0ULL
                                              : ((1ULL << timestamp_valid_bits_) - 1ULL);
                    const uint64_t delta = (timestamps[1] - timestamps[0]) & mask;
                    timing_.gpu_kernel_ms +=
                        static_cast<double>(delta) * static_cast<double>(timestamp_period_ns_) * 1e-6;
                }
            }

            check_vk(ctx_->loader.vkResetDescriptorPool(ctx_->device, descriptor_pool_, 0),
                     "vkResetDescriptorPool");
        } catch (...) {
            reset_batch_flags();
            throw;
        }

        const auto t1 = std::chrono::steady_clock::now();
        timing_.sync_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        reset_batch_flags();
    }

    void upload_to_device_buffer_locked(VkBuffer dst_buf, const void* src_data, size_t bytes) {
        if (bytes == 0 || src_data == nullptr) return;
        ensure_staging_capacity_locked(bytes);
        std::memcpy(staging_mapped_, src_data, bytes);
        if (!staging_is_coherent_ && ctx_->loader.vkFlushMappedMemoryRanges) {
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = staging_memory_;
            range.offset = 0;
            range.size = VK_WHOLE_SIZE;
            ctx_->loader.vkFlushMappedMemoryRanges(ctx_->device, 1, &range);
        }
        submit_transfer_and_wait_locked([&](VkCommandBuffer cmd) {
            VkBufferCopy region{};
            region.srcOffset = 0;
            region.dstOffset = 0;
            region.size = static_cast<VkDeviceSize>(bytes);
            ctx_->loader.vkCmdCopyBuffer(cmd, staging_buffer_, dst_buf, 1, &region);
        });
    }

    void cmd_update_device_buffer_locked(VkBuffer dst_buf, VkDeviceSize bytes, const void* data) {
        if (bytes == 0 || data == nullptr) return;
        begin_batch_if_needed_locked();
        if (has_dispatched_in_batch_) {
            // Execution barrier for WAR before updating device buffer inline in the command stream.
            ctx_->loader.vkCmdPipelineBarrier(
                compute_cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 0, nullptr);
        }

        ctx_->loader.vkCmdUpdateBuffer(compute_cmd_, dst_buf, 0, bytes, data);

        VkMemoryBarrier post_barrier{};
        post_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        post_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ctx_->loader.vkCmdPipelineBarrier(
            compute_cmd_,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &post_barrier, 0, nullptr, 0, nullptr);
    }

    struct ParamBinding {
        VkBuffer buffer = VK_NULL_HANDLE;
        std::shared_ptr<VulkanBufferHandle> oversized_handle;
    };

    ParamBinding upload_param_data_locked(const void* data, size_t bytes) {
        ParamBinding binding;
        binding.buffer = param_buf_;
        if (bytes == 0 || data == nullptr) {
            return binding;
        }
        if (bytes <= kParamBufBytes) {
            cmd_update_device_buffer_locked(param_buf_, static_cast<VkDeviceSize>(bytes), data);
            return binding;
        }
        if (batch_active_) {
            flush_and_wait_locked();
        }
        binding.oversized_handle = acquire_device_handle(bytes);
        upload_to_device_buffer_locked(binding.oversized_handle->buffer(), data, bytes);
        binding.buffer = binding.oversized_handle->buffer();
        return binding;
    }

    void execute_color_op(const char* op_name,
                          const ImageBuffer& src,
                          const ImageBuffer* mask,
                          ImageBuffer& out_image,
                          int32_t kind,
                          float p0,
                          float p1,
                          float p2,
                          float p3,
                          float p4,
                          int32_t tile_size,
                          const Rect& roi) {
        require_available(op_name);
        const std::string full_name = std::string("VulkanBackend::") + op_name;
        validate_dimensions(src, out_image, full_name.c_str());
        if (mask != nullptr) {
            validate_dimensions(src, *mask, full_name.c_str());
        }

        const int32_t W = src.width();
        const int32_t H = src.height();
        if (W <= 0 || H <= 0) return;

        const std::vector<Tile> tiles = TileScheduler::partition(W, H, tile_size, 0, roi);
        if (tiles.empty()) return;

        std::lock_guard<std::mutex> lock(exec_mutex_);
        auto src_h = ensure_device_locked(src);
        std::shared_ptr<VulkanBufferHandle> mask_h;
        if (mask != nullptr) {
            mask_h = ensure_device_locked(*mask);
        }
        auto out_h = ensure_device_output_locked(out_image);

        const int32_t has_mask = mask_h ? 1 : 0;
        const VkDescriptorBufferInfo bufs[3] = {
            make_buf_info(src_h->buffer()),
            make_buf_info(mask_h ? mask_h->buffer() : src_h->buffer()),
            make_buf_info(out_h->buffer())
        };
        begin_stage_locked(pipe_color_op_, bufs, 3);
        for (const Tile& tile : tiles) {
            const Rect& rect = tile.output_rect;
            const PushColorOp pc{
                W, rect.x, rect.y, rect.width, rect.height,
                kind, has_mask, p0, p1, p2, p3, p4
            };
            dispatch_tile_locked(pipe_color_op_, &pc, sizeof(pc), rect.width, rect.height);
        }

        out_image.mark_device_modified();
    }

    void upload_weights_if_needed_locked(float sigma, int32_t radius) {
        const float safe_sigma = std::max(0.1f, sigma);
        if (cached_weight_radius_ == radius &&
            std::fabs(cached_weight_sigma_ - safe_sigma) <= 1e-6f) {
            return;
        }
        const std::vector<float> weights = build_gaussian_weights(safe_sigma, radius);
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(weights.size() * sizeof(float));
        cmd_update_device_buffer_locked(weight_buf_, bytes, weights.data());

        cached_weight_radius_ = radius;
        cached_weight_sigma_ = safe_sigma;
    }

    void begin_stage_locked(const ComputePipelineEntry& pipe,
                            const VkDescriptorBufferInfo* buffers,
                            uint32_t num_buffers) {
        if (num_buffers > kMaxStageBuffers) {
            throw std::logic_error("VulkanBackend::begin_stage_locked: num_buffers exceeds 6");
        }

        begin_batch_if_needed_locked();
        if (sets_used_in_batch_ + 1 > kDescriptorPoolMaxSets ||
            buffers_used_in_batch_ + num_buffers > kDescriptorPoolMaxStorageBuffers) {
            flush_and_wait_locked();
            begin_batch_if_needed_locked();
        }

        VkDescriptorSetAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc_info.descriptorPool = descriptor_pool_;
        alloc_info.descriptorSetCount = 1;
        alloc_info.pSetLayouts = &pipe.set_layout;

        VkDescriptorSet dset = VK_NULL_HANDLE;
        VkResult res = ctx_->loader.vkAllocateDescriptorSets(ctx_->device, &alloc_info, &dset);
        if (res == VK_ERROR_OUT_OF_POOL_MEMORY || res == VK_ERROR_FRAGMENTED_POOL) {
            flush_and_wait_locked();
            begin_batch_if_needed_locked();
            res = ctx_->loader.vkAllocateDescriptorSets(ctx_->device, &alloc_info, &dset);
        }
        check_vk(res, "vkAllocateDescriptorSets");

        ++sets_used_in_batch_;
        buffers_used_in_batch_ += num_buffers;

        VkWriteDescriptorSet writes[kMaxStageBuffers]{};
        for (uint32_t i = 0; i < num_buffers; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dset;
            writes[i].dstBinding = i;
            writes[i].dstArrayElement = 0;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        ctx_->loader.vkUpdateDescriptorSets(ctx_->device, num_buffers, writes, 0, nullptr);

        if (has_dispatched_in_batch_) {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            ctx_->loader.vkCmdPipelineBarrier(
                compute_cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &barrier, 0, nullptr, 0, nullptr);
        }

        ctx_->loader.vkCmdBindPipeline(compute_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        ctx_->loader.vkCmdBindDescriptorSets(
            compute_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipe.pipeline_layout, 0, 1, &dset, 0, nullptr);
    }

    void dispatch_tile_locked(const ComputePipelineEntry& pipe,
                              const void* push_data,
                              uint32_t push_size,
                              int32_t roi_w,
                              int32_t roi_h) {
        if (roi_w <= 0 || roi_h <= 0) return;
        if (push_size > 0 && push_data != nullptr) {
            ctx_->loader.vkCmdPushConstants(
                compute_cmd_, pipe.pipeline_layout,
                VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
        }
        const uint32_t gx = (static_cast<uint32_t>(roi_w) + 15u) / 16u;
        const uint32_t gy = (static_cast<uint32_t>(roi_h) + 15u) / 16u;
        ctx_->loader.vkCmdDispatch(compute_cmd_, gx, gy, 1);
        has_dispatched_in_batch_ = true;
    }

    bool available_ = false;
    bool timestamp_enabled_ = false;
    uint32_t timestamp_valid_bits_ = 0;
    float timestamp_period_ns_ = 0.0f;
    uint64_t device_local_bytes_ = 0;
    std::string device_info_ = "Unavailable";
    std::string unavailability_reason_;

    std::shared_ptr<VulkanContextHolder> ctx_;
    std::shared_ptr<VulkanPoolState> pool_;

    VkCommandPool compute_cmd_pool_ = VK_NULL_HANDLE;
    VkCommandPool transfer_cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer compute_cmd_ = VK_NULL_HANDLE;
    VkCommandBuffer transfer_cmd_ = VK_NULL_HANDLE;
    VkFence compute_fence_ = VK_NULL_HANDLE;
    VkFence transfer_fence_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;

    ComputePipelineEntry pipe_copy_zero_high_;
    ComputePipelineEntry pipe_blur_h_;
    ComputePipelineEntry pipe_blur_v_split_;
    ComputePipelineEntry pipe_skin_smoothing_;
    ComputePipelineEntry pipe_texture_enhance_;
    ComputePipelineEntry pipe_hydration_;
    ComputePipelineEntry pipe_frequency_merge_;
    ComputePipelineEntry pipe_color_op_;
    ComputePipelineEntry pipe_warp_bicubic_;
    ComputePipelineEntry pipe_fused_freq_;
    ComputePipelineEntry pipe_fused_color_;

    VkBuffer weight_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory weight_mem_ = VK_NULL_HANDLE;
    VkBuffer param_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory param_mem_ = VK_NULL_HANDLE;
    int32_t cached_weight_radius_ = -1;
    float cached_weight_sigma_ = -1.0f;

    VkBuffer staging_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory_ = VK_NULL_HANDLE;
    void* staging_mapped_ = nullptr;
    size_t staging_capacity_ = 0;
    bool staging_is_coherent_ = true;

    bool batch_active_ = false;
    bool has_dispatched_in_batch_ = false;
    uint32_t sets_used_in_batch_ = 0;
    uint32_t buffers_used_in_batch_ = 0;

    mutable std::mutex exec_mutex_;
    TransferStats transfers_;
    PhaseTimingStats timing_;
};

#else

class DisabledVulkanBackend final : public ComputeBackend {
public:
    BackendType type() const override { return BackendType::Vulkan; }
    std::string name() const override { return "Vulkan"; }
    std::string device_info() const override { return "Unavailable (disabled at build time)"; }
    bool is_available() const override { return false; }
    std::string unavailability_reason() const override {
        return "Vulkan backend was disabled at build time (PORTRAITFLOW_ENABLE_VULKAN=0).";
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
    void skin_tone(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                   const SkinToneParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void whitening(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                   const WhiteningParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void rosiness(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                  const RosinessParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void brightening(const ImageBuffer&, const ImageBuffer*, ImageBuffer&,
                     const BrighteningParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void warp_bicubic(const ImageBuffer&, ImageBuffer&,
                      const WarpParams&, int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void fused_freq_pipeline(const ImageBuffer&, const ImageBuffer&,
                             const std::vector<FusedFreqOp>&, const FrequencyMergeParams*,
                             ImageBuffer*, ImageBuffer*, ImageBuffer*,
                             int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
    void fused_color_pipeline(const ImageBuffer&, const ImageBuffer*,
                              const std::vector<FusedColorOp>&, ImageBuffer&,
                              int32_t, const Rect&) override {
        throw std::runtime_error(unavailability_reason());
    }
};

#endif

}  // namespace

std::unique_ptr<ComputeBackend> create_vulkan_backend() {
#if PORTRAITFLOW_ENABLE_VULKAN
    return std::make_unique<VulkanBackend>();
#else
    return std::make_unique<DisabledVulkanBackend>();
#endif
}

}  // namespace portraitflow
