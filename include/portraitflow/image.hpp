#pragma once

#include "portraitflow/types.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace portraitflow {

enum class SyncState {
    Empty = 0,
    HostOnly = 1,
    DeviceOnly = 2,
    Synced = 3
};

struct HostAllocator {
    using AllocFn = void* (*)(void* user_data, size_t size, size_t alignment);
    using FreeFn = void (*)(void* user_data, void* ptr, size_t size, size_t alignment);

    AllocFn alloc = nullptr;
    FreeFn free = nullptr;
    void* user_data = nullptr;

    bool is_custom() const { return alloc != nullptr && free != nullptr; }
};

class DeviceBufferHandle {
public:
    virtual ~DeviceBufferHandle() = default;
    virtual size_t byte_size() const = 0;
    virtual BackendType backend() const = 0;
};

class ImageBuffer {
public:
    using HostReleaser = std::function<void(float*, size_t)>;

    ImageBuffer(int32_t width, int32_t height, int32_t channels = 4,
                float* host_ptr = nullptr, size_t capacity_floats = 0,
                HostReleaser releaser = nullptr);
    ImageBuffer(int32_t width, int32_t height, int32_t channels,
                HostAllocator allocator);
    ~ImageBuffer();

    ImageBuffer(const ImageBuffer&) = delete;
    ImageBuffer& operator=(const ImageBuffer&) = delete;

    static std::shared_ptr<ImageBuffer> create(int32_t width, int32_t height, int32_t channels = 4);
    static std::shared_ptr<ImageBuffer> create(int32_t width, int32_t height, int32_t channels,
                                               const HostAllocator& allocator);
    std::shared_ptr<ImageBuffer> clone() const;
    const HostAllocator& host_allocator() const { return host_allocator_; }

    int32_t width() const { return width_; }
    int32_t height() const { return height_; }
    int32_t channels() const { return channels_; }
    size_t pixel_count() const { return static_cast<size_t>(width_) * static_cast<size_t>(height_); }
    size_t float_count() const { return pixel_count() * static_cast<size_t>(channels_); }
    size_t byte_size() const { return float_count() * sizeof(float); }

    float* host_data() { return host_data_; }
    const float* host_data() const { return host_data_; }
    bool has_host_memory() const { return host_data_ != nullptr; }

    // Allocates host memory lazily (used during GPU-to-host readback).
    float* allocate_host_memory() const;

    // Attaches pool-managed host backing lazily (eliminates raw OS allocs on GPU->Host readback).
    bool attach_host_memory(float* host_ptr, size_t capacity_floats, HostReleaser releaser) const;

    SyncState sync_state() const { return sync_state_; }
    void mark_host_valid() const {
        if (sync_state_ == SyncState::DeviceOnly) {
            sync_state_ = SyncState::Synced;
        } else {
            sync_state_ = SyncState::HostOnly;
        }
    }
    void mark_host_modified() const { sync_state_ = SyncState::HostOnly; }
    void mark_device_modified() const { sync_state_ = SyncState::DeviceOnly; }
    void mark_synced() const { sync_state_ = SyncState::Synced; }

    std::shared_ptr<DeviceBufferHandle> device_handle() const { return device_handle_; }
    void set_device_handle(std::shared_ptr<DeviceBufferHandle> handle) const {
        device_handle_ = std::move(handle);
    }

private:
    int32_t width_ = 0;
    int32_t height_ = 0;
    int32_t channels_ = 4;

    mutable float* host_data_ = nullptr;
    mutable size_t capacity_floats_ = 0;
    mutable HostReleaser host_releaser_;
    mutable bool owns_raw_host_ = false;
    HostAllocator host_allocator_;

    mutable SyncState sync_state_ = SyncState::Empty;
    mutable std::shared_ptr<DeviceBufferHandle> device_handle_;
};

using ImagePtr = std::shared_ptr<ImageBuffer>;
using ConstImagePtr = std::shared_ptr<const ImageBuffer>;

class HostBufferPool {
public:
    HostBufferPool() = default;
    explicit HostBufferPool(HostAllocator allocator);
    ~HostBufferPool();

    HostBufferPool(const HostBufferPool&) = delete;
    HostBufferPool& operator=(const HostBufferPool&) = delete;

    const HostAllocator& allocator() const { return allocator_; }
    ImagePtr acquire(int32_t width, int32_t height, int32_t channels = 4, bool allocate_host = true);
    void ensure_host_backing(const ImageBuffer& buf);
    void clear();
    MemoryStats stats() const;
    void reset_stats();

private:
    void release_buffer(float* ptr, size_t capacity_floats);

    HostAllocator allocator_;
    mutable std::mutex mutex_;
    std::unordered_map<size_t, std::vector<float*>> free_lists_;
    MemoryStats stats_;
};

}  // namespace portraitflow
