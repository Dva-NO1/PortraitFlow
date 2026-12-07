#include "portraitflow/image.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace portraitflow {

namespace {

constexpr size_t kHostAlignment = 64;

float* aligned_alloc_floats(size_t float_count, const HostAllocator& allocator) {
    if (float_count == 0) {
        return nullptr;
    }
    const size_t bytes = float_count * sizeof(float);
    if (allocator.is_custom()) {
        void* ptr = allocator.alloc(allocator.user_data, bytes, kHostAlignment);
        if (!ptr) {
            throw std::bad_alloc();
        }
        return static_cast<float*>(ptr);
    }
#if defined(_WIN32)
    void* ptr = _aligned_malloc(bytes, kHostAlignment);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return static_cast<float*>(ptr);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kHostAlignment, bytes) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    return static_cast<float*>(ptr);
#endif
}

void aligned_free_floats(float* ptr, size_t capacity_floats, const HostAllocator& allocator) {
    if (!ptr) {
        return;
    }
    if (allocator.is_custom()) {
        allocator.free(allocator.user_data, ptr, capacity_floats * sizeof(float), kHostAlignment);
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

ImageBuffer::ImageBuffer(int32_t width, int32_t height, int32_t channels,
                         float* host_ptr, size_t capacity_floats,
                         HostReleaser releaser)
    : width_(std::max<int32_t>(0, width)),
      height_(std::max<int32_t>(0, height)),
      channels_(std::max<int32_t>(0, channels)),
      host_data_(host_ptr),
      capacity_floats_(host_ptr != nullptr
                           ? (capacity_floats > 0 ? capacity_floats : float_count())
                           : 0),
      host_releaser_(std::move(releaser)),
      owns_raw_host_(false),
      sync_state_(host_ptr != nullptr ? SyncState::HostOnly : SyncState::Empty) {}

ImageBuffer::ImageBuffer(int32_t width, int32_t height, int32_t channels,
                         HostAllocator allocator)
    : width_(std::max<int32_t>(0, width)),
      height_(std::max<int32_t>(0, height)),
      channels_(std::max<int32_t>(0, channels)),
      host_allocator_(allocator),
      sync_state_(SyncState::Empty) {}

ImageBuffer::~ImageBuffer() {
    if (host_data_ != nullptr) {
        if (host_releaser_) {
            host_releaser_(host_data_, capacity_floats_);
        } else if (owns_raw_host_) {
            aligned_free_floats(host_data_, capacity_floats_, host_allocator_);
        }
        host_data_ = nullptr;
        capacity_floats_ = 0;
        owns_raw_host_ = false;
    }
}

std::shared_ptr<ImageBuffer> ImageBuffer::create(int32_t width, int32_t height, int32_t channels) {
    return create(width, height, channels, HostAllocator{});
}

std::shared_ptr<ImageBuffer> ImageBuffer::create(int32_t width, int32_t height, int32_t channels,
                                                 const HostAllocator& allocator) {
    auto buffer = std::make_shared<ImageBuffer>(width, height, channels, allocator);
    float* ptr = buffer->allocate_host_memory();
    if (ptr != nullptr && buffer->byte_size() > 0) {
        std::memset(ptr, 0, buffer->byte_size());
        buffer->mark_host_modified();
    }
    return buffer;
}

std::shared_ptr<ImageBuffer> ImageBuffer::clone() const {
    auto copy = create(width_, height_, channels_, host_allocator_);
    if (host_data_ != nullptr && copy->host_data_ != nullptr && byte_size() > 0) {
        std::memcpy(copy->host_data_, host_data_, byte_size());
        copy->mark_host_modified();
    }
    return copy;
}

float* ImageBuffer::allocate_host_memory() const {
    if (host_data_ != nullptr) {
        return host_data_;
    }
    const size_t needed = float_count();
    if (needed == 0) {
        return nullptr;
    }
    const size_t padded = ((needed + 15u) / 16u) * 16u;
    host_data_ = aligned_alloc_floats(padded, host_allocator_);
    capacity_floats_ = padded;
    owns_raw_host_ = true;
    return host_data_;
}

bool ImageBuffer::attach_host_memory(float* host_ptr,
                                     size_t capacity_floats,
                                     HostReleaser releaser) const {
    if (host_data_ != nullptr || host_ptr == nullptr) {
        return false;
    }
    const size_t needed = float_count();
    if (capacity_floats < needed) {
        return false;
    }
    host_data_ = host_ptr;
    capacity_floats_ = capacity_floats;
    host_releaser_ = std::move(releaser);
    owns_raw_host_ = false;
    return true;
}

}  // namespace portraitflow
