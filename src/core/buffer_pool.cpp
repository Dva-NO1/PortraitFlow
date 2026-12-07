#include "portraitflow/image.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace portraitflow {

namespace {

constexpr size_t kPoolAlignment = 64;

float* pool_aligned_alloc(size_t float_count, const HostAllocator& allocator) {
    if (float_count == 0) {
        return nullptr;
    }
    const size_t bytes = float_count * sizeof(float);
    if (allocator.is_custom()) {
        void* ptr = allocator.alloc(allocator.user_data, bytes, kPoolAlignment);
        if (!ptr) {
            throw std::bad_alloc();
        }
        return static_cast<float*>(ptr);
    }
#if defined(_WIN32)
    void* ptr = _aligned_malloc(bytes, kPoolAlignment);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return static_cast<float*>(ptr);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPoolAlignment, bytes) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    return static_cast<float*>(ptr);
#endif
}

void pool_aligned_free(float* ptr, size_t capacity_floats, const HostAllocator& allocator) {
    if (!ptr) {
        return;
    }
    if (allocator.is_custom()) {
        allocator.free(allocator.user_data, ptr, capacity_floats * sizeof(float), kPoolAlignment);
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Per-pool liveness guard ensuring ImageBuffers that outlive HostBufferPool free safely.
struct PoolLifeToken {
    std::mutex mutex;
    bool alive = true;
};

struct PoolRegistry {
    std::mutex mutex;
    std::unordered_map<const HostBufferPool*, std::shared_ptr<PoolLifeToken>> tokens;

    std::shared_ptr<PoolLifeToken> get_or_create(const HostBufferPool* pool) {
        std::lock_guard<std::mutex> lock(mutex);
        auto& tok = tokens[pool];
        if (!tok) {
            tok = std::make_shared<PoolLifeToken>();
        }
        return tok;
    }

    std::shared_ptr<PoolLifeToken> detach(const HostBufferPool* pool) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = tokens.find(pool);
        if (it == tokens.end()) {
            return nullptr;
        }
        auto tok = std::move(it->second);
        tokens.erase(it);
        return tok;
    }
};

PoolRegistry& pool_registry() {
    static PoolRegistry* registry = new PoolRegistry();
    return *registry;
}

}  // namespace

HostBufferPool::HostBufferPool(HostAllocator allocator) : allocator_(allocator) {}

HostBufferPool::~HostBufferPool() {
    if (auto token = pool_registry().detach(this)) {
        std::lock_guard<std::mutex> life_lock(token->mutex);
        token->alive = false;
    }
    clear();
}

ImagePtr HostBufferPool::acquire(int32_t width, int32_t height, int32_t channels, bool allocate_host) {
    if (!allocate_host || width <= 0 || height <= 0 || channels <= 0) {
        return std::make_shared<ImageBuffer>(width, height, channels, allocator_);
    }

    const size_t needed =
        static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels);
    const size_t capacity_floats = ((needed + 15u) / 16u) * 16u;
    const uint64_t capacity_bytes = static_cast<uint64_t>(capacity_floats) * sizeof(float);

    float* ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = free_lists_.find(capacity_floats);
        if (it != free_lists_.end() && !it->second.empty()) {
            ptr = it->second.back();
            it->second.pop_back();
            ++stats_.pool_hits;
            ++stats_.in_use_buffers;
        }
    }

    if (ptr == nullptr) {
        ptr = pool_aligned_alloc(capacity_floats, allocator_);
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.pool_misses;
        ++stats_.total_allocations;
        ++stats_.in_use_buffers;
        stats_.current_bytes += capacity_bytes;
        if (stats_.current_bytes > stats_.peak_bytes) {
            stats_.peak_bytes = stats_.current_bytes;
        }
    }

    auto token = pool_registry().get_or_create(this);
    const HostAllocator alloc_copy = allocator_;
    ImageBuffer::HostReleaser releaser = [this, token, alloc_copy](float* released_ptr, size_t cap) {
        if (!released_ptr) {
            return;
        }
        std::lock_guard<std::mutex> life_lock(token->mutex);
        if (token->alive) {
            this->release_buffer(released_ptr, cap);
        } else {
            pool_aligned_free(released_ptr, cap, alloc_copy);
        }
    };

    try {
        return std::make_shared<ImageBuffer>(width, height, channels, ptr, capacity_floats, std::move(releaser));
    } catch (...) {
        release_buffer(ptr, capacity_floats);
        throw;
    }
}

void HostBufferPool::ensure_host_backing(const ImageBuffer& buf) {
    if (buf.has_host_memory()) {
        return;
    }
    const size_t needed = buf.float_count();
    if (needed == 0) {
        return;
    }
    const size_t capacity_floats = ((needed + 15u) / 16u) * 16u;
    const uint64_t capacity_bytes = static_cast<uint64_t>(capacity_floats) * sizeof(float);

    float* ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = free_lists_.find(capacity_floats);
        if (it != free_lists_.end() && !it->second.empty()) {
            ptr = it->second.back();
            it->second.pop_back();
            ++stats_.pool_hits;
            ++stats_.in_use_buffers;
        }
    }

    if (ptr == nullptr) {
        ptr = pool_aligned_alloc(capacity_floats, allocator_);
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.pool_misses;
        ++stats_.total_allocations;
        ++stats_.in_use_buffers;
        stats_.current_bytes += capacity_bytes;
        if (stats_.current_bytes > stats_.peak_bytes) {
            stats_.peak_bytes = stats_.current_bytes;
        }
    }

    auto token = pool_registry().get_or_create(this);
    const HostAllocator alloc_copy = allocator_;
    ImageBuffer::HostReleaser releaser = [this, token, alloc_copy](float* released_ptr, size_t cap) {
        if (!released_ptr) {
            return;
        }
        std::lock_guard<std::mutex> life_lock(token->mutex);
        if (token->alive) {
            this->release_buffer(released_ptr, cap);
        } else {
            pool_aligned_free(released_ptr, cap, alloc_copy);
        }
    };

    if (!buf.attach_host_memory(ptr, capacity_floats, std::move(releaser))) {
        release_buffer(ptr, capacity_floats);
    }
}

void HostBufferPool::release_buffer(float* ptr, size_t capacity_floats) {
    std::lock_guard<std::mutex> lock(mutex_);
    free_lists_[capacity_floats].push_back(ptr);
    if (stats_.in_use_buffers > 0) {
        --stats_.in_use_buffers;
    }
}

void HostBufferPool::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& kv : free_lists_) {
        const size_t capacity_floats = kv.first;
        const uint64_t entry_bytes = static_cast<uint64_t>(capacity_floats) * sizeof(float);
        for (float* ptr : kv.second) {
            pool_aligned_free(ptr, capacity_floats, allocator_);
            if (stats_.current_bytes >= entry_bytes) {
                stats_.current_bytes -= entry_bytes;
            } else {
                stats_.current_bytes = 0;
            }
        }
    }
    free_lists_.clear();
}

MemoryStats HostBufferPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void HostBufferPool::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.total_allocations = 0;
    stats_.pool_hits = 0;
    stats_.pool_misses = 0;
    stats_.peak_bytes = stats_.current_bytes;
}

}  // namespace portraitflow
