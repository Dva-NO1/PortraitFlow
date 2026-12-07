#include "core/thread_pool.hpp"

#include <exception>

namespace portraitflow {

namespace {

thread_local ThreadPool* t_current_pool = nullptr;

}  // namespace

ThreadPool::ThreadPool(uint32_t num_threads) {
    if (num_threads == 0) {
        num_threads = std::thread::hardware_concurrency();
        if (num_threads == 0) {
            num_threads = 4;
        }
    }
    workers_.reserve(num_threads);
    for (uint32_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this);
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void ThreadPool::parallel_for(size_t count, const std::function<void(size_t)>& func) {
    if (count == 0) {
        return;
    }
    // Execute inline for single-item batches, single-thread pools, or nested calls.
    if (count == 1 || workers_.size() <= 1 || t_current_pool == this) {
        for (size_t i = 0; i < count; ++i) {
            func(i);
        }
        return;
    }

    std::exception_ptr first_exception = nullptr;
    std::mutex exc_mutex;
    std::function<void(size_t)> safe_func = [&](size_t idx) {
        try {
            func(idx);
        } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exception) {
                first_exception = std::current_exception();
            }
        }
    };

    BatchState batch;
    batch.func = &safe_func;
    batch.count = count;
    batch.next_index.store(0, std::memory_order_relaxed);
    // remaining tracks (uncompleted items + active participating threads), starting with +1 for caller.
    batch.remaining.store(count + 1, std::memory_order_relaxed);

    {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_done_.wait(lock, [this]() { return active_batch_ == nullptr; });
        active_batch_ = &batch;
        ++batch_generation_;
    }
    cv_work_.notify_all();

    // Calling thread actively participates so small batches have zero wakeup stall.
    while (true) {
        const size_t idx = batch.next_index.fetch_add(1, std::memory_order_relaxed);
        if (idx >= batch.count) {
            break;
        }
        (*batch.func)(idx);
        batch.remaining.fetch_sub(1, std::memory_order_acq_rel);
    }

    {
        std::unique_lock<std::mutex> lock(mutex_);
        // Stop new workers from joining this finished index range, then wait for active workers to drain.
        active_batch_ = nullptr;
        batch.remaining.fetch_sub(1, std::memory_order_acq_rel);
        cv_done_.wait(lock, [&batch]() {
            return batch.remaining.load(std::memory_order_acquire) == 0;
        });
    }
    // Wake any other external caller that may have been waiting for active_batch_ == nullptr.
    cv_done_.notify_all();

    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

void ThreadPool::worker_loop() {
    t_current_pool = this;
    uint64_t seen_generation = 0;

    while (true) {
        BatchState* batch = nullptr;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_work_.wait(lock, [this, seen_generation]() {
                return stop_ || (active_batch_ != nullptr && batch_generation_ != seen_generation);
            });
            if (stop_) {
                t_current_pool = nullptr;
                return;
            }
            seen_generation = batch_generation_;
            batch = active_batch_;
            // Register this worker as an active participant before releasing mutex_.
            batch->remaining.fetch_add(1, std::memory_order_relaxed);
        }

        while (true) {
            const size_t idx = batch->next_index.fetch_add(1, std::memory_order_relaxed);
            if (idx >= batch->count) {
                break;
            }
            (*batch->func)(idx);
            batch->remaining.fetch_sub(1, std::memory_order_acq_rel);
        }

        if (batch->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(mutex_);
            cv_done_.notify_all();
        }
    }
}

}  // namespace portraitflow
