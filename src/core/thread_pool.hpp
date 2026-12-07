#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace portraitflow {

class ThreadPool {
public:
    explicit ThreadPool(uint32_t num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t thread_count() const { return static_cast<uint32_t>(workers_.size()); }

    // Executes func(i) for i in [0, count) in parallel across worker threads and waits until done.
    void parallel_for(size_t count, const std::function<void(size_t)>& func);

private:
    struct BatchState {
        const std::function<void(size_t)>* func = nullptr;
        size_t count = 0;
        std::atomic<size_t> next_index{0};
        std::atomic<size_t> remaining{0};
    };

    void worker_loop();

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t batch_generation_ = 0;
    BatchState* active_batch_ = nullptr;
};

}  // namespace portraitflow
