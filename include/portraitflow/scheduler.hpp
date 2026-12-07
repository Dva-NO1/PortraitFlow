#pragma once

#include "portraitflow/backend.hpp"
#include "portraitflow/cache.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/pipeline.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace portraitflow {

enum class TaskPriority {
    InteractivePreview = 0,  // Highest: UI interactive drag/render
    Thumbnail = 1,           // Medium: Background filmstrip & prefetch
    BatchExport = 2          // Lowest: Offline multi-image export
};

class CancellationToken {
public:
    void cancel() { cancelled_.store(true, std::memory_order_release); }
    bool is_cancelled() const { return cancelled_.load(std::memory_order_acquire); }

private:
    std::atomic<bool> cancelled_{false};
};

struct SchedulerStats {
    uint64_t tasks_submitted = 0;
    uint64_t tasks_completed = 0;
    uint64_t tasks_cancelled = 0;
    uint64_t interactive_completed = 0;
    uint64_t thumbnail_completed = 0;
    uint64_t batch_completed = 0;
    uint64_t high_priority_preemptions = 0;
    size_t max_queue_depth = 0;
    double mean_interactive_wait_ms = 0.0;
};

class AsyncTaskScheduler {
public:
    // Defaults to 2 workers cleanly separated or configurable (1 for single GPU lane, >=2 for I/O+compute).
    explicit AsyncTaskScheduler(size_t worker_threads = 2);
    ~AsyncTaskScheduler();

    AsyncTaskScheduler(const AsyncTaskScheduler&) = delete;
    AsyncTaskScheduler& operator=(const AsyncTaskScheduler&) = delete;

    // Enqueues work under strict priority ordering.
    // If supersede_key is non-empty, any queued (not yet started) task sharing the same supersede_key
    // is cancelled cleanly before enqueueing the replacement (ideal for rapid slider dragging).
    template <typename Fn>
    auto submit(TaskPriority priority,
                Fn&& fn,
                const std::string& supersede_key = "")
        -> std::pair<std::future<decltype(fn(std::declval<const CancellationToken&>()))>,
                     std::shared_ptr<CancellationToken>>;

    // Convenience overload without cancellation parameter.
    std::future<void> submit_simple(TaskPriority priority,
                                    std::function<void()> fn,
                                    const std::string& supersede_key = "");

    size_t pending_count() const;
    void cancel_by_key(const std::string& supersede_key);
    void wait_all();
    void shutdown();
    SchedulerStats stats() const;

private:
    struct QueuedTask {
        TaskPriority priority = TaskPriority::BatchExport;
        uint64_t seq = 0;
        std::string supersede_key;
        std::shared_ptr<CancellationToken> cancel_token;
        std::chrono::steady_clock::time_point submit_time;
        std::function<void(const CancellationToken&)> work;
    };

    struct TaskComparator {
        bool operator()(const std::shared_ptr<QueuedTask>& a,
                        const std::shared_ptr<QueuedTask>& b) const {
            if (a->priority != b->priority) {
                return static_cast<int>(a->priority) > static_cast<int>(b->priority);
            }
            return a->seq > b->seq;
        }
    };

    void enqueue_task(std::shared_ptr<QueuedTask> task);
    void worker_loop();

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::priority_queue<std::shared_ptr<QueuedTask>,
                        std::vector<std::shared_ptr<QueuedTask>>,
                        TaskComparator>
        queue_;
    std::vector<std::thread> workers_;
    uint64_t next_seq_ = 1;
    size_t active_tasks_ = 0;
    double total_interactive_wait_ms_ = 0.0;
    bool stopping_ = false;
    SchedulerStats stats_;
};

template <typename Fn>
auto AsyncTaskScheduler::submit(TaskPriority priority,
                                Fn&& fn,
                                const std::string& supersede_key)
    -> std::pair<std::future<decltype(fn(std::declval<const CancellationToken&>()))>,
                 std::shared_ptr<CancellationToken>> {
    using Ret = decltype(fn(std::declval<const CancellationToken&>()));
    auto token = std::make_shared<CancellationToken>();
    auto promise = std::make_shared<std::promise<Ret>>();
    std::future<Ret> fut = promise->get_future();

    auto task = std::make_shared<QueuedTask>();
    task->priority = priority;
    task->supersede_key = supersede_key;
    task->cancel_token = token;
    task->submit_time = std::chrono::steady_clock::now();

    auto fn_ptr = std::make_shared<std::decay_t<Fn>>(std::forward<Fn>(fn));
    task->work = [promise, fn_ptr](const CancellationToken& tok) mutable {
        try {
            if constexpr (std::is_void_v<Ret>) {
                (*fn_ptr)(tok);
                promise->set_value();
            } else {
                promise->set_value((*fn_ptr)(tok));
            }
        } catch (...) {
            promise->set_exception(std::current_exception());
        }
    };

    enqueue_task(std::move(task));
    return {std::move(fut), std::move(token)};
}

struct BatchItemSpec {
    std::string input_path;
    std::string output_path;
    int32_t thumb_w = 320;
    int32_t thumb_h = 214;
};

struct BatchReport {
    size_t total_items = 0;
    size_t succeeded = 0;
    size_t failed = 0;
    double total_wall_ms = 0.0;
    uint64_t peak_host_pool_bytes = 0;
    uint64_t peak_device_pool_bytes = 0;
    double host_pool_hit_rate = 0.0;
    double device_pool_hit_rate = 0.0;
    uint64_t l1_prefetch_hits = 0;
    uint64_t l2_prefetch_hits = 0;
    double max_interactive_wait_ms = 0.0;
    std::vector<std::string> errors;
};

// Coordinates background L1/L2 preloading alongside queued Thumbnail + BatchExport tasks
// on a single-slot or multi-slot AsyncTaskScheduler without starving InteractivePreview jobs.
class BatchProcessor {
public:
    static BatchReport run_batch(const std::vector<BatchItemSpec>& items,
                                 const std::vector<EffectSpec>& effects,
                                 ComputeBackend& backend,
                                 MultiLevelCache& cache,
                                 AsyncTaskScheduler* external_scheduler = nullptr,
                                 ColorSpace export_space = ColorSpace::SRGB,
                                 bool embed_icc = true,
                                 bool with_face_analysis = true,
                                 int32_t tile_size = 256,
                                 size_t prefetch_ahead = 2,
                                 bool enable_fusion = true);
};

}  // namespace portraitflow
