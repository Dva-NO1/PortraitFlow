#include "portraitflow/scheduler.hpp"
#include "portraitflow/color_management.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace portraitflow {
namespace {

struct InteractiveTrackerRegistry {
    std::mutex mutex;
    std::unordered_map<const AsyncTaskScheduler*, std::vector<double*>> max_waits;

    void register_tracker(const AsyncTaskScheduler* sched, double* max_wait_ptr) {
        std::lock_guard<std::mutex> lock(mutex);
        max_waits[sched].push_back(max_wait_ptr);
    }

    void unregister_tracker(const AsyncTaskScheduler* sched, double* max_wait_ptr) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = max_waits.find(sched);
        if (it == max_waits.end()) {
            return;
        }
        auto& vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), max_wait_ptr), vec.end());
        if (vec.empty()) {
            max_waits.erase(it);
        }
    }

    void record_wait(const AsyncTaskScheduler* sched, double wait_ms) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = max_waits.find(sched);
        if (it == max_waits.end()) {
            return;
        }
        for (double* ptr : it->second) {
            if (ptr != nullptr && wait_ms > *ptr) {
                *ptr = wait_ms;
            }
        }
    }
};

InteractiveTrackerRegistry& interactive_tracker_registry() {
    static InteractiveTrackerRegistry* reg = new InteractiveTrackerRegistry();
    return *reg;
}

class ScopedInteractiveTracker {
public:
    explicit ScopedInteractiveTracker(const AsyncTaskScheduler* sched) : sched_(sched) {
        if (sched_ != nullptr) {
            interactive_tracker_registry().register_tracker(sched_, &max_wait_ms_);
        }
    }

    ~ScopedInteractiveTracker() {
        if (sched_ != nullptr) {
            interactive_tracker_registry().unregister_tracker(sched_, &max_wait_ms_);
        }
    }

    double max_wait_ms() const {
        return max_wait_ms_;
    }

private:
    const AsyncTaskScheduler* sched_ = nullptr;
    double max_wait_ms_ = 0.0;
};

// Lightweight DAG node injecting precomputed L2 FaceAnalysisResult outputs without rerunning CNN detection.
class CachedFaceAnalysisNode : public Node {
public:
    explicit CachedFaceAnalysisNode(const FaceAnalysisResult& res)
        : Node("FaceAnalysisCached", "FaceAnalysis"),
          landmarks_buf_(encode_landmarks_buffer(res.landmarks)),
          skin_mask_(res.skin_mask),
          face_mask_(res.face_mask),
          cheek_mask_(res.cheek_mask) {}

    std::vector<std::string> input_ports() const override { return {}; }
    std::vector<std::string> output_ports() const override {
        return {"landmarks", "skin_mask", "face_mask", "cheek_mask"};
    }

    void execute(const NodeExecutionContext& ctx) override {
        ctx.outputs["landmarks"] = landmarks_buf_;
        ctx.outputs["skin_mask"] = skin_mask_;
        ctx.outputs["face_mask"] = face_mask_;
        ctx.outputs["cheek_mask"] = cheek_mask_;
    }

private:
    ConstImagePtr landmarks_buf_;
    ConstImagePtr skin_mask_;
    ConstImagePtr face_mask_;
    ConstImagePtr cheek_mask_;
};

}  // namespace

AsyncTaskScheduler::AsyncTaskScheduler(size_t worker_threads) {
    const size_t count = std::max<size_t>(1, worker_threads);
    workers_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        workers_.emplace_back(&AsyncTaskScheduler::worker_loop, this);
    }
}

AsyncTaskScheduler::~AsyncTaskScheduler() {
    shutdown();
}

std::future<void> AsyncTaskScheduler::submit_simple(TaskPriority priority,
                                                    std::function<void()> fn,
                                                    const std::string& supersede_key) {
    auto res = submit(
        priority,
        [f = std::move(fn)](const CancellationToken& tok) {
            if (!tok.is_cancelled() && f) {
                f();
            }
        },
        supersede_key);
    return std::move(res.first);
}

void AsyncTaskScheduler::enqueue_task(std::shared_ptr<QueuedTask> task) {
    if (!task) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            if (task->cancel_token) {
                task->cancel_token->cancel();
            }
            ++stats_.tasks_cancelled;
            return;
        }

        if (!task->supersede_key.empty() && !queue_.empty()) {
            std::vector<std::shared_ptr<QueuedTask>> kept;
            kept.reserve(queue_.size());
            while (!queue_.empty()) {
                std::shared_ptr<QueuedTask> q = queue_.top();
                queue_.pop();
                if (q->cancel_token && q->cancel_token->is_cancelled()) {
                    ++stats_.tasks_cancelled;
                    continue;
                }
                if (q->supersede_key == task->supersede_key) {
                    if (q->cancel_token) {
                        q->cancel_token->cancel();
                    }
                    ++stats_.tasks_cancelled;
                    continue;
                }
                kept.push_back(std::move(q));
            }
            queue_ = decltype(queue_)(TaskComparator{}, std::move(kept));
        }

        task->seq = next_seq_++;
        ++stats_.tasks_submitted;
        queue_.push(std::move(task));
        if (queue_.size() > stats_.max_queue_depth) {
            stats_.max_queue_depth = queue_.size();
        }
    }
    cv_.notify_one();
}

size_t AsyncTaskScheduler::pending_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
}

void AsyncTaskScheduler::cancel_by_key(const std::string& supersede_key) {
    if (supersede_key.empty()) {
        return;
    }
    bool became_idle = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!queue_.empty()) {
            std::vector<std::shared_ptr<QueuedTask>> kept;
            kept.reserve(queue_.size());
            while (!queue_.empty()) {
                std::shared_ptr<QueuedTask> q = queue_.top();
                queue_.pop();
                if (q->cancel_token && q->cancel_token->is_cancelled()) {
                    ++stats_.tasks_cancelled;
                    continue;
                }
                if (q->supersede_key == supersede_key) {
                    if (q->cancel_token) {
                        q->cancel_token->cancel();
                    }
                    ++stats_.tasks_cancelled;
                    continue;
                }
                kept.push_back(std::move(q));
            }
            queue_ = decltype(queue_)(TaskComparator{}, std::move(kept));
        }
        became_idle = (queue_.empty() && active_tasks_ == 0);
    }
    if (became_idle) {
        idle_cv_.notify_all();
    }
}

void AsyncTaskScheduler::wait_all() {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait(lock, [this]() { return queue_.empty() && active_tasks_ == 0; });
}

void AsyncTaskScheduler::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ && workers_.empty()) {
            return;
        }
        stopping_ = true;
    }
    cv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    workers_.clear();
}

SchedulerStats AsyncTaskScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void AsyncTaskScheduler::worker_loop() {
    while (true) {
        std::shared_ptr<QueuedTask> task;
        double interactive_wait_ms = 0.0;
        bool is_interactive = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty()) {
                return;
            }

            task = queue_.top();
            queue_.pop();

            if (task->cancel_token && task->cancel_token->is_cancelled()) {
                ++stats_.tasks_cancelled;
                if (queue_.empty() && active_tasks_ == 0) {
                    idle_cv_.notify_all();
                }
                continue;
            }

            ++active_tasks_;
            is_interactive = (task->priority == TaskPriority::InteractivePreview);
            if (is_interactive) {
                interactive_wait_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - task->submit_time)
                                          .count();

                // Detect whether this InteractivePreview is jumping ahead of already-queued lower-priority tasks.
                if (!queue_.empty()) {
                    std::vector<std::shared_ptr<QueuedTask>> snapshot;
                    snapshot.reserve(queue_.size());
                    bool preempted = false;
                    while (!queue_.empty()) {
                        std::shared_ptr<QueuedTask> q = queue_.top();
                        queue_.pop();
                        if (!preempted &&
                            q->seq < task->seq &&
                            static_cast<int>(q->priority) > static_cast<int>(TaskPriority::InteractivePreview) &&
                            (!q->cancel_token || !q->cancel_token->is_cancelled())) {
                            preempted = true;
                        }
                        snapshot.push_back(std::move(q));
                    }
                    queue_ = decltype(queue_)(TaskComparator{}, std::move(snapshot));
                    if (preempted) {
                        ++stats_.high_priority_preemptions;
                    }
                }
            }
        }

        if (is_interactive) {
            interactive_tracker_registry().record_wait(this, interactive_wait_ms);
        }

        if (task->work) {
            const CancellationToken fallback_token;
            const CancellationToken& tok = task->cancel_token ? *task->cancel_token : fallback_token;
            try {
                task->work(tok);
            } catch (...) {
            }
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (active_tasks_ > 0) {
                --active_tasks_;
            }
            ++stats_.tasks_completed;
            switch (task->priority) {
                case TaskPriority::InteractivePreview:
                    ++stats_.interactive_completed;
                    total_interactive_wait_ms_ += interactive_wait_ms;
                    stats_.mean_interactive_wait_ms =
                        total_interactive_wait_ms_ / static_cast<double>(stats_.interactive_completed);
                    break;
                case TaskPriority::Thumbnail:
                    ++stats_.thumbnail_completed;
                    break;
                case TaskPriority::BatchExport:
                    ++stats_.batch_completed;
                    break;
            }
            if (queue_.empty() && active_tasks_ == 0) {
                idle_cv_.notify_all();
            }
        }
    }
}

BatchReport BatchProcessor::run_batch(const std::vector<BatchItemSpec>& items,
                                      const std::vector<EffectSpec>& effects,
                                      ComputeBackend& backend,
                                      MultiLevelCache& cache,
                                      AsyncTaskScheduler* external_scheduler,
                                      ColorSpace export_space,
                                      bool embed_icc,
                                      bool with_face_analysis,
                                      int32_t tile_size,
                                      size_t prefetch_ahead,
                                      bool enable_fusion) {
    const auto t_batch_start = std::chrono::steady_clock::now();

    BatchReport report;
    report.total_items = items.size();
    if (items.empty()) {
        report.total_wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_batch_start).count();
        return report;
    }

    std::unique_ptr<AsyncTaskScheduler> owned_scheduler;
    AsyncTaskScheduler* sched = external_scheduler;
    if (sched == nullptr) {
        owned_scheduler = std::make_unique<AsyncTaskScheduler>(2);
        sched = owned_scheduler.get();
    }

    ScopedInteractiveTracker interactive_tracker(sched);

    backend.clear_pool();
    backend.reset_stats();
    HostBufferPool host_pool;

    struct ItemSync {
        std::atomic<int> claim{0};  // 0 = unclaimed, 1 = in-flight, 2 = done
        std::mutex mutex;
        std::condition_variable cv;

        void mark_done() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                claim.store(2, std::memory_order_release);
            }
            cv.notify_all();
        }

        void wait_until_done() {
            if (claim.load(std::memory_order_acquire) == 2) {
                return;
            }
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [this]() { return claim.load(std::memory_order_acquire) == 2; });
        }
    };

    struct BatchState {
        explicit BatchState(size_t n) : item_sync(n) {
            for (size_t i = 0; i < n; ++i) {
                item_sync[i] = std::make_unique<ItemSync>();
            }
        }

        std::vector<std::unique_ptr<ItemSync>> item_sync;
        std::mutex prefetch_submit_mutex;
        size_t next_prefetch_idx = 0;
        std::vector<std::future<void>> prefetch_futures;

        std::atomic<uint64_t> l1_hits{0};
        std::atomic<uint64_t> l2_hits{0};
        std::atomic<size_t> succeeded{0};
        std::atomic<size_t> failed{0};
        std::mutex error_mutex;
        std::vector<std::string> errors;
    };

    const size_t n = items.size();
    auto state = std::make_shared<BatchState>(n);
    state->prefetch_futures.resize(n);

    auto run_prefetch_item = [&, state](size_t idx) {
        ItemSync& sync = *state->item_sync[idx];
        int expected = 0;
        if (!sync.claim.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            return;
        }
        struct DoneGuard {
            ItemSync& s;
            ~DoneGuard() { s.mark_done(); }
        } guard{sync};

        try {
            const uint64_t rev = cache.current_analysis_revision(items[idx].input_path);
            DecodedImage dec = cache.load_or_get_l1(items[idx].input_path, ColorSpace::LinearSRGB, rev);
            if (with_face_analysis && dec.image) {
                (void)cache.analyze_or_get_l2(items[idx].input_path, *dec.image, rev, true);
            }
        } catch (...) {
            // Defer error reporting to BatchExport so each item's failure is accounted once.
        }
    };

    auto schedule_prefetch_up_to = [&, state](size_t limit_idx) {
        if (prefetch_ahead == 0) {
            return;
        }
        const size_t clamped_limit = std::min(n, limit_idx);
        std::lock_guard<std::mutex> lock(state->prefetch_submit_mutex);
        while (state->next_prefetch_idx < clamped_limit) {
            const size_t j = state->next_prefetch_idx++;
            state->prefetch_futures[j] = sched->submit_simple(
                TaskPriority::Thumbnail,
                [run_prefetch_item, j]() { run_prefetch_item(j); });
        }
    };

    // Prime initial prefetch window before queueing BatchExport work.
    if (prefetch_ahead > 0) {
        schedule_prefetch_up_to(std::min(n, prefetch_ahead));
    }

    constexpr uint64_t kMaxBatchPoolBytes = 512ULL * 1024ULL * 1024ULL;

    std::vector<std::future<void>> export_futures;
    export_futures.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        export_futures.push_back(sched->submit_simple(
            TaskPriority::BatchExport,
            [&, state, i, schedule_prefetch_up_to]() {
                if (prefetch_ahead > 0) {
                    schedule_prefetch_up_to(std::min(n, i + 1u + prefetch_ahead));
                }

                auto record_error = [&](const std::string& msg) {
                    state->failed.fetch_add(1, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(state->error_mutex);
                    state->errors.push_back("item[" + std::to_string(i) + "] (" + items[i].input_path + "): " + msg);
                };

                try {
                    ItemSync& sync = *state->item_sync[i];
                    int expected = 0;
                    if (sync.claim.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
                        sync.mark_done();
                    } else {
                        sync.wait_until_done();
                    }

                    const uint64_t rev = cache.current_analysis_revision(items[i].input_path);
                    DecodedImage decoded;
                    if (cache.get_l1(items[i].input_path, ColorSpace::LinearSRGB, rev, decoded)) {
                        state->l1_hits.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        decoded = load_image_file(items[i].input_path, ColorSpace::LinearSRGB);
                        cache.put_l1(items[i].input_path, ColorSpace::LinearSRGB, rev, decoded);
                    }

                    if (!decoded.image) {
                        record_error("decoded image is null");
                        return;
                    }

                    FaceAnalysisResult fa;
                    if (with_face_analysis) {
                        if (cache.get_l2(items[i].input_path,
                                         decoded.image->width(),
                                         decoded.image->height(),
                                         rev,
                                         fa)) {
                            state->l2_hits.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            fa = FaceAnalyzer::analyze(*decoded.image, true);
                            cache.put_l2(items[i].input_path,
                                         decoded.image->width(),
                                         decoded.image->height(),
                                         rev,
                                         fa);
                        }
                    }

                    bool exported = false;
                    {
                        PortraitSession session(decoded.image, effects, true, 4.0f, false);
                        if (with_face_analysis) {
                            auto fa_node = std::make_shared<CachedFaceAnalysisNode>(fa);
                            const NodeId fa_id = session.graph().add_node(std::move(fa_node));
                            const auto& effect_ids = session.pipeline().effect_ids;
                            for (size_t k = 0; k < effect_ids.size() && k < effects.size(); ++k) {
                                const EffectKind kind = effects[k].kind;
                                if (is_geometry_effect(kind)) {
                                    session.graph().connect(fa_id, "landmarks", effect_ids[k], "landmarks");
                                } else if (kind == EffectKind::Rosiness) {
                                    session.graph().connect(fa_id, "cheek_mask", effect_ids[k], "mask");
                                } else if (kind == EffectKind::SkinTone || kind == EffectKind::Whitening) {
                                    session.graph().connect(fa_id, "skin_mask", effect_ids[k], "mask");
                                }
                            }
                        }

                        exported = ColorManager::export_session_to_file(
                            session,
                            backend,
                            host_pool,
                            items[i].output_path,
                            export_space,
                            tile_size,
                            embed_icc,
                            enable_fusion,
                            94,
                            nullptr);
                        session.graph().clear_cache();
                    }

                    if (host_pool.stats().current_bytes > kMaxBatchPoolBytes) {
                        host_pool.clear();
                    }
                    if (backend.device_memory_stats().current_bytes > kMaxBatchPoolBytes) {
                        backend.clear_pool();
                    }

                    if (exported) {
                        state->succeeded.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        record_error("export_session_to_file returned false for '" + items[i].output_path + "'");
                    }
                } catch (const std::exception& ex) {
                    record_error(ex.what());
                } catch (...) {
                    record_error("unknown exception");
                }
            }));
    }

    for (std::future<void>& fut : export_futures) {
        if (fut.valid()) {
            fut.wait();
        }
    }

    {
        std::lock_guard<std::mutex> lock(state->prefetch_submit_mutex);
        for (std::future<void>& pf : state->prefetch_futures) {
            if (pf.valid()) {
                pf.wait();
            }
        }
    }

    const MemoryStats hs = host_pool.stats();
    const MemoryStats ds = backend.device_memory_stats();
    const uint64_t h_total = hs.pool_hits + hs.pool_misses;
    const uint64_t d_total = ds.pool_hits + ds.pool_misses;

    report.succeeded = state->succeeded.load(std::memory_order_acquire);
    report.failed = state->failed.load(std::memory_order_acquire);
    report.peak_host_pool_bytes = hs.peak_bytes;
    report.peak_device_pool_bytes = ds.peak_bytes;
    report.host_pool_hit_rate =
        (h_total > 0) ? (static_cast<double>(hs.pool_hits) / static_cast<double>(h_total)) : 0.0;
    report.device_pool_hit_rate =
        (d_total > 0) ? (static_cast<double>(ds.pool_hits) / static_cast<double>(d_total)) : 0.0;
    report.l1_prefetch_hits = state->l1_hits.load(std::memory_order_acquire);
    report.l2_prefetch_hits = state->l2_hits.load(std::memory_order_acquire);
    report.max_interactive_wait_ms = interactive_tracker.max_wait_ms();
    report.errors = std::move(state->errors);

    host_pool.clear();
    backend.clear_pool();

    report.total_wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_batch_start).count();
    return report;
}

}  // namespace portraitflow
