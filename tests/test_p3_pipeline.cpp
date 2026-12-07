#include "portraitflow/backend.hpp"
#include "portraitflow/cache.hpp"
#include "portraitflow/color_management.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/image_utils.hpp"
#include "portraitflow/io.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/pipeline.hpp"
#include "portraitflow/scheduler.hpp"
#include "portraitflow/session_io.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace portraitflow_tests {

namespace {

using namespace portraitflow;

[[noreturn]] void fail_p3(const char* file, int line, const std::string& msg) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define PF_P3_EXPECT(cond, msg)                                  \
    do {                                                         \
        if (!(cond)) {                                           \
            std::ostringstream _pf_oss;                          \
            _pf_oss << #cond << " | " << msg;                    \
            fail_p3(__FILE__, __LINE__, _pf_oss.str());          \
        }                                                        \
    } while (false)

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& folder_name) {
        dir = std::filesystem::temp_directory_path() / folder_name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            throw std::runtime_error("Failed to create temp directory: " + dir.string());
        }
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

}  // namespace

void test_p3_json_session_roundtrip() {
    TempDirGuard tmp("portraitflow_p3_session_test");
    auto src = generate_detectable_synthetic_portrait(256, 256, 77);
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;

    std::vector<EffectSpec> specs = make_p2_effect_specs(10);
    specs[0].params["strength"] = 0.72f;
    specs[1].params["warmth"] = 0.24f;
    specs[4].enabled = false;  // Disable Whitening cleanly

    PortraitSession orig(src, specs, true, 5.25f, true);
    orig.set_export_color_space(ColorSpace::DisplayP3);
    orig.set_effect_param(8, "strength", 0.44f);
    orig.set_effect_enabled(9, false);

    // Attach explicit shifted landmarks on FaceSlim (index 2).
    PortraitLandmarks custom_lm = generate_synthetic_landmarks(256, 256);
    custom_lm.face.x += 0.03f;
    custom_lm.left_eye.x += 0.03f;
    custom_lm.right_eye.x += 0.03f;
    if (auto fs_node = std::dynamic_pointer_cast<GeometryWarpBase>(
            orig.graph().get_node(orig.pipeline().effect_ids[2]))) {
        fs_node->set_explicit_landmarks(custom_lm);
    }

    auto orig_out = orig.render_export(*cpu, host_pool, 128, true);
    PF_P3_EXPECT(orig_out != nullptr, "Original session export returned null");

    SessionDocumentMetadata meta;
    meta.source_path = "synthetic://portrait_77.png";
    meta.source_width = 256;
    meta.source_height = 256;
    meta.working_color_space = orig.working_color_space();
    meta.export_color_space = orig.export_color_space();

    const std::string json_path = (tmp.dir / "edit_session.json").string();
    PF_P3_EXPECT(save_session_json(json_path, orig, meta), "save_session_json failed");

    SessionDocumentMetadata loaded_meta;
    auto restored = load_session_json(json_path, src, &loaded_meta);
    PF_P3_EXPECT(restored != nullptr, "load_session_json returned null");
    PF_P3_EXPECT(loaded_meta.source_path == meta.source_path, "Loaded source_path mismatch");
    PF_P3_EXPECT(loaded_meta.engine_version == PORTRAITFLOW_VERSION_STRING,
                 "Loaded engine_version mismatch: " + loaded_meta.engine_version);
    PF_P3_EXPECT(loaded_meta.export_color_space == ColorSpace::DisplayP3, "Loaded export color space mismatch");
    PF_P3_EXPECT(restored->export_color_space() == ColorSpace::DisplayP3,
                 "Restored session export_color_space mismatch");
    PF_P3_EXPECT(std::fabs(restored->split_sigma() - 5.25f) < 1e-5f,
                 "Restored split_sigma mismatch");
    PF_P3_EXPECT(restored->with_face_analysis(), "Restored with_face_analysis should be true");
    PF_P3_EXPECT(restored->pipeline().effect_ids.size() == 10, "Restored effect count mismatch");

    // Verify restored enabled flags and explicit landmarks survived round-trip.
    PF_P3_EXPECT(!restored->graph().get_node(restored->pipeline().effect_ids[4])->is_enabled(),
                 "Whitening enabled=false lost across JSON round-trip");
    PF_P3_EXPECT(!restored->graph().get_node(restored->pipeline().effect_ids[9])->is_enabled(),
                 "BodySlim enabled=false lost across JSON round-trip");
    auto restored_fs = std::dynamic_pointer_cast<GeometryWarpBase>(
        restored->graph().get_node(restored->pipeline().effect_ids[2]));
    PF_P3_EXPECT(restored_fs && restored_fs->has_explicit_landmarks(),
                 "Explicit landmarks lost on FaceSlim across JSON round-trip");
    PF_P3_EXPECT(std::fabs(restored_fs->explicit_landmarks().face.x - custom_lm.face.x) < 1e-5f,
                 "Restored explicit landmark coordinate mismatch");

    // Execute restored session and verify bit-exact (0.0f) pixel identity with original session!
    auto restored_out = restored->render_export(*cpu, host_pool, 128, true);
    PF_P3_EXPECT(restored_out != nullptr, "Restored session export returned null");
    const auto diff = compare_images(*orig_out, *restored_out);
    PF_P3_EXPECT(diff.max_abs_diff == 0.0f,
                 "JSON session round-trip not pixel-identical: max_abs=" + std::to_string(diff.max_abs_diff));

    // Malformed JSON should fail cleanly with nullptr or exception rather than crashing.
    bool handled_bad_json = false;
    try {
        auto bad = deserialize_session_json("{ not valid json", src);
        handled_bad_json = (bad == nullptr);
    } catch (const std::exception&) {
        handled_bad_json = true;
    }
    PF_P3_EXPECT(handled_bad_json, "Malformed JSON did not fail cleanly");
}

void test_p3_color_management_and_icc_roundtrip() {
    PF_P3_EXPECT(ColorManager::is_lcms_available(),
                 "LittleCMS (lcms2) must be compiled and available in Stage P3");

    // 1. ICC profile creation & identification via LittleCMS.
    const auto icc_srgb = ColorManager::create_icc_profile(ColorSpace::SRGB);
    const auto icc_p3 = ColorManager::create_icc_profile(ColorSpace::DisplayP3);
    const auto icc_lin = ColorManager::create_icc_profile(ColorSpace::LinearSRGB);
    PF_P3_EXPECT(icc_srgb.size() > 100 && icc_p3.size() > 100 && icc_lin.size() > 100,
                 "Generated ICC profile unexpectedly small");

    ColorSpace id_cs = ColorSpace::LinearSRGB;
    std::string desc;
    PF_P3_EXPECT(ColorManager::identify_icc_profile(icc_srgb, id_cs, &desc) && id_cs == ColorSpace::SRGB,
                 "Failed to identify sRGB ICC profile: " + desc);
    PF_P3_EXPECT(ColorManager::identify_icc_profile(icc_p3, id_cs, &desc) && id_cs == ColorSpace::DisplayP3,
                 "Failed to identify Display P3 ICC profile: " + desc);
    PF_P3_EXPECT(ColorManager::identify_icc_profile(icc_lin, id_cs, &desc) && id_cs == ColorSpace::LinearSRGB,
                 "Failed to identify Linear sRGB ICC profile: " + desc);

    // 2. Round-trip numerical accuracy (LinearSRGB -> DisplayP3 -> LinearSRGB) and gamut delta vs sRGB.
    auto src_lin = generate_synthetic_portrait(128, 96, 42);
    auto as_srgb = ColorManager::convert_color_space(*src_lin, ColorSpace::LinearSRGB, ColorSpace::SRGB);
    auto as_p3 = ColorManager::convert_color_space(*src_lin, ColorSpace::LinearSRGB, ColorSpace::DisplayP3);
    PF_P3_EXPECT(compare_images(*as_srgb, *as_p3).rmse > 1e-3,
                 "Display P3 conversion did not produce expected gamut difference from sRGB");

    auto back_lin = ColorManager::transform_with_icc_to_linear(*as_p3, icc_p3, ColorSpace::SRGB);
    const auto rt_diff = compare_images(*src_lin, *back_lin);
    PF_P3_EXPECT(rt_diff.max_abs_diff < 1e-3f && rt_diff.rmse < 2e-4,
                 "Display P3 ICC -> LinearSRGB transform round-trip error too large: max_abs=" +
                     std::to_string(rt_diff.max_abs_diff) + " rmse=" + std::to_string(rt_diff.rmse));

    // 3. Export session with real ICC embedding in PNG, JPEG, and TIFF, then reload & verify ICC.
    TempDirGuard tmp("portraitflow_p3_icc_export");
    auto cpu = create_cpu_backend(4);
    HostBufferPool host_pool;
    PortraitSession session(src_lin, make_p2_effect_specs(3), true, 4.0f, false);
    session.set_export_color_space(ColorSpace::DisplayP3);

    auto working_export = session.render_export(*cpu, host_pool, 64, true);
    auto working_preview = session.render_preview(64, 48, *cpu, host_pool, 64, true);
    PF_P3_EXPECT(working_export && working_preview, "Color-managed preview/export render failed");

    // Verify preview and downsampled export remain consistent after identical Display P3 output transform.
    auto exp_down = resize_bilinear_cpu(*working_export, 64, 48);
    auto exp_p3 = ColorManager::prepare_for_export(*exp_down, ColorSpace::DisplayP3);
    auto prev_p3 = ColorManager::prepare_for_export(*working_preview, ColorSpace::DisplayP3);
    const auto pe_diff = compare_images(*exp_p3, *prev_p3);
    PF_P3_EXPECT(pe_diff.rmse < 0.015,
                 "Color-managed Display P3 preview vs export parity diverged: rmse=" +
                     std::to_string(pe_diff.rmse));

    for (const std::string& ext : {std::string(".png"), std::string(".jpg"), std::string(".tif")}) {
        const std::string out_path = (tmp.dir / ("icc_p3_export" + ext)).string();
        PF_P3_EXPECT(ColorManager::export_session_to_file(
                         session, *cpu, host_pool, out_path, ColorSpace::DisplayP3, 64, true, false, 95),
                     "export_session_to_file failed for " + ext);

        DecodedImage reloaded = load_image_file(out_path, ColorSpace::LinearSRGB);
        PF_P3_EXPECT(reloaded.image != nullptr, "Reload failed for " + out_path);
        PF_P3_EXPECT(!reloaded.icc_profile.empty(),
                     "Embedded ICC profile missing after reload for " + ext);
        PF_P3_EXPECT(reloaded.source_color_space == ColorSpace::DisplayP3,
                     "Reloaded ICC profile was not recognized as DisplayP3 for " + ext +
                         " (got " + color_space_name(reloaded.source_color_space) + ")");

        const double max_rmse = (ext == ".jpg") ? 0.025 : 0.008;
        const auto io_diff = compare_images(*working_export, *reloaded.image);
        PF_P3_EXPECT(io_diff.rmse < max_rmse,
                     "Display P3 ICC file round-trip mismatch for " + ext +
                         ": rmse=" + std::to_string(io_diff.rmse));
    }
}

void test_p3_multi_level_cache_and_invalidation() {
    TempDirGuard tmp("portraitflow_p3_cache_test");
    auto src_a = generate_detectable_synthetic_portrait(256, 256, 42);
    auto src_b = generate_detectable_synthetic_portrait(256, 256, 99);
    const std::string path_a = (tmp.dir / "photo_a.png").string();
    PF_P3_EXPECT(save_image_file(path_a, *src_a, ColorSpace::SRGB), "Failed writing test PNG");

    // Keep L3 budget tight (~6 buffers) to exercise bounded LRU eviction cleanly.
    MultiLevelCacheConfig cfg;
    cfg.max_l1_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.max_l2_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.max_l3_bytes = 256ULL * 256ULL * 4ULL * sizeof(float) * 3ULL;
    MultiLevelCache cache(cfg);

    // 1. L1 decode cache: key includes target ColorSpace -> different ColorSpace must NOT reuse wrong cache!
    const uint64_t rev0 = cache.current_analysis_revision("imgA");
    auto dec1 = cache.load_or_get_l1(path_a, ColorSpace::LinearSRGB, rev0);
    auto dec2 = cache.load_or_get_l1(path_a, ColorSpace::LinearSRGB, rev0);
    auto dec_srgb = cache.load_or_get_l1(path_a, ColorSpace::SRGB, rev0);
    PF_P3_EXPECT(dec1.image && dec2.image && dec_srgb.image, "L1 decode failed");
    PF_P3_EXPECT(compare_images(*dec2.image, *dec_srgb.image).rmse > 0.05,
                 "L1 falsely reused LinearSRGB buffer for SRGB request");
    auto st1 = cache.stats();
    PF_P3_EXPECT(st1.l1_hits == 1 && st1.l1_misses == 2,
                 "Unexpected L1 hit/miss counts");

    // 2. Spec 4.3 complex dependency rule:
    //    - Downstream beauty (SkinSmoothing, Whitening, Rosiness) keeps L2 FaceAnalysis valid.
    //    - Upstream Exposure/Brightening or Geometry invalidates L2 FaceAnalysis AND rejects stale L3!
    PF_P3_EXPECT(!effect_invalidates_face_analysis(EffectKind::SkinSmoothing),
                 "SkinSmoothing should not invalidate upstream L2 analysis");
    PF_P3_EXPECT(!effect_invalidates_face_analysis(EffectKind::Rosiness),
                 "Rosiness should not invalidate upstream L2 analysis");
    PF_P3_EXPECT(effect_invalidates_face_analysis(EffectKind::Brightening),
                 "Upstream Brightening/exposure MUST invalidate L2 skin/face analysis per Spec 4.3");
    PF_P3_EXPECT(effect_invalidates_face_analysis(EffectKind::FaceSlim),
                 "Upstream FaceSlim warp MUST invalidate L2 face landmarks per Spec 4.3");

    auto fa1 = cache.analyze_or_get_l2("imgA", *src_a, rev0, true);
    auto fa2 = cache.analyze_or_get_l2("imgA", *src_a, rev0, true);
    PF_P3_EXPECT(fa1.landmarks.valid && fa2.landmarks.valid, "L2 analysis invalid");
    PF_P3_EXPECT(cache.stats().l2_hits == 1 && cache.stats().l2_misses == 1,
                 "Expected 1 L2 hit & 1 miss before upstream invalidation");

    // Downstream beauty session fingerprint sensitivity test.
    PortraitSession session(src_a, make_p2_effect_specs(3), true, 4.0f, true);
    const uint64_t fp1 = compute_session_fingerprint(session);
    session.set_effect_param(1, "warmth", 0.35f);
    const uint64_t fp2 = compute_session_fingerprint(session);
    PF_P3_EXPECT(fp1 != fp2, "Session fingerprint failed to detect parameter edit");

    // Store L3 render under rev0.
    MultiLevelCache::L3Key k_rev0{"imgA", rev0, fp1, BackendType::CPU, 256, 256, {}, ColorSpace::LinearSRGB, false};
    cache.put_l3(k_rev0, src_a);
    ConstImagePtr l3_out;
    PF_P3_EXPECT(cache.get_l3(k_rev0, l3_out) && l3_out != nullptr, "Expected L3 hit on current rev0");

    // Now simulate upstream exposure edit -> bumps rev0 -> rev1!
    const uint64_t rev1 = cache.invalidate_upstream_dependency("imgA");
    PF_P3_EXPECT(rev1 > rev0, "invalidate_upstream_dependency must increment revision");

    // Stale L2 lookup under rev1 MUST MISS!
    FaceAnalysisResult stale_probe;
    PF_P3_EXPECT(!cache.get_l2("imgA", 256, 256, rev1, stale_probe),
                 "Anti-stale guard failed: L2 returned old mask after upstream invalidation");

    // Querying L3 with old rev0 after rev1 is active MUST be rejected as stale!
    PF_P3_EXPECT(!cache.get_l3(k_rev0, l3_out),
                 "Anti-stale guard failed: L3 returned stale buffer for superseded upstream rev0");
    PF_P3_EXPECT(cache.stats().l3_stale_rejects >= 1,
                 "Expected l3_stale_rejects >= 1 after stale lookup");

    // 3. Bounded L3 LRU eviction + cross-source isolation.
    for (int i = 0; i < 6; ++i) {
        MultiLevelCache::L3Key ki{"imgB", 0, static_cast<uint64_t>(100 + i), BackendType::CPU,
                                  256, 256, {}, ColorSpace::LinearSRGB, false};
        cache.put_l3(ki, src_b);
    }
    const auto st_evict = cache.stats();
    PF_P3_EXPECT(st_evict.l3_evictions > 0, "Expected L3 LRU evictions when exceeding max_l3_bytes");
    PF_P3_EXPECT(st_evict.l3_bytes <= cfg.max_l3_bytes,
                 "L3 cache exceeded max_l3_bytes budget");
}

void test_p3_priority_async_scheduler_and_batch_pool_watermarks() {
    // 1. Strict priority ordering: InteractivePreview > Thumbnail > BatchExport.
    {
        AsyncTaskScheduler sched(1);
        std::mutex m;
        std::condition_variable cv;
        bool release = false;
        std::vector<std::string> order;
        std::mutex order_m;

        auto blocker = sched.submit(TaskPriority::BatchExport, [&](const CancellationToken&) {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return release; });
        });

        auto f_b1 = sched.submit(TaskPriority::BatchExport, [&](const CancellationToken&) {
            std::lock_guard<std::mutex> lk(order_m);
            order.push_back("B1");
        });
        auto f_t1 = sched.submit(TaskPriority::Thumbnail, [&](const CancellationToken&) {
            std::lock_guard<std::mutex> lk(order_m);
            order.push_back("T1");
        });
        auto f_i1 = sched.submit(TaskPriority::InteractivePreview, [&](const CancellationToken&) {
            std::lock_guard<std::mutex> lk(order_m);
            order.push_back("I1");
        });
        auto f_i2 = sched.submit(TaskPriority::InteractivePreview, [&](const CancellationToken&) {
            std::lock_guard<std::mutex> lk(order_m);
            order.push_back("I2");
        });

        {
            std::lock_guard<std::mutex> lk(m);
            release = true;
        }
        cv.notify_all();
        sched.wait_all();

        PF_P3_EXPECT(order.size() == 4, "All 4 queued tasks should have run");
        PF_P3_EXPECT(order[0] == "I1" && order[1] == "I2" && order[2] == "T1" && order[3] == "B1",
                     "Priority execution order violated: got [" + order[0] + "," + order[1] + "," +
                         order[2] + "," + order[3] + "]");
    }

    // 2. Rapid slider drag superseding cancellation.
    {
        AsyncTaskScheduler sched(1);
        std::mutex m;
        std::condition_variable cv;
        bool release = false;
        std::atomic<int> executed{0};

        auto blocker = sched.submit(TaskPriority::BatchExport, [&](const CancellationToken&) {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return release; });
        });

        std::vector<std::future<int>> futures;
        for (int i = 0; i < 20; ++i) {
            auto p = sched.submit(
                TaskPriority::InteractivePreview,
                [i, &executed](const CancellationToken& tok) -> int {
                    if (tok.is_cancelled()) return -1;
                    ++executed;
                    return i;
                },
                "preview_slider");
            futures.push_back(std::move(p.first));
        }

        {
            std::lock_guard<std::mutex> lk(m);
            release = true;
        }
        cv.notify_all();
        sched.wait_all();

        const auto st = sched.stats();
        PF_P3_EXPECT(st.tasks_cancelled >= 18,
                     "Expected >=18 superseded slider tasks cancelled cleanly, got " +
                         std::to_string(st.tasks_cancelled));
        PF_P3_EXPECT(executed.load() <= 2,
                     "Too many stale slider tasks executed: " + std::to_string(executed.load()));
    }

    // 3. BatchProcessor with background preloading + non-blocking concurrent InteractivePreview preemption.
    {
        TempDirGuard tmp("portraitflow_p3_batch_test");
        std::vector<BatchItemSpec> items;
        auto base_img = generate_detectable_synthetic_portrait(256, 192, 42);
        for (int i = 0; i < 5; ++i) {
            BatchItemSpec item;
            item.input_path = (tmp.dir / ("in_" + std::to_string(i) + ".png")).string();
            item.output_path = (tmp.dir / ("out_" + std::to_string(i) + ".jpg")).string();
            PF_P3_EXPECT(save_image_file(item.input_path, *base_img, ColorSpace::SRGB),
                         "Failed creating batch input image");
            items.push_back(item);
        }

        auto cpu = create_cpu_backend(4);
        MultiLevelCache cache;
        AsyncTaskScheduler sched(2);

        const BatchReport rep = BatchProcessor::run_batch(
            items, make_p2_effect_specs(5), *cpu, cache, &sched,
            ColorSpace::DisplayP3, true, true, 128, 2, true);

        PF_P3_EXPECT(rep.total_items == 5 && rep.succeeded == 5 && rep.failed == 0,
                     "BatchProcessor expected 5/5 succeeded, got " + std::to_string(rep.succeeded) +
                         " failed=" + std::to_string(rep.failed));
        PF_P3_EXPECT(rep.l1_prefetch_hits > 0,
                     "Expected L1 background prefetch hits > 0 during batch run");
        PF_P3_EXPECT(rep.host_pool_hit_rate > 0.0 && rep.peak_host_pool_bytes > 0,
                     "Expected bounded positive HostBufferPool reuse in BatchProcessor");

        for (const auto& it : items) {
            DecodedImage out_dec = load_image_file(it.output_path, ColorSpace::LinearSRGB);
            PF_P3_EXPECT(out_dec.image != nullptr && !out_dec.icc_profile.empty() &&
                             out_dec.source_color_space == ColorSpace::DisplayP3,
                         "Batch exported file missing valid Display P3 ICC: " + it.output_path);
        }
    }

    // 4. GPU->Host final readback buffer pooling verification (addresses P0 bottleneck #1).
    {
        std::vector<std::unique_ptr<ComputeBackend>> gpu_backends;
        if (auto ocl = create_opencl_backend(); ocl && ocl->is_available()) {
            gpu_backends.push_back(std::move(ocl));
        }
        if (auto vk = create_vulkan_backend(); vk && vk->is_available()) {
            gpu_backends.push_back(std::move(vk));
        }
        for (const auto& gpu : gpu_backends) {
            HostBufferPool readback_pool;
            auto src = generate_synthetic_portrait(256, 192, 88);
            {
                PortraitSession session(src, make_p2_effect_specs(3), true, 4.0f, false);
                for (int iter = 0; iter < 5; ++iter) {
                    session.set_effect_param(1, "warmth", 0.12f + 0.04f * static_cast<float>(iter));
                    auto out = session.render_export(*gpu, readback_pool, 128, true);
                    PF_P3_EXPECT(out != nullptr && out->has_host_memory(),
                                 "Pooled GPU readback failed on " + gpu->name());
                }
            }
            const auto hst = readback_pool.stats();
            PF_P3_EXPECT(hst.pool_hits >= 2 && hst.in_use_buffers == 0,
                         "Expected GPU final readback HostBufferPool reuse hits >= 2 and 0 leaks on " +
                             gpu->name() + ", got hits=" + std::to_string(hst.pool_hits) +
                             " in_use=" + std::to_string(hst.in_use_buffers));
        }
    }
}

}  // namespace portraitflow_tests
