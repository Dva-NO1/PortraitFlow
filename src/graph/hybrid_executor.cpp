#include "graph/hybrid_executor.hpp"
#include "portraitflow/face_analysis.hpp"
#include "portraitflow/operators.hpp"
#include "portraitflow/tiling.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace portraitflow {

namespace {

struct BackendProfile {
    double freq_split_ms_per_mp;
    double skin_smooth_ms_per_mp;
    double freq_pixel_ms_per_mp;
    double freq_merge_ms_per_mp;
    double color_op_ms_per_mp;
    double geometry_warp_ms_per_mp;
    double launch_overhead_ms;
    double h2d_setup_ms;
    double h2d_ms_per_mb;
    double d2h_setup_ms;
    double d2h_ms_per_mb;
};

// Seeded from measured 32-thread CPU (v1.1.1 optimized kernels) and OpenCL/Vulkan RTX 5060 priors.
constexpr BackendProfile kCpuProfile{
    20.0, 31.0, 7.5, 2.2, 6.0, 18.0,
    0.04, 0.0, 0.0, 0.0, 0.0
};

constexpr BackendProfile kOpenCLProfile{
    0.70, 1.05, 0.45, 0.40, 0.45, 0.65,
    0.25, 0.60, 0.100, 1.10, 0.077
};

constexpr BackendProfile kVulkanProfile{
    0.35, 0.48, 0.20, 0.12, 0.14, 0.35,
    0.10, 1.50, 0.145, 2.50, 0.132
};

const BackendProfile& profile_for_backend(BackendType b) {
    switch (b) {
        case BackendType::CPU: return kCpuProfile;
        case BackendType::OpenCL: return kOpenCLProfile;
        case BackendType::Vulkan: return kVulkanProfile;
    }
    return kCpuProfile;
}

uint32_t parse_cpu_threads(const ComputeBackend& cpu_backend) {
    const std::string info = cpu_backend.device_info();
    const size_t open = info.find('(');
    if (open != std::string::npos) {
        uint32_t parsed = 0;
        bool any = false;
        for (size_t i = open + 1; i < info.size(); ++i) {
            const char c = info[i];
            if (c >= '0' && c <= '9') {
                any = true;
                parsed = parsed * 10u + static_cast<uint32_t>(c - '0');
            } else if (any) {
                break;
            }
        }
        if (any && parsed > 0) {
            return parsed;
        }
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<uint32_t>(hw) : 8u;
}

Rect bounding_union(const Rect& a, const Rect& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    const int32_t x0 = std::min(a.x, b.x);
    const int32_t y0 = std::min(a.y, b.y);
    const int32_t x1 = std::max(a.right(), b.right());
    const int32_t y1 = std::max(a.bottom(), b.bottom());
    return Rect{x0, y0, x1 - x0, y1 - y0};
}

bool rect_contains(const Rect& outer, const Rect& inner) {
    if (inner.empty()) return true;
    if (outer.empty()) return false;
    return inner.x >= outer.x &&
           inner.y >= outer.y &&
           inner.right() <= outer.right() &&
           inner.bottom() <= outer.bottom();
}

void copy_rect_rgba32f(const ImageBuffer& src, ImageBuffer& dst, const Rect& rect) {
    if (rect.empty()) return;
    const int32_t W = dst.width();
    const int32_t H = dst.height();
    const Rect clamped = rect.clamped(std::min(W, src.width()), std::min(H, src.height()));
    if (clamped.empty()) return;
    const float* src_ptr = src.host_data();
    float* dst_ptr = dst.host_data();
    if (!src_ptr || !dst_ptr) {
        throw std::runtime_error("HybridExecutor: copy_rect_rgba32f missing host memory");
    }
    const int32_t ch = dst.channels();
    const size_t row_bytes = static_cast<size_t>(clamped.width) * static_cast<size_t>(ch) * sizeof(float);
    for (int32_t y = clamped.y; y < clamped.bottom(); ++y) {
        const size_t src_off = (static_cast<size_t>(y) * static_cast<size_t>(src.width()) +
                                static_cast<size_t>(clamped.x)) * static_cast<size_t>(ch);
        const size_t dst_off = (static_cast<size_t>(y) * static_cast<size_t>(W) +
                                static_cast<size_t>(clamped.x)) * static_cast<size_t>(ch);
        std::memcpy(dst_ptr + dst_off, src_ptr + src_off, row_bytes);
    }
}

std::vector<Rect> coalesce_same_row_rects(std::vector<Rect> rects) {
    rects.erase(std::remove_if(rects.begin(), rects.end(), [](const Rect& r) { return r.empty(); }),
                rects.end());
    if (rects.empty()) return rects;

    std::sort(rects.begin(), rects.end(), [](const Rect& a, const Rect& b) {
        if (a.y != b.y) return a.y < b.y;
        if (a.height != b.height) return a.height < b.height;
        return a.x < b.x;
    });

    std::vector<Rect> merged;
    merged.reserve(rects.size());
    merged.push_back(rects[0]);
    for (size_t i = 1; i < rects.size(); ++i) {
        Rect& last = merged.back();
        const Rect& cur = rects[i];
        if (cur.y == last.y && cur.height == last.height && cur.x <= last.right()) {
            const int32_t new_right = std::max(last.right(), cur.right());
            last.width = new_right - last.x;
        } else {
            merged.push_back(cur);
        }
    }
    return merged;
}

std::vector<Rect> coalesce_2d_rects(std::vector<Rect> rects) {
    std::vector<Rect> row_merged = coalesce_same_row_rects(std::move(rects));
    if (row_merged.size() <= 1) return row_merged;

    // Sort by (x, width, y) to coalesce vertically contiguous bands with identical horizontal span.
    std::sort(row_merged.begin(), row_merged.end(), [](const Rect& a, const Rect& b) {
        if (a.x != b.x) return a.x < b.x;
        if (a.width != b.width) return a.width < b.width;
        return a.y < b.y;
    });

    std::vector<Rect> merged;
    merged.reserve(row_merged.size());
    merged.push_back(row_merged[0]);
    for (size_t i = 1; i < row_merged.size(); ++i) {
        Rect& last = merged.back();
        const Rect& cur = row_merged[i];
        if (cur.x == last.x && cur.width == last.width && cur.y <= last.bottom()) {
            const int32_t new_bottom = std::max(last.bottom(), cur.bottom());
            last.height = new_bottom - last.y;
        } else {
            merged.push_back(cur);
        }
    }
    return merged;
}

void readback_gpu_rects_to_host(ComputeBackend& gpu_backend,
                                HostBufferPool& host_pool,
                                const ImageBuffer& gpu_buf,
                                ImageBuffer& dst_buf,
                                const std::vector<Rect>& rects) {
    const std::vector<Rect> spans = coalesce_2d_rects(rects);
    if (spans.empty()) return;
    if (!gpu_buf.has_host_memory()) {
        host_pool.ensure_host_backing(gpu_buf);
    }
    uint64_t gpu_px = 0;
    for (const Rect& s : spans) {
        gpu_px += static_cast<uint64_t>(s.width) * static_cast<uint64_t>(s.height);
    }
    const uint64_t total_px =
        static_cast<uint64_t>(gpu_buf.width()) * static_cast<uint64_t>(gpu_buf.height());
    if (total_px > 0 && gpu_px * 100u >= total_px * 55u) {
        gpu_backend.ensure_host(gpu_buf);
    } else {
        for (const Rect& s : spans) {
            gpu_backend.ensure_host_region(gpu_buf, s);
        }
    }
    for (const Rect& s : spans) {
        copy_rect_rgba32f(gpu_buf, dst_buf, s);
    }
}

bool is_global_non_spatial_node(const Node* node) {
    return dynamic_cast<const SourceNode*>(node) != nullptr ||
           dynamic_cast<const FaceAnalysisNode*>(node) != nullptr;
}

int32_t resolve_bilateral_radius(int32_t base_radius, float resolution_scale) {
    if (base_radius <= 0) return 0;
    const float scale = resolution_scale > 0.0f ? resolution_scale : 1.0f;
    const int32_t scaled = static_cast<int32_t>(std::lround(static_cast<float>(base_radius) * scale));
    return std::clamp<int32_t>(scaled, 1, 6);
}

bool extract_freq_op(const Node* n, FusedFreqOp& out_op) {
    if (const auto* tex = dynamic_cast<const TextureEnhanceNode*>(n)) {
        out_op = tex->to_fused_op();
        return true;
    }
    if (const auto* hyd = dynamic_cast<const HydrationNode*>(n)) {
        out_op = hyd->to_fused_op();
        return true;
    }
    return false;
}

bool extract_color_op(const Node* n, FusedColorOp& out_op) {
    if (const auto* st = dynamic_cast<const SkinToneNode*>(n)) {
        out_op = st->to_fused_op();
        return true;
    }
    if (const auto* wh = dynamic_cast<const WhiteningNode*>(n)) {
        out_op = wh->to_fused_op();
        return true;
    }
    if (const auto* rs = dynamic_cast<const RosinessNode*>(n)) {
        out_op = rs->to_fused_op();
        return true;
    }
    if (const auto* br = dynamic_cast<const BrighteningNode*>(n)) {
        out_op = br->to_fused_op();
        return true;
    }
    return false;
}

enum class StageKind {
    Bypass = 0,
    FrequencySplit = 1,
    SkinSmoothingShared = 2,
    SkinSmoothingStandalone = 3,
    TextureEnhanceShared = 4,
    TextureEnhanceStandalone = 5,
    HydrationShared = 6,
    HydrationStandalone = 7,
    FrequencyMerge = 8,
    ColorOp = 9,
    GeometryWarp = 10,
    FusedFreq = 11,
    FusedColor = 12
};

struct HybridStage {
    StageKind kind = StageKind::Bypass;
    std::vector<NodeId> node_ids;
    NodeId tail_id = kInvalidNodeId;
    int32_t halo_margin = 0;
    bool is_composite = false;

    // Static parameter snapshots (zero hash-map lookups inside worker loops).
    FrequencySplitParams split_params{};
    SkinSmoothingParams smooth_params{};
    TextureEnhanceParams tex_params{};
    HydrationParams hyd_params{};
    FrequencyMergeParams merge_params{};
    FusedColorOp color_op{};
    WarpParams warp_params{};
    std::vector<FusedFreqOp> fused_freq_ops;
    bool fused_freq_has_merge = false;
    std::vector<FusedColorOp> fused_color_ops;

    // Source bindings resolved prior to worker spawn.
    PortRef in_image_ref{};
    PortRef in_low_ref{};
    PortRef in_high_ref{};
    PortRef in_mask_ref{};
    std::vector<std::string> output_ports;

    // Pre-resolved raw buffer pointers (owned by stage_bufs or cache_ entries).
    const ImageBuffer* cpu_in_image = nullptr;
    const ImageBuffer* cpu_in_low = nullptr;
    const ImageBuffer* cpu_in_high = nullptr;
    const ImageBuffer* cpu_in_mask = nullptr;

    const ImageBuffer* gpu_in_image = nullptr;
    const ImageBuffer* gpu_in_low = nullptr;
    const ImageBuffer* gpu_in_high = nullptr;
    const ImageBuffer* gpu_in_mask = nullptr;

    ImagePtr cpu_out_image;
    ImagePtr cpu_out_low;
    ImagePtr cpu_out_high;

    ImagePtr gpu_out_image;
    ImagePtr gpu_out_low;
    ImagePtr gpu_out_high;

    // Worker-local scratch for standalone Texture ops (lazily allocated once per worker).
    ImagePtr cpu_scratch_low_a;
    ImagePtr cpu_scratch_high_a;
    ImagePtr cpu_scratch_low_b;
    ImagePtr cpu_scratch_high_b;

    ImagePtr gpu_scratch_low_a;
    ImagePtr gpu_scratch_high_a;
    ImagePtr gpu_scratch_low_b;
    ImagePtr gpu_scratch_high_b;
};

void accumulate_node_workload(const Node* node,
                              bool is_standalone_tex,
                              HybridWorkloadEstimate& est) {
    if (!node || !node->is_enabled()) {
        return;
    }
    if (dynamic_cast<const FrequencySplitNode*>(node) != nullptr) {
        ++est.freq_split_count;
        ++est.total_unfused_ops;
    } else if (dynamic_cast<const SkinSmoothingNode*>(node) != nullptr) {
        if (is_standalone_tex) {
            ++est.freq_split_count;
            ++est.skin_smooth_count;
            ++est.freq_merge_count;
        } else {
            ++est.skin_smooth_count;
        }
        ++est.total_unfused_ops;
    } else if (dynamic_cast<const TextureEnhanceNode*>(node) != nullptr ||
               dynamic_cast<const HydrationNode*>(node) != nullptr) {
        if (is_standalone_tex) {
            ++est.freq_split_count;
            ++est.freq_pixel_passes;
            ++est.freq_merge_count;
        } else {
            ++est.freq_pixel_passes;
        }
        ++est.total_unfused_ops;
    } else if (dynamic_cast<const FrequencyMergeNode*>(node) != nullptr) {
        ++est.freq_merge_count;
        ++est.total_unfused_ops;
    } else if (node->is_fusible_color_op()) {
        ++est.color_passes;
        ++est.total_unfused_ops;
    } else if (dynamic_cast<const GeometryWarpBase*>(node) != nullptr) {
        ++est.geometry_warp_count;
        ++est.total_unfused_ops;
    }
}

void execute_stage_on_worker(HybridStage& stage,
                             ComputeBackend& backend,
                             HostBufferPool& host_pool,
                             int32_t backend_tile_size,
                             const Rect& stage_rect,
                             bool is_cpu_worker) {
    const ImageBuffer* in_image = is_cpu_worker ? stage.cpu_in_image : stage.gpu_in_image;
    const ImageBuffer* in_low = is_cpu_worker ? stage.cpu_in_low : stage.gpu_in_low;
    const ImageBuffer* in_high = is_cpu_worker ? stage.cpu_in_high : stage.gpu_in_high;
    const ImageBuffer* in_mask = is_cpu_worker ? stage.cpu_in_mask : stage.gpu_in_mask;

    ImageBuffer* out_image = is_cpu_worker ? stage.cpu_out_image.get() : stage.gpu_out_image.get();
    ImageBuffer* out_low = is_cpu_worker ? stage.cpu_out_low.get() : stage.gpu_out_low.get();
    ImageBuffer* out_high = is_cpu_worker ? stage.cpu_out_high.get() : stage.gpu_out_high.get();

    auto ensure_scratch = [&](ImagePtr& low_a, ImagePtr& high_a, ImagePtr& low_b, ImagePtr& high_b,
                              int32_t W, int32_t H) {
        const bool dev_only = !is_cpu_worker;
        if (!low_a) low_a = backend.create_buffer(W, H, host_pool, dev_only);
        if (!high_a) high_a = backend.create_buffer(W, H, host_pool, dev_only);
        if (!low_b) low_b = backend.create_buffer(W, H, host_pool, dev_only);
        if (!high_b) high_b = backend.create_buffer(W, H, host_pool, dev_only);
    };

    switch (stage.kind) {
        case StageKind::Bypass: {
            if (out_image && in_image && out_image != in_image) {
                if (is_cpu_worker) {
                    copy_rect_rgba32f(*in_image, *out_image, stage_rect);
                } else {
                    WarpParams empty_warp;
                    backend.warp_bicubic(*in_image, *out_image, empty_warp, backend_tile_size, stage_rect);
                }
            } else {
                if (out_low && in_low && out_low != in_low) {
                    if (is_cpu_worker) {
                        copy_rect_rgba32f(*in_low, *out_low, stage_rect);
                    } else {
                        WarpParams empty_warp;
                        backend.warp_bicubic(*in_low, *out_low, empty_warp, backend_tile_size, stage_rect);
                    }
                }
                if (out_high && in_high && out_high != in_high) {
                    if (is_cpu_worker) {
                        copy_rect_rgba32f(*in_high, *out_high, stage_rect);
                    } else {
                        WarpParams empty_warp;
                        backend.warp_bicubic(*in_high, *out_high, empty_warp, backend_tile_size, stage_rect);
                    }
                }
            }
            break;
        }
        case StageKind::FrequencySplit: {
            backend.frequency_split(*in_image, *out_low, *out_high, stage.split_params, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::SkinSmoothingShared: {
            backend.skin_smoothing(*in_low, *in_high, *out_low, *out_high, stage.smooth_params, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::SkinSmoothingStandalone: {
            if (stage.smooth_params.strength <= 0.0f) {
                if (is_cpu_worker) {
                    copy_rect_rgba32f(*in_image, *out_image, stage_rect);
                } else {
                    WarpParams empty_warp;
                    backend.warp_bicubic(*in_image, *out_image, empty_warp, backend_tile_size, stage_rect);
                }
                break;
            }
            const int32_t W = in_image->width();
            const int32_t H = in_image->height();
            const Rect split_roi = stage_rect.expanded(stage.smooth_params.radius, W, H);
            ImagePtr& la = is_cpu_worker ? stage.cpu_scratch_low_a : stage.gpu_scratch_low_a;
            ImagePtr& ha = is_cpu_worker ? stage.cpu_scratch_high_a : stage.gpu_scratch_high_a;
            ImagePtr& lb = is_cpu_worker ? stage.cpu_scratch_low_b : stage.gpu_scratch_low_b;
            ImagePtr& hb = is_cpu_worker ? stage.cpu_scratch_high_b : stage.gpu_scratch_high_b;
            ensure_scratch(la, ha, lb, hb, W, H);
            backend.frequency_split(*in_image, *la, *ha, stage.split_params, backend_tile_size, split_roi);
            backend.skin_smoothing(*la, *ha, *lb, *hb, stage.smooth_params, backend_tile_size, stage_rect);
            FrequencyMergeParams mp;
            mp.opacity = 1.0f;
            backend.frequency_merge(*lb, *hb, *out_image, mp, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::TextureEnhanceShared: {
            backend.texture_enhance(*in_low, *in_high, *out_low, *out_high, stage.tex_params, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::TextureEnhanceStandalone: {
            if (std::fabs(stage.tex_params.strength) <= 1e-7f &&
                std::fabs(stage.tex_params.micro_contrast) <= 1e-7f) {
                if (is_cpu_worker) {
                    copy_rect_rgba32f(*in_image, *out_image, stage_rect);
                } else {
                    WarpParams empty_warp;
                    backend.warp_bicubic(*in_image, *out_image, empty_warp, backend_tile_size, stage_rect);
                }
                break;
            }
            const int32_t W = in_image->width();
            const int32_t H = in_image->height();
            ImagePtr& la = is_cpu_worker ? stage.cpu_scratch_low_a : stage.gpu_scratch_low_a;
            ImagePtr& ha = is_cpu_worker ? stage.cpu_scratch_high_a : stage.gpu_scratch_high_a;
            ImagePtr& lb = is_cpu_worker ? stage.cpu_scratch_low_b : stage.gpu_scratch_low_b;
            ImagePtr& hb = is_cpu_worker ? stage.cpu_scratch_high_b : stage.gpu_scratch_high_b;
            ensure_scratch(la, ha, lb, hb, W, H);
            backend.frequency_split(*in_image, *la, *ha, stage.split_params, backend_tile_size, stage_rect);
            backend.texture_enhance(*la, *ha, *lb, *hb, stage.tex_params, backend_tile_size, stage_rect);
            FrequencyMergeParams mp;
            mp.opacity = 1.0f;
            backend.frequency_merge(*lb, *hb, *out_image, mp, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::HydrationShared: {
            backend.hydration(*in_low, *in_high, *out_low, *out_high, stage.hyd_params, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::HydrationStandalone: {
            if (stage.hyd_params.strength <= 0.0f) {
                if (is_cpu_worker) {
                    copy_rect_rgba32f(*in_image, *out_image, stage_rect);
                } else {
                    WarpParams empty_warp;
                    backend.warp_bicubic(*in_image, *out_image, empty_warp, backend_tile_size, stage_rect);
                }
                break;
            }
            const int32_t W = in_image->width();
            const int32_t H = in_image->height();
            ImagePtr& la = is_cpu_worker ? stage.cpu_scratch_low_a : stage.gpu_scratch_low_a;
            ImagePtr& ha = is_cpu_worker ? stage.cpu_scratch_high_a : stage.gpu_scratch_high_a;
            ImagePtr& lb = is_cpu_worker ? stage.cpu_scratch_low_b : stage.gpu_scratch_low_b;
            ImagePtr& hb = is_cpu_worker ? stage.cpu_scratch_high_b : stage.gpu_scratch_high_b;
            ensure_scratch(la, ha, lb, hb, W, H);
            backend.frequency_split(*in_image, *la, *ha, stage.split_params, backend_tile_size, stage_rect);
            backend.hydration(*la, *ha, *lb, *hb, stage.hyd_params, backend_tile_size, stage_rect);
            FrequencyMergeParams mp;
            mp.opacity = 1.0f;
            backend.frequency_merge(*lb, *hb, *out_image, mp, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::FrequencyMerge: {
            backend.frequency_merge(*in_low, *in_high, *out_image, stage.merge_params, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::ColorOp: {
            switch (stage.color_op.kind) {
                case FusedColorOp::Kind::SkinTone:
                    backend.skin_tone(*in_image, in_mask, *out_image, stage.color_op.skin_tone, backend_tile_size, stage_rect);
                    break;
                case FusedColorOp::Kind::Whitening:
                    backend.whitening(*in_image, in_mask, *out_image, stage.color_op.whitening, backend_tile_size, stage_rect);
                    break;
                case FusedColorOp::Kind::Rosiness:
                    backend.rosiness(*in_image, in_mask, *out_image, stage.color_op.rosiness, backend_tile_size, stage_rect);
                    break;
                case FusedColorOp::Kind::Brightening:
                    backend.brightening(*in_image, in_mask, *out_image, stage.color_op.brightening, backend_tile_size, stage_rect);
                    break;
            }
            break;
        }
        case StageKind::GeometryWarp: {
            backend.warp_bicubic(*in_image, *out_image, stage.warp_params, backend_tile_size, stage_rect);
            break;
        }
        case StageKind::FusedFreq: {
            backend.fused_freq_pipeline(*in_low,
                                        *in_high,
                                        stage.fused_freq_ops,
                                        stage.fused_freq_has_merge ? &stage.merge_params : nullptr,
                                        out_low,
                                        out_high,
                                        out_image,
                                        backend_tile_size,
                                        stage_rect);
            break;
        }
        case StageKind::FusedColor: {
            backend.fused_color_pipeline(*in_image, in_mask, stage.fused_color_ops, *out_image, backend_tile_size, stage_rect);
            break;
        }
    }
}

}  // namespace

// === HybridCostModel ===

HybridCostModel::HybridCostModel() {
    reset();
}

size_t HybridCostModel::backend_index(BackendType backend) {
    switch (backend) {
        case BackendType::CPU: return 0;
        case BackendType::OpenCL: return 1;
        case BackendType::Vulkan: return 2;
    }
    return 0;
}

void HybridCostModel::reset() {
    compute_scale_.fill(1.0);
    h2d_scale_.fill(1.0);
    d2h_scale_.fill(1.0);
    compute_obs_.fill(0);
    h2d_obs_.fill(0);
    d2h_obs_.fill(0);
}

double HybridCostModel::compute_scale(BackendType backend) const {
    return compute_scale_[backend_index(backend)];
}

double HybridCostModel::h2d_scale(BackendType backend) const {
    return h2d_scale_[backend_index(backend)];
}

double HybridCostModel::d2h_scale(BackendType backend) const {
    return d2h_scale_[backend_index(backend)];
}

uint64_t HybridCostModel::observation_count(BackendType backend) const {
    const size_t idx = backend_index(backend);
    return compute_obs_[idx] + h2d_obs_[idx] + d2h_obs_[idx];
}

double HybridCostModel::baseline_compute_ms(BackendType backend,
                                            const HybridWorkloadEstimate& workload,
                                            double output_mp) const {
    if (output_mp <= 0.0 || workload.total_unfused_ops == 0) {
        return 0.0;
    }
    const BackendProfile& p = profile_for_backend(backend);
    const bool is_gpu = (backend != BackendType::CPU);

    double ms_per_mp =
        static_cast<double>(workload.freq_split_count) * p.freq_split_ms_per_mp +
        static_cast<double>(workload.skin_smooth_count) * p.skin_smooth_ms_per_mp +
        static_cast<double>(workload.freq_pixel_passes) * p.freq_pixel_ms_per_mp +
        static_cast<double>(workload.freq_merge_count) * p.freq_merge_ms_per_mp +
        static_cast<double>(workload.color_passes) * p.color_op_ms_per_mp +
        static_cast<double>(workload.geometry_warp_count) * p.geometry_warp_ms_per_mp;

    // Account for extra pixel ops collapsed into fused passes (cheaper than separate launches).
    if (workload.enable_fusion && workload.fused_saved_launches > 0) {
        const double fused_op_factor = is_gpu ? 0.30 : 0.85;
        const double avg_pixel_cost = 0.5 * (p.freq_pixel_ms_per_mp + p.color_op_ms_per_mp);
        ms_per_mp += static_cast<double>(workload.fused_saved_launches) * avg_pixel_cost * fused_op_factor;
    }

    double thread_factor = 1.0;
    if (!is_gpu) {
        const uint32_t hw = std::thread::hardware_concurrency();
        const uint32_t threads = workload.cpu_threads > 0 ? workload.cpu_threads : (hw > 0 ? hw : 8u);
        thread_factor = std::clamp(32.0 / static_cast<double>(std::max<uint32_t>(1u, threads)), 0.5, 16.0);
    }

    const uint32_t active_launches =
        workload.total_unfused_ops > workload.fused_saved_launches
            ? (workload.total_unfused_ops - workload.fused_saved_launches)
            : 1u;
    const double launch_ms = static_cast<double>(active_launches) * p.launch_overhead_ms;

    return output_mp * ms_per_mp * thread_factor + launch_ms;
}

void HybridCostModel::observe_execution(BackendType backend,
                                        double output_mp,
                                        double pure_compute_ms,
                                        double baseline_compute,
                                        double h2d_mb,
                                        double h2d_ms,
                                        double d2h_mb,
                                        double d2h_ms) {
    const size_t idx = backend_index(backend);
    const BackendProfile& p = profile_for_backend(backend);

    if (output_mp >= 0.02 && pure_compute_ms >= 0.15 && baseline_compute >= 0.05) {
        const double ratio = std::clamp(pure_compute_ms / baseline_compute, 0.05, 20.0);
        const double alpha = (compute_obs_[idx] == 0) ? 0.65 : 0.30;
        compute_scale_[idx] = (1.0 - alpha) * compute_scale_[idx] + alpha * ratio;
        ++compute_obs_[idx];
    }

    if (backend != BackendType::CPU) {
        if (h2d_mb >= 1.0 && h2d_ms >= 0.10) {
            const double base_h2d = std::max(0.1, p.h2d_setup_ms + h2d_mb * p.h2d_ms_per_mb);
            const double ratio = std::clamp(h2d_ms / base_h2d, 0.10, 10.0);
            const double alpha = (h2d_obs_[idx] == 0) ? 0.65 : 0.30;
            h2d_scale_[idx] = (1.0 - alpha) * h2d_scale_[idx] + alpha * ratio;
            ++h2d_obs_[idx];
        }
        if (d2h_mb >= 1.0 && d2h_ms >= 0.10) {
            const double base_d2h = std::max(0.1, p.d2h_setup_ms + d2h_mb * p.d2h_ms_per_mb);
            const double ratio = std::clamp(d2h_ms / base_d2h, 0.10, 10.0);
            const double alpha = (d2h_obs_[idx] == 0) ? 0.65 : 0.30;
            d2h_scale_[idx] = (1.0 - alpha) * d2h_scale_[idx] + alpha * ratio;
            ++d2h_obs_[idx];
        }
    }
}

void HybridCostModel::observe_tile_rate(BackendType backend,
                                        double tile_mp,
                                        double baseline_compute,
                                        double actual_compute_ms) {
    if (tile_mp < 0.01 || baseline_compute < 0.02 || actual_compute_ms < 0.05) {
        return;
    }
    const size_t idx = backend_index(backend);
    const double ratio = std::clamp(actual_compute_ms / baseline_compute, 0.05, 20.0);
    const double alpha = (compute_obs_[idx] == 0) ? 0.50 : 0.20;
    compute_scale_[idx] = (1.0 - alpha) * compute_scale_[idx] + alpha * ratio;
    ++compute_obs_[idx];
}

HybridCostPrediction HybridCostModel::evaluate(const HybridWorkloadEstimate& w) const {
    HybridCostPrediction pred;
    pred.threshold_ms = static_cast<double>(resolve_hybrid_threshold_ms(w.hybrid_min_benefit_ms));

    const double output_mp =
        (w.target_roi.width > 0 && w.target_roi.height > 0)
            ? (static_cast<double>(w.target_roi.width) * static_cast<double>(w.target_roi.height)) / 1e6
            : (static_cast<double>(std::max<int32_t>(0, w.image_width)) *
               static_cast<double>(std::max<int32_t>(0, w.image_height))) / 1e6;

    const double base_cpu = baseline_compute_ms(BackendType::CPU, w, output_mp);
    const double cpu_compute_ms = base_cpu * compute_scale_[backend_index(BackendType::CPU)];
    const double boundary_mb = static_cast<double>(w.boundary_d2h_bytes) / (1024.0 * 1024.0);

    double boundary_d2h_for_cpu = 0.0;
    if (w.gpu_available && w.boundary_d2h_bytes > 0) {
        const size_t g_idx = backend_index(w.gpu_backend_type);
        const BackendProfile& gp = profile_for_backend(w.gpu_backend_type);
        boundary_d2h_for_cpu = (gp.d2h_setup_ms + boundary_mb * gp.d2h_ms_per_mb) * d2h_scale_[g_idx];
    }

    pred.predicted_cpu_only_ms = cpu_compute_ms + boundary_d2h_for_cpu;

    if (w.gpu_available) {
        const size_t g_idx = backend_index(w.gpu_backend_type);
        const BackendProfile& gp = profile_for_backend(w.gpu_backend_type);

        const double base_gpu = baseline_compute_ms(w.gpu_backend_type, w, output_mp);
        const double gpu_compute_ms = base_gpu * compute_scale_[g_idx];
        const double h2d_mb = static_cast<double>(w.h2d_bytes) / (1024.0 * 1024.0);
        const double gpu_h2d_ms =
            w.needs_source_h2d && h2d_mb > 0.0
                ? (gp.h2d_setup_ms + h2d_mb * gp.h2d_ms_per_mb) * h2d_scale_[g_idx]
                : 0.0;

        const double output_mb = output_mp * (16.0 * 1e6 / (1024.0 * 1024.0));
        const double gpu_d2h_ms =
            w.ensure_host_output && output_mb > 0.0
                ? (gp.d2h_setup_ms + output_mb * gp.d2h_ms_per_mb) * d2h_scale_[g_idx]
                : 0.0;
        const double sync_overhead_ms = (w.gpu_backend_type == BackendType::Vulkan) ? 0.35 : 0.15;

        pred.predicted_gpu_h2d_ms = gpu_h2d_ms;
        pred.predicted_gpu_d2h_ms = gpu_d2h_ms;
        pred.predicted_gpu_only_ms = gpu_h2d_ms + gpu_compute_ms + gpu_d2h_ms + sync_overhead_ms;
        pred.predicted_single_ms = std::min(pred.predicted_cpu_only_ms, pred.predicted_gpu_only_ms);

        const double tiles = static_cast<double>(std::max<size_t>(1, w.tile_count));
        const double tile_dim = static_cast<double>(std::max<int32_t>(32, w.tile_size > 0 ? w.tile_size : 256));
        const double eff_halo =
            (w.max_chain_halo > 0)
                ? std::min(static_cast<double>(w.max_chain_halo) * 0.45, tile_dim)
                : 0.0;
        const double cpu_halo_mult =
            std::clamp(((tile_dim + 2.0 * eff_halo) * (tile_dim + 2.0 * eff_halo)) / (tile_dim * tile_dim),
                       1.0, 2.2);
        // GPU pulls full-row / large contiguous batches, so halo expansion only affects row edges.
        const double gpu_halo_mult = 1.0 + 0.08 * (cpu_halo_mult - 1.0);

        const double cpu_eff_total_ms = std::max(0.05, cpu_compute_ms * cpu_halo_mult);
        const double gpu_exec_d2h_ms =
            std::max(0.05, gpu_compute_ms * gpu_halo_mult + gpu_d2h_ms + sync_overhead_ms);

        // Coalesced deferred D2H uses ~1-2 transfers at end + ~6 lightweight sync checkpoints.
        const double sync_checkpoints = std::min(tiles, 6.0);
        const double batch_sync_overhead_ms =
            sync_checkpoints * ((w.gpu_backend_type == BackendType::Vulkan) ? 0.35 : 0.08);
        const double coord_overhead_ms =
            0.35 + 0.002 * tiles + boundary_d2h_for_cpu +
            static_cast<double>(w.boundary_sync_count) * 0.15;

        // Large cold H2D staging copies share system RAM bandwidth with concurrent CPU workers.
        const double h2d_contention_ms =
            (w.needs_source_h2d && h2d_mb >= 64.0)
                ? gpu_h2d_ms * ((w.gpu_backend_type == BackendType::Vulkan) ? 0.70 : 0.30)
                : 0.0;
        const double eff_h2d_ms = gpu_h2d_ms + h2d_contention_ms;

        pred.predicted_cpu_tile_ms = cpu_eff_total_ms / tiles;
        pred.predicted_gpu_tile_ms = (gpu_exec_d2h_ms + batch_sync_overhead_ms) / tiles;

        const double gpu_active_ms = gpu_exec_d2h_ms + batch_sync_overhead_ms;
        double hybrid_core_ms = 0.0;
        if (eff_h2d_ms >= cpu_eff_total_ms) {
            hybrid_core_ms = cpu_eff_total_ms;
        } else {
            const double rem_frac = std::max(0.0, 1.0 - (eff_h2d_ms / cpu_eff_total_ms));
            const double combined_rate = (1.0 / cpu_eff_total_ms) + (1.0 / gpu_active_ms);
            hybrid_core_ms = eff_h2d_ms + rem_frac / combined_rate;
        }
        pred.predicted_hybrid_ms = hybrid_core_ms + coord_overhead_ms;

        // If 1 CPU tile is slower than GPU finishing the entire workload, Tail-Guard prevents CPU contribution.
        if (pred.predicted_cpu_tile_ms > pred.predicted_gpu_only_ms * 0.95) {
            pred.predicted_hybrid_ms = std::max(pred.predicted_hybrid_ms,
                                                pred.predicted_gpu_only_ms + coord_overhead_ms);
        }
    } else {
        pred.predicted_gpu_only_ms = pred.predicted_cpu_only_ms;
        pred.predicted_single_ms = pred.predicted_cpu_only_ms;
        pred.predicted_hybrid_ms = pred.predicted_cpu_only_ms;
        pred.predicted_cpu_tile_ms =
            pred.predicted_cpu_only_ms / static_cast<double>(std::max<size_t>(1, w.tile_count));
    }

    pred.predicted_benefit_ms = pred.predicted_single_ms - pred.predicted_hybrid_ms;
    const ExecutionMode best_single =
        (w.gpu_available && pred.predicted_gpu_only_ms <= pred.predicted_cpu_only_ms)
            ? ExecutionMode::GPU
            : ExecutionMode::CPU;
    const bool benefit_gate_disabled = (w.hybrid_min_benefit_ms < 0.0f);

    if (!w.gpu_available) {
        pred.use_hybrid = false;
        pred.recommended_mode = ExecutionMode::CPU;
        pred.used_fallback = true;
        pred.fallback_reason = "GPU backend unavailable";
    } else if (!w.ensure_host_output) {
        pred.use_hybrid = false;
        pred.recommended_mode = ExecutionMode::GPU;
        pred.used_fallback = true;
        pred.fallback_reason = "ensure_host_output=false (device-resident GPU path preferred)";
    } else if (w.has_unsupported_custom_node) {
        pred.use_hybrid = false;
        pred.recommended_mode = best_single;
        pred.used_fallback = true;
        pred.fallback_reason = "unsupported custom node in spatial chain";
    } else if (w.tile_count < 2) {
        pred.use_hybrid = false;
        pred.recommended_mode = best_single;
        pred.used_fallback = true;
        pred.fallback_reason = "fewer than 2 tiles";
    } else if (w.total_unfused_ops == 0) {
        pred.use_hybrid = false;
        pred.recommended_mode = ExecutionMode::CPU;
        pred.used_fallback = true;
        pred.fallback_reason = "no dirty spatial operations";
    } else if (!benefit_gate_disabled && pred.predicted_benefit_ms < pred.threshold_ms) {
        pred.use_hybrid = false;
        pred.recommended_mode = best_single;
        pred.used_fallback = true;
        pred.fallback_reason =
            (pred.predicted_benefit_ms < 0.0)
                ? "negative predicted hybrid gain"
                : "predicted benefit below threshold";
    } else {
        pred.use_hybrid = true;
        pred.recommended_mode = ExecutionMode::Hybrid;
        pred.used_fallback = false;
        pred.fallback_reason.clear();
    }

    return pred;
}

// === ComputeGraph::execute_hybrid ===

ConstImagePtr ComputeGraph::execute_hybrid(NodeId output_node,
                                           const std::string& output_port,
                                           ComputeBackend& cpu_backend,
                                           ComputeBackend* gpu_backend,
                                           HostBufferPool& host_pool,
                                           const ExecuteOptions& opts,
                                           ExecutionStats* out_stats) {
    return HybridExecutor::execute(
        *this, output_node, output_port, cpu_backend, gpu_backend, host_pool, opts, out_stats);
}

// === HybridExecutor ===

void HybridExecutor::observe_single_execution(ComputeGraph& graph,
                                              const std::vector<NodeId>& order,
                                              ComputeBackend& backend,
                                              const ExecuteOptions& opts,
                                              const ExecutionStats& stats) {
    if (stats.nodes_executed == 0 || order.empty()) {
        return;
    }

    int32_t img_w = 0;
    int32_t img_h = 0;
    for (NodeId id : order) {
        const auto& node = graph.nodes_.at(id);
        if (const auto* src = dynamic_cast<const SourceNode*>(node.get())) {
            if (auto img = src->image()) {
                img_w = img->width();
                img_h = img->height();
                break;
            }
        }
    }
    if (img_w <= 0 || img_h <= 0) {
        return;
    }

    const Rect target_roi = opts.roi.empty() ? Rect{0, 0, img_w, img_h} : opts.roi.clamped(img_w, img_h);
    if (target_roi.empty()) {
        return;
    }

    HybridWorkloadEstimate w;
    w.image_width = img_w;
    w.image_height = img_h;
    w.target_roi = target_roi;
    w.enable_fusion = opts.enable_fusion;
    w.cpu_threads = (backend.type() == BackendType::CPU) ? parse_cpu_threads(backend) : 0u;

    double non_spatial_node_ms = 0.0;
    const std::unordered_set<NodeId> executed_set(stats.executed_nodes.begin(), stats.executed_nodes.end());
    for (NodeId id : order) {
        if (executed_set.find(id) == executed_set.end()) {
            continue;
        }
        const auto& node = graph.nodes_.at(id);
        if (is_global_non_spatial_node(node.get())) {
            const auto t_it = stats.node_ms.find(id);
            if (t_it != stats.node_ms.end()) {
                non_spatial_node_ms += t_it->second;
            }
            continue;
        }
        bool is_standalone_tex = false;
        if (dynamic_cast<const SkinSmoothingNode*>(node.get()) != nullptr ||
            dynamic_cast<const TextureEnhanceNode*>(node.get()) != nullptr ||
            dynamic_cast<const HydrationNode*>(node.get()) != nullptr) {
            auto inc_it = graph.incoming_.find(id);
            const bool has_low = (inc_it != graph.incoming_.end() && inc_it->second.count("low") > 0);
            const bool has_high = (inc_it != graph.incoming_.end() && inc_it->second.count("high") > 0);
            is_standalone_tex = !(has_low && has_high);
        }
        accumulate_node_workload(node.get(), is_standalone_tex, w);
    }

    if (w.total_unfused_ops == 0) {
        return;
    }
    if (stats.nodes_fused > stats.fused_passes) {
        w.fused_saved_launches = stats.nodes_fused - stats.fused_passes;
        // Adjust pass counts conservatively for fused chains.
        if (w.color_passes > w.fused_saved_launches) {
            w.color_passes -= std::min(w.color_passes - 1u, w.fused_saved_launches);
        }
    }

    const double output_mp =
        (static_cast<double>(target_roi.width) * static_cast<double>(target_roi.height)) / 1e6;
    const double base_ms = graph.cost_model_.baseline_compute_ms(backend.type(), w, output_mp);
    const double spatial_compute_ms =
        std::max(0.0, (stats.phases.compute_ms + stats.phases.composite_ms) - non_spatial_node_ms);
    double pure_compute_ms = spatial_compute_ms;
    if (backend.type() != BackendType::CPU) {
        if (stats.phases.has_gpu_kernel_timing && stats.phases.gpu_kernel_ms >= 0.05) {
            pure_compute_ms = stats.phases.gpu_kernel_ms;
        } else {
            pure_compute_ms = spatial_compute_ms + stats.phases.sync_wait_ms;
        }
    }
    const double h2d_mb = static_cast<double>(stats.transfers.h2d_bytes) / (1024.0 * 1024.0);
    const double d2h_mb = static_cast<double>(stats.transfers.d2h_bytes) / (1024.0 * 1024.0);

    graph.cost_model_.observe_execution(
        backend.type(),
        output_mp,
        pure_compute_ms,
        base_ms,
        h2d_mb,
        stats.phases.h2d_ms,
        d2h_mb,
        stats.phases.d2h_ms);
}

void HybridExecutor::reconcile_hybrid_entries_for_single_backend(
    ComputeGraph& graph,
    const std::vector<NodeId>& order,
    ComputeBackend& target_backend,
    ComputeBackend* gpu_backend,
    HostBufferPool& host_pool,
    const std::unordered_map<NodeId, Rect>& node_roi) {
    const bool target_is_cpu = (target_backend.type() == BackendType::CPU);

    for (NodeId id : order) {
        if (graph.is_dirty(id)) continue;
        auto c_it = graph.cache_.find(id);
        if (c_it == graph.cache_.end() || !c_it->second.valid || !c_it->second.is_hybrid) {
            continue;
        }
        ComputeGraph::CacheEntry& ce = c_it->second;
        if (!ce.outputs.empty()) {
            // Output node already has unified host output in ce.outputs.
            if (target_is_cpu && ce.backend_type == BackendType::CPU) {
                continue;
            }
        }

        const auto roi_it = node_roi.find(id);
        const Rect req_roi = (roi_it != node_roi.end()) ? roi_it->second : ce.roi;

        if (target_is_cpu) {
            if (!ce.gpu_rects.empty() && gpu_backend && gpu_backend->is_available() &&
                ce.hybrid_gpu_backend_type == gpu_backend->type()) {
                for (auto& g_kv : ce.gpu_outputs) {
                    const std::string& port = g_kv.first;
                    const ConstImagePtr& gpu_buf = g_kv.second;
                    if (!gpu_buf) continue;
                    auto cpu_it = ce.cpu_outputs.find(port);
                    ImagePtr dst_buf;
                    if (cpu_it != ce.cpu_outputs.end() && cpu_it->second) {
                        dst_buf = std::const_pointer_cast<ImageBuffer>(cpu_it->second);
                    } else {
                        dst_buf = target_backend.create_buffer(
                            gpu_buf->width(), gpu_buf->height(), host_pool, false);
                    }
                    if (dst_buf && dst_buf->has_host_memory()) {
                        readback_gpu_rects_to_host(*gpu_backend, host_pool, *gpu_buf, *dst_buf, ce.gpu_rects);
                        dst_buf->mark_host_modified();
                        ce.outputs[port] = dst_buf;
                    }
                }
            } else {
                for (const auto& c_kv : ce.cpu_outputs) {
                    if (c_kv.second) {
                        ce.outputs[c_kv.first] = c_kv.second;
                    }
                }
            }
            if (!ce.outputs.empty()) {
                ce.backend_type = BackendType::CPU;
                ce.is_hybrid = false;
                ce.gpu_outputs.clear();
                ce.cpu_rects.clear();
                ce.gpu_rects.clear();
                ce.host_valid_roi = req_roi;
            }
        } else if (gpu_backend && gpu_backend->is_available() &&
                   target_backend.type() == ce.hybrid_gpu_backend_type) {
            if (ce.cpu_rects.empty() && !ce.gpu_outputs.empty()) {
                ce.outputs = ce.gpu_outputs;
                ce.backend_type = target_backend.type();
                ce.is_hybrid = false;
                ce.cpu_outputs.clear();
                ce.cpu_rects.clear();
                ce.gpu_rects.clear();
            } else if (!ce.gpu_rects.empty()) {
                std::unordered_map<std::string, ImagePtr> reconciled_bufs;
                for (auto& g_kv : ce.gpu_outputs) {
                    const std::string& port = g_kv.first;
                    const ConstImagePtr& gpu_buf = g_kv.second;
                    auto cpu_it = ce.cpu_outputs.find(port);
                    if (!gpu_buf) continue;
                    ImagePtr dst_buf;
                    if (cpu_it != ce.cpu_outputs.end() && cpu_it->second) {
                        dst_buf = std::const_pointer_cast<ImageBuffer>(cpu_it->second);
                    } else {
                        dst_buf = host_pool.acquire(gpu_buf->width(), gpu_buf->height(), 4, true);
                    }
                    readback_gpu_rects_to_host(target_backend, host_pool, *gpu_buf, *dst_buf, ce.gpu_rects);
                    dst_buf->mark_host_modified();
                    reconciled_bufs[port] = std::move(dst_buf);
                }
                // Release old partial GPU buffers back to device pool BEFORE uploading reconciled buffers.
                ce.gpu_outputs.clear();
                for (auto& r_kv : reconciled_bufs) {
                    target_backend.ensure_device(*r_kv.second);
                    ce.outputs[r_kv.first] = r_kv.second;
                }
                if (!ce.outputs.empty()) {
                    ce.backend_type = target_backend.type();
                    ce.is_hybrid = false;
                    ce.cpu_outputs.clear();
                    ce.cpu_rects.clear();
                    ce.gpu_rects.clear();
                }
            } else if (!ce.cpu_outputs.empty()) {
                for (const auto& c_kv : ce.cpu_outputs) {
                    if (c_kv.second) {
                        target_backend.ensure_device(*c_kv.second);
                        ce.outputs[c_kv.first] = c_kv.second;
                    }
                }
                if (!ce.outputs.empty()) {
                    ce.backend_type = target_backend.type();
                    ce.is_hybrid = false;
                    ce.cpu_rects.clear();
                    ce.gpu_rects.clear();
                }
            }
        }
    }
}

ConstImagePtr HybridExecutor::execute(ComputeGraph& graph,
                                      NodeId output_node,
                                      const std::string& output_port,
                                      ComputeBackend& cpu_backend,
                                      ComputeBackend* gpu_backend,
                                      HostBufferPool& host_pool,
                                      const ExecuteOptions& opts,
                                      ExecutionStats* out_stats) {
    const auto t_start = std::chrono::steady_clock::now();
    const bool gpu_ready = (gpu_backend != nullptr && gpu_backend->is_available());

    const std::vector<NodeId> order = graph.required_subgraph(output_node);

    // Determine image dimensions & per-node ROI up front so all modes share exact ROI semantics.
    int32_t img_w = 0;
    int32_t img_h = 0;
    for (NodeId id : order) {
        const auto& node = graph.nodes_.at(id);
        if (const auto* src_node = dynamic_cast<const SourceNode*>(node.get())) {
            if (auto src_img = src_node->image()) {
                img_w = src_img->width();
                img_h = src_img->height();
                break;
            }
        }
    }
    if (img_w <= 0 || img_h <= 0) {
        for (NodeId id : order) {
            auto c_it = graph.cache_.find(id);
            if (c_it != graph.cache_.end() && c_it->second.valid) {
                for (const auto& out_kv : c_it->second.outputs) {
                    if (out_kv.second) {
                        img_w = out_kv.second->width();
                        img_h = out_kv.second->height();
                        break;
                    }
                }
                if (img_w <= 0) {
                    for (const auto& out_kv : c_it->second.cpu_outputs) {
                        if (out_kv.second) {
                            img_w = out_kv.second->width();
                            img_h = out_kv.second->height();
                            break;
                        }
                    }
                }
                if (img_w > 0 && img_h > 0) break;
            }
        }
    }

    std::unordered_map<NodeId, Rect> node_roi;
    node_roi.reserve(order.size());
    Rect target_roi{};
    if (img_w > 0 && img_h > 0) {
        target_roi = opts.roi.empty() ? Rect{0, 0, img_w, img_h} : opts.roi.clamped(img_w, img_h);
        node_roi[output_node] = target_roi;
        for (auto rit = order.rbegin(); rit != order.rend(); ++rit) {
            const NodeId dst_id = *rit;
            const auto& dst_node = graph.nodes_.at(dst_id);
            const Rect dst_req = node_roi[dst_id];
            const int32_t halo =
                dst_node->is_enabled()
                    ? std::max<int32_t>(0, dst_node->halo_radius_for_size(img_w, img_h, opts.resolution_scale))
                    : 0;
            const Rect upstream_req = dst_req.empty() ? Rect{} : dst_req.expanded(halo, img_w, img_h);
            auto inc_it = graph.incoming_.find(dst_id);
            if (inc_it == graph.incoming_.end()) continue;
            for (const auto& binding : inc_it->second) {
                node_roi[binding.second.node] = bounding_union(node_roi[binding.second.node], upstream_req);
            }
        }
    } else {
        for (NodeId id : order) {
            node_roi[id] = opts.roi;
        }
    }

    // === Single-backend modes: Auto / CPU / GPU ===
    if (opts.execution_mode == ExecutionMode::Auto ||
        opts.execution_mode == ExecutionMode::CPU ||
        opts.execution_mode == ExecutionMode::GPU) {
        if (opts.execution_mode == ExecutionMode::GPU && !gpu_ready) {
            throw std::runtime_error(
                "ComputeGraph::execute_hybrid: ExecutionMode::GPU requested but GPU backend is unavailable");
        }

        const bool use_gpu =
            (opts.execution_mode == ExecutionMode::GPU) ||
            (opts.execution_mode == ExecutionMode::Auto && gpu_ready);
        ComputeBackend& selected_backend = use_gpu ? *gpu_backend : cpu_backend;

        // Reconcile any clean Hybrid-cached upstream boundary nodes before single-backend execute().
        if (!order.empty() && !opts.force_full_recompute) {
            reconcile_hybrid_entries_for_single_backend(
                graph, order, selected_backend, gpu_backend, host_pool, node_roi);
        }

        ExecutionStats stats;
        ConstImagePtr result = graph.execute(
            output_node, output_port, selected_backend, host_pool, opts, &stats);
        observe_single_execution(graph, order, selected_backend, opts, stats);

        stats.hybrid.requested_mode = opts.execution_mode;
        stats.hybrid.effective_mode = use_gpu ? ExecutionMode::GPU : ExecutionMode::CPU;
        stats.hybrid.used_fallback = false;
        stats.hybrid.threshold_ms = static_cast<double>(resolve_hybrid_threshold_ms(opts.hybrid_min_benefit_ms));
        if (img_w > 0 && img_h > 0 && !target_roi.empty()) {
            const auto tiles = TileScheduler::partition(img_w, img_h, opts.tile_size, 0, target_roi);
            stats.hybrid.total_tiles = static_cast<uint32_t>(tiles.size());
            if (stats.nodes_executed > 0) {
                if (use_gpu) {
                    stats.hybrid.gpu_tiles = stats.hybrid.total_tiles;
                    stats.hybrid.gpu_worker_ms = stats.total_ms;
                } else {
                    stats.hybrid.cpu_tiles = stats.hybrid.total_tiles;
                    stats.hybrid.cpu_worker_ms = stats.total_ms;
                }
            }
        }

        if (out_stats != nullptr) {
            *out_stats = std::move(stats);
        }
        return result;
    }

    // === ExecutionMode::Hybrid ===
    ExecutionStats stats;
    stats.nodes_total = static_cast<uint32_t>(order.size());
    stats.hybrid.requested_mode = ExecutionMode::Hybrid;
    stats.hybrid.threshold_ms = static_cast<double>(resolve_hybrid_threshold_ms(opts.hybrid_min_benefit_ms));

    if (order.empty()) {
        stats.hybrid.effective_mode = ExecutionMode::Hybrid;
        if (out_stats != nullptr) {
            *out_stats = std::move(stats);
        }
        return nullptr;
    }

    auto is_hybrid_cache_hit = [&](NodeId id) -> bool {
        if (opts.force_full_recompute || graph.is_dirty(id)) {
            return false;
        }
        auto cache_it = graph.cache_.find(id);
        if (cache_it == graph.cache_.end() || !cache_it->second.valid ||
            std::fabs(cache_it->second.resolution_scale - opts.resolution_scale) > 1e-6f) {
            return false;
        }
        const ComputeGraph::CacheEntry& ce = cache_it->second;
        const Rect& req_roi = node_roi[id];

        if (ce.is_hybrid) {
            if (id == output_node) {
                if (ce.outputs.empty()) {
                    return false;
                }
                if (opts.ensure_host_output) {
                    return req_roi.empty()
                               ? (!ce.host_valid_roi.empty() && img_w > 0 && img_h > 0 &&
                                  rect_contains(ce.host_valid_roi, Rect{0, 0, img_w, img_h}))
                               : rect_contains(ce.host_valid_roi, req_roi);
                }
                return req_roi.empty()
                           ? (rect_contains(ce.host_valid_roi, Rect{0, 0, img_w, img_h}) ||
                              rect_contains(ce.gpu_valid_roi, Rect{0, 0, img_w, img_h}))
                           : (rect_contains(ce.host_valid_roi, req_roi) ||
                              rect_contains(ce.gpu_valid_roi, req_roi));
            }
            if (!gpu_ready || ce.hybrid_gpu_backend_type != gpu_backend->type()) {
                return false;
            }
            return req_roi.empty()
                       ? (img_w > 0 && img_h > 0 && rect_contains(ce.roi, Rect{0, 0, img_w, img_h}))
                       : rect_contains(ce.roi, req_roi);
        }

        // Non-hybrid clean cache entry.
        if (id == output_node) {
            if (ce.outputs.empty()) return false;
            const bool roi_ok =
                req_roi.empty()
                    ? (ce.roi.empty() ||
                       (img_w > 0 && img_h > 0 && rect_contains(ce.roi, Rect{0, 0, img_w, img_h})))
                    : rect_contains(ce.roi, req_roi);
            if (!roi_ok) return false;
            if (ce.backend_type == BackendType::CPU) return true;
            return gpu_ready && ce.backend_type == gpu_backend->type();
        }

        const bool roi_ok =
            req_roi.empty()
                ? (ce.roi.empty() ||
                   (img_w > 0 && img_h > 0 && rect_contains(ce.roi, Rect{0, 0, img_w, img_h})))
                : rect_contains(ce.roi, req_roi);
        if (!roi_ok) return false;
        if (ce.backend_type == BackendType::CPU) return true;
        return gpu_ready && ce.backend_type == gpu_backend->type();
    };

    // 1. Clean cache-hit fast path (warm hit -> 0 executed).
    if (is_hybrid_cache_hit(output_node)) {
        const auto& out_ce = graph.cache_.at(output_node);
        ConstImagePtr result = graph.cached_output(output_node, output_port);
        if (result && opts.ensure_host_output && result->sync_state() == SyncState::DeviceOnly) {
            if (!gpu_ready || out_ce.backend_type != gpu_backend->type()) {
                // Needs re-execution because DeviceOnly buffer belongs to an unavailable GPU backend.
                goto cache_miss_path;
            }
            if (!result->has_host_memory()) {
                host_pool.ensure_host_backing(*result);
            }
            if (opts.roi.empty()) {
                gpu_backend->ensure_host(*result);
            } else {
                gpu_backend->ensure_host_region(*result, opts.roi);
            }
        }
        stats.nodes_cached = static_cast<uint32_t>(order.size());
        for (NodeId id : order) {
            stats.node_ms[id] = 0.0;
        }
        stats.hybrid.effective_mode = ExecutionMode::Hybrid;
        stats.hybrid.used_fallback = false;
        if (img_w > 0 && img_h > 0 && !target_roi.empty()) {
            stats.hybrid.total_tiles = static_cast<uint32_t>(
                TileScheduler::partition(img_w, img_h, opts.tile_size, 0, target_roi).size());
        }
        const auto t_end = std::chrono::steady_clock::now();
        stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        stats.phases.graph_overhead_ms = stats.total_ms;
        stats.host_memory = host_pool.stats();
        if (gpu_ready) {
            stats.device_memory = gpu_backend->device_memory_stats();
            stats.transfers = gpu_backend->transfer_stats();
        }
        if (out_stats != nullptr) {
            *out_stats = std::move(stats);
        }
        return result;
    }

cache_miss_path:
    // 2. Determine which un-cached nodes are actually required to compute output_node.
    std::unordered_set<NodeId> needed;
    needed.insert(output_node);
    for (auto rit = order.rbegin(); rit != order.rend(); ++rit) {
        const NodeId dst_id = *rit;
        if (needed.find(dst_id) == needed.end()) continue;
        auto inc_it = graph.incoming_.find(dst_id);
        if (inc_it == graph.incoming_.end()) continue;
        for (const auto& binding : inc_it->second) {
            const NodeId src_id = binding.second.node;
            if (!is_hybrid_cache_hit(src_id)) {
                needed.insert(src_id);
            }
        }
    }

    auto get_binding = [&](NodeId dst_id, const std::string& port, PortRef& out_ref) -> bool {
        auto inc_it = graph.incoming_.find(dst_id);
        if (inc_it == graph.incoming_.end()) return false;
        auto p_it = inc_it->second.find(port);
        if (p_it == inc_it->second.end()) return false;
        out_ref = p_it->second;
        return true;
    };

    auto has_port_bound = [&](NodeId dst_id, const std::string& port) -> bool {
        PortRef dummy;
        return get_binding(dst_id, port, dummy);
    };

    auto has_single_outgoing = [&](NodeId src_id, NodeId expected_dst) -> bool {
        auto out_it = graph.outgoing_.find(src_id);
        return out_it != graph.outgoing_.end() &&
               out_it->second.size() == 1 &&
               out_it->second.find(expected_dst) != out_it->second.end();
    };

    // 3. Partition output target_roi & inspect dirty spatial chain for cost-model evaluation.
    const std::vector<Tile> tiles =
        (img_w > 0 && img_h > 0 && !target_roi.empty())
            ? TileScheduler::partition(img_w, img_h, opts.tile_size, 0, target_roi)
            : std::vector<Tile>{};

    // Precompute reverse halo margins across spatial nodes in order.
    std::unordered_map<NodeId, int32_t> node_halo_margin;
    node_halo_margin.reserve(order.size());
    for (NodeId id : order) {
        node_halo_margin[id] = 0;
    }
    for (auto rit = order.rbegin(); rit != order.rend(); ++rit) {
        const NodeId dst_id = *rit;
        const auto& dst_node = graph.nodes_.at(dst_id);
        if (is_global_non_spatial_node(dst_node.get())) {
            continue;
        }
        const int32_t h =
            (dst_node->is_enabled() && img_w > 0 && img_h > 0)
                ? std::max<int32_t>(0, dst_node->halo_radius_for_size(img_w, img_h, opts.resolution_scale))
                : 0;
        const int32_t dst_margin = node_halo_margin[dst_id];
        auto inc_it = graph.incoming_.find(dst_id);
        if (inc_it == graph.incoming_.end()) continue;
        for (const auto& binding : inc_it->second) {
            if (binding.first == "landmarks" || binding.first == "mask") {
                continue;
            }
            const NodeId src_id = binding.second.node;
            if (!is_global_non_spatial_node(graph.nodes_.at(src_id).get())) {
                node_halo_margin[src_id] = std::max(node_halo_margin[src_id], dst_margin + h);
            }
        }
    }

    HybridWorkloadEstimate est;
    est.image_width = img_w;
    est.image_height = img_h;
    est.target_roi = target_roi;
    est.tile_count = tiles.size();
    est.tile_size = opts.tile_size;
    est.resolution_scale = opts.resolution_scale;
    est.ensure_host_output = opts.ensure_host_output;
    est.enable_fusion = opts.enable_fusion;
    est.hybrid_min_benefit_ms = opts.hybrid_min_benefit_ms;
    est.gpu_available = gpu_ready;
    est.gpu_backend_type = gpu_ready ? gpu_backend->type() : BackendType::Vulkan;
    est.cpu_threads = parse_cpu_threads(cpu_backend);

    // Estimate H2D & boundary D2H bytes + operator mix.
    std::unordered_set<NodeId> visited_boundary;
    for (size_t i = 0; i < order.size(); ++i) {
        const NodeId id = order[i];
        const auto& node = graph.nodes_.at(id);
        if (needed.find(id) == needed.end() || is_global_non_spatial_node(node.get())) {
            continue;
        }

        if (node->is_enabled()) {
            est.max_chain_halo = std::max(est.max_chain_halo, node_halo_margin[id]);
        }

        const bool is_split = (dynamic_cast<const FrequencySplitNode*>(node.get()) != nullptr);
        const bool is_smooth = (dynamic_cast<const SkinSmoothingNode*>(node.get()) != nullptr);
        const bool is_tex = (dynamic_cast<const TextureEnhanceNode*>(node.get()) != nullptr);
        const bool is_hyd = (dynamic_cast<const HydrationNode*>(node.get()) != nullptr);
        const bool is_merge = (dynamic_cast<const FrequencyMergeNode*>(node.get()) != nullptr);
        const bool is_color = node->is_fusible_color_op();
        const bool is_warp = (dynamic_cast<const GeometryWarpBase*>(node.get()) != nullptr);

        if (!is_split && !is_smooth && !is_tex && !is_hyd && !is_merge && !is_color && !is_warp) {
            est.has_unsupported_custom_node = true;
        }
        // Standalone Texture nodes with bound mask use CPU blend_with_mask; delegate to single backend.
        if ((is_smooth || is_tex || is_hyd) && has_port_bound(id, "mask")) {
            est.has_unsupported_custom_node = true;
        }

        bool is_standalone_tex = false;
        if (is_smooth || is_tex || is_hyd) {
            is_standalone_tex = !(has_port_bound(id, "low") && has_port_bound(id, "high"));
        }
        accumulate_node_workload(node.get(), is_standalone_tex, est);

        // Check clean upstream inputs consumed by this dirty spatial node for H2D / boundary D2H.
        auto inc_it = graph.incoming_.find(id);
        if (inc_it != graph.incoming_.end()) {
            for (const auto& binding : inc_it->second) {
                const NodeId src_id = binding.second.node;
                if (visited_boundary.insert(src_id).second) {
                    if (const auto* src_node = dynamic_cast<const SourceNode*>(graph.nodes_.at(src_id).get())) {
                        if (auto s_img = src_node->image()) {
                            if (s_img->sync_state() == SyncState::HostOnly) {
                                est.needs_source_h2d = true;
                                est.h2d_bytes += s_img->byte_size();
                            }
                        }
                    } else if (needed.find(src_id) == needed.end()) {
                        auto c_it = graph.cache_.find(src_id);
                        if (c_it != graph.cache_.end() && c_it->second.valid) {
                            const auto& ce = c_it->second;
                            if (ce.is_hybrid && !ce.gpu_rects.empty()) {
                                ++est.boundary_sync_count;
                                for (const Rect& r : ce.gpu_rects) {
                                    est.boundary_d2h_bytes +=
                                        static_cast<size_t>(r.width) * static_cast<size_t>(r.height) * 16u;
                                }
                                if (!ce.cpu_rects.empty()) {
                                    for (const auto& g_kv : ce.gpu_outputs) {
                                        if (g_kv.second) {
                                            est.needs_source_h2d = true;
                                            est.h2d_bytes += g_kv.second->byte_size();
                                        }
                                    }
                                }
                            } else if (!ce.is_hybrid && ce.backend_type != BackendType::CPU) {
                                for (const auto& out_kv : ce.outputs) {
                                    if (out_kv.second && out_kv.second->sync_state() == SyncState::DeviceOnly) {
                                        ++est.boundary_sync_count;
                                        est.boundary_d2h_bytes +=
                                            static_cast<size_t>(target_roi.width) *
                                            static_cast<size_t>(target_roi.height) * 16u;
                                        break;
                                    }
                                }
                            } else if (!ce.is_hybrid && ce.backend_type == BackendType::CPU) {
                                for (const auto& out_kv : ce.outputs) {
                                    if (out_kv.second && out_kv.second->sync_state() == SyncState::HostOnly) {
                                        est.needs_source_h2d = true;
                                        est.h2d_bytes += out_kv.second->byte_size();
                                    }
                                }
                            }
                        }
                    } else if (dynamic_cast<const FaceAnalysisNode*>(graph.nodes_.at(src_id).get()) != nullptr) {
                        if (img_w > 0 && img_h > 0) {
                            est.needs_source_h2d = true;
                            est.h2d_bytes += static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * 16u;
                        }
                    }
                }
            }
        }
    }

    // Account for fusion pass savings in cost model estimate.
    if (opts.enable_fusion) {
        uint32_t saved = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            const NodeId id = order[i];
            const auto& node = graph.nodes_.at(id);
            if (needed.find(id) == needed.end() || !node->is_enabled()) continue;

            if (node->is_fusible_freq_op() && !has_port_bound(id, "mask") && !has_port_bound(id, "image") &&
                has_port_bound(id, "low") && has_port_bound(id, "high")) {
                size_t end_idx = i;
                for (size_t j = i + 1; j < order.size() && (j - i) < 64u; ++j) {
                    const NodeId prev_id = order[j - 1];
                    const NodeId curr_id = order[j];
                    const auto& cn = graph.nodes_.at(curr_id);
                    if (!cn->is_enabled() || needed.find(curr_id) == needed.end() ||
                        !has_single_outgoing(prev_id, curr_id)) {
                        break;
                    }
                    PortRef cl, ch;
                    if (!get_binding(curr_id, "low", cl) || !get_binding(curr_id, "high", ch) ||
                        cl.node != prev_id || cl.port != "low" || ch.node != prev_id || ch.port != "high") {
                        break;
                    }
                    if (cn->is_fusible_freq_op() && !has_port_bound(curr_id, "mask") && !has_port_bound(curr_id, "image")) {
                        end_idx = j;
                    } else if (dynamic_cast<const FrequencyMergeNode*>(cn.get()) != nullptr) {
                        end_idx = j;
                        break;
                    } else {
                        break;
                    }
                }
                if (end_idx > i) {
                    saved += static_cast<uint32_t>(end_idx - i);
                    i = end_idx;
                }
            } else if (node->is_fusible_color_op() && has_port_bound(id, "image")) {
                PortRef first_mask;
                const bool has_first_mask = get_binding(id, "mask", first_mask);
                size_t end_idx = i;
                for (size_t j = i + 1; j < order.size() && (j - i) < 64u; ++j) {
                    const NodeId prev_id = order[j - 1];
                    const NodeId curr_id = order[j];
                    const auto& cn = graph.nodes_.at(curr_id);
                    if (!cn->is_enabled() || needed.find(curr_id) == needed.end() ||
                        !cn->is_fusible_color_op() || !has_single_outgoing(prev_id, curr_id)) {
                        break;
                    }
                    PortRef ci, cm;
                    if (!get_binding(curr_id, "image", ci) || ci.node != prev_id || ci.port != "image") break;
                    const bool has_cm = get_binding(curr_id, "mask", cm);
                    if (has_cm != has_first_mask || (has_first_mask && !(cm == first_mask))) break;
                    end_idx = j;
                }
                if (end_idx > i) {
                    saved += static_cast<uint32_t>(end_idx - i);
                    i = end_idx;
                }
            }
        }
        est.fused_saved_launches = saved;
    }

    const HybridCostPrediction pred = graph.cost_model_.evaluate(est);

    // 4. Cost-model fallback path to single best device.
    if (!pred.use_hybrid) {
        const bool chosen_is_gpu = (pred.recommended_mode == ExecutionMode::GPU && gpu_ready);
        ComputeBackend& chosen_backend = chosen_is_gpu ? *gpu_backend : cpu_backend;

        if (!opts.force_full_recompute) {
            reconcile_hybrid_entries_for_single_backend(
                graph, order, chosen_backend, gpu_backend, host_pool, node_roi);
        }

        ExecuteOptions single_opts = opts;
        single_opts.execution_mode = chosen_is_gpu ? ExecutionMode::GPU : ExecutionMode::CPU;
        ExecutionStats fallback_stats;
        ConstImagePtr result = graph.execute(
            output_node, output_port, chosen_backend, host_pool, single_opts, &fallback_stats);
        observe_single_execution(graph, order, chosen_backend, single_opts, fallback_stats);

        fallback_stats.hybrid.requested_mode = ExecutionMode::Hybrid;
        fallback_stats.hybrid.effective_mode = chosen_is_gpu ? ExecutionMode::GPU : ExecutionMode::CPU;
        fallback_stats.hybrid.used_fallback = true;
        fallback_stats.hybrid.fallback_reason = pred.fallback_reason;
        fallback_stats.hybrid.total_tiles = static_cast<uint32_t>(tiles.size());
        fallback_stats.hybrid.cpu_tiles =
            (!chosen_is_gpu && fallback_stats.nodes_executed > 0) ? static_cast<uint32_t>(tiles.size()) : 0u;
        fallback_stats.hybrid.gpu_tiles =
            (chosen_is_gpu && fallback_stats.nodes_executed > 0) ? static_cast<uint32_t>(tiles.size()) : 0u;
        fallback_stats.hybrid.work_queue_pops = 0u;
        fallback_stats.hybrid.predicted_single_ms = pred.predicted_single_ms;
        fallback_stats.hybrid.predicted_hybrid_ms = pred.predicted_hybrid_ms;
        fallback_stats.hybrid.predicted_benefit_ms = pred.predicted_benefit_ms;
        fallback_stats.hybrid.threshold_ms = pred.threshold_ms;
        fallback_stats.hybrid.cpu_worker_ms = !chosen_is_gpu ? fallback_stats.total_ms : 0.0;
        fallback_stats.hybrid.gpu_worker_ms = chosen_is_gpu ? fallback_stats.total_ms : 0.0;
        fallback_stats.hybrid.coord_sync_ms = 0.0;

        if (out_stats != nullptr) {
            *out_stats = std::move(fallback_stats);
        }
        return result;
    }

    // === True Concurrent CPU + GPU Dynamic Tile Queue Path ===
    const PhaseTimingStats gpu_start_bt = gpu_backend->timing_stats();
    double pre_run_compute_ms = 0.0;

    // 5. Pre-run dirty global non-spatial nodes (SourceNode, FaceAnalysisNode) once.
    for (NodeId id : order) {
        const auto& node = graph.nodes_.at(id);
        if (!is_global_non_spatial_node(node.get())) {
            continue;
        }
        if (needed.find(id) == needed.end()) {
            ++stats.nodes_cached;
            stats.node_ms[id] = 0.0;
            continue;
        }

        std::unordered_map<std::string, ConstImagePtr> inputs;
        auto inc_it = graph.incoming_.find(id);
        if (inc_it != graph.incoming_.end()) {
            for (const auto& binding : inc_it->second) {
                auto src_c = graph.cache_.find(binding.second.node);
                if (src_c != graph.cache_.end() && src_c->second.valid) {
                    ConstImagePtr in_img;
                    auto o_it = src_c->second.outputs.find(binding.second.port);
                    if (o_it != src_c->second.outputs.end()) {
                        in_img = o_it->second;
                    } else {
                        auto co_it = src_c->second.cpu_outputs.find(binding.second.port);
                        if (co_it != src_c->second.cpu_outputs.end()) {
                            in_img = co_it->second;
                        }
                    }
                    if (in_img) {
                        if (in_img->sync_state() == SyncState::DeviceOnly) {
                            gpu_backend->ensure_host(*in_img);
                        }
                        inputs[binding.first] = std::move(in_img);
                    }
                }
            }
        }

        auto c_it = graph.cache_.find(id);
        if (c_it != graph.cache_.end()) {
            c_it->second.reset();
        }

        std::unordered_map<std::string, ConstImagePtr> outputs;
        NodeExecutionContext ctx{
            cpu_backend,
            host_pool,
            opts.tile_size,
            Rect{0, 0, img_w, img_h},
            opts.resolution_scale,
            inputs,
            outputs
        };

        const auto nt0 = std::chrono::steady_clock::now();
        if (!node->is_enabled()) {
            node->bypass(ctx);
            ++stats.nodes_bypassed;
        } else {
            node->execute(ctx);
            node->increment_execution_count();
            ++stats.nodes_executed;
            stats.executed_nodes.push_back(id);
        }
        const auto nt1 = std::chrono::steady_clock::now();
        const double node_ms = std::chrono::duration<double, std::milli>(nt1 - nt0).count();
        stats.node_ms[id] = node_ms;
        if (node->is_enabled() && dynamic_cast<const SourceNode*>(node.get()) == nullptr) {
            pre_run_compute_ms += node_ms;
        }

        ComputeGraph::CacheEntry entry;
        entry.outputs = std::move(outputs);
        entry.backend_type = BackendType::CPU;
        entry.resolution_scale = opts.resolution_scale;
        entry.roi = Rect{0, 0, img_w, img_h};
        entry.host_valid_roi = entry.roi;
        entry.valid = true;
        graph.cache_[id] = std::move(entry);
        graph.dirty_nodes_.erase(id);
    }

    // 6. Reconcile any clean Hybrid-cached (or GPU-only) upstream boundary nodes ONCE before worker loop.
    const auto sync_t0 = std::chrono::steady_clock::now();
    std::vector<NodeId> boundary_nodes;
    {
        std::unordered_set<NodeId> boundary_seen;
        for (NodeId id : order) {
            const auto& node = graph.nodes_.at(id);
            if (needed.find(id) == needed.end() || is_global_non_spatial_node(node.get())) {
                continue;
            }
            auto inc_it = graph.incoming_.find(id);
            if (inc_it == graph.incoming_.end()) continue;
            for (const auto& binding : inc_it->second) {
                const NodeId src_id = binding.second.node;
                if (needed.find(src_id) == needed.end() && boundary_seen.insert(src_id).second) {
                    boundary_nodes.push_back(src_id);
                }
            }
        }
    }

    for (NodeId b_id : boundary_nodes) {
        auto c_it = graph.cache_.find(b_id);
        if (c_it == graph.cache_.end() || !c_it->second.valid) continue;
        ComputeGraph::CacheEntry& ce = c_it->second;
        const Rect b_roi = node_roi[b_id];

        if (ce.is_hybrid) {
            if (ce.gpu_rects.empty()) {
                for (const auto& kv : ce.cpu_outputs) {
                    if (kv.second) ce.outputs[kv.first] = kv.second;
                }
                ce.is_hybrid = false;
                ce.backend_type = BackendType::CPU;
                ce.cpu_rects.clear();
                ce.gpu_rects.clear();
                ce.host_valid_roi = ce.roi;
            } else if (ce.cpu_rects.empty()) {
                // GPU already holds 100% in VRAM; read back coalesced region to host for CPU worker.
                for (const auto& g_kv : ce.gpu_outputs) {
                    const std::string& port = g_kv.first;
                    const ConstImagePtr& gpu_buf = g_kv.second;
                    if (!gpu_buf) continue;
                    ImagePtr cpu_buf = cpu_backend.create_buffer(
                        gpu_buf->width(), gpu_buf->height(), host_pool, false);
                    readback_gpu_rects_to_host(*gpu_backend, host_pool, *gpu_buf, *cpu_buf, ce.gpu_rects);
                    cpu_buf->mark_host_modified();
                    ce.cpu_outputs[port] = cpu_buf;
                    ce.outputs[port] = cpu_buf;
                }
                ce.is_hybrid = false;
                ce.backend_type = gpu_backend->type();
                ce.cpu_rects.clear();
                ce.gpu_rects.clear();
                ce.host_valid_roi = ce.roi;
                ce.gpu_valid_roi = ce.roi;
            } else {
                for (const auto& g_kv : ce.gpu_outputs) {
                    const std::string& port = g_kv.first;
                    const ConstImagePtr& gpu_buf = g_kv.second;
                    auto cpu_it = ce.cpu_outputs.find(port);
                    if (!gpu_buf) continue;
                    ImagePtr dst_buf;
                    if (cpu_it != ce.cpu_outputs.end() && cpu_it->second) {
                        dst_buf = std::const_pointer_cast<ImageBuffer>(cpu_it->second);
                    } else {
                        dst_buf = cpu_backend.create_buffer(
                            gpu_buf->width(), gpu_buf->height(), host_pool, false);
                        ce.cpu_outputs[port] = dst_buf;
                    }
                    readback_gpu_rects_to_host(*gpu_backend, host_pool, *gpu_buf, *dst_buf, ce.gpu_rects);
                    dst_buf->mark_host_modified();
                    ce.outputs[port] = dst_buf;
                }
                ce.gpu_outputs.clear();
                ce.cpu_rects.clear();
                ce.gpu_rects.clear();
                ce.is_hybrid = false;
                ce.backend_type = BackendType::CPU;
                ce.host_valid_roi = ce.roi;
            }
        } else if (ce.backend_type != BackendType::CPU) {
            // Single-backend GPU cached upstream node: ensure host copy exists without losing VRAM residency.
            for (const auto& kv : ce.outputs) {
                const std::string& port = kv.first;
                const ConstImagePtr& buf = kv.second;
                if (!buf) continue;
                ce.gpu_outputs[port] = buf;
                if (buf->sync_state() == SyncState::DeviceOnly) {
                    if (buf->height() == 1 || b_roi.empty() ||
                        (b_roi.x == 0 && b_roi.y == 0 &&
                         b_roi.width == buf->width() && b_roi.height == buf->height())) {
                        gpu_backend->ensure_host(*buf);
                        ce.cpu_outputs[port] = buf;
                    } else {
                        gpu_backend->ensure_host_region(*buf, b_roi);
                        ImagePtr host_copy = cpu_backend.create_buffer(
                            buf->width(), buf->height(), host_pool, false);
                        copy_rect_rgba32f(*buf, *host_copy, b_roi);
                        host_copy->mark_host_modified();
                        ce.cpu_outputs[port] = host_copy;
                    }
                } else {
                    ce.cpu_outputs[port] = buf;
                }
            }
        }
    }
    const auto sync_t1 = std::chrono::steady_clock::now();
    const double boundary_sync_ms = std::chrono::duration<double, std::milli>(sync_t1 - sync_t0).count();

    // 7. Compile dirty spatial stages & allocate persistent per-worker node buffers.
    std::vector<HybridStage> stages;
    std::unordered_map<NodeId, size_t> node_to_stage;
    std::unordered_set<NodeId> fused_interior_nodes;

    for (size_t i = 0; i < order.size(); ++i) {
        const NodeId id = order[i];
        const auto& node = graph.nodes_.at(id);
        if (is_global_non_spatial_node(node.get())) {
            continue;
        }
        if (needed.find(id) == needed.end()) {
            ++stats.nodes_cached;
            stats.node_ms[id] = 0.0;
            continue;
        }

        // Case A fusion: shared-band freq ops + optional merge.
        if (opts.enable_fusion && node->is_enabled() && node->is_fusible_freq_op() &&
            !has_port_bound(id, "mask") && !has_port_bound(id, "image")) {
            FusedFreqOp first_op;
            if (has_port_bound(id, "low") && has_port_bound(id, "high") &&
                extract_freq_op(node.get(), first_op)) {
                std::vector<FusedFreqOp> ops{first_op};
                size_t end_idx = i;
                bool has_merge = false;
                FrequencyMergeParams merge_params;

                for (size_t j = i + 1; j < order.size(); ++j) {
                    const NodeId prev_id = order[j - 1];
                    const NodeId curr_id = order[j];
                    const auto& curr_node = graph.nodes_.at(curr_id);
                    if (!curr_node->is_enabled() || needed.find(curr_id) == needed.end() ||
                        !has_single_outgoing(prev_id, curr_id)) {
                        break;
                    }
                    PortRef c_low, c_high;
                    if (!get_binding(curr_id, "low", c_low) || !get_binding(curr_id, "high", c_high) ||
                        c_low.node != prev_id || c_low.port != "low" ||
                        c_high.node != prev_id || c_high.port != "high") {
                        break;
                    }
                    if (curr_node->is_fusible_freq_op() && ops.size() < 64u &&
                        !has_port_bound(curr_id, "mask") && !has_port_bound(curr_id, "image")) {
                        FusedFreqOp next_op;
                        if (!extract_freq_op(curr_node.get(), next_op)) break;
                        ops.push_back(next_op);
                        end_idx = j;
                    } else if (const auto* merge_node = dynamic_cast<const FrequencyMergeNode*>(curr_node.get())) {
                        has_merge = true;
                        merge_params = merge_node->to_merge_params();
                        end_idx = j;
                        break;
                    } else {
                        break;
                    }
                }

                if (end_idx - i + 1u >= 2u) {
                    HybridStage st;
                    st.kind = StageKind::FusedFreq;
                    for (size_t k = i; k <= end_idx; ++k) {
                        st.node_ids.push_back(order[k]);
                        if (k < end_idx) fused_interior_nodes.insert(order[k]);
                    }
                    st.tail_id = order[end_idx];
                    st.halo_margin = node_halo_margin[st.tail_id];
                    st.is_composite = has_merge;
                    st.fused_freq_ops = std::move(ops);
                    st.fused_freq_has_merge = has_merge;
                    st.merge_params = merge_params;
                    get_binding(id, "low", st.in_low_ref);
                    get_binding(id, "high", st.in_high_ref);
                    if (has_merge) {
                        st.output_ports = {"image"};
                    } else {
                        st.output_ports = {"low", "high"};
                    }
                    node_to_stage[st.tail_id] = stages.size();
                    stages.push_back(std::move(st));
                    i = end_idx;
                    continue;
                }
            }
        }

        // Case B fusion: contiguous color ops sharing optional mask.
        if (opts.enable_fusion && node->is_enabled() && node->is_fusible_color_op()) {
            PortRef first_mask;
            const bool has_first_mask = get_binding(id, "mask", first_mask);
            FusedColorOp first_op;
            if (has_port_bound(id, "image") && extract_color_op(node.get(), first_op)) {
                std::vector<FusedColorOp> ops{first_op};
                size_t end_idx = i;
                for (size_t j = i + 1; j < order.size() && ops.size() < 64u; ++j) {
                    const NodeId prev_id = order[j - 1];
                    const NodeId curr_id = order[j];
                    const auto& curr_node = graph.nodes_.at(curr_id);
                    if (!curr_node->is_enabled() || needed.find(curr_id) == needed.end() ||
                        !curr_node->is_fusible_color_op() || !has_single_outgoing(prev_id, curr_id)) {
                        break;
                    }
                    PortRef ci, cm;
                    if (!get_binding(curr_id, "image", ci) || ci.node != prev_id || ci.port != "image") break;
                    const bool has_cm = get_binding(curr_id, "mask", cm);
                    if (has_cm != has_first_mask || (has_first_mask && !(cm == first_mask))) break;
                    FusedColorOp next_op;
                    if (!extract_color_op(curr_node.get(), next_op)) break;
                    ops.push_back(next_op);
                    end_idx = j;
                }

                if (end_idx - i + 1u >= 2u) {
                    HybridStage st;
                    st.kind = StageKind::FusedColor;
                    for (size_t k = i; k <= end_idx; ++k) {
                        st.node_ids.push_back(order[k]);
                        if (k < end_idx) fused_interior_nodes.insert(order[k]);
                    }
                    st.tail_id = order[end_idx];
                    st.halo_margin = node_halo_margin[st.tail_id];
                    st.fused_color_ops = std::move(ops);
                    get_binding(id, "image", st.in_image_ref);
                    if (has_first_mask) {
                        st.in_mask_ref = first_mask;
                    }
                    st.output_ports = {"image"};
                    node_to_stage[st.tail_id] = stages.size();
                    stages.push_back(std::move(st));
                    i = end_idx;
                    continue;
                }
            }
        }

        // Single-node spatial stage.
        HybridStage st;
        st.node_ids = {id};
        st.tail_id = id;
        st.halo_margin = node_halo_margin[id];
        st.is_composite = node->is_composite_node();

        const bool has_lh = has_port_bound(id, "low") && has_port_bound(id, "high");
        const float scale = opts.resolution_scale > 0.0f ? opts.resolution_scale : 1.0f;

        if (!node->is_enabled()) {
            st.kind = StageKind::Bypass;
            if (has_lh) {
                get_binding(id, "low", st.in_low_ref);
                get_binding(id, "high", st.in_high_ref);
                st.output_ports = {"low", "high"};
            } else {
                get_binding(id, "image", st.in_image_ref);
                st.output_ports = {"image"};
            }
        } else if (dynamic_cast<const FrequencySplitNode*>(node.get()) != nullptr) {
            st.kind = StageKind::FrequencySplit;
            const float sigma = std::max(0.0f, get_param_float(node->params(), "sigma", 4.0f)) * scale;
            const int32_t base_r = get_param_int(node->params(), "radius", 0);
            const int32_t scaled_r =
                base_r > 0
                    ? std::max<int32_t>(1, static_cast<int32_t>(std::lround(static_cast<float>(base_r) * scale)))
                    : 0;
            st.split_params.sigma = sigma;
            st.split_params.radius = std::min<int32_t>(48, resolve_gaussian_radius(sigma, scaled_r));
            get_binding(id, "image", st.in_image_ref);
            st.output_ports = {"low", "high"};
        } else if (dynamic_cast<const SkinSmoothingNode*>(node.get()) != nullptr) {
            st.smooth_params.strength = get_param_float(node->params(), "strength", 0.6f);
            st.smooth_params.detail_preserve = get_param_float(node->params(), "detail_preserve", 0.65f);
            st.smooth_params.skin_protect = get_param_float(node->params(), "skin_protect", 0.7f);
            st.smooth_params.radius = resolve_bilateral_radius(get_param_int(node->params(), "radius", 2), scale);
            st.smooth_params.range_sigma = get_param_float(node->params(), "range_sigma", 0.08f);
            const float split_sigma = std::max(0.0f, get_param_float(node->params(), "split_sigma", 4.0f)) * scale;
            st.split_params.sigma = split_sigma;
            st.split_params.radius = std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));
            if (has_lh) {
                st.kind = StageKind::SkinSmoothingShared;
                get_binding(id, "low", st.in_low_ref);
                get_binding(id, "high", st.in_high_ref);
                st.output_ports = {"low", "high"};
            } else {
                st.kind = StageKind::SkinSmoothingStandalone;
                get_binding(id, "image", st.in_image_ref);
                st.output_ports = {"image"};
            }
        } else if (const auto* tex = dynamic_cast<const TextureEnhanceNode*>(node.get())) {
            st.tex_params = tex->to_fused_op().texture;
            const float split_sigma = std::max(0.0f, get_param_float(node->params(), "split_sigma", 4.0f)) * scale;
            st.split_params.sigma = split_sigma;
            st.split_params.radius = std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));
            if (has_lh) {
                st.kind = StageKind::TextureEnhanceShared;
                get_binding(id, "low", st.in_low_ref);
                get_binding(id, "high", st.in_high_ref);
                st.output_ports = {"low", "high"};
            } else {
                st.kind = StageKind::TextureEnhanceStandalone;
                get_binding(id, "image", st.in_image_ref);
                st.output_ports = {"image"};
            }
        } else if (const auto* hyd = dynamic_cast<const HydrationNode*>(node.get())) {
            st.hyd_params = hyd->to_fused_op().hydration;
            const float split_sigma = std::max(0.0f, get_param_float(node->params(), "split_sigma", 4.0f)) * scale;
            st.split_params.sigma = split_sigma;
            st.split_params.radius = std::min<int32_t>(48, resolve_gaussian_radius(split_sigma, 0));
            if (has_lh) {
                st.kind = StageKind::HydrationShared;
                get_binding(id, "low", st.in_low_ref);
                get_binding(id, "high", st.in_high_ref);
                st.output_ports = {"low", "high"};
            } else {
                st.kind = StageKind::HydrationStandalone;
                get_binding(id, "image", st.in_image_ref);
                st.output_ports = {"image"};
            }
        } else if (const auto* merge = dynamic_cast<const FrequencyMergeNode*>(node.get())) {
            st.kind = StageKind::FrequencyMerge;
            st.merge_params = merge->to_merge_params();
            get_binding(id, "low", st.in_low_ref);
            get_binding(id, "high", st.in_high_ref);
            st.output_ports = {"image"};
        } else if (extract_color_op(node.get(), st.color_op)) {
            st.kind = StageKind::ColorOp;
            get_binding(id, "image", st.in_image_ref);
            get_binding(id, "mask", st.in_mask_ref);
            st.output_ports = {"image"};
        } else if (const auto* warp = dynamic_cast<const GeometryWarpBase*>(node.get())) {
            st.kind = StageKind::GeometryWarp;
            get_binding(id, "image", st.in_image_ref);
            PortraitLandmarks lm;
            if (warp->has_explicit_landmarks()) {
                lm = warp->explicit_landmarks();
            } else {
                PortRef lm_ref;
                bool decoded_ok = false;
                if (get_binding(id, "landmarks", lm_ref)) {
                    auto lc_it = graph.cache_.find(lm_ref.node);
                    if (lc_it != graph.cache_.end() && lc_it->second.valid) {
                        auto lo_it = lc_it->second.outputs.find(lm_ref.port);
                        if (lo_it != lc_it->second.outputs.end() && lo_it->second) {
                            if (lo_it->second->sync_state() == SyncState::DeviceOnly) {
                                gpu_backend->ensure_host(*lo_it->second);
                            }
                            lm = decode_landmarks_buffer(*lo_it->second);
                            decoded_ok = lm.valid;
                        }
                    }
                }
                if (!decoded_ok) {
                    lm = generate_synthetic_landmarks(std::max<int32_t>(1, img_w), std::max<int32_t>(1, img_h));
                }
            }
            st.warp_params.control_points = warp->build_control_points(lm);
            st.output_ports = {"image"};
        }

        node_to_stage[id] = stages.size();
        stages.push_back(std::move(st));
    }

    // Allocate unified host output buffer & per-stage persistent buffers, and pre-resolve input pointers.
    ImagePtr unified_host_out = host_pool.acquire(img_w, img_h, 4, true);
    std::vector<const ImageBuffer*> gpu_external_inputs;
    std::unordered_set<const ImageBuffer*> gpu_external_seen;

    auto resolve_external_cpu = [&](const PortRef& ref) -> const ImageBuffer* {
        if (!ref.valid()) return nullptr;
        auto s_it = node_to_stage.find(ref.node);
        if (s_it != node_to_stage.end()) {
            const HybridStage& up = stages[s_it->second];
            if (ref.port == "low") return up.cpu_out_low.get();
            if (ref.port == "high") return up.cpu_out_high.get();
            return up.cpu_out_image.get();
        }
        auto c_it = graph.cache_.find(ref.node);
        if (c_it == graph.cache_.end() || !c_it->second.valid) return nullptr;
        auto co = c_it->second.cpu_outputs.find(ref.port);
        if (co != c_it->second.cpu_outputs.end() && co->second) return co->second.get();
        auto o = c_it->second.outputs.find(ref.port);
        return (o != c_it->second.outputs.end() && o->second) ? o->second.get() : nullptr;
    };

    auto resolve_external_gpu = [&](const PortRef& ref) -> const ImageBuffer* {
        if (!ref.valid()) return nullptr;
        auto s_it = node_to_stage.find(ref.node);
        if (s_it != node_to_stage.end()) {
            const HybridStage& up = stages[s_it->second];
            if (ref.port == "low") return up.gpu_out_low.get();
            if (ref.port == "high") return up.gpu_out_high.get();
            return up.gpu_out_image.get();
        }
        auto c_it = graph.cache_.find(ref.node);
        if (c_it == graph.cache_.end() || !c_it->second.valid) return nullptr;
        const ImageBuffer* ptr = nullptr;
        auto go = c_it->second.gpu_outputs.find(ref.port);
        if (go != c_it->second.gpu_outputs.end() && go->second) {
            ptr = go->second.get();
        } else {
            auto o = c_it->second.outputs.find(ref.port);
            if (o != c_it->second.outputs.end() && o->second) {
                ptr = o->second.get();
            }
        }
        if (ptr && gpu_external_seen.insert(ptr).second) {
            gpu_external_inputs.push_back(ptr);
        }
        return ptr;
    };

    // Check if stage buffer footprint would pressure dedicated VRAM; if so, enable stage-buffer
    // ping-pong aliasing (keeping full per-node intermediate caching when VRAM fits comfortably).
    const uint64_t frame_bytes =
        static_cast<uint64_t>(std::max<int32_t>(1, img_w)) *
        static_cast<uint64_t>(std::max<int32_t>(1, img_h)) * 4ULL * sizeof(float);
    uint64_t total_stage_gpu_ports = 0;
    for (const HybridStage& st : stages) {
        if (st.kind != StageKind::Bypass) {
            total_stage_gpu_ports += static_cast<uint64_t>(st.output_ports.size());
        }
    }
    const uint64_t gpu_vram_budget = gpu_backend->device_memory_budget_bytes();
    const bool compact_stage_buffers =
        (gpu_vram_budget > 0 &&
         stages.size() >= 3u &&
         total_stage_gpu_ports * frame_bytes > (gpu_vram_budget * 45ULL / 100ULL));

    // Compute per-stage last consumer index for safe ping-pong slot recycling.
    std::vector<size_t> stage_last_use(stages.size(), 0u);
    if (compact_stage_buffers) {
        for (size_t s = 0; s < stages.size(); ++s) {
            stage_last_use[s] = (stages[s].tail_id == output_node) ? stages.size() : s;
        }
        auto note_stage_ref = [&](const PortRef& ref, size_t consumer_idx) {
            if (!ref.valid()) return;
            auto it = node_to_stage.find(ref.node);
            if (it != node_to_stage.end()) {
                stage_last_use[it->second] = std::max(stage_last_use[it->second], consumer_idx);
            }
        };
        for (size_t s = 0; s < stages.size(); ++s) {
            note_stage_ref(stages[s].in_image_ref, s);
            note_stage_ref(stages[s].in_low_ref, s);
            note_stage_ref(stages[s].in_high_ref, s);
            note_stage_ref(stages[s].in_mask_ref, s);
        }
        // Propagate lifetimes backward through Bypass stages so forwarded inputs stay live.
        for (size_t s = stages.size(); s-- > 0;) {
            if (stages[s].kind != StageKind::Bypass) continue;
            auto propagate_bypass = [&](const PortRef& ref) {
                if (!ref.valid()) return;
                auto it = node_to_stage.find(ref.node);
                if (it != node_to_stage.end()) {
                    stage_last_use[it->second] =
                        std::max(stage_last_use[it->second], stage_last_use[s]);
                }
            };
            propagate_bypass(stages[s].in_image_ref);
            propagate_bypass(stages[s].in_low_ref);
            propagate_bypass(stages[s].in_high_ref);
        }
    }

    std::vector<ImagePtr> free_cpu_stage_bufs;
    std::vector<ImagePtr> free_gpu_stage_bufs;
    auto acquire_stage_cpu = [&]() -> ImagePtr {
        if (compact_stage_buffers && !free_cpu_stage_bufs.empty()) {
            ImagePtr b = std::move(free_cpu_stage_bufs.back());
            free_cpu_stage_bufs.pop_back();
            return b;
        }
        return cpu_backend.create_buffer(img_w, img_h, host_pool, false);
    };
    auto acquire_stage_gpu = [&]() -> ImagePtr {
        if (compact_stage_buffers && !free_gpu_stage_bufs.empty()) {
            ImagePtr b = std::move(free_gpu_stage_bufs.back());
            free_gpu_stage_bufs.pop_back();
            return b;
        }
        return gpu_backend->create_buffer(img_w, img_h, host_pool, true);
    };

    for (size_t s = 0; s < stages.size(); ++s) {
        HybridStage& st = stages[s];
        // Clear stale cache entries for nodes executed in this stage.
        for (NodeId nid : st.node_ids) {
            auto c_it = graph.cache_.find(nid);
            if (c_it != graph.cache_.end()) {
                c_it->second.reset();
            }
        }

        st.cpu_in_image = resolve_external_cpu(st.in_image_ref);
        st.cpu_in_low = resolve_external_cpu(st.in_low_ref);
        st.cpu_in_high = resolve_external_cpu(st.in_high_ref);
        st.cpu_in_mask = resolve_external_cpu(st.in_mask_ref);

        st.gpu_in_image = resolve_external_gpu(st.in_image_ref);
        st.gpu_in_low = resolve_external_gpu(st.in_low_ref);
        st.gpu_in_high = resolve_external_gpu(st.in_high_ref);
        st.gpu_in_mask = resolve_external_gpu(st.in_mask_ref);

        const bool is_final_stage = (st.tail_id == output_node);
        for (const std::string& port : st.output_ports) {
            if (port == "image") {
                st.cpu_out_image =
                    (is_final_stage && output_port == "image")
                        ? unified_host_out
                        : acquire_stage_cpu();
                st.gpu_out_image = acquire_stage_gpu();
            } else if (port == "low") {
                st.cpu_out_low =
                    (is_final_stage && output_port == "low")
                        ? unified_host_out
                        : acquire_stage_cpu();
                st.gpu_out_low = acquire_stage_gpu();
            } else if (port == "high") {
                st.cpu_out_high =
                    (is_final_stage && output_port == "high")
                        ? unified_host_out
                        : acquire_stage_cpu();
                st.gpu_out_high = acquire_stage_gpu();
            }
        }

        // Return upstream stage slots whose last consumer was this stage `s` for reuse by `s + 1`.
        if (compact_stage_buffers) {
            for (size_t u = 0; u < s; ++u) {
                if (stages[u].kind == StageKind::Bypass || stage_last_use[u] != s) {
                    continue;
                }
                if (stages[u].cpu_out_image && stages[u].cpu_out_image != unified_host_out) {
                    free_cpu_stage_bufs.push_back(stages[u].cpu_out_image);
                }
                if (stages[u].cpu_out_low && stages[u].cpu_out_low != unified_host_out) {
                    free_cpu_stage_bufs.push_back(stages[u].cpu_out_low);
                }
                if (stages[u].cpu_out_high && stages[u].cpu_out_high != unified_host_out) {
                    free_cpu_stage_bufs.push_back(stages[u].cpu_out_high);
                }
                if (stages[u].gpu_out_image) free_gpu_stage_bufs.push_back(stages[u].gpu_out_image);
                if (stages[u].gpu_out_low) free_gpu_stage_bufs.push_back(stages[u].gpu_out_low);
                if (stages[u].gpu_out_high) free_gpu_stage_bufs.push_back(stages[u].gpu_out_high);
            }
        }
    }

    // 8. Concurrent CPU + GPU dynamic work-queue execution!
    const size_t total_tiles = tiles.size();
    const int32_t cols = std::max<int32_t>(
        1, (target_roi.width + opts.tile_size - 1) / std::max<int32_t>(1, opts.tile_size));

    const bool seed_cpu_first = (opts.hybrid_min_benefit_ms < 0.0f && total_tiles >= 2u);
    std::atomic<size_t> next_tile{seed_cpu_first ? 1u : 0u};
    std::atomic<size_t> work_queue_pops{0};
    std::atomic<bool> abort_flag{false};
    std::atomic<bool> gpu_h2d_done{false};
    std::atomic<double> gpu_ema_ms_per_tile{std::max(0.02, pred.predicted_gpu_tile_ms)};
    const double init_gpu_h2d_ms = pred.predicted_gpu_h2d_ms;
    const double init_cpu_tile_ms = std::max(0.05, pred.predicted_cpu_tile_ms);

    const auto workers_t0 = std::chrono::steady_clock::now();

    std::vector<std::vector<Rect>> cpu_stage_rects(stages.size());
    std::vector<std::vector<Rect>> gpu_stage_rects(stages.size());
    std::vector<Rect> cpu_output_rects;
    std::vector<Rect> gpu_output_rects;
    uint32_t cpu_tiles_done = 0;
    uint32_t gpu_tiles_done = 0;
    double cpu_worker_ms = 0.0;
    double gpu_worker_ms = 0.0;
    double cpu_tile_sum_ms = 0.0;
    double gpu_batch_compute_sum_ms = 0.0;
    std::exception_ptr cpu_exception;
    std::exception_ptr gpu_exception;

    // CPU sub-tile size: 32px splits a 256x256 tile into 64 sub-tiles so all CPU ThreadPool cores stay busy.
    const int32_t cpu_subtile_size = 32;

    std::thread cpu_thread([&]() {
        try {
            const auto ct0 = std::chrono::steady_clock::now();
            double cpu_ema_tile_ms = init_cpu_tile_ms;
            uint32_t local_tiles = 0;

            auto run_cpu_tile = [&](size_t tile_idx) {
                work_queue_pops.fetch_add(1u, std::memory_order_relaxed);
                const Rect& out_rect = tiles[tile_idx].output_rect;
                const auto tt0 = std::chrono::steady_clock::now();

                for (size_t s = 0; s < stages.size(); ++s) {
                    const Rect stage_rect = out_rect.expanded(stages[s].halo_margin, img_w, img_h);
                    execute_stage_on_worker(stages[s], cpu_backend, host_pool, cpu_subtile_size, stage_rect, true);
                    cpu_stage_rects[s].push_back(stage_rect);
                }
                cpu_output_rects.push_back(out_rect);

                const auto tt1 = std::chrono::steady_clock::now();
                const double tile_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
                cpu_tile_sum_ms += tile_ms;
                cpu_ema_tile_ms = (local_tiles == 0) ? tile_ms : (0.70 * cpu_ema_tile_ms + 0.30 * tile_ms);
                ++local_tiles;
            };

            if (seed_cpu_first && !abort_flag.load(std::memory_order_relaxed)) {
                run_cpu_tile(0u);
            }

            while (!abort_flag.load(std::memory_order_relaxed)) {
                size_t cur = next_tile.load(std::memory_order_acquire);
                bool claimed = false;

                while (cur < total_tiles) {
                    const size_t rem = total_tiles - cur;
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - workers_t0).count();
                    const double gpu_rate_ms = gpu_ema_ms_per_tile.load(std::memory_order_relaxed);
                    double gpu_rem_ms = static_cast<double>(rem) * gpu_rate_ms;
                    if (!gpu_h2d_done.load(std::memory_order_relaxed)) {
                        gpu_rem_ms += std::max(0.0, init_gpu_h2d_ms - elapsed_ms);
                    }

                    // Straggler Tail-Guard: avoid pulling a slow CPU tile when GPU can finish sooner.
                    const bool allow_forced_first =
                        (opts.hybrid_min_benefit_ms < 0.0f && local_tiles == 0 && rem >= 2);
                    if (!allow_forced_first && cpu_ema_tile_ms > gpu_rem_ms) {
                        break;
                    }

                    if (next_tile.compare_exchange_weak(cur, cur + 1u, std::memory_order_acq_rel)) {
                        claimed = true;
                        break;
                    }
                }

                if (!claimed) {
                    break;
                }

                run_cpu_tile(cur);
            }

            cpu_tiles_done = local_tiles;
            const auto ct1 = std::chrono::steady_clock::now();
            cpu_worker_ms = std::chrono::duration<double, std::milli>(ct1 - ct0).count();
        } catch (...) {
            abort_flag.store(true, std::memory_order_relaxed);
            cpu_exception = std::current_exception();
        }
    });

    // GPU worker runs on caller thread: uploads external host inputs inside GPU worker so CPU starts at t=0.
    size_t final_stage_idx = stages.size();
    ImagePtr gpu_final_buf_ptr;
    try {
        const auto gt0 = std::chrono::steady_clock::now();

        for (const ImageBuffer* ext_buf : gpu_external_inputs) {
            if (abort_flag.load(std::memory_order_relaxed)) break;
            if (ext_buf != nullptr) {
                const auto dh = ext_buf->device_handle();
                if (ext_buf->sync_state() == SyncState::HostOnly || !dh || dh->backend() != gpu_backend->type()) {
                    gpu_backend->ensure_device(*ext_buf);
                }
            }
        }
        gpu_h2d_done.store(true, std::memory_order_release);

        for (size_t s = 0; s < stages.size(); ++s) {
            if (stages[s].tail_id == output_node) {
                final_stage_idx = s;
                break;
            }
        }
        if (final_stage_idx < stages.size()) {
            const HybridStage& fs = stages[final_stage_idx];
            if (output_port == "low") gpu_final_buf_ptr = fs.gpu_out_low;
            else if (output_port == "high") gpu_final_buf_ptr = fs.gpu_out_high;
            else gpu_final_buf_ptr = fs.gpu_out_image;
        }

        uint32_t local_gpu_tiles = 0;
        size_t batch_count = 0;
        size_t tiles_since_sync = 0;
        const size_t sync_stride = std::max<size_t>(1u, total_tiles / 4u);
        gpu_output_rects.reserve(64);
        auto sync_t_prev = std::chrono::steady_clock::now();

        while (!abort_flag.load(std::memory_order_relaxed)) {
            size_t cur = next_tile.load(std::memory_order_acquire);
            size_t take = 0;

            while (cur < total_tiles) {
                const size_t rem = total_tiles - cur;
                const size_t row_idx = cur / static_cast<size_t>(cols);
                const size_t row_end = std::min(total_tiles, (row_idx + 1u) * static_cast<size_t>(cols));
                const size_t same_row_avail = row_end - cur;

                // Pull contiguous same-row batches (full rows when deep, shrinking to 1 near queue end).
                size_t target_batch = 1u;
                if (rem > static_cast<size_t>(cols) * 2u) {
                    target_batch = static_cast<size_t>(cols);
                } else if (rem > 12u) {
                    target_batch = std::max<size_t>(4u, static_cast<size_t>(cols) / 2u);
                } else if (rem > 4u) {
                    target_batch = 2u;
                } else {
                    target_batch = 1u;
                }

                take = std::min({target_batch, same_row_avail, rem});
                if (next_tile.compare_exchange_weak(cur, cur + take, std::memory_order_acq_rel)) {
                    break;
                }
                take = 0;
            }

            if (take == 0) {
                break;
            }

            work_queue_pops.fetch_add(1u, std::memory_order_relaxed);
            const Rect& first_r = tiles[cur].output_rect;
            const Rect& last_r = tiles[cur + take - 1u].output_rect;
            const Rect batch_rect{
                first_r.x,
                first_r.y,
                last_r.right() - first_r.x,
                first_r.height
            };

            for (size_t s = 0; s < stages.size(); ++s) {
                const Rect stage_rect = batch_rect.expanded(stages[s].halo_margin, img_w, img_h);
                execute_stage_on_worker(stages[s], *gpu_backend, host_pool, 0, stage_rect, false);
                gpu_stage_rects[s].push_back(stage_rect);
            }
            gpu_output_rects.push_back(batch_rect);

            local_gpu_tiles += static_cast<uint32_t>(take);
            tiles_since_sync += take;
            ++batch_count;

            const size_t rem_after = total_tiles - next_tile.load(std::memory_order_relaxed);
            if (tiles_since_sync >= sync_stride || rem_after <= 4u) {
                gpu_backend->synchronize();
                const auto sync_t_now = std::chrono::steady_clock::now();
                const double chunk_ms = std::chrono::duration<double, std::milli>(sync_t_now - sync_t_prev).count();
                gpu_batch_compute_sum_ms += chunk_ms;
                const double per_tile =
                    chunk_ms / static_cast<double>(std::max<size_t>(1u, tiles_since_sync));
                const double prev_ema = gpu_ema_ms_per_tile.load(std::memory_order_relaxed);
                const double updated_ema =
                    (batch_count <= 1u) ? per_tile : (0.65 * prev_ema + 0.35 * per_tile);
                gpu_ema_ms_per_tile.store(std::max(0.01, updated_ema), std::memory_order_relaxed);
                tiles_since_sync = 0;
                sync_t_prev = sync_t_now;
            }
        }

        gpu_tiles_done = local_gpu_tiles;
        gpu_backend->synchronize();
        if (tiles_since_sync > 0) {
            const auto sync_t_now = std::chrono::steady_clock::now();
            gpu_batch_compute_sum_ms +=
                std::chrono::duration<double, std::milli>(sync_t_now - sync_t_prev).count();
        }

        // Read back GPU results ONCE after GPU compute finishes (into gpu_final_buf_ptr's pooled host backing).
        if (gpu_final_buf_ptr != nullptr && !gpu_output_rects.empty()) {
            if (!gpu_final_buf_ptr->has_host_memory()) {
                host_pool.ensure_host_backing(*gpu_final_buf_ptr);
            }
            const std::vector<Rect> coalesced = coalesce_2d_rects(gpu_output_rects);
            uint64_t gpu_px = 0;
            for (const Rect& r : coalesced) {
                gpu_px += static_cast<uint64_t>(r.width) * static_cast<uint64_t>(r.height);
            }
            const uint64_t total_px =
                static_cast<uint64_t>(gpu_final_buf_ptr->width()) *
                static_cast<uint64_t>(gpu_final_buf_ptr->height());
            if (total_px > 0 && gpu_px * 100u >= total_px * 55u) {
                gpu_backend->ensure_host(*gpu_final_buf_ptr);
            } else {
                for (const Rect& r : coalesced) {
                    gpu_backend->ensure_host_region(*gpu_final_buf_ptr, r);
                }
            }
        }

        const auto gt1 = std::chrono::steady_clock::now();
        gpu_worker_ms = std::chrono::duration<double, std::milli>(gt1 - gt0).count();
    } catch (...) {
        abort_flag.store(true, std::memory_order_relaxed);
        gpu_exception = std::current_exception();
    }

    cpu_thread.join();

    if (cpu_exception) {
        std::rethrow_exception(cpu_exception);
    }
    if (gpu_exception) {
        std::rethrow_exception(gpu_exception);
    }

    // Merge CPU & GPU output tiles by copying the smaller side's tiles into the larger side's buffer.
    if (gpu_final_buf_ptr != nullptr && !gpu_output_rects.empty()) {
        if (cpu_tiles_done == 0) {
            unified_host_out = gpu_final_buf_ptr;
        } else if (gpu_tiles_done >= cpu_tiles_done) {
            const std::vector<Rect> cpu_coalesced = coalesce_2d_rects(cpu_output_rects);
            for (const Rect& r : cpu_coalesced) {
                copy_rect_rgba32f(*unified_host_out, *gpu_final_buf_ptr, r);
            }
            unified_host_out = gpu_final_buf_ptr;
            // Release unified_host_out into CacheEntry slot so cpu_out_* points to the merged buffer.
            if (final_stage_idx < stages.size()) {
                if (output_port == "low") stages[final_stage_idx].cpu_out_low = unified_host_out;
                else if (output_port == "high") stages[final_stage_idx].cpu_out_high = unified_host_out;
                else stages[final_stage_idx].cpu_out_image = unified_host_out;
            }
        } else {
            const std::vector<Rect> gpu_coalesced = coalesce_2d_rects(gpu_output_rects);
            for (const Rect& r : gpu_coalesced) {
                copy_rect_rgba32f(*gpu_final_buf_ptr, *unified_host_out, r);
            }
        }
    }

    if (cpu_tiles_done > 0 || !gpu_final_buf_ptr) {
        unified_host_out->mark_host_modified();
    }

    // 9. Commit node execution counts, CacheEntry dual-residency records, and runtime EMA calibration.
    const PhaseTimingStats gpu_end_bt = gpu_backend->timing_stats();
    const double h2d_ms = std::max(0.0, gpu_end_bt.h2d_ms - gpu_start_bt.h2d_ms);
    const double d2h_ms = std::max(0.0, gpu_end_bt.d2h_ms - gpu_start_bt.d2h_ms);
    const double sync_wait_ms = std::max(0.0, gpu_end_bt.sync_wait_ms - gpu_start_bt.sync_wait_ms);
    const double worker_wall_ms = std::max(cpu_worker_ms, gpu_worker_ms);
    const double worker_pure_compute_ms = std::max(0.0, worker_wall_ms - h2d_ms - d2h_ms - sync_wait_ms);

    uint32_t active_stages = 0;
    uint32_t composite_stages = 0;
    for (const HybridStage& st : stages) {
        if (st.kind != StageKind::Bypass) {
            ++active_stages;
            if (st.is_composite) ++composite_stages;
        }
    }
    const double comp_frac =
        (active_stages > 0 && composite_stages > 0)
            ? static_cast<double>(composite_stages) / static_cast<double>(active_stages)
            : 0.0;
    stats.phases.composite_ms = worker_pure_compute_ms * comp_frac;
    stats.phases.compute_ms = pre_run_compute_ms + worker_pure_compute_ms * (1.0 - comp_frac);

    const double per_stage_ms =
        active_stages > 0 ? (worker_wall_ms / static_cast<double>(active_stages)) : 0.0;

    for (size_t s = 0; s < stages.size(); ++s) {
        HybridStage& st = stages[s];
        if (st.kind == StageKind::Bypass) {
            for (NodeId nid : st.node_ids) {
                ++stats.nodes_bypassed;
                stats.node_ms[nid] = 0.0;
                graph.dirty_nodes_.erase(nid);
            }
        } else {
            const bool is_fused = (st.node_ids.size() >= 2u);
            if (is_fused) {
                ++stats.fused_passes;
                stats.nodes_fused += static_cast<uint32_t>(st.node_ids.size());
            }
            for (NodeId nid : st.node_ids) {
                graph.nodes_.at(nid)->increment_execution_count();
                ++stats.nodes_executed;
                stats.executed_nodes.push_back(nid);
                stats.node_ms[nid] = (nid == st.tail_id) ? per_stage_ms : 0.0;
                graph.dirty_nodes_.erase(nid);
            }
        }

        if (compact_stage_buffers && st.tail_id != output_node) {
            // Aliased ping-pong intermediate buffers are not retained as standalone caches.
            graph.cache_[st.tail_id].reset();
            continue;
        }

        ComputeGraph::CacheEntry entry;
        entry.valid = true;
        entry.is_hybrid = true;
        entry.backend_type = BackendType::CPU;
        entry.hybrid_gpu_backend_type = gpu_backend->type();
        entry.resolution_scale = opts.resolution_scale;
        entry.roi = node_roi[st.tail_id];
        entry.cpu_rects = std::move(cpu_stage_rects[s]);
        entry.gpu_rects = std::move(gpu_stage_rects[s]);

        if (st.cpu_out_image) entry.cpu_outputs["image"] = st.cpu_out_image;
        if (st.cpu_out_low) entry.cpu_outputs["low"] = st.cpu_out_low;
        if (st.cpu_out_high) entry.cpu_outputs["high"] = st.cpu_out_high;

        if (st.gpu_out_image) entry.gpu_outputs["image"] = st.gpu_out_image;
        if (st.gpu_out_low) entry.gpu_outputs["low"] = st.gpu_out_low;
        if (st.gpu_out_high) entry.gpu_outputs["high"] = st.gpu_out_high;

        if (st.tail_id == output_node) {
            entry.outputs[output_port] = unified_host_out;
            entry.host_valid_roi = target_roi;
            if (cpu_tiles_done == 0) {
                entry.gpu_valid_roi = target_roi;
            }
        }
        graph.cache_[st.tail_id] = std::move(entry);
    }

    // Under VRAM pressure, drop large FaceAnalysis GPU mask handles (keeping host masks intact).
    if (compact_stage_buffers) {
        for (NodeId id : order) {
            auto node_it = graph.nodes_.find(id);
            auto c_it = graph.cache_.find(id);
            if (node_it == graph.nodes_.end() || c_it == graph.cache_.end() || !c_it->second.valid) {
                continue;
            }
            if (dynamic_cast<const FaceAnalysisNode*>(node_it->second.get()) == nullptr) {
                continue;
            }
            for (const auto& kv : c_it->second.outputs) {
                if (kv.first == "landmarks" || !kv.second) continue;
                if (kv.second->has_host_memory() && kv.second->device_handle() != nullptr &&
                    kv.second->byte_size() >= (64ULL * 1024ULL * 1024ULL)) {
                    kv.second->set_device_handle(nullptr);
                    kv.second->mark_host_modified();
                }
            }
        }
    }

    // Calibrate HybridCostModel with observed CPU tiles, GPU batches, and PCIe transfers.
    const double full_mp =
        (static_cast<double>(target_roi.width) * static_cast<double>(target_roi.height)) / 1e6;
    if (total_tiles > 0 && full_mp > 0.0) {
        const double avg_tile_mp = full_mp / static_cast<double>(total_tiles);
        if (cpu_tiles_done > 0) {
            const double cpu_mp = avg_tile_mp * static_cast<double>(cpu_tiles_done);
            const double base_cpu = graph.cost_model_.baseline_compute_ms(BackendType::CPU, est, cpu_mp);
            graph.cost_model_.observe_tile_rate(BackendType::CPU, cpu_mp, base_cpu, cpu_tile_sum_ms);
        }
        if (gpu_tiles_done > 0) {
            const double gpu_mp = avg_tile_mp * static_cast<double>(gpu_tiles_done);
            const double base_gpu = graph.cost_model_.baseline_compute_ms(gpu_backend->type(), est, gpu_mp);
            const double h2d_mb = static_cast<double>(est.h2d_bytes) / (1024.0 * 1024.0);
            const double d2h_mb = gpu_mp * (16.0 * 1e6 / (1024.0 * 1024.0));
            graph.cost_model_.observe_execution(
                gpu_backend->type(), gpu_mp, gpu_batch_compute_sum_ms, base_gpu,
                h2d_mb, h2d_ms, d2h_mb, d2h_ms);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    stats.phases.h2d_ms = h2d_ms;
    stats.phases.d2h_ms = d2h_ms;
    stats.phases.sync_wait_ms = sync_wait_ms;
    stats.phases.gpu_kernel_ms = std::max(0.0, gpu_end_bt.gpu_kernel_ms - gpu_start_bt.gpu_kernel_ms);
    stats.phases.has_gpu_kernel_timing = gpu_end_bt.has_gpu_kernel_timing;
    const double accounted = stats.phases.h2d_ms + stats.phases.compute_ms +
                             stats.phases.composite_ms + stats.phases.d2h_ms +
                             stats.phases.sync_wait_ms;
    stats.phases.graph_overhead_ms = std::max(0.0, stats.total_ms - accounted);
    stats.host_memory = host_pool.stats();
    stats.device_memory = gpu_backend->device_memory_stats();
    stats.transfers = gpu_backend->transfer_stats();

    stats.hybrid.requested_mode = ExecutionMode::Hybrid;
    stats.hybrid.effective_mode = ExecutionMode::Hybrid;
    stats.hybrid.used_fallback = false;
    stats.hybrid.fallback_reason.clear();
    stats.hybrid.total_tiles = static_cast<uint32_t>(total_tiles);
    stats.hybrid.cpu_tiles = cpu_tiles_done;
    stats.hybrid.gpu_tiles = gpu_tiles_done;
    stats.hybrid.work_queue_pops = static_cast<uint32_t>(work_queue_pops.load(std::memory_order_relaxed));
    stats.hybrid.predicted_single_ms = pred.predicted_single_ms;
    stats.hybrid.predicted_hybrid_ms = pred.predicted_hybrid_ms;
    stats.hybrid.predicted_benefit_ms = pred.predicted_benefit_ms;
    stats.hybrid.threshold_ms = pred.threshold_ms;
    stats.hybrid.cpu_worker_ms = cpu_worker_ms;
    stats.hybrid.gpu_worker_ms = gpu_worker_ms;
    stats.hybrid.coord_sync_ms = boundary_sync_ms;

    if (out_stats != nullptr) {
        *out_stats = std::move(stats);
    }
    return unified_host_out;
}

}  // namespace portraitflow
