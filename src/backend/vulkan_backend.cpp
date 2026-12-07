#include "portraitflow/backend.hpp"

#include <memory>
#include <stdexcept>
#include <string>

namespace portraitflow {
namespace {

constexpr const char* kVulkanUnavailableReason =
    "Vulkan Compute backend is unavailable: Vulkan SDK headers (vulkan/vulkan.h) and "
    "SPIR-V shader compiler (glslc) are not installed in this build environment.";

class VulkanBackendStub final : public ComputeBackend {
public:
    BackendType type() const override { return BackendType::Vulkan; }
    std::string name() const override { return "Vulkan"; }
    std::string device_info() const override {
        return "Unavailable (missing Vulkan SDK headers / glslc)";
    }
    bool is_available() const override { return false; }
    std::string unavailability_reason() const override { return kVulkanUnavailableReason; }

    ImagePtr create_buffer(int32_t, int32_t, HostBufferPool&, bool) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    void ensure_device(const ImageBuffer&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    void ensure_host(const ImageBuffer&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    MemoryStats device_memory_stats() const override { return MemoryStats{}; }
    TransferStats transfer_stats() const override { return TransferStats{}; }
    void reset_stats() override {}
    void clear_pool() override {}
    void synchronize() override {}

    void frequency_split(const ImageBuffer&,
                         ImageBuffer&,
                         ImageBuffer&,
                         const FrequencySplitParams&,
                         int32_t,
                         const Rect&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    void skin_smoothing(const ImageBuffer&,
                        const ImageBuffer&,
                        ImageBuffer&,
                        ImageBuffer&,
                        const SkinSmoothingParams&,
                        int32_t,
                        const Rect&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    void texture_enhance(const ImageBuffer&,
                         const ImageBuffer&,
                         ImageBuffer&,
                         ImageBuffer&,
                         const TextureEnhanceParams&,
                         int32_t,
                         const Rect&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    void hydration(const ImageBuffer&,
                   const ImageBuffer&,
                   ImageBuffer&,
                   ImageBuffer&,
                   const HydrationParams&,
                   int32_t,
                   const Rect&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }

    void frequency_merge(const ImageBuffer&,
                         const ImageBuffer&,
                         ImageBuffer&,
                         const FrequencyMergeParams&,
                         int32_t,
                         const Rect&) override {
        throw std::runtime_error(kVulkanUnavailableReason);
    }
};

}  // namespace

std::unique_ptr<ComputeBackend> create_vulkan_backend() {
    return std::make_unique<VulkanBackendStub>();
}

}  // namespace portraitflow
