#include "portraitflow/backend.hpp"

#include <memory>
#include <stdexcept>

namespace portraitflow {

std::unique_ptr<ComputeBackend> create_backend(BackendType type, uint32_t cpu_threads) {
    switch (type) {
        case BackendType::CPU:
            return create_cpu_backend(cpu_threads);
        case BackendType::OpenCL:
            return create_opencl_backend();
        case BackendType::Vulkan:
            return create_vulkan_backend();
    }
    throw std::invalid_argument("Unsupported ComputeBackend type");
}

}  // namespace portraitflow
