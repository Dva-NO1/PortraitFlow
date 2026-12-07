#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES 1
#endif
#include <vulkan/vulkan.h>

#include <cstring>
#include <string>

namespace portraitflow {
namespace vk {

inline const char* vk_result_name(VkResult res) {
    switch (res) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_EVENT_SET: return "VK_EVENT_SET";
        case VK_EVENT_RESET: return "VK_EVENT_RESET";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        default: return "VK_ERROR_OTHER";
    }
}

class VulkanLoader {
public:
    VulkanLoader() = default;
    ~VulkanLoader() { unload(); }

    VulkanLoader(const VulkanLoader&) = delete;
    VulkanLoader& operator=(const VulkanLoader&) = delete;

    bool load_global(std::string* error_out = nullptr) {
        if (global_loaded_) return true;

#if defined(_WIN32)
        lib_ = LoadLibraryA("vulkan-1.dll");
        if (!lib_) {
            if (error_out) *error_out = "Failed to dynamically load vulkan-1.dll";
            return false;
        }
#elif defined(__APPLE__)
        const char* candidates[] = {
            "libvulkan.1.dylib",
            "libvulkan.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib"
        };
        for (const char* path : candidates) {
            lib_ = dlopen(path, RTLD_LAZY);
            if (lib_) break;
        }
        if (!lib_) {
            if (error_out) *error_out = "Failed to dynamically load libvulkan.1.dylib / libvulkan.dylib";
            return false;
        }
#else
        lib_ = dlopen("libvulkan.so.1", RTLD_LAZY);
        if (!lib_) {
            lib_ = dlopen("libvulkan.so", RTLD_LAZY);
        }
        if (!lib_) {
            if (error_out) *error_out = "Failed to dynamically load libvulkan.so.1 / libvulkan.so";
            return false;
        }
#endif

        if (!load_raw_symbol("vkGetInstanceProcAddr", vkGetInstanceProcAddr)) {
            if (error_out) *error_out = "Vulkan runtime library is missing vkGetInstanceProcAddr";
            unload();
            return false;
        }

        // Global procs resolved with VK_NULL_HANDLE
        load_instance_proc(VK_NULL_HANDLE, "vkEnumerateInstanceVersion", vkEnumerateInstanceVersion);
        load_instance_proc(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties",
                           vkEnumerateInstanceExtensionProperties);

        if (!load_instance_proc(VK_NULL_HANDLE, "vkCreateInstance", vkCreateInstance)) {
            if (error_out) *error_out = "Vulkan runtime library is missing global vkCreateInstance";
            unload();
            return false;
        }

        global_loaded_ = true;
        return true;
    }

    bool load_instance_procs(VkInstance instance, std::string* error_out = nullptr) {
        if (!global_loaded_ || instance == VK_NULL_HANDLE) {
            if (error_out) *error_out = "Invalid state or VkInstance for load_instance_procs";
            return false;
        }
        instance_ = instance;

        bool ok = true;
        ok = require_instance_proc(instance, "vkDestroyInstance", vkDestroyInstance, error_out) && ok;
        ok = require_instance_proc(instance, "vkEnumeratePhysicalDevices", vkEnumeratePhysicalDevices, error_out) && ok;
        ok = require_instance_proc(instance, "vkGetPhysicalDeviceProperties", vkGetPhysicalDeviceProperties, error_out) && ok;
        ok = require_instance_proc(instance, "vkGetPhysicalDeviceFeatures", vkGetPhysicalDeviceFeatures, error_out) && ok;
        ok = require_instance_proc(instance, "vkGetPhysicalDeviceMemoryProperties",
                                   vkGetPhysicalDeviceMemoryProperties, error_out) && ok;
        ok = require_instance_proc(instance, "vkGetPhysicalDeviceQueueFamilyProperties",
                                   vkGetPhysicalDeviceQueueFamilyProperties, error_out) && ok;
        load_instance_proc(instance, "vkEnumerateDeviceExtensionProperties", vkEnumerateDeviceExtensionProperties);
        ok = require_instance_proc(instance, "vkCreateDevice", vkCreateDevice, error_out) && ok;
        ok = require_instance_proc(instance, "vkGetDeviceProcAddr", vkGetDeviceProcAddr, error_out) && ok;

        instance_loaded_ = ok;
        return ok;
    }

    bool load_device_procs(VkDevice device, std::string* error_out = nullptr) {
        if (!instance_loaded_ || device == VK_NULL_HANDLE) {
            if (error_out) *error_out = "Invalid state or VkDevice for load_device_procs";
            return false;
        }

        bool ok = true;
        ok = require_device_proc(device, "vkDestroyDevice", vkDestroyDevice, error_out) && ok;
        ok = require_device_proc(device, "vkGetDeviceQueue", vkGetDeviceQueue, error_out) && ok;
        ok = require_device_proc(device, "vkDeviceWaitIdle", vkDeviceWaitIdle, error_out) && ok;
        ok = require_device_proc(device, "vkQueueSubmit", vkQueueSubmit, error_out) && ok;
        ok = require_device_proc(device, "vkQueueWaitIdle", vkQueueWaitIdle, error_out) && ok;

        ok = require_device_proc(device, "vkCreateBuffer", vkCreateBuffer, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyBuffer", vkDestroyBuffer, error_out) && ok;
        ok = require_device_proc(device, "vkGetBufferMemoryRequirements", vkGetBufferMemoryRequirements, error_out) && ok;
        ok = require_device_proc(device, "vkAllocateMemory", vkAllocateMemory, error_out) && ok;
        ok = require_device_proc(device, "vkFreeMemory", vkFreeMemory, error_out) && ok;
        ok = require_device_proc(device, "vkBindBufferMemory", vkBindBufferMemory, error_out) && ok;
        ok = require_device_proc(device, "vkMapMemory", vkMapMemory, error_out) && ok;
        ok = require_device_proc(device, "vkUnmapMemory", vkUnmapMemory, error_out) && ok;
        load_device_proc(device, "vkFlushMappedMemoryRanges", vkFlushMappedMemoryRanges);
        load_device_proc(device, "vkInvalidateMappedMemoryRanges", vkInvalidateMappedMemoryRanges);

        ok = require_device_proc(device, "vkCreateShaderModule", vkCreateShaderModule, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyShaderModule", vkDestroyShaderModule, error_out) && ok;
        ok = require_device_proc(device, "vkCreateDescriptorSetLayout", vkCreateDescriptorSetLayout, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyDescriptorSetLayout", vkDestroyDescriptorSetLayout, error_out) && ok;
        ok = require_device_proc(device, "vkCreateDescriptorPool", vkCreateDescriptorPool, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyDescriptorPool", vkDestroyDescriptorPool, error_out) && ok;
        ok = require_device_proc(device, "vkResetDescriptorPool", vkResetDescriptorPool, error_out) && ok;
        ok = require_device_proc(device, "vkAllocateDescriptorSets", vkAllocateDescriptorSets, error_out) && ok;
        ok = require_device_proc(device, "vkUpdateDescriptorSets", vkUpdateDescriptorSets, error_out) && ok;
        ok = require_device_proc(device, "vkCreatePipelineLayout", vkCreatePipelineLayout, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyPipelineLayout", vkDestroyPipelineLayout, error_out) && ok;
        ok = require_device_proc(device, "vkCreateComputePipelines", vkCreateComputePipelines, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyPipeline", vkDestroyPipeline, error_out) && ok;

        ok = require_device_proc(device, "vkCreateCommandPool", vkCreateCommandPool, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyCommandPool", vkDestroyCommandPool, error_out) && ok;
        ok = require_device_proc(device, "vkResetCommandPool", vkResetCommandPool, error_out) && ok;
        ok = require_device_proc(device, "vkAllocateCommandBuffers", vkAllocateCommandBuffers, error_out) && ok;
        ok = require_device_proc(device, "vkFreeCommandBuffers", vkFreeCommandBuffers, error_out) && ok;
        ok = require_device_proc(device, "vkBeginCommandBuffer", vkBeginCommandBuffer, error_out) && ok;
        ok = require_device_proc(device, "vkEndCommandBuffer", vkEndCommandBuffer, error_out) && ok;
        ok = require_device_proc(device, "vkResetCommandBuffer", vkResetCommandBuffer, error_out) && ok;

        ok = require_device_proc(device, "vkCmdBindPipeline", vkCmdBindPipeline, error_out) && ok;
        ok = require_device_proc(device, "vkCmdBindDescriptorSets", vkCmdBindDescriptorSets, error_out) && ok;
        ok = require_device_proc(device, "vkCmdPushConstants", vkCmdPushConstants, error_out) && ok;
        ok = require_device_proc(device, "vkCmdDispatch", vkCmdDispatch, error_out) && ok;
        ok = require_device_proc(device, "vkCmdPipelineBarrier", vkCmdPipelineBarrier, error_out) && ok;
        ok = require_device_proc(device, "vkCmdCopyBuffer", vkCmdCopyBuffer, error_out) && ok;
        ok = require_device_proc(device, "vkCmdUpdateBuffer", vkCmdUpdateBuffer, error_out) && ok;

        ok = require_device_proc(device, "vkCreateFence", vkCreateFence, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyFence", vkDestroyFence, error_out) && ok;
        ok = require_device_proc(device, "vkWaitForFences", vkWaitForFences, error_out) && ok;
        ok = require_device_proc(device, "vkResetFences", vkResetFences, error_out) && ok;

        ok = require_device_proc(device, "vkCreateQueryPool", vkCreateQueryPool, error_out) && ok;
        ok = require_device_proc(device, "vkDestroyQueryPool", vkDestroyQueryPool, error_out) && ok;
        ok = require_device_proc(device, "vkCmdResetQueryPool", vkCmdResetQueryPool, error_out) && ok;
        ok = require_device_proc(device, "vkCmdWriteTimestamp", vkCmdWriteTimestamp, error_out) && ok;
        ok = require_device_proc(device, "vkGetQueryPoolResults", vkGetQueryPoolResults, error_out) && ok;

        device_loaded_ = ok;
        return ok;
    }

    void clear_device_procs() {
        device_loaded_ = false;
        vkDestroyDevice = nullptr;
        vkGetDeviceQueue = nullptr;
        vkDeviceWaitIdle = nullptr;
        vkQueueSubmit = nullptr;
        vkQueueWaitIdle = nullptr;
        vkCreateBuffer = nullptr;
        vkDestroyBuffer = nullptr;
        vkGetBufferMemoryRequirements = nullptr;
        vkAllocateMemory = nullptr;
        vkFreeMemory = nullptr;
        vkBindBufferMemory = nullptr;
        vkMapMemory = nullptr;
        vkUnmapMemory = nullptr;
        vkFlushMappedMemoryRanges = nullptr;
        vkInvalidateMappedMemoryRanges = nullptr;
        vkCreateShaderModule = nullptr;
        vkDestroyShaderModule = nullptr;
        vkCreateDescriptorSetLayout = nullptr;
        vkDestroyDescriptorSetLayout = nullptr;
        vkCreateDescriptorPool = nullptr;
        vkDestroyDescriptorPool = nullptr;
        vkResetDescriptorPool = nullptr;
        vkAllocateDescriptorSets = nullptr;
        vkUpdateDescriptorSets = nullptr;
        vkCreatePipelineLayout = nullptr;
        vkDestroyPipelineLayout = nullptr;
        vkCreateComputePipelines = nullptr;
        vkDestroyPipeline = nullptr;
        vkCreateCommandPool = nullptr;
        vkDestroyCommandPool = nullptr;
        vkResetCommandPool = nullptr;
        vkAllocateCommandBuffers = nullptr;
        vkFreeCommandBuffers = nullptr;
        vkBeginCommandBuffer = nullptr;
        vkEndCommandBuffer = nullptr;
        vkResetCommandBuffer = nullptr;
        vkCmdBindPipeline = nullptr;
        vkCmdBindDescriptorSets = nullptr;
        vkCmdPushConstants = nullptr;
        vkCmdDispatch = nullptr;
        vkCmdPipelineBarrier = nullptr;
        vkCmdCopyBuffer = nullptr;
        vkCmdUpdateBuffer = nullptr;
        vkCreateFence = nullptr;
        vkDestroyFence = nullptr;
        vkWaitForFences = nullptr;
        vkResetFences = nullptr;
        vkCreateQueryPool = nullptr;
        vkDestroyQueryPool = nullptr;
        vkCmdResetQueryPool = nullptr;
        vkCmdWriteTimestamp = nullptr;
        vkGetQueryPoolResults = nullptr;
    }

    void unload() {
        clear_device_procs();
        instance_loaded_ = false;
        instance_ = VK_NULL_HANDLE;
        vkDestroyInstance = nullptr;
        vkEnumeratePhysicalDevices = nullptr;
        vkGetPhysicalDeviceProperties = nullptr;
        vkGetPhysicalDeviceFeatures = nullptr;
        vkGetPhysicalDeviceMemoryProperties = nullptr;
        vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
        vkEnumerateDeviceExtensionProperties = nullptr;
        vkCreateDevice = nullptr;
        vkGetDeviceProcAddr = nullptr;

        global_loaded_ = false;
        vkGetInstanceProcAddr = nullptr;
        vkEnumerateInstanceVersion = nullptr;
        vkEnumerateInstanceExtensionProperties = nullptr;
        vkCreateInstance = nullptr;

        if (lib_) {
#if defined(_WIN32)
            FreeLibrary(lib_);
#else
            dlclose(lib_);
#endif
            lib_ = nullptr;
        }
    }

    bool is_global_loaded() const { return global_loaded_; }
    bool is_instance_loaded() const { return instance_loaded_; }
    bool is_device_loaded() const { return device_loaded_; }

    // Global procs
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;

    // Instance procs
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures vkGetPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;

    // Device procs
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;

    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges = nullptr;

    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;

    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkResetCommandPool vkResetCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer = nullptr;

    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkCmdUpdateBuffer vkCmdUpdateBuffer = nullptr;

    PFN_vkCreateFence vkCreateFence = nullptr;
    PFN_vkDestroyFence vkDestroyFence = nullptr;
    PFN_vkWaitForFences vkWaitForFences = nullptr;
    PFN_vkResetFences vkResetFences = nullptr;

    PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;

private:
    template <typename FnPtr>
    bool load_raw_symbol(const char* name, FnPtr& out_fn) {
#if defined(_WIN32)
        FARPROC raw = GetProcAddress(lib_, name);
        if (!raw) return false;
        static_assert(sizeof(out_fn) == sizeof(raw), "Function pointer size mismatch");
        std::memcpy(&out_fn, &raw, sizeof(out_fn));
        return out_fn != nullptr;
#else
        void* raw = dlsym(lib_, name);
        if (!raw) return false;
        static_assert(sizeof(out_fn) == sizeof(raw), "Function pointer size mismatch");
        std::memcpy(&out_fn, &raw, sizeof(out_fn));
        return out_fn != nullptr;
#endif
    }

    template <typename FnPtr>
    bool load_instance_proc(VkInstance instance, const char* name, FnPtr& out_fn) {
        if (!vkGetInstanceProcAddr) {
            out_fn = nullptr;
            return false;
        }
        PFN_vkVoidFunction fn = vkGetInstanceProcAddr(instance, name);
        if (!fn) {
            out_fn = nullptr;
            return false;
        }
        static_assert(sizeof(out_fn) == sizeof(fn), "Function pointer size mismatch");
        std::memcpy(&out_fn, &fn, sizeof(out_fn));
        return out_fn != nullptr;
    }

    template <typename FnPtr>
    bool require_instance_proc(VkInstance instance, const char* name, FnPtr& out_fn,
                               std::string* error_out) {
        if (!load_instance_proc(instance, name, out_fn)) {
            if (error_out && error_out->empty()) {
                *error_out = std::string("Vulkan runtime missing instance entry point: ") + name;
            }
            return false;
        }
        return true;
    }

    template <typename FnPtr>
    bool load_device_proc(VkDevice device, const char* name, FnPtr& out_fn) {
        if (!vkGetDeviceProcAddr) {
            out_fn = nullptr;
            return false;
        }
        PFN_vkVoidFunction fn = vkGetDeviceProcAddr(device, name);
        if (!fn && vkGetInstanceProcAddr && instance_ != VK_NULL_HANDLE) {
            fn = vkGetInstanceProcAddr(instance_, name);
        }
        if (!fn) {
            out_fn = nullptr;
            return false;
        }
        static_assert(sizeof(out_fn) == sizeof(fn), "Function pointer size mismatch");
        std::memcpy(&out_fn, &fn, sizeof(out_fn));
        return out_fn != nullptr;
    }

    template <typename FnPtr>
    bool require_device_proc(VkDevice device, const char* name, FnPtr& out_fn,
                             std::string* error_out) {
        if (!load_device_proc(device, name, out_fn)) {
            if (error_out && error_out->empty()) {
                *error_out = std::string("Vulkan runtime missing device entry point: ") + name;
            }
            return false;
        }
        return true;
    }

#if defined(_WIN32)
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    VkInstance instance_ = VK_NULL_HANDLE;
    bool global_loaded_ = false;
    bool instance_loaded_ = false;
    bool device_loaded_ = false;
};

}  // namespace vk
}  // namespace portraitflow
