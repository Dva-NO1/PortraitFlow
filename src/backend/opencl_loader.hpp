#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define PF_CL_API_CALL __stdcall
#else
#include <dlfcn.h>
#define PF_CL_API_CALL
#endif

namespace portraitflow {
namespace cl {

// Minimal self-contained OpenCL 1.2 C ABI types and constants.
using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;
using cl_device_type = cl_bitfield;
using cl_platform_info = cl_uint;
using cl_device_info = cl_uint;
using cl_context_properties = intptr_t;
using cl_command_queue_properties = cl_bitfield;
using cl_mem_flags = cl_bitfield;
using cl_program_build_info = cl_uint;
using cl_build_status = cl_int;
using cl_profiling_info = cl_uint;

struct _cl_platform_id;
struct _cl_device_id;
struct _cl_context;
struct _cl_command_queue;
struct _cl_mem;
struct _cl_program;
struct _cl_kernel;
struct _cl_event;

using cl_platform_id = _cl_platform_id*;
using cl_device_id = _cl_device_id*;
using cl_context = _cl_context*;
using cl_command_queue = _cl_command_queue*;
using cl_mem = _cl_mem*;
using cl_program = _cl_program*;
using cl_kernel = _cl_kernel*;
using cl_event = _cl_event*;

// Error codes
constexpr cl_int CL_SUCCESS = 0;
constexpr cl_int CL_DEVICE_NOT_FOUND = -1;
constexpr cl_int CL_DEVICE_NOT_AVAILABLE = -2;
constexpr cl_int CL_COMPILER_NOT_AVAILABLE = -3;
constexpr cl_int CL_MEM_OBJECT_ALLOCATION_FAILURE = -4;
constexpr cl_int CL_OUT_OF_RESOURCES = -5;
constexpr cl_int CL_OUT_OF_HOST_MEMORY = -6;
constexpr cl_int CL_BUILD_PROGRAM_FAILURE = -11;
constexpr cl_int CL_INVALID_VALUE = -30;
constexpr cl_int CL_INVALID_DEVICE_TYPE = -31;
constexpr cl_int CL_INVALID_PLATFORM = -32;
constexpr cl_int CL_INVALID_DEVICE = -33;
constexpr cl_int CL_INVALID_CONTEXT = -34;
constexpr cl_int CL_INVALID_COMMAND_QUEUE = -36;
constexpr cl_int CL_INVALID_MEM_OBJECT = -38;
constexpr cl_int CL_INVALID_PROGRAM = -44;
constexpr cl_int CL_INVALID_PROGRAM_EXECUTABLE = -45;
constexpr cl_int CL_INVALID_KERNEL_NAME = -46;
constexpr cl_int CL_INVALID_KERNEL = -48;
constexpr cl_int CL_INVALID_ARG_INDEX = -49;
constexpr cl_int CL_INVALID_ARG_VALUE = -50;
constexpr cl_int CL_INVALID_ARG_SIZE = -51;
constexpr cl_int CL_INVALID_KERNEL_ARGS = -52;
constexpr cl_int CL_INVALID_WORK_DIMENSION = -53;
constexpr cl_int CL_INVALID_WORK_GROUP_SIZE = -54;
constexpr cl_int CL_INVALID_GLOBAL_WORK_SIZE = -63;
constexpr cl_int CL_PLATFORM_NOT_FOUND_KHR = -1001;

// Booleans
constexpr cl_bool CL_FALSE = 0;
constexpr cl_bool CL_TRUE = 1;

// Platform info
constexpr cl_platform_info CL_PLATFORM_PROFILE = 0x0900;
constexpr cl_platform_info CL_PLATFORM_VERSION = 0x0901;
constexpr cl_platform_info CL_PLATFORM_NAME = 0x0902;
constexpr cl_platform_info CL_PLATFORM_VENDOR = 0x0903;

// Device types
constexpr cl_device_type CL_DEVICE_TYPE_DEFAULT = (1ULL << 0);
constexpr cl_device_type CL_DEVICE_TYPE_CPU = (1ULL << 1);
constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
constexpr cl_device_type CL_DEVICE_TYPE_ACCELERATOR = (1ULL << 3);
constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFFULL;

// Device info
constexpr cl_device_info CL_DEVICE_TYPE = 0x1000;
constexpr cl_device_info CL_DEVICE_VENDOR_ID = 0x1001;
constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_device_info CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS = 0x1003;
constexpr cl_device_info CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_device_info CL_DEVICE_MAX_WORK_ITEM_SIZES = 0x1005;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_device_info CL_DEVICE_AVAILABLE = 0x1027;
constexpr cl_device_info CL_DEVICE_COMPILER_AVAILABLE = 0x1028;
constexpr cl_device_info CL_DEVICE_NAME = 0x102B;
constexpr cl_device_info CL_DEVICE_VENDOR = 0x102C;
constexpr cl_device_info CL_DRIVER_VERSION = 0x102D;
constexpr cl_device_info CL_DEVICE_VERSION = 0x102F;

// Memory flags
constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ULL << 0);
constexpr cl_mem_flags CL_MEM_WRITE_ONLY = (1ULL << 1);
constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ULL << 2);
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1ULL << 5);

// Program build info
constexpr cl_program_build_info CL_PROGRAM_BUILD_STATUS = 0x1181;
constexpr cl_program_build_info CL_PROGRAM_BUILD_OPTIONS = 0x1182;
constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;

// Command queue & event profiling
constexpr cl_command_queue_properties CL_QUEUE_PROFILING_ENABLE = (1ULL << 1);
constexpr cl_profiling_info CL_PROFILING_COMMAND_QUEUED = 0x1280;
constexpr cl_profiling_info CL_PROFILING_COMMAND_SUBMIT = 0x1281;
constexpr cl_profiling_info CL_PROFILING_COMMAND_START = 0x1282;
constexpr cl_profiling_info CL_PROFILING_COMMAND_END = 0x1283;

inline const char* error_name(cl_int err) {
    switch (err) {
        case CL_SUCCESS: return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
        case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
        case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
        case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
        case CL_INVALID_DEVICE_TYPE: return "CL_INVALID_DEVICE_TYPE";
        case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
        case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
        case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
        case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
        case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
        case CL_INVALID_PROGRAM_EXECUTABLE: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case CL_INVALID_KERNEL_NAME: return "CL_INVALID_KERNEL_NAME";
        case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
        case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
        case CL_INVALID_ARG_VALUE: return "CL_INVALID_ARG_VALUE";
        case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
        case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
        case CL_INVALID_WORK_DIMENSION: return "CL_INVALID_WORK_DIMENSION";
        case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
        case CL_INVALID_GLOBAL_WORK_SIZE: return "CL_INVALID_GLOBAL_WORK_SIZE";
        case CL_PLATFORM_NOT_FOUND_KHR: return "CL_PLATFORM_NOT_FOUND_KHR";
        default: return "CL_UNKNOWN_ERROR";
    }
}

using FnContextNotify = void(PF_CL_API_CALL*)(const char*, const void*, size_t, void*);
using FnProgramNotify = void(PF_CL_API_CALL*)(cl_program, void*);

using PfnClGetPlatformIDs = cl_int(PF_CL_API_CALL*)(cl_uint, cl_platform_id*, cl_uint*);
using PfnClGetPlatformInfo = cl_int(PF_CL_API_CALL*)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
using PfnClGetDeviceIDs = cl_int(PF_CL_API_CALL*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using PfnClGetDeviceInfo = cl_int(PF_CL_API_CALL*)(cl_device_id, cl_device_info, size_t, void*, size_t*);
using PfnClCreateContext = cl_context(PF_CL_API_CALL*)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                                       FnContextNotify, void*, cl_int*);
using PfnClReleaseContext = cl_int(PF_CL_API_CALL*)(cl_context);
using PfnClCreateCommandQueue = cl_command_queue(PF_CL_API_CALL*)(cl_context, cl_device_id,
                                                                  cl_command_queue_properties, cl_int*);
using PfnClReleaseCommandQueue = cl_int(PF_CL_API_CALL*)(cl_command_queue);
using PfnClCreateBuffer = cl_mem(PF_CL_API_CALL*)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
using PfnClReleaseMemObject = cl_int(PF_CL_API_CALL*)(cl_mem);
using PfnClEnqueueReadBuffer = cl_int(PF_CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*,
                                                       cl_uint, const cl_event*, cl_event*);
using PfnClEnqueueReadBufferRect = cl_int(PF_CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool,
                                                           const size_t*, const size_t*, const size_t*,
                                                           size_t, size_t, size_t, size_t, void*,
                                                           cl_uint, const cl_event*, cl_event*);
using PfnClEnqueueWriteBuffer = cl_int(PF_CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t,
                                                        const void*, cl_uint, const cl_event*, cl_event*);
using PfnClCreateProgramWithSource = cl_program(PF_CL_API_CALL*)(cl_context, cl_uint, const char**,
                                                                 const size_t*, cl_int*);
using PfnClBuildProgram = cl_int(PF_CL_API_CALL*)(cl_program, cl_uint, const cl_device_id*, const char*,
                                                  FnProgramNotify, void*);
using PfnClGetProgramBuildInfo = cl_int(PF_CL_API_CALL*)(cl_program, cl_device_id, cl_program_build_info,
                                                         size_t, void*, size_t*);
using PfnClReleaseProgram = cl_int(PF_CL_API_CALL*)(cl_program);
using PfnClCreateKernel = cl_kernel(PF_CL_API_CALL*)(cl_program, const char*, cl_int*);
using PfnClReleaseKernel = cl_int(PF_CL_API_CALL*)(cl_kernel);
using PfnClSetKernelArg = cl_int(PF_CL_API_CALL*)(cl_kernel, cl_uint, size_t, const void*);
using PfnClEnqueueNDRangeKernel = cl_int(PF_CL_API_CALL*)(cl_command_queue, cl_kernel, cl_uint, const size_t*,
                                                          const size_t*, const size_t*, cl_uint,
                                                          const cl_event*, cl_event*);
using PfnClFlush = cl_int(PF_CL_API_CALL*)(cl_command_queue);
using PfnClFinish = cl_int(PF_CL_API_CALL*)(cl_command_queue);
using PfnClGetEventProfilingInfo = cl_int(PF_CL_API_CALL*)(cl_event, cl_profiling_info, size_t, void*, size_t*);
using PfnClReleaseEvent = cl_int(PF_CL_API_CALL*)(cl_event);

class OpenCLLoader {
public:
    OpenCLLoader() = default;
    ~OpenCLLoader() { unload(); }

    OpenCLLoader(const OpenCLLoader&) = delete;
    OpenCLLoader& operator=(const OpenCLLoader&) = delete;

    bool load(std::string* error_out = nullptr) {
        if (loaded_) return true;

#if defined(_WIN32)
        lib_ = LoadLibraryA("OpenCL.dll");
        if (!lib_) {
            if (error_out) *error_out = "Failed to dynamically load OpenCL.dll";
            return false;
        }
#elif defined(__APPLE__)
        lib_ = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_LAZY);
        if (!lib_) {
            if (error_out) *error_out = "Failed to dynamically load OpenCL.framework";
            return false;
        }
#else
        lib_ = dlopen("libOpenCL.so.1", RTLD_LAZY);
        if (!lib_) {
            lib_ = dlopen("libOpenCL.so", RTLD_LAZY);
        }
        if (!lib_) {
            if (error_out) *error_out = "Failed to dynamically load libOpenCL.so.1 / libOpenCL.so";
            return false;
        }
#endif

        bool ok = true;
        ok = load_symbol("clGetPlatformIDs", clGetPlatformIDs) && ok;
        ok = load_symbol("clGetPlatformInfo", clGetPlatformInfo) && ok;
        ok = load_symbol("clGetDeviceIDs", clGetDeviceIDs) && ok;
        ok = load_symbol("clGetDeviceInfo", clGetDeviceInfo) && ok;
        ok = load_symbol("clCreateContext", clCreateContext) && ok;
        ok = load_symbol("clReleaseContext", clReleaseContext) && ok;
        ok = load_symbol("clCreateCommandQueue", clCreateCommandQueue) && ok;
        ok = load_symbol("clReleaseCommandQueue", clReleaseCommandQueue) && ok;
        ok = load_symbol("clCreateBuffer", clCreateBuffer) && ok;
        ok = load_symbol("clReleaseMemObject", clReleaseMemObject) && ok;
        ok = load_symbol("clEnqueueReadBuffer", clEnqueueReadBuffer) && ok;
        load_symbol("clEnqueueReadBufferRect", clEnqueueReadBufferRect);
        ok = load_symbol("clEnqueueWriteBuffer", clEnqueueWriteBuffer) && ok;
        ok = load_symbol("clCreateProgramWithSource", clCreateProgramWithSource) && ok;
        ok = load_symbol("clBuildProgram", clBuildProgram) && ok;
        ok = load_symbol("clGetProgramBuildInfo", clGetProgramBuildInfo) && ok;
        ok = load_symbol("clReleaseProgram", clReleaseProgram) && ok;
        ok = load_symbol("clCreateKernel", clCreateKernel) && ok;
        ok = load_symbol("clReleaseKernel", clReleaseKernel) && ok;
        ok = load_symbol("clSetKernelArg", clSetKernelArg) && ok;
        ok = load_symbol("clEnqueueNDRangeKernel", clEnqueueNDRangeKernel) && ok;
        ok = load_symbol("clFlush", clFlush) && ok;
        ok = load_symbol("clFinish", clFinish) && ok;
        load_symbol("clGetEventProfilingInfo", clGetEventProfilingInfo);
        load_symbol("clReleaseEvent", clReleaseEvent);

        if (!ok) {
            if (error_out) *error_out = "OpenCL runtime library is missing required OpenCL 1.2 entry points";
            unload();
            return false;
        }

        loaded_ = true;
        return true;
    }

    void unload() {
        if (lib_) {
#if defined(_WIN32)
            FreeLibrary(lib_);
#else
            dlclose(lib_);
#endif
            lib_ = nullptr;
        }
        loaded_ = false;
        clGetPlatformIDs = nullptr;
        clGetPlatformInfo = nullptr;
        clGetDeviceIDs = nullptr;
        clGetDeviceInfo = nullptr;
        clCreateContext = nullptr;
        clReleaseContext = nullptr;
        clCreateCommandQueue = nullptr;
        clReleaseCommandQueue = nullptr;
        clCreateBuffer = nullptr;
        clReleaseMemObject = nullptr;
        clEnqueueReadBuffer = nullptr;
        clEnqueueReadBufferRect = nullptr;
        clEnqueueWriteBuffer = nullptr;
        clCreateProgramWithSource = nullptr;
        clBuildProgram = nullptr;
        clGetProgramBuildInfo = nullptr;
        clReleaseProgram = nullptr;
        clCreateKernel = nullptr;
        clReleaseKernel = nullptr;
        clSetKernelArg = nullptr;
        clEnqueueNDRangeKernel = nullptr;
        clFlush = nullptr;
        clFinish = nullptr;
        clGetEventProfilingInfo = nullptr;
        clReleaseEvent = nullptr;
    }

    bool is_loaded() const { return loaded_; }

    PfnClGetPlatformIDs clGetPlatformIDs = nullptr;
    PfnClGetPlatformInfo clGetPlatformInfo = nullptr;
    PfnClGetDeviceIDs clGetDeviceIDs = nullptr;
    PfnClGetDeviceInfo clGetDeviceInfo = nullptr;
    PfnClCreateContext clCreateContext = nullptr;
    PfnClReleaseContext clReleaseContext = nullptr;
    PfnClCreateCommandQueue clCreateCommandQueue = nullptr;
    PfnClReleaseCommandQueue clReleaseCommandQueue = nullptr;
    PfnClCreateBuffer clCreateBuffer = nullptr;
    PfnClReleaseMemObject clReleaseMemObject = nullptr;
    PfnClEnqueueReadBuffer clEnqueueReadBuffer = nullptr;
    PfnClEnqueueReadBufferRect clEnqueueReadBufferRect = nullptr;
    PfnClEnqueueWriteBuffer clEnqueueWriteBuffer = nullptr;
    PfnClCreateProgramWithSource clCreateProgramWithSource = nullptr;
    PfnClBuildProgram clBuildProgram = nullptr;
    PfnClGetProgramBuildInfo clGetProgramBuildInfo = nullptr;
    PfnClReleaseProgram clReleaseProgram = nullptr;
    PfnClCreateKernel clCreateKernel = nullptr;
    PfnClReleaseKernel clReleaseKernel = nullptr;
    PfnClSetKernelArg clSetKernelArg = nullptr;
    PfnClEnqueueNDRangeKernel clEnqueueNDRangeKernel = nullptr;
    PfnClFlush clFlush = nullptr;
    PfnClFinish clFinish = nullptr;
    PfnClGetEventProfilingInfo clGetEventProfilingInfo = nullptr;
    PfnClReleaseEvent clReleaseEvent = nullptr;

private:
    template <typename FnPtr>
    bool load_symbol(const char* name, FnPtr& out_fn) {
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

#if defined(_WIN32)
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    bool loaded_ = false;
};

}  // namespace cl
}  // namespace portraitflow
