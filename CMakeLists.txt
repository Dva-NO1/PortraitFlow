cmake_minimum_required(VERSION 3.16)
project(PortraitFlow VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PORTRAITFLOW_BUILD_TESTS "Build PortraitFlow unit tests" ON)
option(PORTRAITFLOW_BUILD_BENCH "Build PortraitFlow benchmark CLI" ON)
option(PORTRAITFLOW_BUILD_EXAMPLES "Build PortraitFlow example CLI" ON)
option(PORTRAITFLOW_ENABLE_OPENCL "Enable runtime-loaded OpenCL GPU backend" ON)
option(PORTRAITFLOW_ENABLE_VULKAN "Enable runtime-loaded Vulkan Compute backend" ON)
option(PORTRAITFLOW_ENABLE_LIBRAW "Enable LibRaw RAW/DNG decoding" ON)
option(PORTRAITFLOW_ENABLE_LIBTIFF "Enable libtiff TIFF decoding/encoding" ON)
option(PORTRAITFLOW_ENABLE_FACEDETECT "Enable libfacedetection CNN face/landmark detection" ON)
option(PORTRAITFLOW_ENABLE_LCMS2 "Enable LittleCMS ICC color management" ON)

find_package(Threads REQUIRED)
include(FetchContent)

set(PORTRAITFLOW_CORE_SOURCES
    src/core/image.cpp
    src/core/buffer_pool.cpp
    src/core/thread_pool.cpp
    src/core/image_utils.cpp
    src/graph/graph.cpp
    src/graph/tiling.cpp
    src/graph/pipeline.cpp
    src/backend/cpu_backend.cpp
    src/backend/opencl_backend.cpp
    src/backend/vulkan_backend.cpp
    src/backend/backend_factory.cpp
    src/operators/frequency_split.cpp
    src/operators/skin_smoothing.cpp
    src/operators/texture_enhance.cpp
    src/operators/hydration.cpp
    src/operators/frequency_merge.cpp
    src/operators/color_ops.cpp
    src/operators/geometry_ops.cpp
    src/io/image_io.cpp
    src/analysis/face_analyzer.cpp
    src/color/color_management.cpp
    src/session/session_io.cpp
    src/runtime/multi_level_cache.cpp
    src/runtime/async_scheduler.cpp
)

add_library(PortraitFlow STATIC ${PORTRAITFLOW_CORE_SOURCES})
add_library(PortraitFlow::PortraitFlow ALIAS PortraitFlow)

target_include_directories(PortraitFlow
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(PortraitFlow PUBLIC Threads::Threads)

if(PORTRAITFLOW_ENABLE_OPENCL)
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_OPENCL=1)
else()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_OPENCL=0)
endif()

if(PORTRAITFLOW_ENABLE_VULKAN)
    find_package(VulkanHeaders QUIET)
    if(TARGET Vulkan::Headers)
        target_link_libraries(PortraitFlow PRIVATE Vulkan::Headers)
    else()
        find_path(PORTRAITFLOW_VULKAN_INCLUDE_DIR vulkan/vulkan.h
            HINTS ENV VULKAN_SDK
            PATH_SUFFIXES Include include
        )
        if(PORTRAITFLOW_VULKAN_INCLUDE_DIR)
            target_include_directories(PortraitFlow PRIVATE "${PORTRAITFLOW_VULKAN_INCLUDE_DIR}")
        else()
            message(STATUS "PortraitFlow: Vulkan-Headers not found locally; fetching via FetchContent...")
            FetchContent_Declare(
                vulkan_headers
                URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.341.0.tar.gz
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
            FetchContent_MakeAvailable(vulkan_headers)
            if(TARGET Vulkan::Headers)
                target_link_libraries(PortraitFlow PRIVATE Vulkan::Headers)
            else()
                target_include_directories(PortraitFlow PRIVATE "${vulkan_headers_SOURCE_DIR}/include")
            endif()
        endif()
    endif()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_VULKAN=1)
else()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_VULKAN=0)
endif()

# stb (JPEG/PNG/BMP/TGA decode & encode)
FetchContent_Declare(
    stb
    URL https://github.com/nothings/stb/archive/refs/heads/master.tar.gz
    SOURCE_SUBDIR cmake_disabled
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(stb)
target_include_directories(PortraitFlow PRIVATE "${stb_SOURCE_DIR}")

# libtiff (TIFF decode & encode)
if(PORTRAITFLOW_ENABLE_LIBTIFF)
    set(_pf_prev_shared "${BUILD_SHARED_LIBS}")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(tiff-tools OFF CACHE BOOL "" FORCE)
    set(tiff-tests OFF CACHE BOOL "" FORCE)
    set(tiff-contrib OFF CACHE BOOL "" FORCE)
    set(tiff-docs OFF CACHE BOOL "" FORCE)
    set(tiff-install OFF CACHE BOOL "" FORCE)
    set(tiff-opengl OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        libtiff
        URL https://github.com/libsdl-org/libtiff/archive/refs/tags/v4.7.1.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(libtiff)
    set(BUILD_SHARED_LIBS "${_pf_prev_shared}" CACHE BOOL "" FORCE)
    target_link_libraries(PortraitFlow PRIVATE tiff)
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_LIBTIFF=1)
else()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_LIBTIFF=0)
endif()

# LibRaw (RAW / DNG decode)
if(PORTRAITFLOW_ENABLE_LIBRAW)
    FetchContent_Declare(
        libraw
        URL https://github.com/LibRaw/LibRaw/archive/refs/tags/0.22.3.tar.gz
        SOURCE_SUBDIR cmake_disabled
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(libraw)
    file(GLOB_RECURSE PORTRAITFLOW_LIBRAW_SRCS CONFIGURE_DEPENDS "${libraw_SOURCE_DIR}/src/*.cpp")
    list(FILTER PORTRAITFLOW_LIBRAW_SRCS EXCLUDE REGEX "(postprocessing_ph|preprocessing_ph)\\.cpp$")
    add_library(portraitflow_libraw STATIC ${PORTRAITFLOW_LIBRAW_SRCS})
    target_include_directories(portraitflow_libraw PUBLIC "${libraw_SOURCE_DIR}")
    target_compile_definitions(portraitflow_libraw PUBLIC LIBRAW_NODLL LIBRAW_NOTHREADS PRIVATE _USE_MATH_DEFINES)
    if(MSVC)
        target_compile_options(portraitflow_libraw PRIVATE /w)
    else()
        target_compile_options(portraitflow_libraw PRIVATE -w)
    endif()
    if(WIN32)
        target_link_libraries(portraitflow_libraw PUBLIC ws2_32)
    endif()
    target_link_libraries(PortraitFlow PRIVATE portraitflow_libraw)
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_LIBRAW=1)
else()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_LIBRAW=0)
endif()

# libfacedetection (pure C++ CNN face & 5-landmark detection)
if(PORTRAITFLOW_ENABLE_FACEDETECT)
    FetchContent_Declare(
        libfacedetection
        URL https://github.com/ShiqiYu/libfacedetection/archive/refs/heads/master.tar.gz
        SOURCE_SUBDIR cmake_disabled
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(libfacedetection)
    file(GLOB PORTRAITFLOW_FDT_SRCS CONFIGURE_DEPENDS "${libfacedetection_SOURCE_DIR}/src/*.cpp")
    add_library(portraitflow_facedetect STATIC ${PORTRAITFLOW_FDT_SRCS})
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/fdt_generated/facedetection_export.h"
        "#pragma once\n#define FACEDETECTION_EXPORT\n")
    target_include_directories(portraitflow_facedetect PUBLIC
        "${libfacedetection_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_BINARY_DIR}/fdt_generated"
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|i686")
        target_compile_definitions(portraitflow_facedetect PRIVATE _ENABLE_AVX2)
        if(MSVC)
            target_compile_options(portraitflow_facedetect PRIVATE /arch:AVX2)
        else()
            target_compile_options(portraitflow_facedetect PRIVATE -mavx2 -mfma -Wno-unused-parameter)
        endif()
    endif()
    target_link_libraries(PortraitFlow PRIVATE portraitflow_facedetect)
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_FACEDETECT=1)
else()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_FACEDETECT=0)
endif()

# LittleCMS (ICC color profiles & transforms)
if(PORTRAITFLOW_ENABLE_LCMS2)
    set(LCMS2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LCMS2_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LCMS2_BUILD_PLUGINS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        lcms2
        URL https://github.com/mm2/Little-CMS/archive/refs/tags/lcms2.20.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(lcms2)
    target_link_libraries(PortraitFlow PRIVATE lcms2_static)
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_LCMS2=1)
else()
    target_compile_definitions(PortraitFlow PUBLIC PORTRAITFLOW_ENABLE_LCMS2=0)
endif()

# nlohmann/json (non-destructive session serialization)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)
target_link_libraries(PortraitFlow PRIVATE nlohmann_json::nlohmann_json)

if(UNIX AND NOT APPLE)
    target_link_libraries(PortraitFlow PRIVATE dl)
endif()

if(MSVC)
    target_compile_options(PortraitFlow PRIVATE /W4 /permissive- /O2)
else()
    target_compile_options(PortraitFlow PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(PORTRAITFLOW_BUILD_BENCH)
    add_executable(portraitflow_bench bench/benchmark_main.cpp)
    target_link_libraries(portraitflow_bench PRIVATE PortraitFlow)
endif()

if(PORTRAITFLOW_BUILD_EXAMPLES)
    add_executable(portraitflow_demo examples/demo_main.cpp)
    target_link_libraries(portraitflow_demo PRIVATE PortraitFlow)
    add_executable(portraitflow_batch examples/batch_main.cpp)
    target_link_libraries(portraitflow_batch PRIVATE PortraitFlow)
endif()

if(PORTRAITFLOW_BUILD_TESTS)
    enable_testing()
    add_executable(portraitflow_tests
        tests/test_main.cpp
        tests/test_graph_incremental.cpp
        tests/test_tiling.cpp
        tests/test_memory_pool.cpp
        tests/test_operators_backends.cpp
        tests/test_p2_full_pipeline.cpp
        tests/test_p3_pipeline.cpp
    )
    target_link_libraries(portraitflow_tests PRIVATE PortraitFlow)
    add_test(NAME PortraitFlowUnitTests COMMAND portraitflow_tests)
endif()
