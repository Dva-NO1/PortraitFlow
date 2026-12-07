cmake_minimum_required(VERSION 3.16)
project(PortraitFlow VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PORTRAITFLOW_BUILD_TESTS "Build PortraitFlow unit tests" ON)
option(PORTRAITFLOW_BUILD_BENCH "Build PortraitFlow benchmark CLI" ON)
option(PORTRAITFLOW_BUILD_EXAMPLES "Build PortraitFlow example CLI" ON)
option(PORTRAITFLOW_ENABLE_OPENCL "Enable runtime-loaded OpenCL GPU backend" ON)
option(PORTRAITFLOW_ENABLE_VULKAN "Enable runtime-loaded Vulkan Compute backend" ON)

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
endif()

if(PORTRAITFLOW_BUILD_TESTS)
    enable_testing()
    add_executable(portraitflow_tests
        tests/test_main.cpp
        tests/test_graph_incremental.cpp
        tests/test_tiling.cpp
        tests/test_memory_pool.cpp
        tests/test_operators_backends.cpp
    )
    target_link_libraries(portraitflow_tests PRIVATE PortraitFlow)
    add_test(NAME PortraitFlowUnitTests COMMAND portraitflow_tests)
endif()
