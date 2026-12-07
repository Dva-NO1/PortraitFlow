cmake_minimum_required(VERSION 3.16)
project(PortraitFlow VERSION 1.1.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_C_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()

option(PORTRAITFLOW_BUILD_SHARED "Build PortraitFlow shared library" ON)
option(PORTRAITFLOW_BUILD_TESTS "Build PortraitFlow unit tests" ON)
option(PORTRAITFLOW_BUILD_BENCH "Build PortraitFlow benchmark CLI" ON)
option(PORTRAITFLOW_BUILD_EXAMPLES "Build PortraitFlow example CLI" ON)
option(PORTRAITFLOW_ENABLE_OPENCL "Enable runtime-loaded OpenCL GPU backend" ON)
option(PORTRAITFLOW_ENABLE_VULKAN "Enable runtime-loaded Vulkan Compute backend" ON)
option(PORTRAITFLOW_ENABLE_LIBRAW "Enable LibRaw RAW/DNG decoding" ON)
option(PORTRAITFLOW_ENABLE_LIBTIFF "Enable libtiff TIFF decoding/encoding" ON)
option(PORTRAITFLOW_ENABLE_FACEDETECT "Enable libfacedetection CNN face/landmark detection" ON)
option(PORTRAITFLOW_ENABLE_LCMS2 "Enable LittleCMS ICC color management" ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(FetchContent)
find_package(Threads REQUIRED)

set(PORTRAITFLOW_CORE_SOURCES
    src/core/image.cpp
    src/core/buffer_pool.cpp
    src/core/thread_pool.cpp
    src/core/image_utils.cpp
    src/graph/graph.cpp
    src/graph/hybrid_executor.cpp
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
    src/c_api/portraitflow_c_api.cpp
)

if(PORTRAITFLOW_BUILD_SHARED)
    add_library(portraitflow SHARED ${PORTRAITFLOW_CORE_SOURCES})
    target_compile_definitions(portraitflow
        PRIVATE PORTRAITFLOW_EXPORTS
        PUBLIC PORTRAITFLOW_SHARED
    )
    set_target_properties(portraitflow PROPERTIES
        OUTPUT_NAME PortraitFlow
        EXPORT_NAME portraitflow
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
    )
    if(UNIX AND NOT APPLE)
        target_link_options(portraitflow PRIVATE -Wl,--exclude-libs,ALL)
    endif()

    add_library(portraitflow_static STATIC ${PORTRAITFLOW_CORE_SOURCES})
    set_target_properties(portraitflow_static PROPERTIES
        OUTPUT_NAME PortraitFlowStatic
        EXPORT_NAME portraitflow_static
    )

    add_library(PortraitFlow::portraitflow ALIAS portraitflow)
    add_library(PortraitFlow::portraitflow_static ALIAS portraitflow_static)
    add_library(PortraitFlow::PortraitFlow ALIAS portraitflow_static)

    set(PORTRAITFLOW_LIBRARY_TARGETS portraitflow portraitflow_static)
else()
    add_library(portraitflow STATIC ${PORTRAITFLOW_CORE_SOURCES})
    set_target_properties(portraitflow PROPERTIES
        OUTPUT_NAME PortraitFlow
        EXPORT_NAME portraitflow
    )

    add_library(PortraitFlow::portraitflow ALIAS portraitflow)
    add_library(PortraitFlow::PortraitFlow ALIAS portraitflow)

    set(PORTRAITFLOW_LIBRARY_TARGETS portraitflow)
endif()

foreach(_pf_tgt IN LISTS PORTRAITFLOW_LIBRARY_TARGETS)
    target_include_directories(${_pf_tgt}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(${_pf_tgt} PUBLIC Threads::Threads)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        set_target_properties(${_pf_tgt} PROPERTIES
            CXX_VISIBILITY_PRESET hidden
            C_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
        )
    endif()
    if(MSVC)
        target_compile_options(${_pf_tgt} PRIVATE /W4 /permissive- /O2)
    else()
        target_compile_options(${_pf_tgt} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()

function(portraitflow_target_public_definitions)
    foreach(_pf_tgt IN LISTS PORTRAITFLOW_LIBRARY_TARGETS)
        target_compile_definitions(${_pf_tgt} PUBLIC ${ARGN})
    endforeach()
endfunction()

function(portraitflow_target_private_includes)
    foreach(_pf_tgt IN LISTS PORTRAITFLOW_LIBRARY_TARGETS)
        target_include_directories(${_pf_tgt} PRIVATE ${ARGN})
    endforeach()
endfunction()

function(portraitflow_target_private_build_deps)
    foreach(_pf_tgt IN LISTS PORTRAITFLOW_LIBRARY_TARGETS)
        foreach(_pf_dep IN LISTS ARGN)
            target_link_libraries(${_pf_tgt} PRIVATE $<BUILD_INTERFACE:${_pf_dep}>)
        endforeach()
    endforeach()
endfunction()

if(PORTRAITFLOW_ENABLE_OPENCL)
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_OPENCL=1)
else()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_OPENCL=0)
endif()

if(PORTRAITFLOW_ENABLE_VULKAN)
    find_package(VulkanHeaders QUIET)
    if(TARGET Vulkan::Headers)
        portraitflow_target_private_build_deps(Vulkan::Headers)
    else()
        find_path(PORTRAITFLOW_VULKAN_INCLUDE_DIR vulkan/vulkan.h
            HINTS ENV VULKAN_SDK
            PATH_SUFFIXES Include include
        )
        if(PORTRAITFLOW_VULKAN_INCLUDE_DIR)
            portraitflow_target_private_includes("${PORTRAITFLOW_VULKAN_INCLUDE_DIR}")
        else()
            message(STATUS "PortraitFlow: Vulkan-Headers not found locally; fetching via FetchContent...")
            FetchContent_Declare(
                vulkan_headers
                URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.341.0.tar.gz
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
            FetchContent_MakeAvailable(vulkan_headers)
            if(TARGET Vulkan::Headers)
                portraitflow_target_private_build_deps(Vulkan::Headers)
            else()
                portraitflow_target_private_includes("${vulkan_headers_SOURCE_DIR}/include")
            endif()
        endif()
    endif()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_VULKAN=1)
else()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_VULKAN=0)
endif()

# stb (JPEG/PNG/BMP/TGA decode & encode)
FetchContent_Declare(
    stb
    URL https://github.com/nothings/stb/archive/refs/heads/master.tar.gz
    SOURCE_SUBDIR cmake_disabled
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(stb)
portraitflow_target_private_includes("${stb_SOURCE_DIR}")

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
    portraitflow_target_private_build_deps(tiff)
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_LIBTIFF=1)
else()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_LIBTIFF=0)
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
    portraitflow_target_private_build_deps(portraitflow_libraw)
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_LIBRAW=1)
else()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_LIBRAW=0)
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
    portraitflow_target_private_build_deps(portraitflow_facedetect)
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_FACEDETECT=1)
else()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_FACEDETECT=0)
endif()

# LittleCMS (ICC color profiles & transforms — built privately so third-party files never pollute install prefix)
if(PORTRAITFLOW_ENABLE_LCMS2)
    FetchContent_Declare(
        lcms2
        URL https://github.com/mm2/Little-CMS/archive/refs/tags/lcms2.20.tar.gz
        SOURCE_SUBDIR cmake_disabled
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(lcms2)
    set(PORTRAITFLOW_LCMS2_SRCS
        "${lcms2_SOURCE_DIR}/src/cmsalpha.c"
        "${lcms2_SOURCE_DIR}/src/cmscam02.c"
        "${lcms2_SOURCE_DIR}/src/cmscgats.c"
        "${lcms2_SOURCE_DIR}/src/cmscnvrt.c"
        "${lcms2_SOURCE_DIR}/src/cmserr.c"
        "${lcms2_SOURCE_DIR}/src/cmsgamma.c"
        "${lcms2_SOURCE_DIR}/src/cmsgmt.c"
        "${lcms2_SOURCE_DIR}/src/cmsintrp.c"
        "${lcms2_SOURCE_DIR}/src/cmsio0.c"
        "${lcms2_SOURCE_DIR}/src/cmsio1.c"
        "${lcms2_SOURCE_DIR}/src/cmslut.c"
        "${lcms2_SOURCE_DIR}/src/cmsplugin.c"
        "${lcms2_SOURCE_DIR}/src/cmssm.c"
        "${lcms2_SOURCE_DIR}/src/cmsmd5.c"
        "${lcms2_SOURCE_DIR}/src/cmsmtrx.c"
        "${lcms2_SOURCE_DIR}/src/cmspack.c"
        "${lcms2_SOURCE_DIR}/src/cmspcs.c"
        "${lcms2_SOURCE_DIR}/src/cmswtpnt.c"
        "${lcms2_SOURCE_DIR}/src/cmsxform.c"
        "${lcms2_SOURCE_DIR}/src/cmssamp.c"
        "${lcms2_SOURCE_DIR}/src/cmsnamed.c"
        "${lcms2_SOURCE_DIR}/src/cmsvirt.c"
        "${lcms2_SOURCE_DIR}/src/cmstypes.c"
        "${lcms2_SOURCE_DIR}/src/cmsps2.c"
        "${lcms2_SOURCE_DIR}/src/cmsopt.c"
        "${lcms2_SOURCE_DIR}/src/cmshalf.c"
    )
    add_library(portraitflow_lcms2 STATIC ${PORTRAITFLOW_LCMS2_SRCS})
    target_include_directories(portraitflow_lcms2 PUBLIC "${lcms2_SOURCE_DIR}/include")
    if(WIN32)
        target_compile_definitions(portraitflow_lcms2 PRIVATE HAVE_GMTIME_S=1)
    else()
        target_compile_definitions(portraitflow_lcms2 PRIVATE HAVE_GMTIME_R=1 HasTHREADS=1)
        target_link_libraries(portraitflow_lcms2 PUBLIC Threads::Threads m)
    endif()
    if(MSVC)
        target_compile_options(portraitflow_lcms2 PRIVATE /w)
    else()
        target_compile_options(portraitflow_lcms2 PRIVATE -w)
    endif()
    portraitflow_target_private_build_deps(portraitflow_lcms2)
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_LCMS2=1)
else()
    portraitflow_target_public_definitions(PORTRAITFLOW_ENABLE_LCMS2=0)
endif()

# nlohmann/json (non-destructive session serialization)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)
portraitflow_target_private_build_deps(nlohmann_json::nlohmann_json)

if(UNIX AND NOT APPLE)
    portraitflow_target_private_build_deps(dl)
endif()

if(PORTRAITFLOW_BUILD_BENCH)
    add_executable(portraitflow_bench bench/benchmark_main.cpp)
    target_link_libraries(portraitflow_bench PRIVATE PortraitFlow::PortraitFlow)
endif()

if(PORTRAITFLOW_BUILD_EXAMPLES)
    add_executable(portraitflow_demo examples/demo_main.cpp)
    target_link_libraries(portraitflow_demo PRIVATE PortraitFlow::PortraitFlow)
    add_executable(portraitflow_batch examples/batch_main.cpp)
    target_link_libraries(portraitflow_batch PRIVATE PortraitFlow::PortraitFlow)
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
        tests/test_hybrid_execution.cpp
    )
    target_link_libraries(portraitflow_tests PRIVATE PortraitFlow::PortraitFlow)
    add_test(NAME PortraitFlowUnitTests COMMAND portraitflow_tests)

    add_executable(portraitflow_embed_tests tests/test_embed_api.cpp)
    target_link_libraries(portraitflow_embed_tests PRIVATE PortraitFlow::portraitflow)
    if(MSVC)
        target_compile_options(portraitflow_embed_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(portraitflow_embed_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME PortraitFlowEmbedTests COMMAND portraitflow_embed_tests)
endif()

# Install & package config
install(TARGETS ${PORTRAITFLOW_LIBRARY_TARGETS}
    EXPORT PortraitFlowTargets
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/portraitflow/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/portraitflow"
    FILES_MATCHING
        PATTERN "*.h"
        PATTERN "*.hpp"
)

set(PORTRAITFLOW_CMAKE_CONFIG_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/PortraitFlow")

install(EXPORT PortraitFlowTargets
    FILE PortraitFlowTargets.cmake
    NAMESPACE PortraitFlow::
    DESTINATION "${PORTRAITFLOW_CMAKE_CONFIG_DIR}"
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PortraitFlowConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/PortraitFlowConfig.cmake"
    INSTALL_DESTINATION "${PORTRAITFLOW_CMAKE_CONFIG_DIR}"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/PortraitFlowConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/PortraitFlowConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PortraitFlowConfigVersion.cmake"
    DESTINATION "${PORTRAITFLOW_CMAKE_CONFIG_DIR}"
)

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" OR IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(PORTRAITFLOW_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
else()
    set(_pf_pc_up_parts "..")
    string(REPLACE "/" ";" _pf_libdir_segments "${CMAKE_INSTALL_LIBDIR}")
    foreach(_pf_seg IN LISTS _pf_libdir_segments)
        if(NOT "${_pf_seg}" STREQUAL "" AND NOT "${_pf_seg}" STREQUAL ".")
            list(APPEND _pf_pc_up_parts "..")
        endif()
    endforeach()
    string(JOIN "/" _pf_pc_rel ${_pf_pc_up_parts})
    set(PORTRAITFLOW_PC_PREFIX "\${pcfiledir}/${_pf_pc_rel}")
endif()

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(PORTRAITFLOW_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
    set(PORTRAITFLOW_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()

if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(PORTRAITFLOW_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
    set(PORTRAITFLOW_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()

set(_pf_pc_libs_private "")
if(CMAKE_THREAD_LIBS_INIT)
    list(APPEND _pf_pc_libs_private "${CMAKE_THREAD_LIBS_INIT}")
endif()
if(UNIX AND NOT APPLE)
    list(APPEND _pf_pc_libs_private "-ldl")
endif()
string(JOIN " " PORTRAITFLOW_PC_LIBS_PRIVATE ${_pf_pc_libs_private})

if(PORTRAITFLOW_BUILD_SHARED)
    set(PORTRAITFLOW_PC_CFLAGS " -DPORTRAITFLOW_SHARED")
else()
    set(PORTRAITFLOW_PC_CFLAGS "")
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/portraitflow.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/portraitflow.pc"
    @ONLY
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/portraitflow.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
