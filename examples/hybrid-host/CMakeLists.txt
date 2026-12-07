cmake_minimum_required(VERSION 3.16)
project(portraitflow_hybrid_host VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PortraitFlow 1.1 CONFIG REQUIRED)

add_executable(portraitflow_hybrid_host main.cpp)
target_link_libraries(portraitflow_hybrid_host PRIVATE PortraitFlow::portraitflow)

if(MSVC)
    target_compile_options(portraitflow_hybrid_host PRIVATE /W4 /permissive-)
else()
    target_compile_options(portraitflow_hybrid_host PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
    get_target_property(_pf_target_type PortraitFlow::portraitflow TYPE)
    if(_pf_target_type STREQUAL "SHARED_LIBRARY")
        add_custom_command(TARGET portraitflow_hybrid_host POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:PortraitFlow::portraitflow>
                $<TARGET_FILE_DIR:portraitflow_hybrid_host>
            COMMENT "Copying PortraitFlow runtime DLL to hybrid host output directory"
        )
    endif()
endif()
