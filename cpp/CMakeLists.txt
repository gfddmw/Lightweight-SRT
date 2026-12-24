cmake_minimum_required(VERSION 3.18)
project(lightweight_srt_cpp VERSION 0.9.5 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SRT_BUILD_ONNX "Build ONNX Runtime C++17 inference engine and benchmark CLI" ON)
option(SRT_FETCH_ORT "Automatically download prebuilt ONNX Runtime C++ SDK when ONNXRUNTIME_ROOT is unset" ON)
option(SRT_BUILD_TESTS "Build C++17 unit tests" ON)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to unpacked ONNX Runtime C++ SDK (containing include/ and lib/)")
set(SRT_ORT_VERSION "1.20.1" CACHE STRING "ONNX Runtime C++ version to fetch when SRT_FETCH_ORT=ON")

# ------------------------------------------------------------------------------
# 1. Pure C++17 CTC Prefix Beam Decoder + .npy Loader (zero external deps)
# ------------------------------------------------------------------------------
add_library(srt_decoder STATIC
    src/ctc_prefix_beam_decoder.cpp
)
target_include_directories(srt_decoder PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(MSVC)
    target_compile_options(srt_decoder PRIVATE /W4 /utf-8 /O2)
else()
    target_compile_options(srt_decoder PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ------------------------------------------------------------------------------
# 2. ONNX Runtime C++17 Acoustic + GlossLM Engine & Benchmark CLI
# ------------------------------------------------------------------------------
if(SRT_BUILD_ONNX)
    if(NOT ONNXRUNTIME_ROOT AND SRT_FETCH_ORT)
        include(FetchContent)
        if(WIN32)
            set(ORT_ARCHIVE "onnxruntime-win-x64-${SRT_ORT_VERSION}.zip")
        elseif(APPLE)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
                set(ORT_ARCHIVE "onnxruntime-osx-arm64-${SRT_ORT_VERSION}.tgz")
            else()
                set(ORT_ARCHIVE "onnxruntime-osx-x86_64-${SRT_ORT_VERSION}.tgz")
            endif()
        else()
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
                set(ORT_ARCHIVE "onnxruntime-linux-aarch64-${SRT_ORT_VERSION}.tgz")
            else()
                set(ORT_ARCHIVE "onnxruntime-linux-x64-${SRT_ORT_VERSION}.tgz")
            endif()
        endif()

        set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${SRT_ORT_VERSION}/${ORT_ARCHIVE}")
        message(STATUS "Fetching ONNX Runtime C++ SDK v${SRT_ORT_VERSION}: ${ORT_URL}")
        FetchContent_Declare(
            onnxruntime_prebuilt
            URL ${ORT_URL}
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(onnxruntime_prebuilt)
        set(ONNXRUNTIME_ROOT "${onnxruntime_prebuilt_SOURCE_DIR}")
    endif()

    if(NOT ONNXRUNTIME_ROOT OR NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
        message(FATAL_ERROR
            "ONNX Runtime C++ headers not found. Pass -DONNXRUNTIME_ROOT=<path/to/onnxruntime> "
            "or enable -DSRT_FETCH_ORT=ON (or pass -DSRT_BUILD_ONNX=OFF to build decoder tests only)."
        )
    endif()

    find_library(ONNXRUNTIME_LIB
        NAMES onnxruntime
        PATHS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/lib64"
        NO_DEFAULT_PATH
        REQUIRED
    )
    message(STATUS "Using ONNX Runtime headers: ${ONNXRUNTIME_ROOT}/include")
    message(STATUS "Using ONNX Runtime library: ${ONNXRUNTIME_LIB}")

    add_library(srt_onnx_engine STATIC
        src/onnx_csl_engine.cpp
    )
    target_include_directories(srt_onnx_engine PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        "${ONNXRUNTIME_ROOT}/include"
    )
    target_link_libraries(srt_onnx_engine PUBLIC
        srt_decoder
        "${ONNXRUNTIME_LIB}"
    )
    if(MSVC)
        target_compile_options(srt_onnx_engine PRIVATE /W4 /utf-8 /O2)
    else()
        target_compile_options(srt_onnx_engine PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(srt_benchmark
        src/main_benchmark.cpp
    )
    target_link_libraries(srt_benchmark PRIVATE srt_onnx_engine)
    if(MSVC)
        target_compile_options(srt_benchmark PRIVATE /W4 /utf-8 /O2)
    else()
        target_compile_options(srt_benchmark PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    if(WIN32)
        file(GLOB ORT_DLLS "${ONNXRUNTIME_ROOT}/lib/*.dll")
        foreach(dll_file ${ORT_DLLS})
            add_custom_command(TARGET srt_benchmark POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${dll_file}"
                    "$<TARGET_FILE_DIR:srt_benchmark>"
            )
        endforeach()
    elseif(NOT APPLE)
        set_target_properties(srt_benchmark PROPERTIES
            BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
endif()

# ------------------------------------------------------------------------------
# 3. Unit Tests (CTest)
# ------------------------------------------------------------------------------
if(SRT_BUILD_TESTS)
    enable_testing()
    add_executable(test_ctc_decoder tests/test_ctc_decoder.cpp)
    target_link_libraries(test_ctc_decoder PRIVATE srt_decoder)
    if(MSVC)
        target_compile_options(test_ctc_decoder PRIVATE /W4 /utf-8 /O2)
    else()
        target_compile_options(test_ctc_decoder PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME test_ctc_decoder COMMAND test_ctc_decoder)
endif()
