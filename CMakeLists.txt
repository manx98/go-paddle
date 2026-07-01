cmake_minimum_required(VERSION 3.16)
project(paddle_ocr_mnn LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ----------------------------------------------------------------------------
# Dependencies
# ----------------------------------------------------------------------------

# OpenCV (system)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# MNN (built as subdirectory)
set(MNN_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_CONVERTER OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_QUANTOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_OPENCV OFF CACHE BOOL "" FORCE)
set(MNN_USE_SSE ON CACHE BOOL "" FORCE)
set(MNN_SEP_BUILD OFF CACHE BOOL "" FORCE)
# Vulkan / OpenCL GPU backends (dlopen system libs at runtime)
set(MNN_VULKAN ON CACHE BOOL "" FORCE)
set(MNN_OPENCL ON CACHE BOOL "" FORCE)
set(MNN_USE_SYSTEM_LIB OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/MNN EXCLUDE_FROM_ALL)

# Clipper (vendored)
add_library(clipper STATIC
        third_party/clipper/clipper.cpp
)
target_include_directories(clipper PUBLIC third_party/clipper)

# ----------------------------------------------------------------------------
# paddle_ocr_mnn core library
# ----------------------------------------------------------------------------

add_library(paddle_ocr_mnn_core STATIC
        src/mnn_engine.cpp
        src/preprocess_op.cpp
        src/postprocess_op.cpp
        src/ocr_det.cpp
        src/ocr_rec.cpp
        src/utility.cpp
        src/paddleocr.cpp
)

target_include_directories(paddle_ocr_mnn_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/MNN/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(paddle_ocr_mnn_core
        PUBLIC
        MNN
        ${OpenCV_LIBS}
        PRIVATE
        clipper
)

# ----------------------------------------------------------------------------
# Demo executable
# ----------------------------------------------------------------------------

add_executable(paddle_ocr_demo main.cpp)
target_link_libraries(paddle_ocr_demo PRIVATE paddle_ocr_mnn_core)