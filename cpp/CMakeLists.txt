cmake_minimum_required(VERSION 3.16)
project(wafer_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ONNXRUNTIME_ROOT OR ONNXRUNTIME_ROOT STREQUAL "")
    if(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
        set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
    endif()
endif()

if(NOT ONNXRUNTIME_ROOT)
    message(FATAL_ERROR "ONNXRUNTIME_ROOT not set. Pass -DONNXRUNTIME_ROOT=/path/to/ort or set env var.")
endif()

set(ORT_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
set(ORT_LIB_DIR "${ONNXRUNTIME_ROOT}/lib")

find_library(ORT_LIBRARY
    NAMES onnxruntime
    PATHS "${ORT_LIB_DIR}"
    NO_DEFAULT_PATH
)

if(NOT ORT_LIBRARY)
    message(FATAL_ERROR "Could not find libonnxruntime in ${ORT_LIB_DIR}")
endif()

add_executable(wafer_infer src/main.cpp)
target_include_directories(wafer_infer PRIVATE "${ORT_INCLUDE_DIR}")
target_link_libraries(wafer_infer PRIVATE "${ORT_LIBRARY}")
target_compile_options(wafer_infer PRIVATE -O3 -Wall -Wextra)

set_target_properties(wafer_infer PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}"
    INSTALL_RPATH "${ORT_LIB_DIR}"
)
