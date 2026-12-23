cmake_minimum_required(VERSION 3.18)
project(bevformer_msda_plugin LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

option(BEVFORMER_MSDA_DEBUG "Print configured MSDA tensor contracts" OFF)
option(BEVFORMER_MSDA_BUILD_TESTS "Build plugin serialization test" ON)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TENSORRT_ROOT "" CACHE PATH "TensorRT installation for the target architecture")
if(NOT TENSORRT_ROOT)
  message(FATAL_ERROR "Set TENSORRT_ROOT to the TensorRT installation root")
endif()
find_path(TENSORRT_INCLUDE_DIR NvInferVersion.h
  HINTS "${TENSORRT_ROOT}/include" "${TENSORRT_ROOT}/include/x86_64-linux-gnu"
        "${TENSORRT_ROOT}/include/aarch64-linux-gnu" NO_DEFAULT_PATH REQUIRED)
set(TRT_LIBRARY_DIRS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64"
    "${TENSORRT_ROOT}/lib/x86_64-linux-gnu" "${TENSORRT_ROOT}/lib/aarch64-linux-gnu")
find_library(NVINFER_LIBRARY nvinfer HINTS ${TRT_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
find_library(NVONNXPARSER_LIBRARY nvonnxparser HINTS ${TRT_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
find_library(NVINFER_PLUGIN_LIBRARY nvinfer_plugin HINTS ${TRT_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
file(READ "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" TRT_VERSION_HEADER)
if(NOT TRT_VERSION_HEADER MATCHES "NV_TENSORRT_MAJOR 8")
  message(FATAL_ERROR "This build uses TensorRT 8 APIs")
endif()
set(BEVFORMER_TRT_VERSION "" CACHE STRING "Optional exact version, e.g. 8.4.12.5")
if(BEVFORMER_TRT_VERSION)
  foreach(part MAJOR MINOR PATCH BUILD)
    string(REGEX MATCH "NV_TENSORRT_${part} +([0-9]+)" _ "${TRT_VERSION_HEADER}")
    set(TRT_${part} "${CMAKE_MATCH_1}")
  endforeach()
  set(TRT_VERSION "${TRT_MAJOR}.${TRT_MINOR}.${TRT_PATCH}.${TRT_BUILD}")
  if(NOT TRT_VERSION STREQUAL BEVFORMER_TRT_VERSION)
    message(FATAL_ERROR "Expected TensorRT ${BEVFORMER_TRT_VERSION}, found ${TRT_VERSION}")
  endif()
endif()

add_library(bevformer_msda_plugin SHARED
  base_shared_sca_plugin.cpp
  ms_deformable_attention_plugin.cpp
  ms_deformable_attention_kernel.cu)
target_include_directories(bevformer_msda_plugin PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${TENSORRT_INCLUDE_DIR}")
target_link_libraries(bevformer_msda_plugin PRIVATE "${NVINFER_LIBRARY}" CUDA::cudart)
if(BEVFORMER_MSDA_DEBUG)
  target_compile_definitions(bevformer_msda_plugin PRIVATE
    BEVFORMER_MSDA_DEBUG=1)
endif()
set_target_properties(bevformer_msda_plugin PROPERTIES
  OUTPUT_NAME ms_deformable_attention_plugin
  CUDA_SEPARABLE_COMPILATION ON)

install(TARGETS bevformer_msda_plugin LIBRARY DESTINATION lib)

add_executable(build_bevformer_fp32_engine build_bevformer_fp32_engine.cpp)
target_include_directories(build_bevformer_fp32_engine PRIVATE
  "${TENSORRT_INCLUDE_DIR}")
target_link_libraries(build_bevformer_fp32_engine PRIVATE
  "${NVINFER_LIBRARY}" "${NVONNXPARSER_LIBRARY}" CUDA::cudart dl)
install(TARGETS build_bevformer_fp32_engine RUNTIME DESTINATION bin)

add_executable(build_bevformer_stateful_int8_engine
  build_bevformer_stateful_int8_engine.cpp
  stateful_int8_calibrator.cpp)
target_include_directories(build_bevformer_stateful_int8_engine PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${TENSORRT_INCLUDE_DIR}")
target_link_libraries(build_bevformer_stateful_int8_engine PRIVATE
  "${NVINFER_LIBRARY}" "${NVONNXPARSER_LIBRARY}"
  "${NVINFER_PLUGIN_LIBRARY}" CUDA::cudart dl)
install(TARGETS build_bevformer_stateful_int8_engine RUNTIME DESTINATION bin)

if(BEVFORMER_MSDA_BUILD_TESTS)
  add_executable(test_msda_plugin_serialization
    validation/test_plugin_serialization.cpp)
  target_link_libraries(test_msda_plugin_serialization PRIVATE
    bevformer_msda_plugin CUDA::cudart)
endif()
