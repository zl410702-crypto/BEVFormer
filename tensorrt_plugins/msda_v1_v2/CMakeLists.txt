find_package(CUDAToolkit REQUIRED)
find_path(CUDNN_INCLUDE_DIR cudnn.h
  HINTS "${TENSORRT_ROOT}/include" ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)

add_library(bevformer_msda_v1v2 SHARED
  multiScaleDeformableAttnPlugin.cpp
  multiScaleDeformableAttnKernel.cu)
target_compile_features(bevformer_msda_v1v2 PRIVATE cxx_std_14)
target_include_directories(bevformer_msda_v1v2 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/common"
  "${TENSORRT_INCLUDE_DIR}" "${CUDNN_INCLUDE_DIR}")
target_link_libraries(bevformer_msda_v1v2 PRIVATE
  "${NVINFER_LIBRARY}" "${NVINFER_PLUGIN_LIBRARY}" CUDA::cudart)
set_target_properties(bevformer_msda_v1v2 PROPERTIES
  CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
install(TARGETS bevformer_msda_v1v2 LIBRARY DESTINATION lib)
