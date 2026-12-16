cmake_minimum_required(VERSION 3.18)
project(bevformer_tensorrt LANGUAGES CXX CUDA)

option(BEVFORMER_BUILD_V1_V2 "Build the V1/V2 MSDA plugin" ON)
add_subdirectory(ms_deformable_attention)
if(BEVFORMER_BUILD_V1_V2)
  add_subdirectory(msda_v1_v2)
endif()
