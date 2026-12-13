# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(scenefields_stereo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
find_package(CUDAToolkit REQUIRED)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
          HINTS /usr/include/x86_64-linux-gnu REQUIRED)
find_library(TENSORRT_LIBRARY nvinfer
             HINTS /usr/lib/x86_64-linux-gnu REQUIRED)

add_library(scenefields_stereo SHARED stereo_plugins.cu)
target_include_directories(scenefields_stereo PRIVATE ${TENSORRT_INCLUDE_DIR})
target_link_libraries(scenefields_stereo PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart)
# Preserve the tested arithmetic order and interpolation rounding.
target_compile_options(scenefields_stereo PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
install(TARGETS scenefields_stereo LIBRARY DESTINATION .)
