# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures")
endif()

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()

project(scenefields_mapper_runtime LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)
include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(WARP_NATIVE_INCLUDE_DIR "" CACHE PATH "Path to warp/native headers")
if(NOT WARP_NATIVE_INCLUDE_DIR)
  message(FATAL_ERROR "Set -DWARP_NATIVE_INCLUDE_DIR=/path/to/site-packages/warp/native")
endif()

add_library(scenefields_mapper_runtime SHARED
  src/c_api.cpp
  src/cubin_kernel.cpp
  src/device_scan.cu
  src/mapper_runtime.cpp
)
add_library(SceneFields::mapper_runtime ALIAS scenefields_mapper_runtime)
target_compile_definitions(scenefields_mapper_runtime PRIVATE SCENEFIELDS_MAPPER_RUNTIME_BUILD)

target_include_directories(scenefields_mapper_runtime
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_include_directories(scenefields_mapper_runtime SYSTEM PRIVATE ${WARP_NATIVE_INCLUDE_DIR})

target_link_libraries(scenefields_mapper_runtime
  PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
)

set_target_properties(scenefields_mapper_runtime PROPERTIES EXPORT_NAME mapper_runtime)
install(TARGETS scenefields_mapper_runtime EXPORT SceneFieldsMapperRuntimeTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT SceneFieldsMapperRuntimeTargets
  FILE SceneFieldsMapperRuntimeTargets.cmake
  NAMESPACE SceneFields::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SceneFieldsMapperRuntime
)
configure_package_config_file(
  cmake/SceneFieldsMapperRuntimeConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/SceneFieldsMapperRuntimeConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SceneFieldsMapperRuntime
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/SceneFieldsMapperRuntimeConfigVersion.cmake
  VERSION 0.1.0
  COMPATIBILITY SameMajorVersion
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/SceneFieldsMapperRuntimeConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/SceneFieldsMapperRuntimeConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SceneFieldsMapperRuntime
)
