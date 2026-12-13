# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.24)
  project(neural_perception_runtime LANGUAGES CXX CUDA)
endif()

find_package(CUDAToolkit REQUIRED)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(SCENEFIELDS_NEURAL_TENSORRT "Build the camera-independent TensorRT executor" OFF)

add_library(
    neural_perception_runtime STATIC
    src/postprocess.cu
    src/multiview.cu
    src/state.cu
    src/temporal.cu)
target_include_directories(
    neural_perception_runtime PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
add_library(SceneFields::neural_runtime ALIAS neural_perception_runtime)
target_link_libraries(neural_perception_runtime PUBLIC CUDA::cudart)
target_compile_features(neural_perception_runtime PUBLIC cxx_std_17)
target_compile_options(
    neural_perception_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
set_target_properties(
    neural_perception_runtime PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
install(TARGETS neural_perception_runtime EXPORT SceneFieldsNeuralRuntimeTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT SceneFieldsNeuralRuntimeTargets NAMESPACE SceneFields::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SceneFieldsNeuralRuntime)
set_target_properties(neural_perception_runtime PROPERTIES EXPORT_NAME neural_runtime)
configure_package_config_file(SceneFieldsNeuralRuntimeConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/SceneFieldsNeuralRuntimeConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SceneFieldsNeuralRuntime)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/SceneFieldsNeuralRuntimeConfig.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SceneFieldsNeuralRuntime)

if(SCENEFIELDS_NEURAL_TENSORRT)
  add_subdirectory(plugins/segmentation)
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATH_SUFFIXES x86_64-linux-gnu REQUIRED)
  find_library(TENSORRT_LIBRARY nvinfer REQUIRED)
  if(NOT TARGET TensorRT::nvinfer)
    add_library(TensorRT::nvinfer UNKNOWN IMPORTED GLOBAL)
    set_target_properties(TensorRT::nvinfer PROPERTIES
      IMPORTED_LOCATION "${TENSORRT_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${TENSORRT_INCLUDE_DIR}")
  endif()
  add_library(scenefields_neural_engine STATIC src/engine.cpp)
  target_include_directories(scenefields_neural_engine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(scenefields_neural_engine PUBLIC CUDA::cudart TensorRT::nvinfer ${CMAKE_DL_LIBS})
  target_compile_features(scenefields_neural_engine PUBLIC cxx_std_17)
  set_target_properties(scenefields_neural_engine PROPERTIES
    EXPORT_NAME neural_engine POSITION_INDEPENDENT_CODE ON)
  add_library(SceneFields::neural_engine ALIAS scenefields_neural_engine)
  install(TARGETS scenefields_neural_engine EXPORT SceneFieldsNeuralRuntimeTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

option(SCENEFIELDS_NEURAL_BUILD_TESTS "Build neural runtime tests" OFF)
if(SCENEFIELDS_NEURAL_BUILD_TESTS)
  add_executable(neural_perception_multiview_gates tests/multiview_gates_test.cu)
  target_include_directories(neural_perception_multiview_gates PRIVATE include)
  target_link_libraries(neural_perception_multiview_gates PRIVATE CUDA::cudart)
  if(SCENEFIELDS_NEURAL_TENSORRT)
    add_executable(scenefields_neural_engine_smoke tests/engine_smoke.cpp)
    target_link_libraries(scenefields_neural_engine_smoke PRIVATE scenefields_neural_engine)
    add_executable(scenefields_model_bundle_smoke tests/model_bundle_smoke.cpp)
    target_include_directories(scenefields_model_bundle_smoke PRIVATE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(scenefields_model_bundle_smoke PRIVATE
      neural_perception_runtime SceneFields::neural_engine)
  endif()
endif()
