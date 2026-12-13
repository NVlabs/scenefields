# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(scenefields LANGUAGES CXX CUDA)

option(SCENEFIELDS_BUILD_MAPPER "Build the independent mapper runtime" ON)
option(SCENEFIELDS_BUILD_NEURAL "Build the independent neural runtime" ON)

if(SCENEFIELDS_BUILD_MAPPER)
  add_subdirectory(cpp_runtime/mapper)
endif()
if(SCENEFIELDS_BUILD_NEURAL)
  add_subdirectory(cpp_runtime/neural)
endif()

# SceneFields visualization examples use Viser.
