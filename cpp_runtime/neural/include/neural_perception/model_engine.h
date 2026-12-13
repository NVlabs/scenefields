// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "engine.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace scenefields::neural::detail {
inline void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline std::string batch_suffix(int batch) {
  if (batch != 1 && batch != 2) throw std::invalid_argument("SceneFields supports batch 1 or 2");
  return batch == 1 ? "" : "_b2";
}
enum class TensorMode { Input, Output };

// EngineExecutor is the single owner of TensorRT runtime, engine and context.
// This layer adds model-contract checks and caller-stream completion events.
class ModelEngine {
 public:
  explicit ModelEngine(const std::filesystem::path& path) : engine_(path.string()) {
    check(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
  }
  ~ModelEngine() { finish(); if (ready_) cudaEventDestroy(ready_); }
  ModelEngine(const ModelEngine&) = delete;
  ModelEngine& operator=(const ModelEngine&) = delete;
  void require(const char* name, TensorMode mode, std::initializer_list<int> dimensions) const {
    for (const auto& tensor : engine_.tensors()) {
      if (tensor.name != name) continue;
      // EngineTensor data_type uses TensorRT's stable enum: FLOAT is zero.
      if (tensor.data_type == 0 && tensor.input == (mode == TensorMode::Input) &&
          tensor.shape.size() == dimensions.size() &&
          std::equal(tensor.shape.begin(), tensor.shape.end(), dimensions.begin())) return;
      break;
    }
    throw std::runtime_error(std::string("SceneFields tensor contract mismatch: ") + name);
  }
  void require_count(int count) const {
    if (engine_.tensors().size() != static_cast<std::size_t>(count))
      throw std::runtime_error("Unexpected SceneFields model IO");
  }
  void bind(const char* name, void* pointer) { engine_.bind(name, pointer); }
  void enqueue(cudaStream_t stream) {
    engine_.enqueue(stream);
    check(cudaEventRecordWithFlags(ready_, stream, capturing(stream) ? cudaEventRecordExternal : 0));
  }
  void wait(cudaStream_t stream) {
    check(cudaStreamWaitEvent(stream, ready_, capturing(stream) ? cudaEventWaitExternal : 0));
  }
  void finish() noexcept { if (ready_) cudaEventSynchronize(ready_); }
 private:
  static bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    check(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
  }
  neural_perception::runtime::EngineExecutor engine_;
  cudaEvent_t ready_ = nullptr;
};
}  // namespace scenefields::neural::detail
