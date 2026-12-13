// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace neural_perception::runtime {
int tensorrt_version();
struct EngineTensor {
  std::string name;
  std::vector<std::int64_t> shape;
  int data_type;
  bool input;
};

// A fixed-shape engine consuming caller-owned CUDA buffers. It owns no sensors,
// robot model, controller, or image preprocessing policy.
class EngineExecutor {
 public:
  explicit EngineExecutor(const std::string& engine_path, int device = 0);
  ~EngineExecutor();
  EngineExecutor(const EngineExecutor&) = delete;
  EngineExecutor& operator=(const EngineExecutor&) = delete;
  const std::vector<EngineTensor>& tensors() const;
  void bind(const std::string& name, void* device_buffer);
  void enqueue(cudaStream_t stream);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
