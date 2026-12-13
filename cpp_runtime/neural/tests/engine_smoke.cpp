// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <neural_perception/engine.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "Pass a fixed-shape FP32 core engine\n"; return 2; }
  neural_perception::runtime::EngineExecutor engine(argv[1]);
  cudaStream_t stream;
  check(cudaStreamCreate(&stream));
  bool unbound_rejected = false;
  try { engine.enqueue(stream); } catch (const std::runtime_error&) { unbound_rejected = true; }
  if (!unbound_rejected) throw std::runtime_error("Unbound enqueue was accepted");
  std::vector<void*> buffers;
  std::vector<std::size_t> counts;
  for (const auto& tensor : engine.tensors()) {
    if (tensor.data_type != 0) throw std::runtime_error("Smoke input engine must have FP32 I/O");
    std::size_t count = 1;
    for (auto dimension : tensor.shape) count *= dimension;
    void* buffer;
    check(cudaMalloc(&buffer, count * sizeof(float)));
    if (tensor.input) {
      const float value = tensor.name.find("sphere") != std::string::npos ? 1.0F : 0.25F;
      std::vector<float> host(count, value);
      check(cudaMemcpy(buffer, host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    }
    engine.bind(tensor.name, buffer);
    buffers.push_back(buffer); counts.push_back(count);
  }
  engine.enqueue(stream);
  check(cudaStreamSynchronize(stream));
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (!engine.tensors()[i].input) {
      std::vector<float> host(counts[i]);
      check(cudaMemcpy(host.data(), buffers[i], counts[i] * sizeof(float), cudaMemcpyDeviceToHost));
      for (float value : host) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite output");
    }
    check(cudaFree(buffers[i]));
  }
  check(cudaStreamDestroy(stream));
  std::cout << "PASS: caller-owned buffers, missing bindings rejected, finite inference\n";
}
