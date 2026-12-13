// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model_engine.h"
namespace scenefields::neural {
// Generic caller-supplied depth engine for occasional external HQ refresh.
// This is not a packaged SceneFields model or a normal perception bundle.
class DepthEngine {
 public:
  struct Buffers { void *left_rgb, *right_rgb, *disparity; };
  DepthEngine(const std::filesystem::path& path, int batch,
              const char* left="left", const char* right="right")
      : engine_(path), left_(left), right_(right) {
    using M=detail::TensorMode;
    engine_.require(left_.c_str(),M::Input,{batch,3,720,1280});
    engine_.require(right_.c_str(),M::Input,{batch,3,720,1280});
    engine_.require("disparity",M::Output,{batch,1,720,1280});
    engine_.require_count(3);
  }
  void bind(const Buffers& b) {
    engine_.bind(left_.c_str(),b.left_rgb);engine_.bind(right_.c_str(),b.right_rgb);
    engine_.bind("disparity",b.disparity);
  }
  void enqueue(cudaStream_t stream) {engine_.enqueue(stream);}
 private:
  detail::ModelEngine engine_;
  std::string left_,right_;
};
}
