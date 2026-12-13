// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <neural_perception/shared_bundle.h>
#include <neural_perception/runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
struct Allocations {
  std::vector<void*> pointers;
  ~Allocations() { for (void* p : pointers) cudaFree(p); }
  float* make(std::size_t n, float value = .25F) {
    float* pointer;
    scenefields::neural::detail::check(cudaMalloc(reinterpret_cast<void**>(&pointer), n * sizeof(float)));
    pointers.push_back(pointer);
    std::vector<float> data(n, value);
    scenefields::neural::detail::check(cudaMemcpy(pointer, data.data(), n*sizeof(float), cudaMemcpyHostToDevice));
    return pointer;
  }
};
void finite(const void* pointer, std::size_t n) {
  std::vector<float> data(n);
  scenefields::neural::detail::check(cudaMemcpy(data.data(), pointer, n*sizeof(float), cudaMemcpyDeviceToHost));
  for (float value : data) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite model output");
}
void state_smoke(cudaStream_t stream) {
  namespace npr = neural_perception::runtime;
  Allocations memory;
  float* depth = memory.make(720*1280, 2.F);
  npr::DepthTemporalState history(1);
  history.reset(stream);
  history.filter_depth(0, depth, stream);
  scenefields::neural::detail::check(cudaStreamSynchronize(stream));
  float sample;
  scenefields::neural::detail::check(cudaMemcpy(&sample, depth, sizeof(float), cudaMemcpyDeviceToHost));
  if (std::fabs(sample-2.F) > 1.e-6F) throw std::runtime_error("Depth history initialization failed");
  bool rejected = false;
  try { history.filter_depth(1, depth, stream); } catch (const std::out_of_range&) { rejected = true; }
  if (!rejected) throw std::runtime_error("Invalid depth view was accepted");
  npr::TrackerConfiguration config{45,300,-1,0,.03F,.20F,.70F,.70F};
  npr::TrackingState tracking(1, config);
  tracking.reset(stream);
  if (!tracking.detection_descriptors(0) || !tracking.detection_track_ids(0))
    throw std::runtime_error("Tracking state initialization failed");
  scenefields::neural::detail::check(cudaStreamSynchronize(stream));
}
}  // namespace

int main(int argc, char** argv) {
  namespace npr = neural_perception::runtime;
  if (argc != 2 && argc != 4) {
    std::cerr << "Pass state, or shared BUNDLE BATCH\n"; return 2;
  }
  cudaStream_t stream;
  scenefields::neural::detail::check(cudaStreamCreate(&stream));
  const std::string model(argv[1]);
  if (model == "state") {
    state_smoke(stream);
  } else {
    if (argc != 4) throw std::invalid_argument("Model smoke needs BUNDLE BATCH");
    const int batch = std::stoi(argv[3]);
    Allocations memory;
    const std::size_t image = static_cast<std::size_t>(batch)*720*1280;
    if (model == "shared" || model == "without_prior") {
      scenefields::neural::SharedBundle bundle(argv[2], batch,
          model == "shared" ? scenefields::neural::RobotPriorMode::WithPrior
                            : scenefields::neural::RobotPriorMode::WithoutPrior);
      const int candidates = bundle.object_candidates();
      const int objects = batch * npr::kObjectCapacity;
      const int object_mask_elements = objects * npr::kObjectMaskRoiSize * npr::kObjectMaskRoiSize;
      scenefields::neural::SharedBundle::Buffers b{
        memory.make(image*3), memory.make(image*3), memory.make(image), memory.make(image/4,1.F), memory.make(image/4*64),
        memory.make(image/16*64), memory.make(image/16*64),
        memory.make(batch*candidates), memory.make(batch*candidates*4),
        memory.make(batch*4), memory.make(batch), memory.make(objects*4),
        memory.make(objects*4), memory.make(object_mask_elements),
        memory.make(batch*4), memory.make(batch*neural_perception::runtime::kRobotMaskRoiSize*neural_perception::runtime::kRobotMaskRoiSize), memory.make(image/64*128)};
      std::vector<float> boxes(objects*4);
      for (std::size_t i=0; i<boxes.size(); i+=4) {
        boxes[i]=boxes[i+1]=.2F; boxes[i+2]=boxes[i+3]=.7F;
      }
      scenefields::neural::detail::check(cudaMemcpy(b.object_boxes, boxes.data(), boxes.size()*sizeof(float), cudaMemcpyHostToDevice));
      bundle.bind(b); bundle.enqueue_core(stream); bundle.wait_core(stream);
      bundle.enqueue_masks(stream); bundle.wait_masks(stream); bundle.finish();
      finite(b.disparity, image);
      finite(b.quality,batch*candidates); finite(b.object_mask_logits,object_mask_elements);
      finite(b.robot_mask_logits,batch*neural_perception::runtime::kRobotMaskRoiSize*neural_perception::runtime::kRobotMaskRoiSize);
    } else throw std::invalid_argument("Model must be shared or without_prior");
  }
  scenefields::neural::detail::check(cudaStreamDestroy(stream));
  std::cout << "PASS: " << model << " shared runtime\n";
}
