// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model_contract.h"
#include "model_engine.h"
#include "runtime.h"

namespace scenefields::neural {
// One shared stereo/segmentation core, then caller-selected ROI mask decoding.
class SharedBundle {
 public:
  struct Buffers {
    void *left_rgb, *right_rgb, *disparity, *robot_sphere, *p2, *object_p4,
        *robot_p4;
    void *quality, *candidate_boxes, *robot_box, *robot_score, *object_boxes;
    void *object_mask_boxes, *object_mask_logits, *robot_mask_boxes,
        *robot_mask_logits;
    void* mask_p8;
  };
  SharedBundle(const std::filesystem::path& directory, int batch,
               RobotPriorMode mode = RobotPriorMode::WithPrior)
      : core_(directory / engine_filenames(ModelKind::Shared, batch, mode)[0]),
        masks_(directory / engine_filenames(ModelKind::Shared, batch, mode)[1]),
        mode_(mode) {
    using M = detail::TensorMode;
    using neural_perception::runtime::kObjectCapacity;
    using neural_perception::runtime::kObjectMaskRoiSize;
    core_.require("left_rgb", M::Input, {batch, 3, 720, 1280});
    core_.require("right_rgb", M::Input, {batch, 3, 720, 1280});
    core_.require("disparity", M::Output, {batch, 1, 720, 1280});
    if (mode_ == RobotPriorMode::WithPrior)
      core_.require("robot_sphere", M::Input, {batch, 360, 640});
    core_.require("left_p2", M::Output, {batch, 64, 360, 640});
    core_.require("object_p4", M::Output, {batch, 64, 180, 320});
    core_.require("robot_p4", M::Output, {batch, 64, 180, 320});
    core_.require("object_quality_logits", M::Output,
                  {batch, object_candidates(), 1});
    core_.require("object_candidate_boxes", M::Output,
                  {batch, object_candidates(), 4});
    core_.require("robot_box", M::Output, {batch, 1, 4});
    core_.require("robot_score", M::Output, {batch});
    masks_.require("left_p2", M::Input, {batch, 64, 360, 640});
    masks_.require("object_p4", M::Input, {batch, 64, 180, 320});
    masks_.require("robot_p4", M::Input, {batch, 64, 180, 320});
    if (mode_ == RobotPriorMode::WithPrior)
      masks_.require("robot_sphere", M::Input, {batch, 360, 640});
    masks_.require("object_boxes", M::Input, {batch, kObjectCapacity, 4});
    masks_.require("robot_box", M::Input, {batch, 1, 4});
    masks_.require("object_mask_boxes", M::Output, {batch, kObjectCapacity, 4});
    masks_.require("object_mask_logits", M::Output,
                   {batch, kObjectCapacity, kObjectMaskRoiSize, kObjectMaskRoiSize});
    masks_.require("robot_mask_boxes", M::Output, {batch, 1, 4});
    masks_.require("robot_mask_logits", M::Output,
                   {batch, 1, neural_perception::runtime::kRobotMaskRoiSize,
                    neural_perception::runtime::kRobotMaskRoiSize});
    core_.require("mask_p8", M::Output, {batch, 128, 90, 160});
    masks_.require("mask_p8", M::Input, {batch, 128, 90, 160});
    core_.require_count(mode_ == RobotPriorMode::WithPrior ? 12 : 11);
    masks_.require_count(mode_ == RobotPriorMode::WithPrior ? 11 : 10);
  }
  void bind(const Buffers& b) {
    core_.bind("left_rgb", b.left_rgb);
    core_.bind("right_rgb", b.right_rgb);
    core_.bind("disparity", b.disparity);
    if (mode_ == RobotPriorMode::WithPrior)
      core_.bind("robot_sphere", b.robot_sphere);
    core_.bind("left_p2", b.p2);
    core_.bind("object_p4", b.object_p4);
    core_.bind("robot_p4", b.robot_p4);
    core_.bind("object_quality_logits", b.quality);
    core_.bind("object_candidate_boxes", b.candidate_boxes);
    core_.bind("robot_box", b.robot_box);
    core_.bind("robot_score", b.robot_score);
    core_.bind("mask_p8", b.mask_p8);
    masks_.bind("mask_p8", b.mask_p8);
    masks_.bind("left_p2", b.p2);
    masks_.bind("object_p4", b.object_p4);
    masks_.bind("robot_p4", b.robot_p4);
    if (mode_ == RobotPriorMode::WithPrior)
      masks_.bind("robot_sphere", b.robot_sphere);
    masks_.bind("object_boxes", b.object_boxes);
    masks_.bind("robot_box", b.robot_box);
    masks_.bind("object_mask_boxes", b.object_mask_boxes);
    masks_.bind("object_mask_logits", b.object_mask_logits);
    masks_.bind("robot_mask_boxes", b.robot_mask_boxes);
    masks_.bind("robot_mask_logits", b.robot_mask_logits);
  }
  void enqueue_core(cudaStream_t stream) { core_.enqueue(stream); }
  void enqueue_masks(cudaStream_t stream) { masks_.enqueue(stream); }
  void wait_core(cudaStream_t stream) { core_.wait(stream); }
  void wait_masks(cudaStream_t stream) { masks_.wait(stream); }
  void finish() noexcept {
    core_.finish();
    masks_.finish();
  }
  int object_candidates() const { return 57600; }

 private:
  detail::ModelEngine core_, masks_;
  RobotPriorMode mode_;
};
}  // namespace scenefields::neural
