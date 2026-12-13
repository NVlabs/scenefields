// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>

#include <cuda_runtime_api.h>

namespace neural_perception::runtime {

// Fixed contract of the released 720x1280 models. Keeping these values beside the
// model prevents deployment consumers from duplicating P2 and mask geometry.
constexpr int kImageHeight = 720;
constexpr int kImageWidth = 1280;
constexpr int kFeatureChannels = 64;
constexpr int kFeatureHeight = kImageHeight / 2;
constexpr int kFeatureWidth = kImageWidth / 2;
// Canonical postprocessed layout: 24 object detections.
// Object ROIs are upsampled from 56 to the 112-pixel tracking layout.
// Robot masks retain their independent 256-pixel decoder output.
constexpr int kObjectCapacity = 24;
constexpr int kObjectMaskRoiSize = 56;
constexpr int kMaskRoiSize = 112;
constexpr int kRobotMaskRoiSize = 256;
constexpr int kDetectionCapacity = kObjectCapacity;
constexpr int kTrackCapacity = 64;
constexpr int kDescriptorElements = 4 * kFeatureChannels;
constexpr int kMultiviewRegistryCapacity = 256;

struct TrackerConfiguration {
  std::int32_t maximum_missed_frames;
  std::int32_t focused_maximum_missed_frames;
  std::int32_t focused_track_id;
  std::int32_t reserved;
  float minimum_iou;
  float base_center_distance;
  float maximum_center_distance;
  float minimum_feature_similarity;
};

struct DepthTemporalConfiguration {
  float current_weight{0.50F};
  float absolute_change_threshold_m{0.03F};
  float relative_change_threshold{0.03F};
};

// Independent metric-depth history; reset on the caller's stream before use.
class DepthTemporalState {
 public:
  explicit DepthTemporalState(int view_count, const DepthTemporalConfiguration& configuration = {});
  ~DepthTemporalState();
  DepthTemporalState(const DepthTemporalState&) = delete;
  DepthTemporalState& operator=(const DepthTemporalState&) = delete;
  void filter_depth(int view, float* depth, cudaStream_t stream);
  void reset(cudaStream_t stream);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Camera-local object tracking owns no depth history or stereo model.
class TrackingState {
 public:
  explicit TrackingState(
      int view_count,
      const TrackerConfiguration& tracker_configuration);
  ~TrackingState();

  TrackingState(const TrackingState&) = delete;
  TrackingState& operator=(const TrackingState&) = delete;

  void track(
      int view,
      const float* detection_boxes_xyxy,
      const float* detection_mask_boxes_xyxy,
      const std::int32_t* detection_valid,
      const std::int32_t* detection_classes,
      const float* p2_features,
      const float* detection_mask_probabilities,
      cudaStream_t stream);
  void set_tracker_configuration(
      const TrackerConfiguration& configuration, cudaStream_t stream);
  void reset(cudaStream_t stream);

  float* detection_descriptors(int view) const;
  std::int32_t* detection_track_ids(int view) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Own calibrated two-camera projection scratch and the persistent mapping from
// camera-local tracks to one global instance namespace.
class MultiviewAssociation {
 public:
  MultiviewAssociation();
  ~MultiviewAssociation();

  MultiviewAssociation(const MultiviewAssociation&) = delete;
  MultiviewAssociation& operator=(const MultiviewAssociation&) = delete;

  void set_calibration(
      const float* intrinsics,
      const float* source_from_target,
      cudaStream_t stream);
  void associate(
      const float* depth_by_view,
      const float* object_boxes_xyxy,
      const float* object_scores,
      const std::int32_t* object_valid,
      const std::int32_t* object_classes,
      const float* object_mask_roi_logits,
      const float* object_tracking_descriptors,
      const std::int32_t* view0_track_ids,
      const std::int32_t* view1_track_ids,
      cudaStream_t stream);
  void reset(cudaStream_t stream);

  const std::int32_t* source_indices() const;
  const float* dense_mask_iou() const;
  const float* p2_similarity() const;
  const float* association_score() const;
  const std::int32_t* global_track_ids() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Gated temporal filtering keeps current geometry responsive while reducing
// frame-to-frame stereo noise. State is an equally sized persistent CUDA
// buffer owned by the calling native runtime.
void launch_temporal_depth_filter(
    float* depth,
    float* depth_history,
    int height,
    int width,
    float current_weight,
    float absolute_change_threshold,
    float relative_change_threshold,
    cudaStream_t stream);

// Pool mask-weighted P2 descriptors and associate detections to persistent
// camera-local tracks. All inputs, outputs, and state remain on CUDA.
void launch_track_objects(
    const float* detection_boxes_xyxy,
    const float* detection_mask_boxes_xyxy,
    const std::int32_t* detection_valid,
    const std::int32_t* detection_classes,
    const float* p2_features,
    const float* detection_mask_probabilities,
    float* detection_descriptors,
    float* association_scores,
    float* track_boxes_xyxy,
    float* track_velocity_xyxy,
    float* track_descriptors,
    std::int32_t* track_classes,
    std::int32_t* track_ids,
    std::int32_t* track_missed,
    std::int32_t* next_track_id,
    std::int32_t* detection_track_ids,
    const TrackerConfiguration* configuration,
    int detection_count,
    int track_capacity,
    cudaStream_t stream);

// Build target-to-source reprojection for two calibrated cameras. Intrinsics
// are [2,3,3], transforms are source_from_target [2,4,4], and depth is
// [2,720,1280], all row-major and resident on CUDA.
void launch_build_calibrated_projection_grid(
    const float* depth_by_view,
    const float* intrinsics,
    const float* source_from_target,
    float* projection_grid,
    std::int32_t* projection_in_bounds,
    cudaStream_t stream);

// Match two sets of kDetectionCapacity detections using mask reprojection and P2
// appearance. The output source indices and diagnostic matrices are CUDA
// buffers with shapes [2,K] and [2,K,K], K = kDetectionCapacity.
void launch_project_and_associate_masks(
    const float* projection_grid,
    const std::int32_t* projection_in_bounds,
    const float* object_boxes_xyxy,
    const float* object_scores,
    const std::int32_t* object_valid,
    const std::int32_t* object_classes,
    const float* object_mask_roi_logits,
    const float* object_tracking_descriptors,
    float* projected_masks,
    float* projected_boxes_xyxy,
    float* projected_mask_support,
    std::int32_t* projected_valid,
    std::int32_t* source_indices,
    float* pair_dense_mask_iou,
    float* pair_p2_similarity,
    float* pair_association_score,
    cudaStream_t stream);

// Convert camera-local temporal IDs into one persistent global namespace.
void launch_unify_multiview_track_ids(
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    const std::int32_t* object_valid,
    const std::int32_t* object_classes,
    const std::int32_t* source_indices,
    std::int32_t* registry_local_track_ids,
    std::int32_t* registry_global_track_ids,
    std::int32_t* registry_last_seen,
    std::int32_t* next_global_track_id,
    int frame_index,
    int registry_capacity,
    std::int32_t* unified_track_ids,
    cudaStream_t stream);

}  // namespace neural_perception::runtime
