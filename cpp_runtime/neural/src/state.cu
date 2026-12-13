// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "neural_perception/runtime.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace neural_perception::runtime {
namespace {

void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(action) + ": " + cudaGetErrorString(status));
  }
}

class DeviceAllocation {
 public:
  explicit DeviceAllocation(std::size_t bytes) : bytes_(bytes) {
    check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&pointer_), bytes_),
        "allocate neural perception temporal state");
  }

  ~DeviceAllocation() {
    if (pointer_ != nullptr) cudaFree(pointer_);
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  template <typename T>
  T* as() const {
    return static_cast<T*>(pointer_);
  }

  void clear(int value, cudaStream_t stream) const {
    check_cuda(
        cudaMemsetAsync(pointer_, value, bytes_, stream),
        "clear neural perception temporal state");
  }

 private:
  void* pointer_{nullptr};
  std::size_t bytes_{0};
};

__global__ void fill_int_kernel(std::int32_t* values, int count, int value) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) values[index] = value;
}

void fill_int(
    std::int32_t* values, int count, int value, cudaStream_t stream) {
  constexpr int threads = 256;
  fill_int_kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(
      values, count, value);
}

void validate_view(int view, int view_count) {
  if (view < 0 || view >= view_count) {
    throw std::out_of_range("neural perception view index is out of range");
  }
}

}  // namespace

struct DepthTemporalState::Impl {
  Impl(int count, const DepthTemporalConfiguration& config)
      : view_count(count), configuration(config),
        history(count * kImageHeight * kImageWidth * sizeof(float)) {}
  int view_count;
  DepthTemporalConfiguration configuration;
  DeviceAllocation history;
};

DepthTemporalState::DepthTemporalState(int view_count, const DepthTemporalConfiguration& configuration) {
  if (view_count < 1 || view_count > 2)
    throw std::invalid_argument("Depth state supports one or two views");
  impl_ = std::make_unique<Impl>(view_count, configuration);
}
DepthTemporalState::~DepthTemporalState() = default;
void DepthTemporalState::reset(cudaStream_t stream) { impl_->history.clear(0, stream); }
void DepthTemporalState::filter_depth(int view, float* depth, cudaStream_t stream) {
  validate_view(view, impl_->view_count);
  launch_temporal_depth_filter(
      depth, impl_->history.as<float>() + view * kImageHeight * kImageWidth,
      kImageHeight, kImageWidth, impl_->configuration.current_weight,
      impl_->configuration.absolute_change_threshold_m,
      impl_->configuration.relative_change_threshold, stream);
}

struct TrackingState::Impl {
  Impl(
      int requested_view_count,
      const TrackerConfiguration& tracker_configuration)
      : view_count(requested_view_count),
        detection_descriptors(
            requested_view_count * kDetectionCapacity * kDescriptorElements *
            sizeof(float)),
        association_scores(
            requested_view_count * kTrackCapacity * kDetectionCapacity *
            sizeof(float)),
        track_boxes(
            requested_view_count * kTrackCapacity * 4 * sizeof(float)),
        track_velocity(
            requested_view_count * kTrackCapacity * 4 * sizeof(float)),
        track_descriptors(
            requested_view_count * kTrackCapacity * kDescriptorElements *
            sizeof(float)),
        track_classes(
            requested_view_count * kTrackCapacity * sizeof(std::int32_t)),
        track_ids(
            requested_view_count * kTrackCapacity * sizeof(std::int32_t)),
        track_missed(
            requested_view_count * kTrackCapacity * sizeof(std::int32_t)),
        next_track_id(requested_view_count * sizeof(std::int32_t)),
        detection_track_ids(
            requested_view_count * kDetectionCapacity * sizeof(std::int32_t)),
        tracker_configuration(sizeof(TrackerConfiguration)) {
    if (view_count < 1 || view_count > 2) {
      throw std::invalid_argument(
          "neural perception temporal state supports one or two views");
    }
    check_cuda(
        cudaMemcpy(
            this->tracker_configuration.as<TrackerConfiguration>(),
            &tracker_configuration,
            sizeof(TrackerConfiguration),
            cudaMemcpyHostToDevice),
        "initialize neural perception tracker configuration");
  }

  int view_count;
  DeviceAllocation detection_descriptors;
  DeviceAllocation association_scores;
  DeviceAllocation track_boxes;
  DeviceAllocation track_velocity;
  DeviceAllocation track_descriptors;
  DeviceAllocation track_classes;
  DeviceAllocation track_ids;
  DeviceAllocation track_missed;
  DeviceAllocation next_track_id;
  DeviceAllocation detection_track_ids;
  DeviceAllocation tracker_configuration;
};

TrackingState::TrackingState(
    int view_count,
    const TrackerConfiguration& tracker_configuration)
{
  if (view_count < 1 || view_count > 2)
    throw std::invalid_argument("Tracking state supports one or two views");
  impl_ = std::make_unique<Impl>(view_count, tracker_configuration);
}

TrackingState::~TrackingState() = default;

void TrackingState::track(
    int view,
    const float* detection_boxes_xyxy,
    const float* detection_mask_boxes_xyxy,
    const std::int32_t* detection_valid,
    const std::int32_t* detection_classes,
    const float* p2_features,
    const float* detection_mask_probabilities,
    cudaStream_t stream) {
  validate_view(view, impl_->view_count);
  launch_track_objects(
      detection_boxes_xyxy,
      detection_mask_boxes_xyxy,
      detection_valid,
      detection_classes,
      p2_features,
      detection_mask_probabilities,
      impl_->detection_descriptors.as<float>() +
          view * kDetectionCapacity * kDescriptorElements,
      impl_->association_scores.as<float>() +
          view * kTrackCapacity * kDetectionCapacity,
      impl_->track_boxes.as<float>() + view * kTrackCapacity * 4,
      impl_->track_velocity.as<float>() + view * kTrackCapacity * 4,
      impl_->track_descriptors.as<float>() +
          view * kTrackCapacity * kDescriptorElements,
      impl_->track_classes.as<std::int32_t>() + view * kTrackCapacity,
      impl_->track_ids.as<std::int32_t>() + view * kTrackCapacity,
      impl_->track_missed.as<std::int32_t>() + view * kTrackCapacity,
      impl_->next_track_id.as<std::int32_t>() + view,
      impl_->detection_track_ids.as<std::int32_t>() +
          view * kDetectionCapacity,
      impl_->tracker_configuration.as<TrackerConfiguration>(),
      kDetectionCapacity,
      kTrackCapacity,
      stream);
}

void TrackingState::set_tracker_configuration(
    const TrackerConfiguration& configuration, cudaStream_t stream) {
  check_cuda(
      cudaMemcpyAsync(
          impl_->tracker_configuration.as<TrackerConfiguration>(),
          &configuration,
          sizeof(configuration),
          cudaMemcpyHostToDevice,
          stream),
      "update neural perception tracker configuration");
}

void TrackingState::reset(cudaStream_t stream) {
  impl_->detection_descriptors.clear(0, stream);
  impl_->association_scores.clear(0, stream);
  impl_->track_boxes.clear(0, stream);
  impl_->track_velocity.clear(0, stream);
  impl_->track_descriptors.clear(0, stream);
  impl_->track_classes.clear(0xff, stream);
  impl_->track_ids.clear(0xff, stream);
  impl_->track_missed.clear(0, stream);
  impl_->detection_track_ids.clear(0xff, stream);
  fill_int(
      impl_->next_track_id.as<std::int32_t>(),
      impl_->view_count,
      1,
      stream);
}

float* TrackingState::detection_descriptors(int view) const {
  validate_view(view, impl_->view_count);
  return impl_->detection_descriptors.as<float>() +
      view * kDetectionCapacity * kDescriptorElements;
}

std::int32_t* TrackingState::detection_track_ids(int view) const {
  validate_view(view, impl_->view_count);
  return impl_->detection_track_ids.as<std::int32_t>() +
      view * kDetectionCapacity;
}

struct MultiviewAssociation::Impl {
  Impl()
      : intrinsics(2 * 3 * 3 * sizeof(float)),
        source_from_target(2 * 4 * 4 * sizeof(float)),
        projection_grid(2 * kQuarterPixels * 2 * sizeof(float)),
        projection_in_bounds(2 * kQuarterPixels * sizeof(std::int32_t)),
        projected_masks(
            2 * kDetectionCapacity * kQuarterPixels * sizeof(float)),
        projected_boxes(2 * kDetectionCapacity * 4 * sizeof(float)),
        projected_mask_support(2 * kDetectionCapacity * sizeof(float)),
        projected_valid(
            2 * kDetectionCapacity * sizeof(std::int32_t)),
        source_indices(
            2 * kDetectionCapacity * sizeof(std::int32_t)),
        pair_dense_mask_iou(kPairCount * sizeof(float)),
        pair_p2_similarity(kPairCount * sizeof(float)),
        pair_association_score(kPairCount * sizeof(float)),
        global_track_ids(
            2 * kDetectionCapacity * sizeof(std::int32_t)),
        registry_local_track_ids(
            2 * kMultiviewRegistryCapacity * sizeof(std::int32_t)),
        registry_global_track_ids(
            2 * kMultiviewRegistryCapacity * sizeof(std::int32_t)),
        registry_last_seen(
            2 * kMultiviewRegistryCapacity * sizeof(std::int32_t)),
        next_global_track_id(sizeof(std::int32_t)) {}

  static constexpr int kQuarterPixels =
      (kImageHeight / 4) * (kImageWidth / 4);
  static constexpr int kPairCount =
      2 * kDetectionCapacity * kDetectionCapacity;

  bool calibrated{false};
  int frame_index{0};
  DeviceAllocation intrinsics;
  DeviceAllocation source_from_target;
  DeviceAllocation projection_grid;
  DeviceAllocation projection_in_bounds;
  DeviceAllocation projected_masks;
  DeviceAllocation projected_boxes;
  DeviceAllocation projected_mask_support;
  DeviceAllocation projected_valid;
  DeviceAllocation source_indices;
  DeviceAllocation pair_dense_mask_iou;
  DeviceAllocation pair_p2_similarity;
  DeviceAllocation pair_association_score;
  DeviceAllocation global_track_ids;
  DeviceAllocation registry_local_track_ids;
  DeviceAllocation registry_global_track_ids;
  DeviceAllocation registry_last_seen;
  DeviceAllocation next_global_track_id;
};

MultiviewAssociation::MultiviewAssociation()
    : impl_(std::make_unique<Impl>()) {}

MultiviewAssociation::~MultiviewAssociation() = default;

void MultiviewAssociation::set_calibration(
    const float* intrinsics,
    const float* source_from_target,
    cudaStream_t stream) {
  if (intrinsics == nullptr || source_from_target == nullptr) {
    throw std::invalid_argument("multiview calibration pointers must be non-null");
  }
  check_cuda(
      cudaMemcpyAsync(
          impl_->intrinsics.as<float>(),
          intrinsics,
          18 * sizeof(float),
          cudaMemcpyHostToDevice,
          stream),
      "upload neural perception multiview intrinsics");
  check_cuda(
      cudaMemcpyAsync(
          impl_->source_from_target.as<float>(),
          source_from_target,
          32 * sizeof(float),
          cudaMemcpyHostToDevice,
          stream),
      "upload neural perception multiview transforms");
  impl_->calibrated = true;
  reset(stream);
}

void MultiviewAssociation::associate(
    const float* depth_by_view,
    const float* object_boxes_xyxy,
    const float* object_scores,
    const std::int32_t* object_valid,
    const std::int32_t* object_classes,
    const float* object_mask_roi_logits,
    const float* object_tracking_descriptors,
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    cudaStream_t stream) {
  if (!impl_->calibrated) {
    throw std::runtime_error(
        "set_calibration must be called before multiview association");
  }
  launch_build_calibrated_projection_grid(
      depth_by_view,
      impl_->intrinsics.as<float>(),
      impl_->source_from_target.as<float>(),
      impl_->projection_grid.as<float>(),
      impl_->projection_in_bounds.as<std::int32_t>(),
      stream);
  launch_project_and_associate_masks(
      impl_->projection_grid.as<float>(),
      impl_->projection_in_bounds.as<std::int32_t>(),
      object_boxes_xyxy,
      object_scores,
      object_valid,
      object_classes,
      object_mask_roi_logits,
      object_tracking_descriptors,
      impl_->projected_masks.as<float>(),
      impl_->projected_boxes.as<float>(),
      impl_->projected_mask_support.as<float>(),
      impl_->projected_valid.as<std::int32_t>(),
      impl_->source_indices.as<std::int32_t>(),
      impl_->pair_dense_mask_iou.as<float>(),
      impl_->pair_p2_similarity.as<float>(),
      impl_->pair_association_score.as<float>(),
      stream);
  launch_unify_multiview_track_ids(
      view0_track_ids,
      view1_track_ids,
      object_valid,
      object_classes,
      impl_->source_indices.as<std::int32_t>(),
      impl_->registry_local_track_ids.as<std::int32_t>(),
      impl_->registry_global_track_ids.as<std::int32_t>(),
      impl_->registry_last_seen.as<std::int32_t>(),
      impl_->next_global_track_id.as<std::int32_t>(),
      ++impl_->frame_index,
      kMultiviewRegistryCapacity,
      impl_->global_track_ids.as<std::int32_t>(),
      stream);
}

void MultiviewAssociation::reset(cudaStream_t stream) {
  impl_->registry_local_track_ids.clear(0xff, stream);
  impl_->registry_global_track_ids.clear(0xff, stream);
  impl_->registry_last_seen.clear(0xff, stream);
  impl_->global_track_ids.clear(0xff, stream);
  impl_->source_indices.clear(0xff, stream);
  fill_int(impl_->next_global_track_id.as<std::int32_t>(), 1, 1, stream);
  impl_->frame_index = 0;
}

const std::int32_t* MultiviewAssociation::source_indices() const {
  return impl_->source_indices.as<std::int32_t>();
}

const float* MultiviewAssociation::dense_mask_iou() const {
  return impl_->pair_dense_mask_iou.as<float>();
}

const float* MultiviewAssociation::p2_similarity() const {
  return impl_->pair_p2_similarity.as<float>();
}

const float* MultiviewAssociation::association_score() const {
  return impl_->pair_association_score.as<float>();
}

const std::int32_t* MultiviewAssociation::global_track_ids() const {
  return impl_->global_track_ids.as<std::int32_t>();
}

}  // namespace neural_perception::runtime
