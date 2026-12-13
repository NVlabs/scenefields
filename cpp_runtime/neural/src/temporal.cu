// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "neural_perception/runtime.h"

#include <cmath>
#include <cstdint>

namespace neural_perception::runtime {
namespace {

constexpr int kThreads = 256;
constexpr int kDescriptorGridSize = 2;
constexpr int kDescriptorRegionSampleGridSize = 4;
constexpr int kDescriptorSamplingGridSize =
    kDescriptorGridSize * kDescriptorRegionSampleGridSize;

__device__ float box_iou(const float* first, const float* second) {
  const float left = fmaxf(first[0], second[0]);
  const float top = fmaxf(first[1], second[1]);
  const float right = fminf(first[2], second[2]);
  const float bottom = fminf(first[3], second[3]);
  const float intersection =
      fmaxf(right - left, 0.0F) * fmaxf(bottom - top, 0.0F);
  const float first_area = fmaxf(first[2] - first[0], 0.0F) *
      fmaxf(first[3] - first[1], 0.0F);
  const float second_area = fmaxf(second[2] - second[0], 0.0F) *
      fmaxf(second[3] - second[1], 0.0F);
  return intersection /
      fmaxf(first_area + second_area - intersection, 1.0e-6F);
}

__device__ float box_area(const float* box) {
  return fmaxf(box[2] - box[0], 0.0F) *
      fmaxf(box[3] - box[1], 0.0F);
}

__device__ float box_area_ratio(const float* first, const float* second) {
  const float first_area = box_area(first);
  const float second_area = box_area(second);
  return fminf(first_area, second_area) /
      fmaxf(fmaxf(first_area, second_area), 1.0e-6F);
}

__device__ bool same_scale_overlapping_patch(
    const float* first, const float* second) {
  const float left = fmaxf(first[0], second[0]);
  const float top = fmaxf(first[1], second[1]);
  const float right = fminf(first[2], second[2]);
  const float bottom = fminf(first[3], second[3]);
  const float intersection =
      fmaxf(right - left, 0.0F) * fmaxf(bottom - top, 0.0F);
  const float smaller_area = fminf(box_area(first), box_area(second));
  return intersection / fmaxf(smaller_area, 1.0e-6F) >= 0.70F &&
      box_area_ratio(first, second) >= 0.55F;
}

__global__ void temporal_depth_filter_kernel(
    float* depth,
    float* depth_history,
    int pixels,
    float current_weight,
    float absolute_change_threshold,
    float relative_change_threshold) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pixels) return;
  const float current = depth[index];
  if (!isfinite(current) || current <= 0.0F) {
    depth[index] = 0.0F;
    depth_history[index] = 0.0F;
    return;
  }
  const float previous = depth_history[index];
  float filtered = current;
  if (isfinite(previous) && previous > 0.0F) {
    const float change_threshold = fmaxf(
        absolute_change_threshold,
        relative_change_threshold * fminf(current, previous));
    if (fabsf(current - previous) <= change_threshold) {
      filtered =
          fmaf(current_weight, current, (1.0F - current_weight) * previous);
    }
  }
  depth[index] = filtered;
  depth_history[index] = filtered;
}

__global__ void pool_detection_descriptors_kernel(
    const float* detection_boxes,
    const std::int32_t* detection_valid,
    const float* features,
    const float* mask_probabilities,
    float* descriptors,
    int detection_count) {
  const int detection = static_cast<int>(blockIdx.x);
  const int descriptor_index = static_cast<int>(threadIdx.x);
  if (detection >= detection_count ||
      descriptor_index >= kDescriptorElements) {
    return;
  }
  const int region = descriptor_index / kFeatureChannels;
  const int channel = descriptor_index % kFeatureChannels;
  const int region_y = region / kDescriptorGridSize;
  const int region_x = region % kDescriptorGridSize;

  __shared__ float squared_norm[kDescriptorElements];
  float descriptor = 0.0F;
  float total_weight = 0.0F;
  if (detection_valid[detection] != 0) {
    const float* box = detection_boxes + detection * 4;
    const float left = fminf(fmaxf(box[0], 0.0F), 1.0F);
    const float top = fminf(fmaxf(box[1], 0.0F), 1.0F);
    const float right = fminf(fmaxf(box[2], left), 1.0F);
    const float bottom = fminf(fmaxf(box[3], top), 1.0F);
    for (int local_y = 0; local_y < kDescriptorRegionSampleGridSize;
         ++local_y) {
      const int grid_y =
          region_y * kDescriptorRegionSampleGridSize + local_y;
      const float fraction_y =
          (static_cast<float>(grid_y) + 0.5F) / kDescriptorSamplingGridSize;
      const int feature_y = min(
          static_cast<int>(
              (top + fraction_y * (bottom - top)) * kFeatureHeight),
          kFeatureHeight - 1);
      const int mask_y = min(
          static_cast<int>(fraction_y * kMaskRoiSize), kMaskRoiSize - 1);
      for (int local_x = 0; local_x < kDescriptorRegionSampleGridSize;
           ++local_x) {
        const int grid_x =
            region_x * kDescriptorRegionSampleGridSize + local_x;
        const float fraction_x =
            (static_cast<float>(grid_x) + 0.5F) /
            kDescriptorSamplingGridSize;
        const int feature_x = min(
            static_cast<int>(
                (left + fraction_x * (right - left)) * kFeatureWidth),
            kFeatureWidth - 1);
        const int mask_x = min(
            static_cast<int>(fraction_x * kMaskRoiSize), kMaskRoiSize - 1);
        const float weight = mask_probabilities[
            (detection * kMaskRoiSize + mask_y) * kMaskRoiSize + mask_x];
        descriptor += weight * features[
            (channel * kFeatureHeight + feature_y) * kFeatureWidth +
            feature_x];
        total_weight += weight;
      }
    }
    descriptor /= fmaxf(total_weight, 1.0e-6F);
  }

  squared_norm[descriptor_index] = descriptor * descriptor;
  __syncthreads();
  for (int offset = kDescriptorElements / 2; offset > 0; offset /= 2) {
    if (descriptor_index < offset) {
      squared_norm[descriptor_index] +=
          squared_norm[descriptor_index + offset];
    }
    __syncthreads();
  }
  const float inverse_norm = rsqrtf(fmaxf(squared_norm[0], 1.0e-12F));
  descriptors[detection * kDescriptorElements + descriptor_index] =
      descriptor * inverse_norm;
}

__device__ float descriptor_similarity(
    const float* first, const float* second) {
  float similarity = 0.0F;
  for (int index = 0; index < kDescriptorElements; ++index) {
    similarity += first[index] * second[index];
  }
  return similarity;
}

__global__ void compute_association_scores_kernel(
    const float* detection_boxes,
    const std::int32_t* detection_valid,
    const std::int32_t* detection_classes,
    const float* detection_descriptors,
    const float* track_boxes,
    const float* track_velocity,
    const float* track_descriptors,
    const std::int32_t* track_classes,
    const std::int32_t* track_ids,
    const std::int32_t* track_missed,
    const TrackerConfiguration* configuration,
    float* association_scores,
    int detection_count,
    int track_capacity) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int pair_count = detection_count * track_capacity;
  if (pair >= pair_count) return;
  const int track = pair / detection_count;
  const int detection = pair % detection_count;
  association_scores[pair] = -1.0e20F;

  const TrackerConfiguration config = *configuration;
  const bool focused = track_ids[track] == config.focused_track_id;
  const int maximum_missed = focused
      ? config.focused_maximum_missed_frames
      : config.maximum_missed_frames;
  if (detection_valid[detection] == 0 || track_ids[track] < 0 ||
      track_missed[track] > maximum_missed) {
    return;
  }

  float predicted[4];
  const float prediction_horizon =
      static_cast<float>(min(track_missed[track] + 1, 8));
  for (int axis = 0; axis < 4; ++axis) {
    predicted[axis] = track_boxes[track * 4 + axis] +
        prediction_horizon * track_velocity[track * 4 + axis];
  }
  const float* box = detection_boxes + detection * 4;
  const bool same_class = detection_classes[detection] == track_classes[track];
  if (!same_class && !same_scale_overlapping_patch(predicted, box)) return;

  const float predicted_center_x = 0.5F * (predicted[0] + predicted[2]);
  const float predicted_center_y = 0.5F * (predicted[1] + predicted[3]);
  const float dx = 0.5F * (box[0] + box[2]) - predicted_center_x;
  const float dy = 0.5F * (box[1] + box[3]) - predicted_center_y;
  const float distance = sqrtf(dx * dx + dy * dy);
  const float missed_fraction = fminf(
      static_cast<float>(track_missed[track]) /
          static_cast<float>(max(maximum_missed, 1)),
      1.0F);
  const float center_gate = config.base_center_distance + missed_fraction *
      (config.maximum_center_distance - config.base_center_distance);
  const float iou = box_iou(predicted, box);
  const float similarity = descriptor_similarity(
      track_descriptors + track * kDescriptorElements,
      detection_descriptors + detection * kDescriptorElements);
  const bool geometry_match =
      iou >= config.minimum_iou || distance <= center_gate;
  const float minimum_area_ratio = focused ? 0.20F : 0.35F;
  const bool appearance_match = same_class &&
      similarity >= config.minimum_feature_similarity &&
      box_area_ratio(predicted, box) >= minimum_area_ratio &&
      distance <= config.maximum_center_distance;
  if (!geometry_match && !appearance_match) return;

  const float proximity = fmaxf(0.0F, 1.0F - distance / center_gate);
  association_scores[pair] = 2.0F * iou + 0.35F * proximity +
      0.75F * fmaxf(similarity, 0.0F) -
      0.01F * static_cast<float>(track_missed[track]) +
      (focused ? 0.05F : 0.0F);
}

__global__ void track_objects_kernel(
    const float* detection_boxes,
    const std::int32_t* detection_valid,
    const std::int32_t* detection_classes,
    const float* detection_descriptors,
    const float* association_scores,
    float* track_boxes,
    float* track_velocity,
    float* track_descriptors,
    std::int32_t* track_classes,
    std::int32_t* track_ids,
    std::int32_t* track_missed,
    std::int32_t* next_track_id,
    std::int32_t* detection_track_ids,
    const TrackerConfiguration* configuration,
    int detection_count,
    int track_capacity) {
  if (blockIdx.x != 0 || threadIdx.x != 0 ||
      detection_count > kDetectionCapacity || track_capacity > kTrackCapacity) {
    return;
  }
  const TrackerConfiguration config = *configuration;
  bool detection_used[kDetectionCapacity]{};
  bool track_used[kTrackCapacity]{};
  for (int detection = 0; detection < detection_count; ++detection) {
    detection_track_ids[detection] = -1;
  }

  for (int match = 0; match < detection_count; ++match) {
    int best_track = -1;
    int best_detection = -1;
    float best_score = -1.0F;
    for (int track = 0; track < track_capacity; ++track) {
      if (track_used[track]) continue;
      for (int detection = 0; detection < detection_count; ++detection) {
        if (detection_used[detection]) continue;
        const float score =
            association_scores[track * detection_count + detection];
        if (score > best_score) {
          best_score = score;
          best_track = track;
          best_detection = detection;
        }
      }
    }
    if (best_track < 0) break;

    const float* observed = detection_boxes + best_detection * 4;
    const int previous_missed = track_missed[best_track];
    const float elapsed_frames = static_cast<float>(previous_missed + 1);
    for (int axis = 0; axis < 4; ++axis) {
      const int offset = best_track * 4 + axis;
      const float delta =
          (observed[axis] - track_boxes[offset]) / elapsed_frames;
      track_velocity[offset] =
          0.70F * track_velocity[offset] + 0.30F * delta;
      track_boxes[offset] = observed[axis];
    }
    float descriptor_norm = 0.0F;
    const float descriptor_alpha = previous_missed > 0 ? 0.25F : 0.10F;
    for (int index = 0; index < kDescriptorElements; ++index) {
      const int offset = best_track * kDescriptorElements + index;
      const float updated =
          (1.0F - descriptor_alpha) * track_descriptors[offset] +
          descriptor_alpha * detection_descriptors[
              best_detection * kDescriptorElements + index];
      track_descriptors[offset] = updated;
      descriptor_norm += updated * updated;
    }
    const float inverse_descriptor_norm =
        rsqrtf(fmaxf(descriptor_norm, 1.0e-12F));
    for (int index = 0; index < kDescriptorElements; ++index) {
      track_descriptors[best_track * kDescriptorElements + index] *=
          inverse_descriptor_norm;
    }
    track_classes[best_track] =
        max(track_classes[best_track], detection_classes[best_detection]);
    track_missed[best_track] = 0;
    detection_track_ids[best_detection] = track_ids[best_track];
    track_used[best_track] = true;
    detection_used[best_detection] = true;
  }

  for (int track = 0; track < track_capacity; ++track) {
    if (track_ids[track] >= 0 && !track_used[track]) {
      ++track_missed[track];
      const int maximum_missed = track_ids[track] == config.focused_track_id
          ? config.focused_maximum_missed_frames
          : config.maximum_missed_frames;
      if (track_missed[track] > maximum_missed) track_ids[track] = -1;
    }
  }

  for (int detection = 0; detection < detection_count; ++detection) {
    if (detection_used[detection] || detection_valid[detection] == 0) continue;
    int slot = -1;
    for (int track = 0; track < track_capacity; ++track) {
      if (track_ids[track] < 0) {
        slot = track;
        break;
      }
    }
    if (slot < 0) {
      int largest_missed = -1;
      for (int track = 0; track < track_capacity; ++track) {
        if (!track_used[track] &&
            track_ids[track] != config.focused_track_id &&
            track_missed[track] > largest_missed) {
          largest_missed = track_missed[track];
          slot = track;
        }
      }
    }
    if (slot < 0) continue;
    track_ids[slot] = (*next_track_id)++;
    track_classes[slot] = detection_classes[detection];
    track_missed[slot] = 0;
    for (int axis = 0; axis < 4; ++axis) {
      const int track_offset = slot * 4 + axis;
      track_boxes[track_offset] = detection_boxes[detection * 4 + axis];
      track_velocity[track_offset] = 0.0F;
    }
    for (int index = 0; index < kDescriptorElements; ++index) {
      track_descriptors[slot * kDescriptorElements + index] =
          detection_descriptors[detection * kDescriptorElements + index];
    }
    detection_track_ids[detection] = track_ids[slot];
    track_used[slot] = true;
  }
}

}  // namespace

void launch_temporal_depth_filter(
    float* depth,
    float* depth_history,
    int height,
    int width,
    float current_weight,
    float absolute_change_threshold,
    float relative_change_threshold,
    cudaStream_t stream) {
  const int pixels = height * width;
  temporal_depth_filter_kernel<<<
      (pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      depth,
      depth_history,
      pixels,
      current_weight,
      absolute_change_threshold,
      relative_change_threshold);
}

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
    cudaStream_t stream) {
  pool_detection_descriptors_kernel<<<
      detection_count, kDescriptorElements, 0, stream>>>(
      detection_mask_boxes_xyxy,
      detection_valid,
      p2_features,
      detection_mask_probabilities,
      detection_descriptors,
      detection_count);
  const int pair_count = detection_count * track_capacity;
  compute_association_scores_kernel<<<
      (pair_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      detection_boxes_xyxy,
      detection_valid,
      detection_classes,
      detection_descriptors,
      track_boxes_xyxy,
      track_velocity_xyxy,
      track_descriptors,
      track_classes,
      track_ids,
      track_missed,
      configuration,
      association_scores,
      detection_count,
      track_capacity);
  track_objects_kernel<<<1, 1, 0, stream>>>(
      detection_boxes_xyxy,
      detection_valid,
      detection_classes,
      detection_descriptors,
      association_scores,
      track_boxes_xyxy,
      track_velocity_xyxy,
      track_descriptors,
      track_classes,
      track_ids,
      track_missed,
      next_track_id,
      detection_track_ids,
      configuration,
      detection_count,
      track_capacity);
}

}  // namespace neural_perception::runtime
