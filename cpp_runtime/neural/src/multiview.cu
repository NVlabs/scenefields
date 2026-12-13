// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "neural_perception/runtime.h"

#include <cmath>
#include <cstdint>

namespace neural_perception::runtime {
namespace {

constexpr int kThreads = 256;
constexpr int kQuarterHeight = kImageHeight / 4;
constexpr int kQuarterWidth = kImageWidth / 4;
constexpr int kQuarterPixels = kQuarterHeight * kQuarterWidth;
constexpr int kPairCount =
    2 * kDetectionCapacity * kDetectionCapacity;
// Tolerate partial visibility/viewpoint changes, but retain depth-checked
// mask support, class equality, and one-to-one assignment.
constexpr float kMinimumP2Similarity = 0.65F;
constexpr float kMinimumDenseMaskIou = 0.01F;
constexpr float kStrongDenseMaskIou = 0.10F;

template <typename T>
__device__ float bilinear_zero(
    const T* image, int height, int width, float x, float y) {
  const int x0 = static_cast<int>(floorf(x));
  const int y0 = static_cast<int>(floorf(y));
  const float dx = x - static_cast<float>(x0);
  const float dy = y - static_cast<float>(y0);
  float result = 0.0F;
  for (int oy = 0; oy < 2; ++oy) {
    const int py = y0 + oy;
    if (py < 0 || py >= height) continue;
    const float wy = oy == 0 ? 1.0F - dy : dy;
    for (int ox = 0; ox < 2; ++ox) {
      const int px = x0 + ox;
      if (px < 0 || px >= width) continue;
      const float wx = ox == 0 ? 1.0F - dx : dx;
      result += wx * wy * static_cast<float>(image[py * width + px]);
    }
  }
  return result;
}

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

__global__ void build_calibrated_projection_grid_kernel(
    const float* depth_by_view,
    const float* intrinsics,
    const float* source_from_target,
    float* projection_grid,
    std::int32_t* projection_in_bounds) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= 2 * kQuarterPixels) return;
  const int target_view = index / kQuarterPixels;
  const int source_view = 1 - target_view;
  const int pixel = index - target_view * kQuarterPixels;
  const int y = pixel / kQuarterWidth;
  const int x = pixel - y * kQuarterWidth;
  const float image_x = 4.0F * static_cast<float>(x) + 1.5F;
  const float image_y = 4.0F * static_cast<float>(y) + 1.5F;
  const float depth = bilinear_zero(
      depth_by_view + target_view * kImageHeight * kImageWidth,
      kImageHeight,
      kImageWidth,
      image_x,
      image_y);
  float grid_x = -2.0F;
  float grid_y = -2.0F;
  bool valid = isfinite(depth) && depth > 0.05F;
  if (valid) {
    const float* target_k = intrinsics + target_view * 9;
    const float camera_x = (image_x - target_k[2]) * depth / target_k[0];
    const float camera_y = (image_y - target_k[5]) * depth / target_k[4];
    const float* transform = source_from_target + target_view * 16;
    const float source_x = transform[0] * camera_x +
        transform[1] * camera_y + transform[2] * depth + transform[3];
    const float source_y = transform[4] * camera_x +
        transform[5] * camera_y + transform[6] * depth + transform[7];
    const float source_z = transform[8] * camera_x +
        transform[9] * camera_y + transform[10] * depth + transform[11];
    valid = isfinite(source_z) && source_z > 0.05F;
    if (valid) {
      const float* source_k = intrinsics + source_view * 9;
      const float projected_x =
          source_k[0] * source_x / source_z + source_k[2];
      const float projected_y =
          source_k[4] * source_y / source_z + source_k[5];
      valid = isfinite(projected_x) && isfinite(projected_y) &&
          projected_x >= 0.0F && projected_x <= kImageWidth - 1.0F &&
          projected_y >= 0.0F && projected_y <= kImageHeight - 1.0F;
      if (valid) {
        const float observed_source_depth = bilinear_zero(
            depth_by_view + source_view * kImageHeight * kImageWidth,
            kImageHeight,
            kImageWidth,
            projected_x,
            projected_y);
        const float depth_gate = fmaxf(0.08F, 0.10F * source_z);
        valid = isfinite(observed_source_depth) &&
            observed_source_depth > 0.05F &&
            fabsf(observed_source_depth - source_z) <= depth_gate;
        grid_x =
            2.0F * (projected_x + 0.5F) / kImageWidth - 1.0F;
        grid_y =
            2.0F * (projected_y + 0.5F) / kImageHeight - 1.0F;
      }
    }
  }
  projection_grid[index * 2] = grid_x;
  projection_grid[index * 2 + 1] = grid_y;
  projection_in_bounds[index] = valid ? 1 : 0;
}

__global__ void project_instance_masks_kernel(
    const float* grids,
    const std::int32_t* in_bounds,
    const float* boxes,
    const float* scores,
    const std::int32_t* valid,
    const float* roi_logits,
    float* projected_masks) {
  const int pair = static_cast<int>(blockIdx.x);
  const int direction = pair / kDetectionCapacity;
  const int source_object = pair % kDetectionCapacity;
  const int source_view = 1 - direction;
  const int source_slot = source_view * kDetectionCapacity + source_object;
  const float* box = boxes + source_slot * 4;
  float* output = projected_masks + pair * kQuarterPixels;
  const bool active = valid[source_slot] != 0;
  const float box_width = fmaxf(box[2] - box[0], 1.0e-6F);
  const float box_height = fmaxf(box[3] - box[1], 1.0e-6F);
  const float* mask =
      roi_logits + source_slot * kMaskRoiSize * kMaskRoiSize;
  for (int pixel = static_cast<int>(threadIdx.x); pixel < kQuarterPixels;
       pixel += static_cast<int>(blockDim.x)) {
    float probability = 0.0F;
    if (active && in_bounds[direction * kQuarterPixels + pixel] != 0) {
      const float grid_x = grids[(direction * kQuarterPixels + pixel) * 2];
      const float grid_y = grids[(direction * kQuarterPixels + pixel) * 2 + 1];
      const float image_x = 0.5F * (grid_x + 1.0F);
      const float image_y = 0.5F * (grid_y + 1.0F);
      if (image_x >= box[0] && image_x < box[2] &&
          image_y >= box[1] && image_y < box[3]) {
        const float roi_x =
            ((image_x - box[0]) / box_width) * kMaskRoiSize - 0.5F;
        const float roi_y =
            ((image_y - box[1]) / box_height) * kMaskRoiSize - 0.5F;
        const float logit = bilinear_zero(
            mask, kMaskRoiSize, kMaskRoiSize, roi_x, roi_y);
        probability = scores[source_slot] / (1.0F + expf(-logit));
      }
    }
    output[pixel] = probability;
  }
}

__global__ void projected_mask_boxes_kernel(
    const float* projected_masks,
    const std::int32_t* source_valid,
    float* projected_boxes,
    float* projected_support,
    std::int32_t* projected_valid) {
  const int pair = static_cast<int>(blockIdx.x);
  const int direction = pair / kDetectionCapacity;
  const int source_object = pair % kDetectionCapacity;
  const int source_slot =
      (1 - direction) * kDetectionCapacity + source_object;
  const float* mask = projected_masks + pair * kQuarterPixels;
  int local_min_x = kQuarterWidth;
  int local_min_y = kQuarterHeight;
  int local_max_x = -1;
  int local_max_y = -1;
  int local_count = 0;
  for (int pixel = static_cast<int>(threadIdx.x); pixel < kQuarterPixels;
       pixel += static_cast<int>(blockDim.x)) {
    if (mask[pixel] > 0.15F) {
      const int y = pixel / kQuarterWidth;
      const int x = pixel - y * kQuarterWidth;
      local_min_x = min(local_min_x, x);
      local_min_y = min(local_min_y, y);
      local_max_x = max(local_max_x, x);
      local_max_y = max(local_max_y, y);
      ++local_count;
    }
  }
  __shared__ int min_x[kThreads];
  __shared__ int min_y[kThreads];
  __shared__ int max_x[kThreads];
  __shared__ int max_y[kThreads];
  __shared__ int count[kThreads];
  const int lane = static_cast<int>(threadIdx.x);
  min_x[lane] = local_min_x;
  min_y[lane] = local_min_y;
  max_x[lane] = local_max_x;
  max_y[lane] = local_max_y;
  count[lane] = local_count;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset /= 2) {
    if (lane < offset) {
      min_x[lane] = min(min_x[lane], min_x[lane + offset]);
      min_y[lane] = min(min_y[lane], min_y[lane + offset]);
      max_x[lane] = max(max_x[lane], max_x[lane + offset]);
      max_y[lane] = max(max_y[lane], max_y[lane + offset]);
      count[lane] += count[lane + offset];
    }
    __syncthreads();
  }
  if (lane == 0) {
    float* box = projected_boxes + pair * 4;
    const bool active = source_valid[source_slot] != 0 && count[0] > 0;
    box[0] = active ? static_cast<float>(min_x[0]) / kQuarterWidth : 0.0F;
    box[1] = active ? static_cast<float>(min_y[0]) / kQuarterHeight : 0.0F;
    box[2] =
        active ? static_cast<float>(max_x[0] + 1) / kQuarterWidth : 0.0F;
    box[3] =
        active ? static_cast<float>(max_y[0] + 1) / kQuarterHeight : 0.0F;
    projected_support[pair] =
        active ? static_cast<float>(count[0]) / kQuarterPixels : 0.0F;
    projected_valid[pair] = active ? 1 : 0;
  }
}

__global__ void compute_cross_view_pair_scores_kernel(
    const float* target_boxes,
    const float* scores,
    const std::int32_t* target_valid,
    const std::int32_t* classes,
    const float* target_mask_logits,
    const float* tracking_descriptors,
    const float* projected_masks,
    const float* projected_boxes,
    const float* projected_support,
    const std::int32_t* projected_valid,
    float* dense_mask_iou,
    float* p2_similarity,
    float* association_score) {
  const int pair = static_cast<int>(blockIdx.x);
  if (pair >= kPairCount) return;
  const int direction =
      pair / (kDetectionCapacity * kDetectionCapacity);
  const int local_pair =
      pair % (kDetectionCapacity * kDetectionCapacity);
  const int target = local_pair / kDetectionCapacity;
  const int source = local_pair % kDetectionCapacity;
  const int target_slot = direction * kDetectionCapacity + target;
  const int source_slot = (1 - direction) * kDetectionCapacity + source;
  const int projected_slot = direction * kDetectionCapacity + source;
  const int lane = static_cast<int>(threadIdx.x);
  const bool active = target_valid[target_slot] != 0 &&
      target_valid[source_slot] != 0 && projected_valid[projected_slot] != 0 &&
      classes[target_slot] == classes[source_slot];
  if (!active) {
    if (lane == 0) {
      dense_mask_iou[pair] = 0.0F;
      p2_similarity[pair] = -1.0F;
      association_score[pair] = -1.0F;
    }
    return;
  }

  const float* box = target_boxes + target_slot * 4;
  const int minimum_x = max(
      0,
      min(kQuarterWidth - 1,
          static_cast<int>(floorf(box[0] * kQuarterWidth))));
  const int maximum_x = max(
      minimum_x,
      min(kQuarterWidth - 1,
          static_cast<int>(ceilf(box[2] * kQuarterWidth)) - 1));
  const int minimum_y = max(
      0,
      min(kQuarterHeight - 1,
          static_cast<int>(floorf(box[1] * kQuarterHeight))));
  const int maximum_y = max(
      minimum_y,
      min(kQuarterHeight - 1,
          static_cast<int>(ceilf(box[3] * kQuarterHeight)) - 1));
  const int box_width_pixels = maximum_x - minimum_x + 1;
  const int box_height_pixels = maximum_y - minimum_y + 1;
  const int box_pixels = box_width_pixels * box_height_pixels;
  const float box_width = fmaxf(box[2] - box[0], 1.0e-6F);
  const float box_height = fmaxf(box[3] - box[1], 1.0e-6F);
  const float* target_mask =
      target_mask_logits + target_slot * kMaskRoiSize * kMaskRoiSize;
  const float* source_mask =
      projected_masks + projected_slot * kQuarterPixels;
  int local_target_count = 0;
  int local_intersection_count = 0;
  for (int local = lane; local < box_pixels; local += kThreads) {
    const int x = minimum_x + local % box_width_pixels;
    const int y = minimum_y + local / box_width_pixels;
    const float image_x =
        (static_cast<float>(x) + 0.5F) / kQuarterWidth;
    const float image_y =
        (static_cast<float>(y) + 0.5F) / kQuarterHeight;
    const float roi_x =
        ((image_x - box[0]) / box_width) * kMaskRoiSize - 0.5F;
    const float roi_y =
        ((image_y - box[1]) / box_height) * kMaskRoiSize - 0.5F;
    const float target_probability = scores[target_slot] /
        (1.0F + expf(-bilinear_zero(
            target_mask, kMaskRoiSize, kMaskRoiSize, roi_x, roi_y)));
    const bool target_active = target_probability > 0.15F;
    const bool source_active =
        source_mask[y * kQuarterWidth + x] > 0.15F;
    local_target_count += target_active ? 1 : 0;
    local_intersection_count += target_active && source_active ? 1 : 0;
  }

  float local_similarity = 0.0F;
  const float* target_descriptor =
      tracking_descriptors + target_slot * kDescriptorElements;
  const float* source_descriptor =
      tracking_descriptors + source_slot * kDescriptorElements;
  for (int component = lane; component < kDescriptorElements;
       component += kThreads) {
    local_similarity +=
        target_descriptor[component] * source_descriptor[component];
  }
  __shared__ int target_count[kThreads];
  __shared__ int intersection_count[kThreads];
  __shared__ float similarity[kThreads];
  target_count[lane] = local_target_count;
  intersection_count[lane] = local_intersection_count;
  similarity[lane] = local_similarity;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset /= 2) {
    if (lane < offset) {
      target_count[lane] += target_count[lane + offset];
      intersection_count[lane] += intersection_count[lane + offset];
      similarity[lane] += similarity[lane + offset];
    }
    __syncthreads();
  }
  if (lane != 0) return;

  const float source_count =
      projected_support[projected_slot] * kQuarterPixels;
  const float intersection = static_cast<float>(intersection_count[0]);
  const float union_count =
      static_cast<float>(target_count[0]) + source_count - intersection;
  const float mask_iou = intersection / fmaxf(union_count, 1.0F);
  const float appearance = similarity[0];
  const float projected_box_iou = box_iou(
      target_boxes + target_slot * 4,
      projected_boxes + projected_slot * 4);
  const bool appearance_geometry_match =
      mask_iou >= kMinimumDenseMaskIou &&
      appearance >= kMinimumP2Similarity;
  const bool strong_geometry_match =
      // Reprojection already checks depth in both cameras. Strong geometric
      // overlap must survive appearance changes caused by the viewing angle.
      mask_iou >= kStrongDenseMaskIou;
  dense_mask_iou[pair] = mask_iou;
  p2_similarity[pair] = appearance;
  association_score[pair] =
      appearance_geometry_match || strong_geometry_match
      ? 4.0F * mask_iou + 0.50F * projected_box_iou +
          0.15F * fmaxf(appearance, 0.0F) +
          0.10F * fminf(scores[target_slot], scores[source_slot])
      : -1.0F;
}

__global__ void associate_cross_view_pairs_kernel(
    const float* pair_association_score,
    std::int32_t* source_indices) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  bool used_view0[kDetectionCapacity]{};
  bool used_view1[kDetectionCapacity]{};
  for (int object = 0; object < kDetectionCapacity; ++object) {
    source_indices[object] = -1;
    source_indices[kDetectionCapacity + object] = -1;
  }
  for (int match = 0; match < kDetectionCapacity; ++match) {
    float best_score = 0.0F;
    int best_view0 = -1;
    int best_view1 = -1;
    for (int object0 = 0; object0 < kDetectionCapacity; ++object0) {
      if (used_view0[object0]) continue;
      for (int object1 = 0; object1 < kDetectionCapacity; ++object1) {
        if (used_view1[object1]) continue;
        const int forward_pair = object0 * kDetectionCapacity + object1;
        const int reverse_pair =
            (kDetectionCapacity + object1) * kDetectionCapacity + object0;
        const float score = fmaxf(
            pair_association_score[forward_pair],
            pair_association_score[reverse_pair]);
        if (score >= best_score) {
          best_score = score;
          best_view0 = object0;
          best_view1 = object1;
        }
      }
    }
    if (best_view0 < 0) break;
    used_view0[best_view0] = true;
    used_view1[best_view1] = true;
    source_indices[best_view0] = best_view1;
    source_indices[kDetectionCapacity + best_view1] = best_view0;
  }
}

__device__ int local_track_id(
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    int view,
    int object) {
  if (object < 0 || object >= kDetectionCapacity) return -1;
  return view == 0 ? view0_track_ids[object] : view1_track_ids[object];
}

__device__ int find_registry_entry(
    const std::int32_t* registry_local_track_ids,
    int view,
    int local_id,
    int registry_capacity) {
  const int begin = view * registry_capacity;
  for (int index = 0; index < registry_capacity; ++index) {
    if (registry_local_track_ids[begin + index] == local_id) {
      return begin + index;
    }
  }
  return -1;
}

__device__ bool local_track_is_visible(
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    const std::int32_t* valid,
    int view,
    int local_id) {
  for (int object = 0; object < kDetectionCapacity; ++object) {
    const int slot = view * kDetectionCapacity + object;
    if (valid[slot] != 0 &&
        local_track_id(
            view0_track_ids, view1_track_ids, view, object) == local_id) {
      return true;
    }
  }
  return false;
}

__device__ int ensure_registry_entry(
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    const std::int32_t* valid,
    int view,
    int local_id,
    int frame_index,
    int registry_capacity,
    std::int32_t* registry_local_track_ids,
    std::int32_t* registry_global_track_ids,
    std::int32_t* registry_last_seen,
    std::int32_t* next_global_track_id) {
  int entry = find_registry_entry(
      registry_local_track_ids, view, local_id, registry_capacity);
  if (entry < 0) {
    const int begin = view * registry_capacity;
    int oldest_frame = frame_index;
    for (int index = 0; index < registry_capacity; ++index) {
      const int candidate = begin + index;
      if (registry_local_track_ids[candidate] < 0) {
        entry = candidate;
        break;
      }
      if (registry_last_seen[candidate] < oldest_frame &&
          !local_track_is_visible(
              view0_track_ids,
              view1_track_ids,
              valid,
              view,
              registry_local_track_ids[candidate])) {
        oldest_frame = registry_last_seen[candidate];
        entry = candidate;
      }
    }
    if (entry < 0) return -1;
    registry_local_track_ids[entry] = local_id;
    registry_global_track_ids[entry] = (*next_global_track_id)++;
  }
  registry_last_seen[entry] = frame_index;
  return entry;
}

__device__ bool merge_registry_entries(
    int view0_object,
    int view1_object,
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    const std::int32_t* valid,
    const std::int32_t* classes,
    int registry_capacity,
    std::int32_t* registry_local_track_ids,
    std::int32_t* registry_global_track_ids) {
  const int slot0 = view0_object;
  const int slot1 = kDetectionCapacity + view1_object;
  if (view0_object < 0 || view0_object >= kDetectionCapacity ||
      view1_object < 0 || view1_object >= kDetectionCapacity ||
      valid[slot0] == 0 || valid[slot1] == 0 ||
      classes[slot0] != classes[slot1]) {
    return false;
  }
  const int local0 =
      local_track_id(view0_track_ids, view1_track_ids, 0, view0_object);
  const int local1 =
      local_track_id(view0_track_ids, view1_track_ids, 1, view1_object);
  if (local0 < 0 || local1 < 0) return false;
  const int entry0 = find_registry_entry(
      registry_local_track_ids, 0, local0, registry_capacity);
  const int entry1 = find_registry_entry(
      registry_local_track_ids, 1, local1, registry_capacity);
  if (entry0 < 0 || entry1 < 0) return false;
  const int global0 = registry_global_track_ids[entry0];
  const int global1 = registry_global_track_ids[entry1];
  if (global0 == global1) return true;

  for (int view = 0; view < 2; ++view) {
    const int expected_local = view == 0 ? local0 : local1;
    const int begin = view * registry_capacity;
    for (int index = 0; index < registry_capacity; ++index) {
      const int entry = begin + index;
      const int candidate_global = registry_global_track_ids[entry];
      const int candidate_local = registry_local_track_ids[entry];
      if ((candidate_global != global0 && candidate_global != global1) ||
          candidate_local < 0 || candidate_local == expected_local) {
        continue;
      }
      if (local_track_is_visible(
              view0_track_ids,
              view1_track_ids,
              valid,
              view,
              candidate_local)) {
        return false;
      }
    }
  }
  const int keep = min(global0, global1);
  const int replace = max(global0, global1);
  for (int index = 0; index < 2 * registry_capacity; ++index) {
    if (registry_global_track_ids[index] == replace) {
      registry_global_track_ids[index] = keep;
    }
  }
  return true;
}

__global__ void unify_multiview_track_ids_kernel(
    const std::int32_t* view0_track_ids,
    const std::int32_t* view1_track_ids,
    const std::int32_t* valid,
    const std::int32_t* classes,
    const std::int32_t* source_indices,
    std::int32_t* registry_local_track_ids,
    std::int32_t* registry_global_track_ids,
    std::int32_t* registry_last_seen,
    std::int32_t* next_global_track_id,
    int frame_index,
    int registry_capacity,
    std::int32_t* unified) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  for (int slot = 0; slot < 2 * kDetectionCapacity; ++slot) {
    unified[slot] = -1;
    if (valid[slot] == 0) continue;
    const int view = slot / kDetectionCapacity;
    const int object = slot % kDetectionCapacity;
    const int local_id =
        local_track_id(view0_track_ids, view1_track_ids, view, object);
    if (local_id < 0) continue;
    ensure_registry_entry(
        view0_track_ids,
        view1_track_ids,
        valid,
        view,
        local_id,
        frame_index,
        registry_capacity,
        registry_local_track_ids,
        registry_global_track_ids,
        registry_last_seen,
        next_global_track_id);
  }

  for (int object0 = 0; object0 < kDetectionCapacity; ++object0) {
    const int object1 = source_indices[object0];
    if (object1 < 0 || object1 >= kDetectionCapacity ||
        source_indices[kDetectionCapacity + object1] != object0) {
      continue;
    }
    merge_registry_entries(
        object0,
        object1,
        view0_track_ids,
        view1_track_ids,
        valid,
        classes,
        registry_capacity,
        registry_local_track_ids,
        registry_global_track_ids);
  }

  for (int slot = 0; slot < 2 * kDetectionCapacity; ++slot) {
    if (valid[slot] == 0) continue;
    const int view = slot / kDetectionCapacity;
    const int object = slot % kDetectionCapacity;
    const int local_id =
        local_track_id(view0_track_ids, view1_track_ids, view, object);
    if (local_id < 0) continue;
    const int entry = find_registry_entry(
        registry_local_track_ids, view, local_id, registry_capacity);
    if (entry >= 0) unified[slot] = registry_global_track_ids[entry];
  }
}

}  // namespace

void launch_build_calibrated_projection_grid(
    const float* depth_by_view,
    const float* intrinsics,
    const float* source_from_target,
    float* projection_grid,
    std::int32_t* projection_in_bounds,
    cudaStream_t stream) {
  constexpr int elements = 2 * kQuarterPixels;
  build_calibrated_projection_grid_kernel<<<
      (elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      depth_by_view,
      intrinsics,
      source_from_target,
      projection_grid,
      projection_in_bounds);
}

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
    cudaStream_t stream) {
  constexpr int projected_instances = 2 * kDetectionCapacity;
  project_instance_masks_kernel<<<
      projected_instances, kThreads, 0, stream>>>(
      projection_grid,
      projection_in_bounds,
      object_boxes_xyxy,
      object_scores,
      object_valid,
      object_mask_roi_logits,
      projected_masks);
  projected_mask_boxes_kernel<<<
      projected_instances, kThreads, 0, stream>>>(
      projected_masks,
      object_valid,
      projected_boxes_xyxy,
      projected_mask_support,
      projected_valid);
  compute_cross_view_pair_scores_kernel<<<
      kPairCount, kThreads, 0, stream>>>(
      object_boxes_xyxy,
      object_scores,
      object_valid,
      object_classes,
      object_mask_roi_logits,
      object_tracking_descriptors,
      projected_masks,
      projected_boxes_xyxy,
      projected_mask_support,
      projected_valid,
      pair_dense_mask_iou,
      pair_p2_similarity,
      pair_association_score);
  associate_cross_view_pairs_kernel<<<1, 1, 0, stream>>>(
      pair_association_score, source_indices);
}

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
    cudaStream_t stream) {
  unify_multiview_track_ids_kernel<<<1, 1, 0, stream>>>(
      view0_track_ids,
      view1_track_ids,
      object_valid,
      object_classes,
      source_indices,
      registry_local_track_ids,
      registry_global_track_ids,
      registry_last_seen,
      next_global_track_id,
      frame_index,
      registry_capacity,
      unified_track_ids);
}

}  // namespace neural_perception::runtime
