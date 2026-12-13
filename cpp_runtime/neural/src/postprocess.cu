// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <neural_perception/postprocess.h>
#include <neural_perception/runtime.h>

#include <algorithm>
#include <cmath>

namespace robot_deploy {
template <bool Horizontal>
__global__ void dilate_robot_mask_kernel(const float* input, float* output,
                                         float* logits, const int* radius,
                                         int height, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= height * width) return;
  const int r = *radius, x = i % width, y = i / width;
  float value = input[i];
  for (int d = -r; d <= r; ++d) {
    const int xx = Horizontal ? x + d : x;
    const int yy = Horizontal ? y : y + d;
    if (xx >= 0 && xx < width && yy >= 0 && yy < height)
      value = fmaxf(value, input[yy * width + xx]);
  }
  output[i] = value;
  if (!Horizontal && r != 0) {
    const float p = fminf(1.0F - 1e-7F, fmaxf(1e-7F, value));
    logits[i] = logf(p / (1.0F - p));
  }
}
void launch_dilate_robot_mask(float* probability, float* logits, float* scratch,
                              const int* radius, int height, int width, cudaStream_t stream) {
  const int blocks = (height * width + 255) / 256;
  dilate_robot_mask_kernel<true><<<blocks, 256, 0, stream>>>(probability, scratch, nullptr, radius, height, width);
  dilate_robot_mask_kernel<false><<<blocks, 256, 0, stream>>>(scratch, probability, logits, radius, height, width);
}


namespace {

constexpr int kThreads = 256;
constexpr int kDetectionCapacity = neural_perception::runtime::kDetectionCapacity;

__device__ __forceinline__ std::uint8_t clamp_u8(float value) {
  return static_cast<std::uint8_t>(fminf(fmaxf(value, 0.0F), 255.0F));
}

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

struct Rgb {
  float r;
  float g;
  float b;
};

__device__ __forceinline__ Rgb yuyv_pixel(
    const std::uint8_t* image,
    int full_width,
    int height,
    int x,
    int y) {
  x = max(0, min(x, full_width - 1));
  y = max(0, min(y, height - 1));
  const int pair_x = x & ~1;
  const std::size_t base =
      (static_cast<std::size_t>(y) * full_width + pair_x) * 2;
  const float y_value = static_cast<float>(image[base + ((x & 1) ? 2 : 0)]);
  const float u = static_cast<float>(image[base + 1]);
  const float v = static_cast<float>(image[base + 3]);
  const float c = fmaxf(y_value - 16.0F, 0.0F);
  const float d = u - 128.0F;
  const float e = v - 128.0F;
  return {
      fminf(fmaxf(1.164383F * c + 1.596027F * e, 0.0F), 255.0F),
      fminf(fmaxf(1.164383F * c - 0.391762F * d - 0.812968F * e, 0.0F), 255.0F),
      fminf(fmaxf(1.164383F * c + 2.017232F * d, 0.0F), 255.0F),
  };
}

__device__ __forceinline__ Rgb bilinear_yuyv(
    const std::uint8_t* image,
    int full_width,
    int height,
    float x,
    float y) {
  if (x < 0.0F || y < 0.0F || x > static_cast<float>(full_width - 1) ||
      y > static_cast<float>(height - 1)) {
    return {0.0F, 0.0F, 0.0F};
  }
  const int x0 = static_cast<int>(floorf(x));
  const int y0 = static_cast<int>(floorf(y));
  const int x1 = min(x0 + 1, full_width - 1);
  const int y1 = min(y0 + 1, height - 1);
  const float wx = x - static_cast<float>(x0);
  const float wy = y - static_cast<float>(y0);
  const Rgb p00 = yuyv_pixel(image, full_width, height, x0, y0);
  const Rgb p10 = yuyv_pixel(image, full_width, height, x1, y0);
  const Rgb p01 = yuyv_pixel(image, full_width, height, x0, y1);
  const Rgb p11 = yuyv_pixel(image, full_width, height, x1, y1);
  const auto interpolate = [=] __device__(float a, float b, float c, float d) {
    const float top = fmaf(wx, b - a, a);
    const float bottom = fmaf(wx, d - c, c);
    return fmaf(wy, bottom - top, top);
  };
  return {
      interpolate(p00.r, p10.r, p01.r, p11.r),
      interpolate(p00.g, p10.g, p01.g, p11.g),
      interpolate(p00.b, p10.b, p01.b, p11.b),
  };
}

__global__ void rgb_u8_to_half_nchw_kernel(
    const std::uint8_t* input,
    __half* output,
    int pixels) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pixels) {
    return;
  }
  constexpr float scale = 1.0F / 255.0F;
  output[index] = __float2half(static_cast<float>(input[index * 3]) * scale);
  output[pixels + index] =
      __float2half(static_cast<float>(input[index * 3 + 1]) * scale);
  output[2 * pixels + index] =
      __float2half(static_cast<float>(input[index * 3 + 2]) * scale);
}

__global__ void fill_half_kernel(__half* output, std::size_t elements, __half value) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    output[index] = value;
  }
}

__global__ void half_to_float_kernel(
    const __half* input, float* output, std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) output[index] = __half2float(input[index]);
}

__global__ void sigmoid_half_to_float_kernel(
    const __half* input,
    float* output,
    std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    const float value = __half2float(input[index]);
    output[index] = 1.0F / (1.0F + expf(-value));
  }
}

__global__ void sigmoid_float_kernel(
    const float* input,
    float* output,
    std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    output[index] = 1.0F / (1.0F + expf(-input[index]));
  }
}


// Fixed GPU row: enabled, vertex count, normalized xy vertices. Boundary is inside.
__device__ __forceinline__ bool point_in_region(float x, float y, const float* region) {
  bool inside = false;
  const int count = static_cast<int>(region[1]);
  for (int i = 0, j = count - 1; i < count; j = i++) {
    const float ax = region[2 + 2*j], ay = region[3 + 2*j];
    const float bx = region[2 + 2*i], by = region[3 + 2*i];
    const float cross = (x-ax)*(by-ay) - (y-ay)*(bx-ax);
    if (fabsf(cross) <= 1.0e-7F && x >= fminf(ax,bx)-1.0e-7F &&
        x <= fmaxf(ax,bx)+1.0e-7F && y >= fminf(ay,by)-1.0e-7F && y <= fmaxf(ay,by)+1.0e-7F)
      return true;
    if ((ay > y) != (by > y) && x < (bx-ax)*(y-ay)/(by-ay)+ax) inside = !inside;
  }
  return inside;
}
__device__ __forceinline__ bool box_in_region(const float* box, const float* region) {
  return !region || region[0] == 0.0F ||
      (point_in_region(box[0], box[1], region) && point_in_region(box[2], box[1], region) &&
       point_in_region(box[2], box[3], region) && point_in_region(box[0], box[3], region));
}

// The model emits P4 local peaks. Selection only checks validity and ranks them.
__global__ void prepare_detection_scores_kernel(
    const float* logits, const float* boxes, float* scores,
    int candidate_count, float threshold, const float* region) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= candidate_count) return;
  scores[index] = -1.0e30F;
  const float logit = logits[index];
  if (!isfinite(logit)) return;
  const float score = 1.0F / (1.0F + expf(-logit));
  if (score < threshold) return;
  const float* box = boxes + index * 4;
  if (!isfinite(box[0]) || !isfinite(box[1]) || !isfinite(box[2]) ||
      !isfinite(box[3]) || box[2] <= box[0] || box[3] <= box[1] ||
      !box_in_region(box, region)) return;
  scores[index] = score;
}

template<int BlockTopCandidates>
__global__ void select_block_top_scores_kernel(
    const float* candidate_scores,
    int encoded_count,
    float* block_top_scores,
    std::int32_t* block_top_indices) {
  __shared__ float lane_scores[kThreads];
  __shared__ int lane_indices[kThreads];
  __shared__ float reduction_scores[kThreads];
  __shared__ int reduction_indices[kThreads];
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  lane_scores[threadIdx.x] =
      index < encoded_count ? candidate_scores[index] : -1.0e30F;
  lane_indices[threadIdx.x] = index < encoded_count ? index : -1;
  __syncthreads();
  for (int rank = 0; rank < BlockTopCandidates; ++rank) {
    reduction_scores[threadIdx.x] = lane_scores[threadIdx.x];
    reduction_indices[threadIdx.x] = lane_indices[threadIdx.x];
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
      if (threadIdx.x < offset) {
        const float other_score = reduction_scores[threadIdx.x + offset];
        const int other_index = reduction_indices[threadIdx.x + offset];
        if (other_score > reduction_scores[threadIdx.x] ||
            (other_score == reduction_scores[threadIdx.x] &&
             other_index >= 0 &&
             (reduction_indices[threadIdx.x] < 0 ||
              other_index < reduction_indices[threadIdx.x]))) {
          reduction_scores[threadIdx.x] = other_score;
          reduction_indices[threadIdx.x] = other_index;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const int output = blockIdx.x * BlockTopCandidates + rank;
      block_top_scores[output] = reduction_scores[0];
      block_top_indices[output] = reduction_indices[0];
    }
    const int selected_lane =
        reduction_indices[0] - blockIdx.x * blockDim.x;
    __syncthreads();
    if (static_cast<int>(threadIdx.x) == selected_lane) {
      lane_scores[threadIdx.x] = -1.0e30F;
      lane_indices[threadIdx.x] = -1;
    }
    __syncthreads();
  }
}

__global__ void select_top_detections_kernel(
    float* top_candidate_scores,
    const std::int32_t* top_candidate_indices,
    const float* candidate_boxes,
    int top_candidate_count,
    float* selected_boxes,
    float* selected_scores,
    std::int32_t* selected_valid,
    std::int32_t* selected_classes,
    int selected_capacity) {
  __shared__ float reduction_scores[kThreads];
  __shared__ int reduction_indices[kThreads];
  __shared__ float top_scores[kDetectionCapacity];
  __shared__ int top_indices[kDetectionCapacity];

  for (int rank = 0; rank < selected_capacity; ++rank) {
    float best_score = -1.0e30F;
    int best_index = -1;
    for (int index = threadIdx.x;
         index < top_candidate_count;
         index += blockDim.x) {
      const float score = top_candidate_scores[index];
      if (score > best_score || (score == best_score && index < best_index)) {
        best_score = score;
        best_index = index;
      }
    }
    reduction_scores[threadIdx.x] = best_score;
    reduction_indices[threadIdx.x] = best_index;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
      if (threadIdx.x < offset) {
        const float other_score = reduction_scores[threadIdx.x + offset];
        const int other_index = reduction_indices[threadIdx.x + offset];
        if (other_score > reduction_scores[threadIdx.x] ||
            (other_score == reduction_scores[threadIdx.x] &&
             other_index >= 0 &&
             (reduction_indices[threadIdx.x] < 0 ||
              other_index < reduction_indices[threadIdx.x]))) {
          reduction_scores[threadIdx.x] = other_score;
          reduction_indices[threadIdx.x] = other_index;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      top_scores[rank] = reduction_scores[0];
      top_indices[rank] = reduction_indices[0] < 0
          ? -1
          : top_candidate_indices[reduction_indices[0]];
      if (reduction_indices[0] >= 0) {
        top_candidate_scores[reduction_indices[0]] = -1.0e30F;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x != 0) return;
  for (int output = 0; output < selected_capacity; ++output) {
    selected_scores[output] = 0.0F;
    selected_valid[output] = 0;
    selected_classes[output] = 0;
    for (int axis = 0; axis < 4; ++axis) {
      selected_boxes[output * 4 + axis] = 0.0F;
    }
  }
  int output_count = 0;
  for (int rank = 0;
       rank < selected_capacity && output_count < selected_capacity;
       ++rank) {
    const int encoded = top_indices[rank];
    if (encoded < 0 || !isfinite(top_scores[rank]) || top_scores[rank] <= 0.0F) {
      break;
    }
    const float* box = candidate_boxes + encoded * 4;
    for (int axis = 0; axis < 4; ++axis) {
      selected_boxes[output_count * 4 + axis] =
          fminf(fmaxf(box[axis], 0.0F), 1.0F);
    }
    selected_scores[output_count] = top_scores[rank];
    selected_valid[output_count] = 1;
    selected_classes[output_count] = 0;
    ++output_count;
  }
}

__global__ void paste_roi_mask_kernel(
    const float* roi_logits,
    const float* box,
    const float* score,
    float* fullres_logits,
    float* fullres_probabilities,
    int roi_height,
    int roi_width,
    int image_height,
    int image_width) {
  const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
  if (pixel >= image_height * image_width) return;
  const int y = pixel / image_width;
  const int x = pixel - y * image_width;
  const float image_x = (static_cast<float>(x) + 0.5F) / image_width;
  const float image_y = (static_cast<float>(y) + 0.5F) / image_height;
  float logit = -20.0F;
  const float box_width = box[2] - box[0];
  const float box_height = box[3] - box[1];
  if (isfinite(*score) && *score >= 0.05F &&
      box_width > 0.0F && box_height > 0.0F &&
      image_x >= box[0] && image_x < box[2] &&
      image_y >= box[1] && image_y < box[3]) {
    const float roi_x =
        ((image_x - box[0]) / box_width) * roi_width - 0.5F;
    const float roi_y =
        ((image_y - box[1]) / box_height) * roi_height - 0.5F;
    logit = bilinear_zero(roi_logits, roi_height, roi_width, roi_x, roi_y);
  }
  fullres_logits[pixel] = logit;
  fullres_probabilities[pixel] =
      logit <= -20.0F ? 0.0F : 1.0F / (1.0F + expf(-logit));
}

__global__ void fill_float_kernel(float* output, std::size_t count, float value) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) output[index] = value;
}

__global__ void pack_object_detections_kernel(
    const float* object_boxes, const float* object_mask_boxes,
    const float* object_logits,
    float* boxes, float* mask_boxes, float* scores, std::int32_t* valid,
    std::int32_t* classes, float* logits, float* probabilities, int batch,
    const float* regions) {
  constexpr int objects = neural_perception::runtime::kObjectCapacity;
  constexpr int source_roi = neural_perception::runtime::kObjectMaskRoiSize;
  constexpr int roi = neural_perception::runtime::kMaskRoiSize;
  constexpr int pixels = roi * roi;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= batch * kDetectionCapacity * pixels) return;
  const int slot = index / pixels;
  const int pixel = index % pixels;
  const int view = slot / kDetectionCapacity;
  const int detection = slot % kDetectionCapacity;
  const int source_slot = view * objects + detection;
  const float* source_box = object_boxes + source_slot * 4;
  const float* crop = object_mask_boxes + source_slot * 4;
  bool usable = true;
  for (int axis = 0; axis < 4; ++axis) usable &= isfinite(source_box[axis]) && isfinite(crop[axis]);
  usable &= source_box[2] > source_box[0] && source_box[3] > source_box[1];
  usable &= crop[2] > crop[0] && crop[3] > crop[1];
  usable &= valid[slot] != 0;
  if (pixel < 4) {
    boxes[slot * 4 + pixel] = usable ? source_box[pixel] : 0.0F;
    // Do not clip expanded mask crops: this changes ROI sampling geometry.
    mask_boxes[slot * 4 + pixel] = usable ? crop[pixel] : 0.0F;
  }
  // Preserve deployment polygon clipping for expanded mask crops.
  const float* region = regions ? regions + view * kRegionRowSize : nullptr;
  const float px = crop[0] + (pixel % roi + .5F) * (crop[2] - crop[0]) / roi;
  const float py = crop[1] + (pixel / roi + .5F) * (crop[3] - crop[1]) / roi;
  const bool inside = !region || region[0] == 0.F || point_in_region(px, py, region);
  float logit = -20.0F;
  if (usable && inside) {
    {
      const float x = fminf(fmaxf((pixel % roi + 0.5F) * source_roi / roi - 0.5F, 0.0F), source_roi - 1.0F);
      const float y = fminf(fmaxf((pixel / roi + 0.5F) * source_roi / roi - 0.5F, 0.0F), source_roi - 1.0F);
      logit = bilinear_zero(object_logits + source_slot * source_roi * source_roi,
                            source_roi, source_roi, x, y);
    }
  }
  logits[index] = logit;
  probabilities[index] = usable && inside ? 1.0F / (1.0F + expf(-logit)) : 0.0F;
}

__device__ __forceinline__ bool valid_stereo_depth(
    float disparity,
    int pixel_x,
    float focal_baseline,
    float depth_minimum,
    float depth_maximum,
    float minimum_disparity,
    float* depth) {
  if (!isfinite(disparity) || disparity <= minimum_disparity ||
      static_cast<float>(pixel_x) - disparity < 0.0F) {
    return false;
  }
  const float value = focal_baseline / disparity;
  if (!isfinite(value) || value < depth_minimum || value > depth_maximum) {
    return false;
  }
  *depth = value;
  return true;
}

__global__ void disparity_to_depth_candidates_kernel(
    const float* disparity,
    float* depth_candidates,
    std::uint8_t* valid_mask,
    int height,
    int width,
    float focal_baseline,
    float depth_minimum,
    float depth_maximum,
    float minimum_disparity,
    float disparity_edge_threshold,
    float flying_pixel_tolerance) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int pixels = height * width;
  if (index >= pixels) {
    return;
  }
  const int y = index / width;
  const int x = index - y * width;
  const float center_disparity = disparity[index];
  float center_depth = 0.0F;
  if (!valid_stereo_depth(
          center_disparity,
          x,
          focal_baseline,
          depth_minimum,
          depth_maximum,
          minimum_disparity,
          &center_depth)) {
    depth_candidates[index] = 0.0F;
    valid_mask[index] = 0;
    return;
  }

  const int neighbor_indices[4] = {
      y * width + max(x - 1, 0),
      y * width + min(x + 1, width - 1),
      max(y - 1, 0) * width + x,
      min(y + 1, height - 1) * width + x,
  };
  const int neighbor_x[4] = {
      max(x - 1, 0), min(x + 1, width - 1), x, x};
  float maximum_depth_difference = 0.0F;
  bool disparity_edge = false;
#pragma unroll
  for (int neighbor = 0; neighbor < 4; ++neighbor) {
    const float neighbor_disparity = disparity[neighbor_indices[neighbor]];
    float neighbor_depth = center_depth;
    if (valid_stereo_depth(
            neighbor_disparity,
            neighbor_x[neighbor],
            focal_baseline,
            depth_minimum,
            depth_maximum,
            minimum_disparity,
            &neighbor_depth)) {
      disparity_edge |=
          fabsf(center_disparity - neighbor_disparity) > disparity_edge_threshold;
      maximum_depth_difference = fmaxf(
          maximum_depth_difference, fabsf(center_depth - neighbor_depth));
    }
  }
  const bool flying_pixel =
      maximum_depth_difference > flying_pixel_tolerance * center_depth;
  if (disparity_edge || flying_pixel) {
    depth_candidates[index] = 0.0F;
    valid_mask[index] = 0;
    return;
  }
  depth_candidates[index] = center_depth;
  valid_mask[index] = 1;
}

__global__ void bilateral_depth_filter_kernel(
    const float* depth_candidates,
    const std::uint8_t* valid_mask,
    float* filtered_depth,
    int height,
    int width,
    float inverse_sigma_spatial_sq2,
    float inverse_sigma_depth_sq2) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int pixels = height * width;
  if (index >= pixels) {
    return;
  }
  if (valid_mask[index] == 0) {
    filtered_depth[index] = 0.0F;
    return;
  }
  const int y = index / width;
  const int x = index - y * width;
  const float center_depth = depth_candidates[index];
  float weighted_depth = 0.0F;
  float total_weight = 0.0F;
#pragma unroll
  for (int dy = -1; dy <= 1; ++dy) {
    const int neighbor_y = y + dy;
    if (neighbor_y < 0 || neighbor_y >= height) {
      continue;
    }
#pragma unroll
    for (int dx = -1; dx <= 1; ++dx) {
      const int neighbor_x = x + dx;
      if (neighbor_x < 0 || neighbor_x >= width) {
        continue;
      }
      const int neighbor_index = neighbor_y * width + neighbor_x;
      if (valid_mask[neighbor_index] == 0) {
        continue;
      }
      const float neighbor_depth = depth_candidates[neighbor_index];
      const float spatial_distance = static_cast<float>(dx * dx + dy * dy);
      const float depth_difference = neighbor_depth - center_depth;
      const float weight = expf(
          -spatial_distance * inverse_sigma_spatial_sq2 -
          depth_difference * depth_difference * inverse_sigma_depth_sq2);
      weighted_depth = fmaf(weight, neighbor_depth, weighted_depth);
      total_weight += weight;
    }
  }
  filtered_depth[index] =
      total_weight > 1.0e-8F ? weighted_depth / total_weight : center_depth;
}

__global__ void rectify_yuyv_stereo_kernel(
    const std::uint8_t* const* stereo_yuyv_pointer,
    int source_eye_width,
    int source_height,
    const float* left_map_xy,
    const float* right_map_xy,
    std::uint8_t* left_rgb,
    __half* left_half_nchw,
    __half* right_half_nchw,
    int output_pixels) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_pixels) {
    return;
  }
  const std::uint8_t* stereo_yuyv = *stereo_yuyv_pointer;
  const int full_width = source_eye_width * 2;
  const float left_x = left_map_xy[index * 2];
  const float left_y = left_map_xy[index * 2 + 1];
  const float right_x = right_map_xy[index * 2] + source_eye_width;
  const float right_y = right_map_xy[index * 2 + 1];
  const bool left_valid = left_x >= 0 && left_x <= source_eye_width - 1 &&
                          left_y >= 0 && left_y <= source_height - 1;
  const bool right_valid = right_x >= source_eye_width && right_x <= full_width - 1 &&
                           right_y >= 0 && right_y <= source_height - 1;
  const Rgb left = left_valid ? bilinear_yuyv(
      stereo_yuyv, full_width, source_height, left_x, left_y) : Rgb{0, 0, 0};
  const Rgb right = right_valid ? bilinear_yuyv(
      stereo_yuyv, full_width, source_height, right_x, right_y) : Rgb{0, 0, 0};
  left_rgb[index * 3] = clamp_u8(left.r);
  left_rgb[index * 3 + 1] = clamp_u8(left.g);
  left_rgb[index * 3 + 2] = clamp_u8(left.b);
  constexpr float scale = 1.0F / 255.0F;
  left_half_nchw[index] = __float2half(left.r * scale);
  left_half_nchw[output_pixels + index] = __float2half(left.g * scale);
  left_half_nchw[2 * output_pixels + index] = __float2half(left.b * scale);
  right_half_nchw[index] = __float2half(right.r * scale);
  right_half_nchw[output_pixels + index] = __float2half(right.g * scale);
  right_half_nchw[2 * output_pixels + index] = __float2half(right.b * scale);
}

__global__ void mask_invalid_rectification_kernel(
    float* disparity, const float* left, const float* right,
    int pixels, int width, int height) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pixels) return;
  const float* maps[2] = {left, right};
  for (int eye = 0; eye < 2; ++eye) {
    const float* map = maps[eye];
    const float x = map[i * 2], y = map[i * 2 + 1];
    if (!(x >= 0 && x <= width - 1 && y >= 0 && y <= height - 1))
      disparity[i] = nanf("");
  }
}

__global__ void prepare_robot_sphere_mask_kernel(
    const float* robot_state,
    std::uint8_t* fullres_mask,
    int pixels,
    int enabled_index) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < pixels) {
    fullres_mask[index] = robot_state[enabled_index] >= 0.5F ? 0 : 1;
  }
}

__global__ void transform_robot_spheres_kernel(
    const float* link_positions,
    const float* link_quaternions,
    const float* reference_spheres,
    const std::int16_t* sphere_link_map,
    float* transformed_spheres,
    int link_count,
    int sphere_count) {
  const int sphere_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (sphere_index >= sphere_count) return;
  const int link_index = sphere_link_map[sphere_index];
  if (link_index < 0 || link_index >= link_count) return;
  const float* source = reference_spheres + sphere_index * 4;
  const float* position = link_positions + link_index * 3;
  const float* quaternion = link_quaternions + link_index * 4;
  const float w = quaternion[0];
  const float qx = quaternion[1];
  const float qy = quaternion[2];
  const float qz = quaternion[3];
  const float vx = source[0];
  const float vy = source[1];
  const float vz = source[2];
  const float tx = 2.0F * (qy * vz - qz * vy);
  const float ty = 2.0F * (qz * vx - qx * vz);
  const float tz = 2.0F * (qx * vy - qy * vx);
  float* output = transformed_spheres + sphere_index * 4;
  output[0] = position[0] + vx + w * tx + qy * tz - qz * ty;
  output[1] = position[1] + vy + w * ty + qz * tx - qx * tz;
  output[2] = position[2] + vz + w * tz + qx * ty - qy * tx;
  output[3] = source[3];
}

__global__ void rasterize_robot_spheres_kernel(
    const float* robot_state,
    const float* spheres_base,
    std::uint8_t* fullres_mask,
    int joint_count,
    int sphere_count,
    int height,
    int width) {
  const int sphere_index = blockIdx.x;
  const int enabled_index = joint_count + 16 + 4;
  if (sphere_index >= sphere_count || robot_state[enabled_index] < 0.5F) {
    return;
  }
  const float* sphere = spheres_base + sphere_index * 4;
  const float radius = sphere[3];
  const float* camera_from_base = robot_state + joint_count;
  const float x = fmaf(camera_from_base[0], sphere[0],
      fmaf(camera_from_base[1], sphere[1],
      fmaf(camera_from_base[2], sphere[2], camera_from_base[3])));
  const float y = fmaf(camera_from_base[4], sphere[0],
      fmaf(camera_from_base[5], sphere[1],
      fmaf(camera_from_base[6], sphere[2], camera_from_base[7])));
  const float z = fmaf(camera_from_base[8], sphere[0],
      fmaf(camera_from_base[9], sphere[1],
      fmaf(camera_from_base[10], sphere[2], camera_from_base[11])));
  if (radius <= 0.0F || z <= radius) {
    return;
  }
  const float* intrinsics = camera_from_base + 16;
  const float u = intrinsics[0] * x / z + intrinsics[2];
  const float v = intrinsics[1] * y / z + intrinsics[3];
  const float radius_pixels = fmaxf(intrinsics[0], intrinsics[1]) * radius / z;
  // Pillow's ImageDraw rasterizer (used by data generation) evaluates coverage
  // on pixel centers and includes the ellipse endpoint.  A half-pixel radius
  // expansion reproduces that discrete convention before the 2x2 max-pool.
  const float raster_radius = radius_pixels + 0.5F;
  const int min_x = max(0, static_cast<int>(floorf(u - raster_radius)));
  const int max_x = min(width - 1, static_cast<int>(ceilf(u + raster_radius)));
  const int min_y = max(0, static_cast<int>(floorf(v - raster_radius)));
  const int max_y = min(height - 1, static_cast<int>(ceilf(v + raster_radius)));
  const int box_width = max_x - min_x + 1;
  const int box_height = max_y - min_y + 1;
  if (box_width <= 0 || box_height <= 0) {
    return;
  }
  const float inverse_radius_squared = 1.0F / (raster_radius * raster_radius);
  const int box_pixels = box_width * box_height;
  for (int local = threadIdx.x; local < box_pixels; local += blockDim.x) {
    const int pixel_x = min_x + local % box_width;
    const int pixel_y = min_y + local / box_width;
    const float dx = static_cast<float>(pixel_x) + 0.5F - u;
    const float dy = static_cast<float>(pixel_y) + 0.5F - v;
    if (fmaf(dx * dx + dy * dy, inverse_radius_squared, -1.0F) <= 0.0F) {
      // Every contender stores the same value, so overlap needs no atomic.
      fullres_mask[pixel_y * width + pixel_x] = 1;
    }
  }
}

__global__ void maxpool_robot_sphere_mask_kernel(
    const std::uint8_t* fullres_mask,
    __half* halfres_mask,
    int full_height,
    int full_width) {
  const int half_width = full_width / 2;
  const int half_pixels = (full_height / 2) * half_width;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= half_pixels) {
    return;
  }
  const int y = (index / half_width) * 2;
  const int x = (index % half_width) * 2;
  const int row0 = y * full_width + x;
  const int row1 = row0 + full_width;
  const std::uint8_t value =
      fullres_mask[row0] | fullres_mask[row0 + 1] |
      fullres_mask[row1] | fullres_mask[row1 + 1];
  halfres_mask[index] = value ? __float2half(1.0F) : __float2half(0.0F);
}

}  // namespace

void launch_rgb_u8_to_half_nchw(
    const std::uint8_t* input,
    __half* output,
    int height,
    int width,
    cudaStream_t stream) {
  const int pixels = height * width;
  rgb_u8_to_half_nchw_kernel<<<(pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      input, output, pixels);
}

void launch_fill_half(
    __half* output,
    std::size_t elements,
    float value,
    cudaStream_t stream) {
  fill_half_kernel<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      output, elements, __float2half(value));
}

void launch_half_to_float(
    const __half* input,
    float* output,
    std::size_t elements,
    cudaStream_t stream) {
  half_to_float_kernel<<<
      (elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      input, output, elements);
}

void launch_sigmoid_half_to_float(
    const __half* input,
    float* output,
    std::size_t elements,
    cudaStream_t stream) {
  sigmoid_half_to_float_kernel<<<
      (elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      input, output, elements);
}

void launch_sigmoid_float(
    const float* input,
    float* output,
    std::size_t elements,
    cudaStream_t stream) {
  sigmoid_float_kernel<<<
      (elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      input, output, elements);
}

void launch_select_object_detections(
    const float* quality_logits, const float* candidate_boxes_xyxy,
    float* candidate_scores, float* block_top_scores, std::int32_t* block_top_indices,
    float* selected_boxes_xyxy, float* selected_scores, std::int32_t* selected_valid,
    std::int32_t* selected_classes, int image_height, int image_width,
    int selected_capacity, float score_threshold, cudaStream_t stream, const float* region) {
  if (selected_capacity < 1 || selected_capacity > kDetectionCapacity) return;
  static_assert(kThreads == 256);
  const int count = detection_candidate_count(image_height, image_width);
  const int blocks = (count + kThreads - 1) / kThreads;
  prepare_detection_scores_kernel<<<blocks, kThreads, 0, stream>>>(
      quality_logits, candidate_boxes_xyxy, candidate_scores, count,
      score_threshold, region);
  select_block_top_scores_kernel<kDetectionCapacity><<<blocks, kThreads, 0, stream>>>(
      candidate_scores, count, block_top_scores, block_top_indices);
  select_top_detections_kernel<<<1, kThreads, 0, stream>>>(
      block_top_scores, block_top_indices, candidate_boxes_xyxy,
      blocks * kDetectionCapacity, selected_boxes_xyxy, selected_scores,
      selected_valid, selected_classes, selected_capacity);
}

void launch_paste_roi_mask(
    const float* roi_logits,
    const float* box_xyxy,
    const float* score,
    float* fullres_logits,
    float* fullres_probabilities,
    int roi_height,
    int roi_width,
    int image_height,
    int image_width,
    cudaStream_t stream) {
  const int pixels = image_height * image_width;
  paste_roi_mask_kernel<<<
      (pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      roi_logits,
      box_xyxy,
      score,
      fullres_logits,
      fullres_probabilities,
      roi_height,
      roi_width,
      image_height,
      image_width);
}

void launch_fill_float(float* output, std::size_t elements, float value,
                       cudaStream_t stream) {
  fill_float_kernel<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(output, elements, value);
}

void launch_pack_object_detections(
    const float* object_boxes, const float* object_mask_boxes,
    const float* object_logits,
    float* boxes, float* mask_boxes, float* scores, std::int32_t* valid,
    std::int32_t* classes, float* logits, float* probabilities,
    int batch, cudaStream_t stream, const float* regions) {
  const int elements = batch * kDetectionCapacity *
      neural_perception::runtime::kMaskRoiSize * neural_perception::runtime::kMaskRoiSize;
  pack_object_detections_kernel<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      object_boxes, object_mask_boxes, object_logits, boxes, mask_boxes, scores, valid, classes,
      logits, probabilities, batch, regions);
}



void launch_disparity_to_depth_candidates(
    const float* disparity,
    float* depth_candidates,
    std::uint8_t* valid_mask,
    int height,
    int width,
    float focal_baseline,
    float depth_minimum,
    float depth_maximum,
    float minimum_disparity,
    float disparity_edge_threshold,
    float flying_pixel_tolerance,
    cudaStream_t stream) {
  const int pixels = height * width;
  disparity_to_depth_candidates_kernel<<<
      (pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      disparity,
      depth_candidates,
      valid_mask,
      height,
      width,
      focal_baseline,
      depth_minimum,
      depth_maximum,
      minimum_disparity,
      disparity_edge_threshold,
      flying_pixel_tolerance);
}

void launch_bilateral_depth_filter(
    const float* depth_candidates,
    const std::uint8_t* valid_mask,
    float* filtered_depth,
    int height,
    int width,
    float sigma_spatial,
    float sigma_depth,
    cudaStream_t stream) {
  const int pixels = height * width;
  const float inverse_sigma_spatial_sq2 = 1.0F / (2.0F * sigma_spatial * sigma_spatial);
  const float inverse_sigma_depth_sq2 = 1.0F / (2.0F * sigma_depth * sigma_depth);
  bilateral_depth_filter_kernel<<<
      (pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      depth_candidates,
      valid_mask,
      filtered_depth,
      height,
      width,
      inverse_sigma_spatial_sq2,
      inverse_sigma_depth_sq2);
}

void launch_rectify_yuyv_stereo(
    const std::uint8_t* const* stereo_yuyv_pointer,
    int source_eye_width,
    int source_height,
    const float* left_map_xy,
    const float* right_map_xy,
    std::uint8_t* left_rgb,
    __half* left_half_nchw,
    __half* right_half_nchw,
    int output_height,
    int output_width,
    cudaStream_t stream) {
  const int pixels = output_height * output_width;
  rectify_yuyv_stereo_kernel<<<
      (pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      stereo_yuyv_pointer,
      source_eye_width,
      source_height,
      left_map_xy,
      right_map_xy,
      left_rgb,
      left_half_nchw,
      right_half_nchw,
      pixels);
}

void launch_mask_invalid_rectification(
    float* disparity, const float* left_map_xy, const float* right_map_xy,
    int output_pixels, int source_eye_width, int source_height, cudaStream_t stream) {
  mask_invalid_rectification_kernel<<<(output_pixels + kThreads - 1) / kThreads,
      kThreads, 0, stream>>>(disparity, left_map_xy, right_map_xy,
                            output_pixels, source_eye_width, source_height);
}

void launch_robot_sphere_mask_from_link_poses(
    const float* robot_state,
    const float* link_positions,
    const float* link_quaternions,
    const float* reference_spheres,
    const std::int16_t* sphere_link_map,
    float* transformed_spheres,
    std::uint8_t* fullres_mask,
    __half* halfres_mask,
    int joint_count,
    int link_count,
    int sphere_count,
    int full_height,
    int full_width,
    cudaStream_t stream) {
  transform_robot_spheres_kernel<<<
      (sphere_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          link_positions, link_quaternions, reference_spheres,
          sphere_link_map, transformed_spheres, link_count, sphere_count);
  const int full_pixels = full_height * full_width;
  const int enabled_index = joint_count + 16 + 4;
  prepare_robot_sphere_mask_kernel<<<
      (full_pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          robot_state, fullres_mask, full_pixels, enabled_index);
  rasterize_robot_spheres_kernel<<<sphere_count, 128, 0, stream>>>(
      robot_state,
      transformed_spheres,
      fullres_mask,
      joint_count,
      sphere_count,
      full_height,
      full_width);
  const int half_pixels = (full_height / 2) * (full_width / 2);
  maxpool_robot_sphere_mask_kernel<<<
      (half_pixels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          fullres_mask, halfres_mask, full_height, full_width);
}





}  // namespace robot_deploy
