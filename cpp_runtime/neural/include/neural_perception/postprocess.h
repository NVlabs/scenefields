// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "runtime.h"

namespace robot_deploy {
// Invalidate depth where full-view rectification samples outside either eye.
void launch_mask_invalid_rectification(
    float* disparity, const float* left_map_xy, const float* right_map_xy,
    int output_pixels, int source_eye_width, int source_height, cudaStream_t stream);

constexpr int kRegionMaxVertices = 32;
constexpr int kRegionRowSize = 2 + 2 * kRegionMaxVertices;
// Separable maximum filter. Radius is GPU-resident so graph replay sees UI edits.
void launch_dilate_robot_mask(float* probability, float* logits, float* scratch,
                              const int* radius, int height, int width, cudaStream_t stream);
// Camera-major [enabled, u, v, radius_x, radius_y], normalized image units.


// Dense center predictions occupy the stride-four grid only.
constexpr int detection_candidate_count(int height, int width) {
  return ((height + 3) / 4) * ((width + 3) / 4);
}
// Keeping 24 per 256-element block preserves the exact global top 24.
constexpr int detection_selection_scratch_count(int height, int width) {
  return ((detection_candidate_count(height, width) + 255) / 256) *
      neural_perception::runtime::kDetectionCapacity;
}

void launch_rgb_u8_to_half_nchw(
    const std::uint8_t* input,
    __half* output,
    int height,
    int width,
    cudaStream_t stream);

void launch_fill_half(
    __half* output,
    std::size_t elements,
    float value,
    cudaStream_t stream);

void launch_half_to_float(
    const __half* input,
    float* output,
    std::size_t elements,
    cudaStream_t stream);

void launch_sigmoid_half_to_float(
    const __half* input,
    float* output,
    std::size_t elements,
    cudaStream_t stream);

void launch_sigmoid_float(
    const float* input,
    float* output,
    std::size_t elements,
    cudaStream_t stream);

// P4-only CenterNet peaks, exact top 24, with no IoU suppression. Allocate
// candidate_scores with detection_candidate_count elements and both block-top
// scratch arrays with detection_selection_scratch_count elements. Capacity 1..24.
void launch_select_object_detections(
    const float* quality_logits, const float* candidate_boxes_xyxy,
    float* candidate_scores, float* block_top_scores, std::int32_t* block_top_indices,
    float* selected_boxes_xyxy, float* selected_scores, std::int32_t* selected_valid,
    std::int32_t* selected_classes, int image_height, int image_width,
    int selected_capacity, float score_threshold, cudaStream_t stream, const float* region);

// Paste one normalized ROI mask into a full-resolution image. Pixels outside
// the crop receive a strongly negative logit and zero probability.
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
    cudaStream_t stream);

// Pack 24 object masks; the reserved consumer slot stays invalid.
// Canonical output has 25 detections and 112x112 logits/probabilities per ROI.
// Object-only segmentation adapter; reserved slot 24 is always invalid.
void launch_pack_object_detections(
    const float* object_boxes, const float* object_mask_boxes,
    const float* object_logits,
    float* boxes, float* mask_boxes, float* scores, std::int32_t* valid,
    std::int32_t* classes, float* logits, float* probabilities,
    int batch, cudaStream_t stream, const float* regions);



void launch_fill_float(float* output, std::size_t elements, float value,
                       cudaStream_t stream);

// Convert left-view disparity to metric depth while rejecting invalid stereo
// geometry, sharp disparity interpolation bands, and flying
// pixels. Rejected pixels are written as zero and marked invalid internally.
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
    cudaStream_t stream);

// Apply a per-frame 3x3 bilateral filter to valid metric depth candidates.
// Invalid pixels remain exactly zero and never contribute to neighboring
// pixels, so zero is an unambiguous validity sentinel in the public output.
void launch_bilateral_depth_filter(
    const float* depth_candidates,
    const std::uint8_t* valid_mask,
    float* filtered_depth,
    int height,
    int width,
    float sigma_spatial,
    float sigma_depth,
    cudaStream_t stream);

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
    cudaStream_t stream);

// Transforms link-local collision spheres, projects them through
// camera_from_base and the left camera
// intrinsics, then reproduces the training cache's 2x2 max reduction.
// robot_state layout: q[7], camera_from_base[16] row-major,
// intrinsics[fx,fy,cx,cy], enabled (0 gives the all-white fallback).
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
    cudaStream_t stream);

}  // namespace robot_deploy
