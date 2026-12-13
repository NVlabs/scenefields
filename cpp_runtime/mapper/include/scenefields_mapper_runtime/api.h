// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(SCENEFIELDS_MAPPER_RUNTIME_BUILD)
#define SCENEFIELDS_MAPPER_API __declspec(dllexport)
#else
#define SCENEFIELDS_MAPPER_API __declspec(dllimport)
#endif
#else
#define SCENEFIELDS_MAPPER_API __attribute__((visibility("default")))
#endif

typedef struct SceneFieldsMapperRuntime SceneFieldsMapperRuntime;

typedef struct SceneFieldsMapperFrame {
  uint64_t depth_images;
  uint64_t rgb_images;
  uint64_t intrinsics;
  uint64_t cam_positions;
  uint64_t cam_quaternions;
  /* Optional uint8 [camera, height, width] compact instance slots. */
  uint64_t instance_image;
  uint64_t stream;
} SceneFieldsMapperFrame;

typedef struct SceneFieldsMapperFeatureFrame {
  SceneFieldsMapperFrame frame;
  uint64_t feature_grid;
} SceneFieldsMapperFeatureFrame;

typedef struct SceneFieldsMapperSemanticFilter {
  /* Optional float32 CUDA vector. Null when target_class is non-negative. */
  uint64_t target;
  /* Direct categorical target, or -1 to derive it from target. */
  int target_class;
  float min_similarity;
  int use_min_similarity;
  int require_argmax;
  int exclude;
  /* Additionally exclude this compact instance slot (1..255), or 0 for none.
   * Works with inclusion or exclusion filters and requires per-voxel features/instances. Only the filtered
   * TSDF view changes; stored geometry and instance evidence are preserved. */
  int exclude_instance_slot;
} SceneFieldsMapperSemanticFilter;

/* Borrowed read-only CUDA storage. Pointers remain stable for runtime lifetime. */
typedef struct SceneFieldsMapperDeviceView {
  uint64_t block_grid_rgb;
  uint64_t block_features;
  uint64_t block_feature_weight;
  uint64_t block_instance_state;
  uint64_t block_coords;
  uint64_t block_to_hash_slot;
  uint64_t num_allocated;
  uint64_t esdf_dist_field;
  int max_blocks;
  int block_size;
  int block_voxels;
  int color_grid_size;
  int color_grid_voxels;
  int feature_dim;
  int feature_block_grid_size;
  int feature_grid_voxels;
  int instance_grid_size;
  int instance_grid_voxels;
  int grid_shape[3];
  int esdf_shape[3];
  float origin[3];
  float voxel_size;
  float esdf_voxel_size;
} SceneFieldsMapperDeviceView;

typedef struct SceneFieldsMapperTextureFrame {
  uint64_t rgb_images;
  uint64_t visibility_depths;
  uint64_t intrinsics;
  uint64_t cam_positions;
  uint64_t cam_quaternions;
  uint64_t stream;
  int batch_count;
} SceneFieldsMapperTextureFrame;

enum {
  SCENEFIELDS_MAPPER_POSE_REFINER_SUCCESS = 0,
  SCENEFIELDS_MAPPER_POSE_REFINER_TOO_FEW_DEPTH_PIXELS = 1,
  SCENEFIELDS_MAPPER_POSE_REFINER_TOO_FEW_CORRESPONDENCES = 2,
  SCENEFIELDS_MAPPER_POSE_REFINER_LINEAR_SOLVE_FAILED = 3
};

typedef struct SceneFieldsMapperPoseRefinerConfig {
  int n_points;
  int minimum_valid_depth_pixels;
  int max_iterations;
  int inner_iterations;
  int n_samples_per_ray;
  int tile_block_dim;
  float distance_threshold;
  float min_valid_ratio;
  float depth_minimum_distance;
  float depth_maximum_distance;
  float minimum_tsdf_weight;
  float lambda_initial;
  float lambda_factor;
  float lambda_min;
  float lambda_max;
  float rho_min;
} SceneFieldsMapperPoseRefinerConfig;

typedef struct SceneFieldsMapperPoseRefinerResult {
  float final_error;
  float final_lambda;
  int iterations;
  int valid_count;
  int accepted_steps;
  int status;
} SceneFieldsMapperPoseRefinerResult;

enum {
  SCENEFIELDS_MAPPER_MESH_REQUIRED_VERTICES = 0,
  SCENEFIELDS_MAPPER_MESH_REQUIRED_TRIANGLES = 1,
  SCENEFIELDS_MAPPER_MESH_WRITTEN_VERTICES = 2,
  SCENEFIELDS_MAPPER_MESH_WRITTEN_TRIANGLES = 3,
  SCENEFIELDS_MAPPER_MESH_SURFACE_CUBES = 4,
  SCENEFIELDS_MAPPER_MESH_OVERFLOW_TRIANGLES = 5,
  SCENEFIELDS_MAPPER_MESH_COUNTER_COUNT = 6
};

enum {
  SCENEFIELDS_MAPPER_MESH_OUTPUT_VERTICES = 1,
  SCENEFIELDS_MAPPER_MESH_OUTPUT_TRIANGLES = 2,
  SCENEFIELDS_MAPPER_MESH_OUTPUT_NORMALS = 4,
  SCENEFIELDS_MAPPER_MESH_OUTPUT_COLORS = 8,
  SCENEFIELDS_MAPPER_MESH_OUTPUT_FACE_NORMALS = 16,
  SCENEFIELDS_MAPPER_MESH_OUTPUT_ALL = 15
};

SCENEFIELDS_MAPPER_API const char* scenefields_mapper_last_error(void);

SCENEFIELDS_MAPPER_API int scenefields_mapper_default_pose_refiner_config(
    SceneFieldsMapperPoseRefinerConfig* config);

SCENEFIELDS_MAPPER_API int scenefields_mapper_create(
    const char* artifact_dir,
    int device_ordinal,
    SceneFieldsMapperRuntime** runtime);

SCENEFIELDS_MAPPER_API void scenefields_mapper_destroy(SceneFieldsMapperRuntime* runtime);

SCENEFIELDS_MAPPER_API int scenefields_mapper_reset(
    SceneFieldsMapperRuntime* runtime,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_clear_instance_slot(
    SceneFieldsMapperRuntime* runtime,
    int instance_slot,
    uint64_t stream);

/*
 * Remove dynamic TSDF/RGB/features owned by an instance, then clear its slot.
 * semantic_class_mask == 0 removes directly owned voxels. Otherwise matching
 * feature-argmax voxels are removed from blocks near the instance.
 */
SCENEFIELDS_MAPPER_API int scenefields_mapper_remove_instance_geometry(
    SceneFieldsMapperRuntime* runtime,
    int instance_slot,
    uint64_t semantic_class_mask,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_integrate(
    SceneFieldsMapperRuntime* runtime,
    const SceneFieldsMapperFrame* frame);

SCENEFIELDS_MAPPER_API int scenefields_mapper_integrate_features(
    SceneFieldsMapperRuntime* runtime,
    const SceneFieldsMapperFeatureFrame* frame);

SCENEFIELDS_MAPPER_API int scenefields_mapper_extract_occupied(
    SceneFieldsMapperRuntime* runtime,
    uint64_t out_centers,
    uint64_t out_pool_indices,
    uint64_t out_count,
    int capacity,
    int surface_only,
    float sdf_threshold,
    uint64_t stream,
    int* required_count,
    int* written_count);

/*
 * Asynchronously sample observed TSDF zero-crossing squares, pruning |SDF|>=h/2.
 * CUDA outputs: positions float32[budget,3], source_voxels int32[budget,2]
 * (pool,local), count int32[1]. Only rows below count are valid; no refill.
 * instance_slot=-1 disables instance filtering. voxel_selection=0 disables the
 * optional CUDA uint8[max_blocks,block_voxels] selection. Filters intersect.
 * Geometry uses the full TSDF and renormalizes observed interpolation corners.
 * semantic_filter uses its existing target/target_class contract; instance
 * exclusion is not supported here. Warm up each budget before graph capture.
 * Calls/map writes must be serialized. No host count reads or TSDF mutations.
 */
SCENEFIELDS_MAPPER_API int scenefields_mapper_extract_occupied_points(
    SceneFieldsMapperRuntime* runtime, uint64_t out_positions,
    uint64_t out_source_voxels, uint64_t out_count, int sample_budget,
    int instance_slot, uint64_t voxel_selection,
    const SceneFieldsMapperSemanticFilter* semantic_filter, int seed, uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_extract_occupied_semantic(
    SceneFieldsMapperRuntime* runtime,
    uint64_t out_centers,
    uint64_t out_pool_indices,
    uint64_t out_count,
    int capacity,
    int surface_only,
    float sdf_threshold,
    const SceneFieldsMapperSemanticFilter* semantic_filter,
    uint64_t stream,
    int* required_count,
    int* written_count);

/** Lifetime count of successfully instantiated ESDF graphs (host-only). */
SCENEFIELDS_MAPPER_API int scenefields_mapper_get_esdf_graph_capture_count(SceneFieldsMapperRuntime* runtime,
                                                                 uint64_t* count);

SCENEFIELDS_MAPPER_API int scenefields_mapper_compute_esdf(
    SceneFieldsMapperRuntime* runtime,
    uint64_t out_dist_field,
    uint64_t stream);

/** Categorical filters on a nonzero stream reuse one fixed-shape CUDA graph.
 * Class, include/exclude mode, excluded instance and output are GPU query data.
 * Calls and map writes must be serialized on the runtime's owning stream. */
SCENEFIELDS_MAPPER_API int scenefields_mapper_compute_esdf_semantic(
    SceneFieldsMapperRuntime* runtime,
    uint64_t out_dist_field,
    const SceneFieldsMapperSemanticFilter* semantic_filter,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_render_depth(
    SceneFieldsMapperRuntime* runtime,
    uint64_t intrinsics,
    uint64_t cam_positions,
    uint64_t cam_quaternions,
    uint64_t out_hit_points,
    uint64_t out_hit_normals,
    uint64_t out_hit_depths,
    uint64_t out_hit_mask,
    int camera_count,
    int image_height,
    int image_width,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_render_depth_semantic(
    SceneFieldsMapperRuntime* runtime,
    uint64_t intrinsics,
    uint64_t cam_positions,
    uint64_t cam_quaternions,
    uint64_t out_hit_points,
    uint64_t out_hit_normals,
    uint64_t out_hit_depths,
    uint64_t out_hit_mask,
    int camera_count,
    int image_height,
    int image_width,
    const SceneFieldsMapperSemanticFilter* semantic_filter,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_render_color(
    SceneFieldsMapperRuntime* runtime,
    uint64_t intrinsics,
    uint64_t cam_positions,
    uint64_t cam_quaternions,
    uint64_t out_hit_points,
    uint64_t out_hit_normals,
    uint64_t out_hit_colors,
    uint64_t out_hit_depths,
    uint64_t out_hit_mask,
    int camera_count,
    int image_height,
    int image_width,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_render_color_semantic(
    SceneFieldsMapperRuntime* runtime,
    uint64_t intrinsics,
    uint64_t cam_positions,
    uint64_t cam_quaternions,
    uint64_t out_hit_points,
    uint64_t out_hit_normals,
    uint64_t out_hit_colors,
    uint64_t out_hit_depths,
    uint64_t out_hit_mask,
    int camera_count,
    int image_height,
    int image_width,
    const SceneFieldsMapperSemanticFilter* semantic_filter,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_render_features(
    SceneFieldsMapperRuntime* runtime,
    uint64_t intrinsics,
    uint64_t cam_positions,
    uint64_t cam_quaternions,
    uint64_t out_hit_normals,
    uint64_t out_hit_depths,
    uint64_t out_hit_mask,
    uint64_t out_feature_valid,
    uint64_t out_feature_block_indices,
    uint64_t out_feature_node_indices,
    int camera_count,
    int image_height,
    int image_width,
    int patch_top,
    int patch_left,
    int patch_height,
    int patch_width,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_render_features_semantic(
    SceneFieldsMapperRuntime* runtime,
    uint64_t intrinsics,
    uint64_t cam_positions,
    uint64_t cam_quaternions,
    uint64_t out_hit_normals,
    uint64_t out_hit_depths,
    uint64_t out_hit_mask,
    uint64_t out_feature_valid,
    uint64_t out_feature_block_indices,
    uint64_t out_feature_node_indices,
    int camera_count,
    int image_height,
    int image_width,
    int patch_top,
    int patch_left,
    int patch_height,
    int patch_width,
    const SceneFieldsMapperSemanticFilter* semantic_filter,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_gather_features(
    SceneFieldsMapperRuntime* runtime,
    uint64_t feature_valid,
    uint64_t feature_block_indices,
    uint64_t feature_node_indices,
    uint64_t out_features,
    int camera_count,
    int image_height,
    int image_width,
    int channel_start,
    int channel_count,
    int output_float16,
    uint64_t stream);

SCENEFIELDS_MAPPER_API int scenefields_mapper_extract_mesh(
    SceneFieldsMapperRuntime* runtime,
    uint64_t out_vertices,
    uint64_t out_normals,
    uint64_t out_colors,
    int vertex_capacity,
    float level,
    int surface_only,
    int refine_iterations,
    uint64_t stream,
    int* required_vertices,
    int* required_triangles,
    int* written_vertices,
    int* written_triangles);

SCENEFIELDS_MAPPER_API int scenefields_mapper_extract_mesh_semantic(
    SceneFieldsMapperRuntime* runtime,
    uint64_t out_vertices,
    uint64_t out_normals,
    uint64_t out_colors,
    int vertex_capacity,
    float level,
    int surface_only,
    int refine_iterations,
    const SceneFieldsMapperSemanticFilter* semantic_filter,
    uint64_t stream,
    int* required_vertices,
    int* required_triangles,
    int* written_vertices,
    int* written_triangles);

SCENEFIELDS_MAPPER_API int scenefields_mapper_project_mesh_texture(
    SceneFieldsMapperRuntime* runtime,
    const SceneFieldsMapperTextureFrame* frame,
    uint64_t vertices,
    int vertex_count,
    uint64_t out_uvs,
    uint64_t out_colors,
    uint64_t out_texture_atlas,
    uint64_t texture_atlas_capacity_bytes,
    float texture_depth_tolerance_m,
    int* texture_atlas_height,
    int* texture_atlas_width);

SCENEFIELDS_MAPPER_API int scenefields_mapper_refine_pose(
    SceneFieldsMapperRuntime* runtime,
    uint64_t depth_image,
    uint64_t intrinsics,
    uint64_t initial_position,
    uint64_t initial_quaternion,
    uint64_t out_position,
    uint64_t out_quaternion,
    const SceneFieldsMapperPoseRefinerConfig* config,
    uint64_t stream,
    SceneFieldsMapperPoseRefinerResult* result);

SCENEFIELDS_MAPPER_API int scenefields_mapper_num_allocated(
    SceneFieldsMapperRuntime* runtime,
    uint64_t stream,
    int* num_allocated);

SCENEFIELDS_MAPPER_API int scenefields_mapper_get_device_view(
    SceneFieldsMapperRuntime* runtime,
    SceneFieldsMapperDeviceView* view);

/* Borrowed, read-only CUDA float16[max_blocks,block_voxels,2] (SDF, weight).
 * Debug snapshots only: serialize reads with integrations/reset/destruction.
 * Shape and block coordinates come from scenefields_mapper_get_device_view.
 */
SCENEFIELDS_MAPPER_API int scenefields_mapper_get_tsdf_debug_buffer(
    SceneFieldsMapperRuntime* runtime, uint64_t* buffer);

SCENEFIELDS_MAPPER_API int scenefields_mapper_config_int(
    SceneFieldsMapperRuntime* runtime,
    const char* name,
    int* value);

SCENEFIELDS_MAPPER_API int scenefields_mapper_config_float(
    SceneFieldsMapperRuntime* runtime,
    const char* name,
    float* value);

// Load a static TSDF seed into an empty mapper and restore it on reset.
SCENEFIELDS_MAPPER_API int scenefields_mapper_load_static_seed(SceneFieldsMapperRuntime *runtime, const char *path,
                                                     uint64_t stream);

// Update the two fixed-shape TSDF parameters that are safe to tune while the
// runtime is live. The decay applies on the next integration; the minimum
// weight applies to extraction, rendering, and ESDF site generation.
SCENEFIELDS_MAPPER_API int scenefields_mapper_set_tsdf_runtime_parameters(
    SceneFieldsMapperRuntime* runtime,
    float decay_factor,
    float minimum_tsdf_weight);

#ifdef __cplusplus
}
#endif
