// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdexcept>
#include <string>
#include <vector>

namespace scenefields::neural {
enum class ModelKind { Shared };
enum class RobotPriorMode { WithPrior, WithoutPrior };
struct ModelContract {
  const char *name, *format;
};
inline constexpr ModelContract kSharedContract{
    "scenefields-model", "scenefields-model-bundle-v1"};
inline const ModelContract& model_contract(ModelKind) {
  return kSharedContract;
}
inline std::vector<std::string> engine_filenames(ModelKind, int batch,
                                                 RobotPriorMode mode) {
  if (batch != 1 && batch != 2)
    throw std::invalid_argument("SceneFields supports batch 1 or 2");
  const std::string suffix = batch == 1 ? "" : "_b2";
  const std::string prior =
      mode == RobotPriorMode::WithPrior ? "with_prior" : "without_prior";
  return {"shared_core_" + prior + "_hd720" + suffix + ".engine",
          "shared_masks_" + prior + "_hd720" + suffix + ".engine"};
}
inline std::vector<std::string> engine_filenames(ModelKind kind, int batch) {
  auto names = engine_filenames(kind, batch, RobotPriorMode::WithPrior);
  const auto absent =
      engine_filenames(kind, batch, RobotPriorMode::WithoutPrior);
  names.insert(names.end(), absent.begin(), absent.end());
  return names;
}
}  // namespace scenefields::neural
