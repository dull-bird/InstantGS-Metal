// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#pragma once

#include "../Shaders/CommonTypes.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace igs {

struct ColmapPoint3D {
    float x, y, z;
    float r, g, b; // normalized [0, 1]
    float init_log_scale;
};

struct ColmapFrame {
    std::string image_name;
    std::string image_path;
    bool is_eval_holdout = false;

    // 3-level progressive pyramid: [0] = 1/4x, [1] = 1/2x, [2] = 1x full resolution
    std::array<IGSCameraParams, 3> pyramid_cams{};
    std::array<std::vector<float>, 3> pyramid_rgb{}; // [H * W * 3] linear/sRGB [0, 1]
};

struct ColmapDataset {
    std::vector<ColmapFrame> frames;
    std::vector<uint32_t> train_indices;
    std::vector<uint32_t> eval_indices;
    std::vector<ColmapPoint3D> points3d;
    float scene_center[3] = {0.0f, 0.0f, 0.0f};
    float scene_extent = 1.0f;
};

// Loads binary (cameras.bin, images.bin, points3D.bin) or text (.txt) COLMAP scene,
// decodes images in parallel via GCD + ImageIO CGImageSource on Apple platforms,
// preserves exact calibrated (fx, fy, cx, cy) across 1/4 -> 1/2 -> 1x pyramids via
// (cx + 0.5)*s - 0.5, and splits every 8th lexicographically sorted image when eval_split=true.
bool load_colmap_dataset(
    const std::string& scene_dir,
    bool eval_split,
    int max_image_dim,
    ColmapDataset& out_dataset,
    std::string* out_error = nullptr);

} // namespace igs
