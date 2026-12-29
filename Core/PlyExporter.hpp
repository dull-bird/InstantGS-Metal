// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#pragma once

#include "../Shaders/CommonTypes.h"
#include <cstdint>
#include <string>
#include <vector>

namespace igs {

// Export alive Gaussians (dequantizing 32-Gaussian Block-INT8 E5M3 AC SH)
// to standard binary_little_endian 3DGS .ply format (62 float properties/vertex).
bool export_gaussians_to_ply(
    const std::string& path,
    const IGSGaussian3D* gaussians,
    const IGSSHQuantCoeffs* sh_quant,
    const IGSSHScaleBlock* sh_scales,
    uint32_t pool_count,
    std::string* out_error = nullptr);

// Load standard binary_little_endian 3DGS .ply into bounded Gaussian3D + Block-INT8 SH buffers.
bool load_gaussians_from_ply(
    const std::string& path,
    std::vector<IGSGaussian3D>& out_gaussians,
    std::vector<IGSSHQuantCoeffs>& out_sh_quant,
    std::vector<IGSSHScaleBlock>& out_sh_scales,
    std::string* out_error = nullptr);

// Export alive Gaussians sorted by volume * opacity to compact 32-byte .splat format:
//   float32 pos[3] (12B) + float32 exp_scale[3] (12B) + uint8 rgba[4] (4B) + uint8 rot_wxyz[4] (4B).
bool export_gaussians_to_splat(
    const std::string& path,
    const IGSGaussian3D* gaussians,
    uint32_t pool_count,
    std::string* out_error = nullptr);

} // namespace igs
