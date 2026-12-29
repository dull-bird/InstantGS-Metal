// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#pragma once

#include "../Shaders/CommonTypes.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace igs {

struct DemoHUDStats {
    double      elapsed_seconds = 0.0;
    double      ms_per_step     = 0.0;
    uint32_t    iteration       = 0;
    uint32_t    total_iters     = 0;
    uint32_t    active_splats   = 0;
    double      render_fps      = 0.0;
    std::string backend_label;
    bool        split_active    = false;
    std::string top_label;
    uint32_t    top_splats      = 0;
    float       top_psnr_db     = 0.0f;
    float       bot_psnr_db     = 0.0f;
};

// AVAssetWriter H.264/HEVC MP4 recorder rendering smooth orbital camera frames
// during live training with a crisp CoreGraphics HUD overlay.
class DemoRecorder {
public:
    DemoRecorder();
    ~DemoRecorder();

    DemoRecorder(const DemoRecorder&) = delete;
    DemoRecorder& operator=(const DemoRecorder&) = delete;

    bool start(
        const std::string& output_mp4_path,
        uint32_t width,
        uint32_t height,
        int fps,
        const std::vector<IGSCameraParams>& orbit_anchor_cameras,
        const float scene_center[3],
        std::string* out_error = nullptr);

    // Compute smooth circular/interpolated orbit camera for frame index
    IGSCameraParams orbit_camera_for_frame(uint32_t frame_index) const;

    // Composite CoreGraphics HUD onto RGBA8 frame and append to AVAssetWriter track
    bool append_frame_rgba8(
        const uint8_t* rgba8_pixels,
        const DemoHUDStats& hud,
        std::string* out_error = nullptr);

    bool finish(std::string* out_error = nullptr);

    uint32_t width() const;
    uint32_t height() const;
    uint32_t frame_count() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace igs
