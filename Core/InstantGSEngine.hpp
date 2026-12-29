// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// -----------------------------------------------------------------------------
// Pure C-ABI Interface (Directly Importable into Swift on macOS 14+ & iOS 17+)
// -----------------------------------------------------------------------------
typedef struct IGSEngineOpaque* IGSEngineHandle;

typedef struct IGSCameraC {
    float r00, r01, r02, tx;
    float r10, r11, r12, ty;
    float r20, r21, r22, tz;
    float cam_x, cam_y, cam_z, pad0;
    float fx, fy, cx, cy;
    float tan_fovx, tan_fovy, z_near, z_far;
    uint32_t width, height, tiles_x, tiles_y;
} IGSCameraC;

typedef struct IGSEngineConfigC {
    uint32_t max_gaussians;
    uint32_t total_iterations;
    uint32_t batch_steps;
    uint32_t backend;          // 0 = matrix, 1 = butterfly, 2 = atomic
    uint32_t loss_mode;        // 0 = standard, 1 = edge_aware
    uint32_t bg_mode;          // 0 = black, 1 = white, 2 = random, 3 = alternating
    float    active_tiles_ratio;
    int32_t  max_image_dim;
    bool     eval_split;
    bool     sample_bbox_faces;
} IGSEngineConfigC;

typedef enum IGSSplitViewModeC {
    IGS_VIEW_FULL_LIVE        = 0,
    IGS_VIEW_TOP_BOTTOM_SPLIT = 1,
    IGS_VIEW_PEEK_TOP         = 2
} IGSSplitViewModeC;

typedef struct IGSEngineStatsC {
    uint32_t current_iteration;
    uint32_t total_iterations;
    uint32_t active_gaussians;
    uint32_t pool_watermark;
    uint32_t train_views;
    uint32_t eval_views;
    uint32_t pyramid_level;
    uint32_t backend;
    float    last_loss;
    float    elapsed_train_sec;
    float    ms_per_step;
    float    last_eval_psnr;
    float    last_eval_ssim;
    float    scene_center_x;
    float    scene_center_y;
    float    scene_center_z;
    float    scene_extent;
} IGSEngineStatsC;

typedef struct IGSComparisonStatsC {
    bool     has_snapshot;
    uint32_t iteration;
    uint32_t splats;
    uint32_t views;
    float    psnr_db;
    float    ssim;
    float    train_sec;
    float    ms_per_step;
    char     label[64];
} IGSComparisonStatsC;

typedef struct IGSSeedPointC {
    float x, y, z;
    float r, g, b;
    float log_scale;
} IGSSeedPointC;

IGSEngineConfigC igs_default_config(void);
IGSEngineHandle  igs_engine_create(const IGSEngineConfigC* cfg, const char* metallib_path);
void             igs_engine_destroy(IGSEngineHandle handle);

bool igs_engine_load_colmap(IGSEngineHandle handle, const char* scene_dir);
bool igs_engine_load_ply(IGSEngineHandle handle, const char* ply_path);

// On-device ARKit + LiDAR live capture ingestion (zero filesystem round-trip!)
void igs_engine_clear_capture(IGSEngineHandle handle);
bool igs_engine_add_captured_frame_rgba8(
    IGSEngineHandle handle,
    const uint8_t* rgba8_pixels,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const IGSCameraC* camera);
bool igs_engine_seed_points(
    IGSEngineHandle handle,
    const IGSSeedPointC* points,
    uint32_t num_points);
bool igs_engine_finalize_capture(IGSEngineHandle handle);

// Live training & runtime reconfiguration
bool igs_engine_train_steps(IGSEngineHandle handle, uint32_t num_steps);
void igs_engine_set_backend(IGSEngineHandle handle, uint32_t backend);
void igs_engine_set_loss_mode(IGSEngineHandle handle, uint32_t loss_mode);
void igs_engine_set_active_tiles_ratio(IGSEngineHandle handle, float ratio);

// Real-time 120Hz interactive rendering into caller RGBA8 buffer
bool igs_engine_render_rgba8(
    IGSEngineHandle handle,
    const IGSCameraC* camera,
    float bg_r, float bg_g, float bg_b,
    uint8_t* out_rgba8);

// 120Hz ProMotion Top/Bottom Split-Screen comparison snapshot & synchronized rendering
bool igs_engine_save_comparison_snapshot(IGSEngineHandle handle, const char* label);
bool igs_engine_load_comparison_ply(IGSEngineHandle handle, const char* ply_path, const char* label);
void igs_engine_clear_comparison_snapshot(IGSEngineHandle handle);
void igs_engine_set_split_snapshot_step(IGSEngineHandle handle, uint32_t step);
void igs_engine_get_comparison_stats(IGSEngineHandle handle, IGSComparisonStatsC* out_stats);
bool igs_engine_render_comparison_rgba8(
    IGSEngineHandle handle,
    const IGSCameraC* camera,
    uint32_t split_mode,
    float split_ratio,
    float bg_r, float bg_g, float bg_b,
    uint8_t* out_rgba8);

bool igs_engine_evaluate_holdout(IGSEngineHandle handle, float* out_psnr, float* out_ssim);
bool igs_engine_export_ply(IGSEngineHandle handle, const char* ply_path);
bool igs_engine_export_splat(IGSEngineHandle handle, const char* splat_path);

void igs_engine_get_stats(IGSEngineHandle handle, IGSEngineStatsC* out_stats);
bool igs_engine_get_default_camera(IGSEngineHandle handle, IGSCameraC* out_camera);
const char* igs_engine_last_error(IGSEngineHandle handle);

#ifdef __cplusplus
} // extern "C"

#include "../Shaders/CommonTypes.h"
#include "ColmapIO.hpp"
#include <memory>
#include <string>
#include <vector>

namespace igs {

enum class TrainingPreset {
    Fast,
    Default,
    Quality
};

struct BenchKernelMetrics {
    std::string backend_name;
    uint32_t    steps_measured = 0;
    double      total_gpu_ms   = 0.0;
    double      mean_step_ms   = 0.0;
    double      final_loss     = 0.0;
    double      eval_psnr      = 0.0;
};

struct EngineConfig {
    TrainingPreset     preset              = TrainingPreset::Default;
    uint32_t           max_gaussians       = 500000u;
    uint32_t           total_iterations    = 1000u;
    uint32_t           batch_steps         = 20u;
    IGSBackwardBackend backend             = IGS_BACKEND_SIMD_BUTTERFLY;
    IGSLossMode        loss_mode           = IGS_LOSS_STANDARD;
    IGSBackgroundMode  bg_mode             = IGS_BG_BLACK;
    float              active_tiles_ratio  = 1.0f;
    float              compact_box_mult    = 1.0f;
    float              lambda_dssim        = 0.2f;
    float              lambda_l2           = 6.0f;
    int                max_image_dim       = 1600;
    bool               eval_split          = false;
    bool               sample_bbox_faces   = true;
    bool               compare_split       = false;
    uint32_t           split_snapshot_step = 0u;
    bool               has_lambda_dssim    = false;
    bool               has_lambda_l2       = false;
    bool               has_compact_box     = false;
};

inline EngineConfig make_preset_config(TrainingPreset preset) {
    EngineConfig c{};
    c.preset = preset;
    switch (preset) {
        case TrainingPreset::Fast:
            c.max_gaussians      = 500000u;
            c.total_iterations   = 800u;
            c.batch_steps        = 4u;
            c.backend            = IGS_BACKEND_SIMD_BUTTERFLY;
            c.loss_mode          = IGS_LOSS_STANDARD;
            c.active_tiles_ratio = 1.0f;
            c.compact_box_mult   = 1.0f;
            c.lambda_dssim       = 0.2f;
            c.lambda_l2          = 6.0f;
            c.max_image_dim      = 1280;
            c.sample_bbox_faces  = true;
            break;
        case TrainingPreset::Default:
            c.max_gaussians      = 500000u;
            c.total_iterations   = 1000u;
            c.batch_steps        = 4u;
            c.backend            = IGS_BACKEND_SIMD_BUTTERFLY;
            c.loss_mode          = IGS_LOSS_STANDARD;
            c.active_tiles_ratio = 1.0f;
            c.compact_box_mult   = 1.0f;
            c.lambda_dssim       = 0.2f;
            c.lambda_l2          = 6.0f;
            c.max_image_dim      = 1600;
            c.sample_bbox_faces  = true;
            break;
        case TrainingPreset::Quality:
            c.max_gaussians      = 1000000u;
            c.total_iterations   = 1600u;
            c.batch_steps        = 4u;
            c.backend            = IGS_BACKEND_SIMD_BUTTERFLY;
            c.loss_mode          = IGS_LOSS_STANDARD;
            c.active_tiles_ratio = 1.0f;
            c.compact_box_mult   = 0.7f;
            c.lambda_dssim       = 0.65f;
            c.lambda_l2          = 15.0f;
            c.max_image_dim      = 1600;
            c.sample_bbox_faces  = true;
            break;
    }
    return c;
}

class InstantGSEngine {
public:
    InstantGSEngine();
    ~InstantGSEngine();

    InstantGSEngine(const InstantGSEngine&) = delete;
    InstantGSEngine& operator=(const InstantGSEngine&) = delete;

    bool initialize(const EngineConfig& cfg, const std::string& metallib_path = "");

    bool load_colmap_scene(const std::string& scene_dir);
    bool load_ply_file(const std::string& ply_path);

    // Live ARKit + LiDAR capture ingestion
    void clear_capture();
    bool add_captured_frame_rgba8(
        const uint8_t* rgba8,
        uint32_t width,
        uint32_t height,
        uint32_t bytes_per_row,
        const IGSCameraParams& cam);
    bool seed_initial_points(const std::vector<ColmapPoint3D>& pts);
    bool finalize_capture();

    // Training execution
    bool train_steps(uint32_t num_steps);
    bool train_to_completion(const std::string& record_demo_mp4 = "");

    // Real-time viewer rendering
    bool render_view_rgba8(
        const IGSCameraParams& cam,
        float bg_r, float bg_g, float bg_b,
        uint8_t* out_rgba8);

    // Top/Bottom Split-Screen comparison snapshot & synchronized single-pass Metal render
    bool save_comparison_snapshot(const std::string& label = "Initial Snapshot");
    bool load_comparison_ply(const std::string& ply_path, const std::string& label = "");
    void clear_comparison_snapshot();
    void set_split_snapshot_step(uint32_t step);
    bool has_comparison_snapshot() const;
    IGSComparisonStatsC get_comparison_stats() const;
    bool render_comparison_rgba8(
        const IGSCameraParams& cam,
        uint32_t split_mode,
        float split_ratio,
        float bg_r, float bg_g, float bg_b,
        uint8_t* out_rgba8);

    // Render one held-out view (or the corresponding training view when no split exists).
    bool render_holdout_rgba8(
        uint32_t eval_ordinal,
        std::vector<uint8_t>& out_rgba8,
        IGSCameraParams& out_cam,
        bool compare_split = false);

    // Holdout evaluation (PSNR dB & SSIM)
    bool evaluate_holdout(float& out_psnr, float& out_ssim);

    // Hardware GPU timestamp A/B/C backward kernel benchmark + JSON report writer
    bool run_ab_benchmark_json(
        const std::string& json_output_path,
        uint32_t warmup_steps = 20u,
        uint32_t bench_steps  = 100u);

    // Export
    bool export_ply(const std::string& path);
    bool export_splat(const std::string& path);

    // Runtime controls & telemetry
    void set_backend(IGSBackwardBackend b);
    void set_loss_mode(IGSLossMode m);
    void set_active_tiles_ratio(float ratio);

    IGSEngineStatsC get_stats() const;
    bool get_default_camera(IGSCameraParams& out_cam) const;
    std::string device_name() const;
    double structure_tensor_time_sec() const;
    const std::string& last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace igs
#endif
