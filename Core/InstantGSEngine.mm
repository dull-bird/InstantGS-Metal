// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "InstantGSEngine.hpp"
#include "DemoRecorder.hpp"
#include "InstantGSMath.hpp"
#include "PlyExporter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace fs = std::filesystem;

namespace igs {

EngineConfig make_preset_config(TrainingPreset preset) {
    EngineConfig c{};
    switch (preset) {
        case TrainingPreset::Fast:
            c.max_gaussians      = 300000u;
            c.total_iterations   = 800u;
            c.batch_steps        = 20u;
            c.backend            = IGS_BACKEND_SIMD_BUTTERFLY;
            c.loss_mode          = IGS_LOSS_STANDARD;
            c.active_tiles_ratio = 0.60f;
            c.max_image_dim      = 1280;
            break;
        case TrainingPreset::Default:
            c.max_gaussians      = 500000u;
            c.total_iterations   = 1500u;
            c.batch_steps        = 20u;
            c.backend            = IGS_BACKEND_SIMD_BUTTERFLY;
            c.loss_mode          = IGS_LOSS_STANDARD;
            c.active_tiles_ratio = 0.70f;
            c.max_image_dim      = 1600;
            break;
        case TrainingPreset::Quality:
            c.max_gaussians      = 1000000u;
            c.total_iterations   = 3500u;
            c.batch_steps        = 20u;
            c.backend            = IGS_BACKEND_SIMD_BUTTERFLY;
            c.loss_mode          = IGS_LOSS_EDGE_AWARE;
            c.active_tiles_ratio = 0.90f;
            c.max_image_dim      = 2048;
            break;
    }
    return c;
}

namespace {

[[maybe_unused]] const char* backend_to_label(IGSBackwardBackend b) {
    switch (b) {
        case IGS_BACKEND_SIMDGROUP_MATRIX: return "simdgroup_matrix_8x8";
        case IGS_BACKEND_SIMD_BUTTERFLY:   return "simd_butterfly_xor";
        case IGS_BACKEND_NAIVE_ATOMIC:     return "naive_pixel_atomic";
        default:                           return "unknown";
    }
}

void box_downsample_frame(
    const std::vector<float>& src,
    uint32_t sw, uint32_t sh,
    uint32_t dw, uint32_t dh,
    std::vector<float>& dst)
{
    dst.assign(size_t(dw) * dh * 3u, 0.0f);
    float rx = float(sw) / float(dw);
    float ry = float(sh) / float(dh);
    for (uint32_t y = 0; y < dh; ++y) {
        uint32_t y0 = uint32_t(std::floor(float(y) * ry));
        uint32_t y1 = std::min(sh, std::max(y0 + 1u, uint32_t(std::ceil(float(y + 1u) * ry))));
        for (uint32_t x = 0; x < dw; ++x) {
            uint32_t x0 = uint32_t(std::floor(float(x) * rx));
            uint32_t x1 = std::min(sw, std::max(x0 + 1u, uint32_t(std::ceil(float(x + 1u) * rx))));
            float cr = 0.0f, cg = 0.0f, cb = 0.0f;
            uint32_t cnt = 0u;
            for (uint32_t sy = y0; sy < y1; ++sy) {
                for (uint32_t sx = x0; sx < x1; ++sx) {
                    size_t i = (size_t(sy) * sw + sx) * 3u;
                    cr += src[i]; cg += src[i + 1u]; cb += src[i + 2u];
                    cnt += 1u;
                }
            }
    float inv = 1.0f / float(std::max(1u, cnt));
            size_t o = (size_t(y) * dw + x) * 3u;
            dst[o] = cr * inv; dst[o + 1u] = cg * inv; dst[o + 2u] = cb * inv;
        }
    }
}

[[maybe_unused]] IGSCameraParams make_subpane_camera(
    const IGSCameraParams& full_cam,
    uint32_t pane_w,
    uint32_t pane_h)
{
    IGSCameraParams sub = full_cam;
    sub.width  = std::max(1u, pane_w);
    sub.height = std::max(1u, pane_h);
    // Scale focal lengths isotropically by width ratio (identical horizontal FOV, vertical center-crop)
    float sx = float(sub.width) / float(std::max(1u, full_cam.width));
    sub.fx = std::max(1.0f, full_cam.fx * sx);
    sub.fy = std::max(1.0f, full_cam.fy * sx);
    sub.cx = (full_cam.cx + 0.5f) * sx - 0.5f;
    float scaled_h = float(full_cam.height) * sx;
    float crop_y0 = 0.5f * (scaled_h - float(sub.height));
    sub.cy = (full_cam.cy + 0.5f) * sx - crop_y0 - 0.5f;
    sub.tan_fovx = float(sub.width)  / (2.0f * sub.fx);
    sub.tan_fovy = float(sub.height) / (2.0f * sub.fy);
    sub.tiles_x  = (sub.width  + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    sub.tiles_y  = (sub.height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    return sub;
}

} // namespace

struct InstantGSEngine::Impl {
    EngineConfig cfg{};
    ColmapDataset dataset{};
    std::string last_err;

    uint32_t current_iter    = 0u;
    uint32_t pool_watermark  = 0u;
    uint32_t active_splats   = 0u;
    uint32_t proj_cap_splats = 0u;
    uint32_t max_pairs_cap   = 0u;
    uint32_t max_width_cap   = 1920u;
    uint32_t max_height_cap  = 1080u;
    uint32_t max_st_per_view = 1u;
    uint32_t num_frames_cap  = 1u;
    float    last_loss       = 0.0f;
    float    elapsed_sec     = 0.0f;
    float    last_eval_psnr      = 0.0f;
    float    last_eval_ssim      = 0.0f;
    uint32_t cur_pyr_level           = 0u;
    uint32_t last_opacity_flush_iter = 0u;
    bool     mid_flush1_done         = false;
    bool     mid_flush2_done         = false;

    // Top/Bottom Split-Screen comparison snapshot state
    uint32_t            split_snapshot_step = 0u;
    bool                auto_snapshot_taken = false;
    uint32_t            comp_pool_watermark = 0u;
    IGSComparisonStatsC comp_stats{};

    std::mt19937          rng{42u};
    std::vector<uint32_t> epoch_deck;
    size_t                epoch_cursor = 0u;

    uint32_t next_train_frame_index() {
        const size_t n_train = dataset.train_indices.size();
        if (n_train == 0u) return 0u;
        if (epoch_deck.size() != n_train || epoch_cursor >= n_train) {
            epoch_deck = dataset.train_indices;
            std::shuffle(epoch_deck.begin(), epoch_deck.end(), rng);
            epoch_cursor = 0u;
        }
        return epoch_deck[epoch_cursor++];
    }

    uint32_t pyramid_level_for_iter(uint32_t iter_1based) const {
        float progress = float(iter_1based) / float(std::max(1u, cfg.total_iterations));
        return (progress < 0.08f) ? 0u : ((progress < 0.20f) ? 1u : 2u);
    }

#if defined(__APPLE__)
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;

    // Compute pipelines
    id<MTLComputePipelineState> pso_project_count     = nil;
    id<MTLComputePipelineState> pso_emit_pairs        = nil;
    id<MTLComputePipelineState> pso_scan_block        = nil;
    id<MTLComputePipelineState> pso_scan_add          = nil;
    id<MTLComputePipelineState> pso_scan_meta         = nil;
    id<MTLComputePipelineState> pso_scan_add_meta     = nil;
    id<MTLComputePipelineState> pso_finalize_total    = nil;
    id<MTLComputePipelineState> pso_radix_hist        = nil;
    id<MTLComputePipelineState> pso_radix_scatter     = nil;
    id<MTLComputePipelineState> pso_clear_ranges      = nil;
    id<MTLComputePipelineState> pso_build_ranges      = nil;
    id<MTLComputePipelineState> pso_raster_fwd        = nil;
    id<MTLComputePipelineState> pso_loss_supertiles   = nil;
    id<MTLComputePipelineState> pso_select_supertiles = nil;
    id<MTLComputePipelineState> pso_update_supertiles = nil;
    id<MTLComputePipelineState> pso_bwd_matrix        = nil;
    id<MTLComputePipelineState> pso_bwd_butterfly     = nil;
    id<MTLComputePipelineState> pso_bwd_atomic        = nil;
    id<MTLComputePipelineState> pso_compact_vis       = nil;
    id<MTLComputePipelineState> pso_finalize_vis      = nil;
    id<MTLComputePipelineState> pso_fused_adam_vis    = nil;
    id<MTLComputePipelineState> pso_update_vis_sh     = nil;
    id<MTLComputePipelineState> pso_fused_adam        = nil;
    id<MTLComputePipelineState> pso_sobel_seed        = nil;
    id<MTLComputePipelineState> pso_fisher_prune      = nil;
    id<MTLComputePipelineState> pso_split_clone       = nil;
    id<MTLComputePipelineState> pso_composite_split   = nil;

    // Unified memory (MTLResourceStorageModeShared) bounded pool buffers
    id<MTLBuffer> buf_gaussians        = nil;
    id<MTLBuffer> buf_sh_quant         = nil;
    id<MTLBuffer> buf_sh_scales        = nil;
    id<MTLBuffer> buf_projected        = nil;
    id<MTLBuffer> buf_tile_counts      = nil;
    id<MTLBuffer> buf_pair_offsets     = nil;
    id<MTLBuffer> buf_scan_l1          = nil;
    id<MTLBuffer> buf_scan_l2          = nil;
    id<MTLBuffer> buf_scan_l3          = nil;
    id<MTLBuffer> buf_sort_meta        = nil;
    id<MTLBuffer> buf_keys_a           = nil;
    id<MTLBuffer> buf_vals_a           = nil;
    id<MTLBuffer> buf_keys_b           = nil;
    id<MTLBuffer> buf_vals_b           = nil;
    id<MTLBuffer> buf_radix_hist       = nil;
    id<MTLBuffer> buf_radix_offsets    = nil;
    id<MTLBuffer> buf_tile_ranges      = nil;
    id<MTLBuffer> buf_render_rgb       = nil;
    id<MTLBuffer> buf_render_rgba8     = nil;
    id<MTLBuffer> buf_final_T          = nil;
    id<MTLBuffer> buf_n_contrib        = nil;
    id<MTLBuffer> buf_dL_dpixel        = nil;
    id<MTLBuffer> buf_loss_accum       = nil;
    id<MTLBuffer> buf_supertile_cur    = nil;
    id<MTLBuffer> buf_supertile_ema    = nil;
    id<MTLBuffer> buf_supertile_seeded = nil;
    id<MTLBuffer> buf_active_bits      = nil;
    id<MTLBuffer> buf_active_list      = nil;
    id<MTLBuffer> buf_tile_indirect    = nil;
    id<MTLBuffer> buf_grad2d           = nil;
    id<MTLBuffer> buf_d_color_abs      = nil;
    id<MTLBuffer> buf_adam_slots       = nil;
    id<MTLBuffer> buf_densify_stats    = nil;
    id<MTLBuffer> buf_free_slots       = nil;
    id<MTLBuffer> buf_free_count       = nil;
    id<MTLBuffer> buf_pool_watermark   = nil;
    id<MTLBuffer> buf_vis_ids          = nil;
    id<MTLBuffer> buf_vis_blocks       = nil;
    id<MTLBuffer> buf_vis_counters     = nil;
    id<MTLBuffer> buf_vis_indirect     = nil;
    id<MTLBuffer> buf_vis_sh_indirect  = nil;
    id<MTLBuffer> buf_sh_step_slots    = nil;

    // Frozen Comparison Snapshot (Top Half) + Split-Screen Compositing Buffers
    id<MTLBuffer> buf_comp_gaussians   = nil;
    id<MTLBuffer> buf_comp_sh_quant    = nil;
    id<MTLBuffer> buf_comp_sh_scales   = nil;
    id<MTLBuffer> buf_comp_rgba8       = nil;
    id<MTLBuffer> buf_split_rgba8      = nil;

    // Cached UMA target buffers for training frames [frame_idx][pyr_level]
    std::vector<std::array<id<MTLBuffer>, 3>> frame_target_bufs;

    bool build_pipelines(const std::string& metallib_path) {
        NSError* err = nil;
        lib = nil;

        if (!metallib_path.empty() && fs::exists(metallib_path)) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
            lib = [device newLibraryWithURL:url error:&err];
        }
        if (!lib) {
            NSString* bundle_lib = [[NSBundle mainBundle] pathForResource:@"instantgs" ofType:@"metallib"];
            if (bundle_lib) {
                lib = [device newLibraryWithURL:[NSURL fileURLWithPath:bundle_lib] error:&err];
            }
        }
        // Xcode app targets compile their Metal sources into default.metallib.
        if (!lib && [[NSBundle mainBundle] pathForResource:@"default" ofType:@"metallib"]) {
            lib = [device newDefaultLibrary];
        }
        if (!lib) {
            NSString* exe_dir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
            NSArray<NSString*>* search_paths = @[
                @"instantgs.metallib",
                @"build/instantgs.metallib",
                exe_dir ? [exe_dir stringByAppendingPathComponent:@"instantgs.metallib"] : @"instantgs.metallib"
            ];
            for (NSString* cand in search_paths) {
                if ([[NSFileManager defaultManager] fileExistsAtPath:cand]) {
                    lib = [device newLibraryWithURL:[NSURL fileURLWithPath:cand] error:&err];
                    if (lib) break;
                }
            }
        }
        if (!lib) {
            // Fallback: compile Shaders/*.metal directly from source directory
            const std::array<std::string, 2> roots = {"Shaders", "../Shaders"};
            for (const auto& r : roots) {
                if (fs::exists(fs::path(r) / "CommonTypes.h")) {
                    std::ostringstream combined;
                    auto slurp = [&](const std::string& fname, bool strip_common_inc) {
                        std::ifstream ifs(fs::path(r) / fname);
                        std::string ln;
                        while (std::getline(ifs, ln)) {
                            if (strip_common_inc && ln.find("#include \"CommonTypes.h\"") != std::string::npos) {
                                continue;
                            }
                            if (ln.find("#pragma once") != std::string::npos) continue;
                            combined << ln << "\n";
                        }
                    };
                    slurp("CommonTypes.h", false);
                    slurp("Projection.metal", true);
                    slurp("RadixSort.metal", true);
                    slurp("RasterForward.metal", true);
                    slurp("LossAndSuperTiles.metal", true);
                    slurp("RasterBackward.metal", true);
                    slurp("OptimizerAndDensity.metal", true);

                    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                    opts.languageVersion = MTLLanguageVersion3_1;
                    NSString* src = [NSString stringWithUTF8String:combined.str().c_str()];
                    lib = [device newLibraryWithSource:src options:opts error:&err];
                    break;
                }
            }
        }

        if (!lib) {
            last_err = err ? std::string([[err localizedDescription] UTF8String])
                           : "Unable to load instantgs.metallib or compile Metal 3.1 shaders";
            return false;
        }

        auto make_pso = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            if (!fn) {
                last_err = "Missing Metal kernel function: " + std::string([fn_name UTF8String]);
                return nil;
            }
            NSError* p_err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&p_err];
            if (!pso) {
                last_err = p_err ? std::string([[p_err localizedDescription] UTF8String])
                                 : "Failed creating compute pipeline state";
            }
            return pso;
        };

        pso_project_count     = make_pso(@"kProjectGaussiansCountTiles");
        pso_emit_pairs        = make_pso(@"kEmitGaussianTilePairs");
        pso_scan_block        = make_pso(@"kExclusiveScanBlock256");
        pso_scan_add          = make_pso(@"kAddBlockOffsets256");
        pso_scan_meta         = make_pso(@"kExclusiveScanMeta256");
        pso_scan_add_meta     = make_pso(@"kAddBlockOffsetsMeta256");
        pso_finalize_total    = make_pso(@"kFinalizeTotalCount");
        pso_radix_hist        = make_pso(@"kRadixHistogram256");
        pso_radix_scatter     = make_pso(@"kRadixScatter256");
        pso_clear_ranges      = make_pso(@"kClearTileRanges");
        pso_build_ranges      = make_pso(@"kBuildTileRanges");
        pso_raster_fwd        = make_pso(@"kRasterizeForward16x16");
        pso_loss_supertiles   = make_pso(@"kFusedLossAndSuperTiles");
        pso_select_supertiles = make_pso(@"kSelectActiveSuperTilesForView");
        pso_update_supertiles = make_pso(@"kUpdateSuperTileEMAForView");
        pso_bwd_matrix        = make_pso(@"kBackwardSimdgroupMatrix");
        pso_bwd_butterfly     = make_pso(@"kBackwardSimdButterfly");
        pso_bwd_atomic        = make_pso(@"kBackwardNaiveAtomic");
        pso_compact_vis       = make_pso(@"kCompactVisibleGaussians");
        pso_finalize_vis      = make_pso(@"kFinalizeVisibleIndirect");
        pso_fused_adam_vis    = make_pso(@"kFusedProjBackwardAndSparseAdam");
        pso_update_vis_sh     = make_pso(@"kUpdateVisibleSHBlocks");
        pso_fused_adam        = make_pso(@"kFusedProjectBackwardAndSparseAdam");
        pso_sobel_seed        = make_pso(@"kSobelStructureTensorSeed");
        pso_fisher_prune      = make_pso(@"kFisherPruneAndCollectFreeSlots");
        pso_split_clone       = make_pso(@"kCoherenceGatedSplitAndClone");
        pso_composite_split   = make_pso(@"kCompositeSplitScreenRGBA8");

        return (pso_project_count && pso_emit_pairs && pso_scan_block && pso_scan_add &&
                pso_scan_meta && pso_scan_add_meta && pso_finalize_total &&
                pso_radix_hist && pso_radix_scatter && pso_clear_ranges &&
                pso_build_ranges && pso_raster_fwd && pso_loss_supertiles &&
                pso_select_supertiles && pso_update_supertiles && pso_bwd_matrix &&
                pso_bwd_butterfly && pso_bwd_atomic && pso_compact_vis &&
                pso_finalize_vis && pso_fused_adam_vis && pso_update_vis_sh &&
                pso_fused_adam && pso_sobel_seed && pso_fisher_prune &&
                pso_split_clone && pso_composite_split);
    }

    void reset_active_tile_state(uint32_t pyr_level) {
        const uint32_t prev_pyr = cur_pyr_level;
        cur_pyr_level = pyr_level;

        std::memset(buf_active_bits.contents,      0xFF, buf_active_bits.length);
        std::memset(buf_supertile_ema.contents,    0,    buf_supertile_ema.length);
        std::memset(buf_supertile_cur.contents,    0,    buf_supertile_cur.length);
        std::memset(buf_supertile_seeded.contents, 0,    buf_supertile_seeded.length);

        if (pyr_level > prev_pyr && pool_watermark > 0u) {
            const uint32_t upsample_levels = pyr_level - prev_pyr;
            float m_scale = 1.0f;
            float v_scale = 1.0f;
            for (uint32_t u = 0u; u < upsample_levels; ++u) {
                m_scale *= 0.25f;
                v_scale *= 0.0625f;
            }
            auto* adam_ptr = static_cast<IGSAdamContinuousSlot*>(buf_adam_slots.contents);
            for (uint32_t i = 0u; i < pool_watermark; ++i) {
                for (uint32_t f = 0u; f < 14u; ++f) {
                    adam_ptr[i].m[f] *= m_scale;
                    adam_ptr[i].v[f] *= v_scale;
                }
            }

            // Dual-transition floater opacity cap: <= 0.20 at pyr 0 -> 1, <= 0.07 at pyr 1 -> 2.
            // Clears Adam opacity momentum and opens a 180-step post-flush prune grace window.
            if ((prev_pyr == 0u && pyr_level == 1u) || (prev_pyr == 1u && pyr_level == 2u)) {
                const float max_logit = (pyr_level == 1u) ? -1.38629436f : -2.58668934f;
                auto* g_ptr = static_cast<IGSGaussian3D*>(buf_gaussians.contents);
                for (uint32_t i = 0u; i < pool_watermark; ++i) {
                    if ((igs_meta_flags(g_ptr[i].meta) & IGS_FLAG_ALIVE) != 0u) {
                        g_ptr[i].opacity_raw = std::min(g_ptr[i].opacity_raw, max_logit);
                    }
                    adam_ptr[i].m[3] = 0.0f;
                    adam_ptr[i].v[3] = 0.0f;
                }
                last_opacity_flush_iter = current_iter;
            }
        }
    }

    void flush_fullres_floaters(float max_logit) {
        if (pool_watermark == 0u) return;
        auto* g_ptr    = static_cast<IGSGaussian3D*>(buf_gaussians.contents);
        auto* adam_ptr = static_cast<IGSAdamContinuousSlot*>(buf_adam_slots.contents);
        for (uint32_t i = 0u; i < pool_watermark; ++i) {
            if ((igs_meta_flags(g_ptr[i].meta) & IGS_FLAG_ALIVE) != 0u) {
                g_ptr[i].opacity_raw = std::min(g_ptr[i].opacity_raw, max_logit);
            }
            adam_ptr[i].m[3] = 0.0f;
            adam_ptr[i].v[3] = 0.0f;
        }
        last_opacity_flush_iter = current_iter;
    }

    void ensure_projection_sort_capacity(uint32_t min_gaussians) {
        const uint32_t padded_g = ((std::max(1u, min_gaussians) + 31u) / 32u) * 32u;
        if (padded_g <= proj_cap_splats && buf_projected != nil) return;

        proj_cap_splats = padded_g;
        max_pairs_cap = std::min<uint32_t>(16777216u, std::max<uint32_t>(2097152u, padded_g * 16u));

        // 8 pairs/thread = 2,048 pairs/TG -> 8x smaller hist_table fitting in Apple M6 L2/SLC!
        const uint32_t max_sort_blocks = (max_pairs_cap + IGS_RADIX_BLOCK_PAIRS - 1u) / IGS_RADIX_BLOCK_PAIRS;
        const uint32_t max_hist_len    = 256u * max_sort_blocks;
        const uint32_t max_l1          = (max_hist_len + 255u) / 256u;
        const uint32_t max_l2          = (max_l1 + 255u) / 256u;
        const uint32_t scan_l1_cap     = std::max(max_l1, (padded_g + 255u) / 256u);
        const uint32_t scan_l2_cap     = std::max(max_l2, (scan_l1_cap + 255u) / 256u);

        const MTLResourceOptions uma = MTLResourceStorageModeShared;
        buf_projected     = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSProjectedGaussian) options:uma];
        buf_tile_counts   = [device newBufferWithLength:size_t(padded_g) * sizeof(uint32_t) options:uma];
        buf_pair_offsets  = [device newBufferWithLength:size_t(padded_g) * sizeof(uint32_t) options:uma];
        buf_scan_l1       = [device newBufferWithLength:size_t(scan_l1_cap + 16u) * sizeof(uint32_t) options:uma];
        buf_scan_l2       = [device newBufferWithLength:size_t(scan_l2_cap + 16u) * sizeof(uint32_t) options:uma];
        buf_scan_l3       = [device newBufferWithLength:256u * sizeof(uint32_t) options:uma];
        buf_sort_meta     = [device newBufferWithLength:sizeof(IGSSortDispatchMeta) options:uma];
        buf_keys_a        = [device newBufferWithLength:size_t(max_pairs_cap) * sizeof(uint32_t) options:uma];
        buf_vals_a        = [device newBufferWithLength:size_t(max_pairs_cap) * sizeof(uint32_t) options:uma];
        buf_keys_b        = [device newBufferWithLength:size_t(max_pairs_cap) * sizeof(uint32_t) options:uma];
        buf_vals_b        = [device newBufferWithLength:size_t(max_pairs_cap) * sizeof(uint32_t) options:uma];
        buf_radix_hist    = [device newBufferWithLength:size_t(max_hist_len) * sizeof(uint32_t) options:uma];
        buf_radix_offsets = [device newBufferWithLength:size_t(max_hist_len) * sizeof(uint32_t) options:uma];
    }

    void ensure_render_capacity(uint32_t req_w, uint32_t req_h, bool need_split_buffers) {
        if (req_w > max_width_cap || req_h > max_height_cap || !buf_render_rgba8) {
            uint32_t nw = std::max(req_w, max_width_cap);
            uint32_t nh = std::max(req_h, max_height_cap);
            uint32_t npix = nw * nh;
            uint32_t ntiles = ((nw + 15u) / 16u) * ((nh + 15u) / 16u);
            max_width_cap  = nw;
            max_height_cap = nh;
            buf_render_rgb   = [device newBufferWithLength:size_t(npix) * 3u * sizeof(float) options:MTLResourceStorageModeShared];
            buf_render_rgba8 = [device newBufferWithLength:size_t(npix) * 4u * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            buf_final_T      = [device newBufferWithLength:size_t(npix) * sizeof(float) options:MTLResourceStorageModeShared];
            buf_n_contrib    = [device newBufferWithLength:size_t(npix) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            buf_tile_ranges  = [device newBufferWithLength:size_t(ntiles) * sizeof(IGSTileRange) options:MTLResourceStorageModeShared];
            if (buf_comp_rgba8 != nil) {
                buf_comp_rgba8  = [device newBufferWithLength:size_t(npix) * 4u * sizeof(uint8_t) options:MTLResourceStorageModeShared];
                buf_split_rgba8 = [device newBufferWithLength:size_t(npix) * 4u * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            }
        }
        if (need_split_buffers && buf_comp_rgba8 == nil) {
            size_t cap_bytes = size_t(max_width_cap) * max_height_cap * 4u * sizeof(uint8_t);
            buf_comp_rgba8  = [device newBufferWithLength:cap_bytes options:MTLResourceStorageModeShared];
            buf_split_rgba8 = [device newBufferWithLength:cap_bytes options:MTLResourceStorageModeShared];
        }
    }

    void allocate_pool_buffers(uint32_t max_w, uint32_t max_h, uint32_t num_frames = 1u) {
        max_width_cap  = std::max(max_w, 640u);
        max_height_cap = std::max(max_h, 480u);

        const uint32_t padded_g   = ((cfg.max_gaussians + 31u) / 32u) * 32u;
        const uint32_t num_blocks = padded_g / 32u;
        proj_cap_splats = 0u;
        ensure_projection_sort_capacity(std::max(padded_g, comp_pool_watermark));

        const uint32_t max_tiles_x = (max_width_cap + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
        const uint32_t max_tiles_y = (max_height_cap + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
        const uint32_t max_tiles   = max_tiles_x * max_tiles_y;
        const uint32_t max_st_x    = (max_tiles_x + 1u) / 2u;
        const uint32_t max_st_y    = (max_tiles_y + 1u) / 2u;
        max_st_per_view            = std::max(1u, max_st_x * max_st_y);
        num_frames_cap             = std::max(1u, num_frames);
        const uint32_t max_pix     = max_width_cap * max_height_cap;

        const MTLResourceOptions uma = MTLResourceStorageModeShared;
        buf_gaussians        = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSGaussian3D) options:uma];
        buf_sh_quant         = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSSHQuantCoeffs) options:uma];
        buf_sh_scales        = [device newBufferWithLength:size_t(num_blocks) * sizeof(IGSSHScaleBlock) options:uma];
        buf_tile_ranges      = [device newBufferWithLength:size_t(max_tiles) * sizeof(IGSTileRange) options:uma];
        buf_render_rgb       = [device newBufferWithLength:size_t(max_pix) * 3u * sizeof(float) options:uma];
        buf_render_rgba8     = [device newBufferWithLength:size_t(max_pix) * 4u * sizeof(uint8_t) options:uma];
        buf_final_T          = [device newBufferWithLength:size_t(max_pix) * sizeof(float) options:uma];
        buf_n_contrib        = [device newBufferWithLength:size_t(max_pix) * sizeof(uint32_t) options:uma];
        buf_dL_dpixel        = [device newBufferWithLength:size_t(max_pix) * 3u * sizeof(float) options:uma];
        buf_loss_accum       = [device newBufferWithLength:16u * sizeof(float) options:uma];
        buf_supertile_cur    = [device newBufferWithLength:size_t(max_st_per_view) * sizeof(float) options:uma];
        buf_supertile_ema    = [device newBufferWithLength:size_t(num_frames_cap) * size_t(max_st_per_view) * sizeof(float) options:uma];
        buf_supertile_seeded = [device newBufferWithLength:size_t(std::max(16u, num_frames_cap)) * sizeof(uint32_t) options:uma];
        buf_active_bits      = [device newBufferWithLength:size_t((max_tiles + 31u) / 32u + 4u) * sizeof(uint32_t) options:uma];
        buf_active_list      = [device newBufferWithLength:size_t(max_tiles) * sizeof(uint32_t) options:uma];
        buf_tile_indirect    = [device newBufferWithLength:sizeof(IGSIndirectDispatchArgs) options:uma];
        buf_grad2d           = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSGrad2D) options:uma];
        buf_d_color_abs      = [device newBufferWithLength:size_t(padded_g) * sizeof(float) options:uma];
        buf_adam_slots       = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSAdamContinuousSlot) options:uma];
        buf_densify_stats    = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSDensifyStats) options:uma];
        buf_free_slots       = [device newBufferWithLength:size_t(padded_g) * sizeof(uint32_t) options:uma];
        buf_free_count       = [device newBufferWithLength:16u * sizeof(uint32_t) options:uma];
        buf_pool_watermark   = [device newBufferWithLength:16u * sizeof(uint32_t) options:uma];
        buf_vis_ids          = [device newBufferWithLength:size_t(padded_g) * sizeof(uint32_t) options:uma];
        buf_vis_blocks       = [device newBufferWithLength:size_t(num_blocks) * sizeof(IGSVisibleSHBlock) options:uma];
        buf_vis_counters     = [device newBufferWithLength:sizeof(IGSVisibleCompactionCounters) options:uma];
        buf_vis_indirect     = [device newBufferWithLength:sizeof(IGSIndirectDispatchArgs) options:uma];
        buf_vis_sh_indirect  = [device newBufferWithLength:sizeof(IGSIndirectDispatchArgs) options:uma];
        buf_sh_step_slots    = [device newBufferWithLength:size_t(padded_g) * sizeof(IGSSHVisibleStepSlot) options:uma];
        if (buf_comp_rgba8 != nil) {
            buf_comp_rgba8  = [device newBufferWithLength:size_t(max_pix) * 4u * sizeof(uint8_t) options:uma];
            buf_split_rgba8 = [device newBufferWithLength:size_t(max_pix) * 4u * sizeof(uint8_t) options:uma];
        }

        std::memset(buf_gaussians.contents,       0, buf_gaussians.length);
        std::memset(buf_sh_quant.contents,        0, buf_sh_quant.length);
        std::memset(buf_sh_scales.contents,       0, buf_sh_scales.length);
        std::memset(buf_grad2d.contents,          0, buf_grad2d.length);
        std::memset(buf_d_color_abs.contents,     0, buf_d_color_abs.length);
        std::memset(buf_adam_slots.contents,      0, buf_adam_slots.length);
        std::memset(buf_densify_stats.contents,   0, buf_densify_stats.length);
        std::memset(buf_vis_counters.contents,    0, buf_vis_counters.length);
        std::memset(buf_vis_indirect.contents,    0, buf_vis_indirect.length);
        std::memset(buf_vis_sh_indirect.contents, 0, buf_vis_sh_indirect.length);
        cur_pyr_level = 0u;
        reset_active_tile_state(0u);
    }

    // Encode 3-level exclusive prefix sum for known CPU length `count`
    void encode_exclusive_scan_known(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> in_buf,
        id<MTLBuffer> out_buf,
        uint32_t count)
    {
        if (count == 0u) return;
        const MTLSize tg = MTLSizeMake(256, 1, 1);
        uint32_t l1_blocks = (count + 255u) / 256u;

        [enc setComputePipelineState:pso_scan_block];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBuffer:buf_scan_l1 offset:0 atIndex:2];
        [enc setBytes:&count length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(l1_blocks, 1, 1) threadsPerThreadgroup:tg];

        if (l1_blocks > 1u) {
            uint32_t l2_blocks = (l1_blocks + 255u) / 256u;
            [enc setComputePipelineState:pso_scan_block];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:0];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:1];
            [enc setBuffer:buf_scan_l2 offset:0 atIndex:2];
            [enc setBytes:&l1_blocks length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(l2_blocks, 1, 1) threadsPerThreadgroup:tg];

            if (l2_blocks > 1u) {
                [enc setComputePipelineState:pso_scan_block];
                [enc setBuffer:buf_scan_l2 offset:0 atIndex:0];
                [enc setBuffer:buf_scan_l2 offset:0 atIndex:1];
                [enc setBuffer:buf_scan_l3 offset:0 atIndex:2];
                [enc setBytes:&l2_blocks length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg];

                [enc setComputePipelineState:pso_scan_add];
                [enc setBuffer:buf_scan_l1 offset:0 atIndex:0];
                [enc setBuffer:buf_scan_l2 offset:0 atIndex:1];
                [enc setBytes:&l1_blocks length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(l2_blocks, 1, 1) threadsPerThreadgroup:tg];
            }

            [enc setComputePipelineState:pso_scan_add];
            [enc setBuffer:out_buf offset:0 atIndex:0];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:1];
            [enc setBytes:&count length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(l1_blocks, 1, 1) threadsPerThreadgroup:tg];
        }
    }

    // Encode GPU-driven indirect 8-pairs/thread adaptive 3-pass (24-bit) / 4-pass (32-bit)
    // RadixSort + TileRanges (0 CPU readbacks!).
    // Every single `setBuffer:` call strictly binds at `offset:0` to satisfy macOS Metal
    // 256-byte constant alignment contracts.
    void encode_projection_and_radix_sort_for_pool(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> pool_gaussians,
        id<MTLBuffer> pool_sh_quant,
        id<MTLBuffer> pool_sh_scales,
        const IGSCameraParams& cam,
        const IGSTrainStepParams& step_params,
        bool use_active_tile_mask)
    {
        const MTLSize tg256 = MTLSizeMake(256, 1, 1);
        const uint32_t n_g = step_params.num_gaussians;
        const uint32_t num_tiles = cam.tiles_x * cam.tiles_y;
        const bool use_24bit = (num_tiles <= IGS_RADIX_24BIT_MAX_TILES);
        const uint32_t depth_bits = use_24bit ? 14u : 16u;
        const uint32_t num_passes = use_24bit ? 3u : 4u;

        // 1. Project Gaussians & count touched active tiles
        [enc setComputePipelineState:pso_project_count];
        [enc setBuffer:pool_gaussians offset:0 atIndex:0];
        [enc setBuffer:pool_sh_quant offset:0 atIndex:1];
        [enc setBuffer:pool_sh_scales offset:0 atIndex:2];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:3];
        [enc setBytes:&step_params length:sizeof(IGSTrainStepParams) atIndex:4];
        [enc setBuffer:(use_active_tile_mask ? buf_active_bits : nil) offset:0 atIndex:5];
        [enc setBuffer:buf_projected offset:0 atIndex:6];
        [enc setBuffer:buf_tile_counts offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((n_g + 255u) / 256u, 1, 1) threadsPerThreadgroup:tg256];

        // 2. Exclusive prefix sum on tile_counts -> pair_offsets + GPU sort dispatch meta (2,048 pairs/TG)
        encode_exclusive_scan_known(enc, buf_tile_counts, buf_pair_offsets, n_g);

        [enc setComputePipelineState:pso_finalize_total];
        [enc setBuffer:buf_pair_offsets offset:0 atIndex:0];
        [enc setBuffer:buf_tile_counts offset:0 atIndex:1];
        [enc setBytes:&n_g length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&max_pairs_cap length:sizeof(uint32_t) atIndex:3];
        [enc setBuffer:buf_sort_meta offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 3. Emit (tile_id << depth_bits | depth_code, gid) pairs:
        //    - 3-pass (24-bit): emit to B so B->A, A->B, B->A lands in A!
        //    - 4-pass (32-bit): emit to A so A->B, B->A, A->B, B->A lands in A!
        id<MTLBuffer> emit_keys = use_24bit ? buf_keys_b : buf_keys_a;
        id<MTLBuffer> emit_vals = use_24bit ? buf_vals_b : buf_vals_a;

        [enc setComputePipelineState:pso_emit_pairs];
        [enc setBuffer:buf_projected offset:0 atIndex:0];
        [enc setBuffer:buf_pair_offsets offset:0 atIndex:1];
        [enc setBuffer:(use_active_tile_mask ? buf_active_bits : nil) offset:0 atIndex:2];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:3];
        [enc setBytes:&step_params length:sizeof(IGSTrainStepParams) atIndex:4];
        [enc setBytes:&max_pairs_cap length:sizeof(uint32_t) atIndex:5];
        [enc setBuffer:emit_keys offset:0 atIndex:6];
        [enc setBuffer:emit_vals offset:0 atIndex:7];
        [enc setBytes:&depth_bits length:sizeof(uint32_t) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((n_g + 255u) / 256u, 1, 1) threadsPerThreadgroup:tg256];

        // 4. Adaptive 3-pass (24-bit) / 4-pass (32-bit) GPU-driven indirect 8-pairs/thread RadixSort
        const uint32_t fld_hist_cnt    = IGS_SORT_META_HIST_COUNT;
        const uint32_t fld_scan_l1_cnt = IGS_SORT_META_SCAN_L1_COUNT;
        const uint32_t fld_scan_l2_cnt = IGS_SORT_META_SCAN_L2_COUNT;

        for (uint32_t pass = 0u; pass < num_passes; ++pass) {
            uint32_t shift = pass * 8u;
            bool src_is_b  = (((num_passes - pass) & 1u) != 0u);
            id<MTLBuffer> k_in  = src_is_b ? buf_keys_b : buf_keys_a;
            id<MTLBuffer> v_in  = src_is_b ? buf_vals_b : buf_vals_a;
            id<MTLBuffer> k_out = src_is_b ? buf_keys_a : buf_keys_b;
            id<MTLBuffer> v_out = src_is_b ? buf_vals_a : buf_vals_b;

            [enc setComputePipelineState:pso_radix_hist];
            [enc setBuffer:k_in offset:0 atIndex:0];
            [enc setBuffer:buf_radix_hist offset:0 atIndex:1];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:2];
            [enc setBytes:&shift length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:32
                                  threadsPerThreadgroup:tg256];

            // Indirect 3-level exclusive prefix sum on buf_radix_hist -> buf_radix_offsets
            [enc setComputePipelineState:pso_scan_meta];
            [enc setBuffer:buf_radix_hist offset:0 atIndex:0];
            [enc setBuffer:buf_radix_offsets offset:0 atIndex:1];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:2];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:3];
            [enc setBytes:&fld_hist_cnt length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:48
                                  threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:pso_scan_meta];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:0];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:1];
            [enc setBuffer:buf_scan_l2 offset:0 atIndex:2];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:3];
            [enc setBytes:&fld_scan_l1_cnt length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:64
                                  threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:pso_scan_meta];
            [enc setBuffer:buf_scan_l2 offset:0 atIndex:0];
            [enc setBuffer:buf_scan_l2 offset:0 atIndex:1];
            [enc setBuffer:buf_scan_l3 offset:0 atIndex:2];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:3];
            [enc setBytes:&fld_scan_l2_cnt length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:80
                                  threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:pso_scan_add_meta];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:0];
            [enc setBuffer:buf_scan_l2 offset:0 atIndex:1];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:2];
            [enc setBytes:&fld_scan_l1_cnt length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:64
                                  threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:pso_scan_add_meta];
            [enc setBuffer:buf_radix_offsets offset:0 atIndex:0];
            [enc setBuffer:buf_scan_l1 offset:0 atIndex:1];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:2];
            [enc setBytes:&fld_hist_cnt length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:48
                                  threadsPerThreadgroup:tg256];

            // Coalesced 8-pairs/thread stable scatter
            [enc setComputePipelineState:pso_radix_scatter];
            [enc setBuffer:k_in offset:0 atIndex:0];
            [enc setBuffer:v_in offset:0 atIndex:1];
            [enc setBuffer:buf_radix_offsets offset:0 atIndex:2];
            [enc setBuffer:k_out offset:0 atIndex:3];
            [enc setBuffer:v_out offset:0 atIndex:4];
            [enc setBuffer:buf_sort_meta offset:0 atIndex:5];
            [enc setBytes:&shift length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                                   indirectBufferOffset:32
                                  threadsPerThreadgroup:tg256];
        }

        // 5. Clear & build per-tile ranges [start, end)
        [enc setComputePipelineState:pso_clear_ranges];
        [enc setBuffer:buf_tile_ranges offset:0 atIndex:0];
        [enc setBytes:&num_tiles length:sizeof(uint32_t) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((num_tiles + 255u) / 256u, 1, 1) threadsPerThreadgroup:tg256];

        [enc setComputePipelineState:pso_build_ranges];
        [enc setBuffer:buf_keys_a offset:0 atIndex:0];
        [enc setBuffer:buf_tile_ranges offset:0 atIndex:1];
        [enc setBuffer:buf_sort_meta offset:0 atIndex:2];
        [enc setBytes:&num_tiles length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&depth_bits length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:buf_sort_meta
                               indirectBufferOffset:32
                              threadsPerThreadgroup:tg256];
    }

    void encode_projection_and_radix_sort(
        id<MTLComputeCommandEncoder> enc,
        const IGSCameraParams& cam,
        const IGSTrainStepParams& step_params,
        bool use_active_tile_mask)
    {
        encode_projection_and_radix_sort_for_pool(
            enc, buf_gaussians, buf_sh_quant, buf_sh_scales,
            cam, step_params, use_active_tile_mask);
    }

    void encode_render_pool_rgba8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> pool_gaussians,
        id<MTLBuffer> pool_sh_quant,
        id<MTLBuffer> pool_sh_scales,
        uint32_t num_gaussians,
        const IGSCameraParams& cam,
        float bg_r, float bg_g, float bg_b,
        id<MTLBuffer> out_rgba8_buf)
    {
        IGSCameraParams rcam = cam;
        rcam.tiles_x = (rcam.width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
        rcam.tiles_y = (rcam.height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;

        IGSTrainStepParams sp{};
        sp.num_gaussians      = num_gaussians;
        sp.max_gaussians      = std::max(cfg.max_gaussians, num_gaussians);
        sp.sh_degree          = 3u;
        sp.bg_r               = bg_r;
        sp.bg_g               = bg_g;
        sp.bg_b               = bg_b;
        sp.active_tiles_ratio = 1.0f;

        if (num_gaussians == 0u) {
            uint32_t num_tiles = rcam.tiles_x * rcam.tiles_y;
            [enc setComputePipelineState:pso_clear_ranges];
            [enc setBuffer:buf_tile_ranges offset:0 atIndex:0];
            [enc setBytes:&num_tiles length:sizeof(uint32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((num_tiles + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_projection_and_radix_sort_for_pool(
                enc, pool_gaussians, pool_sh_quant, pool_sh_scales, rcam, sp, false);
        }

        [enc setComputePipelineState:pso_raster_fwd];
        [enc setBuffer:buf_projected offset:0 atIndex:0];
        [enc setBuffer:buf_vals_a offset:0 atIndex:1];
        [enc setBuffer:buf_tile_ranges offset:0 atIndex:2];
        [enc setBytes:&rcam length:sizeof(IGSCameraParams) atIndex:3];
        [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:4];
        [enc setBuffer:buf_render_rgb offset:0 atIndex:5];
        [enc setBuffer:nil offset:0 atIndex:6];
        [enc setBuffer:nil offset:0 atIndex:7];
        [enc setBuffer:out_rgba8_buf offset:0 atIndex:8];
        [enc setBuffer:nil offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(rcam.tiles_x, rcam.tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    IGSTrainStepParams build_step_params(uint32_t iter_1based) {
        IGSTrainStepParams p{};
        float progress = float(iter_1based) / float(std::max(1u, cfg.total_iterations));
        p.num_gaussians      = pool_watermark;
        p.max_gaussians      = cfg.max_gaussians;
        p.step_index         = iter_1based;
        // Full-frame coverage during 1/4x & 1/2x warmup and final 25% polish
        p.active_tiles_ratio = (cur_pyr_level < 2u || progress >= 0.75f) ? 1.0f : cfg.active_tiles_ratio;

        // Progressive SH degree schedule: 0 -> 1 -> 2 -> 3
        if (progress < 0.15f)      p.sh_degree = 0u;
        else if (progress < 0.35f) p.sh_degree = 1u;
        else if (progress < 0.60f) p.sh_degree = 2u;
        else                       p.sh_degree = 3u;

        // Dynamic background mode
        if (cfg.bg_mode == IGS_BG_WHITE) {
            p.bg_r = 1.0f; p.bg_g = 1.0f; p.bg_b = 1.0f;
        } else if (cfg.bg_mode == IGS_BG_RANDOM) {
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            p.bg_r = dist(rng); p.bg_g = dist(rng); p.bg_b = dist(rng);
        } else if (cfg.bg_mode == IGS_BG_ALTERNATING) {
            float v = (iter_1based & 1u) ? 1.0f : 0.0f;
            p.bg_r = v; p.bg_g = v; p.bg_b = v;
        } else {
            p.bg_r = 0.0f; p.bg_g = 0.0f; p.bg_b = 0.0f;
        }

        p.loss_l1_weight    = 0.8f;
        p.loss_dssim_weight = 0.2f;
        p.loss_l2_weight    = 0.0f;
        p.loss_edge_weight  = (cfg.loss_mode == IGS_LOSS_EDGE_AWARE) ? 0.05f : 0.0f;

        // Epoch-scaled optimizer schedule tuned for 800..3500 step budgets
        float step_mult = std::clamp(std::sqrt(3500.0f / float(std::max(400u, cfg.total_iterations))), 1.0f, 1.85f);
        float ext = std::max(0.5f, dataset.scene_extent);
        p.lr_pos     = ext * step_mult * std::exp(std::log(0.00026f) * (1.0f - progress) + std::log(0.0000035f) * progress);
        p.lr_scale   = step_mult * std::exp(std::log(0.011f) * (1.0f - progress) + std::log(0.0035f) * progress);
        p.lr_quat    = step_mult * std::exp(std::log(0.0035f) * (1.0f - progress) + std::log(0.0012f) * progress);
        p.lr_opacity = std::exp(std::log(0.105f) * (1.0f - progress) + std::log(0.050f) * progress);
        p.lr_dc      = step_mult * std::exp(std::log(0.0055f) * (1.0f - progress) + std::log(0.0022f) * progress);
        p.lr_sh_ac   = p.lr_dc * 0.05f;
        p.adam_beta1 = 0.80f;
        p.adam_beta2 = 0.99f;
        p.adam_eps   = 1e-8f;
        p.scene_extent = ext;
        const bool in_flush_grace  = (last_opacity_flush_iter > 0u) && (iter_1based <= last_opacity_flush_iter + 180u);
        const bool suppress_fisher = (progress < 0.16f || iter_1based < 160u || in_flush_grace);
        p.prune_fisher_thresh = suppress_fisher ? 0.0f : 0.0020f;
        p.split_grad_thresh   = (dataset.points3d.size() < 60000u) ? 0.00016f : 0.00020f;
        return p;
    }

    void encode_one_training_step(id<MTLComputeCommandEncoder> enc, uint32_t iter_1based) {
        if (dataset.train_indices.empty() || pool_watermark == 0u) return;

        // Note: pyramid level transitions are flushed between waitUntilCompleted command buffers
        // in train_steps() so CPU UMA resets never race in-flight GPU work!
        const uint32_t pyr = cur_pyr_level;

        uint32_t frame_idx = next_train_frame_index();
        const IGSCameraParams& cam = dataset.frames[frame_idx].pyramid_cams[pyr];
        id<MTLBuffer> target_buf   = frame_target_bufs[frame_idx][pyr];

        IGSTrainStepParams sp = build_step_params(iter_1based);

        IGSSuperTileViewParams vp{};
        vp.frame_idx          = frame_idx;
        vp.max_st_per_view    = max_st_per_view;
        vp.step_index         = iter_1based;
        vp.active_tiles_ratio = sp.active_tiles_ratio;

        // 0. Per-View 32x32 Super-Tile Selection -> active_tile_bits, active_tile_list & indirect args
        [enc setComputePipelineState:pso_select_supertiles];
        [enc setBuffer:buf_supertile_ema offset:0 atIndex:0];
        [enc setBuffer:buf_supertile_seeded offset:0 atIndex:1];
        [enc setBuffer:buf_supertile_cur offset:0 atIndex:2];
        [enc setBuffer:buf_active_bits offset:0 atIndex:3];
        [enc setBuffer:buf_active_list offset:0 atIndex:4];
        [enc setBuffer:buf_tile_indirect offset:0 atIndex:5];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:6];
        [enc setBytes:&vp length:sizeof(IGSSuperTileViewParams) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 1. Project + RadixSort + TileRanges (masked to active tiles of frame_idx)
        const bool use_mask = (sp.active_tiles_ratio < 0.999f);
        encode_projection_and_radix_sort(enc, cam, sp, use_mask);

        // 2. Indirect Tile Forward Rasterization (16x16 — renders ONLY active tiles!)
        [enc setComputePipelineState:pso_raster_fwd];
        [enc setBuffer:buf_projected offset:0 atIndex:0];
        [enc setBuffer:buf_vals_a offset:0 atIndex:1];
        [enc setBuffer:buf_tile_ranges offset:0 atIndex:2];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:3];
        [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:4];
        [enc setBuffer:buf_render_rgb offset:0 atIndex:5];
        [enc setBuffer:buf_final_T offset:0 atIndex:6];
        [enc setBuffer:buf_n_contrib offset:0 atIndex:7];
        [enc setBuffer:nil offset:0 atIndex:8];
        [enc setBuffer:buf_active_list offset:0 atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:buf_tile_indirect
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // 3. Indirect Threadgroup-Fused Loss with Coupled-Neumann Active-Tile Halo Clamp
        [enc setComputePipelineState:pso_loss_supertiles];
        [enc setBuffer:buf_render_rgb offset:0 atIndex:0];
        [enc setBuffer:target_buf offset:0 atIndex:1];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:2];
        [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:3];
        [enc setBuffer:buf_dL_dpixel offset:0 atIndex:4];
        [enc setBuffer:buf_loss_accum offset:0 atIndex:5];
        [enc setBuffer:buf_supertile_cur offset:0 atIndex:6];
        [enc setBuffer:buf_active_list offset:0 atIndex:7];
        [enc setBuffer:buf_active_bits offset:0 atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:buf_tile_indirect
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // 4. Per-View Active-Only Super-Tile EMA Update (& mark view seeded on 100% full-frame step)
        [enc setComputePipelineState:pso_update_supertiles];
        [enc setBuffer:buf_supertile_ema offset:0 atIndex:0];
        [enc setBuffer:buf_supertile_seeded offset:0 atIndex:1];
        [enc setBuffer:buf_supertile_cur offset:0 atIndex:2];
        [enc setBuffer:buf_active_bits offset:0 atIndex:3];
        [enc setBuffer:buf_tile_indirect offset:0 atIndex:4];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:5];
        [enc setBytes:&vp length:sizeof(IGSSuperTileViewParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 5. Selectable Tile Backward Kernel (Indirectly dispatched ONLY over active tiles!)
        id<MTLComputePipelineState> bwd_pso = pso_bwd_matrix;
        if (cfg.backend == IGS_BACKEND_SIMD_BUTTERFLY) bwd_pso = pso_bwd_butterfly;
        else if (cfg.backend == IGS_BACKEND_NAIVE_ATOMIC) bwd_pso = pso_bwd_atomic;

        [enc setComputePipelineState:bwd_pso];
        [enc setBuffer:buf_projected offset:0 atIndex:0];
        [enc setBuffer:buf_vals_a offset:0 atIndex:1];
        [enc setBuffer:buf_tile_ranges offset:0 atIndex:2];
        [enc setBuffer:buf_active_list offset:0 atIndex:3];
        [enc setBuffer:buf_final_T offset:0 atIndex:4];
        [enc setBuffer:buf_n_contrib offset:0 atIndex:5];
        [enc setBuffer:buf_dL_dpixel offset:0 atIndex:6];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:7];
        [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:8];
        [enc setBuffer:buf_grad2d offset:0 atIndex:9];
        [enc setBuffer:buf_d_color_abs offset:0 atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:buf_tile_indirect
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 6a. Compact visible Gaussians via simd_ballot -> buf_vis_ids + buf_vis_blocks (0 CPU readbacks!)
        uint32_t padded_32 = ((sp.num_gaussians + 31u) / 32u) * 32u;
        [enc setComputePipelineState:pso_compact_vis];
        [enc setBuffer:buf_gaussians offset:0 atIndex:0];
        [enc setBuffer:buf_projected offset:0 atIndex:1];
        [enc setBuffer:buf_tile_counts offset:0 atIndex:2];
        [enc setBuffer:buf_grad2d offset:0 atIndex:3];
        [enc setBuffer:buf_d_color_abs offset:0 atIndex:4];
        [enc setBuffer:buf_densify_stats offset:0 atIndex:5];
        [enc setBuffer:buf_active_bits offset:0 atIndex:6];
        [enc setBuffer:buf_vis_ids offset:0 atIndex:7];
        [enc setBuffer:buf_vis_blocks offset:0 atIndex:8];
        [enc setBuffer:buf_vis_counters offset:0 atIndex:9];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:10];
        [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((padded_32 + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 6b. Populate indirect dispatch args & atomically reset counters to 0 for next batched step
        [enc setComputePipelineState:pso_finalize_vis];
        [enc setBuffer:buf_vis_counters offset:0 atIndex:0];
        [enc setBuffer:buf_vis_indirect offset:0 atIndex:1];
        [enc setBuffer:buf_vis_sh_indirect offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 6c. Indirect Visible-Only Fused 2D->3D Projection Backward + Per-Splat FP32 Sparse Adam
        [enc setComputePipelineState:pso_fused_adam_vis];
        [enc setBuffer:buf_gaussians offset:0 atIndex:0];
        [enc setBuffer:buf_projected offset:0 atIndex:1];
        [enc setBuffer:buf_grad2d offset:0 atIndex:2];
        [enc setBuffer:buf_d_color_abs offset:0 atIndex:3];
        [enc setBuffer:buf_adam_slots offset:0 atIndex:4];
        [enc setBuffer:buf_densify_stats offset:0 atIndex:5];
        [enc setBuffer:buf_active_bits offset:0 atIndex:6];
        [enc setBuffer:buf_vis_ids offset:0 atIndex:7];
        [enc setBuffer:buf_vis_indirect offset:0 atIndex:8];
        [enc setBuffer:buf_sh_step_slots offset:0 atIndex:9];
        [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:10];
        [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:buf_vis_indirect
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 6d. Indirect Active-Block-Only 32-Gaussian Block-INT8 (FP8 E5M3 + PCG32 SR) SH Update
        if (sp.sh_degree > 0u) {
            [enc setComputePipelineState:pso_update_vis_sh];
            [enc setBuffer:buf_sh_quant offset:0 atIndex:0];
            [enc setBuffer:buf_sh_scales offset:0 atIndex:1];
            [enc setBuffer:buf_vis_blocks offset:0 atIndex:2];
            [enc setBuffer:buf_vis_sh_indirect offset:0 atIndex:3];
            [enc setBuffer:buf_sh_step_slots offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(IGSTrainStepParams) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_vis_sh_indirect
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    bool evaluate_pool_holdout(
        id<MTLBuffer> pool_gaussians,
        id<MTLBuffer> pool_sh_quant,
        id<MTLBuffer> pool_sh_scales,
        uint32_t num_gaussians,
        float& out_psnr,
        float& out_ssim)
    {
        const auto& eval_list = dataset.eval_indices.empty()
            ? dataset.train_indices
            : dataset.eval_indices;
        if (eval_list.empty()) {
            last_err = "No evaluation views loaded";
            return false;
        }

        ensure_projection_sort_capacity(num_gaussians);
        double psnr_sum = 0.0;
        double ssim_sum = 0.0;

        for (uint32_t fidx : eval_list) {
            const auto& fr = dataset.frames[fidx];
            const IGSCameraParams& cam = fr.pyramid_cams[2];
            const auto& gt = fr.pyramid_rgb[2];
            ensure_render_capacity(cam.width, cam.height, false);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_render_pool_rgba8(
                enc, pool_gaussians, pool_sh_quant, pool_sh_scales,
                num_gaussians, cam, 0.0f, 0.0f, 0.0f, buf_render_rgba8);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float* pred = static_cast<const float*>(buf_render_rgb.contents);
            const size_t n_vals = size_t(cam.width) * cam.height * 3u;
            double mse = 0.0;
            for (size_t i = 0; i < n_vals; ++i) {
                double c_pred = std::clamp(double(pred[i]), 0.0, 1.0);
                double diff = c_pred - double(gt[i]);
                mse += diff * diff;
            }
            mse /= double(std::max<size_t>(1, n_vals));
            double psnr = (mse > 1e-12) ? (-10.0 * std::log10(mse)) : 100.0;

            float dssim_val = compute_fused_loss_and_grad_t<float>(
                cam.width, cam.height, pred, gt.data(),
                0.0f, 1.0f, 0.0f, 0.0f, nullptr);
            double ssim = std::clamp(1.0 - 2.0 * double(dssim_val), 0.0, 1.0);

            psnr_sum += psnr;
            ssim_sum += ssim;
        }

        out_psnr = float(psnr_sum / double(eval_list.size()));
        out_ssim = float(ssim_sum / double(eval_list.size()));
        return true;
    }

    float quick_single_holdout_psnr() {
        const auto& eval_list = dataset.eval_indices.empty()
            ? dataset.train_indices
            : dataset.eval_indices;
        if (eval_list.empty() || pool_watermark == 0u) return 0.0f;
        ensure_projection_sort_capacity(pool_watermark);

        const auto& fr = dataset.frames[eval_list[0]];
        const IGSCameraParams& cam = fr.pyramid_cams[2];
        const auto& gt = fr.pyramid_rgb[2];
        ensure_render_capacity(cam.width, cam.height, false);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_render_pool_rgba8(
            enc, buf_gaussians, buf_sh_quant, buf_sh_scales,
            pool_watermark, cam, 0.0f, 0.0f, 0.0f, buf_render_rgba8);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float* pred = static_cast<const float*>(buf_render_rgb.contents);
        const size_t n_vals = size_t(cam.width) * cam.height * 3u;
        double mse = 0.0;
        for (size_t i = 0; i < n_vals; ++i) {
            double c_pred = std::clamp(double(pred[i]), 0.0, 1.0);
            double diff = c_pred - double(gt[i]);
            mse += diff * diff;
        }
        mse /= double(std::max<size_t>(1, n_vals));
        return float((mse > 1e-12) ? (-10.0 * std::log10(mse)) : 100.0);
    }

    void run_densify_and_fisher_prune(uint32_t iter_1based) {
        if (pool_watermark == 0u) return;

        float progress = float(iter_1based) / float(std::max(1u, cfg.total_iterations));
        const bool in_flush_grace  = (last_opacity_flush_iter > 0u) && (iter_1based <= last_opacity_flush_iter + 180u);
        const bool suppress_fisher = (progress < 0.16f || iter_1based < 160u || in_flush_grace);

        uint32_t zero = 0u;
        std::memcpy(buf_free_count.contents, &zero, sizeof(uint32_t));
        std::memcpy(buf_pool_watermark.contents, &pool_watermark, sizeof(uint32_t));

        IGSDensifyParams dcfg{};
        // Suppress Fisher pruning during warmup and for 180 steps after any global opacity flush.
        dcfg.fisher_prune_threshold   = suppress_fisher ? 0.0f : 0.0020f;
        dcfg.min_opacity_threshold    = in_flush_grace ? 0.005f : 0.008f;
        dcfg.grad2d_split_threshold   = (dataset.points3d.size() < 60000u) ? 0.00016f : 0.00020f;
        dcfg.coherence_gate_threshold = 0.25f;
        dcfg.split_scale_threshold    = 0.01f * std::max(0.5f, dataset.scene_extent);
        dcfg.max_gaussians            = cfg.max_gaussians;
        dcfg.random_seed              = iter_1based * 2654435761u;
        dcfg.current_step             = iter_1based;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const MTLSize tg256 = MTLSizeMake(256, 1, 1);
        uint32_t snap = pool_watermark;

        [enc setComputePipelineState:pso_fisher_prune];
        [enc setBuffer:buf_gaussians offset:0 atIndex:0];
        [enc setBuffer:buf_densify_stats offset:0 atIndex:1];
        [enc setBuffer:buf_adam_slots offset:0 atIndex:2];
        [enc setBuffer:buf_sh_quant offset:0 atIndex:3];
        [enc setBuffer:buf_free_slots offset:0 atIndex:4];
        [enc setBuffer:buf_free_count offset:0 atIndex:5];
        [enc setBytes:&dcfg length:sizeof(IGSDensifyParams) atIndex:6];
        [enc setBytes:&snap length:sizeof(uint32_t) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((snap + 255u) / 256u, 1, 1) threadsPerThreadgroup:tg256];

        [enc setComputePipelineState:pso_split_clone];
        [enc setBuffer:buf_gaussians offset:0 atIndex:0];
        [enc setBuffer:buf_sh_quant offset:0 atIndex:1];
        [enc setBuffer:buf_sh_scales offset:0 atIndex:2];
        [enc setBuffer:buf_densify_stats offset:0 atIndex:3];
        [enc setBuffer:buf_adam_slots offset:0 atIndex:4];
        [enc setBuffer:buf_free_slots offset:0 atIndex:5];
        [enc setBuffer:buf_free_count offset:0 atIndex:6];
        [enc setBuffer:buf_pool_watermark offset:0 atIndex:7];
        [enc setBytes:&dcfg length:sizeof(IGSDensifyParams) atIndex:8];
        [enc setBytes:&snap length:sizeof(uint32_t) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((snap + 255u) / 256u, 1, 1) threadsPerThreadgroup:tg256];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        uint32_t new_wm = 0u;
        std::memcpy(&new_wm, buf_pool_watermark.contents, sizeof(uint32_t));
        pool_watermark = std::min(new_wm, cfg.max_gaussians);
        refresh_active_count();
    }

    void refresh_active_count() {
        const auto* g_ptr = static_cast<const IGSGaussian3D*>(buf_gaussians.contents);
        uint32_t alive = 0u;
        for (uint32_t i = 0; i < pool_watermark; ++i) {
            if ((igs_meta_flags(g_ptr[i].meta) & IGS_FLAG_ALIVE) != 0u) alive += 1u;
        }
        active_splats = alive;
    }

    void upload_dataset_frames_and_seed() {
        uint32_t max_w = 640u, max_h = 480u;
        for (const auto& fr : dataset.frames) {
            max_w = std::max(max_w, fr.pyramid_cams[2].width);
            max_h = std::max(max_h, fr.pyramid_cams[2].height);
        }
        allocate_pool_buffers(max_w, max_h, uint32_t(dataset.frames.size()));

        frame_target_bufs.resize(dataset.frames.size());
        for (size_t i = 0; i < dataset.frames.size(); ++i) {
            for (int lv = 0; lv < 3; ++lv) {
                const auto& rgb = dataset.frames[i].pyramid_rgb[size_t(lv)];
                if (!rgb.empty()) {
                    frame_target_bufs[i][size_t(lv)] = [device newBufferWithBytes:rgb.data()
                                                                           length:rgb.size() * sizeof(float)
                                                                          options:MTLResourceStorageModeShared];
                }
            }
        }

        // Seed initial Gaussians from 30-bit Morton-sorted COLMAP SfM points
        auto* g_ptr = static_cast<IGSGaussian3D*>(buf_gaussians.contents);
        uint32_t count = 0u;
        for (const auto& pt : dataset.points3d) {
            if (count >= cfg.max_gaussians) break;
            IGSGaussian3D g{};
            g.px = pt.x; g.py = pt.y; g.pz = pt.z;
            g.opacity_raw = -1.38629436f; // sigmoid = 0.20
            g.sx = pt.init_log_scale;
            g.sy = pt.init_log_scale;
            g.sz = pt.init_log_scale;
            g.meta = igs_pack_meta(IGS_FLAG_ALIVE, 0u);
            g.qx = 0.0f; g.qy = 0.0f; g.qz = 0.0f; g.qw = 1.0f;
            g.dc_r = (pt.r - 0.5f) / IGS_SH_C0;
            g.dc_g = (pt.g - 0.5f) / IGS_SH_C0;
            g.dc_b = (pt.b - 0.5f) / IGS_SH_C0;
            g.fisher_v = 0.05f;
            g_ptr[count++] = g;
        }
        pool_watermark = count;

        // Metal Sobel structure-tensor initial high-frequency edge point seeding:
        // ONLY run on sparse captures (< 15,000 SfM/LiDAR points) so dense COLMAP reconstructions
        // do not receive artificial sky/background plane curtains at nominal_depth!
        if (cfg.sobel_edge_seeding &&
            dataset.points3d.size() < 15000u &&
            !dataset.train_indices.empty() &&
            pool_watermark + 4096u < cfg.max_gaussians) {
            uint32_t seed_budget_cap = std::min(cfg.max_gaussians, pool_watermark + 65536u);
            std::memcpy(buf_pool_watermark.contents, &pool_watermark, sizeof(uint32_t));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            size_t view_stride = std::max<size_t>(1, dataset.train_indices.size() / 8);
            float nominal_depth = std::max(0.8f, 0.65f * dataset.scene_extent);
            float edge_thresh   = 0.35f;

            for (size_t vi = 0; vi < dataset.train_indices.size(); vi += view_stride) {
                uint32_t fidx = dataset.train_indices[vi];
                const IGSCameraParams& cam = dataset.frames[fidx].pyramid_cams[1]; // 1/2x pyramid
                id<MTLBuffer> img_buf = frame_target_bufs[fidx][1];
                if (!img_buf) continue;

                [enc setComputePipelineState:pso_sobel_seed];
                [enc setBuffer:img_buf offset:0 atIndex:0];
                [enc setBytes:&cam length:sizeof(IGSCameraParams) atIndex:1];
                [enc setBytes:&nominal_depth length:sizeof(float) atIndex:2];
                [enc setBytes:&edge_thresh length:sizeof(float) atIndex:3];
                [enc setBytes:&seed_budget_cap length:sizeof(uint32_t) atIndex:4];
                [enc setBuffer:buf_pool_watermark offset:0 atIndex:5];
                [enc setBuffer:buf_gaussians offset:0 atIndex:6];

                uint32_t gx = (cam.width / 4u + 15u) / 16u;
                uint32_t gy = (cam.height / 4u + 15u) / 16u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            uint32_t seeded_wm = 0u;
            std::memcpy(&seeded_wm, buf_pool_watermark.contents, sizeof(uint32_t));
            pool_watermark = std::min(seeded_wm, seed_budget_cap);
        }

        current_iter  = 0u;
        elapsed_sec   = 0.0f;
        last_eval_psnr = 0.0f;
        last_eval_ssim = 0.0f;
        cur_pyr_level = 0u;
        last_opacity_flush_iter = 0u;
        mid_flush1_done = false;
        mid_flush2_done = false;
        auto_snapshot_taken = false;
        rng.seed(42u);
        epoch_deck.clear();
        epoch_cursor  = 0u;
        reset_active_tile_state(0u);
        refresh_active_count();
    }
#endif
};

InstantGSEngine::InstantGSEngine() : impl_(std::make_unique<Impl>()) {}
InstantGSEngine::~InstantGSEngine() = default;

bool InstantGSEngine::initialize(const EngineConfig& cfg, const std::string& metallib_path) {
    impl_->cfg = cfg;
    if (cfg.split_snapshot_step > 0u) {
        impl_->split_snapshot_step = cfg.split_snapshot_step;
    } else if (cfg.compare_split) {
        impl_->split_snapshot_step = std::clamp<uint32_t>(uint32_t(0.12f * float(cfg.total_iterations)), 100u, 420u);
    } else {
        impl_->split_snapshot_step = 0u;
    }
    impl_->auto_snapshot_taken = false;
#if defined(__APPLE__)
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        impl_->last_err = "No Metal-capable Apple GPU device found";
        return false;
    }
    impl_->queue = [impl_->device newCommandQueue];
    if (!impl_->queue) {
        impl_->last_err = "Failed to create MTLCommandQueue";
        return false;
    }
    return impl_->build_pipelines(metallib_path);
#else
    (void)metallib_path;
    impl_->last_err = "Metal GPU execution requires macOS 14+ or iOS 17+";
    return false;
#endif
}

std::string InstantGSEngine::device_name() const {
#if defined(__APPLE__)
    if (impl_->device) return std::string([[impl_->device name] UTF8String]);
#endif
    return "CPU-Only";
}

const std::string& InstantGSEngine::last_error() const {
    return impl_->last_err;
}

bool InstantGSEngine::load_colmap_scene(const std::string& scene_dir) {
    if (!load_colmap_dataset(scene_dir, impl_->cfg.eval_split, impl_->cfg.max_image_dim,
                             impl_->dataset, &impl_->last_err)) {
        return false;
    }
#if defined(__APPLE__)
    impl_->upload_dataset_frames_and_seed();
    return true;
#else
    return true;
#endif
}

bool InstantGSEngine::load_ply_file(const std::string& ply_path) {
    std::vector<IGSGaussian3D> g_vec;
    std::vector<IGSSHQuantCoeffs> q_vec;
    std::vector<IGSSHScaleBlock> s_vec;
    if (!load_gaussians_from_ply(ply_path, g_vec, q_vec, s_vec, &impl_->last_err)) {
        return false;
    }
    impl_->cfg.max_gaussians = std::max<uint32_t>(impl_->cfg.max_gaussians, uint32_t(g_vec.size()));
#if defined(__APPLE__)
    impl_->allocate_pool_buffers(1920u, 1080u);
    std::memcpy(impl_->buf_gaussians.contents, g_vec.data(), g_vec.size() * sizeof(IGSGaussian3D));
    std::memcpy(impl_->buf_sh_quant.contents, q_vec.data(), q_vec.size() * sizeof(IGSSHQuantCoeffs));
    std::memcpy(impl_->buf_sh_scales.contents, s_vec.data(), s_vec.size() * sizeof(IGSSHScaleBlock));
    impl_->pool_watermark = uint32_t(g_vec.size());
    impl_->active_splats  = uint32_t(g_vec.size());

    if (impl_->dataset.frames.empty()) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const auto& g : g_vec) { cx += g.px; cy += g.py; cz += g.pz; }
        if (!g_vec.empty()) {
            cx /= double(g_vec.size()); cy /= double(g_vec.size()); cz /= double(g_vec.size());
        }
        impl_->dataset.scene_center[0] = float(cx);
        impl_->dataset.scene_center[1] = float(cy);
        impl_->dataset.scene_center[2] = float(cz);
        impl_->dataset.scene_extent = 4.0f;
    } else if (!g_vec.empty()) {
        float p = 0.0f, s = 0.0f;
        evaluate_holdout(p, s);
    }
    return true;
#else
    return true;
#endif
}

void InstantGSEngine::clear_capture() {
    impl_->dataset = ColmapDataset{};
    impl_->current_iter = 0u;
    impl_->pool_watermark = 0u;
    impl_->active_splats = 0u;
    impl_->epoch_deck.clear();
    impl_->epoch_cursor = 0u;
#if defined(__APPLE__)
    impl_->frame_target_bufs.clear();
#endif
}

bool InstantGSEngine::add_captured_frame_rgba8(
    const uint8_t* rgba8,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const IGSCameraParams& cam)
{
    if (!rgba8 || width == 0u || height == 0u) return false;
    ColmapFrame fr{};
    fr.image_name = "arkit_frame_" + std::to_string(impl_->dataset.frames.size());
    fr.pyramid_cams[2] = cam;
    fr.pyramid_cams[2].width   = width;
    fr.pyramid_cams[2].height  = height;
    fr.pyramid_cams[2].tiles_x = (width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    fr.pyramid_cams[2].tiles_y = (height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    fr.pyramid_cams[1] = scale_camera_pyramid(fr.pyramid_cams[2], 0.5f);
    fr.pyramid_cams[0] = scale_camera_pyramid(fr.pyramid_cams[2], 0.25f);

    fr.pyramid_rgb[2].resize(size_t(width) * height * 3u);
    const float inv255 = 1.0f / 255.0f;
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* row = rgba8 + size_t(y) * bytes_per_row;
        for (uint32_t x = 0; x < width; ++x) {
            size_t dst = (size_t(y) * width + x) * 3u;
            fr.pyramid_rgb[2][dst + 0u] = float(row[x * 4u + 0u]) * inv255;
            fr.pyramid_rgb[2][dst + 1u] = float(row[x * 4u + 1u]) * inv255;
            fr.pyramid_rgb[2][dst + 2u] = float(row[x * 4u + 2u]) * inv255;
        }
    }

    box_downsample_frame(fr.pyramid_rgb[2], width, height,
                         fr.pyramid_cams[1].width, fr.pyramid_cams[1].height, fr.pyramid_rgb[1]);
    box_downsample_frame(fr.pyramid_rgb[1], fr.pyramid_cams[1].width, fr.pyramid_cams[1].height,
                         fr.pyramid_cams[0].width, fr.pyramid_cams[0].height, fr.pyramid_rgb[0]);

    uint32_t idx = uint32_t(impl_->dataset.frames.size());
    impl_->dataset.frames.push_back(std::move(fr));
    impl_->dataset.train_indices.push_back(idx);
    return true;
}

bool InstantGSEngine::seed_initial_points(const std::vector<ColmapPoint3D>& pts) {
    impl_->dataset.points3d.insert(impl_->dataset.points3d.end(), pts.begin(), pts.end());
    return true;
}

bool InstantGSEngine::finalize_capture() {
    if (impl_->dataset.frames.empty()) {
        impl_->last_err = "No captured frames available to finalize";
        return false;
    }
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (const auto& f : impl_->dataset.frames) {
        cx += f.pyramid_cams[2].cam_x;
        cy += f.pyramid_cams[2].cam_y;
        cz += f.pyramid_cams[2].cam_z;
    }
    double inv = 1.0 / double(impl_->dataset.frames.size());
    impl_->dataset.scene_center[0] = float(cx * inv);
    impl_->dataset.scene_center[1] = float(cy * inv);
    impl_->dataset.scene_center[2] = float(cz * inv);

    float max_r = 1.0f;
    for (const auto& f : impl_->dataset.frames) {
        float dx = f.pyramid_cams[2].cam_x - impl_->dataset.scene_center[0];
        float dy = f.pyramid_cams[2].cam_y - impl_->dataset.scene_center[1];
        float dz = f.pyramid_cams[2].cam_z - impl_->dataset.scene_center[2];
        max_r = std::max(max_r, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    impl_->dataset.scene_extent = 1.2f * max_r;
    sort_points_morton3d(impl_->dataset.points3d);
#if defined(__APPLE__)
    impl_->upload_dataset_frames_and_seed();
    return true;
#else
    return false;
#endif
}

bool InstantGSEngine::train_steps(uint32_t num_steps) {
#if defined(__APPLE__)
    if (impl_->dataset.train_indices.empty() || impl_->pool_watermark == 0u) {
        impl_->last_err = "Dataset or Gaussian pool is empty";
        return false;
    }

    uint32_t remaining = num_steps;
    // Multi-step MTLCommandBuffer batching: up to 20 steps per command buffer (0 CPU readbacks!)
    const uint32_t batch_sz = std::clamp(impl_->cfg.batch_steps, 1u, 20u);
    const uint32_t densify_stop = uint32_t(0.75f * float(impl_->cfg.total_iterations));
    const auto is_densify_iter = [&](uint32_t it) -> bool {
        return (it >= 80u) && (it <= densify_stop) && (((it - 80u) % 60u) == 0u);
    };
    const uint32_t flush1_iter = (impl_->cfg.total_iterations >= 1200u)
        ? uint32_t(0.42f * float(impl_->cfg.total_iterations))
        : 0u;
    const uint32_t flush2_iter = (impl_->cfg.total_iterations >= 2400u)
        ? uint32_t(0.62f * float(impl_->cfg.total_iterations))
        : 0u;
    const auto is_flush1_iter = [&](uint32_t it) -> bool {
        return (flush1_iter > 0u) && (!impl_->mid_flush1_done) && (it == flush1_iter);
    };
    const auto is_flush2_iter = [&](uint32_t it) -> bool {
        return (flush2_iter > 0u) && (!impl_->mid_flush2_done) && (it == flush2_iter);
    };
    const auto is_snapshot_iter = [&](uint32_t it) -> bool {
        return (!impl_->auto_snapshot_taken) &&
               (impl_->split_snapshot_step > 0u) &&
               (it == impl_->split_snapshot_step);
    };

    while (remaining > 0u) {
        auto batch_t0 = std::chrono::steady_clock::now();

        // Flush pyramid level transition safely between waitUntilCompleted command buffers!
        uint32_t next_pyr = impl_->pyramid_level_for_iter(impl_->current_iter + 1u);
        if (next_pyr != impl_->cur_pyr_level) {
            impl_->reset_active_tile_state(next_pyr);
        }

        uint32_t chunk = std::min(remaining, batch_sz);
        // Stop chunk cleanly at pyramid transitions, mid-full-res flushes, densify/prune, snapshot, or max_steps
        for (uint32_t s = 1u; s <= chunk; ++s) {
            uint32_t it = impl_->current_iter + s;
            if (s > 1u && impl_->pyramid_level_for_iter(it) != next_pyr) {
                chunk = s - 1u;
                break;
            }
            if (is_flush1_iter(it) || is_flush2_iter(it) || is_densify_iter(it) ||
                is_snapshot_iter(it) || it == impl_->cfg.total_iterations) {
                chunk = s;
                break;
            }
        }

        float zero_f = 0.0f;
        std::memcpy(impl_->buf_loss_accum.contents, &zero_f, sizeof(float));

        // Encode `chunk` (up to 20) complete training steps in ONE single MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t s = 0u; s < chunk; ++s) {
            impl_->encode_one_training_step(enc, impl_->current_iter + s + 1u);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        float loss_sum = 0.0f;
        std::memcpy(&loss_sum, impl_->buf_loss_accum.contents, sizeof(float));
        impl_->last_loss = loss_sum / float(chunk);
        impl_->current_iter += chunk;
        remaining -= chunk;

        if (is_flush1_iter(impl_->current_iter)) {
            impl_->mid_flush1_done = true;
            impl_->flush_fullres_floaters(-2.94443898f); // sigmoid <= 0.05
        }
        if (is_flush2_iter(impl_->current_iter)) {
            impl_->mid_flush2_done = true;
            impl_->flush_fullres_floaters(-2.94443898f); // sigmoid <= 0.05
        }
        if (is_densify_iter(impl_->current_iter)) {
            impl_->run_densify_and_fisher_prune(impl_->current_iter);
        }

        auto batch_t1 = std::chrono::steady_clock::now();
        impl_->elapsed_sec += float(std::chrono::duration<double>(batch_t1 - batch_t0).count());

        if (is_snapshot_iter(impl_->current_iter)) {
            impl_->auto_snapshot_taken = true;
            impl_->refresh_active_count();
            save_comparison_snapshot("Coarse Preview (Step " + std::to_string(impl_->current_iter) + ")");
        }
    }

    impl_->refresh_active_count();
    return true;
#else
    (void)num_steps;
    return false;
#endif
}

bool InstantGSEngine::train_to_completion(const std::string& record_demo_mp4) {
#if defined(__APPLE__)
    DemoRecorder recorder;
    bool recording = false;
    std::vector<uint8_t> demo_rgba;

    if (!record_demo_mp4.empty() && !impl_->dataset.frames.empty()) {
        std::vector<IGSCameraParams> anchors;
        for (const auto& f : impl_->dataset.frames) anchors.push_back(f.pyramid_cams[2]);
        uint32_t rw = std::min<uint32_t>(1280u, anchors[0].width);
        uint32_t rh = std::min<uint32_t>(720u, anchors[0].height);
        rw = (rw + 1u) & ~1u;
        rh = (rh + 1u) & ~1u;
        if (!recorder.start(record_demo_mp4, rw, rh, 60, anchors, impl_->dataset.scene_center, &impl_->last_err)) {
            return false;
        }
        demo_rgba.resize(size_t(rw) * rh * 4u);
        recording = true;
    }

    const uint32_t target_iters = impl_->cfg.total_iterations;
    const uint32_t step_quantum = recording ? std::max(4u, target_iters / 180u)
                                            : std::max(20u, target_iters);

    while (impl_->current_iter < target_iters) {
        uint32_t todo = std::min(step_quantum, target_iters - impl_->current_iter);
        if (!train_steps(todo)) return false;

        if (recording) {
            auto r0 = std::chrono::steady_clock::now();
            IGSCameraParams ocam = recorder.orbit_camera_for_frame(recorder.frame_count());
            if (impl_->cfg.compare_split && impl_->comp_stats.has_snapshot) {
                render_comparison_rgba8(
                    ocam, uint32_t(IGS_VIEW_TOP_BOTTOM_SPLIT), 0.5f,
                    0.0f, 0.0f, 0.0f, demo_rgba.data());
            } else {
                render_view_rgba8(ocam, 0.0f, 0.0f, 0.0f, demo_rgba.data());
            }
            auto r1 = std::chrono::steady_clock::now();
            double r_sec = std::max(1e-5, std::chrono::duration<double>(r1 - r0).count());

            if (recorder.frame_count() % 24u == 0u || impl_->current_iter >= target_iters) {
                impl_->last_eval_psnr = impl_->quick_single_holdout_psnr();
            }

            DemoHUDStats hud{};
            hud.elapsed_seconds = impl_->elapsed_sec;
            hud.ms_per_step     = (impl_->current_iter > 0u)
                ? (double(impl_->elapsed_sec) * 1000.0 / double(impl_->current_iter))
                : 0.0;
            hud.iteration       = impl_->current_iter;
            hud.total_iters     = target_iters;
            hud.active_splats   = impl_->active_splats;
            hud.render_fps      = 1.0 / r_sec;
            hud.backend_label   = backend_to_label(impl_->cfg.backend);
            hud.split_active    = impl_->cfg.compare_split && impl_->comp_stats.has_snapshot;
            hud.top_label       = impl_->comp_stats.label;
            hud.top_splats      = impl_->comp_stats.splats;
            hud.top_psnr_db     = impl_->comp_stats.psnr_db;
            hud.bot_psnr_db     = impl_->last_eval_psnr;
            if (!recorder.append_frame_rgba8(demo_rgba.data(), hud, &impl_->last_err)) {
                return false;
            }
        }
    }

    if (recording && !recorder.finish(&impl_->last_err)) {
        return false;
    }
    return true;
#else
    (void)record_demo_mp4;
    return false;
#endif
}

bool InstantGSEngine::render_view_rgba8(
    const IGSCameraParams& cam,
    float bg_r, float bg_g, float bg_b,
    uint8_t* out_rgba8)
{
#if defined(__APPLE__)
    if (!out_rgba8 || cam.width == 0u || cam.height == 0u) return false;
    impl_->ensure_render_capacity(cam.width, cam.height, false);

    if (impl_->pool_watermark == 0u) {
        uint8_t r8 = uint8_t(std::clamp(bg_r, 0.0f, 1.0f) * 255.0f + 0.5f);
        uint8_t g8 = uint8_t(std::clamp(bg_g, 0.0f, 1.0f) * 255.0f + 0.5f);
        uint8_t b8 = uint8_t(std::clamp(bg_b, 0.0f, 1.0f) * 255.0f + 0.5f);
        for (size_t i = 0; i < size_t(cam.width) * cam.height; ++i) {
            out_rgba8[i * 4u + 0u] = r8;
            out_rgba8[i * 4u + 1u] = g8;
            out_rgba8[i * 4u + 2u] = b8;
            out_rgba8[i * 4u + 3u] = 255u;
        }
        return true;
    }

    impl_->ensure_projection_sort_capacity(impl_->pool_watermark);
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    impl_->encode_render_pool_rgba8(
        enc,
        impl_->buf_gaussians, impl_->buf_sh_quant, impl_->buf_sh_scales,
        impl_->pool_watermark, cam, bg_r, bg_g, bg_b, impl_->buf_render_rgba8);

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::memcpy(out_rgba8, impl_->buf_render_rgba8.contents, size_t(cam.width) * cam.height * 4u);
    return true;
#else
    (void)cam; (void)bg_r; (void)bg_g; (void)bg_b; (void)out_rgba8;
    return false;
#endif
}

bool InstantGSEngine::save_comparison_snapshot(const std::string& label) {
#if defined(__APPLE__)
    if (!impl_->buf_gaussians || impl_->pool_watermark == 0u) {
        impl_->last_err = "Unable to save comparison snapshot from an empty Gaussian pool";
        return false;
    }
    impl_->refresh_active_count();

    const uint32_t padded_g   = ((impl_->pool_watermark + 31u) / 32u) * 32u;
    const uint32_t num_blocks = padded_g / 32u;
    const MTLResourceOptions uma = MTLResourceStorageModeShared;

    const size_t g_bytes = size_t(padded_g) * sizeof(IGSGaussian3D);
    const size_t q_bytes = size_t(padded_g) * sizeof(IGSSHQuantCoeffs);
    const size_t s_bytes = size_t(num_blocks) * sizeof(IGSSHScaleBlock);

    if (!impl_->buf_comp_gaussians || impl_->buf_comp_gaussians.length < g_bytes) {
        impl_->buf_comp_gaussians = [impl_->device newBufferWithLength:g_bytes options:uma];
        impl_->buf_comp_sh_quant  = [impl_->device newBufferWithLength:q_bytes options:uma];
        impl_->buf_comp_sh_scales = [impl_->device newBufferWithLength:s_bytes options:uma];
    }
    std::memset(impl_->buf_comp_gaussians.contents, 0, impl_->buf_comp_gaussians.length);
    std::memset(impl_->buf_comp_sh_quant.contents,  0, impl_->buf_comp_sh_quant.length);
    std::memset(impl_->buf_comp_sh_scales.contents, 0, impl_->buf_comp_sh_scales.length);

    std::memcpy(impl_->buf_comp_gaussians.contents,
                impl_->buf_gaussians.contents,
                size_t(impl_->pool_watermark) * sizeof(IGSGaussian3D));
    std::memcpy(impl_->buf_comp_sh_quant.contents,
                impl_->buf_sh_quant.contents,
                size_t(impl_->pool_watermark) * sizeof(IGSSHQuantCoeffs));
    std::memcpy(impl_->buf_comp_sh_scales.contents,
                impl_->buf_sh_scales.contents,
                size_t(num_blocks) * sizeof(IGSSHScaleBlock));

    impl_->comp_pool_watermark = impl_->pool_watermark;

    IGSComparisonStatsC st{};
    st.has_snapshot = true;
    st.iteration    = impl_->current_iter;
    st.splats       = impl_->active_splats;
    st.views        = uint32_t(impl_->dataset.eval_indices.empty()
                                   ? impl_->dataset.train_indices.size()
                                   : impl_->dataset.eval_indices.size());
    st.train_sec    = impl_->elapsed_sec;
    st.ms_per_step  = (impl_->current_iter > 0u)
        ? (impl_->elapsed_sec * 1000.0f / float(impl_->current_iter))
        : 0.0f;

    float snap_psnr = impl_->last_eval_psnr;
    float snap_ssim = impl_->last_eval_ssim;
    if (!impl_->dataset.frames.empty()) {
        float p = 0.0f, s = 0.0f;
        if (impl_->evaluate_pool_holdout(
                impl_->buf_comp_gaussians, impl_->buf_comp_sh_quant, impl_->buf_comp_sh_scales,
                impl_->comp_pool_watermark, p, s)) {
            snap_psnr = p;
            snap_ssim = s;
            if (impl_->last_eval_psnr <= 0.0f) {
                impl_->last_eval_psnr = p;
                impl_->last_eval_ssim = s;
            }
        }
    }
    st.psnr_db = snap_psnr;
    st.ssim    = snap_ssim;

    std::string clean_lbl = label.empty() ? "Initial Snapshot" : label;
    std::snprintf(st.label, sizeof(st.label), "%s", clean_lbl.c_str());
    impl_->comp_stats = st;
    return true;
#else
    (void)label;
    return false;
#endif
}

bool InstantGSEngine::load_comparison_ply(const std::string& ply_path, const std::string& label) {
    std::vector<IGSGaussian3D> g_vec;
    std::vector<IGSSHQuantCoeffs> q_vec;
    std::vector<IGSSHScaleBlock> s_vec;
    if (!load_gaussians_from_ply(ply_path, g_vec, q_vec, s_vec, &impl_->last_err)) {
        return false;
    }
#if defined(__APPLE__)
    const uint32_t count      = uint32_t(g_vec.size());
    const uint32_t padded_g   = ((std::max(1u, count) + 31u) / 32u) * 32u;
    const uint32_t num_blocks = padded_g / 32u;
    const MTLResourceOptions uma = MTLResourceStorageModeShared;

    if (!impl_->buf_gaussians) {
        impl_->allocate_pool_buffers(1920u, 1080u);
    }
    impl_->ensure_projection_sort_capacity(std::max(impl_->pool_watermark, count));

    impl_->buf_comp_gaussians = [impl_->device newBufferWithLength:size_t(padded_g) * sizeof(IGSGaussian3D) options:uma];
    impl_->buf_comp_sh_quant  = [impl_->device newBufferWithLength:size_t(padded_g) * sizeof(IGSSHQuantCoeffs) options:uma];
    impl_->buf_comp_sh_scales = [impl_->device newBufferWithLength:size_t(num_blocks) * sizeof(IGSSHScaleBlock) options:uma];
    std::memset(impl_->buf_comp_gaussians.contents, 0, impl_->buf_comp_gaussians.length);
    std::memset(impl_->buf_comp_sh_quant.contents,  0, impl_->buf_comp_sh_quant.length);
    std::memset(impl_->buf_comp_sh_scales.contents, 0, impl_->buf_comp_sh_scales.length);

    if (!g_vec.empty()) {
        std::memcpy(impl_->buf_comp_gaussians.contents, g_vec.data(), g_vec.size() * sizeof(IGSGaussian3D));
        std::memcpy(impl_->buf_comp_sh_quant.contents,  q_vec.data(), q_vec.size() * sizeof(IGSSHQuantCoeffs));
        std::memcpy(impl_->buf_comp_sh_scales.contents, s_vec.data(), s_vec.size() * sizeof(IGSSHScaleBlock));
    }
    impl_->comp_pool_watermark = count;

    if (impl_->pool_watermark == 0u && !g_vec.empty()) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const auto& g : g_vec) { cx += g.px; cy += g.py; cz += g.pz; }
        cx /= double(g_vec.size()); cy /= double(g_vec.size()); cz /= double(g_vec.size());
        impl_->dataset.scene_center[0] = float(cx);
        impl_->dataset.scene_center[1] = float(cy);
        impl_->dataset.scene_center[2] = float(cz);
        impl_->dataset.scene_extent = 4.0f;
    }

    IGSComparisonStatsC st{};
    st.has_snapshot = true;
    st.iteration    = 0u;
    st.splats       = count;
    st.views        = uint32_t(impl_->dataset.eval_indices.empty()
                                   ? impl_->dataset.train_indices.size()
                                   : impl_->dataset.eval_indices.size());
    if (!impl_->dataset.frames.empty() && count > 0u) {
        float p = 0.0f, s = 0.0f;
        if (impl_->evaluate_pool_holdout(
                impl_->buf_comp_gaussians, impl_->buf_comp_sh_quant, impl_->buf_comp_sh_scales,
                count, p, s)) {
            st.psnr_db = p;
            st.ssim    = s;
        }
    }

    std::string clean_lbl = label.empty() ? fs::path(ply_path).filename().string() : label;
    std::snprintf(st.label, sizeof(st.label), "%s", clean_lbl.c_str());
    impl_->comp_stats = st;
    return true;
#else
    (void)label;
    return true;
#endif
}

void InstantGSEngine::clear_comparison_snapshot() {
    impl_->comp_stats = IGSComparisonStatsC{};
    impl_->comp_pool_watermark = 0u;
    impl_->auto_snapshot_taken = false;
}

void InstantGSEngine::set_split_snapshot_step(uint32_t step) {
    impl_->split_snapshot_step = step;
    impl_->auto_snapshot_taken = false;
}

bool InstantGSEngine::has_comparison_snapshot() const {
    return impl_->comp_stats.has_snapshot;
}

IGSComparisonStatsC InstantGSEngine::get_comparison_stats() const {
    return impl_->comp_stats;
}

bool InstantGSEngine::render_comparison_rgba8(
    const IGSCameraParams& cam,
    uint32_t split_mode,
    float split_ratio,
    float bg_r, float bg_g, float bg_b,
    uint8_t* out_rgba8)
{
#if defined(__APPLE__)
    if (!out_rgba8 || cam.width == 0u || cam.height == 0u) return false;
    if (split_mode == uint32_t(IGS_VIEW_FULL_LIVE) ||
        !impl_->comp_stats.has_snapshot ||
        impl_->buf_comp_gaussians == nil ||
        cam.height < 32u) {
        return render_view_rgba8(cam, bg_r, bg_g, bg_b, out_rgba8);
    }

    impl_->ensure_render_capacity(cam.width, cam.height, true);
    impl_->ensure_projection_sort_capacity(std::max(impl_->pool_watermark, impl_->comp_pool_watermark));

    const float clamped_ratio = std::clamp(split_ratio, 0.10f, 0.90f);
    const uint32_t split_y = std::clamp<uint32_t>(
        uint32_t(std::lround(float(cam.height) * clamped_ratio)),
        16u,
        cam.height - 16u);
    const bool is_stacked = (split_mode == uint32_t(IGS_VIEW_TOP_BOTTOM_SPLIT));
    const uint32_t stacked_flag = is_stacked ? 1u : 0u;

    IGSCameraParams top_cam = is_stacked ? make_subpane_camera(cam, cam.width, split_y) : cam;
    IGSCameraParams bot_cam = is_stacked ? make_subpane_camera(cam, cam.width, cam.height - split_y) : cam;

    // Single synchronized Metal command buffer & compute encoder for Top + Bottom + Divider!
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Top Half: Frozen Comparison Snapshot (or PLY A) -> buf_comp_rgba8
    impl_->encode_render_pool_rgba8(
        enc,
        impl_->buf_comp_gaussians, impl_->buf_comp_sh_quant, impl_->buf_comp_sh_scales,
        impl_->comp_pool_watermark, top_cam, bg_r, bg_g, bg_b, impl_->buf_comp_rgba8);

    // 2. Bottom Half: Live Training / Final Quality (or PLY B) -> buf_render_rgba8
    impl_->encode_render_pool_rgba8(
        enc,
        impl_->buf_gaussians, impl_->buf_sh_quant, impl_->buf_sh_scales,
        impl_->pool_watermark, bot_cam, bg_r, bg_g, bg_b, impl_->buf_render_rgba8);

    // 3. Synchronized GPU Split-Screen Composite + Crisp 2px Horizontal Divider Line
    uint32_t out_w = cam.width;
    uint32_t out_h = cam.height;
    [enc setComputePipelineState:impl_->pso_composite_split];
    [enc setBuffer:impl_->buf_comp_rgba8 offset:0 atIndex:0];
    [enc setBuffer:impl_->buf_render_rgba8 offset:0 atIndex:1];
    [enc setBuffer:impl_->buf_split_rgba8 offset:0 atIndex:2];
    [enc setBytes:&out_w length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&out_h length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&split_y length:sizeof(uint32_t) atIndex:5];
    [enc setBytes:&stacked_flag length:sizeof(uint32_t) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((out_w + 15u) / 16u, (out_h + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::memcpy(out_rgba8, impl_->buf_split_rgba8.contents, size_t(out_w) * out_h * 4u);
    return true;
#else
    (void)cam; (void)split_mode; (void)split_ratio;
    (void)bg_r; (void)bg_g; (void)bg_b; (void)out_rgba8;
    return false;
#endif
}

bool InstantGSEngine::render_holdout_rgba8(
    uint32_t eval_ordinal,
    std::vector<uint8_t>& out_rgba8,
    IGSCameraParams& out_cam,
    bool compare_split)
{
    const auto& eval_list = impl_->dataset.eval_indices.empty()
        ? impl_->dataset.train_indices
        : impl_->dataset.eval_indices;
    if (eval_ordinal >= eval_list.size()) {
        impl_->last_err = "Held-out render index is out of range";
        return false;
    }
    const auto& frame = impl_->dataset.frames[eval_list[eval_ordinal]];
    out_cam = frame.pyramid_cams[2];
    out_rgba8.resize(size_t(out_cam.width) * out_cam.height * 4u);
    if (compare_split && impl_->comp_stats.has_snapshot) {
        return render_comparison_rgba8(
            out_cam, uint32_t(IGS_VIEW_TOP_BOTTOM_SPLIT), 0.5f,
            0.0f, 0.0f, 0.0f, out_rgba8.data());
    }
    return render_view_rgba8(out_cam, 0.0f, 0.0f, 0.0f, out_rgba8.data());
}

bool InstantGSEngine::evaluate_holdout(float& out_psnr, float& out_ssim) {
#if defined(__APPLE__)
    if (!impl_->evaluate_pool_holdout(
            impl_->buf_gaussians, impl_->buf_sh_quant, impl_->buf_sh_scales,
            impl_->pool_watermark, out_psnr, out_ssim)) {
        return false;
    }
    impl_->last_eval_psnr = out_psnr;
    impl_->last_eval_ssim = out_ssim;
    return true;
#else
    (void)out_psnr; (void)out_ssim;
    return false;
#endif
}

bool InstantGSEngine::run_ab_benchmark_json(
    const std::string& json_output_path,
    uint32_t warmup_steps,
    uint32_t bench_steps)
{
#if defined(__APPLE__)
    if (impl_->dataset.train_indices.empty() || impl_->pool_watermark == 0u) {
        impl_->last_err = "Load a scene before running --bench-ab";
        return false;
    }

    // Snapshot initial pool buffers so all 3 backends run from the EXACT same state & RNG seed!
    std::vector<uint8_t> snap_g(impl_->buf_gaussians.length);
    std::vector<uint8_t> snap_q(impl_->buf_sh_quant.length);
    std::vector<uint8_t> snap_s(impl_->buf_sh_scales.length);
    std::vector<uint8_t> snap_adam(impl_->buf_adam_slots.length);
    std::vector<uint8_t> snap_dens(impl_->buf_densify_stats.length);

    std::memcpy(snap_g.data(),    impl_->buf_gaussians.contents,     snap_g.size());
    std::memcpy(snap_q.data(),    impl_->buf_sh_quant.contents,      snap_q.size());
    std::memcpy(snap_s.data(),    impl_->buf_sh_scales.contents,     snap_s.size());
    std::memcpy(snap_adam.data(), impl_->buf_adam_slots.contents,    snap_adam.size());
    std::memcpy(snap_dens.data(), impl_->buf_densify_stats.contents, snap_dens.size());
    const uint32_t init_wm = impl_->pool_watermark;

    const std::array<IGSBackwardBackend, 3> backends = {
        IGS_BACKEND_SIMDGROUP_MATRIX,
        IGS_BACKEND_SIMD_BUTTERFLY,
        IGS_BACKEND_NAIVE_ATOMIC
    };

    std::vector<BenchKernelMetrics> results;
    IGSBackwardBackend saved_backend = impl_->cfg.backend;
    uint32_t saved_total_iters = impl_->cfg.total_iterations;
    impl_->cfg.total_iterations = std::max(1500u, warmup_steps + bench_steps + 100u);

    for (IGSBackwardBackend b : backends) {
        std::memcpy(impl_->buf_gaussians.contents,     snap_g.data(),    snap_g.size());
        std::memcpy(impl_->buf_sh_quant.contents,      snap_q.data(),    snap_q.size());
        std::memcpy(impl_->buf_sh_scales.contents,     snap_s.data(),    snap_s.size());
        std::memcpy(impl_->buf_adam_slots.contents,    snap_adam.data(), snap_adam.size());
        std::memcpy(impl_->buf_densify_stats.contents, snap_dens.data(), snap_dens.size());
        std::memset(impl_->buf_grad2d.contents,        0,                impl_->buf_grad2d.length);
        std::memset(impl_->buf_d_color_abs.contents,   0,                impl_->buf_d_color_abs.length);

        impl_->pool_watermark = init_wm;
        impl_->current_iter   = 0u;
        impl_->cur_pyr_level  = 2u;
        impl_->last_opacity_flush_iter = 0u;
        impl_->mid_flush1_done = false;
        impl_->mid_flush2_done = false;
        impl_->rng.seed(42u);
        impl_->epoch_deck.clear();
        impl_->epoch_cursor   = 0u;
        impl_->reset_active_tile_state(2u);
        impl_->cfg.backend    = b;

        // Warmup at true full resolution (pyr 2) active-tile steady state
        for (uint32_t s = 0; s < warmup_steps; ++s) {
            uint32_t next_it = ++impl_->current_iter;
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_one_training_step(enc, next_it);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Timed hardware GPU timestamps across bench_steps at full resolution (pyr 2)
        double gpu_ms_total = 0.0;
        float zero_f = 0.0f;
        std::memcpy(impl_->buf_loss_accum.contents, &zero_f, sizeof(float));

        for (uint32_t s = 0; s < bench_steps; ++s) {
            uint32_t next_it = ++impl_->current_iter;
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_one_training_step(enc, next_it);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt_sec = double(cb.GPUEndTime - cb.GPUStartTime);
            gpu_ms_total += std::max(0.0, dt_sec * 1000.0);
        }

        float loss_sum = 0.0f;
        std::memcpy(&loss_sum, impl_->buf_loss_accum.contents, sizeof(float));
        float psnr = 0.0f, ssim = 0.0f;
        evaluate_holdout(psnr, ssim);

        BenchKernelMetrics m{};
        m.backend_name   = backend_to_label(b);
        m.steps_measured = bench_steps;
        m.total_gpu_ms   = gpu_ms_total;
        m.mean_step_ms   = gpu_ms_total / double(std::max(1u, bench_steps));
        m.final_loss     = double(loss_sum / float(std::max(1u, bench_steps)));
        m.eval_psnr      = double(psnr);
        results.push_back(m);
    }

    impl_->cfg.backend = saved_backend;
    impl_->cfg.total_iterations = saved_total_iters;

    std::ofstream ofs(json_output_path);
    if (!ofs) {
        impl_->last_err = "Unable to write JSON benchmark report: " + json_output_path;
        return false;
    }

    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"device\": \"" << device_name() << "\",\n"
        << "  \"initial_gaussians\": " << init_wm << ",\n"
        << "  \"warmup_steps\": " << warmup_steps << ",\n"
        << "  \"bench_steps\": " << bench_steps << ",\n"
        << "  \"active_tiles_ratio\": " << impl_->cfg.active_tiles_ratio << ",\n"
        << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {\n"
            << "      \"backend\": \"" << r.backend_name << "\",\n"
            << "      \"steps_measured\": " << r.steps_measured << ",\n"
            << "      \"total_gpu_ms\": " << r.total_gpu_ms << ",\n"
            << "      \"mean_step_ms\": " << r.mean_step_ms << ",\n"
            << "      \"mean_loss\": " << r.final_loss << ",\n"
            << "      \"eval_psnr_db\": " << r.eval_psnr << "\n"
            << "    }" << ((i + 1 < results.size()) ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
#else
    (void)json_output_path; (void)warmup_steps; (void)bench_steps;
    return false;
#endif
}

bool InstantGSEngine::export_ply(const std::string& path) {
#if defined(__APPLE__)
    return export_gaussians_to_ply(
        path,
        static_cast<const IGSGaussian3D*>(impl_->buf_gaussians.contents),
        static_cast<const IGSSHQuantCoeffs*>(impl_->buf_sh_quant.contents),
        static_cast<const IGSSHScaleBlock*>(impl_->buf_sh_scales.contents),
        impl_->pool_watermark,
        &impl_->last_err);
#else
    (void)path;
    return false;
#endif
}

bool InstantGSEngine::export_splat(const std::string& path) {
#if defined(__APPLE__)
    return export_gaussians_to_splat(
        path,
        static_cast<const IGSGaussian3D*>(impl_->buf_gaussians.contents),
        impl_->pool_watermark,
        &impl_->last_err);
#else
    (void)path;
    return false;
#endif
}

void InstantGSEngine::set_backend(IGSBackwardBackend b) { impl_->cfg.backend = b; }
void InstantGSEngine::set_loss_mode(IGSLossMode m) { impl_->cfg.loss_mode = m; }
void InstantGSEngine::set_active_tiles_ratio(float ratio) {
    impl_->cfg.active_tiles_ratio = std::clamp(ratio, 0.05f, 1.0f);
}

IGSEngineStatsC InstantGSEngine::get_stats() const {
    IGSEngineStatsC s{};
    s.current_iteration = impl_->current_iter;
    s.total_iterations  = impl_->cfg.total_iterations;
    s.active_gaussians  = impl_->active_splats;
    s.pool_watermark    = impl_->pool_watermark;
    s.train_views       = uint32_t(impl_->dataset.train_indices.size());
    s.eval_views        = uint32_t(impl_->dataset.eval_indices.size());
    s.pyramid_level     = impl_->cur_pyr_level;
    s.backend           = uint32_t(impl_->cfg.backend);
    s.last_loss         = impl_->last_loss;
    s.elapsed_train_sec = impl_->elapsed_sec;
    s.ms_per_step       = (impl_->current_iter > 0u)
        ? (impl_->elapsed_sec * 1000.0f / float(impl_->current_iter))
        : 0.0f;
    s.last_eval_psnr    = impl_->last_eval_psnr;
    s.last_eval_ssim    = impl_->last_eval_ssim;
    s.scene_center_x    = impl_->dataset.scene_center[0];
    s.scene_center_y    = impl_->dataset.scene_center[1];
    s.scene_center_z    = impl_->dataset.scene_center[2];
    s.scene_extent      = impl_->dataset.scene_extent;
    return s;
}

bool InstantGSEngine::get_default_camera(IGSCameraParams& out_cam) const {
    if (!impl_->dataset.frames.empty()) {
        out_cam = impl_->dataset.frames[0].pyramid_cams[2];
        return true;
    }
    if (impl_->pool_watermark > 0u || impl_->comp_pool_watermark > 0u) {
        out_cam = IGSCameraParams{};
        out_cam.r00 = 1.0f; out_cam.r11 = 1.0f; out_cam.r22 = 1.0f;
        out_cam.cam_x = impl_->dataset.scene_center[0];
        out_cam.cam_y = impl_->dataset.scene_center[1];
        out_cam.cam_z = impl_->dataset.scene_center[2] - impl_->dataset.scene_extent;
        out_cam.tx = -out_cam.cam_x;
        out_cam.ty = -out_cam.cam_y;
        out_cam.tz = -out_cam.cam_z;
        out_cam.width = 1280u; out_cam.height = 720u;
        out_cam.fx = 1000.0f; out_cam.fy = 1000.0f;
        out_cam.cx = 639.5f;  out_cam.cy = 359.5f;
        out_cam.tan_fovx = 0.64f; out_cam.tan_fovy = 0.36f;
        out_cam.z_near = 0.3f; out_cam.z_far = 2000.0f;
        out_cam.tiles_x = 80u; out_cam.tiles_y = 45u;
        return true;
    }
    return false;
}

} // namespace igs

// =============================================================================
// Extern "C" Bridge Implementation for macOS & iOS SwiftUI Apps
// =============================================================================
struct IGSEngineOpaque {
    igs::InstantGSEngine cpp;
};

extern "C" {

IGSEngineConfigC igs_default_config(void) {
    IGSEngineConfigC c{};
    c.max_gaussians      = 500000u;
    c.total_iterations   = 1500u;
    c.batch_steps        = 20u;
    c.backend            = uint32_t(IGS_BACKEND_SIMD_BUTTERFLY);
    c.loss_mode          = 0u;
    c.bg_mode            = 0u;
    c.active_tiles_ratio = 0.70f;
    c.max_image_dim      = 1600;
    c.eval_split         = false;
    c.sobel_edge_seeding = true;
    return c;
}

IGSEngineHandle igs_engine_create(const IGSEngineConfigC* cfg_c, const char* metallib_path) {
    igs::EngineConfig cfg{};
    if (cfg_c) {
        cfg.max_gaussians      = cfg_c->max_gaussians;
        cfg.total_iterations   = cfg_c->total_iterations;
        cfg.batch_steps        = cfg_c->batch_steps;
        cfg.backend            = static_cast<IGSBackwardBackend>(cfg_c->backend);
        cfg.loss_mode          = static_cast<IGSLossMode>(cfg_c->loss_mode);
        cfg.bg_mode            = static_cast<IGSBackgroundMode>(cfg_c->bg_mode);
        cfg.active_tiles_ratio = cfg_c->active_tiles_ratio;
        cfg.max_image_dim      = cfg_c->max_image_dim;
        cfg.eval_split         = cfg_c->eval_split;
        cfg.sobel_edge_seeding = cfg_c->sobel_edge_seeding;
    }
    auto* box = new IGSEngineOpaque();
    if (!box->cpp.initialize(cfg, metallib_path ? std::string(metallib_path) : std::string())) {
        delete box;
        return nullptr;
    }
    return box;
}

void igs_engine_destroy(IGSEngineHandle handle) {
    delete handle;
}

bool igs_engine_load_colmap(IGSEngineHandle handle, const char* scene_dir) {
    if (!handle || !scene_dir) return false;
    return handle->cpp.load_colmap_scene(scene_dir);
}

bool igs_engine_load_ply(IGSEngineHandle handle, const char* ply_path) {
    if (!handle || !ply_path) return false;
    return handle->cpp.load_ply_file(ply_path);
}

void igs_engine_clear_capture(IGSEngineHandle handle) {
    if (handle) handle->cpp.clear_capture();
}

bool igs_engine_add_captured_frame_rgba8(
    IGSEngineHandle handle,
    const uint8_t* rgba8_pixels,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const IGSCameraC* camera)
{
    if (!handle || !rgba8_pixels || !camera) return false;
    IGSCameraParams cam{};
    static_assert(sizeof(IGSCameraC) == sizeof(IGSCameraParams), "Camera ABI size mismatch");
    std::memcpy(&cam, camera, sizeof(IGSCameraParams));
    return handle->cpp.add_captured_frame_rgba8(rgba8_pixels, width, height, bytes_per_row, cam);
}

bool igs_engine_seed_points(
    IGSEngineHandle handle,
    const IGSSeedPointC* points,
    uint32_t num_points)
{
    if (!handle || !points || num_points == 0u) return false;
    std::vector<igs::ColmapPoint3D> pts(num_points);
    for (uint32_t i = 0; i < num_points; ++i) {
        pts[i].x = points[i].x; pts[i].y = points[i].y; pts[i].z = points[i].z;
        pts[i].r = points[i].r; pts[i].g = points[i].g; pts[i].b = points[i].b;
        pts[i].init_log_scale = points[i].log_scale;
    }
    return handle->cpp.seed_initial_points(pts);
}

bool igs_engine_finalize_capture(IGSEngineHandle handle) {
    if (!handle) return false;
    return handle->cpp.finalize_capture();
}

bool igs_engine_train_steps(IGSEngineHandle handle, uint32_t num_steps) {
    if (!handle) return false;
    return handle->cpp.train_steps(num_steps);
}

void igs_engine_set_backend(IGSEngineHandle handle, uint32_t backend) {
    if (handle) handle->cpp.set_backend(static_cast<IGSBackwardBackend>(backend));
}

void igs_engine_set_loss_mode(IGSEngineHandle handle, uint32_t loss_mode) {
    if (handle) handle->cpp.set_loss_mode(static_cast<IGSLossMode>(loss_mode));
}

void igs_engine_set_active_tiles_ratio(IGSEngineHandle handle, float ratio) {
    if (handle) handle->cpp.set_active_tiles_ratio(ratio);
}

bool igs_engine_render_rgba8(
    IGSEngineHandle handle,
    const IGSCameraC* camera,
    float bg_r, float bg_g, float bg_b,
    uint8_t* out_rgba8)
{
    if (!handle || !camera || !out_rgba8) return false;
    IGSCameraParams cam{};
    std::memcpy(&cam, camera, sizeof(IGSCameraParams));
    return handle->cpp.render_view_rgba8(cam, bg_r, bg_g, bg_b, out_rgba8);
}

bool igs_engine_save_comparison_snapshot(IGSEngineHandle handle, const char* label) {
    if (!handle) return false;
    return handle->cpp.save_comparison_snapshot(label ? std::string(label) : std::string("Snapshot"));
}

bool igs_engine_load_comparison_ply(IGSEngineHandle handle, const char* ply_path, const char* label) {
    if (!handle || !ply_path) return false;
    return handle->cpp.load_comparison_ply(ply_path, label ? std::string(label) : std::string());
}

void igs_engine_clear_comparison_snapshot(IGSEngineHandle handle) {
    if (handle) handle->cpp.clear_comparison_snapshot();
}

void igs_engine_set_split_snapshot_step(IGSEngineHandle handle, uint32_t step) {
    if (handle) handle->cpp.set_split_snapshot_step(step);
}

void igs_engine_get_comparison_stats(IGSEngineHandle handle, IGSComparisonStatsC* out_stats) {
    if (handle && out_stats) *out_stats = handle->cpp.get_comparison_stats();
}

bool igs_engine_render_comparison_rgba8(
    IGSEngineHandle handle,
    const IGSCameraC* camera,
    uint32_t split_mode,
    float split_ratio,
    float bg_r, float bg_g, float bg_b,
    uint8_t* out_rgba8)
{
    if (!handle || !camera || !out_rgba8) return false;
    IGSCameraParams cam{};
    std::memcpy(&cam, camera, sizeof(IGSCameraParams));
    return handle->cpp.render_comparison_rgba8(cam, split_mode, split_ratio, bg_r, bg_g, bg_b, out_rgba8);
}

bool igs_engine_evaluate_holdout(IGSEngineHandle handle, float* out_psnr, float* out_ssim) {
    if (!handle) return false;
    float p = 0.0f, s = 0.0f;
    bool ok = handle->cpp.evaluate_holdout(p, s);
    if (out_psnr) *out_psnr = p;
    if (out_ssim) *out_ssim = s;
    return ok;
}

bool igs_engine_export_ply(IGSEngineHandle handle, const char* ply_path) {
    if (!handle || !ply_path) return false;
    return handle->cpp.export_ply(ply_path);
}

bool igs_engine_export_splat(IGSEngineHandle handle, const char* splat_path) {
    if (!handle || !splat_path) return false;
    return handle->cpp.export_splat(splat_path);
}

void igs_engine_get_stats(IGSEngineHandle handle, IGSEngineStatsC* out_stats) {
    if (handle && out_stats) *out_stats = handle->cpp.get_stats();
}

bool igs_engine_get_default_camera(IGSEngineHandle handle, IGSCameraC* out_camera) {
    if (!handle || !out_camera) return false;
    IGSCameraParams cam{};
    if (!handle->cpp.get_default_camera(cam)) return false;
    std::memcpy(out_camera, &cam, sizeof(IGSCameraC));
    return true;
}

const char* igs_engine_last_error(IGSEngineHandle handle) {
    if (!handle) return "Null engine handle";
    return handle->cpp.last_error().c_str();
}

} // extern "C"
