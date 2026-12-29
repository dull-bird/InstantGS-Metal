// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "CommonTypes.h"
#include <metal_stdlib>
using namespace metal;

// 16x16 tile front-to-back alpha blending (256 threads per threadgroup).
// Uses a 64-splat threadgroup cache (64 * 48B = 3,072 bytes << 32 KB) so all 256
// pixels share coalesced global loads while accumulating FP32 color & transmittance.
kernel void kRasterizeForward16x16(
    device const IGSProjectedGaussian* projected        [[buffer(0)]],
    device const uint32_t*             sorted_ids       [[buffer(1)]],
    device const IGSTileRange*         tile_ranges      [[buffer(2)]],
    constant IGSCameraParams&          cam              [[buffer(3)]],
    constant IGSTrainStepParams&       params           [[buffer(4)]],
    device float*                      out_rgb          [[buffer(5)]], // [H * W * 3] FP32
    device float*                      out_final_T      [[buffer(6)]], // [H * W] FP32
    device uint32_t*                   out_ncontrib     [[buffer(7)]], // [H * W] uint32
    device uchar4*                     out_rgba8        [[buffer(8)]], // Optional [H * W] display buffer
    device const uint32_t*             active_tile_list [[buffer(9)]], // Optional [active_tiles] indirect list
    uint2                              tg_pos           [[threadgroup_position_in_grid]],
    uint2                              local_xy         [[thread_position_in_threadgroup]],
    uint32_t                           tid              [[thread_index_in_threadgroup]],
    uint32_t                           sg_id            [[simdgroup_index_in_threadgroup]],
    uint32_t                           lane             [[thread_index_in_simdgroup]])
{
    uint32_t tile_x = tg_pos.x;
    uint32_t tile_y = tg_pos.y;
    uint32_t tile_id = 0u;
    if (active_tile_list != nullptr) {
        tile_id = active_tile_list[tg_pos.x];
        if (tile_id >= cam.tiles_x * cam.tiles_y) return;
        tile_x = tile_id % cam.tiles_x;
        tile_y = tile_id / cam.tiles_x;
    } else {
        if (tile_x >= cam.tiles_x || tile_y >= cam.tiles_y) return;
        tile_id = tile_y * cam.tiles_x + tile_x;
    }

    uint32_t px = tile_x * IGS_TILE_SIZE + local_xy.x;
    uint32_t py = tile_y * IGS_TILE_SIZE + local_xy.y;
    bool inside = (px < cam.width && py < cam.height);
    float2 pix_f = float2(float(px), float(py));

    IGSTileRange range = tile_ranges[tile_id];

    float  T = 1.0f;
    float3 accum_rgb = float3(0.0f);
    uint32_t last_contrib = range.start;
    bool done = !inside;

    // 64 * 48B = 3,072 bytes threadgroup SRAM + 32B active-lane flags
    threadgroup IGSProjectedGaussian tg_splats[64];
    threadgroup uint32_t             tg_sg_active[8];

    for (uint32_t batch_base = range.start; batch_base < range.end; batch_base += 64u) {
        uint32_t sg_mask = uint32_t(simd_vote::vote_t(simd_ballot(!done)));
        if (lane == 0u) {
            tg_sg_active[sg_id] = sg_mask;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tg_sg_active[0] | tg_sg_active[1] | tg_sg_active[2] | tg_sg_active[3] |
             tg_sg_active[4] | tg_sg_active[5] | tg_sg_active[6] | tg_sg_active[7]) == 0u) {
            break;
        }
        uint32_t load_idx = batch_base + tid;
        if (tid < 64u && load_idx < range.end) {
            tg_splats[tid] = projected[sorted_ids[load_idx]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t batch_cnt = min(64u, range.end - batch_base);
        if (!done) {
            for (uint32_t i = 0u; i < batch_cnt; ++i) {
                IGSProjectedGaussian s = tg_splats[i];
                float dx = pix_f.x - s.mean_x;
                float dy = pix_f.y - s.mean_y;
                float power = -0.5f * (s.conic_a * dx * dx + 2.0f * s.conic_b * dx * dy + s.conic_c * dy * dy);
                if (power > 0.0f || power < IGS_MIN_POWER_CUTOFF) continue;

                float alpha = min(IGS_MAX_ALPHA, s.opacity * exp2(max(power, -12.0f) * IGS_LOG2_E));
                if (alpha < IGS_MIN_ALPHA) continue;

                float next_T = T * (1.0f - alpha);
                if (next_T < IGS_STOP_TRANSMITTANCE) {
                    done = true;
                    break;
                }

                float w = T * alpha;
                accum_rgb += w * float3(s.color_r, s.color_g, s.color_b);
                T = next_T;
                last_contrib = batch_base + i + 1u;
            }
        }
    }

    if (inside) {
        float3 bg = float3(params.bg_r, params.bg_g, params.bg_b);
        float3 final_color = accum_rgb + T * bg;
        uint32_t pidx = py * cam.width + px;

        out_rgb[pidx * 3u + 0u] = final_color.x;
        out_rgb[pidx * 3u + 1u] = final_color.y;
        out_rgb[pidx * 3u + 2u] = final_color.z;

        if (out_final_T != nullptr) {
            out_final_T[pidx] = T;
        }
        if (out_ncontrib != nullptr) {
            out_ncontrib[pidx] = last_contrib;
        }
        if (out_rgba8 != nullptr) {
            float3 clamped = clamp(final_color, float3(0.0f), float3(1.0f));
            out_rgba8[pidx] = uchar4(
                uchar(clamped.x * 255.0f + 0.5f),
                uchar(clamped.y * 255.0f + 0.5f),
                uchar(clamped.z * 255.0f + 0.5f),
                255u);
        }
    }
}

// Single-pass 120Hz ProMotion Top/Bottom Split-Screen & Peek-Top Compositor
// Combines Top (Frozen Snapshot / PLY A) and Bottom (Live / Final / PLY B) with a
// crisp 2px high-contrast horizontal divider line at offset-0 bound RGBA8 buffers.
kernel void kCompositeSplitScreenRGBA8(
    device const uchar4* top_rgba     [[buffer(0)]],
    device const uchar4* bottom_rgba  [[buffer(1)]],
    device uchar4*       out_rgba     [[buffer(2)]],
    constant uint32_t&   width        [[buffer(3)]],
    constant uint32_t&   height       [[buffer(4)]],
    constant uint32_t&   split_y      [[buffer(5)]],
    constant uint32_t&   stacked_mode [[buffer(6)]],
    uint2                xy           [[thread_position_in_grid]])
{
    if (xy.x >= width || xy.y >= height) return;
    uint32_t out_idx = xy.y * width + xy.x;

    // Crisp 2px cyan-white divider line with 1px dark contrast halo
    if (xy.y == split_y || (split_y > 0u && xy.y == split_y - 1u)) {
        out_rgba[out_idx] = uchar4(96u, 225u, 255u, 255u);
        return;
    }
    if ((split_y > 1u && xy.y == split_y - 2u) || (xy.y == split_y + 1u)) {
        uchar4 base = (xy.y < split_y)
            ? top_rgba[xy.y * width + xy.x]
            : bottom_rgba[((stacked_mode != 0u) ? (xy.y - split_y) : xy.y) * width + xy.x];
        out_rgba[out_idx] = uchar4(
            uchar(uint32_t(base.x) >> 1u),
            uchar(uint32_t(base.y) >> 1u),
            uchar(uint32_t(base.z) >> 1u),
            255u);
        return;
    }

    if (xy.y < split_y) {
        out_rgba[out_idx] = top_rgba[xy.y * width + xy.x];
    } else {
        uint32_t by = (stacked_mode != 0u) ? (xy.y - split_y) : xy.y;
        out_rgba[out_idx] = bottom_rgba[by * width + xy.x];
    }
}
