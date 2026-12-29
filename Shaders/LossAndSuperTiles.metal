// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "CommonTypes.h"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Normalized 11-tap 1D Gaussian kernel (sigma = 1.5) for analytical D-SSIM
constant float kSSIM11[11] = {
    0.0010283801f, 0.0075973240f, 0.0360007730f, 0.1093606874f, 0.2130055377f,
    0.2660146000f,
    0.2130055377f, 0.1093606874f, 0.0360007730f, 0.0075973240f, 0.0010283801f
};

// -----------------------------------------------------------------------------
// Threadgroup-Fused Photometric + 2-Pass Separable (11 + 11) D-SSIM + Laplacian Loss
// Uses a 36x36 threadgroup halo (16x16 tile + 10-pixel apron = 36*36 = 1296 floats)
// reusing 3 scratch planes = 3 * 1296 * 4B = 15,552 bytes (15.2 KB < 16 KB -> 2 TGs/core!)
// to evaluate BOTH 2-pass separable (36x26 -> 26x26) forward D-SSIM AND its exact
// 2-pass separable (26x26 -> 16x26 -> 16x16) clamped-border adjoint convolution in SRAM
// (22 taps vs 121 taps = 5.5x fewer ALU operations!).
// -----------------------------------------------------------------------------
kernel void kFusedLossAndSuperTiles(
    device const float*          rendered_rgb     [[buffer(0)]], // [H * W * 3]
    device const float*          target_rgb       [[buffer(1)]], // [H * W * 3]
    constant IGSCameraParams&    cam              [[buffer(2)]],
    constant IGSTrainStepParams& params           [[buffer(3)]],
    device float*                out_dL_dpixel    [[buffer(4)]], // [H * W * 3]
    device atomic_float*         out_total_loss   [[buffer(5)]], // [1]
    device atomic_float*         super_tile_cur   [[buffer(6)]], // [st_y * st_x]
    device const uint32_t*       active_tile_list [[buffer(7)]], // Optional [active_tiles] indirect list
    device const uint32_t*       active_tile_bits [[buffer(8)]], // Optional [(num_tiles + 31)/32] active mask
    uint2                        tg_pos           [[threadgroup_position_in_grid]],
    uint2                        local_xy         [[thread_position_in_threadgroup]],
    uint32_t                     tid              [[thread_index_in_threadgroup]],
    uint32_t                     sg_id            [[simdgroup_index_in_threadgroup]],
    uint32_t                     lane             [[thread_index_in_simdgroup]])
{
    uint32_t tile_x = tg_pos.x;
    uint32_t tile_y = tg_pos.y;
    if (active_tile_list != nullptr) {
        uint32_t tile_id = active_tile_list[tg_pos.x];
        if (tile_id >= cam.tiles_x * cam.tiles_y) return;
        tile_x = tile_id % cam.tiles_x;
        tile_y = tile_id / cam.tiles_x;
    } else {
        if (tile_x >= cam.tiles_x || tile_y >= cam.tiles_y) return;
    }

    const int32_t base_x = int32_t(tile_x * IGS_TILE_SIZE);
    const int32_t base_y = int32_t(tile_y * IGS_TILE_SIZE);
    const int32_t px_i   = base_x + int32_t(local_xy.x);
    const int32_t py_i   = base_y + int32_t(local_xy.y);
    const bool inside    = (px_i < int32_t(cam.width) && py_i < int32_t(cam.height));

    // Coupled-Neumann active 32x32 super-tile bounding box: prevents any halo tap from
    // sampling un-rendered inactive 16x16 tiles during sparse active-tile training.
    const int32_t st_x0 = int32_t(tile_x & ~1u) * int32_t(IGS_TILE_SIZE);
    const int32_t st_y0 = int32_t(tile_y & ~1u) * int32_t(IGS_TILE_SIZE);
    const int32_t st_x1 = min(int32_t(cam.width)  - 1, st_x0 + 31);
    const int32_t st_y1 = min(int32_t(cam.height) - 1, st_y0 + 31);
    const bool clamp_inactive_halo = (params.active_tiles_ratio < 0.999f) && (active_tile_bits != nullptr);

    const float inv_n   = 1.0f / float(3u * cam.width * cam.height);
    const float w_l1    = params.loss_l1_weight;
    const float w_dssim = params.loss_dssim_weight;
    const float w_l2    = params.loss_l2_weight;
    const float w_edge  = params.loss_edge_weight;

    // 3 reusable 36x36 float planes = 15,552 bytes + 8-float sg_loss = 15,584 B (< 16 KB)
    threadgroup float tg_p0[36 * 36];
    threadgroup float tg_p1[36 * 36];
    threadgroup float tg_p2[36 * 36];
    threadgroup float tg_sg_loss[8];

    float3 grad_accum = float3(0.0f);
    float  pixel_loss = 0.0f;

    // Process RGB channels one by one in SRAM halo
    for (uint32_t ch = 0u; ch < 3u; ++ch) {
        // 1. Load 36x36 clamped apron [-10 .. +25] around tile into tg_p0 (X) and tg_p1 (Y)
        for (uint32_t idx = tid; idx < 36u * 36u; idx += 256u) {
            int32_t hx = int32_t(idx % 36u) - 10;
            int32_t hy = int32_t(idx / 36u) - 10;
            int32_t gx = clamp(base_x + hx, 0, int32_t(cam.width) - 1);
            int32_t gy = clamp(base_y + hy, 0, int32_t(cam.height) - 1);
            if (clamp_inactive_halo) {
                uint32_t sample_tid = (uint32_t(gy) >> 4u) * cam.tiles_x + (uint32_t(gx) >> 4u);
                if (!igs_is_tile_active(active_tile_bits, sample_tid, true)) {
                    gx = clamp(gx, st_x0, st_x1);
                    gy = clamp(gy, st_y0, st_y1);
                }
            }
            uint32_t g_off = (uint32_t(gy) * cam.width + uint32_t(gx)) * 3u + ch;
            tg_p0[idx] = rendered_rgb[g_off];
            tg_p1[idx] = target_rgb[g_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float x_center = tg_p0[(local_xy.y + 10u) * 36u + (local_xy.x + 10u)];
        float y_center = tg_p1[(local_xy.y + 10u) * 36u + (local_xy.x + 10u)];
        float g_ch = 0.0f;

        if (inside) {
            float diff = x_center - y_center;
            float abs_s = sqrt(diff * diff + 1e-12f);
            pixel_loss += inv_n * (w_l1 * abs_s + 0.5f * w_l2 * diff * diff);
            g_ch += inv_n * (w_l1 * (diff / abs_s) + w_l2 * diff);
        }

        // Optional 3x3 Laplacian high-frequency Charbonnier edge loss
        if (w_edge > 0.0f) {
            for (uint32_t idx = tid; idx < 18u * 18u; idx += 256u) {
                int32_t lx = int32_t(idx % 18u) - 1;
                int32_t ly = int32_t(idx / 18u) - 1;
                int32_t qx = base_x + lx;
                int32_t qy = base_y + ly;
                if (qx >= 0 && qx < int32_t(cam.width) && qy >= 0 && qy < int32_t(cam.height)) {
                    uint32_t hc = uint32_t(ly + 10) * 36u + uint32_t(lx + 10);
                    float lap_x = 4.0f * tg_p0[hc] - tg_p0[hc - 1u] - tg_p0[hc + 1u] - tg_p0[hc - 36u] - tg_p0[hc + 36u];
                    float lap_y = 4.0f * tg_p1[hc] - tg_p1[hc - 1u] - tg_p1[hc + 1u] - tg_p1[hc - 36u] - tg_p1[hc + 36u];
                    float d_lap = lap_x - lap_y;
                    float c_val = sqrt(d_lap * d_lap + 1e-6f);
                    tg_p2[idx] = w_edge * inv_n * (d_lap / c_val);
                } else {
                    tg_p2[idx] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (inside) {
                uint32_t hc = (local_xy.y + 10u) * 36u + (local_xy.x + 10u);
                float lap_x = 4.0f * tg_p0[hc] - tg_p0[hc - 1u] - tg_p0[hc + 1u] - tg_p0[hc - 36u] - tg_p0[hc + 36u];
                float lap_y = 4.0f * tg_p1[hc] - tg_p1[hc - 1u] - tg_p1[hc + 1u] - tg_p1[hc - 36u] - tg_p1[hc + 36u];
                float d_lap = lap_x - lap_y;
                pixel_loss += w_edge * inv_n * sqrt(d_lap * d_lap + 1e-6f);

                int32_t lx = int32_t(local_xy.x);
                int32_t ly = int32_t(local_xy.y);
                float rc  = tg_p2[uint32_t(ly + 1) * 18u + uint32_t(lx + 1)];
                float rl  = tg_p2[uint32_t(ly + 1) * 18u + uint32_t(lx)];
                float rr  = tg_p2[uint32_t(ly + 1) * 18u + uint32_t(lx + 2)];
                float ru  = tg_p2[uint32_t(ly)     * 18u + uint32_t(lx + 1)];
                float rdn = tg_p2[uint32_t(ly + 2) * 18u + uint32_t(lx + 1)];

                float self_w = 4.0f;
                if (px_i == 0) self_w -= 1.0f;
                if (px_i + 1 == int32_t(cam.width))  self_w -= 1.0f;
                if (py_i == 0) self_w -= 1.0f;
                if (py_i + 1 == int32_t(cam.height)) self_w -= 1.0f;
                g_ch += self_w * rc - rl - rr - ru - rdn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Separable 11+11 D-SSIM (36x36 -> 36x26 horizontal -> 26x26 vertical) + Separable Adjoint
        if (w_dssim > 0.0f) {
            const float C1 = 0.0001f;
            const float C2 = 0.0009f;
            const float scale_dssim = -0.5f * w_dssim * inv_n;

            float mx_loc[3]   = {0.0f, 0.0f, 0.0f};
            float mxx_loc[3]  = {0.0f, 0.0f, 0.0f};
            float mxy_loc[3]  = {0.0f, 0.0f, 0.0f};
            float a0_local[3] = {0.0f, 0.0f, 0.0f};
            float axx_local[3]= {0.0f, 0.0f, 0.0f};
            float axy_local[3]= {0.0f, 0.0f, 0.0f};
            float ssim_loc[3] = {1.0f, 1.0f, 1.0f};

            // Pass A: Separable 11+11 cross-moment m_xy (while both tg_p0=X and tg_p1=Y are intact)
            for (uint32_t idx = tid; idx < 36u * 26u; idx += 256u) {
                uint32_t hy_idx  = idx / 26u;
                uint32_t qx_idx  = idx % 26u;
                uint32_t row_off = hy_idx * 36u + qx_idx;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 11u; ++k) {
                    uint32_t h = row_off + k;
                    acc += kSSIM11[k] * (tg_p0[h] * tg_p1[h]);
                }
                tg_p2[idx] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t pass_i = 0u; pass_i < 3u; ++pass_i) {
                uint32_t q_idx = pass_i * 256u + tid;
                if (q_idx < 676u) {
                    uint32_t qx_idx = q_idx % 26u;
                    uint32_t qy_idx = q_idx / 26u;
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < 11u; ++k) {
                        acc += kSSIM11[k] * tg_p2[(qy_idx + k) * 26u + qx_idx];
                    }
                    mxy_loc[pass_i] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass B: Separable 11+11 mean mu_x
            for (uint32_t idx = tid; idx < 36u * 26u; idx += 256u) {
                uint32_t hy_idx  = idx / 26u;
                uint32_t qx_idx  = idx % 26u;
                uint32_t row_off = hy_idx * 36u + qx_idx;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 11u; ++k) {
                    acc += kSSIM11[k] * tg_p0[row_off + k];
                }
                tg_p2[idx] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t pass_i = 0u; pass_i < 3u; ++pass_i) {
                uint32_t q_idx = pass_i * 256u + tid;
                if (q_idx < 676u) {
                    uint32_t qx_idx = q_idx % 26u;
                    uint32_t qy_idx = q_idx / 26u;
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < 11u; ++k) {
                        acc += kSSIM11[k] * tg_p2[(qy_idx + k) * 26u + qx_idx];
                    }
                    mx_loc[pass_i] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass C: Separable 11+11 second moment m_xx (frees tg_p0 afterward!)
            for (uint32_t idx = tid; idx < 36u * 26u; idx += 256u) {
                uint32_t hy_idx  = idx / 26u;
                uint32_t qx_idx  = idx % 26u;
                uint32_t row_off = hy_idx * 36u + qx_idx;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 11u; ++k) {
                    float xv = tg_p0[row_off + k];
                    acc += kSSIM11[k] * (xv * xv);
                }
                tg_p2[idx] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t pass_i = 0u; pass_i < 3u; ++pass_i) {
                uint32_t q_idx = pass_i * 256u + tid;
                if (q_idx < 676u) {
                    uint32_t qx_idx = q_idx % 26u;
                    uint32_t qy_idx = q_idx / 26u;
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < 11u; ++k) {
                        acc += kSSIM11[k] * tg_p2[(qy_idx + k) * 26u + qx_idx];
                    }
                    mxx_loc[pass_i] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass D: Fused separable 11+11 mu_y (into tg_p0[0..935]) & m_yy (into tg_p2[0..935])
            for (uint32_t idx = tid; idx < 36u * 26u; idx += 256u) {
                uint32_t hy_idx  = idx / 26u;
                uint32_t qx_idx  = idx % 26u;
                uint32_t row_off = hy_idx * 36u + qx_idx;
                float acc_y  = 0.0f;
                float acc_yy = 0.0f;
                for (uint32_t k = 0u; k < 11u; ++k) {
                    float w  = kSSIM11[k];
                    float yv = tg_p1[row_off + k];
                    acc_y  += w * yv;
                    acc_yy += w * (yv * yv);
                }
                tg_p0[idx] = acc_y;
                tg_p2[idx] = acc_yy;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t pass_i = 0u; pass_i < 3u; ++pass_i) {
                uint32_t q_idx = pass_i * 256u + tid;
                if (q_idx < 676u) {
                    uint32_t qx_idx = q_idx % 26u;
                    uint32_t qy_idx = q_idx / 26u;
                    int32_t qx_glb = base_x + int32_t(qx_idx) - 5;
                    int32_t qy_glb = base_y + int32_t(qy_idx) - 5;

                    if (qx_glb >= 0 && qx_glb < int32_t(cam.width) &&
                        qy_glb >= 0 && qy_glb < int32_t(cam.height)) {
                        float my  = 0.0f;
                        float myy = 0.0f;
                        for (uint32_t k = 0u; k < 11u; ++k) {
                            float w = kSSIM11[k];
                            uint32_t v_idx = (qy_idx + k) * 26u + qx_idx;
                            my  += w * tg_p0[v_idx];
                            myy += w * tg_p2[v_idx];
                        }

                        float mx  = mx_loc[pass_i];
                        float mxx = mxx_loc[pass_i];
                        float mxy = mxy_loc[pass_i];

                        float sxx = mxx - mx * mx;
                        float syy = myy - my * my;
                        float sxy = mxy - mx * my;
                        float A1 = 2.0f * mx * my + C1;
                        float A2 = 2.0f * sxy + C2;
                        float B1 = mx * mx + my * my + C1;
                        float B2 = sxx + syy + C2;
                        float ssim_q = (A1 * A2) / (B1 * B2);

                        a0_local[pass_i]  = scale_dssim * ((2.0f * my * (A2 - A1)) / (B1 * B2)
                                          + 2.0f * mx * ssim_q * (1.0f / B2 - 1.0f / B1));
                        axx_local[pass_i] = scale_dssim * (-ssim_q / B2);
                        axy_local[pass_i] = scale_dssim * ((2.0f * A1) / (B1 * B2));
                        ssim_loc[pass_i]  = ssim_q;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Stage ssim_q in tg_p1[676..1295]? Even simpler: stage ssim_q in tg_p2[0..675] first,
            // while simultaneously staging alpha0 -> tg_p0[0..675] and alpha_xx -> tg_p1[0..675]!
            for (uint32_t pass_i = 0u; pass_i < 3u; ++pass_i) {
                uint32_t q_idx = pass_i * 256u + tid;
                if (q_idx < 676u) {
                    tg_p0[q_idx] = a0_local[pass_i];
                    tg_p1[q_idx] = axx_local[pass_i];
                    tg_p2[q_idx] = ssim_loc[pass_i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (inside) {
                uint32_t center_q = (local_xy.y + 5u) * 26u + (local_xy.x + 5u);
                float ssim_center = tg_p2[center_q];
                pixel_loss += w_dssim * inv_n * 0.5f * (1.0f - ssim_center);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t pass_i = 0u; pass_i < 3u; ++pass_i) {
                uint32_t q_idx = pass_i * 256u + tid;
                if (q_idx < 676u) {
                    tg_p2[q_idx] = axy_local[pass_i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass E: 2-Pass Separable (11 + 11) Clamped-Border Adjoint Convolution!
            // Step E1: Vertical 11-tap adjoint from 26x26 [0..675] -> 16x26 [676..1091] (416 floats)
            for (uint32_t idx = tid; idx < 16u * 26u; idx += 256u) {
                uint32_t ly_idx = idx / 26u;
                uint32_t qx_idx = idx % 26u;
                int32_t  py_glb = base_y + int32_t(ly_idx);
                float s0 = 0.0f, sxx = 0.0f, sxy = 0.0f;

                if (py_glb < int32_t(cam.height)) {
                    for (int32_t dy = -5; dy <= 5; ++dy) {
                        int32_t qy_glb = py_glb + dy;
                        if (qy_glb < 0 || qy_glb >= int32_t(cam.height)) continue;
                        float wy = kSSIM11[5 - dy];
                        if (py_glb == 0) {
                            for (int32_t kf = -5; kf < -qy_glb; ++kf) wy += kSSIM11[kf + 5];
                        }
                        if (py_glb + 1 == int32_t(cam.height)) {
                            for (int32_t kf = int32_t(cam.height) - qy_glb; kf <= 5; ++kf) wy += kSSIM11[kf + 5];
                        }
                        uint32_t q_idx = uint32_t(int32_t(ly_idx) + dy + 5) * 26u + qx_idx;
                        s0  += wy * tg_p0[q_idx];
                        sxx += wy * tg_p1[q_idx];
                        sxy += wy * tg_p2[q_idx];
                    }
                }
                tg_p0[676u + idx] = s0;
                tg_p1[676u + idx] = sxx;
                tg_p2[676u + idx] = sxy;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step E2: Horizontal 11-tap adjoint from 16x26 [676..1091] -> 16x16 interior pixel
            if (inside) {
                float wa0 = 0.0f, waxx = 0.0f, waxy = 0.0f;
                uint32_t row_base = 676u + local_xy.y * 26u;
                for (int32_t dx = -5; dx <= 5; ++dx) {
                    int32_t qx_glb = px_i + dx;
                    if (qx_glb < 0 || qx_glb >= int32_t(cam.width)) continue;
                    float wx = kSSIM11[5 - dx];
                    if (px_i == 0) {
                        for (int32_t kf = -5; kf < -qx_glb; ++kf) wx += kSSIM11[kf + 5];
                    }
                    if (px_i + 1 == int32_t(cam.width)) {
                        for (int32_t kf = int32_t(cam.width) - qx_glb; kf <= 5; ++kf) wx += kSSIM11[kf + 5];
                    }
                    uint32_t col_idx = row_base + uint32_t(int32_t(local_xy.x) + dx + 5);
                    wa0  += wx * tg_p0[col_idx];
                    waxx += wx * tg_p1[col_idx];
                    waxy += wx * tg_p2[col_idx];
                }
                g_ch += wa0 + 2.0f * x_center * waxx + y_center * waxy;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (ch == 0u) grad_accum.x = g_ch;
        else if (ch == 1u) grad_accum.y = g_ch;
        else grad_accum.z = g_ch;
    }

    if (inside) {
        uint32_t pidx = uint32_t(py_i) * cam.width + uint32_t(px_i);
        out_dL_dpixel[pidx * 3u + 0u] = grad_accum.x;
        out_dL_dpixel[pidx * 3u + 1u] = grad_accum.y;
        out_dL_dpixel[pidx * 3u + 2u] = grad_accum.z;
    }

    // Reduce tile loss across 256 threads via simd_sum + 8-simdgroup sum
    float sg_sum = simd_sum(pixel_loss);
    if (lane == 0u) {
        tg_sg_loss[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tile_loss = 0.0f;
        for (uint32_t s = 0u; s < 8u; ++s) tile_loss += tg_sg_loss[s];
        if (out_total_loss != nullptr) {
            atomic_fetch_add_explicit(out_total_loss, tile_loss, memory_order_relaxed);
        }
        if (super_tile_cur != nullptr) {
            uint32_t st_x = (cam.tiles_x + 1u) >> 1u;
            uint32_t st_id = (tile_y >> 1u) * st_x + (tile_x >> 1u);
            atomic_fetch_add_explicit(&super_tile_cur[st_id], tile_loss, memory_order_relaxed);
        }
    }
}

// -----------------------------------------------------------------------------
// Per-View 32x32 Super-Tile Selection (Before Projection) & Active-Only EMA Update (After Loss)
// - First visit of `frame_idx` at each pyramid level (`super_tile_seeded[frame_idx] == 0u`)
//   or `active_tiles_ratio >= 0.999f`: selects 100% of tiles for a clean full-frame render.
// - Subsequent visits: selects top `(active_tiles_ratio - 0.05f)` highest-EMA 32x32 super-tiles
//   of `frame_idx` PLUS `5%` deterministic PCG32 uniform random audit super-tiles.
// -----------------------------------------------------------------------------
inline void igs_mark_supertile_active_children(
    device atomic_uint* atomic_bits,
    uint32_t st_idx,
    uint32_t st_x,
    uint32_t tiles_x,
    uint32_t tiles_y)
{
    uint32_t st_ix = st_idx % st_x;
    uint32_t st_iy = st_idx / st_x;
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        uint32_t ty = st_iy * 2u + dy;
        if (ty >= tiles_y) continue;
        for (uint32_t dx = 0u; dx < 2u; ++dx) {
            uint32_t tx = st_ix * 2u + dx;
            if (tx >= tiles_x) continue;
            uint32_t t = ty * tiles_x + tx;
            atomic_fetch_or_explicit(&atomic_bits[t >> 5u], (1u << (t & 31u)), memory_order_relaxed);
        }
    }
}

kernel void kSelectActiveSuperTilesForView(
    device const float*             super_tile_ema    [[buffer(0)]], // [num_frames * max_st_per_view]
    device const uint32_t*          super_tile_seeded [[buffer(1)]], // [num_frames]
    device float*                   super_tile_cur    [[buffer(2)]], // [max_st_per_view]
    device uint32_t*                active_tile_bits  [[buffer(3)]], // [(num_tiles + 31)/32]
    device uint32_t*                active_tile_list  [[buffer(4)]], // [num_tiles]
    device IGSIndirectDispatchArgs* indirect_args     [[buffer(5)]], // [1]
    constant IGSCameraParams&       cam               [[buffer(6)]],
    constant IGSSuperTileViewParams& view_params      [[buffer(7)]],
    uint32_t                        tid               [[thread_index_in_threadgroup]],
    uint32_t                        sg_id             [[simdgroup_index_in_threadgroup]],
    uint32_t                        lane              [[thread_index_in_simdgroup]])
{
    const uint32_t num_tiles = cam.tiles_x * cam.tiles_y;
    const uint32_t st_x      = (cam.tiles_x + 1u) >> 1u;
    const uint32_t st_y      = (cam.tiles_y + 1u) >> 1u;
    const uint32_t num_st    = st_x * st_y;
    const uint32_t num_words = (num_tiles + 31u) >> 5u;

    for (uint32_t s = tid; s < num_st; s += 256u) {
        super_tile_cur[s] = 0.0f;
    }

    const bool select_all = (view_params.active_tiles_ratio >= 0.999f) ||
                            (num_st == 0u) ||
                            (super_tile_seeded[view_params.frame_idx] == 0u);

    if (select_all) {
        for (uint32_t w = tid; w < num_words; w += 256u) {
            uint32_t rem = num_tiles - (w << 5u);
            active_tile_bits[w] = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        }
        for (uint32_t t = tid; t < num_tiles; t += 256u) {
            active_tile_list[t] = t;
        }
        if (tid == 0u) {
            indirect_args[0].threadgroups_x = num_tiles;
            indirect_args[0].threadgroups_y = 1u;
            indirect_args[0].threadgroups_z = 1u;
            indirect_args[0].visible_count  = num_tiles;
        }
        return;
    }

    threadgroup atomic_uint tg_hist[256];
    threadgroup float       tg_sg_min[8];
    threadgroup float       tg_sg_max[8];
    threadgroup float       tg_min_ema;
    threadgroup float       tg_inv_span;
    threadgroup atomic_uint tg_chosen_bin;
    threadgroup atomic_int  tg_tie_quota;
    threadgroup atomic_uint tg_active_cnt;

    for (uint32_t w = tid; w < num_words; w += 256u) {
        active_tile_bits[w] = 0u;
    }
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&tg_active_cnt, 0u, memory_order_relaxed);
    }

    device const float* ema_view = super_tile_ema + size_t(view_params.frame_idx) * size_t(view_params.max_st_per_view);
    float local_min = 1e30f;
    float local_max = -1e30f;
    for (uint32_t i = tid; i < num_st; i += 256u) {
        float v = ema_view[i];
        local_min = min(local_min, v);
        local_max = max(local_max, v);
    }
    float sg_min = simd_min(local_min);
    float sg_max = simd_max(local_max);
    if (lane == 0u) {
        tg_sg_min[sg_id] = sg_min;
        tg_sg_max[sg_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t total_keep_st = clamp(uint32_t(ceil(view_params.active_tiles_ratio * float(num_st))), 1u, num_st);
    const float exploit_ratio    = max(0.0f, view_params.active_tiles_ratio - 0.05f);
    const uint32_t exploit_keep  = (exploit_ratio > 0.0f)
        ? clamp(uint32_t(ceil(exploit_ratio * float(num_st))), 1u, total_keep_st)
        : 0u;
    const uint32_t audit_keep    = total_keep_st - exploit_keep;

    if (tid == 0u) {
        float mn = 1e30f, mx = -1e30f;
        for (uint32_t s = 0u; s < 8u; ++s) {
            mn = min(mn, tg_sg_min[s]);
            mx = max(mx, tg_sg_max[s]);
        }
        tg_min_ema  = mn;
        float span  = mx - mn;
        tg_inv_span = (span > 1e-20f) ? (255.99f / span) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* atomic_bits = reinterpret_cast<device atomic_uint*>(active_tile_bits);

    // Pass 1: Top `(active_tiles_ratio - 0.05f)` highest-EMA 32x32 super-tiles of `frame_idx`
    if (exploit_keep > 0u) {
        float mn = tg_min_ema;
        float inv_span = tg_inv_span;
        for (uint32_t i = tid; i < num_st; i += 256u) {
            uint32_t b = (inv_span > 0.0f) ? min(255u, uint32_t(max(0.0f, ema_view[i] - mn) * inv_span)) : 255u;
            atomic_fetch_add_explicit(&tg_hist[b], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t c_bin = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                uint32_t h = atomic_load_explicit(&tg_hist[uint32_t(b)], memory_order_relaxed);
                if (acc + h >= exploit_keep) {
                    c_bin = uint32_t(b);
                    break;
                }
                acc += h;
            }
            atomic_store_explicit(&tg_chosen_bin, c_bin, memory_order_relaxed);
            atomic_store_explicit(&tg_tie_quota, int32_t(exploit_keep - acc), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t c_bin = atomic_load_explicit(&tg_chosen_bin, memory_order_relaxed);
        for (uint32_t i = tid; i < num_st; i += 256u) {
            uint32_t b = (inv_span > 0.0f) ? min(255u, uint32_t(max(0.0f, ema_view[i] - mn) * inv_span)) : 255u;
            bool take = false;
            if (b > c_bin) {
                take = true;
            } else if (b == c_bin) {
                if (atomic_fetch_sub_explicit(&tg_tie_quota, 1, memory_order_relaxed) > 0) {
                    take = true;
                }
            }
            if (take) {
                igs_mark_supertile_active_children(atomic_bits, i, st_x, cam.tiles_x, cam.tiles_y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: `5%` deterministic PCG32 uniform random audit super-tiles among remaining super-tiles
    if (audit_keep > 0u) {
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t i = tid; i < num_st; i += 256u) {
            uint32_t anchor_tid = ((i / st_x) * 2u) * cam.tiles_x + ((i % st_x) * 2u);
            if (!igs_is_tile_active(active_tile_bits, anchor_tid, true)) {
                float u = igs_pcg32_uniform01(view_params.step_index, view_params.frame_idx, i);
                uint32_t ub = min(255u, uint32_t(u * 256.0f));
                atomic_fetch_add_explicit(&tg_hist[ub], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t c_bin = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                uint32_t h = atomic_load_explicit(&tg_hist[uint32_t(b)], memory_order_relaxed);
                if (acc + h >= audit_keep) {
                    c_bin = uint32_t(b);
                    break;
                }
                acc += h;
            }
            atomic_store_explicit(&tg_chosen_bin, c_bin, memory_order_relaxed);
            atomic_store_explicit(&tg_tie_quota, int32_t(audit_keep - acc), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t c_bin = atomic_load_explicit(&tg_chosen_bin, memory_order_relaxed);
        for (uint32_t i = tid; i < num_st; i += 256u) {
            uint32_t anchor_tid = ((i / st_x) * 2u) * cam.tiles_x + ((i % st_x) * 2u);
            if (!igs_is_tile_active(active_tile_bits, anchor_tid, true)) {
                float u = igs_pcg32_uniform01(view_params.step_index, view_params.frame_idx, i);
                uint32_t ub = min(255u, uint32_t(u * 256.0f));
                bool take = false;
                if (ub > c_bin) {
                    take = true;
                } else if (ub == c_bin) {
                    if (atomic_fetch_sub_explicit(&tg_tie_quota, 1, memory_order_relaxed) > 0) {
                        take = true;
                    }
                }
                if (take) {
                    igs_mark_supertile_active_children(atomic_bits, i, st_x, cam.tiles_x, cam.tiles_y);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compact active 16x16 tiles into `active_tile_list` for indirect Forward, Loss & Backward
    for (uint32_t base_t = 0u; base_t < num_tiles; base_t += 256u) {
        uint32_t t = base_t + tid;
        bool act = (t < num_tiles) && igs_is_tile_active(active_tile_bits, t, true);
        uint32_t mask = uint32_t(simd_vote::vote_t(simd_ballot(act)));
        if (mask != 0u) {
            uint32_t sg_cnt  = uint32_t(popcount(mask));
            uint32_t leader  = uint32_t(ctz(mask));
            uint32_t sg_base = 0u;
            if (lane == leader) {
                sg_base = atomic_fetch_add_explicit(&tg_active_cnt, sg_cnt, memory_order_relaxed);
            }
            sg_base = simd_broadcast(sg_base, ushort(leader));
            if (act) {
                uint32_t lower = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                active_tile_list[sg_base + uint32_t(popcount(mask & lower))] = t;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t cnt = atomic_load_explicit(&tg_active_cnt, memory_order_relaxed);
        indirect_args[0].threadgroups_x = cnt;
        indirect_args[0].threadgroups_y = 1u;
        indirect_args[0].threadgroups_z = 1u;
        indirect_args[0].visible_count  = cnt;
    }
}

kernel void kUpdateSuperTileEMAForView(
    device float*                         super_tile_ema    [[buffer(0)]], // [num_frames * max_st_per_view]
    device uint32_t*                      super_tile_seeded [[buffer(1)]], // [num_frames]
    device float*                         super_tile_cur    [[buffer(2)]], // [max_st_per_view]
    device const uint32_t*                active_tile_bits  [[buffer(3)]], // [(num_tiles + 31)/32]
    device const IGSIndirectDispatchArgs* indirect_args     [[buffer(4)]], // [1]
    constant IGSCameraParams&             cam               [[buffer(5)]],
    constant IGSSuperTileViewParams&      view_params       [[buffer(6)]],
    uint32_t                              tid               [[thread_index_in_threadgroup]])
{
    const uint32_t num_tiles = cam.tiles_x * cam.tiles_y;
    const uint32_t st_x      = (cam.tiles_x + 1u) >> 1u;
    const uint32_t st_y      = (cam.tiles_y + 1u) >> 1u;
    const uint32_t num_st    = st_x * st_y;
    const size_t   base_off  = size_t(view_params.frame_idx) * size_t(view_params.max_st_per_view);
    const bool     full_active = (indirect_args[0].threadgroups_x >= num_tiles) ||
                                 (view_params.active_tiles_ratio >= 0.999f);

    for (uint32_t st = tid; st < num_st; st += 256u) {
        uint32_t anchor_tid = ((st / st_x) * 2u) * cam.tiles_x + ((st % st_x) * 2u);
        bool st_active = full_active || igs_is_tile_active(active_tile_bits, anchor_tid, true);
        float cur = super_tile_cur[st];
        super_tile_cur[st] = 0.0f;
        if (st_active) {
            float prev = super_tile_ema[base_off + st];
            super_tile_ema[base_off + st] = (prev <= 0.0f) ? cur : (0.8f * prev + 0.2f * cur);
        }
    }

    if (tid == 0u && full_active && num_tiles > 0u) {
        super_tile_seeded[view_params.frame_idx] = 1u;
    }
}

// -----------------------------------------------------------------------------
// Official InstantGS 3x3 Fused L1 + D-SSIM + L2 Loss (Ported from loss.cu)
// 20x20 SRAM halo = 1.6 KB/plane (total ~7.1 KB << 16 KB -> high occupancy).
// Zero-padded borders, exact 3-tap weights {0.307801329123, 0.384397341753, 0.307801329123},
// per-view normalization 1/(3*W*H), matches loss.cu gradient signs and scaling identically.
// -----------------------------------------------------------------------------
kernel void kOfficialFusedLoss3x3(
    device const float*          rendered_rgb   [[buffer(0)]], // [H * W * 3]
    device const float*          target_rgb     [[buffer(1)]], // [H * W * 3]
    constant IGSCameraParams&    cam            [[buffer(2)]],
    constant IGSTrainStepParams& params         [[buffer(3)]],
    device float*                out_dL_dpixel  [[buffer(4)]], // [H * W * 3]
    device atomic_float*         out_total_loss [[buffer(5)]], // optional [1]
    uint2                        tg_pos         [[threadgroup_position_in_grid]],
    uint2                        local_xy       [[thread_position_in_threadgroup]],
    uint32_t                     tid            [[thread_index_in_threadgroup]],
    uint32_t                     sg_id          [[simdgroup_index_in_threadgroup]],
    uint32_t                     lane           [[thread_index_in_simdgroup]])
{
    if (tg_pos.x >= cam.tiles_x || tg_pos.y >= cam.tiles_y) return;

    const int32_t base_x = int32_t(tg_pos.x * IGS_TILE_SIZE);
    const int32_t base_y = int32_t(tg_pos.y * IGS_TILE_SIZE);
    const int32_t px_i   = base_x + int32_t(local_xy.x);
    const int32_t py_i   = base_y + int32_t(local_xy.y);
    const bool inside    = (px_i < int32_t(cam.width) && py_i < int32_t(cam.height));

    const float inv_n   = 1.0f / float(3u * cam.width * cam.height);
    const float w_l1    = params.loss_l1_weight;
    const float w_dssim = params.loss_dssim_weight;
    const float w_l2    = params.loss_l2_weight;

    constexpr float kEdge      = 0.307801329123f;
    constexpr float kMid       = 0.384397341753f;
    constexpr float kRatio     = kMid / kEdge;
    constexpr float kEdgeSq    = kEdge * kEdge;
    constexpr float kC1        = 0.0001f;
    constexpr float kC2        = 0.0009f;
    constexpr float kScaledC2  = kC2 / kEdgeSq;

    // 20x20 input apron [-2 .. +17], 18x18 derivatives [-1 .. +16] -> 7,120 B total SRAM
    threadgroup float tg_x[20 * 20];
    threadgroup float tg_y[20 * 20];
    threadgroup float tg_d0[18 * 18];
    threadgroup float tg_d1[18 * 18];
    threadgroup float tg_d2[18 * 18];
    threadgroup float tg_sg_loss[8];

    float3 grad_accum = float3(0.0f);
    float  pixel_loss = 0.0f;

    for (uint32_t ch = 0u; ch < 3u; ++ch) {
        // Load zero-padded 20x20 halo [-2 .. +17]
        for (uint32_t idx = tid; idx < 400u; idx += 256u) {
            int32_t hx = int32_t(idx % 20u) - 2;
            int32_t hy = int32_t(idx / 20u) - 2;
            int32_t gx = base_x + hx;
            int32_t gy = base_y + hy;
            if (gx >= 0 && gx < int32_t(cam.width) && gy >= 0 && gy < int32_t(cam.height)) {
                uint32_t off = (uint32_t(gy) * cam.width + uint32_t(gx)) * 3u + ch;
                tg_x[idx] = rendered_rgb[off];
                tg_y[idx] = target_rgb[off];
            } else {
                tg_x[idx] = 0.0f;
                tg_y[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute 3x3 moments & SSIM derivatives over 18x18 window [-1 .. +16]
        for (uint32_t idx = tid; idx < 324u; idx += 256u) {
            int32_t lx = int32_t(idx % 18u); // maps to hx = lx - 1, halo col = lx + 1
            int32_t ly = int32_t(idx / 18u);
            int32_t gx = base_x + lx - 1;
            int32_t gy = base_y + ly - 1;
            bool q_in = (gx >= 0 && gx < int32_t(cam.width) && gy >= 0 && gy < int32_t(cam.height));

            float sx = 0.0f, sy = 0.0f, sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
            for (int32_t dy = 0; dy < 3; ++dy) {
                float wy = (dy == 1) ? kRatio : 1.0f;
                uint32_t row = uint32_t(ly + dy) * 20u + uint32_t(lx);
                float x0 = tg_x[row + 0u], x1 = tg_x[row + 1u], x2 = tg_x[row + 2u];
                float y0 = tg_y[row + 0u], y1 = tg_y[row + 1u], y2 = tg_y[row + 2u];
                float rx = x0 + x2 + kRatio * x1;
                float ry = y0 + y2 + kRatio * y1;
                float rxx = x0 * x0 + x2 * x2 + kRatio * x1 * x1;
                float ryy = y0 * y0 + y2 * y2 + kRatio * y1 * y1;
                float rxy = x0 * y0 + x2 * y2 + kRatio * x1 * y1;
                sx  += wy * rx;
                sy  += wy * ry;
                sxx += wy * rxx;
                syy += wy * ryy;
                sxy += wy * rxy;
            }

            if (q_in) {
                float mu1 = kEdgeSq * sx;
                float mu2 = kEdgeSq * sy;
                float s11 = sxx - mu1 * sx;
                float s22 = syy - mu2 * sy;
                float s12 = sxy - mu1 * sy;
                float C = 2.0f * mu1 * mu2 + kC1;
                float D = 2.0f * s12 + kScaledC2;
                float A = mu1 * mu1 + mu2 * mu2 + kC1;
                float B = s11 + s22 + kScaledC2;
                float inv_ab = 1.0f / (A * B);
                float cd_inv_ab2 = C * D * inv_ab * inv_ab;

                tg_d0[idx] = mu2 * fma(kEdgeSq, D, -C) * inv_ab - mu1 * cd_inv_ab2 * fma(kEdgeSq, B, -A);
                tg_d1[idx] = -cd_inv_ab2 * A;
                tg_d2[idx] = C * inv_ab;

                if (lx >= 1 && lx <= 16 && ly >= 1 && ly <= 16) {
                    float ssim_q = (C * D) * inv_ab;
                    pixel_loss += inv_n * w_dssim * (1.0f - ssim_q);
                }
            } else {
                tg_d0[idx] = 0.0f;
                tg_d1[idx] = 0.0f;
                tg_d2[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_ch = 0.0f;
        if (inside) {
            float vx = tg_x[(local_xy.y + 2u) * 20u + (local_xy.x + 2u)];
            float vy = tg_y[(local_xy.y + 2u) * 20u + (local_xy.x + 2u)];
            float diff = vx - vy;
            pixel_loss += inv_n * (w_l1 * fabs(diff) + w_l2 * diff * diff);

            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
            for (int32_t dy = 0; dy < 3; ++dy) {
                float wy = (dy == 1) ? kRatio : 1.0f;
                uint32_t row = uint32_t(local_xy.y + uint32_t(dy)) * 18u + local_xy.x;
                float s0 = tg_d0[row + 0u] + tg_d0[row + 2u] + kRatio * tg_d0[row + 1u];
                float s1 = tg_d1[row + 0u] + tg_d1[row + 2u] + kRatio * tg_d1[row + 1u];
                float s2 = tg_d2[row + 0u] + tg_d2[row + 2u] + kRatio * tg_d2[row + 1u];
                f0 += wy * s0;
                f1 += wy * s1;
                f2 += wy * s2;
            }

            float g_ssim = (-2.0f * w_dssim * inv_n) * (f0 + vx * f1 + vy * f2);
            float g_l1   = (w_l1 != 0.0f) ? (w_l1 * inv_n * (float(diff > 0.0f) - float(diff < 0.0f))) : 0.0f;
            float g_l2   = (2.0f * w_l2 * inv_n) * diff;
            g_ch = g_ssim + g_l1 + g_l2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ch == 0u) grad_accum.x = g_ch;
        else if (ch == 1u) grad_accum.y = g_ch;
        else grad_accum.z = g_ch;
    }

    if (inside) {
        uint32_t pidx = uint32_t(py_i) * cam.width + uint32_t(px_i);
        out_dL_dpixel[pidx * 3u + 0u] = grad_accum.x;
        out_dL_dpixel[pidx * 3u + 1u] = grad_accum.y;
        out_dL_dpixel[pidx * 3u + 2u] = grad_accum.z;
    }

    if (out_total_loss != nullptr) {
        float sg_sum = simd_sum(pixel_loss);
        if (lane == 0u) tg_sg_loss[sg_id] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tile_loss = 0.0f;
            for (uint32_t s = 0u; s < 8u; ++s) tile_loss += tg_sg_loss[s];
            atomic_fetch_add_explicit(out_total_loss, tile_loss, memory_order_relaxed);
        }
    }
}
