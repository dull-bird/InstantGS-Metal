// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "CommonTypes.h"
#include <metal_stdlib>
#include <metal_simdgroup>
#if (__METAL_VERSION__ >= 230)
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

// Helper to accumulate a tile's reduced 2D Gaussian gradients into global per-Gaussian buffers
// (executed by only ONE thread per contributing Gaussian per tile -> 256x fewer atomics!)
inline void igs_atomic_add_grad2d(
    device atomic_float* grad2d_floats, // IGSGrad2D viewed as 12 x atomic_float per Gaussian
    device atomic_float* d_color_abs,   // [num_gaussians]
    uint32_t gid,
    float d_mx, float d_my,
    float d_ca, float d_cb, float d_cc,
    float d_opa,
    float d_cr, float d_cg, float d_cb_col,
    float vis_w, float dip_x, float dip_y,
    float abs_lum)
{
    uint32_t base = gid * 12u;
    atomic_fetch_add_explicit(&grad2d_floats[base + 0u],  d_mx,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 1u],  d_my,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 2u],  d_ca,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 3u],  d_cb,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 4u],  d_cc,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 5u],  d_opa,    memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 6u],  d_cr,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 7u],  d_cg,     memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 8u],  d_cb_col, memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 9u],  vis_w,    memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 10u], dip_x,    memory_order_relaxed);
    atomic_fetch_add_explicit(&grad2d_floats[base + 11u], dip_y,    memory_order_relaxed);
    atomic_fetch_add_explicit(&d_color_abs[gid],          abs_lum,  memory_order_relaxed);
}

// =============================================================================
// 1) kBackwardSimdgroupMatrix (32-Splat Batched 8x8 Matrix-Unit Kernel)
// Hardware Apple Silicon metal::simdgroup_matrix<float, 8, 8> tile-pixel x
// 6-moment polynomial factorization (1, u, v, u^2, uv, v^2) + color/Fisher/dipole
// matrix reduction across 32 splats (4 sub-groups of 8) per shared-memory batch:
//   - Per-simdgroup & per-8-pixel-quadrant `simd_ballot` zero-hit skip
//   - Single `tg_any_far` flag skips off-tile fallback & barriers on 99.9% of batches
//   - Register-resident `acc_poly[4]` & `acc_color[4]` reduced across all 256 threads
//     in ONE coalesced pass (only 6 threadgroup_barriers per 32 splats!)
// Threadgroup memory footprint:
//   - tg_red[8][256] floats    : 8,192 bytes
//   - tg_scratch[8][64] floats : 2,048 bytes (dedicated per-simdgroup matA/matB stage)
//   - tg_poly_out[256] floats  : 1,024 bytes
//   - tg_color_out[256] floats : 1,024 bytes
//   - tg_splats[32] (48B each) : 1,536 bytes
//   - tg_gids[32] + tg_far[32] :   256 bytes
//   - tg_far_red[32][6] floats :   768 bytes
//   - tg_any_far               :     4 bytes
//   Total = 14,852 bytes (14.5 KB < 16 KB -> >= 2 concurrent threadgroups/core!)
// =============================================================================
kernel void kBackwardSimdgroupMatrix(
    device const IGSProjectedGaussian* projected         [[buffer(0)]],
    device const uint32_t*             sorted_ids        [[buffer(1)]],
    device const IGSTileRange*         tile_ranges       [[buffer(2)]],
    device const uint32_t*             active_tile_list  [[buffer(3)]],
    device const float*                final_T_buf       [[buffer(4)]],
    device const uint32_t*             n_contrib_buf     [[buffer(5)]],
    device const float*                dL_dpixel         [[buffer(6)]],
    constant IGSCameraParams&          cam               [[buffer(7)]],
    constant IGSTrainStepParams&       params            [[buffer(8)]],
    device atomic_float*               out_grad2d_floats [[buffer(9)]],
    device atomic_float*               out_d_color_abs   [[buffer(10)]],
    device atomic_float*               out_abs_mean2d    [[buffer(11)]],
    device IGSCov2DDepth*              out_cov2d_depth   [[buffer(12)]],
    constant float*                    freq_t_thresh_ptr [[buffer(13)]],
    uint32_t                           tg_linear         [[threadgroup_position_in_grid]],
    uint32_t                           tid               [[thread_index_in_threadgroup]],
    uint32_t                           sg_id             [[simdgroup_index_in_threadgroup]],
    uint32_t                           lane              [[thread_index_in_simdgroup]])
{
    uint32_t tile_id = (active_tile_list != nullptr) ? active_tile_list[tg_linear] : tg_linear;
    if (tile_id >= cam.tiles_x * cam.tiles_y) return;

    IGSTileRange range = tile_ranges[tile_id];
    if (range.end <= range.start) return;

    uint32_t tile_x = tile_id % cam.tiles_x;
    uint32_t tile_y = tile_id / cam.tiles_x;
    uint32_t lx = tid & 15u;
    uint32_t ly = tid >> 4u;
    uint32_t px = tile_x * IGS_TILE_SIZE + lx;
    uint32_t py = tile_y * IGS_TILE_SIZE + ly;
    bool inside = (px < cam.width && py < cam.height);

    // Tile-centered local coordinates u, v in [-7.5, +7.5] minimize FP32 dynamic range
    const float tile_cx = float(tile_x * IGS_TILE_SIZE) + 7.5f;
    const float tile_cy = float(tile_y * IGS_TILE_SIZE) + 7.5f;
    const float u = float(px) - tile_cx;
    const float v = float(py) - tile_cy;

    float    T_cur   = 1.0f;
    float    s_accum = 0.0f;
    uint32_t last_c  = 0u;
    float3   L_pix   = float3(0.0f);

    if (inside) {
        uint32_t pidx = py * cam.width + px;
        T_cur   = final_T_buf[pidx];
        last_c  = n_contrib_buf[pidx];
        L_pix   = float3(dL_dpixel[pidx * 3u + 0u],
                         dL_dpixel[pidx * 3u + 1u],
                         dL_dpixel[pidx * 3u + 2u]);
        float3 bg = float3(params.bg_r, params.bg_g, params.bg_b);
        s_accum = T_cur * dot(L_pix, bg);
    }
    float lum = (L_pix.x + L_pix.y + L_pix.z) * (1.0f / 3.0f);

    // 14,852 bytes total threadgroup SRAM (< 16 KB -> 2 resident threadgroups per core)
    threadgroup float                tg_red[8][256];
    threadgroup float                tg_scratch[8][64];
    threadgroup float                tg_poly_out[256];
    threadgroup float                tg_color_out[256];
    threadgroup IGSProjectedGaussian tg_splats[32];
    threadgroup uint32_t             tg_gids[32];
    threadgroup uint32_t             tg_far[32];
    threadgroup float                tg_far_red[32][6];
    threadgroup uint32_t             tg_any_far = 0u;

#if (__METAL_VERSION__ >= 230) && (defined(__METAL_MACOS__) || defined(__METAL_IOS__) || !defined(__HAVE_SIMDGROUP_MATRIX__) || __HAVE_SIMDGROUP_MATRIX__)
    // Pre-load constant pixel basis matrices B_poly[0..3] and B_color[0..3] into simdgroup registers
    simdgroup_matrix<float, 8, 8> matB_poly[4];
    simdgroup_matrix<float, 8, 8> matB_color[4];

    for (uint32_t m = 0u; m < 4u; ++m) {
        if ((lane >> 3u) == m) {
            uint32_t row = lane & 7u;
            tg_scratch[sg_id][row * 8u + 0u] = 1.0f;
            tg_scratch[sg_id][row * 8u + 1u] = u;
            tg_scratch[sg_id][row * 8u + 2u] = v;
            tg_scratch[sg_id][row * 8u + 3u] = u * u;
            tg_scratch[sg_id][row * 8u + 4u] = u * v;
            tg_scratch[sg_id][row * 8u + 5u] = v * v;
            tg_scratch[sg_id][row * 8u + 6u] = 0.0f;
            tg_scratch[sg_id][row * 8u + 7u] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(matB_poly[m], &tg_scratch[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if ((lane >> 3u) == m) {
            uint32_t row = lane & 7u;
            tg_scratch[sg_id][row * 8u + 0u] = inside ? L_pix.x : 0.0f;
            tg_scratch[sg_id][row * 8u + 1u] = inside ? L_pix.y : 0.0f;
            tg_scratch[sg_id][row * 8u + 2u] = inside ? L_pix.z : 0.0f;
            tg_scratch[sg_id][row * 8u + 3u] = inside ? 1.0f    : 0.0f;
            tg_scratch[sg_id][row * 8u + 4u] = inside ? (u * lum) : 0.0f;
            tg_scratch[sg_id][row * 8u + 5u] = inside ? (v * lum) : 0.0f;
            tg_scratch[sg_id][row * 8u + 6u] = inside ? fabs(lum) : 0.0f;
            tg_scratch[sg_id][row * 8u + 7u] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(matB_color[m], &tg_scratch[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t sg_max_c = simd_max(inside ? last_c : range.start);
    if (lane == 0u) {
        tg_far[sg_id] = sg_max_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t tile_max_c = max(max(max(tg_far[0], tg_far[1]), max(tg_far[2], tg_far[3])),
                              max(max(tg_far[4], tg_far[5]), max(tg_far[6], tg_far[7])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int32_t cur_end = int32_t(min(range.end, max(range.start, tile_max_c)));
    while (cur_end > int32_t(range.start)) {
        int32_t  batch_start = max(int32_t(range.start), cur_end - 32);
        uint32_t batch_cnt   = uint32_t(cur_end - batch_start);
        uint32_t num_subs    = (batch_cnt + 7u) >> 3u;

        // Barrier 1: coalesce load of up to 32 splats across simdgroup 0 (32 threads)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint32_t is_far = 0u;
            if (lane < batch_cnt) {
                uint32_t gid = sorted_ids[uint32_t(batch_start) + lane];
                IGSProjectedGaussian sp = projected[gid];
                tg_gids[lane]   = gid;
                tg_splats[lane] = sp;
                float mu_u = sp.mean_x - tile_cx;
                float mu_v = sp.mean_y - tile_cy;
                is_far = (max(fabs(mu_u), fabs(mu_v)) > 16.0f) ? 1u : 0u;
            } else {
                tg_gids[lane] = 0u;
            }
            tg_far[lane] = is_far;
            uint32_t far_mask = uint32_t(simd_vote::vote_t(simd_ballot(is_far != 0u)));
            if (lane == 0u) {
                tg_any_far = (far_mask != 0u) ? 1u : 0u;
            }
        }
        // Barrier 2: broadcast 32 splats + tg_any_far to all 256 threads
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t batch_has_far = tg_any_far;

        simdgroup_matrix<float, 8, 8> acc_poly[4];
        simdgroup_matrix<float, 8, 8> acc_color[4];
        for (uint32_t s = 0u; s < 4u; ++s) {
            acc_poly[s]  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_color[s] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Process the 4 sub-batches of 8 splats back-to-front in registers (zero threadgroup_barriers!)
        for (int32_t sub_i = int32_t(num_subs) - 1; sub_i >= 0; --sub_i) {
            uint32_t sub     = uint32_t(sub_i);
            uint32_t g_base  = sub * 8u;
            uint32_t sub_cnt = min(8u, batch_cnt - g_base);

            float gamma_reg[8]     = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float w_reg[8]         = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float far_gamma_sub[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float abs_x_reg[8]     = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float abs_y_reg[8]     = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            bool  any_hit_in_8     = false;

            if (inside) {
                for (int32_t lg = int32_t(sub_cnt) - 1; lg >= 0; --lg) {
                    uint32_t gi = g_base + uint32_t(lg);
                    uint32_t list_idx = uint32_t(batch_start) + gi;
                    if (list_idx >= last_c) continue;

                    IGSProjectedGaussian s = tg_splats[gi];
                    float dx = float(px) - s.mean_x;
                    float dy = float(py) - s.mean_y;
                    float power = -0.5f * (s.conic_a * dx * dx + 2.0f * s.conic_b * dx * dy + s.conic_c * dy * dy);
                    if (power > 0.0f) continue;
                    if (power < IGS_MIN_POWER_CUTOFF) continue;

                    float g_val = exp2(max(power, -12.0f) * IGS_LOG2_E);
                    float alpha_raw = s.opacity * g_val;
                    float alpha = min(IGS_MAX_ALPHA, alpha_raw);
                    if (alpha < IGS_MIN_ALPHA) continue;

                    any_hit_in_8 = true;
                    float inv_one_minus = 1.0f / (1.0f - alpha);
                    float T_prev = T_cur * inv_one_minus;
                    T_cur = T_prev;

                    float L_dot_c = dot(L_pix, float3(s.color_r, s.color_g, s.color_b));
                    float dL_dalpha = T_prev * L_dot_c - s_accum * inv_one_minus;
                    s_accum += T_prev * alpha * L_dot_c;

                    w_reg[lg] = T_prev * alpha;
                    float gamma = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * alpha) : 0.0f;
                    if (out_abs_mean2d != nullptr) {
                        abs_x_reg[lg] = fabs(gamma * (s.conic_a * dx + s.conic_b * dy));
                        abs_y_reg[lg] = fabs(gamma * (s.conic_b * dx + s.conic_c * dy));
                    }
                    if (out_cov2d_depth != nullptr && freq_t_thresh_ptr != nullptr && T_prev > freq_t_thresh_ptr[0]) {
                        out_cov2d_depth[tg_gids[gi]].maxT_hit = 1.0f;
                    }
                    if (tg_far[gi] == 0u) {
                        gamma_reg[lg] = gamma;
                    } else {
                        far_gamma_sub[lg] = gamma;
                    }
                }
            }

            // Per-simdgroup & per-8-pixel-quadrant ballot skip: simdgroups with zero active pixels
            // in this 8-splat sub-batch skip ALL tg_scratch stores, simdgroup_loads & MMAs!
            uint32_t sg_hit_mask = uint32_t(simd_vote::vote_t(simd_ballot(any_hit_in_8)));
            if (out_abs_mean2d != nullptr && sg_hit_mask != 0u) {
                for (uint32_t lg = 0u; lg < sub_cnt; ++lg) {
                    float sax = simd_sum(abs_x_reg[lg]);
                    float say = simd_sum(abs_y_reg[lg]);
                    if (lane == 0u && (sax > 0.0f || say > 0.0f)) {
                        uint32_t ab = tg_gids[g_base + lg] * 2u;
                        atomic_fetch_add_explicit(&out_abs_mean2d[ab + 0u], sax, memory_order_relaxed);
                        atomic_fetch_add_explicit(&out_abs_mean2d[ab + 1u], say, memory_order_relaxed);
                    }
                }
            }
            if (sg_hit_mask != 0u) {
                simdgroup_matrix<float, 8, 8> matA;
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (((sg_hit_mask >> (m * 8u)) & 0xFFu) == 0u) continue;

                    if ((lane >> 3u) == m) {
                        uint32_t col = lane & 7u;
                        for (uint32_t lg = 0u; lg < 8u; ++lg) {
                            tg_scratch[sg_id][lg * 8u + col] = gamma_reg[lg];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(matA, &tg_scratch[sg_id][0], 8);
                    simdgroup_multiply_accumulate(acc_poly[sub], matA, matB_poly[m], acc_poly[sub]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    if ((lane >> 3u) == m) {
                        uint32_t col = lane & 7u;
                        for (uint32_t lg = 0u; lg < 8u; ++lg) {
                            tg_scratch[sg_id][lg * 8u + col] = w_reg[lg];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(matA, &tg_scratch[sg_id][0], 8);
                    simdgroup_multiply_accumulate(acc_color[sub], matA, matB_color[m], acc_color[sub]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (batch_has_far != 0u) {
                for (uint32_t lg = 0u; lg < sub_cnt; ++lg) {
                    uint32_t gi = g_base + lg;
                    if (tg_far[gi] != 0u) {
                        float gm  = far_gamma_sub[lg];
                        float dx  = float(px) - tg_splats[gi].mean_x;
                        float dy  = float(py) - tg_splats[gi].mean_y;
                        float m0  = simd_sum(gm);
                        float mdx = simd_sum(gm * dx);
                        float mdy = simd_sum(gm * dy);
                        float mxx = simd_sum(gm * dx * dx);
                        float mxy = simd_sum(gm * dx * dy);
                        float myy = simd_sum(gm * dy * dy);
                        if (lane == 0u) {
                            tg_red[sg_id][gi * 8u + 0u] = m0;
                            tg_red[sg_id][gi * 8u + 1u] = mdx;
                            tg_red[sg_id][gi * 8u + 2u] = mdy;
                            tg_red[sg_id][gi * 8u + 3u] = mxx;
                            tg_red[sg_id][gi * 8u + 4u] = mxy;
                            tg_red[sg_id][gi * 8u + 5u] = myy;
                        }
                    }
                }
            }
        }

        // Rare centered fallback reduction (skipped completely on 99.9% of batches!)
        if (batch_has_far != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < batch_cnt && tg_far[tid] != 0u) {
                for (uint32_t k = 0u; k < 6u; ++k) {
                    float sum_f = 0.0f;
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        sum_f += tg_red[s][tid * 8u + k];
                    }
                    tg_far_red[tid][k] = sum_f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Coalesced 256-thread reduction across all 32 x 8 = 256 matrix elements!
        const uint32_t active_elems = num_subs * 64u;
        for (uint32_t s = 0u; s < num_subs; ++s) {
            simdgroup_store(acc_poly[s], &tg_red[sg_id][s * 64u], 8);
        }
        // Barrier 3
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < active_elems) {
            float poly_sum = tg_red[0][tid] + tg_red[1][tid] + tg_red[2][tid] + tg_red[3][tid]
                           + tg_red[4][tid] + tg_red[5][tid] + tg_red[6][tid] + tg_red[7][tid];
            tg_poly_out[tid] = poly_sum;
        }
        // Barrier 4 (protects tg_red reads before acc_color stores)
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t s = 0u; s < num_subs; ++s) {
            simdgroup_store(acc_color[s], &tg_red[sg_id][s * 64u], 8);
        }
        // Barrier 5
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < active_elems) {
            float col_sum = tg_red[0][tid] + tg_red[1][tid] + tg_red[2][tid] + tg_red[3][tid]
                          + tg_red[4][tid] + tg_red[5][tid] + tg_red[6][tid] + tg_red[7][tid];
            tg_color_out[tid] = col_sum;
        }
        // Barrier 6
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Threads 0..batch_cnt-1 reconstruct exact 2D Gaussian gradients and emit 1 outer atomic each!
        if (tid < batch_cnt) {
            uint32_t g = tid;
            float vis_w = tg_color_out[g * 8u + 3u];
            if (vis_w > 0.0f) {
                IGSProjectedGaussian s = tg_splats[g];
                float mu_u = s.mean_x - tile_cx;
                float mu_v = s.mean_y - tile_cy;

                float d_ca, d_cb, d_cc, d_mx, d_my, d_opa;
                if (tg_far[g] == 0u) {
                    float M0  = tg_poly_out[g * 8u + 0u];
                    float Mx  = tg_poly_out[g * 8u + 1u];
                    float My  = tg_poly_out[g * 8u + 2u];
                    float Mxx = tg_poly_out[g * 8u + 3u];
                    float Mxy = tg_poly_out[g * 8u + 4u];
                    float Myy = tg_poly_out[g * 8u + 5u];

                    float Mdx = fma(-mu_u, M0, Mx);
                    float Mdy = fma(-mu_v, M0, My);
                    d_ca  = -0.5f * fma(-mu_u, Mdx + Mx, Mxx);
                    d_cb  = -fma(-mu_v, Mx, fma(-mu_u, Mdy, Mxy));
                    d_cc  = -0.5f * fma(-mu_v, Mdy + My, Myy);
                    d_mx  = fma(s.conic_a, Mdx, s.conic_b * Mdy);
                    d_my  = fma(s.conic_b, Mdx, s.conic_c * Mdy);
                    d_opa = (s.opacity > 1e-8f) ? (M0 / s.opacity) : 0.0f;
                } else {
                    float M0  = tg_far_red[g][0];
                    float Mdx = tg_far_red[g][1];
                    float Mdy = tg_far_red[g][2];
                    d_ca  = -0.5f * tg_far_red[g][3];
                    d_cb  = -tg_far_red[g][4];
                    d_cc  = -0.5f * tg_far_red[g][5];
                    d_mx  = s.conic_a * Mdx + s.conic_b * Mdy;
                    d_my  = s.conic_b * Mdx + s.conic_c * Mdy;
                    d_opa = (s.opacity > 1e-8f) ? (M0 / s.opacity) : 0.0f;
                }

                float c_r   = tg_color_out[g * 8u + 0u];
                float c_g   = tg_color_out[g * 8u + 1u];
                float c_b   = tg_color_out[g * 8u + 2u];
                float c_lum = (c_r + c_g + c_b) * (1.0f / 3.0f);
                float dip_x = tg_color_out[g * 8u + 4u] - mu_u * c_lum;
                float dip_y = tg_color_out[g * 8u + 5u] - mu_v * c_lum;
                float c_abs = tg_color_out[g * 8u + 6u];

                igs_atomic_add_grad2d(
                    out_grad2d_floats, out_d_color_abs, tg_gids[g],
                    d_mx, d_my, d_ca, d_cb, d_cc, d_opa,
                    c_r, c_g, c_b, vis_w, dip_x, dip_y, c_abs);
            }
        }

        cur_end = batch_start;
    }
#else
    (void)u; (void)v; (void)lum; (void)sg_id; (void)lane;
    (void)tg_red; (void)tg_scratch; (void)tg_poly_out; (void)tg_color_out;
    (void)tg_splats; (void)tg_gids; (void)tg_far; (void)tg_far_red; (void)tg_any_far;
#endif
}

// 5-stage XOR butterfly warp reduction across 32 lanes
inline float igs_butterfly_sum32(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 16u);
    return v;
}

// =============================================================================
// 2) kBackwardSimdButterfly
// Register channel accumulators + simd_ballot empty-simdgroup skip +
// 5-stage simd_shuffle_xor(1,2,4,8,16) zero-inner-atomic reduction.
// Threadgroup memory: 32 splats (1,536 B) + 8x13 float reduction (416 B) = 1,952 B!
// =============================================================================
kernel void kBackwardSimdButterfly(
    device const IGSProjectedGaussian* projected         [[buffer(0)]],
    device const uint32_t*             sorted_ids        [[buffer(1)]],
    device const IGSTileRange*         tile_ranges       [[buffer(2)]],
    device const uint32_t*             active_tile_list  [[buffer(3)]],
    device const float*                final_T_buf       [[buffer(4)]],
    device const uint32_t*             n_contrib_buf     [[buffer(5)]],
    device const float*                dL_dpixel         [[buffer(6)]],
    constant IGSCameraParams&          cam               [[buffer(7)]],
    constant IGSTrainStepParams&       params            [[buffer(8)]],
    device atomic_float*               out_grad2d_floats [[buffer(9)]],
    device atomic_float*               out_d_color_abs   [[buffer(10)]],
    device atomic_float*               out_abs_mean2d    [[buffer(11)]],
    device IGSCov2DDepth*              out_cov2d_depth   [[buffer(12)]],
    constant float*                    freq_t_thresh_ptr [[buffer(13)]],
    uint32_t                           tg_linear         [[threadgroup_position_in_grid]],
    uint32_t                           tid               [[thread_index_in_threadgroup]],
    uint32_t                           sg_id             [[simdgroup_index_in_threadgroup]],
    uint32_t                           lane              [[thread_index_in_simdgroup]])
{
    uint32_t tile_id = (active_tile_list != nullptr) ? active_tile_list[tg_linear] : tg_linear;
    if (tile_id >= cam.tiles_x * cam.tiles_y) return;

    IGSTileRange range = tile_ranges[tile_id];
    if (range.end <= range.start) return;

    uint32_t tile_x = tile_id % cam.tiles_x;
    uint32_t tile_y = tile_id / cam.tiles_x;
    uint32_t px = tile_x * IGS_TILE_SIZE + (tid & 15u);
    uint32_t py = tile_y * IGS_TILE_SIZE + (tid >> 4u);
    bool inside = (px < cam.width && py < cam.height);

    float  T_cur = 1.0f;
    float  s_accum = 0.0f;
    uint32_t last_c = 0u;
    float3 L_pix = float3(0.0f);

    if (inside) {
        uint32_t pidx = py * cam.width + px;
        T_cur   = final_T_buf[pidx];
        last_c  = n_contrib_buf[pidx];
        L_pix   = float3(dL_dpixel[pidx * 3u + 0u],
                         dL_dpixel[pidx * 3u + 1u],
                         dL_dpixel[pidx * 3u + 2u]);
        s_accum = T_cur * dot(L_pix, float3(params.bg_r, params.bg_g, params.bg_b));
    }
    float lum = (L_pix.x + L_pix.y + L_pix.z) * (1.0f / 3.0f);
    const float freq_t_thresh = (freq_t_thresh_ptr != nullptr) ? freq_t_thresh_ptr[0] : 0.9f;

    threadgroup IGSProjectedGaussian tg_splats[32];
    threadgroup uint32_t             tg_gids[32];
    threadgroup float                tg_sg_red[8][15];
    threadgroup uint32_t             tg_sg_maxT[8];

    uint32_t sg_max_c = simd_max(inside ? last_c : range.start);
    if (lane == 0u) {
        tg_gids[sg_id] = sg_max_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t tile_max_c = max(max(max(tg_gids[0], tg_gids[1]), max(tg_gids[2], tg_gids[3])),
                              max(max(tg_gids[4], tg_gids[5]), max(tg_gids[6], tg_gids[7])));
    int32_t cur_end = int32_t(min(range.end, max(range.start, tile_max_c)));
    while (cur_end > int32_t(range.start)) {
        int32_t batch_start = max(int32_t(range.start), cur_end - 32);
        uint32_t batch_cnt  = uint32_t(cur_end - batch_start);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < batch_cnt) {
            uint32_t gid = sorted_ids[uint32_t(batch_start) + tid];
            tg_gids[tid]   = gid;
            tg_splats[tid] = projected[gid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t gi = int32_t(batch_cnt) - 1; gi >= 0; --gi) {
            uint32_t list_idx = uint32_t(batch_start + gi);
            IGSProjectedGaussian s = tg_splats[gi];

            bool active = false;
            bool maxT_hit = false;
            float d_mx = 0.0f, d_my = 0.0f, d_ca = 0.0f, d_cb = 0.0f, d_cc = 0.0f, d_opa = 0.0f;
            float d_cr = 0.0f, d_cg = 0.0f, d_cb_col = 0.0f, vis_w = 0.0f, dip_x = 0.0f, dip_y = 0.0f, c_abs = 0.0f;
            float abs_mx = 0.0f, abs_my = 0.0f;

            if (inside && list_idx < last_c) {
                float dx = float(px) - s.mean_x;
                float dy = float(py) - s.mean_y;
                float power = -0.5f * (s.conic_a * dx * dx + 2.0f * s.conic_b * dx * dy + s.conic_c * dy * dy);
                if (power <= 0.0f && power >= IGS_MIN_POWER_CUTOFF) {
                    float g_val = exp2(max(power, -12.0f) * IGS_LOG2_E);
                    float alpha_raw = s.opacity * g_val;
                    float alpha = min(IGS_MAX_ALPHA, alpha_raw);
                    if (alpha >= IGS_MIN_ALPHA) {
                        active = true;
                        float inv_one_minus = 1.0f / (1.0f - alpha);
                        float T_prev = T_cur * inv_one_minus;
                        T_cur = T_prev;
                        if (T_prev > freq_t_thresh) maxT_hit = true;

                        float L_dot_c = dot(L_pix, float3(s.color_r, s.color_g, s.color_b));
                        float dL_dalpha = T_prev * L_dot_c - s_accum * inv_one_minus;
                        s_accum += T_prev * alpha * L_dot_c;

                        float w = T_prev * alpha;
                        float gamma = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * alpha) : 0.0f;
                        d_opa    = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * g_val) : 0.0f;
                        d_mx     = gamma * (s.conic_a * dx + s.conic_b * dy);
                        d_my     = gamma * (s.conic_b * dx + s.conic_c * dy);
                        abs_mx   = fabs(d_mx);
                        abs_my   = fabs(d_my);
                        d_ca     = -0.5f * gamma * dx * dx;
                        d_cb     = -gamma * dx * dy;
                        d_cc     = -0.5f * gamma * dy * dy;
                        d_cr     = w * L_pix.x;
                        d_cg     = w * L_pix.y;
                        d_cb_col = w * L_pix.z;
                        vis_w    = w;
                        dip_x    = w * lum * dx;
                        dip_y    = w * lum * dy;
                        c_abs    = w * fabs(lum);
                    }
                }
            }

            uint32_t ballot_mask = uint32_t(simd_vote::vote_t(simd_ballot(active)));
            uint32_t maxT_mask = (out_cov2d_depth != nullptr) ? uint32_t(simd_vote::vote_t(simd_ballot(maxT_hit))) : 0u;
            if (ballot_mask != 0u) {
                d_mx     = igs_butterfly_sum32(d_mx);
                d_my     = igs_butterfly_sum32(d_my);
                d_ca     = igs_butterfly_sum32(d_ca);
                d_cb     = igs_butterfly_sum32(d_cb);
                d_cc     = igs_butterfly_sum32(d_cc);
                d_opa    = igs_butterfly_sum32(d_opa);
                d_cr     = igs_butterfly_sum32(d_cr);
                d_cg     = igs_butterfly_sum32(d_cg);
                d_cb_col = igs_butterfly_sum32(d_cb_col);
                vis_w    = igs_butterfly_sum32(vis_w);
                dip_x    = igs_butterfly_sum32(dip_x);
                dip_y    = igs_butterfly_sum32(dip_y);
                c_abs    = igs_butterfly_sum32(c_abs);
                if (out_abs_mean2d != nullptr) {
                    abs_mx = igs_butterfly_sum32(abs_mx);
                    abs_my = igs_butterfly_sum32(abs_my);
                }

                if (lane == 0u) {
                    tg_sg_red[sg_id][0]  = d_mx;
                    tg_sg_red[sg_id][1]  = d_my;
                    tg_sg_red[sg_id][2]  = d_ca;
                    tg_sg_red[sg_id][3]  = d_cb;
                    tg_sg_red[sg_id][4]  = d_cc;
                    tg_sg_red[sg_id][5]  = d_opa;
                    tg_sg_red[sg_id][6]  = d_cr;
                    tg_sg_red[sg_id][7]  = d_cg;
                    tg_sg_red[sg_id][8]  = d_cb_col;
                    tg_sg_red[sg_id][9]  = vis_w;
                    tg_sg_red[sg_id][10] = dip_x;
                    tg_sg_red[sg_id][11] = dip_y;
                    tg_sg_red[sg_id][12] = c_abs;
                    tg_sg_red[sg_id][13] = abs_mx;
                    tg_sg_red[sg_id][14] = abs_my;
                    tg_sg_maxT[sg_id]    = (maxT_mask != 0u) ? 1u : 0u;
                }
            } else if (lane == 0u) {
                for (uint32_t k = 0u; k < 15u; ++k) tg_sg_red[sg_id][k] = 0.0f;
                tg_sg_maxT[sg_id] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float tot[15] = {};
                uint32_t any_maxT = 0u;
                for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                    for (uint32_t k = 0u; k < 15u; ++k) tot[k] += tg_sg_red[s_i][k];
                    any_maxT |= tg_sg_maxT[s_i];
                }
                if (tot[9] > 0.0f) {
                    uint32_t gid = tg_gids[gi];
                    igs_atomic_add_grad2d(
                        out_grad2d_floats, out_d_color_abs, gid,
                        tot[0], tot[1], tot[2], tot[3], tot[4], tot[5],
                        tot[6], tot[7], tot[8], tot[9], tot[10], tot[11], tot[12]);
                    if (out_abs_mean2d != nullptr && (tot[13] > 0.0f || tot[14] > 0.0f)) {
                        atomic_fetch_add_explicit(&out_abs_mean2d[gid * 2u + 0u], tot[13], memory_order_relaxed);
                        atomic_fetch_add_explicit(&out_abs_mean2d[gid * 2u + 1u], tot[14], memory_order_relaxed);
                    }
                    if (out_cov2d_depth != nullptr && any_maxT != 0u) {
                        out_cov2d_depth[gid].maxT_hit = 1.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cur_end = batch_start;
    }
}

// =============================================================================
// 3) kBackwardNaiveAtomic
// Baseline per-pixel global atomicAdd kernel solely for --bench-ab comparison.
// =============================================================================
kernel void kBackwardNaiveAtomic(
    device const IGSProjectedGaussian* projected         [[buffer(0)]],
    device const uint32_t*             sorted_ids        [[buffer(1)]],
    device const IGSTileRange*         tile_ranges       [[buffer(2)]],
    device const uint32_t*             active_tile_list  [[buffer(3)]],
    device const float*                final_T_buf       [[buffer(4)]],
    device const uint32_t*             n_contrib_buf     [[buffer(5)]],
    device const float*                dL_dpixel         [[buffer(6)]],
    constant IGSCameraParams&          cam               [[buffer(7)]],
    constant IGSTrainStepParams&       params            [[buffer(8)]],
    device atomic_float*               out_grad2d_floats [[buffer(9)]],
    device atomic_float*               out_d_color_abs   [[buffer(10)]],
    device atomic_float*               out_abs_mean2d    [[buffer(11)]],
    device IGSCov2DDepth*              out_cov2d_depth   [[buffer(12)]],
    constant float*                    freq_t_thresh_ptr [[buffer(13)]],
    uint32_t                           tg_linear         [[threadgroup_position_in_grid]],
    uint32_t                           tid               [[thread_index_in_threadgroup]])
{
    uint32_t tile_id = (active_tile_list != nullptr) ? active_tile_list[tg_linear] : tg_linear;
    if (tile_id >= cam.tiles_x * cam.tiles_y) return;

    IGSTileRange range = tile_ranges[tile_id];
    if (range.end <= range.start) return;

    uint32_t tile_x = tile_id % cam.tiles_x;
    uint32_t tile_y = tile_id / cam.tiles_x;
    uint32_t px = tile_x * IGS_TILE_SIZE + (tid & 15u);
    uint32_t py = tile_y * IGS_TILE_SIZE + (tid >> 4u);
    if (px >= cam.width || py >= cam.height) return;

    uint32_t pidx   = py * cam.width + px;
    float    T_cur  = final_T_buf[pidx];
    uint32_t last_c = n_contrib_buf[pidx];
    float3   L_pix  = float3(dL_dpixel[pidx * 3u + 0u],
                             dL_dpixel[pidx * 3u + 1u],
                             dL_dpixel[pidx * 3u + 2u]);
    float    s_accum = T_cur * dot(L_pix, float3(params.bg_r, params.bg_g, params.bg_b));
    float    lum     = (L_pix.x + L_pix.y + L_pix.z) * (1.0f / 3.0f);
    const float freq_t_thresh = (freq_t_thresh_ptr != nullptr) ? freq_t_thresh_ptr[0] : 0.9f;

    for (int32_t idx = int32_t(min(range.end, last_c)) - 1; idx >= int32_t(range.start); --idx) {
        uint32_t gid = sorted_ids[uint32_t(idx)];
        IGSProjectedGaussian s = projected[gid];

        float dx = float(px) - s.mean_x;
        float dy = float(py) - s.mean_y;
        float power = -0.5f * (s.conic_a * dx * dx + 2.0f * s.conic_b * dx * dy + s.conic_c * dy * dy);
        if (power > 0.0f) continue;
        if (power < IGS_MIN_POWER_CUTOFF) continue;

        float g_val = exp2(max(power, -12.0f) * IGS_LOG2_E);
        float alpha_raw = s.opacity * g_val;
        float alpha = min(IGS_MAX_ALPHA, alpha_raw);
        if (alpha < IGS_MIN_ALPHA) continue;

        float inv_one_minus = 1.0f / (1.0f - alpha);
        float T_prev = T_cur * inv_one_minus;
        T_cur = T_prev;
        if (out_cov2d_depth != nullptr && T_prev > freq_t_thresh) {
            out_cov2d_depth[gid].maxT_hit = 1.0f;
        }

        float L_dot_c = dot(L_pix, float3(s.color_r, s.color_g, s.color_b));
        float dL_dalpha = T_prev * L_dot_c - s_accum * inv_one_minus;
        s_accum += T_prev * alpha * L_dot_c;

        float w = T_prev * alpha;
        float gamma = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * alpha) : 0.0f;
        float d_opa = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * g_val) : 0.0f;
        float d_mx  = gamma * (s.conic_a * dx + s.conic_b * dy);
        float d_my  = gamma * (s.conic_b * dx + s.conic_c * dy);

        igs_atomic_add_grad2d(
            out_grad2d_floats, out_d_color_abs, gid,
            d_mx, d_my,
            -0.5f * gamma * dx * dx,
            -gamma * dx * dy,
            -0.5f * gamma * dy * dy,
            d_opa,
            w * L_pix.x, w * L_pix.y, w * L_pix.z,
            w, w * lum * dx, w * lum * dy, w * fabs(lum));
        if (out_abs_mean2d != nullptr) {
            atomic_fetch_add_explicit(&out_abs_mean2d[gid * 2u + 0u], fabs(d_mx), memory_order_relaxed);
            atomic_fetch_add_explicit(&out_abs_mean2d[gid * 2u + 1u], fabs(d_my), memory_order_relaxed);
        }
    }
}
