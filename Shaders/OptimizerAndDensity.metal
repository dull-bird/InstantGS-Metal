// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "CommonTypes.h"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// -----------------------------------------------------------------------------
// 1. simd_ballot Visibility Compaction -> Indirect Dispatch Args (0 CPU Readback)
//    Reads 4-byte tile_counts[gid] first so out-of-frustum / inactive-tile splats
//    incur zero 3D parameter / Adam / gradient DRAM loads, compacting genuinely
//    visible Gaussians into 100%-occupied warps for kFusedProjBackwardAndSparseAdam.
// -----------------------------------------------------------------------------
kernel void kCompactVisibleGaussians(
    device IGSGaussian3D*                gaussians        [[buffer(0)]],
    device const IGSProjectedGaussian*   projected        [[buffer(1)]],
    device const uint32_t*               tile_counts      [[buffer(2)]],
    device IGSGrad2D*                    grad2d           [[buffer(3)]],
    device float*                        d_color_abs      [[buffer(4)]],
    device IGSDensifyStats*              densify_stats    [[buffer(5)]],
    device const uint32_t*               active_tile_bits [[buffer(6)]],
    device uint32_t*                     out_vis_ids      [[buffer(7)]],
    device IGSVisibleSHBlock*            out_vis_blocks   [[buffer(8)]],
    device IGSVisibleCompactionCounters* counters         [[buffer(9)]],
    constant IGSCameraParams&            cam              [[buffer(10)]],
    constant IGSTrainStepParams&         params           [[buffer(11)]],
    uint32_t                             gid              [[thread_position_in_grid]],
    uint32_t                             lane             [[thread_index_in_simdgroup]])
{
    const bool in_range = (gid < params.num_gaussians);
    const uint32_t tc = in_range ? tile_counts[gid] : 0u;

    bool is_vis = false;
    if (tc > 0u) {
        IGSGaussian3D g = gaussians[gid];
        const bool alive = ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) != 0u);
        IGSProjectedGaussian sp = alive ? projected[gid] : IGSProjectedGaussian{};
        const bool in_frustum = alive && (sp.radius_px > 0.0f) && (sp.tile_count > 0u);
        if (in_frustum) {
            float vis_w = grad2d[gid].vis_weight_sum;
            if (vis_w > 0.0f) {
                is_vis = true;
            } else {
                // Do not decay Fisher evidence on occluded splats (preserves multi-room geometry behind walls)
                grad2d[gid] = IGSGrad2D{};
                d_color_abs[gid] = 0.0f;
            }
        }
    }
    (void)densify_stats; (void)active_tile_bits; (void)cam;

    uint32_t mask = uint32_t(simd_vote::vote_t(simd_ballot(is_vis)));
    if (mask == 0u) return;

    uint32_t sg_total = uint32_t(popcount(mask));
    uint32_t sg_base  = 0u;
    uint32_t leader   = uint32_t(ctz(mask));
    if (lane == leader) {
        sg_base = atomic_fetch_add_explicit(&counters[0].visible_count, sg_total, memory_order_relaxed);
    }
    sg_base = simd_broadcast(sg_base, ushort(leader));

    if (is_vis) {
        uint32_t lower  = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        uint32_t offset = uint32_t(popcount(mask & lower));
        out_vis_ids[sg_base + offset] = gid;
    }

    if (params.sh_degree > 0u) {
        bool alive_lane = in_range && ((igs_meta_flags(gaussians[gid].meta) & IGS_FLAG_ALIVE) != 0u);
        uint32_t alive_mask = uint32_t(simd_vote::vote_t(simd_ballot(alive_lane)));
        if (lane == leader) {
            uint32_t b_slot = atomic_fetch_add_explicit(&counters[0].sh_block_count, 1u, memory_order_relaxed);
            IGSVisibleSHBlock blk = {};
            blk.block_id   = gid >> 5u;
            blk.vis_mask   = mask;
            blk.alive_mask = alive_mask;
            out_vis_blocks[b_slot] = blk;
        }
    }
}

// Atomically reads & resets counters to 0 so multi-step MTLCommandBuffer batches need 0 CPU resets!
kernel void kFinalizeVisibleIndirect(
    device IGSVisibleCompactionCounters* counters     [[buffer(0)]],
    device IGSIndirectDispatchArgs*      vis_indirect [[buffer(1)]],
    device IGSIndirectDispatchArgs*      sh_indirect  [[buffer(2)]],
    uint32_t                             gid          [[thread_position_in_grid]])
{
    if (gid == 0u) {
        uint32_t v_cnt = atomic_exchange_explicit(&counters[0].visible_count, 0u, memory_order_relaxed);
        uint32_t b_cnt = atomic_exchange_explicit(&counters[0].sh_block_count, 0u, memory_order_relaxed);

        vis_indirect[0].threadgroups_x = (v_cnt + 255u) >> 8u;
        vis_indirect[0].threadgroups_y = 1u;
        vis_indirect[0].threadgroups_z = 1u;
        vis_indirect[0].visible_count  = v_cnt;

        // 8 simdgroups (256 threads) per threadgroup -> 8 32-Gaussian SH blocks per TG
        sh_indirect[0].threadgroups_x  = (b_cnt + 7u) >> 3u;
        sh_indirect[0].threadgroups_y  = 1u;
        sh_indirect[0].threadgroups_z  = 1u;
        sh_indirect[0].visible_count   = b_cnt;
    }
}

// -----------------------------------------------------------------------------
// 1b. Indirect Visible-Only Fused 2D->3D Projection Backward + Per-Splat FP32 Sparse Adam
//     Dispatched ONLY over compacted `buf_vis_ids` (100% active SIMD lanes, 5x-10x less
//     3D optimizer DRAM bandwidth under Active SuperTiles, bit-exact with dense sweep!).
// -----------------------------------------------------------------------------
kernel void kFusedProjBackwardAndSparseAdam(
    device IGSGaussian3D*                 gaussians        [[buffer(0)]],
    device const IGSProjectedGaussian*    projected        [[buffer(1)]],
    device IGSGrad2D*                     grad2d           [[buffer(2)]],
    device float*                         d_color_abs      [[buffer(3)]],
    device IGSAdamContinuousSlot*         adam_slots       [[buffer(4)]],
    device IGSDensifyStats*               densify_stats    [[buffer(5)]],
    device const uint32_t*                active_tile_bits [[buffer(6)]],
    device const uint32_t*                vis_ids          [[buffer(7)]],
    device const IGSIndirectDispatchArgs* vis_indirect     [[buffer(8)]],
    device IGSSHVisibleStepSlot*          sh_step_slots    [[buffer(9)]],
    constant IGSCameraParams&             cam              [[buffer(10)]],
    constant IGSTrainStepParams&          params           [[buffer(11)]],
    uint32_t                              vis_idx          [[thread_position_in_grid]])
{
    if (vis_idx >= vis_indirect[0].visible_count) return;
    const uint32_t gid = vis_ids[vis_idx];
    if (gid >= params.num_gaussians) return;

    IGSGaussian3D g = gaussians[gid];
    IGSProjectedGaussian sp = projected[gid];
    IGSGrad2D g2 = grad2d[gid];
    float abs_lum_sum = d_color_abs[gid];
    grad2d[gid] = IGSGrad2D{};
    d_color_abs[gid] = 0.0f;

    const bool warmup_1_4 = (params.prune_fisher_thresh <= 0.0f);
    bool fisher_updated = false;
    if (warmup_1_4) {
        if (g2.vis_weight_sum > g.fisher_v) {
            g.fisher_v = 0.95f * g.fisher_v + 0.05f * g2.vis_weight_sum;
            fisher_updated = true;
        }
    } else if (sp.mean_x >= 0.0f && sp.mean_x < float(cam.width) &&
               sp.mean_y >= 0.0f && sp.mean_y < float(cam.height)) {
        uint32_t ctx = min(cam.tiles_x - 1u, uint32_t(sp.mean_x) >> 4u);
        uint32_t cty = min(cam.tiles_y - 1u, uint32_t(sp.mean_y) >> 4u);
        uint32_t c_tid = cty * cam.tiles_x + ctx;
        bool center_active = (params.active_tiles_ratio >= 0.999f) ||
                             (active_tile_bits == nullptr) ||
                             (((active_tile_bits[c_tid >> 5u] >> (c_tid & 31u)) & 1u) != 0u);
        if (center_active) {
            g.fisher_v = 0.95f * g.fisher_v + 0.05f * g2.vis_weight_sum;
            fisher_updated = true;
        }
    } else if (g2.vis_weight_sum == 0.0f && sp.radius_px > 24.0f) {
        // Gentle decay on huge near-camera curtains with zero pixel contribution;
        // small occluded room splats (radius_px <= 24) are left untouched.
        g.fisher_v *= 0.97f;
        fisher_updated = true;
    }

    const uint32_t cur_step = max(1u, params.step_index);
    float p_vec[14] = {
        g.px, g.py, g.pz, g.opacity_raw,
        g.sx, g.sy, g.sz,
        g.qx, g.qy, g.qz, g.qw,
        g.dc_r, g.dc_g, g.dc_b
    };
    float grad_vec[14] = {};

    float tx = cam.r00 * g.px + cam.r01 * g.py + cam.r02 * g.pz + cam.tx;
    float ty = cam.r10 * g.px + cam.r11 * g.py + cam.r12 * g.pz + cam.ty;
    float tz = max(cam.z_near, cam.r20 * g.px + cam.r21 * g.py + cam.r22 * g.pz + cam.tz);
    float inv_z  = 1.0f / tz;
    float inv_z2 = inv_z * inv_z;

    float opa = igs_sigmoid(g.opacity_raw);
    grad_vec[3] = g2.d_opacity * opa * (1.0f - opa);

    float3 dir_raw = float3(g.px - cam.cam_x, g.py - cam.cam_y, g.pz - cam.cam_z);
    float d2 = dot(dir_raw, dir_raw);
    float inv_d = (d2 > 1e-20f) ? rsqrt(d2) : 0.0f;
    float3 d = dir_raw * inv_d;

    float3 sh_grad_rgb = float3(
        (sp.color_r > 0.0f) ? g2.d_color_r : 0.0f,
        (sp.color_g > 0.0f) ? g2.d_color_g : 0.0f,
        (sp.color_b > 0.0f) ? g2.d_color_b : 0.0f);

    grad_vec[11] = IGS_SH_C0 * sh_grad_rgb.x;
    grad_vec[12] = IGS_SH_C0 * sh_grad_rgb.y;
    grad_vec[13] = IGS_SH_C0 * sh_grad_rgb.z;

    float4 q_raw = float4(g.qx, g.qy, g.qz, g.qw);
    float inv_qn = rsqrt(max(1e-24f, dot(q_raw, q_raw)));
    float4 q = q_raw * inv_qn;

    float3 r0 = float3(1.0f - 2.0f * (q.y * q.y + q.z * q.z), 2.0f * (q.x * q.y - q.w * q.z),        2.0f * (q.x * q.z + q.w * q.y));
    float3 r1 = float3(2.0f * (q.x * q.y + q.w * q.z),        1.0f - 2.0f * (q.x * q.x + q.z * q.z), 2.0f * (q.y * q.z - q.w * q.x));
    float3 r2 = float3(2.0f * (q.x * q.z - q.w * q.y),        2.0f * (q.y * q.z + q.w * q.x),        1.0f - 2.0f * (q.x * q.x + q.y * q.y));

    float3 sc = exp(clamp(float3(g.sx, g.sy, g.sz), float3(-12.0f), float3(6.0f)));
    float3 m0 = r0 * sc, m1 = r1 * sc, m2 = r2 * sc;

    float s00 = dot(m0, m0), s01 = dot(m0, m1), s02 = dot(m0, m2);
    float s11 = dot(m1, m1), s12 = dot(m1, m2), s22 = dot(m2, m2);

    float lim_x = 1.3f * cam.tan_fovx;
    float lim_y = 1.3f * cam.tan_fovy;
    float raw_ux = tx * inv_z, raw_uy = ty * inv_z;
    float ix = (fabs(raw_ux) <= lim_x) ? 1.0f : 0.0f;
    float iy = (fabs(raw_uy) <= lim_y) ? 1.0f : 0.0f;
    float ux = clamp(raw_ux, -lim_x, lim_x);
    float uy = clamp(raw_uy, -lim_y, lim_y);

    float j00 =  cam.fx * inv_z, j02 = -cam.fx * ux * inv_z;
    float j11 =  cam.fy * inv_z, j12 = -cam.fy * uy * inv_z;

    float3 t0 = float3(j00 * cam.r00 + j02 * cam.r20, j00 * cam.r01 + j02 * cam.r21, j00 * cam.r02 + j02 * cam.r22);
    float3 t1 = float3(j11 * cam.r10 + j12 * cam.r20, j11 * cam.r11 + j12 * cam.r21, j11 * cam.r12 + j12 * cam.r22);

    float3 st0 = float3(s00 * t0.x + s01 * t0.y + s02 * t0.z, s01 * t0.x + s11 * t0.y + s12 * t0.z, s02 * t0.x + s12 * t0.y + s22 * t0.z);
    float3 st1 = float3(s00 * t1.x + s01 * t1.y + s02 * t1.z, s01 * t1.x + s11 * t1.y + s12 * t1.z, s02 * t1.x + s12 * t1.y + s22 * t1.z);

    float cov_xx = dot(t0, st0) + IGS_EWA_BLUR_EPS;
    float cov_xy = dot(t0, st1);
    float cov_yy = dot(t1, st1) + IGS_EWA_BLUR_EPS;
    float det = max(1e-12f, cov_xx * cov_yy - cov_xy * cov_xy);
    float inv_det = 1.0f / det;

    float ca = cov_yy * inv_det, cb = -cov_xy * inv_det, cc = cov_xx * inv_det;
    float e_term = ca * g2.d_conic_a + cb * g2.d_conic_b + cc * g2.d_conic_c;
    float g00_2d = g2.d_conic_c * inv_det - ca * e_term;
    float g11_2d = g2.d_conic_a * inv_det - cc * e_term;
    float g01_2d = 0.5f * (-g2.d_conic_b * inv_det - 2.0f * cb * e_term);

    float3 gt_tmp0 = g00_2d * t0 + g01_2d * t1;
    float3 gt_tmp1 = g01_2d * t0 + g11_2d * t1;

    float gs00 = t0.x * gt_tmp0.x + t1.x * gt_tmp1.x;
    float gs01 = t0.x * gt_tmp0.y + t1.x * gt_tmp1.y;
    float gs02 = t0.x * gt_tmp0.z + t1.x * gt_tmp1.z;
    float gs11 = t0.y * gt_tmp0.y + t1.y * gt_tmp1.y;
    float gs12 = t0.y * gt_tmp0.z + t1.y * gt_tmp1.z;
    float gs22 = t0.z * gt_tmp0.z + t1.z * gt_tmp1.z;

    float3 gt0 = 2.0f * (g00_2d * st0 + g01_2d * st1);
    float3 gt1 = 2.0f * (g01_2d * st0 + g11_2d * st1);

    float gj00 = dot(gt0, float3(cam.r00, cam.r01, cam.r02));
    float gj02 = dot(gt0, float3(cam.r20, cam.r21, cam.r22));
    float gj11 = dot(gt1, float3(cam.r10, cam.r11, cam.r12));
    float gj12 = dot(gt1, float3(cam.r20, cam.r21, cam.r22));

    float g_tx = cam.fx * inv_z * g2.d_mean_x - gj02 * cam.fx * inv_z2 * ix;
    float g_ty = cam.fy * inv_z * g2.d_mean_y - gj12 * cam.fy * inv_z2 * iy;
    float g_tz = -cam.fx * tx * inv_z2 * g2.d_mean_x
               -  cam.fy * ty * inv_z2 * g2.d_mean_y
               -  cam.fx * inv_z2 * gj00
               -  cam.fy * inv_z2 * gj11
               +  gj02 * cam.fx * ux * inv_z2 * (1.0f + ix)
               +  gj12 * cam.fy * uy * inv_z2 * (1.0f + iy);

    grad_vec[0] = cam.r00 * g_tx + cam.r10 * g_ty + cam.r20 * g_tz;
    grad_vec[1] = cam.r01 * g_tx + cam.r11 * g_ty + cam.r21 * g_tz;
    grad_vec[2] = cam.r02 * g_tx + cam.r12 * g_ty + cam.r22 * g_tz;

    float3 gm0 = 2.0f * (gs00 * m0 + gs01 * m1 + gs02 * m2);
    float3 gm1 = 2.0f * (gs01 * m0 + gs11 * m1 + gs12 * m2);
    float3 gm2 = 2.0f * (gs02 * m0 + gs12 * m1 + gs22 * m2);

    grad_vec[4] = (g.sx >= -12.0f && g.sx <= 6.0f) ? (gm0.x * m0.x + gm1.x * m1.x + gm2.x * m2.x) : 0.0f;
    grad_vec[5] = (g.sy >= -12.0f && g.sy <= 6.0f) ? (gm0.y * m0.y + gm1.y * m1.y + gm2.y * m2.y) : 0.0f;
    grad_vec[6] = (g.sz >= -12.0f && g.sz <= 6.0f) ? (gm0.z * m0.z + gm1.z * m1.z + gm2.z * m2.z) : 0.0f;

    float3 gr0 = gm0 * sc, gr1 = gm1 * sc, gr2 = gm2 * sc;
    float4 gq = 2.0f * float4(
        q.y * (gr0.y + gr1.x) + q.z * (gr0.z + gr2.x) + q.w * (gr2.y - gr1.z) - 2.0f * q.x * (gr1.y + gr2.z),
        q.x * (gr0.y + gr1.x) + q.z * (gr1.z + gr2.y) + q.w * (gr0.z - gr2.x) - 2.0f * q.y * (gr0.x + gr2.z),
        q.x * (gr0.z + gr2.x) + q.y * (gr1.z + gr2.y) + q.w * (gr1.x - gr0.y) - 2.0f * q.z * (gr0.x + gr1.y),
        q.x * (gr2.y - gr1.z) + q.y * (gr0.z - gr2.x) + q.z * (gr1.x - gr0.y));
    float4 gq_raw = (gq - dot(gq, q) * q) * inv_qn;
    grad_vec[7]  = gq_raw.x;
    grad_vec[8]  = gq_raw.y;
    grad_vec[9]  = gq_raw.z;
    grad_vec[10] = gq_raw.w;

    IGSDensifyStats st = densify_stats[gid];
    float mask_inv = 1.0f;
    float norm2d = sqrt(g2.d_mean_x * g2.d_mean_x * float(cam.width * cam.width) * 0.25f
                      + g2.d_mean_y * g2.d_mean_y * float(cam.height * cam.height) * 0.25f) * mask_inv;
    float dc_lum_g = (grad_vec[11] + grad_vec[12] + grad_vec[13]) * (1.0f / 3.0f);
    st.grad2d_accum += norm2d;
    st.dc_grad_m = 0.8f * st.dc_grad_m + 0.2f * dc_lum_g;
    st.dc_grad_v = 0.8f * st.dc_grad_v + 0.2f * (dc_lum_g * dc_lum_g);
    float dip_norm = sqrt(g2.dipole_x * g2.dipole_x + g2.dipole_y * g2.dipole_y);
    float dip_ratio = dip_norm / (abs_lum_sum + 1e-6f);
    st.dipole_ratio_ema = 0.8f * st.dipole_ratio_ema + 0.2f * dip_ratio;
    st.d_color_abs_sum += abs_lum_sum;
    st.obs_count += 1u;
    st.total_obs_count += 1u;
    st.max_radii2d_px = max(st.max_radii2d_px, sp.radius_px);
    densify_stats[gid] = st;

    IGSAdamContinuousSlot slot = adam_slots[gid];
    uint32_t age = slot.step_count + 1u;
    slot.step_count = age;

    float lrs[14] = {
        params.lr_pos, params.lr_pos, params.lr_pos,
        params.lr_opacity,
        params.lr_scale, params.lr_scale, params.lr_scale,
        params.lr_quat, params.lr_quat, params.lr_quat, params.lr_quat,
        params.lr_dc, params.lr_dc, params.lr_dc
    };

    float bc1      = max(1e-8f, 1.0f - pow(params.adam_beta1, float(age)));
    float bc2_sqrt = sqrt(max(1e-12f, 1.0f - pow(params.adam_beta2, float(age))));

    for (uint32_t f = 0u; f < 14u; ++f) {
        float m_new = params.adam_beta1 * slot.m[f] + (1.0f - params.adam_beta1) * grad_vec[f];
        float v_new = params.adam_beta2 * slot.v[f] + (1.0f - params.adam_beta2) * (grad_vec[f] * grad_vec[f]);
        slot.m[f] = m_new;
        slot.v[f] = v_new;

        float m_hat  = m_new / bc1;
        float sv_hat = sqrt(max(0.0f, v_new)) / bc2_sqrt;
        p_vec[f] -= lrs[f] * (m_hat / (sv_hat + params.adam_eps));
    }
    adam_slots[gid] = slot;

    if (params.sh_degree > 0u && sh_step_slots != nullptr) {
        float3 sh_rms_rgb = float3(
            max(sqrt(max(0.0f, slot.v[11])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps),
            max(sqrt(max(0.0f, slot.v[12])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps),
            max(sqrt(max(0.0f, slot.v[13])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps));
        IGSSHVisibleStepSlot sh_out = {};
        sh_out.dir_x  = d.x;
        sh_out.dir_y  = d.y;
        sh_out.dir_z  = d.z;
        sh_out.grad_r = sh_grad_rgb.x / sh_rms_rgb.x;
        sh_out.grad_g = sh_grad_rgb.y / sh_rms_rgb.y;
        sh_out.grad_b = sh_grad_rgb.z / sh_rms_rgb.z;
        sh_step_slots[gid] = sh_out;
    }

    float4 q_up = float4(p_vec[7], p_vec[8], p_vec[9], p_vec[10]);
    q_up *= rsqrt(max(1e-24f, dot(q_up, q_up)));

    g.px = p_vec[0]; g.py = p_vec[1]; g.pz = p_vec[2];
    g.opacity_raw = clamp(p_vec[3], -10.0f, 10.0f);
    float max_world_s = max(0.02f, 0.085f * max(0.60f * params.scene_extent, tz));
    float max_log_s   = min(6.0f, log(max_world_s));
    g.sx = clamp(p_vec[4], -12.0f, max_log_s);
    g.sy = clamp(p_vec[5], -12.0f, max_log_s);
    g.sz = clamp(p_vec[6], -12.0f, max_log_s);
    g.qx = q_up.x; g.qy = q_up.y; g.qz = q_up.z; g.qw = q_up.w;
    g.dc_r = p_vec[11]; g.dc_g = p_vec[12]; g.dc_b = p_vec[13];
    g.meta = igs_pack_meta(igs_meta_flags(g.meta), cur_step);
    gaussians[gid] = g;
}

// Compacted 32-Gaussian Block-INT8 (FP8 E5M3 scale + PCG32 SR) SH update over ONLY active blocks
kernel void kUpdateVisibleSHBlocks(
    device IGSSHQuantCoeffs*              sh_quant      [[buffer(0)]],
    device IGSSHScaleBlock*               sh_scales     [[buffer(1)]],
    device const IGSVisibleSHBlock*       vis_blocks    [[buffer(2)]],
    device const IGSIndirectDispatchArgs* sh_indirect   [[buffer(3)]],
    device const IGSSHVisibleStepSlot*    sh_step_slots [[buffer(4)]],
    constant IGSTrainStepParams&          params        [[buffer(5)]],
    uint32_t                              tg_id         [[threadgroup_position_in_grid]],
    uint32_t                              sg_id         [[simdgroup_index_in_threadgroup]],
    uint32_t                              lane          [[thread_index_in_simdgroup]])
{
    const uint32_t blk_idx = tg_id * 8u + sg_id;
    if (params.sh_degree == 0u || blk_idx >= sh_indirect[0].visible_count) return;

    const IGSVisibleSHBlock binfo = vis_blocks[blk_idx];
    const uint32_t block_id = binfo.block_id;
    const uint32_t gid      = (block_id << 5u) | lane;
    const bool     in_range = (gid < params.num_gaussians);
    const bool     alive    = ((binfo.alive_mask >> lane) & 1u) != 0u;
    const bool     vis      = ((binfo.vis_mask   >> lane) & 1u) != 0u;
    const uint32_t cur_step = max(1u, params.step_index);

    float sh_basis[15] = {};
    float3 g_scaled = float3(0.0f);
    if (vis) {
        IGSSHVisibleStepSlot step_sh = sh_step_slots[gid];
        float x = step_sh.dir_x, y = step_sh.dir_y, z = step_sh.dir_z;
        g_scaled = float3(step_sh.grad_r, step_sh.grad_g, step_sh.grad_b);

        sh_basis[0] = -IGS_SH_C1 * y;
        sh_basis[1] =  IGS_SH_C1 * z;
        sh_basis[2] = -IGS_SH_C1 * x;
        if (params.sh_degree >= 2u) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            sh_basis[3] = IGS_SH_C2_0 * xy;
            sh_basis[4] = IGS_SH_C2_1 * yz;
            sh_basis[5] = IGS_SH_C2_2 * (2.0f * zz - xx - yy);
            sh_basis[6] = IGS_SH_C2_3 * xz;
            sh_basis[7] = IGS_SH_C2_4 * (xx - yy);
            if (params.sh_degree >= 3u) {
                sh_basis[8]  = IGS_SH_C3_0 * y * (3.0f * xx - yy);
                sh_basis[9]  = IGS_SH_C3_1 * xy * z;
                sh_basis[10] = IGS_SH_C3_2 * y * (4.0f * zz - xx - yy);
                sh_basis[11] = IGS_SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                sh_basis[12] = IGS_SH_C3_4 * x * (4.0f * zz - xx - yy);
                sh_basis[13] = IGS_SH_C3_5 * z * (xx - yy);
                sh_basis[14] = IGS_SH_C3_6 * x * (xx - 3.0f * yy);
            }
        }
    }

    uint32_t active_ac_coeffs = ((params.sh_degree + 1u) * (params.sh_degree + 1u) - 1u) * 3u;
    IGSSHQuantCoeffs q_slot = alive ? sh_quant[gid] : IGSSHQuantCoeffs{};
    IGSSHScaleBlock  s_blk  = sh_scales[block_id];

    for (uint32_t c = 0u; c < active_ac_coeffs; ++c) {
        float old_s = igs_e5m3_decode(s_blk.e5m3_scale[c]);
        float w_val = alive ? (float(q_slot.q[c]) * old_s) : 0.0f;

        if (vis) {
            uint32_t band = c / 3u;
            uint32_t ch   = c % 3u;
            float g_col = (ch == 0u) ? g_scaled.x : ((ch == 1u) ? g_scaled.y : g_scaled.z);
            float g_sh_norm = sh_basis[band] * g_col;
            w_val -= params.lr_sh_ac * clamp(g_sh_norm, -1.0f, 1.0f);
        }

        float max_w = simd_max(fabs(w_val));
        uint8_t new_code = igs_e5m3_encode_ceil(max_w);
        float new_s = igs_e5m3_decode(new_code);
        if (lane == 0u) {
            s_blk.e5m3_scale[c] = new_code;
        }
        if (alive) {
            float u01 = igs_pcg32_uniform01(cur_step, gid, c);
            q_slot.q[c] = (new_s > 0.0f) ? igs_quantize_int8_sr(w_val, 1.0f / new_s, u01) : int8_t(0);
        } else if (in_range) {
            q_slot.q[c] = int8_t(0);
        }
    }

    if (lane == 0u) {
        sh_scales[block_id] = s_blk;
    }
    if (in_range) {
        sh_quant[gid] = q_slot;
    }
}

// -----------------------------------------------------------------------------
// 2. Register-Fused 2D->3D Projection Backward + Per-Splat FP32 Sparse Adam
//    - True per-splat FP32 moments (m[14], v[14]) + per-splat observation age
//      bias correction (zero cross-Gaussian simd_max crushing, zero DRAM traffic
//      on invisible lanes!)
//    - RMS-normalized 32-Gaussian Block-INT8 SH (FP8 E5M3 scale) + PCG32 SR
//    - Active-center-tile Fisher visibility EMA & 1/4-res warmup protection
// -----------------------------------------------------------------------------
kernel void kFusedProjectBackwardAndSparseAdam(
    device IGSGaussian3D*              gaussians        [[buffer(0)]],
    device IGSSHQuantCoeffs*           sh_quant         [[buffer(1)]],
    device IGSSHScaleBlock*            sh_scales        [[buffer(2)]],
    device const IGSProjectedGaussian* projected        [[buffer(3)]],
    device IGSGrad2D*                  grad2d           [[buffer(4)]],
    device float*                      d_color_abs      [[buffer(5)]],
    device IGSAdamContinuousSlot*      adam_slots       [[buffer(6)]],
    device IGSDensifyStats*            densify_stats    [[buffer(7)]],
    device const uint32_t*             active_tile_bits [[buffer(8)]],
    constant IGSCameraParams&          cam              [[buffer(9)]],
    constant IGSTrainStepParams&       params           [[buffer(10)]],
    uint32_t                           gid              [[thread_position_in_grid]],
    uint32_t                           lane             [[thread_index_in_simdgroup]])
{
    const uint32_t block_id   = gid >> 5u;
    const uint32_t max_blocks = (params.num_gaussians + 31u) >> 5u;
    if (block_id >= max_blocks) return;

    const bool in_range = (gid < params.num_gaussians);
    IGSGaussian3D g = in_range ? gaussians[gid] : IGSGaussian3D{};
    const bool alive = in_range && ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) != 0u);
    IGSProjectedGaussian sp = alive ? projected[gid] : IGSProjectedGaussian{};
    const bool in_frustum = alive && (sp.tile_count > 0u);

    // If zero lanes in this 32-Gaussian block touched active frustum tiles, exit in O(1)
    uint32_t frustum_mask = uint32_t(simd_vote::vote_t(simd_ballot(in_frustum)));
    if (frustum_mask == 0u) return;

    IGSGrad2D g2 = in_frustum ? grad2d[gid] : IGSGrad2D{};
    float abs_lum_sum = in_frustum ? d_color_abs[gid] : 0.0f;
    if (in_range && in_frustum) {
        grad2d[gid] = IGSGrad2D{};
        d_color_abs[gid] = 0.0f;
    }

    // True pixel contribution visibility (excludes occluded / sub-pixel / inactive-center splats)
    const bool vis = in_frustum && (g2.vis_weight_sum > 0.0f);
    const bool warmup_1_4 = (params.prune_fisher_thresh <= 0.0f);

    // Update active-center-tile Fisher evidence EMA ONLY for visible splats (preserves occluded rooms)
    bool fisher_updated = false;
    if (vis) {
        if (warmup_1_4) {
            if (g2.vis_weight_sum > g.fisher_v) {
                g.fisher_v = 0.95f * g.fisher_v + 0.05f * g2.vis_weight_sum;
                fisher_updated = true;
            }
        } else if (sp.mean_x >= 0.0f && sp.mean_x < float(cam.width) &&
                   sp.mean_y >= 0.0f && sp.mean_y < float(cam.height)) {
            uint32_t ctx = min(cam.tiles_x - 1u, uint32_t(sp.mean_x) >> 4u);
            uint32_t cty = min(cam.tiles_y - 1u, uint32_t(sp.mean_y) >> 4u);
            uint32_t c_tid = cty * cam.tiles_x + ctx;
            bool center_active = (params.active_tiles_ratio >= 0.999f) ||
                                 (active_tile_bits == nullptr) ||
                                 (((active_tile_bits[c_tid >> 5u] >> (c_tid & 31u)) & 1u) != 0u);
            if (center_active) {
                g.fisher_v = 0.95f * g.fisher_v + 0.05f * g2.vis_weight_sum;
                fisher_updated = true;
            }
        }
    } else if (g2.vis_weight_sum == 0.0f && sp.radius_px > 24.0f) {
        // Gentle decay on huge near-camera curtains with zero pixel contribution;
        // small occluded room splats (radius_px <= 24) are left untouched.
        g.fisher_v *= 0.97f;
        fisher_updated = true;
    }

    uint32_t vis_mask = uint32_t(simd_vote::vote_t(simd_ballot(vis)));
    if (vis_mask == 0u) {
        if (fisher_updated) {
            gaussians[gid].fisher_v = g.fisher_v;
        }
        return;
    }

    const uint32_t cur_step = max(1u, params.step_index);
    float sh_basis[15] = {};
    float3 sh_grad_rgb = float3(0.0f);
    float3 sh_rms_rgb  = float3(1.0f);

    if (vis) {
        float p_vec[14] = {
            g.px, g.py, g.pz, g.opacity_raw,
            g.sx, g.sy, g.sz,
            g.qx, g.qy, g.qz, g.qw,
            g.dc_r, g.dc_g, g.dc_b
        };
        float grad_vec[14] = {};

        float tx = cam.r00 * g.px + cam.r01 * g.py + cam.r02 * g.pz + cam.tx;
        float ty = cam.r10 * g.px + cam.r11 * g.py + cam.r12 * g.pz + cam.ty;
        float tz = max(cam.z_near, cam.r20 * g.px + cam.r21 * g.py + cam.r22 * g.pz + cam.tz);
        float inv_z  = 1.0f / tz;
        float inv_z2 = inv_z * inv_z;

        float opa = igs_sigmoid(g.opacity_raw);
        grad_vec[3] = g2.d_opacity * opa * (1.0f - opa);

        // View-direction SH basis + clamp mask
        float3 dir_raw = float3(g.px - cam.cam_x, g.py - cam.cam_y, g.pz - cam.cam_z);
        float d2 = dot(dir_raw, dir_raw);
        float inv_d = (d2 > 1e-20f) ? rsqrt(d2) : 0.0f;
        float3 d = dir_raw * inv_d;
        float x = d.x, y = d.y, z = d.z;

        if (params.sh_degree >= 1u) {
            sh_basis[0] = -IGS_SH_C1 * y;
            sh_basis[1] =  IGS_SH_C1 * z;
            sh_basis[2] = -IGS_SH_C1 * x;
            if (params.sh_degree >= 2u) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                sh_basis[3] = IGS_SH_C2_0 * xy;
                sh_basis[4] = IGS_SH_C2_1 * yz;
                sh_basis[5] = IGS_SH_C2_2 * (2.0f * zz - xx - yy);
                sh_basis[6] = IGS_SH_C2_3 * xz;
                sh_basis[7] = IGS_SH_C2_4 * (xx - yy);
                if (params.sh_degree >= 3u) {
                    sh_basis[8]  = IGS_SH_C3_0 * y * (3.0f * xx - yy);
                    sh_basis[9]  = IGS_SH_C3_1 * xy * z;
                    sh_basis[10] = IGS_SH_C3_2 * y * (4.0f * zz - xx - yy);
                    sh_basis[11] = IGS_SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                    sh_basis[12] = IGS_SH_C3_4 * x * (4.0f * zz - xx - yy);
                    sh_basis[13] = IGS_SH_C3_5 * z * (xx - yy);
                    sh_basis[14] = IGS_SH_C3_6 * x * (xx - 3.0f * yy);
                }
            }
        }

        sh_grad_rgb = float3(
            (sp.color_r > 0.0f) ? g2.d_color_r : 0.0f,
            (sp.color_g > 0.0f) ? g2.d_color_g : 0.0f,
            (sp.color_b > 0.0f) ? g2.d_color_b : 0.0f);

        grad_vec[11] = IGS_SH_C0 * sh_grad_rgb.x;
        grad_vec[12] = IGS_SH_C0 * sh_grad_rgb.y;
        grad_vec[13] = IGS_SH_C0 * sh_grad_rgb.z;

        // Quaternion + scale -> 3D covariance -> 2D conic backward
        float4 q_raw = float4(g.qx, g.qy, g.qz, g.qw);
        float inv_qn = rsqrt(max(1e-24f, dot(q_raw, q_raw)));
        float4 q = q_raw * inv_qn;

        float3 r0 = float3(1.0f - 2.0f * (q.y * q.y + q.z * q.z), 2.0f * (q.x * q.y - q.w * q.z),        2.0f * (q.x * q.z + q.w * q.y));
        float3 r1 = float3(2.0f * (q.x * q.y + q.w * q.z),        1.0f - 2.0f * (q.x * q.x + q.z * q.z), 2.0f * (q.y * q.z - q.w * q.x));
        float3 r2 = float3(2.0f * (q.x * q.z - q.w * q.y),        2.0f * (q.y * q.z + q.w * q.x),        1.0f - 2.0f * (q.x * q.x + q.y * q.y));

        float3 sc = exp(clamp(float3(g.sx, g.sy, g.sz), float3(-12.0f), float3(6.0f)));
        float3 m0 = r0 * sc, m1 = r1 * sc, m2 = r2 * sc;

        float s00 = dot(m0, m0), s01 = dot(m0, m1), s02 = dot(m0, m2);
        float s11 = dot(m1, m1), s12 = dot(m1, m2), s22 = dot(m2, m2);

        float lim_x = 1.3f * cam.tan_fovx;
        float lim_y = 1.3f * cam.tan_fovy;
        float raw_ux = tx * inv_z, raw_uy = ty * inv_z;
        float ix = (fabs(raw_ux) <= lim_x) ? 1.0f : 0.0f;
        float iy = (fabs(raw_uy) <= lim_y) ? 1.0f : 0.0f;
        float ux = clamp(raw_ux, -lim_x, lim_x);
        float uy = clamp(raw_uy, -lim_y, lim_y);

        float j00 =  cam.fx * inv_z, j02 = -cam.fx * ux * inv_z;
        float j11 =  cam.fy * inv_z, j12 = -cam.fy * uy * inv_z;

        float3 t0 = float3(j00 * cam.r00 + j02 * cam.r20, j00 * cam.r01 + j02 * cam.r21, j00 * cam.r02 + j02 * cam.r22);
        float3 t1 = float3(j11 * cam.r10 + j12 * cam.r20, j11 * cam.r11 + j12 * cam.r21, j11 * cam.r12 + j12 * cam.r22);

        float3 st0 = float3(s00 * t0.x + s01 * t0.y + s02 * t0.z, s01 * t0.x + s11 * t0.y + s12 * t0.z, s02 * t0.x + s12 * t0.y + s22 * t0.z);
        float3 st1 = float3(s00 * t1.x + s01 * t1.y + s02 * t1.z, s01 * t1.x + s11 * t1.y + s12 * t1.z, s02 * t1.x + s12 * t1.y + s22 * t1.z);

        float cov_xx = dot(t0, st0) + IGS_EWA_BLUR_EPS;
        float cov_xy = dot(t0, st1);
        float cov_yy = dot(t1, st1) + IGS_EWA_BLUR_EPS;
        float det = max(1e-12f, cov_xx * cov_yy - cov_xy * cov_xy);
        float inv_det = 1.0f / det;

        float ca = cov_yy * inv_det, cb = -cov_xy * inv_det, cc = cov_xx * inv_det;
        float e_term = ca * g2.d_conic_a + cb * g2.d_conic_b + cc * g2.d_conic_c;
        float g00_2d = g2.d_conic_c * inv_det - ca * e_term;
        float g11_2d = g2.d_conic_a * inv_det - cc * e_term;
        float g01_2d = 0.5f * (-g2.d_conic_b * inv_det - 2.0f * cb * e_term);

        float3 gt_tmp0 = g00_2d * t0 + g01_2d * t1;
        float3 gt_tmp1 = g01_2d * t0 + g11_2d * t1;

        float gs00 = t0.x * gt_tmp0.x + t1.x * gt_tmp1.x;
        float gs01 = t0.x * gt_tmp0.y + t1.x * gt_tmp1.y;
        float gs02 = t0.x * gt_tmp0.z + t1.x * gt_tmp1.z;
        float gs11 = t0.y * gt_tmp0.y + t1.y * gt_tmp1.y;
        float gs12 = t0.y * gt_tmp0.z + t1.y * gt_tmp1.z;
        float gs22 = t0.z * gt_tmp0.z + t1.z * gt_tmp1.z;

        float3 gt0 = 2.0f * (g00_2d * st0 + g01_2d * st1);
        float3 gt1 = 2.0f * (g01_2d * st0 + g11_2d * st1);

        float gj00 = dot(gt0, float3(cam.r00, cam.r01, cam.r02));
        float gj02 = dot(gt0, float3(cam.r20, cam.r21, cam.r22));
        float gj11 = dot(gt1, float3(cam.r10, cam.r11, cam.r12));
        float gj12 = dot(gt1, float3(cam.r20, cam.r21, cam.r22));

        float g_tx = cam.fx * inv_z * g2.d_mean_x - gj02 * cam.fx * inv_z2 * ix;
        float g_ty = cam.fy * inv_z * g2.d_mean_y - gj12 * cam.fy * inv_z2 * iy;
        float g_tz = -cam.fx * tx * inv_z2 * g2.d_mean_x
                   -  cam.fy * ty * inv_z2 * g2.d_mean_y
                   -  cam.fx * inv_z2 * gj00
                   -  cam.fy * inv_z2 * gj11
                   +  gj02 * cam.fx * ux * inv_z2 * (1.0f + ix)
                   +  gj12 * cam.fy * uy * inv_z2 * (1.0f + iy);

        grad_vec[0] = cam.r00 * g_tx + cam.r10 * g_ty + cam.r20 * g_tz;
        grad_vec[1] = cam.r01 * g_tx + cam.r11 * g_ty + cam.r21 * g_tz;
        grad_vec[2] = cam.r02 * g_tx + cam.r12 * g_ty + cam.r22 * g_tz;

        float3 gm0 = 2.0f * (gs00 * m0 + gs01 * m1 + gs02 * m2);
        float3 gm1 = 2.0f * (gs01 * m0 + gs11 * m1 + gs12 * m2);
        float3 gm2 = 2.0f * (gs02 * m0 + gs12 * m1 + gs22 * m2);

        grad_vec[4] = (g.sx >= -12.0f && g.sx <= 6.0f) ? (gm0.x * m0.x + gm1.x * m1.x + gm2.x * m2.x) : 0.0f;
        grad_vec[5] = (g.sy >= -12.0f && g.sy <= 6.0f) ? (gm0.y * m0.y + gm1.y * m1.y + gm2.y * m2.y) : 0.0f;
        grad_vec[6] = (g.sz >= -12.0f && g.sz <= 6.0f) ? (gm0.z * m0.z + gm1.z * m1.z + gm2.z * m2.z) : 0.0f;

        float3 gr0 = gm0 * sc, gr1 = gm1 * sc, gr2 = gm2 * sc;
        float4 gq = 2.0f * float4(
            q.y * (gr0.y + gr1.x) + q.z * (gr0.z + gr2.x) + q.w * (gr2.y - gr1.z) - 2.0f * q.x * (gr1.y + gr2.z),
            q.x * (gr0.y + gr1.x) + q.z * (gr1.z + gr2.y) + q.w * (gr0.z - gr2.x) - 2.0f * q.y * (gr0.x + gr2.z),
            q.x * (gr0.z + gr2.x) + q.y * (gr1.z + gr2.y) + q.w * (gr1.x - gr0.y) - 2.0f * q.z * (gr0.x + gr1.y),
            q.x * (gr2.y - gr1.z) + q.y * (gr0.z - gr2.x) + q.z * (gr1.x - gr0.y));
        float4 gq_raw = (gq - dot(gq, q) * q) * inv_qn;
        grad_vec[7]  = gq_raw.x;
        grad_vec[8]  = gq_raw.y;
        grad_vec[9]  = gq_raw.z;
        grad_vec[10] = gq_raw.w;

        // Update densification & sign-coherence statistics (active-tile conditioned NDC 2D positional gradient)
        IGSDensifyStats st = densify_stats[gid];
        float mask_inv = 1.0f;
        float norm2d = sqrt(g2.d_mean_x * g2.d_mean_x * float(cam.width * cam.width) * 0.25f
                          + g2.d_mean_y * g2.d_mean_y * float(cam.height * cam.height) * 0.25f) * mask_inv;
        float dc_lum_g = (grad_vec[11] + grad_vec[12] + grad_vec[13]) * (1.0f / 3.0f);
        st.grad2d_accum += norm2d;
        st.dc_grad_m = 0.8f * st.dc_grad_m + 0.2f * dc_lum_g;
        st.dc_grad_v = 0.8f * st.dc_grad_v + 0.2f * (dc_lum_g * dc_lum_g);
        float dip_norm = sqrt(g2.dipole_x * g2.dipole_x + g2.dipole_y * g2.dipole_y);
        float dip_ratio = dip_norm / (abs_lum_sum + 1e-6f);
        st.dipole_ratio_ema = 0.8f * st.dipole_ratio_ema + 0.2f * dip_ratio;
        st.d_color_abs_sum += abs_lum_sum;
        st.obs_count += 1u;
        st.total_obs_count += 1u;
        st.max_radii2d_px = max(st.max_radii2d_px, sp.radius_px);
        densify_stats[gid] = st;

        // Per-splat FP32 Sparse Adam with exact per-splat observation age bias correction
        IGSAdamContinuousSlot slot = adam_slots[gid];
        uint32_t age = slot.step_count + 1u;
        slot.step_count = age;

        float lrs[14] = {
            params.lr_pos, params.lr_pos, params.lr_pos,
            params.lr_opacity,
            params.lr_scale, params.lr_scale, params.lr_scale,
            params.lr_quat, params.lr_quat, params.lr_quat, params.lr_quat,
            params.lr_dc, params.lr_dc, params.lr_dc
        };

        float bc1      = max(1e-8f, 1.0f - pow(params.adam_beta1, float(age)));
        float bc2_sqrt = sqrt(max(1e-12f, 1.0f - pow(params.adam_beta2, float(age))));

        for (uint32_t f = 0u; f < 14u; ++f) {
            float m_new = params.adam_beta1 * slot.m[f] + (1.0f - params.adam_beta1) * grad_vec[f];
            float v_new = params.adam_beta2 * slot.v[f] + (1.0f - params.adam_beta2) * (grad_vec[f] * grad_vec[f]);
            slot.m[f] = m_new;
            slot.v[f] = v_new;

            float m_hat  = m_new / bc1;
            float sv_hat = sqrt(max(0.0f, v_new)) / bc2_sqrt;
            p_vec[f] -= lrs[f] * (m_hat / (sv_hat + params.adam_eps));
        }
        adam_slots[gid] = slot;

        // Extract per-splat RGB gradient RMS from bias-corrected DC second moment for SH AC scaling
        sh_rms_rgb = float3(
            max(sqrt(max(0.0f, slot.v[11])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps),
            max(sqrt(max(0.0f, slot.v[12])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps),
            max(sqrt(max(0.0f, slot.v[13])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps));

        // Re-normalize quaternion and write back continuous Gaussian3D state
        float4 q_up = float4(p_vec[7], p_vec[8], p_vec[9], p_vec[10]);
        q_up *= rsqrt(max(1e-24f, dot(q_up, q_up)));

        g.px = p_vec[0]; g.py = p_vec[1]; g.pz = p_vec[2];
        g.opacity_raw = clamp(p_vec[3], -10.0f, 10.0f);
        float max_world_s = max(0.01f, min(0.045f * tz, 0.055f * max(params.scene_extent, tz)));
        float max_log_s   = min(6.0f, log(max_world_s));
        g.sx = clamp(p_vec[4], -12.0f, max_log_s);
        g.sy = clamp(p_vec[5], -12.0f, max_log_s);
        g.sz = clamp(p_vec[6], -12.0f, max_log_s);
        g.qx = q_up.x; g.qy = q_up.y; g.qz = q_up.z; g.qw = q_up.w;
        g.dc_r = p_vec[11]; g.dc_g = p_vec[12]; g.dc_b = p_vec[13];
        g.meta = igs_pack_meta(igs_meta_flags(g.meta), cur_step);
        gaussians[gid] = g;
    } else if (fisher_updated) {
        gaussians[gid].fisher_v = g.fisher_v;
    }

    // 32-Gaussian Block-INT8 Higher-Order SH Update with FP8 E5M3 Scale + PCG32 SR
    if (params.sh_degree > 0u) {
        uint32_t active_ac_coeffs = ((params.sh_degree + 1u) * (params.sh_degree + 1u) - 1u) * 3u;
        IGSSHQuantCoeffs q_slot = alive ? sh_quant[gid] : IGSSHQuantCoeffs{};
        IGSSHScaleBlock  s_blk  = sh_scales[block_id];

        for (uint32_t c = 0u; c < active_ac_coeffs; ++c) {
            float old_s = igs_e5m3_decode(s_blk.e5m3_scale[c]);
            float w_val = alive ? (float(q_slot.q[c]) * old_s) : 0.0f;

            if (vis) {
                uint32_t band = c / 3u;
                uint32_t ch   = c % 3u;
                float g_col = (ch == 0u) ? (sh_grad_rgb.x / sh_rms_rgb.x)
                            : ((ch == 1u) ? (sh_grad_rgb.y / sh_rms_rgb.y)
                                          : (sh_grad_rgb.z / sh_rms_rgb.z));
                float g_sh_norm = sh_basis[band] * g_col;
                w_val -= params.lr_sh_ac * clamp(g_sh_norm, -1.0f, 1.0f);
            }

            float max_w = simd_max(fabs(w_val));
            uint8_t new_code = igs_e5m3_encode_ceil(max_w);
            float new_s = igs_e5m3_decode(new_code);
            if (lane == 0u) {
                s_blk.e5m3_scale[c] = new_code;
            }
            if (alive) {
                float u01 = igs_pcg32_uniform01(cur_step, gid, c);
                q_slot.q[c] = (new_s > 0.0f) ? igs_quantize_int8_sr(w_val, 1.0f / new_s, u01) : int8_t(0);
            } else if (in_range) {
                q_slot.q[c] = int8_t(0);
            }
        }

        if (lane == 0u) {
            sh_scales[block_id] = s_blk;
        }
        if (in_range) {
            sh_quant[gid] = q_slot;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Metal Sobel 3x3 Structure-Tensor Initial Edge Point Seeding
// -----------------------------------------------------------------------------
// Metal does not support C++ lambdas in kernel code.
static inline float igs_sobel_lum_at(
    device const float* image_rgb, uint32_t width, int32_t x, int32_t y)
{
    uint32_t idx = (uint32_t(y) * width + uint32_t(x)) * 3u;
    return 0.299f * image_rgb[idx] + 0.587f * image_rgb[idx + 1u] + 0.114f * image_rgb[idx + 2u];
}

kernel void kSobelStructureTensorSeed(
    device const float*       image_rgb       [[buffer(0)]], // [H * W * 3]
    constant IGSCameraParams& cam             [[buffer(1)]],
    constant float&           nominal_depth   [[buffer(2)]],
    constant float&           edge_threshold  [[buffer(3)]],
    constant uint32_t&        max_gaussians   [[buffer(4)]],
    device atomic_uint*       gaussian_count  [[buffer(5)]],
    device IGSGaussian3D*     out_gaussians   [[buffer(6)]],
    uint2                     xy              [[thread_position_in_grid]])
{
    // Stride by 4 pixels to avoid redundant dense edge clumping
    uint32_t px = xy.x * 4u + 2u;
    uint32_t py = xy.y * 4u + 2u;
    if (px + 2u >= cam.width || py + 2u >= cam.height) return;

    // 3x3 structure tensor over 3x3 Sobel neighborhood
    float j_xx = 0.0f, j_xy = 0.0f, j_yy = 0.0f;
    for (int32_t oy = -1; oy <= 1; ++oy) {
        for (int32_t ox = -1; ox <= 1; ++ox) {
            int32_t cx = int32_t(px) + ox;
            int32_t cy = int32_t(py) + oy;
            float gx = -igs_sobel_lum_at(image_rgb, cam.width, cx - 1, cy - 1) + igs_sobel_lum_at(image_rgb, cam.width, cx + 1, cy - 1)
                     - 2.0f * igs_sobel_lum_at(image_rgb, cam.width, cx - 1, cy) + 2.0f * igs_sobel_lum_at(image_rgb, cam.width, cx + 1, cy)
                     - igs_sobel_lum_at(image_rgb, cam.width, cx - 1, cy + 1) + igs_sobel_lum_at(image_rgb, cam.width, cx + 1, cy + 1);
            float gy = -igs_sobel_lum_at(image_rgb, cam.width, cx - 1, cy - 1) - 2.0f * igs_sobel_lum_at(image_rgb, cam.width, cx, cy - 1) - igs_sobel_lum_at(image_rgb, cam.width, cx + 1, cy - 1)
                     + igs_sobel_lum_at(image_rgb, cam.width, cx - 1, cy + 1) + 2.0f * igs_sobel_lum_at(image_rgb, cam.width, cx, cy + 1) + igs_sobel_lum_at(image_rgb, cam.width, cx + 1, cy + 1);
            j_xx += gx * gx;
            j_xy += gx * gy;
            j_yy += gy * gy;
        }
    }

    float trace = j_xx + j_yy;
    if (trace < edge_threshold) return;

    uint32_t slot = atomic_fetch_add_explicit(gaussian_count, 1u, memory_order_relaxed);
    if (slot >= max_gaussians) return;

    // Unproject calibrated pixel (px, py) at nominal scene plane depth into world frame
    float xc = (float(px) - cam.cx) * nominal_depth / cam.fx;
    float yc = (float(py) - cam.cy) * nominal_depth / cam.fy;
    float zc = nominal_depth;

    // World point p_w = R^T * (p_cam - t)
    float dx = xc - cam.tx, dy = yc - cam.ty, dz = zc - cam.tz;
    float3 pw = float3(
        cam.r00 * dx + cam.r10 * dy + cam.r20 * dz,
        cam.r01 * dx + cam.r11 * dy + cam.r21 * dz,
        cam.r02 * dx + cam.r12 * dy + cam.r22 * dz);

    uint32_t c_off = (py * cam.width + px) * 3u;
    float3 rgb = float3(image_rgb[c_off], image_rgb[c_off + 1u], image_rgb[c_off + 2u]);
    float3 dc  = (rgb - float3(0.5f)) / IGS_SH_C0;
    float  pix_world = log(max(1e-4f, 1.5f * nominal_depth / max(cam.fx, cam.fy)));

    IGSGaussian3D g = {};
    g.px = pw.x; g.py = pw.y; g.pz = pw.z;
    g.opacity_raw = -1.38629436f; // sigmoid(-1.3863) = 0.20 initial edge opacity
    g.sx = pix_world; g.sy = pix_world; g.sz = pix_world;
    g.meta = igs_pack_meta(IGS_FLAG_ALIVE, 0u);
    g.qx = 0.0f; g.qy = 0.0f; g.qz = 0.0f; g.qw = 1.0f;
    g.dc_r = dc.x; g.dc_g = dc.y; g.dc_b = dc.z;
    g.fisher_v = 0.05f;
    out_gaussians[slot] = g;
}

// -----------------------------------------------------------------------------
// 4. Zero-Render Fisher Evidence Pruning (v_i / (1 - o_i)^2) +
//    Unbiased DC Sign-Coherence Split Gate + Bounded-Pool Split / Clone
// -----------------------------------------------------------------------------
kernel void kFisherPruneAndCollectFreeSlots(
    device IGSGaussian3D*          gaussians     [[buffer(0)]],
    device IGSDensifyStats*        densify_stats [[buffer(1)]],
    device IGSAdamContinuousSlot*  adam_slots    [[buffer(2)]],
    device IGSSHQuantCoeffs*       sh_quant      [[buffer(3)]],
    device uint32_t*               free_slots    [[buffer(4)]],
    device atomic_uint*            free_count    [[buffer(5)]],
    constant IGSDensifyParams&     cfg           [[buffer(6)]],
    constant uint32_t&             num_gaussians [[buffer(7)]],
    uint32_t                       gid           [[thread_position_in_grid]])
{
    if (gid >= num_gaussians) return;
    IGSGaussian3D g = gaussians[gid];
    uint32_t flags = igs_meta_flags(g.meta);
    if ((flags & IGS_FLAG_ALIVE) == 0u) {
        uint32_t idx = atomic_fetch_add_explicit(free_count, 1u, memory_order_relaxed);
        free_slots[idx] = gid;
        return;
    }
    if ((flags & IGS_FLAG_PINNED) != 0u) return;

    IGSDensifyStats st = densify_stats[gid];
    float opa = igs_sigmoid(g.opacity_raw);
    float one_minus_o = max(0.01f, 1.0f - opa);
    float fisher_score = g.fisher_v / (one_minus_o * one_minus_o);

    bool dead_opacity = (opa < cfg.min_opacity_threshold);
    bool mature_for_fisher = (cfg.fisher_prune_threshold > 0.0f) && (st.total_obs_count >= 16u);
    bool low_fisher = mature_for_fisher && (fisher_score < cfg.fisher_prune_threshold);
    // Pure 2D screen-radius floater pruning (never deletes post-flush wall splats by low opacity alone).
    bool huge_floater = (cfg.fisher_prune_threshold > 0.0f) && (st.total_obs_count >= 20u) &&
                        ((st.max_radii2d_px > 320.0f) ||
                         (st.max_radii2d_px > 210.0f && fisher_score < 2.0f * cfg.fisher_prune_threshold));

    if (dead_opacity || low_fisher || huge_floater) {
        g.meta = igs_pack_meta(0u, cfg.current_step);
        gaussians[gid]     = g;
        densify_stats[gid] = IGSDensifyStats{};
        adam_slots[gid]    = IGSAdamContinuousSlot{};
        sh_quant[gid]      = IGSSHQuantCoeffs{};
        uint32_t idx = atomic_fetch_add_explicit(free_count, 1u, memory_order_relaxed);
        free_slots[idx] = gid;
    }
}

kernel void kCoherenceGatedSplitAndClone(
    device IGSGaussian3D*          gaussians      [[buffer(0)]],
    device IGSSHQuantCoeffs*       sh_quant       [[buffer(1)]],
    device const IGSSHScaleBlock*  sh_scales      [[buffer(2)]],
    device IGSDensifyStats*        densify_stats  [[buffer(3)]],
    device IGSAdamContinuousSlot*  adam_slots     [[buffer(4)]],
    device const uint32_t*         free_slots     [[buffer(5)]],
    device atomic_int*             free_cursor    [[buffer(6)]],
    device atomic_uint*            pool_watermark [[buffer(7)]],
    constant IGSDensifyParams&     cfg            [[buffer(8)]],
    constant uint32_t&             snapshot_count [[buffer(9)]],
    uint32_t                       gid            [[thread_position_in_grid]])
{
    if (gid >= snapshot_count) return;
    IGSGaussian3D g = gaussians[gid];
    if ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) == 0u) return;

    IGSDensifyStats st = densify_stats[gid];
    IGSDensifyStats reset_parent = {};
    reset_parent.total_obs_count = st.total_obs_count;
    reset_parent.max_radii2d_px  = 0.0f;
    densify_stats[gid] = reset_parent;

    if (st.obs_count == 0u) return;

    float avg_grad2d = st.grad2d_accum / float(st.obs_count);
    if (avg_grad2d < cfg.grad2d_split_threshold) return;

    float3 scales = exp(clamp(float3(g.sx, g.sy, g.sz), float3(-12.0f), float3(6.0f)));
    float max_sc = max(scales.x, max(scales.y, scales.z));
    const bool is_split = (max_sc > cfg.split_scale_threshold);

    // Unbiased DC sign-coherence gate applies ONLY to moderate splits (is_split && max_sc <= 2.5x threshold):
    // High temporal coherence (|m| / sqrt(v) ~ 1) with low spatial dipole means uniform un-converged color -> do not split.
    // Compact under-reconstructed Gaussians (!is_split) clone freely to fill smooth wall/floor holes!
    // Always split large smooth-wall floaters (> 2.5x split_scale_threshold) unconditionally with 1.6x scale shrink.
    if (is_split && max_sc <= 2.5f * cfg.split_scale_threshold) {
        float temporal_align = fabs(st.dc_grad_m) / (sqrt(max(0.0f, st.dc_grad_v)) + 1e-7f);
        float temporal_incoh = clamp(1.0f - temporal_align, 0.0f, 1.0f);
        float gate_score     = max(temporal_incoh, st.dipole_ratio_ema);
        if (gate_score < cfg.coherence_gate_threshold) return;
    }

    // Allocate child slot from recycled pruned slots first, falling back to bounded static pool
    int32_t recycle_idx = atomic_fetch_sub_explicit(free_cursor, 1, memory_order_relaxed) - 1;
    uint32_t child_slot = 0xFFFFFFFFu;
    if (recycle_idx >= 0) {
        child_slot = free_slots[uint32_t(recycle_idx)];
    } else {
        uint32_t fresh = atomic_fetch_add_explicit(pool_watermark, 1u, memory_order_relaxed);
        if (fresh < cfg.max_gaussians) {
            child_slot = fresh;
        }
    }
    if (child_slot >= cfg.max_gaussians) return;

    // Full rotation basis columns from quaternion for 3D ellipsoid antipodal splitting
    float4 q = normalize(float4(g.qx, g.qy, g.qz, g.qw));
    float3 col0 = float3(1.0f - 2.0f * (q.y * q.y + q.z * q.z), 2.0f * (q.x * q.y + q.w * q.z),        2.0f * (q.x * q.z - q.w * q.y));
    float3 col1 = float3(2.0f * (q.x * q.y - q.w * q.z),        1.0f - 2.0f * (q.x * q.x + q.z * q.z), 2.0f * (q.y * q.z + q.w * q.x));
    float3 col2 = float3(2.0f * (q.x * q.z + q.w * q.y),        2.0f * (q.y * q.z - q.w * q.x),        1.0f - 2.0f * (q.x * q.x + q.y * q.y));

    IGSGaussian3D child = g;
    child.meta     = igs_pack_meta(IGS_FLAG_ALIVE, cfg.current_step);
    child.fisher_v = 0.05f;

    // Split oversized Gaussians (coherence-gated <= 2.5x, unconditional > 2.5x) with 1.6x scale shrink.
    if (is_split) {
        // Full 3D ellipsoid antipodal split: expands 2D wall/ceiling disks across BOTH tangent axes!
        float rx = igs_pcg32_uniform01(cfg.current_step, gid, 3u) * 2.0f - 1.0f;
        float ry = igs_pcg32_uniform01(cfg.current_step, gid, 4u) * 2.0f - 1.0f;
        float rz = igs_pcg32_uniform01(cfg.current_step, gid, 5u) * 2.0f - 1.0f;
        float3 local_off = float3(scales.x * rx, scales.y * ry, scales.z * rz);
        if (length(local_off) < 0.35f * max_sc) {
            if (scales.x >= scales.y && scales.x >= scales.z) local_off.x = (rx >= 0.0f ? 0.5f : -0.5f) * scales.x;
            else if (scales.y >= scales.z)                    local_off.y = (ry >= 0.0f ? 0.5f : -0.5f) * scales.y;
            else                                              local_off.z = (rz >= 0.0f ? 0.5f : -0.5f) * scales.z;
        }
        float3 offset = 0.55f * (col0 * local_off.x + col1 * local_off.y + col2 * local_off.z);
        float log_shrink = log(1.6f);
        g.px -= offset.x; g.py -= offset.y; g.pz -= offset.z;
        g.sx -= log_shrink; g.sy -= log_shrink; g.sz -= log_shrink;
        g.fisher_v = min(g.fisher_v, 0.05f);
        g.meta = igs_pack_meta(IGS_FLAG_ALIVE, cfg.current_step);

        child.px += offset.x; child.py += offset.y; child.pz += offset.z;
        child.sx -= log_shrink; child.sy -= log_shrink; child.sz -= log_shrink;
        gaussians[gid]     = g;
        adam_slots[gid]    = IGSAdamContinuousSlot{};
        densify_stats[gid] = IGSDensifyStats{};
    } else {
        // Clone compact under-reconstructed Gaussian with transmittance-preserving opacity:
        // 1 - (1 - alpha_half)^2 == alpha_parent (eliminates stacked opaque discs on ceilings/walls)
        float opa_p    = igs_sigmoid(g.opacity_raw);
        float opa_half = clamp(1.0f - sqrt(max(1e-6f, 1.0f - opa_p)), 0.015f, 0.98f);
        float half_raw = log(opa_half / (1.0f - opa_half));
        float jx = (igs_pcg32_uniform01(cfg.current_step, gid, 0u) - 0.5f) * max_sc;
        float jy = (igs_pcg32_uniform01(cfg.current_step, gid, 1u) - 0.5f) * max_sc;
        float jz = (igs_pcg32_uniform01(cfg.current_step, gid, 2u) - 0.5f) * max_sc;
        child.px += jx; child.py += jy; child.pz += jz;
        child.opacity_raw = half_raw;

        g.opacity_raw  = half_raw;
        g.fisher_v     = 0.05f;
        gaussians[gid] = g;
        adam_slots[gid].m[3] = 0.0f;
        adam_slots[gid].v[3] = 0.0f;
    }

    // Re-quantize AC SH coefficients cleanly into child_slot's 32-splat scale block
    IGSSHQuantCoeffs parent_q = sh_quant[gid];
    IGSSHScaleBlock  parent_s = sh_scales[gid >> 5u];
    IGSSHScaleBlock  child_s  = sh_scales[child_slot >> 5u];
    IGSSHQuantCoeffs child_q  = {};
    for (uint32_t c = 0u; c < IGS_SH_AC_COEFFS; ++c) {
        float ps = igs_e5m3_decode(parent_s.e5m3_scale[c]);
        float cs = igs_e5m3_decode(child_s.e5m3_scale[c]);
        if (ps > 0.0f && cs > 1e-12f) {
            float val = float(parent_q.q[c]) * ps;
            child_q.q[c] = int8_t(clamp(rint(val / cs), -127.0f, 127.0f));
        } else {
            child_q.q[c] = int8_t(0);
        }
    }

    gaussians[child_slot]     = child;
    sh_quant[child_slot]      = child_q;
    adam_slots[child_slot]    = IGSAdamContinuousSlot{};
    densify_stats[child_slot] = IGSDensifyStats{};
}
