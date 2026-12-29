// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "CommonTypes.h"
#include <metal_stdlib>
using namespace metal;

// Evaluate real orthonormal spherical harmonics up to degree 3 using
// FP32 degree-0 DC + 32-Gaussian Block-INT8 (FP8 E5M3 scale) AC bands.
inline float3 igs_eval_sh_block_int8(
    uint32_t sh_degree,
    float3 pos_w,
    float3 cam_pos,
    float3 dc,
    device const IGSSHQuantCoeffs& q_ac,
    device const IGSSHScaleBlock& s_block)
{
    float3 dir_raw = pos_w - cam_pos;
    float d2 = dot(dir_raw, dir_raw);
    float3 d = (d2 > 1e-20f) ? (dir_raw * rsqrt(d2)) : float3(0.0f, 0.0f, 1.0f);

    float3 color = float3(0.5f) + IGS_SH_C0 * dc;
    if (sh_degree == 0u) {
        return max(color, float3(0.0f));
    }

    float basis[15];
    float x = d.x, y = d.y, z = d.z;
    basis[0] = -IGS_SH_C1 * y;
    basis[1] =  IGS_SH_C1 * z;
    basis[2] = -IGS_SH_C1 * x;

    uint32_t num_bands = 3u;
    if (sh_degree >= 2u) {
        float xx = x * x, yy = y * y, zz = z * z;
        float xy = x * y, yz = y * z, xz = x * z;
        basis[3] = IGS_SH_C2_0 * xy;
        basis[4] = IGS_SH_C2_1 * yz;
        basis[5] = IGS_SH_C2_2 * (2.0f * zz - xx - yy);
        basis[6] = IGS_SH_C2_3 * xz;
        basis[7] = IGS_SH_C2_4 * (xx - yy);
        num_bands = 8u;

        if (sh_degree >= 3u) {
            basis[8]  = IGS_SH_C3_0 * y * (3.0f * xx - yy);
            basis[9]  = IGS_SH_C3_1 * xy * z;
            basis[10] = IGS_SH_C3_2 * y * (4.0f * zz - xx - yy);
            basis[11] = IGS_SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
            basis[12] = IGS_SH_C3_4 * x * (4.0f * zz - xx - yy);
            basis[13] = IGS_SH_C3_5 * z * (xx - yy);
            basis[14] = IGS_SH_C3_6 * x * (xx - 3.0f * yy);
            num_bands = 15u;
        }
    }

    for (uint32_t b = 0u; b < num_bands; ++b) {
        uint32_t idx = b * 3u;
        float sr = igs_e5m3_decode(s_block.e5m3_scale[idx + 0u]);
        float sg = igs_e5m3_decode(s_block.e5m3_scale[idx + 1u]);
        float sb = igs_e5m3_decode(s_block.e5m3_scale[idx + 2u]);
        float3 coeff = float3(
            float(q_ac.q[idx + 0u]) * sr,
            float(q_ac.q[idx + 1u]) * sg,
            float(q_ac.q[idx + 2u]) * sb);
        color += basis[b] * coeff;
    }

    return max(color, float3(0.0f));
}

// Exact Schur-complement anisotropic opacity-tight tile bounding box
// Shared identically between Pass 1 (tile count) and Pass 2 (pair emit).
inline void igs_compute_tight_tile_bounds(
    float mean_x, float mean_y,
    float conic_a, float conic_b, float conic_c,
    float opacity, float radius_px,
    uint32_t tiles_x, uint32_t tiles_y,
    thread int32_t& out_tmin_x, thread int32_t& out_tmax_x,
    thread int32_t& out_tmin_y, thread int32_t& out_tmax_y)
{
    float det_c = max(1e-12f, conic_a * conic_c - conic_b * conic_b);
    float inv_det_c = 1.0f / det_c;
    float cov_xx = conic_c * inv_det_c;
    float cov_yy = conic_a * inv_det_c;
    float tau = min(3.33f, sqrt(max(0.0f, 2.0f * log(max(1.0001f, 255.0f * opacity)))));
    float rad_x = min(radius_px, ceil(tau * sqrt(max(0.0f, cov_xx))));
    float rad_y = min(radius_px, ceil(tau * sqrt(max(0.0f, cov_yy))));
    out_tmin_x = max(0, int32_t(floor((mean_x - rad_x) / float(IGS_TILE_SIZE))));
    out_tmax_x = min(int32_t(tiles_x), int32_t(floor((mean_x + rad_x) / float(IGS_TILE_SIZE))) + 1);
    out_tmin_y = max(0, int32_t(floor((mean_y - rad_y) / float(IGS_TILE_SIZE))));
    out_tmax_y = min(int32_t(tiles_y), int32_t(floor((mean_y + rad_y) / float(IGS_TILE_SIZE))) + 1);
}

// Pass 1: Exact calibrated COLMAP (fx, fy, cx, cy) EWA projection + active tile count
kernel void kProjectGaussiansCountTiles(
    device const IGSGaussian3D*        gaussians        [[buffer(0)]],
    device const IGSSHQuantCoeffs*     sh_quant         [[buffer(1)]],
    device const IGSSHScaleBlock*      sh_scales        [[buffer(2)]],
    constant IGSCameraParams&          cam              [[buffer(3)]],
    constant IGSTrainStepParams&       params           [[buffer(4)]],
    device const uint32_t*             active_tile_bits [[buffer(5)]],
    device IGSProjectedGaussian*       out_projected    [[buffer(6)]],
    device uint32_t*                   out_tile_counts  [[buffer(7)]],
    uint32_t                           gid              [[thread_position_in_grid]])
{
    if (gid >= params.num_gaussians) return;

    IGSProjectedGaussian proj = {};
    IGSGaussian3D g = gaussians[gid];
    if ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) == 0u) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    float opa = igs_sigmoid(g.opacity_raw);
    if (opa < IGS_MIN_ALPHA) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    float tx = cam.r00 * g.px + cam.r01 * g.py + cam.r02 * g.pz + cam.tx;
    float ty = cam.r10 * g.px + cam.r11 * g.py + cam.r12 * g.pz + cam.ty;
    float tz = cam.r20 * g.px + cam.r21 * g.py + cam.r22 * g.pz + cam.tz;

    if (tz <= cam.z_near || tz >= cam.z_far) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    float inv_z = 1.0f / tz;
    // Exact calibrated principal point (cx, cy)
    float mean_x = cam.fx * (tx * inv_z) + cam.cx;
    float mean_y = cam.fy * (ty * inv_z) + cam.cy;

    float4 q_raw = float4(g.qx, g.qy, g.qz, g.qw);
    float q_norm2 = dot(q_raw, q_raw);
    if (!(q_norm2 > 1e-24f)) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }
    float4 q = q_raw * rsqrt(q_norm2);
    float x = q.x, y = q.y, z = q.z, w = q.w;

    float3 r0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z),        2.0f * (x * z + w * y));
    float3 r1 = float3(2.0f * (x * y + w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x));
    float3 r2 = float3(2.0f * (x * z - w * y),        2.0f * (y * z + w * x),        1.0f - 2.0f * (x * x + y * y));

    float3 sc = exp(clamp(float3(g.sx, g.sy, g.sz), float3(-12.0f), float3(6.0f)));
    float3 m0 = r0 * sc;
    float3 m1 = r1 * sc;
    float3 m2 = r2 * sc;

    float s00 = dot(m0, m0), s01 = dot(m0, m1), s02 = dot(m0, m2);
    float s11 = dot(m1, m1), s12 = dot(m1, m2), s22 = dot(m2, m2);

    float lim_x = 1.3f * cam.tan_fovx;
    float lim_y = 1.3f * cam.tan_fovy;
    float ux = clamp(tx * inv_z, -lim_x, lim_x);
    float uy = clamp(ty * inv_z, -lim_y, lim_y);

    float j00 =  cam.fx * inv_z;
    float j02 = -cam.fx * ux * inv_z;
    float j11 =  cam.fy * inv_z;
    float j12 = -cam.fy * uy * inv_z;

    float3 t0 = float3(j00 * cam.r00 + j02 * cam.r20,
                       j00 * cam.r01 + j02 * cam.r21,
                       j00 * cam.r02 + j02 * cam.r22);
    float3 t1 = float3(j11 * cam.r10 + j12 * cam.r20,
                       j11 * cam.r11 + j12 * cam.r21,
                       j11 * cam.r12 + j12 * cam.r22);

    float3 st0 = float3(s00 * t0.x + s01 * t0.y + s02 * t0.z,
                        s01 * t0.x + s11 * t0.y + s12 * t0.z,
                        s02 * t0.x + s12 * t0.y + s22 * t0.z);
    float3 st1 = float3(s00 * t1.x + s01 * t1.y + s02 * t1.z,
                        s01 * t1.x + s11 * t1.y + s12 * t1.z,
                        s02 * t1.x + s12 * t1.y + s22 * t1.z);

    float cov_xx = dot(t0, st0) + IGS_EWA_BLUR_EPS;
    float cov_xy = dot(t0, st1);
    float cov_yy = dot(t1, st1) + IGS_EWA_BLUR_EPS;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > 1e-8f)) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }
    float inv_det = 1.0f / det;

    float mid = 0.5f * (cov_xx + cov_yy);
    float lambda_max = mid + sqrt(max(0.01f, mid * mid - det));
    float rad = ceil(3.0f * sqrt(lambda_max));

    if (mean_x + rad < 0.0f || mean_x - rad >= float(cam.width) ||
        mean_y + rad < 0.0f || mean_y - rad >= float(cam.height)) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    float conic_a =  cov_yy * inv_det;
    float conic_b = -cov_xy * inv_det;
    float conic_c =  cov_xx * inv_det;

    int32_t tmin_x, tmax_x, tmin_y, tmax_y;
    igs_compute_tight_tile_bounds(
        mean_x, mean_y, conic_a, conic_b, conic_c, opa, rad,
        cam.tiles_x, cam.tiles_y, tmin_x, tmax_x, tmin_y, tmax_y);

    if (tmin_x >= tmax_x || tmin_y >= tmax_y) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    bool use_mask = (params.active_tiles_ratio < 0.999f);
    uint32_t count = 0u;
    for (int32_t ty_i = tmin_y; ty_i < tmax_y; ++ty_i) {
        for (int32_t tx_i = tmin_x; tx_i < tmax_x; ++tx_i) {
            uint32_t tid = uint32_t(ty_i) * cam.tiles_x + uint32_t(tx_i);
            if (igs_is_tile_active(active_tile_bits, tid, use_mask)) {
                count += 1u;
            }
        }
    }

    if (count == 0u) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    float3 rgb = igs_eval_sh_block_int8(
        params.sh_degree,
        float3(g.px, g.py, g.pz),
        float3(cam.cam_x, cam.cam_y, cam.cam_z),
        float3(g.dc_r, g.dc_g, g.dc_b),
        sh_quant[gid],
        sh_scales[gid >> 5u]);

    proj.mean_x     = mean_x;
    proj.mean_y     = mean_y;
    proj.conic_a    = conic_a;
    proj.conic_b    = conic_b;
    proj.conic_c    = conic_c;
    proj.opacity    = opa;
    proj.depth      = tz;
    proj.radius_px  = rad;
    proj.color_r    = rgb.x;
    proj.color_g    = rgb.y;
    proj.color_b    = rgb.z;
    proj.tile_count = count;

    out_projected[gid] = proj;
    out_tile_counts[gid] = count;
}

// Pass 2: Emit adaptive 24-bit ((tile_id << 14) | depth14, when num_tiles <= 1024) or
// 32-bit ((tile_id << 16) | depth16, when num_tiles > 1024) sort keys + Gaussian index values
kernel void kEmitGaussianTilePairs(
    device const IGSProjectedGaussian* projected        [[buffer(0)]],
    device const uint32_t*             pair_offsets     [[buffer(1)]],
    device const uint32_t*             active_tile_bits [[buffer(2)]],
    constant IGSCameraParams&          cam              [[buffer(3)]],
    constant IGSTrainStepParams&       params           [[buffer(4)]],
    constant uint32_t&                 max_pairs        [[buffer(5)]],
    device uint32_t*                   out_keys         [[buffer(6)]],
    device uint32_t*                   out_values       [[buffer(7)]],
    constant uint32_t&                 depth_bits       [[buffer(8)]],
    uint32_t                           gid              [[thread_position_in_grid]])
{
    if (gid >= params.num_gaussians) return;
    IGSProjectedGaussian p = projected[gid];
    if (p.tile_count == 0u || !(p.radius_px > 0.0f)) return;

    int32_t tmin_x, tmax_x, tmin_y, tmax_y;
    igs_compute_tight_tile_bounds(
        p.mean_x, p.mean_y, p.conic_a, p.conic_b, p.conic_c, p.opacity, p.radius_px,
        cam.tiles_x, cam.tiles_y, tmin_x, tmax_x, tmin_y, tmax_y);

    bool use_mask = (params.active_tiles_ratio < 0.999f);
    uint32_t d_code = (depth_bits == 14u)
        ? uint32_t(igs_encode_depth14(p.depth))
        : uint32_t(igs_encode_depth16(p.depth));
    uint32_t write_idx = pair_offsets[gid];

    for (int32_t ty_i = tmin_y; ty_i < tmax_y; ++ty_i) {
        for (int32_t tx_i = tmin_x; tx_i < tmax_x; ++tx_i) {
            uint32_t tid = uint32_t(ty_i) * cam.tiles_x + uint32_t(tx_i);
            if (!igs_is_tile_active(active_tile_bits, tid, use_mask)) continue;
            if (write_idx < max_pairs) {
                out_keys[write_idx]   = (tid << depth_bits) | d_code;
                out_values[write_idx] = gid;
            }
            write_idx += 1u;
        }
    }
}
