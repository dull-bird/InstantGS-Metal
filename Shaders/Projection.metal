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
    device const IGSSHScaleBlock& s_block,
    thread uint32_t& out_clamp_bits)
{
    float3 dir_raw = pos_w - cam_pos;
    float d2 = dot(dir_raw, dir_raw);
    float3 d = (d2 > 1e-20f) ? (dir_raw * rsqrt(d2)) : float3(0.0f, 0.0f, 1.0f);

    float3 color = float3(0.5f) + IGS_SH_C0 * dc;
    if (sh_degree == 0u) {
        out_clamp_bits = (color.x < 0.0f ? 1u : 0u) |
                         (color.y < 0.0f ? 2u : 0u) |
                         (color.z < 0.0f ? 4u : 0u);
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

    out_clamp_bits = (color.x < 0.0f ? 1u : 0u) |
                     (color.y < 0.0f ? 2u : 0u) |
                     (color.z < 0.0f ? 4u : 0u);
    return max(color, float3(0.0f));
}

// Official InstantGS tight ellipse-slice tile walk (ported from tile_walk.cuh)
// Shared identically between Pass 1 (tile count) and Pass 2 (pair emit).
struct IGSTileWalkGeom {
    bool    valid;
    bool    along_y;
    float   oa, ob, oc;       // 0.5 * conic_a, 0.5 * conic_b, 0.5 * conic_c
    float   disc, t, inv_a_v;
    float2  lo, hi, p;
    float   u_at_v_lo, u_at_v_hi;
    int2    rect_lo, rect_hi;
};

inline float2 igs_ellipse_intersection(
    const thread IGSTileWalkGeom& g,
    float u_line)
{
    float u0 = g.along_y ? g.p.y : g.p.x;
    float v0 = g.along_y ? g.p.x : g.p.y;
    float h  = u_line - u0;
    float a_v = g.along_y ? g.oa : g.oc;
    float root = sqrt(max(0.0f, g.disc * h * h + g.t * a_v));
    return float2((-g.ob * h - root) * g.inv_a_v + v0,
                  (-g.ob * h + root) * g.inv_a_v + v0);
}

inline IGSTileWalkGeom igs_prepare_tile_walk(
    float mean_x, float mean_y,
    float conic_a, float conic_b, float conic_c,
    float opacity,
    float compact_box_mult,
    uint32_t tiles_x, uint32_t tiles_y)
{
    IGSTileWalkGeom g = {};
    g.valid = false;
    g.p  = float2(mean_x, mean_y);
    g.oa = 0.5f * conic_a;
    g.ob = 0.5f * conic_b;
    g.oc = 0.5f * conic_c;
    float disc = g.ob * g.ob - g.oa * g.oc;
    // Exact natural-log threshold: opa * exp(-0.5 * q^T C q) >= 1/256  <=>  q^T (0.5 C) q <= ln(256 * opa)
    float t_full = log(max(1.0f, 256.0f * opacity));
    float t = max(0.0f, compact_box_mult) * t_full;
    if (!(g.oa > 0.0f && disc < 0.0f && isfinite(disc) && t >= 0.0f && isfinite(t))) {
        return g;
    }

    float inv_neg_disc = 1.0f / (-disc);
    float scale = t * inv_neg_disc;
    float rad_x = sqrt(max(0.0f, scale * g.oc));
    float rad_y = sqrt(max(0.0f, scale * g.oa));
    float2 lo = float2(mean_x - rad_x, mean_y - rad_y);
    float2 hi = float2(mean_x + rad_x, mean_y + rad_y);

    int2 rect_lo = int2(clamp(int32_t(floor(lo.x / float(IGS_TILE_SIZE))), 0, int32_t(tiles_x)),
                        clamp(int32_t(floor(lo.y / float(IGS_TILE_SIZE))), 0, int32_t(tiles_y)));
    int2 rect_hi = int2(clamp(int32_t(floor(hi.x / float(IGS_TILE_SIZE))) + 1, 0, int32_t(tiles_x)),
                        clamp(int32_t(floor(hi.y / float(IGS_TILE_SIZE))) + 1, 0, int32_t(tiles_y)));
    if (rect_hi.x <= rect_lo.x || rect_hi.y <= rect_lo.y) {
        return g;
    }

    bool along_y = (rect_hi.y - rect_lo.y) < (rect_hi.x - rect_lo.x);
    float u = along_y ? mean_y : mean_x;
    float rv = along_y ? rad_x : rad_y;
    float inv_a_u = 1.0f / (along_y ? g.oc : g.oa);
    float shift = g.ob * rv * inv_a_u;

    g.along_y   = along_y;
    g.disc      = disc;
    g.t         = t;
    g.inv_a_v   = 1.0f / (along_y ? g.oa : g.oc);
    g.lo        = along_y ? float2(lo.y, lo.x) : lo;
    g.hi        = along_y ? float2(hi.y, hi.x) : hi;
    g.u_at_v_lo = u + shift;
    g.u_at_v_hi = u - shift;
    g.rect_lo   = along_y ? int2(rect_lo.y, rect_lo.x) : rect_lo;
    g.rect_hi   = along_y ? int2(rect_hi.y, rect_hi.x) : rect_hi;
    g.valid     = true;
    return g;
}

inline int2 igs_slice_tiles(
    const thread IGSTileWalkGeom& g,
    float u0, float u1,
    float2 lower, float2 upper)
{
    bool holds_v_lo = (u0 <= g.u_at_v_lo && g.u_at_v_lo < u1);
    bool holds_v_hi = (u0 <= g.u_at_v_hi && g.u_at_v_hi < u1);
    float v_lo = holds_v_lo ? g.lo.y : min(lower.x, upper.x);
    float v_hi = holds_v_hi ? g.hi.y : max(lower.y, upper.y);
    const float inv_tile = 1.0f / float(IGS_TILE_SIZE);
    int32_t t0 = max(g.rect_lo.y, min(g.rect_hi.y, int32_t(floor(v_lo * inv_tile))));
    int32_t t1 = min(g.rect_hi.y, max(g.rect_lo.y, int32_t(floor(v_hi * inv_tile)) + 1));
    return int2(t0, t1);
}

// Pass 1: Exact calibrated COLMAP (fx, fy, cx, cy) EWA projection + AA Mip opacity compensation
//         + tight ellipse-slice active tile count + optional Cov2DDepth & clamped bits
kernel void kProjectGaussiansCountTiles(
    device const IGSGaussian3D*        gaussians        [[buffer(0)]],
    device const IGSSHQuantCoeffs*     sh_quant         [[buffer(1)]],
    device const IGSSHScaleBlock*      sh_scales        [[buffer(2)]],
    constant IGSCameraParams&          cam              [[buffer(3)]],
    constant IGSTrainStepParams&       params           [[buffer(4)]],
    device const uint32_t*             active_tile_bits [[buffer(5)]],
    device IGSProjectedGaussian*       out_projected    [[buffer(6)]],
    device uint32_t*                   out_tile_counts  [[buffer(7)]],
    device IGSCov2DDepth*              out_cov2d_depth  [[buffer(8)]],
    device atomic_uint*                out_clamped_bits [[buffer(9)]],
    constant float*                    compact_box_ptr  [[buffer(10)]],
    uint32_t                           gid              [[thread_position_in_grid]])
{
    if (gid >= params.num_gaussians) return;

    IGSProjectedGaussian proj = {};
    if (out_cov2d_depth != nullptr) {
        out_cov2d_depth[gid] = IGSCov2DDepth{};
    }

    IGSGaussian3D g = gaussians[gid];
    if ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) == 0u) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    float opa_raw = igs_sigmoid(g.opacity_raw);
    if (opa_raw < IGS_MIN_ALPHA) {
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

    float raw_xx = dot(t0, st0);
    float cov_xy = dot(t0, st1);
    float raw_yy = dot(t1, st1);
    float det_raw = max(1e-6f, raw_xx * raw_yy - cov_xy * cov_xy);

    float cov_xx = raw_xx + IGS_EWA_BLUR_EPS;
    float cov_yy = raw_yy + IGS_EWA_BLUR_EPS;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > 1e-8f)) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }
    float inv_det = 1.0f / det;

    // Official InstantGS AA Mip opacity compensation (forward.cu:220)
    float opa = (compact_box_ptr != nullptr)
        ? (opa_raw * sqrt(det_raw * inv_det))
        : opa_raw;
    if (opa < IGS_MIN_ALPHA) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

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

    float compact_mult = (compact_box_ptr != nullptr) ? compact_box_ptr[0] : 1.0f;
    IGSTileWalkGeom walk = igs_prepare_tile_walk(
        mean_x, mean_y, conic_a, conic_b, conic_c, opa,
        compact_mult, cam.tiles_x, cam.tiles_y);
    if (!walk.valid) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    bool use_mask = (params.active_tiles_ratio < 0.999f);
    float tile_u = float(IGS_TILE_SIZE);
    float u0 = float(walk.rect_lo.x) * tile_u;
    float2 lower = (walk.lo.x <= u0) ? igs_ellipse_intersection(walk, u0) : float2(walk.hi.y, walk.lo.y);
    float2 upper = float2(walk.hi.y, walk.lo.y);
    uint32_t count = 0u;

    for (int32_t u = walk.rect_lo.x; u < walk.rect_hi.x; ++u) {
        float u1 = u0 + tile_u;
        if (u1 <= walk.hi.x) {
            upper = igs_ellipse_intersection(walk, u1);
        }
        int2 v_range = igs_slice_tiles(walk, u0, u1, lower, upper);
        for (int32_t v = v_range.x; v < v_range.y; ++v) {
            uint32_t tid = walk.along_y
                ? (uint32_t(u) * cam.tiles_x + uint32_t(v))
                : (uint32_t(v) * cam.tiles_x + uint32_t(u));
            if (igs_is_tile_active(active_tile_bits, tid, use_mask)) {
                count += 1u;
            }
        }
        lower = upper;
        u0 = u1;
    }

    if (count == 0u) {
        out_projected[gid] = proj;
        out_tile_counts[gid] = 0u;
        return;
    }

    uint32_t clamp_bits = 0u;
    float3 rgb = igs_eval_sh_block_int8(
        params.sh_degree,
        float3(g.px, g.py, g.pz),
        float3(cam.cam_x, cam.cam_y, cam.cam_z),
        float3(g.dc_r, g.dc_g, g.dc_b),
        sh_quant[gid],
        sh_scales[gid >> 5u],
        clamp_bits);

    if (out_clamped_bits != nullptr) {
        uint32_t words = (params.num_gaussians + 31u) >> 5u;
        uint32_t bit = 1u << (gid & 31u);
        uint32_t widx = gid >> 5u;
        if (clamp_bits & 1u) atomic_fetch_or_explicit(&out_clamped_bits[0u * words + widx], bit, memory_order_relaxed);
        if (clamp_bits & 2u) atomic_fetch_or_explicit(&out_clamped_bits[1u * words + widx], bit, memory_order_relaxed);
        if (clamp_bits & 4u) atomic_fetch_or_explicit(&out_clamped_bits[2u * words + widx], bit, memory_order_relaxed);
    }

    if (out_cov2d_depth != nullptr) {
        IGSCov2DDepth cd = {};
        cd.cov_xx = cov_xx;
        cd.cov_xy = cov_xy;
        cd.cov_yy = cov_yy;
        cd.depth  = tz;
        cd.maxT_hit = 0.0f;
        cd.pad0   = as_type<float>(clamp_bits);
        out_cov2d_depth[gid] = cd;
    }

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
    constant float*                    compact_box_ptr  [[buffer(9)]],
    uint32_t                           gid              [[thread_position_in_grid]])
{
    if (gid >= params.num_gaussians) return;
    IGSProjectedGaussian p = projected[gid];
    if (p.tile_count == 0u || !(p.radius_px > 0.0f)) return;

    float compact_mult = (compact_box_ptr != nullptr) ? compact_box_ptr[0] : 1.0f;
    IGSTileWalkGeom walk = igs_prepare_tile_walk(
        p.mean_x, p.mean_y, p.conic_a, p.conic_b, p.conic_c, p.opacity,
        compact_mult, cam.tiles_x, cam.tiles_y);
    if (!walk.valid) return;

    bool use_mask = (params.active_tiles_ratio < 0.999f);
    uint32_t d_code = (depth_bits == 14u)
        ? uint32_t(igs_encode_depth14(p.depth))
        : uint32_t(igs_encode_depth16(p.depth));
    uint32_t write_idx = pair_offsets[gid];

    float tile_u = float(IGS_TILE_SIZE);
    float u0 = float(walk.rect_lo.x) * tile_u;
    float2 lower = (walk.lo.x <= u0) ? igs_ellipse_intersection(walk, u0) : float2(walk.hi.y, walk.lo.y);
    float2 upper = float2(walk.hi.y, walk.lo.y);

    for (int32_t u = walk.rect_lo.x; u < walk.rect_hi.x; ++u) {
        float u1 = u0 + tile_u;
        if (u1 <= walk.hi.x) {
            upper = igs_ellipse_intersection(walk, u1);
        }
        int2 v_range = igs_slice_tiles(walk, u0, u1, lower, upper);
        for (int32_t v = v_range.x; v < v_range.y; ++v) {
            uint32_t tid = walk.along_y
                ? (uint32_t(u) * cam.tiles_x + uint32_t(v))
                : (uint32_t(v) * cam.tiles_x + uint32_t(u));
            if (!igs_is_tile_active(active_tile_bits, tid, use_mask)) continue;
            if (write_idx < max_pairs) {
                out_keys[write_idx]   = (tid << depth_bits) | d_code;
                out_values[write_idx] = gid;
            }
            write_idx += 1u;
        }
        lower = upper;
        u0 = u1;
    }
}
