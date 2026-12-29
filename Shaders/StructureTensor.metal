// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0
//
// Multiscale Structure Tensor kernels faithfully ported from InstantGS
// (Apache-2.0, structure_tensor_kernels.cu) to Metal 3.1.

#include "CommonTypes.h"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct STBlurParams {
    uint32_t width;
    uint32_t height;
    uint32_t planes;
    int32_t  radius;
};

struct STDownsampleParams {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t planes;
    uint32_t normalize_by_max_trace;
    float    h_scale;
    float    w_scale;
};

struct STBandDiffParams {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t next_w;
    uint32_t next_h;
    uint32_t upsampled;
    uint32_t pad0;
    float    h_scale;
    float    w_scale;
};

struct STAccumParams {
    uint32_t width;
    uint32_t height;
    uint32_t st_w[4];
    uint32_t st_h[4];
    uint32_t band_w[3];
    uint32_t band_h[3];
    float    wavelength_sq_inv[4];
};

inline int32_t igs_st_reflect(int32_t x, int32_t size) {
    if (size <= 1) return 0;
    while (x < 0 || x >= size) {
        if (x < 0) x = -x;
        if (x >= size) x = 2 * size - 2 - x;
    }
    return x;
}

inline float igs_st_source_index(float scale, int32_t dst) {
    float src = scale * (float(dst) + 0.5f) - 0.5f;
    return (src < 0.0f) ? 0.0f : src;
}

inline float igs_st_bilinear_sample(
    device const float* input,
    size_t base,
    int32_t in_w,
    int32_t in_h,
    float h_scale,
    float w_scale,
    int32_t y,
    int32_t x)
{
    float sy = igs_st_source_index(h_scale, y);
    float sx = igs_st_source_index(w_scale, x);
    int32_t y0 = min(int32_t(floor(sy)), in_h - 1);
    int32_t x0 = min(int32_t(floor(sx)), in_w - 1);
    int32_t y1 = min(y0 + 1, in_h - 1);
    int32_t x1 = min(x0 + 1, in_w - 1);
    float ly1 = clamp(sy - float(y0), 0.0f, 1.0f);
    float lx1 = clamp(sx - float(x0), 0.0f, 1.0f);
    float ly0 = 1.0f - ly1;
    float lx0 = 1.0f - lx1;

    float v0 = lx0 * input[base + size_t(y0) * size_t(in_w) + size_t(x0)]
             + lx1 * input[base + size_t(y0) * size_t(in_w) + size_t(x1)];
    float v1 = lx0 * input[base + size_t(y1) * size_t(in_w) + size_t(x0)]
             + lx1 * input[base + size_t(y1) * size_t(in_w) + size_t(x1)];
    return ly0 * v0 + ly1 * v1;
}

// Convert interleaved [H, W, 3] float RGB into planar [3, H, W] float RGB
kernel void kSTInterleavedToPlanar(
    device const float* src_rgb   [[buffer(0)]],
    device float*       dst_plane [[buffer(1)]],
    constant uint32_t&  width     [[buffer(2)]],
    constant uint32_t&  height    [[buffer(3)]],
    uint2               xy        [[thread_position_in_grid]])
{
    if (xy.x >= width || xy.y >= height) return;
    size_t p = size_t(xy.y) * size_t(width) + size_t(xy.x);
    size_t plane = size_t(width) * size_t(height);
    dst_plane[0u * plane + p] = src_rgb[p * 3u + 0u];
    dst_plane[1u * plane + p] = src_rgb[p * 3u + 1u];
    dst_plane[2u * plane + p] = src_rgb[p * 3u + 2u];
}

// Separable horizontal Gaussian blur with reflect borders
kernel void kSTGaussianBlurH(
    device const float*     input   [[buffer(0)]],
    device const float*     weights [[buffer(1)]],
    device float*           output  [[buffer(2)]],
    constant STBlurParams&  p       [[buffer(3)]],
    uint3                   gid     [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.planes) return;
    int32_t W = int32_t(p.width);
    size_t row_base = (size_t(gid.z) * size_t(p.height) + size_t(gid.y)) * size_t(p.width);
    int32_t x = int32_t(gid.x);
    float acc = 0.0f;
    for (int32_t k = -p.radius; k <= p.radius; ++k) {
        int32_t xx = igs_st_reflect(x + k, W);
        acc += input[row_base + size_t(xx)] * weights[k + p.radius];
    }
    output[row_base + size_t(x)] = acc;
}

// Separable vertical Gaussian blur with reflect borders
kernel void kSTGaussianBlurV(
    device const float*     input   [[buffer(0)]],
    device const float*     weights [[buffer(1)]],
    device float*           output  [[buffer(2)]],
    constant STBlurParams&  p       [[buffer(3)]],
    uint3                   gid     [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.planes) return;
    int32_t H = int32_t(p.height);
    size_t plane_base = size_t(gid.z) * size_t(p.height) * size_t(p.width);
    int32_t x = int32_t(gid.x);
    int32_t y = int32_t(gid.y);
    float acc = 0.0f;
    for (int32_t k = -p.radius; k <= p.radius; ++k) {
        int32_t yy = igs_st_reflect(y + k, H);
        acc += input[plane_base + size_t(yy) * size_t(p.width) + size_t(x)] * weights[k + p.radius];
    }
    output[plane_base + size_t(y) * size_t(p.width) + size_t(x)] = acc;
}

// Zero-padded 3x3 Sobel gradient products summed across RGB -> (sxx, sxy, syy)
kernel void kSTSobelProducts(
    device const float* smooth_rgb [[buffer(0)]],
    device float*       out_prod   [[buffer(1)]],
    constant uint32_t&  width      [[buffer(2)]],
    constant uint32_t&  height     [[buffer(3)]],
    uint2               xy         [[thread_position_in_grid]])
{
    if (xy.x >= width || xy.y >= height) return;
    int32_t W = int32_t(width);
    int32_t H = int32_t(height);
    int32_t x = int32_t(xy.x);
    int32_t y = int32_t(xy.y);
    size_t plane = size_t(width) * size_t(height);

    float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
    for (int32_t c = 0; c < 3; ++c) {
        float ix = 0.0f, iy = 0.0f;
        size_t c_base = size_t(c) * plane;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            int32_t yy = y + dy;
            if (yy < 0 || yy >= H) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                int32_t xx = x + dx;
                if (xx < 0 || xx >= W) continue;
                float v = smooth_rgb[c_base + size_t(yy) * size_t(width) + size_t(xx)];
                float wx = float(dx) * ((dy == 0) ? 2.0f : 1.0f);
                float wy = float(dy) * ((dx == 0) ? 2.0f : 1.0f);
                ix += wx * v;
                iy += wy * v;
            }
        }
        sxx += ix * ix;
        sxy += ix * iy;
        syy += iy * iy;
    }

    size_t p = size_t(y) * size_t(width) + size_t(x);
    out_prod[0u * plane + p] = sxx;
    out_prod[1u * plane + p] = sxy;
    out_prod[2u * plane + p] = syy;
}

// 2-stage deterministic reduction of max(sxx + syy) + 1e-6f
kernel void kSTReduceMaxTracePartial(
    device const float* base_st     [[buffer(0)]],
    device float*       partial_max [[buffer(1)]],
    constant uint32_t&  num_pixels  [[buffer(2)]],
    uint32_t            tg_id       [[threadgroup_position_in_grid]],
    uint32_t            tid         [[thread_index_in_threadgroup]],
    uint32_t            sg_id       [[simdgroup_index_in_threadgroup]],
    uint32_t            lane        [[thread_index_in_simdgroup]],
    uint32_t            num_tgs     [[threadgroups_per_grid]])
{
    threadgroup float tg_sg[8];
    float local_max = 0.0f;
    size_t plane = size_t(num_pixels);
    for (uint32_t i = tg_id * 256u + tid; i < num_pixels; i += num_tgs * 256u) {
        float tr = base_st[size_t(i)] + base_st[2u * plane + size_t(i)];
        local_max = max(local_max, tr);
    }
    float sg_m = simd_max(local_max);
    if (lane == 0u) tg_sg[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (uint32_t s = 0u; s < 8u; ++s) m = max(m, tg_sg[s]);
        partial_max[tg_id] = m;
    }
}

kernel void kSTReduceMaxTraceFinal(
    device const float* partial_max [[buffer(0)]],
    device float*       out_max     [[buffer(1)]],
    constant uint32_t&  num_blocks  [[buffer(2)]],
    uint32_t            tid         [[thread_index_in_threadgroup]],
    uint32_t            sg_id       [[simdgroup_index_in_threadgroup]],
    uint32_t            lane        [[thread_index_in_simdgroup]])
{
    threadgroup float tg_sg[8];
    float local_max = 0.0f;
    for (uint32_t i = tid; i < num_blocks; i += 256u) {
        local_max = max(local_max, partial_max[i]);
    }
    float sg_m = simd_max(local_max);
    if (lane == 0u) tg_sg[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (uint32_t s = 0u; s < 8u; ++s) m = max(m, tg_sg[s]);
        out_max[0] = m + 1e-6f;
    }
}

// Bilinear downsample (optionally normalizing by max_trace[0])
kernel void kSTDownsampleBilinear(
    device const float*          input     [[buffer(0)]],
    device float*                output    [[buffer(1)]],
    device const float*          max_trace [[buffer(2)]],
    constant STDownsampleParams& p         [[buffer(3)]],
    uint3                        gid       [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h || gid.z >= p.planes) return;
    size_t in_plane = size_t(p.in_w) * size_t(p.in_h);
    size_t out_plane = size_t(p.out_w) * size_t(p.out_h);
    float val = igs_st_bilinear_sample(
        input, size_t(gid.z) * in_plane,
        int32_t(p.in_w), int32_t(p.in_h),
        p.h_scale, p.w_scale,
        int32_t(gid.y), int32_t(gid.x));
    if (p.normalize_by_max_trace != 0u && max_trace != nullptr) {
        val /= max_trace[0];
    }
    output[size_t(gid.z) * out_plane + size_t(gid.y) * size_t(p.out_w) + size_t(gid.x)] = val;
}

// L2 norm difference between consecutive smoothing scales (supports upsampled final level)
kernel void kSTBandDiff(
    device const float*        current [[buffer(0)]],
    device const float*        next    [[buffer(1)]],
    device float*              out_mag [[buffer(2)]],
    constant STBandDiffParams& p       [[buffer(3)]],
    uint2                      xy      [[thread_position_in_grid]])
{
    if (xy.x >= p.in_w || xy.y >= p.in_h) return;
    size_t in_plane = size_t(p.in_w) * size_t(p.in_h);
    size_t idx = size_t(xy.y) * size_t(p.in_w) + size_t(xy.x);
    float sum_sq = 0.0f;
    if (p.upsampled != 0u) {
        size_t next_plane = size_t(p.next_w) * size_t(p.next_h);
        for (uint32_t c = 0u; c < 3u; ++c) {
            float nv = igs_st_bilinear_sample(
                next, size_t(c) * next_plane,
                int32_t(p.next_w), int32_t(p.next_h),
                p.h_scale, p.w_scale,
                int32_t(xy.y), int32_t(xy.x));
            float d = current[size_t(c) * in_plane + idx] - nv;
            sum_sq += d * d;
        }
    } else {
        for (uint32_t c = 0u; c < 3u; ++c) {
            float d = current[size_t(c) * in_plane + idx] - next[size_t(c) * in_plane + idx];
            sum_sq += d * d;
        }
    }
    out_mag[idx] = sqrt(sum_sq);
}

inline void igs_st_accum_level(
    thread float& sum_xx,
    thread float& sum_xy,
    thread float& sum_yy,
    thread float& sum_w,
    float xx, float xy, float yy,
    float band,
    float wavelength_sq_inv)
{
    float trace = xx + yy + 1e-6f;
    float weight = band * band * band;
    float scale = weight * wavelength_sq_inv / trace;
    sum_xx += xx * scale;
    sum_xy += xy * scale;
    sum_yy += yy * scale;
    sum_w  += weight;
}

// Blend 4 multiscale structure tensor levels weighted by cubed band responses -> FP16 sqrt(lambda_max)
kernel void kSTMultiscaleAccumulate(
    device const float*    raw_rgb  [[buffer(0)]],
    device const float*    smooth0  [[buffer(1)]],
    device const float*    st0      [[buffer(2)]],
    device const float*    st1      [[buffer(3)]],
    device const float*    st2      [[buffer(4)]],
    device const float*    st3      [[buffer(5)]],
    device const float*    band1    [[buffer(6)]],
    device const float*    band2    [[buffer(7)]],
    device const float*    band3    [[buffer(8)]],
    device half*           out_map  [[buffer(9)]],
    constant STAccumParams& p       [[buffer(10)]],
    uint2                  xy       [[thread_position_in_grid]])
{
    if (xy.x >= p.width || xy.y >= p.height) return;
    int32_t x = int32_t(xy.x);
    int32_t y = int32_t(xy.y);
    size_t pixels = size_t(p.width) * size_t(p.height);
    size_t idx = size_t(y) * size_t(p.width) + size_t(x);

    float b0_sq = 0.0f;
    for (uint32_t c = 0u; c < 3u; ++c) {
        float d = raw_rgb[size_t(c) * pixels + idx] - smooth0[size_t(c) * pixels + idx];
        b0_sq += d * d;
    }
    float b0 = sqrt(b0_sq);

    float sum_xx = 0.0f, sum_xy = 0.0f, sum_yy = 0.0f, sum_w = 0.0f;

    device const float* sts[4] = {st0, st1, st2, st3};
    device const float* bands[3] = {band1, band2, band3};

    for (uint32_t l = 0u; l < 4u; ++l) {
        int32_t tw = int32_t(p.st_w[l]);
        int32_t th = int32_t(p.st_h[l]);
        size_t tp = size_t(tw) * size_t(th);
        float sh = float(th) / float(p.height);
        float sw = float(tw) / float(p.width);
        float xx = igs_st_bilinear_sample(sts[l], 0u * tp, tw, th, sh, sw, y, x);
        float xy_v = igs_st_bilinear_sample(sts[l], 1u * tp, tw, th, sh, sw, y, x);
        float yy = igs_st_bilinear_sample(sts[l], 2u * tp, tw, th, sh, sw, y, x);

        float resp = b0;
        if (l > 0u) {
            int32_t bw = int32_t(p.band_w[l - 1u]);
            int32_t bh = int32_t(p.band_h[l - 1u]);
            resp = igs_st_bilinear_sample(
                bands[l - 1u], 0u, bw, bh,
                float(bh) / float(p.height), float(bw) / float(p.width), y, x);
        }
        igs_st_accum_level(sum_xx, sum_xy, sum_yy, sum_w, xx, xy_v, yy, resp, p.wavelength_sq_inv[l]);
    }

    float inv_w = 1.0f / (sum_w + 1e-6f);
    float sxx = sum_xx * inv_w;
    float sxy = sum_xy * inv_w;
    float syy = sum_yy * inv_w;
    float half_trace = 0.5f * (sxx + syy);
    float det = sxx * syy - sxy * sxy;
    float delta = sqrt(max(0.0f, half_trace * half_trace - det));
    out_map[idx] = half(sqrt(max(0.0f, half_trace + delta)));
}
