// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "../Shaders/CommonTypes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace igs {

// -----------------------------------------------------------------------------
// IEEE-754 FP16 <-> FP32 Software Conversion (Portable Linux + Apple Silicon)
// -----------------------------------------------------------------------------
inline uint16_t float_to_fp16(float value) {
    uint32_t f = igs_float_to_bits(value);
    uint32_t sign = (f >> 16u) & 0x8000u;
    int32_t exp = int32_t((f >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> uint32_t(1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13u));
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7BFFu); // clamp to max finite FP16
    }
    uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x800000u) {
        rounded = 0u;
        exp += 1;
        if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    }
    return uint16_t(sign | (uint32_t(exp) << 10u) | (rounded >> 13u));
}

inline float fp16_to_float(uint16_t h) {
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16u;
    uint32_t exp = (uint32_t(h) >> 10u) & 0x1Fu;
    uint32_t mant = uint32_t(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return igs_bits_to_float(sign);
        float val = float(mant) * (1.0f / 16777216.0f); // mant * 2^-24
        return (sign != 0u) ? -val : val;
    } else if (exp == 31u) {
        uint32_t bits = sign | 0x7F800000u | (mant << 13u);
        return igs_bits_to_float(bits);
    }
    uint32_t bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return igs_bits_to_float(bits);
}

// -----------------------------------------------------------------------------
// Exact Pixel-Center-Preserving Principal Point Pyramid Scaling
// -----------------------------------------------------------------------------
inline IGSCameraParams scale_camera_pyramid(const IGSCameraParams& base, float scale) {
    IGSCameraParams out = base;
    out.width  = std::max<uint32_t>(1u, uint32_t(std::lround(double(base.width) * double(scale))));
    out.height = std::max<uint32_t>(1u, uint32_t(std::lround(double(base.height) * double(scale))));
    float sx = float(out.width) / float(base.width);
    float sy = float(out.height) / float(base.height);
    out.fx = base.fx * sx;
    out.fy = base.fy * sy;
    out.cx = (base.cx + 0.5f) * sx - 0.5f;
    out.cy = (base.cy + 0.5f) * sy - 0.5f;
    out.tan_fovx = float(out.width) / (2.0f * std::max(1.0f, out.fx));
    out.tan_fovy = float(out.height) / (2.0f * std::max(1.0f, out.fy));
    out.tiles_x = (out.width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    out.tiles_y = (out.height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    return out;
}

// -----------------------------------------------------------------------------
// 30-Bit 3D Morton Spatial Z-Order Sort (Outlier-Resistant [1%, 99%] Bounds)
// -----------------------------------------------------------------------------
template <typename PointT>
inline void sort_points_morton3d(std::vector<PointT>& pts) {
    if (pts.size() <= 1) return;
    const size_t n = pts.size();

    std::vector<float> xs(n), ys(n), zs(n);
    for (size_t i = 0; i < n; ++i) {
        xs[i] = pts[i].x;
        ys[i] = pts[i].y;
        zs[i] = pts[i].z;
    }

    auto percentile_bounds = [&](std::vector<float>& vals, float& lo_out, float& hi_out) {
        size_t i_lo = (n >= 100) ? (n / 100) : 0;
        size_t i_hi = (n >= 100) ? (n - 1 - n / 100) : (n - 1);
        std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(i_lo), vals.end());
        lo_out = vals[i_lo];
        std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(i_hi), vals.end());
        hi_out = vals[i_hi];
        if (!(hi_out > lo_out + 1e-6f)) {
            auto [mn, mx] = std::minmax_element(vals.begin(), vals.end());
            lo_out = *mn;
            hi_out = std::max(*mx, lo_out + 1e-4f);
        }
    };

    float x0 = 0.0f, x1 = 1.0f, y0 = 0.0f, y1 = 1.0f, z0 = 0.0f, z1 = 1.0f;
    percentile_bounds(xs, x0, x1);
    percentile_bounds(ys, y0, y1);
    percentile_bounds(zs, z0, z1);

    const float inv_dx = 1.0f / std::max(1e-5f, x1 - x0);
    const float inv_dy = 1.0f / std::max(1e-5f, y1 - y0);
    const float inv_dz = 1.0f / std::max(1e-5f, z1 - z0);

    std::vector<std::pair<uint32_t, size_t>> keyed(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t code = igs_morton3d_30bit(
            (pts[i].x - x0) * inv_dx,
            (pts[i].y - y0) * inv_dy,
            (pts[i].z - z0) * inv_dz);
        keyed[i] = {code, i};
    }

    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    std::vector<PointT> sorted(n);
    for (size_t i = 0; i < n; ++i) {
        sorted[i] = pts[keyed[i].second];
    }
    pts.swap(sorted);
}

// Official 63-bit 3D Morton Z-order sort over exact [min, max] bounds (matches densification_kernels.cu)
template <typename PointT>
inline void sort_points_morton63(std::vector<PointT>& pts) {
    if (pts.size() <= 1) return;
    const size_t n = pts.size();
    float mn[3] = {pts[0].x, pts[0].y, pts[0].z};
    float mx[3] = {pts[0].x, pts[0].y, pts[0].z};
    for (size_t i = 1; i < n; ++i) {
        mn[0] = std::min(mn[0], pts[i].x); mx[0] = std::max(mx[0], pts[i].x);
        mn[1] = std::min(mn[1], pts[i].y); mx[1] = std::max(mx[1], pts[i].y);
        mn[2] = std::min(mn[2], pts[i].z); mx[2] = std::max(mx[2], pts[i].z);
    }
    std::vector<std::pair<uint64_t, size_t>> keyed(n);
    for (size_t i = 0; i < n; ++i) {
        keyed[i] = {igs_morton3d_63bit(pts[i].x, pts[i].y, pts[i].z, mn, mx), i};
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    std::vector<PointT> sorted(n);
    for (size_t i = 0; i < n; ++i) sorted[i] = pts[keyed[i].second];
    pts.swap(sorted);
}

// Official InstantGS 3x3 fused L1 + D-SSIM + L2 reference (matches loss.cu and kOfficialFusedLoss3x3)
template <typename T>
inline T compute_official_loss_3x3_and_grad_t(
    uint32_t width, uint32_t height,
    const T* pred, const T* target,
    T lambda_l1, T lambda_dssim, T lambda_l2,
    T c1, T c2,
    std::vector<T>* out_grad)
{
    const size_t npix = size_t(width) * size_t(height);
    const T inv_n = T(1) / T(3u * npix);
    if (out_grad) out_grad->assign(npix * 3u, T(0));

    constexpr double kEdge = 0.307801329123;
    constexpr double kMid  = 0.384397341753;
    const T w1d[3] = {T(kEdge), T(kMid), T(kEdge)};
    const T edge = T(kEdge);
    const T edge_sq = edge * edge;
    const T scaled_c2 = c2 / edge_sq;

    T total_loss = T(0);
    std::vector<T> dm_mu1(npix), dm_s11(npix), dm_s12(npix);
    for (uint32_t ch = 0u; ch < 3u; ++ch) {
        for (uint32_t y = 0u; y < height; ++y) {
            for (uint32_t x = 0u; x < width; ++x) {
                size_t p = size_t(y) * width + x;
                T px = pred[p * 3u + ch];
                T py = target[p * 3u + ch];
                T diff = px - py;
                total_loss += inv_n * (lambda_l1 * std::fabs(diff) + lambda_l2 * diff * diff);
                if (out_grad) {
                    T g_l1 = (diff > T(0)) ? lambda_l1 : ((diff < T(0)) ? -lambda_l1 : T(0));
                    (*out_grad)[p * 3u + ch] += inv_n * (g_l1 + T(2) * lambda_l2 * diff);
                }

                T sx = T(0), sy = T(0), sxx = T(0), syy = T(0), sxy = T(0);
                for (int dy = -1; dy <= 1; ++dy) {
                    int yy = int(y) + dy;
                    if (yy < 0 || yy >= int(height)) continue;
                    T wy = w1d[dy + 1] / edge;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = int(x) + dx;
                        if (xx < 0 || xx >= int(width)) continue;
                        T w = wy * (w1d[dx + 1] / edge);
                        size_t q = size_t(yy) * width + size_t(xx);
                        T vx = pred[q * 3u + ch];
                        T vy = target[q * 3u + ch];
                        sx += w * vx;
                        sy += w * vy;
                        sxx += w * vx * vx;
                        syy += w * vy * vy;
                        sxy += w * vx * vy;
                    }
                }
                T mu1 = edge_sq * sx;
                T mu2 = edge_sq * sy;
                T sig1_sq = sxx - mu1 * sx;
                T sig2_sq = syy - mu2 * sy;
                T sig12   = sxy - mu1 * sy;
                T C = T(2) * mu1 * mu2 + c1;
                T D = T(2) * sig12 + scaled_c2;
                T A = mu1 * mu1 + mu2 * mu2 + c1;
                T B = sig1_sq + sig2_sq + scaled_c2;
                T ssim = (C * D) / (A * B);
                total_loss += inv_n * lambda_dssim * (T(1) - ssim);

                T inv_ab = T(1) / (A * B);
                T cd_inv_ab2 = C * D * inv_ab * inv_ab;
                dm_mu1[p] = mu2 * (edge_sq * D - C) * inv_ab - mu1 * cd_inv_ab2 * (edge_sq * B - A);
                dm_s11[p] = -cd_inv_ab2 * A;
                dm_s12[p] = C * inv_ab;
            }
        }
        if (out_grad && lambda_dssim != T(0)) {
            for (uint32_t y = 0u; y < height; ++y) {
                for (uint32_t x = 0u; x < width; ++x) {
                    size_t p = size_t(y) * width + x;
                    T f0 = T(0), f1 = T(0), f2 = T(0);
                    for (int dy = -1; dy <= 1; ++dy) {
                        int yy = int(y) + dy;
                        if (yy < 0 || yy >= int(height)) continue;
                        T wy = w1d[dy + 1] / edge;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int xx = int(x) + dx;
                            if (xx < 0 || xx >= int(width)) continue;
                            T w = wy * (w1d[dx + 1] / edge);
                            size_t q = size_t(yy) * width + size_t(xx);
                            f0 += w * dm_mu1[q];
                            f1 += w * dm_s11[q];
                            f2 += w * dm_s12[q];
                        }
                    }
                    T vx = pred[p * 3u + ch];
                    T vy = target[p * 3u + ch];
                    (*out_grad)[p * 3u + ch] += (T(-2) * lambda_dssim * inv_n) * (f0 + vx * f1 + vy * f2);
                }
            }
        }
    }
    return total_loss;
}

// -----------------------------------------------------------------------------
// 32-Gaussian Block-INT8 (FP8 E5M3 Scale + PCG32 SR) Encode / Decode / Eval
// -----------------------------------------------------------------------------
inline void encode_sh_block32(
    const float* sh_ac_fp32, // [count][45] row-major, count <= 32
    uint32_t count,
    uint32_t step,
    uint32_t block_base_gid,
    IGSSHQuantCoeffs* out_q, // [count]
    IGSSHScaleBlock& out_scales)
{
    std::memset(&out_scales, 0, sizeof(IGSSHScaleBlock));
    for (uint32_t g = 0; g < count; ++g) {
        std::memset(&out_q[g], 0, sizeof(IGSSHQuantCoeffs));
    }
    for (uint32_t c = 0; c < IGS_SH_AC_COEFFS; ++c) {
        float max_abs = 0.0f;
        for (uint32_t g = 0; g < count; ++g) {
            max_abs = std::max(max_abs, std::fabs(sh_ac_fp32[g * IGS_SH_AC_COEFFS + c]));
        }
        uint8_t code = igs_e5m3_encode_ceil(max_abs);
        out_scales.e5m3_scale[c] = code;
        float s = igs_e5m3_decode(code);
        float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        for (uint32_t g = 0; g < count; ++g) {
            float u01 = igs_pcg32_uniform01(step, block_base_gid + g, c);
            out_q[g].q[c] = (s > 0.0f)
                ? igs_quantize_int8_sr(sh_ac_fp32[g * IGS_SH_AC_COEFFS + c], inv_s, u01)
                : int8_t(0);
        }
    }
}

inline void decode_sh_gaussian(
    const IGSSHQuantCoeffs& q,
    const IGSSHScaleBlock& scales,
    float out_ac[IGS_SH_AC_COEFFS])
{
    for (uint32_t c = 0; c < IGS_SH_AC_COEFFS; ++c) {
        out_ac[c] = float(q.q[c]) * igs_e5m3_decode(scales.e5m3_scale[c]);
    }
}

// Templated SH forward (works identically in float and double for FP64 autograd!)
template <typename T>
inline void eval_sh_color_t(
    uint32_t sh_degree,
    T px, T py, T pz,
    T cam_x, T cam_y, T cam_z,
    const T dc[3],
    const T ac[45], // 15 bands * 3 RGB: ac[band * 3 + ch]
    T out_rgb[3],
    bool out_clamped_zero[3])
{
    T dx = px - cam_x;
    T dy = py - cam_y;
    T dz = pz - cam_z;
    T d2 = dx * dx + dy * dy + dz * dz;
    T inv_d = (d2 > T(1e-20)) ? (T(1) / std::sqrt(d2)) : T(0);
    T x = dx * inv_d;
    T y = dy * inv_d;
    T z = dz * inv_d;

    T basis[15] = {};
    if (sh_degree >= 1u) {
        basis[0] = -T(IGS_SH_C1) * y;
        basis[1] =  T(IGS_SH_C1) * z;
        basis[2] = -T(IGS_SH_C1) * x;
        if (sh_degree >= 2u) {
            T xx = x * x, yy = y * y, zz = z * z;
            T xy = x * y, yz = y * z, xz = x * z;
            basis[3] = T(IGS_SH_C2_0) * xy;
            basis[4] = T(IGS_SH_C2_1) * yz;
            basis[5] = T(IGS_SH_C2_2) * (T(2) * zz - xx - yy);
            basis[6] = T(IGS_SH_C2_3) * xz;
            basis[7] = T(IGS_SH_C2_4) * (xx - yy);
            if (sh_degree >= 3u) {
                basis[8]  = T(IGS_SH_C3_0) * y * (T(3) * xx - yy);
                basis[9]  = T(IGS_SH_C3_1) * xy * z;
                basis[10] = T(IGS_SH_C3_2) * y * (T(4) * zz - xx - yy);
                basis[11] = T(IGS_SH_C3_3) * z * (T(2) * zz - T(3) * xx - T(3) * yy);
                basis[12] = T(IGS_SH_C3_4) * x * (T(4) * zz - xx - yy);
                basis[13] = T(IGS_SH_C3_5) * z * (xx - yy);
                basis[14] = T(IGS_SH_C3_6) * x * (xx - T(3) * yy);
            }
        }
    }

    uint32_t num_ac_bands = (sh_degree == 0u) ? 0u : ((sh_degree + 1u) * (sh_degree + 1u) - 1u);
    for (int ch = 0; ch < 3; ++ch) {
        T val = T(0.5) + T(IGS_SH_C0) * dc[ch];
        for (uint32_t b = 0; b < num_ac_bands; ++b) {
            val += basis[b] * ac[b * 3u + uint32_t(ch)];
        }
        if (val < T(0)) {
            out_rgb[ch] = T(0);
            out_clamped_zero[ch] = true;
        } else {
            out_rgb[ch] = val;
            out_clamped_zero[ch] = false;
        }
    }
}

// Analytical SH backward (grad wrt dc[3], ac[45], and world position pos[3])
template <typename T>
inline void eval_sh_backward_t(
    uint32_t sh_degree,
    T px, T py, T pz,
    T cam_x, T cam_y, T cam_z,
    const T ac[45],
    const T dL_drgb_clamped[3],
    const bool clamped_zero[3],
    T dL_ddc[3],
    T dL_dac[45],
    T dL_dpos[3])
{
    T g_rgb[3];
    for (int ch = 0; ch < 3; ++ch) {
        g_rgb[ch] = clamped_zero[ch] ? T(0) : dL_drgb_clamped[ch];
        dL_ddc[ch] += T(IGS_SH_C0) * g_rgb[ch];
    }
    if (sh_degree == 0u) return;

    T dx = px - cam_x;
    T dy = py - cam_y;
    T dz = pz - cam_z;
    T d2 = dx * dx + dy * dy + dz * dz;
    if (!(d2 > T(1e-20))) return;
    T inv_d = T(1) / std::sqrt(d2);
    T x = dx * inv_d;
    T y = dy * inv_d;
    T z = dz * inv_d;

    T xx = x * x, yy = y * y, zz = z * z;
    T xy = x * y, yz = y * z, xz = x * z;

    T basis[15] = {};
    basis[0] = -T(IGS_SH_C1) * y;
    basis[1] =  T(IGS_SH_C1) * z;
    basis[2] = -T(IGS_SH_C1) * x;
    if (sh_degree >= 2u) {
        basis[3] = T(IGS_SH_C2_0) * xy;
        basis[4] = T(IGS_SH_C2_1) * yz;
        basis[5] = T(IGS_SH_C2_2) * (T(2) * zz - xx - yy);
        basis[6] = T(IGS_SH_C2_3) * xz;
        basis[7] = T(IGS_SH_C2_4) * (xx - yy);
        if (sh_degree >= 3u) {
            basis[8]  = T(IGS_SH_C3_0) * y * (T(3) * xx - yy);
            basis[9]  = T(IGS_SH_C3_1) * xy * z;
            basis[10] = T(IGS_SH_C3_2) * y * (T(4) * zz - xx - yy);
            basis[11] = T(IGS_SH_C3_3) * z * (T(2) * zz - T(3) * xx - T(3) * yy);
            basis[12] = T(IGS_SH_C3_4) * x * (T(4) * zz - xx - yy);
            basis[13] = T(IGS_SH_C3_5) * z * (xx - yy);
            basis[14] = T(IGS_SH_C3_6) * x * (xx - T(3) * yy);
        }
    }

    uint32_t num_ac_bands = (sh_degree + 1u) * (sh_degree + 1u) - 1u;
    T g_basis[15] = {};
    for (uint32_t b = 0; b < num_ac_bands; ++b) {
        T gb = T(0);
        for (int ch = 0; ch < 3; ++ch) {
            dL_dac[b * 3u + uint32_t(ch)] += basis[b] * g_rgb[ch];
            gb += ac[b * 3u + uint32_t(ch)] * g_rgb[ch];
        }
        g_basis[b] = gb;
    }

    // dL / d(unit_dir)
    T gx = -T(IGS_SH_C1) * g_basis[2];
    T gy = -T(IGS_SH_C1) * g_basis[0];
    T gz =  T(IGS_SH_C1) * g_basis[1];

    if (sh_degree >= 2u) {
        gx += T(IGS_SH_C2_0) * y * g_basis[3]
            - T(2) * T(IGS_SH_C2_2) * x * g_basis[5]
            + T(IGS_SH_C2_3) * z * g_basis[6]
            + T(2) * T(IGS_SH_C2_4) * x * g_basis[7];
        gy += T(IGS_SH_C2_0) * x * g_basis[3]
            + T(IGS_SH_C2_1) * z * g_basis[4]
            - T(2) * T(IGS_SH_C2_2) * y * g_basis[5]
            - T(2) * T(IGS_SH_C2_4) * y * g_basis[7];
        gz += T(IGS_SH_C2_1) * y * g_basis[4]
            + T(4) * T(IGS_SH_C2_2) * z * g_basis[5]
            + T(IGS_SH_C2_3) * x * g_basis[6];

        if (sh_degree >= 3u) {
            gx += T(IGS_SH_C3_0) * T(6) * xy * g_basis[8]
                + T(IGS_SH_C3_1) * yz * g_basis[9]
                - T(IGS_SH_C3_2) * T(2) * xy * g_basis[10]
                - T(IGS_SH_C3_3) * T(6) * xz * g_basis[11]
                + T(IGS_SH_C3_4) * (T(4) * zz - T(3) * xx - yy) * g_basis[12]
                + T(IGS_SH_C3_5) * T(2) * xz * g_basis[13]
                + T(IGS_SH_C3_6) * T(3) * (xx - yy) * g_basis[14];

            gy += T(IGS_SH_C3_0) * T(3) * (xx - yy) * g_basis[8]
                + T(IGS_SH_C3_1) * xz * g_basis[9]
                + T(IGS_SH_C3_2) * (T(4) * zz - xx - T(3) * yy) * g_basis[10]
                - T(IGS_SH_C3_3) * T(6) * yz * g_basis[11]
                - T(IGS_SH_C3_4) * T(2) * xy * g_basis[12]
                - T(IGS_SH_C3_5) * T(2) * yz * g_basis[13]
                - T(IGS_SH_C3_6) * T(6) * xy * g_basis[14];

            gz += T(IGS_SH_C3_1) * xy * g_basis[9]
                + T(IGS_SH_C3_2) * T(8) * yz * g_basis[10]
                + T(IGS_SH_C3_3) * T(3) * (T(2) * zz - xx - yy) * g_basis[11]
                + T(IGS_SH_C3_4) * T(8) * xz * g_basis[12]
                + T(IGS_SH_C3_5) * (xx - yy) * g_basis[13];
        }
    }

    // Project through unit-normalization Jacobian: (g - (g . d) d) / ||d_raw||
    T g_dot_d = gx * x + gy * y + gz * z;
    dL_dpos[0] += (gx - g_dot_d * x) * inv_d;
    dL_dpos[1] += (gy - g_dot_d * y) * inv_d;
    dL_dpos[2] += (gz - g_dot_d * z) * inv_d;
}

// -----------------------------------------------------------------------------
// Exact Calibrated COLMAP EWA Projection (Forward + Fused 2D->3D Backward)
// -----------------------------------------------------------------------------
template <typename T>
struct ProjectedSplatT {
    T mean_x = T(0), mean_y = T(0);
    T conic_a = T(0), conic_b = T(0), conic_c = T(0);
    T opacity = T(0), depth = T(0);
    T rgb[3] = {T(0), T(0), T(0)};
    bool rgb_clamped[3] = {false, false, false};
    int32_t radius_px = 0;
    bool valid = false;
};

template <typename T>
inline ProjectedSplatT<T> project_gaussian_t(
    T px, T py, T pz,
    T opacity_raw,
    T sx, T sy, T sz,
    T qx, T qy, T qz, T qw,
    const T dc[3],
    const T ac[45],
    uint32_t sh_degree,
    const IGSCameraParams& cam)
{
    ProjectedSplatT<T> out;
    T tx = T(cam.r00) * px + T(cam.r01) * py + T(cam.r02) * pz + T(cam.tx);
    T ty = T(cam.r10) * px + T(cam.r11) * py + T(cam.r12) * pz + T(cam.ty);
    T tz = T(cam.r20) * px + T(cam.r21) * py + T(cam.r22) * pz + T(cam.tz);
    if (tz <= T(cam.z_near) || tz >= T(cam.z_far)) return out;

    T inv_z = T(1) / tz;
    // Exact calibrated principal point (cx, cy) — no centered-image assumption!
    out.mean_x = T(cam.fx) * (tx * inv_z) + T(cam.cx);
    out.mean_y = T(cam.fy) * (ty * inv_z) + T(cam.cy);
    out.depth  = tz;

    // Normalize quaternion
    T qn2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (!(qn2 > T(1e-24))) return out;
    T inv_qn = T(1) / std::sqrt(qn2);
    T x = qx * inv_qn, y = qy * inv_qn, z = qz * inv_qn, w = qw * inv_qn;

    T r00 = T(1) - T(2) * (y * y + z * z);
    T r01 = T(2) * (x * y - w * z);
    T r02 = T(2) * (x * z + w * y);
    T r10 = T(2) * (x * y + w * z);
    T r11 = T(1) - T(2) * (x * x + z * z);
    T r12 = T(2) * (y * z - w * x);
    T r20 = T(2) * (x * z - w * y);
    T r21 = T(2) * (y * z + w * x);
    T r22 = T(1) - T(2) * (x * x + y * y);

    T sc0 = std::exp(std::clamp(sx, T(-12), T(6)));
    T sc1 = std::exp(std::clamp(sy, T(-12), T(6)));
    T sc2 = std::exp(std::clamp(sz, T(-12), T(6)));

    T m00 = r00 * sc0, m01 = r01 * sc1, m02 = r02 * sc2;
    T m10 = r10 * sc0, m11 = r11 * sc1, m12 = r12 * sc2;
    T m20 = r20 * sc0, m21 = r21 * sc1, m22 = r22 * sc2;

    // Symmetric 3D covariance Sigma = M * M^T
    T s00 = m00 * m00 + m01 * m01 + m02 * m02;
    T s01 = m00 * m10 + m01 * m11 + m02 * m12;
    T s02 = m00 * m20 + m01 * m21 + m02 * m22;
    T s11 = m10 * m10 + m11 * m11 + m12 * m12;
    T s12 = m10 * m20 + m11 * m21 + m12 * m22;
    T s22 = m20 * m20 + m21 * m21 + m22 * m22;

    // Guard-band clamped normalized coords for EWA Jacobian stability
    T lim_x = T(1.3) * T(cam.tan_fovx);
    T lim_y = T(1.3) * T(cam.tan_fovy);
    T ux = std::clamp(tx * inv_z, -lim_x, lim_x);
    T uy = std::clamp(ty * inv_z, -lim_y, lim_y);

    T j00 = T(cam.fx) * inv_z;
    T j02 = -T(cam.fx) * ux * inv_z;
    T j11 = T(cam.fy) * inv_z;
    T j12 = -T(cam.fy) * uy * inv_z;

    // T_mat = J * R_cam (2x3)
    T t00 = j00 * T(cam.r00) + j02 * T(cam.r20);
    T t01 = j00 * T(cam.r01) + j02 * T(cam.r21);
    T t02 = j00 * T(cam.r02) + j02 * T(cam.r22);
    T t10 = j11 * T(cam.r10) + j12 * T(cam.r20);
    T t11 = j11 * T(cam.r11) + j12 * T(cam.r21);
    T t12 = j11 * T(cam.r12) + j12 * T(cam.r22);

    // Sigma_2D = T_mat * Sigma_3D * T_mat^T + eps * I
    T st00 = s00 * t00 + s01 * t01 + s02 * t02;
    T st10 = s01 * t00 + s11 * t01 + s12 * t02;
    T st20 = s02 * t00 + s12 * t01 + s22 * t02;

    T st01 = s00 * t10 + s01 * t11 + s02 * t12;
    T st11 = s01 * t10 + s11 * t11 + s12 * t12;
    T st21 = s02 * t10 + s12 * t11 + s22 * t12;

    T cov_xx = t00 * st00 + t01 * st10 + t02 * st20 + T(IGS_EWA_BLUR_EPS);
    T cov_xy = t00 * st01 + t01 * st11 + t02 * st21;
    T cov_yy = t10 * st01 + t11 * st11 + t12 * st21 + T(IGS_EWA_BLUR_EPS);

    T det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > T(1e-8))) return out;
    T inv_det = T(1) / det;

    out.conic_a =  cov_yy * inv_det;
    out.conic_b = -cov_xy * inv_det;
    out.conic_c =  cov_xx * inv_det;

    T mid = T(0.5) * (cov_xx + cov_yy);
    T disc = std::max(T(0.01), mid * mid - det);
    T lambda_max = mid + std::sqrt(disc);
    int32_t rad = int32_t(std::ceil(T(3) * std::sqrt(lambda_max)));

    // Frustum bounding-box check
    if (out.mean_x + T(rad) < T(0) || out.mean_x - T(rad) >= T(cam.width) ||
        out.mean_y + T(rad) < T(0) || out.mean_y - T(rad) >= T(cam.height)) {
        return out;
    }

    // Sigmoid opacity
    if (opacity_raw >= T(0)) {
        out.opacity = T(1) / (T(1) + std::exp(-opacity_raw));
    } else {
        T ez = std::exp(opacity_raw);
        out.opacity = ez / (T(1) + ez);
    }

    eval_sh_color_t<T>(
        sh_degree,
        px, py, pz,
        T(cam.cam_x), T(cam.cam_y), T(cam.cam_z),
        dc, ac,
        out.rgb, out.rgb_clamped);

    out.radius_px = rad;
    out.valid = true;
    return out;
}

template <typename T>
struct Grad3DT {
    T d_pos[3] = {T(0), T(0), T(0)};
    T d_opacity_raw = T(0);
    T d_scale[3] = {T(0), T(0), T(0)};
    T d_quat[4] = {T(0), T(0), T(0), T(0)}; // (qx, qy, qz, qw)
    T d_dc[3] = {T(0), T(0), T(0)};
    T d_ac[45] = {};
};

// Exact register-fused 2D->3D projection + SH backward
template <typename T>
inline Grad3DT<T> project_gaussian_backward_t(
    T px, T py, T pz,
    T opacity_raw,
    T sx, T sy, T sz,
    T qx, T qy, T qz, T qw,
    const T dc[3],
    const T ac[45],
    uint32_t sh_degree,
    const IGSCameraParams& cam,
    T dL_dmean_x, T dL_dmean_y,
    T dL_da, T dL_db, T dL_dc_conic,
    T dL_dopacity,
    const T dL_drgb[3])
{
    Grad3DT<T> g3;
    T tx = T(cam.r00) * px + T(cam.r01) * py + T(cam.r02) * pz + T(cam.tx);
    T ty = T(cam.r10) * px + T(cam.r11) * py + T(cam.r12) * pz + T(cam.ty);
    T tz = T(cam.r20) * px + T(cam.r21) * py + T(cam.r22) * pz + T(cam.tz);
    if (tz <= T(cam.z_near) || tz >= T(cam.z_far)) return g3;

    T inv_z = T(1) / tz;
    T inv_z2 = inv_z * inv_z;

    // Opacity sigmoid derivative
    T opa = (opacity_raw >= T(0))
        ? (T(1) / (T(1) + std::exp(-opacity_raw)))
        : (std::exp(opacity_raw) / (T(1) + std::exp(opacity_raw)));
    g3.d_opacity_raw = dL_dopacity * opa * (T(1) - opa);

    // Forward SH clamp mask + SH backward
    T rgb_tmp[3];
    bool rgb_clamped[3];
    eval_sh_color_t<T>(
        sh_degree,
        px, py, pz,
        T(cam.cam_x), T(cam.cam_y), T(cam.cam_z),
        dc, ac, rgb_tmp, rgb_clamped);
    eval_sh_backward_t<T>(
        sh_degree,
        px, py, pz,
        T(cam.cam_x), T(cam.cam_y), T(cam.cam_z),
        ac, dL_drgb, rgb_clamped,
        g3.d_dc, g3.d_ac, g3.d_pos);

    // Quaternion & scale forward reconstruction
    T qn2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (!(qn2 > T(1e-24))) return g3;
    T inv_qn = T(1) / std::sqrt(qn2);
    T x = qx * inv_qn, y = qy * inv_qn, z = qz * inv_qn, w = qw * inv_qn;

    T r00 = T(1) - T(2) * (y * y + z * z);
    T r01 = T(2) * (x * y - w * z);
    T r02 = T(2) * (x * z + w * y);
    T r10 = T(2) * (x * y + w * z);
    T r11 = T(1) - T(2) * (x * x + z * z);
    T r12 = T(2) * (y * z - w * x);
    T r20 = T(2) * (x * z - w * y);
    T r21 = T(2) * (y * z + w * x);
    T r22 = T(1) - T(2) * (x * x + y * y);

    bool s0_active = (sx >= T(-12) && sx <= T(6));
    bool s1_active = (sy >= T(-12) && sy <= T(6));
    bool s2_active = (sz >= T(-12) && sz <= T(6));
    T sc0 = std::exp(std::clamp(sx, T(-12), T(6)));
    T sc1 = std::exp(std::clamp(sy, T(-12), T(6)));
    T sc2 = std::exp(std::clamp(sz, T(-12), T(6)));

    T m00 = r00 * sc0, m01 = r01 * sc1, m02 = r02 * sc2;
    T m10 = r10 * sc0, m11 = r11 * sc1, m12 = r12 * sc2;
    T m20 = r20 * sc0, m21 = r21 * sc1, m22 = r22 * sc2;

    T s00 = m00 * m00 + m01 * m01 + m02 * m02;
    T s01 = m00 * m10 + m01 * m11 + m02 * m12;
    T s02 = m00 * m20 + m01 * m21 + m02 * m22;
    T s11 = m10 * m10 + m11 * m11 + m12 * m12;
    T s12 = m10 * m20 + m11 * m21 + m12 * m22;
    T s22 = m20 * m20 + m21 * m21 + m22 * m22;

    T lim_x = T(1.3) * T(cam.tan_fovx);
    T lim_y = T(1.3) * T(cam.tan_fovy);
    T raw_ux = tx * inv_z;
    T raw_uy = ty * inv_z;
    T ix = (raw_ux >= -lim_x && raw_ux <= lim_x) ? T(1) : T(0);
    T iy = (raw_uy >= -lim_y && raw_uy <= lim_y) ? T(1) : T(0);
    T ux = std::clamp(raw_ux, -lim_x, lim_x);
    T uy = std::clamp(raw_uy, -lim_y, lim_y);

    T j00 = T(cam.fx) * inv_z;
    T j02 = -T(cam.fx) * ux * inv_z;
    T j11 = T(cam.fy) * inv_z;
    T j12 = -T(cam.fy) * uy * inv_z;

    T t00 = j00 * T(cam.r00) + j02 * T(cam.r20);
    T t01 = j00 * T(cam.r01) + j02 * T(cam.r21);
    T t02 = j00 * T(cam.r02) + j02 * T(cam.r22);
    T t10 = j11 * T(cam.r10) + j12 * T(cam.r20);
    T t11 = j11 * T(cam.r11) + j12 * T(cam.r21);
    T t12 = j11 * T(cam.r12) + j12 * T(cam.r22);

    T st00 = s00 * t00 + s01 * t01 + s02 * t02;
    T st10 = s01 * t00 + s11 * t01 + s12 * t02;
    T st20 = s02 * t00 + s12 * t01 + s22 * t02;

    T st01 = s00 * t10 + s01 * t11 + s02 * t12;
    T st11 = s01 * t10 + s11 * t11 + s12 * t12;
    T st21 = s02 * t10 + s12 * t11 + s22 * t12;

    T cov_xx = t00 * st00 + t01 * st10 + t02 * st20 + T(IGS_EWA_BLUR_EPS);
    T cov_xy = t00 * st01 + t01 * st11 + t02 * st21;
    T cov_yy = t10 * st01 + t11 * st11 + t12 * st21 + T(IGS_EWA_BLUR_EPS);

    T det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > T(1e-8))) return g3;
    T inv_det = T(1) / det;

    T conic_a =  cov_yy * inv_det;
    T conic_b = -cov_xy * inv_det;
    T conic_c =  cov_xx * inv_det;

    // 1. Conic (a, b, c) -> 2D Covariance (cov_xx, cov_xy, cov_yy)
    T e_term = conic_a * dL_da + conic_b * dL_db + conic_c * dL_dc_conic;
    T g_cov_xx = dL_dc_conic * inv_det - conic_a * e_term;
    T g_cov_yy = dL_da * inv_det - conic_c * e_term;
    T g_cov_xy = -dL_db * inv_det - T(2) * conic_b * e_term;
    T g00_2d = g_cov_xx;
    T g01_2d = T(0.5) * g_cov_xy;
    T g11_2d = g_cov_yy;

    // 2. G_Sigma3D = T_mat^T * G_Sigma2D * T_mat (symmetric 3x3)
    T gt_tmp00 = g00_2d * t00 + g01_2d * t10;
    T gt_tmp01 = g00_2d * t01 + g01_2d * t11;
    T gt_tmp02 = g00_2d * t02 + g01_2d * t12;
    T gt_tmp10 = g01_2d * t00 + g11_2d * t10;
    T gt_tmp11 = g01_2d * t01 + g11_2d * t11;
    T gt_tmp12 = g01_2d * t02 + g11_2d * t12;

    T gs00 = t00 * gt_tmp00 + t10 * gt_tmp10;
    T gs01 = t00 * gt_tmp01 + t10 * gt_tmp11;
    T gs02 = t00 * gt_tmp02 + t10 * gt_tmp12;
    T gs11 = t01 * gt_tmp01 + t11 * gt_tmp11;
    T gs12 = t01 * gt_tmp02 + t11 * gt_tmp12;
    T gs22 = t02 * gt_tmp02 + t12 * gt_tmp12;

    // 3. G_T = 2 * G_Sigma2D * (T_mat * Sigma_3D)
    // Note: (T_mat * Sigma_3D) rows are (st00, st10, st20) and (st01, st11, st21)!
    T gt00 = T(2) * (g00_2d * st00 + g01_2d * st01);
    T gt01 = T(2) * (g00_2d * st10 + g01_2d * st11);
    T gt02 = T(2) * (g00_2d * st20 + g01_2d * st21);
    T gt10 = T(2) * (g01_2d * st00 + g11_2d * st01);
    T gt11 = T(2) * (g01_2d * st10 + g11_2d * st11);
    T gt12 = T(2) * (g01_2d * st20 + g11_2d * st21);

    // 4. G_J = G_T * R_cam^T (only nonzero J entries are J00, J02, J11, J12)
    T gj00 = gt00 * T(cam.r00) + gt01 * T(cam.r01) + gt02 * T(cam.r02);
    T gj02 = gt00 * T(cam.r20) + gt01 * T(cam.r21) + gt02 * T(cam.r22);
    T gj11 = gt10 * T(cam.r10) + gt11 * T(cam.r11) + gt12 * T(cam.r12);
    T gj12 = gt10 * T(cam.r20) + gt11 * T(cam.r21) + gt12 * T(cam.r22);

    // 5. Camera-space t = (tx, ty, tz) gradient from mean_2d + EWA Jacobian J
    T g_tx = T(cam.fx) * inv_z * dL_dmean_x - gj02 * T(cam.fx) * inv_z2 * ix;
    T g_ty = T(cam.fy) * inv_z * dL_dmean_y - gj12 * T(cam.fy) * inv_z2 * iy;
    T g_tz = -T(cam.fx) * tx * inv_z2 * dL_dmean_x
           -  T(cam.fy) * ty * inv_z2 * dL_dmean_y
           -  T(cam.fx) * inv_z2 * gj00
           -  T(cam.fy) * inv_z2 * gj11
           +  gj02 * T(cam.fx) * ux * inv_z2 * (T(1) + ix)
           +  gj12 * T(cam.fy) * uy * inv_z2 * (T(1) + iy);

    g3.d_pos[0] += T(cam.r00) * g_tx + T(cam.r10) * g_ty + T(cam.r20) * g_tz;
    g3.d_pos[1] += T(cam.r01) * g_tx + T(cam.r11) * g_ty + T(cam.r21) * g_tz;
    g3.d_pos[2] += T(cam.r02) * g_tx + T(cam.r12) * g_ty + T(cam.r22) * g_tz;

    // 6. G_M = 2 * G_Sigma3D * M -> log-scales & rotation quaternion
    T gm00 = T(2) * (gs00 * m00 + gs01 * m10 + gs02 * m20);
    T gm01 = T(2) * (gs00 * m01 + gs01 * m11 + gs02 * m21);
    T gm02 = T(2) * (gs00 * m02 + gs01 * m12 + gs02 * m22);

    T gm10 = T(2) * (gs01 * m00 + gs11 * m10 + gs12 * m20);
    T gm11 = T(2) * (gs01 * m01 + gs11 * m11 + gs12 * m21);
    T gm12 = T(2) * (gs01 * m02 + gs11 * m12 + gs12 * m22);

    T gm20 = T(2) * (gs02 * m00 + gs12 * m10 + gs22 * m20);
    T gm21 = T(2) * (gs02 * m01 + gs12 * m11 + gs22 * m21);
    T gm22 = T(2) * (gs02 * m02 + gs12 * m12 + gs22 * m22);

    g3.d_scale[0] = s0_active ? (gm00 * m00 + gm10 * m10 + gm20 * m20) : T(0);
    g3.d_scale[1] = s1_active ? (gm01 * m01 + gm11 * m11 + gm21 * m21) : T(0);
    g3.d_scale[2] = s2_active ? (gm02 * m02 + gm12 * m12 + gm22 * m22) : T(0);

    // G_R = G_M * diag(sc0, sc1, sc2)
    T gr00 = gm00 * sc0, gr01 = gm01 * sc1, gr02 = gm02 * sc2;
    T gr10 = gm10 * sc0, gr11 = gm11 * sc1, gr12 = gm12 * sc2;
    T gr20 = gm20 * sc0, gr21 = gm21 * sc1, gr22 = gm22 * sc2;

    T gq_x = T(2) * (y * (gr01 + gr10) + z * (gr02 + gr20) + w * (gr21 - gr12) - T(2) * x * (gr11 + gr22));
    T gq_y = T(2) * (x * (gr01 + gr10) + z * (gr12 + gr21) + w * (gr02 - gr20) - T(2) * y * (gr00 + gr22));
    T gq_z = T(2) * (x * (gr02 + gr20) + y * (gr12 + gr21) + w * (gr10 - gr01) - T(2) * z * (gr00 + gr11));
    T gq_w = T(2) * (x * (gr21 - gr12) + y * (gr02 - gr20) + z * (gr10 - gr01));

    // Unit-normalization projection for raw quaternion
    T gq_dot_q = gq_x * x + gq_y * y + gq_z * z + gq_w * w;
    g3.d_quat[0] = (gq_x - gq_dot_q * x) * inv_qn;
    g3.d_quat[1] = (gq_y - gq_dot_q * y) * inv_qn;
    g3.d_quat[2] = (gq_z - gq_dot_q * z) * inv_qn;
    g3.d_quat[3] = (gq_w - gq_dot_q * w) * inv_qn;

    return g3;
}

// -----------------------------------------------------------------------------
// Coalesced 8-Pairs/Thread (2,048 Pairs/TG) Adaptive 3-Pass (24-Bit, num_tiles <= 1024)
// & 4-Pass (32-Bit, num_tiles > 1024) Stable Radix Sort Mirror (Matches Shaders/RadixSort.metal)
// -----------------------------------------------------------------------------
inline void radix_sort_pairs_cpu(
    std::vector<uint32_t>& keys,
    std::vector<uint32_t>& values,
    uint32_t num_tiles,
    std::vector<IGSTileRange>& out_tile_ranges)
{
    out_tile_ranges.assign(num_tiles, IGSTileRange{0u, 0u});
    const size_t n = keys.size();
    if (n == 0) return;

    const bool     use_24bit  = (num_tiles <= IGS_RADIX_24BIT_MAX_TILES);
    const uint32_t depth_bits = use_24bit ? 14u : 16u;
    const uint32_t num_passes = use_24bit ? 3u : 4u;

    const size_t block_pairs = IGS_RADIX_BLOCK_PAIRS; // 2,048 pairs per 256-thread TG (8 pairs/thread)
    const size_t num_blocks  = (n + block_pairs - 1) / block_pairs;
    std::vector<uint32_t> keys_a(n), vals_a(n);
    std::vector<uint32_t> keys_b(n), vals_b(n);
    if (use_24bit) {
        keys_b = keys;
        vals_b = values;
    } else {
        keys_a = keys;
        vals_a = values;
    }
    std::vector<uint32_t> hist_table(256 * num_blocks);

    for (uint32_t pass = 0u; pass < num_passes; ++pass) {
        const uint32_t shift = pass * 8u;
        const bool src_is_b = (((num_passes - pass) & 1u) != 0u);
        const auto& k_in = src_is_b ? keys_b : keys_a;
        const auto& v_in = src_is_b ? vals_b : vals_a;
        auto& k_out      = src_is_b ? keys_a : keys_b;
        auto& v_out      = src_is_b ? vals_a : vals_b;

        std::fill(hist_table.begin(), hist_table.end(), 0u);

        // Pass A: 8-wave coalesced per-block 256-bin histogram via simd_ballot multisplit
        for (size_t b = 0; b < num_blocks; ++b) {
            uint16_t tg_sg_hist[8][256] = {};
            size_t block_base = b * block_pairs;

            for (size_t w = 0; w < IGS_RADIX_ITEMS_PER_THR; ++w) {
                size_t wave_base = block_base + w * IGS_RADIX_THREADS;
                if (wave_base >= n) break;

                for (size_t sg = 0; sg < 8; ++sg) {
                    uint32_t valid_mask = 0u;
                    uint32_t bins[32] = {};
                    for (size_t lane = 0; lane < 32; ++lane) {
                        size_t gidx = wave_base + sg * 32 + lane;
                        if (gidx < n) {
                            valid_mask |= (1u << lane);
                            bins[lane] = (k_in[gidx] >> shift) & 0xFFu;
                        }
                    }
                    for (size_t lane = 0; lane < 32; ++lane) {
                        if (((valid_mask >> lane) & 1u) == 0u) continue;
                        uint32_t my_bin = bins[lane];
                        uint32_t peer_mask = valid_mask;
                        for (uint32_t bit = 0; bit < 8; ++bit) {
                            bool my_bit = ((my_bin >> bit) & 1u) != 0u;
                            uint32_t bit_mask = 0u;
                            for (size_t j = 0; j < 32; ++j) {
                                if (((bins[j] >> bit) & 1u) != 0u) bit_mask |= (1u << j);
                            }
                            peer_mask &= (my_bit ? bit_mask : ~bit_mask);
                        }
                        uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
                        if ((peer_mask & lower_mask) == 0u) {
                            tg_sg_hist[sg][my_bin] = uint16_t(
                                tg_sg_hist[sg][my_bin] + uint16_t(__builtin_popcount(peer_mask)));
                        }
                    }
                }
            }

            for (size_t bin = 0; bin < 256; ++bin) {
                uint32_t sum = 0u;
                for (size_t sg = 0; sg < 8; ++sg) sum += uint32_t(tg_sg_hist[sg][bin]);
                hist_table[bin * num_blocks + b] = sum;
            }
        }

        // Pass B: exclusive prefix sum across 256 * num_blocks
        uint32_t running = 0u;
        for (size_t idx = 0; idx < hist_table.size(); ++idx) {
            uint32_t c = hist_table[idx];
            hist_table[idx] = running;
            running += c;
        }

        // Pass C: stable 8-wave x (8-simdgroup x 32-lane) multisplit scatter
        for (size_t b = 0; b < num_blocks; ++b) {
            uint32_t tg_bin_base[256] = {};
            for (size_t bin = 0; bin < 256; ++bin) {
                tg_bin_base[bin] = hist_table[bin * num_blocks + b];
            }

            size_t block_base = b * block_pairs;
            for (size_t w = 0; w < IGS_RADIX_ITEMS_PER_THR; ++w) {
                size_t wave_base = block_base + w * IGS_RADIX_THREADS;
                if (wave_base >= n) break;

                uint16_t sg_counts[8][256] = {};
                uint32_t lane_ranks[256] = {};

                for (size_t sg = 0; sg < 8; ++sg) {
                    uint32_t valid_mask = 0u;
                    uint32_t bins[32] = {};
                    for (size_t lane = 0; lane < 32; ++lane) {
                        size_t gidx = wave_base + sg * 32 + lane;
                        if (gidx < n) {
                            valid_mask |= (1u << lane);
                            bins[lane] = (k_in[gidx] >> shift) & 0xFFu;
                        }
                    }
                    for (size_t lane = 0; lane < 32; ++lane) {
                        if (((valid_mask >> lane) & 1u) == 0u) continue;
                        uint32_t my_bin = bins[lane];
                        uint32_t peer_mask = valid_mask;
                        for (uint32_t bit = 0; bit < 8; ++bit) {
                            bool my_bit = ((my_bin >> bit) & 1u) != 0u;
                            uint32_t bit_mask = 0u;
                            for (size_t j = 0; j < 32; ++j) {
                                if (((bins[j] >> bit) & 1u) != 0u) bit_mask |= (1u << j);
                            }
                            peer_mask &= (my_bit ? bit_mask : ~bit_mask);
                        }
                        uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
                        uint32_t r = uint32_t(__builtin_popcount(peer_mask & lower_mask));
                        lane_ranks[sg * 32 + lane] = r;
                        if (r == 0u) {
                            sg_counts[sg][my_bin] = uint16_t(__builtin_popcount(peer_mask));
                        }
                    }
                }

                for (size_t sg = 0; sg < 8; ++sg) {
                    for (size_t lane = 0; lane < 32; ++lane) {
                        size_t tid = sg * 32 + lane;
                        size_t gidx = wave_base + tid;
                        if (gidx >= n) continue;
                        uint32_t my_bin = (k_in[gidx] >> shift) & 0xFFu;
                        uint32_t sg_prefix = 0u;
                        for (size_t s = 0; s < sg; ++s) sg_prefix += uint32_t(sg_counts[s][my_bin]);
                        uint32_t dst = tg_bin_base[my_bin] + sg_prefix + lane_ranks[tid];
                        k_out[dst] = k_in[gidx];
                        v_out[dst] = v_in[gidx];
                    }
                }

                for (size_t bin = 0; bin < 256; ++bin) {
                    uint32_t wave_bin_total = 0u;
                    for (size_t s = 0; s < 8; ++s) wave_bin_total += uint32_t(sg_counts[s][bin]);
                    tg_bin_base[bin] += wave_bin_total;
                }
            }
        }
    }

    // Both 3-pass (B->A->B->A) and 4-pass (A->B->A->B->A) finish in keys_a / vals_a!
    keys.swap(keys_a);
    values.swap(vals_a);

    // Build tile ranges (8 waves of 256 coalesced pairs/TG, shifting by adaptive depth_bits)
    for (size_t b = 0; b < num_blocks; ++b) {
        size_t block_base = b * block_pairs;
        for (size_t w = 0; w < IGS_RADIX_ITEMS_PER_THR; ++w) {
            for (size_t tid = 0; tid < IGS_RADIX_THREADS; ++tid) {
                size_t idx = block_base + w * IGS_RADIX_THREADS + tid;
                if (idx >= n) break;
                uint32_t tile = keys[idx] >> depth_bits;
                if (tile >= num_tiles) continue;
                if (idx == 0 || (keys[idx - 1] >> depth_bits) != tile) {
                    out_tile_ranges[tile].start = uint32_t(idx);
                }
                if (idx + 1 == n || (keys[idx + 1] >> depth_bits) != tile) {
                    out_tile_ranges[tile].end = uint32_t(idx + 1);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Tile Rasterization Forward + ALL 3 Backward Formulations (CPU Reference/Mirror)
// -----------------------------------------------------------------------------
template <typename T>
inline void rasterize_forward_t(
    uint32_t width,
    uint32_t height,
    const std::vector<ProjectedSplatT<T>>& splats,
    const std::vector<uint32_t>& sorted_ids,
    const std::vector<IGSTileRange>& tile_ranges,
    const T bg_rgb[3],
    std::vector<T>& out_rgb,          // [height * width * 3]
    std::vector<T>& out_final_T,      // [height * width]
    std::vector<uint32_t>& out_n_contrib)
{
    uint32_t num_pix = width * height;
    out_rgb.assign(num_pix * 3u, T(0));
    out_final_T.assign(num_pix, T(1));
    out_n_contrib.assign(num_pix, 0u);

    uint32_t tiles_x = (width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    uint32_t tiles_y = (height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;

    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t tile_id = ty * tiles_x + tx;
            IGSTileRange range = tile_ranges[tile_id];
            for (uint32_t ly = 0; ly < IGS_TILE_SIZE; ++ly) {
                uint32_t py = ty * IGS_TILE_SIZE + ly;
                if (py >= height) continue;
                for (uint32_t lx = 0; lx < IGS_TILE_SIZE; ++lx) {
                    uint32_t px = tx * IGS_TILE_SIZE + lx;
                    if (px >= width) continue;

                    uint32_t pidx = py * width + px;
                    T trans = T(1);
                    T cr = T(0), cg = T(0), cb = T(0);
                    uint32_t last_contrib = range.start;

                    for (uint32_t idx = range.start; idx < range.end; ++idx) {
                        const auto& s = splats[sorted_ids[idx]];
                        T dx = T(px) - s.mean_x;
                        T dy = T(py) - s.mean_y;
                        T power = -T(0.5) * (s.conic_a * dx * dx + T(2) * s.conic_b * dx * dy + s.conic_c * dy * dy);
                        if (power > T(0)) continue;
                        T g_val;
                        if constexpr (std::is_same_v<T, float>) {
                            if (power < IGS_MIN_POWER_CUTOFF) continue;
                            g_val = igs_fast_exp_power(power);
                        } else {
                            g_val = std::exp(power);
                        }
                        T alpha_raw = s.opacity * g_val;
                        T alpha = std::min(T(IGS_MAX_ALPHA), alpha_raw);
                        if (alpha < T(IGS_MIN_ALPHA)) continue;

                        T next_T = trans * (T(1) - alpha);
                        if (next_T < T(IGS_STOP_TRANSMITTANCE)) break;

                        T w = trans * alpha;
                        cr += w * s.rgb[0];
                        cg += w * s.rgb[1];
                        cb += w * s.rgb[2];
                        trans = next_T;
                        last_contrib = idx + 1u;
                    }

                    out_rgb[pidx * 3u + 0u] = cr + trans * bg_rgb[0];
                    out_rgb[pidx * 3u + 1u] = cg + trans * bg_rgb[1];
                    out_rgb[pidx * 3u + 2u] = cb + trans * bg_rgb[2];
                    out_final_T[pidx] = trans;
                    out_n_contrib[pidx] = last_contrib;
                }
            }
        }
    }
}

// Mirrors Shaders/RasterBackward.metal across ALL 3 selectable backends:
//   - IGS_BACKEND_SIMDGROUP_MATRIX: 8x8 tile-pixel x 6-moment polynomial factorization
//     (with tile-center coordinates u,v in [-7.5, +7.5] + far-splat centered guard)
//   - IGS_BACKEND_SIMD_BUTTERFLY: 32-lane warp butterfly reduction
//   - IGS_BACKEND_NAIVE_ATOMIC: direct per-pixel accumulation
inline void rasterize_backward_cpu_mirror(
    IGSBackwardBackend backend,
    uint32_t width,
    uint32_t height,
    const std::vector<ProjectedSplatT<float>>& splats,
    const std::vector<uint32_t>& sorted_ids,
    const std::vector<IGSTileRange>& tile_ranges,
    const float bg_rgb[3],
    const std::vector<float>& final_T,
    const std::vector<uint32_t>& n_contrib,
    const std::vector<float>& dL_dpixel, // [height * width * 3]
    std::vector<IGSGrad2D>& out_grad2d,
    std::vector<float>& out_d_color_abs)
{
    out_grad2d.assign(splats.size(), IGSGrad2D{});
    out_d_color_abs.assign(splats.size(), 0.0f);

    uint32_t tiles_x = (width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    uint32_t tiles_y = (height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;

    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t tile_id = ty * tiles_x + tx;
            IGSTileRange range = tile_ranges[tile_id];
            if (range.end <= range.start) continue;

            const float tile_cx = float(tx * IGS_TILE_SIZE) + 7.5f;
            const float tile_cy = float(ty * IGS_TILE_SIZE) + 7.5f;

            // Per-pixel state across the 16x16 = 256 threads of the tile
            float T_cur[256] = {};
            float s_accum[256] = {};
            uint32_t last_c[256] = {};
            float L_pix[256][3] = {};
            bool pix_valid[256] = {};
            float B_poly[256][8] = {};
            float B_color[256][8] = {};

            for (uint32_t p = 0; p < 256u; ++p) {
                uint32_t lx = p & 15u;
                uint32_t ly = p >> 4u;
                uint32_t px = tx * IGS_TILE_SIZE + lx;
                uint32_t py = ty * IGS_TILE_SIZE + ly;
                float u = float(px) - tile_cx;
                float v = float(py) - tile_cy;
                B_poly[p][0] = 1.0f;
                B_poly[p][1] = u;
                B_poly[p][2] = v;
                B_poly[p][3] = u * u;
                B_poly[p][4] = u * v;
                B_poly[p][5] = v * v;

                if (px < width && py < height) {
                    pix_valid[p] = true;
                    uint32_t pidx = py * width + px;
                    T_cur[p] = final_T[pidx];
                    last_c[p] = n_contrib[pidx];
                    L_pix[p][0] = dL_dpixel[pidx * 3u + 0u];
                    L_pix[p][1] = dL_dpixel[pidx * 3u + 1u];
                    L_pix[p][2] = dL_dpixel[pidx * 3u + 2u];
                    s_accum[p] = T_cur[p] * (
                        L_pix[p][0] * bg_rgb[0] +
                        L_pix[p][1] * bg_rgb[1] +
                        L_pix[p][2] * bg_rgb[2]);
                    float lum = (L_pix[p][0] + L_pix[p][1] + L_pix[p][2]) * (1.0f / 3.0f);
                    B_color[p][0] = L_pix[p][0];
                    B_color[p][1] = L_pix[p][1];
                    B_color[p][2] = L_pix[p][2];
                    B_color[p][3] = 1.0f;
                    B_color[p][4] = u * lum;
                    B_color[p][5] = v * lum;
                    B_color[p][6] = std::fabs(lum);
                }
            }

            if (backend == IGS_BACKEND_SIMDGROUP_MATRIX) {
                // Process back-to-front in 32-splat batches (4 sub-groups of 8 splats)
                // mirroring v3 kBackwardSimdgroupMatrix (simd_ballot sub-batch/quadrant skip +
                // tg_any_far guard + 256-thread coalesced reduction)
                int32_t cur_end = int32_t(range.end);
                while (cur_end > int32_t(range.start)) {
                    int32_t  batch_start = std::max(int32_t(range.start), cur_end - 32);
                    uint32_t batch_cnt   = uint32_t(cur_end - batch_start);
                    uint32_t num_subs    = (batch_cnt + 7u) >> 3u;

                    bool  far_flag[32]       = {};
                    bool  batch_has_far      = false;
                    float far_moments[32][6] = {};

                    for (uint32_t g = 0; g < batch_cnt; ++g) {
                        uint32_t gid = sorted_ids[uint32_t(batch_start) + g];
                        float mu_u = splats[gid].mean_x - tile_cx;
                        float mu_v = splats[gid].mean_y - tile_cy;
                        far_flag[g] = (std::max(std::fabs(mu_u), std::fabs(mu_v)) > 16.0f);
                        if (far_flag[g]) batch_has_far = true;
                    }

                    float acc_poly[4][8][8]  = {};
                    float acc_color[4][8][8] = {};

                    // Step back-to-front across the 4 sub-batches of 8 splats
                    for (int32_t sub_i = int32_t(num_subs) - 1; sub_i >= 0; --sub_i) {
                        uint32_t sub     = uint32_t(sub_i);
                        uint32_t g_base  = sub * 8u;
                        uint32_t sub_cnt = std::min<uint32_t>(8u, batch_cnt - g_base);

                        float gamma_sub[8][256] = {};
                        float w_sub[8][256]     = {};
                        uint32_t sg_hit_masks[8] = {};

                        for (uint32_t p = 0; p < 256u; ++p) {
                            if (!pix_valid[p]) continue;
                            uint32_t px = tx * IGS_TILE_SIZE + (p & 15u);
                            uint32_t py = ty * IGS_TILE_SIZE + (p >> 4u);
                            bool any_hit_8 = false;

                            for (int32_t lg = int32_t(sub_cnt) - 1; lg >= 0; --lg) {
                                uint32_t gi = g_base + uint32_t(lg);
                                uint32_t list_idx = uint32_t(batch_start) + gi;
                                if (list_idx >= last_c[p]) continue;
                                uint32_t gid = sorted_ids[list_idx];
                                const auto& s = splats[gid];
                                float dx = float(px) - s.mean_x;
                                float dy = float(py) - s.mean_y;
                                float power = -0.5f * (s.conic_a * dx * dx + 2.0f * s.conic_b * dx * dy + s.conic_c * dy * dy);
                                if (power > 0.0f || power < IGS_MIN_POWER_CUTOFF) continue;
                                float g_val = igs_fast_exp_power(power);
                                float alpha_raw = s.opacity * g_val;
                                float alpha = std::min(IGS_MAX_ALPHA, alpha_raw);
                                if (alpha < IGS_MIN_ALPHA) continue;

                                any_hit_8 = true;
                                float inv_one_minus = 1.0f / (1.0f - alpha);
                                float T_prev = T_cur[p] * inv_one_minus;
                                T_cur[p] = T_prev;

                                float L_dot_c = L_pix[p][0] * s.rgb[0] + L_pix[p][1] * s.rgb[1] + L_pix[p][2] * s.rgb[2];
                                float dL_dalpha = T_prev * L_dot_c - s_accum[p] * inv_one_minus;
                                s_accum[p] += T_prev * alpha * L_dot_c;

                                w_sub[lg][p] = T_prev * alpha;
                                float gamma = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * alpha) : 0.0f;
                                if (!far_flag[gi]) {
                                    gamma_sub[lg][p] = gamma;
                                } else if (batch_has_far) {
                                    far_moments[gi][0] += gamma;
                                    far_moments[gi][1] += gamma * dx;
                                    far_moments[gi][2] += gamma * dy;
                                    far_moments[gi][3] += gamma * dx * dx;
                                    far_moments[gi][4] += gamma * dx * dy;
                                    far_moments[gi][5] += gamma * dy * dy;
                                }
                            }

                            if (any_hit_8) {
                                sg_hit_masks[p >> 5u] |= (1u << (p & 31u));
                            }
                        }

                        // 8 simdgroups x 4 quadrants of 8 pixels with simd_ballot skip
                        for (uint32_t sg = 0; sg < 8u; ++sg) {
                            uint32_t sg_mask = sg_hit_masks[sg];
                            if (sg_mask == 0u) continue;
                            for (uint32_t m = 0; m < 4u; ++m) {
                                if (((sg_mask >> (m * 8u)) & 0xFFu) == 0u) continue;
                                uint32_t p_base = sg * 32u + m * 8u;
                                for (uint32_t r = 0; r < 8u; ++r) {
                                    for (uint32_t c = 0; c < 8u; ++c) {
                                        double sum_p = 0.0;
                                        double sum_c = 0.0;
                                        for (uint32_t k = 0; k < 8u; ++k) {
                                            sum_p += double(gamma_sub[r][p_base + k]) * double(B_poly[p_base + k][c]);
                                            sum_c += double(w_sub[r][p_base + k]) * double(B_color[p_base + k][c]);
                                        }
                                        acc_poly[sub][r][c] += float(sum_p);
                                        acc_color[sub][r][c] += float(sum_c);
                                    }
                                }
                            }
                        }
                    }

                    // Reconstruct exact 2D Gaussian gradients across all 32 splats in batch
                    for (uint32_t g = 0; g < batch_cnt; ++g) {
                        uint32_t sub = g >> 3u;
                        uint32_t lg  = g & 7u;
                        float vis_w  = acc_color[sub][lg][3];
                        if (!(vis_w > 0.0f)) continue;

                        uint32_t gid = sorted_ids[uint32_t(batch_start) + g];
                        const auto& s = splats[gid];
                        float mu_u = s.mean_x - tile_cx;
                        float mu_v = s.mean_y - tile_cy;
                        auto& dst = out_grad2d[gid];

                        if (!far_flag[g]) {
                            float M0  = acc_poly[sub][lg][0];
                            float Mx  = acc_poly[sub][lg][1];
                            float My  = acc_poly[sub][lg][2];
                            float Mxx = acc_poly[sub][lg][3];
                            float Mxy = acc_poly[sub][lg][4];
                            float Myy = acc_poly[sub][lg][5];

                            float Mdx = std::fma(-mu_u, M0, Mx);
                            float Mdy = std::fma(-mu_v, M0, My);
                            dst.d_conic_a += -0.5f * std::fma(-mu_u, Mdx + Mx, Mxx);
                            dst.d_conic_b += -std::fma(-mu_v, Mx, std::fma(-mu_u, Mdy, Mxy));
                            dst.d_conic_c += -0.5f * std::fma(-mu_v, Mdy + My, Myy);
                            dst.d_mean_x  += std::fma(s.conic_a, Mdx, s.conic_b * Mdy);
                            dst.d_mean_y  += std::fma(s.conic_b, Mdx, s.conic_c * Mdy);
                            dst.d_opacity += (s.opacity > 1e-8f) ? (M0 / s.opacity) : 0.0f;
                        } else {
                            float M0  = far_moments[g][0];
                            float Mdx = far_moments[g][1];
                            float Mdy = far_moments[g][2];
                            dst.d_conic_a += -0.5f * far_moments[g][3];
                            dst.d_conic_b += -far_moments[g][4];
                            dst.d_conic_c += -0.5f * far_moments[g][5];
                            dst.d_mean_x  += s.conic_a * Mdx + s.conic_b * Mdy;
                            dst.d_mean_y  += s.conic_b * Mdx + s.conic_c * Mdy;
                            dst.d_opacity += (s.opacity > 1e-8f) ? (M0 / s.opacity) : 0.0f;
                        }

                        float c_r = acc_color[sub][lg][0];
                        float c_g = acc_color[sub][lg][1];
                        float c_b = acc_color[sub][lg][2];
                        float c_lum = (c_r + c_g + c_b) * (1.0f / 3.0f);
                        dst.d_color_r      += c_r;
                        dst.d_color_g      += c_g;
                        dst.d_color_b      += c_b;
                        dst.vis_weight_sum += vis_w;
                        dst.dipole_x       += acc_color[sub][lg][4] - mu_u * c_lum;
                        dst.dipole_y       += acc_color[sub][lg][5] - mu_v * c_lum;
                        out_d_color_abs[gid] += acc_color[sub][lg][6];
                    }

                    cur_end = batch_start;
                }
            } else {
                // Butterfly (32-lane reduction) and Naive Atomic share direct centered per-Gaussian stepping
                for (int32_t idx = int32_t(range.end) - 1; idx >= int32_t(range.start); --idx) {
                    uint32_t gid = sorted_ids[uint32_t(idx)];
                    const auto& s = splats[gid];
                    IGSGrad2D tile_g = {};
                    float tile_abs = 0.0f;

                    for (uint32_t sg = 0; sg < 8u; ++sg) {
                        IGSGrad2D sg_g = {};
                        float sg_abs = 0.0f;
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            uint32_t p = sg * 32u + lane;
                            if (!pix_valid[p] || uint32_t(idx) >= last_c[p]) continue;
                            uint32_t px = tx * IGS_TILE_SIZE + (p & 15u);
                            uint32_t py = ty * IGS_TILE_SIZE + (p >> 4u);
                            float dx = float(px) - s.mean_x;
                            float dy = float(py) - s.mean_y;
                            float power = -0.5f * (s.conic_a * dx * dx + 2.0f * s.conic_b * dx * dy + s.conic_c * dy * dy);
                            if (power > 0.0f || power < IGS_MIN_POWER_CUTOFF) continue;
                            float g_val = igs_fast_exp_power(power);
                            float alpha_raw = s.opacity * g_val;
                            float alpha = std::min(IGS_MAX_ALPHA, alpha_raw);
                            if (alpha < IGS_MIN_ALPHA) continue;

                            float inv_one_minus = 1.0f / (1.0f - alpha);
                            float T_prev = T_cur[p] * inv_one_minus;
                            T_cur[p] = T_prev;

                            float L_dot_c = L_pix[p][0] * s.rgb[0] + L_pix[p][1] * s.rgb[1] + L_pix[p][2] * s.rgb[2];
                            float dL_dalpha = T_prev * L_dot_c - s_accum[p] * inv_one_minus;
                            s_accum[p] += T_prev * alpha * L_dot_c;

                            float w = T_prev * alpha;
                            float lum = (L_pix[p][0] + L_pix[p][1] + L_pix[p][2]) * (1.0f / 3.0f);
                            float gamma = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * alpha) : 0.0f;
                            float d_opa = (alpha_raw <= IGS_MAX_ALPHA) ? (dL_dalpha * g_val) : 0.0f;

                            IGSGrad2D cur = {};
                            cur.d_mean_x  = gamma * (s.conic_a * dx + s.conic_b * dy);
                            cur.d_mean_y  = gamma * (s.conic_b * dx + s.conic_c * dy);
                            cur.d_conic_a = -0.5f * gamma * dx * dx;
                            cur.d_conic_b = -gamma * dx * dy;
                            cur.d_conic_c = -0.5f * gamma * dy * dy;
                            cur.d_opacity = d_opa;
                            cur.d_color_r = w * L_pix[p][0];
                            cur.d_color_g = w * L_pix[p][1];
                            cur.d_color_b = w * L_pix[p][2];
                            cur.vis_weight_sum = w;
                            cur.dipole_x = w * lum * dx;
                            cur.dipole_y = w * lum * dy;
                            float cur_abs = w * std::fabs(lum);

                            if (backend == IGS_BACKEND_NAIVE_ATOMIC) {
                                auto& dst = out_grad2d[gid];
                                dst.d_mean_x += cur.d_mean_x;
                                dst.d_mean_y += cur.d_mean_y;
                                dst.d_conic_a += cur.d_conic_a;
                                dst.d_conic_b += cur.d_conic_b;
                                dst.d_conic_c += cur.d_conic_c;
                                dst.d_opacity += cur.d_opacity;
                                dst.d_color_r += cur.d_color_r;
                                dst.d_color_g += cur.d_color_g;
                                dst.d_color_b += cur.d_color_b;
                                dst.vis_weight_sum += cur.vis_weight_sum;
                                dst.dipole_x += cur.dipole_x;
                                dst.dipole_y += cur.dipole_y;
                                out_d_color_abs[gid] += cur_abs;
                            } else {
                                sg_g.d_mean_x += cur.d_mean_x;
                                sg_g.d_mean_y += cur.d_mean_y;
                                sg_g.d_conic_a += cur.d_conic_a;
                                sg_g.d_conic_b += cur.d_conic_b;
                                sg_g.d_conic_c += cur.d_conic_c;
                                sg_g.d_opacity += cur.d_opacity;
                                sg_g.d_color_r += cur.d_color_r;
                                sg_g.d_color_g += cur.d_color_g;
                                sg_g.d_color_b += cur.d_color_b;
                                sg_g.vis_weight_sum += cur.vis_weight_sum;
                                sg_g.dipole_x += cur.dipole_x;
                                sg_g.dipole_y += cur.dipole_y;
                                sg_abs += cur_abs;
                            }
                        }
                        if (backend == IGS_BACKEND_SIMD_BUTTERFLY) {
                            tile_g.d_mean_x += sg_g.d_mean_x;
                            tile_g.d_mean_y += sg_g.d_mean_y;
                            tile_g.d_conic_a += sg_g.d_conic_a;
                            tile_g.d_conic_b += sg_g.d_conic_b;
                            tile_g.d_conic_c += sg_g.d_conic_c;
                            tile_g.d_opacity += sg_g.d_opacity;
                            tile_g.d_color_r += sg_g.d_color_r;
                            tile_g.d_color_g += sg_g.d_color_g;
                            tile_g.d_color_b += sg_g.d_color_b;
                            tile_g.vis_weight_sum += sg_g.vis_weight_sum;
                            tile_g.dipole_x += sg_g.dipole_x;
                            tile_g.dipole_y += sg_g.dipole_y;
                            tile_abs += sg_abs;
                        }
                    }

                    if (backend == IGS_BACKEND_SIMD_BUTTERFLY) {
                        auto& dst = out_grad2d[gid];
                        dst.d_mean_x += tile_g.d_mean_x;
                        dst.d_mean_y += tile_g.d_mean_y;
                        dst.d_conic_a += tile_g.d_conic_a;
                        dst.d_conic_b += tile_g.d_conic_b;
                        dst.d_conic_c += tile_g.d_conic_c;
                        dst.d_opacity += tile_g.d_opacity;
                        dst.d_color_r += tile_g.d_color_r;
                        dst.d_color_g += tile_g.d_color_g;
                        dst.d_color_b += tile_g.d_color_b;
                        dst.vis_weight_sum += tile_g.vis_weight_sum;
                        dst.dipole_x += tile_g.dipole_x;
                        dst.dipole_y += tile_g.dipole_y;
                        out_d_color_abs[gid] += tile_abs;
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused L1 + D-SSIM + L2 + Optional Charbonnier 3x3 Laplacian Edge Loss
// -----------------------------------------------------------------------------
template <typename T>
inline const std::array<T, 11>& ssim_kernel_1d() {
    static const std::array<T, 11> k = []() {
        std::array<T, 11> w{};
        T sum = T(0);
        for (int i = -5; i <= 5; ++i) {
            T v = std::exp(-T(i * i) / (T(2) * T(1.5) * T(1.5)));
            w[size_t(i + 5)] = v;
            sum += v;
        }
        for (size_t i = 0; i < 11; ++i) w[i] /= sum;
        return w;
    }();
    return k;
}

template <typename T>
inline T compute_fused_loss_and_grad_t(
    uint32_t width,
    uint32_t height,
    const T* rendered_rgb, // [H * W * 3]
    const T* target_rgb,   // [H * W * 3]
    T w_l1,
    T w_dssim,
    T w_l2,
    T w_edge,              // > 0 in edge_aware mode
    std::vector<T>* out_grad)
{
    const uint32_t num_pix = width * height;
    const T inv_n = T(1) / T(3u * num_pix);
    if (out_grad) out_grad->assign(num_pix * 3u, T(0));

    T total_loss = T(0);
    const T smooth_eps = T(1e-6); // differentiable Huber/Charbonnier corner at 0

    // 1. Pointwise smooth-L1 (eps=1e-6 matches L1 everywhere away from 0) + L2
    for (uint32_t i = 0; i < num_pix * 3u; ++i) {
        T diff = rendered_rgb[i] - target_rgb[i];
        T abs_smooth = std::sqrt(diff * diff + smooth_eps * smooth_eps);
        total_loss += inv_n * (w_l1 * abs_smooth + T(0.5) * w_l2 * diff * diff);
        if (out_grad) {
            (*out_grad)[i] += inv_n * (w_l1 * (diff / abs_smooth) + w_l2 * diff);
        }
    }

    // 2. Separable 11x11 Gaussian D-SSIM forward + exact adjoint convolution
    if (w_dssim > T(0)) {
        const auto& kw = ssim_kernel_1d<T>();
        const T C1 = T(0.01 * 0.01);
        const T C2 = T(0.03 * 0.03);

        auto sample_clamped = [&](const std::vector<T>& img, int x, int y) -> T {
            int cx = std::clamp(x, 0, int(width) - 1);
            int cy = std::clamp(y, 0, int(height) - 1);
            return img[size_t(cy) * width + size_t(cx)];
        };

        auto convolve_sep = [&](const std::vector<T>& src, std::vector<T>& dst) {
            std::vector<T> tmp(num_pix, T(0));
            for (int y = 0; y < int(height); ++y) {
                for (int x = 0; x < int(width); ++x) {
                    T s = T(0);
                    for (int k = -5; k <= 5; ++k) {
                        s += kw[size_t(k + 5)] * sample_clamped(src, x + k, y);
                    }
                    tmp[size_t(y) * width + size_t(x)] = s;
                }
            }
            dst.assign(num_pix, T(0));
            for (int y = 0; y < int(height); ++y) {
                for (int x = 0; x < int(width); ++x) {
                    T s = T(0);
                    for (int k = -5; k <= 5; ++k) {
                        s += kw[size_t(k + 5)] * sample_clamped(tmp, x, y + k);
                    }
                    dst[size_t(y) * width + size_t(x)] = s;
                }
            }
        };

        // Adjoint of clamped-border separable 11x11 convolution!
        auto convolve_sep_adjoint = [&](const std::vector<T>& grad_out, std::vector<T>& grad_in) {
            std::vector<T> tmp(num_pix, T(0));
            for (int y = 0; y < int(height); ++y) {
                for (int x = 0; x < int(width); ++x) {
                    T g = grad_out[size_t(y) * width + size_t(x)];
                    for (int k = -5; k <= 5; ++k) {
                        int cy = std::clamp(y + k, 0, int(height) - 1);
                        tmp[size_t(cy) * width + size_t(x)] += kw[size_t(k + 5)] * g;
                    }
                }
            }
            grad_in.assign(num_pix, T(0));
            for (int y = 0; y < int(height); ++y) {
                for (int x = 0; x < int(width); ++x) {
                    T g = tmp[size_t(y) * width + size_t(x)];
                    for (int k = -5; k <= 5; ++k) {
                        int cx = std::clamp(x + k, 0, int(width) - 1);
                        grad_in[size_t(y) * width + size_t(cx)] += kw[size_t(k + 5)] * g;
                    }
                }
            }
        };

        for (uint32_t ch = 0; ch < 3u; ++ch) {
            std::vector<T> X(num_pix), Y(num_pix), XX(num_pix), YY(num_pix), XY(num_pix);
            for (uint32_t p = 0; p < num_pix; ++p) {
                T xv = rendered_rgb[p * 3u + ch];
                T yv = target_rgb[p * 3u + ch];
                X[p] = xv;
                Y[p] = yv;
                XX[p] = xv * xv;
                YY[p] = yv * yv;
                XY[p] = xv * yv;
            }
            std::vector<T> mu_x, mu_y, m_xx, m_yy, m_xy;
            convolve_sep(X, mu_x);
            convolve_sep(Y, mu_y);
            convolve_sep(XX, m_xx);
            convolve_sep(YY, m_yy);
            convolve_sep(XY, m_xy);

            std::vector<T> alpha0(num_pix), alpha_xx(num_pix), alpha_xy(num_pix);
            const T scale_dssim = -T(0.5) * w_dssim * inv_n; // d/d(SSIM) of 0.5*(1 - SSIM)
            for (uint32_t q = 0; q < num_pix; ++q) {
                T mx = mu_x[q], my = mu_y[q];
                T sxx = m_xx[q] - mx * mx;
                T syy = m_yy[q] - my * my;
                T sxy = m_xy[q] - mx * my;
                T A1 = T(2) * mx * my + C1;
                T A2 = T(2) * sxy + C2;
                T B1 = mx * mx + my * my + C1;
                T B2 = sxx + syy + C2;
                T ssim_q = (A1 * A2) / (B1 * B2);
                total_loss += w_dssim * inv_n * T(0.5) * (T(1) - ssim_q);

                if (out_grad) {
                    alpha0[q]   = scale_dssim * ((T(2) * my * (A2 - A1)) / (B1 * B2)
                                + T(2) * mx * ssim_q * (T(1) / B2 - T(1) / B1));
                    alpha_xx[q] = scale_dssim * (-ssim_q / B2);
                    alpha_xy[q] = scale_dssim * ((T(2) * A1) / (B1 * B2));
                }
            }

            if (out_grad) {
                std::vector<T> w_a0, w_axx, w_axy;
                convolve_sep_adjoint(alpha0, w_a0);
                convolve_sep_adjoint(alpha_xx, w_axx);
                convolve_sep_adjoint(alpha_xy, w_axy);
                for (uint32_t p = 0; p < num_pix; ++p) {
                    (*out_grad)[p * 3u + ch] += w_a0[p] + T(2) * X[p] * w_axx[p] + Y[p] * w_axy[p];
                }
            }
        }
    }

    // 3. Optional 3x3 Laplacian high-frequency Charbonnier edge loss (--loss-mode edge_aware)
    if (w_edge > T(0)) {
        const T charb_eps = T(1e-3);
        auto idx_clamped = [&](int x, int y) -> size_t {
            int cx = std::clamp(x, 0, int(width) - 1);
            int cy = std::clamp(y, 0, int(height) - 1);
            return size_t(cy) * width + size_t(cx);
        };

        for (uint32_t ch = 0; ch < 3u; ++ch) {
            std::vector<T> r_lap(num_pix, T(0));
            for (int y = 0; y < int(height); ++y) {
                for (int x = 0; x < int(width); ++x) {
                    size_t c  = idx_clamped(x, y);
                    size_t l  = idx_clamped(x - 1, y);
                    size_t r  = idx_clamped(x + 1, y);
                    size_t u  = idx_clamped(x, y - 1);
                    size_t dn = idx_clamped(x, y + 1);

                    T lap_x = T(4) * rendered_rgb[c * 3u + ch]
                            - rendered_rgb[l * 3u + ch] - rendered_rgb[r * 3u + ch]
                            - rendered_rgb[u * 3u + ch] - rendered_rgb[dn * 3u + ch];
                    T lap_y = T(4) * target_rgb[c * 3u + ch]
                            - target_rgb[l * 3u + ch] - target_rgb[r * 3u + ch]
                            - target_rgb[u * 3u + ch] - target_rgb[dn * 3u + ch];
                    T d_lap = lap_x - lap_y;
                    T c_val = std::sqrt(d_lap * d_lap + charb_eps * charb_eps);
                    total_loss += w_edge * inv_n * c_val;
                    r_lap[c] = w_edge * inv_n * (d_lap / c_val);
                }
            }
            if (out_grad) {
                for (int y = 0; y < int(height); ++y) {
                    for (int x = 0; x < int(width); ++x) {
                        T g = r_lap[size_t(y) * width + size_t(x)];
                        (*out_grad)[idx_clamped(x, y) * 3u + ch]     += T(4) * g;
                        (*out_grad)[idx_clamped(x - 1, y) * 3u + ch] -= g;
                        (*out_grad)[idx_clamped(x + 1, y) * 3u + ch] -= g;
                        (*out_grad)[idx_clamped(x, y - 1) * 3u + ch] -= g;
                        (*out_grad)[idx_clamped(x, y + 1) * 3u + ch] -= g;
                    }
                }
            }
        }
    }

    return total_loss;
}

// -----------------------------------------------------------------------------
// Per-View 32x32 Super-Tile Selection & Active-Only EMA Update (CPU Mirror of v3.1)
// -----------------------------------------------------------------------------
inline void mark_supertile_active_children_cpu(
    std::vector<uint32_t>& active_tile_bits,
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
            active_tile_bits[t >> 5u] |= (1u << (t & 31u));
        }
    }
}

inline uint32_t select_active_supertiles_for_view_cpu(
    uint32_t tiles_x,
    uint32_t tiles_y,
    const IGSSuperTileViewParams& view_params,
    const std::vector<float>& super_tile_ema,       // [num_frames * max_st_per_view]
    const std::vector<uint32_t>& super_tile_seeded, // [num_frames]
    std::vector<uint32_t>& out_active_tile_bits,
    std::vector<uint32_t>& out_active_tile_list,
    IGSIndirectDispatchArgs& out_indirect_args)
{
    const uint32_t num_tiles = tiles_x * tiles_y;
    const uint32_t st_x      = (tiles_x + 1u) >> 1u;
    const uint32_t st_y      = (tiles_y + 1u) >> 1u;
    const uint32_t num_st    = st_x * st_y;
    const uint32_t words     = (num_tiles + 31u) >> 5u;

    out_active_tile_bits.assign(words, 0u);
    out_active_tile_list.clear();

    const bool is_seeded = (view_params.frame_idx < super_tile_seeded.size()) &&
                           (super_tile_seeded[view_params.frame_idx] != 0u);
    const bool select_all = (view_params.active_tiles_ratio >= 0.999f) ||
                            (num_st == 0u) ||
                            (!is_seeded);

    if (select_all) {
        out_active_tile_list.resize(num_tiles);
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            out_active_tile_bits[t >> 5u] |= (1u << (t & 31u));
            out_active_tile_list[t] = t;
        }
        out_indirect_args = {num_tiles, 1u, 1u, num_tiles};
        return num_tiles;
    }

    const size_t base_off = size_t(view_params.frame_idx) * size_t(view_params.max_st_per_view);
    float mn = 1e30f, mx = -1e30f;
    for (uint32_t i = 0u; i < num_st; ++i) {
        float v = super_tile_ema[base_off + i];
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    const float span     = mx - mn;
    const float inv_span = (span > 1e-20f) ? (255.99f / span) : 0.0f;

    const uint32_t total_keep_st = std::clamp<uint32_t>(
        uint32_t(std::ceil(view_params.active_tiles_ratio * float(num_st))), 1u, num_st);
    const float exploit_ratio    = std::max(0.0f, view_params.active_tiles_ratio - 0.05f);
    const uint32_t exploit_keep  = (exploit_ratio > 0.0f)
        ? std::clamp<uint32_t>(uint32_t(std::ceil(exploit_ratio * float(num_st))), 1u, total_keep_st)
        : 0u;
    const uint32_t audit_keep    = total_keep_st - exploit_keep;

    if (exploit_keep > 0u) {
        uint32_t hist[256] = {};
        for (uint32_t i = 0u; i < num_st; ++i) {
            uint32_t b = (inv_span > 0.0f)
                ? std::min(255u, uint32_t(std::max(0.0f, super_tile_ema[base_off + i] - mn) * inv_span))
                : 255u;
            hist[b] += 1u;
        }
        uint32_t acc = 0u, c_bin = 0u;
        for (int32_t b = 255; b >= 0; --b) {
            if (acc + hist[b] >= exploit_keep) {
                c_bin = uint32_t(b);
                break;
            }
            acc += hist[b];
        }
        int32_t tie_quota = int32_t(exploit_keep - acc);
        for (uint32_t i = 0u; i < num_st; ++i) {
            uint32_t b = (inv_span > 0.0f)
                ? std::min(255u, uint32_t(std::max(0.0f, super_tile_ema[base_off + i] - mn) * inv_span))
                : 255u;
            bool take = (b > c_bin) || (b == c_bin && (tie_quota-- > 0));
            if (take) {
                mark_supertile_active_children_cpu(out_active_tile_bits, i, st_x, tiles_x, tiles_y);
            }
        }
    }

    if (audit_keep > 0u) {
        uint32_t hist[256] = {};
        for (uint32_t i = 0u; i < num_st; ++i) {
            uint32_t anchor_tid = ((i / st_x) * 2u) * tiles_x + ((i % st_x) * 2u);
            if (!igs_is_tile_active(out_active_tile_bits.data(), anchor_tid, true)) {
                float u = igs_pcg32_uniform01(view_params.step_index, view_params.frame_idx, i);
                hist[std::min(255u, uint32_t(u * 256.0f))] += 1u;
            }
        }
        uint32_t acc = 0u, c_bin = 0u;
        for (int32_t b = 255; b >= 0; --b) {
            if (acc + hist[b] >= audit_keep) {
                c_bin = uint32_t(b);
                break;
            }
            acc += hist[b];
        }
        int32_t tie_quota = int32_t(audit_keep - acc);
        for (uint32_t i = 0u; i < num_st; ++i) {
            uint32_t anchor_tid = ((i / st_x) * 2u) * tiles_x + ((i % st_x) * 2u);
            if (!igs_is_tile_active(out_active_tile_bits.data(), anchor_tid, true)) {
                float u = igs_pcg32_uniform01(view_params.step_index, view_params.frame_idx, i);
                uint32_t ub = std::min(255u, uint32_t(u * 256.0f));
                bool take = (ub > c_bin) || (ub == c_bin && (tie_quota-- > 0));
                if (take) {
                    mark_supertile_active_children_cpu(out_active_tile_bits, i, st_x, tiles_x, tiles_y);
                }
            }
        }
    }

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        if (igs_is_tile_active(out_active_tile_bits.data(), t, true)) {
            out_active_tile_list.push_back(t);
        }
    }
    uint32_t cnt = uint32_t(out_active_tile_list.size());
    out_indirect_args = {cnt, 1u, 1u, cnt};
    return cnt;
}

inline void update_supertile_ema_for_view_cpu(
    uint32_t tiles_x,
    uint32_t tiles_y,
    const IGSSuperTileViewParams& view_params,
    const std::vector<uint32_t>& active_tile_bits,
    const IGSIndirectDispatchArgs& indirect_args,
    std::vector<float>& super_tile_cur,
    std::vector<float>& super_tile_ema,
    std::vector<uint32_t>& super_tile_seeded)
{
    const uint32_t num_tiles   = tiles_x * tiles_y;
    const uint32_t st_x        = (tiles_x + 1u) >> 1u;
    const uint32_t st_y        = (tiles_y + 1u) >> 1u;
    const uint32_t num_st      = st_x * st_y;
    const size_t   base_off    = size_t(view_params.frame_idx) * size_t(view_params.max_st_per_view);
    const bool     full_active = (indirect_args.threadgroups_x >= num_tiles) ||
                                 (view_params.active_tiles_ratio >= 0.999f);

    for (uint32_t st = 0u; st < num_st; ++st) {
        uint32_t anchor_tid = ((st / st_x) * 2u) * tiles_x + ((st % st_x) * 2u);
        bool st_active = full_active || igs_is_tile_active(active_tile_bits.data(), anchor_tid, true);
        float cur = (st < super_tile_cur.size()) ? super_tile_cur[st] : 0.0f;
        if (st < super_tile_cur.size()) super_tile_cur[st] = 0.0f;
        if (st_active) {
            float prev = super_tile_ema[base_off + st];
            super_tile_ema[base_off + st] = (prev <= 0.0f) ? cur : (0.8f * prev + 0.2f * cur);
        }
    }
    if (full_active && num_tiles > 0u) {
        super_tile_seeded[view_params.frame_idx] = 1u;
    }
}

inline uint32_t select_active_tiles_cpu(
    uint32_t tiles_x,
    uint32_t tiles_y,
    const std::vector<float>& super_tile_ema, // [st_y * st_x]
    float active_ratio,
    std::vector<uint32_t>& out_active_tile_bits)
{
    uint32_t st_x = (tiles_x + 1u) >> 1u;
    uint32_t st_y = (tiles_y + 1u) >> 1u;
    IGSSuperTileViewParams vp{};
    vp.frame_idx          = 0u;
    vp.max_st_per_view    = std::max(1u, st_x * st_y);
    vp.step_index         = 1u;
    vp.active_tiles_ratio = active_ratio;
    std::vector<uint32_t> seeded = {super_tile_ema.empty() ? 0u : 1u};
    std::vector<uint32_t> list;
    IGSIndirectDispatchArgs args{};
    return select_active_supertiles_for_view_cpu(
        tiles_x, tiles_y, vp, super_tile_ema, seeded, out_active_tile_bits, list, args);
}

// -----------------------------------------------------------------------------
// Exact Tile-Halo 2-Pass Separable (11 + 11) D-SSIM Mirror (Matches LossAndSuperTiles.metal)
// Supports both full-frame 2D grid and indirect active-tile list + Coupled-Neumann halo clamp!
// -----------------------------------------------------------------------------
inline float compute_tile_halo_separable_loss_cpu_mirror(
    uint32_t width,
    uint32_t height,
    const float* rendered_rgb,
    const float* target_rgb,
    float w_l1,
    float w_dssim,
    float w_l2,
    float w_edge,
    std::vector<float>& out_grad,
    const uint32_t* active_tile_list = nullptr,
    uint32_t active_tile_count = 0u,
    const uint32_t* active_tile_bits = nullptr,
    float active_tiles_ratio = 1.0f,
    std::vector<float>* out_supertile_cur = nullptr)
{
    static constexpr float kW11[11] = {
        0.0010283801f, 0.0075973240f, 0.0360007730f, 0.1093606874f, 0.2130055377f,
        0.2660146000f,
        0.2130055377f, 0.1093606874f, 0.0360007730f, 0.0075973240f, 0.0010283801f
    };

    const uint32_t tiles_x = (width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    const uint32_t tiles_y = (height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
    const uint32_t st_x    = (tiles_x + 1u) >> 1u;
    const uint32_t st_y    = (tiles_y + 1u) >> 1u;
    const float inv_n = 1.0f / float(3u * width * height);

    out_grad.assign(size_t(width) * height * 3u, 0.0f);
    if (out_supertile_cur) {
        out_supertile_cur->assign(size_t(st_x) * st_y, 0.0f);
    }
    double total_loss = 0.0;

    const bool use_indirect = (active_tile_list != nullptr);
    const uint32_t num_dispatched = use_indirect ? active_tile_count : (tiles_x * tiles_y);
    const bool clamp_inactive_halo = (active_tiles_ratio < 0.999f) && (active_tile_bits != nullptr);

    for (uint32_t disp_i = 0; disp_i < num_dispatched; ++disp_i) {
        uint32_t tile_id = use_indirect ? active_tile_list[disp_i] : disp_i;
        if (tile_id >= tiles_x * tiles_y) continue;
        uint32_t tx = tile_id % tiles_x;
        uint32_t ty = tile_id / tiles_x;
        {
            const int32_t base_x = int32_t(tx * IGS_TILE_SIZE);
            const int32_t base_y = int32_t(ty * IGS_TILE_SIZE);
            const int32_t st_x0  = int32_t(tx & ~1u) * int32_t(IGS_TILE_SIZE);
            const int32_t st_y0  = int32_t(ty & ~1u) * int32_t(IGS_TILE_SIZE);
            const int32_t st_x1  = std::min(int32_t(width)  - 1, st_x0 + 31);
            const int32_t st_y1  = std::min(int32_t(height) - 1, st_y0 + 31);
            double tile_loss_acc = 0.0;

            float tg_p0[36 * 36] = {};
            float tg_p1[36 * 36] = {};
            float tg_p2[36 * 36] = {};

            for (uint32_t ch = 0; ch < 3u; ++ch) {
                for (uint32_t idx = 0; idx < 36u * 36u; ++idx) {
                    int32_t hx = int32_t(idx % 36u) - 10;
                    int32_t hy = int32_t(idx / 36u) - 10;
                    int32_t gx = std::clamp(base_x + hx, 0, int32_t(width) - 1);
                    int32_t gy = std::clamp(base_y + hy, 0, int32_t(height) - 1);
                    if (clamp_inactive_halo) {
                        uint32_t sample_tid = (uint32_t(gy) >> 4u) * tiles_x + (uint32_t(gx) >> 4u);
                        if (!igs_is_tile_active(active_tile_bits, sample_tid, true)) {
                            gx = std::clamp(gx, st_x0, st_x1);
                            gy = std::clamp(gy, st_y0, st_y1);
                        }
                    }
                    uint32_t g_off = (uint32_t(gy) * width + uint32_t(gx)) * 3u + ch;
                    tg_p0[idx] = rendered_rgb[g_off];
                    tg_p1[idx] = target_rgb[g_off];
                }

                float x_cen[256] = {}, y_cen[256] = {}, g_tile[256] = {};
                for (uint32_t ly = 0; ly < 16u; ++ly) {
                    for (uint32_t lx = 0; lx < 16u; ++lx) {
                        uint32_t t = ly * 16u + lx;
                        x_cen[t] = tg_p0[(ly + 10u) * 36u + (lx + 10u)];
                        y_cen[t] = tg_p1[(ly + 10u) * 36u + (lx + 10u)];
                        int32_t px_i = base_x + int32_t(lx);
                        int32_t py_i = base_y + int32_t(ly);
                        if (px_i < int32_t(width) && py_i < int32_t(height)) {
                            float diff = x_cen[t] - y_cen[t];
                            float abs_s = std::sqrt(diff * diff + 1e-12f);
                            double pl = double(inv_n * (w_l1 * abs_s + 0.5f * w_l2 * diff * diff));
                            total_loss    += pl;
                            tile_loss_acc += pl;
                            g_tile[t] += inv_n * (w_l1 * (diff / abs_s) + w_l2 * diff);
                        }
                    }
                }

                if (w_edge > 0.0f) {
                    for (uint32_t idx = 0; idx < 18u * 18u; ++idx) {
                        int32_t lx = int32_t(idx % 18u) - 1;
                        int32_t ly = int32_t(idx / 18u) - 1;
                        int32_t qx = base_x + lx;
                        int32_t qy = base_y + ly;
                        if (qx >= 0 && qx < int32_t(width) && qy >= 0 && qy < int32_t(height)) {
                            uint32_t hc = uint32_t(ly + 10) * 36u + uint32_t(lx + 10);
                            float lap_x = 4.0f * tg_p0[hc] - tg_p0[hc - 1u] - tg_p0[hc + 1u] - tg_p0[hc - 36u] - tg_p0[hc + 36u];
                            float lap_y = 4.0f * tg_p1[hc] - tg_p1[hc - 1u] - tg_p1[hc + 1u] - tg_p1[hc - 36u] - tg_p1[hc + 36u];
                            float d_lap = lap_x - lap_y;
                            tg_p2[idx] = w_edge * inv_n * (d_lap / std::sqrt(d_lap * d_lap + 1e-6f));
                        } else {
                            tg_p2[idx] = 0.0f;
                        }
                    }
                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            int32_t px_i = base_x + int32_t(lx);
                            int32_t py_i = base_y + int32_t(ly);
                            if (px_i < int32_t(width) && py_i < int32_t(height)) {
                                uint32_t hc = (ly + 10u) * 36u + (lx + 10u);
                                float lap_x = 4.0f * tg_p0[hc] - tg_p0[hc - 1u] - tg_p0[hc + 1u] - tg_p0[hc - 36u] - tg_p0[hc + 36u];
                                float lap_y = 4.0f * tg_p1[hc] - tg_p1[hc - 1u] - tg_p1[hc + 1u] - tg_p1[hc - 36u] - tg_p1[hc + 36u];
                                float d_lap = lap_x - lap_y;
                                double el = double(w_edge * inv_n * std::sqrt(d_lap * d_lap + 1e-6f));
                                total_loss    += el;
                                tile_loss_acc += el;

                                float rc  = tg_p2[(ly + 1u) * 18u + (lx + 1u)];
                                float rl  = tg_p2[(ly + 1u) * 18u + lx];
                                float rr  = tg_p2[(ly + 1u) * 18u + (lx + 2u)];
                                float ru  = tg_p2[ly * 18u + (lx + 1u)];
                                float rdn = tg_p2[(ly + 2u) * 18u + (lx + 1u)];
                                float self_w = 4.0f;
                                if (px_i == 0) self_w -= 1.0f;
                                if (px_i + 1 == int32_t(width))  self_w -= 1.0f;
                                if (py_i == 0) self_w -= 1.0f;
                                if (py_i + 1 == int32_t(height)) self_w -= 1.0f;
                                g_tile[ly * 16u + lx] += self_w * rc - rl - rr - ru - rdn;
                            }
                        }
                    }
                }

                if (w_dssim > 0.0f) {
                    const float C1 = 0.0001f;
                    const float C2 = 0.0009f;
                    const float scale_dssim = -0.5f * w_dssim * inv_n;

                    float mx_arr[676] = {}, mxx_arr[676] = {}, mxy_arr[676] = {};
                    float a0_arr[676] = {}, axx_arr[676] = {}, axy_arr[676] = {}, ssim_arr[676] = {};
                    std::fill(std::begin(ssim_arr), std::end(ssim_arr), 1.0f);

                    // Pass A: m_xy
                    for (uint32_t idx = 0; idx < 36u * 26u; ++idx) {
                        uint32_t row_off = (idx / 26u) * 36u + (idx % 26u);
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) acc += kW11[k] * (tg_p0[row_off + k] * tg_p1[row_off + k]);
                        tg_p2[idx] = acc;
                    }
                    for (uint32_t q = 0; q < 676u; ++q) {
                        uint32_t qx = q % 26u, qy = q / 26u;
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) acc += kW11[k] * tg_p2[(qy + k) * 26u + qx];
                        mxy_arr[q] = acc;
                    }

                    // Pass B: mu_x
                    for (uint32_t idx = 0; idx < 36u * 26u; ++idx) {
                        uint32_t row_off = (idx / 26u) * 36u + (idx % 26u);
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) acc += kW11[k] * tg_p0[row_off + k];
                        tg_p2[idx] = acc;
                    }
                    for (uint32_t q = 0; q < 676u; ++q) {
                        uint32_t qx = q % 26u, qy = q / 26u;
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) acc += kW11[k] * tg_p2[(qy + k) * 26u + qx];
                        mx_arr[q] = acc;
                    }

                    // Pass C: m_xx
                    for (uint32_t idx = 0; idx < 36u * 26u; ++idx) {
                        uint32_t row_off = (idx / 26u) * 36u + (idx % 26u);
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) { float xv = tg_p0[row_off + k]; acc += kW11[k] * (xv * xv); }
                        tg_p2[idx] = acc;
                    }
                    for (uint32_t q = 0; q < 676u; ++q) {
                        uint32_t qx = q % 26u, qy = q / 26u;
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) acc += kW11[k] * tg_p2[(qy + k) * 26u + qx];
                        mxx_arr[q] = acc;
                    }

                    // Pass D: fused mu_y + m_yy
                    for (uint32_t idx = 0; idx < 36u * 26u; ++idx) {
                        uint32_t row_off = (idx / 26u) * 36u + (idx % 26u);
                        float ay = 0.0f, ayy = 0.0f;
                        for (uint32_t k = 0; k < 11u; ++k) {
                            float yv = tg_p1[row_off + k];
                            ay += kW11[k] * yv;
                            ayy += kW11[k] * (yv * yv);
                        }
                        tg_p0[idx] = ay;
                        tg_p2[idx] = ayy;
                    }
                    for (uint32_t q = 0; q < 676u; ++q) {
                        uint32_t qx = q % 26u, qy = q / 26u;
                        int32_t qx_glb = base_x + int32_t(qx) - 5;
                        int32_t qy_glb = base_y + int32_t(qy) - 5;
                        if (qx_glb >= 0 && qx_glb < int32_t(width) && qy_glb >= 0 && qy_glb < int32_t(height)) {
                            float my = 0.0f, myy = 0.0f;
                            for (uint32_t k = 0; k < 11u; ++k) {
                                my  += kW11[k] * tg_p0[(qy + k) * 26u + qx];
                                myy += kW11[k] * tg_p2[(qy + k) * 26u + qx];
                            }
                            float mx = mx_arr[q], mxx = mxx_arr[q], mxy = mxy_arr[q];
                            float sxx = mxx - mx * mx, syy = myy - my * my, sxy = mxy - mx * my;
                            float A1 = 2.0f * mx * my + C1, A2 = 2.0f * sxy + C2;
                            float B1 = mx * mx + my * my + C1, B2 = sxx + syy + C2;
                            float ssim_q = (A1 * A2) / (B1 * B2);
                            a0_arr[q]  = scale_dssim * ((2.0f * my * (A2 - A1)) / (B1 * B2)
                                       + 2.0f * mx * ssim_q * (1.0f / B2 - 1.0f / B1));
                            axx_arr[q] = scale_dssim * (-ssim_q / B2);
                            axy_arr[q] = scale_dssim * ((2.0f * A1) / (B1 * B2));
                            ssim_arr[q] = ssim_q;
                        }
                    }

                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            if (base_x + int32_t(lx) < int32_t(width) && base_y + int32_t(ly) < int32_t(height)) {
                                float sc = ssim_arr[(ly + 5u) * 26u + (lx + 5u)];
                                double dl = double(w_dssim * inv_n * 0.5f * (1.0f - sc));
                                total_loss    += dl;
                                tile_loss_acc += dl;
                            }
                        }
                    }

                    for (uint32_t q = 0; q < 676u; ++q) {
                        tg_p0[q] = a0_arr[q];
                        tg_p1[q] = axx_arr[q];
                        tg_p2[q] = axy_arr[q];
                    }

                    // Pass E1: Vertical 11-tap clamped-border adjoint -> [676..1091]
                    for (uint32_t idx = 0; idx < 16u * 26u; ++idx) {
                        uint32_t ly_idx = idx / 26u, qx_idx = idx % 26u;
                        int32_t py_glb = base_y + int32_t(ly_idx);
                        float s0 = 0.0f, sxx = 0.0f, sxy = 0.0f;
                        if (py_glb < int32_t(height)) {
                            for (int32_t dy = -5; dy <= 5; ++dy) {
                                int32_t qy_glb = py_glb + dy;
                                if (qy_glb < 0 || qy_glb >= int32_t(height)) continue;
                                float wy = kW11[5 - dy];
                                if (py_glb == 0) {
                                    for (int32_t kf = -5; kf < -qy_glb; ++kf) wy += kW11[kf + 5];
                                }
                                if (py_glb + 1 == int32_t(height)) {
                                    for (int32_t kf = int32_t(height) - qy_glb; kf <= 5; ++kf) wy += kW11[kf + 5];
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

                    // Pass E2: Horizontal 11-tap clamped-border adjoint -> 16x16
                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            int32_t px_i = base_x + int32_t(lx);
                            int32_t py_i = base_y + int32_t(ly);
                            if (px_i < int32_t(width) && py_i < int32_t(height)) {
                                float wa0 = 0.0f, waxx = 0.0f, waxy = 0.0f;
                                uint32_t row_base = 676u + ly * 26u;
                                for (int32_t dx = -5; dx <= 5; ++dx) {
                                    int32_t qx_glb = px_i + dx;
                                    if (qx_glb < 0 || qx_glb >= int32_t(width)) continue;
                                    float wx = kW11[5 - dx];
                                    if (px_i == 0) {
                                        for (int32_t kf = -5; kf < -qx_glb; ++kf) wx += kW11[kf + 5];
                                    }
                                    if (px_i + 1 == int32_t(width)) {
                                        for (int32_t kf = int32_t(width) - qx_glb; kf <= 5; ++kf) wx += kW11[kf + 5];
                                    }
                                    uint32_t col_idx = row_base + uint32_t(int32_t(lx) + dx + 5);
                                    wa0  += wx * tg_p0[col_idx];
                                    waxx += wx * tg_p1[col_idx];
                                    waxy += wx * tg_p2[col_idx];
                                }
                                uint32_t t = ly * 16u + lx;
                                g_tile[t] += wa0 + 2.0f * x_cen[t] * waxx + y_cen[t] * waxy;
                            }
                        }
                    }
                }

                for (uint32_t ly = 0; ly < 16u; ++ly) {
                    for (uint32_t lx = 0; lx < 16u; ++lx) {
                        int32_t px_i = base_x + int32_t(lx);
                        int32_t py_i = base_y + int32_t(ly);
                        if (px_i < int32_t(width) && py_i < int32_t(height)) {
                            uint32_t pidx = uint32_t(py_i) * width + uint32_t(px_i);
                            out_grad[pidx * 3u + ch] = g_tile[ly * 16u + lx];
                        }
                    }
                }
            }

            if (out_supertile_cur) {
                uint32_t st_id = (ty >> 1u) * st_x + (tx >> 1u);
                (*out_supertile_cur)[st_id] += float(tile_loss_acc);
            }
        }
    }

    return float(total_loss);
}

// -----------------------------------------------------------------------------
// Per-Splat FP32 Sparse Adam with Per-Splat Observation Age Bias Correction
// (Matches v3 Shaders/OptimizerAndDensity.metal — zero cross-lane simd_max crushing!)
// -----------------------------------------------------------------------------
inline void sparse_adam_per_splat_update_cpu(
    float params[32],
    const float grads[32],
    const bool visible[32],
    float m_state[32],
    float v_state[32],
    uint32_t obs_age[32],
    float lr,
    float beta1 = 0.6f,
    float beta2 = 0.999f,
    float eps = 1e-8f)
{
    for (uint32_t i = 0; i < 32u; ++i) {
        if (!visible[i]) continue;
        uint32_t age = obs_age[i] + 1u;
        obs_age[i] = age;

        float m_new = beta1 * m_state[i] + (1.0f - beta1) * grads[i];
        float v_new = beta2 * v_state[i] + (1.0f - beta2) * grads[i] * grads[i];
        m_state[i] = m_new;
        v_state[i] = v_new;

        float bc1 = std::max(1e-8f, 1.0f - std::pow(beta1, float(age)));
        float bc2_sqrt = std::sqrt(std::max(1e-12f, 1.0f - std::pow(beta2, float(age))));

        float m_hat = m_new / bc1;
        float sv_hat = std::sqrt(std::max(0.0f, v_new)) / bc2_sqrt;
        params[i] -= lr * (m_hat / (sv_hat + eps));
    }
}

// -----------------------------------------------------------------------------
// Zero-Render Fisher Evidence Score & Unbiased DC Sign-Coherence Split Gate
// -----------------------------------------------------------------------------
inline float compute_fisher_evidence_score(float vis_weight_v, float opacity) {
    float one_minus_o = std::max(0.01f, 1.0f - opacity);
    return vis_weight_v / (one_minus_o * one_minus_o);
}

inline bool evaluate_split_coherence_gate(
    float avg_grad2d,
    float dc_grad_m,
    float dc_grad_v,
    float dipole_norm,
    float d_color_abs_sum,
    float grad2d_threshold,
    float coherence_threshold)
{
    if (avg_grad2d < grad2d_threshold) return false;
    float temporal_sign_alignment = std::fabs(dc_grad_m) / (std::sqrt(std::max(0.0f, dc_grad_v)) + 1e-7f);
    float temporal_incoherence = std::clamp(1.0f - temporal_sign_alignment, 0.0f, 1.0f);
    float spatial_dipole_ratio = dipole_norm / (d_color_abs_sum + 1e-6f);
    float gate_score = std::max(temporal_incoherence, spatial_dipole_ratio);
    return gate_score >= coherence_threshold;
}

enum class DensifyDecision : uint32_t {
    None  = 0u,
    Clone = 1u,
    Split = 2u
};

// Mirrors kCoherenceGatedSplitAndClone:
// - Coherence gate applies ONLY when `is_split && max_scale <= 2.5f * split_scale_threshold`;
//   larger Gaussians (`max_scale > 2.5f * split_scale_threshold`) unconditionally split.
// - Compact under-reconstructed Gaussians (`max_scale <= split_scale_threshold`) clone freely
//   with transmittance-preserving opacity (`1 - sqrt(1 - alpha)`), whereas splits shrink scale by 1.6x.
inline DensifyDecision evaluate_clone_or_split_coherence_cpu(
    float avg_grad2d,
    float max_scale,
    float split_scale_threshold,
    float dc_grad_m,
    float dc_grad_v,
    float dipole_ratio_ema,
    float grad2d_threshold,
    float coherence_threshold,
    float parent_opacity_raw,
    float& out_parent_opacity_raw,
    float& out_child_opacity_raw,
    float& out_scale_factor)
{
    out_parent_opacity_raw = parent_opacity_raw;
    out_child_opacity_raw  = parent_opacity_raw;
    out_scale_factor       = 1.0f;

    if (avg_grad2d < grad2d_threshold) {
        return DensifyDecision::None;
    }

    const bool is_split = (max_scale > split_scale_threshold);
    if (is_split) {
        if (max_scale <= 2.5f * split_scale_threshold) {
            float temporal_align = std::fabs(dc_grad_m) / (std::sqrt(std::max(0.0f, dc_grad_v)) + 1e-7f);
            float temporal_incoh = std::clamp(1.0f - temporal_align, 0.0f, 1.0f);
            float gate_score     = std::max(temporal_incoh, dipole_ratio_ema);
            if (gate_score < coherence_threshold) {
                return DensifyDecision::None;
            }
        }
        out_scale_factor = 1.0f / 1.6f;
        return DensifyDecision::Split;
    }

    // Clone branch: bypass coherence rejection with transmittance-preserving opacity!
    float opa_p    = igs_sigmoid(parent_opacity_raw);
    float opa_half = std::clamp(1.0f - std::sqrt(std::max(1e-6f, 1.0f - opa_p)), 0.015f, 0.98f);
    float half_raw = std::log(opa_half / (1.0f - opa_half));
    out_parent_opacity_raw = half_raw;
    out_child_opacity_raw  = half_raw;
    return DensifyDecision::Clone;
}

// -----------------------------------------------------------------------------
// Dense-Sweep vs Visible-Only Compacted Fused 2D->3D Projection Backward + Sparse Adam
// Exact CPU Mirrors of Shaders/OptimizerAndDensity.metal (v3.2 Upgrade 2 Verification)
// -----------------------------------------------------------------------------
inline void fused_proj_backward_step_one_visible_splat_cpu(
    uint32_t gid,
    IGSGaussian3D& g,
    const IGSProjectedGaussian& sp,
    const IGSGrad2D& g2,
    float abs_lum_sum,
    IGSAdamContinuousSlot& slot,
    IGSDensifyStats& st,
    const uint32_t* active_tile_bits,
    const IGSCameraParams& cam,
    const IGSTrainStepParams& params,
    IGSSHVisibleStepSlot* out_sh_step)
{
    const bool warmup_1_4 = (params.prune_fisher_thresh <= 0.0f);
    bool fisher_updated = false;
    if (warmup_1_4) {
        if (g2.vis_weight_sum > g.fisher_v) {
            g.fisher_v = 0.95f * g.fisher_v + 0.05f * g2.vis_weight_sum;
            fisher_updated = true;
        }
    } else if (sp.mean_x >= 0.0f && sp.mean_x < float(cam.width) &&
               sp.mean_y >= 0.0f && sp.mean_y < float(cam.height)) {
        uint32_t ctx = std::min(cam.tiles_x - 1u, uint32_t(sp.mean_x) >> 4u);
        uint32_t cty = std::min(cam.tiles_y - 1u, uint32_t(sp.mean_y) >> 4u);
        uint32_t c_tid = cty * cam.tiles_x + ctx;
        bool center_active = (params.active_tiles_ratio >= 0.999f) ||
                             (active_tile_bits == nullptr) ||
                             (((active_tile_bits[c_tid >> 5u] >> (c_tid & 31u)) & 1u) != 0u);
        if (center_active) {
            g.fisher_v = 0.95f * g.fisher_v + 0.05f * g2.vis_weight_sum;
            fisher_updated = true;
        }
    } else if (g2.vis_weight_sum == 0.0f && sp.radius_px > 24.0f) {
        g.fisher_v *= 0.97f;
        fisher_updated = true;
    }
    (void)fisher_updated;

    const uint32_t cur_step = std::max(1u, params.step_index);
    float p_vec[14] = {
        g.px, g.py, g.pz, g.opacity_raw,
        g.sx, g.sy, g.sz,
        g.qx, g.qy, g.qz, g.qw,
        g.dc_r, g.dc_g, g.dc_b
    };
    float grad_vec[14] = {};

    float tx = cam.r00 * g.px + cam.r01 * g.py + cam.r02 * g.pz + cam.tx;
    float ty = cam.r10 * g.px + cam.r11 * g.py + cam.r12 * g.pz + cam.ty;
    float tz = std::max(cam.z_near, cam.r20 * g.px + cam.r21 * g.py + cam.r22 * g.pz + cam.tz);
    float inv_z  = 1.0f / tz;
    float inv_z2 = inv_z * inv_z;

    float opa = igs_sigmoid(g.opacity_raw);
    grad_vec[3] = g2.d_opacity * opa * (1.0f - opa);

    float dir_x_raw = g.px - cam.cam_x;
    float dir_y_raw = g.py - cam.cam_y;
    float dir_z_raw = g.pz - cam.cam_z;
    float d2 = dir_x_raw * dir_x_raw + dir_y_raw * dir_y_raw + dir_z_raw * dir_z_raw;
    float inv_d = (d2 > 1e-20f) ? (1.0f / std::sqrt(d2)) : 0.0f;
    float dx_u = dir_x_raw * inv_d, dy_u = dir_y_raw * inv_d, dz_u = dir_z_raw * inv_d;

    float sh_gr = (sp.color_r > 0.0f) ? g2.d_color_r : 0.0f;
    float sh_gg = (sp.color_g > 0.0f) ? g2.d_color_g : 0.0f;
    float sh_gb = (sp.color_b > 0.0f) ? g2.d_color_b : 0.0f;

    grad_vec[11] = IGS_SH_C0 * sh_gr;
    grad_vec[12] = IGS_SH_C0 * sh_gg;
    grad_vec[13] = IGS_SH_C0 * sh_gb;

    float qn2 = std::max(1e-24f, g.qx * g.qx + g.qy * g.qy + g.qz * g.qz + g.qw * g.qw);
    float inv_qn = 1.0f / std::sqrt(qn2);
    float qx = g.qx * inv_qn, qy = g.qy * inv_qn, qz = g.qz * inv_qn, qw = g.qw * inv_qn;

    float r00 = 1.0f - 2.0f * (qy * qy + qz * qz), r01 = 2.0f * (qx * qy - qw * qz),        r02 = 2.0f * (qx * qz + qw * qy);
    float r10 = 2.0f * (qx * qy + qw * qz),        r11 = 1.0f - 2.0f * (qx * qx + qz * qz), r12 = 2.0f * (qy * qz - qw * qx);
    float r20 = 2.0f * (qx * qz - qw * qy),        r21 = 2.0f * (qy * qz + qw * qx),        r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

    float sc0 = std::exp(std::clamp(g.sx, -12.0f, 6.0f));
    float sc1 = std::exp(std::clamp(g.sy, -12.0f, 6.0f));
    float sc2 = std::exp(std::clamp(g.sz, -12.0f, 6.0f));

    float m0x = r00 * sc0, m0y = r01 * sc1, m0z = r02 * sc2;
    float m1x = r10 * sc0, m1y = r11 * sc1, m1z = r12 * sc2;
    float m2x = r20 * sc0, m2y = r21 * sc1, m2z = r22 * sc2;

    float s00 = m0x * m0x + m0y * m0y + m0z * m0z;
    float s01 = m0x * m1x + m0y * m1y + m0z * m1z;
    float s02 = m0x * m2x + m0y * m2y + m0z * m2z;
    float s11 = m1x * m1x + m1y * m1y + m1z * m1z;
    float s12 = m1x * m2x + m1y * m2y + m1z * m2z;
    float s22 = m2x * m2x + m2y * m2y + m2z * m2z;

    float lim_x = 1.3f * cam.tan_fovx;
    float lim_y = 1.3f * cam.tan_fovy;
    float raw_ux = tx * inv_z, raw_uy = ty * inv_z;
    float ix = (std::fabs(raw_ux) <= lim_x) ? 1.0f : 0.0f;
    float iy = (std::fabs(raw_uy) <= lim_y) ? 1.0f : 0.0f;
    float ux = std::clamp(raw_ux, -lim_x, lim_x);
    float uy = std::clamp(raw_uy, -lim_y, lim_y);

    float j00 =  cam.fx * inv_z, j02 = -cam.fx * ux * inv_z;
    float j11 =  cam.fy * inv_z, j12 = -cam.fy * uy * inv_z;

    float t0x = j00 * cam.r00 + j02 * cam.r20, t0y = j00 * cam.r01 + j02 * cam.r21, t0z = j00 * cam.r02 + j02 * cam.r22;
    float t1x = j11 * cam.r10 + j12 * cam.r20, t1y = j11 * cam.r11 + j12 * cam.r21, t1z = j11 * cam.r12 + j12 * cam.r22;

    float st0x = s00 * t0x + s01 * t0y + s02 * t0z, st0y = s01 * t0x + s11 * t0y + s12 * t0z, st0z = s02 * t0x + s12 * t0y + s22 * t0z;
    float st1x = s00 * t1x + s01 * t1y + s02 * t1z, st1y = s01 * t1x + s11 * t1y + s12 * t1z, st1z = s02 * t1x + s12 * t1y + s22 * t1z;

    float cov_xx = (t0x * st0x + t0y * st0y + t0z * st0z) + IGS_EWA_BLUR_EPS;
    float cov_xy = (t0x * st1x + t0y * st1y + t0z * st1z);
    float cov_yy = (t1x * st1x + t1y * st1y + t1z * st1z) + IGS_EWA_BLUR_EPS;
    float det = std::max(1e-12f, cov_xx * cov_yy - cov_xy * cov_xy);
    float inv_det = 1.0f / det;

    float ca = cov_yy * inv_det, cb = -cov_xy * inv_det, cc = cov_xx * inv_det;
    float e_term = ca * g2.d_conic_a + cb * g2.d_conic_b + cc * g2.d_conic_c;
    float g00_2d = g2.d_conic_c * inv_det - ca * e_term;
    float g11_2d = g2.d_conic_a * inv_det - cc * e_term;
    float g01_2d = 0.5f * (-g2.d_conic_b * inv_det - 2.0f * cb * e_term);

    float gt_tmp0x = g00_2d * t0x + g01_2d * t1x, gt_tmp0y = g00_2d * t0y + g01_2d * t1y, gt_tmp0z = g00_2d * t0z + g01_2d * t1z;
    float gt_tmp1x = g01_2d * t0x + g11_2d * t1x, gt_tmp1y = g01_2d * t0y + g11_2d * t1y, gt_tmp1z = g01_2d * t0z + g11_2d * t1z;

    float gs00 = t0x * gt_tmp0x + t1x * gt_tmp1x;
    float gs01 = t0x * gt_tmp0y + t1x * gt_tmp1y;
    float gs02 = t0x * gt_tmp0z + t1x * gt_tmp1z;
    float gs11 = t0y * gt_tmp0y + t1y * gt_tmp1y;
    float gs12 = t0y * gt_tmp0z + t1y * gt_tmp1z;
    float gs22 = t0z * gt_tmp0z + t1z * gt_tmp1z;

    float gt0x = 2.0f * (g00_2d * st0x + g01_2d * st1x), gt0y = 2.0f * (g00_2d * st0y + g01_2d * st1y), gt0z = 2.0f * (g00_2d * st0z + g01_2d * st1z);
    float gt1x = 2.0f * (g01_2d * st0x + g11_2d * st1x), gt1y = 2.0f * (g01_2d * st0y + g11_2d * st1y), gt1z = 2.0f * (g01_2d * st0z + g11_2d * st1z);

    float gj00 = gt0x * cam.r00 + gt0y * cam.r01 + gt0z * cam.r02;
    float gj02 = gt0x * cam.r20 + gt0y * cam.r21 + gt0z * cam.r22;
    float gj11 = gt1x * cam.r10 + gt1y * cam.r11 + gt1z * cam.r12;
    float gj12 = gt1x * cam.r20 + gt1y * cam.r21 + gt1z * cam.r22;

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

    float gm0x = 2.0f * (gs00 * m0x + gs01 * m1x + gs02 * m2x), gm0y = 2.0f * (gs00 * m0y + gs01 * m1y + gs02 * m2y), gm0z = 2.0f * (gs00 * m0z + gs01 * m1z + gs02 * m2z);
    float gm1x = 2.0f * (gs01 * m0x + gs11 * m1x + gs12 * m2x), gm1y = 2.0f * (gs01 * m0y + gs11 * m1y + gs12 * m2y), gm1z = 2.0f * (gs01 * m0z + gs11 * m1z + gs12 * m2z);
    float gm2x = 2.0f * (gs02 * m0x + gs12 * m1x + gs22 * m2x), gm2y = 2.0f * (gs02 * m0y + gs12 * m1y + gs22 * m2y), gm2z = 2.0f * (gs02 * m0z + gs12 * m1z + gs22 * m2z);

    grad_vec[4] = (g.sx >= -12.0f && g.sx <= 6.0f) ? (gm0x * m0x + gm1x * m1x + gm2x * m2x) : 0.0f;
    grad_vec[5] = (g.sy >= -12.0f && g.sy <= 6.0f) ? (gm0y * m0y + gm1y * m1y + gm2y * m2y) : 0.0f;
    grad_vec[6] = (g.sz >= -12.0f && g.sz <= 6.0f) ? (gm0z * m0z + gm1z * m1z + gm2z * m2z) : 0.0f;

    float gr0x = gm0x * sc0, gr0y = gm0y * sc1, gr0z = gm0z * sc2;
    float gr1x = gm1x * sc0, gr1y = gm1y * sc1, gr1z = gm1z * sc2;
    float gr2x = gm2x * sc0, gr2y = gm2y * sc1, gr2z = gm2z * sc2;

    float gqx = 2.0f * (qy * (gr0y + gr1x) + qz * (gr0z + gr2x) + qw * (gr2y - gr1z) - 2.0f * qx * (gr1y + gr2z));
    float gqy = 2.0f * (qx * (gr0y + gr1x) + qz * (gr1z + gr2y) + qw * (gr0z - gr2x) - 2.0f * qy * (gr0x + gr2z));
    float gqz = 2.0f * (qx * (gr0z + gr2x) + qy * (gr1z + gr2y) + qw * (gr1x - gr0y) - 2.0f * qz * (gr0x + gr1y));
    float gqw = 2.0f * (qx * (gr2y - gr1z) + qy * (gr0z - gr2x) + qz * (gr1x - gr0y));
    float gq_dot = gqx * qx + gqy * qy + gqz * qz + gqw * qw;
    grad_vec[7]  = (gqx - gq_dot * qx) * inv_qn;
    grad_vec[8]  = (gqy - gq_dot * qy) * inv_qn;
    grad_vec[9]  = (gqz - gq_dot * qz) * inv_qn;
    grad_vec[10] = (gqw - gq_dot * qw) * inv_qn;

    float mask_inv = 1.0f;
    float norm2d = std::sqrt(g2.d_mean_x * g2.d_mean_x * float(cam.width * cam.width) * 0.25f
                           + g2.d_mean_y * g2.d_mean_y * float(cam.height * cam.height) * 0.25f) * mask_inv;
    float dc_lum_g = (grad_vec[11] + grad_vec[12] + grad_vec[13]) * (1.0f / 3.0f);
    st.grad2d_accum += norm2d;
    st.dc_grad_m = 0.8f * st.dc_grad_m + 0.2f * dc_lum_g;
    st.dc_grad_v = 0.8f * st.dc_grad_v + 0.2f * (dc_lum_g * dc_lum_g);
    float dip_norm = std::sqrt(g2.dipole_x * g2.dipole_x + g2.dipole_y * g2.dipole_y);
    float dip_ratio = dip_norm / (abs_lum_sum + 1e-6f);
    st.dipole_ratio_ema = 0.8f * st.dipole_ratio_ema + 0.2f * dip_ratio;
    st.d_color_abs_sum += abs_lum_sum;
    st.obs_count += 1u;
    st.total_obs_count += 1u;
    st.max_radii2d_px = std::max(st.max_radii2d_px, sp.radius_px);

    uint32_t age = slot.step_count + 1u;
    slot.step_count = age;

    const float lrs[14] = {
        params.lr_pos, params.lr_pos, params.lr_pos,
        params.lr_opacity,
        params.lr_scale, params.lr_scale, params.lr_scale,
        params.lr_quat, params.lr_quat, params.lr_quat, params.lr_quat,
        params.lr_dc, params.lr_dc, params.lr_dc
    };
    float bc1      = std::max(1e-8f, 1.0f - std::pow(params.adam_beta1, float(age)));
    float bc2_sqrt = std::sqrt(std::max(1e-12f, 1.0f - std::pow(params.adam_beta2, float(age))));

    for (uint32_t f = 0u; f < 14u; ++f) {
        float m_new = params.adam_beta1 * slot.m[f] + (1.0f - params.adam_beta1) * grad_vec[f];
        float v_new = params.adam_beta2 * slot.v[f] + (1.0f - params.adam_beta2) * (grad_vec[f] * grad_vec[f]);
        slot.m[f] = m_new;
        slot.v[f] = v_new;

        float m_hat  = m_new / bc1;
        float sv_hat = std::sqrt(std::max(0.0f, v_new)) / bc2_sqrt;
        p_vec[f] -= lrs[f] * (m_hat / (sv_hat + params.adam_eps));
    }

    if (params.sh_degree > 0u && out_sh_step != nullptr) {
        float rms_r = std::max(std::sqrt(std::max(0.0f, slot.v[11])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps);
        float rms_g = std::max(std::sqrt(std::max(0.0f, slot.v[12])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps);
        float rms_b = std::max(std::sqrt(std::max(0.0f, slot.v[13])) / (bc2_sqrt * IGS_SH_C0), params.adam_eps);
        IGSSHVisibleStepSlot sh_out{};
        sh_out.dir_x  = dx_u;
        sh_out.dir_y  = dy_u;
        sh_out.dir_z  = dz_u;
        sh_out.grad_r = sh_gr / rms_r;
        sh_out.grad_g = sh_gg / rms_g;
        sh_out.grad_b = sh_gb / rms_b;
        *out_sh_step  = sh_out;
    }

    float q_up_n2 = std::max(1e-24f, p_vec[7] * p_vec[7] + p_vec[8] * p_vec[8] + p_vec[9] * p_vec[9] + p_vec[10] * p_vec[10]);
    float inv_qup = 1.0f / std::sqrt(q_up_n2);
    g.px = p_vec[0]; g.py = p_vec[1]; g.pz = p_vec[2];
    g.opacity_raw = std::clamp(p_vec[3], -10.0f, 10.0f);
    float max_world_s = std::max(0.02f, 0.085f * std::max(0.60f * params.scene_extent, tz));
    float max_log_s   = std::min(6.0f, std::log(max_world_s));
    g.sx = std::clamp(p_vec[4], -12.0f, max_log_s);
    g.sy = std::clamp(p_vec[5], -12.0f, max_log_s);
    g.sz = std::clamp(p_vec[6], -12.0f, max_log_s);
    g.qx = p_vec[7] * inv_qup; g.qy = p_vec[8] * inv_qup; g.qz = p_vec[9] * inv_qup; g.qw = p_vec[10] * inv_qup;
    g.dc_r = p_vec[11]; g.dc_g = p_vec[12]; g.dc_b = p_vec[13];
    g.meta = igs_pack_meta(igs_meta_flags(g.meta), cur_step);
    (void)gid;
}

inline void update_one_sh_block32_cpu(
    uint32_t block_id,
    uint32_t vis_mask,
    uint32_t alive_mask,
    const IGSTrainStepParams& params,
    const std::vector<IGSSHVisibleStepSlot>& sh_step_slots,
    std::vector<IGSSHQuantCoeffs>& sh_quant,
    std::vector<IGSSHScaleBlock>& sh_scales)
{
    if (params.sh_degree == 0u) return;
    const uint32_t cur_step = std::max(1u, params.step_index);
    const uint32_t active_ac_coeffs = ((params.sh_degree + 1u) * (params.sh_degree + 1u) - 1u) * 3u;

    float sh_basis[32][15] = {};
    float g_scaled[32][3] = {};
    IGSSHQuantCoeffs q_slots[32] = {};
    IGSSHScaleBlock s_blk = sh_scales[block_id];

    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t gid = (block_id << 5u) | lane;
        bool alive = ((alive_mask >> lane) & 1u) != 0u;
        bool vis   = ((vis_mask   >> lane) & 1u) != 0u;
        if (alive && gid < sh_quant.size()) q_slots[lane] = sh_quant[gid];
        if (vis) {
            const auto& step_sh = sh_step_slots[gid];
            float x = step_sh.dir_x, y = step_sh.dir_y, z = step_sh.dir_z;
            g_scaled[lane][0] = step_sh.grad_r;
            g_scaled[lane][1] = step_sh.grad_g;
            g_scaled[lane][2] = step_sh.grad_b;

            sh_basis[lane][0] = -IGS_SH_C1 * y;
            sh_basis[lane][1] =  IGS_SH_C1 * z;
            sh_basis[lane][2] = -IGS_SH_C1 * x;
            if (params.sh_degree >= 2u) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                sh_basis[lane][3] = IGS_SH_C2_0 * xy;
                sh_basis[lane][4] = IGS_SH_C2_1 * yz;
                sh_basis[lane][5] = IGS_SH_C2_2 * (2.0f * zz - xx - yy);
                sh_basis[lane][6] = IGS_SH_C2_3 * xz;
                sh_basis[lane][7] = IGS_SH_C2_4 * (xx - yy);
                if (params.sh_degree >= 3u) {
                    sh_basis[lane][8]  = IGS_SH_C3_0 * y * (3.0f * xx - yy);
                    sh_basis[lane][9]  = IGS_SH_C3_1 * xy * z;
                    sh_basis[lane][10] = IGS_SH_C3_2 * y * (4.0f * zz - xx - yy);
                    sh_basis[lane][11] = IGS_SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                    sh_basis[lane][12] = IGS_SH_C3_4 * x * (4.0f * zz - xx - yy);
                    sh_basis[lane][13] = IGS_SH_C3_5 * z * (xx - yy);
                    sh_basis[lane][14] = IGS_SH_C3_6 * x * (xx - 3.0f * yy);
                }
            }
        }
    }

    for (uint32_t c = 0u; c < active_ac_coeffs; ++c) {
        float old_s = igs_e5m3_decode(s_blk.e5m3_scale[c]);
        float w_vals[32] = {};
        float max_w = 0.0f;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            bool alive = ((alive_mask >> lane) & 1u) != 0u;
            bool vis   = ((vis_mask   >> lane) & 1u) != 0u;
            float w = alive ? (float(q_slots[lane].q[c]) * old_s) : 0.0f;
            if (vis) {
                uint32_t band = c / 3u;
                uint32_t ch   = c % 3u;
                float g_sh_norm = sh_basis[lane][band] * g_scaled[lane][ch];
                w -= params.lr_sh_ac * std::clamp(g_sh_norm, -1.0f, 1.0f);
            }
            w_vals[lane] = w;
            max_w = std::max(max_w, std::fabs(w));
        }
        uint8_t new_code = igs_e5m3_encode_ceil(max_w);
        float new_s = igs_e5m3_decode(new_code);
        s_blk.e5m3_scale[c] = new_code;

        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t gid = (block_id << 5u) | lane;
            bool in_range = (gid < params.num_gaussians);
            bool alive    = ((alive_mask >> lane) & 1u) != 0u;
            if (alive) {
                float u01 = igs_pcg32_uniform01(cur_step, gid, c);
                q_slots[lane].q[c] = (new_s > 0.0f) ? igs_quantize_int8_sr(w_vals[lane], 1.0f / new_s, u01) : int8_t(0);
            } else if (in_range) {
                q_slots[lane].q[c] = int8_t(0);
            }
        }
    }

    sh_scales[block_id] = s_blk;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t gid = (block_id << 5u) | lane;
        if (gid < params.num_gaussians) {
            sh_quant[gid] = q_slots[lane];
        }
    }
}

// Direct non-compacted dense sweep mirror (kFusedProjectBackwardAndSparseAdam)
inline void fused_proj_backward_sparse_adam_dense_cpu(
    std::vector<IGSGaussian3D>& gaussians,
    std::vector<IGSSHQuantCoeffs>& sh_quant,
    std::vector<IGSSHScaleBlock>& sh_scales,
    const std::vector<IGSProjectedGaussian>& projected,
    std::vector<IGSGrad2D>& grad2d,
    std::vector<float>& d_color_abs,
    std::vector<IGSAdamContinuousSlot>& adam_slots,
    std::vector<IGSDensifyStats>& densify_stats,
    const uint32_t* active_tile_bits,
    const IGSCameraParams& cam,
    const IGSTrainStepParams& params)
{
    const uint32_t max_blocks = (params.num_gaussians + 31u) >> 5u;
    std::vector<IGSSHVisibleStepSlot> sh_steps(gaussians.size());

    for (uint32_t block_id = 0u; block_id < max_blocks; ++block_id) {
        uint32_t frustum_mask = 0u;
        uint32_t vis_mask     = 0u;
        uint32_t alive_mask   = 0u;

        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t gid = (block_id << 5u) | lane;
            bool in_range = (gid < params.num_gaussians);
            bool alive = in_range && ((igs_meta_flags(gaussians[gid].meta) & IGS_FLAG_ALIVE) != 0u);
            if (alive) alive_mask |= (1u << lane);
            bool in_frustum = alive && (projected[gid].radius_px > 0.0f) && (projected[gid].tile_count > 0u);
            if (in_frustum) frustum_mask |= (1u << lane);
        }
        if (frustum_mask == 0u) continue;

        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t gid = (block_id << 5u) | lane;
            if (((frustum_mask >> lane) & 1u) == 0u) continue;
            IGSGrad2D g2 = grad2d[gid];
            float abs_lum = d_color_abs[gid];
            grad2d[gid] = IGSGrad2D{};
            d_color_abs[gid] = 0.0f;

            if (g2.vis_weight_sum > 0.0f) {
                vis_mask |= (1u << lane);
                fused_proj_backward_step_one_visible_splat_cpu(
                    gid, gaussians[gid], projected[gid], g2, abs_lum,
                    adam_slots[gid], densify_stats[gid], active_tile_bits,
                    cam, params, (params.sh_degree > 0u) ? &sh_steps[gid] : nullptr);
            }
        }

        if (vis_mask != 0u && params.sh_degree > 0u) {
            update_one_sh_block32_cpu(block_id, vis_mask, alive_mask, params, sh_steps, sh_quant, sh_scales);
        }
    }
}

// Visible-only compacted indirect mirror (kCompactVisibleGaussians -> kFinalizeVisibleIndirect ->
// indirect kFusedProjBackwardAndSparseAdam + indirect kUpdateVisibleSHBlocks)
inline void fused_proj_backward_sparse_adam_compacted_cpu(
    std::vector<IGSGaussian3D>& gaussians,
    std::vector<IGSSHQuantCoeffs>& sh_quant,
    std::vector<IGSSHScaleBlock>& sh_scales,
    const std::vector<IGSProjectedGaussian>& projected,
    const std::vector<uint32_t>& tile_counts,
    std::vector<IGSGrad2D>& grad2d,
    std::vector<float>& d_color_abs,
    std::vector<IGSAdamContinuousSlot>& adam_slots,
    std::vector<IGSDensifyStats>& densify_stats,
    const uint32_t* active_tile_bits,
    const IGSCameraParams& cam,
    const IGSTrainStepParams& params,
    IGSVisibleCompactionCounters& counters,
    IGSIndirectDispatchArgs& out_vis_indirect,
    IGSIndirectDispatchArgs& out_sh_indirect)
{
    const uint32_t max_blocks = (params.num_gaussians + 31u) >> 5u;
    std::vector<uint32_t>          vis_ids(gaussians.size(), 0u);
    std::vector<IGSVisibleSHBlock> vis_blocks(max_blocks);
    std::vector<IGSSHVisibleStepSlot> sh_steps(gaussians.size());

    // 1. kCompactVisibleGaussians
    for (uint32_t block_id = 0u; block_id < max_blocks; ++block_id) {
        uint32_t mask = 0u;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t gid = (block_id << 5u) | lane;
            bool in_range = (gid < params.num_gaussians);
            uint32_t tc = in_range ? tile_counts[gid] : 0u;
            if (tc > 0u) {
                IGSGaussian3D& g = gaussians[gid];
                bool alive = ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) != 0u);
                const auto& sp = projected[gid];
                bool in_frustum = alive && (sp.radius_px > 0.0f) && (sp.tile_count > 0u);
                if (in_frustum) {
                    if (grad2d[gid].vis_weight_sum > 0.0f) {
                        mask |= (1u << lane);
                    } else {
                        // Do not decay Fisher evidence on occluded splats (preserves multi-room geometry)
                        grad2d[gid] = IGSGrad2D{};
                        d_color_abs[gid] = 0.0f;
                    }
                }
            }
        }
        if (mask == 0u) continue;

        uint32_t sg_total = uint32_t(__builtin_popcount(mask));
        uint32_t sg_base  = counters.visible_count;
        counters.visible_count += sg_total;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            if (((mask >> lane) & 1u) != 0u) {
                uint32_t lower = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                uint32_t offset = uint32_t(__builtin_popcount(mask & lower));
                vis_ids[sg_base + offset] = (block_id << 5u) | lane;
            }
        }

        if (params.sh_degree > 0u) {
            uint32_t alive_mask = 0u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t gid = (block_id << 5u) | lane;
                if (gid < params.num_gaussians && ((igs_meta_flags(gaussians[gid].meta) & IGS_FLAG_ALIVE) != 0u)) {
                    alive_mask |= (1u << lane);
                }
            }
            uint32_t b_slot = counters.sh_block_count++;
            vis_blocks[b_slot] = {block_id, mask, alive_mask, 0u};
        }
    }

    // 2. kFinalizeVisibleIndirect (populates indirect args & resets counters to 0)
    uint32_t v_cnt = counters.visible_count;
    uint32_t b_cnt = counters.sh_block_count;
    counters.visible_count  = 0u;
    counters.sh_block_count = 0u;

    out_vis_indirect = {(v_cnt + 255u) >> 8u, 1u, 1u, v_cnt};
    out_sh_indirect  = {(b_cnt + 7u)   >> 3u, 1u, 1u, b_cnt};

    // 3. Indirect kFusedProjBackwardAndSparseAdam over ONLY vis_indirect.visible_count threads!
    const uint32_t total_dispatched_threads = out_vis_indirect.threadgroups_x * 256u;
    for (uint32_t vis_idx = 0u; vis_idx < total_dispatched_threads; ++vis_idx) {
        if (vis_idx >= out_vis_indirect.visible_count) continue;
        uint32_t gid = vis_ids[vis_idx];
        IGSGrad2D g2 = grad2d[gid];
        float abs_lum = d_color_abs[gid];
        grad2d[gid] = IGSGrad2D{};
        d_color_abs[gid] = 0.0f;

        fused_proj_backward_step_one_visible_splat_cpu(
            gid, gaussians[gid], projected[gid], g2, abs_lum,
            adam_slots[gid], densify_stats[gid], active_tile_bits,
            cam, params, (params.sh_degree > 0u) ? &sh_steps[gid] : nullptr);
    }

    // 4. Indirect kUpdateVisibleSHBlocks over ONLY sh_indirect.visible_count blocks!
    if (params.sh_degree > 0u) {
        const uint32_t total_sh_warps = out_sh_indirect.threadgroups_x * 8u;
        for (uint32_t b_idx = 0u; b_idx < total_sh_warps; ++b_idx) {
            if (b_idx >= out_sh_indirect.visible_count) continue;
            const auto& binfo = vis_blocks[b_idx];
            update_one_sh_block32_cpu(
                binfo.block_id, binfo.vis_mask, binfo.alive_mask,
                params, sh_steps, sh_quant, sh_scales);
        }
    }
}

} // namespace igs
