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

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#define IGS_INLINE inline
#define IGS_CONSTEXPR constant constexpr
#define IGS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
typedef uint uint32_t;
typedef int int32_t;
typedef ushort uint16_t;
typedef short int16_t;
typedef uchar uint8_t;
typedef signed char int8_t;
#else
#include <cmath>
#include <cstdint>
#include <algorithm>
#define IGS_INLINE inline
#define IGS_CONSTEXPR constexpr
#define IGS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#endif

// -----------------------------------------------------------------------------
// Compile-time Architecture & Tile Constants
// -----------------------------------------------------------------------------
IGS_CONSTEXPR uint32_t IGS_TILE_SIZE        = 16u;
IGS_CONSTEXPR uint32_t IGS_TILE_PIXELS      = 256u;
IGS_CONSTEXPR uint32_t IGS_SUPER_TILE_SIZE  = 32u;
IGS_CONSTEXPR uint32_t IGS_SH_BLOCK_SIZE    = 32u;
IGS_CONSTEXPR uint32_t IGS_SH_AC_COEFFS     = 45u; // (3 + 5 + 7) bands * 3 RGB
IGS_CONSTEXPR uint32_t IGS_SH_AC_STRIDE     = 48u; // 16B-aligned stride per Gaussian
IGS_CONSTEXPR uint32_t IGS_MAX_PAIRS_PER_G  = 64u;
IGS_CONSTEXPR uint32_t IGS_RADIX_THREADS       = 256u;
IGS_CONSTEXPR uint32_t IGS_RADIX_ITEMS_PER_THR = 8u;
IGS_CONSTEXPR uint32_t IGS_RADIX_BLOCK_PAIRS   = 2048u; // 256 threads * 8 pairs/thread
IGS_CONSTEXPR uint32_t IGS_RADIX_24BIT_MAX_TILES = 1024u;
IGS_CONSTEXPR float    IGS_EWA_BLUR_EPS        = 0.1f;
IGS_CONSTEXPR float    IGS_MIN_ALPHA           = 1.0f / 256.0f;
IGS_CONSTEXPR float    IGS_MAX_ALPHA           = 255.0f / 256.0f;
IGS_CONSTEXPR float    IGS_STOP_TRANSMITTANCE  = 1.0f / 8192.0f;
IGS_CONSTEXPR float    IGS_LOG2_E              = 1.4426950408889634f;
IGS_CONSTEXPR float    IGS_MIN_POWER_CUTOFF    = -5.54517744f; // -ln(256), exp(-5.54517744) = 1/256
IGS_CONSTEXPR float    IGS_NEAR_PLANE          = 0.2f;
IGS_CONSTEXPR uint32_t IGS_MAX_BATCH_VIEWS     = 8u;
IGS_CONSTEXPR uint32_t IGS_PROBE_AXIS_CELLS    = 3u;
IGS_CONSTEXPR uint32_t IGS_PROBE_PLANE_CELLS   = 9u;
IGS_CONSTEXPR uint32_t IGS_PROBE_CELLS         = 27u;
IGS_CONSTEXPR uint32_t IGS_SPLIT_K_MAX         = 65535u;
IGS_CONSTEXPR float    IGS_SQRT12              = 3.4641016151377544f;
IGS_CONSTEXPR float    IGS_OPACITY_CEILING     = 0.8f;
IGS_CONSTEXPR uint32_t IGS_BBOX_GRID           = 16u;
IGS_CONSTEXPR float    IGS_BBOX_OPACITY        = 0.05f;
IGS_CONSTEXPR float    IGS_PCD_INIT_OPACITY    = 0.2f;

// SH basis constants (real orthonormal spherical harmonics up to degree 3)
IGS_CONSTEXPR float IGS_SH_C0   = 0.28209479177387814f;
IGS_CONSTEXPR float IGS_SH_C1   = 0.4886025119029199f;
IGS_CONSTEXPR float IGS_SH_C2_0 = 1.0925484305920792f;
IGS_CONSTEXPR float IGS_SH_C2_1 = -1.0925484305920792f;
IGS_CONSTEXPR float IGS_SH_C2_2 = 0.31539156525252005f;
IGS_CONSTEXPR float IGS_SH_C2_3 = -1.0925484305920792f;
IGS_CONSTEXPR float IGS_SH_C2_4 = 0.5462742152960396f;
IGS_CONSTEXPR float IGS_SH_C3_0 = -0.5900435899266435f;
IGS_CONSTEXPR float IGS_SH_C3_1 = 2.890611442640554f;
IGS_CONSTEXPR float IGS_SH_C3_2 = -0.4570457994644658f;
IGS_CONSTEXPR float IGS_SH_C3_3 = 0.3731763325901154f;
IGS_CONSTEXPR float IGS_SH_C3_4 = -0.4570457994644658f;
IGS_CONSTEXPR float IGS_SH_C3_5 = 1.445305721320277f;
IGS_CONSTEXPR float IGS_SH_C3_6 = -0.5900435899266435f;

// Gaussian status flags
IGS_CONSTEXPR uint32_t IGS_FLAG_ALIVE  = 1u;
IGS_CONSTEXPR uint32_t IGS_FLAG_PINNED = 2u;

// Sort metadata scalar selector indices (all bound at 256B-aligned offset 0)
IGS_CONSTEXPR uint32_t IGS_SORT_META_NUM_PAIRS     = 0u;
IGS_CONSTEXPR uint32_t IGS_SORT_META_NUM_BLOCKS    = 1u;
IGS_CONSTEXPR uint32_t IGS_SORT_META_HIST_COUNT    = 2u;
IGS_CONSTEXPR uint32_t IGS_SORT_META_SCAN_L1_COUNT = 3u;
IGS_CONSTEXPR uint32_t IGS_SORT_META_SCAN_L2_COUNT = 4u;

// Backward kernel modes
enum IGSBackwardBackend : uint32_t {
    IGS_BACKEND_SIMDGROUP_MATRIX = 0u,
    IGS_BACKEND_SIMD_BUTTERFLY   = 1u,
    IGS_BACKEND_NAIVE_ATOMIC     = 2u
};

// Loss modes
enum IGSLossMode : uint32_t {
    IGS_LOSS_STANDARD   = 0u, // Official 3x3 fused L1 + D-SSIM + L2
    IGS_LOSS_EDGE_AWARE = 1u  // Legacy 11x11 D-SSIM + Charbonnier 3x3 Laplacian edge residual
};

// Background modes
enum IGSBackgroundMode : uint32_t {
    IGS_BG_BLACK       = 0u,
    IGS_BG_WHITE       = 1u,
    IGS_BG_RANDOM      = 2u,
    IGS_BG_ALTERNATING = 3u
};

// -----------------------------------------------------------------------------
// Shared 16B-Aligned GPU/CPU Buffer Structures
// -----------------------------------------------------------------------------

// Exact calibrated pinhole camera parameters (112 bytes = 7 x 16B)
struct alignas(16) IGSCameraParams {
    // World-to-camera row-major 3x3 rotation R + translation t
    float r00, r01, r02, tx;
    float r10, r11, r12, ty;
    float r20, r21, r22, tz;
    // Camera world center (-R^T * t)
    float cam_x, cam_y, cam_z, pad0;
    // Calibrated pixel-center intrinsics (exact cx, cy scaled via (cx + 0.5)*s - 0.5)
    float fx, fy, cx, cy;
    // Frustum guard limits & depth bounds
    float tan_fovx, tan_fovy, z_near, z_far;
    // Resolution & tile layout
    uint32_t width, height, tiles_x, tiles_y;
};
IGS_STATIC_ASSERT(sizeof(IGSCameraParams) == 112, "IGSCameraParams must be 112 bytes");

// Primary 3D Gaussian state in unified memory (64 bytes = 4 x 16B)
struct alignas(16) IGSGaussian3D {
    float px, py, pz, opacity_raw;     // World position + raw logit opacity
    float sx, sy, sz;                  // Log-scales ln(sigma)
    uint32_t meta;                     // Bits [0..7]: flags, Bits [8..31]: 24-bit last_step
    float qx, qy, qz, qw;              // Quaternion (x, y, z, w)
    float dc_r, dc_g, dc_b, fisher_v;  // FP32 SH degree-0 DC + running visibility EMA v_i
};
IGS_STATIC_ASSERT(sizeof(IGSGaussian3D) == 64, "IGSGaussian3D must be 64 bytes");

// Higher-order AC spherical harmonics (degrees 1..3 = 15 bands * 3 RGB = 45 int8s, padded to 48B)
struct alignas(16) IGSSHQuantCoeffs {
    int8_t q[48];
};
IGS_STATIC_ASSERT(sizeof(IGSSHQuantCoeffs) == 48, "IGSSHQuantCoeffs must be 48 bytes");

// Shared FP8 E5M3 scale block across 32 consecutive Gaussians (48 bytes = 3 x 16B)
struct alignas(16) IGSSHScaleBlock {
    uint8_t e5m3_scale[48];
};
IGS_STATIC_ASSERT(sizeof(IGSSHScaleBlock) == 48, "IGSSHScaleBlock must be 48 bytes");

// Projected 2D splat attributes for tile rasterization (48 bytes = 3 x 16B)
struct alignas(16) IGSProjectedGaussian {
    float mean_x, mean_y, conic_a, conic_b;
    float conic_c, opacity, depth, radius_px;
    float color_r, color_g, color_b;
    uint32_t tile_count;               // Number of touched active tiles (0 if culled)
};
IGS_STATIC_ASSERT(sizeof(IGSProjectedGaussian) == 48, "IGSProjectedGaussian must be 48 bytes");

// Accumulated 2D gradients from tile backward pass (48 bytes = 3 x 16B)
struct alignas(16) IGSGrad2D {
    float d_mean_x, d_mean_y, d_conic_a, d_conic_b;
    float d_conic_c, d_opacity, d_color_r, d_color_g;
    float d_color_b, vis_weight_sum, dipole_x, dipole_y;
};
IGS_STATIC_ASSERT(sizeof(IGSGrad2D) == 48, "IGSGrad2D must be 48 bytes");

// Per-Gaussian densification, observation age & sign-coherence statistics (32 bytes = 2 x 16B)
struct alignas(16) IGSDensifyStats {
    float grad2d_accum;
    float dc_grad_m;
    float dc_grad_v;
    float dipole_ratio_ema;
    float d_color_abs_sum;
    uint32_t obs_count;         // Visible observations in current densify window
    uint32_t total_obs_count;   // Cumulative visible observations across lifetime
    float    max_radii2d_px;    // Peak 2D screen radius (px) in current densify window
};
IGS_STATIC_ASSERT(sizeof(IGSDensifyStats) == 32, "IGSDensifyStats must be 32 bytes");

// Per-splat FP32 Sparse Adam moment state across 14 continuous fields
// (pos3, opa1, scale3, quat4, dc3) + per-splat visible observation age (128 bytes = 8 x 16B).
// Strictly immune to cross-Gaussian simd_max FP16 crushing and cross-parameter scale underflow.
struct alignas(16) IGSAdamContinuousSlot {
    float m[14];
    float v[14];
    uint32_t step_count;
    uint32_t pad[3];
};
IGS_STATIC_ASSERT(sizeof(IGSAdamContinuousSlot) == 128, "IGSAdamContinuousSlot must be 128 bytes");

// Tile range [start, end) into sorted (key, gaussian_id) arrays (8 bytes, pairs are 16B)
struct IGSTileRange {
    uint32_t start;
    uint32_t end;
};
IGS_STATIC_ASSERT(sizeof(IGSTileRange) == 8, "IGSTileRange must be 8 bytes");

// Metal MTLDispatchThreadgroupsIndirectArguments mirror (12 bytes; padded wrapper is 16B)
struct alignas(16) IGSIndirectDispatchArgs {
    uint32_t threadgroups_x;
    uint32_t threadgroups_y;
    uint32_t threadgroups_z;
    uint32_t visible_count;
};
IGS_STATIC_ASSERT(sizeof(IGSIndirectDispatchArgs) == 16, "IGSIndirectDispatchArgs must be 16 bytes");

// Offset-0 bound atomic counters for visible-only Sparse Adam & Block-INT8 SH compaction
#if defined(__METAL_VERSION__)
struct alignas(16) IGSVisibleCompactionCounters {
    atomic_uint visible_count;
    atomic_uint sh_block_count;
    uint32_t    pad0;
    uint32_t    pad1;
};
#else
struct alignas(16) IGSVisibleCompactionCounters {
    uint32_t visible_count;
    uint32_t sh_block_count;
    uint32_t pad0;
    uint32_t pad1;
};
#endif
IGS_STATIC_ASSERT(sizeof(IGSVisibleCompactionCounters) == 16, "IGSVisibleCompactionCounters must be 16 bytes");

// Compacted active 32-Gaussian SH block descriptor (16 bytes = 1 x 16B)
struct alignas(16) IGSVisibleSHBlock {
    uint32_t block_id;
    uint32_t vis_mask;
    uint32_t alive_mask;
    uint32_t pad0;
};
IGS_STATIC_ASSERT(sizeof(IGSVisibleSHBlock) == 16, "IGSVisibleSHBlock must be 16 bytes");

// Per-visible-Gaussian pre-Adam view direction & RMS-scaled RGB SH gradient (32 bytes = 2 x 16B)
struct alignas(16) IGSSHVisibleStepSlot {
    float dir_x, dir_y, dir_z, pad0;
    float grad_r, grad_g, grad_b, pad1;
};
IGS_STATIC_ASSERT(sizeof(IGSSHVisibleStepSlot) == 32, "IGSSHVisibleStepSlot must be 32 bytes");

// GPU-driven RadixSort metadata & indirect dispatch table (96 bytes = 6 x 16B)
// Bound strictly at offset 0 via `device const IGSSortDispatchMeta*` so all macOS Metal
// buffer bindings satisfy 256-byte alignment rules while indirect args stay 16B-aligned.
struct alignas(16) IGSSortDispatchMeta {
    uint32_t num_pairs;       // field 0 (offset 0)
    uint32_t num_blocks;      // field 1 (offset 4)
    uint32_t hist_count;      // field 2 (offset 8:  256 * num_blocks)
    uint32_t scan_l1_count;   // field 3 (offset 12: (hist_count + 255) / 256)

    uint32_t scan_l2_count;   // field 4 (offset 16: (scan_l1_count + 255) / 256 if >1 else 0)
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;

    uint32_t tg_sort[4];      // offset 32: {num_blocks, 1, 1, 0}
    uint32_t tg_scan_l1[4];   // offset 48: {scan_l1_count, 1, 1, 0}
    uint32_t tg_scan_l2[4];   // offset 64: {scan_l2_count, 1, 1, 0}
    uint32_t tg_scan_l3[4];   // offset 80: {1 or 0, 1, 1, 0}
};
IGS_STATIC_ASSERT(sizeof(IGSSortDispatchMeta) == 96, "IGSSortDispatchMeta must be 96 bytes");

// Per-step training configuration uniform buffer (96 bytes = 6 x 16B)
struct alignas(16) IGSTrainStepParams {
    uint32_t num_gaussians;
    uint32_t max_gaussians;
    uint32_t sh_degree;
    uint32_t step_index;

    float bg_r, bg_g, bg_b, loss_l1_weight;
    float loss_dssim_weight, loss_l2_weight, loss_edge_weight, active_tiles_ratio;

    // Per-group learning rates & Adam hyperparameters
    float lr_pos, lr_scale, lr_quat, lr_opacity;
    float lr_dc, lr_sh_ac, adam_beta1, adam_beta2;

    float adam_eps, scene_extent, prune_fisher_thresh, split_grad_thresh;
};
IGS_STATIC_ASSERT(sizeof(IGSTrainStepParams) == 96, "IGSTrainStepParams must be 96 bytes");

// Densification & Sobel seeding config (32 bytes = 2 x 16B)
struct alignas(16) IGSDensifyParams {
    float fisher_prune_threshold;
    float min_opacity_threshold;
    float grad2d_split_threshold;
    float coherence_gate_threshold;
    float split_scale_threshold;
    uint32_t max_gaussians;
    uint32_t random_seed;
    uint32_t current_step;
};
IGS_STATIC_ASSERT(sizeof(IGSDensifyParams) == 32, "IGSDensifyParams must be 32 bytes");

// Per-view 32x32 Super-Tile active selection & EMA update config (16 bytes = 1 x 16B)
struct alignas(16) IGSSuperTileViewParams {
    uint32_t frame_idx;
    uint32_t max_st_per_view;
    uint32_t step_index;
    float    active_tiles_ratio;
};
IGS_STATIC_ASSERT(sizeof(IGSSuperTileViewParams) == 16, "IGSSuperTileViewParams must be 16 bytes");

// -----------------------------------------------------------------------------
// Official InstantGS Faithful Port Structures (All 16B-Aligned)
// -----------------------------------------------------------------------------

// Per-splat projected 2D covariance, depth, and maxT hit flag (32 bytes = 2 x 16B)
struct alignas(16) IGSCov2DDepth {
    float cov_xx, cov_xy, cov_yy, depth;
    float maxT_hit, pad0, pad1, pad2;
};
IGS_STATIC_ASSERT(sizeof(IGSCov2DDepth) == 32, "IGSCov2DDepth must be 32 bytes");

// Official per-Gaussian densification window stats (16 bytes = 1 x 16B)
// flags_and_moment_start: bit 0 = ever_visible, bits [1..31] = moment_start_step
struct alignas(16) IGSOfficialDensifyStats {
    float    xyz_grad_accum;
    float    xyz_grad_accum_abs;
    uint32_t denom;
    uint32_t flags_and_moment_start;
};
IGS_STATIC_ASSERT(sizeof(IGSOfficialDensifyStats) == 16, "IGSOfficialDensifyStats must be 16 bytes");

// Official per-Gaussian structure frequency statistics (16 bytes = 1 x 16B)
struct alignas(16) IGSOfficialFreqStats {
    uint16_t split_k[3];
    uint16_t accum_view_count;
    uint16_t eta_high_count;
    uint16_t eta_low_count;
    uint32_t pad0;
};
IGS_STATIC_ASSERT(sizeof(IGSOfficialFreqStats) == 16, "IGSOfficialFreqStats must be 16 bytes");

// Official per-probe-cell hit counter (8 bytes; 27 cells = 216B per probe slot)
struct IGSProbeCount {
    uint32_t seen;
    uint32_t high;
};
IGS_STATIC_ASSERT(sizeof(IGSProbeCount) == 8, "IGSProbeCount must be 8 bytes");

// Per-Gaussian accumulated 3D gradients across a multi-view batch (64 bytes = 4 x 16B)
struct alignas(16) IGSBatchGrad3D {
    float d_px, d_py, d_pz, d_opacity_raw;
    float d_sx, d_sy, d_sz, pad0;
    float d_qx, d_qy, d_qz, d_qw;
    float d_dc_r, d_dc_g, d_dc_b, pad1;
};
IGS_STATIC_ASSERT(sizeof(IGSBatchGrad3D) == 64, "IGSBatchGrad3D must be 64 bytes");

// Per-Gaussian accumulated SH AC gradients across a multi-view batch (192 bytes = 12 x 16B)
struct alignas(16) IGSSHBatchGrad {
    float g[48]; // 15 bands * 3 RGB = 45 active, padded to 48
};
IGS_STATIC_ASSERT(sizeof(IGSSHBatchGrad) == 192, "IGSSHBatchGrad must be 192 bytes");

// Per-Gaussian FP32 per-band RGB Adam moments for SH AC (240 bytes = 15 x 16B)
// Matches official ADAM::e4m3::sharedSecondMomentStep: RGB share one second moment v[band].
struct alignas(16) IGSSHAdamBandMoments {
    float m[45];
    float v[15];
};
IGS_STATIC_ASSERT(sizeof(IGSSHAdamBandMoments) == 240, "IGSSHAdamBandMoments must be 240 bytes");

// Official per-step training configuration uniform buffer (176 bytes = 11 x 16B)
struct alignas(16) IGSOfficialStepParams {
    uint32_t num_gaussians, sh_degree, adam_step, batch_size;
    uint32_t collect_densify_stats, collect_freq_stats, use_sparse_adam, use_probes;
    float bg_r, bg_g, bg_b, compact_box_mult;
    float loss_l1_weight, loss_dssim_weight, loss_l2_weight, loss_c1;
    float loss_c2, active_tiles_ratio, xyz_step, dc_step;
    float opacity_step, scale_step, rotation_step, sh_step;
    float opacity_raw_lr, scale_raw_lr, inv_bc2_sqrt, beta1;
    float beta2, eps, entropy_weight, scale_reg;
    float entropy_prob_cutoff, penalty_limit, ema_weight, freq_opacity_thresh;
    float freq_grad_thresh2, freq_transmittance_thresh, eta_high_thresh, eta_low_thresh;
    float probe_radius, pad0, pad1, pad2;
};
IGS_STATIC_ASSERT(sizeof(IGSOfficialStepParams) == 176, "IGSOfficialStepParams must be 176 bytes");

// Per-view frequency / probe camera metadata (80 bytes = 5 x 16B)
struct alignas(16) IGSFreqViewMeta {
    float r00, r01, r02, r10;
    float r11, r12, r20, r21;
    float r22, fx, fy, cx;
    float cy, limx, limy, grad_scale;
    uint32_t st_w, st_h, seed0, seed1;
};
IGS_STATIC_ASSERT(sizeof(IGSFreqViewMeta) == 80, "IGSFreqViewMeta must be 80 bytes");

IGS_INLINE uint32_t igs_official_ever_visible(uint32_t flags_and_start) {
    return flags_and_start & 1u;
}
IGS_INLINE uint32_t igs_official_moment_start(uint32_t flags_and_start) {
    return flags_and_start >> 1u;
}
IGS_INLINE uint32_t igs_official_pack_flags_start(uint32_t ever_visible, uint32_t moment_start) {
    return (ever_visible & 1u) | (moment_start << 1u);
}

IGS_INLINE uint32_t igs_probe_cell_x(uint32_t idx) { return idx / 9u; }
IGS_INLINE uint32_t igs_probe_cell_y(uint32_t idx) { return (idx / 3u) % 3u; }
IGS_INLINE uint32_t igs_probe_cell_z(uint32_t idx) { return idx % 3u; }

// -----------------------------------------------------------------------------
// Shared Pure-Math Helpers (Valid in BOTH Metal 3.1 MSL and C++20!)
// -----------------------------------------------------------------------------

// Bit-cast helpers portable across C++20 and MSL
IGS_INLINE uint32_t igs_float_to_bits(float v) {
#if defined(__METAL_VERSION__)
    return as_type<uint32_t>(v);
#else
    union { float f; uint32_t u; } conv;
    conv.f = v;
    return conv.u;
#endif
}

IGS_INLINE float igs_bits_to_float(uint32_t u) {
#if defined(__METAL_VERSION__)
    return as_type<float>(u);
#else
    union { uint32_t u; float f; } conv;
    conv.u = u;
    return conv.f;
#endif
}

// Unsigned FP8 E5M3 decode (0 sign, 5-bit exponent bias 15, 3-bit mantissa)
IGS_INLINE float igs_e5m3_decode(uint8_t code) {
    if (code == 0u) return 0.0f;
    uint32_t exp5 = (uint32_t(code) >> 3u) & 0x1Fu;
    uint32_t man3 = uint32_t(code) & 0x07u;
    if (exp5 == 0u) {
        // Subnormal: man3 * 2^-3 * 2^-14 = man3 * 2^-17
        return float(man3) * (1.0f / 131072.0f);
    }
    // Normal: (1 + man3 / 8) * 2^(exp5 - 15) -> direct IEEE-754 float bit construction!
    // IEEE-754 bias is 127: new_exp = (exp5 - 15) + 127 = exp5 + 112
    uint32_t f_bits = ((exp5 + 112u) << 23u) | (man3 << 20u);
    return igs_bits_to_float(f_bits);
}

// Unsigned FP8 E5M3 ceiling encode: guarantees igs_e5m3_decode(code) >= scale_req
// up to max representable E5M3 value (1.875 * 2^16 = 122880.0f) so INT8 never clips.
IGS_INLINE uint8_t igs_e5m3_encode_ceil(float max_abs_val) {
    if (!(max_abs_val > 0.0f)) return 0u;
    float s_req = max_abs_val * (1.0f / 127.0f);
    const float kSubStep = 1.0f / 131072.0f; // 2^-17
    const float kMinNorm = 1.0f / 16384.0f;  // 2^-14
    const float kMaxVal  = 122880.0f;        // (1 + 7/8) * 2^16
    if (s_req >= kMaxVal) return 0xFFu;
    if (s_req < kMinNorm) {
        uint32_t sub = uint32_t((s_req + kSubStep - 1e-23f) / kSubStep);
        if (sub == 0u) sub = 1u;
        if (sub >= 8u) return 0x08u; // 1.0 * 2^-14 (smallest normal)
        return uint8_t(sub);
    }
    uint32_t bits = igs_float_to_bits(s_req);
    int32_t f_exp = int32_t((bits >> 23u) & 0xFFu) - 127; // in [-14, 16]
    uint32_t f_man23 = bits & 0x7FFFFFu;
    // Round mantissa UP to 3 bits (bits [22:20]) so decode >= s_req
    uint32_t man_ceil = (f_man23 + 0xFFFFFu) >> 20u;
    int32_t e5 = f_exp + 15;
    if (man_ceil >= 8u) {
        man_ceil = 0u;
        e5 += 1;
    }
    if (e5 >= 31) {
        if (e5 > 31 || man_ceil > 7u) return 0xFFu;
    }
    if (e5 <= 0) return 0x08u;
    return uint8_t((uint32_t(e5) << 3u) | (man_ceil & 0x07u));
}

// Deterministic stateless PCG32 hash -> uniform float in [0, 1)
IGS_INLINE uint32_t igs_pcg32_hash(uint32_t seed) {
    uint32_t state = seed * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

IGS_INLINE float igs_pcg32_uniform01(uint32_t step, uint32_t gid, uint32_t channel) {
    uint32_t h = igs_pcg32_hash(step * 0x9E3779B9u ^ (gid * 0x85EBCA6Bu) ^ (channel * 0xC2B2AE35u));
    // Upper 24 bits -> [0, 1) with 2^-24 resolution
    return float(h >> 8u) * (1.0f / 16777216.0f);
}

// Unbiased PCG32 Stochastic Rounding into [-127, 127] given decoded block scale > 0
IGS_INLINE int8_t igs_quantize_int8_sr(float value, float inv_scale, float rand01) {
    float u = value * inv_scale;
    u = (u < -127.0f) ? -127.0f : ((u > 127.0f) ? 127.0f : u);
    float fl = floor(u);
    float frac = u - fl;
    int32_t q = int32_t(fl) + ((rand01 < frac) ? 1 : 0);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return int8_t(q);
}

// Monotonic 16-bit floating-point depth encoding for 32-bit radix key (tile_id << 16 | depth16)
// Preserves strict positive float ordering across [1e-3, 65535.0] with 11-bit mantissa resolution.
IGS_INLINE uint16_t igs_encode_depth16(float depth_z) {
    float clamped = (depth_z < 0.001f) ? 0.001f : ((depth_z > 65500.0f) ? 65500.0f : depth_z);
    uint32_t bits = igs_float_to_bits(clamped);
    int32_t exp8 = int32_t((bits >> 23u) & 0xFFu) - 115;
    uint32_t exp5 = uint32_t((exp8 < 0) ? 0 : ((exp8 > 31) ? 31 : exp8));
    uint32_t man11 = (bits >> 12u) & 0x7FFu;
    return uint16_t((exp5 << 11u) | man11);
}

// Monotonic 14-bit floating-point depth encoding for 24-bit 3-pass radix key
// (tile_id << 14 | depth14) when num_tiles <= 1024 (5-bit exponent + 9-bit mantissa).
IGS_INLINE uint16_t igs_encode_depth14(float depth_z) {
    return uint16_t(igs_encode_depth16(depth_z) >> 2u);
}

// Guarded fast base-2 exponential for Gaussian quadratic power <= 0
IGS_INLINE float igs_fast_exp_power(float power) {
#if defined(__METAL_VERSION__)
    return exp2(max(power, -12.0f) * 1.4426950408889634f);
#else
    return std::exp2(std::max(power, -12.0f) * 1.4426950408889634f);
#endif
}

// 30-bit 3D Morton code (10 bits per axis -> bits [29:0]) for spatial locality & 3-NN scale estimation
IGS_INLINE uint32_t igs_expand_bits_10_to_30(uint32_t v) {
    v &= 0x000003FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

IGS_INLINE uint32_t igs_morton3d_30bit(float norm_x, float norm_y, float norm_z) {
    float cx = (norm_x < 0.0f) ? 0.0f : ((norm_x > 1.0f) ? 1.0f : norm_x);
    float cy = (norm_y < 0.0f) ? 0.0f : ((norm_y > 1.0f) ? 1.0f : norm_y);
    float cz = (norm_z < 0.0f) ? 0.0f : ((norm_z > 1.0f) ? 1.0f : norm_z);
    uint32_t qx = uint32_t(cx * 1023.0f + 0.5f);
    uint32_t qy = uint32_t(cy * 1023.0f + 0.5f);
    uint32_t qz = uint32_t(cz * 1023.0f + 0.5f);
    if (qx > 1023u) qx = 1023u;
    if (qy > 1023u) qy = 1023u;
    if (qz > 1023u) qz = 1023u;
    return (igs_expand_bits_10_to_30(qx) << 2u) |
           (igs_expand_bits_10_to_30(qy) << 1u) |
            igs_expand_bits_10_to_30(qz);
}

#if !defined(__METAL_VERSION__)
// Official 63-bit 3D Morton code (21 bits per axis -> bits [62:0], matching densification_kernels.cu)
IGS_INLINE uint64_t igs_expand_bits_21_to_63(uint64_t v) {
    v &= 0x1FFFFFull;
    v = (v | (v << 32u)) & 0x001F00000000FFFFull;
    v = (v | (v << 16u)) & 0x001F0000FF0000FFull;
    v = (v | (v <<  8u)) & 0x100F00F00F00F00Full;
    v = (v | (v <<  4u)) & 0x10C30C30C30C30C3ull;
    v = (v | (v <<  2u)) & 0x1249249249249249ull;
    return v;
}

IGS_INLINE uint64_t igs_morton3d_63bit(float x, float y, float z,
                                       const float mn[3], const float mx[3]) {
    constexpr float kMaxAxis = float((1ull << 21u) - 1ull);
    const float p[3] = {x, y, z};
    uint64_t code = 0ull;
    for (int c = 0; c < 3; ++c) {
        float denom = mx[c] - mn[c];
        if (denom < 1e-12f) denom = 1e-12f;
        float q = (p[c] - mn[c]) * (kMaxAxis / denom);
        int64_t v = int64_t(q);
        if (v < 0) v = 0;
        if (v > int64_t((1ull << 21u) - 1ull)) v = int64_t((1ull << 21u) - 1ull);
        code |= igs_expand_bits_21_to_63(uint64_t(v)) << uint64_t(c);
    }
    return code;
}
#endif

// Numerically stable sigmoid and logit helpers
IGS_INLINE float igs_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = exp(x);
        return z / (1.0f + z);
    }
}

// Pack / unpack 24-bit last_step + 8-bit flags in IGSGaussian3D::meta
IGS_INLINE uint32_t igs_pack_meta(uint32_t flags8, uint32_t step24) {
    return (flags8 & 0xFFu) | ((step24 & 0xFFFFFFu) << 8u);
}

IGS_INLINE uint32_t igs_meta_flags(uint32_t meta) {
    return meta & 0xFFu;
}

IGS_INLINE uint32_t igs_meta_last_step(uint32_t meta) {
    return (meta >> 8u) & 0xFFFFFFu;
}

// Bitmask query for active 16x16 tiles (portable across Metal 3.1 MSL and C++20)
#if defined(__METAL_VERSION__)
IGS_INLINE bool igs_is_tile_active(
    device const uint32_t* active_tile_bits,
    uint32_t tile_id,
    bool use_active_mask)
#else
IGS_INLINE bool igs_is_tile_active(
    const uint32_t* active_tile_bits,
    uint32_t tile_id,
    bool use_active_mask)
#endif
{
    if (!use_active_mask || active_tile_bits == nullptr) return true;
    return ((active_tile_bits[tile_id >> 5u] >> (tile_id & 31u)) & 1u) != 0u;
}
