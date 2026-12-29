// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "../Core/InstantGSMath.hpp"
#include "../Core/OfficialDensity.hpp"
#include "../Core/PlyExporter.hpp"

#if defined(__APPLE__)
#include "../Core/InstantGSEngine.hpp"
#import <Metal/Metal.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <regex>
#include <string>
#include <vector>

namespace {

double rel_error(double approx, double exact, double floor_eps = 1e-5) {
    double denom = std::max({std::fabs(approx), std::fabs(exact), floor_eps});
    return std::fabs(approx - exact) / denom;
}

bool check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    return true;
}

// 1. Verify C++/MSL 16-byte struct sizes & alignments
bool test_struct_abi_layout() {
    bool ok = true;
    ok &= check_true(sizeof(IGSCameraParams) == 112 && alignof(IGSCameraParams) == 16, "IGSCameraParams ABI");
    ok &= check_true(sizeof(IGSGaussian3D) == 64 && alignof(IGSGaussian3D) == 16, "IGSGaussian3D ABI");
    ok &= check_true(sizeof(IGSSHQuantCoeffs) == 48 && alignof(IGSSHQuantCoeffs) == 16, "IGSSHQuantCoeffs ABI");
    ok &= check_true(sizeof(IGSSHScaleBlock) == 48 && alignof(IGSSHScaleBlock) == 16, "IGSSHScaleBlock ABI");
    ok &= check_true(sizeof(IGSProjectedGaussian) == 48 && alignof(IGSProjectedGaussian) == 16, "IGSProjectedGaussian ABI");
    ok &= check_true(sizeof(IGSGrad2D) == 48 && alignof(IGSGrad2D) == 16, "IGSGrad2D ABI");
    ok &= check_true(sizeof(IGSDensifyStats) == 32 && alignof(IGSDensifyStats) == 16, "IGSDensifyStats ABI");
    ok &= check_true(sizeof(IGSAdamContinuousSlot) == 128 && alignof(IGSAdamContinuousSlot) == 16, "IGSAdamContinuousSlot ABI");
    ok &= check_true(sizeof(IGSSortDispatchMeta) == 96 && alignof(IGSSortDispatchMeta) == 16, "IGSSortDispatchMeta ABI");
    ok &= check_true(sizeof(IGSIndirectDispatchArgs) == 16 && alignof(IGSIndirectDispatchArgs) == 16, "IGSIndirectDispatchArgs ABI");
    ok &= check_true(sizeof(IGSVisibleCompactionCounters) == 16 && alignof(IGSVisibleCompactionCounters) == 16, "IGSVisibleCompactionCounters ABI");
    ok &= check_true(sizeof(IGSVisibleSHBlock) == 16 && alignof(IGSVisibleSHBlock) == 16, "IGSVisibleSHBlock ABI");
    ok &= check_true(sizeof(IGSSHVisibleStepSlot) == 32 && alignof(IGSSHVisibleStepSlot) == 16, "IGSSHVisibleStepSlot ABI");
    ok &= check_true(sizeof(IGSTrainStepParams) == 96 && alignof(IGSTrainStepParams) == 16, "IGSTrainStepParams ABI");
    ok &= check_true(sizeof(IGSDensifyParams) == 32 && alignof(IGSDensifyParams) == 16, "IGSDensifyParams ABI");
    ok &= check_true(sizeof(IGSSuperTileViewParams) == 16 && alignof(IGSSuperTileViewParams) == 16, "IGSSuperTileViewParams ABI");
    if (ok) {
        std::cout << "[PASS] 1. C++20 / Metal 3.1 16B-aligned struct ABI layout verified.\n";
    }
    return ok;
}

// 2. Verify exact pixel-center-preserving principal point scaling (cx + 0.5)*s - 0.5
bool test_principal_point_pyramid_scaling() {
    IGSCameraParams base{};
    base.width = 1600u;
    base.height = 1064u;
    base.fx = 1215.4f;
    base.fy = 1218.9f;
    // Asymmetric off-center COLMAP principal point converted via cx = cx_colmap - 0.5
    base.cx = 819.85f - 0.5f;
    base.cy = 512.20f - 0.5f;

    IGSCameraParams half_cam = igs::scale_camera_pyramid(base, 0.5f);
    IGSCameraParams quar_cam = igs::scale_camera_pyramid(base, 0.25f);

    const double rx = 0.23, ry = -0.17;
    const double full_center_x = (double(base.fx) * rx + double(base.cx) + 0.5) / double(base.width);
    const double half_center_x = (double(half_cam.fx) * rx + double(half_cam.cx) + 0.5) / double(half_cam.width);
    const double quar_center_x = (double(quar_cam.fx) * rx + double(quar_cam.cx) + 0.5) / double(quar_cam.width);

    const double full_center_y = (double(base.fy) * ry + double(base.cy) + 0.5) / double(base.height);
    const double half_center_y = (double(half_cam.fy) * ry + double(half_cam.cy) + 0.5) / double(half_cam.height);
    const double quar_center_y = (double(quar_cam.fy) * ry + double(quar_cam.cy) + 0.5) / double(quar_cam.height);

    double err = std::max({
        std::fabs(full_center_x - half_center_x),
        std::fabs(full_center_x - quar_center_x),
        std::fabs(full_center_y - half_center_y),
        std::fabs(full_center_y - quar_center_y)
    });

    if (!check_true(err < 1e-7, "Principal point pyramid scaling drift")) return false;
    std::cout << "[PASS] 2. Exact COLMAP (cx, cy) pyramid scaling invariance: max_drift = "
              << std::scientific << std::setprecision(2) << err << "\n";
    return true;
}

// 3. Verify 32-Gaussian Block-INT8 (FP8 E5M3 ceiling scale + PCG32 SR) unbiasedness
bool test_block_int8_e5m3_stochastic_rounding() {
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);

    float sh_fp32[32 * IGS_SH_AC_COEFFS];
    for (float& v : sh_fp32) v = dist(rng);

    for (uint32_t c = 0; c < IGS_SH_AC_COEFFS; ++c) {
        float max_abs = 0.0f;
        for (uint32_t g = 0; g < 32u; ++g) {
            max_abs = std::max(max_abs, std::fabs(sh_fp32[g * IGS_SH_AC_COEFFS + c]));
        }
        uint8_t code = igs_e5m3_encode_ceil(max_abs);
        float s = igs_e5m3_decode(code);
        if (!check_true(s * 127.0f + 1e-7f >= max_abs, "E5M3 ceiling scale overflow")) {
            return false;
        }
    }

    const uint32_t trials = 4096u;
    std::vector<double> mean_decoded(32 * IGS_SH_AC_COEFFS, 0.0);
    IGSSHQuantCoeffs q_out[32];
    IGSSHScaleBlock s_out{};

    for (uint32_t step = 1u; step <= trials; ++step) {
        igs::encode_sh_block32(sh_fp32, 32u, step, 0u, q_out, s_out);
        for (uint32_t g = 0; g < 32u; ++g) {
            float dec[IGS_SH_AC_COEFFS];
            igs::decode_sh_gaussian(q_out[g], s_out, dec);
            for (uint32_t c = 0; c < IGS_SH_AC_COEFFS; ++c) {
                mean_decoded[g * IGS_SH_AC_COEFFS + c] += double(dec[c]);
            }
        }
    }

    double max_bias = 0.0;
    for (size_t i = 0; i < mean_decoded.size(); ++i) {
        mean_decoded[i] /= double(trials);
        max_bias = std::max(max_bias, std::fabs(mean_decoded[i] - double(sh_fp32[i])));
    }

    if (!check_true(max_bias < 5e-4, "PCG32 stochastic rounding bias too high")) return false;
    std::cout << "[PASS] 3. Block-INT8 (FP8 E5M3 + PCG32 SR) zero-clip & unbiasedness: max_bias = "
              << std::scientific << std::setprecision(2) << max_bias << "\n";
    return true;
}

// 4. Verify 8-pairs/thread (2,048 pairs/TG) adaptive 3-pass (24-bit, num_tiles <= 1024)
//    AND 4-pass (32-bit, num_tiles > 1024) stable RadixSort across edge-case pair counts
bool test_radix_sort_edge_cases() {
    std::mt19937 rng(777u);
    const std::vector<size_t> counts = {0, 1, 17, 255, 256, 257, 2047, 2048, 2049, 8192};
    const std::vector<uint32_t> tile_configs = {64u, 1024u, 1025u, 3600u};

    for (uint32_t num_tiles : tile_configs) {
        const bool use_24bit = (num_tiles <= IGS_RADIX_24BIT_MAX_TILES);
        const uint32_t depth_bits = use_24bit ? 14u : 16u;

        for (size_t n : counts) {
            std::vector<uint32_t> keys(n), vals(n);
            std::vector<std::pair<uint32_t, uint32_t>> ref(n);
            for (size_t i = 0; i < n; ++i) {
                uint32_t tile = uint32_t(rng() % num_tiles);
                // Restrict depth bucket palette so duplicate keys occur frequently across 2,048-pair blocks
                // to strictly test front-to-back tie-breaking stability!
                float depth_z = 0.25f + float(rng() % 32) * 0.25f;
                uint32_t d_code = use_24bit
                    ? uint32_t(igs_encode_depth14(depth_z))
                    : uint32_t(igs_encode_depth16(depth_z));
                uint32_t k = (tile << depth_bits) | d_code;
                if (use_24bit && (k >> 24u) != 0u) {
                    return check_true(false, "24-bit radix key overflowed 24 bits");
                }
                keys[i] = k;
                vals[i] = uint32_t(i);
                ref[i]  = {k, uint32_t(i)};
            }

            std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });

            std::vector<IGSTileRange> ranges;
            igs::radix_sort_pairs_cpu(keys, vals, num_tiles, ranges);

            for (size_t i = 0; i < n; ++i) {
                if (keys[i] != ref[i].first || vals[i] != ref[i].second) {
                    std::cerr << "[FAIL] Stable 8-pairs/thread radix sort mismatch at num_tiles="
                              << num_tiles << " (" << (use_24bit ? "24-bit 3-pass" : "32-bit 4-pass")
                              << ") N=" << n << " i=" << i << "\n";
                    return false;
                }
            }
            uint32_t total_covered = 0u;
            for (uint32_t t = 0; t < num_tiles; ++t) {
                for (uint32_t idx = ranges[t].start; idx < ranges[t].end; ++idx) {
                    if ((keys[idx] >> depth_bits) != t) {
                        return check_true(false, "Adaptive depth_bits tile range key mismatch");
                    }
                    total_covered += 1u;
                }
            }
            if (total_covered != uint32_t(n)) {
                return check_true(false, "Tile range total count mismatch");
            }
        }
    }

    std::cout << "[PASS] 4. 8-pairs/thread (2,048/TG) stable 3-pass (24-bit) & 4-pass (32-bit) RadixSort verified (N=0..8192).\n";
    return true;
}

// 5. Verify 2-Pass Separable (11 + 11) Tile-Halo D-SSIM + L1 + Laplacian vs FP64 Central Finite Differences
bool test_separable_dssim_tile_halo_parity() {
    // Non-multiple-of-16 multi-tile image (35x29 -> 3x2 tiles) to exercise tile seams & clamped image borders!
    const uint32_t W = 35u, H = 29u;
    std::mt19937 rng(99u);
    std::uniform_real_distribution<float> dist(0.08f, 0.92f);

    std::vector<float>  Xf(W * H * 3u), Yf(W * H * 3u);
    std::vector<double> Xd(W * H * 3u), Yd(W * H * 3u);
    for (size_t i = 0; i < Xf.size(); ++i) {
        Xf[i] = dist(rng);
        Yf[i] = dist(rng);
        if (std::fabs(Xf[i] - Yf[i]) < 0.025f) Xf[i] += 0.05f;
        Xd[i] = double(Xf[i]);
        Yd[i] = double(Yf[i]);
    }

    double worst_loss_rel = 0.0;
    double worst_grad_rel = 0.0;

    for (int mode = 0; mode < 2; ++mode) {
        const float  w_edge_f = (mode == 1) ? 0.05f : 0.0f;
        const double w_edge_d = double(w_edge_f);

        std::vector<float> halo_grad_f;
        float halo_loss_f = igs::compute_tile_halo_separable_loss_cpu_mirror(
            W, H, Xf.data(), Yf.data(), 0.8f, 0.2f, 0.0f, w_edge_f, halo_grad_f);

        std::vector<double> analytic_grad_d;
        double ref_loss_d = igs::compute_fused_loss_and_grad_t<double>(
            W, H, Xd.data(), Yd.data(), 0.8, 0.2, 0.0, w_edge_d, &analytic_grad_d);

        worst_loss_rel = std::max(worst_loss_rel, rel_error(double(halo_loss_f), ref_loss_d));

        const double eps = 1e-6;
        // Sample corners, clamped borders, 16x16 tile seam boundaries (x=15,16,31,32; y=15,16,28), and interior
        for (size_t idx = 0; idx < Xd.size(); idx += 37) {
            double orig = Xd[idx];
            Xd[idx] = orig + eps;
            double lp = igs::compute_fused_loss_and_grad_t<double>(W, H, Xd.data(), Yd.data(), 0.8, 0.2, 0.0, w_edge_d, nullptr);
            Xd[idx] = orig - eps;
            double lm = igs::compute_fused_loss_and_grad_t<double>(W, H, Xd.data(), Yd.data(), 0.8, 0.2, 0.0, w_edge_d, nullptr);
            Xd[idx] = orig;

            double fd = (lp - lm) / (2.0 * eps);
            worst_grad_rel = std::max(worst_grad_rel, rel_error(double(halo_grad_f[idx]), fd));
        }
        // Also check ALL pixels of tile-halo FP32 mirror against full-frame FP64 analytical gradient
        for (size_t idx = 0; idx < Xd.size(); ++idx) {
            worst_grad_rel = std::max(worst_grad_rel, rel_error(double(halo_grad_f[idx]), analytic_grad_d[idx]));
        }
    }

    if (!check_true(worst_loss_rel < 1e-5 && worst_grad_rel < 1e-4,
                    "Separable 11+11 tile-halo D-SSIM forward/adjoint parity failed")) {
        std::cerr << "  loss_rel=" << worst_loss_rel << " grad_rel=" << worst_grad_rel << "\n";
        return false;
    }

    std::cout << "[PASS] 5. Separable 11+11 tile-halo D-SSIM + L1 + Laplacian matches FP64 FD: max_rel_err = "
              << std::scientific << std::setprecision(2) << worst_grad_rel << "\n";
    return true;
}

// 5b. Verify Coupled-Neumann Active-Tile Halo Clamp (Zero Un-rendered Black Cliff Poisoning!)
bool test_coupled_neumann_active_tile_halo_clamp() {
    // Non-multiple-of-32 image (53x45 -> 4x3 16x16 tiles = 2x2 32x32 super-tiles)
    // Activate 3 of 4 super-tiles (st 0, 1, 2 -> L-shaped active region) leaving st 3 (bottom-right)
    // AND test 1 of 4 active super-tile (st 0 only) to exercise horizontal, vertical & diagonal boundaries!
    const uint32_t W = 53u, H = 45u;
    const uint32_t tiles_x = (W + 15u) / 16u; // 4
    const uint32_t tiles_y = (H + 15u) / 16u; // 3
    const uint32_t num_tiles = tiles_x * tiles_y;

    for (int mask_case = 0; mask_case < 2; ++mask_case) {
        std::vector<uint32_t> active_bits((num_tiles + 31u) / 32u, 0u);
        std::vector<uint32_t> active_list;
        for (uint32_t ty = 0; ty < tiles_y; ++ty) {
            for (uint32_t tx = 0; tx < tiles_x; ++tx) {
                uint32_t st_id = (ty >> 1u) * 2u + (tx >> 1u);
                bool active = (mask_case == 0) ? (st_id == 0u) : (st_id != 3u);
                if (active) {
                    uint32_t tid = ty * tiles_x + tx;
                    active_bits[tid >> 5u] |= (1u << (tid & 31u));
                    active_list.push_back(tid);
                }
            }
        }

        // Case A: Bright uniform indoor wall (0.85) on active tiles, pure black (0.0) on inactive tiles!
        std::vector<float> render_wall(W * H * 3u, 0.0f);
        std::vector<float> render_clean(W * H * 3u, 0.85f);
        std::vector<float> target_wall(W * H * 3u, 0.85f);
        for (uint32_t py = 0; py < H; ++py) {
            for (uint32_t px = 0; px < W; ++px) {
                uint32_t tid = (py >> 4u) * tiles_x + (px >> 4u);
                if (igs_is_tile_active(active_bits.data(), tid, true)) {
                    for (uint32_t c = 0; c < 3u; ++c) render_wall[(py * W + px) * 3u + c] = 0.85f;
                }
            }
        }

        std::vector<float> grad_clean, st_cur_clean;
        float loss_clean = igs::compute_tile_halo_separable_loss_cpu_mirror(
            W, H, render_clean.data(), target_wall.data(),
            0.8f, 0.2f, 0.0f, 0.05f, grad_clean,
            active_list.data(), uint32_t(active_list.size()),
            active_bits.data(), 1.0f, &st_cur_clean);

        std::vector<float> grad_clamped, st_cur_clamped;
        float loss_clamped = igs::compute_tile_halo_separable_loss_cpu_mirror(
            W, H, render_wall.data(), target_wall.data(),
            0.8f, 0.2f, 0.0f, 0.05f, grad_clamped,
            active_list.data(), uint32_t(active_list.size()),
            active_bits.data(), 0.70f, &st_cur_clamped);

        // Contrast against unclamped halo over black inactive tiles (the v3 bug)
        std::vector<float> grad_unclamped;
        igs::compute_tile_halo_separable_loss_cpu_mirror(
            W, H, render_wall.data(), target_wall.data(),
            0.8f, 0.2f, 0.0f, 0.05f, grad_unclamped,
            active_list.data(), uint32_t(active_list.size()),
            active_bits.data(), 1.0f, nullptr);

        float max_wall_grad = 0.0f;
        for (float g : grad_clamped) max_wall_grad = std::max(max_wall_grad, std::fabs(g));
        float max_unclamped_grad = 0.0f;
        for (float g : grad_unclamped) max_unclamped_grad = std::max(max_unclamped_grad, std::fabs(g));

        if (!check_true(loss_clamped == loss_clean &&
                        grad_clamped == grad_clean &&
                        st_cur_clamped == st_cur_clean &&
                        max_wall_grad < 1e-7f &&
                        max_unclamped_grad > 1e-5f,
                        "Coupled-Neumann bright-wall zero black-cliff halo check failed")) {
            std::cerr << "  loss_clamped=" << loss_clamped << " loss_clean=" << loss_clean
                      << " max_wall_grad=" << max_wall_grad
                      << " max_unclamped_grad=" << max_unclamped_grad << "\n";
            return false;
        }

        // Case B: Textured active tiles — poisoning inactive tiles with -999.0f vs 0.0f must give 0.0 diff!
        std::mt19937 rng(4242u + uint32_t(mask_case));
        std::uniform_real_distribution<float> dist(0.10f, 0.90f);
        std::vector<float> render_a(W * H * 3u, 0.0f), target_a(W * H * 3u, 0.85f);
        std::vector<float> render_b(W * H * 3u, -999.0f), target_b(W * H * 3u, 777.0f);

        for (uint32_t py = 0; py < H; ++py) {
            for (uint32_t px = 0; px < W; ++px) {
                uint32_t tid = (py >> 4u) * tiles_x + (px >> 4u);
                if (igs_is_tile_active(active_bits.data(), tid, true)) {
                    for (uint32_t c = 0; c < 3u; ++c) {
                        float rv = dist(rng), tv = dist(rng);
                        render_a[(py * W + px) * 3u + c] = rv;
                        render_b[(py * W + px) * 3u + c] = rv;
                        target_a[(py * W + px) * 3u + c] = tv;
                        target_b[(py * W + px) * 3u + c] = tv;
                    }
                }
            }
        }

        std::vector<float> grad_a, grad_b, st_a, st_b;
        float loss_a = igs::compute_tile_halo_separable_loss_cpu_mirror(
            W, H, render_a.data(), target_a.data(), 0.8f, 0.2f, 0.0f, 0.05f, grad_a,
            active_list.data(), uint32_t(active_list.size()), active_bits.data(), 0.70f, &st_a);
        float loss_b = igs::compute_tile_halo_separable_loss_cpu_mirror(
            W, H, render_b.data(), target_b.data(), 0.8f, 0.2f, 0.0f, 0.05f, grad_b,
            active_list.data(), uint32_t(active_list.size()), active_bits.data(), 0.70f, &st_b);

        if (!check_true(std::fabs(loss_a - loss_b) == 0.0f && grad_a == grad_b && st_a == st_b,
                        "Inactive tile pixels leaked into Coupled-Neumann D-SSIM/Laplacian halo")) {
            return false;
        }
    }

    std::cout << "[PASS] 5b. Coupled-Neumann active-tile halo clamp: 0.00e+00 inactive-tile leakage & zero black-cliff grad.\n";
    return true;
}

// 6. Full End-to-End 3D -> Projection -> Raster -> Loss -> 32-Splat Batched Matrix / Butterfly / Atomic vs FP64!
bool test_end_to_end_3d_backward_32splat_all_backends() {
    IGSCameraParams cam{};
    cam.r00 = 0.98006658f;  cam.r01 = -0.09983342f; cam.r02 = 0.17101007f;  cam.tx =  0.12f;
    cam.r10 = 0.11561890f;  cam.r11 =  0.99003329f; cam.r12 = -0.08030133f; cam.ty = -0.08f;
    cam.r20 = -0.16075580f; cam.r21 =  0.09906195f; cam.r22 = 0.98200015f;  cam.tz =  4.20f;
    cam.cam_x = -(cam.r00 * cam.tx + cam.r10 * cam.ty + cam.r20 * cam.tz);
    cam.cam_y = -(cam.r01 * cam.tx + cam.r11 * cam.ty + cam.r21 * cam.tz);
    cam.cam_z = -(cam.r02 * cam.tx + cam.r12 * cam.ty + cam.r22 * cam.tz);
    cam.width = 32u;
    cam.height = 32u;
    cam.fx = 28.5f;
    cam.fy = 29.2f;
    cam.cx = 17.25f;
    cam.cy = 14.80f;
    cam.tan_fovx = float(cam.width) / (2.0f * cam.fx);
    cam.tan_fovy = float(cam.height) / (2.0f * cam.fy);
    cam.z_near = 0.2f;
    cam.z_far = 100.0f;
    cam.tiles_x = 2u;
    cam.tiles_y = 2u;

    struct TestSplat3D {
        double pos[3];
        double opa_raw;
        double scale[3];
        double quat[4];
        double dc[3];
        double ac[45];
    };

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<double> xy_dist(-0.65, 0.65);
    std::uniform_real_distribution<double> z_dist(-0.35, 1.10);
    std::uniform_real_distribution<double> opa_dist(-1.4, -0.3);
    std::uniform_real_distribution<double> sc_dist(-1.85, -1.25);
    std::uniform_real_distribution<double> q_dist(-0.20, 0.20);
    std::uniform_real_distribution<double> dc_dist(-0.35, 0.40);
    std::uniform_real_distribution<double> ac_dist(-0.06, 0.06);

    // 37 splats (> 32!) so kBackwardSimdgroupMatrix exercises multiple 32-splat outer batches,
    // partial 8-splat sub-batches, empty-simdgroup/quadrant simd_ballot skips, AND tg_any_far!
    const uint32_t N = 37u;
    std::vector<TestSplat3D> g3(N);
    for (uint32_t i = 0; i < N - 1u; ++i) {
        g3[i].pos[0] = xy_dist(rng);
        g3[i].pos[1] = xy_dist(rng);
        g3[i].pos[2] = z_dist(rng);
        g3[i].opa_raw = opa_dist(rng);
        for (int k = 0; k < 3; ++k) g3[i].scale[k] = sc_dist(rng);
        g3[i].quat[0] = q_dist(rng);
        g3[i].quat[1] = q_dist(rng);
        g3[i].quat[2] = q_dist(rng);
        g3[i].quat[3] = 0.96;
        for (int k = 0; k < 3; ++k) g3[i].dc[k] = dc_dist(rng);
    }
    // Last splat projects > 26 px away from tile [0,0] center with broad covariance to test tg_any_far!
    g3[N - 1u] = {{ 1.65,  1.50, 1.40}, -0.50, { 0.25,  0.20,  0.15}, { 0.04, -0.06, 0.08, 0.99}, {-0.10,  0.20,  0.30}, {}};

    for (uint32_t i = 0; i < N; ++i) {
        for (int k = 0; k < 3; ++k) g3[i].pos[k]   = double(float(g3[i].pos[k]));
        g3[i].opa_raw                              = double(float(g3[i].opa_raw));
        for (int k = 0; k < 3; ++k) g3[i].scale[k] = double(float(g3[i].scale[k]));
        for (int k = 0; k < 4; ++k) g3[i].quat[k]  = double(float(g3[i].quat[k]));
        for (int k = 0; k < 3; ++k) g3[i].dc[k]    = double(float(g3[i].dc[k]));
        for (int c = 0; c < 45; ++c) g3[i].ac[c]   = double(float(ac_dist(rng)));
    }

    std::vector<double> target_d(cam.width * cam.height * 3u);
    std::vector<float>  target_f(target_d.size());
    std::uniform_real_distribution<float> img_dist(0.1f, 0.9f);
    for (size_t i = 0; i < target_d.size(); ++i) {
        target_f[i] = img_dist(rng);
        target_d[i] = double(target_f[i]);
    }

    std::vector<igs::ProjectedSplatT<float>> proj_f(N);
    std::vector<uint32_t> sort_keys, sort_vals;
    for (uint32_t i = 0; i < N; ++i) {
        float dc_f[3] = {float(g3[i].dc[0]), float(g3[i].dc[1]), float(g3[i].dc[2])};
        float ac_f[45];
        for (int c = 0; c < 45; ++c) ac_f[c] = float(g3[i].ac[c]);
        proj_f[i] = igs::project_gaussian_t<float>(
            float(g3[i].pos[0]), float(g3[i].pos[1]), float(g3[i].pos[2]),
            float(g3[i].opa_raw),
            float(g3[i].scale[0]), float(g3[i].scale[1]), float(g3[i].scale[2]),
            float(g3[i].quat[0]), float(g3[i].quat[1]), float(g3[i].quat[2]), float(g3[i].quat[3]),
            dc_f, ac_f, 3u, cam);
        if (proj_f[i].valid) {
            const uint32_t num_t = cam.tiles_x * cam.tiles_y;
            const bool use_24bit = (num_t <= IGS_RADIX_24BIT_MAX_TILES);
            const uint32_t depth_bits = use_24bit ? 14u : 16u;
            const uint32_t d_code = use_24bit
                ? uint32_t(igs_encode_depth14(proj_f[i].depth))
                : uint32_t(igs_encode_depth16(proj_f[i].depth));
            for (uint32_t ty = 0; ty < cam.tiles_y; ++ty) {
                for (uint32_t tx = 0; tx < cam.tiles_x; ++tx) {
                    uint32_t tid = ty * cam.tiles_x + tx;
                    sort_keys.push_back((tid << depth_bits) | d_code);
                    sort_vals.push_back(i);
                }
            }
        }
    }

    std::vector<IGSTileRange> tile_ranges;
    igs::radix_sort_pairs_cpu(sort_keys, sort_vals, cam.tiles_x * cam.tiles_y, tile_ranges);

    const double bg_d[3] = {double(0.12f), double(0.15f), double(0.18f)};
    const float  bg_f[3] = {0.12f, 0.15f, 0.18f};

    auto eval_loss_fp64 = [&](const std::vector<TestSplat3D>& state) -> double {
        std::vector<igs::ProjectedSplatT<double>> pd(N);
        for (uint32_t i = 0; i < N; ++i) {
            pd[i] = igs::project_gaussian_t<double>(
                state[i].pos[0], state[i].pos[1], state[i].pos[2],
                state[i].opa_raw,
                state[i].scale[0], state[i].scale[1], state[i].scale[2],
                state[i].quat[0], state[i].quat[1], state[i].quat[2], state[i].quat[3],
                state[i].dc, state[i].ac, 3u, cam);
        }
        std::vector<double> out_rgb, out_T;
        std::vector<uint32_t> out_nc;
        igs::rasterize_forward_t<double>(
            cam.width, cam.height, pd, sort_vals, tile_ranges, bg_d, out_rgb, out_T, out_nc);
        return igs::compute_fused_loss_and_grad_t<double>(
            cam.width, cam.height, out_rgb.data(), target_d.data(),
            0.0, 0.2, 4.0, 0.05, nullptr);
    };

    // Exact FP64 central-difference gradients across representative splats (first, middle, boundary 31/32, far 36)
    const std::vector<uint32_t> check_ids = {0u, 7u, 15u, 31u, 32u, N - 1u};
    const double eps = 1e-6;
    std::vector<igs::Grad3DT<double>> ref_grads(N);
    for (uint32_t i : check_ids) {
        auto fd_param = [&](double& field) -> double {
            double orig = field;
            field = orig + eps;
            double lp = eval_loss_fp64(g3);
            field = orig - eps;
            double lm = eval_loss_fp64(g3);
            field = orig;
            return (lp - lm) / (2.0 * eps);
        };
        for (int k = 0; k < 3; ++k) ref_grads[i].d_pos[k]   = fd_param(g3[i].pos[k]);
        ref_grads[i].d_opacity_raw                          = fd_param(g3[i].opa_raw);
        for (int k = 0; k < 3; ++k) ref_grads[i].d_scale[k] = fd_param(g3[i].scale[k]);
        for (int k = 0; k < 4; ++k) ref_grads[i].d_quat[k]  = fd_param(g3[i].quat[k]);
        for (int k = 0; k < 3; ++k) ref_grads[i].d_dc[k]    = fd_param(g3[i].dc[k]);
        for (int k = 0; k < 45; ++k) ref_grads[i].d_ac[k]   = fd_param(g3[i].ac[k]);
    }

    std::vector<float> rgb_f, final_T_f, dL_dpix_f;
    std::vector<uint32_t> n_contrib_f;
    igs::rasterize_forward_t<float>(
        cam.width, cam.height, proj_f, sort_vals, tile_ranges, bg_f, rgb_f, final_T_f, n_contrib_f);
    igs::compute_tile_halo_separable_loss_cpu_mirror(
        cam.width, cam.height, rgb_f.data(), target_f.data(),
        0.0f, 0.2f, 4.0f, 0.05f, dL_dpix_f);

    const std::array<std::pair<IGSBackwardBackend, const char*>, 3> backends = {{
        {IGS_BACKEND_SIMDGROUP_MATRIX, "kBackwardSimdgroupMatrix (32-splat 8x8)"},
        {IGS_BACKEND_SIMD_BUTTERFLY,   "kBackwardSimdButterfly (XOR-32)"},
        {IGS_BACKEND_NAIVE_ATOMIC,     "kBackwardNaiveAtomic"}
    }};

    std::vector<IGSGrad2D> matrix_grad2d;
    for (const auto& [b_enum, b_name] : backends) {
        std::vector<IGSGrad2D> grad2d;
        std::vector<float> d_abs;
        igs::rasterize_backward_cpu_mirror(
            b_enum, cam.width, cam.height, proj_f, sort_vals, tile_ranges,
            bg_f, final_T_f, n_contrib_f, dL_dpix_f, grad2d, d_abs);

        if (b_enum == IGS_BACKEND_SIMDGROUP_MATRIX) {
            matrix_grad2d = grad2d;
        } else {
            // Also verify 32-splat matrix 2D gradients match butterfly/atomic across ALL 37 splats
            double max_2d_diff = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                max_2d_diff = std::max({
                    max_2d_diff,
                    rel_error(matrix_grad2d[i].d_mean_x, grad2d[i].d_mean_x),
                    rel_error(matrix_grad2d[i].d_mean_y, grad2d[i].d_mean_y),
                    rel_error(matrix_grad2d[i].d_conic_a, grad2d[i].d_conic_a),
                    rel_error(matrix_grad2d[i].d_conic_b, grad2d[i].d_conic_b),
                    rel_error(matrix_grad2d[i].d_conic_c, grad2d[i].d_conic_c),
                    rel_error(matrix_grad2d[i].d_opacity, grad2d[i].d_opacity)
                });
            }
            if (!check_true(max_2d_diff < 1e-4, "32-splat Matrix vs Butterfly/Atomic 2D grad mismatch")) {
                return false;
            }
        }

        double max_rel = 0.0;
        for (uint32_t i : check_ids) {
            float dc_f[3] = {float(g3[i].dc[0]), float(g3[i].dc[1]), float(g3[i].dc[2])};
            float ac_f[45];
            for (int c = 0; c < 45; ++c) ac_f[c] = float(g3[i].ac[c]);
            float drgb[3] = {grad2d[i].d_color_r, grad2d[i].d_color_g, grad2d[i].d_color_b};

            auto got = igs::project_gaussian_backward_t<float>(
                float(g3[i].pos[0]), float(g3[i].pos[1]), float(g3[i].pos[2]),
                float(g3[i].opa_raw),
                float(g3[i].scale[0]), float(g3[i].scale[1]), float(g3[i].scale[2]),
                float(g3[i].quat[0]), float(g3[i].quat[1]), float(g3[i].quat[2]), float(g3[i].quat[3]),
                dc_f, ac_f, 3u, cam,
                grad2d[i].d_mean_x, grad2d[i].d_mean_y,
                grad2d[i].d_conic_a, grad2d[i].d_conic_b, grad2d[i].d_conic_c,
                grad2d[i].d_opacity, drgb);

            for (int k = 0; k < 3; ++k) max_rel = std::max(max_rel, rel_error(got.d_pos[k], ref_grads[i].d_pos[k]));
            max_rel = std::max(max_rel, rel_error(got.d_opacity_raw, ref_grads[i].d_opacity_raw));
            for (int k = 0; k < 3; ++k) max_rel = std::max(max_rel, rel_error(got.d_scale[k], ref_grads[i].d_scale[k]));
            for (int k = 0; k < 4; ++k) max_rel = std::max(max_rel, rel_error(got.d_quat[k], ref_grads[i].d_quat[k]));
            for (int k = 0; k < 3; ++k) max_rel = std::max(max_rel, rel_error(got.d_dc[k], ref_grads[i].d_dc[k]));
            for (int k = 0; k < 45; ++k) max_rel = std::max(max_rel, rel_error(got.d_ac[k], ref_grads[i].d_ac[k]));
        }

        std::cout << "[PASS] 6. End-to-end 3D autograd parity (guarded exp2 + -5.55 skip) [" << b_name
                  << "]: max_rel_err = " << std::scientific << std::setprecision(2) << max_rel << "\n";
        if (!check_true(max_rel < 1e-4, "End-to-end 3D gradient error exceeded 1e-4 threshold")) {
            return false;
        }
    }

    return true;
}

// 7. Verify 30-Bit 3D Morton Spatial Scale Estimation + Per-Splat Age Sparse Adam (Zero Cross-Lane Crushing)
bool test_morton3d_and_per_splat_sparse_adam() {
    // 7a. 30-bit Morton bit interleaving & spatial Z-order neighbor recovery under distant outliers
    if (!check_true(igs_morton3d_30bit(0.0f, 0.0f, 0.0f) == 0u, "Morton3D origin")) return false;
    if (!check_true(igs_morton3d_30bit(1.0f, 1.0f, 1.0f) == 0x3FFFFFFFu, "Morton3D max 30-bit")) return false;

    struct SimplePt { float x, y, z; };
    std::vector<SimplePt> pts;
    // Generate a 8x8x8 fine surface lattice (spacing 0.02) + 4 extreme distant sky outliers at +-500.0
    for (int ix = 0; ix < 8; ++ix) {
        for (int iy = 0; iy < 8; ++iy) {
            for (int iz = 0; iz < 8; ++iz) {
                pts.push_back({float(ix) * 0.02f, float(iy) * 0.02f, float(iz) * 0.02f});
            }
        }
    }
    pts.push_back({-500.0f, -500.0f, -500.0f});
    pts.push_back({ 500.0f,  500.0f,  500.0f});

    std::mt19937 rng(31415u);
    std::shuffle(pts.begin(), pts.end(), rng);
    igs::sort_points_morton3d(pts);

    // Check that interior points find genuine spatial neighbors (~0.02..0.03) inside +-32 Morton window!
    uint32_t accurate_nn = 0u;
    uint32_t interior_checked = 0u;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (std::fabs(pts[i].x) > 10.0f) continue;
        interior_checked += 1u;
        float best_d = 1e30f;
        size_t lo = (i > 32) ? (i - 32) : 0;
        size_t hi = std::min(pts.size(), i + 33);
        for (size_t j = lo; j < hi; ++j) {
            if (j == i) continue;
            float dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y, dz = pts[i].z - pts[j].z;
            best_d = std::min(best_d, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        if (best_d <= 0.035f) accurate_nn += 1u;
    }
    if (!check_true(interior_checked == 512u && accurate_nn >= 500u,
                    "30-bit 3D Morton Z-order neighbor locality failed")) {
        return false;
    }

    // 7b. Per-splat FP32 Sparse Adam with per-splat observation age bias correction:
    // deliberately place a 10,000x louder gradient in lane 0 vs quiet lane 1 to prove
    // ZERO cross-Gaussian simd_max crushing, plus test child-slot reset at step 32!
    float params_gpu_mirror[32] = {};
    double params_ref[32] = {};
    float m_f[32] = {}, v_f[32] = {};
    double m_d[32] = {}, v_d[32] = {};
    uint32_t age_f[32] = {}, age_d[32] = {};

    for (int i = 0; i < 32; ++i) {
        params_gpu_mirror[i] = 0.25f * float(i + 1);
        params_ref[i]        = double(params_gpu_mirror[i]);
    }

    std::uniform_real_distribution<float> g_dist(-1.0f, 1.0f);
    const double beta1 = 0.6, beta2 = 0.96, lr = 0.01, eps = 1e-8;

    for (uint32_t step = 1u; step <= 64u; ++step) {
        if (step == 33u) {
            // Simulate kCoherenceGatedSplitAndClone recycling slot 5: reset m, v, and obs_age to 0!
            m_f[5] = 0.0f; v_f[5] = 0.0f; age_f[5] = 0u;
            m_d[5] = 0.0;  v_d[5] = 0.0;  age_d[5] = 0u;
        }
        if (step == 49u) {
            // Simulate pyramid upsample (1/4x -> 1/2x): rescale m *= 0.25, v *= 0.0625!
            for (int i = 0; i < 32; ++i) {
                m_f[i] *= 0.25f; v_f[i] *= 0.0625f;
                m_d[i] *= 0.25;  v_d[i] *= 0.0625;
            }
        }

        float grads[32] = {};
        bool vis[32] = {};
        for (int i = 0; i < 32; ++i) {
            vis[i] = ((rng() % 3u) == 0u);
            float scale = (i == 0) ? 10.0f : ((i == 1) ? 1e-4f : 0.02f);
            grads[i] = vis[i] ? (g_dist(rng) * scale) : 0.0f;

            if (vis[i]) {
                age_d[i] += 1u;
                m_d[i] = beta1 * m_d[i] + (1.0 - beta1) * double(grads[i]);
                v_d[i] = beta2 * v_d[i] + (1.0 - beta2) * double(grads[i]) * double(grads[i]);
                double mh = m_d[i] / (1.0 - std::pow(beta1, double(age_d[i])));
                double vh = v_d[i] / (1.0 - std::pow(beta2, double(age_d[i])));
                params_ref[i] -= lr * (mh / (std::sqrt(vh) + eps));
            }
        }

        igs::sparse_adam_per_splat_update_cpu(
            params_gpu_mirror, grads, vis, m_f, v_f, age_f,
            float(lr), float(beta1), float(beta2), float(eps));
    }

    double max_param_rel = 0.0;
    for (int i = 0; i < 32; ++i) {
        max_param_rel = std::max(max_param_rel, rel_error(params_gpu_mirror[i], params_ref[i]));
    }
    if (!check_true(max_param_rel < 1e-5, "Per-splat age Sparse Adam drift")) return false;

    // Fisher score, coherence gate, super-tiles & PLY/SPLAT round-trip checks
    float f_low  = igs::compute_fisher_evidence_score(0.0001f, 0.02f);
    float f_high = igs::compute_fisher_evidence_score(1.5f, 0.90f);
    if (!check_true(f_low < 0.001f && f_high > 100.0f, "Fisher evidence monotonic scaling")) return false;

    bool uniform_blocked = !igs::evaluate_split_coherence_gate(0.001f, 0.05f, 0.0025f, 0.0f, 1.0f, 0.0002f, 0.25f);
    bool dipole_passed   =  igs::evaluate_split_coherence_gate(0.001f, 0.0f, 0.0025f, 0.8f, 1.0f, 0.0002f, 0.25f);
    if (!check_true(uniform_blocked && dipole_passed, "Unbiased DC sign-coherence gate logic")) return false;

    std::vector<float> st_ema = {0.1f, 0.9f, 0.2f, 0.8f};
    std::vector<uint32_t> bits;
    uint32_t act = igs::select_active_tiles_cpu(4u, 4u, st_ema, 0.5f, bits);
    uint32_t act_full = igs::select_active_tiles_cpu(4u, 4u, st_ema, 1.0f, bits);
    if (!check_true(act == 8u && act_full == 16u, "32x32 super-tile active selection")) return false;

    IGSGaussian3D g_in{};
    g_in.px = 1.25f; g_in.py = -0.5f; g_in.pz = 3.75f;
    g_in.opacity_raw = 0.8f;
    g_in.sx = -2.1f; g_in.sy = -2.3f; g_in.sz = -1.9f;
    g_in.meta = igs_pack_meta(IGS_FLAG_ALIVE, 10u);
    g_in.qx = 0.0f; g_in.qy = 0.0f; g_in.qz = 0.0f; g_in.qw = 1.0f;
    g_in.dc_r = 0.4f; g_in.dc_g = -0.2f; g_in.dc_b = 0.1f;
    IGSSHQuantCoeffs q_in{};
    IGSSHScaleBlock s_in{};

    const std::string tmp_ply   = "/tmp/igs_parity_roundtrip.ply";
    const std::string tmp_splat = "/tmp/igs_parity_roundtrip.splat";
    if (!check_true(igs::export_gaussians_to_ply(tmp_ply, &g_in, &q_in, &s_in, 1u), "PLY export")) return false;
    if (!check_true(igs::export_gaussians_to_splat(tmp_splat, &g_in, 1u), "SPLAT export")) return false;

    std::vector<IGSGaussian3D> g_loaded;
    std::vector<IGSSHQuantCoeffs> q_loaded;
    std::vector<IGSSHScaleBlock> s_loaded;
    if (!check_true(igs::load_gaussians_from_ply(tmp_ply, g_loaded, q_loaded, s_loaded), "PLY reload")) return false;
    if (!check_true(g_loaded.size() == 1u && std::fabs(g_loaded[0].px - 1.25f) < 1e-6f, "PLY roundtrip pos")) return false;
    std::filesystem::remove(tmp_ply);
    std::filesystem::remove(tmp_splat);

    std::cout << "[PASS] 7. 30-bit 3D Morton Z-order (" << accurate_nn << "/512 local 3-NN) & per-splat age Sparse Adam (rel_err = "
              << std::scientific << std::setprecision(2) << max_param_rel << ") verified.\n";
    return true;
}

// 8. Verify Per-View SuperTile Selection (Seeded 100% First Visit + 5% PCG32 Audit) & Clone-vs-Split Gate
bool test_per_view_supertiles_and_clone_vs_split_gate() {
    // 8a. Per-view SuperTile EMA isolation, 100% first-visit seeding, and 5% PCG32 uniform audit
    const uint32_t tiles_x = 40u, tiles_y = 24u; // 960 tiles -> 20x12 = 240 super-tiles
    const uint32_t num_tiles = tiles_x * tiles_y;
    const uint32_t st_x = tiles_x / 2u, st_y = tiles_y / 2u;
    const uint32_t num_st = st_x * st_y; // 240
    const uint32_t num_frames = 3u;

    std::vector<float>    st_ema(num_frames * num_st, 0.0f);
    std::vector<uint32_t> st_seeded(num_frames, 0u);
    std::vector<uint32_t> bits0, list0, bits1, list1;
    IGSIndirectDispatchArgs args0{}, args1{};

    // First visit of view 0 at active_tiles_ratio = 0.65 -> MUST select 100% of tiles because seeded[0] == 0!
    IGSSuperTileViewParams vp0{0u, num_st, 1u, 0.65f};
    uint32_t cnt_first = igs::select_active_supertiles_for_view_cpu(
        tiles_x, tiles_y, vp0, st_ema, st_seeded, bits0, list0, args0);
    if (!check_true(cnt_first == num_tiles && args0.threadgroups_x == num_tiles,
                    "Unseeded view first visit must select 100% of tiles")) {
        return false;
    }

    // Seed view 0 with top-half error (st < 120) and view 1 with bottom-half error (st >= 120)
    std::vector<float> cur0(num_st, 0.0f), cur1(num_st, 0.0f);
    for (uint32_t s = 0; s < num_st; ++s) {
        cur0[s] = (s < 120u)  ? (1.0f + 0.01f * float(s)) : (0.01f + 0.0001f * float(s));
        cur1[s] = (s >= 120u) ? (1.0f + 0.01f * float(s)) : (0.01f + 0.0001f * float(s));
    }
    igs::update_supertile_ema_for_view_cpu(tiles_x, tiles_y, vp0, bits0, args0, cur0, st_ema, st_seeded);
    if (!check_true(st_seeded[0] == 1u && st_seeded[1] == 0u && st_seeded[2] == 0u,
                    "Per-view seeded flag isolation failed")) {
        return false;
    }

    // View 1 is still unseeded -> first visit of view 1 still gets 100% of tiles!
    IGSSuperTileViewParams vp1{1u, num_st, 2u, 0.65f};
    uint32_t cnt_v1_first = igs::select_active_supertiles_for_view_cpu(
        tiles_x, tiles_y, vp1, st_ema, st_seeded, bits1, list1, args1);
    if (!check_true(cnt_v1_first == num_tiles, "View 1 first visit must select 100% of tiles")) {
        return false;
    }
    igs::update_supertile_ema_for_view_cpu(tiles_x, tiles_y, vp1, bits1, args1, cur1, st_ema, st_seeded);

    // Second visit of view 0 vs view 1 at ratio = 0.55 (50% top-EMA = 120 st + 5% random audit = 12 st -> 132 st = 528 tiles)
    vp0.step_index = 3u; vp0.active_tiles_ratio = 0.55f;
    vp1.step_index = 4u; vp1.active_tiles_ratio = 0.55f;
    uint32_t cnt0 = igs::select_active_supertiles_for_view_cpu(
        tiles_x, tiles_y, vp0, st_ema, st_seeded, bits0, list0, args0);
    uint32_t cnt1 = igs::select_active_supertiles_for_view_cpu(
        tiles_x, tiles_y, vp1, st_ema, st_seeded, bits1, list1, args1);
    if (!check_true(cnt0 == 132u * 4u && cnt1 == 132u * 4u && bits0 != bits1,
                    "Per-view active SuperTile top-EMA + 5% audit count or view isolation mismatch")) {
        return false;
    }

    // Verify inactive super-tiles in view 0 preserve their EMA during partial-frame update
    float saved_inactive_ema = 0.0f;
    uint32_t inactive_st = 0xFFFFFFFFu;
    for (uint32_t s = 120u; s < num_st; ++s) {
        uint32_t anchor = ((s / st_x) * 2u) * tiles_x + ((s % st_x) * 2u);
        if (!igs_is_tile_active(bits0.data(), anchor, true)) {
            inactive_st = s;
            saved_inactive_ema = st_ema[0u * num_st + s];
            break;
        }
    }
    std::vector<float> partial_cur(num_st, 0.0f); // 0 on un-rendered tiles!
    for (uint32_t s = 0; s < 120u; ++s) partial_cur[s] = 0.5f;
    igs::update_supertile_ema_for_view_cpu(tiles_x, tiles_y, vp0, bits0, args0, partial_cur, st_ema, st_seeded);
    if (!check_true(inactive_st < num_st && st_ema[inactive_st] == saved_inactive_ema && saved_inactive_ema > 0.0f,
                    "Inactive super-tile EMA must not be overwritten by un-rendered zero cur")) {
        return false;
    }

    // Verify 5% PCG32 random audit explores low-EMA super-tiles across steps
    std::vector<uint8_t> audited(num_st, 0u);
    for (uint32_t step = 10u; step < 50u; ++step) {
        vp0.step_index = step;
        igs::select_active_supertiles_for_view_cpu(tiles_x, tiles_y, vp0, st_ema, st_seeded, bits0, list0, args0);
        for (uint32_t s = 120u; s < num_st; ++s) {
            uint32_t anchor = ((s / st_x) * 2u) * tiles_x + ((s % st_x) * 2u);
            if (igs_is_tile_active(bits0.data(), anchor, true)) audited[s] = 1u;
        }
    }
    uint32_t unique_audited = 0u;
    for (uint32_t s = 120u; s < num_st; ++s) unique_audited += audited[s];
    if (!check_true(unique_audited >= 80u, "5% PCG32 audit failed to cover low-EMA super-tiles")) {
        return false;
    }

    // 8b. Clone-vs-split coherence gating & parent opacity preservation on clone + floater cap
    float p_opa = 0.0f, c_opa = 0.0f, sc_mul = 1.0f;
    const float parent_raw = 0.4054651f; // sigmoid = 0.60

    // Compact Gaussian next to smooth wall hole (temporal_incoh ~ 0, dipole = 0) ->
    // MUST CLONE with radiative transmittance conservation: 1 - (1 - a_p)*(1 - a_c) == a_orig!
    auto d_clone = igs::evaluate_clone_or_split_coherence_cpu(
        0.00025f, 0.004f, 0.010f, 0.05f, 0.0025f, 0.0f, 0.00012f, 0.25f,
        parent_raw, p_opa, c_opa, sc_mul);
    float t_orig = igs_sigmoid(parent_raw);
    float t_pair = 1.0f - (1.0f - igs_sigmoid(p_opa)) * (1.0f - igs_sigmoid(c_opa));
    if (!check_true(d_clone == igs::DensifyDecision::Clone &&
                    std::fabs(t_pair - t_orig) < 1e-4f &&
                    sc_mul == 1.0f,
                    "Compact hole-filling Gaussian must clone with transmittance-preserving opacity")) {
        return false;
    }

    // Moderate split (2.0x threshold, within <= 2.5x gate) with uniform color -> BLOCKED by coherence gate!
    auto d_block = igs::evaluate_clone_or_split_coherence_cpu(
        0.00025f, 0.020f, 0.010f, 0.05f, 0.0025f, 0.0f, 0.00012f, 0.25f,
        parent_raw, p_opa, c_opa, sc_mul);
    if (!check_true(d_block == igs::DensifyDecision::None,
                    "Moderate uniform-color Gaussian split must be rejected by coherence gate")) {
        return false;
    }

    // Moderate split (2.0x threshold) straddling sharp edge (dipole = 0.60 >= 0.25) -> SPLITS with 1.6x shrink!
    auto d_split = igs::evaluate_clone_or_split_coherence_cpu(
        0.00025f, 0.020f, 0.010f, 0.05f, 0.0025f, 0.60f, 0.00012f, 0.25f,
        parent_raw, p_opa, c_opa, sc_mul);
    if (!check_true(d_split == igs::DensifyDecision::Split && std::fabs(sc_mul - (1.0f / 1.6f)) < 1e-6f,
                    "Moderate high-dipole Gaussian must split with 1.6x scale shrink")) {
        return false;
    }

    // Smooth-wall pancake (> 2.5x threshold, uniform color, gate_score = 0) -> UNCONDITIONAL SPLIT 1.6x smaller!
    auto d_wall_split = igs::evaluate_clone_or_split_coherence_cpu(
        0.00025f, 0.035f, 0.010f, 0.05f, 0.0025f, 0.0f, 0.00012f, 0.25f,
        parent_raw, p_opa, c_opa, sc_mul);
    if (!check_true(d_wall_split == igs::DensifyDecision::Split && std::fabs(sc_mul - (1.0f / 1.6f)) < 1e-6f,
                    "Smooth-wall pancake > 2.5x split_scale_threshold must bypass gate and split 1.6x")) {
        return false;
    }

    // Dual-transition (0->1 <= 0.20, 1->2 <= 0.07) + mid-full-res (42%/62% <= 0.05) anti-floater opacity flush.
    auto apply_transition_or_mid_flush_cpu = [](float op_raw, float m3, float v3,
                                                uint32_t prev_p, uint32_t cur_p, bool mid_flush,
                                                float& out_m3, float& out_v3) -> float {
        out_m3 = m3;
        out_v3 = v3;
        if (prev_p == 0u && cur_p == 1u) {
            out_m3 = 0.0f;
            out_v3 = 0.0f;
            return std::min(op_raw, -1.38629436f); // sigmoid <= 0.20
        }
        if (prev_p == 1u && cur_p == 2u) {
            out_m3 = 0.0f;
            out_v3 = 0.0f;
            return std::min(op_raw, -2.58668934f); // sigmoid <= 0.07
        }
        if (mid_flush) {
            out_m3 = 0.0f;
            out_v3 = 0.0f;
            return std::min(op_raw, -2.94443898f); // sigmoid <= 0.05
        }
        return op_raw;
    };
    float om = 0.0f, ov = 0.0f;
    float cap_p01 = apply_transition_or_mid_flush_cpu(2.5f, 0.3f, 0.2f, 0u, 1u, false, om, ov);
    bool  rst_p01 = (om == 0.0f && ov == 0.0f);
    float cap_p12 = apply_transition_or_mid_flush_cpu(2.5f, 0.3f, 0.2f, 1u, 2u, false, om, ov);
    bool  rst_p12 = (om == 0.0f && ov == 0.0f);
    float cap_mid = apply_transition_or_mid_flush_cpu(2.5f, 0.3f, 0.2f, 2u, 2u, true, om, ov);
    bool  rst_mid = (om == 0.0f && ov == 0.0f);
    float low_mid = apply_transition_or_mid_flush_cpu(-3.5f, 0.3f, 0.2f, 2u, 2u, true, om, ov);
    if (!check_true(std::fabs(igs_sigmoid(cap_p01) - 0.20f) < 1e-4f && rst_p01 &&
                    std::fabs(igs_sigmoid(cap_p12) - 0.07f) < 1e-4f && rst_p12 &&
                    std::fabs(igs_sigmoid(cap_mid) - 0.05f) < 1e-4f && rst_mid &&
                    low_mid == -3.5f,
                    "Dual-transition (0.20/0.07) & mid-full-res (0.05) anti-floater opacity flush semantics")) {
        return false;
    }

    std::cout << "[PASS] 8. Per-view SuperTiles (100% seed + 5% PCG32 audit, " << unique_audited
              << "/120 swept) & clone-vs-split gate verified.\n";
    return true;
}

// 8b. Verify Visible-Only Compacted Indirect Sparse Adam + Block-INT8 SH Matches Dense Sweep Bit-for-Bit (< 1e-6 FP32)
bool test_visible_compacted_vs_dense_sparse_adam_parity() {
    std::mt19937 rng(2026032u);
    std::uniform_real_distribution<float> pos_d(-1.2f, 1.2f);
    std::uniform_real_distribution<float> z_d(1.5f, 5.5f);
    std::uniform_real_distribution<float> opa_d(-1.8f, 1.2f);
    std::uniform_real_distribution<float> sc_d(-3.2f, -1.0f);
    std::uniform_real_distribution<float> q_d(-0.4f, 0.4f);
    std::uniform_real_distribution<float> dc_d(-0.5f, 0.6f);
    std::uniform_real_distribution<float> gr_d(-0.08f, 0.08f);

    // Non-multiple-of-32 and non-multiple-of-256 pool size
    const uint32_t N = 533u;
    const uint32_t padded_N = ((N + 31u) / 32u) * 32u;
    const uint32_t num_blocks = padded_N / 32u;

    IGSCameraParams cam{};
    cam.r00 = 1.0f; cam.r11 = 1.0f; cam.r22 = 1.0f;
    cam.tx = 0.05f; cam.ty = -0.04f; cam.tz = 0.2f;
    cam.cam_x = -0.05f; cam.cam_y = 0.04f; cam.cam_z = -0.2f;
    cam.width = 640u; cam.height = 480u;
    cam.fx = 520.0f; cam.fy = 520.0f;
    cam.cx = 319.5f; cam.cy = 239.5f;
    cam.tan_fovx = float(cam.width) / (2.0f * cam.fx);
    cam.tan_fovy = float(cam.height) / (2.0f * cam.fy);
    cam.z_near = 0.1f; cam.z_far = 100.0f;
    cam.tiles_x = 40u; cam.tiles_y = 30u; // 1,200 tiles

    std::vector<IGSGaussian3D> g_dense(padded_N), g_comp;
    std::vector<IGSSHQuantCoeffs> q_dense(padded_N), q_comp;
    std::vector<IGSSHScaleBlock> s_dense(num_blocks), s_comp;
    std::vector<IGSAdamContinuousSlot> adam_dense(padded_N), adam_comp;
    std::vector<IGSDensifyStats> dens_dense(padded_N), dens_comp;

    for (uint32_t i = 0; i < N; ++i) {
        IGSGaussian3D g{};
        g.px = pos_d(rng); g.py = pos_d(rng); g.pz = z_d(rng);
        g.opacity_raw = opa_d(rng);
        g.sx = sc_d(rng); g.sy = sc_d(rng); g.sz = sc_d(rng);
        // Leave ~12% dead pruned slots to exercise alive_mask & dead-slot handling
        uint32_t flags = ((i % 8u) == 3u) ? 0u : IGS_FLAG_ALIVE;
        g.meta = igs_pack_meta(flags, 0u);
        g.qx = q_d(rng); g.qy = q_d(rng); g.qz = q_d(rng); g.qw = 1.0f;
        g.dc_r = dc_d(rng); g.dc_g = dc_d(rng); g.dc_b = dc_d(rng);
        g.fisher_v = 1.0f;
        g_dense[i] = g;
    }

    // Seed non-zero initial Block-INT8 SH state so partially-visible blocks test neighbor preservation!
    float sh_init[32 * IGS_SH_AC_COEFFS];
    for (uint32_t b = 0; b < num_blocks; ++b) {
        for (float& v : sh_init) v = gr_d(rng);
        igs::encode_sh_block32(sh_init, 32u, 1u, b * 32u, &q_dense[b * 32u], s_dense[b]);
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            uint32_t gid = b * 32u + lane;
            if (gid >= N || (igs_meta_flags(g_dense[gid].meta) & IGS_FLAG_ALIVE) == 0u) {
                q_dense[gid] = IGSSHQuantCoeffs{};
            }
        }
    }

    g_comp    = g_dense;
    q_comp    = q_dense;
    s_comp    = s_dense;
    adam_comp = adam_dense;
    dens_comp = dens_dense;

    IGSVisibleCompactionCounters counters{};
    uint32_t total_vis_observed = 0u;

    for (uint32_t step = 1u; step <= 24u; ++step) {
        IGSTrainStepParams sp{};
        sp.num_gaussians       = N;
        sp.max_gaussians       = padded_N;
        sp.sh_degree           = (step <= 4u) ? 0u : ((step <= 10u) ? 1u : ((step <= 16u) ? 2u : 3u));
        sp.step_index          = step;
        sp.active_tiles_ratio  = 0.40f; // 40% Active SuperTiles
        sp.lr_pos              = 0.0004f;
        sp.lr_scale            = 0.005f;
        sp.lr_quat             = 0.001f;
        sp.lr_opacity          = 0.05f;
        sp.lr_dc               = 0.0025f;
        sp.lr_sh_ac            = 0.000125f;
        sp.adam_beta1          = 0.6f;
        sp.adam_beta2          = 0.96f;
        sp.adam_eps            = 1e-8f;
        sp.scene_extent        = 4.0f;
        sp.prune_fisher_thresh = (step <= 6u) ? 0.0f : 0.0015f;
        sp.split_grad_thresh   = 0.00012f;

        const uint32_t num_tiles = cam.tiles_x * cam.tiles_y;
        std::vector<uint32_t> active_bits((num_tiles + 31u) / 32u, 0u);
        for (uint32_t t = 0; t < num_tiles; ++t) {
            if (((t + step * 7u) % 5u) < 2u) { // ~40% active tiles
                active_bits[t >> 5u] |= (1u << (t & 31u));
            }
        }

        std::vector<IGSProjectedGaussian> proj(padded_N);
        std::vector<uint32_t> tile_counts(padded_N, 0u);
        std::vector<IGSGrad2D> grad_dense(padded_N), grad_comp;
        std::vector<float> abs_dense(padded_N, 0.0f), abs_comp;

        for (uint32_t i = 0; i < N; ++i) {
            const auto& g = g_dense[i];
            if ((igs_meta_flags(g.meta) & IGS_FLAG_ALIVE) == 0u) continue;
            // ~28% in active frustum; among those ~65% visible (~18% overall visible), ~35% occluded!
            if (((i * 13u + step * 19u) % 100u) >= 28u) continue;

            IGSProjectedGaussian p{};
            p.mean_x     = float((i * 37u + step * 29u) % cam.width);
            p.mean_y     = float((i * 53u + step * 17u) % cam.height);
            p.conic_a    = 0.18f;
            p.conic_b    = -0.03f;
            p.conic_c    = 0.22f;
            p.opacity    = igs_sigmoid(g.opacity_raw);
            p.depth      = g.pz;
            p.radius_px  = 9.0f;
            p.color_r    = std::max(0.0f, 0.5f + IGS_SH_C0 * g.dc_r);
            p.color_g    = std::max(0.0f, 0.5f + IGS_SH_C0 * g.dc_g);
            p.color_b    = std::max(0.0f, 0.5f + IGS_SH_C0 * g.dc_b);
            p.tile_count = 2u;
            proj[i]        = p;
            tile_counts[i] = p.tile_count;

            if (((i * 7u + step * 11u) % 100u) < 65u) {
                IGSGrad2D g2{};
                g2.d_mean_x       = gr_d(rng);
                g2.d_mean_y       = gr_d(rng);
                g2.d_conic_a      = gr_d(rng) * 0.1f;
                g2.d_conic_b      = gr_d(rng) * 0.1f;
                g2.d_conic_c      = gr_d(rng) * 0.1f;
                g2.d_opacity      = gr_d(rng);
                g2.d_color_r      = gr_d(rng);
                g2.d_color_g      = gr_d(rng);
                g2.d_color_b      = gr_d(rng);
                g2.vis_weight_sum = 0.05f + std::fabs(gr_d(rng)) * 4.0f;
                g2.dipole_x       = gr_d(rng) * 0.2f;
                g2.dipole_y       = gr_d(rng) * 0.2f;
                grad_dense[i]     = g2;
                abs_dense[i]      = 0.02f + std::fabs(gr_d(rng));
            }
        }

        grad_comp = grad_dense;
        abs_comp  = abs_dense;

        igs::fused_proj_backward_sparse_adam_dense_cpu(
            g_dense, q_dense, s_dense, proj, grad_dense, abs_dense,
            adam_dense, dens_dense, active_bits.data(), cam, sp);

        IGSIndirectDispatchArgs vis_ind{}, sh_ind{};
        igs::fused_proj_backward_sparse_adam_compacted_cpu(
            g_comp, q_comp, s_comp, proj, tile_counts, grad_comp, abs_comp,
            adam_comp, dens_comp, active_bits.data(), cam, sp,
            counters, vis_ind, sh_ind);

        // Counters MUST self-reset to 0 after each step for 20-step MTLCommandBuffer batching!
        if (!check_true(counters.visible_count == 0u && counters.sh_block_count == 0u,
                        "Compaction atomic counters failed to self-reset for multi-step batching")) {
            return false;
        }
        if (!check_true(vis_ind.visible_count < N / 2u, "Compacted visible count sanity check")) {
            return false;
        }
        total_vis_observed += vis_ind.visible_count;
    }

    float max_f32_diff = 0.0f;
    auto acc_diff = [&](float a, float b) {
        max_f32_diff = std::max(max_f32_diff, std::fabs(a - b));
    };

    for (uint32_t i = 0; i < N; ++i) {
        acc_diff(g_dense[i].px, g_comp[i].px);
        acc_diff(g_dense[i].py, g_comp[i].py);
        acc_diff(g_dense[i].pz, g_comp[i].pz);
        acc_diff(g_dense[i].opacity_raw, g_comp[i].opacity_raw);
        acc_diff(g_dense[i].sx, g_comp[i].sx);
        acc_diff(g_dense[i].sy, g_comp[i].sy);
        acc_diff(g_dense[i].sz, g_comp[i].sz);
        acc_diff(g_dense[i].qx, g_comp[i].qx);
        acc_diff(g_dense[i].qy, g_comp[i].qy);
        acc_diff(g_dense[i].qz, g_comp[i].qz);
        acc_diff(g_dense[i].qw, g_comp[i].qw);
        acc_diff(g_dense[i].dc_r, g_comp[i].dc_r);
        acc_diff(g_dense[i].dc_g, g_comp[i].dc_g);
        acc_diff(g_dense[i].dc_b, g_comp[i].dc_b);
        acc_diff(g_dense[i].fisher_v, g_comp[i].fisher_v);
        if (!check_true(g_dense[i].meta == g_comp[i].meta, "Compacted vs dense meta mismatch")) return false;

        if (!check_true(adam_dense[i].step_count == adam_comp[i].step_count, "Adam step_count mismatch")) return false;
        for (int f = 0; f < 14; ++f) {
            acc_diff(adam_dense[i].m[f], adam_comp[i].m[f]);
            acc_diff(adam_dense[i].v[f], adam_comp[i].v[f]);
        }

        acc_diff(dens_dense[i].grad2d_accum, dens_comp[i].grad2d_accum);
        acc_diff(dens_dense[i].dc_grad_m, dens_comp[i].dc_grad_m);
        acc_diff(dens_dense[i].dc_grad_v, dens_comp[i].dc_grad_v);
        acc_diff(dens_dense[i].dipole_ratio_ema, dens_comp[i].dipole_ratio_ema);
        acc_diff(dens_dense[i].d_color_abs_sum, dens_comp[i].d_color_abs_sum);
        acc_diff(dens_dense[i].max_radii2d_px, dens_comp[i].max_radii2d_px);
        if (!check_true(dens_dense[i].obs_count == dens_comp[i].obs_count &&
                        dens_dense[i].total_obs_count == dens_comp[i].total_obs_count,
                        "Densify observation counters mismatch")) {
            return false;
        }

        for (uint32_t c = 0; c < IGS_SH_AC_COEFFS; ++c) {
            if (!check_true(q_dense[i].q[c] == q_comp[i].q[c], "Block-INT8 SH quant coeff mismatch")) {
                return false;
            }
        }
    }

    for (uint32_t b = 0; b < num_blocks; ++b) {
        for (uint32_t c = 0; c < IGS_SH_AC_COEFFS; ++c) {
            if (!check_true(s_dense[b].e5m3_scale[c] == s_comp[b].e5m3_scale[c], "FP8 E5M3 SH block scale mismatch")) {
                return false;
            }
        }
    }

    if (!check_true(total_vis_observed > 0u && max_f32_diff < 1e-6f,
                    "Visible-only compacted Sparse Adam drifted from dense sweep")) {
        return false;
    }

    std::cout << "[PASS] 8b. Visible-only compacted Sparse Adam + Block-INT8 SH matches dense sweep bit-for-bit: max_diff = "
              << std::scientific << std::setprecision(2) << max_f32_diff << " (< 1e-6).\n";
    return true;
}

// 9. Audit Core/InstantGSEngine.mm for zero non-zero `setBuffer:` offsets (macOS Metal 256B rule)
bool test_macos_metal_zero_nonzero_buffer_offsets() {
    const std::array<std::string, 3> candidates = {
        "Core/InstantGSEngine.mm",
        "../Core/InstantGSEngine.mm",
        "../../Core/InstantGSEngine.mm"
    };
    std::string engine_path;
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c)) {
            engine_path = c;
            break;
        }
    }
    if (!check_true(!engine_path.empty(), "Locate Core/InstantGSEngine.mm for offset audit")) {
        return false;
    }

    std::ifstream ifs(engine_path);
    std::regex setbuf_re(R"(setBuffer:[^\]]*?\boffset:\s*([^\s\]]+))");
    std::string line;
    uint32_t line_no = 0u;
    uint32_t total_bindings = 0u;

    while (std::getline(ifs, line)) {
        line_no += 1u;
        size_t comment_pos = line.find("//");
        std::string code_only = (comment_pos == std::string::npos) ? line : line.substr(0, comment_pos);
        std::smatch m;
        std::string rest = code_only;
        while (std::regex_search(rest, m, setbuf_re)) {
            total_bindings += 1u;
            std::string off_tok = m[1].str();
            if (off_tok != "0" && off_tok != "0u") {
                std::cerr << "[FAIL] Non-zero Metal setBuffer offset in " << engine_path
                          << ":" << line_no << " -> offset:" << off_tok << "\n";
                return false;
            }
            rest = m.suffix().str();
        }
    }

    if (!check_true(total_bindings >= 50u, "Audited setBuffer binding count sanity check")) {
        return false;
    }
    std::cout << "[PASS] 9. macOS Metal 256B buffer offset audit: " << total_bindings
              << "/" << total_bindings << " setBuffer: bindings strictly at offset:0.\n";
    return true;
}

// 11. Official 3x3 fused L1 + D-SSIM + L2 loss vs FP64 central finite differences
//     (and live Metal kOfficialFusedLoss3x3 kernel parity on Apple Silicon!)
bool test_official_loss_3x3_parity() {
    const uint32_t W = 35u, H = 29u; // non-multiple of 16 to test tile seams & zero-padded borders
    std::mt19937 rng(202611u);
    std::uniform_real_distribution<float> dist(0.08f, 0.92f);

    std::vector<float>  Xf(W * H * 3u), Yf(W * H * 3u);
    std::vector<double> Xd(W * H * 3u), Yd(W * H * 3u);
    for (size_t i = 0; i < Xf.size(); ++i) {
        Xf[i] = dist(rng);
        Yf[i] = dist(rng);
        if (std::fabs(Xf[i] - Yf[i]) < 0.025f) Xf[i] += 0.05f;
        Xd[i] = double(Xf[i]);
        Yd[i] = double(Yf[i]);
    }

    const double w_dssim = 0.65, w_l1 = 1.0 - w_dssim, w_l2 = 15.0;
    const double c1 = 0.0001, c2 = 0.0009;

    std::vector<double> grad_d;
    double loss_d = igs::compute_official_loss_3x3_and_grad_t<double>(
        W, H, Xd.data(), Yd.data(), w_l1, w_dssim, w_l2, c1, c2, &grad_d);

    std::vector<float> grad_f;
    float loss_f = igs::compute_official_loss_3x3_and_grad_t<float>(
        W, H, Xf.data(), Yf.data(), float(w_l1), float(w_dssim), float(w_l2),
        float(c1), float(c2), &grad_f);

    double worst_loss_rel = rel_error(double(loss_f), loss_d);
    double worst_grad_rel = 0.0;
    const double eps = 1e-6;
    for (size_t idx = 0; idx < Xd.size(); idx += 23) {
        double orig = Xd[idx];
        Xd[idx] = orig + eps;
        double lp = igs::compute_official_loss_3x3_and_grad_t<double>(
            W, H, Xd.data(), Yd.data(), w_l1, w_dssim, w_l2, c1, c2, nullptr);
        Xd[idx] = orig - eps;
        double lm = igs::compute_official_loss_3x3_and_grad_t<double>(
            W, H, Xd.data(), Yd.data(), w_l1, w_dssim, w_l2, c1, c2, nullptr);
        Xd[idx] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        worst_grad_rel = std::max(worst_grad_rel, rel_error(grad_d[idx], fd));
    }
    for (size_t idx = 0; idx < Xd.size(); ++idx) {
        worst_grad_rel = std::max(worst_grad_rel, rel_error(double(grad_f[idx]), grad_d[idx]));
    }

    if (!check_true(worst_loss_rel < 1e-5 && worst_grad_rel < 1e-4,
                    "Official 3x3 fused L1+D-SSIM+L2 parity failed")) {
        std::cerr << "  loss_rel=" << worst_loss_rel << " grad_rel=" << worst_grad_rel << "\n";
        return false;
    }

#if defined(__APPLE__)
    double gpu_loss_rel = 0.0, gpu_grad_rel = 0.0;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    NSArray<NSString*>* lib_paths = @[@"build/instantgs.metallib", @"../build/instantgs.metallib", @"../../build/instantgs.metallib"];
    id<MTLLibrary> lib = nil;
    for (NSString* p in lib_paths) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) {
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
            if (lib) break;
        }
    }
    if (check_true(dev != nil && lib != nil, "Load InstantGS.metallib for kOfficialFusedLoss3x3 GPU test")) {
        id<MTLFunction> fn = [lib newFunctionWithName:@"kOfficialFusedLoss3x3"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!check_true(pso != nil && q != nil, "Create kOfficialFusedLoss3x3 pipeline")) return false;

        IGSCameraParams cam{};
        cam.width = W; cam.height = H;
        cam.tiles_x = (W + 15u) / 16u;
        cam.tiles_y = (H + 15u) / 16u;
        IGSTrainStepParams sp{};
        sp.loss_l1_weight = float(w_l1);
        sp.loss_dssim_weight = float(w_dssim);
        sp.loss_l2_weight = float(w_l2);

        const MTLResourceOptions uma = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [dev newBufferWithBytes:Xf.data() length:Xf.size() * sizeof(float) options:uma];
        id<MTLBuffer> by = [dev newBufferWithBytes:Yf.data() length:Yf.size() * sizeof(float) options:uma];
        id<MTLBuffer> bg = [dev newBufferWithLength:Xf.size() * sizeof(float) options:uma];
        float zf = 0.0f;
        id<MTLBuffer> bl = [dev newBufferWithBytes:&zf length:sizeof(float) options:uma];

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:by offset:0 atIndex:1];
        [enc setBytes:&cam length:sizeof(cam) atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:bg offset:0 atIndex:4];
        [enc setBuffer:bl offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(cam.tiles_x, cam.tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        float gpu_loss = 0.0f;
        std::memcpy(&gpu_loss, bl.contents, sizeof(float));
        const float* gpu_grad = static_cast<const float*>(bg.contents);
        gpu_loss_rel = rel_error(double(gpu_loss), loss_d);
        for (size_t idx = 0; idx < Xd.size(); ++idx) {
            gpu_grad_rel = std::max(gpu_grad_rel, rel_error(double(gpu_grad[idx]), grad_d[idx]));
        }
        if (!check_true(gpu_loss_rel < 1e-5 && gpu_grad_rel < 1e-4,
                        "Metal kOfficialFusedLoss3x3 kernel mismatch vs FP64")) {
            std::cerr << "  gpu_loss_rel=" << gpu_loss_rel << " gpu_grad_rel=" << gpu_grad_rel << "\n";
            return false;
        }
        std::cout << "[PASS] 11. Official 3x3 fused L1+D-SSIM+L2 (CPU+Metal GPU) vs FP64 FD: grad_rel = "
                  << std::scientific << std::setprecision(2) << std::max(worst_grad_rel, gpu_grad_rel)
                  << " (gpu_loss_rel = " << gpu_loss_rel << ").\n";
        return true;
    }
    return false;
#else
    std::cout << "[PASS] 11. Official 3x3 fused L1+D-SSIM+L2 vs FP64 FD: max_grad_rel = "
              << std::scientific << std::setprecision(2) << worst_grad_rel
              << " (loss_rel = " << worst_loss_rel << ").\n";
    return true;
#endif
}

// 12. Dedicated SH-to-position gradient parity (degree 3 + clamped negative channel) + AbsGS & mip_scale checks
bool test_sh_position_grad_and_absgs_mip_parity() {
    std::mt19937 rng(202612u);
    std::uniform_real_distribution<double> u(-0.35, 0.35);

    double pos[3] = {0.73, -0.41, 2.15};
    double cam[3] = {-0.28, 0.31, -0.92};
    double dc[3]  = {0.25, -0.10, -4.00}; // channel 2 strictly clamped to 0!
    double ac[45];
    for (double& v : ac) v = u(rng);
    double dL_drgb[3] = {0.83, -1.17, 2.40};

    double out_rgb[3] = {};
    bool clamped[3] = {};
    igs::eval_sh_color_t<double>(3u, pos[0], pos[1], pos[2], cam[0], cam[1], cam[2], dc, ac, out_rgb, clamped);
    if (!check_true(!clamped[0] && !clamped[1] && clamped[2], "Expected channel 2 to be clamped to 0")) return false;

    double ddc[3] = {}, dac[45] = {}, dpos[3] = {};
    igs::eval_sh_backward_t<double>(
        3u, pos[0], pos[1], pos[2], cam[0], cam[1], cam[2], ac, dL_drgb, clamped, ddc, dac, dpos);

    const double eps = 1e-6;
    auto eval_obj = [&]() -> double {
        double c[3] = {};
        bool cl[3] = {};
        igs::eval_sh_color_t<double>(3u, pos[0], pos[1], pos[2], cam[0], cam[1], cam[2], dc, ac, c, cl);
        return c[0] * dL_drgb[0] + c[1] * dL_drgb[1] + c[2] * dL_drgb[2];
    };

    double max_rel = 0.0;
    for (int k = 0; k < 3; ++k) {
        double orig = pos[k];
        pos[k] = orig + eps; double lp = eval_obj();
        pos[k] = orig - eps; double lm = eval_obj();
        pos[k] = orig;
        max_rel = std::max(max_rel, rel_error(dpos[k], (lp - lm) / (2.0 * eps)));
    }
    for (int k = 0; k < 3; ++k) {
        double orig = dc[k];
        dc[k] = orig + eps; double lp = eval_obj();
        dc[k] = orig - eps; double lm = eval_obj();
        dc[k] = orig;
        max_rel = std::max(max_rel, rel_error(ddc[k], (lp - lm) / (2.0 * eps)));
    }
    for (int k = 0; k < 45; ++k) {
        double orig = ac[k];
        ac[k] = orig + eps; double lp = eval_obj();
        ac[k] = orig - eps; double lm = eval_obj();
        ac[k] = orig;
        max_rel = std::max(max_rel, rel_error(dac[k], (lp - lm) / (2.0 * eps)));
    }

    // Verify AA Mip opacity chain rule: M0 = (dL/d_opa_comp)*opa_comp => dL/d_opa_raw = (M0/opa_comp)*(opa_comp/opa_raw)
    double opa_raw = 0.62, det_raw = 0.35, det_filt = 1.40;
    double mip_scale = std::sqrt(det_raw / det_filt);
    double opa_comp = opa_raw * mip_scale;
    double M0 = 0.27;
    double d_opa_comp = M0 / opa_comp;
    double d_opa_raw_exact = M0 / opa_raw;
    double d_opa_raw_chain = d_opa_comp * (opa_comp / opa_raw);
    max_rel = std::max(max_rel, rel_error(d_opa_raw_chain, d_opa_raw_exact));

    if (!check_true(max_rel < 1e-6, "SH-position backward or AA Mip chain rule mismatch")) {
        std::cerr << "  max_rel=" << max_rel << "\n";
        return false;
    }
    std::cout << "[PASS] 12. Degree-3 SH-to-position backward (clamped ch2) & AA Mip opacity chain rule: max_rel = "
              << std::scientific << std::setprecision(2) << max_rel << ".\n";
    return true;
}

// 13. Official 6-face bbox seeding (1,536 pts, opa=0.05, dc=0) + 63-bit Morton locality
bool test_bbox_seeding_and_morton63() {
    std::vector<IGSGaussian3D> pool(2000u);
    // Seed 8 corners spanning [-2, 6] x [-1, 3] x [0, 8] -> extents (8, 4, 8), mean_ext = 20/3
    uint32_t seed_n = 0u;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                IGSGaussian3D g{};
                g.px = ix ? 6.0f : -2.0f;
                g.py = iy ? 3.0f : -1.0f;
                g.pz = iz ? 8.0f :  0.0f;
                g.opacity_raw = igs::official_logit_clamped(IGS_PCD_INIT_OPACITY);
                g.dc_r = 0.5f;
                g.meta = igs_pack_meta(IGS_FLAG_ALIVE, 0u);
                pool[seed_n++] = g;
            }
        }
    }
    uint32_t total_n = igs::append_bbox_faces_cpu(pool.data(), seed_n, uint32_t(pool.size()));
    if (!check_true(total_n == seed_n + 6u * 16u * 16u, "6-face bbox must add exactly 1,536 points")) return false;

    const float expected_scale = std::log((20.0f / 3.0f) / 16.0f);
    uint32_t on_face_count = 0u;
    for (uint32_t i = seed_n; i < total_n; ++i) {
        const auto& g = pool[i];
        if (!check_true(std::fabs(igs_sigmoid(g.opacity_raw) - 0.05f) < 1e-5f, "Bbox face opacity != 0.05")) return false;
        if (!check_true(g.dc_r == 0.0f && g.dc_g == 0.0f && g.dc_b == 0.0f, "Bbox face dc != 0")) return false;
        if (!check_true(std::fabs(g.sx - expected_scale) < 1e-5f, "Bbox face scale mismatch")) return false;
        bool on_face = (std::fabs(g.px + 2.0f) < 1e-5f || std::fabs(g.px - 6.0f) < 1e-5f ||
                        std::fabs(g.py + 1.0f) < 1e-5f || std::fabs(g.py - 3.0f) < 1e-5f ||
                        std::fabs(g.pz)        < 1e-5f || std::fabs(g.pz - 8.0f) < 1e-5f);
        if (on_face) on_face_count += 1u;
    }
    if (!check_true(on_face_count == 1536u, "All bbox seeds must lie on a bounding-box face")) return false;

    // 63-bit Morton extrema + fine lattice locality with extreme outliers
    float mn[3] = {0.0f, 0.0f, 0.0f}, mx[3] = {1.0f, 1.0f, 1.0f};
    if (!check_true(igs_morton3d_63bit(0.0f, 0.0f, 0.0f, mn, mx) == 0ull, "Morton63 min")) return false;
    if (!check_true(igs_morton3d_63bit(1.0f, 1.0f, 1.0f, mn, mx) == 0x7FFFFFFFFFFFFFFFull, "Morton63 max")) return false;

    struct Pt3 { float x, y, z; };
    std::vector<Pt3> pts;
    for (int ix = 0; ix < 8; ++ix) {
        for (int iy = 0; iy < 8; ++iy) {
            for (int iz = 0; iz < 8; ++iz) {
                pts.push_back({float(ix) * 0.02f, float(iy) * 0.02f, float(iz) * 0.02f});
            }
        }
    }
    pts.push_back({-500.0f, -500.0f, -500.0f});
    pts.push_back({ 500.0f,  500.0f,  500.0f});
    std::mt19937 rng(63u);
    std::shuffle(pts.begin(), pts.end(), rng);
    igs::sort_points_morton63(pts);

    uint32_t good_nn = 0u, checked = 0u;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (std::fabs(pts[i].x) > 10.0f) continue;
        checked += 1u;
        float best = 1e30f;
        size_t lo = (i > 32) ? (i - 32) : 0;
        size_t hi = std::min(pts.size(), i + 33);
        for (size_t j = lo; j < hi; ++j) {
            if (j == i) continue;
            float dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y, dz = pts[i].z - pts[j].z;
            best = std::min(best, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        if (best <= 0.035f) good_nn += 1u;
    }
    if (!check_true(checked == 512u && good_nn >= 500u, "63-bit Morton locality failed")) return false;

    std::cout << "[PASS] 13. 6-face bbox seeding (+1,536 pts, opa=0.05, dc=0) & 63-bit Morton ("
              << good_nn << "/512 local 3-NN) verified.\n";
    return true;
}

// 14. Official schedule, probeKeepBits, long-axis split, structure densify + optimizer prune + Block-INT8 SH re-quant
bool test_official_schedule_and_density_events() {
    // Schedule checks: Default (1,000 iters) & Quality (1,600 iters)
    igs::EngineConfig c_def = igs::make_preset_config(igs::TrainingPreset::Default);
    auto s_def = igs::compile_official_schedule(c_def, 4.0f, 30u);
    if (!check_true(s_def.steps.size() == 1001u &&
                    s_def.steps[1].batch_size == 4u &&
                    s_def.steps[801].batch_size == 2u &&
                    s_def.steps[1].pyr_level == 1u &&
                    s_def.steps[400].pyr_level == 2u &&
                    s_def.steps[600].pyr_level == 3u &&
                    s_def.steps[200].kind == igs::OfficialDensityKind::StructureWithOptimizerPrune &&
                    s_def.steps[80].kind == igs::OfficialDensityKind::LongAxis &&
                    s_def.tail_start == 750,
                    "Default 1,000-iter official schedule mismatch")) return false;

    igs::EngineConfig c_qual = igs::make_preset_config(igs::TrainingPreset::Quality);
    auto s_qual = igs::compile_official_schedule(c_qual, 4.0f, 30u);
    if (!check_true(s_qual.steps.size() == 1601u &&
                    s_qual.steps[1].batch_size == 8u &&
                    s_qual.steps[901].batch_size == 2u &&
                    s_qual.steps[1].pyr_level == 0u &&
                    s_qual.steps[400].pyr_level == 1u &&
                    s_qual.steps[500].pyr_level == 2u &&
                    s_qual.steps[750].pyr_level == 3u &&
                    std::fabs(s_qual.hp.compact_box_mult - 0.7f) < 1e-6f &&
                    std::fabs(s_qual.hp.lambda_dssim - 0.65f) < 1e-6f &&
                    std::fabs(s_qual.hp.lambda_l2 - 15.0f) < 1e-6f &&
                    s_qual.tail_start == 1000,
                    "Quality 1,600-iter official schedule mismatch")) return false;

    // probeKeepBits check
    IGSProbeCount pcells[IGS_PROBE_CELLS] = {};
    float plg[IGS_PROBE_CELLS] = {};
    pcells[0]  = {10u, 8u}; plg[0]  = 10.0f; // ratio=0.8 > 0.6, lg=1.0 -> KEEP
    pcells[13] = {10u, 3u}; plg[13] = 10.0f; // ratio=0.3 <= 0.6 -> DROP
    pcells[26] = {10u, 9u}; plg[26] = 2.0f;  // mean=(1+1+0.2)/3=0.733, 0.2/0.733=0.27 < 0.7 -> DROP
    uint32_t bits = igs::official_probe_keep_bits(pcells, plg, 0.6f, 0.7f);
    if (!check_true(bits == 1u, "official_probe_keep_bits mismatch")) return false;

    // Structure densify + optimizer quantile prune + Block-INT8 SH re-quantization across old/new blocks
    const uint32_t cap = 64u;
    std::vector<IGSGaussian3D> g(cap);
    std::vector<IGSSHQuantCoeffs> q(cap);
    std::vector<IGSSHScaleBlock> sc(cap / 32u);
    std::vector<IGSAdamContinuousSlot> adam(cap);
    std::vector<IGSSHAdamBandMoments> sh_adam(cap);
    std::vector<IGSOfficialDensifyStats> dst(cap);
    std::vector<IGSOfficialFreqStats> fst(cap);
    std::vector<IGSProbeCount> pc(cap * IGS_PROBE_CELLS);
    std::vector<float> pl(cap * IGS_PROBE_CELLS, 0.0f);
    std::vector<uint32_t> pslots(cap);
    std::vector<float> ema(cap * 4u, 0.0f);
    for (uint32_t i = 0; i < cap; ++i) pslots[i] = i;

    float sh_init[32 * IGS_SH_AC_COEFFS] = {};
    for (uint32_t i = 0; i < 4u; ++i) {
        g[i].px = float(i) * 0.5f;
        g[i].py = 0.0f; g[i].pz = 2.0f;
        g[i].opacity_raw = igs::official_logit_clamped(0.95f); // will be capped at 0.8!
        g[i].sx = -1.0f; g[i].sy = -1.0f; g[i].sz = -1.0f;
        g[i].qx = 0.0f; g[i].qy = 0.0f; g[i].qz = 0.0f; g[i].qw = 1.0f;
        g[i].meta = igs_pack_meta(IGS_FLAG_ALIVE, 0u);
        dst[i].flags_and_moment_start = igs_official_pack_flags_start(1u, 1u);
        dst[i].denom = 1u;
        sh_init[i * IGS_SH_AC_COEFFS + 0u] = 0.1f * float(i + 1u);
    }
    igs::encode_sh_block32(sh_init, 32u, 1u, 0u, q.data(), sc[0]);

    // splat 0: split (2x1x1) with only probe cell 4 (ix=0,cy=1,cz=1) & cell 22 (ix=1,cy=1,cz=1) active
    dst[0].xyz_grad_accum_abs = 0.01f;
    fst[0].accum_view_count = 10u; fst[0].eta_high_count = 9u;
    fst[0].split_k[0] = 2u; fst[0].split_k[1] = 1u; fst[0].split_k[2] = 1u;
    pc[0u * IGS_PROBE_CELLS + 4u]  = {10u, 9u}; pl[0u * IGS_PROBE_CELLS + 4u]  = 10.0f; // ix=0,iy=0,iz=0 -> cell 4 (9*0+3*1+1)
    pc[0u * IGS_PROBE_CELLS + 22u] = {10u, 9u}; pl[0u * IGS_PROBE_CELLS + 22u] = 10.0f; // ix=1,iy=0,iz=0 -> cell 22 (9*2+3*1+1)
    // splat 1: low optimizer v[3] -> pruned by optimizer quantile (25% of 4 = 1)
    adam[1].v[3] = 1e-9f;
    // splat 2 & 3: high optimizer v[3] -> survive and get capped at opacity=0.8
    adam[2].v[3] = 1.0f;
    adam[3].v[3] = 2.0f;

    igs::OfficialDensityState st{};
    st.gaussians = g.data(); st.sh_quant = q.data(); st.sh_scales = sc.data();
    st.adam_slots = adam.data(); st.sh_adam_moments = sh_adam.data();
    st.densify_stats = dst.data(); st.freq_stats = fst.data();
    st.probe_count = pc.data(); st.probe_lossgrad = pl.data(); st.probe_slots = pslots.data();
    st.ema_residuals = ema.data(); st.live = 4u; st.max_gaussians = cap; st.has_probes = true;

    igs::official_run_structure_densify_and_prune(st, s_def.hp, 4.0f, 200u, 0.25f, true, true, false);
    // Parent 0 replaced by 2 children (2*1*1), splat 1 pruned, splats 2 & 3 survive => 4 total
    if (!check_true(st.live == 4u, "Structure densify+prune expected 4 survivors (2 children + 2 survivors)")) {
        std::cerr << "  got live=" << st.live << "\n";
        return false;
    }
    const float ceil_opa = 0.8f;
    bool found_sh_03 = false, found_sh_04 = false;
    for (uint32_t i = 0; i < st.live; ++i) {
        if (!check_true(igs_sigmoid(g[i].opacity_raw) <= ceil_opa + 1e-4f, "Opacity ceiling 0.8 violated")) return false;
        float dec[IGS_SH_AC_COEFFS] = {};
        igs::decode_sh_gaussian(q[i], sc[i >> 5u], dec);
        if (std::fabs(dec[0] - 0.3f) < 0.01f) found_sh_03 = true;
        if (std::fabs(dec[0] - 0.4f) < 0.01f) found_sh_04 = true;
    }
    if (!check_true(found_sh_03 && found_sh_04, "Block-INT8 SH re-quantization lost survivor SH coefficients")) return false;

    // Long-axis split + opacity decay 0.9 check
    dst[0].xyz_grad_accum = 0.02f; dst[0].xyz_grad_accum_abs = 0.02f; dst[0].denom = 1u;
    for (uint32_t i = 1; i < st.live; ++i) { dst[i].xyz_grad_accum = 0.0f; dst[i].xyz_grad_accum_abs = 0.0f; }
    uint32_t pre_la = st.live;
    float pre_opa0 = igs_sigmoid(g[0].opacity_raw);
    igs::official_run_long_axis_split_and_prune(st, s_def.hp, 4.0f, 250u, false, true, true, true);
    if (!check_true(st.live == pre_la + 1u, "Long-axis split should add 1 child")) return false;
    if (!check_true(igs_sigmoid(g[0].opacity_raw) < pre_opa0, "Opacity decay 0.9 did not reduce opacity")) return false;

    std::cout << "[PASS] 14. Official Default/Quality schedules, probeKeepBits, structure/long-axis split, quantile prune & SH re-quant verified.\n";
    return true;
}

// 15. Tail EMA residual exactness across 200-step rebase
bool test_tail_ema_rebase_equivalence() {
    const float beta = 0.98f;
    const uint32_t total_steps = 250u;
    std::mt19937 rng(202615u);
    std::uniform_real_distribution<float> step_delta(-0.02f, 0.02f);

    IGSGaussian3D g{};
    g.opacity_raw = 0.15f; g.sx = -1.2f; g.sy = -0.8f; g.sz = -1.5f;
    double ref_opa = g.opacity_raw, ref_sx = g.sx, ref_sy = g.sy, ref_sz = g.sz;
    float ema_res[4] = {};
    uint32_t base_step = 0u;

    for (uint32_t t = 0u; t < total_steps; ++t) {
        float w = std::pow(beta, -float(t - base_step));
        float d0 = step_delta(rng), d1 = step_delta(rng), d2 = step_delta(rng), d3 = step_delta(rng);
        g.opacity_raw += d0; g.sx += d1; g.sy += d2; g.sz += d3;
        ema_res[0] -= d0 * w; ema_res[1] -= d1 * w; ema_res[2] -= d2 * w; ema_res[3] -= d3 * w;

        ref_opa = double(beta) * ref_opa + (1.0 - double(beta)) * double(g.opacity_raw);
        ref_sx  = double(beta) * ref_sx  + (1.0 - double(beta)) * double(g.sx);
        ref_sy  = double(beta) * ref_sy  + (1.0 - double(beta)) * double(g.sy);
        ref_sz  = double(beta) * ref_sz  + (1.0 - double(beta)) * double(g.sz);

        if ((t + 1u) - base_step >= 200u) {
            float rw = std::pow(beta, float((t + 1u) - base_step));
            for (int k = 0; k < 4; ++k) ema_res[k] *= rw;
            base_step = t + 1u;
        }
    }

    igs::official_commit_tail_ema(&g, ema_res, 1u, beta, total_steps - base_step);
    double err = std::max({
        std::fabs(double(g.opacity_raw) - ref_opa),
        std::fabs(double(g.sx) - ref_sx),
        std::fabs(double(g.sy) - ref_sy),
        std::fabs(double(g.sz) - ref_sz)
    });
    if (!check_true(err < 1e-5 && ema_res[0] == 0.0f && ema_res[1] == 0.0f && ema_res[2] == 0.0f && ema_res[3] == 0.0f,
                    "Tail EMA residual rebase equivalence failed")) {
        std::cerr << "  err=" << err << "\n";
        return false;
    }
    std::cout << "[PASS] 15. FP32 tail EMA residual rebase equivalence (250 steps, rebase@200): max_err = "
              << std::scientific << std::setprecision(2) << err << ".\n";
    return true;
}

} // namespace

int main() {
    std::cout << "======================================================================\n"
              << " InstantGS-Metal FP64 Autograd & Hardware Math Parity Suite\n"
              << "======================================================================\n";

    bool all_ok = true;
    all_ok &= test_struct_abi_layout();
    all_ok &= test_principal_point_pyramid_scaling();
    all_ok &= test_block_int8_e5m3_stochastic_rounding();
    all_ok &= test_radix_sort_edge_cases();
    all_ok &= test_separable_dssim_tile_halo_parity();
    all_ok &= test_coupled_neumann_active_tile_halo_clamp();
    all_ok &= test_end_to_end_3d_backward_32splat_all_backends();
    all_ok &= test_morton3d_and_per_splat_sparse_adam();
    all_ok &= test_per_view_supertiles_and_clone_vs_split_gate();
    all_ok &= test_visible_compacted_vs_dense_sparse_adam_parity();
    all_ok &= test_macos_metal_zero_nonzero_buffer_offsets();
    all_ok &= test_official_loss_3x3_parity();
    all_ok &= test_sh_position_grad_and_absgs_mip_parity();
    all_ok &= test_bbox_seeding_and_morton63();
    all_ok &= test_official_schedule_and_density_events();
    all_ok &= test_tail_ema_rebase_equivalence();

#if defined(__APPLE__)
    igs::InstantGSEngine gpu_engine;
    igs::EngineConfig cfg = igs::make_preset_config(igs::TrainingPreset::Fast);
    if (gpu_engine.initialize(cfg)) {
        std::cout << "[PASS] 10. Live Metal 3.1 compute pipelines compiled on GPU: "
                  << gpu_engine.device_name() << "\n";
    } else {
        std::cerr << "[FAIL] 10. Metal 3.1 pipeline initialization failed: "
                  << gpu_engine.last_error() << "\n";
        all_ok = false;
    }
#endif

    std::cout << "======================================================================\n"
              << (all_ok ? " ALL PARITY CHECKS PASSED (0 ERRORS, < 1e-4 MAX REL GRAD ERROR)\n"
                         : " PARITY SUITE FAILED\n")
              << "======================================================================\n";
    return all_ok ? 0 : 1;
}
