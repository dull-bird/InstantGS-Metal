// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0
//
// Faithful C++20 port of InstantGS (Apache-2.0) training schedule,
// 6-face bounding-box seeding, 63-bit Morton compaction, structure-tensor
// anisotropic splitting with 3x3x3 probe pruning, optimizer-based quantile
// pruning, long-axis consistency splitting, and tail EMA commits.

#pragma once

#include "../Shaders/CommonTypes.h"
#include "InstantGSEngine.hpp"
#include "InstantGSMath.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace igs {

enum class OfficialDensityKind : uint8_t {
    None = 0,
    Structure = 1,
    StructureWithOptimizerPrune = 2,
    LongAxis = 3,
    LongAxisWithOpacityGate = 4
};

enum class OfficialOpacityDecay : uint8_t {
    None = 0,
    DuringLongAxisRebind = 1,
    AfterStructureCap = 2,
    Standalone = 3
};

struct OfficialHyperparams {
    uint32_t iterations = 1000u;
    std::vector<uint32_t> sh_degree_iters = {150u, 350u, 550u};
    std::vector<float>    res_downscales  = {4.0f, 2.0f};
    std::vector<uint32_t> res_until_iters = {400u, 600u};
    std::vector<uint32_t> batch_sizes     = {4u, 2u};
    std::vector<uint32_t> batch_until     = {800u};

    float pos_lr_init  = 0.00016f;
    float pos_lr_final = 5e-6f;
    float feature_lr   = 0.0025f;
    float rest_lr      = 0.00065f;
    float opacity_lr   = 0.05f;
    float scale_lr_init = 0.04f;
    float scale_lr_final = 0.01f;
    float rot_lr_init  = 0.004f;
    float rot_lr_final = 0.002f;

    float adam_beta1 = 0.6f;
    float adam_beta2 = 0.9985f;
    float adam_eps   = 1e-8f;
    uint32_t sparse_adam_from_iter = 0u;
    float ema_decay  = 0.98f;

    float lambda_dssim = 0.2f;
    float lambda_l2    = 6.0f;
    float lambda_opacity_entropy = 0.03f;
    uint32_t opacity_entropy_window = 100u;
    uint32_t opacity_entropy_stride = 2u;
    float lambda_scale_reg = 1e-7f;

    uint32_t densify_interval   = 40u;
    uint32_t densify_from_iter  = 60u;
    uint32_t densify_until_iter = 700u;
    float densify_grad_abs_thresh = 0.0005f;
    float densify_grad_consistency_mult = 1.5f;
    float densify_prune_min_opacity = 0.005f;
    float densify_child_shrink = 0.45f;
    float densify_child_offset = 1.0f;
    float densify_child_opacity_scale = 0.8f;

    uint32_t structure_densify_interval = 200u;
    uint32_t opacity_reset_delay = 50u;
    float opacity_reset_decay = 0.9f;
    float structure_grad_thresh = 0.0002f;
    float structure_grad_abs_thresh = 0.0002f;
    float percent_dense = 0.001f;
    float importance_score_thresh = 0.5f;
    float split_ratio_thresh = 0.8f;
    float split_ratio_grad_thresh = 1e-5f;
    float structure_child_scale_power = 1.0f;
    float structure_child_opacity_scale = 1.0f;

    float prune_ratio_thresh = 0.8f;
    float prune_min_opacity = 0.05f;
    float prune_max_scale = 0.0f;
    std::vector<uint32_t> prune_iters = {500u, 750u};
    float optimizer_prune_fraction = 0.25f;

    float probe_radius = 1.0f;
    float probe_split_ratio_thresh = 0.6f;
    float probe_loss_ratio_thresh  = 0.7f;

    uint32_t freq_stats_interval = 20u;
    float freq_opacity_thresh = 0.4f;
    float freq_transmittance_thresh = 0.9f;
    float eta_high_thresh = 0.75f;
    float eta_low_thresh  = 0.1f;

    float compact_box_mult = 1.0f;
    bool  sample_bbox_faces = true;
};

struct CompiledOfficialStep {
    OfficialDensityKind  kind  = OfficialDensityKind::None;
    OfficialOpacityDecay decay = OfficialOpacityDecay::None;
    bool     opacity_prune     = false;
    bool     scheduled         = false;
    bool     moves_gaussians   = false;
    bool     ema_after_adam    = false;
    bool     ema_after_density = false;
    float    optimizer_prune_fraction = 0.0f;

    uint32_t batch_size = 1u;
    uint32_t pyr_level  = 3u; // [0]=1/8x, [1]=1/4x, [2]=1/2x, [3]=1x
    uint32_t sh_degree  = 0u;
    bool     collect_freq_stats    = false;
    bool     collect_densify_stats = false;
    bool     use_sparse_adam       = true;
    float    entropy_weight        = 0.0f;
    float    scale_reg             = 0.0f;

    float lr_pos     = 0.0f;
    float lr_scale   = 0.0f;
    float lr_quat    = 0.0f;
    float lr_opacity = 0.0f;
    float lr_dc      = 0.0f;
    float lr_sh_ac   = 0.0f;
};

struct OfficialSchedule {
    OfficialHyperparams hp{};
    std::vector<CompiledOfficialStep> steps; // [0 .. iterations]
    int32_t structure_stats_until_iter = -1;
    int32_t densify_stats_until_iter   = -1;
    int32_t last_optimizer_prune       = -1;
    int32_t tail_start                 = -1;
    uint32_t window_steps              = 0u;
    float scene_extent                 = 1.0f;
    bool  use_probes                   = false;
};

inline float official_exp_lr(float lr_init, float lr_final, uint32_t step, uint32_t max_steps) {
    if (lr_init <= 0.0f || lr_final <= 0.0f || max_steps == 0u) return lr_init;
    float t = std::clamp(float(step) / float(max_steps), 0.0f, 1.0f);
    return std::exp(std::log(lr_init) * (1.0f - t) + std::log(lr_final) * t);
}

inline float official_child_opacity_logit(float parent_logit, float scale) {
    if (scale == 1.0f) return parent_logit;
    float p = std::clamp(igs_sigmoid(parent_logit) * scale, 1e-6f, 1.0f - 1e-6f);
    return std::log(p / (1.0f - p));
}

inline float official_logit_clamped(float p) {
    float c = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(c / (1.0f - c));
}

inline OfficialHyperparams make_official_hyperparams(const EngineConfig& cfg, uint32_t num_train_views) {
    OfficialHyperparams hp{};
    hp.iterations = std::max(1u, cfg.total_iterations);
    hp.sample_bbox_faces = cfg.sample_bbox_faces;

    if (cfg.preset == TrainingPreset::Quality && cfg.total_iterations > 120u) {
        // Exact official full_eval.py Quality preset (1,600 iters)
        hp.batch_sizes = {8u, 2u};
        hp.batch_until = {uint32_t(std::lround(double(hp.iterations) * 900.0 / 1600.0))};
        hp.res_downscales  = {8.0f, 4.0f, 2.0f};
        hp.res_until_iters = {
            uint32_t(std::lround(double(hp.iterations) * 400.0 / 1600.0)),
            uint32_t(std::lround(double(hp.iterations) * 500.0 / 1600.0)),
            uint32_t(std::lround(double(hp.iterations) * 750.0 / 1600.0))
        };
        hp.sh_degree_iters = {
            std::max(1u, uint32_t(std::lround(double(hp.iterations) * 50.0 / 1600.0))),
            std::max(2u, uint32_t(std::lround(double(hp.iterations) * 150.0 / 1600.0))),
            std::max(3u, uint32_t(std::lround(double(hp.iterations) * 300.0 / 1600.0)))
        };
        hp.structure_densify_interval = 100u;
        hp.densify_until_iter = uint32_t(std::lround(double(hp.iterations) * 900.0 / 1600.0));
        hp.prune_iters.clear();
        for (uint32_t p = 400u; p <= 1000u; p += 50u) {
            uint32_t scaled = uint32_t(std::lround(double(hp.iterations) * double(p) / 1600.0));
            if (scaled >= 1u && scaled < hp.iterations) {
                if (hp.prune_iters.empty() || hp.prune_iters.back() < scaled) {
                    hp.prune_iters.push_back(scaled);
                }
            }
        }
        hp.prune_min_opacity = 0.01f;
        hp.optimizer_prune_fraction = 0.10f;
        hp.lambda_opacity_entropy = 0.001f;
        hp.densify_grad_consistency_mult = 1.15f;
        hp.structure_child_scale_power = 0.5f;
        hp.densify_child_shrink = 0.2f;
        hp.densify_child_opacity_scale = 0.5f;
        hp.pos_lr_final = 1e-6f;
        hp.scale_lr_init = 0.02f;
        hp.scale_lr_final = 0.005f;
        hp.lambda_dssim = cfg.has_lambda_dssim ? cfg.lambda_dssim : 0.65f;
        hp.lambda_l2    = cfg.has_lambda_l2    ? cfg.lambda_l2    : 15.0f;
        hp.compact_box_mult = cfg.has_compact_box ? cfg.compact_box_mult : 0.7f;
    } else if (cfg.total_iterations <= 120u) {
        // Short fixed-density Quick / diagnostic run (e.g., 100-step video preview, 50-step shader validation)
        hp.batch_sizes = {std::max(1u, std::min(4u, num_train_views))};
        hp.batch_until = {};
        hp.res_downscales = {};
        hp.res_until_iters = {};
        hp.sh_degree_iters = {
            std::max(1u, hp.iterations / 4u),
            std::max(2u, hp.iterations / 2u),
            std::max(3u, (3u * hp.iterations) / 4u)
        };
        hp.densify_from_iter = hp.iterations + 100u;
        hp.densify_until_iter = 0u;
        hp.prune_iters.clear();
        hp.optimizer_prune_fraction = 0.0f;
        hp.lambda_opacity_entropy = 0.0f;
        hp.ema_decay = 0.0f;
        hp.lambda_dssim = cfg.has_lambda_dssim ? cfg.lambda_dssim : 0.2f;
        hp.lambda_l2    = cfg.has_lambda_l2    ? cfg.lambda_l2    : 6.0f;
        hp.compact_box_mult = cfg.has_compact_box ? cfg.compact_box_mult : 1.0f;
    } else if (cfg.preset == TrainingPreset::Fast) {
        // Scaled Default schedule for Fast preset (800 iters)
        double s = double(hp.iterations) / 1000.0;
        hp.batch_sizes = {4u, 2u};
        hp.batch_until = {uint32_t(std::lround(800.0 * s))};
        hp.res_downscales  = {4.0f, 2.0f};
        hp.res_until_iters = {
            uint32_t(std::lround(400.0 * s)),
            uint32_t(std::lround(600.0 * s))
        };
        hp.sh_degree_iters = {
            std::max(1u, uint32_t(std::lround(150.0 * s))),
            std::max(2u, uint32_t(std::lround(350.0 * s))),
            std::max(3u, uint32_t(std::lround(550.0 * s)))
        };
        hp.densify_until_iter = uint32_t(std::lround(700.0 * s));
        hp.prune_iters = {
            std::max(1u, uint32_t(std::lround(500.0 * s))),
            std::max(2u, uint32_t(std::lround(750.0 * s)))
        };
        hp.lambda_dssim = cfg.has_lambda_dssim ? cfg.lambda_dssim : 0.2f;
        hp.lambda_l2    = cfg.has_lambda_l2    ? cfg.lambda_l2    : 6.0f;
        hp.compact_box_mult = cfg.has_compact_box ? cfg.compact_box_mult : 1.0f;
    } else {
        // Exact official Default preset (1,000 iters)
        if (hp.iterations != 1000u) {
            double s = double(hp.iterations) / 1000.0;
            hp.batch_until = {uint32_t(std::lround(800.0 * s))};
            hp.res_until_iters = {
                uint32_t(std::lround(400.0 * s)),
                uint32_t(std::lround(600.0 * s))
            };
            hp.sh_degree_iters = {
                std::max(1u, uint32_t(std::lround(150.0 * s))),
                std::max(2u, uint32_t(std::lround(350.0 * s))),
                std::max(3u, uint32_t(std::lround(550.0 * s)))
            };
            hp.densify_until_iter = uint32_t(std::lround(700.0 * s));
            hp.prune_iters = {
                std::max(1u, uint32_t(std::lround(500.0 * s))),
                std::max(2u, uint32_t(std::lround(750.0 * s)))
            };
        }
        hp.lambda_dssim = cfg.has_lambda_dssim ? cfg.lambda_dssim : 0.2f;
        hp.lambda_l2    = cfg.has_lambda_l2    ? cfg.lambda_l2    : 6.0f;
        hp.compact_box_mult = cfg.has_compact_box ? cfg.compact_box_mult : 1.0f;
    }

    // Clamp batch sizes to available training views and IGS_MAX_BATCH_VIEWS
    const uint32_t max_b = std::max(1u, std::min(IGS_MAX_BATCH_VIEWS, num_train_views));
    for (uint32_t& b : hp.batch_sizes) b = std::clamp(b, 1u, max_b);
    return hp;
}

inline uint32_t downscale_to_pyr_level(float ds) {
    if (ds >= 6.0f) return 0u; // 1/8x
    if (ds >= 3.0f) return 1u; // 1/4x
    if (ds >= 1.5f) return 2u; // 1/2x
    return 3u;                 // 1x
}

inline OfficialSchedule compile_official_schedule(
    const EngineConfig& cfg, float scene_extent, uint32_t num_train_views)
{
    OfficialSchedule out{};
    out.hp = make_official_hyperparams(cfg, num_train_views);
    out.scene_extent = std::max(1e-3f, scene_extent);
    const auto& hp = out.hp;

    std::set<uint32_t> structure_set;
    std::set<uint32_t> long_axis_set;
    std::set<uint32_t> reset_set;
    std::set<uint32_t> prune_set;

    if (hp.densify_until_iter > hp.densify_from_iter) {
        uint32_t s_first = std::max(1u, hp.densify_from_iter / hp.structure_densify_interval + 1u) * hp.structure_densify_interval;
        uint32_t s_stop  = std::min(hp.densify_until_iter, hp.iterations);
        for (uint32_t it = s_first; it < s_stop; it += hp.structure_densify_interval) {
            structure_set.insert(it);
            if (hp.opacity_reset_delay > 0u && it + hp.opacity_reset_delay < s_stop) {
                reset_set.insert(it + hp.opacity_reset_delay);
            }
        }
        uint32_t l_first = std::max(1u, hp.densify_from_iter / hp.densify_interval + 1u) * hp.densify_interval;
        for (uint32_t it = l_first; it < s_stop; it += hp.densify_interval) {
            if (structure_set.count(it) == 0u) long_axis_set.insert(it);
        }
    }
    for (uint32_t p : hp.prune_iters) {
        if (p >= 1u && p < hp.iterations) prune_set.insert(p);
    }

    int32_t structure_until = structure_set.empty() ? -1 : int32_t(*structure_set.rbegin());
    int32_t densify_until = -1;
    if (!structure_set.empty()) densify_until = std::max(densify_until, int32_t(*structure_set.rbegin()));
    if (!long_axis_set.empty()) densify_until = std::max(densify_until, int32_t(*long_axis_set.rbegin()));

    out.structure_stats_until_iter = structure_until;
    out.densify_stats_until_iter   = densify_until;
    out.last_optimizer_prune       = (hp.optimizer_prune_fraction > 0.0f) ? structure_until : -1;
    out.use_probes                 = (structure_until >= 0) && (hp.probe_split_ratio_thresh > 0.0f);

    int32_t max_prune = prune_set.empty() ? -1 : int32_t(*prune_set.rbegin());
    int32_t tail = std::max({1, int32_t(hp.densify_until_iter), max_prune});
    int32_t last_iter = int32_t(hp.iterations);
    out.tail_start = (hp.ema_decay > 0.0f && tail < last_iter) ? tail : -1;
    out.window_steps = (out.tail_start >= 0 && last_iter - 1 > out.tail_start)
        ? uint32_t(last_iter - 1 - out.tail_start) : 0u;

    out.steps.assign(size_t(hp.iterations) + 1u, CompiledOfficialStep{});
    if (hp.lambda_opacity_entropy > 0.0f) {
        for (uint32_t it : structure_set) {
            uint32_t end_j = std::min(hp.iterations, it + hp.opacity_entropy_window + 1u);
            for (uint32_t j = it + 1u; j < end_j; j += hp.opacity_entropy_stride) {
                out.steps[j].entropy_weight = hp.lambda_opacity_entropy;
            }
        }
    }

    uint32_t cur_degree = 0u;
    for (uint32_t i = 0u; i <= hp.iterations; ++i) {
        for (size_t d = 0; d < hp.sh_degree_iters.size(); ++d) {
            if (i == hp.sh_degree_iters[d]) cur_degree = uint32_t(d + 1u);
        }
        auto& st = out.steps[i];
        st.sh_degree = cur_degree;

        // Batch size lookup matching schedule.py
        size_t b_idx = 0u;
        while (b_idx < hp.batch_until.size() && i >= hp.batch_until[b_idx]) ++b_idx;
        st.batch_size = hp.batch_sizes[std::min(b_idx, hp.batch_sizes.size() - 1u)];

        // Resolution pyramid lookup matching schedule.py bisect_right
        if (i > 0u && i < hp.iterations && !hp.res_until_iters.empty()) {
            size_t r_idx = 0u;
            while (r_idx < hp.res_until_iters.size() && hp.res_until_iters[r_idx] <= i) ++r_idx;
            st.pyr_level = (r_idx < hp.res_downscales.size())
                ? downscale_to_pyr_level(hp.res_downscales[r_idx]) : 3u;
        } else {
            st.pyr_level = 3u;
        }

        const bool is_struct = (structure_set.count(i) != 0u);
        const bool is_axis   = (long_axis_set.count(i) != 0u);
        const bool is_reset  = (reset_set.count(i) != 0u);
        const bool is_prune  = (prune_set.count(i) != 0u);
        st.scheduled = is_struct || is_axis || is_reset || is_prune;
        st.opacity_prune = is_prune;
        st.moves_gaussians = is_struct || is_axis || is_prune;

        if (is_struct) {
            st.kind = (hp.optimizer_prune_fraction > 0.0f)
                ? OfficialDensityKind::StructureWithOptimizerPrune
                : OfficialDensityKind::Structure;
            st.optimizer_prune_fraction = hp.optimizer_prune_fraction;
        } else if (is_axis) {
            st.kind = is_prune
                ? OfficialDensityKind::LongAxisWithOpacityGate
                : OfficialDensityKind::LongAxis;
        }

        if (is_reset) {
            if (is_struct) st.decay = OfficialOpacityDecay::AfterStructureCap;
            else if (is_axis) st.decay = OfficialOpacityDecay::DuringLongAxisRebind;
            else st.decay = OfficialOpacityDecay::Standalone;
        }

        if (int32_t(i) == out.tail_start) {
            st.ema_after_density = st.scheduled;
            st.ema_after_adam    = !st.scheduled;
        }

        st.collect_freq_stats    = (int32_t(i) <= structure_until) && ((i % hp.freq_stats_interval) == 0u);
        st.collect_densify_stats = (int32_t(i) <= densify_until);
        st.use_sparse_adam       = (i >= hp.sparse_adam_from_iter);
        st.scale_reg             = (i <= hp.densify_until_iter) ? hp.lambda_scale_reg : 0.0f;

        st.lr_pos     = out.scene_extent * official_exp_lr(hp.pos_lr_init, hp.pos_lr_final, i, hp.iterations);
        st.lr_scale   = official_exp_lr(hp.scale_lr_init, hp.scale_lr_final, i, hp.iterations);
        st.lr_quat    = official_exp_lr(hp.rot_lr_init, hp.rot_lr_final, i, hp.iterations);
        st.lr_opacity = hp.opacity_lr;
        st.lr_dc      = hp.feature_lr;
        st.lr_sh_ac   = hp.rest_lr;
    }
    return out;
}

// Deterministic camera batch sampler matching InstantGS (shuffle-without-replacement across epochs)
class CameraBatchSampler {
public:
    void reset(const std::vector<uint32_t>& train_indices, uint32_t seed = 42u) {
        train_ = train_indices;
        rng_.seed(seed);
        deck_.clear();
        cursor_ = 0u;
    }

    std::vector<uint32_t> next_batch(uint32_t batch_size) {
        std::vector<uint32_t> out;
        if (train_.empty()) return out;
        uint32_t need = std::max(1u, std::min<uint32_t>(batch_size, uint32_t(train_.size())));
        out.reserve(need);
        while (out.size() < need) {
            if (cursor_ >= deck_.size()) {
                deck_ = train_;
                std::shuffle(deck_.begin(), deck_.end(), rng_);
                cursor_ = 0u;
            }
            uint32_t cand = deck_[cursor_++];
            if (std::find(out.begin(), out.end(), cand) == out.end()) {
                out.push_back(cand);
            }
        }
        return out;
    }

private:
    std::vector<uint32_t> train_;
    std::vector<uint32_t> deck_;
    size_t cursor_ = 0u;
    std::mt19937 rng_{42u};
};

// Official 6-face bounding-box grid seeding (storage_kernels.cu appendBboxFacesCUDA)
// Adds 6 * 16 * 16 = 1,536 Gaussians with opacity=0.05, dc=0, log_scale=log(mean_extent/16).
inline uint32_t append_bbox_faces_cpu(
    IGSGaussian3D* gaussians,
    uint32_t count,
    uint32_t max_gaussians)
{
    constexpr uint32_t kGrid  = IGS_BBOX_GRID;
    constexpr uint32_t kCells = kGrid * kGrid;
    constexpr uint32_t kAdded = 6u * kCells; // 1,536
    if (count == 0u || count + kAdded > max_gaussians) return count;

    float lo[3] = {gaussians[0].px, gaussians[0].py, gaussians[0].pz};
    float hi[3] = {lo[0], lo[1], lo[2]};
    for (uint32_t i = 1u; i < count; ++i) {
        lo[0] = std::min(lo[0], gaussians[i].px); hi[0] = std::max(hi[0], gaussians[i].px);
        lo[1] = std::min(lo[1], gaussians[i].py); hi[1] = std::max(hi[1], gaussians[i].py);
        lo[2] = std::min(lo[2], gaussians[i].pz); hi[2] = std::max(hi[2], gaussians[i].pz);
    }

    auto linspace_at = [](float start, float end, float step, uint32_t steps, uint32_t i) -> float {
        return (i < steps / 2u)
            ? (start + step * float(i))
            : (end - step * float(steps - 1u - i));
    };

    const float mean_ext = ((hi[0] - lo[0]) + (hi[2] - lo[2]) + (hi[1] - lo[1])) * (1.0f / 3.0f);
    const float cell_step = std::max(1e-5f, mean_ext / float(kGrid));
    const float log_scale = std::log(cell_step);
    const float opa_logit = official_logit_clamped(IGS_BBOX_OPACITY);

    for (uint32_t t = 0u; t < kAdded; ++t) {
        uint32_t face = t / kCells;
        uint32_t cell = t % kCells;
        uint32_t axis = face >> 1u;
        uint32_t a = (axis == 0u) ? 1u : 0u;
        uint32_t b = (axis == 2u) ? 1u : 2u;
        float p[3] = {};
        p[axis] = ((face & 1u) != 0u) ? hi[axis] : lo[axis];
        p[a] = linspace_at(lo[a], hi[a], (hi[a] - lo[a]) / float(kGrid - 1u), kGrid, cell / kGrid);
        p[b] = linspace_at(lo[b], hi[b], (hi[b] - lo[b]) / float(kGrid - 1u), kGrid, cell % kGrid);

        IGSGaussian3D g{};
        g.px = p[0]; g.py = p[1]; g.pz = p[2];
        g.opacity_raw = opa_logit;
        g.sx = log_scale; g.sy = log_scale; g.sz = log_scale;
        g.meta = igs_pack_meta(IGS_FLAG_ALIVE, 0u);
        g.qx = 0.0f; g.qy = 0.0f; g.qz = 0.0f; g.qw = 1.0f;
        g.dc_r = 0.0f; g.dc_g = 0.0f; g.dc_b = 0.0f;
        g.fisher_v = 0.05f;
        gaussians[count + t] = g;
    }
    return count + kAdded;
}

// Host UMA state view for Official InstantGS density events
struct OfficialDensityState {
    IGSGaussian3D*           gaussians        = nullptr;
    IGSSHQuantCoeffs*        sh_quant         = nullptr;
    IGSSHScaleBlock*         sh_scales        = nullptr;
    IGSAdamContinuousSlot*   adam_slots       = nullptr;
    IGSSHAdamBandMoments*    sh_adam_moments  = nullptr;
    IGSOfficialDensifyStats* densify_stats    = nullptr;
    IGSOfficialFreqStats*    freq_stats       = nullptr;
    IGSProbeCount*           probe_count      = nullptr;
    float*                   probe_lossgrad   = nullptr;
    uint32_t*                probe_slots      = nullptr;
    float*                   ema_residuals    = nullptr; // [max_g * 4]
    uint32_t live             = 0u;
    uint32_t max_gaussians    = 0u;
    uint32_t moments_zeroed_step = 0u;
    bool     has_probes       = false;
};

// Reorder survivors by 63-bit Morton code and re-quantize Block-INT8 AC SH cleanly across old->new blocks
inline void official_morton_compact(
    OfficialDensityState& st,
    const std::vector<uint32_t>& survivor_src,
    const std::vector<uint32_t>& sh_src_override, // optional per-survivor old SH index
    const std::vector<uint8_t>&  reset_moment_flag, // 1 = zero Adam/SH/EMA moments for this survivor
    const std::vector<IGSGaussian3D>& extra_gaussians, // newly created children/clones indexed >= old_n
    uint32_t old_n,
    uint32_t step,
    bool reset_densify_window,
    bool zero_all_moments,
    bool retain_freq_stats,
    bool retain_probes)
{
    const uint32_t m = uint32_t(survivor_src.size());
    if (m == 0u) {
        st.live = 0u;
        return;
    }

    auto get_gauss = [&](uint32_t src) -> const IGSGaussian3D& {
        return (src < old_n) ? st.gaussians[src] : extra_gaussians[src - old_n];
    };

    // Exact [min, max] bounds for 63-bit Morton encoding
    const IGSGaussian3D& g0 = get_gauss(survivor_src[0]);
    float mn[3] = {g0.px, g0.py, g0.pz};
    float mx[3] = {mn[0], mn[1], mn[2]};
    for (uint32_t i = 1u; i < m; ++i) {
        const IGSGaussian3D& gi = get_gauss(survivor_src[i]);
        mn[0] = std::min(mn[0], gi.px); mx[0] = std::max(mx[0], gi.px);
        mn[1] = std::min(mn[1], gi.py); mx[1] = std::max(mx[1], gi.py);
        mn[2] = std::min(mn[2], gi.pz); mx[2] = std::max(mx[2], gi.pz);
    }

    std::vector<std::pair<uint64_t, uint32_t>> order(m);
    for (uint32_t i = 0u; i < m; ++i) {
        const IGSGaussian3D& gi = get_gauss(survivor_src[i]);
        order[i] = {igs_morton3d_63bit(gi.px, gi.py, gi.pz, mn, mx), i};
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    // Gather continuous arrays + decode old AC SH floats BEFORE overwriting sh_quant/sh_scales
    std::vector<IGSGaussian3D> new_g(m);
    std::vector<IGSAdamContinuousSlot> new_adam(m);
    std::vector<IGSSHAdamBandMoments> new_sh_adam(m);
    std::vector<IGSOfficialDensifyStats> new_dst(m);
    std::vector<float> new_ema;
    std::vector<float> decoded_sh(size_t(m) * IGS_SH_AC_COEFFS, 0.0f);

    if (st.ema_residuals) new_ema.assign(size_t(m) * 4u, 0.0f);

    std::vector<IGSProbeCount> new_pc;
    std::vector<float> new_plg;
    if (retain_probes && st.has_probes && st.probe_count && st.probe_lossgrad && st.probe_slots) {
        new_pc.assign(size_t(m) * IGS_PROBE_CELLS, IGSProbeCount{0u, 0u});
        new_plg.assign(size_t(m) * IGS_PROBE_CELLS, 0.0f);
    }

    for (uint32_t dst = 0u; dst < m; ++dst) {
        uint32_t k = order[dst].second;
        uint32_t src = survivor_src[k];
        new_g[dst] = get_gauss(src);
        new_g[dst].meta = igs_pack_meta(IGS_FLAG_ALIVE, igs_meta_last_step(new_g[dst].meta));

        uint32_t sh_src = sh_src_override.empty() ? src : sh_src_override[k];
        if (sh_src < old_n) {
            decode_sh_gaussian(st.sh_quant[sh_src], st.sh_scales[sh_src >> 5u],
                               &decoded_sh[size_t(dst) * IGS_SH_AC_COEFFS]);
        }

        bool reset_mom = zero_all_moments || (src >= old_n) ||
                         (!reset_moment_flag.empty() && reset_moment_flag[k] != 0u);
        if (!reset_mom && src < old_n) {
            new_adam[dst] = st.adam_slots[src];
            new_sh_adam[dst] = st.sh_adam_moments[src];
            if (st.ema_residuals) {
                std::memcpy(&new_ema[size_t(dst) * 4u], &st.ema_residuals[size_t(src) * 4u], 4u * sizeof(float));
            }
        }

        if (st.densify_stats) {
            IGSOfficialDensifyStats ds{};
            if (src < old_n) {
                ds = st.densify_stats[src];
                if (reset_densify_window) {
                    ds.xyz_grad_accum = 0.0f;
                    ds.xyz_grad_accum_abs = 0.0f;
                    ds.denom = 0u;
                }
                if (reset_mom) {
                    ds.flags_and_moment_start = igs_official_pack_flags_start(
                        igs_official_ever_visible(ds.flags_and_moment_start), step);
                }
            } else {
                ds.flags_and_moment_start = igs_official_pack_flags_start(0u, step);
            }
            new_dst[dst] = ds;
        }

        if (retain_probes && !new_pc.empty() && src < old_n && !reset_mom) {
            uint32_t pslot = st.probe_slots[src];
            std::memcpy(&new_pc[size_t(dst) * IGS_PROBE_CELLS],
                        &st.probe_count[size_t(pslot) * IGS_PROBE_CELLS],
                        IGS_PROBE_CELLS * sizeof(IGSProbeCount));
            std::memcpy(&new_plg[size_t(dst) * IGS_PROBE_CELLS],
                        &st.probe_lossgrad[size_t(pslot) * IGS_PROBE_CELLS],
                        IGS_PROBE_CELLS * sizeof(float));
        }
    }

    // Write back compacted arrays
    std::memcpy(st.gaussians, new_g.data(), size_t(m) * sizeof(IGSGaussian3D));
    std::memcpy(st.adam_slots, new_adam.data(), size_t(m) * sizeof(IGSAdamContinuousSlot));
    std::memcpy(st.sh_adam_moments, new_sh_adam.data(), size_t(m) * sizeof(IGSSHAdamBandMoments));
    if (st.densify_stats) {
        std::memcpy(st.densify_stats, new_dst.data(), size_t(m) * sizeof(IGSOfficialDensifyStats));
    }
    if (st.freq_stats && retain_freq_stats) {
        std::memset(st.freq_stats, 0, size_t(m) * sizeof(IGSOfficialFreqStats));
    }
    if (st.ema_residuals) {
        std::memcpy(st.ema_residuals, new_ema.data(), size_t(m) * 4u * sizeof(float));
    }
    if (retain_probes && !new_pc.empty()) {
        std::memcpy(st.probe_count, new_pc.data(), size_t(m) * IGS_PROBE_CELLS * sizeof(IGSProbeCount));
        std::memcpy(st.probe_lossgrad, new_plg.data(), size_t(m) * IGS_PROBE_CELLS * sizeof(float));
        for (uint32_t i = 0u; i < m; ++i) st.probe_slots[i] = i;
    } else if (st.has_probes && st.probe_slots) {
        for (uint32_t i = 0u; i < m; ++i) st.probe_slots[i] = i;
    }

    // Re-encode Block-INT8 AC SH into fresh 32-splat Morton blocks (FP8 E5M3 ceiling + PCG32 SR)
    const uint32_t num_blocks = (m + 31u) / 32u;
    for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
        uint32_t base = blk * 32u;
        uint32_t cnt = std::min(32u, m - base);
        encode_sh_block32(&decoded_sh[size_t(base) * IGS_SH_AC_COEFFS],
                          cnt, step, base,
                          st.sh_quant + base,
                          st.sh_scales[blk]);
    }

    // Zero tail padding in last partial block so simdgroup SH decoding never reads garbage
    uint32_t padded = num_blocks * 32u;
    if (padded > m && padded <= st.max_gaussians) {
        std::memset(st.gaussians + m, 0, size_t(padded - m) * sizeof(IGSGaussian3D));
        std::memset(st.sh_quant + m, 0, size_t(padded - m) * sizeof(IGSSHQuantCoeffs));
    }

    if (zero_all_moments) {
        st.moments_zeroed_step = step;
    }
    st.live = m;
}

// Exact probeKeepBits from densification_kernels.cu
inline uint32_t official_probe_keep_bits(
    const IGSProbeCount* cells,
    const float* lossgrad,
    float probe_split_ratio_thresh,
    float probe_loss_ratio_thresh,
    float loss_eps = 1e-12f)
{
    float grad_sum = 0.0f;
    float seen_cells = 0.0f;
    for (uint32_t id = 0u; id < IGS_PROBE_CELLS; ++id) {
        if (cells[id].seen > 0u) {
            grad_sum += lossgrad[id] / float(cells[id].seen);
            seen_cells += 1.0f;
        }
    }
    float mean_lg = (seen_cells > 0.0f) ? (grad_sum / seen_cells) : 0.0f;
    uint32_t bits = 0u;
    for (uint32_t id = 0u; id < IGS_PROBE_CELLS; ++id) {
        if (cells[id].seen == 0u) continue;
        float inv_s = 1.0f / float(cells[id].seen);
        float raw_score = float(cells[id].high) * inv_s;
        bool base_keep = (raw_score > probe_split_ratio_thresh);
        float loss_rel = (mean_lg > loss_eps) ? (lossgrad[id] * inv_s / mean_lg) : 1.0f;
        if (base_keep && loss_rel >= probe_loss_ratio_thresh) {
            bits |= (1u << id);
        }
    }
    return bits;
}

inline void official_decay_opacity(OfficialDensityState& st, float decay, bool clear_moments, uint32_t step) {
    for (uint32_t i = 0u; i < st.live; ++i) {
        st.gaussians[i].opacity_raw = official_logit_clamped(igs_sigmoid(st.gaussians[i].opacity_raw) * decay);
    }
    if (clear_moments) {
        std::memset(st.adam_slots, 0, size_t(st.live) * sizeof(IGSAdamContinuousSlot));
        std::memset(st.sh_adam_moments, 0, size_t(st.live) * sizeof(IGSSHAdamBandMoments));
        if (st.ema_residuals) std::memset(st.ema_residuals, 0, size_t(st.live) * 4u * sizeof(float));
        st.moments_zeroed_step = step;
    }
}

inline void official_run_opacity_prune(
    OfficialDensityState& st,
    const OfficialHyperparams& hp,
    float scene_extent,
    uint32_t step,
    bool retain_freq_stats,
    bool retain_probes)
{
    std::vector<uint32_t> survivors;
    std::vector<uint8_t>  reset_mom;
    survivors.reserve(st.live);
    float max_scale = hp.prune_max_scale * scene_extent;
    for (uint32_t i = 0u; i < st.live; ++i) {
        float opa = igs_sigmoid(st.gaussians[i].opacity_raw);
        bool prune = (opa < hp.prune_min_opacity);
        if (max_scale > 0.0f) {
            float ms = std::exp(std::max({st.gaussians[i].sx, st.gaussians[i].sy, st.gaussians[i].sz}));
            if (ms > max_scale) prune = true;
        }
        if (!prune) survivors.push_back(i);
    }
    if (survivors.empty()) return;
    std::vector<IGSGaussian3D> empty_extra;
    std::vector<uint32_t> empty_sh;
    official_morton_compact(st, survivors, empty_sh, reset_mom, empty_extra,
                            st.live, step, false, false, retain_freq_stats, retain_probes);
}

inline void official_run_long_axis_split_and_prune(
    OfficialDensityState& st,
    const OfficialHyperparams& hp,
    float scene_extent,
    uint32_t step,
    bool opacity_gate,
    bool reset_moments,
    bool retain_freq_stats,
    bool retain_probes)
{
    const uint32_t n_old = st.live;
    if (n_old == 0u) return;

    const float grad_thresh = hp.densify_grad_abs_thresh * hp.densify_grad_consistency_mult;
    constexpr float kScoreBase = 0.8f;
    constexpr float kScoreWeight = 25.0f;
    constexpr float kScoreEps = 1e-8f;
    const float log_long  = std::log(std::max(1.0f - hp.densify_child_shrink, 1e-6f));
    const float log_other = 0.5f * std::log(std::max(1.0f - hp.densify_child_shrink * hp.densify_child_shrink, 1e-6f));

    std::vector<uint32_t> parents;
    std::vector<uint8_t>  is_parent(n_old, 0u);
    for (uint32_t i = 0u; i < n_old; ++i) {
        const auto& ds = st.densify_stats[i];
        float g = (ds.denom > 0u) ? (ds.xyz_grad_accum / float(ds.denom)) : 0.0f;
        float ga = (ds.denom > 0u) ? (ds.xyz_grad_accum_abs / float(ds.denom)) : 0.0f;
        float r = std::clamp((g + kScoreEps) / (ga + kScoreEps), 0.0f, 1.0f);
        float x = 1.0f - r;
        float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
        float w = kScoreBase + kScoreWeight * (x8 * x4 * x2 * x);
        float score = std::fabs(ga) * w;
        bool sel = (score >= grad_thresh);
        if (sel && opacity_gate) {
            float child_opa = igs_sigmoid(official_child_opacity_logit(
                st.gaussians[i].opacity_raw, hp.densify_child_opacity_scale));
            if (child_opa < hp.prune_min_opacity) sel = false;
        }
        if (sel && n_old + parents.size() < st.max_gaussians) {
            parents.push_back(i);
            is_parent[i] = 1u;
        }
    }

    std::vector<IGSGaussian3D> children;
    children.reserve(parents.size());
    std::vector<uint32_t> child_sh_src;
    child_sh_src.reserve(parents.size());

    for (uint32_t pidx : parents) {
        IGSGaussian3D& p = st.gaussians[pidx];
        float sraw[3] = {p.sx, p.sy, p.sz};
        int axis = 0;
        float max_raw = sraw[0];
        if (sraw[1] > max_raw) { max_raw = sraw[1]; axis = 1; }
        if (sraw[2] > max_raw) { max_raw = sraw[2]; axis = 2; }
        float max_s = std::exp(max_raw);

        float qn = std::sqrt(std::max(1e-24f, p.qx * p.qx + p.qy * p.qy + p.qz * p.qz + p.qw * p.qw));
        float qx = p.qx / qn, qy = p.qy / qn, qz = p.qz / qn, qw = p.qw / qn;
        // Rotation columns match scalar-last (qx,qy,qz,qw)
        float dx, dy, dz;
        if (axis == 0) {
            dx = 1.0f - 2.0f * (qy * qy + qz * qz);
            dy = 2.0f * (qx * qy + qw * qz);
            dz = 2.0f * (qx * qz - qw * qy);
        } else if (axis == 1) {
            dx = 2.0f * (qx * qy - qw * qz);
            dy = 1.0f - 2.0f * (qx * qx + qz * qz);
            dz = 2.0f * (qy * qz + qw * qx);
        } else {
            dx = 2.0f * (qx * qz + qw * qy);
            dy = 2.0f * (qy * qz - qw * qx);
            dz = 1.0f - 2.0f * (qx * qx + qy * qy);
        }
        float off = max_s * hp.densify_child_offset;
        float ns[3] = {
            sraw[0] + ((axis == 0) ? log_long : log_other),
            sraw[1] + ((axis == 1) ? log_long : log_other),
            sraw[2] + ((axis == 2) ? log_long : log_other)
        };
        float nopa = official_child_opacity_logit(p.opacity_raw, hp.densify_child_opacity_scale);

        IGSGaussian3D child = p;
        child.px = p.px - dx * off; child.py = p.py - dy * off; child.pz = p.pz - dz * off;
        child.sx = ns[0]; child.sy = ns[1]; child.sz = ns[2];
        child.opacity_raw = nopa;
        children.push_back(child);
        child_sh_src.push_back(pidx);

        p.px += dx * off; p.py += dy * off; p.pz += dz * off;
        p.sx = ns[0]; p.sy = ns[1]; p.sz = ns[2];
        p.opacity_raw = nopa;
    }

    float max_scale = hp.prune_max_scale * scene_extent;
    std::vector<uint32_t> survivors;
    std::vector<uint32_t> sh_src;
    std::vector<uint8_t>  reset_mom;
    survivors.reserve(n_old + children.size());
    sh_src.reserve(n_old + children.size());
    reset_mom.reserve(n_old + children.size());

    for (uint32_t i = 0u; i < n_old; ++i) {
        float opa = igs_sigmoid(st.gaussians[i].opacity_raw);
        bool prune = (opa < hp.densify_prune_min_opacity);
        if (max_scale > 0.0f && std::exp(std::max({st.gaussians[i].sx, st.gaussians[i].sy, st.gaussians[i].sz})) > max_scale) {
            prune = true;
        }
        if (!prune) {
            survivors.push_back(i);
            sh_src.push_back(i);
            reset_mom.push_back(is_parent[i]);
        }
    }
    for (uint32_t j = 0u; j < uint32_t(children.size()); ++j) {
        float opa = igs_sigmoid(children[j].opacity_raw);
        bool prune = (opa < hp.densify_prune_min_opacity);
        if (max_scale > 0.0f && std::exp(std::max({children[j].sx, children[j].sy, children[j].sz})) > max_scale) {
            prune = true;
        }
        if (!prune) {
            survivors.push_back(n_old + j);
            sh_src.push_back(child_sh_src[j]);
            reset_mom.push_back(1u);
        }
    }

    if (survivors.empty()) return;
    official_morton_compact(st, survivors, sh_src, reset_mom, children,
                            n_old, step, true, reset_moments, retain_freq_stats, retain_probes);
    if (reset_moments) {
        official_decay_opacity(st, hp.opacity_reset_decay, true, step);
    }
}

inline void official_run_structure_densify_and_prune(
    OfficialDensityState& st,
    const OfficialHyperparams& hp,
    float scene_extent,
    uint32_t step,
    float optimizer_prune_fraction,
    bool retain_structure,
    bool retain_densify,
    bool decay_after_cap)
{
    const uint32_t n_old = st.live;
    if (n_old == 0u) return;

    const float dense_thresh = hp.percent_dense * scene_extent;
    std::vector<uint8_t> clone_mask(n_old, 0u);
    std::vector<uint8_t> split_mask(n_old, 0u);
    std::vector<uint8_t> prune_mask(n_old, 0u);
    std::vector<uint8_t> protected_mask(n_old, 0u);

    for (uint32_t i = 0u; i < n_old; ++i) {
        const auto& ds = st.densify_stats[i];
        const auto& fs = st.freq_stats[i];
        float g  = (ds.denom > 0u) ? (ds.xyz_grad_accum / float(ds.denom)) : 0.0f;
        float ga = (ds.denom > 0u) ? (ds.xyz_grad_accum_abs / float(ds.denom)) : 0.0f;
        bool clone_grad_high = (std::fabs(g) >= hp.structure_grad_thresh);
        bool abs_high        = (std::fabs(ga) >= hp.structure_grad_abs_thresh);
        bool ratio_grad_high = (std::fabs(g) >= hp.split_ratio_grad_thresh);
        float avc = float(fs.accum_view_count);
        bool valid = (avc > 0.0f);
        float high_ratio = valid ? (float(fs.eta_high_count) / avc) : 0.0f;
        float low_ratio  = valid ? (float(fs.eta_low_count) / avc) : 0.0f;
        bool high_ratio_and_grad = (high_ratio > hp.split_ratio_thresh) && ratio_grad_high;
        float max_s = std::exp(std::max({st.gaussians[i].sx, st.gaussians[i].sy, st.gaussians[i].sz}));
        bool important = (avc > hp.importance_score_thresh);
        bool clone = important && (max_s <= dense_thresh) && (high_ratio_and_grad || clone_grad_high);
        bool split = important && (max_s > dense_thresh)  && (high_ratio_and_grad || abs_high);
        clone_mask[i] = clone ? 1u : 0u;
        split_mask[i] = split ? 1u : 0u;
        prune_mask[i] = (((low_ratio > hp.prune_ratio_thresh) && valid) ||
                         (igs_official_ever_visible(ds.flags_and_moment_start) == 0u)) ? 1u : 0u;
        protected_mask[i] = (high_ratio_and_grad || clone || split) ? 1u : 0u;
    }

    // Exact OptimizerPruneKey quantile prune (densification_kernels.cu)
    if (optimizer_prune_fraction > 0.0f && n_old > 1u) {
        uint32_t max_remove = std::min(uint32_t(float(n_old) * optimizer_prune_fraction), n_old - 1u);
        if (max_remove > 0u) {
            constexpr float kDenomFloor = 1e-6f;
            float log2_beta2 = std::log2(hp.adam_beta2);
            std::vector<std::pair<float, uint32_t>> eligible;
            eligible.reserve(n_old);
            for (uint32_t i = 0u; i < n_old; ++i) {
                if (prune_mask[i] || protected_mask[i]) continue;
                float opa = igs_sigmoid(st.gaussians[i].opacity_raw);
                if (opa < hp.prune_min_opacity) continue;
                float v_raw = st.adam_slots[i].v[3];
                if (!(v_raw > 0.0f)) continue;
                uint32_t mstart = std::max(igs_official_moment_start(st.densify_stats[i].flags_and_moment_start),
                                           st.moments_zeroed_step);
                int32_t age = std::max<int32_t>(1, int32_t(step) - int32_t(mstart));
                float bc2 = 1.0f - std::exp2(float(age) * log2_beta2);
                float moment = v_raw / std::max(1e-12f, bc2);
                float one_m = 1.0f - opa;
                float score = moment / std::max(one_m * one_m, kDenomFloor);
                eligible.push_back({score, i});
            }
            if (eligible.size() > max_remove) {
                std::nth_element(eligible.begin(), eligible.begin() + std::ptrdiff_t(max_remove), eligible.end());
                eligible.resize(max_remove);
            }
            for (const auto& [sc, idx] : eligible) {
                (void)sc;
                prune_mask[idx] = 1u;
            }
        }
    }

    // Generate clones & anisotropic split children bounded by max_gaussians
    std::vector<IGSGaussian3D> extra;
    std::vector<uint32_t> extra_sh_src;
    std::vector<uint8_t>  parent_has_children(n_old, 0u);

    const uint32_t budget = (st.max_gaussians > n_old) ? (st.max_gaussians - n_old) : 0u;
    for (uint32_t i = 0u; i < n_old && extra.size() < budget; ++i) {
        if (!clone_mask[i]) continue;
        extra.push_back(st.gaussians[i]);
        extra_sh_src.push_back(i);
    }

    for (uint32_t i = 0u; i < n_old && extra.size() < budget; ++i) {
        if (!split_mask[i]) continue;
        const auto& fs = st.freq_stats[i];
        int kx = std::max(1, int(fs.split_k[0]));
        int ky = std::max(1, int(fs.split_k[1]));
        int kz = std::max(1, int(fs.split_k[2]));
        if (kx >= int(IGS_SPLIT_K_MAX) || ky >= int(IGS_SPLIT_K_MAX) || kz >= int(IGS_SPLIT_K_MAX)) continue;
        // Guard against pathological explosion from single noisy splat
        if (int64_t(kx) * ky * kz > 64) {
            int max_c = std::max({kx, ky, kz});
            while (int64_t(kx) * ky * kz > 64 && max_c > 1) {
                if (kx == max_c) kx = std::max(1, kx - 1);
                else if (ky == max_c) ky = std::max(1, ky - 1);
                else kz = std::max(1, kz - 1);
                max_c = std::max({kx, ky, kz});
            }
        }

        uint32_t keep_bits = 0x07FFFFFFu; // all 27 cells if no probes
        if (st.has_probes && st.probe_count && st.probe_lossgrad && st.probe_slots) {
            uint32_t pslot = st.probe_slots[i];
            keep_bits = official_probe_keep_bits(
                st.probe_count + size_t(pslot) * IGS_PROBE_CELLS,
                st.probe_lossgrad + size_t(pslot) * IGS_PROBE_CELLS,
                hp.probe_split_ratio_thresh, hp.probe_loss_ratio_thresh);
        }

        auto cell_axis = [](int idx, int k) -> int {
            int half = k >> 1;
            if (idx < half) return 0;
            if (idx == half && (k & 1)) return 1;
            return 2;
        };

        const IGSGaussian3D& p = st.gaussians[i];
        float qn = std::sqrt(std::max(1e-24f, p.qx * p.qx + p.qy * p.qy + p.qz * p.qz + p.qw * p.qw));
        float qx = p.qx / qn, qy = p.qy / qn, qz = p.qz / qn, qw = p.qw / qn;
        float R[9] = {
            1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - qw * qz),        2.0f * (qx * qz + qw * qy),
            2.0f * (qx * qy + qw * qz),        1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - qw * qx),
            2.0f * (qx * qz - qw * qy),        2.0f * (qy * qz + qw * qx),        1.0f - 2.0f * (qx * qx + qy * qy)
        };
        float sx_e = std::exp(p.sx), sy_e = std::exp(p.sy), sz_e = std::exp(p.sz);
        float new_sx = p.sx - hp.structure_child_scale_power * std::log(float(kx));
        float new_sy = p.sy - hp.structure_child_scale_power * std::log(float(ky));
        float new_sz = p.sz - hp.structure_child_scale_power * std::log(float(kz));
        float new_opa = official_child_opacity_logit(p.opacity_raw, hp.structure_child_opacity_scale);

        uint32_t emitted = 0u;
        for (int ix = 0; ix < kx && extra.size() < budget; ++ix) {
            int cx = cell_axis(ix, kx);
            for (int iy = 0; iy < ky && extra.size() < budget; ++iy) {
                int cy = cell_axis(iy, ky);
                for (int iz = 0; iz < kz && extra.size() < budget; ++iz) {
                    int cz = cell_axis(iz, kz);
                    uint32_t pid = uint32_t(9 * cx + 3 * cy + cz);
                    if (((keep_bits >> pid) & 1u) == 0u) continue;
                    float gx = float(ix) - float(kx - 1) * 0.5f;
                    float gy = float(iy) - float(ky - 1) * 0.5f;
                    float gz = float(iz) - float(kz - 1) * 0.5f;
                    float lx = IGS_SQRT12 * gx * sx_e / float(kx);
                    float ly = IGS_SQRT12 * gy * sy_e / float(ky);
                    float lz = IGS_SQRT12 * gz * sz_e / float(kz);
                    IGSGaussian3D c = p;
                    c.px = p.px + (R[0] * lx + R[1] * ly + R[2] * lz);
                    c.py = p.py + (R[3] * lx + R[4] * ly + R[5] * lz);
                    c.pz = p.pz + (R[6] * lx + R[7] * ly + R[8] * lz);
                    c.sx = new_sx; c.sy = new_sy; c.sz = new_sz;
                    c.opacity_raw = new_opa;
                    extra.push_back(c);
                    extra_sh_src.push_back(i);
                    emitted += 1u;
                }
            }
        }
        if (emitted > 0u) parent_has_children[i] = 1u;
    }

    float max_scale = hp.prune_max_scale * scene_extent;
    std::vector<uint32_t> survivors;
    std::vector<uint32_t> sh_src;
    std::vector<uint8_t>  empty_reset;
    survivors.reserve(n_old + extra.size());
    sh_src.reserve(n_old + extra.size());

    for (uint32_t i = 0u; i < n_old; ++i) {
        float opa = igs_sigmoid(st.gaussians[i].opacity_raw);
        bool prune = prune_mask[i] || parent_has_children[i] || (opa < hp.prune_min_opacity);
        if (max_scale > 0.0f && std::exp(std::max({st.gaussians[i].sx, st.gaussians[i].sy, st.gaussians[i].sz})) > max_scale) {
            prune = true;
        }
        if (!prune) {
            survivors.push_back(i);
            sh_src.push_back(i);
        }
    }
    for (uint32_t j = 0u; j < uint32_t(extra.size()); ++j) {
        float opa = igs_sigmoid(extra[j].opacity_raw);
        bool prune = (opa < hp.prune_min_opacity);
        if (max_scale > 0.0f && std::exp(std::max({extra[j].sx, extra[j].sy, extra[j].sz})) > max_scale) {
            prune = true;
        }
        if (!prune) {
            survivors.push_back(n_old + j);
            sh_src.push_back(extra_sh_src[j]);
        }
    }

    if (survivors.empty()) return;
    official_morton_compact(st, survivors, sh_src, empty_reset, extra,
                            n_old, step, retain_densify, true, retain_structure, false);

    // Cap opacity at kOpacityCeiling = 0.8 (densification.cpp:862)
    const float ceil_logit = official_logit_clamped(IGS_OPACITY_CEILING);
    for (uint32_t i = 0u; i < st.live; ++i) {
        st.gaussians[i].opacity_raw = std::min(st.gaussians[i].opacity_raw, ceil_logit);
    }
    // Zero structure/probe/densification accumulators
    if (st.densify_stats && retain_densify) {
        for (uint32_t i = 0u; i < st.live; ++i) {
            st.densify_stats[i].xyz_grad_accum = 0.0f;
            st.densify_stats[i].xyz_grad_accum_abs = 0.0f;
            st.densify_stats[i].denom = 0u;
        }
    }
    if (st.freq_stats && retain_structure) {
        std::memset(st.freq_stats, 0, size_t(st.live) * sizeof(IGSOfficialFreqStats));
    }
    if (st.has_probes && st.probe_count && st.probe_lossgrad && retain_structure) {
        std::memset(st.probe_count, 0, size_t(st.live) * IGS_PROBE_CELLS * sizeof(IGSProbeCount));
        std::memset(st.probe_lossgrad, 0, size_t(st.live) * IGS_PROBE_CELLS * sizeof(float));
        for (uint32_t i = 0u; i < st.live; ++i) st.probe_slots[i] = i;
    }
    if (decay_after_cap) {
        official_decay_opacity(st, hp.opacity_reset_decay, false, step);
    }
}

inline void official_commit_tail_ema(
    IGSGaussian3D* gaussians,
    float* ema_residuals,
    uint32_t live,
    float ema_decay,
    uint32_t tail_steps)
{
    if (!ema_residuals || live == 0u || tail_steps == 0u || !(ema_decay > 0.0f)) return;
    float weight = std::pow(ema_decay, float(tail_steps));
    for (uint32_t i = 0u; i < live; ++i) {
        size_t base = size_t(i) * 4u;
        if (ema_residuals[base + 0u] != 0.0f) {
            gaussians[i].opacity_raw += weight * ema_residuals[base + 0u];
        }
        if (ema_residuals[base + 1u] != 0.0f) gaussians[i].sx += weight * ema_residuals[base + 1u];
        if (ema_residuals[base + 2u] != 0.0f) gaussians[i].sy += weight * ema_residuals[base + 2u];
        if (ema_residuals[base + 3u] != 0.0f) gaussians[i].sz += weight * ema_residuals[base + 3u];
        ema_residuals[base + 0u] = 0.0f;
        ema_residuals[base + 1u] = 0.0f;
        ema_residuals[base + 2u] = 0.0f;
        ema_residuals[base + 3u] = 0.0f;
    }
}

} // namespace igs
