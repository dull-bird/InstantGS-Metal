// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "CommonTypes.h"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Read dispatch count field from offset-0 bound device IGSSortDispatchMeta
// (avoids non-256B-aligned `constant` buffer offsets on macOS Apple Silicon Metal).
static inline uint32_t igs_read_sort_meta_count(
    device const IGSSortDispatchMeta* meta,
    uint32_t field_idx)
{
    if (meta == nullptr) return 0u;
    switch (field_idx) {
        case IGS_SORT_META_NUM_PAIRS:     return meta[0].num_pairs;
        case IGS_SORT_META_NUM_BLOCKS:    return meta[0].num_blocks;
        case IGS_SORT_META_HIST_COUNT:    return meta[0].hist_count;
        case IGS_SORT_META_SCAN_L1_COUNT: return meta[0].scan_l1_count;
        case IGS_SORT_META_SCAN_L2_COUNT: return meta[0].scan_l2_count;
        default:                          return 0u;
    }
}

// -----------------------------------------------------------------------------
// Hierarchical Exclusive Prefix Sum (256 threads = 8 simdgroups x 32 lanes)
// Every barrier and simd collective executes 100% uniformly across all threads,
// safely handling arbitrary array lengths (0, < 256, non-multiples, millions).
// -----------------------------------------------------------------------------
kernel void kExclusiveScanBlock256(
    device const uint32_t* input      [[buffer(0)]],
    device uint32_t*       output     [[buffer(1)]],
    device uint32_t*       block_sums [[buffer(2)]],
    constant uint32_t&     count      [[buffer(3)]],
    uint32_t               tid        [[thread_index_in_threadgroup]],
    uint32_t               tg_id      [[threadgroup_position_in_grid]],
    uint32_t               sg_id      [[simdgroup_index_in_threadgroup]],
    uint32_t               lane       [[thread_index_in_simdgroup]])
{
    threadgroup uint32_t tg_sg_totals[8];
    threadgroup uint32_t tg_sg_offsets[8];

    uint32_t gidx = tg_id * 256u + tid;
    uint32_t val  = (gidx < count) ? input[gidx] : 0u;

    uint32_t sg_excl = simd_prefix_exclusive_sum(val);
    if (lane == 31u) {
        tg_sg_totals[sg_id] = sg_excl + val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t sg_val = (lane < 8u) ? tg_sg_totals[lane] : 0u;
        uint32_t sg_off = simd_prefix_exclusive_sum(sg_val);
        if (lane < 8u) {
            tg_sg_offsets[lane] = sg_off;
        }
        if (lane == 7u && block_sums != nullptr) {
            block_sums[tg_id] = sg_off + sg_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gidx < count) {
        output[gidx] = tg_sg_offsets[sg_id] + sg_excl;
    }
}

kernel void kAddBlockOffsets256(
    device uint32_t*       data          [[buffer(0)]],
    device const uint32_t* block_offsets [[buffer(1)]],
    constant uint32_t&     count         [[buffer(2)]],
    uint32_t               tid           [[thread_index_in_threadgroup]],
    uint32_t               tg_id         [[threadgroup_position_in_grid]])
{
    uint32_t gidx = tg_id * 256u + tid;
    if (gidx < count && tg_id > 0u) {
        data[gidx] += block_offsets[tg_id];
    }
}

// GPU-driven indirect variants reading `count` from offset-0 `device const IGSSortDispatchMeta*`
kernel void kExclusiveScanMeta256(
    device const uint32_t*            input          [[buffer(0)]],
    device uint32_t*                  output         [[buffer(1)]],
    device uint32_t*                  block_sums     [[buffer(2)]],
    device const IGSSortDispatchMeta* sort_meta      [[buffer(3)]],
    constant uint32_t&                meta_field_idx [[buffer(4)]],
    uint32_t                          tid            [[thread_index_in_threadgroup]],
    uint32_t                          tg_id          [[threadgroup_position_in_grid]],
    uint32_t                          sg_id          [[simdgroup_index_in_threadgroup]],
    uint32_t                          lane           [[thread_index_in_simdgroup]])
{
    const uint32_t count = igs_read_sort_meta_count(sort_meta, meta_field_idx);
    if (count == 0u) return;

    threadgroup uint32_t tg_sg_totals[8];
    threadgroup uint32_t tg_sg_offsets[8];

    uint32_t gidx = tg_id * 256u + tid;
    uint32_t val  = (gidx < count) ? input[gidx] : 0u;

    uint32_t sg_excl = simd_prefix_exclusive_sum(val);
    if (lane == 31u) {
        tg_sg_totals[sg_id] = sg_excl + val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t sg_val = (lane < 8u) ? tg_sg_totals[lane] : 0u;
        uint32_t sg_off = simd_prefix_exclusive_sum(sg_val);
        if (lane < 8u) {
            tg_sg_offsets[lane] = sg_off;
        }
        if (lane == 7u && block_sums != nullptr) {
            block_sums[tg_id] = sg_off + sg_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gidx < count) {
        output[gidx] = tg_sg_offsets[sg_id] + sg_excl;
    }
}

kernel void kAddBlockOffsetsMeta256(
    device uint32_t*                  data           [[buffer(0)]],
    device const uint32_t*            block_offsets  [[buffer(1)]],
    device const IGSSortDispatchMeta* sort_meta      [[buffer(2)]],
    constant uint32_t&                meta_field_idx [[buffer(3)]],
    uint32_t                          tid            [[thread_index_in_threadgroup]],
    uint32_t                          tg_id          [[threadgroup_position_in_grid]])
{
    const uint32_t count = igs_read_sort_meta_count(sort_meta, meta_field_idx);
    uint32_t gidx = tg_id * 256u + tid;
    if (gidx < count && tg_id > 0u) {
        data[gidx] += block_offsets[tg_id];
    }
}

// Read total pair count = offsets[n-1] + counts[n-1] and populate GPU-driven indirect sort args
// Each 256-thread sort block processes 8 pairs/thread = 2,048 pairs/TG -> 8x smaller hist_table!
kernel void kFinalizeTotalCount(
    device const uint32_t*      offsets   [[buffer(0)]],
    device const uint32_t*      counts    [[buffer(1)]],
    constant uint32_t&          n         [[buffer(2)]],
    constant uint32_t&          max_pairs [[buffer(3)]],
    device IGSSortDispatchMeta* out_meta  [[buffer(4)]],
    uint32_t                    gid       [[thread_position_in_grid]])
{
    if (gid == 0u) {
        uint32_t raw_total = (n > 0u) ? (offsets[n - 1u] + counts[n - 1u]) : 0u;
        uint32_t clamped   = min(raw_total, max_pairs);
        uint32_t n_blocks  = (clamped + 2047u) >> 11u; // 2,048 pairs per 256-thread TG
        uint32_t h_cnt     = 256u * n_blocks;
        uint32_t l1_cnt    = (h_cnt + 255u) >> 8u;
        uint32_t l2_cnt    = (l1_cnt > 1u) ? ((l1_cnt + 255u) >> 8u) : 0u;
        uint32_t l3_cnt    = (l2_cnt > 1u) ? 1u : 0u;

        IGSSortDispatchMeta m = {};
        m.num_pairs     = clamped;
        m.num_blocks    = n_blocks;
        m.hist_count    = h_cnt;
        m.scan_l1_count = l1_cnt;
        m.scan_l2_count = l2_cnt;

        m.tg_sort[0] = n_blocks;  m.tg_sort[1] = 1u;    m.tg_sort[2] = 1u;
        m.tg_scan_l1[0] = l1_cnt; m.tg_scan_l1[1] = 1u; m.tg_scan_l1[2] = 1u;
        m.tg_scan_l2[0] = l2_cnt; m.tg_scan_l2[1] = 1u; m.tg_scan_l2[2] = 1u;
        m.tg_scan_l3[0] = l3_cnt; m.tg_scan_l3[1] = 1u; m.tg_scan_l3[2] = 1u;
        out_meta[0] = m;
    }
}

// -----------------------------------------------------------------------------
// Coalesced 8-Pairs/Thread (2,048 Pairs/TG) Adaptive 3-Pass (24-Bit) / 4-Pass (32-Bit)
// Stable LSD Radix Sort (Zero Atomics via 8-Bit simd_ballot Warp Multisplit!)
//   - num_blocks shrunk by 8x (<= 8,192 blocks for 16.77M pairs -> fits in Apple M6 L2/SLC)
//   - Threadgroup LDS: 4.0 KB (Histogram) and 5.0 KB (Scatter) << 32 KB limit
//   - Preserves strict front-to-back depth tie-breaking stability across all 8 waves!
// -----------------------------------------------------------------------------
kernel void kRadixHistogram256(
    device const uint32_t*            keys_in    [[buffer(0)]],
    device uint32_t*                  hist_table [[buffer(1)]],
    device const IGSSortDispatchMeta* sort_meta  [[buffer(2)]],
    constant uint32_t&                shift      [[buffer(3)]],
    uint32_t                          tid        [[thread_index_in_threadgroup]],
    uint32_t                          tg_id      [[threadgroup_position_in_grid]],
    uint32_t                          sg_id      [[simdgroup_index_in_threadgroup]],
    uint32_t                          lane       [[thread_index_in_simdgroup]])
{
    const uint32_t num_pairs  = sort_meta[0].num_pairs;
    const uint32_t num_blocks = sort_meta[0].num_blocks;
    if (num_blocks == 0u || tg_id >= num_blocks) return;

    // 8 simdgroups x 256 bins x 2B = 4,096 bytes (4.0 KB LDS, zero shared-atomic contention!)
    threadgroup uint16_t tg_sg_hist[8][256];
    for (uint32_t s = 0u; s < 8u; ++s) {
        tg_sg_hist[s][tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t block_base = tg_id * IGS_RADIX_BLOCK_PAIRS;
    for (uint32_t w = 0u; w < IGS_RADIX_ITEMS_PER_THR; ++w) {
        uint32_t wave_base = block_base + w * IGS_RADIX_THREADS;
        if (wave_base >= num_pairs) break;

        uint32_t gidx  = wave_base + tid;
        bool     valid = (gidx < num_pairs);
        uint32_t bin   = valid ? ((keys_in[gidx] >> shift) & 0xFFu) : 0u;

        uint32_t valid_mask = uint32_t(simd_vote::vote_t(simd_ballot(valid)));
        uint32_t peer_mask  = valid_mask;
        for (uint32_t b = 0u; b < 8u; ++b) {
            bool bit_on = ((bin >> b) & 1u) != 0u;
            uint32_t bit_mask = uint32_t(simd_vote::vote_t(simd_ballot(bit_on)));
            peer_mask &= (bit_on ? bit_mask : ~bit_mask);
        }

        uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        if (valid && (peer_mask & lower_mask) == 0u) {
            tg_sg_hist[sg_id][bin] += uint16_t(popcount(peer_mask));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t bin_total = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
        bin_total += uint32_t(tg_sg_hist[s][tid]);
    }
    // Store bin-major so exclusive prefix sum orders blocks contiguously per bin
    hist_table[tid * num_blocks + tg_id] = bin_total;
}

// Stable zero-atomic 8-pairs/thread scatter via 8 coalesced waves x uniform simd_ballot multisplit
kernel void kRadixScatter256(
    device const uint32_t*            keys_in      [[buffer(0)]],
    device const uint32_t*            vals_in      [[buffer(1)]],
    device const uint32_t*            hist_offsets [[buffer(2)]],
    device uint32_t*                  keys_out     [[buffer(3)]],
    device uint32_t*                  vals_out     [[buffer(4)]],
    device const IGSSortDispatchMeta* sort_meta    [[buffer(5)]],
    constant uint32_t&                shift        [[buffer(6)]],
    uint32_t                          tid          [[thread_index_in_threadgroup]],
    uint32_t                          tg_id        [[threadgroup_position_in_grid]],
    uint32_t                          sg_id        [[simdgroup_index_in_threadgroup]],
    uint32_t                          lane         [[thread_index_in_simdgroup]])
{
    const uint32_t num_pairs  = sort_meta[0].num_pairs;
    const uint32_t num_blocks = sort_meta[0].num_blocks;
    if (num_blocks == 0u || tg_id >= num_blocks) return;

    // 1 KB running bin cursors + 4 KB per-simdgroup wave bin counts = 5.0 KB << 32 KB limit
    threadgroup uint32_t tg_bin_base[256];
    threadgroup uint16_t tg_sg_counts[8][256];

    tg_bin_base[tid] = hist_offsets[tid * num_blocks + tg_id];

    const uint32_t block_base = tg_id * IGS_RADIX_BLOCK_PAIRS;
    for (uint32_t w = 0u; w < IGS_RADIX_ITEMS_PER_THR; ++w) {
        uint32_t wave_base = block_base + w * IGS_RADIX_THREADS;
        if (wave_base >= num_pairs) break;

        for (uint32_t s = 0u; s < 8u; ++s) {
            tg_sg_counts[s][tid] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t gidx  = wave_base + tid;
        bool     valid = (gidx < num_pairs);
        uint32_t key   = valid ? keys_in[gidx] : 0xFFFFFFFFu;
        uint32_t val   = valid ? vals_in[gidx] : 0u;
        uint32_t bin   = valid ? ((key >> shift) & 0xFFu) : 0u;

        // Uniform 8-step simd_ballot multisplit across all 32 lanes of the simdgroup
        uint32_t valid_mask = uint32_t(simd_vote::vote_t(simd_ballot(valid)));
        uint32_t peer_mask  = valid_mask;
        for (uint32_t b = 0u; b < 8u; ++b) {
            bool bit_on = ((bin >> b) & 1u) != 0u;
            uint32_t bit_mask = uint32_t(simd_vote::vote_t(simd_ballot(bit_on)));
            peer_mask &= (bit_on ? bit_mask : ~bit_mask);
        }

        uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        uint32_t sg_rank    = uint32_t(popcount(peer_mask & lower_mask));
        uint32_t sg_count   = uint32_t(popcount(peer_mask));

        if (valid && sg_rank == 0u) {
            tg_sg_counts[sg_id][bin] = uint16_t(sg_count);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint32_t sg_prefix = 0u;
            for (uint32_t s = 0u; s < sg_id; ++s) {
                sg_prefix += uint32_t(tg_sg_counts[s][bin]);
            }
            uint32_t dst = tg_bin_base[bin] + sg_prefix + sg_rank;
            keys_out[dst] = key;
            vals_out[dst] = val;
        }

        uint32_t wave_bin_total = 0u;
        for (uint32_t s = 0u; s < 8u; ++s) {
            wave_bin_total += uint32_t(tg_sg_counts[s][tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tg_bin_base[tid] += wave_bin_total;
    }
}

// -----------------------------------------------------------------------------
// Tile Range [start, end) Builder (8 Coalesced Pairs/Thread = 2,048 Pairs/TG)
// Supports adaptive depth_bits = 14 (24-bit key) and depth_bits = 16 (32-bit key).
// -----------------------------------------------------------------------------
kernel void kClearTileRanges(
    device IGSTileRange* tile_ranges [[buffer(0)]],
    constant uint32_t&   num_tiles   [[buffer(1)]],
    uint32_t             gid         [[thread_position_in_grid]])
{
    if (gid < num_tiles) {
        tile_ranges[gid] = IGSTileRange{0u, 0u};
    }
}

kernel void kBuildTileRanges(
    device const uint32_t*            sorted_keys [[buffer(0)]],
    device IGSTileRange*              tile_ranges [[buffer(1)]],
    device const IGSSortDispatchMeta* sort_meta   [[buffer(2)]],
    constant uint32_t&                num_tiles   [[buffer(3)]],
    constant uint32_t&                depth_bits  [[buffer(4)]],
    uint32_t                          tid         [[thread_index_in_threadgroup]],
    uint32_t                          tg_id       [[threadgroup_position_in_grid]])
{
    const uint32_t num_pairs = sort_meta[0].num_pairs;
    if (num_pairs == 0u) return;

    const uint32_t block_base = tg_id * IGS_RADIX_BLOCK_PAIRS;
    for (uint32_t w = 0u; w < IGS_RADIX_ITEMS_PER_THR; ++w) {
        uint32_t idx = block_base + w * IGS_RADIX_THREADS + tid;
        if (idx >= num_pairs) break;

        uint32_t tile = sorted_keys[idx] >> depth_bits;
        if (tile >= num_tiles) continue;

        if (idx == 0u || (sorted_keys[idx - 1u] >> depth_bits) != tile) {
            tile_ranges[tile].start = idx;
        }
        if (idx + 1u == num_pairs || (sorted_keys[idx + 1u] >> depth_bits) != tile) {
            tile_ranges[tile].end = idx + 1u;
        }
    }
}
