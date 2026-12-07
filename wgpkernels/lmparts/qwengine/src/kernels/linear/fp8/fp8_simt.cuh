// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_simt.cuh @ 383e5db. See NOTICE.
// qwengine: qwengine output policies (row groups, pairs, elementwise) through one finishing path;
// 4-value lanes; intra-CTA warp K-split; the row-vector finalization is dropped.

#pragma once

// Reusable row-scaled FP8 CUDA-core mainloop for a compile-time number of BF16 activation
// columns. A CTA owns one row tile and one compile-time token tile, reusing each decoded weight
// pair across that token tile before advancing K. Output and row policies let fused consumers
// retain their observable semantics without duplicating the contraction.

#include "kernels/linear/fp8/fp8_gemv.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::detail {

template <int Values>
struct Fp8ActivationPack {
    static_assert(Values == 4 || Values == 8 || Values == 16 || Values == 32);
    std::uint32_t words[Values / 2];
};

template <int Values>
__device__ __forceinline__ Fp8ActivationPack<Values>
load_fp8_activation_pack(const __nv_bfloat16* pointer) {
    Fp8ActivationPack<Values> result;
    if constexpr (Values == 4) {
        const uint2 packed = load_vec<uint2>(pointer);
        result.words[0]    = packed.x;
        result.words[1]    = packed.y;
    } else {
#pragma unroll
        for (int chunk = 0; chunk < Values / 8; ++chunk) {
            const uint4 packed          = load_vec<uint4>(pointer + chunk * 8);
            result.words[chunk * 4]     = packed.x;
            result.words[chunk * 4 + 1] = packed.y;
            result.words[chunk * 4 + 2] = packed.z;
            result.words[chunk * 4 + 3] = packed.w;
        }
    }
    return result;
}

template <class Schedule>
struct Fp8SimtSharedStorage {
    static constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    static constexpr int kActivationElements =
        Schedule::kActivationAccess == Fp8SimtActivationAccess::SharedPhase
            ? Schedule::kTokenTile * kValuesPerPhase
            : 8;
    alignas(16) __nv_bfloat16 activation[kActivationElements];
};

template <class Output>
constexpr bool output_has_stream_mix() {
    return requires(const Output& o, std::int32_t r, std::int32_t t, int s, float v) {
        { o.load_stream_xn(r, t, s) } -> std::same_as<float>;
        o.store_mix(r, t, v);
    };
}

template <bool PairRows, int Rows, int Tile, int KSplit, class Output, class RowPolicy>
__device__ __forceinline__ auto simt_lane_preload(const Output& output, const RowPolicy& row_policy,
                                                  int row_begin, int token0, int live_tokens,
                                                  int k_slice, int lane) {
    constexpr int kGroup         = output_row_group<Output>();
    constexpr int kUnitsPerToken = Rows / kGroup;
    constexpr int kTotalUnits    = Tile * kUnitsPerToken;
    if constexpr (!PairRows && KSplit == 1 && kGroup == 4 && Rows == 4 && Tile <= 8 &&
                  output_has_stream_mix<Output>()) {
        return nullptr;
    } else if constexpr (!PairRows && requires { typename Output::Preload; } &&
                         kTotalUnits <= kWarpSize) {
        typename Output::Preload value{};
        if constexpr (KSplit == 1 && kGroup == 1 && Rows == 4 && Tile <= 8) {
            const int local_row   = lane >> 3;
            const int local_token = lane & 7;
            if (local_token < Tile) {
                const int token = token0 + local_token;
                if (token < live_tokens) {
                    value = output.preload(row_policy.weight_row(row_begin, local_row), token);
                }
            }
        } else if (k_slice == 0 && lane < kTotalUnits) {
            const int local_token = lane / kUnitsPerToken;
            const int local_unit  = lane - local_token * kUnitsPerToken;
            const int token       = token0 + local_token;
            if (token < live_tokens) {
                value = output.preload(row_policy.weight_row(row_begin, local_unit * kGroup), token);
            }
        }
        return value;
    } else {
        return nullptr;
    }
}

// ActiveTokens is the compile-time column capacity; with RuntimeColumns the live column count is
// `columns` (<= ActiveTokens) and padded columns re-read the last live column without storing.
template <class Geometry, int ActiveTokens, class Schedule, class Output,
          class RowPolicy = Fp8GemvIdentityRows, bool PairRows = false,
          bool RuntimeColumns = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_simt_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, Output output, RowPolicy row_policy = {},
    int columns = ActiveTokens) {
    const int live_tokens = RuntimeColumns ? columns : ActiveTokens;
    static_assert(ActiveTokens >= 2);
    static_assert(Schedule::kTokenTile <= ActiveTokens);
    static_assert(!PairRows || (Schedule::kRowsPerWarp % 2) == 0);
    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    static_assert((Geometry::kInputRows % kValuesPerPhase) == 0);
    static_assert((Geometry::kOutputRows % Schedule::kRowsPerCta) == 0);
    constexpr int kPhases = Geometry::kInputRows / kValuesPerPhase;
    static_assert((kPhases % Schedule::kKSplit) == 0);
    constexpr int kSlicePhases = kPhases / Schedule::kKSplit;
    constexpr int kStoredRowsPerWarp =
        PairRows ? Schedule::kRowsPerWarp / 2 : Schedule::kRowsPerWarp;
    constexpr int kStoredRowsPerCta = Schedule::kRowWarps * kStoredRowsPerWarp;
    constexpr int kRowBlocks        = Geometry::kOutputRows / Schedule::kRowsPerCta;
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kRows       = Schedule::kRowsPerWarp;
    constexpr int kTile       = Schedule::kTokenTile;

    const int linear_block = static_cast<int>(blockIdx.x);
    int row_block;
    int token_tile;
    if constexpr (Schedule::kBlockOrder == Fp8SimtBlockOrder::RowsContiguous) {
        token_tile = linear_block / kRowBlocks;
        row_block  = linear_block - token_tile * kRowBlocks;
    } else {
        row_block  = linear_block / kTokenTiles;
        token_tile = linear_block - row_block * kTokenTiles;
    }
    const int token0 = kTokenTiles == 1 ? 0 : token_tile * kTile;

    constexpr int kCount = kRows * kTile;
    constexpr bool kUseSum4 = (kCount % 4) == 0;
    using Reduce = WarpKSplitReduce<Schedule::kKSplit, Schedule::kRowWarps, kCount>;
    __shared__ Fp8SimtSharedStorage<Schedule> shared;
    __shared__ float ksplit_buf[Schedule::kKSplit > 1 ? Schedule::kKSplit : 1]
                               [Schedule::kKSplit > 1 ? Schedule::kRowWarps : 1]
                               [Schedule::kKSplit > 1 ? kCount : 1];
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int row_warp  = warp % Schedule::kRowWarps;
    const int k_slice   = warp / Schedule::kRowWarps;
    const int row_begin = row_block * kStoredRowsPerCta + row_warp * kStoredRowsPerWarp;
    const std::uint64_t evict_pol =
        Schedule::kCodeCache == Fp8CodeCache::EvictFirst ? l2::policy<l2::Evict::first>() : 0ull;
    float accumulators[kRows][kTile][Schedule::kAccumulatorChains] = {};
    using Pack = Fp8CodePack<Schedule::kValuesPerLane>;
    // `pinned` (pre-wait) loads use ld.global.cg, which ptxas keeps above the wait (pdl.cuh).
    const auto load_phase = [&](int slice_phase, Pack (&codes)[kRows], bool pinned) {
        const int value_begin =
            (k_slice * kSlicePhases + slice_phase) * kValuesPerPhase + lane * Schedule::kValuesPerLane;
#pragma unroll
        for (int local_row = 0; local_row < kRows; ++local_row) {
            const int weight_row     = row_policy.weight_row(row_begin, local_row);
            const std::uint8_t* row = weight_codes +
                                      static_cast<std::int64_t>(weight_row) * Geometry::kInputRows +
                                      value_begin;
            constexpr auto kPinnedCache = Schedule::kCodeCache == Fp8CodeCache::EvictFirst
                                              ? Fp8CodeCache::EvictFirst
                                              : Fp8CodeCache::Streaming;
            codes[local_row] =
                pinned ? load_fp8_codes<kPinnedCache, Schedule::kValuesPerLane>(row, evict_pol)
                       : load_fp8_codes<Schedule::kCodeCache, Schedule::kValuesPerLane>(row, evict_pol);
        }
    };
    const __nv_bfloat16* const activations = pdl_coherent(x);
    const auto run_phase = [&](int slice_phase, const Pack (&row_codes)[kRows]) {
        const int phase = k_slice * kSlicePhases + slice_phase;
        if constexpr (Schedule::kActivationAccess == Fp8SimtActivationAccess::SharedPhase) {
            constexpr int kPacksPerToken = kValuesPerPhase / 8;
            constexpr int kPacks         = kTile * kPacksPerToken;
            auto* destination            = reinterpret_cast<uint4*>(shared.activation);
            for (int task = static_cast<int>(threadIdx.x); task < kPacks;
                 task += Schedule::kThreads) {
                const int local_token = task / kPacksPerToken;
                const int local_pack  = task - local_token * kPacksPerToken;
                const int token       = token0 + local_token;
                if (token < ActiveTokens) {
                    destination[task] =
                        load_vec<uint4>(activations +
                                        static_cast<std::int64_t>(min(token, live_tokens - 1)) *
                                            Geometry::kInputRows +
                                        phase * kValuesPerPhase + local_pack * 8);
                }
            }
        }

        const int value_begin = phase * kValuesPerPhase + lane * Schedule::kValuesPerLane;
        constexpr int kChainMask = Schedule::kAccumulatorChains - 1;
        if constexpr (Schedule::kActivationAccess == Fp8SimtActivationAccess::TokenPacked &&
                      Schedule::kValuesPerLane >= 16 && kTile >= 8) {
            // Stream activations in 8-element (uint4) chunks for wide token tiles (T >= 8),
            // cutting live activation registers from 64 to 32 with identical uint4 loads and
            // bit-exact FP32 FMA order.
            constexpr int kActChunks = Schedule::kValuesPerLane / 8;
#pragma unroll
            for (int act_chunk = 0; act_chunk < kActChunks; ++act_chunk) {
                Fp8ActivationPack<8> activation[kTile];
#pragma unroll
                for (int local_token = 0; local_token < kTile; ++local_token) {
                    const int token = token0 + local_token;
                    if (token < ActiveTokens) {
                        activation[local_token] = load_fp8_activation_pack<8>(
                            activations +
                            static_cast<std::int64_t>(min(token, live_tokens - 1)) *
                                Geometry::kInputRows +
                            value_begin + act_chunk * 8);
                    }
                }
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int pair = act_chunk * 4 + sub;
                    float2 weights[kRows];
#pragma unroll
                    for (int local_row = 0; local_row < kRows; ++local_row) {
                        const std::uint32_t word = row_codes[local_row].words[pair >> 1];
                        const std::uint16_t packed =
                            static_cast<std::uint16_t>(word >> ((pair & 1) * 16));
                        weights[local_row] = decode_fp8_e4m3x2(packed);
                    }
#pragma unroll
                    for (int local_token = 0; local_token < kTile; ++local_token) {
                        if (token0 + local_token >= ActiveTokens) { continue; }
                        const float2 value =
                            bf16x2_bits_to_float2(activation[local_token].words[sub]);
#pragma unroll
                        for (int local_row = 0; local_row < kRows; ++local_row) {
                            accumulators[local_row][local_token][(2 * pair) & kChainMask] =
                                fmaf(weights[local_row].x, value.x,
                                     accumulators[local_row][local_token][(2 * pair) & kChainMask]);
                            accumulators[local_row][local_token][(2 * pair + 1) & kChainMask] =
                                fmaf(weights[local_row].y, value.y,
                                     accumulators[local_row][local_token]
                                                 [(2 * pair + 1) & kChainMask]);
                        }
                    }
                }
            }
        } else {
            Fp8ActivationPack<Schedule::kValuesPerLane> activation[kTile];
            if constexpr (Schedule::kActivationAccess == Fp8SimtActivationAccess::SharedPhase) {
                __syncthreads();
#pragma unroll
                for (int local_token = 0; local_token < kTile; ++local_token) {
                    if (token0 + local_token < ActiveTokens) {
                        activation[local_token] = load_fp8_activation_pack<Schedule::kValuesPerLane>(
                            shared.activation + local_token * kValuesPerPhase +
                            lane * Schedule::kValuesPerLane);
                    }
                }
            } else {
#pragma unroll
                for (int local_token = 0; local_token < kTile; ++local_token) {
                    const int token = token0 + local_token;
                    if (token < ActiveTokens) {
                        activation[local_token] = load_fp8_activation_pack<Schedule::kValuesPerLane>(
                            activations +
                            static_cast<std::int64_t>(min(token, live_tokens - 1)) *
                                Geometry::kInputRows +
                            value_begin);
                    }
                }
            }

#pragma unroll
            for (int pair = 0; pair < Schedule::kValuesPerLane / 2; ++pair) {
                float2 weights[kRows];
#pragma unroll
                for (int local_row = 0; local_row < kRows; ++local_row) {
                    const std::uint32_t word   = row_codes[local_row].words[pair >> 1];
                    const std::uint16_t packed = static_cast<std::uint16_t>(word >> ((pair & 1) * 16));
                    weights[local_row]         = decode_fp8_e4m3x2(packed);
                }
#pragma unroll
                for (int local_token = 0; local_token < kTile; ++local_token) {
                    if (token0 + local_token >= ActiveTokens) { continue; }
                    const float2 value = bf16x2_bits_to_float2(activation[local_token].words[pair]);
#pragma unroll
                    for (int local_row = 0; local_row < kRows; ++local_row) {
                        accumulators[local_row][local_token][(2 * pair) & kChainMask] =
                            fmaf(weights[local_row].x, value.x,
                                 accumulators[local_row][local_token][(2 * pair) & kChainMask]);
                        accumulators[local_row][local_token][(2 * pair + 1) & kChainMask] =
                            fmaf(weights[local_row].y, value.y,
                                 accumulators[local_row][local_token][(2 * pair + 1) & kChainMask]);
                    }
                }
            }
        }

        if constexpr (Schedule::kActivationAccess == Fp8SimtActivationAccess::SharedPhase) {
            __syncthreads();
        }
    };

    // PDL (pdl.cuh): the codes of the first phases (up to 16 words per lane) are requested before
    // pdl_wait(), the activations after it. The FP32 order is unchanged.
    constexpr int kWordsPerPhase = kRows * Schedule::kValuesPerLane / 4;
    constexpr int kPreload       = std::min(kSlicePhases, std::max(1, 16 / kWordsPerPhase));
    pdl_trigger();
    Pack early[kPreload][kRows];
#pragma unroll
    for (int slice_phase = 0; slice_phase < kPreload; ++slice_phase) {
        load_phase(slice_phase, early[slice_phase], true);
    }
    pdl_wait();
    // Preload epilogue inputs (GrMix Xn, GrWrite X/inj) so DRAM/L2 latency hides behind weight math.
    const auto preloaded =
        simt_lane_preload<PairRows, kRows, kTile, Schedule::kKSplit>(
            output, row_policy, row_begin, token0, live_tokens, k_slice, lane);
#pragma unroll
    for (int slice_phase = 0; slice_phase < kPreload; ++slice_phase) {
        run_phase(slice_phase, early[slice_phase]);
    }
#pragma unroll Schedule::kPhaseUnroll
    for (int slice_phase = kPreload; slice_phase < kSlicePhases; ++slice_phase) {
        Pack row_codes[kRows];
        load_phase(slice_phase, row_codes, false);
        run_phase(slice_phase, row_codes);
    }

    static_assert(kTile <= 32);
    constexpr int kGroup         = output_row_group<Output>();
    constexpr int kUnitsPerToken = kRows / kGroup;
    constexpr int kTotalUnits    = kTile * kUnitsPerToken;
    constexpr bool kHasPreload   = !std::is_same_v<decltype(preloaded), const std::nullptr_t>;
    const Fp8RowScale scale{row_scales};

    float raw[kCount];
#pragma unroll
    for (int local_token = 0; local_token < kTile; ++local_token) {
#pragma unroll
        for (int local_row = 0; local_row < kRows; ++local_row) {
            float total = 0.0F;
#pragma unroll
            for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
                total += accumulators[local_row][local_token][chain];
            }
            raw[local_token * kRows + local_row] = total;
        }
    }

    if constexpr (Schedule::kKSplit > 1) {
        if constexpr (kUseSum4) {
            constexpr int kQuads = kCount / 4;
            float qsum[kQuads];
#pragma unroll
            for (int q = 0; q < kQuads; ++q) {
                qsum[q] = warp_sum4(raw[4 * q], raw[4 * q + 1], raw[4 * q + 2], raw[4 * q + 3], lane);
            }
            if ((lane & 7) == 0) {
                const int sub = lane >> 3;
#pragma unroll
                for (int q = 0; q < kQuads; ++q) {
                    ksplit_buf[k_slice][row_warp][4 * q + sub] = qsum[q];
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < kCount; ++i) {
                const float s = warp_sum(raw[i]);
                if (lane == 0) ksplit_buf[k_slice][row_warp][i] = s;
            }
        }
        __syncthreads();
        if (k_slice != 0) return;

        if constexpr (!PairRows && kGroup == 1 && kTotalUnits <= kWarpSize) {
            if (lane < kTotalUnits) {
                const int local_token = lane / kRows;
                const int local_row   = lane - local_token * kRows;
                const int token       = token0 + local_token;
                if (token < live_tokens) {
                    float total = ksplit_buf[0][row_warp][lane];
#pragma unroll
                    for (int slice = 1; slice < Schedule::kKSplit; ++slice) {
                        total += ksplit_buf[slice][row_warp][lane];
                    }
                    const int row = row_policy.weight_row(row_begin, local_row);
                    if constexpr (kHasPreload) {
                        output.store(row, token, total * scale(row), preloaded);
                    } else {
                        output.store(row, token, total * scale(row));
                    }
                }
            }
        } else if constexpr (!PairRows && kGroup == 4 && kTotalUnits <= kWarpSize) {
            if (lane < kTotalUnits) {
                const int local_token = lane / kUnitsPerToken;
                const int local_group = lane - local_token * kUnitsPerToken;
                const int token       = token0 + local_token;
                if (token < live_tokens) {
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int idx = local_token * kRows + local_group * 4 + i;
                        float total   = ksplit_buf[0][row_warp][idx];
#pragma unroll
                        for (int slice = 1; slice < Schedule::kKSplit; ++slice) {
                            total += ksplit_buf[slice][row_warp][idx];
                        }
                        v[i] = total * scale(row_policy.weight_row(row_begin, local_group * 4 + i));
                    }
                    const int group_row = row_policy.weight_row(row_begin, local_group * 4);
                    const float4 values = make_float4(v[0], v[1], v[2], v[3]);
                    if constexpr (kHasPreload) {
                        output.store_group4(group_row, token, values, preloaded);
                    } else {
                        output.store_group4(group_row, token, values);
                    }
                }
            }
        } else {
            const int token = token0 + lane;
            if (lane < kTile && token < live_tokens) {
                float row_totals[kRows];
#pragma unroll
                for (int local_row = 0; local_row < kRows; ++local_row) {
                    const int idx = lane * kRows + local_row;
                    float total   = ksplit_buf[0][row_warp][idx];
#pragma unroll
                    for (int slice = 1; slice < Schedule::kKSplit; ++slice) {
                        total += ksplit_buf[slice][row_warp][idx];
                    }
                    row_totals[local_row] = total;
                }
                finish_token<PairRows>(output, row_policy, scale, row_begin, token, row_totals);
            }
        }
    } else if constexpr (!PairRows && kGroup == 4 && kRows == 4 && kTile <= 8 &&
                         output_has_stream_mix<Output>()) {
        // Fast path for OutGrMix C2/C4/C8 (n8192_k256): lane (s * 8 + t) already owns stream s
        // for token t after warp_sum4. All 4 streams evaluate sigmoid + load 1 Xn in parallel,
        // then gather via shfl_down to preserve the exact bit-identical 4-term FMA order.
        float qsum[kTile];
#pragma unroll
        for (int q = 0; q < kTile; ++q) {
            qsum[q] = warp_sum4(raw[4 * q], raw[4 * q + 1], raw[4 * q + 2], raw[4 * q + 3], lane);
        }
        const int s           = lane >> 3;
        const int local_token = lane & 7;
        float val             = 0.0F;
#pragma unroll
        for (int q = 0; q < kTile; ++q) {
            if (local_token == q) val = qsum[q];
        }
        const int group_row = row_policy.weight_row(row_begin, 0);
        const int token     = token0 + local_token;
        float sig           = 0.0F;
        float xval          = 0.0F;
        if (local_token < kTile && token < live_tokens) {
            xval = output.load_stream_xn(group_row, token, s);
            sig  = sigmoid(val * scale(row_policy.weight_row(row_begin, s)));
        }
        const float sig1 = __shfl_down_sync(kFullWarpMask, sig, 8);
        const float x1   = __shfl_down_sync(kFullWarpMask, xval, 8);
        const float sig2 = __shfl_down_sync(kFullWarpMask, sig, 16);
        const float x2   = __shfl_down_sync(kFullWarpMask, xval, 16);
        const float sig3 = __shfl_down_sync(kFullWarpMask, sig, 24);
        const float x3   = __shfl_down_sync(kFullWarpMask, xval, 24);
        if (lane < kTile && token0 + lane < live_tokens) {
            float sum = sig * xval;
            sum       = fmaf(sig1, x1, sum);
            sum       = fmaf(sig2, x2, sum);
            sum       = fmaf(sig3, x3, sum);
            output.store_mix(group_row, token0 + lane, sum);
        }
    } else if constexpr (!PairRows && kGroup == 4 && kRows == 4 && kTile <= 8) {
        // Fast path for OutGrMix C2/C4/C8 (n8192_k256): 6 shuffles per token + 3 gather shuffles
        // + preloaded Xn in lane t.
        float qsum[kTile];
#pragma unroll
        for (int q = 0; q < kTile; ++q) {
            qsum[q] = warp_sum4(raw[4 * q], raw[4 * q + 1], raw[4 * q + 2], raw[4 * q + 3], lane);
        }
        float val = 0.0F;
        const int sub_t = lane & 7;
#pragma unroll
        for (int q = 0; q < kTile; ++q) {
            if (sub_t == q) val = qsum[q];
        }
        const float v0 = val;
        const float v1 = __shfl_down_sync(kFullWarpMask, val, 8);
        const float v2 = __shfl_down_sync(kFullWarpMask, val, 16);
        const float v3 = __shfl_down_sync(kFullWarpMask, val, 24);
        const int token = token0 + lane;
        if (lane < kTile && token < live_tokens) {
            const float4 values =
                make_float4(v0 * scale(row_policy.weight_row(row_begin, 0)),
                            v1 * scale(row_policy.weight_row(row_begin, 1)),
                            v2 * scale(row_policy.weight_row(row_begin, 2)),
                            v3 * scale(row_policy.weight_row(row_begin, 3)));
            const int group_row = row_policy.weight_row(row_begin, 0);
            if constexpr (kHasPreload) {
                output.store_group4(group_row, token, values, preloaded);
            } else {
                output.store_group4(group_row, token, values);
            }
        }
    } else if constexpr (!PairRows && kGroup == 1 && kRows == 4 && kTile <= 8) {
        // Fast path for KSplit=1 elementwise outputs (OutBf16, OutGrWrite): 6 shuffles per token,
        // zero extra broadcast shuffles, zero barriers; lane (r * 8 + t) directly owns (row r, token t).
        float qsum[kTile];
#pragma unroll
        for (int q = 0; q < kTile; ++q) {
            qsum[q] = warp_sum4(raw[4 * q], raw[4 * q + 1], raw[4 * q + 2], raw[4 * q + 3], lane);
        }
        const int local_row   = lane >> 3;
        const int local_token = lane & 7;
        float val             = 0.0F;
#pragma unroll
        for (int q = 0; q < kTile; ++q) {
            if (local_token == q) val = qsum[q];
        }
        const int token = token0 + local_token;
        if (local_token < kTile && token < live_tokens) {
            const int row = row_policy.weight_row(row_begin, local_row);
            if constexpr (kHasPreload) {
                output.store(row, token, val * scale(row), preloaded);
            } else {
                output.store(row, token, val * scale(row));
            }
        }
    } else {
        float totals[kCount];
#pragma unroll
        for (int i = 0; i < kCount; ++i) totals[i] = warp_sum(raw[i]);
        float row_totals[kRows];
#pragma unroll
        for (int local_token = 0; local_token < kTile; ++local_token) {
            if (lane == local_token) {
#pragma unroll
                for (int local_row = 0; local_row < kRows; ++local_row) {
                    row_totals[local_row] = totals[local_token * kRows + local_row];
                }
            }
        }
        const int token = token0 + lane;
        if (lane < kTile && token < live_tokens) {
            finish_token<PairRows>(output, row_policy, scale, row_begin, token, row_totals);
        }
    }
}

} // namespace qwengine::kernels::detail
