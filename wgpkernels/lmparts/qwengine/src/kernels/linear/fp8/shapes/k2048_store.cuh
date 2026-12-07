// One schedule set for the [N,2048] BF16-store projections (gdn.qkvz, qsa.qkv, ple.key,
// ple.value / mtp.fc_*): SIMT/GEMV (RW=2, RPW=4, VPL=16, KS=2 -> 128 threads, 1 KB smem, 2 phases)
// with identical per-token FP32 arithmetic across T <= 8, letting aux_stream (gdn.ab / idx_qk)
// co-schedule cleanly; K-split MMA for T=9..16 and tiled A16 GEMM for prefill.

#pragma once

#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail::k2048_store {

constexpr auto kKind = LinearEpilogue::StoreBf16;
using Gemv           = Fp8GemvSchedule<2, 4, 16, 1, Fp8CodeCache::Streaming, 2, 4, 2>;
using C2             = Fp8SimtSchedule<2, 4, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C4             = Fp8SimtSchedule<2, 4, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C8             = Fp8SimtSchedule<2, 4, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 2>;
using Tile8          = Fp8A16KSplitSchedule<8, 8, 2, Fp8A16KSplitCache::Default,
                                            Fp8A16KSplitCache::Streaming,
                                            Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile16         = Fp8A16KSplitSchedule<8, 16, 2>;

template <int N, bool MmaTile8 = false>
void launch_a16_tile(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>(call);
    if (call.tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>(call);
    if (call.tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>(call);
    if (call.tokens <= 8) {
        if constexpr (MmaTile8) {
            return launch_fp8_ksplit<Geometry, kKind, 8, Tile8>(call);
        } else {
            return launch_fp8_simt<Geometry, kKind, 8, C8>(call);
        }
    }
    return launch_fp8_ksplit<Geometry, kKind, 16, Tile16>(call);
}

// A16 for any T: SIMT/GEMV for T <= 8 (bit-exact across T=1..8), K-split for T <= 16, tiled A16 GEMM above.
template <int N, bool MmaTile8 = false>
void launch_a16(const Fp8Call& call) {
    if constexpr (N <= 2048) {
        launch_fp8_a16_narrow<Fp8Geometry<N, 2048>, kKind, launch_a16_tile<N, MmaTile8>>(call);
    } else {
        launch_fp8_a16_any<Fp8Geometry<N, 2048>, kKind, launch_a16_tile<N, MmaTile8>>(call);
    }
}

template <int N, int SmallLimit>
void launch_a8(const Fp8Call& call) {
    launch_fp8_a8<Fp8Geometry<N, 2048>, kKind, Fp8A8SmallTokenSchedule, SmallLimit,
                  Fp8A8DefaultSchedule>(call);
}

} // namespace qwengine::kernels::detail::k2048_store
