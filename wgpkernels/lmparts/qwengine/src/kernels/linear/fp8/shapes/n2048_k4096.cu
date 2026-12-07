// [2048,4096] with the GR residual-stream write (gdn.out / qsa.o).
// 256-CTA SIMT/GEMV (8 rows/CTA, KSplit=4) saturates all 170 SMs on RTX 5090 (vs 128-CTA KSplit
// MMA) with identical per-token FP32 accumulation across T=1..8 and OutGrWrite preload.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<2048, 4096>;
constexpr auto kKind = LinearEpilogue::GrWrite;

using Gemv = Fp8GemvSchedule<2, 4, 16, 1, Fp8CodeCache::Streaming, 2, 2, 4>;
using C2   = Fp8SimtSchedule<2, 4, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C4   = Fp8SimtSchedule<2, 4, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C8   = Fp8SimtSchedule<2, 4, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using Tile8  = Fp8A16KSplitSchedule<8, 8, 2, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile16 = Fp8A16KSplitSchedule<8, 16, 1, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    return launch_fp8_ksplit<Geometry, kKind, 16, Tile16>;
}
} // namespace

const Fp8ShapeEntry kFp8N2048K4096{
    2048, 4096, kKind, launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8DefaultSchedule>,
    kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
