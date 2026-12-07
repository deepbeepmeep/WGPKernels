// Shared-expert down [2048,512] scaled by sigmoid(shared gate logit) -> FP32.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<2048, 512>;
constexpr auto kKind = LinearEpilogue::SharedScale;
// K = 512 = 4 phases of 128 (4 values per lane, identical FP32 K-order to baseline);
// 2 row warps x 2 rows = 512 CTAs saturating all 170 SMs.
using Gemv = Fp8GemvSchedule<2, 2, 4, 1, Fp8CodeCache::Default, 4, 4, 1>;
using C2   = Fp8SimtSchedule<2, 2, 4, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C4   = Fp8SimtSchedule<2, 2, 4, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C8   = Fp8SimtSchedule<2, 2, 4, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C16  = Fp8SimtSchedule<2, 2, 4, 16, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 1>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    return launch_fp8_simt<Geometry, kKind, 16, C16>;
}
} // namespace

const Fp8ShapeEntry kFp8N2048K512{
    2048, 512, kKind, launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 128, Fp8A8DefaultSchedule>,
    kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
