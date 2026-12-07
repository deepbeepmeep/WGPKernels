// Permuted GR up [8192,256] with the 4-row-group GR mix epilogue -> mix bf16 [T][2048].
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<8192, 256>;
constexpr auto kKind = LinearEpilogue::GrMix;
// K = 256 = 1 single phase of 256 (8 values per lane); 2 warps/CTA = 8 rows/CTA -> 1024 CTAs
// (6.02 CTAs/SM on 170-SM RTX 5090, eliminating the 2x SM load imbalance of 256 CTAs).
using Gemv = Fp8GemvSchedule<2, 4, 8, 1, Fp8CodeCache::Default, 1, 8>;
using C2   = Fp8SimtSchedule<2, 4, 8, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 8>;
using C4   = Fp8SimtSchedule<2, 4, 8, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 8>;
using C8   = Fp8SimtSchedule<2, 4, 8, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4>;
using C16  = Fp8SimtSchedule<8, 8, 8, 16, 1, Fp8SimtActivationAccess::SharedPhase,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    return launch_fp8_simt<Geometry, kKind, 16, C16>;
}
} // namespace

const Fp8ShapeEntry kFp8N8192K256{
    8192, 256, kKind, launch_fp8_a16_any<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 64, Fp8A8DefaultSchedule>,
    kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
