// MTP draft head [N,2048] -> FP32 logits (draft-vocabulary rows of lm_head).
#include "kernels/linear/fp8/fp8_launch.cuh"

#include <stdexcept>

namespace qwengine::kernels::detail {
namespace {
constexpr auto kKind = LinearEpilogue::StoreF32;
using Gemv     = Fp8GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>;
using KSplit8  = Fp8A16KSplitSchedule<8, 8, 1>;
using KSplit16 = Fp8A16KSplitSchedule<8, 16, 1>;

template <std::int32_t N>
void launch_a16_n(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>(call);
    if (call.tokens <= 8) return launch_fp8_ksplit<Geometry, kKind, 8, KSplit8>(call);
    if (call.tokens <= 16) return launch_fp8_ksplit<Geometry, kKind, 16, KSplit16>(call);
    throw std::invalid_argument("draft head: at most 16 columns");
}
} // namespace

const Fp8ShapeEntry kFp8N32768K2048{32768, 2048, kKind, launch_a16_n<32768>, nullptr, kFp8AutoNeverA8};
const Fp8ShapeEntry kFp8N49152K2048{49152, 2048, kKind, launch_a16_n<49152>, nullptr, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
