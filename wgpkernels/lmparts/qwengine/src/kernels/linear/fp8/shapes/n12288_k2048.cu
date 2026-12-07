// [12288,2048] BF16-store projection (gdn.qkvz); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N12288K2048{12288, 2048, k2048_store::kKind, k2048_store::launch_a16<12288>,
                                    k2048_store::launch_a8<12288, 32>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
