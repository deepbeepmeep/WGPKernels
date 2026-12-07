// [9216,2048] BF16-store projection (qsa.qkv); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N9216K2048{9216, 2048, k2048_store::kKind, k2048_store::launch_a16<9216>,
                                   k2048_store::launch_a8<9216, 32>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
