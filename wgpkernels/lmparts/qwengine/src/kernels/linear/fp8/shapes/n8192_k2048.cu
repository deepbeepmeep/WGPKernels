// [8192,2048] BF16-store projection (ple.key); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N8192K2048{8192, 2048, k2048_store::kKind, k2048_store::launch_a16<8192>,
                                   k2048_store::launch_a8<8192, 32>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
