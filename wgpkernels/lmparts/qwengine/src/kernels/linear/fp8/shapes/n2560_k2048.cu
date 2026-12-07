// [2560,2048] BF16-store projection (DFlash2 fused qkv_proj).
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N2560K2048{2560, 2048, k2048_store::kKind, k2048_store::launch_a16<2560, true>,
                                   k2048_store::launch_a8<2560, 128>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
