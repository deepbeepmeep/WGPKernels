// [2048,2048] BF16-store projection (ple.value, mtp.fc_embedding, mtp.fc_hidden); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N2048K2048{2048, 2048, k2048_store::kKind, k2048_store::launch_a16<2048>,
                                   k2048_store::launch_a8<2048, 128>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
