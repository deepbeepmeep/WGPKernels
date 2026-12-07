// Modified for qwengine from cinference:src/ops/common/warp.cuh @ 383e5db. See NOTICE.
#pragma once

#include <cuda_runtime.h>

namespace qwengine::kernels {

inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

// Bit-exact 4-way warp butterfly sum: identical IEEE-754 pairwise tree to four warp_sum() calls
// (offsets 16, 8, 4, 2, 1) using 6 shuffles instead of 20. Lanes 8*r..8*r+7 receive warp_sum(v_r).
__device__ __forceinline__ float warp_sum4(float v0, float v1, float v2, float v3, int lane,
                                           unsigned mask = kFullWarpMask) {
    const bool upper16 = (lane & 16) != 0;
    const float pair0  = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1  = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8  = (lane & 8) != 0;
    float sum          = (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(mask, sum, 4);
    sum += __shfl_xor_sync(mask, sum, 2);
    sum += __shfl_xor_sync(mask, sum, 1);
    return sum;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

} // namespace qwengine::kernels
