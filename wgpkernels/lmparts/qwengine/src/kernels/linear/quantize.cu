// On-GPU startup weight quantization utilities:
//   - BF16 [N][K] -> FP8 E4M3FN row-scaled (codes [N][K], BF16 scales [N])
//   - BF16 [E][N][K] -> NVFP4 (group_size=16, packed E2M1 codes, E4M3 block scales, FP32 tensor scale_2)
#include "core/device.h"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr float kFp8Max = 448.0f;
constexpr float kFp4Max = 6.0f;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// One warp per row: computes row absmax, BF16 row scale = max(amax / 448, min_scale), and
// quantizes every element to E4M3FN (round-to-nearest-even, saturated).
__global__ void quantize_fp8_row_kernel(const __nv_bfloat16* __restrict__ src, std::int32_t n,
                                        std::int32_t k, std::uint8_t* __restrict__ codes,
                                        __nv_bfloat16* __restrict__ scales) {
    const int row  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= n) return;
    const __nv_bfloat16* in = src + static_cast<std::int64_t>(row) * k;
    float amax = 0.0f;
    for (int c = lane; c < k; c += 32) {
        amax = fmaxf(amax, fabsf(__bfloat162float(in[c])));
    }
    amax = warp_max(amax);
    // Keep scale finite and nonzero so 0 / scale == 0 (never NaN).
    const __nv_bfloat16 scale_bf16 = __float2bfloat16_rn(amax > 0.0f ? amax / kFp8Max : 1.0f);
    float scale_f = __bfloat162float(scale_bf16);
    if (scale_f == 0.0f) scale_f = 1.0e-30f;
    const float inv_scale = 1.0f / scale_f;
    if (lane == 0) scales[row] = amax > 0.0f ? scale_bf16 : __float2bfloat16_rn(0.0f);

    std::uint8_t* out = codes + static_cast<std::int64_t>(row) * k;
    for (int c = lane; c < k; c += 32) {
        const float q = __bfloat162float(in[c]) * inv_scale;
        const __nv_fp8_e4m3 e(q);
        out[c] = e.__x;
    }
}

__device__ __forceinline__ std::uint8_t quant_e2m1_pair(float lo, float hi) {
    // Blackwell sm_120a exact hardware round-to-nearest-even saturated conversion to E2M1x2.
    std::uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(packed & 0xffu);
}

// One CTA per expert: pass 1 finds expert amax -> weight_scale_2; pass 2 quantizes every 16-elem
// block into packed E2M1 codes [N][K/2] + E4M3 block scales [N][K/16].
// If `interleave_gate_up` is true, src[e] is [2*I][K] = gate[0..I-1] | up[0..I-1] and dst rows are
// written interleaved: dst row 2*i = gate[i], dst row 2*i+1 = up[i].
__global__ void quantize_nvfp4_experts_kernel(const __nv_bfloat16* __restrict__ src,
                                              std::int32_t experts, std::int32_t n, std::int32_t k,
                                              bool interleave_gate_up,
                                              std::uint8_t* __restrict__ codes,
                                              std::uint8_t* __restrict__ scales,
                                              float* __restrict__ factors) {
    __shared__ float s_max[8];
    const int e    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (e >= experts) return;

    const std::int64_t elems = static_cast<std::int64_t>(n) * k;
    const __nv_bfloat16* base = src + static_cast<std::int64_t>(e) * elems;

    float local_max = 0.0f;
    for (std::int64_t i = tid; i < elems; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(base[i])));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    float amax = 0.0f;
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_max[w]);
    const float factor = amax > 0.0f ? (amax / (kFp4Max * kFp8Max)) : 1.0f;
    if (tid == 0) factors[e] = factor;

    const int blocks_per_row = k / 16;
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * blocks_per_row;
    const int half_n = n / 2;
    std::uint8_t* c_base = codes + static_cast<std::int64_t>(e) * n * (k / 2);
    std::uint8_t* s_base = scales + static_cast<std::int64_t>(e) * n * blocks_per_row;

    for (std::int64_t blk = tid; blk < total_blocks; blk += blockDim.x) {
        const int src_row = static_cast<int>(blk / blocks_per_row);
        const int b       = static_cast<int>(blk - static_cast<std::int64_t>(src_row) * blocks_per_row);
        const int dst_row = interleave_gate_up
                                ? (src_row < half_n ? 2 * src_row : 2 * (src_row - half_n) + 1)
                                : src_row;
        const __nv_bfloat16* row_in = base + static_cast<std::int64_t>(src_row) * k + b * 16;
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(row_in[i]);
            bmax    = fmaxf(bmax, fabsf(vals[i]));
        }
        const float raw_s = (bmax > 0.0f && factor > 0.0f) ? (bmax / (kFp4Max * factor)) : 0.0f;
        const __nv_fp8_e4m3 s_fp8(raw_s);
        s_base[static_cast<std::int64_t>(dst_row) * blocks_per_row + b] = s_fp8.__x;
        const float eff_s = static_cast<float>(s_fp8) * factor;
        const float inv   = eff_s > 0.0f ? (1.0f / eff_s) : 0.0f;

        std::uint8_t* c_dst = c_base + static_cast<std::int64_t>(dst_row) * (k / 2) + b * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_dst[i] = quant_e2m1_pair(vals[2 * i] * inv, vals[2 * i + 1] * inv);
        }
    }
}

__global__ void quantize_fp8_block128_nvfp4_experts_kernel(
    const std::uint8_t* __restrict__ src_codes, const float* __restrict__ src_scale_inv,
    std::int32_t n, std::int32_t k, std::int32_t dst_row_stride, std::int32_t dst_row_offset,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
    float* __restrict__ factors) {
    const int e    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_max[8];

    const int scale_rows = n / 128;
    const int scale_cols = k / 128;
    const std::int64_t elems = static_cast<std::int64_t>(n) * k;
    const std::uint8_t* c_in = src_codes + static_cast<std::int64_t>(e) * elems;
    const float* s_in        = src_scale_inv + static_cast<std::int64_t>(e) * scale_rows * scale_cols;

    float local_max = 0.0f;
    for (std::int64_t i = tid; i < elems; i += blockDim.x) {
        const int r = static_cast<int>(i / k);
        const int c = static_cast<int>(i - static_cast<std::int64_t>(r) * k);
        __nv_fp8_e4m3 v;
        v.__x = c_in[i];
        const float sc = s_in[(r >> 7) * scale_cols + (c >> 7)];
        local_max      = fmaxf(local_max, fabsf(static_cast<float>(v) * sc));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    float amax = 0.0f;
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_max[w]);
    const float factor = amax > 0.0f ? (amax / (kFp4Max * kFp8Max)) : 1.0f;
    if (tid == 0) factors[e] = factor;

    const int blocks_per_row        = k / 16;
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * blocks_per_row;
    const std::int64_t dst_n        = static_cast<std::int64_t>(n) * dst_row_stride;
    std::uint8_t* c_base            = codes + static_cast<std::int64_t>(e) * dst_n * (k / 2);
    std::uint8_t* s_base            = scales + static_cast<std::int64_t>(e) * dst_n * blocks_per_row;

    for (std::int64_t blk = tid; blk < total_blocks; blk += blockDim.x) {
        const int src_row = static_cast<int>(blk / blocks_per_row);
        const int b       = static_cast<int>(blk - static_cast<std::int64_t>(src_row) * blocks_per_row);
        const int dst_row = src_row * dst_row_stride + dst_row_offset;
        const float sc    = s_in[(src_row >> 7) * scale_cols + (b >> 3)];
        const std::uint8_t* row_in = c_in + static_cast<std::int64_t>(src_row) * k + b * 16;
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            __nv_fp8_e4m3 v;
            v.__x   = row_in[i];
            vals[i] = static_cast<float>(v) * sc;
            bmax    = fmaxf(bmax, fabsf(vals[i]));
        }
        const float raw_s = (bmax > 0.0f && factor > 0.0f) ? (bmax / (kFp4Max * factor)) : 0.0f;
        const __nv_fp8_e4m3 s_fp8(raw_s);
        s_base[static_cast<std::int64_t>(dst_row) * blocks_per_row + b] = s_fp8.__x;
        const float eff_s = static_cast<float>(s_fp8) * factor;
        const float inv   = eff_s > 0.0f ? (1.0f / eff_s) : 0.0f;

        std::uint8_t* c_dst = c_base + static_cast<std::int64_t>(dst_row) * (k / 2) + b * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_dst[i] = quant_e2m1_pair(vals[2 * i] * inv, vals[2 * i + 1] * inv);
        }
    }
}

} // namespace

void quantize_bf16_to_fp8_row(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                              std::uint8_t* codes, __nv_bfloat16* scales, cudaStream_t stream) {
    if (n <= 0 || k <= 0) throw std::invalid_argument("quantize_bf16_to_fp8_row: invalid shape");
    constexpr int kWarpsPerBlock = 8;
    const int blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    quantize_fp8_row_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(src, n, k, codes, scales);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_nvfp4_experts(const __nv_bfloat16* src, std::int32_t experts, std::int32_t n,
                                    std::int32_t k, bool interleave_gate_up, std::uint8_t* codes,
                                    std::uint8_t* scales, float* factors, cudaStream_t stream) {
    if (experts <= 0 || n <= 0 || k <= 0 || (k % 16) != 0) {
        throw std::invalid_argument("quantize_bf16_to_nvfp4_experts: invalid shape");
    }
    quantize_nvfp4_experts_kernel<<<experts, 256, 0, stream>>>(
        src, experts, n, k, interleave_gate_up, codes, scales, factors);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_fp8_block128_to_nvfp4_experts(const std::uint8_t* src_codes,
                                            const float* src_scale_inv, std::int32_t experts,
                                            std::int32_t n, std::int32_t k,
                                            std::int32_t dst_row_stride,
                                            std::int32_t dst_row_offset, std::uint8_t* codes,
                                            std::uint8_t* scales, float* factors,
                                            cudaStream_t stream) {
    if (experts <= 0 || n <= 0 || k <= 0 || (n % 128) != 0 || (k % 128) != 0 ||
        dst_row_stride < 1 || dst_row_offset < 0 || dst_row_offset >= dst_row_stride) {
        throw std::invalid_argument("quantize_fp8_block128_to_nvfp4_experts: invalid shape");
    }
    quantize_fp8_block128_nvfp4_experts_kernel<<<experts, 256, 0, stream>>>(
        src_codes, src_scale_inv, n, k, dst_row_stride, dst_row_offset, codes, scales, factors);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
