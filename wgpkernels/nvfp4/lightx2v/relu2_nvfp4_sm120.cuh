// From WanGP's build of LightX2V's lightx2v_kernel (lightx2v_kernel/csrc/moe/relu2_nvfp4_sm120.cu, moe_ops 0.0.4): the kernels unchanged; the PyTorch
// operator around them is replaced by WGPKernels' C interface (../nvfp4.cu).
// Copyright (c) 2026 DeepBeepMeep. Apache-2.0.
// Single-token NVFP4 expert GEMV on Blackwell. Native FP4x2 unpack, BF16 input,
// FP32 squared ReLU and down projection. No activation quantization or expanded weight buffer.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace relu2_decode {
constexpr int hidden = 2688, intermediate = 1856, slots = 6, warps = 8;

template<bool Up, typename Index>
__global__ void project(const void* input, const Index* ids, const float* probabilities, const int64_t* table,
                        int stride, int experts, float* result) {
    constexpr int cols = Up ? hidden : intermediate, rows = Up ? intermediate : hidden;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.x * warps + warp;
    int slot = blockIdx.y, e = int(ids[slot]);
    float v = 0.f;
    if (e >= 0 && e < experts) {
        const auto* p = table + e * stride;
        const auto* w = reinterpret_cast<const uint16_t*>(p[Up ? 0 : 1]);
        if (w) {
            w += row * (cols / 4);
            const auto* scale = reinterpret_cast<const uint8_t*>(p[Up ? 2 : 3]) + row * (cols / 16);
            #pragma unroll
            for (int step = 0; step < (cols + 127) / 128; ++step) {
                int col = step * 128 + lane * 4;
                if (col < cols) {
                    uint16_t bits = w[col / 4];
                    float2 a = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(bits & 255, __NV_E2M1)));
                    float2 b = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(bits >> 8, __NV_E2M1)));
                    float block = __half2float(__half(__nv_cvt_fp8_to_halfraw(scale[col / 16], __NV_E4M3)));
                    float4 x;
                    if constexpr (Up) {
                        const auto* src = static_cast<const __nv_bfloat162*>(input) + col / 2;
                        float2 lo = __bfloat1622float2(src[0]), hi = __bfloat1622float2(src[1]);
                        x = {lo.x, lo.y, hi.x, hi.y};
                    } else {
                        x = static_cast<const float4*>(input)[(slot * cols + col) / 4];
                    }
                    float dot = __fadd_rn(__fadd_rn(__fadd_rn(a.x * x.x, a.y * x.y), b.x * x.z), b.y * x.w);
                    v = __fadd_rn(v, dot * block);
                }
            }
            #pragma unroll
            for (int delta = 16; delta; delta /= 2)
                v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, delta));
            if (lane == 0) {
                v *= *reinterpret_cast<const float*>(p[Up ? 4 : 5]);
                if constexpr (Up) { v = fmaxf(v, 0.f); v *= v; }
                else v *= probabilities[slot];
            }
        }
    }
    if (lane == 0) result[slot * rows + row] = v;
}

__global__ void sum_slots(const float* parts, float* out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0;
    #pragma unroll
    for (int k = 0; k < slots; ++k) sum += parts[k * hidden + col];
    out[col] = sum;
}

}  // namespace relu2_decode
