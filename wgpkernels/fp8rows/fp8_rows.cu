// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// The kernel follows the structure of qwengine's row-scaled FP8 GEMV / SIMT kernels (Apache License 2.0, https://github.com/satellitedown/qwengine,
// src/kernels/linear/fp8/fp8_gemv.cuh and fp8_simt.cuh, themselves from cinference): warps that own four output rows each and split K between them, a
// lane per 16 codes of a phase, codes streamed past L1 and requested before the programmatic-dependent-launch wait, each code decoded once and
// multiplied with every token's activation by FP32 FMA. Rewritten for WanGP with the matrix size as launch arguments (their kernels are compiled per
// shape), float32 or BF16 activations and outputs, float32 or BF16 row scales.
//
// Linear of a row-scaled FP8 (E4M3) weight on the 1 to 16 activation rows of an LM's decoding or verification pass:
//   y[t][n] = scale[n] * sum_k e4m3(codes[n][k]) * x[t][k]
// Each product is exact in FP32 before the sum (an 8-bit weight times a 16-bit activation); a token's sum runs in one fixed order whatever the
// number of tokens: a row of a window gives the bits of that row computed alone, and repeated calls give the same bits. The weight is read once
// for all the tokens of a tile: verification rows cost a few percent each instead of a pass over the weight.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdint.h>

#if defined(_WIN32)
#define WGF_API extern "C" __declspec(dllexport)
#else
#define WGF_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kRowsPerWarp = 4, kRowWarps = 2, kKSplit = 2;
constexpr int kRowsPerBlock = kRowsPerWarp * kRowWarps, kThreads = 32 * kRowWarps * kKSplit;
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// 16 codes, read past L1 (a weight is read once a pass); issued before the wait: ptxas keeps a .cg load where it is written
__device__ __forceinline__ uint4 load_codes16(const uint8_t * p) {
    uint4 v;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 load_codes8(const uint8_t * p) {
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ float2 e4m3x2(uint32_t pair) {
    __nv_fp8x2_e4m3 value;
    value.__x = static_cast<__nv_fp8x2_storage_t>(pair);
    return static_cast<float2>(value);
}

// two activations of a 32-bit word (BF16) or two FP32 words
__device__ __forceinline__ float2 bf16x2(uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
}

// The activations of a lane for one phase: VPL values of token `x`, as VPL / 2 float pairs.
template<int VPL, int XT> __device__ __forceinline__ void load_activations(const void * x, float2 (&a)[VPL / 2]) {
    if constexpr (XT == 0) {  // BF16: VPL * 2 bytes
        const uint32_t * words = static_cast<const uint32_t *>(x);
#pragma unroll
        for (int chunk = 0; chunk < VPL / 8; ++chunk) {
            const uint4 v = *reinterpret_cast<const uint4 *>(words + 4 * chunk);
            a[4 * chunk]     = bf16x2(v.x);
            a[4 * chunk + 1] = bf16x2(v.y);
            a[4 * chunk + 2] = bf16x2(v.z);
            a[4 * chunk + 3] = bf16x2(v.w);
        }
    } else {  // FP32: VPL * 4 bytes
        const float4 * values = static_cast<const float4 *>(x);
#pragma unroll
        for (int chunk = 0; chunk < VPL / 4; ++chunk) {
            const float4 v = values[chunk];
            a[2 * chunk]     = make_float2(v.x, v.y);
            a[2 * chunk + 1] = make_float2(v.z, v.w);
        }
    }
}

// TILE: tokens a block computes (1, 2, 4 or 8); VPL: codes a lane reads a phase (16, or 8 for K that is not a multiple of 512);
// XT / OT: 0 BF16, 1 FP32 activations / outputs. grid: (ceil(N / 8), ceil(T / TILE)).
template<int TILE, int VPL, int XT, int OT>
__global__ void __launch_bounds__(kThreads) fp8_rows_kernel(const void * __restrict__ x, long long x_stride, const uint8_t * __restrict__ codes, const void * __restrict__ scales, int scale_bf16,
                                                            void * __restrict__ out, int N, int K, int T) {
    __shared__ float partial[kRowWarps][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row_warp = warp % kRowWarps, k_slice = warp / kRowWarps;
    const int row0 = blockIdx.x * kRowsPerBlock + row_warp * kRowsPerWarp, token0 = blockIdx.y * TILE;
    const int phases = K / (32 * VPL), first = k_slice ? (phases + 1) / 2 : 0, last = k_slice ? phases : (phases + 1) / 2;  // this warp's share of K
    constexpr int kXBytes = XT == 0 ? 2 : 4;
    float acc[kRowsPerWarp][TILE];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
        for (int t = 0; t < TILE; ++t) acc[r][t] = 0.0f;

    uint32_t words[kRowsPerWarp][VPL / 4];
    const auto load_phase = [&](int phase) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = min(row0 + r, N - 1);  // rows past N repeat the last one: computed, not stored
            const uint8_t * p = codes + (long long)row * K + (long long)phase * 32 * VPL + lane * VPL;
            if constexpr (VPL == 16) {
                const uint4 v = load_codes16(p);
                words[r][0] = v.x; words[r][1] = v.y; words[r][2] = v.z; words[r][3] = v.w;
            } else {
                const uint2 v = load_codes8(p);
                words[r][0] = v.x; words[r][1] = v.y;
            }
        }
    };
    pdl_trigger();
    if (first < last) load_phase(first);  // the first codes are on their way while the kernels before end
    pdl_wait();
    for (int phase = first; phase < last; ++phase) {
        if (phase != first) load_phase(phase);
        float2 w[kRowsPerWarp][VPL / 2];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
            for (int p = 0; p < VPL / 2; ++p) w[r][p] = e4m3x2((words[r][p >> 1] >> (16 * (p & 1))) & 0xffffu);
#pragma unroll
        for (int t = 0; t < TILE; ++t) {
            const int token = min(token0 + t, T - 1);  // tokens past T repeat the last one
            float2 a[VPL / 2];
            load_activations<VPL, XT>(static_cast<const char *>(x) + ((long long)token * x_stride + (long long)phase * 32 * VPL + lane * VPL) * kXBytes, a);
#pragma unroll
            for (int p = 0; p < VPL / 2; ++p)
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) acc[r][t] = fmaf(w[r][p].y, a[p].y, fmaf(w[r][p].x, a[p].x, acc[r][t]));
        }
    }
    // each lane ends with the warp's totals; the two K halves of a row meet in shared memory, always in the same order
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
        for (int t = 0; t < TILE; ++t)
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) acc[r][t] += __shfl_xor_sync(kFull, acc[r][t], offset);
    float mine = 0.0f;  // lane r * TILE + t finishes row r of token t
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
        for (int t = 0; t < TILE; ++t)
            if (lane == r * TILE + t) mine = acc[r][t];
    if (k_slice == 1) partial[row_warp][lane] = mine;
    __syncthreads();
    if (k_slice == 0 && lane < kRowsPerWarp * TILE) {
        const int row = row0 + lane / TILE, token = token0 + lane % TILE;
        if (row < N && token < T) {
            const float scale = scale_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16 *>(scales)[row]) : static_cast<const float *>(scales)[row];
            const float y = (mine + partial[row_warp][lane]) * scale;
            if constexpr (OT == 0) static_cast<__nv_bfloat16 *>(out)[(long long)token * N + row] = __float2bfloat16_rn(y);
            else static_cast<float *>(out)[(long long)token * N + row] = y;
        }
    }
}

template<int TILE, int VPL, int XT, int OT>
cudaError_t launch(const void * x, long long x_stride, const uint8_t * codes, const void * scales, int scale_bf16, void * out, int N, int K, int T, cudaStream_t stream, int pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3((N + kRowsPerBlock - 1) / kRowsPerBlock, (T + TILE - 1) / TILE);
    config.blockDim = dim3(kThreads);
    config.stream = stream;
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attribute;
    config.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&config, fp8_rows_kernel<TILE, VPL, XT, OT>, x, x_stride, codes, scales, scale_bf16, out, N, K, T);
}

template<int VPL, int XT, int OT>
cudaError_t dispatch(const void * x, long long x_stride, const uint8_t * codes, const void * scales, int scale_bf16, void * out, int N, int K, int T, cudaStream_t stream, int pdl) {
    if (T == 1) return launch<1, VPL, XT, OT>(x, x_stride, codes, scales, scale_bf16, out, N, K, T, stream, pdl);
    if (T == 2) return launch<2, VPL, XT, OT>(x, x_stride, codes, scales, scale_bf16, out, N, K, T, stream, pdl);
    if (T <= 4) return launch<4, VPL, XT, OT>(x, x_stride, codes, scales, scale_bf16, out, N, K, T, stream, pdl);
    return launch<8, VPL, XT, OT>(x, x_stride, codes, scales, scale_bf16, out, N, K, T, stream, pdl);
}

}  // namespace

WGF_API int wgf_abi(void) { return 1; }

// x: [tokens] rows of k values, x_stride values apart (BF16: x_dtype 0, FP32: 1), 16-byte aligned rows; codes: E4M3 [n][k], rows 16-byte aligned;
// scales: [n] FP32 (scale_dtype 1) or BF16 (0); out: [tokens][n] BF16 (out_dtype 0) or FP32 (1). k: a multiple of 256; tokens: 1 to 16.
// pdl: launched as a programmatic dependent of the stream's last kernel (it reads x after that kernel ends). Returns a cudaError_t, or -1 for a
// shape it does not serve.
WGF_API int wgf_rows(const void * x, int x_dtype, long long x_stride, int tokens, const uint8_t * codes, const void * scales, int scale_dtype, int n, int k, void * out, int out_dtype,
                     void * stream, int pdl) {
    if (tokens < 1 || tokens > 16 || n < 1 || k < 256 || k % 256 || (x_dtype | out_dtype | scale_dtype) & ~1) return -1;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int bf16_scale = scale_dtype == 0;
#define WGF_CASE(VPL) \
    if (x_dtype == 0 && out_dtype == 0) return (int)dispatch<VPL, 0, 0>(x, x_stride, codes, scales, bf16_scale, out, n, k, tokens, s, pdl); \
    if (x_dtype == 0 && out_dtype == 1) return (int)dispatch<VPL, 0, 1>(x, x_stride, codes, scales, bf16_scale, out, n, k, tokens, s, pdl); \
    if (x_dtype == 1 && out_dtype == 0) return (int)dispatch<VPL, 1, 0>(x, x_stride, codes, scales, bf16_scale, out, n, k, tokens, s, pdl); \
    return (int)dispatch<VPL, 1, 1>(x, x_stride, codes, scales, bf16_scale, out, n, k, tokens, s, pdl);
    if (k % 512 == 0) { WGF_CASE(16) }
    WGF_CASE(8)
#undef WGF_CASE
}
