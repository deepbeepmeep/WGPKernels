// NVFP4 GPU-resident MoE decode/verify kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/moe/moe.cu (Apache-2.0) for Qwen4-35B-A3B:
//   H = 2048, I = 512, E = 256, TOPK = 8, MAXM = 8.
//   Separate gate_factor / up_factor per expert via lane row-parity (g & 1).
//   Standard SwiGLU (silu(gate) * up) and fused y_shared + 4-stream GR residual write.
// Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Modified by DeepBeepMeep for WGPKernels (2026): compiles below sm_100 (no E2M1 conversion there: the experts' kernels are then not launched, lm_arch.h);
// no dependent launch attribute for an image without griddepcontrol.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr int H = dims::kHidden;            // 2048
constexpr int I = dims::kExpertInter;       // 512
constexpr int E = dims::kExperts;           // 256
constexpr int TOPK = dims::kTopK;           // 8
constexpr int MAXM = dims::kMaxStepTokens;  // 8
constexpr int TILE = 16;                    // weight rows per block
constexpr int UP_WARPS = 4;                 // 4 warps x 4 strided pipelined 128-col chunks = H
constexpr int UP_ITERS = (H / 128) / UP_WARPS;
constexpr int DOWN_GROUPS = I / 128;        // 4 column groups of W2
constexpr int DOWN_PAR = 4;                 // 4 experts in flight per round
constexpr int DOWN_WARPS = DOWN_GROUPS * DOWN_PAR;  // 16 warps (512 threads)

static_assert(H == 2048 && I == 512 && E == 256 && TOPK == 8 && MAXM == 8);

constexpr l2::Evict WEIGHT_L2 = l2::Evict::first;

__device__ __forceinline__ uint4 ld_stream(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint16_t ld_scale2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ uint4 ld_dep(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int ld_dep(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_dep(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

struct ChunkNvfp4 {
    uint4 q;           // 32 E2M1 codes (even element in low nibble)
    std::uint16_t s;   // 2 E4M3 block scales (16 elements each)
};

__device__ __forceinline__ ChunkNvfp4 load_chunk(const std::uint8_t* codes,
                                                 const std::uint8_t* scales, int c,
                                                 std::uint64_t pol) {
    ChunkNvfp4 ch;
    ch.q = ld_stream(codes + 16 * c, pol);
    ch.s = ld_scale2(scales + 2 * c, pol);
    return ch;
}

__device__ __forceinline__ std::uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
    std::uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

#if defined(QWENGINE_E2M1_VIA_F16)
// WanGP: assemblers without cvt.rn.bf16x2.e2m1x2 (CUDA 13.1) decode E2M1 to FP16 pairs; decode_nvfp4 scales them in FP16 (exact: 7 significant
// bits) and converts each product to BF16.
__device__ __forceinline__ void f16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&b)[4]) {
#if WGL_BLACKWELL
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
#else  // no E2M1 conversion below sm_100: the experts' kernels are not launched there (lm_arch.h)
    b[0] = b[1] = b[2] = b[3] = w;
#endif
}
#else
__device__ __forceinline__ void bf16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&b)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
}
#endif

// Native Blackwell NVFP4 -> BF16x2 decode without per-element global factor (hoisted to epilogue):
// E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, which is 100% exact in BF16 (8 sig bits).
// Compiles to 1x F2FP.BF16.E2M1.UNPACK_B + 1x HMUL2.BF16 per pair (2 insts vs 7 insts).
__device__ __forceinline__ void decode_nvfp4(const ChunkNvfp4& ch, std::uint32_t (&o)[16]) {
    const std::uint32_t s2 = f16x2_from_e4m3x2(ch.s);
    const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&s2));
    const std::uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#if defined(QWENGINE_E2M1_VIA_F16)
    const __half2 slo = __float2half2_rn(sf.x);
    const __half2 shi = __float2half2_rn(sf.y);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
        const __half2 sc = w < 2 ? slo : shi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h[b]), sc));
            const __nv_bfloat162 cs = __floats2bfloat162_rn(f.x, f.y);
            o[4 * w + b] = *reinterpret_cast<const std::uint32_t*>(&cs);
        }
    }
#else
    const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x);
    const __nv_bfloat162 shi = __float2bfloat162_rn(sf.y);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t h[4];
        bf16x2_from_e2m1x4(words[w], h);
        const __nv_bfloat162 sc = w < 2 ? slo : shi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __nv_bfloat162 cs = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h[b]), sc);
            o[4 * w + b] = *reinterpret_cast<const std::uint32_t*>(&cs);
        }
    }
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Frag {
    ChunkNvfp4 r0, r1;
    std::uint32_t x[16];
};

template <int K>
__device__ __forceinline__ void load_w(Frag& f, const std::uint8_t* codes,
                                       const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2, SB = K / 16;
    f.r0 = load_chunk(codes, scales, c, pol);
    f.r1 = load_chunk(codes + 8 * CB, scales + 8 * SB, c, pol);
}

__device__ __forceinline__ void load_x(Frag& f, const __nv_bfloat16* xrow, int c) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = ld_dep(xp + 16 * v);
            f.x[4 * v] = q.x, f.x[4 * v + 1] = q.y, f.x[4 * v + 2] = q.z, f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

// pdl_wait / pdl_trigger / pdl_coherent / pdl_load_settled come from kernels/common/pdl.cuh.

__device__ __forceinline__ void mma_frag(const Frag& f, float (&d)[4]) {
    std::uint32_t a[16], b[16];
    decode_nvfp4(f.r0, a);
    decode_nvfp4(f.r1, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[2 * i], f.x[2 * i + 1]);
    }
}

__device__ __forceinline__ std::uint64_t slot_mask(int e, int lo, int hi) {
    const std::uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const std::uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return std::uint64_t(m0) | (std::uint64_t(m1) << 32);
}

// --------------------------------------------------------------------------------------- router
// One warp per token: FP32 softmax over 256 logits, top-8 (ties -> lower id), renormalize.

__global__ __launch_bounds__(32) void moe_route_decode_kernel(const float* __restrict__ logits,
                                                              std::int32_t ld, std::int32_t M,
                                                              std::int32_t* __restrict__ idx,
                                                              float* __restrict__ wts) {
    // moe_up_decode waits on pdl_wait() before touching idx, so triggering early lets its CTAs
    // schedule onto SMs while router_gemv completes and softmax/top-8 runs.
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    pdl_wait();
    if (t >= M) return;
    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;

    std::uint64_t keys[8];
    std::uint64_t my_best = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float prob = p[i] * inv_sum;
        const std::uint64_t key = score_id_order_key(prob, lane + i * 32);
        keys[i] = key;
        if (key > my_best) my_best = key;
    }

    int sel_e[TOPK];
    float sel_w[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        std::uint64_t win = my_best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, win, o);
            if (other > win) win = other;
        }
        sel_e[k] = id_from_order_key(win);
        sel_w[k] = score_from_order_key(win);
        if (my_best == win) {
            std::uint64_t next = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            idx[t * TOPK + k] = sel_e[k];
            wts[t * TOPK + k] = sel_w[k] * inv_w;
        }
    }
}

// --------------------------------------------------------------------------------------- moe_up

__global__ void __launch_bounds__(UP_WARPS * 32, UP_WARPS == 4 ? 6 : (UP_WARPS == 8 ? 4 : 2))
moe_up_decode_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                     const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws,
                     const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                     int M, __nv_bfloat16* __restrict__ out) {
    constexpr int K = H, R = 2 * I;
    constexpr int CB = K / 2, SB = K / 16;
    __shared__ float red[UP_WARPS][32][4];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const std::uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    const __nv_bfloat16* xrow = on ? x + static_cast<std::size_t>(g) * K : nullptr;
    const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    const std::uint8_t* wrow = w + row * CB;
    const std::uint8_t* wsrow = ws + row * SB;

    Frag nxt;
    load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    load_x(nxt, xrow, 4 * warp + t);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const Frag cur = nxt;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            load_w<K>(nxt, wrow, wsrow, cn, wpol);
            load_x(nxt, xrow, cn);
        }
        mma_frag(cur, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1);
            const int p1 = p0 + 4;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            std::uint32_t km0 = n0 < M ? std::uint32_t(mask >> (8 * n0)) & 0xffu : 0u;
            if (km0) {
                const __nv_bfloat16 a0 = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                const __nv_bfloat16 a2 = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                while (km0) {
                    const int k = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                    out[base + p0] = a0;
                    out[base + p1] = a2;
                }
            }
            std::uint32_t km1 = n1 < M ? std::uint32_t(mask >> (8 * n1)) & 0xffu : 0u;
            if (km1) {
                const __nv_bfloat16 a1 = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                const __nv_bfloat16 a3 = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                while (km1) {
                    const int k = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                    out[base + p0] = a1;
                    out[base + p1] = a3;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------- moe_down

template <int MaxM>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
moe_down_combine_decode_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
                               const float* __restrict__ wts, const std::uint8_t* __restrict__ w,
                               const std::uint8_t* __restrict__ ws,
                               const float* __restrict__ wfactor, int M,
                               const float* __restrict__ y_shared, const float* __restrict__ inj,
                               float* __restrict__ X) {
    constexpr int K = I, R = H;
    constexpr int CB = K / 2, SB = K / 16;
    constexpr int kPartStages = 2;
    constexpr int kYbufStride = TILE + 2;  // 18 floats -> 8*18=144=16 mod 32 -> zero bank conflicts on epilogue reads
    __shared__ float part[kPartStages][DOWN_WARPS][32][4];
    __shared__ float ybuf[MaxM][TOPK][kYbufStride];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ unsigned long long umask[TOPK * MaxM];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        // idx is read ahead of pdl_wait() so W2 weights prefetch over moe_up; gpu-scope loads
        // bypass stale L1 lines from the previous layer (see pdl.cuh).
        const int lo = lane < nslots ? pdl_load_settled(idx + lane) : -1;
        const int hi = (MaxM > 4 && lane + 32 < nslots) ? pdl_load_settled(idx + lane + 32) : -1;
        std::uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const std::uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) uexp[u] = e, umask[u] = mask;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS, c = 4 * (warp % DOWN_GROUPS) + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t kmask = g < M ? std::uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return kmask ? act + (static_cast<std::size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load = [&](int u, Frag& f) {
        const int e = uexp[u];
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        load_w<K>(f, w + row * CB, ws + row * SB, c, wpol);
    };

    Frag nxt;
    if (p < U) load(p, nxt);
    pdl_wait();
    // Next layer's gr_norm_down only reads immutable weights before its own pdl_wait(); triggering
    // here overlaps its 2.5 MB weight prefetch with our entire W2 reduction loop.
    pdl_trigger();
    if (p < U) load_x(nxt, xrow(p), c);

    // Preload epilogue inputs (y_shared, inj, X[0..3]) so DRAM/L2 latency hides behind the W2 loop.
    float pre_ys = 0.f, pre_i0 = 0.f, pre_i1 = 0.f, pre_i2 = 0.f, pre_i3 = 0.f;
    float pre_x0 = 0.f, pre_x1 = 0.f, pre_x2 = 0.f, pre_x3 = 0.f;
    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1);
        const int n = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        if (y_shared != nullptr) {
            pre_ys = ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
        }
        const float* injp = inj + static_cast<std::size_t>(n) * 4;
        pre_i0 = ld_dep(injp + 0);
        pre_i1 = ld_dep(injp + 1);
        pre_i2 = ld_dep(injp + 2);
        pre_i3 = ld_dep(injp + 3);
        const float* xbase = pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
        pre_x0 = xbase[0 * H];
        pre_x1 = xbase[1 * H];
        pre_x2 = xbase[2 * H];
        pre_x3 = xbase[3 * H];
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int st = kPartStages > 1 ? stage : 0;
        const Frag cur = nxt;
        const int u = base + p;
        if (u + DOWN_PAR < U) load(u + DOWN_PAR, nxt), load_x(nxt, xrow(u + DOWN_PAR), c);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            const int uu = base + pp;
            const float wf = wfactor[uexp[uu]];
            const std::uint64_t um = umask[uu];
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= wf;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            if (n0 < MaxM) {
                std::uint32_t km0 = std::uint32_t(um >> (8 * n0)) & 0xffu;
                while (km0) {
                    const int k = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    ybuf[n0][k][g]     = s[0];
                    ybuf[n0][k][g + 8] = s[2];
                }
            }
            if (n1 < MaxM) {
                std::uint32_t km1 = std::uint32_t(um >> (8 * n1)) & 0xffu;
                while (km1) {
                    const int k = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    ybuf[n1][k][g]     = s[1];
                    ybuf[n1][k][g + 8] = s[3];
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1);
        const int n = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            acc = fmaf(ld_dep(wts + sl), ybuf[n][k][r], acc);
        }
        if (y_shared != nullptr) acc += pre_ys;
        float* xbase = X + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
        xbase[0 * H] = fmaf(pre_i0, acc, pre_x0);
        xbase[1 * H] = fmaf(pre_i1, acc, pre_x1);
        xbase[2 * H] = fmaf(pre_i2, acc, pre_x2);
        xbase[3 * H] = fmaf(pre_i3, acc, pre_x3);
    }
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

template <typename... Params, typename... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, int threads, bool pdl, cudaStream_t stream,
                Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl && wgl::sm90() ? 1 : 0;  // WanGP: an image without griddepcontrol takes ordinary launches
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

}  // namespace

std::size_t moe_decode_workspace_bytes() {
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * MAXM * TOPK);
    off = align_up<256>(off + sizeof(float) * MAXM * TOPK);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * MAXM * TOPK * I);
    return off;
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base) {
    auto* p = static_cast<std::uint8_t*>(base);
    MoeDecodeWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * MAXM * TOPK);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * MAXM * TOPK);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    return ws;
}

void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_route_decode: M must be in 1..8");
    require(router_logits && idx && wts, "moe_route_decode: null pointer");
    require(router_ld >= E, "moe_route_decode: router_ld < 256");
    launch_pdl(moe_route_decode_kernel, dim3(static_cast<unsigned>(M)), 32, /*pdl=*/true, stream,
               router_logits, router_ld, M, idx, wts);
}

void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_up_decode: M must be in 1..8");
    require(x && idx && experts.w13 && experts.w13_scale && experts.w13_gate_factor &&
                experts.w13_up_factor && act,
            "moe_up_decode: null pointer");
    const dim3 grid(2 * I / TILE, M * TOPK);
    launch_pdl(moe_up_decode_kernel, grid, UP_WARPS * 32, pdl, stream, x, idx, experts.w13,
               experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, int(M), act);
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_down_combine_decode: M must be in 1..8");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && inj && X,
            "moe_down_combine_decode: null pointer");
    if (M <= 4) {
        launch_pdl(moe_down_combine_decode_kernel<4>, dim3(H / TILE), DOWN_WARPS * 32, pdl, stream,
                   act, idx, wts, experts.w2, experts.w2_scale, experts.w2_factor, int(M), y_shared,
                   inj, X);
    } else {
        launch_pdl(moe_down_combine_decode_kernel<MAXM>, dim3(H / TILE), DOWN_WARPS * 32, pdl,
                   stream, act, idx, wts, experts.w2, experts.w2_scale, experts.w2_factor, int(M),
                   y_shared, inj, X);
    }
}

}  // namespace qwengine::kernels
