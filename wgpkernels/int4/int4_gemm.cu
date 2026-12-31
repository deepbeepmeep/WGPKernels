// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// Signed W4A4 and W4A8 ConvRot, native S4 on SM75/8x and register-expanded S8 on SM90+. One FP16 scale per row per K64.
// K partials accumulate as signed integers. Apply both scales before adding to the FP32 result.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math_constants.h>

namespace {
using bf16 = __nv_bfloat16;

// Offline weight packing only. Search both polarities (-8..7) and refine each group's scale
// by least squares. The signed FP16 scale uses exactly the same GEMM as absmax packing.
__device__ __forceinline__ float reduce8(float x, unsigned mask) {
    #pragma unroll
    for (int step = 4; step; step /= 2) x += __shfl_xor_sync(mask, x, step, 8);
    return x;
}

__device__ __forceinline__ half fit_scale(const float (&v)[8], float peak, half initial, unsigned mask) {
    half best = initial;
    float min_error = CUDART_INF_F;
    #pragma unroll 1
    for (int candidate = -4; candidate <= 4; ++candidate) {
        float magnitude = fminf(65504.f, fmaxf(0x1p-24f, peak * (0.66f + 0.085f * abs(candidate)) / 7.f));
        float s = candidate == 0 ? __half2float(initial) : copysignf(magnitude, float(candidate));
        #pragma unroll 1
        for (int refine = 0; refine < 3; ++refine) {
            half h = __float2half_rn(s);
            s = __half2float(h);
            float inv = 1.f / s, cross = 0, power = 0, error = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q = rintf(fminf(7.f, fmaxf(-8.f, v[i] * inv)));
                float e = v[i] - q * s;
                error += e * e;
                cross += q * v[i];
                power += q * q;
            }
            error = reduce8(error, mask);
            if (error < min_error) {
                min_error = error;
                best = h;
            }
            float denom = reduce8(power, mask), numer = reduce8(cross, mask);
            s = copysignf(fminf(65504.f, fmaxf(0x1p-24f, fabsf(numer) / fmaxf(1.f, denom))), s);
        }
    }
    return best;
}

__device__ __forceinline__ void signed_h64(float (&v)[8], int lane, unsigned mask) {
    // Fixed sign diagonal and orthonormal H64, identical for both operands.
    constexpr uint64_t signs = 0xC19B8278DA765B43ull;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] *= (signs >> (lane * 8 + i)) & 1 ? -0.125f : 0.125f;
    #pragma unroll
    for (int step = 1; step <= 4; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (!(i & step)) {
            float a = v[i], b = v[i + step];
            v[i] = a + b;
            v[i + step] = a - b;
        }
    }
    #pragma unroll
    for (int step = 1; step <= 4; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float other = __shfl_xor_sync(mask, v[i], step, 8);
            v[i] = other + ((lane & step) ? -v[i] : v[i]);
        }
    }
}

// Regular ConvRot H256 = H4 (x) H4 (x) H4 (x) H4 / 16. The first
// digit is local, the second crosses a pair of lanes, the last two are
// warp shuffles. Preserve the rounding of the 16-bit rotated activation.
__device__ __forceinline__ void regular_h256(float (&v)[8]) {
    constexpr unsigned warp = 0xffffffffu;
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a = v[j], b = v[j+1], c = v[j+2], d = v[j+3];
        float sum = (a+b) + (c+d);
        v[j] = sum-2*d; v[j+1] = sum-2*c; v[j+2] = sum-2*b; v[j+3] = sum-2*a;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = v[j], b = v[j+4], pair = a+b;
        float sum = pair + __shfl_xor_sync(warp, pair, 1);
        v[j] = sum - 2*__shfl_xor_sync(warp, b, 1);
        v[j+4] = sum - 2*__shfl_xor_sync(warp, a, 1);
    }
    #pragma unroll
    for (int step = 2; step <= 8; step *= 4) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = v[j], pair = a + __shfl_xor_sync(warp, a, step);
            v[j] = (pair + __shfl_xor_sync(warp, pair, 2*step)) - 2*__shfl_xor_sync(warp, a, 3*step);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
#if __CUDA_ARCH__ == 750
        v[j] = __half2float(__float2half_rn(v[j] * 0.0625f));
#else
        v[j] = __bfloat162float(__float2bfloat16_rn(v[j] * 0.0625f));
#endif
    }
}

__device__ __forceinline__ float code(float x, float scale, float inv) {
    // Correct reciprocal rounding before ties-to-even (e.g. 6.5).
    float r = x * inv;
    r = __fmaf_rn(__fmaf_rn(-r, scale, x), inv, r);
    return rintf(fminf(7.f, fmaxf(-8.f, r)));
}

__device__ __forceinline__ half bounded(float x) {
    return __float2half_rn(fminf(65504.f, fmaxf(0x1p-24f, x)));
}

// Three trial ranges around the analytic compromise between clipping
// and rounding noise. For fixed codes q the best scale is x.q / q.q.
// Select the largest reduction in squared error without storing trials.
__device__ __forceinline__ half activation_fit(const float (&v)[8], float pos, float neg, unsigned mask) {
    float hi = fmaxf(pos, neg), lo = fminf(pos, neg);
    float one = hi * (8.f / 69.25f);
    float both = hi * (8.f / (113.f + 62.f/12)) + lo * (7.f / (113.f + 62.f/12));
    float seed = __half2float(bounded(fmaxf(one, both)));
    if (pos > neg) seed = -seed;
    float best = seed, score = -1.f;
    #pragma unroll
    for (int trial = 0; trial < 3; ++trial) {
        float s = seed * (trial == 0 ? 0.92f : trial == 1 ? 1.f : 1.09f);
        s = fminf(65504.f, fmaxf(-65504.f, s));
        float inv = __frcp_rn(s), cross = 0, power = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = code(v[i], s, inv);
            cross += q * v[i];
            power += q * q;
        }
        cross = reduce8(cross, mask);
        float fit = cross / fmaxf(1.f, reduce8(power, mask));
        float gain = fit * cross;
        if (gain > score) { best = fit; score = gain; }
    }
    return bounded(fabsf(best)) * __float2half_rn(seed < 0 ? -1.f : 1.f);
}

template<int Rotation, int Terms, bool A8 = false>
__global__ void pack_activation(const bf16 *x, unsigned *packed, half *scale, int groups, int stride) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, g = t / 8, lane = t & 7;
    if (g >= groups) return;
    const unsigned mask = 255u << (threadIdx.x & 24);
    const uint4 data = reinterpret_cast<const uint4 *>(x)[t];
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(reinterpret_cast<const bf16 *>(&data)[i]);
    if constexpr (Rotation == 64) signed_h64(v, lane, mask);
    else regular_h256(v);

    if constexpr (A8) {
        // W stays packed. Store the odd and even positions separately, in
        // the order used by the two K32 signed-byte MMAs of a K64 group.
        float peak = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(v[i]));
        #pragma unroll
        for (int step = 4; step; step /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(mask, peak, step, 8));
        half stored = bounded(peak / 127.f);
        if (!lane) scale[g] = stored;
        float inv = __frcp_rn(__half2float(stored));
        unsigned odd = 0, even = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned a = unsigned(__float2int_rn(fminf(127.f, fmaxf(-127.f, v[2*i] * inv))));
            unsigned b = unsigned(__float2int_rn(fminf(127.f, fmaxf(-127.f, v[2*i+1] * inv))));
            even |= (a & 255u) << (8*i);
            odd  |= (b & 255u) << (8*i);
        }
        packed[g * 16 + lane] = odd;
        packed[g * 16 + lane + 8] = even;
        return;
    }

    // Within each logical row store an entire term before its residual.
    const int base = Terms == 1 ? g : g + (g / stride) * stride;
    #pragma unroll
    for (int term = 0; term < Terms; ++term) {
        float pos = v[0], neg = -v[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            pos = fmaxf(pos, v[i]);
            neg = fmaxf(neg, -v[i]);
        }
        #pragma unroll
        for (int step = 4; step; step /= 2) {
            pos = fmaxf(pos, __shfl_xor_sync(mask, pos, step, 8));
            neg = fmaxf(neg, __shfl_xor_sync(mask, neg, step, 8));
        }
        half stored;
        if constexpr (Terms == 1) stored = activation_fit(v, pos, neg, mask);
        else stored = bounded(fmaxf(pos * (1.f/7), neg * .125f));
        int offset = base + term * stride;
        if (!lane) scale[offset] = stored;
        float s = __half2float(stored), inv = __frcp_rn(s);
        unsigned bits = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = code(v[i], s, inv);
            bits |= (unsigned(int(q)) & 15u) << (4 * i);
            if constexpr (Terms == 2) v[i] -= q * s;
        }
        packed[offset*8 + lane] = bits;
    }
}

template<bool Rotate, bool Fit>
__global__ void quantize(const bf16 *x, unsigned *packed, half *scale, int groups, float clip) {
    // Eight lanes own a group, eight consecutive values per lane. Groups never cross warps.
    const int t = blockIdx.x * blockDim.x + threadIdx.x, g = t / 8, lane = t & 7;
    if (g >= groups) return;
    const uint4 data = reinterpret_cast<const uint4 *>(x)[t];
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(reinterpret_cast<const bf16 *>(&data)[i]);
    const unsigned mask = 255u << (threadIdx.x & 24);
    if constexpr (Rotate) signed_h64(v, lane, mask);
    float peak = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(v[i]));
    #pragma unroll
    for (int step = 4; step; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, step, 8));
    half s = __float2half_rn(fminf(65504.f, fmaxf(0x1p-24f, peak * (clip / 7.f))));
    if constexpr (Fit) s = fit_scale(v, peak, s, mask);
    if (!lane) scale[g] = s;
    float inv = 1.f / __half2float(s);
    unsigned bits = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = __float2int_rn(fminf(7.f, fmaxf(-8.f, v[i] * inv)));
        bits |= (unsigned(q) & 15u) << (4 * i);
    }
    packed[t] = bits;
}

// SM75 has the same lane mapping for each 8x8 output quadrant. Accumulate
// two consecutive K32 fragments in S32 before applying the K64 scales once.
#if __CUDA_ARCH__ == 750 || defined(WGP_VALIDATE_SM75)
#define WGP_S4_TURING 1
#endif

template<bool A8>
__device__ __forceinline__ void s4dot(int *z, const unsigned *x, const unsigned *b) {
#ifdef WGP_S4_TURING
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int lo, hi;
        asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                     "{%0,%1}, {%2}, {%3}, {%4,%4};"
                     : "=r"(lo), "=r"(hi) : "r"(x[i]), "r"(b[0]), "r"(0));
        asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                     "{%0,%1}, {%2}, {%3}, {%4,%5};"
                     : "=r"(z[2*i]), "=r"(z[2*i+1]) : "r"(x[i+2]), "r"(b[1]), "r"(lo), "r"(hi));
    }
#elif __CUDA_ARCH__ >= 900
    // Each byte holds two signed values. Move each nibble to bits 7:4, so
    // its sign bit is already in place. The same even/odd K permutation
    // on A and B lets two native INT8 MMAs cover the original K64 group.
    // Each expanded operand contributes an exact factor of 16. A8 already
    // contains signed bytes at the full precision of the rotated input.
    constexpr unsigned mask = 0xf0f0f0f0u;
    int a0, a1, a2, a3;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(A8 ? x[0] : x[0]&mask), "r"(A8 ? x[1] : x[1]&mask), "r"(A8 ? x[2] : x[2]&mask), "r"(A8 ? x[3] : x[3]&mask),
                   "r"(b[0]&mask), "r"(b[1]&mask), "r"(0));
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
                 : "r"(A8 ? x[4] : (x[0]<<4)&mask), "r"(A8 ? x[5] : (x[1]<<4)&mask), "r"(A8 ? x[6] : (x[2]<<4)&mask), "r"(A8 ? x[7] : (x[3]<<4)&mask),
                   "r"((b[0]<<4)&mask), "r"((b[1]<<4)&mask), "r"(a0), "r"(a1), "r"(a2), "r"(a3));
#else
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
                 : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]), "r"(0));
#endif
}

template<bool A8>
__device__ __forceinline__ float activation_scale(float s) {
#if __CUDA_ARCH__ >= 900 && !defined(WGP_S4_TURING)
    return s * (A8 ? 0x1p-4f : 0x1p-8f);
#else
    return s;
#endif
}

// A and W are both packed row-major (eight values per word, low nibble first).
// A warp computes a 32x32 tile. Each K64 loads four rows of A and four columns of W per lane.
template<bool A8>
__global__ void gemm(const unsigned *__restrict__ a, const unsigned *__restrict__ w,
                     const half *sa, const half *sw, const bf16 *bias, bf16 *out, int m, int n, int groups) {
    int lane = threadIdx.x & 31, row = lane >> 2, sub = lane & 3;
    int mi = (blockIdx.y * 2 + threadIdx.x / 64) * 32;
    int ni = (blockIdx.x * 2 + (threadIdx.x / 32 & 1)) * 32;
    if (mi >= m || ni >= n) return;
    float y[2][4][4] = {};
    for (int g = 0; g < groups; ++g) {
        unsigned b[4][2];
        float bs[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = ni + j * 8;
            int base = ((col + row) * groups + g) * 8 + sub;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                b[j][p] = col < n ? w[base + p * 4] : 0;
                bs[j][p] = col < n ? __half2float(sw[(col + sub * 2 + p) * groups + g]) : 0;
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned x[A8 ? 8 : 4];
            float xs[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = mi + 16 * i + row + 8 * p, base = (r * groups + g) * (A8 ? 16 : 8) + sub;
                x[p] = r < m ? a[base] : 0;
                x[p + 2] = r < m ? a[base + 4] : 0;
                if constexpr (A8) {
                    x[p + 4] = r < m ? a[base + 8] : 0;
                    x[p + 6] = r < m ? a[base + 12] : 0;
                }
                xs[p] = r < m ? activation_scale<A8>(__half2float(sa[r * groups + g])) : 0;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d[4];
                s4dot<A8>(d, x, b[j]);
                #pragma unroll
                for (int p = 0; p < 4; ++p)
                    y[i][j][p] = fmaf(float(d[p]), xs[p / 2] * bs[j][p & 1], y[i][j][p]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int r = mi + 16 * i + row + (p / 2) * 8, c = ni + 8 * j + sub * 2 + (p & 1);
                if (r < m && c < n)
                    out[r * n + c] = __float2bfloat16_rn(y[i][j][p] + (bias ? __bfloat162float(bias[c]) : 0.f));
            }
}
// Buffered 64 x 64 x 128. Four warps reuse both panels. Each copy
// transfers 32 nibbles. XOR the sector within each row so the 8 rows read by
// a warp hit different banks, including the second half of a K64 fragment.
template<bool A8>
struct alignas(16) Panel {
    unsigned data[A8 ? 192 : 128][16];
    half2 scales[128];
};

template<bool A8>
__device__ __forceinline__ void stage_panel(Panel<A8> &panel, const unsigned *a, const unsigned *w,
                                            const half *sa, const half *sw, int m, int n, int groups, int g) {
    const int t = threadIdx.x;
    #pragma unroll
    for (int p = 0; p < (A8 ? 6 : 4); ++p) {
        int row = p * 32 + t / 4, sector = t & 3;
        // A8 needs a second 64-row panel for the second half of K128.
        bool input = row < 64 || (A8 && row >= 128);
        int idx = (input ? blockIdx.y : blockIdx.x) * 64 + (row & 63);
        bool valid = idx < (input ? m : n);
        const unsigned *src = input ? a : w;
        if (valid) src += (idx * groups + g + (A8 && row >= 128)) * (A8 && input ? 16 : 8) + sector * 4;
        auto target = &panel.data[row][4 * (sector ^ ((row >> 1) & 3))];
#ifdef WGP_S4_TURING
        *reinterpret_cast<uint4 *>(target) = valid ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0,0,0,0);
#else
        unsigned dst = __cvta_generic_to_shared(target);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
#endif
    }
    int idx = (t < 64 ? blockIdx.y : blockIdx.x) * 64 + (t & 63);
    bool valid = idx < (t < 64 ? m : n);
    const half *src = t < 64 ? sa : sw;
    if (valid) src += idx * groups + g;
#ifdef WGP_S4_TURING
    panel.scales[t] = valid ? *reinterpret_cast<const half2 *>(src) : __float2half2_rn(0.f);
#else
    unsigned dst = __cvta_generic_to_shared(&panel.scales[t]);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
                 "r"(dst), "l"(src), "r"(valid ? 4 : 0) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ float read_scale(half2 scales, int h) {
    return h ? __high2float(scales) : __low2float(scales);
}

#if __CUDA_ARCH__ >= 900
// Four 8x8 matrices of packed halfwords, matching the native MMA lane layout.
// Each half warp supplies addresses for a 16-row strip of one K32 sector.
template<bool A8>
__device__ __forceinline__ void load_fragment(const Panel<A8> &panel, int base, int h,
                                                unsigned &x0, unsigned &x1, unsigned &x2, unsigned &x3) {
    int r = base + (threadIdx.x & 15);
    int sector = (2*h + ((threadIdx.x >> 4) & 1)) ^ ((r >> 1) & 3);
    unsigned ptr = __cvta_generic_to_shared(&panel.data[r][4 * sector]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3) : "r"(ptr));
}
#endif

template<bool A8>
__device__ __forceinline__ void tile(const Panel<A8> &panel, float (&y)[2][4][4]) {
    const int lane = threadIdx.x & 31, row = lane >> 2, sub = lane & 3;
    const int mi = (threadIdx.x / 64) * 32, ni = 64 + ((threadIdx.x / 32) & 1) * 32;
#if __CUDA_ARCH__ < 900
    const int offset = sub ^ ((row & 6) * 2);
#endif
    // Keep scale pairs in registers across the two MMAs per output fragment.
    half2 ax[4], bw[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ax[i] = panel.scales[mi + 8*i + row];
        bw[i][0] = panel.scales[ni + 8*i + 2*sub];
        bw[i][1] = panel.scales[ni + 8*i + 2*sub + 1];
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        unsigned b[4][2];
#if __CUDA_ARCH__ >= 900
        #pragma unroll
        for (int j = 0; j < 4; j += 2)
            load_fragment(panel, ni + 8*j, h, b[j][0], b[j+1][0], b[j][1], b[j+1][1]);
#else
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            b[j][0] = panel.data[ni + 8*j + row][offset ^ (h*8)];
            b[j][1] = panel.data[ni + 8*j + row][offset ^ (h*8+4)];
        }
#endif
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned x[A8 ? 8 : 4];
#if __CUDA_ARCH__ >= 900
            if constexpr (A8) {
                load_fragment(panel, mi + 16*i + h*128, 0, x[0], x[1], x[2], x[3]);
                load_fragment(panel, mi + 16*i + h*128, 1, x[4], x[5], x[6], x[7]);
            } else {
                load_fragment(panel, mi + 16*i, h, x[0], x[1], x[2], x[3]);
            }
#else
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = mi + 16*i + row + 8*p;
                x[p] = panel.data[r][offset ^ (h*8)];
                x[p+2] = panel.data[r][offset ^ (h*8+4)];
            }
#endif
            // Issue the next independent IMMA before rescaling the previous fragment.
            int d[2][4];
            #pragma unroll
            for (int j = 0; j <= 4; ++j) {
                if (j < 4) {
                    int *z = d[j & 1];
                    s4dot<A8>(z, x, b[j]);
                }
                if (j) {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float scale = activation_scale<A8>(read_scale(ax[2*i+p/2], h)) * read_scale(bw[j-1][p&1], h);
                        y[i][j-1][p] = fmaf(float(d[(j-1)&1][p]), scale, y[i][j-1][p]);
                    }
                }
            }
        }
    }
}

template<bool A8>
__global__ void __launch_bounds__(128, 3) tiled_gemm(const unsigned *a, const unsigned *w,
             const half *sa, const half *sw, const bf16 *bias, bf16 *out, int m, int n, int groups) {
#if __CUDA_ARCH__ >= 900 && !defined(WGP_S4_TURING)
    // A third slot means a panel is only recycled after a later CTA-wide
    // barrier. The previous panel can still have readers when the copy starts.
    __shared__ Panel<A8> buffer[3];
    float y[2][4][4] = {};
    stage_panel(buffer[0], a, w, sa, sw, m, n, groups, 0);
    int index = 0;
    for (int g = 0; g < groups; g += 2) {
        const int next = index == 2 ? 0 : index + 1;
        if (g + 2 < groups) {
            stage_panel(buffer[next], a, w, sa, sw, m, n, groups, g+2);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        tile(buffer[index], y);
        index = next;
    }
#else
    __shared__ Panel<A8> buffer[2];
    float y[2][4][4] = {};
    stage_panel(buffer[0], a, w, sa, sw, m, n, groups, 0);
    for (int g = 0; g < groups; g += 2) {
        const int index = (g >> 1) & 1;
        if (g + 2 < groups) {
            stage_panel(buffer[index ^ 1], a, w, sa, sw, m, n, groups, g+2);
#ifndef WGP_S4_TURING
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();
        tile(buffer[index], y);
        __syncthreads();  // every warp has consumed this panel before its reuse
    }
#endif
    const int lane = threadIdx.x & 31;
    const int mi = blockIdx.y * 64 + (threadIdx.x / 64) * 32 + lane / 4;
    const int ni = blockIdx.x * 64 + ((threadIdx.x / 32) & 1) * 32 + (lane & 3) * 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = ni + 8*j;
        if (c >= n) continue;
        float b0 = bias ? __bfloat162float(bias[c]) : 0.f;
        float b1 = bias ? __bfloat162float(bias[c+1]) : 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = mi + 8*i;
            float *v = &y[i/2][j][2*(i&1)];
            if (r < m) *reinterpret_cast<__nv_bfloat162 *>(out + r*n + c) = __floats2bfloat162_rn(v[0]+b0, v[1]+b1);
        }
    }
}

}

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

API int wgp_s4_pack(const bf16 *x, unsigned *packed, half *scale, int groups, int rotate, int fit, float clip, cudaStream_t stream) {
    if (groups <= 0 || !(clip > 0 && clip <= 1)) return cudaErrorInvalidValue;
    if (rotate && fit) quantize<true, true><<<(groups+15)/16, 128, 0, stream>>>(x, packed, scale, groups, clip);
    else if (fit) quantize<false, true><<<(groups+15)/16, 128, 0, stream>>>(x, packed, scale, groups, clip);
    else if (rotate) quantize<true, false><<<(groups+15)/16, 128, 0, stream>>>(x, packed, scale, groups, clip);
    else quantize<false, false><<<(groups+15)/16, 128, 0, stream>>>(x, packed, scale, groups, clip);
    return cudaGetLastError();
}

API int wgp_s4_pack_activation(const bf16 *x, unsigned *packed, half *scale, int rows, int k,
                               int rotation, int terms, cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || (rotation != 64 && rotation != 256) || k % rotation ||
        (terms != 1 && terms != 2) || int64_t(rows) * k >= (1ll << 31)) return cudaErrorInvalidValue;
    int groups = rows * k / 64, blocks = (groups + 15) / 16;
    if (rotation == 64) {
        if (terms == 1) pack_activation<64, 1><<<blocks, 128, 0, stream>>>(x, packed, scale, groups, k/64);
        else pack_activation<64, 2><<<blocks, 128, 0, stream>>>(x, packed, scale, groups, k/64);
    } else {
        if (terms == 1) pack_activation<256, 1><<<blocks, 128, 0, stream>>>(x, packed, scale, groups, k/64);
        else pack_activation<256, 2><<<blocks, 128, 0, stream>>>(x, packed, scale, groups, k/64);
    }
    return cudaGetLastError();
}

API int wgp_s4_pack_a8(const bf16 *x, unsigned *packed, half *scale, int rows, int k,
                       int rotation, cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || (rotation != 64 && rotation != 256) || k % rotation ||
        int64_t(rows) * k >= (1ll << 31)) return cudaErrorInvalidValue;
    int groups = rows * k / 64, blocks = (groups + 15) / 16;
    if (rotation == 64) pack_activation<64, 1, true><<<blocks, 128, 0, stream>>>(x, packed, scale, groups, k/64);
    else pack_activation<256, 1, true><<<blocks, 128, 0, stream>>>(x, packed, scale, groups, k/64);
    return cudaGetLastError();
}

template<bool A8>
static int launch_gemm(const unsigned *a, const unsigned *w, const half *sa, const half *sw, const bf16 *bias,
                    bf16 *out, int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 64 || n % 8) return cudaErrorInvalidValue;
    dim3 grid((n+63)/64, (m+63)/64);
    if (m >= 32 && n >= 32 && k % 128 == 0 &&
        !((uintptr_t(a) | uintptr_t(w)) & 15) && !((uintptr_t(sa) | uintptr_t(sw)) & 3))
        tiled_gemm<A8><<<grid, 128, 0, stream>>>(a, w, sa, sw, bias, out, m, n, k/64);
    else
        gemm<A8><<<grid, 128, 0, stream>>>(a, w, sa, sw, bias, out, m, n, k/64);
    return cudaGetLastError();
}

API int wgp_s4_gemm(const unsigned *a, const unsigned *w, const half *sa, const half *sw, const bf16 *bias,
                    bf16 *out, int m, int n, int k, cudaStream_t stream) {
    return launch_gemm<false>(a, w, sa, sw, bias, out, m, n, k, stream);
}

API int wgp_s4_gemm_a8(const unsigned *a, const unsigned *w, const half *sa, const half *sw, const bf16 *bias,
                       bf16 *out, int m, int n, int k, cudaStream_t stream) {
    return launch_gemm<true>(a, w, sa, sw, bias, out, m, n, k, stream);
}
