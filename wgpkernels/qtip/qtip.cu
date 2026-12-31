// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// QTIP routed experts. The MMGP address table and the schedule stay on device.
// Symbols and the reset at each output row follow Alissonerdx/MAGI-2-ComfyUI.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
#define DEV __device__ __forceinline__
using bf = __nv_bfloat16;
using u32 = uint32_t;
using i8 = int8_t;
using u8 = uint8_t;

API int wqt_abi() { return 1; }

DEV float e4m3(int b) {
    const int e = (b >> 3) & 15, f = b & 7;
    const float a = (b & 127) == 127 ? __int_as_float(0x7fc00000)
                  : e ? __int_as_float(((e + 120) << 23) | (f << 20)) : f * 0.001953125f;
    return (b & 128) ? -a : a;
}

DEV float warp_max(float a) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
    return a;
}

DEV u32 quant4(const float* v, float inv) {
    u32 word = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        word |= u32(u8(max(-127, min(127, __float2int_rn(v[i] * inv))))) << (8 * i);
    return word;
}

DEV int index3(const u8* p, int pair) {
    const int last = pair * 3 + 2, i = last >> 3;
    const int w = ((i >= 2 ? p[i-2] : 0) << 16) | ((i ? p[i-1] : 0) << 8) | p[i];
    return (w >> (7 - (last & 7))) & 1023;
}

// Decode straight to signed bytes in one pass. Each 512-column row fits
// in a warp. A 2048-column row takes four warps and one shared maximum.
template<int BITS, int K, bool INT8>
__global__ void expand(const int64_t* pointers, const int64_t* order, const float2* table,
                       void* out, float* scale, int field, int n) {
    constexpr int threads = K / 16;
    constexpr int rows = 128 / threads;
    const int e = blockIdx.y, row = blockIdx.x * rows + threadIdx.x / threads;
    const int t = threadIdx.x % threads, dst = e * n + row;
    const int64_t* ptr = pointers + 6 * order[e] + field;
    const u8* code = reinterpret_cast<const u8*>(ptr[0]) + row * (K * BITS / 16);
    const u8* rel = reinterpret_cast<const u8*>(ptr[1]) + row * (K / 64);
    const float ch = reinterpret_cast<const float*>(ptr[2])[row];
    [[maybe_unused]] float val[16], peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = t + j * threads;
        int a, b;
        if constexpr (BITS == 4) {
            const int c = code[col], prev = col ? code[col - 1] : 0;
            a = ((prev & 3) << 8) | (prev & 240) | (c & 15);
            b = ((prev & 48) << 4) | ((c & 15) << 4) | (c >> 4);
        } else {
            a = index3(code, col * 2);
            b = index3(code, col * 2 + 1);
        }
        const float2 u = __ldg(table + a), v = __ldg(table + b);
        const float s = e4m3(rel[col >> 4]) * ch;
        const bf v4[4] = {bf(u.x * s), bf(u.y * s), bf(v.x * s), bf(v.y * s)};
        if constexpr (INT8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                val[4*j+i] = float(v4[i]);
                peak = fmaxf(peak, fabsf(val[4*j+i]));
            }
        } else {
            const uint2 word = make_uint2(__bfloat16_as_ushort(v4[0]) | (u32(__bfloat16_as_ushort(v4[1])) << 16),
                                          __bfloat16_as_ushort(v4[2]) | (u32(__bfloat16_as_ushort(v4[3])) << 16));
            static_cast<uint2*>(out)[dst * (K / 4) + col] = word;
        }
    }
    if constexpr (INT8) {
        peak = warp_max(peak);
        if constexpr (threads > 32) {
            __shared__ float peaks[4];
            if (!(t & 31)) peaks[t >> 5] = peak;
            __syncthreads();
            peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
        }
        const float s = fmaxf(peak * (1.f / 127.f), 1.e-30f);
        if (!t) scale[dst] = s;
        const float inv = 1.f / s;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            static_cast<u32*>(out)[dst * (K / 4) + t + j * threads] = quant4(val + 4*j, inv);
    }
}

API int wqt_expand(const int64_t* ptr, const int64_t* order, const float2* table, void* out, float* scale,
                   int field, int count, int n, int k, int bits, cudaStream_t stream) {
    if ((k != 512 && k != 2048) || n % 4 || (bits != 4 && bits != 3)) return cudaErrorInvalidValue;
    const dim3 grid(n * (k / 512) / 4, count);
    #define DISPATCH(B,K) if (bits == B && k == K) { \
        if (scale) expand<B,K,true><<<grid,128,0,stream>>>(ptr,order,table,out,scale,field,n); \
        else expand<B,K,false><<<grid,128,0,stream>>>(ptr,order,table,out,scale,field,n); }
    DISPATCH(3,512)
    DISPATCH(4,512)
    DISPATCH(3,2048)
    DISPATCH(4,2048)
    #undef DISPATCH
    return cudaGetLastError();
}

// The same m16n8k32 fragments on all targets. Turing uses four m8n8k16 instructions.
DEV void mma(int* c, const u32* a, u32 b0, u32 b1) {
#if __CUDA_ARCH__ < 800
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(c[2*h]), "+r"(c[2*h+1]) : "r"(a[h]), "r"(b0));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(c[2*h]), "+r"(c[2*h+1]) : "r"(a[h+2]), "r"(b1));
    }
#else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

DEV void ldm(u32* r, const i8* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(u32(__cvta_generic_to_shared(p))));
}

DEV void copy16(i8* dst, const i8* src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(u32(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

DEV void commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

DEV void wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

// Regular H256, with contiguous groups of eight values per lane. The sign
// change at each radix-4 step is on the element opposite the result index.
DEV void rotate(float* v) {
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a = v[j], b = v[j+1], c = v[j+2], d = v[j+3];
        float s = (a + b) + (c + d);
        v[j] = s - 2*d; v[j+1] = s - 2*c; v[j+2] = s - 2*b; v[j+3] = s - 2*a;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = v[j], b = v[j+4];
        float c = __shfl_xor_sync(0xffffffff, a, 1), d = __shfl_xor_sync(0xffffffff, b, 1);
        float s = (a + b) + (c + d);
        v[j] = s - 2*d; v[j+4] = s - 2*c;
    }
    #pragma unroll
    for (int stride = 2; stride <= 8; stride *= 4) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = v[j], b = __shfl_xor_sync(0xffffffff, a, stride);
            float c = __shfl_xor_sync(0xffffffff, a, 2 * stride), d = __shfl_xor_sync(0xffffffff, a, 3 * stride);
            v[j] = ((a + b) + (c + d)) - 2*d;
        }
    }
}

DEV bf swiglu(float g, float u) {
    g = fminf(float(bf(g)), 7.f);
    u = fminf(fmaxf(float(bf(u)), -7.f), 7.f);
    return bf(g * __frcp_rn(1.f + __expf(-1.702f * g)) * (u + 1.f));
}

struct Work {
    const int *rows, *slots, *plan;
    int count, first, stop, base;
    const i8 *x, *w;
    const float *xs, *ws;
    void* out;
    float* mid_scale;
};

// Tile 64 routed rows. Gate/up share activation loads and produce one H256
// group per CTA. Down applies the group's scale after 256 exact INT8 products.
template<bool GATE>
struct Tile {
    static constexpr int K = GATE ? 512 : 2048, N = GATE ? 2048 : 512;
    static constexpr int B = GATE ? 256 : 128, BK = GATE ? 32 : 64;
    static constexpr int M = 64;
    static constexpr int W = GATE ? 2 * B : B, NT = B, STAGE = (M + W) * BK;
    static constexpr int P = GATE ? 2 : 1;

    DEV static int offset(int r, int c) {
        return r * BK + (c ^ ((r / (128 / BK)) % (BK / 16)) * 16);
    }

    DEV static void load(i8* buf, const Work& a, int expert, int pair, int last, int col, int k) {
        const int tid = threadIdx.x;
        for (int i = tid; i < M * (BK / 16); i += NT) {
            const int r = i / (BK / 16), c = i % (BK / 16) * 16;
            int x = pair + r < last ? (GATE ? a.rows[pair + r] : pair + r - a.base) : 0;
            copy16(buf + offset(r,c), a.x + int64_t(x) * K + k + c);
        }
        #pragma unroll
        for (int i = 0; i < W * (BK / 16); i += NT) {
            const int r = (tid + i) / (BK / 16), c = tid % (BK / 16) * 16;
            const int row = (expert * P + r / B) * N + col + r % B;
            copy16(buf + offset(M + r,c), a.w + row * K + k + c);
        }
        commit();
    }

    DEV static void dot(const i8* buf, int (&acc)[P][M/16][4][4]) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        #pragma unroll
        for (int k = 0; k < BK; k += 32) {
            const int pos = offset(lane % 16, k + (lane / 16) * 16);
            u32 x[M/16][4];
            #pragma unroll
            for (int i = 0; i < M/16; ++i) ldm(x[i], buf + pos + i * 16 * BK);
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    u32 b[4];
                    ldm(b, buf + pos + (M + p * B + warp * 32 + j * 16) * BK);
                    #pragma unroll
                    for (int i = 0; i < M/16; ++i) {
                        mma(acc[p][i][2*j], x[i], b[0], b[2]);
                        mma(acc[p][i][2*j+1], x[i], b[1], b[3]);
                    }
                }
            }
        }
    }
};

template<bool GATE>
DEV void project_tile(Work a, int tile) {
    using T = Tile<GATE>;
    const int* rec = a.plan + a.count + 1 + tile * 3;
    const int e = rec[0] - a.first, pair = rec[1], last = rec[2];
    const int col = blockIdx.x * T::B;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int n = col + warp * 32 + (lane % 4) * 2;
    __shared__ __align__(16) i8 buf[2 * T::STAGE];
    int acc[T::P][T::M/16][4][4] = {};
    [[maybe_unused]] float result[T::M/16][4][4] = {};
    T::load(buf, a, e, pair, last, col, 0);
    #pragma unroll 1
    for (int k = 0; k < T::K; k += T::BK) {
        wait();
        const int stage = (k / T::BK) % 2;
        if (k + T::BK < T::K)
            T::load(buf + (1 - stage) * T::STAGE, a, e, pair, last, col, k + T::BK);
        T::dot(buf + stage * T::STAGE, acc);
        if constexpr (!GATE) {
            if ((k + T::BK) % 256 == 0) {
                #pragma unroll
                for (int i = 0; i < T::M/16; ++i) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int row = pair + i*16 + r*8 + lane/4;
                        float s = row < last ? a.xs[(row - a.base) * 8 + k/256] : 0.f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            #pragma unroll
                            for (int t = 0; t < 2; ++t) {
                                int& x = acc[0][i][j][r*2+t];
                                result[i][j][r*2+t] += s * float(x);
                                x = 0;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (GATE) __syncthreads();
    #pragma unroll
    for (int i = 0; i < T::M/16; ++i) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = i*16 + r*8 + lane/4, row = pair + m;
            [[maybe_unused]] const float xs = GATE && row < last ? a.xs[a.rows[row]] : 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = n + j*8, w = e * T::P * T::N + c;
                bf v[2];
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    if constexpr (GATE) {
                        const float g = float(acc[0][i][j][r*2+t]) * xs * a.ws[w+t];
                        const float u = float(acc[1][i][j][r*2+t]) * xs * a.ws[w+T::N+t];
                        v[t] = swiglu(g,u);
                    } else {
                        v[t] = bf(result[i][j][r*2+t] * a.ws[w+t]);
                    }
                }
                const u32 b = __bfloat16_as_ushort(v[0]) | (u32(__bfloat16_as_ushort(v[1])) << 16);
                if constexpr (GATE)
                    reinterpret_cast<u32*>(buf)[m*128 + (((c-col)/2) ^ ((m&7)*4))] = b;
                else if (row < last)
                    static_cast<u32*>(a.out)[int64_t(a.slots[row]) * (T::N/2) + c/2] = b;
            }
        }
    }
    if constexpr (GATE) {
        __syncthreads();
        for (int m = warp; m < T::M && pair+m < last; m += 8) {
            const int row = pair + m - a.base;
            const uint4 word = reinterpret_cast<const uint4*>(buf)[m*32 + (lane ^ (m&7))];
            float v[8], peak = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = float(reinterpret_cast<const bf*>(&word)[i]);
            rotate(v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = float(bf(v[i] * 0.0625f));
                peak = fmaxf(peak, fabsf(v[i]));
            }
            const float s = fmaxf(warp_max(peak) * (1.f / 127.f), 1.e-30f);
            if (!lane) a.mid_scale[row*8 + col/256] = s;
            const float inv = 1.f / s;
            static_cast<uint2*>(a.out)[row * (T::N / 8) + col/8 + lane] = make_uint2(quant4(v,inv), quant4(v+4,inv));
        }
    }
}

// A chunk usually covers a fraction of all pairs. Bound the launch
// and stride over the actual tile range without copying counts to the host.
template<bool GATE>
__global__ void __launch_bounds__(Tile<GATE>::NT) project(Work a) {
    const int end = a.plan[a.stop];
    for (int tile = a.plan[a.first] + blockIdx.y; tile < end; tile += gridDim.y) {
        project_tile<GATE>(a, tile);
        __syncthreads();
    }
}

API int wqt_project(const int* rows, const int* slots, const int* plan, int count, int first, int stop, int base,
                    const i8* x, const i8* w, const float* xs, const float* ws, void* out, float* mid_scale,
                    int grid, cudaStream_t stream) {
    // At most 2048 gate or 1024 down CTAs. Extra rows use the same CTA.
    if (grid > 256) grid = 256;
    Work work = {rows, slots, plan, count, first, stop, base, x, w, xs, ws, out, mid_scale};
    if (mid_scale) project<true><<<dim3(Tile<true>::N/Tile<true>::B,grid),256,0,stream>>>(work);
    else project<false><<<dim3(Tile<false>::N/Tile<false>::B,grid),128,0,stream>>>(work);
    return cudaGetLastError();
}

// One pair of warps per input token. The gather occurs inside gate/up.
__global__ void prepare(const uint4* x, uint2* q, float* scale, int rows) {
    const int row = blockIdx.x * 4 + threadIdx.x / 64;
    const int t = threadIdx.x % 64;
    const uint4 word = x[(row < rows ? row : 0) * 64 + t];
    float v[8], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = float(reinterpret_cast<const bf*>(&word)[i]);
    rotate(v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = float(bf(v[i] * 0.0625f));
        peak = fmaxf(peak, fabsf(v[i]));
    }
    __shared__ float peaks[8];
    peak = warp_max(peak);
    if (!(t & 31)) peaks[threadIdx.x / 32] = peak;
    __syncthreads();
    if (row >= rows) return;
    peak = fmaxf(peak, peaks[(threadIdx.x / 32) ^ 1]);
    const float s = fmaxf(peak * (1.f / 127.f), 1.e-30f);
    if (!t) scale[row] = s;
    const float inv = 1.f / s;
    q[row * 64 + t] = make_uint2(quant4(v,inv), quant4(v+4,inv));
}

API int wqt_prepare(const uint4* x, uint2* q, float* scale, int rows, cudaStream_t stream) {
    if (rows) prepare<<<(rows+3)/4,256,0,stream>>>(x,q,scale,rows);
    return cudaGetLastError();
}
