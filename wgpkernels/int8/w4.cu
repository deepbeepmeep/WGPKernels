// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// Included by int8_gemm.cu. Also builds independently for an older W4-capable INT8 library.
#if !defined(__HIP__)
#include <cuda_runtime.h>
#include <cstdint>
#if defined(_WIN32)
#define W4_API extern "C" __declspec(dllexport)
#else
#define W4_API extern "C" __attribute__((visibility("default")))
#endif

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t select) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(select));
    return d;
}

// Eight W4 weights (the index nibbles of a word, the first weight lowest) as eight INT8 bytes (first: weights 0-3), from the 16 INT8 levels of
// their group (levels.x holds levels 0-3): byte permutes pick levels 0-7 and 8-15 by the low three index bits, and the sign-replicating
// form of prmt turns each index's top bit into a byte mask (selectors 0xD9C8 / 0xFBEA: the sign bits of bytes 0 / 2 and 1 / 3 of the
// word shifted by 4 and of the word).
__device__ __forceinline__ void w4_decode8(uint32_t nibbles, uint4 levels, uint32_t& first, uint32_t& second) {
    const uint32_t select = nibbles & 0x77777777u, select_high = select >> 16, shifted = nibbles << 4;
    const uint32_t mask0 = prmt(shifted, nibbles, 0xD9C8u), mask1 = prmt(shifted, nibbles, 0xFBEAu);
    first = (prmt(levels.z, levels.w, select) & mask0) | (prmt(levels.x, levels.y, select) & ~mask0);
    second = (prmt(levels.z, levels.w, select_high) & mask1) | (prmt(levels.x, levels.y, select_high) & ~mask1);
}

#endif

// The INT8 value of a W4 level at E4M3 scale code `code`: rint(level * scale) clamped to [-127, 127], as the checkpoint format decodes it.
__device__ __forceinline__ uint8_t w4_level(float level, int code) {
    const int e = (code >> 3) & 15, mantissa = code & 7;
    const float scale = ldexpf(e ? 1.f + mantissa * 0.125f : mantissa * 0.125f, e ? e - 7 : -6);
    const float value = rintf(__fmul_rn(level, code & 0x80 ? -scale : scale));
    return uint8_t(int8_t(fminf(fmaxf(value, -127.f), 127.f)));
}

#if !defined(__HIP__)
// Decode a W4 matrix once for all token tiles or unpack a bounded batch of
// routed experts. The table lives on the current stream, never across loads.
__global__ void w4_make_table(const float* levels, uint8_t* lut) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    lut[i] = w4_level(levels[i & 15], i >> 4);
}

template<bool ROUTED>
__global__ void w4_expand(const uint2* packed, const uint8_t* codes, const uint4* lut, uint4* values,
                          const int64_t* pointers, const int64_t* order, float* channels, int field, int n, int groups) {
    const int e = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= groups) return;
    if constexpr (ROUTED) {
        const int64_t* src = pointers + 6 * order[e] + field;
        packed = reinterpret_cast<const uint2*>(src[0]);
        codes = reinterpret_cast<const uint8_t*>(src[1]);
        if (i < n) channels[e * n + i] = reinterpret_cast<const float*>(src[2])[i];
    }
    const uint2 indices = packed[i];
    const uint4 levels = lut[codes[i]];
    uint4 result;
    w4_decode8(indices.x, levels, result.x, result.y);
    w4_decode8(indices.y, levels, result.z, result.w);
    values[int64_t(e) * groups + i] = result;
}

W4_API int wq8_expand_w4(const uint2* packed, const uint8_t* codes, const float* levels, uint4* lut, uint4* values,
                      const int64_t* pointers, const int64_t* order, float* channels, int field, int count, int n, int k, cudaStream_t stream) {
    if (k <= 0 || k % 64 || n <= 0 || int64_t(n) * k > INT32_MAX || count <= 0 || count > 65535 ||
        !levels || !lut || !values || (pointers ? !order || !channels || (field != 0 && field != 3) : !packed || !codes || count != 1)) return -2;
    const int groups = (n * k) / 16;
    w4_make_table<<<16, 256, 0, stream>>>(levels, reinterpret_cast<uint8_t*>(lut));
    dim3 grid((groups + 255) / 256, count);
    if (pointers)
        w4_expand<true><<<grid, 256, 0, stream>>>(nullptr, nullptr, lut, values, pointers, order, channels, field, n, groups);
    else
        w4_expand<false><<<grid, 256, 0, stream>>>(packed, codes, lut, values, nullptr, nullptr, nullptr, 0, n, groups);
    return int(cudaGetLastError());
}
#undef W4_API
#endif
