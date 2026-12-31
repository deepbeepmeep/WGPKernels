// From WanGP's build of LightX2V's lightx2v_kernel (lightx2v_kernel/csrc/moe/inkling2_moe_sm120.cu, moe_ops 0.0.4): the routed-expert kernels of
// prompt passes, with down-projection stripes and a strided slot sum. WGPKernels' C interface (../nvfp4.cu) allocates nothing.
// Copyright (c) 2026 DeepBeepMeep - modifications for WGPKernels include the projection layout and removal of the PyTorch glue, Apache License 2.0
//
// Routed experts for prompt passes on Blackwell block-scaled tensor cores (sm_120a / sm_121a), made for Inkling 2, for any widths: hidden and
// intermediate sizes are arguments (multiples of 64 for NVFP4, of 128 for MXFP8), the block scales stream with the pipeline stages, so the
// shared memory of a CTA does not depend on them.
//
// Copyright (c) 2026 DeepBeepMeep. Licensed under the Apache License, Version 2.0 (as the rest of lightx2v_kernel).
//
// Portions (the block-scaled mma.sync wrappers, the ldmatrix fragment addressing of the 16 x 8 x 64 / 16 x 8 x 32 tiles and the
// interleaved gate / up row mapping of a 128-row weight tile) are adapted from Strata, engine/src/inkling2/cuda/ink_moe_fp4_sm120.cu:
//
//   MIT License
//
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// What is computed (the checkpoint's hf_quant_config.json "required_activation_quantization", as SGLang / vLLM run it on Blackwell):
//   NVFP4 layers: the hidden row of a token (2,304 BF16 values) is quantized once ("fouroversix_mae": outer scale amax / 1536 per row,
//   an E4M3 scale per block of 16 mapping the block maximum to 6 or to 4 of the E2M1 grid, whichever gives the smaller sum of absolute
//   errors, ties to 6; E2M1 nearest, ties to the even code, saturating at 6); gate / up = codes x codes on the tensor cores times the
//   row's outer scale and the expert's factor, each rounded to BF16; h = BF16(softcap(g, c0) * sigmoid(g) * softcap(u, c1) * routing
//   weight), quantized per (token, expert) row of 1,152 values the same way; the down projection likewise, each expert's output
//   rounded to BF16; the top-k outputs of a token summed in float32 in slot order.
//   MXFP8 layers: the same with a power-of-two scale 2^ceil(log2(amax / 448)) per 32 values and E4M3 values (no outer scale, no factor).
// Pairs are binned by expert on the device (a stable counting sort: deterministic). Every output element is the tensor cores' dot product of
// its own row and column over the same sequence of K steps: a row's result does not depend on the other rows of the chunk or on the tile size.
// Weights are read where they are, through a pointer table: one int64 row per expert (w13, w2, w13 scales, w2 scales, then for NVFP4 the
// addresses of the float32 factors of both projections); an expert whose w13 or w2 address is 0 contributes nothing.

#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace inkling2_moe {

constexpr int kInklingInter = 1152;  // inkling2_prefill's intermediate size
constexpr int kMaxExperts = 256;
constexpr int kMaxWidth = 16384;  // the quantizers' widest row (8 blocks of 16 per thread)
constexpr int NVFP4 = 0, MXFP8 = 1;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)  // the block-scaled MMA: sm_120a / sm_121a only
#define INK_BLOCK_SCALED 1
#endif

// ---- rounding helpers (explicit IEEE operations: nothing is contracted) ------------------------------------------------------------
__device__ __forceinline__ float e2m1_round(float q, uint32_t& code) {
  // nearest E2M1 value, ties to the even code, saturating at 6 (the reference's thresholds)
  const float a = fabsf(q);
  const int i = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
  const float v = i <= 4 ? 0.5f * (float)i : (i == 5 ? 3.0f : (i == 6 ? 4.0f : 6.0f));
  code = (uint32_t)i | ((__float_as_uint(q) >> 28) & 8u);
  return copysignf(v, q);
}

__device__ __forceinline__ float e4m3_value(uint8_t byte) {
  __nv_fp8_e4m3 f;
  f.__x = byte;
  return (float)f;
}

__device__ __forceinline__ uint8_t e4m3_byte(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void load_bf16x16(const __nv_bfloat16* p, float (&v)[16]) {
  const uint4 a = reinterpret_cast<const uint4*>(p)[0], b = reinterpret_cast<const uint4*>(p)[1];
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = __uint_as_float(w[j] << 16);
    v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
}

// ---- NVFP4 "fouroversix_mae" rows: one thread per block of 16 values ---------------------------------------------------------------
// codes: [rows, K / 2] (even column in the low nibble), scales: [rows, scale_stride] E4M3 bytes, outer: [rows] float32 (amax / 1536).
// n_rows (device, may be null): rows past it are not quantized (the rows of the pairs actually routed). PER: blocks per thread, at least K / 16 / 128.
// TILED selects high-first codes, tiled scales, gate/up row order and SwiGLU7.
// PAIR independently selects residual quantization and the second MMA.
template <int PER, bool PAIR, bool TILED = PAIR>
__global__ void __launch_bounds__(128) quant_nvfp4_rows(const __nv_bfloat16* __restrict__ x, int K, const int* __restrict__ n_rows, uint8_t* __restrict__ codes,
                                                         uint8_t* __restrict__ scales, int scale_stride, float* __restrict__ outer) {
  const int NB = K / 16;
  const int64_t row = blockIdx.x;
  if (n_rows != nullptr && row >= *n_rows) return;
  const __nv_bfloat16* xr = x + row * K;
  float v[PER][16], bmax[PER], amax = 0.0f;
#pragma unroll
  for (int p = 0; p < PER; ++p) {
    const int b = threadIdx.x + 128 * p;
    bmax[p] = 0.0f;
    if (b < NB) {
      load_bf16x16(xr + 16 * b, v[p]);
#pragma unroll
      for (int j = 0; j < 16; ++j) bmax[p] = fmaxf(bmax[p], fabsf(v[p][j]));
      amax = fmaxf(amax, bmax[p]);
    }
  }
  __shared__ float s_max[4];
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
  if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  const float encoder = fminf(__fdiv_rn(1536.0f, amax), FLT_MAX);
  const float decoder = __frcp_rn(encoder);
  const float out_scale = __fmul_rn(amax, (float)(1.0 / 1536.0));
  if (threadIdx.x == 0) outer[row] = out_scale;
#pragma unroll
  for (int p = 0; p < PER; ++p) {
    const int b = threadIdx.x + 128 * p;
    if (b >= NB) continue;
    // The tiled layout stores high nibbles first. Both terms share the row scale, each has its own block scale.
    float rem[16];
#pragma unroll
    for (int term = 0; term < (PAIR ? 2 : 1); ++term) {
      uint64_t best_codes = 0;
      uint8_t best_scale = 0;
      float best_err = 0.0f;
#pragma unroll
      for (int cand = 0; cand < 2; ++cand) {  // the block maximum mapped to 6, then to 4
        const float d = cand == 0 ? (float)(1.0 / 6.0) : 0.25f;
        const uint8_t sbyte = e4m3_byte(fminf(__fmul_rn(bmax[p], __fmul_rn(encoder, d)), 448.0f));
        const float s = e4m3_value(sbyte);
        const float inv = fminf(__frcp_rn(__fmul_rn(s, decoder)), FLT_MAX);
        float err[16], residual[16];
        uint64_t packed = 0;
        if constexpr (TILED) {
#pragma unroll
          for (int j = 0; j < 16; j += 2) {
            // Native E2M1x2 RNE. Keep float inputs (half would double round near a midpoint)
            // and the original FP32 residual and pairwise error reduction.
            const float2 f = {__fmul_rn(v[p][j], inv), __fmul_rn(v[p][j + 1], inv)};
            const uint32_t byte = __nv_cvt_float2_to_fp4x2(f, __NV_E2M1, cudaRoundNearest);
            const float2 q = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1)));
            const uint32_t bits = (byte >> 4) | ((byte & 15u) << 4);
            packed |= (uint64_t)bits << (4 * j);
            residual[j] = __fsub_rn(v[p][j], __fmul_rn(__fmul_rn(q.x, s), out_scale));
            residual[j + 1] = __fsub_rn(v[p][j + 1], __fmul_rn(__fmul_rn(q.y, s), out_scale));
            err[j] = fabsf(residual[j]);
            err[j + 1] = fabsf(residual[j + 1]);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            uint32_t c;
            const float q = e2m1_round(__fmul_rn(v[p][j], inv), c);
            packed |= (uint64_t)c << (4 * j);
            residual[j] = __fsub_rn(v[p][j], __fmul_rn(__fmul_rn(q, s), out_scale));
            err[j] = fabsf(residual[j]);
          }
        }
#pragma unroll
        for (int width = 8; width >= 1; width >>= 1)  // the pairwise order of the reference: (e0 + e1) + (e2 + e3) ...
#pragma unroll
          for (int j = 0; j < width; ++j) err[j] = __fadd_rn(err[2 * j], err[2 * j + 1]);
        if (cand == 0 || err[0] < best_err) {
          best_codes = packed;
          best_scale = sbyte;
          best_err = err[0];
          if (PAIR && term == 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) rem[j] = residual[j];
          }
        }
      }
      const int64_t index = PAIR ? row * 2 + term : row;
      *reinterpret_cast<uint2*>(codes + index * (K / 2) + 8 * b) = make_uint2((uint32_t)best_codes, (uint32_t)(best_codes >> 32));
      scales[index * scale_stride + b] = best_scale;
      if (PAIR && term == 0) {
        bmax[p] = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          v[p][j] = rem[j];
          bmax[p] = fmaxf(bmax[p], fabsf(rem[j]));
        }
      }
    }
  }
}

// ---- MXFP8 rows: one thread per block of 32 values -------------------------------------------------------------------------------------
// values: [rows, K] E4M3 bytes, scales: [rows, scale_stride] UE8M0 bytes (2^(byte - 127), byte 0 = 2^-127).
__global__ void __launch_bounds__(128) quant_mxfp8_rows(const __nv_bfloat16* __restrict__ x, int K, const int* __restrict__ n_rows, uint8_t* __restrict__ values,
                                                         uint8_t* __restrict__ scales, int scale_stride) {
  const int NB = K / 32;
  const int64_t row = blockIdx.x;
  if (n_rows != nullptr && row >= *n_rows) return;
  for (int b = threadIdx.x; b < NB; b += 128) {
    float v[2][16];
    load_bf16x16(x + row * K + 32 * b, v[0]);
    load_bf16x16(x + row * K + 32 * b + 16, v[1]);
    float bmax = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[h][j]));
    const float raw = __fmul_rn(bmax, (float)(1.0 / 448.0));
    const uint32_t e = raw <= 0x1p-127f ? 0u : min(((__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u) >> 23, 254u);
    const float scale = fmaxf(__uint_as_float(e << 23), 0x1p-127f);
    const float inverse = e == 0 ? 0x1p127f : __frcp_rn(scale);
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t word = 0;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int k = 4 * j + t;
        word |= (uint32_t)e4m3_byte(fminf(fmaxf(__fmul_rn(v[k >> 4][k & 15], inverse), -448.0f), 448.0f)) << (8 * t);
      }
      w[j] = word;
    }
    uint4* dst = reinterpret_cast<uint4*>(values + row * K + 32 * b);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    scales[row * scale_stride + b] = (uint8_t)e;
  }
}

// ---- binning: a stable counting sort of the (token, slot) pairs by expert, and the tile list --------------------------------------------
// sorted: [pairs] pair index by place (experts in id order, pairs of an expert in pair order).
// tiles: int4 {expert, first compact place, rows, offset from compact place to sorted place}.
// meta: {tiles, routed pairs}. Pairs whose id is negative or whose expert has no w13 / w2 address are not routed.
// PREPARE sorts all valid ids once per input chunk. meta then holds the exclusive offsets of all experts.
template <typename Id, bool PREPARE = false>
__global__ void __launch_bounds__(1024) bin_pairs(const Id* __restrict__ ids, int pairs, const int64_t* __restrict__ table, int stride, int experts,
                                                  int tile_rows, int* __restrict__ sorted, int4* __restrict__ tiles, int* __restrict__ meta,
                                                  int chunk_pairs = 0) {
  if constexpr (PREPARE) {
    const int first = blockIdx.x * chunk_pairs;
    ids += first;
    sorted += first;
    meta += (int64_t)blockIdx.x * (experts + 1);
    pairs = min(pairs - first, chunk_pairs);
  }
  __shared__ int s_warp[32][kMaxExperts];
  __shared__ int s_count[kMaxExperts], s_next[kMaxExperts];
  [[maybe_unused]] __shared__ int s_tile[kMaxExperts];
  __shared__ unsigned char s_live[kMaxExperts];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int e = tid; e < experts; e += 1024) {
    s_live[e] = PREPARE || (table[(int64_t)e * stride] != 0 && table[(int64_t)e * stride + 1] != 0);
    s_count[e] = 0;
  }
  __syncthreads();
  for (int p = tid; p < pairs; p += 1024) {
    const int64_t e = (int64_t)ids[p];
    if (e >= 0 && e < experts && s_live[e]) atomicAdd(&s_count[e], 1);  // integer counts: the same whatever the order
  }
  __syncthreads();
  if (tid == 0) {
    int place = 0;
    [[maybe_unused]] int tile = 0;
    for (int e = 0; e < experts; ++e) {
      s_next[e] = place;
      place += s_count[e];
      if constexpr (!PREPARE) {
        s_tile[e] = tile;
        tile += (s_count[e] + tile_rows - 1) / tile_rows;
      }
    }
    if constexpr (PREPARE) {
      meta[experts] = place;
    } else {
      meta[0] = tile;
      meta[1] = place;
    }
  }
  __syncthreads();
  for (int e = tid; e < experts; e += 1024) {
    if constexpr (PREPARE) {
      meta[e] = s_next[e];
    } else {
      for (int k = 0; k * tile_rows < s_count[e]; ++k) tiles[s_tile[e] + k] = make_int4(e, s_next[e] + k * tile_rows, min(tile_rows, s_count[e] - k * tile_rows), 0);
    }
  }
  const unsigned lower = (1u << lane) - 1u;
  for (int round = 0; round * 1024 < pairs; ++round) {
    for (int i = tid; i < 32 * kMaxExperts; i += 1024) (&s_warp[0][0])[i] = 0;
    __syncthreads();
    const int p = round * 1024 + tid;
    int e = -1;
    if (p < pairs) {
      const int64_t id = (int64_t)ids[p];
      if (id >= 0 && id < experts && s_live[id]) e = (int)id;
    }
    const unsigned same = __match_any_sync(0xFFFFFFFFu, e);
    const int rank = __popc(same & lower);
    if (e >= 0 && rank == 0) s_warp[warp][e] = __popc(same);
    __syncthreads();
    for (int x = tid; x < experts; x += 1024) {
      int run = s_next[x];
      for (int w = 0; w < 32; ++w) {
        const int c = s_warp[w][x];
        s_warp[w][x] = run;
        run += c;
      }
      s_next[x] = run;
    }
    __syncthreads();
    if (e >= 0) sorted[s_warp[warp][e] + rank] = p;
    __syncthreads();
  }
}

// Stable routing for long tiled passes. Each block ranks 1024 pairs locally, then a
// prefix per expert gives its global destination. Borrow the unused intermediate
// before gate/up. No extra storage survives a call or a streamed weight batch.
template <typename Id>
__global__ void __launch_bounds__(1024) local_ranks(const Id* ids, int pairs, int experts, int* counts, int* ranks) {
  __shared__ int by_warp[32][kMaxExperts];
  const int t = threadIdx.x, p = blockIdx.x * 1024 + t;
  const int64_t id = p < pairs ? ids[p] : -1;
  const int e = (id >= 0 && id < experts) ? int(id) : -1;
  for (int i = t; i < 32 * kMaxExperts; i += 1024) by_warp[i / kMaxExperts][i % kMaxExperts] = 0;
  __syncthreads();
  const unsigned same = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(same & ((1u << (t & 31)) - 1));
  if (e >= 0 && !rank) by_warp[t >> 5][e] = __popc(same);
  __syncthreads();
  if (t < experts) {
    int pos = 0;
#pragma unroll
    for (int w = 0; w < 32; ++w) {
      const int n = by_warp[w][t];
      by_warp[w][t] = pos;
      pos += n;
    }
    counts[blockIdx.x * experts + t] = pos;
  }
  __syncthreads();
  if (p < pairs) ranks[p] = e < 0 ? -1 : (by_warp[t >> 5][e] + rank) * kMaxExperts + e;
}

__global__ void expert_prefix(int* counts, int blocks, int experts, int* offsets) {
  __shared__ int sums[kMaxExperts];
  const int e = threadIdx.x;
  int end = 0;
  if (e < experts) {
    for (int b = 0; b < blocks; ++b) {
      const int i = b * experts + e, c = counts[i];
      counts[i] = end;
      end += c;
    }
  }
  sums[e] = end;
  for (int step = 1; step < experts; step *= 2) {
    __syncthreads();
    const int before = e >= step ? sums[e - step] : 0;
    __syncthreads();
    end += before;
    sums[e] = end;
  }
  if (e < experts) offsets[e + 1] = end;
  if (!e) offsets[0] = 0;
}

__global__ void place_pairs(const int* ranks, const int* counts, int pairs, int experts, const int* offsets, int* sorted) {
  const int p = blockIdx.x * 256 + threadIdx.x;
  if (p >= pairs) return;
  const int rank = ranks[p];
  if (rank < 0) return;
  const int e = rank % kMaxExperts;
  sorted[offsets[e] + counts[(p / 1024) * experts + e] + rank / kMaxExperts] = p;
}

inline void parallel_bins(const void* ids, bool wide, int pairs, int experts, int* sorted, int* offsets, int* scratch, cudaStream_t stream) {
  const int blocks = (pairs + 1023) / 1024;
  int* counts = scratch + pairs;
  if (wide) local_ranks<<<blocks, 1024, 0, stream>>>(static_cast<const int64_t*>(ids), pairs, experts, counts, scratch);
  else local_ranks<<<blocks, 1024, 0, stream>>>(static_cast<const int32_t*>(ids), pairs, experts, counts, scratch);
  expert_prefix<<<1, kMaxExperts, 0, stream>>>(counts, blocks, experts, offsets);
  place_pairs<<<(pairs + 255) / 256, 256, 0, stream>>>(scratch, counts, pairs, experts, offsets, sorted);
}

// Only the pointer table changes between streamed batches. Compact the live experts' tile
// descriptors, keeping their pair indices in the original sorted array. One block per chunk.
__global__ void select_tiles(const int* offsets, const int64_t* table, int stride, int experts,
                             int tr, int4* tiles, int* meta) {
  __shared__ int2 sums[kMaxExperts];
  const int e = threadIdx.x;
  const bool live = e < experts && table[e * stride] && table[e * stride + 1];
  const int source = live ? offsets[e] : 0;
  const int rows = live ? offsets[e + 1] - source : 0;
  const int count = (rows + tr - 1) / tr;
  int2 end = make_int2(rows, count);
  sums[e] = end;
  for (int step = 1; step < experts; step *= 2) {
    __syncthreads();
    const int2 prev = e >= step ? sums[e - step] : make_int2(0, 0);
    __syncthreads();
    end.x += prev.x;
    end.y += prev.y;
    sums[e] = end;
  }
  if (e == experts - 1) {
    meta[0] = end.y;
    meta[1] = end.x;
  }
  const int first = end.x - rows;
  for (int k = 0; k < count; ++k)
    tiles[end.y - count + k] = make_int4(e, first + k * tr, min(tr, rows - k * tr), source - first);
}

#if defined(INK_BLOCK_SCALED)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* src) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(src)));
}

template <int KIND>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  if constexpr (KIND == NVFP4)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// cap * tanh(x / cap) with x / cap as PyTorch divides by a scalar (times its float32 reciprocal), the reference's arithmetic
__device__ __forceinline__ float softcap(float x, float cap) { return cap > 0.0f ? __fmul_rn(tanhf(__fmul_rn(x, __frcp_rn(cap))), cap) : x; }

// ---- the grouped GEMMs ---------------------------------------------------------------------------------------------------------------------
// A CTA computes 128 weight rows of one expert for a tile of up to TR pairs routed to it: 8 warps, N_WN of them across the pairs (16
// each), N_WF across the rows. K advances by k-steps of 32 bytes per row (64 E2M1 or 32 E4M3 values), KS k-steps per pipeline stage, the
// block scales of these k-steps with them (an E4M3 word per NVFP4 k-step, a UE8M0 byte per MXFP8 k-step); the last stage may be partial.
template <int KIND, bool TILED, bool PAIR>
struct Stage {
  static constexpr int KS = TILED ? 2 : (KIND == NVFP4 ? 3 : 4);  // 64, 96 or 128 bytes per row
  static constexpr int STRIDE = 32 * KS + (TILED ? 0 : 16);        // tiled rows use XOR addressing instead of padding
  static constexpr int WORDS = KIND == NVFP4 ? KS : 1;
  static constexpr int DEPTH = TILED && PAIR ? 2 : 3;
};

template <int KIND, int TR, bool PAIR, bool TILED>
constexpr int smem_bytes() {
  using G = Stage<KIND, TILED, PAIR>;
  constexpr int kStages = G::DEPTH;
  return kStages * (128 + (PAIR ? 2 : 1) * TR) * (G::STRIDE + 4 * G::WORDS) + TR * 16;
}

// GU: act = quantized hidden rows by token (K = hidden), writes h (BF16 [places, N = intermediate]) by place; DN: act = quantized h by place
// (K = intermediate), writes a stripe of y (BF16 [pairs, N] starting at hidden column col) by pair. The rows of a last block past N are read from the expert's first rows,
// computed, never stored. raw (debug, may be null): the float32 sums before their BF16 rounding (GU [places, 2 * N] gate / up interleaved as
// the weight rows, DN [pairs, N]).
template <int KIND, bool GU, int TR, bool PAIR = false, bool TILED = PAIR>
__global__ void __launch_bounds__(256) grouped_gemm(const int64_t* __restrict__ table, int stride, const int4* __restrict__ tiles, const int* __restrict__ meta,
                                                    const int* __restrict__ sorted, int topk, const float* __restrict__ probs, const uint8_t* __restrict__ act,
                                                    const uint8_t* __restrict__ act_scales, const float* __restrict__ act_outer, __nv_bfloat16* __restrict__ out,
                                                    float* __restrict__ raw, float cap_gate, float cap_up, int width, int N, int col) {
#if defined(INK_BLOCK_SCALED)
  // The tiled ABI fixes both reductions. Two MMA steps make a complete
  // 64-byte span with no partial stage, including the last iteration.
  const int K = TILED ? (GU ? 512 : 2048) : width;
  using G = Stage<KIND, TILED, PAIR>;
  constexpr int kStages = G::DEPTH;
  constexpr int TERMS = PAIR ? 2 : 1;
  constexpr int KS = G::KS, STRIDE = G::STRIDE, WORDS = G::WORDS;
  constexpr int N_WN = TR / 16, N_WF = 8 / N_WN, W_PER_WF = 128 / N_WF, NI = W_PER_WF / 16;
  const int row_bytes = KIND == NVFP4 ? K / 2 : K, ksteps = row_bytes / 32, nst = (ksteps + KS - 1) / KS;
  const int scale_bytes = KIND == NVFP4 ? K / 16 : K / 32, scale_words = scale_bytes / 4, act_stride = (scale_bytes + 15) / 16 * 16;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* s_w = smem;                                                         // [stages][128][STRIDE]
  uint8_t* s_a = s_w + kStages * 128 * STRIDE;                                 // [stages][TR][STRIDE]
  uint32_t* s_ws = reinterpret_cast<uint32_t*>(s_a + kStages * TERMS * TR * STRIDE);   // [stages][128][WORDS]
  uint32_t* s_as = s_ws + kStages * 128 * WORDS;                               // [stages][TR][WORDS]
  int* s_src = reinterpret_cast<int*>(s_as + kStages * TERMS * TR * WORDS);            // activation row of each pair of the tile
  int* s_dst = s_src + TR;                                                     // GU: place, DN: pair
  float* s_gamma = reinterpret_cast<float*>(s_dst + TR);
  float* s_outer = s_gamma + TR;

  // Keep the down projection's activation tile in cache across the four output slices.
  const int job = blockIdx.y * gridDim.x + blockIdx.x;
  const int tile_id = TILED && !GU ? job / gridDim.y : blockIdx.x;
  if (tile_id >= meta[0]) return;
  const int4 tile = tiles[tile_id];
  const int expert = tile.x, first = tile.y, nrows = tile.z;
  const int fb = TILED && !GU ? job % gridDim.y : blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wf = warp / N_WN, wn = warp % N_WN, nb0 = 16 * wn;
  const int g = lane >> 2, tig = lane & 3, lm = lane >> 3, l8 = lane & 7, tidx_a = g + (tig & 1) * 8;
  const int64_t* entry = table + (int64_t)expert * stride;
  const uint8_t* weights = reinterpret_cast<const uint8_t*>(entry[GU ? 0 : 1]) + (GU ? 0 : (int64_t)col * row_bytes);
  const uint8_t* wscales = reinterpret_cast<const uint8_t*>(entry[GU ? 2 : 3]) + (GU ? 0 : (int64_t)col * scale_bytes);

  if (tid < TR) {
    const int r = tid < nrows ? tid : 0;  // columns past the tile read its first row: computed, never stored
    const int place = first + r, pair = sorted[place + (TILED ? tile.w : 0)];
    s_src[tid] = GU ? pair / topk : place;
    s_dst[tid] = GU ? place : pair;
    if constexpr (!TILED) s_gamma[tid] = probs[pair];
    s_outer[tid] = KIND == NVFP4 ? act_outer[s_src[tid]] : 1.0f;
  }
  __syncthreads();

  // GU: output o of the block is the pair of rows (2 o, 2 o + 1) (gate, up); the 128 rows of a block are 64 outputs, by groups of 8
  auto weight_row = [&](int ur) -> int {
    if constexpr (GU) {
      const int o = fb * 64 + 8 * (ur >> 4) + (ur & 7);
      if constexpr (TILED) return o < N ? o + N * ((ur >> 3) & 1) : 0;  // [all gates | all up]
      return o < N ? 2 * o + ((ur >> 3) & 1) : 0;
    } else {
      return fb * 128 + ur < N ? fb * 128 + ur : 0;
    }
  };
  // the 16-byte chunks of a stage: 2 * KS per row, the weights' spread over the 256 threads, the activations' likewise
  constexpr int CHUNKS = 2 * KS, WCH = 128 * CHUNKS / 256, ACH = (TR * CHUNKS + 255) / 256;
  // XOR the second and third row bits into the 16-byte column index:
  // distinct banks for eight ldmatrix rows without per-row padding.
  auto smem_offset = [](int row, int part) {
    return row * STRIDE + 16 * (TILED ? part ^ ((row >> 1) & 3) : part);
  };
  const uint8_t* wsrc[WCH];
  int wdst[WCH], wks[WCH];
#pragma unroll
  for (int j = 0; j < WCH; ++j) {
    const int c = tid + 256 * j, r = c / CHUNKS, part = c % CHUNKS;
    wsrc[j] = weights + (int64_t)weight_row(r) * row_bytes + 16 * part;
    wdst[j] = smem_offset(r, part);
    wks[j] = part >> 1;
  }
  const uint8_t* asrc[ACH];
  int adst[ACH], aks[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int c = tid + 256 * j, r = c / CHUNKS, part = c % CHUNKS;
    asrc[j] = c < TR * CHUNKS ? act + (int64_t)s_src[r] * TERMS * row_bytes + 16 * part : nullptr;
    adst[j] = smem_offset(r, part);
    aks[j] = part >> 1;
  }

  auto issue = [&](int stage) {
    const int buf = stage % kStages, left = ksteps - stage * KS, word0 = stage * WORDS, words = min(WORDS, scale_words - word0);
#pragma unroll
    for (int j = 0; j < WCH; ++j)
      if (wks[j] < left) cp16(s_w + buf * 128 * STRIDE + wdst[j], wsrc[j] + stage * 32 * KS);
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      if (asrc[j] != nullptr && aks[j] < left) {
#pragma unroll
        for (int t = 0; t < TERMS; ++t)
          cp16(s_a + (buf * TERMS + t) * TR * STRIDE + adst[j], asrc[j] + t * row_bytes + stage * 32 * KS);
      }
    for (int c = tid; c < 128 * WORDS; c += 256) {
      const int r = c / WORDS, w = c % WORDS;
      if (w < words) {
        const int wr = weight_row(r);
        const int64_t offset = TILED ? (int64_t)(wr / 128) * 128 * scale_bytes + 512 * (word0 + w) + 16 * (wr % 32) + 4 * ((wr / 32) % 4)
                                    : (int64_t)wr * scale_bytes + 4 * (word0 + w);
        cp4(s_ws + (buf * 128 + r) * WORDS + w, wscales + offset);
      }
    }
    for (int c = tid; c < TR * WORDS; c += 256) {
      const int r = c / WORDS, w = c % WORDS;
      if (w < words) {
#pragma unroll
        for (int t = 0; t < TERMS; ++t)
          cp4(s_as + ((buf * TERMS + t) * TR + r) * WORDS + w, act_scales + ((int64_t)s_src[r] * TERMS + t) * act_stride + 4 * (word0 + w));
      }
    }
  };
#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < nst) issue(st);
    asm volatile("cp.async.commit_group;\n");
  }

  float acc[NI][2][4];
#pragma unroll
  for (int i = 0; i < NI; ++i)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][n][j] = 0.0f;
  const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
  const int a_off = smem_offset(W_PER_WF * wf + 8 * (lm & 1) + l8, lm >> 1);
  const int b_off = smem_offset(nb0 + 8 * (lm >> 1) + l8, lm & 1);

  for (int it = 0; it < nst; ++it) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2));
    __syncthreads();
    if (it + kStages - 1 < nst) issue(it + kStages - 1);
    asm volatile("cp.async.commit_group;\n");
    const int buf = it % kStages, left = ksteps - it * KS;
    const uint8_t* sw = s_w + buf * 128 * STRIDE;
    const uint8_t* sa = s_a + buf * TERMS * TR * STRIDE;
    const uint32_t* sws = s_ws + buf * 128 * WORDS;
    const uint32_t* sas = s_as + buf * TERMS * TR * WORDS;
    if (TILED || on0) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        if (ks >= left) break;
        uint32_t bq[4];
        [[maybe_unused]] uint32_t residual_q[4];
        if constexpr (PAIR) ldsm4(residual_q, sa + TR * STRIDE + (TILED ? b_off ^ (32 * ks) : b_off + 32 * ks));
        ldsm4(bq, sa + (TILED ? b_off ^ (32 * ks) : b_off + 32 * ks));
        uint32_t sfb0, sfb1;
        if constexpr (KIND == NVFP4) {
          sfb0 = sas[(nb0 + g) * WORDS + ks];
          sfb1 = sas[(nb0 + 8 + g) * WORDS + ks];
        } else {
          sfb0 = (sas[nb0 + g] >> (8 * ks)) & 0xFFu;
          sfb1 = (sas[nb0 + 8 + g] >> (8 * ks)) & 0xFFu;
        }
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          uint32_t a[4];
          ldsm4(a, sw + (TILED ? a_off ^ (32 * ks) : a_off + 32 * ks) + 16 * i * STRIDE);
          const int ar = W_PER_WF * wf + 16 * i + tidx_a;
          const uint32_t sfa = KIND == NVFP4 ? sws[ar * WORDS + ks] : (sws[ar] >> (8 * ks)) & 0xFFu;
          mma<KIND>(acc[i][0], a, bq[0], bq[1], sfa, sfb0);
          if (TILED || on1) mma<KIND>(acc[i][1], a, bq[2], bq[3], sfa, sfb1);
          if constexpr (PAIR) {
            mma<KIND>(acc[i][0], a, residual_q[0], residual_q[1], sfa, sas[(TR + nb0 + g) * WORDS + ks]);
            if (TILED || on1) mma<KIND>(acc[i][1], a, residual_q[2], residual_q[3], sfa, sas[(TR + nb0 + 8 + g) * WORDS + ks]);
          }
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n");

  const float factor = KIND == NVFP4 ? *reinterpret_cast<const float*>(entry[GU ? 4 : 5]) : 1.0f;
  (void)factor;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (!(n == 0 ? on0 : on1)) continue;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int r = nb0 + 8 * n + 2 * tig + c;
      if (r >= nrows) continue;
      const float outer = s_outer[r];
      (void)outer;
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        float v0 = acc[i][n][c], v1 = acc[i][n][2 + c];
        if constexpr (KIND == NVFP4) {
          v0 = __fmul_rn(__fmul_rn(v0, outer), factor);
          v1 = __fmul_rn(__fmul_rn(v1, outer), factor);
        }
        if constexpr (GU) {  // v0: gate, v1: up of output o
          const int o = fb * 64 + 8 * ((W_PER_WF * wf) / 16 + i) + g;
          if (o >= N) continue;
          const int64_t place = s_dst[r];
          if (raw != nullptr) {
            raw[place * 2 * N + 2 * o] = v0;
            raw[place * 2 * N + 2 * o + 1] = v1;
          }
          if constexpr (TILED) {  // SwiGLU7 on FP32 products. The routing weight applies after the down projection.
            const float g7 = fminf(7.0f, v0), u7 = fmaxf(-7.0f, fminf(7.0f, v1));
            out[place * N + o] = __float2bfloat16_rn(g7 * (1.f / (1.f + expf(-1.702f * g7))) * (u7 + 1.f));
          } else {
            const float gate = __bfloat162float(__float2bfloat16_rn(v0)), up = __bfloat162float(__float2bfloat16_rn(v1));
            const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
            const float h = __fmul_rn(__fmul_rn(__fmul_rn(softcap(gate, cap_gate), sig), softcap(up, cap_up)), s_gamma[r]);
            out[place * N + o] = __float2bfloat16_rn(h);
          }
        } else {  // v0: output row ch, v1: ch + 8
          const int ch = fb * 128 + W_PER_WF * wf + 16 * i + g;
          const int64_t pair = s_dst[r];
          if (ch < N) {
            if (raw != nullptr) raw[pair * N + ch] = v0;
            out[pair * N + ch] = __float2bfloat16_rn(v0);
          }
          if (ch + 8 < N) {
            if (raw != nullptr) raw[pair * N + ch + 8] = v1;
            out[pair * N + ch + 8] = __float2bfloat16_rn(v1);
          }
        }
      }
    }
  }
#endif
}

// ---- the sum of a token's expert outputs, float32 in slot order --------------------------------------------------------------------------
template <typename Id, typename Out, bool TILED>
__global__ void __launch_bounds__(512) sum_slots(const __nv_bfloat16* __restrict__ y, int hidden, int out_stride, const Id* __restrict__ ids, int topk, const int64_t* __restrict__ table,
                                                  int stride, int experts, Out* __restrict__ out, const float* route, bool add = false) {
  const int64_t token = blockIdx.x;
  for (int c = 8 * threadIdx.x; c < hidden; c += 8 * blockDim.x) {
    float total[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int slot = 0; slot < topk; ++slot) {
      const int64_t pair = token * topk + slot, e = (int64_t)ids[pair];
      if (e < 0 || e >= experts || table[e * stride] == 0 || table[e * stride + 1] == 0) continue;
      const float prob = TILED ? route[pair] : 1.0f;
      const uint4 q = *reinterpret_cast<const uint4*>(y + pair * hidden + c);
      const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        total[2 * j] = __fadd_rn(total[2 * j], prob * __uint_as_float(w[j] << 16));
        total[2 * j + 1] = __fadd_rn(total[2 * j + 1], prob * __uint_as_float(w[j] & 0xFFFF0000u));
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if constexpr (sizeof(Out) == 4) {
        // Finish the slot sum before adding the previous batch, exactly as a separate FP32 add.
        auto& dst = out[token * out_stride + c + j];
        dst = TILED && add ? __fadd_rn(dst, total[j]) : total[j];
      } else
        out[token * out_stride + c + j] = __float2bfloat16_rn(total[j]);
    }
  }
}

// ---- host ----------------------------------------------------------------------------------------------------------------------------------
template <int KIND, bool GU, int TR, bool PAIR = false, bool TILED = PAIR>
void launch_gemm(dim3 grid, cudaStream_t stream, const int64_t* table, int stride, const int4* tiles, const int* meta, const int* sorted, int topk, const float* probs,
                 const uint8_t* act, const uint8_t* act_scales, const float* act_outer, __nv_bfloat16* out, float* raw, float cap_gate, float cap_up, int K, int N, int col) {
  constexpr int bytes = smem_bytes<KIND, TR, PAIR, TILED>();
  static const bool configured = [&] {
    cudaFuncSetAttribute(grouped_gemm<KIND, GU, TR, PAIR, TILED>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    return true;
  }();
  (void)configured;
  grouped_gemm<KIND, GU, TR, PAIR, TILED><<<grid, 256, bytes, stream>>>(table, stride, tiles, meta, sorted, topk, probs, act, act_scales, act_outer, out, raw, cap_gate, cap_up, K, N, col);
}

template <int KIND, bool GU, bool PAIR = false, bool TILED = PAIR>
void dispatch_gemm(int tr, dim3 grid, cudaStream_t stream, const int64_t* table, int stride, const int4* tiles, const int* meta, const int* sorted, int topk, const float* probs,
                   const uint8_t* act, const uint8_t* act_scales, const float* act_outer, __nv_bfloat16* out, float* raw, float cap_gate, float cap_up, int K, int N, int col) {
  if (tr == 16)
    launch_gemm<KIND, GU, 16, PAIR, TILED>(grid, stream, table, stride, tiles, meta, sorted, topk, probs, act, act_scales, act_outer, out, raw, cap_gate, cap_up, K, N, col);
  else if (tr == 32)
    launch_gemm<KIND, GU, 32, PAIR, TILED>(grid, stream, table, stride, tiles, meta, sorted, topk, probs, act, act_scales, act_outer, out, raw, cap_gate, cap_up, K, N, col);
  else
    launch_gemm<KIND, GU, 64, PAIR, TILED>(grid, stream, table, stride, tiles, meta, sorted, topk, probs, act, act_scales, act_outer, out, raw, cap_gate, cap_up, K, N, col);
}

int default_tile_rows(int64_t pairs, int experts) {
  const int64_t per_expert = pairs / experts;  // average pairs per expert
  return per_expert <= 12 ? 16 : (per_expert <= 24 ? 32 : 64);  // RTX 5090, real routing: 64 / 512 / 2,048 tokens best at 16 / 64 / 64
}
static int scale_stride(int64_t K, int64_t kind) { return (int)((kind == NVFP4 ? K / 16 : K / 32) + 15) / 16 * 16; }

template <bool PAIR = false, bool TILED = PAIR>
static void quantize(int64_t kind, const __nv_bfloat16* x, int64_t rows, int K, const int* n_rows, uint8_t* q, uint8_t* scales, float* outer, cudaStream_t stream) {
  if (kind == NVFP4) {
    const int per = (K / 16 + 127) / 128;  // blocks of 16 per thread, a power of two
    auto* f = per <= 1 ? quant_nvfp4_rows<1, PAIR, TILED> : per <= 2 ? quant_nvfp4_rows<2, PAIR, TILED> : per <= 4 ? quant_nvfp4_rows<4, PAIR, TILED> : quant_nvfp4_rows<8, PAIR, TILED>;
    f<<<rows, 128, 0, stream>>>(x, K, n_rows, q, scales, scale_stride(K, kind), outer);
  } else {
    quant_mxfp8_rows<<<rows, 128, 0, stream>>>(x, K, n_rows, q, scales, scale_stride(K, kind));
  }
}


}  // namespace inkling2_moe
