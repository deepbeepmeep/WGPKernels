// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// Producers of NVFP4 activations fused with the operation that makes them, bit for bit the activations WanGP's separate passes give:
// - swiglu_quantize: rows [gate | value] (a packed fc1 output, BF16) -> silu(gate) * value with the roundings of WanGP's Triton SwiGLU without LoRA
//   (shared/kernels/lora_triton.py _output_swiglu: FP32 from the loads, exp as Triton's libdevice gives it (FTZ reflection), an IEEE division, the
//   activation rounded to BF16, the product rounded to BF16), then quantized as the v2 quantizer does (lightx2v/nvfp4_v2_sm120.cuh quant8). No
//   BF16 intermediate, no copy of the strided half.
// - rms_modulate_quantize: the weightless RMSNorm of rows times (1 + scale) plus shift with the arithmetic of WanGP's Triton row kernel
//   (shared/kernels/row_loop_triton.py _rms_norm_modulate, as compiled for compute capability 12.x: its thread layout, the order of its sum of squares and
//   their contractions, its butterflies, IEEE division and square root, the modulation's one FMA), rounded to BF16, then quantized as the v2 quantizer
//   does, for up to 4 input scales in the same pass (the linears that read the rows); the BF16 rows are written too when asked (a LoRA reads them).
#pragma once

namespace wgn_fused {

using nvfp4_v2::Vec8;

// expf of Triton's libdevice under its FTZ reflection, instruction for instruction (as Triton 3.6 emits it for compute capability 12.x).
__device__ __forceinline__ float triton_expf(float x) {
  float r;
  asm("{\n\t"
      ".reg .f32 a, b, c, d, e, f, p;\n\t"
      ".reg .b32 s;\n\t"
      "fma.rn.ftz.f32 a, %1, 0f3BBB989D, 0f3F000000;\n\t"
      "cvt.ftz.sat.f32.f32 b, a;\n\t"
      "fma.rm.ftz.f32 c, b, 0f437C0000, 0f4B400001;\n\t"
      "add.rn.f32 d, c, 0fCB40007F;\n\t"
      "neg.f32 d, d;\n\t"
      "fma.rn.ftz.f32 e, %1, 0f3FB8AA3B, d;\n\t"
      "fma.rn.ftz.f32 f, %1, 0f32A57060, e;\n\t"
      "mov.b32 s, c;\n\t"
      "shl.b32 s, s, 23;\n\t"
      "ex2.approx.ftz.f32 p, f;\n\t"
      "mov.b32 e, s;\n\t"
      "mul.rn.f32 %0, p, e;\n\t"
      "}"
      : "=f"(r) : "f"(x));
  return r;
}

// silu(gate) rounded to BF16, times value, rounded to BF16 (gate and value BF16 values in FP32)
__device__ __forceinline__ __nv_bfloat16 swiglu_bf16(float gate, float value) {
  const float e = triton_expf(__fsub_rn(0.0f, gate));
  const float activated = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(gate, __fadd_rn(e, 1.0f))));
  return __float2bfloat16_rn(__fmul_rn(activated, value));
}

template <bool HI_FIRST>
__global__ void __launch_bounds__(256, 6)
swiglu_quantize(int rows, int cols, int padded_rows, int64_t ldh, __nv_bfloat16 const* __restrict__ h, float const* __restrict__ global_scale, bool inverse_scale,
                uint32_t* __restrict__ out, uint8_t* __restrict__ sf, float const* __restrict__ alpha, float* __restrict__ alpha_out) {
  const float sf_scale = nvfp4_v2::sf_scale_of(global_scale, inverse_scale);
  nvfp4_v2::write_alpha(global_scale, alpha, alpha_out);
  const int groups = cols / 8, k_tiles = (cols / 16 + 3) / 4;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const __nv_bfloat16* gate = h + int64_t(row) * ldh;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
      const uint4 a = reinterpret_cast<const uint4*>(gate)[g], b = reinterpret_cast<const uint4*>(gate + cols)[g];
      const uint32_t ga[4] = {a.x, a.y, a.z, a.w}, va[4] = {b.x, b.y, b.z, b.w};
      Vec8<__nv_bfloat16> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&ga[i]), v2 = *reinterpret_cast<const __nv_bfloat162*>(&va[i]);
        v.elts[i] = __halves2bfloat162(swiglu_bf16(__low2float(g2), __low2float(v2)), swiglu_bf16(__high2float(g2), __high2float(v2)));
      }
      out[int64_t(row) * groups + g] = nvfp4_v2::quant8<__nv_bfloat16, HI_FIRST>(v, sf_scale, row, g, k_tiles, sf);
    }
  }
  nvfp4_v2::zero_padding(rows, cols, padded_rows, sf);
}

// The in-thread sum of squares of Triton's reduction over a thread's 8 * REPS values (its elements in order): the first two as
// fma(x0, x0, x1 * x1), then the even ones fused (fma) and the odd ones added after their product's rounding.
template <int REPS>
__device__ __forceinline__ float thread_squares(const float (&x)[REPS][8]) {
  float acc = __fmaf_rn(x[0][0], x[0][0], __fmul_rn(x[0][1], x[0][1]));
#pragma unroll
  for (int r = 0; r < REPS; ++r)
#pragma unroll
    for (int j = (r ? 0 : 2); j < 8; ++j) acc = (j & 1) ? __fadd_rn(acc, __fmul_rn(x[r][j], x[r][j])) : __fmaf_rn(x[r][j], x[r][j], acc);
  return acc;
}

// The NVFP4 outputs of one pass over the rows: up to 4 multipliers (the input scales of linears reading the same rows), each with its codes and scales.
constexpr int kMaxOutputs = 4;
struct Outputs {
  float const* global_scale[kMaxOutputs];
  uint32_t* out[kMaxOutputs];
  uint8_t* sf[kMaxOutputs];
  int count;
};

// One CTA of W warps per row; thread t holds the 8 columns r * 256 W + 8 t of each REPS (Triton's blocked layout of a row of 256 W REPS columns,
// 8 per thread). shift / scale FP32 rows of segment (first + row) / span; y (optional): the modulated BF16 rows (rows, d), contiguous. The rows are
// quantized once per output (outputs.count multipliers), as the v2 quantizer would quantize them for each.
template <int W, int REPS, bool HI_FIRST, int COUNT>
__global__ void __launch_bounds__(32 * W)
rms_modulate_quantize(int rows, int d, int padded_rows, int64_t ldx, __nv_bfloat16 const* __restrict__ x, float eps, float const* __restrict__ scale,
                      float const* __restrict__ shift, int64_t ss, int64_t sh, int64_t span, int64_t first, Outputs outputs, bool inverse_scale,
                      __nv_bfloat16* __restrict__ y) {
  __shared__ float partial[W];
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int k_tiles = (d / 16 + 3) / 4;
  if (row >= rows) {  // a row of the scales' padding
    for (int o = 0; o < COUNT; ++o)
      for (int kg = t; kg < k_tiles * 4; kg += blockDim.x) outputs.sf[o][nvfp4_v2::sf_offset(row, kg, k_tiles)] = 0;
    return;
  }
  const __nv_bfloat16* src = x + int64_t(row) * ldx;
  float v[REPS][8];
#pragma unroll
  for (int r = 0; r < REPS; ++r) {
    const int col = r * 256 * W + 8 * t;
    if (col < d) {
      const uint4 q = *reinterpret_cast<const uint4*>(src + col);
      const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[r][2 * j] = __uint_as_float(w[j] << 16);
        v[r][2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) v[r][j] = 0.0f;
    }
  }
  float sum = thread_squares<REPS>(v);
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, offset));
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float s = lane < W ? partial[lane] : 0.0f;
#pragma unroll
    for (int offset = W / 2; offset; offset >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, offset));
    if (lane == 0) partial[0] = s;
  }
  __syncthreads();
  const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(partial[0], float(d)), eps)));
  const int64_t segment = (first + row) / span;
  const float* srow = scale + segment * ss;
  const float* hrow = shift + segment * sh;
  float sf_scale[COUNT];
#pragma unroll
  for (int o = 0; o < COUNT; ++o) sf_scale[o] = nvfp4_v2::sf_scale_of(outputs.global_scale[o], inverse_scale);
#pragma unroll
  for (int r = 0; r < REPS; ++r) {
    const int col = r * 256 * W + 8 * t;
    const bool valid = col < d;
    Vec8<__nv_bfloat16> q;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      float m[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float a = valid ? srow[col + j + i] : 0.0f, b = valid ? hrow[col + j + i] : 0.0f;
        m[i] = __fmaf_rn(__fmul_rn(v[r][j + i], inv), __fadd_rn(a, 1.0f), b);
      }
      q.elts[j / 2] = __floats2bfloat162_rn(m[0], m[1]);
    }
    if (y != nullptr && valid) *reinterpret_cast<Vec8<__nv_bfloat16>*>(y + int64_t(row) * d + col) = q;
#pragma unroll
    for (int o = 0; o < COUNT; ++o) {
      const uint32_t packed = nvfp4_v2::quant8<__nv_bfloat16, HI_FIRST>(q, sf_scale[o], row, col / 8, k_tiles, outputs.sf[o], valid);
      if (valid) outputs.out[o][int64_t(row) * (d / 8) + col / 8] = packed;
    }
  }
  for (int o = 0; o < COUNT; ++o)
    for (int kg = d / 16 + t; kg < k_tiles * 4; kg += blockDim.x) outputs.sf[o][nvfp4_v2::sf_offset(row, kg, k_tiles)] = 0;
}

}  // namespace wgn_fused
