// From LightX2V's lightx2v_kernel (https://github.com/ModelTC/LightX2V, lightx2v_kernel/csrc/gemm/nvfp4_v2_sm120.cu, the operators added to it for WanGP),
// Apache License 2.0 (LICENSE beside this file): the NVFP4 activation quantizer that writes either nibble order and its scale padding, and the cuBLASLt
// block-scaled FP4 GEMM prepared once per problem and thread.
// Copyright (c) 2026 DeepBeepMeep - modifications for WGPKernels, Apache License 2.0: the PyTorch glue replaced by a C interface (../nvfp4.cu), the
// quantization of 8 values moved into a device function shared with the fused producers (../fused.cuh; the same operations in the same order), an optional
// product alpha * input scale written by the quantizer (the GEMM's alpha, formed where the input scale is read), the workspace given by the caller.
#pragma once
#include <cublasLt.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace nvfp4_v2 {

// ------------------------------------------------------------------------------------------------------------------------------
// Quantizer

template <class T>
struct Vec8;
template <>
struct Vec8<half> {
  half2 elts[4];
};
template <>
struct Vec8<__nv_bfloat16> {
  __nv_bfloat162 elts[4];
};

__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}

__device__ __forceinline__ float2 to_float2(half2 v) { return __half22float2(v); }
__device__ __forceinline__ float2 to_float2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ float to_float(half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

// Byte offset of block scale (row, k-group) in the 128x4 tiled layout of cuBLAS / CUTLASS (rows by 128, groups by 4).
__device__ __forceinline__ int64_t sf_offset(int row, int kgroup, int k_tiles) {
  return int64_t(row / 128) * (int64_t(k_tiles) * 512) + int64_t(kgroup / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (kgroup % 4);
}

// The scale multiplier of a call: global_scale[0], or with inverse_scale 1 / max(s, 1e-8) of the per-tensor decode scale s.
__device__ __forceinline__ float sf_scale_of(float const* global_scale, bool inverse_scale) {
  float sf_scale = global_scale[0];
  if (inverse_scale) sf_scale = __frcp_rn(sf_scale < 1e-8f ? 1e-8f : sf_scale);
  return sf_scale;
}

// 8 values of a row (the half of a 16-value block held by this thread, the other half by the lane next to it: every lane of the warp calls it
// together) to their 4 packed E2M1 bytes; the even lane writes the block's E4M3 scale (with store: lanes past a row's end store nothing).
template <class T, bool HI_FIRST>
__device__ __forceinline__ uint32_t quant8(Vec8<T> v, float sf_scale, int row, int g, int k_tiles, uint8_t* __restrict__ sf, bool store = true, float* decode_scale = nullptr) {
  auto local_max = __habs2(v.elts[0]);
#pragma unroll
  for (int i = 1; i < 4; i++) local_max = __hmax2(local_max, __habs2(v.elts[i]));
  local_max = __hmax2(__shfl_xor_sync(uint32_t(-1), local_max, 1), local_max);
  const float vec_max = to_float(__hmax(local_max.x, local_max.y));
  float sf_value = sf_scale * (vec_max * 0.16666666666666666f);
  __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(sf_value);
  sf_value = static_cast<float>(sf8);
  if (decode_scale) *decode_scale = sf_value;
  const float out_scale = sf_value != 0 ? sf_scale * rcp_approx_ftz(sf_value) : 0.0f;
  if (store && (threadIdx.x & 1) == 0) sf[sf_offset(row, g / 2, k_tiles)] = sf8.__x;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = to_float2(v.elts[i]);
    f.x *= out_scale;
    f.y *= out_scale;
    if (HI_FIRST) f = float2{f.y, f.x};
    packed |= uint32_t(__nv_cvt_float2_to_fp4x2(f, __NV_E2M1, cudaRoundNearest)) << (8 * i);
  }
  return packed;
}

// Zero padding of the scales: rows past the input up to the next 128, groups past cols / 16 up to the next 4.
__device__ __forceinline__ void zero_padding(int rows, int cols, int padded_rows, uint8_t* __restrict__ sf) {
  const int k_groups = cols / 16, k_tiles = (k_groups + 3) / 4, padded_groups = k_tiles * 4;
  for (int row = blockIdx.x; row < padded_rows; row += gridDim.x) {
    for (int kg = (row < rows ? k_groups : 0) + threadIdx.x; kg < padded_groups; kg += blockDim.x) sf[sf_offset(row, kg, k_tiles)] = 0;
  }
}

// alpha_out[0] = alpha[0] * global_scale[0] (the GEMM's alpha for a per-tensor decode input scale): one FP32 product, as PyTorch's.
__device__ __forceinline__ void write_alpha(float const* global_scale, float const* alpha, float* alpha_out) {
  if (alpha_out != nullptr && blockIdx.x == 0 && threadIdx.x == 0) alpha_out[0] = __fmul_rn(alpha[0], global_scale[0]);
}

template <class T, bool HI_FIRST>
__global__ void __launch_bounds__(256, 6)
quant_nvfp4_v2(int rows, int cols, int padded_rows, T const* __restrict__ in, float const* __restrict__ global_scale, bool inverse_scale,
               uint32_t* __restrict__ out, uint8_t* __restrict__ sf, float const* __restrict__ alpha, float* __restrict__ alpha_out) {
  // inverse_scale: global_scale is the per-tensor decode scale s of the checkpoint (input_scale): the multiplier is 1 / max(s, 1e-8),
  // as torch.reciprocal(torch.clamp(s, min=1e-8)) gives it (an IEEE division: __frcp_rn is the same correctly rounded value)
  const float sf_scale = sf_scale_of(global_scale, inverse_scale);
  write_alpha(global_scale, alpha, alpha_out);
  const int groups = cols / 8;            // 8 values per thread, two threads per 16-value block
  const int k_tiles = (cols / 16 + 3) / 4;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
      const int64_t offset = int64_t(row) * groups + g;
      Vec8<T> v = reinterpret_cast<Vec8<T> const*>(in)[offset];
      out[offset] = quant8<T, HI_FIRST>(v, sf_scale, row, g, k_tiles, sf);
    }
  }
  zero_padding(rows, cols, padded_rows, sf);
}

// ------------------------------------------------------------------------------------------------------------------------------
// GEMM: D[m, n] = alpha * A[m, k] B[n, k]^T (+ bias[n]), A / B E2M1 with E4M3 block scales of 16 values in the tiled layout.
// cuBLASLt is column-major: it computes D^T = B A^T, so its "A" is our B (the weights) and its "B" our A (the activations).

struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
  ~Plan() {
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};

using PlanKey = std::tuple<int, int64_t, int64_t, int64_t, int, int, int>;  // device, m, n, k, out type, bias type (-1: none), algos asked

struct ThreadState {
  cublasLtHandle_t handle = nullptr;
  std::map<PlanKey, std::unique_ptr<Plan>> plans;
  ~ThreadState() {
    plans.clear();
    if (handle) cublasLtDestroy(handle);
  }
};

thread_local ThreadState thread_state;

__device__ __constant__ float v2_zero_device;
__device__ __constant__ float v2_one_device = 1.0f;

inline float const* device_one() {
  static float* ptr = [] {
    float* p = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&p), v2_one_device);
    return p;
  }();
  return ptr;
}

inline float const* device_zero() {
  static float* ptr = [] {
    float zero = 0.0f, *p = nullptr;
    cudaMemcpyToSymbol(v2_zero_device, &zero, sizeof(float));
    cudaGetSymbolAddress(reinterpret_cast<void**>(&p), v2_zero_device);
    return p;
  }();
  return ptr;
}

// dtype codes of the C interface: 0 FP16, 1 BF16, 2 FP32
inline cudaDataType_t cuda_type(int t) { return t == 0 ? CUDA_R_16F : t == 1 ? CUDA_R_16BF : CUDA_R_32F; }

constexpr size_t kMaxWorkspace = 32 * 1024 * 1024;  // the bound the first operator gave the heuristic: the same algorithms are offered
constexpr size_t kMaxPlans = 4096;

#define V2_CUBLAS_CHECK(call)                     \
  do {                                            \
    cublasStatus_t status_ = (call);              \
    if (status_ != CUBLAS_STATUS_SUCCESS) return nullptr; \
  } while (0)

// The plan of a problem (descriptors and the heuristic's algorithms), made at its first call on this thread; nullptr when cuBLASLt refuses it.
inline Plan* get_plan(int device, int64_t m, int64_t n, int64_t k, int out_type, int bias_type, int count) {
  auto& state = thread_state;
  if (state.handle == nullptr) V2_CUBLAS_CHECK(cublasLtCreate(&state.handle));
  PlanKey key{device, m, n, k, out_type, bias_type, count};
  auto it = state.plans.find(key);
  if (it != state.plans.end()) return it->second.get();
  if (state.plans.size() >= kMaxPlans) state.plans.clear();  // row counts follow the inputs: bounded host memory (a plan is a few KB)
  auto plan = std::make_unique<Plan>();
  V2_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  cudaDataType_t scale_type = CUDA_R_32F;
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_type, sizeof(scale_type)));
  cublasLtPointerMode_t pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof(pointer_mode)));
  cublasLtEpilogue_t epilogue = bias_type >= 0 ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
  if (bias_type >= 0 && bias_type != out_type) {  // the default is the output type
    cudaDataType_t bt = cuda_type(bias_type);
    V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
  }
  // placeholder pointers for the heuristic query (the real ones are set at each call); cuBLAS reads attributes, not memory
  const void* dummy = reinterpret_cast<const void*>(uintptr_t(256));
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy)));
  V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy)));
  if (bias_type >= 0) V2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dummy, sizeof(dummy)));
  const cudaDataType_t dt = cuda_type(out_type);
  V2_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_4F_E2M1, k, n, k));
  V2_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_4F_E2M1, k, m, k));
  V2_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan->c, dt, n, m, n));
  cublasLtMatmulPreference_t pref = nullptr;
  V2_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = kMaxWorkspace;
  cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  plan->algos.resize(count);
  int returned = 0;
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulAlgoGetHeuristic(state.handle, plan->op, plan->a, plan->b, plan->c, plan->c, pref, count, plan->algos.data(), &returned);
  cublasLtMatmulPreferenceDestroy(pref);
  if (status != CUBLAS_STATUS_SUCCESS || returned <= 0) return nullptr;
  plan->algos.resize(returned);
  return state.plans.emplace(key, std::move(plan)).first->second.get();
}

}  // namespace nvfp4_v2
