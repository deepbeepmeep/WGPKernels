// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// NVFP4 linears and routed experts for compute capability 12.0 / 12.1 (RTX 50, RTX Spark), behind a C interface: the operators WanGP used from LightX2V's
// lightx2v_kernel 0.0.4 (Apache License 2.0, lightx2v/LICENSE; the sources of each part say what they come from), the same arithmetic, preserving
// the same bits, plus WanGP's fused producers of NVFP4 activations (fused.cuh). Nothing is allocated here: the caller gives every output and workspace.
// The GEMM is cuBLASLt's block-scaled FP4 matmul, called through the cuBLASLt library the process has loaded (PyTorch's).
// Images: sm_120a and sm_121a only (the E2M1 conversions and the block-scaled MMA of the experts are architecture-specific features).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "lightx2v/nvfp4_quant_sm120.cuh"
#include "lightx2v/nvfp4_v2_sm120.cuh"
#include "lightx2v/moe_prefill_sm120.cuh"
#include "lightx2v/relu2_nvfp4_sm120.cuh"
#include "fused.cuh"

#if defined(_WIN32)
#define WGN_API extern "C" __declspec(dllexport)
#else
#define WGN_API extern "C" __attribute__((visibility("default")))
#endif

enum { WGN_OK = 0, WGN_ARGUMENT = -1, WGN_CUBLAS = -2, WGN_WORKSPACE = -3 };  // a positive status is the CUDA error of the launches

namespace {

int sm_count() {
  static int count = [] {
    int device = 0, n = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device);
    return n;
  }();
  return count;
}

int launched() { return int(cudaGetLastError()); }

int64_t align(int64_t bytes) { return (bytes + 255) / 256 * 256; }

}  // namespace

WGN_API int wgn_abi(void) { return 1; }

// 1 when the device runs this library's kernels: compute capability 12.0 / 12.1 with the image of its architecture
WGN_API int wgn_supported(int device) {
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess || major != 12 || minor > 1)
    return 0;
  cudaFuncAttributes attributes;
  if (cudaFuncGetAttributes(&attributes, inkling2_moe::grouped_gemm<inkling2_moe::NVFP4, true, 32>) != cudaSuccess) return 0;
  return attributes.binaryVersion == 10 * major + minor;
}

// Activations [rows, cols] (dtype 0 FP16, 1 BF16; contiguous) to E2M1 codes [rows, cols / 2] and E4M3 block scales in the tiled layout (rows padded to
// 128, groups of 16 padded to 4). version 1: scaled_nvfp4_quant_sm120 (global_scale the multiplier; the scale padding is not written: zero it first);
// version 2: scaled_nvfp4_quant_v2_sm120 (hi_first nibble order, inverse_scale, the padding written). alpha_out (version 2, optional): alpha * global_scale.
WGN_API int wgn_quantize(const void* x, int rows, int cols, int dtype, const float* global_scale, int version, int hi_first, int inverse_scale, uint8_t* out,
                         uint8_t* sf, const float* alpha, float* alpha_out, cudaStream_t stream) {
  if (cols % 16 || rows < 0 || (dtype != 0 && dtype != 1) || (version != 1 && version != 2)) return WGN_ARGUMENT;
  if (rows == 0) return WGN_OK;
  if (version == 1) {
    if (dtype == 0) invokeFP4Quantization(rows, cols, static_cast<const half*>(x), global_scale, reinterpret_cast<int64_t*>(out), reinterpret_cast<int32_t*>(sf), false, sm_count(), stream);
    else invokeFP4Quantization(rows, cols, static_cast<const __nv_bfloat16*>(x), global_scale, reinterpret_cast<int64_t*>(out), reinterpret_cast<int32_t*>(sf), false, sm_count(), stream);
    return launched();
  }
  const int padded_rows = (rows + 127) / 128 * 128;
  dim3 block(std::min(cols / 8, 256));
  dim3 grid(std::min(padded_rows, sm_count() * (1536 / int(block.x))));
  auto o = reinterpret_cast<uint32_t*>(out);
  if (dtype == 0) {
    if (hi_first) nvfp4_v2::quant_nvfp4_v2<half, true><<<grid, block, 0, stream>>>(rows, cols, padded_rows, static_cast<const half*>(x), global_scale, inverse_scale, o, sf, alpha, alpha_out);
    else nvfp4_v2::quant_nvfp4_v2<half, false><<<grid, block, 0, stream>>>(rows, cols, padded_rows, static_cast<const half*>(x), global_scale, inverse_scale, o, sf, alpha, alpha_out);
  } else {
    auto in = static_cast<const __nv_bfloat16*>(x);
    if (hi_first) nvfp4_v2::quant_nvfp4_v2<__nv_bfloat16, true><<<grid, block, 0, stream>>>(rows, cols, padded_rows, in, global_scale, inverse_scale, o, sf, alpha, alpha_out);
    else nvfp4_v2::quant_nvfp4_v2<__nv_bfloat16, false><<<grid, block, 0, stream>>>(rows, cols, padded_rows, in, global_scale, inverse_scale, o, sf, alpha, alpha_out);
  }
  return launched();
}

// The workspace bytes of the GEMM of a problem (its plan made on this thread at the first call): out_type / bias_type 0 FP16, 1 BF16, 2 FP32 (bias -1:
// none); algo -1 the heuristic's first algorithm, else an index into its list of up to 16. Negative: WGN_CUBLAS (no algorithm) or WGN_ARGUMENT.
WGN_API int64_t wgn_mm_workspace(int64_t m, int64_t n, int64_t k, int out_type, int bias_type, int algo) {
  int device = 0;
  cudaGetDevice(&device);
  nvfp4_v2::Plan* plan = nvfp4_v2::get_plan(device, m, n, k, out_type, bias_type, algo < 0 ? 1 : 16);
  if (plan == nullptr) return WGN_CUBLAS;
  if (algo >= int(plan->algos.size())) return WGN_ARGUMENT;
  return int64_t(plan->algos[algo < 0 ? 0 : algo].workspaceSize);
}

// Algorithms the heuristic offers for a problem (at most limit).
WGN_API int wgn_mm_algo_count(int64_t m, int64_t n, int64_t k, int out_type, int bias_type, int limit) {
  int device = 0;
  cudaGetDevice(&device);
  nvfp4_v2::Plan* plan = nvfp4_v2::get_plan(device, m, n, k, out_type, bias_type, limit);
  return plan == nullptr ? WGN_CUBLAS : int(plan->algos.size());
}

// D[m, n] = alpha * A[m, k] B[n, k]^T (+ bias[n]): A / B E2M1 codes [rows, k / 2] (contiguous), their E4M3 block scales tiled and padded, alpha a float32
// device scalar, D contiguous. cutlass_scaled_nvfp4_mm_sm120's cuBLASLt matmul (BF16 output) and nvfp4_mm_v2_sm120 (FP16 or BF16): the same call.
// workspace: at least wgn_mm_workspace bytes.
WGN_API int wgn_mm(void* d, const uint8_t* a, const uint8_t* b, const uint8_t* a_sf, const uint8_t* b_sf, const float* alpha, const void* bias, int64_t m, int64_t n,
                   int64_t k, int out_type, int bias_type, int algo, void* workspace, int64_t workspace_bytes, cudaStream_t stream) {
  if (k % 32 || n % 32 || m < 0) return WGN_ARGUMENT;
  if (m == 0) return WGN_OK;
  int device = 0;
  cudaGetDevice(&device);
  nvfp4_v2::Plan* plan = nvfp4_v2::get_plan(device, m, n, k, out_type, bias == nullptr ? -1 : bias_type, algo < 0 ? 1 : 16);
  if (plan == nullptr) return WGN_CUBLAS;
  if (algo >= int(plan->algos.size())) return WGN_ARGUMENT;
  const auto& choice = plan->algos[algo < 0 ? 0 : algo];
  if (int64_t(choice.workspaceSize) > workspace_bytes) return WGN_WORKSPACE;
  const void* a_scale = b_sf;  // cuBLAS's A is our B
  const void* b_scale = a_sf;
  if (cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)) != CUBLAS_STATUS_SUCCESS ||
      (bias != nullptr && cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) != CUBLAS_STATUS_SUCCESS))
    return WGN_CUBLAS;
  const size_t ws_size = choice.workspaceSize;
  if (cublasLtMatmul(nvfp4_v2::thread_state.handle, plan->op, alpha, b, plan->a, a, plan->b, nvfp4_v2::device_zero(), d, plan->c, d, plan->c, &choice.algo,
                     ws_size ? workspace : nullptr, ws_size, stream) != CUBLAS_STATUS_SUCCESS)
    return WGN_CUBLAS;
  return launched();
}

// Rows [gate | value] of h (BF16 [rows, 2 cols], row stride ldh) -> NVFP4 codes and scales of silu(gate) * value, as wgn_quantize version 2 of the BF16
// SwiGLU WanGP's Triton pass gives (fused.cuh). alpha_out (optional): alpha * global_scale.
WGN_API int wgn_swiglu_quantize(const void* h, int64_t ldh, int rows, int cols, const float* global_scale, int hi_first, int inverse_scale, uint8_t* out, uint8_t* sf,
                                const float* alpha, float* alpha_out, cudaStream_t stream) {
  if (cols % 16 || rows < 0 || ldh % 8) return WGN_ARGUMENT;
  if (rows == 0) return WGN_OK;
  const int padded_rows = (rows + 127) / 128 * 128;
  dim3 block(std::min(cols / 8, 256));
  dim3 grid(std::min(padded_rows, sm_count() * (1536 / int(block.x))));
  auto in = static_cast<const __nv_bfloat16*>(h);
  auto o = reinterpret_cast<uint32_t*>(out);
  if (hi_first) wgn_fused::swiglu_quantize<true><<<grid, block, 0, stream>>>(rows, cols, padded_rows, ldh, in, global_scale, inverse_scale, o, sf, alpha, alpha_out);
  else wgn_fused::swiglu_quantize<false><<<grid, block, 0, stream>>>(rows, cols, padded_rows, ldh, in, global_scale, inverse_scale, o, sf, alpha, alpha_out);
  return launched();
}

namespace {
template <int W, int REPS>
void launch_rms(bool hi_first, int rows, int d, int64_t ldx, const __nv_bfloat16* x, float eps, const float* scale, const float* shift, int64_t ss, int64_t sh,
                int64_t span, int64_t first, const wgn_fused::Outputs& outputs, bool inverse, __nv_bfloat16* y, cudaStream_t stream) {
  const int padded_rows = (rows + 127) / 128 * 128;
  auto pick = [&](auto count) {  // the outputs' count as a constant: one quantization per output, unrolled
    constexpr int COUNT = decltype(count)::value;
    if (hi_first) wgn_fused::rms_modulate_quantize<W, REPS, true, COUNT><<<padded_rows, 32 * W, 0, stream>>>(rows, d, padded_rows, ldx, x, eps, scale, shift, ss, sh, span, first, outputs, inverse, y);
    else wgn_fused::rms_modulate_quantize<W, REPS, false, COUNT><<<padded_rows, 32 * W, 0, stream>>>(rows, d, padded_rows, ldx, x, eps, scale, shift, ss, sh, span, first, outputs, inverse, y);
  };
  switch (outputs.count) {
    case 1: pick(std::integral_constant<int, 1>{}); break;
    case 2: pick(std::integral_constant<int, 2>{}); break;
    case 3: pick(std::integral_constant<int, 3>{}); break;
    default: pick(std::integral_constant<int, 4>{}); break;
  }
}
}  // namespace

// The weightless RMSNorm (eps) of rows x (BF16 [rows, d], row stride ldx) times 1 + scale plus shift (FP32 rows of segment (first + r) / span, strides ss / sh),
// rounded to BF16 as WanGP's Triton row kernel gives it (fused.cuh), then NVFP4 codes and scales as wgn_quantize version 2 for each of `count` (1 to 4) input
// scales global_scale[i], into out[i] and sf[i], in one pass; y (optional, [rows, d]): the BF16 rows. d a multiple of 16 from 1,024 to 16,384.
WGN_API int wgn_rms_modulate_quantize_many(const void* x, int64_t ldx, int rows, int d, float eps, const float* scale, const float* shift, int64_t ss, int64_t sh,
                                           int64_t span, int64_t first, const float* const* global_scale, int count, int hi_first, int inverse_scale, uint8_t* const* out,
                                           uint8_t* const* sf, void* y, cudaStream_t stream) {
  if (d % 16 || d < 1024 || d > 16384 || rows < 0 || ldx % 8 || span <= 0 || count < 1 || count > wgn_fused::kMaxOutputs) return WGN_ARGUMENT;
  if (rows == 0) return WGN_OK;
  int block = 1024;
  while (block < d) block *= 2;
  auto in = static_cast<const __nv_bfloat16*>(x);
  wgn_fused::Outputs o = {};
  o.count = count;
  for (int i = 0; i < count; ++i) o.global_scale[i] = global_scale[i], o.out[i] = reinterpret_cast<uint32_t*>(out[i]), o.sf[i] = sf[i];
  auto yo = static_cast<__nv_bfloat16*>(y);
  // the warps of the Triton kernel's launch (row_loop_triton._norm_warps: 4 up to 8,192 columns, 8 beyond)
  switch (block) {
    case 1024: launch_rms<4, 1>(hi_first, rows, d, ldx, in, eps, scale, shift, ss, sh, span, first, o, inverse_scale, yo, stream); break;
    case 2048: launch_rms<4, 2>(hi_first, rows, d, ldx, in, eps, scale, shift, ss, sh, span, first, o, inverse_scale, yo, stream); break;
    case 4096: launch_rms<4, 4>(hi_first, rows, d, ldx, in, eps, scale, shift, ss, sh, span, first, o, inverse_scale, yo, stream); break;
    case 8192: launch_rms<4, 8>(hi_first, rows, d, ldx, in, eps, scale, shift, ss, sh, span, first, o, inverse_scale, yo, stream); break;
    default: launch_rms<8, 8>(hi_first, rows, d, ldx, in, eps, scale, shift, ss, sh, span, first, o, inverse_scale, yo, stream); break;
  }
  return launched();
}

// wgn_rms_modulate_quantize_many for one input scale.
WGN_API int wgn_rms_modulate_quantize(const void* x, int64_t ldx, int rows, int d, float eps, const float* scale, const float* shift, int64_t ss, int64_t sh, int64_t span,
                                      int64_t first, const float* global_scale, int hi_first, int inverse_scale, uint8_t* out, uint8_t* sf, void* y, cudaStream_t stream) {
  return wgn_rms_modulate_quantize_many(x, ldx, rows, d, eps, scale, shift, ss, sh, span, first, &global_scale, 1, hi_first, inverse_scale, &out, &sf, y, stream);
}

// ---- routed experts of prompt passes (moe_ops routed_prefill / inkling2_prefill / quantize_rows) -----------------------------------------------------------

namespace {
struct MoeLayout {  // byte offsets in the scratch of one pass
  int64_t columns;
  int64_t sorted, tiles, meta, xq, xs, xo, h, hq, hs, ho, y, total;
};

MoeLayout moe_layout(int kind, int64_t tokens, int64_t hidden, int64_t inter, int64_t topk, int experts, int tr) {
  const bool nv = kind == inkling2_moe::NVFP4;
  const int64_t pairs = tokens * topk, max_tiles = (pairs + tr - 1) / tr + experts;
  MoeLayout l;
  int64_t at = 0;
  auto take = [&](int64_t bytes) { const int64_t here = at; at += align(bytes); return here; };
  l.sorted = take(4 * std::max<int64_t>(pairs, 1));
  l.tiles = take(16 * max_tiles);
  l.meta = take(8);
  // The down projection and its slot sum need only the quantized intermediate and routing data.
  // Use the same BF16 storage for gate/up and down, and the same quantized storage for input
  // and intermediate. Their producers and consumers run in order on one stream.
  // For large NVFP4 passes reduce the down projection a stripe at a time. Each weight row is
  // still read for the same tiles. Keep short passes in a single launch.
  l.columns = nv && pairs >= 32768 ? std::min<int64_t>(hidden, std::max<int64_t>(512, inter / 128 * 128)) : hidden;
  l.h = l.y = take(2 * pairs * std::max(inter, l.columns));
  const int64_t quantized = at;
  l.xq = take(tokens * (nv ? hidden / 2 : hidden));
  l.xs = take(tokens * inkling2_moe::scale_stride(hidden, kind));
  l.xo = take(4 * (nv ? tokens : 0));
  const int64_t input_end = at;
  at = quantized;
  l.hq = take(pairs * (nv ? inter / 2 : inter));
  l.hs = take(pairs * inkling2_moe::scale_stride(inter, kind));
  l.ho = take(4 * (nv ? pairs : 0));
  l.total = std::max(input_end, at);
  return l;
}

bool moe_widths(int64_t width, int kind) { return width > 0 && width <= inkling2_moe::kMaxWidth && width % (kind == inkling2_moe::NVFP4 ? 64 : 128) == 0; }
}  // namespace

// The tile rows a pass of tokens * topk pairs over `experts` experts takes (tile_rows 0 in wgn_moe_prefill), and its workspace bytes.
WGN_API int64_t wgn_moe_workspace(int kind, int64_t tokens, int64_t hidden, int64_t inter, int64_t topk, int experts, int tile_rows, int* chosen_rows) {
  const int tr = tile_rows ? tile_rows : inkling2_moe::default_tile_rows(tokens * topk, experts);
  if (chosen_rows) *chosen_rows = tr;
  return moe_layout(kind, tokens, hidden, inter, topk, experts, tr).total;
}

// routed_prefill: out [tokens, hidden] (out_float: float32, else BF16) = the sum over the routed pairs; x BF16 [tokens, hidden]; ids int32 / int64 (ids_wide)
// [tokens, topk]; probs float32; table int64 [experts, stride] (NVFP4: 6 columns or more, MXFP8: 4); kind 0 NVFP4, 1 MXFP8; tile_rows 16 / 32 / 64 or 0 for
// the default. workspace: wgn_moe_workspace bytes.
WGN_API int wgn_moe_prefill(void* out, int out_float, const void* x, const void* ids, int ids_wide, const float* probs, const int64_t* table, int experts, int stride,
                            int kind, int64_t tokens, int64_t hidden, int64_t inter, int64_t topk, float cap_gate, float cap_up, int tile_rows, void* workspace,
                            cudaStream_t stream) {
  using namespace inkling2_moe;
  const int64_t pairs = tokens * topk;
  if ((kind != NVFP4 && kind != MXFP8) || !moe_widths(hidden, kind) || !moe_widths(inter, kind) || experts > kMaxExperts || stride < (kind == NVFP4 ? 6 : 4) ||
      pairs >= (int64_t(1) << 30))
    return WGN_ARGUMENT;
  const int tr = tile_rows ? tile_rows : default_tile_rows(pairs, experts);
  if (tr != 16 && tr != 32 && tr != 64) return WGN_ARGUMENT;
  const MoeLayout l = moe_layout(kind, tokens, hidden, inter, topk, experts, tr);
  char* w = static_cast<char*>(workspace);
  const int64_t max_tiles = (pairs + tr - 1) / tr + experts;
  int* sorted = reinterpret_cast<int*>(w + l.sorted);
  int4* tiles = reinterpret_cast<int4*>(w + l.tiles);
  int* meta = reinterpret_cast<int*>(w + l.meta);
  if (pairs) {
    if (ids_wide) bin_pairs<int64_t><<<1, 1024, 0, stream>>>(static_cast<const int64_t*>(ids), (int)pairs, table, stride, experts, tr, sorted, tiles, meta);
    else bin_pairs<int32_t><<<1, 1024, 0, stream>>>(static_cast<const int32_t*>(ids), (int)pairs, table, stride, experts, tr, sorted, tiles, meta);
  }
  if (tokens) {
    const bool nv = kind == NVFP4;
    auto* bx = static_cast<const __nv_bfloat16*>(x);
    auto* bh = reinterpret_cast<__nv_bfloat16*>(w + l.h);
    auto* by = reinterpret_cast<__nv_bfloat16*>(w + l.y);
    auto* xq = reinterpret_cast<uint8_t*>(w + l.xq), *xs = reinterpret_cast<uint8_t*>(w + l.xs), *hq = reinterpret_cast<uint8_t*>(w + l.hq), *hs = reinterpret_cast<uint8_t*>(w + l.hs);
    float* xop = nv ? reinterpret_cast<float*>(w + l.xo) : nullptr;
    float* hop = nv ? reinterpret_cast<float*>(w + l.ho) : nullptr;
    quantize(kind, bx, tokens, (int)hidden, nullptr, xq, xs, xop, stream);
    const dim3 grid_gu((unsigned)max_tiles, (unsigned)((inter + 63) / 64));
    const int H = (int)hidden, I = (int)inter;
    if (nv)
      dispatch_gemm<NVFP4, true>(tr, grid_gu, stream, table, stride, tiles, meta, sorted, (int)topk, probs, xq, xs, xop, bh, nullptr, cap_gate, cap_up, H, I, 0);
    else
      dispatch_gemm<MXFP8, true>(tr, grid_gu, stream, table, stride, tiles, meta, sorted, (int)topk, probs, xq, xs, nullptr, bh, nullptr, cap_gate, cap_up, H, I, 0);
    quantize(kind, bh, pairs, I, meta + 1, hq, hs, hop, stream);
    for (int col = 0; col < H; col += (int)l.columns) {
      const int width = std::min((int)l.columns, H - col);
      const dim3 grid_dn((unsigned)max_tiles, (unsigned)((width + 127) / 128));
      if (nv)
        dispatch_gemm<NVFP4, false>(tr, grid_dn, stream, table, stride, tiles, meta, sorted, (int)topk, probs, hq, hs, hop, by, nullptr, 0.0f, 0.0f, I, width, col);
      else
        dispatch_gemm<MXFP8, false>(tr, grid_dn, stream, table, stride, tiles, meta, sorted, (int)topk, probs, hq, hs, nullptr, by, nullptr, 0.0f, 0.0f, I, width, 0);
      const int threads = std::min(512, (width / 8 + 31) / 32 * 32);
      if (ids_wide && out_float)
        sum_slots<int64_t, float><<<tokens, threads, 0, stream>>>(by, width, H, static_cast<const int64_t*>(ids), (int)topk, table, stride, experts, static_cast<float*>(out) + col);
      else if (ids_wide)
        sum_slots<int64_t, __nv_bfloat16><<<tokens, threads, 0, stream>>>(by, width, H, static_cast<const int64_t*>(ids), (int)topk, table, stride, experts, static_cast<__nv_bfloat16*>(out) + col);
      else if (out_float)
        sum_slots<int32_t, float><<<tokens, threads, 0, stream>>>(by, width, H, static_cast<const int32_t*>(ids), (int)topk, table, stride, experts, static_cast<float*>(out) + col);
      else
        sum_slots<int32_t, __nv_bfloat16><<<tokens, threads, 0, stream>>>(by, width, H, static_cast<const int32_t*>(ids), (int)topk, table, stride, experts, static_cast<__nv_bfloat16*>(out) + col);
    }
  }
  return launched();
}

// quantize_rows: BF16 rows [rows, K] -> NVFP4 codes [rows, K / 2], scales [rows, scale stride], outer float32 [rows]; MXFP8 values [rows, K], scales.
WGN_API int wgn_moe_scale_stride(int64_t k, int kind) { return inkling2_moe::scale_stride(k, kind); }

WGN_API int wgn_moe_quantize_rows(const void* x, int64_t rows, int64_t k, int kind, uint8_t* q, uint8_t* scales, float* outer, cudaStream_t stream) {
  if ((kind != inkling2_moe::NVFP4 && kind != inkling2_moe::MXFP8) || !moe_widths(k, kind)) return WGN_ARGUMENT;
  if (rows) inkling2_moe::quantize(kind, static_cast<const __nv_bfloat16*>(x), rows, (int)k, nullptr, q, scales, kind == inkling2_moe::NVFP4 ? outer : nullptr, stream);
  return launched();
}

// nvfp4_relu2_decode (Nemotron Image experts: hidden 2,688, intermediate 1,856, 6 slots): out float32 [2688], mid float32 [6 * 1856] (16-byte aligned), parts
// float32 [6 * 2688] scratch; x BF16 [1, 2688] (4-byte aligned); ids int32 / int64 (ids_wide) [6]; probs float32 [6]; table int64 [experts, stride >= 6].
WGN_API int wgn_relu2_decode(float* out, float* mid, float* parts, const void* x, const void* ids, int ids_wide, const float* probs, const int64_t* table, int experts,
                             int stride, cudaStream_t stream) {
  using namespace relu2_decode;
  if (stride < 6 || reinterpret_cast<uintptr_t>(x) % 4 || reinterpret_cast<uintptr_t>(mid) % 16) return WGN_ARGUMENT;
  if (ids_wide) {
    project<true><<<dim3(intermediate / warps, slots), 32 * warps, 0, stream>>>(x, static_cast<const int64_t*>(ids), probs, table, stride, experts, mid);
    project<false><<<dim3(hidden / warps, slots), 32 * warps, 0, stream>>>(mid, static_cast<const int64_t*>(ids), probs, table, stride, experts, parts);
  } else {
    project<true><<<dim3(intermediate / warps, slots), 32 * warps, 0, stream>>>(x, static_cast<const int32_t*>(ids), probs, table, stride, experts, mid);
    project<false><<<dim3(hidden / warps, slots), 32 * warps, 0, stream>>>(mid, static_cast<const int32_t*>(ids), probs, table, stride, experts, parts);
  }
  sum_slots<<<(hidden + 127) / 128, 128, 0, stream>>>(parts, out);
  return launched();
}
