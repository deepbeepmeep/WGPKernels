// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// The C interface of the LM decoding parts: the kernels of qwengine (Apache License 2.0, https://github.com/satellitedown/qwengine, sources under qwengine/src,
// see qwengine/NOTICE) for the decoding and verification passes of Qwen4-35B-A3B, launched on the caller's stream: they allocate nothing, read nothing on the host
// and are recorded in CUDA graphs like any other launch. Written for RTX 50 (sm_120a), whose image holds them as they are; the library also holds an image for
// RTX 40 (sm_89) without the routed NVFP4 experts (lm_arch.h: what differs there; wgl_capabilities: what a device runs).
//   - dense projections of row-scaled FP8 weights (E4M3 codes + a BF16 scale per row) and of BF16 weights, each with the epilogue its reader needs
//     (kernels/linear/linear.h: the registry of shapes and epilogues, the layouts);
//   - the read side of the hyper-connections: the norm of the residual streams fused with the inject weights and the down projection (kernels/gr/gr.h);
//   - the routed NVFP4 experts of a layer whose experts are all in VRAM, one after the other in its arrays: routing, gate | up with SwiGLU, down with the weighted
//     sum, the shared expert's output and the write into the residual streams (kernels/moe/moe.h);
//   - the Gated DeltaNet of the 30 linear-attention layers: convolution, gates, recurrence and gated norm of a decoding pass (in place) or of a verification (the states
//     left as they are, records written), the fold of the records of the accepted rows into the states, and the prompt pass's forms (kernels/gdn/gdn.h);
//   - the DFlash2 block drafter of Qwen4: the context rows of verified target features, and a block of drafts' hidden states (kernels/dflash/dflash.h, launched
//     in the order of qwengine's src/model/forward.cpp, dflash_context_materialize and dflash_draft_block).
// Passes of 1 to 16 rows only: the BF16 projections of longer passes go through cuBLASLt in qwengine, whose entry points are stubs here (the library depends on
// the driver alone, as the other WGPKernels libraries do).
// Every function returns 0, or a negative code with the message in wgl_last_error().
#include <cstring>
#include "core/device.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "lm_arch.h"

#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#define WGL_API extern "C" __declspec(dllexport)
#else
#define WGL_API extern "C" __attribute__((visibility("default")))
#endif

namespace qwengine {
// qwengine's own (core/device.cu) stops the process; a launch error here reaches the caller as an exception.
void cuda_check(cudaError_t err, const char* expr, const char*, int) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err));
}
}  // namespace qwengine

// cuBLASLt is not linked: passes of more than 16 rows are refused before any of these is reached (linear_bf16 is given no context).
extern "C" {
cublasStatus_t CUBLASWINAPI cublasLtCreate(cublasLtHandle_t*) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtDestroy(cublasLtHandle_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t*) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                           cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t[], int*) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulDescCreate(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t*, cudaDataType, uint64_t, uint64_t, int64_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t CUBLASWINAPI cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*,
                                           cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) { return CUBLAS_STATUS_NOT_SUPPORTED; }
}

namespace {
namespace k = qwengine::kernels;

thread_local std::string last_error;
constexpr int kMaxRows = 16;

template <class Launch>
int guarded(Launch&& launch) {
    try {
        launch();
        return 0;
    } catch (const std::invalid_argument& error) {
        last_error = error.what();
        return -1;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -2;
    }
}

// epilogue: the values of qwengine::kernels::LinearEpilogue (0 StoreBf16, 1 StoreF32, 2 GrWrite, 3 SwiGlu, 4 SharedScale, 5 SiluQuarter, 6 GrMix)
k::LinearEpilogueParams params(int epilogue, void* out, const void* inj, const void* gate_logit, int gate_stride, const void* xn) {
    if (epilogue < 0 || epilogue > int(k::LinearEpilogue::GrMix)) throw std::invalid_argument("lm_parts: unknown epilogue");
    k::LinearEpilogueParams p;
    p.kind        = static_cast<k::LinearEpilogue>(epilogue);
    p.out         = out;
    p.inj         = static_cast<const float*>(inj);
    p.gate_logit  = static_cast<const float*>(gate_logit);
    p.gate_stride = gate_stride;
    p.xn          = static_cast<const __nv_bfloat16*>(xn);
    return p;
}

void check_rows(int tokens) {
    if (tokens < 1 || tokens > kMaxRows) throw std::invalid_argument("lm_parts: 1 to 16 rows");
}
}  // namespace

WGL_API int wgl_abi() { return 11; }

// The groups of functions the library runs on a device of this compute capability (0: none, the library holds no code for it): 1 the dense projections (wgl_linear_fp8,
// wgl_linear_bf16, wgl_linear_fp8_store, wgl_draft_head), 2 the hyper-connection read (wgl_gr_*), 4 the Gated DeltaNet (wgl_gdn_*), 8 the block drafter (wgl_dflash_*),
// 16 token selection (wgl_sample, wgl_argmax, wgl_speculative_accept), 32 the routed NVFP4 experts (wgl_moe_up, wgl_moe_down_combine: FP4 tensor cores, RTX 50 only),
// 64 the projections on E4M3 activations (wgl_linear_fp8_a8), 128 the experts' routing (wgl_moe_route).
WGL_API int wgl_capabilities(int major, int minor) {
    const int image = wgl::image_of(major, minor);
    return image == 0 ? 0 : image >= 120 ? 255 : 255 & ~32;
}

WGL_API const char* wgl_last_error() { return last_error.c_str(); }

WGL_API int wgl_max_rows() { return kMaxRows; }

WGL_API int wgl_fp8_registered(int n, int k_, int epilogue) { return epilogue >= 0 && epilogue <= int(k::LinearEpilogue::GrMix) && k::linear_fp8_registered(n, k_, static_cast<k::LinearEpilogue>(epilogue)); }

WGL_API int wgl_bf16_registered(int n, int k_, int epilogue) { return epilogue >= 0 && epilogue <= int(k::LinearEpilogue::GrMix) && k::linear_bf16_registered(n, k_, static_cast<k::LinearEpilogue>(epilogue)); }

// out = epilogue(x [tokens][k] . W^T), W = E4M3 codes [n][k] (16-byte aligned) with BF16 row scales [n]; x BF16, 16-byte aligned. The other pointers as the epilogue
// reads them (kernels/linear/linear.h), null when it does not.
WGL_API int wgl_linear_fp8(const void* x, int tokens, const void* codes, const void* scales, int n, int k_, int epilogue, void* out, const void* inj, const void* gate_logit, int gate_stride,
                           const void* xn, void* stream) {
    return guarded([&] {
        if (tokens < 1) throw std::invalid_argument("lm_parts: no row");  // any number of rows: beyond 16 the kernels' tiled product, a prompt's (BF16 activations)
        const k::Fp8RowWeight weight{static_cast<const std::uint8_t*>(codes), static_cast<const __nv_bfloat16*>(scales), n, k_};
        k::linear_fp8(static_cast<const __nv_bfloat16*>(x), tokens, weight, params(epilogue, out, inj, gate_logit, gate_stride, xn), nullptr, 0, static_cast<cudaStream_t>(stream));
    });
}

// The same projection on E4M3 activations (the reference's A8 path, which wgl_linear_fp8 never takes: 1 to 4 % of rms error a projection, for passes of many rows):
// each row of x is quantized to E4M3 codes with a scale of its own, then FP8 x FP8 tensor cores (summed in FP32 on every architecture, lm_arch.h).
// workspace: wgl_linear_fp8_a8_workspace(tokens, k) bytes of device memory, 256-byte aligned (the codes and scales of the rows).
WGL_API int wgl_fp8_a8_registered(int n, int k_, int epilogue) { return wgl_fp8_registered(n, k_, epilogue) && k::linear_fp8_has_a8(n, k_); }

WGL_API long long wgl_linear_fp8_a8_workspace(int tokens, int k_) { return tokens < 1 || k_ < 1 ? 0 : static_cast<long long>(k::detail::fp8_a8_workspace_bytes(tokens, k_)); }

WGL_API int wgl_linear_fp8_a8(const void* x, int tokens, const void* codes, const void* scales, int n, int k_, int epilogue, void* out, const void* inj, const void* gate_logit, int gate_stride,
                              const void* xn, void* workspace, long long workspace_bytes, void* stream) {
    return guarded([&] {
        if (tokens < 1) throw std::invalid_argument("lm_parts: no row");
        const k::Fp8RowWeight weight{static_cast<const std::uint8_t*>(codes), static_cast<const __nv_bfloat16*>(scales), n, k_};
        k::linear_fp8(static_cast<const __nv_bfloat16*>(x), tokens, weight, params(epilogue, out, inj, gate_logit, gate_stride, xn), workspace, std::size_t(workspace_bytes),
                      static_cast<cudaStream_t>(stream), k::Fp8LinearPath::A8);
    });
}

// The same with a BF16 weight [n][k] (16-byte aligned).
WGL_API int wgl_linear_bf16(const void* x, int tokens, const void* weight, int n, int k_, int epilogue, void* out, const void* inj, const void* gate_logit, int gate_stride, const void* xn,
                            void* stream) {
    return guarded([&] {
        check_rows(tokens);
        k::linear_bf16(static_cast<const __nv_bfloat16*>(x), tokens, k::Bf16Weight{static_cast<const __nv_bfloat16*>(weight), n, k_}, params(epilogue, out, inj, gate_logit, gate_stride, xn),
                       nullptr, nullptr, 0, static_cast<cudaStream_t>(stream));
    });
}

// The read side of a hyper-connection in one launch (kernels/gr/gr.h, gr_norm_down): X float32 [tokens][streams][hidden]; hc_norm float32 [streams * hidden];
// inject BF16 [streams][streams * hidden] or null (the final mixer: inj unused); down = E4M3 codes [rank][streams * hidden] + BF16 row scales;
// Xn BF16 [tokens][streams * hidden]; inj float32 [tokens][streams]; r BF16 [tokens][rank].
WGL_API int wgl_gr_norm_down(const void* X, int tokens, const void* hc_norm, const void* inject, const void* down_codes, const void* down_scales, void* Xn, void* inj, void* r, void* stream) {
    return guarded([&] {
        check_rows(tokens);
        k::gr_norm_down(static_cast<const float*>(X), tokens, static_cast<const float*>(hc_norm), static_cast<const __nv_bfloat16*>(inject), static_cast<const std::uint8_t*>(down_codes),
                        static_cast<const __nv_bfloat16*>(down_scales), static_cast<__nv_bfloat16*>(Xn), static_cast<float*>(inj), static_cast<__nv_bfloat16*>(r), static_cast<cudaStream_t>(stream));
    });
}

// The norm and inject weights alone (gr_norm), for a down projection run as a linear with the SiluQuarter epilogue.
WGL_API int wgl_gr_norm(const void* X, int tokens, const void* hc_norm, const void* inject, void* Xn, void* inj, void* stream) {
    return guarded([&] {
        k::gr_norm(static_cast<const float*>(X), tokens, static_cast<const float*>(hc_norm), static_cast<const __nv_bfloat16*>(inject), static_cast<__nv_bfloat16*>(Xn), static_cast<float*>(inj),
                   static_cast<cudaStream_t>(stream));
    });
}

// The routed experts of a decoding or verification pass (kernels/moe/moe.h), 1 to 8 rows. experts: the seven arrays of a layer in the order of qwengine::kernels::Nvfp4Experts
// (gate | up codes [experts][2 * intermediate][hidden / 2], their block scales, gate factors, up factors, down codes [experts][hidden][intermediate / 2], their block scales,
// down factors).
namespace {
k::Nvfp4Experts experts_of(const void* const* arrays) {
    if (wgl::image() < 120) throw std::invalid_argument("lm_parts: the routed NVFP4 experts need FP4 tensor cores (RTX 50)");
    k::Nvfp4Experts e;
    e.w13             = static_cast<const std::uint8_t*>(arrays[0]);
    e.w13_scale       = static_cast<const std::uint8_t*>(arrays[1]);
    e.w13_gate_factor = static_cast<const float*>(arrays[2]);
    e.w13_up_factor   = static_cast<const float*>(arrays[3]);
    e.w2              = static_cast<const std::uint8_t*>(arrays[4]);
    e.w2_scale        = static_cast<const std::uint8_t*>(arrays[5]);
    e.w2_factor       = static_cast<const float*>(arrays[6]);
    return e;
}
}  // namespace

// ids int32 [rows][8] and weights float32 [rows][8] of the router's logits float32 [rows][stride] (the experts' in the first columns).
WGL_API int wgl_moe_route(const void* logits, int stride, int rows, void* ids, void* weights, void* stream) {
    return guarded([&] { k::moe_route_decode(static_cast<const float*>(logits), stride, rows, static_cast<std::int32_t*>(ids), static_cast<float*>(weights), static_cast<cudaStream_t>(stream)); });
}

// act BF16 [rows][8][intermediate] = silu(gate . x) * (up . x) of the routed experts; x BF16 [rows][hidden].
WGL_API int wgl_moe_up(const void* x, int rows, const void* ids, const void* const* experts, void* act, int pdl, void* stream) {
    return guarded([&] { k::moe_up_decode(static_cast<const __nv_bfloat16*>(x), rows, static_cast<const std::int32_t*>(ids), experts_of(experts), static_cast<__nv_bfloat16*>(act), pdl != 0,
                                          static_cast<cudaStream_t>(stream)); });
}

// streams float32 [rows][streams][hidden] += inj [rows][streams] * (the weighted sum of the experts' down projections + shared float32 [rows][hidden]).
WGL_API int wgl_moe_down_combine(const void* act, int rows, const void* ids, const void* weights, const void* const* experts, const void* shared, const void* inj, void* streams, int pdl,
                                 void* stream) {
    return guarded([&] { k::moe_down_combine_decode(static_cast<const __nv_bfloat16*>(act), rows, static_cast<const std::int32_t*>(ids), static_cast<const float*>(weights), experts_of(experts),
                                                    static_cast<const float*>(shared), static_cast<const float*>(inj), static_cast<float*>(streams), pdl != 0, static_cast<cudaStream_t>(stream)); });
}

// The DFlash2 drafter. weights: the pointers of its tensors in this order: fc codes, fc scales, hidden_norm, norm, then for each of its 5 layers input_layernorm,
// post_attention_layernorm, q_norm, k_norm, attention conv base kernel, its projection's codes and scales, MLP conv base kernel, its projection's codes and scales,
// q | k | v codes and scales, output codes and scales, gate | up codes and scales, down codes and scales (norms and base kernels BF16; projections row-scaled FP8).
// keys / values: a pointer per layer to its context rows BF16 [ring][key heads * head dim], the row of position p at p & (ring - 1).
namespace {
constexpr int kDflashLayerPointers = 18;

struct DflashLayer {
    const __nv_bfloat16 *input_norm, *post_norm, *q_norm, *k_norm, *attention_base, *mlp_base;
    k::Fp8RowWeight attention_projection, mlp_projection, qkv, kv, out, gate_up, down;
};

k::Fp8RowWeight fp8_rows(const void* const* w, int n, int width) { return {static_cast<const std::uint8_t*>(w[0]), static_cast<const __nv_bfloat16*>(w[1]), n, width}; }

DflashLayer dflash_layer(const void* const* weights, int layer) {
    const void* const* w = weights + 4 + layer * kDflashLayerPointers;
    const auto bf16      = [&](int index) { return static_cast<const __nv_bfloat16*>(w[index]); };
    constexpr int hidden = k::kDflashHidden, kv = 2 * k::kDflashKvDim;
    DflashLayer l{bf16(0), bf16(1), bf16(2), bf16(3), bf16(4), bf16(7)};
    l.attention_projection = fp8_rows(w + 5, 512, hidden);
    l.mlp_projection       = fp8_rows(w + 8, 512, hidden);
    l.qkv                  = fp8_rows(w + 10, hidden + kv, hidden);
    l.kv                   = {l.qkv.codes + std::size_t(hidden) * hidden, l.qkv.scales + hidden, kv, hidden};  // the k | v rows of the same weight
    l.out                  = fp8_rows(w + 12, hidden, hidden);
    l.gate_up              = fp8_rows(w + 14, 12288, hidden);
    l.down                 = fp8_rows(w + 16, hidden, 6144);
    return l;
}

void dense(const __nv_bfloat16* x, int rows, const k::Fp8RowWeight& weight, const k::LinearEpilogueParams& epilogue, cudaStream_t stream) {
    k::linear_fp8(x, rows, weight, epilogue, nullptr, 0, stream);
}
}  // namespace

// The context rows of `rows` verified target features (features BF16 [rows][5 * hidden]): written at positions *position + t for t < *count (device int32, read by the
// kernels: one graph serves every count up to rows). context BF16 [rows][hidden] and context_kv BF16 [rows][2 * key dim]: scratch.
WGL_API int wgl_dflash_context(const void* const* weights, const void* features, int rows, void* context, void* context_kv, const void* position, const void* count, int ring,
                               float eps, void* const* keys, void* const* values, void* stream) {
    return guarded([&] {
        const auto s    = static_cast<cudaStream_t>(stream);
        auto* ctx       = static_cast<__nv_bfloat16*>(context);
        auto* ctx_kv    = static_cast<__nv_bfloat16*>(context_kv);
        dense(static_cast<const __nv_bfloat16*>(features), rows, fp8_rows(weights, k::kDflashHidden, k::kDflashNumTaps * k::kDflashHidden), k::linear_store_bf16(ctx), s);
        k::dflash_rmsnorm_bf16(ctx, static_cast<const __nv_bfloat16*>(weights[2]), rows, eps, ctx, s);
        for (int layer = 0; layer < k::kDflashLayers; ++layer) {
            const DflashLayer l = dflash_layer(weights, layer);
            dense(ctx, rows, l.kv, k::linear_store_bf16(ctx_kv), s);
            k::dflash_context_kv_write(ctx_kv, l.k_norm, static_cast<const std::int32_t*>(position), static_cast<const std::int32_t*>(count), rows, 0, ring, eps,
                                       static_cast<__nv_bfloat16*>(keys[layer]), static_cast<__nv_bfloat16*>(values[layer]), s);
        }
    });
}

// A block of 8 rows (the anchor's token, then 7 masks) at positions *position..: the 7 final normalized hidden states of the masks in work[1] (BF16 [8][hidden], rows 0..6).
// embeddings BF16 [tokens][hidden] read at *anchor and at mask; work: x, n, conv projection [8][512], conv input, q k v [8][2560], q, k [8][256], v [8][256], attention
// output, attention partials (dflash_attn_workspace_bytes), sublayer output, MLP activation [8][6144], frontier (int32).
WGL_API int wgl_dflash_block(const void* const* weights, const void* embeddings, const void* anchor, int mask, const void* position, void* const* work, const void* const* keys,
                             const void* const* values, int window, int ring, int causal, float eps, void* stream) {
    return guarded([&] {
        const auto s  = static_cast<cudaStream_t>(stream);
        const auto b  = [&](int index) { return static_cast<__nv_bfloat16*>(work[index]); };
        auto* x = b(0); auto* n = b(1); auto* conv_proj = b(2); auto* conv_in = b(3); auto* qkv = b(4); auto* q = b(5); auto* key = b(6); auto* value = b(7); auto* attn = b(8);
        auto* attn_ws = static_cast<float*>(work[9]); auto* sub = b(10); auto* mlp = b(11);
        auto* frontier = static_cast<std::int32_t*>(work[12]);
        constexpr int B = k::kDflashBlockSize;
        k::dflash_embed_block(static_cast<const __nv_bfloat16*>(embeddings), static_cast<const std::int32_t*>(anchor), mask, dflash_layer(weights, 0).input_norm, B, eps, x, n,
                              static_cast<const std::int32_t*>(position), nullptr, frontier, s);
        for (int layer = 0; layer < k::kDflashLayers; ++layer) {
            const DflashLayer l = dflash_layer(weights, layer);
            dense(n, B, l.attention_projection, k::linear_store_bf16(conv_proj), s);
            k::dflash_conv_prepare(n, conv_proj, l.attention_base, B, conv_in, s);
            dense(conv_in, B, l.qkv, k::linear_store_bf16(qkv), s);
            k::dflash_qk_norm_rope(qkv, l.q_norm, l.k_norm, frontier, B, eps, q, key, value, s);
            k::dflash_swa_attention(q, key, value, static_cast<const __nv_bfloat16*>(keys[layer]), static_cast<const __nv_bfloat16*>(values[layer]), frontier, B, window, ring, causal != 0,
                                    attn, attn_ws, s);
            dense(attn, B, l.out, k::linear_store_bf16(sub), s);
            k::dflash_conv_finish_add_rmsnorm(sub, conv_proj, l.attention_base, x, l.post_norm, B, 0, eps, n, s);
            dense(n, B, l.mlp_projection, k::linear_store_bf16(conv_proj), s);
            k::dflash_conv_prepare(n, conv_proj, l.mlp_base, B, conv_in, s);
            dense(conv_in, B, l.gate_up, k::linear_swiglu(mlp), s);
            dense(mlp, B, l.down, k::linear_store_bf16(sub), s);
            const bool last = layer + 1 == k::kDflashLayers;
            k::dflash_conv_finish_add_rmsnorm(sub, conv_proj, l.mlp_base, x, last ? static_cast<const __nv_bfloat16*>(weights[3]) : dflash_layer(weights, layer + 1).input_norm, B,
                                              last ? 1 : 0, eps, n, s);
        }
    });
}

WGL_API int wgl_dflash_attention_workspace_bytes() { return int(k::dflash_attn_workspace_bytes()); }

// The best 16 tokens of each row of logits float32 [rows][tokens] (descending, the lower id of a tie first): values float32 [rows][16], ids int32 [rows][16].
// work: wgl_dflash_sizes' top-k bytes.
WGL_API int wgl_dflash_topk16(const void* logits, int rows, int tokens, void* work, void* values, void* ids, void* stream) {
    return guarded([&] { k::dflash_topk16(static_cast<const float*>(logits), rows, tokens, nullptr, static_cast<unsigned long long*>(work), static_cast<float*>(values),
                                         static_cast<std::int32_t*>(ids), static_cast<cudaStream_t>(stream)); });
}

// The drafts of a block from its rows' best tokens: the candidate selector walked from the anchor (kernels/dflash/dflash.h, dflash_select_candidates). projected float32
// [slots][rank]: the selector's hidden projection of the rows; codebooks BF16 [tokens][rank]; anchor, frontier, draw: device int32 / int32 / uint32; config: a device
// SamplingConfig (zeros: greedy); drafts int32 [slots]; distributions: slots DraftDistribution (wgl_dflash_sizes).
WGL_API int wgl_dflash_select(const void* values, const void* ids, const void* projected, const void* predecessors, const void* successors, const void* anchor, const void* frontier,
                              const void* draw, const void* config, int slots, void* drafts, void* distributions, void* stream) {
    return guarded([&] { k::dflash_select_candidates(static_cast<const float*>(values), static_cast<const std::int32_t*>(ids), static_cast<const float*>(projected),
                                                     static_cast<const __nv_bfloat16*>(predecessors), static_cast<const __nv_bfloat16*>(successors), static_cast<const std::int32_t*>(anchor),
                                                     static_cast<const std::int32_t*>(frontier), static_cast<const std::uint32_t*>(draw), static_cast<const k::SamplingConfig*>(config), slots,
                                                     static_cast<std::int32_t*>(drafts), static_cast<k::DraftDistribution*>(distributions), static_cast<cudaStream_t>(stream)); });
}

// Bytes of: the top-k work area, a DraftDistribution, a SamplingConfig.
WGL_API void wgl_dflash_sizes(int* sizes) {
    sizes[0] = int(k::dflash_topk_workspace_bytes());
    sizes[1] = int(sizeof(k::DraftDistribution));
    sizes[2] = int(sizeof(k::SamplingConfig));
}

// A projection [n][2048] stored in BF16 at a width the registry does not list, on the kernels of its family (kernels/linear/fp8/shapes/k2048_store.cuh, the same per-row
// arithmetic at 1 to 8 rows): n = 4096 (the gate of a Gated DeltaNet layer, the last rows of its q | k | v | gate weight, launched beside the others).
WGL_API int wgl_linear_fp8_store(const void* x, int tokens, const void* codes, const void* scales, int n, void* out, void* stream) {
    return guarded([&] {
        check_rows(tokens);
        const k::LinearEpilogueParams epilogue = k::linear_store_bf16(static_cast<__nv_bfloat16*>(out));
        const k::detail::Fp8Call call{static_cast<const __nv_bfloat16*>(x), tokens, static_cast<const std::uint8_t*>(codes), static_cast<const __nv_bfloat16*>(scales), &epilogue, {},
                                      static_cast<cudaStream_t>(stream)};
        if (n != 4096) throw std::invalid_argument("lm_parts: no store kernel of this width");
        k::detail::k2048_store::launch_a16<4096>(call);
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// The Gated DeltaNet (kernels/gdn/gdn.h: the data flow, the layouts, the bit-identity of a verification's columns with as many decoding passes). pool: one backing of
// wgl_gdn_bytes()[0] bytes for `slots` state images of the 30 layers; records: one backing of wgl_gdn_bytes()[1] bytes; control: a device GdnStepControl (4 int32:
// source slot, destination slot, commit, 0). The backings are 256-byte aligned.
namespace {
k::GdnStatePool gdn_pool(void* pool, long long bytes, int slots) { return k::gdn_state_pool_bind(pool, std::size_t(bytes), slots); }
k::GdnRecords gdn_records(void* records, long long bytes) { return k::gdn_records_bind(records, std::size_t(bytes)); }
}  // namespace

// sizes: bytes of a pool of `slots` slots, of the records, of a control; offsets of the recurrent states (float32 [slots][30][32][128 values][128 keys]) and of the
// convolution histories (BF16 [slots][30][3][8192]) in the pool backing given.
WGL_API int wgl_gdn_bytes(void* pool, int slots, long long* sizes) {
    return guarded([&] {
        sizes[0] = static_cast<long long>(k::gdn_state_pool_bytes(slots));
        sizes[1] = static_cast<long long>(k::gdn_records_bytes());
        sizes[2] = static_cast<long long>(sizeof(k::GdnStepControl));
        if (pool != nullptr) {
            const k::GdnStatePool bound = gdn_pool(pool, sizes[0], slots);
            sizes[3] = reinterpret_cast<const char*>(bound.recurrent) - static_cast<const char*>(pool);
            sizes[4] = reinterpret_cast<const char*>(bound.conv) - static_cast<const char*>(pool);
        }
    });
}

// record 0: a decoding pass of one row, the history of (control's source slot, layer) updated; 1: `tokens` rows of a verification, the history left, records written.
// qkvz BF16 [tokens][12288] (the projection's output: q | k | v | z); conv_w float32 [8192][4]; conv_out BF16 [tokens][8192].
WGL_API int wgl_gdn_conv(const void* qkvz, const void* conv_w, void* pool, long long pool_bytes, int slots, int layer, const void* control, void* records, long long records_bytes,
                         int record, int tokens, void* conv_out, void* stream) {
    return guarded([&] {
        const k::GdnStatePool bound = gdn_pool(pool, pool_bytes, slots);
        if (record) k::gdn_conv_record(static_cast<const __nv_bfloat16*>(qkvz), static_cast<const float*>(conv_w), bound, layer, static_cast<const k::GdnStepControl*>(control),
                                       gdn_records(records, records_bytes), tokens, static_cast<__nv_bfloat16*>(conv_out), static_cast<cudaStream_t>(stream));
        else k::gdn_conv_decode(static_cast<const __nv_bfloat16*>(qkvz), static_cast<const float*>(conv_w), bound, layer, static_cast<const k::GdnStepControl*>(control),
                                static_cast<__nv_bfloat16*>(conv_out), static_cast<cudaStream_t>(stream));
    });
}

// ab float32 [tokens][64] = a (32) | b (32) -> g, beta float32 [tokens][32]; A_log, dt_bias float32 [32].
WGL_API int wgl_gdn_gating(const void* ab, const void* A_log, const void* dt_bias, void* g, void* beta, int tokens, void* stream) {
    return guarded([&] { k::gdn_gating(static_cast<const float*>(ab), static_cast<const float*>(A_log), static_cast<const float*>(dt_bias), static_cast<float*>(g), static_cast<float*>(beta),
                                       tokens, static_cast<cudaStream_t>(stream)); });
}

// The recurrence, as wgl_gdn_conv: record 0 in place on the state, 1 the state left and records written. core BF16 [tokens][4096].
WGL_API int wgl_gdn_recurrent(const void* conv_out, const void* g, const void* beta, void* pool, long long pool_bytes, int slots, int layer, const void* control, void* records,
                              long long records_bytes, int record, int tokens, void* core, void* stream) {
    return guarded([&] {
        const k::GdnStatePool bound = gdn_pool(pool, pool_bytes, slots);
        if (record) k::gdn_recurrent_record(static_cast<const __nv_bfloat16*>(conv_out), static_cast<const float*>(g), static_cast<const float*>(beta), bound, layer,
                                            static_cast<const k::GdnStepControl*>(control), gdn_records(records, records_bytes), tokens, static_cast<__nv_bfloat16*>(core),
                                            static_cast<cudaStream_t>(stream));
        else k::gdn_recurrent_decode(static_cast<const __nv_bfloat16*>(conv_out), static_cast<const float*>(g), static_cast<const float*>(beta), bound, layer,
                                     static_cast<const k::GdnStepControl*>(control), static_cast<__nv_bfloat16*>(core), static_cast<cudaStream_t>(stream));
    });
}

// One launch for the 30 layers: the records' columns [0, control's commit) folded from the source slot into the destination slot (recurrent states and histories).
// width: the rows of the verification; ctas > 0: that many programs sweeping the tiles (a launch that leaves the GPU to work queued beside it).
WGL_API int wgl_gdn_fold(void* pool, long long pool_bytes, int slots, void* records, long long records_bytes, const void* control, int width, int ctas, void* stream) {
    return guarded([&] { k::gdn_fold(gdn_pool(pool, pool_bytes, slots), gdn_records(records, records_bytes), static_cast<const k::GdnStepControl*>(control), width,
                                     static_cast<cudaStream_t>(stream), ctas); });
}

// core BF16 [tokens][4096]; z: the projection's z columns (row stride z_ld values); w float32 [128]; out BF16 [tokens][4096].
WGL_API int wgl_gdn_out_norm(const void* core, const void* z, int z_ld, const void* w, void* out, int tokens, void* stream) {
    return guarded([&] { k::gdn_out_norm(static_cast<const __nv_bfloat16*>(core), static_cast<const __nv_bfloat16*>(z), z_ld, static_cast<const float*>(w), static_cast<__nv_bfloat16*>(out),
                                         tokens, static_cast<cudaStream_t>(stream)); });
}

// The prompt pass's forms (eager, any number of rows): the convolution from a layer's history state_in to state_out (BF16 [3][8192], may be the same), and the
// recurrence from state_in to state_out (float32 [32][128][128], may be the same) with a workspace of wgl_gdn_prefill_workspace(tokens) bytes.
WGL_API int wgl_gdn_conv_prefill(const void* qkvz, const void* conv_w, const void* state_in, void* state_out, void* conv_out, int tokens, void* stream) {
    return guarded([&] { k::gdn_conv_prefill(static_cast<const __nv_bfloat16*>(qkvz), static_cast<const float*>(conv_w), static_cast<const __nv_bfloat16*>(state_in),
                                             static_cast<__nv_bfloat16*>(state_out), static_cast<__nv_bfloat16*>(conv_out), tokens, static_cast<cudaStream_t>(stream)); });
}

WGL_API long long wgl_gdn_prefill_workspace(int tokens) { return static_cast<long long>(k::gdn_prefill_workspace_bytes(tokens)); }

WGL_API int wgl_gdn_prefill(const void* conv_out, const void* g, const void* beta, const void* state_in, void* state_out, void* core, int tokens, void* workspace, long long workspace_bytes,
                            void* stream) {
    return guarded([&] { k::gdn_prefill(static_cast<const __nv_bfloat16*>(conv_out), static_cast<const float*>(g), static_cast<const float*>(beta), static_cast<const float*>(state_in),
                                        static_cast<float*>(state_out), static_cast<__nv_bfloat16*>(core), tokens, workspace, std::size_t(workspace_bytes),
                                        static_cast<cudaStream_t>(stream)); });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// Token selection on the device (kernels/head/head.h): sampling of 1 to 16 logit rows and the acceptance of a block of drafts, greedy or sampled (speculative
// sampling against the distributions the drafts were drawn from, dflash_select's). Logits float32 [rows][row_stride], of which the first token_domain tokens of a row are
// read (at most 248,320); every per-round value is read on the device.

// The bytes of a SamplingConfig (wgl_dflash_sizes()[2] of them) for these values, without penalties or token counts: copied by the caller into device memory.
WGL_API void wgl_sampling_config(void* bytes, float temperature, int top_k, float top_p, float min_p, unsigned long long seed) {
    k::SamplingConfig config;
    config.temperature = temperature;
    config.top_k       = top_k;
    config.top_p       = top_p;
    config.min_p       = min_p;
    config.seed        = seed;
    std::memcpy(bytes, &config, sizeof(config));
}

WGL_API long long wgl_sampling_workspace(int token_domain, int columns) { return static_cast<long long>(k::sampling_workspace_bytes(token_domain, columns)); }

// out[t] (int32) = a token of row t drawn by config's rules (kernels/head/head.h, sample): positions int32 [rows] and purpose key the draws.
WGL_API int wgl_sample(const void* logits, int rows, int token_domain, int row_stride, const void* config, const void* positions, int purpose, void* out, void* workspace, long long workspace_bytes, void* stream) {
    return guarded([&] {
        k::sample(static_cast<const float*>(logits), rows, token_domain, static_cast<const k::SamplingConfig*>(config), static_cast<const std::int32_t*>(positions), purpose,
                  static_cast<std::int32_t*>(out), workspace, std::size_t(workspace_bytes), static_cast<cudaStream_t>(stream), row_stride);
    });
}

// out int32 [rows]: the first best token of each row among its first token_domain.
WGL_API int wgl_argmax(const void* logits, int rows, int token_domain, int row_stride, void* out, void* stream) {
    return guarded([&] { k::argmax(static_cast<const float*>(logits), rows, token_domain, static_cast<std::int32_t*>(out), static_cast<cudaStream_t>(stream), row_stride); });
}

WGL_API long long wgl_speculative_accept_workspace(int token_domain, int max_drafts) { return static_cast<long long>(k::speculative_accept_workspace_bytes(token_domain, max_drafts)); }

// The accepted prefix of k drafts against the verification logits [k + 1][row_stride] and the token that follows it (kernels/head/head.h, speculative_accept): extent
// int32 [1] the live drafts, length int32 [1] the tokens before the block (keys the draws; advanced by the call), licensed int32 [k + 1] the emitted tokens,
// licensed_count and accepted int32 [1]; draft_dist (k DraftDistribution) with draft_kind int32 [1] != 0, or both null (one-hot drafts).
WGL_API int wgl_speculative_accept(const void* target_tokens, const void* logits, const void* drafts, const void* extent, int k_, int token_domain, int row_stride, const void* config, void* length, void* anchor,
                                   void* licensed, void* licensed_count, void* accepted, void* workspace, long long workspace_bytes, const void* draft_dist, const void* draft_kind, void* stream) {
    return guarded([&] {
        k::speculative_accept(static_cast<const std::int32_t*>(target_tokens), static_cast<const float*>(logits), static_cast<const std::int32_t*>(drafts), static_cast<const std::int32_t*>(extent), k_,
                              token_domain, static_cast<const k::SamplingConfig*>(config), static_cast<std::int32_t*>(length), static_cast<std::int32_t*>(anchor), static_cast<std::int32_t*>(licensed),
                              static_cast<std::int32_t*>(licensed_count), static_cast<std::int32_t*>(accepted), workspace, std::size_t(workspace_bytes), static_cast<cudaStream_t>(stream),
                              static_cast<const k::DraftDistribution*>(draft_dist), static_cast<const std::int32_t*>(draft_kind), row_stride);
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// A drafter's head: float32 logits [tokens][n] of the first n rows of the head (row-scaled FP8, K = 2048), on the schedules of the reference's draft head
// (kernels/linear/fp8/shapes/n32768_k2048.cu: one row, then K-split tensor cores up to 16 rows) at the row counts WanGP's drafters read.
namespace {
using DraftHeadGemv     = k::detail::Fp8GemvSchedule<8, 2, 8, 4, k::detail::Fp8CodeCache::Default, 2, 2>;
using DraftHeadKSplit8  = k::detail::Fp8A16KSplitSchedule<8, 8, 1>;
using DraftHeadKSplit16 = k::detail::Fp8A16KSplitSchedule<8, 16, 1>;

template <std::int32_t N>
void launch_draft_head(const k::detail::Fp8Call& call) {
    using Geometry = k::detail::Fp8Geometry<N, 2048>;
    constexpr auto kind = k::LinearEpilogue::StoreF32;
    if (call.tokens == 1) return k::detail::launch_fp8_gemv<Geometry, kind, DraftHeadGemv>(call);
    if (call.tokens <= 8) return k::detail::launch_fp8_ksplit<Geometry, kind, 8, DraftHeadKSplit8>(call);
    return k::detail::launch_fp8_ksplit<Geometry, kind, 16, DraftHeadKSplit16>(call);
}
}  // namespace

WGL_API int wgl_draft_head(const void* x, int tokens, const void* codes, const void* scales, int n, void* out, void* stream) {
    return guarded([&] {
        check_rows(tokens);
        const k::LinearEpilogueParams epilogue = k::linear_store_f32(static_cast<float*>(out));
        const k::detail::Fp8Call call{static_cast<const __nv_bfloat16*>(x), tokens, static_cast<const std::uint8_t*>(codes), static_cast<const __nv_bfloat16*>(scales), &epilogue, {},
                                      static_cast<cudaStream_t>(stream)};
        if (n == 98304) launch_draft_head<98304>(call);
        else if (n == 65536) launch_draft_head<65536>(call);
        else if (n == 32768) launch_draft_head<32768>(call);
        else throw std::invalid_argument("lm_parts: no draft head of this row count");
    });
}
