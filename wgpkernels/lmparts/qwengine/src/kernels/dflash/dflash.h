#pragma once

// CUDA kernels for DFlash2 block-diffusion speculative decoding (Qwen4-35B-A3B):
//   - Target hidden-state tap capture (attn_gr mix at layers target_layer_ids[s] + 1)
//   - Plain BF16 RMSNorm (hidden_norm / block input_layernorm)
//   - Context KV ring materialization (per-head plain RMSNorm + NeoX 1D RoPE theta=1e7)
//   - Fused block embedding + layer-0 RMSNorm
//   - Dynamic grouped 2-tap convolution (prepare + fused finish-add-RMSNorm)
//   - Q/K head RMSNorm + NeoX 1D RoPE for the draft block
//   - Split-K causal sliding-window GQA attention over context KV ring + block KV
//   - Exact 2-stage top-16 extraction + lazy sequential candidate-selector walk
//
// All launchers are CUDA-graph capturable (no allocations, no host synchronizations).

#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr std::int32_t kDflashHidden        = 2048;
inline constexpr std::int32_t kDflashLayers        = 5;
inline constexpr std::int32_t kDflashNumTaps       = 5;
inline constexpr std::int32_t kDflashQHeads        = 16;
inline constexpr std::int32_t kDflashKvHeads       = 2;
inline constexpr std::int32_t kDflashHeadDim       = 128;
inline constexpr std::int32_t kDflashKvDim         = kDflashKvHeads * kDflashHeadDim;  // 256
inline constexpr std::int32_t kDflashBlockSize     = 8;
inline constexpr std::int32_t kDflashDraftSlots    = kDflashBlockSize - 1;             // 7
inline constexpr std::int32_t kDflashConvGroups    = 128;  // 2048 / 16
inline constexpr std::int32_t kDflashConvGroupSize = 16;
inline constexpr std::int32_t kDflashConvTaps      = 2;
inline constexpr std::int32_t kDflashSelectorRank  = 256;
inline constexpr std::int32_t kDflashSelectorTopK  = 16;
inline constexpr std::int32_t kDflashSlidingWindow = 2048;
inline constexpr std::int32_t kDflashRingCapacity  = 2048;  // power of 2 >= sliding window
inline constexpr std::int32_t kDflashAttnSplits      = 32;
inline constexpr std::int32_t kDflashAttnSplitStride = kDflashHeadDim + 4;  // 16B aligned for float4
inline constexpr std::int32_t kDflashTopkTiles       = 64;
inline constexpr std::int32_t kDflashMaxSupplement   = 512;

// Workspace bytes for split-K sliding-window attention partials (FP32 [B][16][32][132]).
[[nodiscard]] constexpr std::size_t dflash_attn_workspace_bytes() noexcept {
    return std::size_t(kDflashBlockSize) * kDflashQHeads * kDflashAttnSplits *
           kDflashAttnSplitStride * sizeof(float);
}

// Workspace bytes for 2-stage top-16 extraction (uint64_t [7][64][16]).
[[nodiscard]] constexpr std::size_t dflash_topk_workspace_bytes() noexcept {
    return std::size_t(kDflashDraftSlots) * kDflashTopkTiles * kDflashSelectorTopK *
           sizeof(unsigned long long);
}

// Copies target `mix` BF16 [T][2048] into slice `slot` (0..4) of `feat_out` BF16 [T][10240].
// When `row_offset > 0`, copies only rows `[row_offset, T)` into `feat_out[0 .. T - row_offset)`.
void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream);

// Plain BF16 RMSNorm over rows [T][2048]: out[t, d] = bf16(x[t, d] * rstd * w[d]).
void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream);

// Materializes context K/V rows from `kv_raw` BF16 [T][512] (K[2][128] | V[2][128]) into the
// layer's ring buffers `k_ring` / `v_ring` BF16 [ring_cap][256]:
//   - Prefill (`pos0_dev == nullptr`): writes all T rows at positions `pos0_host + t`.
//   - Decode/Verify (`pos0_dev != nullptr`): writes rows `t < *valid_count_dev` at `*pos0_dev + t`.
void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream);

// Builds block embeddings BF16 [B][2048]: row 0 = embed[*anchor_dev], rows 1..B-1 = embed[mask_id],
// and computes layer-0 plain RMSNorm into `norm0_out` BF16 [B][2048].
// Also computes `*frontier_out = (pos0_dev ? *pos0_dev : 0) + (add_count_dev ? *add_count_dev : 0)`
// when `frontier_out != nullptr`.
void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream);

// Side-0 dynamic grouped 2-tap convolution (group size 16, B <= 8):
//   x: BF16 [B][2048], proj_out: BF16 [B][512] ([side=2][tap=2][G=128]),
//   base_kernel: BF16 [2][2][2048], y_out: BF16 [B][2048].
void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream);

// Fused side-1 dynamic grouped 2-tap convolution + residual add + plain RMSNorm:
//   res_new[t] = bf16(conv_side1(sub_out)[t]) + residual_inout[t]
//   residual_inout[t] = res_new[t]
//   if (t >= norm_start_row) norm_out[t - norm_start_row] = plain_rmsnorm(res_new[t], norm_w, eps).
void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream);

// Block Q/K per-head plain RMSNorm + NeoX 1D RoPE (theta=1e7) at positions `*frontier_dev + t`
// and V split from fused `qkv` BF16 [B][2560] -> q [B][16][128], k [B][2][128], v [B][2][128].
void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream);

// Split-K causal sliding-window GQA attention for B=8 block queries against context KV ring
// `[max(0, p_q - (S - 1)), F)` plus block KV `[F, p_q]` (causal when `is_causal == true`,
// bidirectional within block when `is_causal == false`).
void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream);

// Scores up to kDflashMaxSupplement (512) out-of-draft-vocab token rows from full FP8 lm_head
// against BF16 x [rows][2048] -> FP32 supp_logits [rows][kDflashMaxSupplement].
// Reads `*supp_count_dev` on device (CUDA-graph capturable; exits immediately when 0).
void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream);

// BF16 validation-mode counterpart to dflash_score_supplement_fp8.
void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream);

// Exact 2-stage top-16 extraction over FP32 `logits` [rows][vocab] (descending, lower id wins ties).
// If `id_map != nullptr`, remaps output ids via `id_map[v]`.
// If `supp_logits != nullptr`, also merges the `*supp_count_dev` supplement candidates
// `(supp_logits[row][j], supp_ids[j])` into the exact global-ID top-16.
void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream,
                   const float* supp_logits = nullptr, const std::int32_t* supp_ids = nullptr,
                   const std::int32_t* supp_count_dev = nullptr);

// Lazy sequential DFlash2 candidate-selector walk (1 CTA, 256 threads, rank=256, top_k=16):
//   - Greedy (`config->temperature <= 0`): argmax per slot, `dists_out[i].n = 0`.
//   - Sampled (`config->temperature > 0`): softmax(score / temperature), draws with counter RNG,
//     and populates `dists_out[i]` (`n = 16`, sorted/exact ids & probs) for exact target verification.
void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream);

}  // namespace qwengine::kernels
