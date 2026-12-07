// Modified for qwengine from cinference:src/ops/kernel/speculative_round.cuh @ 383e5db. See NOTICE.
// Modified by DeepBeepMeep for WGPKernels (2026): the row stride of the logits is a parameter (row_stride; 0: the model's vocabulary), for other vocabularies.
// (Also merges cinference:src/ops/launcher/speculative_round.cu.)
//
// Single-request chain verification over FP32 logits [k+1][248320]. Trees, sparse proposals,
// KV compaction and batch > 1 are not part of qwengine.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchor,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_position,
                                                         const std::int32_t* current_extent,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int T = k + 1;
    int extent  = *current_extent;
    extent      = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(threadIdx.x); j < T; j += blockDim.x) {
        verify_ids[j] = j == 0 ? *anchor : (j <= extent ? drafts[j - 1] : *anchor);
        if (positions != nullptr) { positions[j] = *base_position + (j <= extent ? j : extent); }
    }
}

__device__ __forceinline__ void
speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                std::int32_t* length, std::int32_t* anchor,
                                std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                                std::int32_t* accepted, const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { licensed_tokens[i] = drafts[i]; }
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length += produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[licensed_tokens[i]], 1); }
    }
}

// Fast exact descending 32-lane bitonic warp sort and top-20 merge (zero CUB overhead).
__device__ __forceinline__ unsigned long long spec_warp_sort32_desc(unsigned long long v,
                                                                    int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long
spec_warp_merge_top20_from32(unsigned long long top20, unsigned long long in_key, int cap,
                             int lane) {
    const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
    const unsigned int mask         = __ballot_sync(0xffffffffu, in_key > thresh);
    if (mask == 0u) return top20;
    if (mask & 0x00000FFFu) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 20) : 0);
        top20 = spec_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 8) : 0);
        top20 = spec_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20 && lane < 28) ? (lane + 4) : 0);
        top20 = spec_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ unsigned long long spec_warp_merge_top20(unsigned long long top20,
                                                                    unsigned long long cand20,
                                                                    int lane) {
    const unsigned long long lo12 =
        __shfl_sync(0xffffffffu, cand20, (lane >= 20) ? (lane - 20) : 0);
    top20 = spec_warp_sort32_desc((lane < 20) ? top20 : lo12, lane);
    const unsigned long long hi8 =
        __shfl_sync(0xffffffffu, cand20, (lane >= 20 && lane < 28) ? (lane - 8) : 0);
    top20 = spec_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? hi8 : 0ull), lane);
    return top20;
}

// Per (tile, column): threshold-filtered exact warp-bitonic top-`cap` (cap <= 20) over
// penalty-adjusted column logits. Uses <= 64 tiles per column (~8x fewer blocks & zero CUB sort).
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const float* logits, const std::int32_t* drafts, const std::int32_t* current_extent,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    int extent     = *current_extent;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    if (greedy && !penalties) { return; }
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw      = logits[base + v];
            const float adjusted = sampling_adjusted_logit(raw, v, cfg, drafts, col);
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    unsigned long long top20 = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = logits[base + v];
            const float adjusted =
                penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
            key = sampling_sort_key(adjusted, v);
        }
        top20 = spec_warp_merge_top20_from32(top20, key, cap, lane);
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = spec_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

// One CTA per column merges all `num_tiles` (<= 64) tile top-20 lists via warp bitonic sort,
// normalizes the truncated target distribution, and the last column to finish runs sequential
// accept/commit.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t k,
    std::int32_t num_tiles, SamplingWorkspace workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;

    if (greedy && !penalties) {
        if (tid == 0 && col == 0) {
            int a = 0;
            while (a < extent && target_tokens[a] == drafts[a]) { ++a; }
            speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                            licensed_tokens, licensed_count, accepted, cfg);
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
    } else {
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
            const unsigned long long cand =
                (lane < cap)
                    ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                    : 0ull;
            top20 = spec_warp_merge_top20(top20, cand, lane);
        }
        __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
        if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
            for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
                const unsigned long long cand =
                    (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
                merged = spec_warp_merge_top20(merged, cand, lane);
            }
            if (lane < cap) {
                cand_val[lane] = sampling_key_float(merged);
                cand_idx[lane] = sampling_key_index(merged);
            }
        }
        __syncthreads();
    }

    if (greedy) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            const int L        = *length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    // q(d) of the distribution the draft was drawn from; one-hot (q(d) = 1) for a
                    // fixed draft, or when the stored distribution does not hold the draft.
                    const DraftDistribution* q = nullptr;
                    float qd                   = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = q != nullptr
                                ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                         q->n < kDraftSupport ? q->n : kDraftSupport,
                                                         ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                            licensed_count, accepted, cfg);
            *workspace.speculative_finalize_count = 0;
        }
    }
}

void check_drafts(std::int32_t token_domain, std::int32_t k, const char* what) {
    if (k < 1 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, k + 1)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and k in [1, 15]");
    }
}

} // namespace

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: k must be in [1, 31]");
    }
    speculative_prepare_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor, drafts, base_position, current_extent, verify_ids, positions, k);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                               std::int32_t max_drafts) {
    check_drafts(token_domain, max_drafts, "speculative_accept_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
}

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream, const DraftDistribution* draft_dist,
                        const std::int32_t* draft_kind, std::int32_t row_stride) {
    check_drafts(token_domain, k, "speculative_accept");
    row_stride = row_stride > 0 ? row_stride : dims::kVocab;  // (WGPKernels)
    if (token_domain > row_stride) { throw std::invalid_argument("speculative_accept: token_domain beyond the row stride"); }
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, drafts, current_extent, config, token_domain, row_stride, k, num_tiles, scratch);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    speculative_sampling_group_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        target_tokens, drafts, current_extent, length, anchor, licensed_tokens, licensed_count,
        accepted, config, token_domain, k, num_tiles, scratch, draft_dist, draft_kind);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
