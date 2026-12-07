#pragma once

// Fixed dimensions of the Qwen4-35B-A3B (qwen4_moe) text model. qwengine runs
// this architecture natively on RTX 5090 (sm_120a) with 100% GPU-resident NVFP4
// routed experts, FP8-row dense weights, and RAM-resident FP8 PLE n-gram tables.
#include <cstdint>

namespace qwengine::dims {

inline constexpr int32_t kHidden = 2048;
inline constexpr int32_t kStreams = 4;
inline constexpr int32_t kStreamHidden = kStreams * kHidden;  // 8192
inline constexpr int32_t kLayers = 40;
inline constexpr int32_t kVocab = 248320;
inline constexpr float kRmsEps = 1e-6f;

// Layer i is sparse attention (QSA) when (i + 1) % 4 == 0; the other 30 are GDN.
inline constexpr int32_t kAttentionInterval = 4;
inline constexpr int32_t kQsaLayers = 10;
inline constexpr int32_t kGdnLayers = 30;
constexpr bool is_qsa_layer(int32_t layer) { return (layer + 1) % kAttentionInterval == 0; }
// Dense index of a layer among its own kind (GDN 0..29, QSA 0..9).
constexpr int32_t qsa_index(int32_t layer) { return layer / kAttentionInterval; }
constexpr int32_t gdn_index(int32_t layer) { return layer - layer / kAttentionInterval; }

// Gated residual (hyper-connection) mixing.
inline constexpr int32_t kGrLowRank = 256;
inline constexpr int32_t kGrLowRankPadded = 256;

// Gated DeltaNet.
inline constexpr int32_t kGdnQkHeads = 16;
inline constexpr int32_t kGdnValueHeads = 32;
inline constexpr int32_t kGdnHeadDim = 128;
inline constexpr int32_t kGdnKeyDim = kGdnQkHeads * kGdnHeadDim;        // 2048
inline constexpr int32_t kGdnValueDim = kGdnValueHeads * kGdnHeadDim;   // 4096
inline constexpr int32_t kGdnConvChannels = 2 * kGdnKeyDim + kGdnValueDim;  // 8192
inline constexpr int32_t kGdnConvWidth = 4;
inline constexpr int32_t kGdnQkvzRows = kGdnConvChannels + kGdnValueDim;  // 12288

// Sparse attention (QSA).
inline constexpr int32_t kQsaHeads = 16;
inline constexpr int32_t kQsaKvHeads = 2;
inline constexpr int32_t kQsaHeadDim = 256;
inline constexpr int32_t kQsaRotaryDim = 64;
inline constexpr float kRopeTheta = 1e7f;
inline constexpr int32_t kQsaQProjRows = kQsaHeads * kQsaHeadDim * 2;   // 8192 (query|gate per head)
inline constexpr int32_t kQsaQkvRows = kQsaQProjRows + 2 * kQsaKvHeads * kQsaHeadDim;  // 9216
inline constexpr int32_t kQsaAttnOut = kQsaHeads * kQsaHeadDim;         // 4096
inline constexpr int32_t kIndexerHeads = 4;
inline constexpr int32_t kIndexerHeadDim = 128;
inline constexpr int32_t kIndexerRows = (kIndexerHeads + 1) * kIndexerHeadDim;  // 640
inline constexpr int32_t kIndexerBlock = 4;         // compress ratio
inline constexpr int32_t kIndexerTopBlocks = 512;   // budget 2048 / 4
inline constexpr int32_t kIndexerRawRing = 16;
// A query attends at most 512 selected blocks plus a tail of up to 3 tokens.
inline constexpr int32_t kQsaMaxKeys = kIndexerTopBlocks * kIndexerBlock + kIndexerBlock - 1;  // 2051

// Mixture of experts.
inline constexpr int32_t kExperts = 256;
inline constexpr int32_t kTopK = 8;
inline constexpr int32_t kExpertInter = 512;
inline constexpr int32_t kSharedInter = 512;
inline constexpr int32_t kRouterRows = kExperts + 1;  // router | shared-expert gate

// Per-layer n-gram embedding (PLE), applied before layer 1's attention GR.
// In RadixArk/Qwen4-35B-A3B-NVFP4, the n-gram table is FP8 E4M3: 16 heads x 128 dims = 2048 B/token.
inline constexpr int32_t kPleLayer = 1;
inline constexpr int32_t kPleHeads = 16;
inline constexpr int32_t kPleHeadDim = 128;
inline constexpr int32_t kPleRowBytes = kPleHeadDim;  // 128 bytes FP8 E4M3 per head
inline constexpr int32_t kPleConvTaps = 4;
inline constexpr int32_t kPleConvDilation = 3;
inline constexpr int32_t kPleConvState = (kPleConvTaps - 1) * kPleConvDilation;  // 9
inline constexpr int32_t kEosToken = 248044;

// Decode/verify step widths captured as CUDA graphs (anchor + up to 7 drafts = 8 tokens).
inline constexpr int32_t kMaxStepTokens = 8;
inline constexpr int32_t kMaxGraphWidth = 8;

}  // namespace qwengine::dims
