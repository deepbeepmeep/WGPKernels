# WGPKernels

Precise and fast GPU kernels for [WanGP](https://github.com/deepbeepmeep/Wan2GP), usable from any PyTorch program.

Version 1 provides **INT8 weight linears** for Quanto INT8 and ConvRot checkpoints: `Y = X @ (W * scales).T + bias`, where `W` is the
checkpoint's INT8 matrix (never dequantized or copied) and `scales` its per-channel FP32 scales. Unlike classic W8A8 kernels, which give
every token a single activation scale (one large activation value then erases the small ones of its row), WGPKernels keep activations
at full precision for short inputs and use one scale per block of 128 values for long inputs.

The kernels are built ahead of time into a C library loaded with `ctypes`: no Python extension, no dependency on a Python, PyTorch or
CUDA toolkit version at run time. PyTorch supplies the tensors and the current stream.

## Precision paths

| Path | Used for | Precision |
|---|---|---|
| `lines` | 1-4 tokens | full precision activations, CUDA-core GEMV, one warp per output channel |
| `small` | up to 32 tokens | full precision activations, tensor cores on INT8 weights converted exactly to BF16/FP16 |
| `exact` | any length | INT8 tensor cores on an exact split of every activation (`x = scale * (hi + lo / 254)`), twice the tensor work |
| `block` | long inputs | one INT8 pass, one FP32 scale per token and 128-element block: an outlier only coarsens its own block |
| `row` | on request only | classic W8A8 (one scale per token) |

`linear()` uses the fastest full-precision path while it costs at most 10% more than `block`, else `block`. The choice depends on the
GPU, so it is timed once per GPU, layer shape and token-count bucket, and cached in `~/.triton/autotune/wgpkernels_int8.json`.
`precise=True` keeps a full-precision path at every length, for layers whose activations need it (for example language models with
massive activations).

Group-quantized INT8 checkpoints, with one FP32 scale per output channel and 128-element block of K (`scale` of shape `(N, K / 128)`, for
example Hunyuan's group-128 INT8 DiT), run the `exact` and `block` paths: each block's exact INT32 sums are scaled by their weight scale
(and activation block scale) into FP32 accumulators. `linear()` takes such scales directly; the few-token paths need per-channel scales.

4-bit weights (W4A8) are passed as `W4Weight(packed, codes, codebook)`: `packed` (N, K / 2) holds 4-bit indices into 16 levels (the even input in the
low nibble), `codes` (N, K / 16) one E4M3 scale code per output channel and 16 inputs, `codebook` the 16 FP32 levels (`None`: the integers -8 to 7).
Each weight is the INT8 value `rint(codebook[index] * scale)` clamped to [-127, 127], multiplied by the per-channel FP32 `scales` as INT8 weights
are. For block prefills of 1536 or more rows and matrices up to 192 MiB when decoded, the CUDA backend expands a matrix once
for the activation chunks in that call. Short, wider and exact projections decode tiles in the GEMM. Both use the same rounding
and per-channel scaling. The checkpoint remains packed and there is no persistent expanded cache.
`expand_w4_experts` decodes a routed batch in the caller's order with its channel scales. All CUDA builds of the INT8 library include
these operations. With an earlier W4-capable CUDA binary the optional `python -m wgpkernels.build --library w4` companion supplies
them alongside the updated Python module. Without the extension dense layers keep using the packed GEMM and the expert helper returns
`None` for the caller's fallback. W4 weights run the `block` and `exact` paths (K a multiple of 64; no few-token path, segmented GEMM or row offsets);
`W4Weight.rows(start, stop)` gives a range of output channels, and `w4_supported()` tells whether the loaded library takes them.

WanGP passes its `--verbose` level to WGPKernels at startup. At level 2 or higher, each new autotuning search
prints a start message and its selected configuration. Levels 0 and 1 tune silently. In standalone Python,
set `wgpkernels.verbose_level = 2` after `import wgpkernels` to enable these messages. The default is 1.
Cache hits are silent at every level and survive restarts. INT8 path selection uses exact token counts through 16, groups of 8 through 128, then groups of 64 through
4096. GEMM tile selection uses groups of 64 through 4096, then buckets of 8192 and 16384; larger inputs reuse the 16384 bucket. Layer
widths remain distinct, and path choices also distinguish ConvRot groups, fused input operations and `precise=True`. In ordinary mode,
inputs above 4096 tokens use `block` directly. The first input in a bucket supplies the measurements reused for that bucket.

Fusions, available on every path and computed in FP32 with a single final rounding:
- input operation applied while the activation is quantized: `act="rms_norm"` (optional weight), `act="swiglu"` (rows `[gate | value]`) or `act="gelu"` (tanh approximation);
- residual epilogue: `Y = residual + residual_scale * (X @ W.T + bias)`, optionally written in place of the residual;
- `prepare()` quantizes an activation once for several weights or row ranges (`linear_prepared()`).

Measured on an RTX 5090 (whole linears, activation quantization included): `block` is about 1.65x faster than Triton INT8 kernels
with per-block activation scales at similar precision, and about 25% slower than per-token (W8A8) kernels on large matrix products,
with 3-5x less error when activations contain outlier channels. `exact` stays within 0.2% relative error where per-token kernels
reach 7-13%.

## Requirements

- NVIDIA GPU with compute capability 7.5 or newer with Tensor Cores for the INT4, INT8 and FP8 kernels (RTX 20XX, Quadro RTX, T4, then RTX 30XX, 40XX, 50XX, A100,
  H100, B200 and later; GTX 16XX, without tensor cores, is untested), 8.0 or newer for the activation / convolution kernels, Windows or Linux
  x86_64.
- LM decoding kernels: `lmparts` on RTX 50XX, RTX 40XX and, in the CUDA 13 builds, RTX Spark (compute capability 12.1); its routed NVFP4 experts
  on RTX 50XX and RTX Spark only. `fp8rows` on RTX 50XX and RTX Spark,
  `moe` from compute capability 8.9 (RTX 40XX, RTX 50XX).
- PyTorch with CUDA, Python 3.10 or newer.
- Driver: R570 or newer for the CUDA 12.8 builds (`+cu128`), R580 or newer for the CUDA 13 builds (`+cu130`).
- Linux: glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9 or later).

Source builds include every base target supported by the selected CUDA toolkit (SM75+ for the INT4, INT8 and FP8 libraries, SM80+ for the
activation / convolution library), plus PTX for its newest target. On Turing (SM75) the INT8 kernels use synchronous copies and m8n8k16
MMAs.
Validation was performed on an RTX 5090; on other GPUs, run `selftest()` (WanGP does it before selecting the INT8 kernels).

**AMD (experimental)**: a HIP build for RDNA4 (`gfx1200`, `gfx1201`) on Windows and Linux with PyTorch 2.13.0 / ROCm 10.0. The INT8 GEMM
uses rocWMMA (row, `exact` and `block` modes as whole tiles, without the split-K schedule; W4 weights decoded as the tiles are stored); the few-token
paths use GEMV with FP32 accumulation; the FP8 GEMM uses rocWMMA's gfx12 FP8 WMMA. Both wheels pass installation and library-loading checks. AMD kernel execution,
numerical precision, speed, memory usage and graph replay remain unvalidated, so `selftest()` decides whether the kernels can be used.

## Installation

Choose the wheel for your platform and PyTorch build. Version 1.10.0 adds QTIP experts and new INT4 and W4A8 paths on CUDA. CUDA 13 also supports fast single-term NVFP4 experts.
The CUDA 12.8 and ROCm 10 wheels retain their supported kernel families. If you have the separate INT4 preview installed, run
`python -m pip uninstall wgpkernels-int4-preview` before installing the new wheel to avoid overlapping files.

```bash
# Windows, PyTorch with CUDA 13 (e.g. PyTorch 2.10)
pip install https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.10.0/wgpkernels-1.10.0%2Bcu130-py3-none-win_amd64.whl
# Windows, PyTorch with CUDA 12.8 (e.g. PyTorch 2.7.1; no nvfp4 library)
pip install https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.10.0/wgpkernels-1.10.0%2Bcu128-py3-none-win_amd64.whl
# Linux, PyTorch with CUDA 13
pip install https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.10.0/wgpkernels-1.10.0%2Bcu130-py3-none-linux_x86_64.whl
# Linux, PyTorch with CUDA 12.8 (no nvfp4 library)
pip install https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.10.0/wgpkernels-1.10.0%2Bcu128-py3-none-linux_x86_64.whl
# Windows, AMD RDNA4 with PyTorch 2.13.0 / ROCm 10.0 (experimental)
pip install --no-deps https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.10.0/wgpkernels-1.10.0%2Brocm100-py3-none-win_amd64.whl
# Linux, AMD RDNA4 with PyTorch 2.13.0 / ROCm 10.0 (experimental)
pip install --no-deps https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.10.0/wgpkernels-1.10.0%2Brocm100-py3-none-linux_x86_64.whl
```

## Usage

```python
import torch
from wgpkernels import int8 as wq

wq.load_library()          # the library bundled with the package
assert wq.selftest() is None

x = torch.randn(4096, 5120, dtype=torch.bfloat16, device="cuda")
weight = torch.randint(-127, 128, (3072, 5120), dtype=torch.int8, device="cuda")  # INT8 (N, K)
scale = torch.rand(3072, device="cuda") / 127                                      # FP32 per output channel
norm_weight = torch.ones(5120, dtype=torch.bfloat16, device="cuda")

y = wq.linear(x, weight, scale)                       # automatic path
y = wq.linear(x, weight, scale, precise=True)         # full precision at every length
y = wq.linear(x, weight, scale, act="rms_norm", act_weight=norm_weight, eps=1e-6)  # fused RMSNorm
y = wq.linear(x, weight, scale, group=256)            # ConvRot checkpoint (rotation group 16, 64 or 256)

prepared = wq.prepare(x, path=wq.choose_path(x, weight, scale))   # one quantization for several projections
q = wq.linear_prepared(prepared, weight, scale)

w4 = wq.W4Weight(packed, codes, codebook)             # 4-bit weights: packed int8 (N, K / 2), codes (N, K / 16), 16 FP32 levels
y = wq.linear(x, w4, scale, group=256)                # 'block' or 'exact' path
```

Activations are 2-D BF16 or FP16 tensors with contiguous rows aligned on 16 bytes; K must be a multiple of 16. Calls are compatible with
CUDA graph capture once a shape has run eagerly (its tuning is then cached); during capture or `torch.compile` tracing, fixed
thresholds replace the timing.

The GEMMs of a device share their split-K counters. To run INT8 or FP8 GEMMs at the same time on several streams (concurrent branches
of a CUDA graph, for example), give each extra stream its own first, outside capture: `wq.prepare_stream(stream)`.

Inside CUDA graph loops (one captured body replayed for each chunk of rows), the library's `wq8_quantize_at`, `wq8_quantize_blocks_at`
and `wq8_gemm_at` entry points read their input rows and write their output rows (and the residual's) at `first + counter * step`, the
counter being an int64 on the GPU that the loop advances: one captured chunk serves every chunk of a long input. A residual scale may
change by span of rows (a gate per frame). `wq.linear_prepared_segments()` computes 2 to 4 linears of one prepared input in one GEMM
(the q / k / v projections of a range of heads): the input is read once for all of them (CUDA; `wq.segments_supported()`).

On GPUs of compute capability 9.0 or later (RTX 50XX among them), the few-token kernels (`small` path, ConvRot rotation) launch as
programmatic dependents of the stream's previous kernel: they load their first weights while it finishes and wait for it before reading
its output or writing anything. Results are unchanged; chains of small linears (the decoding passes of a language model) lose the idle
time between launches. The environment variable `WGP_LLM_DISABLE=pdl`, set before the first call, turns these launches back into
ordinary ones.

## Signed W4A4 linears

The CUDA wheels include `wgpkernels.int4`. For a source build, run `python -m wgpkernels.build --library int4`.
Turing, Ampere and Ada use signed INT4 Tensor Core instructions. On SM90 and newer GPUs, including Blackwell,
the kernel expands packed values in registers and uses INT8 Tensor Core instructions. Inputs stay packed in memory.

```python
from wgpkernels.int4 import ScaledInt4

kernel = ScaledInt4()
# W[N,K], X[M,K] and optional bias[N] are contiguous CUDA BF16 tensors.
# K must be divisible by 64 and N by 8. Pack weights once, outside inference.
weight = kernel.pack(W, rotate=True, fit=True, clip=0.86)
activation = kernel.pack(X, rotate=True, clip=0.90)
Y = kernel.mm(activation, weight, bias)
```

Each row stores two signed values per byte, low nibble first, with one FP16 scale per 64 columns. Products
accumulate in FP32 across groups and round once to BF16. Both operands must use the same rotation setting.
WanGP's W4A4 ConvRot path rotates each group with a signed Hadamard transform and fits the weight scales once.
The activation scales are computed for each input. The clipping fractions above are examples. Validate them
on representative inputs. Pack from the original weights because W4A8 and NVFP4 use different encodings.

For signed INT4 checkpoints, `pack_activation(X, rotation=64, terms=1)` and
`pack_activation(X, rotation=256, terms=1)` use the signed H64 and regular H256 transforms respectively.
Choose the transform that matches the weight layout. With `terms=2`, the result also holds the quantized
residual. Multiply both terms by the same weights and add the bias once. On SM90 and newer,
`pack_a8(X, rotation=64)` or `pack_a8(X, rotation=256)` provides INT8 activations with a scale per 64 values.
The weights stay in signed INT4 storage. This path is separate from the 16-entry W4A8 codebook format.

## FP8 block-scaled linears

`wgpkernels.fp8` runs FP8 (E4M3) checkpoints whose weights carry FP32 scales per 128 x 128 block (DeepGEMM's `per_block_cast_to_fp8`),
per output channel and 128-element block of K, per output channel or per tensor, with the semantics of DeepGEMM's FP8 GEMM and CUTLASS's
`GemmBlockwise`: each 128-element block of K
is accumulated from zero in FP32, then scaled by its activation and weight scales into FP32 accumulators. Activations are quantized to
E4M3 with one scale per token and 128-element block (`amax / 448`, as DeepGEMM's `per_token_cast_to_fp8`), or optionally one scale per
128 x 128 tile (the activation scaling of Hunyuan's sm89 CUTLASS path).

- RTX 40/50 (SM89, SM120): E4M3 tensor cores (on H100 and datacenter Blackwell, ptxas runs the same instruction on FP16 tensor cores).
  RTX 30, A100 (SM80-88) and Turing (SM75): E4M3 decoded exactly to FP16 in registers (FP16 tensor cores, FP32 accumulation). AMD RDNA4
  (experimental, kernel execution unvalidated): rocWMMA's gfx12 FP8 WMMA.
- Persistent tiles with stream-K; the results are deterministic. Bias and residual epilogue as for the INT8 kernels.
- These are approximate kernels: FP8 activations give about 2.5e-2 relative error per layer (about 1e-2 when activations have outlier
  channels), against about 2.5e-3 for FP8 weights with BF16 activations.
- `linear(..., precise=True)` keeps the activations 16-bit (W8A16): the E4M3 weights are decoded exactly to FP16 in registers and multiplied
  with FP16 activations on the FP16 tensor cores (FP32 accumulation) on every NVIDIA architecture, BF16 activations first written as FP16
  with one power-of-two scale per row and 128-element block (`prepare_a16()`, exact for values within 2^28 of their block's maximum).
  No copy of the weights, no quantization of the activations: about 0.7x the error of the dequantization (whose weights are rounded to
  the compute dtype), at about 1.15x the time of the E4M3 kernels on Turing. `a16_supported()` tells whether the loaded library has it.
- RTX 4090, 8k-36k tokens at hidden size 4096 / MLP 12288: 296-312 TFLOPS for the GEMM, 1.60-1.76x the speed of a cuBLAS BF16 matmul
  including the activation quantization.

```python
from wgpkernels import fp8

fp8.load_library()
assert fp8.selftest() is None
y = fp8.linear(x, fp8_weight, fp8_scale)           # E4M3 (N, K) weight, FP32 (ceil(N / 128), ceil(K / 128)) scales
q, sa = fp8.quantize_blocks(x)                     # or quantize once for several weights...
y = fp8.gemm(q, sa, fp8_weight, fp8_scale, bias)   # ...and run the GEMM on the E4M3 activations
```

## Block-sparse attention (VSA)

`wgpkernels.attn` runs WanGP's video sparse attention (VSA): every 64-token query tile attends only the key tiles of its index list,
with INT8 Q / K (one scale per head and 64-row block) and partial key tiles masked by their real row count. It is derived from
SpargeAttn / SageAttention 2 (Apache 2.0, vendored in `wgpkernels/attn/sparge` with its license): FP8 P·V with per-channel V scales on
SM89+ and FP16 P·V on SM80-88. CUDA only (SM80+); WanGP uses its Triton path elsewhere.

```python
from wgpkernels import attn

attn.load_library()
kind = attn.kernel_kind(device)   # "fp8", "fp16" or None
attn.vsa_attention(q_int8, k_int8, v, out, lut, count, valid, q_scale, k_scale, v_scale, sm_scale)
```

## QTIP routed experts

`wgpkernels.qtip` decodes QTIP 2-bit and 1.5-bit expert batches from their checkpoint codebooks and MMGP address tables.
`expand` returns the decoded BF16 weights or packs signed INT8 and a scale per output channel. For SwiGLU7 experts of
width 512 and intermediate width 2048, `prepare` rotates and packs the input once per token. The first `project`
fuses both gate and up, SwiGLU7, H256 and INT8 packing per 256 features. The second applies each activation scale after
256 signed INT8 products and scatters BF16 results to the original token slots. Routing, chunk size and FP32 weighting
remain with the caller. The BF16 decode path retains the checkpoint precision. INT8 introduces a further rounding.
The library accepts device-resident 64-row tile plans and runs on the caller's CUDA stream (SM75 and newer).

## Routed experts (GGUF MoE)

`wgpkernels.experts` computes the routed experts (SwiGLU) of a pass of many tokens on INT8 tensor cores, reading GGUF weights in place
(gate/up IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0; down IQ4_NL, Q2_0): activations and the SwiGLU's output become INT8 per 32 values. CUDA SM80+,
with ideas of Strata (MIT License, https://github.com/Niko1221/Strata).
`forward_window` does the same for a decoding window of 1 to 8 tokens inside CUDA graphs: routing and copies are read on the GPU at each replay, activations
take two INT8 per value. The i-quant codebooks come from ggml (MIT License).

## LM decoding kernels

These libraries serve the decoding passes of language models, where one to sixteen rows (a new token, or a token and the drafts being
verified) go through every weight of the model at each step. WanGP's LM engine uses them; they are callable from any PyTorch program.
All of them launch on PyTorch's current stream, allocate nothing beyond their outputs, read nothing back on the host and can be recorded
in CUDA graphs. CUDA only.

### `wgpkernels.lmparts`: decoding parts of Qwen4-35B-A3B

The decoding and verification kernels of [qwengine](https://github.com/satellitedown/qwengine) (Apache License 2.0; sources, license
and notice in `wgpkernels/lmparts/qwengine`), compiled behind a C interface of their own (`lm_parts.cu`):

- row-scaled FP8 linears (`linear_fp8`: E4M3 codes with a BF16 scale per output row, BF16 activations, the weights widened onto the
  16-bit tensor cores, FP32 accumulation) and BF16 linears (`linear_bf16`), each with a fused epilogue (store, SwiGLU, gated write into
  residual streams, ...), for a closed registry of shapes: `registered(n, k, epilogue)`;
- the read side of hyper-connections (`gr_norm_down`, `gr_norm`), Gated DeltaNet layers (`gdn_*`: decoding pass, verification with
  fold, prompt pass), the DFlash2 drafter (`dflash_*`) and draft heads (`draft_head`);
- token selection on the GPU for any vocabulary of 257 to 248,320 tokens: `sample` (top-k up to 20, top-p, min-p, temperature,
  counter-based draws keyed by a seed and the position), `argmax`, and `speculative_accept` (acceptance of a block of drafts by
  speculative sampling, which leaves the distribution of the emitted tokens unchanged);
- the experts' routing (`moe_route`) and the routed NVFP4 experts (`moe_up`, `moe_down_combine`);
- `linear_fp8_a8`: the FP8 projections on E4M3 activations (FP8 x FP8 tensor cores), for passes of many rows; never chosen by
  `linear_fp8` (1 to 4 % of error per projection).

One library holds an image for RTX 50XX (compute capability 12.0), one for RTX 40XX (8.9) and, in the CUDA 13 builds, one for RTX Spark
(12.1: the RTX 50XX code built for that architecture; CUDA 12.8 cannot target it). `capabilities(device)` returns what a device runs, a mask
of `LINEAR`, `GR`, `GDN`, `DFLASH`, `HEAD`, `MOE`, `A8` and `ROUTE`: all of them on RTX 50XX and RTX Spark; all but `MOE` (the routed NVFP4
experts need FP4 tensor cores) on RTX 40XX; 0 on every other GPU. On RTX 40XX the launches are ordinary ones (dependent
launches need compute capability 9.0) and the FP8 x FP8 products of `linear_fp8_a8` are summed by blocks of 32 from zero, then in FP32
(the accumulator of the FP8 tensor cores keeps 22 bits there). The RTX 40XX code was validated as its PTX compiled for an RTX 50XX,
where its results equal those of the RTX 50XX image bit for bit (`linear_fp8_a8` aside, whose sums are ordered differently); it has not
been run on an RTX 40XX yet.

```python
from wgpkernels import lmparts

if lmparts.capabilities(device) & lmparts.LINEAR and lmparts.registered(n, k, lmparts.STORE_BF16):
    out = torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=device)
    lmparts.linear_fp8(x, codes, scales, lmparts.STORE_BF16, out)   # x BF16 [rows, k], codes E4M3 bytes [n, k], scales BF16 [n]
if lmparts.capabilities(device) & lmparts.HEAD:
    config = lmparts.sampling_config(temperature=0.7, top_k=20, top_p=0.95, min_p=0.0, seed=1234, device=device)
    tokens = lmparts.sample(logits, config, positions, lmparts.PURPOSE_DECODE, torch.empty(rows, dtype=torch.int32, device=device),
                            lmparts.sampling_workspace(rows, device))   # logits float32 [rows, vocabulary]
```

### `wgpkernels.fp8rows`: row-scaled FP8 linears of any size

`fp8rows.rows(x, codes, scale)` computes `y[t][n] = scale[n] * sum_k e4m3(codes[n][k]) * x[t][k]` for 1 to 16 rows of BF16 or FP32
activations and a weight of any number of rows whose width is a multiple of 256 (no registry of shapes): FP32 products and sums in one
fixed order per token, the weight read once for all the rows. A row of a window gives the bits of that row computed alone, so that
verifying drafts does not change what a model would have decoded without them. RTX 50XX (compute capability 12.0 or later): the caller
checks the device. It follows the structure of qwengine's row-scaled FP8 kernels (Apache License 2.0), with the sizes as launch
arguments.

```python
from wgpkernels import fp8rows

if fp8rows.available() and fp8rows.supported(x, codes, scale):
    y = fp8rows.rows(x, codes, scale)   # x [tokens, k], codes E4M3 or uint8 [n, k], scale [n] -> [tokens, n]
```

### `wgpkernels.moe`: NVFP4 routed experts

The routed experts (SwiGLU) of a decoding pass or verification window for NVFP4 checkpoints (E2M1 codes, an E4M3 scale per 16 values, a
float32 factor per matrix), on the tensor cores: each distinct expert of a window is read once for every token routed to it, and a row's
float32 result depends only on its own token. The experts are read in place through a table of addresses (`[experts, 6]`: gate | up codes
with interleaved rows, down codes, their block scales, the two factors; zeros for an expert without a GPU copy). The library holds
kernels for the expert sizes of `moe.shapes()` (hidden 2048, intermediate 512, top 8: Qwen4-35B-A3B); `moe.supported(hidden,
intermediate, topk)` tells whether a size is among them. Compute capability 8.9 or later (RTX 40XX, RTX 50XX); the codes are converted by
the FP4 instructions of RTX 50XX where they exist and by an exact table elsewhere. A port of qwengine's NVFP4 expert kernels (Apache
License 2.0).

```python
from wgpkernels import moe

if moe.supported(2048, 512, 8):
    y = moe.nvfp4_moe(x, ids, probabilities, pointers, 512)   # x float32 [tokens, 2048], ids / probabilities [tokens, 8] -> float32 [tokens, 2048]
```

## NVFP4 linears and experts (`wgpkernels.nvfp4`)

WanGP's NVFP4 operators come from LightX2V's `lightx2v_kernel` 0.0.4 (Apache License 2.0, notices in `wgpkernels/nvfp4/lightx2v`).
They use the C interface of the other libraries and preserve the original arithmetic.

- `scaled_nvfp4_quant(x, global_scale)` and `scaled_nvfp4_quant_v2(x, input_scale, hi_first, inverse_scale)`: E2M1 codes and E4M3 block scales of 16
  values in the tiled layout of the block-scaled GEMM (the second version writes either nibble order and its scale padding);
- `nvfp4_mm(out, a, b, scales_a, scales_b, alpha, bias=None)` and `cutlass_scaled_nvfp4_mm(...)`: cuBLASLt's block-scaled FP4 matmul, its plan prepared
  once per problem, FP16 or BF16 output. It calls the cuBLASLt library PyTorch has loaded;
- `routed_prefill(...)` / `inkling2_prefill(...)` / `quantize_rows(...)`: routed NVFP4 / MXFP8 experts of prompt passes on block-scaled tensor cores.
  The two projections share BF16 scratch and the quantizers reuse one buffer. Large NVFP4 passes compute the down projection in
  column groups and sum each group in the original slot order before reusing its storage.
- `nvfp4_relu2_decode(...)` handles the single-token squared-ReLU experts of Nemotron Image.

The optional `wgpkernels.nvfp4.two_term` entry points use a second NVFP4 term for the signed activation residual.
`quantize(x)` packs both terms for contiguous BF16 input rows of width divisible by 256, with unit input scale and high nibble first.
`linear(out, packed, weight, scales, alpha, bias=None)` accumulates both products into one BF16 output and applies bias once.
`swiglu7_prefill(x, ids, probs, table)` takes tiled 512 → 2048 → 512 experts with separate gate and up halves,
and applies routing probabilities after the down projection. Use `two_term.supported(device_index)` to check availability.
For streamed experts, `swiglu7_pass(x, ids, probs, table, max_rows)` returns a pass for one bank or `None` if
the loaded library or scratch budget requires the ordinary prefill path. Call `pass_.run(table)` on the same stream
for each batch, with zero pointer rows for absent experts. This reuses the packed inputs and sorted routing until
the pass is released. Each call updates and returns the same FP32 accumulator. The final addition follows the
per-batch slot reduction, so keep the original batch order. Keep the inputs unchanged for the lifetime of the pass.
Both tiled expert entry points default to `terms=2`. When `two_term.single_supported(device_index)` is true,
pass `terms=1` for one activation term on each projection. This keeps the same tiled weight layout, SwiGLU7
activation and post-down routing. It packs one set of codes and scales and omits the residual matrix products.
The tiled kernels use 64-byte stages with XOR addressing in shared memory and two or three buffers depending on the term count.
Long passes rank pairs in parallel using the pre-existing intermediate scratch. Routing stays stable in token and slot order.

Two producers make NVFP4 activations in one pass with the bits of the passes they replace: `swiglu_quantize(h, input_scale, ...)`, from rows
`[gate | value]` (the activation rounded as WanGP's SwiGLU rounds it, then quantized as `scaled_nvfp4_quant_v2`), and `rms_modulate_quantize(x, eps,
scale, shift, span, input_scale, ...)`, from the weightless RMSNorm of rows times `1 + scale` plus `shift` (rounded as WanGP's Triton norm rounds it).
`wgpkernels.int8.rms_modulate_prepare(...)` is the INT8 counterpart (the `exact`, `block` and `row` paths). The quantizer can also form the GEMM's
alpha times the input scale in the same launch. Compute capability 12.0 / 12.1 (RTX 50XX, RTX Spark) with the CUDA 13 builds; CUDA only.

```python
from wgpkernels import nvfp4

if nvfp4.supported(x.device):
    q, scales = nvfp4.scaled_nvfp4_quant_v2(x, input_scale, hi_first=True, inverse_scale=True)
    y = nvfp4.nvfp4_mm(torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=x.device), q, weight_codes, scales, weight_scales, alpha)
```

## Building from source

### Activation and convolution library

`wgpkernels.ops` supplies independent CUDA implementations of AdaLN (LayerNorm
followed by scale and shift), channel PixelNorm followed by SiLU, and valid
stride-one Conv3D. It does not depend on Comfy Kitchen or Triton. Build it with
`python -m wgpkernels.build --library ops`; the INT8 library is built separately.

```python
from wgpkernels import ops
ops.load_library()
with torch.inference_mode():
    y = ops.adaln(x, scale, shift, eps=1e-6)
    # Five-dimensional B,C,T,H,W activations:
    y = ops.pixel_norm_silu(video, eps=1e-6)
    y = ops.conv3d(padded_video, weight, bias)
```

The operations accept FP16/BF16 CUDA tensors, use the current stream and support
CUDA graph capture after library loading. AdaLN accepts contiguous 2-D/3-D rows
and broadcast modulation with contiguous channels. PixelNorm accepts strided
inputs and returns channels-last-3d. Conv3D requires channel counts divisible by
32; it converts inputs/weights to channels-last when needed, uses implicit GEMM
without an im2col buffer, and returns channels-last-3d. No weights or activations
are cached. Callers own padding, temporal history and module hooks.

The configurable ops library (`wgp_ops_v2.dll` / `libwgp_ops_v2.so`) tunes native
CUDA configurations on first eager use, like the INT8 kernels. It compares
AdaLN block sizes, PixelNorm channel/thread groupings and Conv3D tiles without
changing providers. Measurements reuse the required output buffer; inputs and
weights remain read-only. Winners and timing metadata are saved in
`~/.triton/autotune/wgpkernels_ops.json` by GPU, dtype, geometry and layout.
`WGPKERNELS_OPS_CACHE` can select a different cache file. No GPU tensors, modules
or callbacks are kept in that cache. The cache version changes with the kernels,
candidate configurations or timing method.

Warm up before graph capture. A capture-time cache miss uses the baseline without
tuning or saving that temporary choice; a later eager call can still tune it.
Candidate configurations preserve the original reduction trees and rounding.
For diagnostics, `config=0` forces the original CUDA configuration. An older ops
library remains usable with its fixed configurations.

Statistics and convolution accumulate in FP32. AdaLN and PixelNorm retain their
PyTorch intermediate rounding points; parallel reduction order may differ.
Conv3D rounds its FP32 sum to the activation dtype before adding bias, matching
the established WanGP convolution epilogue. These APIs do not silently select
other providers. WanGP controls availability, precision eligibility and its
independent Triton/PyTorch fallbacks. The ops library uses NVIDIA WMMA and has no
HIP build; the existing INT8 HIP library is unchanged.

### Toolchain

Requirements: CUDA toolkit 12.8 or newer, and MSVC (Windows, found automatically through `vswhere`: the newest Visual Studio 2019-2022,
the versions nvcc accepts) or gcc (Linux).

```bash
python -m wgpkernels.build                       # every toolkit-supported SM75+ target into wgpkernels/int8/
python -m wgpkernels.build --library ops         # SM80+ targets for activation/convolution kernels
python -m wgpkernels.build --library fp8         # SM75+ targets for the FP8 kernels (--hip <ROCm SDK root> for RDNA4)
python -m wgpkernels.build --library attn        # SM80+ targets for the VSA attention kernels (CUDA only)
python -m wgpkernels.build --library qtip        # QTIP decode and routed INT8 matmul, SM75+ (CUDA only)
python -m wgpkernels.build --library experts     # SM80+ targets for the routed experts kernels (CUDA only)
python -m wgpkernels.build --library lmparts --work <folder>  # LM decoding parts: RTX 50 (sm_120a) and RTX 40 (sm_89) images; objects kept in <folder>
python -m wgpkernels.build --library fp8rows     # row-scaled FP8 linears (SM120+)
python -m wgpkernels.build --library moe         # NVFP4 routed experts (SM89+)
python -m wgpkernels.build --library nvfp4       # NVFP4 linears and experts (sm_120a, sm_121a: CUDA 13)
python -m wgpkernels.build --arch 120 --verbose  # one architecture, with register and spill report
python -m wgpkernels.build --hip <ROCm SDK root> # AMD gfx1200 and gfx1201 with ROCm 10's hipcc
pip install -e .                                 # editable install using the library built in place
```

Wheels are platform-tagged (`py3-none-<platform>`); `WGPKERNELS_VARIANT` sets the local version label naming the CUDA toolkit:

```bash
WGPKERNELS_VARIANT=cu130 python -m pip wheel . --no-deps --no-build-isolation -w dist
```

## License

Apache License 2.0, see [LICENSE.txt](LICENSE.txt).

Third-party kernels, each under the Apache License 2.0 with its own notices:
- `wgpkernels/lmparts/qwengine`: kernels of [qwengine](https://github.com/satellitedown/qwengine), with its `LICENSE` and `NOTICE` (which
  lists the projects qwengine derives from and the modifications made for WGPKernels; every modified file carries a notice line).
  `wgpkernels/fp8rows` and `wgpkernels/moe` are written for WGPKernels after qwengine's kernels, as their headers say.
- `wgpkernels/attn/sparge`: SpargeAttn / SageAttention 2, with its `LICENSE`.
- `wgpkernels/nvfp4/lightx2v`: NVFP4 quantizers, GEMM and routed experts of [LightX2V](https://github.com/ModelTC/LightX2V)'s `lightx2v_kernel` (some
  adapted from SGLang / TensorRT-LLM, the experts' MMA wrappers from Strata under the MIT License, as their headers say), with its `LICENSE`.
