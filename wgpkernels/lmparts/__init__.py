# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""The LM decoding parts: the decoding and verification kernels of qwengine (Apache License 2.0, sources under qwengine/src, see qwengine/NOTICE) for
Qwen4-35B-A3B, behind lm_parts.cu. Passes of 1 to 16 rows (any number for linear_fp8, gr_norm and the prompt forms) on PyTorch's current stream: no allocation, no host read, recordable in CUDA graphs and on a
second stream. Weights in the kernels' own layouts (qwengine/src/kernels/linear/linear.h): row-scaled FP8 = E4M3 codes [n, k] with a BF16 scale per row.

    linear_fp8(x, codes, scales, epilogue, out, ...)   a dense projection with its epilogue
    linear_bf16(x, weight, epilogue, out, ...)          the same with a BF16 weight (router, alpha / beta, indexer)
    gr_norm_down(X, norm, inject, codes, scales, Xn, inj, r)   the read side of a hyper-connection: norm of the streams + inject weights + down projection

The kernels launch as programmatic dependents of the stream's previous kernel and read their activations after it completed (ordinary launches on RTX 40, which
has no dependent launch). The shapes are a closed registry (registered()). The library holds the code of RTX 50 (sm_120a: the reference's kernels as they are), of
RTX Spark (sm_121a: the same code, in the CUDA 13 builds) and of RTX 40 (sm_89: everything but the routed NVFP4 experts, lm_arch.h): available(device) and
capabilities(device) say what a device runs."""
import ctypes
import os
from pathlib import Path

import torch

STORE_BF16, STORE_F32, GR_WRITE, SWIGLU, SHARED_SCALE, SILU_QUARTER, GR_MIX = range(7)  # qwengine::kernels::LinearEpilogue
MAX_ROWS = 16
LINEAR, GR, GDN, DFLASH, HEAD, MOE, A8, ROUTE = (1 << bit for bit in range(8))  # capabilities(): the groups of functions a device runs
_lib = None
_failed = False


def default_library_path():
    """The library beside this file, or the file WGPKERNELS_LMPARTS_LIBRARY names (a build under test)."""
    return Path(os.environ.get("WGPKERNELS_LMPARTS_LIBRARY") or Path(__file__).with_name("wgp_lmparts.dll" if os.name == "nt" else "libwgp_lmparts.so"))


def load_library(path=None):
    global _lib
    lib = ctypes.CDLL(str(Path(path or default_library_path()).resolve()))
    if lib.wgl_abi() != 11:
        raise RuntimeError("LM parts library ABI mismatch; rebuild it")
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wgl_last_error.restype = ctypes.c_char_p
    lib.wgl_linear_fp8.argtypes = [p, i, p, p, i, i, i, p, p, p, i, p, p]
    lib.wgl_linear_bf16.argtypes = [p, i, p, i, i, i, p, p, p, i, p, p]
    lib.wgl_capabilities.argtypes = [i, i]
    lib.wgl_linear_fp8_a8_workspace.argtypes, lib.wgl_linear_fp8_a8_workspace.restype = [i, i], ctypes.c_longlong
    lib.wgl_linear_fp8_a8.argtypes = [p, i, p, p, i, i, i, p, p, p, i, p, p, ctypes.c_longlong, p]
    lib.wgl_gr_norm_down.argtypes = [p, i, p, p, p, p, p, p, p, p]
    lib.wgl_gr_norm.argtypes = [p, i, p, p, p, p, p]
    lib.wgl_moe_route.argtypes = [p, i, i, p, p, p]
    lib.wgl_dflash_context.argtypes = [p, p, i, p, p, p, p, i, ctypes.c_float, p, p, p]
    lib.wgl_dflash_block.argtypes = [p, p, p, i, p, p, p, p, i, i, i, ctypes.c_float, p]
    lib.wgl_dflash_topk16.argtypes = [p, i, i, p, p, p, p]
    lib.wgl_linear_fp8_store.argtypes = [p, i, p, p, i, p, p]
    lib.wgl_dflash_select.argtypes = [p] * 9 + [i, p, p, p]
    lib.wgl_moe_up.argtypes = [p, i, p, p, p, i, p]
    lib.wgl_moe_down_combine.argtypes = [p, i, p, p, p, p, p, p, i, p]
    q = ctypes.c_longlong
    lib.wgl_gdn_bytes.argtypes = [p, i, p]
    lib.wgl_gdn_conv.argtypes = [p, p, p, q, i, i, p, p, q, i, i, p, p]
    lib.wgl_gdn_gating.argtypes = [p, p, p, p, p, i, p]
    lib.wgl_gdn_recurrent.argtypes = [p, p, p, p, q, i, i, p, p, q, i, i, p, p]
    lib.wgl_gdn_fold.argtypes = [p, q, i, p, q, p, i, i, p]
    lib.wgl_gdn_out_norm.argtypes = [p, p, i, p, p, i, p]
    lib.wgl_gdn_conv_prefill.argtypes = [p, p, p, p, p, i, p]
    lib.wgl_gdn_prefill_workspace.argtypes, lib.wgl_gdn_prefill_workspace.restype = [i], q
    lib.wgl_gdn_prefill.argtypes = [p, p, p, p, p, p, i, p, q, p]
    lib.wgl_sampling_config.argtypes, lib.wgl_sampling_config.restype = [p, ctypes.c_float, i, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong], None
    lib.wgl_sampling_workspace.argtypes, lib.wgl_sampling_workspace.restype = [i, i], q
    lib.wgl_sample.argtypes = [p, i, i, i, p, p, i, p, p, q, p]
    lib.wgl_argmax.argtypes = [p, i, i, i, p, p]
    lib.wgl_speculative_accept_workspace.argtypes, lib.wgl_speculative_accept_workspace.restype = [i, i], q
    lib.wgl_speculative_accept.argtypes = [p, p, p, p, i, i, i, p, p, p, p, p, p, p, q, p, p, p]
    lib.wgl_draft_head.argtypes = [p, i, p, p, i, p, p]
    _lib = lib
    return lib


def available(device=None):
    """Whether the library is there and, given a device, holds kernels for it (capabilities(device) says which)."""
    global _failed
    if _lib is None and not _failed:
        try:
            load_library()
        except OSError:
            _failed = True
    return _lib is not None and (device is None or capabilities(device) != 0)


def capabilities(device):
    """The groups of functions the library runs on a device, a mask of LINEAR (linear_fp8, linear_bf16, linear_fp8_store, draft_head), GR (gr_norm_down, gr_norm),
    GDN (gdn_*), DFLASH (dflash_*), HEAD (sample, argmax, speculative_accept), MOE (moe_up, moe_down_combine: the routed NVFP4 experts, RTX 50 and RTX Spark only), A8
    (linear_fp8_a8) and ROUTE (moe_route); 0 when it holds no code for the device (RTX 50, RTX Spark in the CUDA 13 builds, and RTX 40)."""
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda" or torch.version.hip is not None or not available():
        return 0
    return _lib.wgl_capabilities(*torch.cuda.get_device_capability(device))


def registered(n, k, epilogue, bf16=False, a8=False):
    """Whether a weight [n, k] has a kernel with this epilogue (a8: on E4M3 activations, linear_fp8_a8)."""
    return bool((_lib.wgl_bf16_registered if bf16 else _lib.wgl_fp8_a8_registered if a8 else _lib.wgl_fp8_registered)(n, k, epilogue))


def _check(status):
    if status:
        raise RuntimeError(f"LM parts kernel refused ({status}): {_lib.wgl_last_error().decode(errors='replace')}")


def _pointer(tensor):
    return None if tensor is None else tensor.data_ptr()


def _stream(tensor):
    return torch.cuda.current_stream(tensor.device).cuda_stream


def linear_fp8(x, codes, scales, epilogue, out, inj=None, gate_logit=None, gate_stride=0, xn=None):
    """out = epilogue(x [tokens, k] BF16 . W^T), W = codes [n, k] (E4M3 bytes) * scales [n] (BF16). out and the other tensors as the epilogue reads them (contiguous, from
    their first element): STORE_BF16 / STORE_F32 out [tokens, n]; GR_WRITE out = the float32 streams [tokens, streams, n] updated in place with inj float32 [tokens, streams];
    SWIGLU out BF16 [tokens, n / 2]; SHARED_SCALE out float32 [tokens, n] with the gate's logit of token t at gate_logit[t * gate_stride]; SILU_QUARTER out BF16 [tokens, n];
    GR_MIX out BF16 [tokens, n / streams] with xn BF16 [tokens, n]."""
    _check(_lib.wgl_linear_fp8(x.data_ptr(), x.shape[0], codes.data_ptr(), scales.data_ptr(), codes.shape[0], codes.shape[1], epilogue, out.data_ptr(), _pointer(inj), _pointer(gate_logit),
                               gate_stride, _pointer(xn), _stream(x)))
    if epilogue == GR_WRITE:
        torch.autograd.graph.increment_version(out)
    return out


def a8_workspace(tokens, k, device):
    """The work area of linear_fp8_a8 for up to `tokens` rows of width k (the rows' E4M3 codes and scales)."""
    return torch.empty(_lib.wgl_linear_fp8_a8_workspace(tokens, k) // 8 + 32, dtype=torch.int64, device=device)


def linear_fp8_a8(x, codes, scales, epilogue, out, workspace, inj=None, gate_logit=None, gate_stride=0, xn=None):
    """linear_fp8 on E4M3 activations: each row of x is quantized to E4M3 codes with a scale of its own (the largest magnitude of the row at 448), then FP8 x FP8 tensor
    cores. Never chosen by linear_fp8 (1 to 4 % of rms error a projection); for passes of many rows. workspace: a8_workspace(rows, k, device)."""
    base = (workspace.data_ptr() + 255) & ~255  # the kernels want 256-byte alignment
    _check(_lib.wgl_linear_fp8_a8(x.data_ptr(), x.shape[0], codes.data_ptr(), scales.data_ptr(), codes.shape[0], codes.shape[1], epilogue, out.data_ptr(), _pointer(inj), _pointer(gate_logit),
                                  gate_stride, _pointer(xn), base, workspace.data_ptr() + workspace.numel() * 8 - base, _stream(x)))
    if epilogue == GR_WRITE:
        torch.autograd.graph.increment_version(out)
    return out


def linear_bf16(x, weight, epilogue, out, inj=None, gate_logit=None, gate_stride=0, xn=None):
    """The same with a BF16 weight [n, k]."""
    _check(_lib.wgl_linear_bf16(x.data_ptr(), x.shape[0], weight.data_ptr(), weight.shape[0], weight.shape[1], epilogue, out.data_ptr(), _pointer(inj), _pointer(gate_logit), gate_stride,
                                _pointer(xn), _stream(x)))
    if epilogue == GR_WRITE:
        torch.autograd.graph.increment_version(out)
    return out


def gr_norm_down(state, norm, inject, codes, scales, normed, inj, low):
    """The read side of a hyper-connection in one launch. state float32 [tokens, streams * hidden]; norm float32 [streams * hidden] (the multipliers themselves);
    inject BF16 [streams, streams * hidden] or None (inj then unused); codes / scales: the down projection [rank, streams * hidden]. Written: normed BF16 [tokens, streams * hidden]
    (the normed streams), inj float32 [tokens, streams] (2 * sigmoid(inject . normed / streams)), low BF16 [tokens, rank] (silu(down . normed / streams))."""
    _check(_lib.wgl_gr_norm_down(state.data_ptr(), state.shape[0], norm.data_ptr(), _pointer(inject), codes.data_ptr(), scales.data_ptr(), normed.data_ptr(), _pointer(inj), low.data_ptr(),
                                 _stream(state)))
    return normed, inj, low


def gr_norm(state, norm, inject, normed, inj):
    """The norm of the streams and the inject weights alone, for any number of rows (a prompt): normed and inj as gr_norm_down writes them; the down projection is then
    linear_fp8 with SILU_QUARTER."""
    _check(_lib.wgl_gr_norm(state.data_ptr(), state.shape[0], norm.data_ptr(), _pointer(inject), normed.data_ptr(), _pointer(inj), _stream(state)))
    return normed, inj


def expert_arrays(gate_up, gate_up_scales, gate_factors, up_factors, down, down_scales, down_factors):
    """The arrays of a layer's routed NVFP4 experts for moe_up / moe_down_combine (each [experts, ...], contiguous, every expert in VRAM): gate | up codes
    [experts, 2 * intermediate, hidden / 2] with the gate and up rows interleaved, their block scales [experts, 2 * intermediate, hidden / 16], a gate factor and an up
    factor per expert (float32), down codes [experts, hidden, intermediate / 2], their block scales, a down factor per expert. Keep the result and the tensors alive."""
    return (ctypes.c_void_p * 7)(*(tensor.data_ptr() for tensor in (gate_up, gate_up_scales, gate_factors, up_factors, down, down_scales, down_factors)))


def moe_route(logits, ids, weights):
    """Top 8 experts of each row of logits float32 [rows, stride] (the experts' logits in the first columns, contiguous): ids int32 [rows, 8], weights float32 [rows, 8]
    (softmax over the experts, renormalized over the 8 kept; ties to the lower id)."""
    _check(_lib.wgl_moe_route(logits.data_ptr(), logits.shape[1], logits.shape[0], ids.data_ptr(), weights.data_ptr(), _stream(logits)))
    return ids, weights


def moe_up(x, ids, experts, act, pdl=True):
    """act BF16 [rows, 8, intermediate] = silu(gate . x) * (up . x) of the routed experts; x BF16 [rows, hidden]; experts: expert_arrays(...)."""
    _check(_lib.wgl_moe_up(x.data_ptr(), x.shape[0], ids.data_ptr(), experts, act.data_ptr(), int(pdl), _stream(x)))
    return act


def moe_down_combine(act, ids, weights, experts, shared, inj, streams, pdl=True):
    """streams float32 [rows, streams * hidden] += inj [rows, streams] * (the weighted sum of the routed experts' down projections of act + shared float32 [rows, hidden]), in place."""
    _check(_lib.wgl_moe_down_combine(act.data_ptr(), act.shape[0], ids.data_ptr(), weights.data_ptr(), experts, shared.data_ptr(), inj.data_ptr(), streams.data_ptr(), int(pdl), _stream(act)))
    torch.autograd.graph.increment_version(streams)
    return streams


def pointers(tensors):
    """An array of the tensors' addresses, for the calls that take several (keep it and the tensors alive while graphs recorded with it exist)."""
    return (ctypes.c_void_p * len(tensors))(*(tensor.data_ptr() for tensor in tensors))


DFLASH_LAYERS, DFLASH_BLOCK = 5, 8  # the drafter the kernels are built for: 5 layers of width 2048, blocks of an anchor and 7 drafts


def dflash_attention_workspace_bytes():
    return _lib.wgl_dflash_attention_workspace_bytes()


def dflash_context(weights, features, context, context_kv, position, count, ring, eps, keys, values):
    """The DFlash2 drafter's context rows of verified target features (BF16 [rows, 5 * hidden]): for each layer the keys (normed, rotated) and values of the rows t < count[0]
    written at positions position[0] + t (position, count: int32 tensors on the device, read by the kernels: a recorded graph serves every count up to rows) into
    keys / values = pointers(a tensor BF16 [ring, key heads * head dim] per layer), the row of position p at p & (ring - 1). weights: pointers(...) in the order of lm_parts.cu.
    context BF16 [rows, hidden] and context_kv BF16 [rows, 2 * key heads * head dim]: scratch."""
    _check(_lib.wgl_dflash_context(weights, features.data_ptr(), features.shape[0], context.data_ptr(), context_kv.data_ptr(), position.data_ptr(), count.data_ptr(), ring, eps, keys, values,
                                   _stream(features)))


def dflash_block(weights, embeddings, anchor, mask, position, work, keys, values, window, ring, causal, eps):
    """A block of the drafter (the anchor's token, then 7 masks) at positions position[0]..: the 7 final normalized hidden states of the masks in the second tensor of work
    (BF16 [8, hidden], rows 0 to 6). embeddings BF16 [tokens, hidden], read at row anchor[0] (int32 on the device) and at row mask. work = pointers(x, n, conv projection
    [8, 512], conv input, q k v [8, 2560], q, k [8, 256], v [8, 256], attention output, attention partials (dflash_attention_workspace_bytes), sublayer output, MLP activation
    [8, 6144], frontier int32 [4]) - the unnamed ones BF16 [8, hidden]."""
    _check(_lib.wgl_dflash_block(weights, embeddings.data_ptr(), anchor.data_ptr(), mask, position.data_ptr(), work, keys, values, window, ring, int(causal), eps, _stream(embeddings)))


def dflash_sizes():
    """Bytes of (the top-k work area, a draft's distribution record, the sampling configuration record)."""
    sizes = (ctypes.c_int * 3)()
    _lib.wgl_dflash_sizes(sizes)
    return tuple(sizes)


def dflash_topk16(logits, work, values, ids):
    """The best 16 tokens of each row of logits float32 [rows, tokens] (contiguous): values float32 [rows, 16] descending and ids int32 [rows, 16], the lower id of a tie first.
    work: dflash_sizes()[0] bytes."""
    _check(_lib.wgl_dflash_topk16(logits.data_ptr(), logits.shape[0], logits.shape[1], work.data_ptr(), values.data_ptr(), ids.data_ptr(), _stream(logits)))


def dflash_select(values, ids, projected, predecessors, successors, anchor, frontier, draw, config, drafts, distributions):
    """The drafts int32 [slots] of a block from dflash_topk16's values and ids: the candidate selector walked from the anchor's token (anchor int32 [1] on the device), each
    slot's best candidate by its head score + (predecessor code of the previous token * projected row) . successor code of the candidate. projected float32 [slots, rank]: the
    selector's hidden projection of the rows; predecessors / successors BF16 [tokens, rank]; frontier int32 [1], draw uint32 [1], config (dflash_sizes()[2] bytes; zeros:
    greedy) and distributions (slots * dflash_sizes()[1] bytes) on the device."""
    _check(_lib.wgl_dflash_select(values.data_ptr(), ids.data_ptr(), projected.data_ptr(), predecessors.data_ptr(), successors.data_ptr(), anchor.data_ptr(), frontier.data_ptr(),
                                  draw.data_ptr(), config.data_ptr(), drafts.shape[0], drafts.data_ptr(), distributions.data_ptr(), _stream(values)))


def linear_fp8_store(x, codes, scales, out):
    """out BF16 [tokens, n] = x [tokens, 2048] BF16 . W^T for a row-scaled FP8 weight [n, 2048] of a width outside the registry, on the registry's kernels for that family:
    n = 4096."""
    _check(_lib.wgl_linear_fp8_store(x.data_ptr(), x.shape[0], codes.data_ptr(), scales.data_ptr(), codes.shape[0], out.data_ptr(), _stream(x)))
    return out


GDN_LAYERS, GDN_QKVZ, GDN_CHANNELS, GDN_VALUES, GDN_HEADS = 30, 12288, 8192, 4096, 32  # the Gated DeltaNet the kernels are built for (Qwen4-35B-A3B)


class GdnStates:
    """The Gated DeltaNet states of the 30 layers in the kernels' layout, the records of a verification and the control the kernels read on the device: recurrent
    float32 [slots, 30, 32, 128 values, 128 keys] and conv BF16 [slots, 30, 3, 8192] (views of one backing), control int32 [4] = source slot, destination slot, commit, 0."""
    def __init__(self, device, slots=1):
        sizes = (ctypes.c_longlong * 5)()
        _check(_lib.wgl_gdn_bytes(None, slots, sizes))
        self.slots, self.pool_bytes, self.records_bytes = slots, sizes[0], sizes[1]
        self.pool = torch.zeros(sizes[0], dtype=torch.uint8, device=device)
        self.records = torch.zeros(sizes[1], dtype=torch.uint8, device=device)
        self.control = torch.zeros(4, dtype=torch.int32, device=device)
        _check(_lib.wgl_gdn_bytes(self.pool.data_ptr(), slots, sizes))
        self.recurrent = self.pool[sizes[3]:sizes[3] + slots * GDN_LAYERS * GDN_HEADS * 128 * 128 * 4].view(torch.float32).view(slots, GDN_LAYERS, GDN_HEADS, 128, 128)
        self.conv = self.pool[sizes[4]:sizes[4] + slots * GDN_LAYERS * 3 * GDN_CHANNELS * 2].view(torch.bfloat16).view(slots, GDN_LAYERS, 3, GDN_CHANNELS)


def gdn_conv(states, layer, qkvz, conv_w, conv_out, record):
    """conv_out BF16 [tokens, 8192] = silu(causal convolution of qkvz BF16 [tokens, 12288]'s first 8192 columns), conv_w float32 [8192, 4]. record False: a pass of one
    row, the layer's history updated; True: a verification, the history left as it is and its inputs recorded."""
    _check(_lib.wgl_gdn_conv(qkvz.data_ptr(), conv_w.data_ptr(), states.pool.data_ptr(), states.pool_bytes, states.slots, layer, states.control.data_ptr(), states.records.data_ptr(),
                             states.records_bytes, int(record), qkvz.shape[0], conv_out.data_ptr(), _stream(qkvz)))
    return conv_out


def gdn_gating(ab, a_log, dt_bias, g, beta):
    """g, beta float32 [tokens, 32] of ab float32 [tokens, 64] (a | b): g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b)."""
    _check(_lib.wgl_gdn_gating(ab.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), g.data_ptr(), beta.data_ptr(), ab.shape[0], _stream(ab)))
    return g, beta


def gdn_recurrent(states, layer, conv_out, g, beta, core, record):
    """core BF16 [tokens, 4096] of the recurrence over conv_out's q | k | v. record as gdn_conv: False in place on the layer's state, True the state left and records written."""
    _check(_lib.wgl_gdn_recurrent(conv_out.data_ptr(), g.data_ptr(), beta.data_ptr(), states.pool.data_ptr(), states.pool_bytes, states.slots, layer, states.control.data_ptr(),
                                  states.records.data_ptr(), states.records_bytes, int(record), conv_out.shape[0], core.data_ptr(), _stream(conv_out)))
    return core


def gdn_fold(states, width, ctas=0):
    """The records of the first control[2] rows of a verification of `width` rows folded into the states of the 30 layers, in one launch."""
    _check(_lib.wgl_gdn_fold(states.pool.data_ptr(), states.pool_bytes, states.slots, states.records.data_ptr(), states.records_bytes, states.control.data_ptr(), width, ctas,
                             _stream(states.pool)))
    torch.autograd.graph.increment_version(states.pool)


def gdn_out_norm(core, z, w, out):
    """out BF16 [tokens, 4096] = the gated norm of core with z (the projection's z columns: a view of its output, rows as far apart) and w float32 [128]."""
    _check(_lib.wgl_gdn_out_norm(core.data_ptr(), z.data_ptr(), z.stride(0), w.data_ptr(), out.data_ptr(), core.shape[0], _stream(core)))
    return out


def gdn_conv_prefill(qkvz, conv_w, state, conv_out):
    """The convolution of a prompt pass (any rows, eager), the layer's history state BF16 [3, 8192] updated."""
    _check(_lib.wgl_gdn_conv_prefill(qkvz.data_ptr(), conv_w.data_ptr(), state.data_ptr(), state.data_ptr(), conv_out.data_ptr(), qkvz.shape[0], _stream(qkvz)))
    torch.autograd.graph.increment_version(state)
    return conv_out


def gdn_prefill(conv_out, g, beta, state, core):
    """The recurrence of a prompt pass (any rows, eager), the layer's state float32 [32, 128, 128] updated."""
    tokens = conv_out.shape[0]
    size = _lib.wgl_gdn_prefill_workspace(tokens)
    workspace = torch.empty(max(size, 256), dtype=torch.uint8, device=conv_out.device)
    _check(_lib.wgl_gdn_prefill(conv_out.data_ptr(), g.data_ptr(), beta.data_ptr(), state.data_ptr(), state.data_ptr(), core.data_ptr(), tokens, workspace.data_ptr(), size,
                                _stream(conv_out)))
    torch.autograd.graph.increment_version(state)
    return core


VOCAB = 248320  # the most tokens of a row the token selection kernels read (the vocabulary of the Qwen3.5 / 3.8 / 4 models); a row may be shorter
PURPOSE_PREFILL, PURPOSE_DECODE = 0, 1  # sample(): keys of its draws (kernels/head/head.h, SamplePurpose)


def sampling_config(temperature, top_k, top_p, min_p, seed, device):
    """The device bytes of a sampling configuration (uint8 [dflash_sizes()[2]]) for dflash_select, sample and speculative_accept: temperature (0 or less: greedy), top_k
    (1 to 20), top_p (1 or more: off), min_p (0 or less: off), the seed of the counter-based draws. No penalty: the caller applies its rules to the logits."""
    data = (ctypes.c_ubyte * dflash_sizes()[2])()
    _lib.wgl_sampling_config(data, float(temperature), int(top_k), float(top_p), float(min_p), int(seed) & 0xFFFFFFFFFFFFFFFF)
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)


def sampling_workspace(rows, device, tokens=VOCAB):
    """The work area of sample() for up to `rows` logit rows of `tokens` tokens."""
    return torch.empty(_lib.wgl_sampling_workspace(tokens, rows) // 8 + 1, dtype=torch.int64, device=device)


def sample(logits, config, positions, purpose, out, workspace):
    """out int32 [rows]: a token of each row of logits float32 [rows, tokens] (tokens of 257 to 248,320: any vocabulary) drawn by the configuration's rules (top-k of at most
    20, min-p, top-p, temperature), the draws keyed by its seed, positions int32 [rows] and purpose."""
    _check(_lib.wgl_sample(logits.data_ptr(), logits.shape[0], logits.shape[1], logits.shape[1], config.data_ptr(), positions.data_ptr(), purpose, out.data_ptr(), workspace.data_ptr(), workspace.numel() * 8, _stream(logits)))
    return out


def speculative_accept_workspace(drafts, device, tokens=VOCAB):
    """The work area of speculative_accept() for up to `drafts` drafts over rows of `tokens` tokens."""
    return torch.empty(_lib.wgl_speculative_accept_workspace(tokens, drafts) // 8 + 1, dtype=torch.int64, device=device)


def argmax(logits, out):
    """out int32 [rows]: the first best token of each row of logits float32 [rows, tokens]."""
    _check(_lib.wgl_argmax(logits.data_ptr(), logits.shape[0], logits.shape[1], logits.shape[1], out.data_ptr(), _stream(logits)))
    return out


def speculative_accept(logits, drafts, extent, config, length, anchor, licensed, licensed_count, accepted, workspace, distributions=None, kind=None):
    """The acceptance of a block of drafts on the device: logits float32 [k + 1, tokens] of the verification (any vocabulary of 257 to 248,320 tokens), drafts int32 [k], extent int32 [1] the live drafts. Greedy
    (the configuration's temperature 0 or less): the longest prefix of drafts equal to their row's best token, then the best token of the next row. Sampled: draft i is
    accepted when u q_i(draft) < p_i(draft), p_i the row's truncated distribution, q_i the distribution it was drawn from (distributions: dflash_select's, with kind int32
    [1] != 0; else a fixed choice), then a token of the residual of the first refused row, or of the row after the last. Written: licensed int32 [k + 1] (the emitted
    tokens), licensed_count and accepted int32 [1], anchor int32 [1] (the last emitted token); length int32 [1], the tokens before the block (it keys the draws), advances."""
    _check(_lib.wgl_speculative_accept(None, logits.data_ptr(), drafts.data_ptr(), extent.data_ptr(), drafts.shape[0], logits.shape[1], logits.shape[1], config.data_ptr(), length.data_ptr(), anchor.data_ptr(), licensed.data_ptr(),
                                       licensed_count.data_ptr(), accepted.data_ptr(), workspace.data_ptr(), workspace.numel() * 8, _pointer(distributions), _pointer(kind), _stream(logits)))
    return licensed


DRAFT_HEAD_ROWS = (32768, 65536, 98304)  # the row counts draft_head is built for


def draft_head(x, codes, scales, out):
    """out float32 [rows, n] = x [rows, 2048] BF16 . the first n rows of a head (codes [n, 2048] E4M3 bytes, scales [n] BF16; n in DRAFT_HEAD_ROWS), 1 to 16 rows: a
    drafter's logits over its vocabulary."""
    _check(_lib.wgl_draft_head(x.data_ptr(), x.shape[0], codes.data_ptr(), scales.data_ptr(), codes.shape[0], out.data_ptr(), _stream(x)))
    return out
