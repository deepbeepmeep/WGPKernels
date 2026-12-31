# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""Two-term NVFP4 linears and one- or two-term tiled SwiGLU7 experts."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch

from . import ABI, _check, _library, _ptr, _stream, nvfp4_mm, scale_shape


@lru_cache(None)
def _ops():
    lib = _library()
    if not hasattr(lib, "wgn_pair"):
        # An optional parallel build allows using the extension with an earlier base library.
        path = Path(__file__).with_name("wgp_nvfp4_two_term.dll" if os.name == "nt" else "libwgp_nvfp4_two_term.so")
        if not path.is_file():
            return None
        lib = ctypes.CDLL(str(path))
        if lib.wgn_abi() != ABI:
            return None
    p, i, l = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.wgn_pair.argtypes = [p, i, i, p, p, p, p, p]
    lib.wgn_mm_add.argtypes = [p] * 7 + [l, l, l, i, i, i, p, l, p]
    lib.wgn_mm_workspace.argtypes = [l, l, l, i, i, i]
    lib.wgn_mm_workspace.restype = l
    lib.wgn_pair_workspace.argtypes = [l, l, i]
    lib.wgn_pair_workspace.restype = l
    lib.wgn_pair_prefill.argtypes = [p, p, p, i, p, p, i, l, l, p, p]
    if hasattr(lib, "wgn_pair_batch"):
        lib.wgn_pair_state.argtypes = [l, l, i, i]
        lib.wgn_pair_state.restype = l
        lib.wgn_pair_batch.argtypes = [p, p, p, i, p, p, i, l, l, i, i, p, p, p]
    if all(hasattr(lib, "wgn_single_" + op) for op in ("workspace", "prefill", "state", "batch")):
        for op in ("workspace", "prefill", "state", "batch"):
            single = getattr(lib, "wgn_single_" + op)
            pair = getattr(lib, "wgn_pair_" + op)
            single.argtypes, single.restype = pair.argtypes, pair.restype
    return lib


@lru_cache(None)
def supported(device):
    try:
        lib = _ops()
        return lib is not None and bool(lib.wgn_supported(device))
    except (OSError, AttributeError):
        return False


def single_supported(device):
    return supported(device) and hasattr(_ops(), "wgn_single_batch")


@lru_cache(None)
def _bank_ops(terms):
    lib = _ops()
    if terms == 2:
        return lib.wgn_pair_workspace, lib.wgn_pair_prefill, getattr(lib, "wgn_pair_state", None), getattr(lib, "wgn_pair_batch", None)
    if terms == 1 and hasattr(lib, "wgn_single_batch"):
        return lib.wgn_single_workspace, lib.wgn_single_prefill, lib.wgn_single_state, lib.wgn_single_batch
    raise ValueError("Unsupported SwiGLU7 term count or incompatible NVFP4 library")


def quantize(x):
    """High-nibble-first codes and tiled scales of x and 16 times its signed quantization error."""
    m, k = x.shape
    if not (x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16 and k % 256 == 0 and k and m):
        raise ValueError("two-term quantization needs contiguous CUDA BF16 rows of width divisible by 256")
    q, r = torch.empty((2, m, k // 2), dtype=torch.uint8, device=x.device).unbind()
    s, t = torch.empty((2, *scale_shape(m, k)), dtype=torch.float8_e4m3fn, device=x.device).unbind()
    _check(_ops().wgn_pair(x.data_ptr(), m, k, q.data_ptr(), s.data_ptr(), r.data_ptr(), t.data_ptr(), _stream(x.device)))
    return q, s, r, t


@lru_cache(None)
def _workspace(m, n, k, bias_type, device):
    size = _ops().wgn_mm_workspace(m, n, k, 1, bias_type, -1)
    _check(min(size, 0))
    return size


def linear(out, packed, weight, scales, alpha, bias=None):
    """Compute the smaller term first, then accumulate the main product and optional bias in the same BF16 output."""
    q, s, r, t = packed
    m, n, k = q.shape[0], weight.shape[0], q.shape[1] * 2
    if not (out.dtype == torch.bfloat16 and out.shape == (m, n) and out.is_contiguous() and weight.shape[1] * 2 == k
            and weight.is_contiguous() and scales.is_contiguous() and alpha.dtype == torch.float32 and alpha.numel() == 1
            and (bias is None or bias.dtype == torch.bfloat16 and bias.is_contiguous() and bias.numel() == n)):
        raise ValueError("invalid two-term linear layout")
    nvfp4_mm(out, r, weight, t, scales, alpha * 0.0625)
    bias_type = -1 if bias is None else 1
    size = _workspace(m, n, k, bias_type, q.device.index)
    workspace = torch.empty(size, dtype=torch.uint8, device=q.device) if size else None
    _check(_ops().wgn_mm_add(out.data_ptr(), q.data_ptr(), weight.data_ptr(), s.data_ptr(), scales.data_ptr(), alpha.data_ptr(),
                             _ptr(bias), m, n, k, 1, bias_type, -1, _ptr(workspace), size, _stream(q.device)))
    return out


def _check_bank(x, ids, probs, table):
    tokens, hidden = x.shape
    experts, stride = table.shape
    topk = ids.shape[1]
    if not (x.is_cuda and hidden == 512 and x.dtype == torch.bfloat16 and ids.dtype in (torch.int32, torch.int64)
            and probs.dtype == torch.float32 and probs.shape == ids.shape == (tokens, topk) and 0 < topk <= experts <= 256
            and 0 < tokens * topk < 1 << 30 and stride == 6 and table.dtype == torch.int64
            and all(a.device == x.device and a.is_contiguous() for a in (x, ids, probs, table))):
        raise ValueError("invalid tiled SwiGLU7 bank")
    return tokens, topk, experts


def swiglu7_prefill(x, ids, probs, table, *, terms=2):
    """Tiled NVFP4 [gate | up] and down, hidden 512, intermediate 2048. Apply routing probabilities after down."""
    tokens, topk, experts = _check_bank(x, ids, probs, table)
    workspace_size, prefill, _, _ = _bank_ops(terms)
    size = workspace_size(tokens, topk, experts)
    workspace = torch.empty(size, dtype=torch.uint8, device=x.device)
    out = torch.empty_like(x, dtype=torch.float32)
    _check(prefill(out.data_ptr(), x.data_ptr(), ids.data_ptr(), ids.dtype == torch.int64, probs.data_ptr(),
                   table.data_ptr(), experts, tokens, topk, workspace.data_ptr(), _stream(x.device)))
    return out


@lru_cache(128)
def _batch_plan(tokens, topk, experts, limit, terms=2):
    """Fit the bank state within the old scratch plus one disposable FP32 batch output."""
    workspace_size, _, state_size, batch = _bank_ops(terms)
    if batch is None:
        return None
    def scratch(n):
        return workspace_size(n, topk, experts)
    budget = scratch(limit) + limit * 512 * 4
    chunk = limit
    while chunk > 0:
        state = state_size(tokens, topk, experts, chunk)
        _check(min(0, state))
        # A partial last chunk can select a different GEMM tile size.
        work = max(scratch(chunk), scratch(tokens % chunk) if tokens % chunk else 0)
        if state + work <= budget:
            return chunk, state, work
        # Keep whole 128-row groups. Use the ordinary path if even the bank data
        # would consume most of a small user-supplied chunk budget.
        if state >= budget // 2:
            break
        chunk = min(chunk - 1, (budget - state) * chunk // work) // 128 * 128
    return None


class SwiGLU7Pass:
    """One bank on one stream. Keep only the input packing, routing and FP32 accumulator
    between batches. Pointer tables are borrowed for a single call, never cached."""
    def __init__(self, x, ids, probs, table, plan, terms=2):
        self._batch = _bank_ops(terms)[3]
        self.x, self.ids, self.probs = x, ids, probs
        self.experts = table.shape[0]
        self.chunk, size, self.work = plan
        self.state = torch.empty(size, dtype=torch.uint8, device=x.device)
        self.out = torch.empty_like(x, dtype=torch.float32)
        self.add = False

    def run(self, table):
        if not (table.shape == (self.experts, 6) and table.device == self.x.device
                and table.dtype == torch.int64 and table.is_contiguous()):
            raise ValueError("invalid tiled expert pointer table")
        workspace = torch.empty(self.work, dtype=torch.uint8, device=self.x.device)
        _check(self._batch(self.out.data_ptr(), self.x.data_ptr(), self.ids.data_ptr(), self.ids.dtype == torch.int64,
                           self.probs.data_ptr(), table.data_ptr(), self.experts, len(self.x), self.ids.shape[1],
                           self.chunk, self.add, self.state.data_ptr(), workspace.data_ptr(), _stream(self.x.device)))
        torch.autograd.graph.increment_version(self.out)
        self.add = True
        return self.out


def swiglu7_pass(x, ids, probs, table, max_rows=None, *, terms=2):
    """Prepare a streamed bank lazily on its first run. Older libraries use swiglu7_prefill."""
    tokens, topk, experts = _check_bank(x, ids, probs, table)
    plan = _batch_plan(tokens, topk, experts, min(max_rows or tokens, tokens), terms)
    return SwiGLU7Pass(x, ids, probs, table, plan, terms) if plan else None
