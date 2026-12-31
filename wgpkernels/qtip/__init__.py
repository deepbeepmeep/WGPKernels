# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""QTIP 2-bit and 1.5-bit expert batches. The caller owns GPU-resident routing and address tables."""
import ctypes as ct
import functools
import os
from pathlib import Path

import torch


@functools.lru_cache(maxsize=1)
def _library():
    if torch.version.hip:
        return None
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("wgp_qtip.dll" if os.name == "nt" else "libwgp_qtip.so")))
        if lib.wqt_abi() != 1:
            return None
        p, i = ct.c_void_p, ct.c_int
        lib.wqt_expand.argtypes = [p]*5 + [i]*5 + [p]
        lib.wqt_prepare.argtypes = [p]*3 + [i, p]
        lib.wqt_project.argtypes = [p]*3 + [i]*4 + [p]*6 + [i, p]
        return lib
    except (OSError, AttributeError):
        return None


def available(device):
    return (device.type == "cuda" and _library() is not None
            and torch.cuda.get_device_capability(device) >= (7, 5))


def _call(device, fn, *args):
    with torch.cuda.device(device):
        status = fn(*args, torch.cuda.current_stream(device).cuda_stream)
    if status:
        raise RuntimeError(f"WGPKernels QTIP {fn.__name__} returned CUDA error {status}")


def _check(tensor, device, dtype, shape):
    if (tensor.device != device or tensor.dtype != dtype or not tensor.is_contiguous()
            or tensor.shape != shape):
        raise ValueError(f"Expected contiguous {dtype} {shape} on {device}")


def expand(pointers, order, table, field, n, k, bits, int8=False):
    """Expand only the active experts. A null channel output selects exact BF16 decoding."""
    device = pointers.device
    count = len(order)
    if (not available(device) or (field, n, k) not in ((0, 4096, 512), (3, 512, 2048))
            or bits not in (3, 4) or not 1 <= count <= 256 or pointers.numel() < count*6
            or pointers.numel() % 6 or table.data_ptr() % 8):
        raise ValueError("Invalid QTIP expert layout")
    _check(pointers, device, torch.int64, pointers.shape)
    _check(order, device, torch.int64, (count,))
    _check(table, device, torch.float32, (1024, 2))
    out = torch.empty((count, n, k), device=device, dtype=torch.int8 if int8 else torch.bfloat16)
    scale = out.new_empty((count, n), dtype=torch.float32) if int8 else None
    _call(device, _library().wqt_expand, pointers.data_ptr(), order.data_ptr(), table.data_ptr(), out.data_ptr(),
          scale.data_ptr() if int8 else None, field, count, n, k, bits)
    return (out, scale) if int8 else out


def prepare(x):
    """H256 and signed INT8 packing once per token."""
    device = x.device
    _check(x, device, torch.bfloat16, (len(x), 512))
    if not available(device) or x.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned QTIP input on CUDA")
    q = torch.empty_like(x, dtype=torch.int8)
    scales = x.new_empty(len(x), dtype=torch.float32)
    _call(device, _library().wqt_prepare, x.data_ptr(), q.data_ptr(), scales.data_ptr(), len(x))
    return q, scales


def project(x, scales, weights, out, mid_scales, grid, rows, slots, plan, count, first, stop, base):
    """64-pair plan. Gate/up writes H256 INT8 groups, down writes BF16 to the original routing slots."""
    device = x.device
    w, channels = weights
    gated = mid_scales is not None
    n, k = (4096, 512) if gated else (512, 2048)
    if (not available(device) or not 0 <= first < stop <= count or not 0 < grid <= 2147483647
            or base < 0 or plan.numel() < count + 1 or x.data_ptr() % 16 or w.data_ptr() % 16):
        raise ValueError("Invalid QTIP projection schedule")
    _check(x, device, torch.int8, (len(x), k))
    _check(scales, device, torch.float32, (len(x),) if gated else (len(x), 8))
    _check(w, device, torch.int8, (stop - first, n, k))
    _check(channels, device, torch.float32, (stop - first, n))
    _check(rows, device, torch.int32, (len(rows),))
    _check(slots, device, torch.int32, (len(rows),))
    _check(plan, device, torch.int32, (len(plan),))
    if gated:
        _check(out, device, torch.int8, (len(out), 2048))
        _check(mid_scales, device, torch.float32, (len(out), 8))
    else:
        _check(out, device, torch.bfloat16, (len(rows), 512))
    _call(device, _library().wqt_project, rows.data_ptr(), slots.data_ptr(), plan.data_ptr(), count, first, stop, base,
          x.data_ptr(), w.data_ptr(), scales.data_ptr(), channels.data_ptr(), out.data_ptr(),
          mid_scales.data_ptr() if gated else None, grid)
    torch.autograd.graph.increment_version(out)
    if gated:
        torch.autograd.graph.increment_version(mid_scales)
