# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""Linear of a row-scaled FP8 (E4M3) weight on the 1 to 16 activation rows of an LM's decoding or verification pass (fp8_rows.cu):
y[t][n] = scale[n] * sum_k e4m3(codes[n][k]) * x[t][k], FP32 products and sums in one fixed order per token, the weight read once for all the rows.
A row of a window gives the bits of that row computed alone. No allocation beyond the output, no host read: launches go on PyTorch's current stream and
are safe inside CUDA graphs and on a second stream. The library is built for the architectures of build.LIBRARY_ARCHS (RTX 50)."""
import ctypes
import os
from pathlib import Path

import torch

MAX_ROWS = 16
_DTYPES = {torch.bfloat16: 0, torch.float32: 1}
_lib = None
_failed = False


def default_library_path():
    return Path(__file__).with_name("wgp_fp8rows.dll" if os.name == "nt" else "libwgp_fp8rows.so")


def load_library(path=None):
    global _lib
    lib = ctypes.CDLL(str(Path(path or default_library_path()).resolve()))
    if lib.wgf_abi() != 1:
        raise RuntimeError("FP8 rows library ABI mismatch; rebuild it")
    p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.wgf_rows.argtypes = [p, i, q, i, p, p, i, i, i, p, i, p, i]
    _lib = lib
    return lib


def available():
    """Whether the library is there (it is built per architecture: the caller checks the device)."""
    global _failed
    if _lib is None and not _failed:
        try:
            load_library()
        except OSError:
            _failed = True
    return _lib is not None


def supported(x, codes, scale):
    """Whether rows() takes these operands: 1 to 16 BF16 or FP32 rows [tokens, k] with k a multiple of 256, E4M3 or uint8 codes [n, k] and BF16 or FP32 scales of n values,
    all contiguous on one CUDA device, rows on 16-byte boundaries."""
    return (x.is_cuda and codes.is_cuda and x.dtype in _DTYPES and scale.dtype in _DTYPES and codes.dim() == 2 and x.dim() == 2 and 1 <= x.shape[0] <= MAX_ROWS
            and x.shape[1] == codes.shape[1] and codes.shape[1] % 256 == 0 and scale.numel() == codes.shape[0] and codes.is_contiguous() and scale.is_contiguous()
            and x.stride(1) == 1 and (x.stride(0) * x.element_size()) % 16 == 0 and (x.data_ptr() | codes.data_ptr()) % 16 == 0)


def rows(x, codes, scale, out=None, dtype=None, pdl=True):
    """y [tokens, n] of x [tokens, k] (see supported()). out: its tensor (BF16 or FP32), else made in dtype (default: x's). pdl: launched as a programmatic dependent of the
    stream's last kernel."""
    tokens, n = x.shape[0], codes.shape[0]
    if out is None:
        out = torch.empty((tokens, n), dtype=dtype or x.dtype, device=x.device)
    status = _lib.wgf_rows(x.data_ptr(), _DTYPES[x.dtype], x.stride(0), tokens, codes.data_ptr(), scale.data_ptr(), _DTYPES[scale.dtype], n, codes.shape[1], out.data_ptr(), _DTYPES[out.dtype],
                           torch.cuda.current_stream(x.device).cuda_stream, int(pdl))
    if status:
        raise RuntimeError(f"FP8 rows kernel failed ({status})")
    return out
