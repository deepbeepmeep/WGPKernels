# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""CUDA W4A4, signed nibbles with FP16 scales per row per K64.

Build with python -m wgpkernels.build --library int4. Use pack on the weight once and on
each new activation, then mm. Both operands must use the same rotation. Plain S4 has no
binary compatibility with NVFP4, asymmetric W4A8, or other INT4 checkpoint formats.
"""
import ctypes as ct
from pathlib import Path
import sys
from typing import NamedTuple

import torch


class Packed(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    rotate: bool


class ScaledInt4:
    def __init__(self, library=None):
        path = Path(__file__).with_name("wgp_int4.dll" if sys.platform == "win32" else "libwgp_int4.so")
        self.lib = ct.CDLL(str(library or path))
        ptr, integer = ct.c_void_p, ct.c_int
        self.lib.wgp_s4_pack.argtypes = [ptr]*3 + [integer, integer, integer, ct.c_float, ptr]
        self.lib.wgp_s4_gemm.argtypes = [ptr]*6 + [integer]*3 + [ptr]

    def _stream(self, x):
        if not x.is_cuda or torch.version.hip:
            raise ValueError("Signed INT4 requires CUDA")
        arch = torch.cuda.get_device_capability(x.device)
        if arch == (7, 5):
            name = torch.cuda.get_device_name(x.device).upper()
            if "RTX" not in name and not {"T4", "T10"}.intersection(name.split()):
                raise ValueError("Signed INT4 requires a Turing device with Tensor Cores")
        if arch < (7, 5):
            raise ValueError("Signed INT4 requires SM75 with Tensor Cores or a later CUDA architecture")
        return torch.cuda.current_stream(x.device).cuda_stream

    def pack(self, x, *, rotate=False, clip=1.0, fit=False):
        """Quantize a contiguous BF16 matrix. clip is the fraction of the group peak mapped to +7.
        Use fit=True once on weights to minimize quantization error over signed FP16 scales.
        """
        if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16
                or x.size(1) % 64 or not 0 < x.numel() < 2**31 or not 0 < clip <= 1):
            raise ValueError("Expected aligned BF16 [rows, K] with K divisible by 64 and 0 < clip <= 1")
        stream = self._stream(x)
        rows, k = x.shape
        data = torch.empty((rows, k // 2), dtype=torch.uint8, device=x.device)
        scales = torch.empty((rows, k // 64), dtype=torch.float16, device=x.device)
        with torch.cuda.device(x.device):
            err = self.lib.wgp_s4_pack(x.data_ptr(), data.data_ptr(), scales.data_ptr(), scales.numel(), rotate, fit, clip, stream)
        if err:
            raise RuntimeError(f"INT4 pack CUDA error {err}")
        return Packed(data, scales, rotate)

    def mm(self, a, w, bias=None):
        """A @ W.T, plus optional BF16 [N] bias. Accumulate in FP32, round once to BF16."""
        stream = self._stream(a.data)
        if a.rotate != w.rotate or a.data.shape[1:] != w.data.shape[1:]:
            raise ValueError("Mismatched INT4 operands")
        for data, scales, _ in (a, w):
            if (data.ndim != 2 or data.dtype != torch.uint8 or data.data_ptr() % 4 or data.size(1) % 32
                    or not 0 < data.numel() < 2**30 or scales.dtype != torch.float16
                    or scales.shape != (data.size(0), data.size(1) // 32)
                    or any(t.device != a.data.device or not t.is_contiguous() for t in (data, scales))):
                raise ValueError(f"Invalid packed INT4 tensors {data.shape} {data.dtype} {data.device} {data.stride()}, "
                                 f"scales {scales.shape} {scales.dtype} {scales.device} {scales.stride()}, input on {a.data.device}")
        m, n, k = a.data.size(0), w.data.size(0), a.data.size(1) * 2
        if n % 8 or m * n >= 2**31 or m > 65535 * 64:
            raise ValueError("Unsupported INT4 output dimensions")
        if bias is not None and (bias.device != a.data.device or bias.dtype != torch.bfloat16 or bias.shape != (n,) or not bias.is_contiguous()):
            raise ValueError("Expected contiguous BF16 bias on the same GPU")
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.data.device)
        with torch.cuda.device(a.data.device):
            err = self.lib.wgp_s4_gemm(a.data.data_ptr(), w.data.data_ptr(), a.scales.data_ptr(), w.scales.data_ptr(),
                                       None if bias is None else bias.data_ptr(), out.data_ptr(), m, n, k, stream)
        if err:
            raise RuntimeError(f"INT4 GEMM CUDA error {err}")
        return out
