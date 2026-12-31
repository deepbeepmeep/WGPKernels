# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""CUDA W4A4 and W4A8, signed nibbles with FP16 scales per row per K64.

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
        self._activation = getattr(self.lib, "wgp_s4_pack_activation", None)
        if self._activation is not None:
            self._activation.argtypes = [ptr]*3 + [integer]*4 + [ptr]

        self._pack_a8 = getattr(self.lib, "wgp_s4_pack_a8", None)
        self._mm_a8 = getattr(self.lib, "wgp_s4_gemm_a8", None)
        if self.supports_a8:
            self._pack_a8.argtypes = [ptr]*3 + [integer]*3 + [ptr]
            self._mm_a8.argtypes = self.lib.wgp_s4_gemm.argtypes

    @property
    def supports_a8(self):
        return self._pack_a8 is not None and self._mm_a8 is not None

    @property
    def supports_activation(self):
        return self._activation is not None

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

    def pack_activation(self, x, *, rotation, terms=1):
        """Rotate and quantize BF16 rows in one launch. Use signed H64 or regular H256.

        Return codes [M, terms*K/2] and FP16 scales [M, terms*K/64]. With one
        term fit signed scales. With two, pack the residual after rounding the
        first scale to FP16. View as M*terms rows for mm with matching rotated
        weights, then sum each pair of outputs before adding bias once.
        """
        if self._activation is None:
            raise RuntimeError("Rebuild the WGPKernels int4 library to use pack_activation")
        if (rotation not in (64, 256) or terms not in (1, 2) or x.ndim != 2 or x.dtype != torch.bfloat16
                or not x.is_contiguous() or x.data_ptr() % 16 or x.size(1) % rotation or not 0 < x.numel() < 2**31):
            raise ValueError("Expected aligned BF16 [M, K], rotation 64 or 256 dividing K, and one or two terms")
        stream = self._stream(x)
        m, k = x.shape
        data = x.new_empty((m, terms * (k // 2)), dtype=torch.uint8)
        scales = x.new_empty((m, terms * (k // 64)), dtype=torch.float16)
        with torch.cuda.device(x.device):
            err = self._activation(x.data_ptr(), data.data_ptr(), scales.data_ptr(), m, k, rotation, terms, stream)
        if err:
            raise RuntimeError(f"INT4 activation pack CUDA error {err}")
        return data, scales

    def pack_a8(self, x, *, rotation):
        """SM90+ signed INT8 activations in the K64 order consumed by mm."""
        if not self.supports_a8:
            raise RuntimeError("Rebuild the WGPKernels int4 library to use pack_a8")
        if (rotation not in (64, 256) or x.ndim != 2 or x.dtype != torch.bfloat16
                or not x.is_contiguous() or x.data_ptr() % 16 or x.size(1) % rotation or not 0 < x.numel() < 2**31):
            raise ValueError("Expected aligned BF16 [M, K], rotation 64 or 256 dividing K")
        stream = self._stream(x)
        if torch.cuda.get_device_capability(x.device) < (9, 0):
            raise ValueError("Signed W4A8 requires SM90 or newer")
        m, k = x.shape
        data = x.new_empty((m, k), dtype=torch.int8)
        scales = x.new_empty((m, k // 64), dtype=torch.float16)
        with torch.cuda.device(x.device):
            err = self._pack_a8(x.data_ptr(), data.data_ptr(), scales.data_ptr(), m, k, rotation, stream)
        if err:
            raise RuntimeError(f"INT8 activation pack CUDA error {err}")
        return data, scales

    def mm(self, a, w, bias=None):
        """A @ W.T, plus optional BF16 [N] bias. Accumulate in FP32, round once to BF16."""
        stream = self._stream(a.data)
        a8 = a.data.dtype == torch.int8
        if a8 and (not self.supports_a8 or torch.cuda.get_device_capability(a.data.device) < (9, 0)):
            raise ValueError("Signed W4A8 requires SM90 or newer and an A8-capable INT4 library")
        if (a.rotate != w.rotate or a.data.ndim != 2 or w.data.ndim != 2
                or a.data.size(1) != w.data.size(1) * (2 if a8 else 1)):
            raise ValueError("Mismatched INT4 operands")
        for (data, scales, _), byte_input in ((a, a8), (w, False)):
            width = 64 if byte_input else 32
            if (data.dtype != (torch.int8 if byte_input else torch.uint8) or data.data_ptr() % 4 or data.size(1) % width
                    or not 0 < data.numel() < (2**31 if byte_input else 2**30) or scales.dtype != torch.float16
                    or scales.shape != (data.size(0), data.size(1) // width)
                    or any(t.device != a.data.device or not t.is_contiguous() for t in (data, scales))):
                raise ValueError(f"Invalid packed INT4 tensors {data.shape} {data.dtype} {data.device} {data.stride()}, "
                                 f"scales {scales.shape} {scales.dtype} {scales.device} {scales.stride()}, input on {a.data.device}")
        m, n, k = a.data.size(0), w.data.size(0), w.data.size(1) * 2
        if n % 8 or m * n >= 2**31 or m > 65535 * 64:
            raise ValueError("Unsupported INT4 output dimensions")
        if bias is not None and (bias.device != a.data.device or bias.dtype != torch.bfloat16 or bias.shape != (n,) or not bias.is_contiguous()):
            raise ValueError("Expected contiguous BF16 bias on the same GPU")
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.data.device)
        with torch.cuda.device(a.data.device):
            gemm = self._mm_a8 if a8 else self.lib.wgp_s4_gemm
            err = gemm(a.data.data_ptr(), w.data.data_ptr(), a.scales.data_ptr(), w.scales.data_ptr(),
                       None if bias is None else bias.data_ptr(), out.data_ptr(), m, n, k, stream)
        if err:
            raise RuntimeError(f"INT4 GEMM CUDA error {err}")
        return out
