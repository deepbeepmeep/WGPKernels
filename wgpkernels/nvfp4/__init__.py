# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
# The quantizers, GEMM and routed-expert kernels are those of LightX2V's lightx2v_kernel 0.0.4 as WanGP built it (Apache License 2.0,
# https://github.com/ModelTC/LightX2V; lightx2v/LICENSE), behind a C interface: the same arithmetic, with shared scratch for prompt passes.
"""NVFP4 linears and routed experts on compute capability 12.0 / 12.1 (RTX 50, RTX Spark): activation quantizers (scaled_nvfp4_quant and its second
version with either nibble order), the block-scaled FP4 GEMM (cuBLASLt's, with its plan prepared once per problem), producers of NVFP4 activations fused
with the operation that makes them (swiglu_quantize, rms_modulate_quantize: the bits of the separate passes), and the routed experts of prompt passes
(routed_prefill, NVFP4 / MXFP8) and of Nemotron Image's decoding (nvfp4_relu2_decode). Launches go on PyTorch's current stream; nothing reads the host.
CUDA only; the GEMM uses the cuBLASLt library PyTorch has loaded."""
import ctypes
import os
from pathlib import Path

import torch

ABI = 1
NVFP4, MXFP8 = 0, 1
_DTYPES = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_ERRORS = {-1: "an argument out of its range", -2: "cuBLASLt refused the problem", -3: "workspace too small"}
_lib = None
_failed = False
_workspaces = {}  # (m, n, k, out type, bias type, algo, device) -> workspace bytes of the GEMM's plan


def default_library_path():
    """The library beside this file, or the file WGPKERNELS_NVFP4_LIBRARY names (a build under test)."""
    return Path(os.environ.get("WGPKERNELS_NVFP4_LIBRARY") or Path(__file__).with_name("wgp_nvfp4.dll" if os.name == "nt" else "libwgp_nvfp4.so"))


def load_library(path=None):
    global _lib
    lib = ctypes.CDLL(str(Path(path or default_library_path()).resolve()))
    if lib.wgn_abi() != ABI:
        raise RuntimeError("NVFP4 library ABI mismatch; rebuild it")
    p, i, l, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
    lib.wgn_supported.argtypes = [i]
    lib.wgn_quantize.argtypes = [p, i, i, i, p, i, i, i, p, p, p, p, p]
    lib.wgn_mm_workspace.argtypes = [l, l, l, i, i, i]
    lib.wgn_mm_workspace.restype = l
    lib.wgn_mm_algo_count.argtypes = [l, l, l, i, i, i]
    lib.wgn_mm.argtypes = [p] * 7 + [l, l, l, i, i, i, p, l, p]
    lib.wgn_swiglu_quantize.argtypes = [p, l, i, i, p, i, i, p, p, p, p, p]
    lib.wgn_rms_modulate_quantize.argtypes = [p, l, i, i, f, p, p, l, l, l, l, p, i, i, p, p, p, p]
    lib.wgn_rms_modulate_quantize_many.argtypes = [p, l, i, i, f, p, p, l, l, l, l, p, i, i, i, p, p, p, p]
    lib.wgn_moe_workspace.argtypes = [i, l, l, l, l, i, i, p]
    lib.wgn_moe_workspace.restype = l
    lib.wgn_moe_prefill.argtypes = [p, i, p, p, i, p, p, i, i, i, l, l, l, l, f, f, i, p, p]
    lib.wgn_moe_scale_stride.argtypes = [l, i]
    lib.wgn_moe_quantize_rows.argtypes = [p, l, l, i, p, p, p, p]
    lib.wgn_relu2_decode.argtypes = [p] * 5 + [i, p, p, i, i, p]
    _lib = lib
    return lib


def available():
    """Whether the library loads (supported() tells whether a device runs it)."""
    global _failed
    if _lib is None and not _failed:
        try:
            load_library()
        except OSError:
            _failed = True
    return _lib is not None


def supported(device=None):
    """Compute capability 12.0 / 12.1 and the library's image of that architecture."""
    if torch.version.hip is not None or not available():
        return False
    index = torch.device(device).index if device is not None else None
    return bool(_library().wgn_supported(torch.cuda.current_device() if index is None else index))


def _library():
    return _lib or load_library()


def _check(status):
    if status:
        raise RuntimeError(f"NVFP4 kernel failed ({status}: {_ERRORS.get(status, 'CUDA error')})")


def _stream(device):
    return torch.cuda.current_stream(device).cuda_stream


def _ptr(tensor):
    return None if tensor is None else tensor.data_ptr()


def scale_shape(rows, k):
    """Shape of the tiled E4M3 block scales of [rows, k] activations: rows padded to 128, blocks of 16 padded to 4."""
    return -(-rows // 128) * 128, -(-(k // 16) // 4) * 4


def scaled_nvfp4_quant(x, input_global_scale):
    """lightx2v_kernel.gemm.scaled_nvfp4_quant: x [m, k] FP16 / BF16 contiguous -> (codes uint8 [m, k / 2], scales float8_e4m3fn tiled), the multiplier
    input_global_scale (float32 CUDA scalar)."""
    m, k = x.shape
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.zeros(scale_shape(m, k), device=x.device, dtype=torch.float8_e4m3fn)
    _check(_library().wgn_quantize(x.data_ptr(), m, k, _DTYPES[x.dtype], input_global_scale.data_ptr(), 1, 0, 0, q.data_ptr(), scales.data_ptr(), None, None, _stream(x.device)))
    return q, scales


def quantize_v2_into(q, x, scales, input_scale, hi_first=False, inverse_scale=False, alpha=None, alpha_out=None):
    """scaled_nvfp4_quant_v2_sm120(q, x, scales, input_scale, hi_first, inverse_scale) into given tensors; alpha_out (float32 [1], with alpha): alpha * input_scale,
    the GEMM's alpha formed by the same launch."""
    m, k = x.shape
    _check(_library().wgn_quantize(x.data_ptr(), m, k, _DTYPES[x.dtype], input_scale.data_ptr(), 2, hi_first, inverse_scale, q.data_ptr(), scales.data_ptr(), _ptr(alpha),
                             _ptr(alpha_out), _stream(x.device)))


def scaled_nvfp4_quant_v2(x, input_scale, hi_first=False, inverse_scale=False):
    """lightx2v_kernel.gemm.scaled_nvfp4_quant_v2: codes in either nibble order (hi_first: the even column in the high nibble), input_scale the multiplier or,
    with inverse_scale, the per-tensor decode scale s (multiplier 1 / max(s, 1e-8)); the scale padding is written."""
    m, k = x.shape
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty(scale_shape(m, k), device=x.device, dtype=torch.float8_e4m3fn)
    quantize_v2_into(q, x, scales, input_scale, hi_first, inverse_scale)
    return q, scales


def nvfp4_mm(out, a, b, scales_a, scales_b, alpha, bias=None, algo=-1):
    """out [m, n] (FP16 / BF16, contiguous) = alpha * a @ b.T (+ bias): nvfp4_mm_v2_sm120 / cutlass_scaled_nvfp4_mm_sm120's cuBLASLt matmul. a [m, k / 2], b [n, k / 2]
    codes, their tiled scales, alpha a float32 CUDA scalar; algo: an index into the heuristic's list (-1: its first)."""
    m, n, k = a.shape[0], b.shape[0], a.shape[1] * 2
    out_type, bias_type = _DTYPES[out.dtype], -1 if bias is None else _DTYPES[bias.dtype]
    key = (m, n, k, out_type, bias_type, algo, a.device.index)
    size = _workspaces.get(key)
    if size is None:
        size = _library().wgn_mm_workspace(m, n, k, out_type, bias_type, algo)
        _check(min(size, 0))
        _workspaces[key] = size
    workspace = torch.empty(size, dtype=torch.uint8, device=a.device) if size else None
    _check(_library().wgn_mm(out.data_ptr(), a.data_ptr(), b.data_ptr(), scales_a.data_ptr(), scales_b.data_ptr(), alpha.data_ptr(), _ptr(bias), m, n, k, out_type, bias_type,
                       algo, _ptr(workspace), size, _stream(a.device)))
    return out


def nvfp4_mm_algo_count(out, a, b, bias=None, limit=16):
    return _library().wgn_mm_algo_count(a.shape[0], b.shape[0], a.shape[1] * 2, _DTYPES[out.dtype], -1 if bias is None else _DTYPES[bias.dtype], limit)


def cutlass_scaled_nvfp4_mm(a, b, scales_a, scales_b, alpha, bias=None):
    """lightx2v_kernel.gemm.cutlass_scaled_nvfp4_mm: BF16 output."""
    return nvfp4_mm(torch.empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device), a, b, scales_a, scales_b, alpha, bias)


def swiglu_quantize(h, input_scale, hi_first=False, inverse_scale=False, alpha=None):
    """Rows [gate | value] of h (BF16 [m, 2 k], rows 16-byte aligned) -> the NVFP4 activations of silu(gate) * value as scaled_nvfp4_quant_v2 makes them from WanGP's
    BF16 SwiGLU (one rounding after the activation, one after the product), in one pass: (codes, scales, alpha * input_scale or None)."""
    m, k = h.shape[0], h.shape[1] // 2
    q = torch.empty((m, k // 2), device=h.device, dtype=torch.uint8)
    scales = torch.empty(scale_shape(m, k), device=h.device, dtype=torch.float8_e4m3fn)
    alpha_out = None if alpha is None else torch.empty(1, device=h.device, dtype=torch.float32)
    _check(_library().wgn_swiglu_quantize(h.data_ptr(), h.stride(0), m, k, input_scale.data_ptr(), hi_first, inverse_scale, q.data_ptr(), scales.data_ptr(), _ptr(alpha),
                                    _ptr(alpha_out), _stream(h.device)))
    return q, scales, alpha_out


def rms_modulate_supported(x):
    """Whether rms_modulate_quantize takes these rows: BF16 (m, d) with unit column stride, d a multiple of 16 from 1,024 to 16,384, rows 16-byte aligned."""
    return x.dtype == torch.bfloat16 and x.dim() == 2 and x.stride(1) == 1 and x.shape[1] % 16 == 0 and 1024 <= x.shape[1] <= 16384 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0


def rms_modulate_quantize(x, eps, scale, shift, span, input_scale, hi_first=False, inverse_scale=False, first=0, want_rows=False):
    """The weightless RMSNorm (eps) of rows x (BF16 [m, d]) times 1 + scale plus shift (FP32 [segments, d] views, segment (first + r) // span), with the roundings of
    WanGP's Triton row kernel (one rounding to BF16), then NVFP4 as scaled_nvfp4_quant_v2: (codes, scales, the BF16 rows or None)."""
    m, d = x.shape
    q = torch.empty((m, d // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty(scale_shape(m, d), device=x.device, dtype=torch.float8_e4m3fn)
    y = torch.empty((m, d), device=x.device, dtype=x.dtype) if want_rows else None
    _check(_library().wgn_rms_modulate_quantize(x.data_ptr(), x.stride(0), m, d, eps, scale.data_ptr(), shift.data_ptr(), scale.stride(0), shift.stride(0), max(span, 1), first,
                                          input_scale.data_ptr(), hi_first, inverse_scale, q.data_ptr(), scales.data_ptr(), _ptr(y), _stream(x.device)))
    return q, scales, y


def rms_modulate_quantize_many(x, eps, scale, shift, span, input_scales, hi_first=False, inverse_scale=False, first=0, want_rows=False):
    """rms_modulate_quantize for 1 to 4 input scales in one pass over x (the linears that read the same rows): ([(codes, scales) per input scale], the BF16 rows or None),
    each pair bit for bit rms_modulate_quantize's for its scale."""
    m, d = x.shape
    made = [(torch.empty((m, d // 2), device=x.device, dtype=torch.uint8), torch.empty(scale_shape(m, d), device=x.device, dtype=torch.float8_e4m3fn)) for _ in input_scales]
    y = torch.empty((m, d), device=x.device, dtype=x.dtype) if want_rows else None
    pointers = lambda tensors: (ctypes.c_void_p * len(tensors))(*[t.data_ptr() for t in tensors])
    _check(_library().wgn_rms_modulate_quantize_many(x.data_ptr(), x.stride(0), m, d, eps, scale.data_ptr(), shift.data_ptr(), scale.stride(0), shift.stride(0), max(span, 1),
                                                     first, pointers(input_scales), len(input_scales), hi_first, inverse_scale, pointers([q for q, _ in made]),
                                                     pointers([s for _, s in made]), _ptr(y), _stream(x.device)))
    return made, y


def routed_prefill(out, x, ids, probs, table, kind, intermediate, cap_gate=0.0, cap_up=0.0, tile_rows=0):
    """moe_ops routed_prefill: out [tokens, hidden] float32 / BF16 = the routed experts' sum (see lightx2v moe_prefill_sm120.cuh); x BF16 [tokens, hidden]; ids int32 / int64
    [tokens, topk]; probs float32; table int64 [experts, 6 (NVFP4) / 4 (MXFP8) or more]."""
    tokens, hidden = x.shape
    topk, experts = ids.shape[-1], table.shape[0]
    size = _library().wgn_moe_workspace(kind, tokens, hidden, intermediate, topk, experts, tile_rows, None)
    workspace = torch.empty(size, dtype=torch.uint8, device=x.device)
    _check(_library().wgn_moe_prefill(out.data_ptr(), out.dtype == torch.float32, x.data_ptr(), ids.data_ptr(), ids.dtype == torch.int64, probs.data_ptr(), table.data_ptr(), experts,
                                table.shape[1], kind, tokens, hidden, intermediate, topk, cap_gate, cap_up, tile_rows, workspace.data_ptr(), _stream(x.device)))
    return out


def inkling2_prefill(out, x, ids, probs, table, kind, cap_gate=0.0, cap_up=0.0, tile_rows=0):
    """moe_ops inkling2_prefill: routed_prefill of Inkling 2's intermediate size (1,152)."""
    return routed_prefill(out, x, ids, probs, table, kind, 1152, cap_gate, cap_up, tile_rows)


def quantize_rows(x, kind):
    """moe_ops quantize_rows: BF16 rows -> NVFP4 [codes, scales, outer] / MXFP8 [values, scales]."""
    rows, k = x.shape
    stride = _library().wgn_moe_scale_stride(k, kind)
    q = torch.empty((rows, k // 2 if kind == NVFP4 else k), dtype=torch.uint8, device=x.device)
    scales = torch.empty((rows, stride), dtype=torch.uint8, device=x.device)
    outer = torch.empty(rows if kind == NVFP4 else 0, dtype=torch.float32, device=x.device)
    _check(_library().wgn_moe_quantize_rows(x.data_ptr(), rows, k, kind, q.data_ptr(), scales.data_ptr(), outer.data_ptr() if kind == NVFP4 else None, _stream(x.device)))
    return [q, scales, outer] if kind == NVFP4 else [q, scales]


def nvfp4_relu2_decode(out, mid, x, ids, probabilities, table):
    """moe_ops nvfp4_relu2_decode (Nemotron Image experts: hidden 2,688, intermediate 1,856, 6 slots)."""
    parts = torch.empty((6, 2688), dtype=torch.float32, device=x.device)
    _check(_library().wgn_relu2_decode(out.data_ptr(), mid.data_ptr(), parts.data_ptr(), x.data_ptr(), ids.data_ptr(), ids.dtype == torch.int64, probabilities.data_ptr(),
                                 table.data_ptr(), table.shape[0], table.shape[1], _stream(x.device)))
