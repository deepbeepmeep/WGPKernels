# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
# The kernels are a port of qwengine's NVFP4 MoE decode / verify kernels (Apache License 2.0, https://github.com/satellitedown/qwengine; its license and notice:
# ../lmparts/qwengine/LICENSE and ../lmparts/qwengine/NOTICE).
"""NVFP4 routed experts (SwiGLU) of an LM's decoding pass or verification window on the tensor cores (moe.cu): each distinct expert of a pass read once for every token
routed to it, float32 results that depend only on a row's own token. The experts are read through a pointer table int64 [experts, 6 or more]: the addresses of an
expert's gate | up codes (rows interleaved), down codes, their E4M3 block scales and its two float32 factors (zero: an expert without a GPU copy, which adds nothing).
The library holds kernels for the (hidden, intermediate, top k) of shapes(); supported() tells whether a shape is among them. Launches go on PyTorch's current stream:
no allocation beyond the outputs, no host read, safe inside CUDA graphs. Compute capability 8.9 or later; CUDA only."""
import ctypes
import os
from pathlib import Path

import torch

ABI = 1
MAX_STAGE_ROWS = 8  # tokens of a staged pass (nvfp4_moe runs longer windows by groups of 8)
DEVICE, SHAPE, ARGUMENT = -1, -2, -3  # the library's error codes; a positive one is the CUDA error of its launches
_ERRORS = {DEVICE: "no CUDA device of compute capability 8.9 or later", SHAPE: "no kernels for experts of these (hidden, intermediate, top k): see supported()",
           ARGUMENT: "an argument out of its range (parts, stage, tokens of a staged pass, columns of the pointer table)"}
_lib = None
_failed = False


def default_library_path():
    """The library beside this file, or the file WGPKERNELS_MOE_LIBRARY names (a build under test)."""
    return Path(os.environ.get("WGPKERNELS_MOE_LIBRARY") or Path(__file__).with_name("wgp_moe.dll" if os.name == "nt" else "libwgp_moe.so"))


def load_library(path=None):
    global _lib
    lib = ctypes.CDLL(str(Path(path or default_library_path()).resolve()))
    if lib.wgm_abi() != ABI:
        raise RuntimeError("NVFP4 experts library ABI mismatch; rebuild it")
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wgm_supported.argtypes = [i, i, i]
    lib.wgm_shape.argtypes = [i, p]
    lib.wgm_nvfp4_moe.argtypes = [p] * 4 + [i] + [p] * 2 + [i] * 5 + [p]
    lib.wgm_nvfp4_moe_stage.argtypes = [p] * 4 + [i] + [p] * 2 + [i] * 6 + [p] * 4 + [i, p]
    _lib = lib
    return lib


def available():
    """Whether the library is there (the device is checked at each call: compute capability 8.9 or later)."""
    global _failed
    if _lib is None and not _failed:
        try:
            load_library()
        except OSError:
            _failed = True
    return _lib is not None


def supported(hidden, intermediate, topk):
    """Whether the library holds the kernels of experts of these sizes."""
    return available() and bool(_lib.wgm_supported(hidden, intermediate, topk))


def shapes():
    """The (hidden, intermediate, top k) the library holds kernels for."""
    found, sizes = [], (ctypes.c_int * 3)()
    while available() and _lib.wgm_shape(len(found), sizes):
        found.append(tuple(sizes))
    return tuple(found)


def _check(status):
    if status:
        raise RuntimeError(f"NVFP4 experts kernel launch failed ({status}: {_ERRORS.get(status, 'CUDA error')})")


def supports_nvfp4_moe():
    """Whether nvfp4_moe computes NVFP4 experts of decoding windows on the tensor cores (the shapes of supported(), compute capability 8.9 or later)."""
    return available()


def supports_nvfp4_moe_bf16_rows():
    """Whether nvfp4_moe takes bf16_rows (rows holding BF16 values read as one part)."""
    return available()


def nvfp4_moe(x, ids, probabilities, pointers, intermediate, out=None, parts=3, act=None, bf16_rows=False):
    """NVFP4 SwiGLU routed experts of up to 8 tokens a group on the tensor cores, each distinct expert of a window read once: float32 [tokens, hidden]. x float32
    [tokens, hidden]; ids [tokens, topk]; probabilities [tokens, topk]; pointers int64 [experts, 6]. parts 3: float32 activations as three exact BF16 parts; 2: two parts;
    1: rounded to BF16. bf16_rows: the rows of x hold BF16 values (a float32 copy of BF16 rows): read as one part, the same results for less work. Each row's result
    depends only on its own token. No host read: graph-safe."""
    tokens, hidden = x.shape
    topk = ids.shape[-1]
    x = x.float().contiguous()
    ids = ids.to(device=x.device, dtype=torch.int32).contiguous()
    probabilities = probabilities.to(device=x.device, dtype=torch.float32).contiguous()
    act = torch.empty((8 * topk, parts, intermediate), device=x.device, dtype=torch.bfloat16) if act is None else act
    out = torch.empty((tokens, hidden), device=x.device, dtype=torch.float32) if out is None else out
    _check((_lib or load_library()).wgm_nvfp4_moe(x.data_ptr(), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), pointers.shape[1], act.data_ptr(), out.data_ptr(),
                                                 tokens, hidden, intermediate, topk, parts + (10 if bf16_rows else 0), torch.cuda.current_stream(x.device).cuda_stream))
    return out


def supports_nvfp4_moe_stages():
    """Whether nvfp4_moe_stage exists (the two launches of nvfp4_moe apart, BF16 rows, the routing counts and the write into the residual streams)."""
    return available()


def nvfp4_moe_stage(stage, x, ids, probabilities, pointers, intermediate, act, out=None, parts=3, bf16_rows=False, counts=None, state=None, weights=None, shared=None):
    """One stage of nvfp4_moe for a pass of at most 8 tokens: 1 the gate / up launch, 2 the down launch, 3 both; the caller may queue between them what the second reads.
    x: float32 [tokens, hidden] (bf16_rows: holding BF16 values) or BF16 [tokens, hidden], read as it is; ids int32 [tokens, topk] and probabilities float32 [tokens, topk],
    contiguous; act: BF16 scratch [8 * topk, parts, intermediate] shared by the two stages. counts (stage 1): int32 [experts], counts[expert] += the pairs routed to it.
    state (stage 2): float32 [tokens, streams * hidden] with weights float32 [tokens, streams] and shared float32 [tokens, hidden]: state += (the experts' sum + shared) *
    weights in place, nothing written to out. No host read: graph-safe."""
    tokens, hidden = x.shape
    rows = 2 if x.dtype == torch.bfloat16 else int(bf16_rows)
    address = lambda tensor: None if tensor is None else tensor.data_ptr()
    _check((_lib or load_library()).wgm_nvfp4_moe_stage(x.data_ptr(), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), pointers.shape[1], act.data_ptr(), address(out), tokens,
                                                       hidden, intermediate, ids.shape[-1], parts + 10 * rows, stage, address(counts), address(state), address(weights), address(shared),
                                                       0 if weights is None else weights.shape[1], torch.cuda.current_stream(x.device).cuda_stream))
    return out
