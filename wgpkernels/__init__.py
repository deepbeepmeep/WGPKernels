# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""GPU kernels for WanGP, built ahead of time into C ABI libraries loaded with ctypes (no dependency on a PyTorch or CUDA toolkit
version at run time; PyTorch supplies the tensors and the current stream).

Kernel families:
- wgpkernels.int8: INT8 weight linears (Quanto INT8 and ConvRot checkpoints).
- wgpkernels.fp8: FP8 (E4M3) block-scaled linears for FP8 checkpoints (DeepGEMM / CUTLASS GemmBlockwise semantics).
- wgpkernels.ops: AdaLN, PixelNorm + SiLU, FP32-accumulating valid Conv3D (CUDA).
- wgpkernels.attn: block-sparse INT8-QK attention over 64-token tiles for WanGP's VSA (CUDA, SageAttention / SpargeAttn-derived).
- wgpkernels.experts: routed experts of GGUF checkpoints on INT8 tensor cores, for passes of many tokens (CUDA).
- wgpkernels.moe: NVFP4 routed experts of an LM's decoding and verification passes on BF16 tensor cores (CUDA).
- wgpkernels.lmparts: LM decoding and verification kernels (row-scaled FP8 linears, hyper-connections, Gated DeltaNet, drafter, token selection) for
  RTX 50 and RTX 40, from qwengine (Apache License 2.0, lmparts/qwengine/NOTICE).
- wgpkernels.fp8rows: row-scaled FP8 linears of any width for the 1 to 16 rows of an LM's decoding pass (CUDA, RTX 50).
"""
__version__ = "1.6.0"
verbose_level = 1  # At 2 and above the autotuners report their searches and selected configurations.
