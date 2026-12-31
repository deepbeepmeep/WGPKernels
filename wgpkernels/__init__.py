# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""GPU kernels for WanGP, built ahead of time into C ABI libraries loaded with ctypes (no dependency on a PyTorch or CUDA toolkit
version at run time; PyTorch supplies the tensors and the current stream).

Kernel families:
- wgpkernels.int4: W4A4 and W4A8 linears with signed INT4 weights, FP16 scales per 64 values and FP32 accumulation.
- wgpkernels.int8: INT8 weight linears (Quanto INT8 and ConvRot checkpoints) and W4A8 linears (4-bit weights decoded to their INT8 values inside the GEMM).
- wgpkernels.fp8: FP8 (E4M3) block-scaled linears for FP8 checkpoints (DeepGEMM / CUTLASS GemmBlockwise semantics).
- wgpkernels.ops: AdaLN, PixelNorm + SiLU, FP32-accumulating valid Conv3D (CUDA).
- wgpkernels.attn: block-sparse INT8-QK attention over 64-token tiles for WanGP's VSA (CUDA, SageAttention / SpargeAttn-derived).
- wgpkernels.qtip: QTIP expert decoding, H256 and routed INT8 tensor-core projections (CUDA).
- wgpkernels.experts: routed experts of GGUF checkpoints on INT8 tensor cores, for passes of many tokens (CUDA).
- wgpkernels.moe: NVFP4 routed experts of an LM's decoding and verification passes on BF16 tensor cores (CUDA).
- wgpkernels.lmparts: LM decoding and verification kernels (row-scaled FP8 linears, hyper-connections, Gated DeltaNet, drafter, token selection) for
  RTX 50 and RTX 40, from qwengine (Apache License 2.0, lmparts/qwengine/NOTICE).
- wgpkernels.fp8rows: row-scaled FP8 linears of any width for the 1 to 16 rows of an LM's decoding pass (CUDA, RTX 50).
- wgpkernels.nvfp4: NVFP4 linears (activation quantizers, block-scaled FP4 GEMM), producers of NVFP4 activations fused with a SwiGLU or an RMSNorm and
  modulation, and routed NVFP4 / MXFP8 experts, for RTX 50 and RTX Spark, from LightX2V's lightx2v_kernel (Apache License 2.0, nvfp4/lightx2v/LICENSE).
"""
__version__ = "1.10.0"
verbose_level = 1  # At 2 and above the autotuners report their searches and selected configurations.
