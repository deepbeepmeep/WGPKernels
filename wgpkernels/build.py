# Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
"""Ahead-of-time build of the kernel libraries, written next to their sources:
python -m wgpkernels.build [--library int8] [--arch 120] [--output PATH] [--verbose]
LM decoding parts: python -m wgpkernels.build --library lmparts [--work FOLDER] [--arch 120a,121a,89] [--ptx]
AMD (HIP): python -m wgpkernels.build --hip <ROCm SDK root, holding bin/hipcc> [--arch gfx1201]"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
# SASS for every listed architecture plus PTX for the newest, so later GPUs JIT once. Turing (sm_75) runs the INT8 kernels with synchronous copies and m8n8k16 MMAs,
# and the FP8 kernels on E4M3 decoded to FP16 (E4M3 tensor cores from sm_89); the activation / convolution, VSA attention and experts libraries need SM80.
DEFAULT_ARCHS = "all"
MIN_ARCH = {"int4": 75, "int8": 75, "w4": 75, "qtip": 75, "ops": 80, "attn": 80, "fp8": 75, "experts": 80, "fp8rows": 120, "moe": 89, "nvfp4": 120}  # fp8rows: its E4M3 conversions and launch choices were written on RTX 50; moe: its E4M3 scale conversions
FEATURE_ARCHS = {"moe": (100, 120, 121), "nvfp4": (120, 121)}  # images built for the architecture-specific feature set (sm_120a ...), which run on that architecture only: moe's E2M1 conversions
IMAGE_ONLY = {"nvfp4"}  # no PTX for later GPUs: nvfp4 is made of architecture-specific code (E2M1 conversions, block-scaled MMA) for sm_120a / sm_121a only
LINK = {"nvfp4": ["-lcublasLt"]}  # nvfp4's GEMM: cuBLASLt's block-scaled matmul, the library PyTorch loads
DEFAULT_HIP_ARCHS = "gfx1200,gfx1201"  # RDNA4: the AMD targets need rocWMMA's gfx12 WMMA
# library name -> CUDA source, relative to the package
LIBRARIES = {"int4": "int4/int4_gemm.cu", "int8": "int8/int8_gemm.cu", "w4": "int8/w4.cu", "qtip": "qtip/qtip.cu", "ops": "ops/ops.cu", "attn": "attn/attn.cu", "fp8": "fp8/fp8_gemm.cu", "experts": "experts/experts.cu", "fp8rows": "fp8rows/fp8_rows.cu", "moe": "moe/moe.cu", "nvfp4": "nvfp4/nvfp4.cu"}


def library_file(name):
    source = PACKAGE / LIBRARIES[name]
    binary_name = 'ops_v2' if name == 'ops' else name
    return source.with_name(f"wgp_{binary_name}.dll" if os.name == "nt" else f"libwgp_{binary_name}.so")


def _msvc_environment():
    env = os.environ.copy()
    if shutil.which("cl"):
        return env
    program_files = Path(os.environ["ProgramFiles(x86)"])
    # the newest Visual Studio that nvcc accepts (2019 to 2022): a newer one beside it fails nvcc's host compiler check
    install = Path(subprocess.check_output([str(program_files / "Microsoft Visual Studio/Installer/vswhere.exe"), "-latest", "-version", "[16.0,18.0)", "-products", "*",
                                            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip())
    version = lambda path: tuple(int(part) for part in path.name.split("."))
    vc = max((install / "VC/Tools/MSVC").iterdir(), key=version)
    sdk = program_files / "Windows Kits/10"
    sdk_version = max((sdk / "Include").iterdir(), key=version).name
    env["PATH"] = f"{vc / 'bin/Hostx64/x64'}{os.pathsep}{env['PATH']}"
    env["INCLUDE"] = ";".join(str(p) for p in [vc / "include", *(sdk / "Include" / sdk_version / part for part in ("ucrt", "shared", "um"))])
    env["LIB"] = ";".join(str(p) for p in [vc / "lib/x64", *(sdk / "Lib" / sdk_version / part / "x64" for part in ("ucrt", "um"))])
    return env


def build(name="int8", archs=DEFAULT_ARCHS, output=None, nvcc="nvcc", verbose=False):
    if archs == "all":
        codes = subprocess.check_output([nvcc, "--list-gpu-code"], text=True)
        archs = ",".join(code for code in re.findall(r"^sm_(\d+)$", codes, re.MULTILINE) if int(code) >= MIN_ARCH[name])
    archs = sorted({int(a) for a in str(archs).split(",")})
    target = Path(output or library_file(name)).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = [f"-gencode=arch=compute_{a}{f},code=sm_{a}{f}" for a in archs for f in ("a" if a in FEATURE_ARCHS.get(name, ()) else "",)]
    flags += [] if name in IMAGE_ONLY else [f"-gencode=arch=compute_{archs[-1]},code=compute_{archs[-1]}"]
    # Static CUDA runtime and C runtime: the library depends on the driver only, not on a PyTorch or toolkit version.
    # Linux: hidden symbols except the API, so that no template static (GNU unique) is shared with another copy of the library.
    flags += ["-Xcompiler", "/MT" if os.name == "nt" else "-fPIC,-fvisibility=hidden", "--cudart", "static", "--threads", "0"]  # architectures in parallel
    flags += ["--compress-mode", "balance"]  # compressed device code, as CUDA 13 does by default (CUDA 12.8 otherwise doubles the size)
    if name in LINK:  # a C++ library (the plans of the GEMM): its runtime linked in and hidden on Linux, as lmparts's
        flags += LINK[name] + ([] if os.name == "nt" else ["-Xcompiler", "-static-libstdc++,-static-libgcc", "-Xlinker", "--exclude-libs,ALL"])
    if verbose:
        flags += ["-Xptxas", "-v"]
    env = _msvc_environment() if os.name == "nt" else os.environ.copy()
    with tempfile.TemporaryDirectory(prefix="wgpkernels-build-") as work:
        built = Path(work) / target.name
        subprocess.run([nvcc, "-shared", "-O3", "-std=c++17", "-lineinfo", *flags, LIBRARIES[name], "-o", str(built)], cwd=PACKAGE, env=env, check=True)  # a relative source: its full path stays out of the library
        shutil.copyfile(built, target)
    return target


# lmparts: the decoding kernels of qwengine (lmparts/qwengine/src: C++20, written for sm_120a) behind the C interface of lmparts/lm_parts.cu. One library holds the
# code of RTX 50 (sm_120a: the reference's kernels as they are), of RTX Spark (sm_121a: the same code, built where the nvcc targets it: CUDA 12.9 and later) and of
# RTX 40 (sm_89: what lmparts/lm_arch.h says of that image).
LMPARTS_SOURCES = ("lm_parts.cu", "qwengine/src/kernels/linear/linear_fp8.cpp", "qwengine/src/kernels/linear/linear_bf16.cu", "qwengine/src/kernels/linear/fp8/fp8_a8.cu",
                   "qwengine/src/kernels/linear/fp8/shapes/*.cu", "qwengine/src/kernels/gr/gr.cu", "qwengine/src/kernels/moe/moe_decode.cu", "qwengine/src/kernels/dflash/dflash.cu",
                   "qwengine/src/kernels/gdn/conv.cu", "qwengine/src/kernels/gdn/norm.cu", "qwengine/src/kernels/gdn/recurrent.cu", "qwengine/src/kernels/gdn/prefill.cu",
                   "qwengine/src/kernels/gdn/storage.cpp", "qwengine/src/kernels/head/sampling.cu", "qwengine/src/kernels/head/speculative_round.cu", "qwengine/src/kernels/head/argmax.cu")
LMPARTS_ARCHS = "120a,121a,89"


def lmparts_file():
    return PACKAGE / "lmparts" / ("wgp_lmparts.dll" if os.name == "nt" else "libwgp_lmparts.so")


def build_lmparts(output=None, nvcc="nvcc", work=None, jobs=6, verbose=False, archs=None, ptx=False):
    """Builds the lmparts library: every source to an object in `work` (kept between builds, a folder per set of architectures: only the sources changed since are compiled
    again), then the link. archs: LMPARTS_ARCHS less those the nvcc cannot target when not given (CUDA 12.8 has no sm_121a: its library holds no RTX Spark image); given
    ones are built as listed. ptx: the PTX of the architectures in place of their machine code, a test library that a later GPU compiles when it loads it (the way to run
    the sm_89 code on an RTX 50: `--arch 89 --ptx`)."""
    from concurrent.futures import ThreadPoolExecutor
    root = PACKAGE / "lmparts"
    if archs is None:
        listed = set(re.findall(r"^sm_(\d+)$", subprocess.check_output([nvcc, "--list-gpu-code"], text=True), re.MULTILINE))
        archs = ",".join(arch for arch in LMPARTS_ARCHS.split(",") if arch.rstrip("a") in listed)
        if archs != LMPARTS_ARCHS:
            print(f"lmparts: architectures {archs} (this nvcc cannot target the others of {LMPARTS_ARCHS})")
    archs = [arch.strip() for arch in str(archs).split(",")]
    sources = [path for pattern in LMPARTS_SOURCES for path in sorted(root.glob(pattern))]
    headers = max(path.stat().st_mtime for path in root.rglob("*") if path.suffix in (".h", ".cuh"))
    target = Path(output or lmparts_file()).resolve()
    work = Path(work or tempfile.mkdtemp(prefix="wgpkernels-lmparts-")) / "_".join(("ptx" if ptx else "sm") + arch for arch in archs)
    work.mkdir(parents=True, exist_ok=True)
    env = _msvc_environment() if os.name == "nt" else os.environ.copy()
    flags = ["-O3", "-std=c++20", "--expt-relaxed-constexpr", *(f"-gencode=arch=compute_{arch},code={'compute' if ptx else 'sm'}_{arch}" for arch in archs),
             *(f"-DWGL_IMAGE_{arch.rstrip('a')}" for arch in archs), *(["-DWGL_PTX"] if ptx else []),  # the host code's view of the images (lm_arch.h)
             "-I", "qwengine/src", "-I", ".", "-DNDEBUG", "-DNOMINMAX", "-DQWENGINE_E2M1_VIA_F16",  # the last: NVFP4 codes decoded through FP16 (CUDA 13.1's ptxas has no E2M1 conversion)
             "-Xcompiler", f"/MT,/Zc:preprocessor,/EHsc,/d1trimfile:{root}{os.sep}" if os.name == "nt" else "-fPIC,-fvisibility=hidden"]  # /d1trimfile: __FILE__ relative to the library folder (MSVC makes it a full path)
    if verbose:
        flags += ["-Xptxas", "-v"]

    def compile_one(source):
        obj = work / (source.relative_to(root).as_posix().replace("/", "_") + (".obj" if os.name == "nt" else ".o"))
        if not obj.exists() or obj.stat().st_mtime < max(source.stat().st_mtime, headers):
            subprocess.run([nvcc, "-c", *flags, source.relative_to(root).as_posix(), "-o", str(obj)], cwd=root, env=env, check=True)  # relative sources and include folders: no local path in the messages
        return obj

    with ThreadPoolExecutor(jobs) as pool:
        objects = list(pool.map(compile_one, sources))
    built = work / target.name
    # Linux: the C++ runtime linked in and hidden, so that the library asks nothing of the system's libstdc++ (its version follows the distribution)
    runtime = [] if os.name == "nt" else ["-Xcompiler", "-static-libstdc++,-static-libgcc", "-Xlinker", "--exclude-libs,ALL", "-Xlinker", "--strip-debug"]
    subprocess.run([nvcc, "-shared", "--cudart", "static", *flags, *runtime, *map(str, objects), "-o", str(built)], cwd=work, env=env, check=True)
    shutil.copyfile(built, target)
    return target


def build_hip(name="int8", archs=DEFAULT_HIP_ARCHS, output=None, rocm=None, verbose=False):
    """HIP build with the ROCm SDK's hipcc (one --offload-arch per GPU); the library links the HIP runtime that ROCm PyTorch loads."""
    if name == "ops":
        raise ValueError("The ops library uses NVIDIA WMMA; use the independent Triton/PyTorch operations on HIP")
    if name == "attn":
        raise ValueError("The VSA attention library is CUDA-only (SageAttention-derived PTX); WanGP falls back to its Triton path on HIP")
    if name in ("int4", "w4", "qtip", "experts", "fp8rows", "moe", "nvfp4"):
        raise ValueError(f"The {name} library has no HIP build")
    rocm = Path(rocm)
    target = Path(output or library_file(name)).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = [f"--offload-arch={arch}" for arch in str(archs).split(",")]
    flags += [f"--rocm-path={rocm}", f"--rocm-device-lib-path={rocm / 'lib/llvm/amdgcn/bitcode'}"] + ([] if os.name == "nt" else ["-fPIC", "-fvisibility=hidden"])
    flags += shlex.split(os.environ.get("WGPKERNELS_HIP_FLAGS", ""))  # e.g. an older glibc sysroot and its libstdc++ headers on Linux
    if verbose:
        flags += ["-Rpass-analysis=kernel-resource-usage"]
    env = _msvc_environment() if os.name == "nt" else os.environ.copy()
    env.update(HIP_PATH=str(rocm), ROCM_PATH=str(rocm), HIP_PLATFORM="amd")
    env["PATH"] = os.pathsep.join([str(rocm / "lib/llvm/bin"), str(rocm / "bin"), env["PATH"]])
    hipcc = rocm / "bin" / ("hipcc.exe" if os.name == "nt" else "hipcc")
    with tempfile.TemporaryDirectory(prefix="wgpkernels-build-") as work:
        built = Path(work) / target.name
        subprocess.run([str(hipcc), "-shared", "-O3", "-std=c++17", *flags, "-x", "hip", LIBRARIES[name], "-o", str(built)], cwd=PACKAGE, env=env, check=True)
        shutil.copyfile(built, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="int8", choices=sorted(LIBRARIES) + ["lmparts"])
    parser.add_argument("--work", type=Path, default=None, help="lmparts: the folder of its objects, kept between builds")
    parser.add_argument("--arch", default=None, help="all supported targets (default: SM75+ for int4 / int8 / fp8, SM80+ for ops / attn; for lmparts 120a,121a,89 less what the nvcc cannot target), comma separated SM versions (CUDA), or gfx targets (HIP)")
    parser.add_argument("--ptx", action="store_true", help="lmparts: a test library of PTX for the architectures of --arch (e.g. --arch 89: the RTX 40 code, run by a later GPU)")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--hip", default=None, help="ROCm SDK root: build for AMD GPUs with its hipcc")
    parser.add_argument("--verbose", action="store_true", help="print register and shared memory usage")
    args = parser.parse_args()
    if args.library == "lmparts":
        print(f"Built {build_lmparts(args.output, args.nvcc, args.work, verbose=args.verbose, archs=args.arch, ptx=args.ptx)}")
    elif args.hip:
        print(f"Built {build_hip(args.library, args.arch or DEFAULT_HIP_ARCHS, args.output, args.hip, args.verbose)}")
    else:
        print(f"Built {build(args.library, args.arch or DEFAULT_ARCHS, args.output, args.nvcc, args.verbose)}")


if __name__ == "__main__":
    main()
