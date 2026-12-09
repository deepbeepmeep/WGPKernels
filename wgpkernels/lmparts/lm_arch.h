// Copyright (c) 2026 DeepBeepMeep - Apache License 2.0 (see LICENSE.txt)
// The GPU architectures of the LM decoding parts. The reference's kernels are written for RTX 50 (sm_120a) and that image holds them as they are, as does the RTX Spark
// image (sm_121a, built where the nvcc targets it); the library also holds an image for RTX 40 (sm_89), which differs where sm_89 has no instruction for what the reference does:
//   - no dependent launches (griddepcontrol, sm_90): pdl_trigger() / pdl_wait() compile to nothing and the launches are ordinary ones (every read then follows the
//     previous kernel, as in an eager pass of the reference);
//   - no clusters of CTAs (sm_90): the read side of a hyper-connection runs the four CTAs of a cluster as four passes of one CTA, the same sums in the same order;
//   - an FP8 x FP8 tensor-core product is summed in a 22-bit float there (1 + 8 + 13 bits): each instruction starts from zero and its result is added to FP32 registers;
//   - no FP4 block-scale product nor E2M1 conversion (sm_100 / sm_120): the routed NVFP4 experts are not available (capabilities()).
// Device code is compiled once per architecture (WGL_SM90, WGL_BLACKWELL below); host code is compiled once and asks which image the current device runs.
#pragma once

#include <cuda_runtime.h>

#include <atomic>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900  // the host pass reads the reference's code
#define WGL_SM90 1
#else
#define WGL_SM90 0
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000
#define WGL_BLACKWELL 1
#else
#define WGL_BLACKWELL 0
#endif

namespace wgl {

// The image a device of this compute capability runs: 121, 120, 89, or 0 (none). Machine code runs on its own architecture; a test library of PTX (WGL_PTX) is compiled
// by the device when it loads it, from the newest architecture it can take. WGL_IMAGE_<arch>: the architectures the library was built for (wgpkernels.build).
// 121 (RTX Spark / DGX Spark): the RTX 50 code compiled for sm_121a (sm_120a machine code does not load there).
inline int image_of(int major, int minor) {
    const int capability = major * 10 + minor;
#if defined(WGL_IMAGE_121) && !defined(WGL_PTX)
    if (capability == 121) return 121;
#endif
#if defined(WGL_IMAGE_120)
#if defined(WGL_PTX)
    if (capability >= 120) return 120;
#else
    if (capability == 120) return 120;
#endif
#endif
#if defined(WGL_IMAGE_89)
#if defined(WGL_PTX)
    if (capability >= 89) return 89;
#else
    if (capability == 89) return 89;
#endif
#endif
    return 0;
}

// The image of the calling thread's current device, read from the driver once per device.
inline int image() {
    constexpr int kDevices = 64;
    static std::atomic<int> images[kDevices];  // image + 1; 0: not read yet
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kDevices) return 0;
    int known = images[device].load(std::memory_order_relaxed);
    if (known == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return 0;
        known = image_of(major, minor) + 1;
        images[device].store(known, std::memory_order_relaxed);
    }
    return known - 1;
}

// Whether the current device's image holds the reference's sm_90 forms: dependent launches (the launch attribute is set for those devices only) and clusters.
inline bool sm90() { return image() >= 90; }

}  // namespace wgl
