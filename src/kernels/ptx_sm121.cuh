#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace titanverse::kernels {

// ==================== Blackwell sm_121a Hardware Conversions ====================
// Adapted from Basalt (fp4_cvt.cuh) & Infernix SM121 kernels.

// Decode 8 packed NVFP4 E2M1 codes (1 uint32_t = 4 bytes) into 4 exact half2 registers.
// Byte j: low nibble = element 2j, high nibble = element 2j+1.
__device__ __forceinline__ void e2m1x8_to_f16x2(uint32_t w, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        " cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        " cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
}

// Decode 4 packed FP8 E4M3 codes (1 uint32_t) into 2 exact half2 registers.
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
        " cvt.rn.f16x2.e4m3x2 %0, h0;\n"
        " cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi)
        : "r"(w));
}

// Decode 2 packed FP8 E4M3 bytes (low 16 bits) into float2 (single PTX instruction!)
__device__ __forceinline__ float2 e4m3x2_to_float2(uint16_t raw2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Decode single FP8 E4M3 byte to float (exact)
__device__ __forceinline__ float e4m3_to_float(uint8_t b) {
    uint16_t raw2 = static_cast<uint16_t>(b);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

// Fast BF16x2 -> float2
__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t raw) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

// BF16x2 -> FP16x2 (exact for all BF16 values with |x| <= 65504 since FP16 has 10 mantissa bits vs BF16 7)
__device__ __forceinline__ uint32_t bf16x2_to_h2_u32(uint32_t raw) {
    float2 f = bf16x2_to_f2(raw);
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t bf16x2_scaled_to_h2_u32(uint32_t raw, float inv_scale) {
    float2 f = bf16x2_to_f2(raw);
    __half2 h = __floats2half2_rn(f.x * inv_scale, f.y * inv_scale);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Native SM121 half2 dot of 8 decoded E2M1 weights against 4 packed half2 activations (uint4)
__device__ __forceinline__ __half2 hmul2_e2m1x8(const uint32_t (&d)[4], const uint4& xv) {
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&d[0]), *reinterpret_cast<const __half2*>(&xv.x));
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[1]), *reinterpret_cast<const __half2*>(&xv.y), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[2]), *reinterpret_cast<const __half2*>(&xv.z), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[3]), *reinterpret_cast<const __half2*>(&xv.w), acc);
    return acc;
}

__device__ __forceinline__ __half2 hfma2_e2m1x8(const uint32_t (&d)[4], const uint4& xv, __half2 acc) {
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[0]), *reinterpret_cast<const __half2*>(&xv.x), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[1]), *reinterpret_cast<const __half2*>(&xv.y), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[2]), *reinterpret_cast<const __half2*>(&xv.z), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d[3]), *reinterpret_cast<const __half2*>(&xv.w), acc);
    return acc;
}

// Cooperative 1-pass load of BF16 [total_elems] into half2 SMEM with zero-cost power-of-2 overflow guard.
template <int kThreads>
__device__ __forceinline__ float load_bf16_to_h2_smem(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ sx_h2,
    int total_elems,
    unsigned int* s_max_u16)
{
    const int tid = threadIdx.x;
    if (tid == 0) *s_max_u16 = 0;
    __syncthreads();

    const int total_u4 = total_elems >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_u4 = reinterpret_cast<uint4*>(sx_h2);
    uint32_t local_max = 0;
    for (int i = tid; i < total_u4; i += kThreads) {
        uint4 v = x_u4[i];
        uint32_t m0 = max(v.x & 0x7FFFu, (v.x >> 16) & 0x7FFFu);
        uint32_t m1 = max(v.y & 0x7FFFu, (v.y >> 16) & 0x7FFFu);
        uint32_t m2 = max(v.z & 0x7FFFu, (v.z >> 16) & 0x7FFFu);
        uint32_t m3 = max(v.w & 0x7FFFu, (v.w >> 16) & 0x7FFFu);
        local_max = max(local_max, max(max(m0, m1), max(m2, m3)));
        uint4 h;
        h.x = bf16x2_to_h2_u32(v.x);
        h.y = bf16x2_to_h2_u32(v.y);
        h.z = bf16x2_to_h2_u32(v.z);
        h.w = bf16x2_to_h2_u32(v.w);
        sx_u4[i] = h;
    }
    if (local_max > 0x4380u) {
        atomicMax(s_max_u16, local_max);
    }
    __syncthreads();

    unsigned int max_bf = *s_max_u16;
    if (__builtin_expect(max_bf != 0, 0)) {
        int shift = (max_bf < 0x7F80u) ? ((int)(max_bf >> 7) - 127 - 5) : 0;
        if (shift < 0) shift = 0;
        float x_scale = ldexpf(1.0f, shift);
        float inv_scale = ldexpf(1.0f, -shift);
        for (int i = tid; i < total_u4; i += kThreads) {
            uint4 v = x_u4[i];
            uint4 h;
            h.x = bf16x2_scaled_to_h2_u32(v.x, inv_scale);
            h.y = bf16x2_scaled_to_h2_u32(v.y, inv_scale);
            h.z = bf16x2_scaled_to_h2_u32(v.z, inv_scale);
            h.w = bf16x2_scaled_to_h2_u32(v.w, inv_scale);
            sx_u4[i] = h;
        }
        __syncthreads();
        return x_scale;
    }
    return 1.0f;
}

// Streaming / L2-prefetched global loads tuned for GB10 LPDDR5X (24MB L2, 273 GB/s)
__device__ __forceinline__ uint4 ld_global_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_global_nc_l2_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_global_nc_l2_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_global_nc_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// Warp reductions
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Exact Mistral 5 Nano Clamped ReLU²: relu(limit * tanh(x / limit))^2
__device__ __forceinline__ float clamped_relu2_f32(float x, float limit, float inv_limit) {
    if (x <= 0.0f) return 0.0f;
    float c = limit * tanhf(x * inv_limit);
    __nv_bfloat16 c_bf = __float2bfloat16(c);
    float cf = __bfloat162float(c_bf);
    return cf * cf;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// UE8M0 upward power-of-2 scale from amax (exact match to Mistral DSA indexer & FP8 KV cache)
__device__ __forceinline__ float ue8m0_scale_from_amax(float amax, float amax_floor, float fp8_max) {
    float a = fmaxf(amax, amax_floor);
    float s = a / fp8_max;
    uint32_t bits = __float_as_uint(s);
    bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

}  // namespace titanverse::kernels
