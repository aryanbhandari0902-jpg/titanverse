#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <cmath>

namespace titanverse::kernels {
namespace {

// E2M1 quantization of a single normalized float to 4-bit code [0..15]
// Exact E2M1 positive levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
// Midpoints (RTNE): 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
__device__ __forceinline__ uint8_t float_to_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    if (a < 0.25f) mag = 0;
    else if (a <= 0.75f) mag = (a == 0.25f) ? 0 : (a == 0.75f ? 2 : 1);
    else if (a < 1.25f) mag = 2;
    else if (a <= 1.75f) mag = (a == 1.25f) ? 2 : (a == 1.75f ? 4 : 3);
    else if (a < 2.5f) mag = 4;
    else if (a <= 3.5f) mag = (a == 2.5f) ? 4 : (a == 3.5f ? 6 : 5);
    else if (a < 5.0f) mag = 6;
    else mag = 7;
    return sign | mag;
}

__global__ void quantize_bf16_to_fp8_per_row_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;
    __shared__ float smax[kWarps];

    const __nv_bfloat16* srow = src + (int64_t)row * cols;
    uint8_t* drow = dst_fp8 + (int64_t)row * cols;

    float amax = 0.0f;
    const int nvec = cols / 8;
    const uint4* svec = reinterpret_cast<const uint4*>(srow);
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 v = svec[i];
        float2 f0 = bf16x2_to_f2(v.x);
        float2 f1 = bf16x2_to_f2(v.y);
        float2 f2 = bf16x2_to_f2(v.z);
        float2 f3 = bf16x2_to_f2(v.w);
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    for (int c = nvec * 8 + tid; c < cols; c += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(srow[c])));
    }

    amax = warp_max(amax);
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < kWarps) ? smax[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) {
            float sc = (m > 0.0f) ? (m / 448.0f) : 1.0f;
            smax[0] = sc;
            dst_scales[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / smax[0];

    uint2* dvec = reinterpret_cast<uint2*>(drow);
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 v = svec[i];
        float2 f0 = bf16x2_to_f2(v.x);
        float2 f1 = bf16x2_to_f2(v.y);
        float2 f2 = bf16x2_to_f2(v.z);
        float2 f3 = bf16x2_to_f2(v.w);
        uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_sc, f0.y * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_sc, f1.y * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_sc, f2.y * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_sc, f3.y * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint2 out;
        out.x = (uint32_t)p0 | ((uint32_t)p1 << 16);
        out.y = (uint32_t)p2 | ((uint32_t)p3 << 16);
        dvec[i] = out;
    }
    for (int c = nvec * 8 + tid; c < cols; c += blockDim.x) {
        float val = __bfloat162float(srow[c]) * inv_sc;
        drow[c] = (uint8_t)__nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void reduce_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t numel,
    float* __restrict__ out_amax)
{
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t nvec = numel / 8;
    const uint4* svec = reinterpret_cast<const uint4*>(src);

    float amax = 0.0f;
    for (int64_t i = tid; i < nvec; i += stride) {
        uint4 v = svec[i];
        float2 f0 = bf16x2_to_f2(v.x);
        float2 f1 = bf16x2_to_f2(v.y);
        float2 f2 = bf16x2_to_f2(v.z);
        float2 f3 = bf16x2_to_f2(v.w);
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    amax = warp_max(amax);
    __shared__ float smax[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smax[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0 && m > 0.0f) {
            // Positive float atomicMax via uint32 bitcast
            atomicMax(reinterpret_cast<uint32_t*>(out_amax), __float_as_uint(m));
        }
    }
}

// One thread per 16-element NVFP4 block!
__global__ void quantize_bf16_to_nvfp4_blocks_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales,
    float global_scale,
    int64_t num_blocks)
{
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;

    const uint4* svec = reinterpret_cast<const uint4*>(src + b * 16);
    uint4 v0 = svec[0];
    uint4 v1 = svec[1];
    float vals[16];
    float2 p;
    p = bf16x2_to_f2(v0.x); vals[0] = p.x; vals[1] = p.y;
    p = bf16x2_to_f2(v0.y); vals[2] = p.x; vals[3] = p.y;
    p = bf16x2_to_f2(v0.z); vals[4] = p.x; vals[5] = p.y;
    p = bf16x2_to_f2(v0.w); vals[6] = p.x; vals[7] = p.y;
    p = bf16x2_to_f2(v1.x); vals[8] = p.x; vals[9] = p.y;
    p = bf16x2_to_f2(v1.y); vals[10] = p.x; vals[11] = p.y;
    p = bf16x2_to_f2(v1.z); vals[12] = p.x; vals[13] = p.y;
    p = bf16x2_to_f2(v1.w); vals[14] = p.x; vals[15] = p.y;

    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(vals[i]));

    float raw_scale = (global_scale > 0.0f) ? (bmax / (6.0f * global_scale)) : 0.0f;
    uint8_t sc_fp8 = (uint8_t)__nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
    float eff_scale = e4m3_to_float(sc_fp8) * global_scale;
    float inv_scale = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

    dst_scales[b] = sc_fp8;
    uint8_t* out = dst_codes + b * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = float_to_e2m1(vals[2 * i] * inv_scale);
        uint8_t hi = float_to_e2m1(vals[2 * i + 1] * inv_scale);
        out[i] = lo | (hi << 4);
    }
}

}  // namespace

void quantize_bf16_to_fp8_per_row(
    const __nv_bfloat16* src, uint8_t* dst_fp8, float* dst_scales,
    int rows, int cols, cudaStream_t stream)
{
    quantize_bf16_to_fp8_per_row_kernel<<<rows, 256, 0, stream>>>(src, dst_fp8, dst_scales, rows, cols);
}

void quantize_bf16_to_nvfp4(
    const __nv_bfloat16* src, uint8_t* dst_codes, uint8_t* dst_scales,
    float* d_amax_scratch, float* out_global_scale_host,
    int rows, int cols, cudaStream_t stream)
{
    const int64_t numel = (int64_t)rows * cols;
    TV_CUDA_CHECK(cudaMemsetAsync(d_amax_scratch, 0, sizeof(float), stream));
    int grid_r = (int)std::min<int64_t>(256, (numel / 8 + 255) / 256);
    if (grid_r < 1) grid_r = 1;
    reduce_amax_bf16_kernel<<<grid_r, 256, 0, stream>>>(src, numel, d_amax_scratch);
    float h_amax = 0.0f;
    TV_CUDA_CHECK(cudaMemcpyAsync(&h_amax, d_amax_scratch, sizeof(float), cudaMemcpyDeviceToHost, stream));
    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
    float gscale = (h_amax > 1e-12f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
    *out_global_scale_host = gscale;

    const int64_t num_blocks = numel / 16;
    const int grid_q = (int)((num_blocks + 255) / 256);
    quantize_bf16_to_nvfp4_blocks_kernel<<<grid_q, 256, 0, stream>>>(
        src, dst_codes, dst_scales, gscale, num_blocks);
}


void reduce_amax_bf16_accum(const __nv_bfloat16* src, int64_t numel, float* d_amax_accum, cudaStream_t stream) {
    int grid_r = (int)std::min<int64_t>(256, (numel / 8 + 255) / 256);
    if (grid_r < 1) grid_r = 1;
    reduce_amax_bf16_kernel<<<grid_r, 256, 0, stream>>>(src, numel, d_amax_accum);
}

void quantize_bf16_to_nvfp4_with_gscale(
    const __nv_bfloat16* src, uint8_t* dst_codes, uint8_t* dst_scales,
    float global_scale, int rows, int cols, cudaStream_t stream)
{
    const int64_t num_blocks = ((int64_t)rows * cols) / 16;
    const int grid_q = (int)((num_blocks + 255) / 256);
    quantize_bf16_to_nvfp4_blocks_kernel<<<grid_q, 256, 0, stream>>>(
        src, dst_codes, dst_scales, global_scale, num_blocks);
}

}  // namespace titanverse::kernels
