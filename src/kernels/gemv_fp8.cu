#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <algorithm>

namespace titanverse::kernels {
namespace {

// Fast M=1 FP8 GEMV with FP32 float4 SMEM (12KB for K=3072 -> full occupancy + 128-bit shared loads, zero bit-shifts!)
template <int WARPS_PER_BLOCK, bool OUT_FP32, bool STREAM_CS>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
fp8_gemv_m1_f32smem_kernel(
    const __nv_bfloat16* __restrict__ x,      // [K]
    const uint8_t* __restrict__ w_fp8,        // [N, K]
    const float* __restrict__ row_scales,     // [N]
    void* __restrict__ y_raw,                 // [N]
    int N, int K)
{
    extern __shared__ float sx_f32[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;

    const int n_pairs = K >> 1;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);
    float2* sx_f2 = reinterpret_cast<float2*>(sx_f32);
    for (int i = tid; i < n_pairs; i += WARPS_PER_BLOCK * 32) {
        sx_f2[i] = bf16x2_to_f2(x_u32[i]);
    }
    __syncthreads();

    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_fp8 + (int64_t)row * K);
    const float4* sx4 = reinterpret_cast<const float4*>(sx_f32);
    const int n_vec = K >> 4;
    float acc = 0.0f;

    for (int idx = lane; idx < n_vec; idx += 32) {
        const uint4 w = STREAM_CS ? ld_global_cs_u4(w_row + idx)
                                  : ld_global_nc_l2_u4(w_row + idx);
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
        const int xbase = idx * 4;
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t h0, h1;
            e4m3x4_to_f16x2(words[wi], h0, h1);
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            float4 xv = sx4[xbase + wi];
            acc = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, acc))));
        }
    }

    float val = warp_sum(acc) * row_scales[row];
    if (lane == 0) {
        if constexpr (OUT_FP32) static_cast<float*>(y_raw)[row] = val;
        else static_cast<__nv_bfloat16*>(y_raw)[row] = __float2bfloat16(val);
    }
}

template <int M_BATCH, int WARPS_PER_BLOCK, bool OUT_FP32, bool STREAM_CS>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
fp8_gemv_warp_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K]
    const float* __restrict__ row_scales,     // [N]
    void* __restrict__ y_raw,                 // [M, N]
    int N, int K)
{
    extern __shared__ uint32_t sx_bf16[];  // [M_BATCH * (K/2)] packed bf16x2
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;

    const int total_u4 = (M_BATCH * K) >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_u4 = reinterpret_cast<uint4*>(sx_bf16);
    for (int i = tid; i < total_u4; i += WARPS_PER_BLOCK * 32) {
        sx_u4[i] = x_u4[i];
    }
    __syncthreads();

    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_fp8 + (int64_t)row * K);
    const int n_vec = K >> 4;
    const int half_K = K >> 1;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int idx = lane; idx < n_vec; idx += 32) {
        const uint4 w = STREAM_CS ? ld_global_cs_u4(w_row + idx)
                                  : ld_global_nc_l2_u4(w_row + idx);
        const int kp_off = idx * 8;

        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t h0, h1;
            e4m3x4_to_f16x2(words[wi], h0, h1);
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint2 xv = *reinterpret_cast<const uint2*>(sx_bf16 + m * half_K + kp_off + wi * 2);
                float2 x0 = bf16x2_to_f2(xv.x);
                float2 x1 = bf16x2_to_f2(xv.y);
                acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[m]))));
            }
        }
    }

    const float rscale = row_scales[row];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float val = warp_sum(acc[m]) * rscale;
        if (lane == 0) {
            if constexpr (OUT_FP32) {
                static_cast<float*>(y_raw)[(int64_t)m * N + row] = val;
            } else {
                static_cast<__nv_bfloat16*>(y_raw)[(int64_t)m * N + row] = __float2bfloat16(val);
            }
        }
    }
}

__global__ void dequant_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ dst,
    int rows, int cols)
{
    const int vecs_per_row = cols >> 4;
    const int64_t total_vecs = (int64_t)rows * vecs_per_row;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const int row = (int)(idx / vecs_per_row);
    const float sc = row_scales[row];
    const uint4 w = reinterpret_cast<const uint4*>(w_fp8)[idx];

    uint32_t h[8];
    e4m3x4_to_f16x2(w.x, h[0], h[1]);
    e4m3x4_to_f16x2(w.y, h[2], h[3]);
    e4m3x4_to_f16x2(w.z, h[4], h[5]);
    e4m3x4_to_f16x2(w.w, h[6], h[7]);

    uint4 out0, out1;
    uint32_t* o0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
        __nv_bfloat162 bf = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        o0[i] = *reinterpret_cast<uint32_t*>(&bf);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[4 + i]));
        __nv_bfloat162 bf = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        o1[i] = *reinterpret_cast<uint32_t*>(&bf);
    }
    uint4* dvec = reinterpret_cast<uint4*>(dst + idx * 16);
    dvec[0] = out0;
    dvec[1] = out1;
}

template <int M_BATCH, bool OUT_FP32, bool STREAM_CS>
void dispatch_fp8_gemv_m(
    const __nv_bfloat16* x, const LinearWeight& w, void* y, cudaStream_t stream)
{
    const int N = w.rows;
    const int K = w.cols;
    if constexpr (M_BATCH == 1) {
        if ((size_t)K * 4 <= 48 * 1024) {
            const size_t smem = (size_t)K * 4;
            if (!OUT_FP32 && N <= 4096) {
                constexpr int kWarps = 4;
                fp8_gemv_m1_f32smem_kernel<kWarps, OUT_FP32, STREAM_CS><<<(N + kWarps - 1) / kWarps, kWarps * 32, smem, stream>>>(
                    x, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), y, N, K);
            } else {
                constexpr int kWarps = 8;
                fp8_gemv_m1_f32smem_kernel<kWarps, OUT_FP32, STREAM_CS><<<(N + kWarps - 1) / kWarps, kWarps * 32, smem, stream>>>(
                    x, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), y, N, K);
            }
            return;
        }
    }
    const size_t smem = (size_t)M_BATCH * K * 2;
    if (!OUT_FP32 && N <= 4096) {
        constexpr int kWarps = 4;
        const int grid = (N + kWarps - 1) / kWarps;
        if (smem > 44 * 1024) {
            static int ms = 0;
            if ((int)smem > ms) { ms = (int)smem; cudaFuncSetAttribute(fp8_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
        }
        fp8_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS><<<grid, kWarps * 32, smem, stream>>>(
            x, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), y, N, K);
    } else {
        constexpr int kWarps = 8;
        const int grid = (N + kWarps - 1) / kWarps;
        if (smem > 44 * 1024) {
            static int ms = 0;
            if ((int)smem > ms) { ms = (int)smem; cudaFuncSetAttribute(fp8_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
        }
        fp8_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS><<<grid, kWarps * 32, smem, stream>>>(
            x, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), y, N, K);
    }
}

}  // namespace

void linear_fp8(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, __nv_bfloat16* dequant_scratch, cudaStream_t stream)
{
    if (M <= 0) return;
    if (M <= 16 && (w.cols % 16 == 0) && (size_t)w.cols * 2 <= 96 * 1024) {
        const int max_chunk = std::min(8, (int)((96 * 1024) / ((size_t)w.cols * 2)));
        int done = 0;
        while (done < M) {
            int chunk = std::min(max_chunk, M - done);
            const __nv_bfloat16* xc = x + (int64_t)done * w.cols;
            __nv_bfloat16* yc = y + (int64_t)done * w.rows;
            switch (chunk) {
                case 1: dispatch_fp8_gemv_m<1, false, false>(xc, w, yc, stream); break;
                case 2: dispatch_fp8_gemv_m<2, false, false>(xc, w, yc, stream); break;
                case 3: dispatch_fp8_gemv_m<3, false, false>(xc, w, yc, stream); break;
                case 4: dispatch_fp8_gemv_m<4, false, false>(xc, w, yc, stream); break;
                case 5: dispatch_fp8_gemv_m<5, false, false>(xc, w, yc, stream); break;
                case 6: dispatch_fp8_gemv_m<6, false, false>(xc, w, yc, stream); break;
                case 7: dispatch_fp8_gemv_m<7, false, false>(xc, w, yc, stream); break;
                case 8: dispatch_fp8_gemv_m<8, false, false>(xc, w, yc, stream); break;
            }
            done += chunk;
        }
        return;
    }

    const int64_t total_vecs = ((int64_t)w.rows * w.cols) >> 4;
    const int grid = (int)((total_vecs + 255) / 256);
    dequant_fp8_to_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
        dequant_scratch, w.rows, w.cols);

    const float alpha = 1.0f, beta = 0.0f;
    TV_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    TV_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w.rows, M, w.cols,
        &alpha,
        dequant_scratch, CUDA_R_16BF, w.cols,
        x, CUDA_R_16BF, w.cols,
        &beta,
        y, CUDA_R_16BF, w.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void lm_head_fp8_f32(
    const __nv_bfloat16* x, const LinearWeight& w, float* logits_f32,
    int M, cudaStream_t stream)
{
    if (M <= 0) return;
    int done = 0;
    while (done < M) {
        int chunk = std::min(4, M - done);
        const __nv_bfloat16* xc = x + (int64_t)done * w.cols;
        float* yc = logits_f32 + (int64_t)done * w.rows;
        switch (chunk) {
            case 1: dispatch_fp8_gemv_m<1, true, true>(xc, w, yc, stream); break;
            case 2: dispatch_fp8_gemv_m<2, true, true>(xc, w, yc, stream); break;
            case 3: dispatch_fp8_gemv_m<3, true, true>(xc, w, yc, stream); break;
            case 4: dispatch_fp8_gemv_m<4, true, true>(xc, w, yc, stream); break;
        }
        done += chunk;
    }
}

}  // namespace titanverse::kernels
