#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <algorithm>

namespace titanverse::kernels {
namespace {

// Coalesced SM121 BF16 GEMV (warp-per-row, uint4 = 8 BF16 elements = 16B per lane => 256 elems/step)
template <int M_BATCH, int WARPS_PER_BLOCK, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
bf16_gemv_warp_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const __nv_bfloat16* __restrict__ w_bf16, // [N, K]
    void* __restrict__ y_raw,                 // [M, N]
    int N, int K)
{
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;

    const int total_pairs = (M_BATCH * K) >> 1;
    const uint32_t* x_pairs = reinterpret_cast<const uint32_t*>(x);
    float2* sx_pairs = reinterpret_cast<float2*>(sx);
    for (int i = tid; i < total_pairs; i += WARPS_PER_BLOCK * 32) {
        sx_pairs[i] = bf16x2_to_f2(x_pairs[i]);
    }
    __syncthreads();

    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + (int64_t)row * K);
    const int n_vec = K >> 3;  // K / 8

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int idx = lane; idx < n_vec; idx += 32) {
        const uint4 w = ld_global_nc_l2_u4(w_row + idx);
        const int k_off = idx * 8;
        float2 w0 = bf16x2_to_f2(w.x);
        float2 w1 = bf16x2_to_f2(w.y);
        float2 w2 = bf16x2_to_f2(w.z);
        float2 w3 = bf16x2_to_f2(w.w);

#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float* xm = sx + m * K + k_off;
            float s = acc[m];
            s = fmaf(w0.x, xm[0], s); s = fmaf(w0.y, xm[1], s);
            s = fmaf(w1.x, xm[2], s); s = fmaf(w1.y, xm[3], s);
            s = fmaf(w2.x, xm[4], s); s = fmaf(w2.y, xm[5], s);
            s = fmaf(w3.x, xm[6], s); s = fmaf(w3.y, xm[7], s);
            acc[m] = s;
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float val = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_FP32) {
                static_cast<float*>(y_raw)[(int64_t)m * N + row] = val;
            } else {
                static_cast<__nv_bfloat16*>(y_raw)[(int64_t)m * N + row] = __float2bfloat16(val);
            }
        }
    }
}

template <int M_BATCH, bool OUT_FP32>
void dispatch_bf16_gemv_m(
    const __nv_bfloat16* x, const LinearWeight& w, void* y, cudaStream_t stream)
{
    constexpr int kWarps = 8;
    const int N = w.rows;
    const int K = w.cols;
    const size_t smem = (size_t)M_BATCH * K * sizeof(float);
    const int grid = (N + kWarps - 1) / kWarps;
    if (smem > 48 * 1024) {
        static int max_set = 0;
        if ((int)smem > max_set) { max_set = (int)smem; cudaFuncSetAttribute(bf16_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
    }
    bf16_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32><<<grid, kWarps * 32, smem, stream>>>(
        x, static_cast<const __nv_bfloat16*>(w.data), y, N, K);
}

}  // namespace

void linear_bf16(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 0) return;
    const size_t max_smem = 96 * 1024;
    if (M <= 8 && (size_t)M * w.cols * sizeof(float) <= max_smem && (w.cols % 8 == 0)) {
        switch (M) {
            case 1: dispatch_bf16_gemv_m<1, false>(x, w, y, stream); return;
            case 2: dispatch_bf16_gemv_m<2, false>(x, w, y, stream); return;
            case 3: dispatch_bf16_gemv_m<3, false>(x, w, y, stream); return;
            case 4: dispatch_bf16_gemv_m<4, false>(x, w, y, stream); return;
            case 5: dispatch_bf16_gemv_m<5, false>(x, w, y, stream); return;
            case 6: dispatch_bf16_gemv_m<6, false>(x, w, y, stream); return;
            case 7: dispatch_bf16_gemv_m<7, false>(x, w, y, stream); return;
            case 8: dispatch_bf16_gemv_m<8, false>(x, w, y, stream); return;
        }
    }

    const float alpha = 1.0f, beta = 0.0f;
    TV_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    TV_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w.rows, M, w.cols,
        &alpha,
        w.data, CUDA_R_16BF, w.cols,
        x, CUDA_R_16BF, w.cols,
        &beta,
        y, CUDA_R_16BF, w.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_bf16_f32(
    const __nv_bfloat16* x, const LinearWeight& w, float* y_f32,
    int M, cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 0) return;
    const size_t max_smem = 96 * 1024;
    if (M <= 8 && (size_t)M * w.cols * sizeof(float) <= max_smem && (w.cols % 8 == 0)) {
        switch (M) {
            case 1: dispatch_bf16_gemv_m<1, true>(x, w, y_f32, stream); return;
            case 2: dispatch_bf16_gemv_m<2, true>(x, w, y_f32, stream); return;
            case 3: dispatch_bf16_gemv_m<3, true>(x, w, y_f32, stream); return;
            case 4: dispatch_bf16_gemv_m<4, true>(x, w, y_f32, stream); return;
            case 5: dispatch_bf16_gemv_m<5, true>(x, w, y_f32, stream); return;
            case 6: dispatch_bf16_gemv_m<6, true>(x, w, y_f32, stream); return;
            case 7: dispatch_bf16_gemv_m<7, true>(x, w, y_f32, stream); return;
            case 8: dispatch_bf16_gemv_m<8, true>(x, w, y_f32, stream); return;
        }
    }

    // For large M (e.g. prefill router [M, 512]): convert via cublasGemmEx directly to FP32!
    // Note: cublasGemmEx supports A=BF16, B=BF16, C=FP32 with CUBLAS_COMPUTE_32F!
    const float alpha = 1.0f, beta = 0.0f;
    TV_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    TV_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w.rows, M, w.cols,
        &alpha,
        w.data, CUDA_R_16BF, w.cols,
        x, CUDA_R_16BF, w.cols,
        &beta,
        y_f32, CUDA_R_32F, w.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_bf16_out(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, __nv_bfloat16* dequant_scratch, cudaStream_t stream)
{
    switch (w.format) {
        case WeightFormat::NVFP4:
            linear_nvfp4(x, w, y, M, cublas, dequant_scratch, stream);
            break;
        case WeightFormat::FP8_PER_ROW:
            linear_fp8(x, w, y, M, cublas, dequant_scratch, stream);
            break;
        case WeightFormat::BF16:
            linear_bf16(x, w, y, M, cublas, stream);
            break;
        default:
            fprintf(stderr, "[TITANVERSE] Invalid WeightFormat %d\n", (int)w.format);
            std::abort();
    }
}

}  // namespace titanverse::kernels
