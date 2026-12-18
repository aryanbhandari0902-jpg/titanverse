#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <algorithm>

namespace titanverse::kernels {
namespace {

// ==================== SM121a Native hfma2 W4A16 NVFP4 GEMV ====================
// - Stores x[M, K] in SMEM as FP16x2 (half2) with 0-cost power-of-2 overflow guard (exact BF16 mantissa!)
// - Inner 16-element NVFP4 block uses native 2-way SIMD hfma2 + 128-bit uint4 SMEM loads (~12x fewer ALU ops!)
// - Scales each 16-element block in FP32 with single-instruction e4m3x2_to_float2 -> exact FP32 outer accumulation!
// - ZERO register spills across M = 1..8!

template <int M_BATCH, int WARPS_PER_BLOCK, bool OUT_FP32, bool STREAM_CS>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
nvfp4_gemv_warp_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ codes,        // [N, K/2]
    const uint8_t* __restrict__ scales,       // [N, K/16]
    float global_scale,
    void* __restrict__ y_raw,                 // [M, N] (BF16 or FP32)
    int N, int K)
{
    extern __shared__ uint32_t sx_h2[];       // [M_BATCH * (K/2)] packed half2
    __shared__ unsigned int s_max_u16;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;

    const float x_scale = load_bf16_to_h2_smem<WARPS_PER_BLOCK * 32>(x, sx_h2, M_BATCH * K, &s_max_u16);
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(codes + (int64_t)row * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(scales + (int64_t)row * (K >> 4));
    const int steps = K >> 10;  // K / 1024
    const int half_K = K >> 1;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int idx = step * 32 + lane;
        const uint4 w = STREAM_CS ? ld_global_cs_u4(w_row + idx)
                                  : ld_global_nc_l2_u4(w_row + idx);
        const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
        const int kp_off = idx * 16;

        __half2 hb[M_BATCH];
        // Block 0: elems 0..7 (w.x) + elems 8..15 (w.y)
        {
            uint32_t d[4];
            e2m1x8_to_f16x2(w.x, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off);
                hb[m] = hmul2_e2m1x8(d, xv);
            }
        }
        {
            uint32_t d[4];
            e2m1x8_to_f16x2(w.y, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off + 4);
                __half2 h = hfma2_e2m1x8(d, xv, hb[m]);
                float2 hf = __half22float2(h);
                acc[m] = fmaf(hf.x + hf.y, fsc.x, acc[m]);
            }
        }
        // Block 1: elems 16..23 (w.z) + elems 24..31 (w.w)
        {
            uint32_t d[4];
            e2m1x8_to_f16x2(w.z, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off + 8);
                hb[m] = hmul2_e2m1x8(d, xv);
            }
        }
        {
            uint32_t d[4];
            e2m1x8_to_f16x2(w.w, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off + 12);
                __half2 h = hfma2_e2m1x8(d, xv, hb[m]);
                float2 hf = __half22float2(h);
                acc[m] = fmaf(hf.x + hf.y, fsc.y, acc[m]);
            }
        }
    }

    const float final_scale = global_scale * x_scale;
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float val = warp_sum(acc[m]) * final_scale;
        if (lane == 0) {
            if constexpr (OUT_FP32) {
                static_cast<float*>(y_raw)[(int64_t)m * N + row] = val;
            } else {
                static_cast<__nv_bfloat16*>(y_raw)[(int64_t)m * N + row] = __float2bfloat16(val);
            }
        }
    }
}

// 8-lane quarter-warp kernel for K % 256 == 0 (e.g. K = 768 routed_expert_up_proj, K = 1536 gdp.o_proj!)
// 8 lanes x uint4 (16B) = 128B exact cache line per step, 256 elements per step!
template <int M_BATCH, int QW_PER_BLOCK>
__global__ void __launch_bounds__(QW_PER_BLOCK * 8)
nvfp4_gemv_qwarp_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ codes,        // [N, K/2]
    const uint8_t* __restrict__ scales,       // [N, K/16]
    float global_scale,
    __nv_bfloat16* __restrict__ y,            // [M, N]
    int N, int K)
{
    extern __shared__ uint32_t sx_h2[];
    __shared__ unsigned int s_max_u16;

    const int tid = threadIdx.x;
    const int qw = tid >> 3;
    const int lane = tid & 7;
    const int row = blockIdx.x * QW_PER_BLOCK + qw;

    const float x_scale = load_bf16_to_h2_smem<QW_PER_BLOCK * 8>(x, sx_h2, M_BATCH * K, &s_max_u16);
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(codes + (int64_t)row * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(scales + (int64_t)row * (K >> 4));
    const int steps = K >> 8;   // K / 256
    const int half_K = K >> 1;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int idx = step * 8 + lane;
        const uint4 w = ld_global_nc_l2_u4(w_row + idx);
        const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
        const int kp_off = idx * 16;

        __half2 hb[M_BATCH];
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.x, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off);
                hb[m] = hmul2_e2m1x8(d, xv);
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.y, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off + 4);
                __half2 h = hfma2_e2m1x8(d, xv, hb[m]);
                float2 hf = __half22float2(h);
                acc[m] = fmaf(hf.x + hf.y, fsc.x, acc[m]);
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.z, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off + 8);
                hb[m] = hmul2_e2m1x8(d, xv);
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.w, d);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_h2 + m * half_K + kp_off + 12);
                __half2 h = hfma2_e2m1x8(d, xv, hb[m]);
                float2 hf = __half22float2(h);
                acc[m] = fmaf(hf.x + hf.y, fsc.y, acc[m]);
            }
        }
    }

    const float final_scale = global_scale * x_scale;
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off, 8);
        }
        if (lane == 0) {
            y[(int64_t)m * N + row] = __float2bfloat16(v * final_scale);
        }
    }
}

__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float global_scale,
    __nv_bfloat16* __restrict__ dst,
    int64_t num_blocks)
{
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks) return;

    const uint2 w = reinterpret_cast<const uint2*>(codes)[blk];
    const float sc = e4m3_to_float(scales[blk]) * global_scale;

    uint32_t d0[4], d1[4];
    e2m1x8_to_f16x2(w.x, d0);
    e2m1x8_to_f16x2(w.y, d1);

    uint4 out0, out1;
    uint32_t* o0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&d0[i]));
        __nv_bfloat162 bf = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        o0[i] = *reinterpret_cast<uint32_t*>(&bf);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&d1[i]));
        __nv_bfloat162 bf = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        o1[i] = *reinterpret_cast<uint32_t*>(&bf);
    }
    uint4* dvec = reinterpret_cast<uint4*>(dst + blk * 16);
    dvec[0] = out0;
    dvec[1] = out1;
}

template <int M_BATCH, bool OUT_FP32, bool STREAM_CS>
void dispatch_nvfp4_gemv_m(
    const __nv_bfloat16* x, const LinearWeight& w, void* y, cudaStream_t stream)
{
    const int N = w.rows;
    const int K = w.cols;
    const size_t smem = (size_t)M_BATCH * K * 2;
    const auto* codes = static_cast<const uint8_t*>(w.data);
    const auto* scales = static_cast<const uint8_t*>(w.scales);

    if (K % 1024 == 0 && smem <= 96 * 1024) {
        if (!OUT_FP32 && N <= 4096) {
            constexpr int kWarps = 4;
            int grid = (N + kWarps - 1) / kWarps;
            if (smem > 44 * 1024) {
                static int ms = 0;
                if ((int)smem > ms) { ms = (int)smem; cudaFuncSetAttribute(nvfp4_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
            }
            nvfp4_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS><<<grid, kWarps * 32, smem, stream>>>(
                x, codes, scales, w.global_scale, y, N, K);
        } else {
            constexpr int kWarps = 8;
            int grid = (N + kWarps - 1) / kWarps;
            if (smem > 44 * 1024) {
                static int ms = 0;
                if ((int)smem > ms) { ms = (int)smem; cudaFuncSetAttribute(nvfp4_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
            }
            nvfp4_gemv_warp_kernel<M_BATCH, kWarps, OUT_FP32, STREAM_CS><<<grid, kWarps * 32, smem, stream>>>(
                x, codes, scales, w.global_scale, y, N, K);
        }
    } else if (!OUT_FP32 && K % 256 == 0 && smem <= 96 * 1024) {
        constexpr int kQW = 16;  // 128 threads -> 16 rows/block, exact 128B cache lines!
        int grid = (N + kQW - 1) / kQW;
        if (smem > 44 * 1024) {
            static int ms = 0;
            if ((int)smem > ms) { ms = (int)smem; cudaFuncSetAttribute(nvfp4_gemv_qwarp_kernel<M_BATCH, kQW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
        }
        nvfp4_gemv_qwarp_kernel<M_BATCH, kQW><<<grid, kQW * 8, smem, stream>>>(
            x, codes, scales, w.global_scale, static_cast<__nv_bfloat16*>(y), N, K);
    }
}


// ==================== NATIVE SM121a 489-TFLOPS NVFP4 W4A4 m16n8k64 DENSE GEMM (M >= 64) ====================

__device__ __forceinline__ void dense_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void dense_cp_async_ca_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ uint8_t dense_f32_to_e4m3_u8(float x) {
    uint16_t pack;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pack) : "f"(0.0f), "f"(x));
    return (uint8_t)(pack & 0xFFu);
}

__device__ __forceinline__ float dense_e4m3_u8_to_f32(uint8_t c) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)c));
    return __half2float(__low2half(*reinterpret_cast<const __half2*>(&h2)));
}

__device__ __forceinline__ uint32_t dense_f32x2_to_e2m1_byte(float lo, float hi) {
    uint16_t pack;
    asm("{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\t"
        "mov.b16 %0, {q, 0};\n\t"
        "}" : "=h"(pack) : "f"(hi), "f"(lo));
    return (uint32_t)(pack & 0xFFu);
}

__device__ __forceinline__ void dense_mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// Single-pass per-token BF16 -> NVFP4 activation quantizer (K <= 4096, K % 128 == 0)
// 1 block of 256 threads per token; each thread holds 1 block of 16 elements in registers!
__global__ void quantize_act_rows_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    float* __restrict__ out_gscale,
    int K)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blks = K >> 4;
    __shared__ float s_wmax[8];

    float vals[16];
    float bmax = 0.0f;
    if (tid < n_blks) {
        const uint4* src = reinterpret_cast<const uint4*>(in_bf16 + (int64_t)tok * K + tid * 16);
        uint4 v0 = src[0];
        uint4 v1 = src[1];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            vals[i * 2] = f.x; vals[i * 2 + 1] = f.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        p = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            vals[8 + i * 2] = f.x; vals[8 + i * 2 + 1] = f.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    float wmax = bmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    if (lane == 0) s_wmax[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) s_wmax[0] = t;
    }
    __syncthreads();

    const float gsc = fmaxf(s_wmax[0] * (1.0f / (6.0f * 448.0f)), 1e-12f);
    if (tid == 0) out_gscale[tok] = gsc;

    if (tid < n_blks) {
        uint8_t sc_u8 = dense_f32_to_e4m3_u8(bmax / (6.0f * gsc));
        float sc_q = dense_e4m3_u8_to_f32(sc_u8);
        float inv_sc = (sc_q > 0.0f) ? (1.0f / (sc_q * gsc)) : 0.0f;
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w0 |= dense_f32x2_to_e2m1_byte(vals[i * 2] * inv_sc, vals[i * 2 + 1] * inv_sc) << (i * 8);
            w1 |= dense_f32x2_to_e2m1_byte(vals[8 + i * 2] * inv_sc, vals[8 + i * 2 + 1] * inv_sc) << (i * 8);
        }
        *reinterpret_cast<uint2*>(out_codes + (int64_t)tok * (K >> 1) + tid * 8) = make_uint2(w0, w1);
        out_scales[(int64_t)tok * n_blks + tid] = sc_u8;
    }
}

// Double-buffered SM121a Native NVFP4 m16n8k64 Dense GEMM (BN=128, BM=128, BK=128, 2 stages = 40.5 KB SMEM -> 2 CTAs/SM!)
// Computes Y[M, N] (BF16) = X[M, K] @ W[N, K]^T using L2-swizzled CTA order and coalesced uint4 BF16 epilogue.
__global__ void __launch_bounds__(256, 2)
nvfp4_gemm_tc4_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_gscale,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float w_gscale,
    __nv_bfloat16* __restrict__ y_out,
    int M, int N, int K)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int GROUP_N = 8;

    const int grid_n = N / BN;
    const int grid_m = (M + BM - 1) / BM;
    const int num_pid_in_group = GROUP_N * grid_m;
    const int group_id = blockIdx.x / num_pid_in_group;
    const int first_n = group_id * GROUP_N;
    const int group_size_n = min(grid_n - first_n, GROUP_N);
    const int pid_in_group = blockIdx.x % num_pid_in_group;
    const int bn = first_n + (pid_in_group % group_size_n);
    const int bm = pid_in_group / group_size_n;

    const int row_base = bn * BN;
    const int m_tile_base = bm * BM;
    const int cnt = min(BM, M - m_tile_base);
    if (cnt <= 0) return;

    const int tid = threadIdx.x;    // 0..255
    const int warp = tid >> 5;      // 0..7
    const int warp_n = warp & 1;    // 0..1 (each owns 64 rows = 4x16)
    const int warp_m = warp >> 1;   // 0..3 (each owns 32 tokens = 4x8)
    const int m_local_base = warp_m * 32;
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3

    __shared__ float s_x_gscale[BM];
    union SmemUnion {
        struct {
            alignas(16) uint8_t sw_codes[2][BN][BK / 2];  // 16 KB (XOR swizzled)
            alignas(16) uint8_t sw_scales[2][BN][16];     //  4 KB
            alignas(16) uint8_t sx_codes[2][BM][BK / 2];  // 16 KB (XOR swizzled)
            alignas(16) uint8_t sx_scales[2][BM][16];     //  4 KB
        } k;
        alignas(16) __nv_bfloat16 ep[BM][BN];             // 32 KB (128 x 128 BF16)
    };
    __shared__ SmemUnion sm;
    auto& sw_codes = sm.k.sw_codes;
    auto& sw_scales = sm.k.sw_scales;
    auto& sx_codes = sm.k.sx_codes;
    auto& sx_scales = sm.k.sx_scales;

    if (tid < BM) {
        if (tid < cnt) {
            s_x_gscale[tid] = x_gscale[m_tile_base + tid] * w_gscale;
        } else {
            s_x_gscale[tid] = 0.0f;
            *reinterpret_cast<uint2*>(&sx_scales[0][tid][0]) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&sx_scales[1][tid][0]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    const int K_half = K >> 1;
    const int K_s16 = K >> 4;
    const uint8_t* w_c_base = w_codes + (int64_t)row_base * K_half;
    const uint8_t* w_s_base = w_scales + (int64_t)row_base * K_s16;
    const uint8_t* x_c_base = x_codes + (int64_t)m_tile_base * K_half;
    const uint8_t* x_s_base = x_scales + (int64_t)m_tile_base * K_s16;

    auto load_stage = [&](int stage, int k0) __attribute__((always_inline)) {
        // Weights: 128 x 64B = 512 x 16B (2 cp.async/thread)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int wr = idx >> 2;
            int c16 = idx & 3;
            int c16_sw = c16 ^ ((wr >> 1) & 3);
            dense_cp_async_cg_16(
                &sw_codes[stage][wr][c16_sw * 16],
                w_c_base + (int64_t)wr * K_half + (k0 >> 1) + c16 * 16);
        }
        // Activations: cnt x 64B (up to 2 cp.async/thread)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int mr = idx >> 2;
            if (mr < cnt) {
                int c16 = idx & 3;
                int c16_sw = c16 ^ ((mr >> 1) & 3);
                dense_cp_async_cg_16(
                    &sx_codes[stage][mr][c16_sw * 16],
                    x_c_base + (int64_t)mr * K_half + (k0 >> 1) + c16 * 16);
            }
        }
        // Scales: 128 x 8B weights (tid 0..127) + cnt x 8B activations (tid 128..255)
        if (tid < BN) {
            dense_cp_async_ca_8(
                &sw_scales[stage][tid][0],
                w_s_base + (int64_t)tid * K_s16 + (k0 >> 4));
        } else {
            int mr = tid - BN;
            if (mr < cnt) {
                dense_cp_async_ca_8(
                    &sx_scales[stage][mr][0],
                    x_s_base + (int64_t)mr * K_s16 + (k0 >> 4));
            }
        }
    };

    const int num_ktiles = K / BK;
    load_stage(0, 0);
    asm volatile("cp.async.commit_group;\n");

    float acc[4][4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            acc[nt][mt][0] = 0.0f; acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f; acc[nt][mt][3] = 0.0f;
        }
    }

    const int sw_mask_w = ((warp_n * 64 + gid) >> 1) & 3;
    const int sw_mask_m = ((m_local_base + gid) >> 1) & 3;

    for (int kt = 0; kt < num_ktiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_ktiles) {
            load_stage(nxt, (kt + 1) * BK);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (m_local_base < cnt) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_lo_w = (ks * 2) ^ sw_mask_w;
                const int c_hi_w = (ks * 2 + 1) ^ sw_mask_w;
                const int c_lo_m = (ks * 2) ^ sw_mask_m;
                const int c_hi_m = (ks * 2 + 1) ^ sw_mask_m;

                uint32_t a0[4], a1[4], a2[4], a3[4], sfa[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int r0 = warp_n * 64 + nt * 16 + gid;
                    const int r8 = r0 + 8;
                    a0[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[cur][r0][c_lo_w * 16 + tid4 * 4]);
                    a1[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[cur][r8][c_lo_w * 16 + tid4 * 4]);
                    a2[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[cur][r0][c_hi_w * 16 + tid4 * 4]);
                    a3[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[cur][r8][c_hi_w * 16 + tid4 * 4]);
                    sfa[nt] = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sw_scales[cur][r0][ks * 4])
                            : (tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sw_scales[cur][r8][ks * 4])
                            : 0u;
                }

#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int tm = m_local_base + mt * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx_codes[cur][tm][c_lo_m * 16 + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx_codes[cur][tm][c_hi_m * 16 + tid4 * 4]);
                    const uint32_t sfb = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sx_scales[cur][tm][ks * 4]) : 0u;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        dense_mma_m16n8k64_nvfp4(
                            acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                            a0[nt], a1[nt], a2[nt], a3[nt], b0, b1, sfa[nt], sfb);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Stage BF16 output [cnt, 128] in SMEM -> 100% coalesced 256B (16x uint4) row stores to y_out!
    if (m_local_base < cnt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lr0 = warp_n * 64 + nt * 16 + gid;
            const int lr8 = lr0 + 8;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int m0 = m_local_base + mt * 8 + tid4 * 2;
                const int m1 = m0 + 1;
                if (m0 < cnt) {
                    const float sc0 = s_x_gscale[m0];
                    sm.ep[m0][lr0] = __float2bfloat16(acc[nt][mt][0] * sc0);
                    sm.ep[m0][lr8] = __float2bfloat16(acc[nt][mt][2] * sc0);
                }
                if (m1 < cnt) {
                    const float sc1 = s_x_gscale[m1];
                    sm.ep[m1][lr0] = __float2bfloat16(acc[nt][mt][1] * sc1);
                    sm.ep[m1][lr8] = __float2bfloat16(acc[nt][mt][3] * sc1);
                }
            }
        }
    }
    __syncthreads();

    // 256 threads = 16 rows x 16 uint4 (8 BF16s each = 128 BF16s = 256B per row!)
    const int row_in_grp = tid >> 4;  // 0..15
    const int c_u4 = tid & 15;        // 0..15 (x8 BF16)
    for (int mr = row_in_grp; mr < cnt; mr += 16) {
        *reinterpret_cast<uint4*>(y_out + (int64_t)(m_tile_base + mr) * N + row_base + c_u4 * 8) =
            *reinterpret_cast<const uint4*>(&sm.ep[mr][c_u4 * 8]);
    }
}

}  // namespace

void linear_nvfp4(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, __nv_bfloat16* dequant_scratch, cudaStream_t stream)
{
    if (M <= 0) return;
    // Chunked hfma2 NVFP4 GEMV beats dequant+cuBLAS up to M=32 (avoids 226MB BF16 write/read traffic!)
    if (M <= 32 && (w.cols % 256 == 0) && (size_t)w.cols * 2 <= 96 * 1024) {
        const int max_chunk = std::min(8, (int)((96 * 1024) / ((size_t)w.cols * 2)));
        int done = 0;
        while (done < M) {
            int chunk = std::min(max_chunk, M - done);
            const __nv_bfloat16* xc = x + (int64_t)done * w.cols;
            __nv_bfloat16* yc = y + (int64_t)done * w.rows;
            switch (chunk) {
                case 1: dispatch_nvfp4_gemv_m<1, false, false>(xc, w, yc, stream); break;
                case 2: dispatch_nvfp4_gemv_m<2, false, false>(xc, w, yc, stream); break;
                case 3: dispatch_nvfp4_gemv_m<3, false, false>(xc, w, yc, stream); break;
                case 4: dispatch_nvfp4_gemv_m<4, false, false>(xc, w, yc, stream); break;
                case 5: dispatch_nvfp4_gemv_m<5, false, false>(xc, w, yc, stream); break;
                case 6: dispatch_nvfp4_gemv_m<6, false, false>(xc, w, yc, stream); break;
                case 7: dispatch_nvfp4_gemv_m<7, false, false>(xc, w, yc, stream); break;
                case 8: dispatch_nvfp4_gemv_m<8, false, false>(xc, w, yc, stream); break;
            }
            done += chunk;
        }
        return;
    }

    // Native SM121a 489-TFLOPS NVFP4 W4A4 m16n8k64 Dense GEMM (matches Mistral DGX Spark W4A4 recipe!)
    if (M >= 64 && dequant_scratch != nullptr &&
        (w.rows % 128 == 0) && (w.cols % 128 == 0) && w.cols <= 4096) {
        uint8_t* x_codes = reinterpret_cast<uint8_t*>(dequant_scratch);
        int64_t scales_off = ((int64_t)M * (w.cols >> 1) + 255) & ~255LL;
        uint8_t* x_scales = x_codes + scales_off;
        int64_t gscale_off = (scales_off + (int64_t)M * (w.cols >> 4) + 255) & ~255LL;
        float* x_gscale = reinterpret_cast<float*>(x_codes + gscale_off);

        quantize_act_rows_nvfp4_kernel<<<M, 256, 0, stream>>>(
            x, x_codes, x_scales, x_gscale, w.cols);

        const int grid_n = w.rows / 128;
        const int grid_m = (M + 127) / 128;
        nvfp4_gemm_tc4_kernel<<<grid_n * grid_m, 256, 0, stream>>>(
            x_codes, x_scales, x_gscale,
            static_cast<const uint8_t*>(w.data),
            static_cast<const uint8_t*>(w.scales),
            w.global_scale, y, M, w.rows, w.cols);
        return;
    }

    const int64_t num_blocks = ((int64_t)w.rows * w.cols) / 16;
    const int grid = (int)((num_blocks + 255) / 256);
    dequant_nvfp4_to_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w.data),
        static_cast<const uint8_t*>(w.scales),
        w.global_scale, dequant_scratch, num_blocks);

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

void lm_head_nvfp4_f32(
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
            case 1: dispatch_nvfp4_gemv_m<1, true, true>(xc, w, yc, stream); break;
            case 2: dispatch_nvfp4_gemv_m<2, true, true>(xc, w, yc, stream); break;
            case 3: dispatch_nvfp4_gemv_m<3, true, true>(xc, w, yc, stream); break;
            case 4: dispatch_nvfp4_gemv_m<4, true, true>(xc, w, yc, stream); break;
        }
        done += chunk;
    }
}

}  // namespace titanverse::kernels
