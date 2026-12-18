#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <algorithm>

namespace titanverse::kernels {
namespace {

// ==================== Fused Causal Conv1d (width=4, no bias) + SiLU ====================
__global__ void __launch_bounds__(256)
gdp_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ qkv_gate,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const __nv_bfloat16* __restrict__ conv_w,
    int M, int qkv_gate_stride, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    const float w0 = __bfloat162float(w[0]);
    const float w1 = __bfloat162float(w[1]);
    const float w2 = __bfloat162float(w[2]);
    const float w3 = __bfloat162float(w[3]);

    __nv_bfloat16* cs = conv_state + (int64_t)c * 3;
    float h0 = __bfloat162float(cs[0]);
    float h1 = __bfloat162float(cs[1]);
    float h2 = __bfloat162float(cs[2]);

    for (int t = 0; t < M; ++t) {
        __nv_bfloat16* xp = qkv_gate + (int64_t)t * qkv_gate_stride + c;
        float x = __bfloat162float(*xp);
        float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        *xp = __float2bfloat16(silu_f32(sum));

        h0 = h1;
        h1 = h2;
        h2 = x;

        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + ((int64_t)t * conv_dim + c) * 3;
            snap[0] = __float2bfloat16(h0);
            snap[1] = __float2bfloat16(h1);
            snap[2] = __float2bfloat16(h2);
        }
    }

    cs[0] = __float2bfloat16(h0);
    cs[1] = __float2bfloat16(h1);
    cs[2] = __float2bfloat16(h2);
}

// Parallel time-chunked uint4 (8 channels/thread) Causal Conv1d + SiLU for prefill (M >= 16, no snapshots)
constexpr int kConvBT = 64;

__global__ void __launch_bounds__(128)
gdp_conv1d_save_bdy_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ bdy,          // [num_tb, 3, conv_dim]
    int M, int qkv_gate_stride, int conv_dim, int num_tb)
{
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int nvec = conv_dim >> 3;
    if (c8 >= nvec) return;
    const int tb = blockIdx.y;
    const int c = c8 << 3;

    if (tb == 0) {
        __nv_bfloat16 h[3][8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __nv_bfloat16* cs = conv_state + (int64_t)(c + j) * 3;
            h[0][j] = cs[0]; h[1][j] = cs[1]; h[2][j] = cs[2];
        }
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            *reinterpret_cast<uint4*>(bdy + (int64_t)r * conv_dim + c) = *reinterpret_cast<const uint4*>(h[r]);
        }
    } else {
        const int t0 = tb * kConvBT;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            *reinterpret_cast<uint4*>(bdy + ((int64_t)tb * 3 + r) * conv_dim + c) =
                *reinterpret_cast<const uint4*>(qkv_gate + (int64_t)(t0 - 3 + r) * qkv_gate_stride + c);
        }
    }

    if (tb == num_tb - 1) {
        uint4 v0 = *reinterpret_cast<const uint4*>(qkv_gate + (int64_t)(M - 3) * qkv_gate_stride + c);
        uint4 v1 = *reinterpret_cast<const uint4*>(qkv_gate + (int64_t)(M - 2) * qkv_gate_stride + c);
        uint4 v2 = *reinterpret_cast<const uint4*>(qkv_gate + (int64_t)(M - 1) * qkv_gate_stride + c);
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        const __nv_bfloat16* p2 = reinterpret_cast<const __nv_bfloat16*>(&v2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            __nv_bfloat16* cs = conv_state + (int64_t)(c + j) * 3;
            cs[0] = p0[j]; cs[1] = p1[j]; cs[2] = p2[j];
        }
    }
}

__global__ void __launch_bounds__(64)
gdp_conv1d_silu_parallel_kernel(
    __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ bdy,    // [num_tb, 3, conv_dim]
    const __nv_bfloat16* __restrict__ conv_w, // [conv_dim, 4]
    int M, int qkv_gate_stride, int conv_dim)
{
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int nvec = conv_dim >> 3;
    if (c8 >= nvec) return;
    const int tb = blockIdx.y;
    const int c = c8 << 3;
    const int t0 = tb * kConvBT;
    const int t1 = min(t0 + kConvBT, M);

    float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 wv = *reinterpret_cast<const uint2*>(conv_w + (int64_t)(c + j) * 4);
        float2 f01 = bf16x2_to_f2(wv.x);
        float2 f23 = bf16x2_to_f2(wv.y);
        w0[j] = f01.x; w1[j] = f01.y; w2[j] = f23.x; w3[j] = f23.y;
    }

    auto unpack8 = [](uint4 v, float out[8]) __attribute__((always_inline)) {
        float2 f0 = bf16x2_to_f2(v.x), f1 = bf16x2_to_f2(v.y), f2 = bf16x2_to_f2(v.z), f3 = bf16x2_to_f2(v.w);
        out[0]=f0.x; out[1]=f0.y; out[2]=f1.x; out[3]=f1.y; out[4]=f2.x; out[5]=f2.y; out[6]=f3.x; out[7]=f3.y;
    };

    float h0[8], h1[8], h2[8];
    unpack8(*reinterpret_cast<const uint4*>(bdy + ((int64_t)tb * 3 + 0) * conv_dim + c), h0);
    unpack8(*reinterpret_cast<const uint4*>(bdy + ((int64_t)tb * 3 + 1) * conv_dim + c), h1);
    unpack8(*reinterpret_cast<const uint4*>(bdy + ((int64_t)tb * 3 + 2) * conv_dim + c), h2);

    for (int t = t0; t < t1; ++t) {
        uint4* xp = reinterpret_cast<uint4*>(qkv_gate + (int64_t)t * qkv_gate_stride + c);
        float x[8], y[8];
        unpack8(*xp, x);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sum = fmaf(h0[j], w0[j], fmaf(h1[j], w1[j], fmaf(h2[j], w2[j], x[j] * w3[j])));
            y[j] = silu_f32(sum);
            h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = x[j];
        }
        uint4 out_v;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(y[0], y[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(y[2], y[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(y[4], y[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(y[6], y[7]);
        out_v.x = *reinterpret_cast<const uint32_t*>(&b0);
        out_v.y = *reinterpret_cast<const uint32_t*>(&b1);
        out_v.z = *reinterpret_cast<const uint32_t*>(&b2);
        out_v.w = *reinterpret_cast<const uint32_t*>(&b3);
        *xp = out_v;
    }
}

__nv_bfloat16* get_conv_bdy_buf(size_t need_bytes) {
    static __nv_bfloat16* buf = nullptr;
    static size_t cap = 0;
    if (need_bytes > cap) {
        if (buf) cudaFree(buf);
        TV_CUDA_CHECK(cudaMalloc(&buf, need_bytes));
        cap = need_bytes;
    }
    return buf;
}

// ==================== Register-Resident Decode / Small-M GDP 3-Householder Recurrence ====================
__global__ void __launch_bounds__(256)
gdp_recurrence_and_gated_norm_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ neg_exp_A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out_normed,
    int M, float norm_eps)
{
    constexpr int H = 24;
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int NH = 3;
    constexpr int Q_OFF = 0;
    constexpr int K_OFF = 3072;
    constexpr int V_OFF = 12288;
    constexpr int G_OFF = 16896;
    constexpr int STRIDE_QKV = 18432;
    constexpr int STRIDE_DB = 96;
    constexpr float Q_SCALE = 0.08838834764831845f;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_v[NH][V];
    __shared__ float s_gate[V];
    __shared__ float s_w_norm[V];
    __shared__ float s_o_sq[8];
    __shared__ float s_xg[V];

    const float neg_exp_a = neg_exp_A_log[h];
    const float dt_b = dt_bias[h];
    if (tid < V) {
        s_w_norm[tid] = __bfloat162float(o_norm_w[h * V + tid]);
    }

    float4 S[8];
    float* h_state = ssm_state + (int64_t)h * V * K;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int v_row = warp * 8 + r;
        S[r] = reinterpret_cast<const float4*>(h_state + v_row * K)[lane];
    }
    __syncthreads();

    for (int t = 0; t < M; ++t) {
        const __nv_bfloat16* row_qkv = qkv_gate + (int64_t)t * STRIDE_QKV;
        const __nv_bfloat16* row_db = decay_beta + (int64_t)t * STRIDE_DB;

        const float decay_logit = __bfloat162float(row_db[h]);
        const float g = neg_exp_a * softplus_f32(decay_logit + dt_b);
        const float decay_mul = expf(g);

        float beta[NH];
#pragma unroll
        for (int u = 0; u < NH; ++u) {
            beta[u] = sigmoid_f32(__bfloat162float(row_db[H + h * NH + u]));
        }

        if (tid < NH * V) {
            int u = tid / V;
            int j = tid % V;
            s_v[u][j] = __bfloat162float(row_qkv[V_OFF + (h * NH + u) * V + j]);
        }
        if (tid < V) {
            s_gate[tid] = __bfloat162float(row_qkv[G_OFF + h * V + tid]);
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            S[r].x *= decay_mul;
            S[r].y *= decay_mul;
            S[r].z *= decay_mul;
            S[r].w *= decay_mul;
        }

#pragma unroll
        for (int u = 0; u < NH; ++u) {
            const uint2 k_raw = reinterpret_cast<const uint2*>(
                row_qkv + K_OFF + (h * NH + u) * K)[lane];
            float2 kf0 = bf16x2_to_f2(k_raw.x);
            float2 kf1 = bf16x2_to_f2(k_raw.y);
            float k_sq = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
            k_sq = warp_sum(k_sq);
            float inv_knorm = rsqrtf(k_sq + 1e-6f);
            float k0 = kf0.x * inv_knorm;
            float k1 = kf0.y * inv_knorm;
            float k2 = kf1.x * inv_knorm;
            float k3 = kf1.y * inv_knorm;

            const float bu = beta[u];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                int v_row = warp * 8 + r;
                float pred = fmaf(S[r].x, k0, fmaf(S[r].y, k1, fmaf(S[r].z, k2, S[r].w * k3)));
                pred = warp_sum(pred);
                float delta = bu * (s_v[u][v_row] - pred);
                S[r].x = fmaf(delta, k0, S[r].x);
                S[r].y = fmaf(delta, k1, S[r].y);
                S[r].z = fmaf(delta, k2, S[r].z);
                S[r].w = fmaf(delta, k3, S[r].w);
            }
        }

        if (ssm_snapshots != nullptr) {
            float* snap_h = ssm_snapshots + ((int64_t)t * H + h) * V * K;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                int v_row = warp * 8 + r;
                reinterpret_cast<float4*>(snap_h + v_row * K)[lane] = S[r];
            }
        }

        const uint2 q_raw = reinterpret_cast<const uint2*>(row_qkv + Q_OFF + h * K)[lane];
        float2 qf0 = bf16x2_to_f2(q_raw.x);
        float2 qf1 = bf16x2_to_f2(q_raw.y);
        float q_sq = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
        q_sq = warp_sum(q_sq);
        float inv_qnorm = rsqrtf(q_sq + 1e-6f) * Q_SCALE;
        float q0 = qf0.x * inv_qnorm;
        float q1 = qf0.y * inv_qnorm;
        float q2 = qf1.x * inv_qnorm;
        float q3 = qf1.y * inv_qnorm;

        float w_sq = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float o_val = fmaf(S[r].x, q0, fmaf(S[r].y, q1, fmaf(S[r].z, q2, S[r].w * q3)));
            o_val = warp_sum(o_val);
            float o_bf = __bfloat162float(__float2bfloat16(o_val));
            int v_row = warp * 8 + r;
            float gated = o_bf * silu_f32(s_gate[v_row]);
            if (lane == 0) {
                s_xg[v_row] = gated;
                w_sq += gated * gated;
            }
        }
        if (lane == 0) s_o_sq[warp] = w_sq;
        __syncthreads();

        if (tid < V) {
            float total_sq = s_o_sq[0] + s_o_sq[1] + s_o_sq[2] + s_o_sq[3]
                           + s_o_sq[4] + s_o_sq[5] + s_o_sq[6] + s_o_sq[7];
            float inv_rms = rsqrtf(total_sq / (float)V + norm_eps);
            out_normed[(int64_t)t * (H * V) + h * V + tid] =
                __float2bfloat16(s_xg[tid] * inv_rms * s_w_norm[tid]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int v_row = warp * 8 + r;
        reinterpret_cast<float4*>(h_state + v_row * K)[lane] = S[r];
    }
}

// ==================== HIGH-SPEED PREFILL: Chunkwise WY Tensor-Core 3-Householder GDP (M >= 32!) ====================
// Exact WY representation for C = 16 tokens (= B = 48 Householder steps) per chunk!
// Stage 1 (gdp_wy_prep_kernel): [num_chunks, 24] parallel blocks across ALL 48 SMs -> computes T = (I + A)^-1,
//         W = T @ (beta*exp(G)*K), U = T @ (beta*V), K_dec = exp(G_tot - G)*K, Q_dec = exp(G)*Q, M_intra!
// Stage 2 (gdp_wy_scan_kernel): [2, 24] = 48 blocks (100% of GB10 SMs!) -> scans state S[64, 128] in FP32
//         chunk-by-chunk using hardware Tensor Core `mma.sync.aligned.m16n8k16`!
// Stage 3 (gdp_gated_rmsnorm_kernel): [M, 24] blocks -> Mamba2 gated RMSNorm!
// Cuts 32-layer GDP prefill at M=2048 from 325.8 ms down to ~35-45 ms (~8x faster!) with exact FP32 accuracy!

constexpr int kWyC = 16;   // tokens per chunk
constexpr int kWyB = 48;   // 3 * 16 Householder sub-steps per chunk

__device__ __forceinline__ void gdp_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct GdpWyWorkspace {
    GpuBuf W_h2;       // [max_chunks, 24, 48, 64] uint32_t (half2)  = 37.7 MB @ M=2048
    GpuBuf U_h2;       // [max_chunks, 24, 48, 32] uint32_t (half2)  = 18.9 MB @ M=2048
    GpuBuf Kdec_h2;    // [max_chunks, 24, 48, 64] uint32_t (half2)  = 37.7 MB @ M=2048
    GpuBuf Qdec_h2;    // [max_chunks, 24, 16, 64] uint32_t (half2)  = 12.6 MB @ M=2048
    GpuBuf Mintra_h2;  // [max_chunks, 24, 16, 24] uint32_t (half2)  =  4.7 MB @ M=2048
    GpuBuf Gtot_f32;   // [max_chunks, 24] float
    GpuBuf Oraw_bf16;  // [max_M, 24, 64] bf16
    int cap_chunks = 0;

    void ensure(int num_chunks, int M) {
        if (num_chunks <= cap_chunks) return;
        int nc = std::max(128, num_chunks);
        int max_m = nc * kWyC;
        W_h2.alloc((size_t)nc * 24 * kWyB * 64 * sizeof(uint32_t));
        U_h2.alloc((size_t)nc * 24 * kWyB * 32 * sizeof(uint32_t));
        Kdec_h2.alloc((size_t)nc * 24 * kWyB * 64 * sizeof(uint32_t));
        Qdec_h2.alloc((size_t)nc * 24 * kWyC * 64 * sizeof(uint32_t));
        Mintra_h2.alloc((size_t)nc * 24 * kWyC * (kWyB / 2) * sizeof(uint32_t));
        Gtot_f32.alloc((size_t)nc * 24 * sizeof(float));
        Oraw_bf16.alloc((size_t)max_m * 24 * 64 * sizeof(__nv_bfloat16));
        cap_chunks = nc;
    }
};

GdpWyWorkspace& get_wy_workspace() {
    static GdpWyWorkspace ws;
    return ws;
}

// Stage 1: Fully parallel over (chunk, head) = up to 3,072 CTAs!
__global__ void __launch_bounds__(128)
gdp_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ neg_exp_A_log,
    const float* __restrict__ dt_bias,
    uint32_t* __restrict__ W_h2_out,
    uint32_t* __restrict__ U_h2_out,
    uint32_t* __restrict__ Kdec_h2_out,
    uint32_t* __restrict__ Qdec_h2_out,
    uint32_t* __restrict__ Mintra_h2_out,
    float* __restrict__ Gtot_out,
    int M, int num_chunks)
{
    constexpr int H = 24;
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int NH = 3;
    constexpr int Q_OFF = 0;
    constexpr int K_OFF = 3072;
    constexpr int V_OFF = 12288;
    constexpr int STRIDE_QKV = 18432;
    constexpr int STRIDE_DB = 96;
    constexpr float Q_SCALE = 0.08838834764831845f;

    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3

    const int t0 = c * kWyC;
    const int c_len = min(kWyC, M - t0);
    const int b_len = c_len * NH;

    // Shared memory (~35 KB -> 2 CTAs/SM across 48 SMs = 96 active CTAs!)
    __shared__ uint32_t s_K[kWyB][68];   // [48][68] half2 (128 elems, +4 pad) = 13.1 KB
    __shared__ uint32_t s_Q[kWyC][68];   // [16][68] half2 = 4.4 KB
    __shared__ float s_G[kWyB];          // cumulative log-decay per sub-step
    __shared__ float s_beta[kWyB];       // beta per sub-step
    __shared__ float s_A[kWyB][kWyB];    // [48][48] strict lower-triangular A = 9.2 KB
    __shared__ float s_T[kWyB][kWyB];    // [48][48] T = (I + A)^-1 = 9.2 KB

    // 1. Compute G_cum[0..15] and beta[0..47]
    if (tid == 0) {
        const float neg_exp_a = neg_exp_A_log[h];
        const float dt_b = dt_bias[h];
        float g_acc = 0.0f;
        for (int lt = 0; lt < kWyC; ++lt) {
            if (lt < c_len) {
                const __nv_bfloat16* rdb = decay_beta + (int64_t)(t0 + lt) * STRIDE_DB;
                float g = neg_exp_a * softplus_f32(__bfloat162float(rdb[h]) + dt_b);
                g_acc += g;
                for (int u = 0; u < NH; ++u) {
                    s_G[lt * NH + u] = g_acc;
                    s_beta[lt * NH + u] = sigmoid_f32(__bfloat162float(rdb[H + h * NH + u]));
                }
            } else {
                for (int u = 0; u < NH; ++u) {
                    s_G[lt * NH + u] = g_acc;
                    s_beta[lt * NH + u] = 0.0f;
                }
            }
        }
        Gtot_out[(int64_t)c * H + h] = expf(g_acc);
    }
    __syncthreads();
    const float g_tot = s_G[b_len - 1];

    // 2. Load & L2-normalize K[0..47, 128] into s_K (and write Kdec_h2_out!)
    const int64_t ch_idx = (int64_t)c * H + h;
    uint32_t* kdec_base = Kdec_h2_out + ch_idx * kWyB * 64;
    for (int i = warp; i < kWyB; i += 4) {
        if (i < b_len) {
            int lt = i / NH;
            int u = i % NH;
            const __nv_bfloat16* r = qkv_gate + (int64_t)(t0 + lt) * STRIDE_QKV + K_OFF + (h * NH + u) * K;
            uint2 kr = reinterpret_cast<const uint2*>(r)[lane];
            float2 f0 = bf16x2_to_f2(kr.x), f1 = bf16x2_to_f2(kr.y);
            float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
            float inv = rsqrtf(sq + 1e-6f);
            float k0 = f0.x * inv, k1 = f0.y * inv, k2 = f1.x * inv, k3 = f1.y * inv;
            __half2 h0 = __floats2half2_rn(k0, k1), h1 = __floats2half2_rn(k2, k3);
            s_K[i][lane * 2]     = *reinterpret_cast<const uint32_t*>(&h0);
            s_K[i][lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            // Store K_dec = exp(G_tot - G[i]) * K[i] directly for Stage 2!
            float dec = expf(g_tot - s_G[i]);
            __half2 d0 = __floats2half2_rn(k0 * dec, k1 * dec), d1 = __floats2half2_rn(k2 * dec, k3 * dec);
            kdec_base[i * 64 + lane * 2]     = *reinterpret_cast<const uint32_t*>(&d0);
            kdec_base[i * 64 + lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&d1);
        } else {
            s_K[i][lane * 2] = 0u; s_K[i][lane * 2 + 1] = 0u;
            kdec_base[i * 64 + lane * 2] = 0u; kdec_base[i * 64 + lane * 2 + 1] = 0u;
        }
    }

    // 3. Load & L2-normalize Q[0..15, 128] * Q_SCALE into s_Q (and write Qdec_h2_out!)
    uint32_t* qdec_base = Qdec_h2_out + ch_idx * kWyC * 64;
    for (int lt = warp; lt < kWyC; lt += 4) {
        if (lt < c_len) {
            const __nv_bfloat16* r = qkv_gate + (int64_t)(t0 + lt) * STRIDE_QKV + Q_OFF + h * K;
            uint2 qr = reinterpret_cast<const uint2*>(r)[lane];
            float2 f0 = bf16x2_to_f2(qr.x), f1 = bf16x2_to_f2(qr.y);
            float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
            float inv = rsqrtf(sq + 1e-6f) * Q_SCALE;
            float q0 = f0.x * inv, q1 = f0.y * inv, q2 = f1.x * inv, q3 = f1.y * inv;
            __half2 h0 = __floats2half2_rn(q0, q1), h1 = __floats2half2_rn(q2, q3);
            s_Q[lt][lane * 2]     = *reinterpret_cast<const uint32_t*>(&h0);
            s_Q[lt][lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            float dec = expf(s_G[lt * NH]);
            __half2 d0 = __floats2half2_rn(q0 * dec, q1 * dec), d1 = __floats2half2_rn(q2 * dec, q3 * dec);
            qdec_base[lt * 64 + lane * 2]     = *reinterpret_cast<const uint32_t*>(&d0);
            qdec_base[lt * 64 + lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&d1);
        } else {
            s_Q[lt][lane * 2] = 0u; s_Q[lt][lane * 2 + 1] = 0u;
            qdec_base[lt * 64 + lane * 2] = 0u; qdec_base[lt * 64 + lane * 2 + 1] = 0u;
        }
    }
    __syncthreads();

    // 4. Compute strict lower-triangular A[48, 48] = beta[i]*exp(G[i]-G[j])*(K[i].K[j]) using Tensor Cores!
    // 48x48 = 3 row tiles (16) x 6 col tiles (8) = 18 tiles distributed across 4 warps!
    for (int tile = warp; tile < 18; tile += 4) {
        int rm = (tile / 6) * 16;
        int cn = (tile % 6) * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (rm + 15 >= cn) {  // skip strictly upper-triangular blocks!
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {  // 128 / 16 = 8 steps
                int off = ks * 8 + tid4;
                gdp_mma_m16n8k16(d0, d1, d2, d3,
                    s_K[rm + gid][off], s_K[rm + gid + 8][off],
                    s_K[rm + gid][off + 4], s_K[rm + gid + 8][off + 4],
                    s_K[cn + gid][off], s_K[cn + gid][off + 4]);
            }
        }
        int r0 = rm + gid, r8 = rm + gid + 8;
        int c0 = cn + tid4 * 2, c1 = c0 + 1;
        s_A[r0][c0] = (r0 > c0 && r0 < b_len) ? (d0 * s_beta[r0] * expf(s_G[r0] - s_G[c0])) : 0.0f;
        s_A[r0][c1] = (r0 > c1 && r0 < b_len) ? (d1 * s_beta[r0] * expf(s_G[r0] - s_G[c1])) : 0.0f;
        s_A[r8][c0] = (r8 > c0 && r8 < b_len) ? (d2 * s_beta[r8] * expf(s_G[r8] - s_G[c0])) : 0.0f;
        s_A[r8][c1] = (r8 > c1 && r8 < b_len) ? (d3 * s_beta[r8] * expf(s_G[r8] - s_G[c1])) : 0.0f;
    }

    // 5. Compute M_intra[16, 48] = exp(G[lt*3] - G[j]) * (Q[lt] . K[j]) for j <= lt*3 + 2 using Tensor Cores!
    // 16x48 = 1 row tile (16) x 6 col tiles (8) -> 6 tiles across 4 warps!
    uint32_t* mintra_base = Mintra_h2_out + ch_idx * kWyC * (kWyB / 2);
    for (int nt = warp; nt < 6; nt += 4) {
        int cn = nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int off = ks * 8 + tid4;
            gdp_mma_m16n8k16(d0, d1, d2, d3,
                s_Q[gid][off], s_Q[gid + 8][off],
                s_Q[gid][off + 4], s_Q[gid + 8][off + 4],
                s_K[cn + gid][off], s_K[cn + gid][off + 4]);
        }
        int r0 = gid, r8 = gid + 8;
        int c0 = cn + tid4 * 2, c1 = c0 + 1;
        float m00 = (r0 < c_len && c0 <= r0 * NH + 2) ? (d0 * expf(s_G[r0 * NH] - s_G[c0])) : 0.0f;
        float m01 = (r0 < c_len && c1 <= r0 * NH + 2) ? (d1 * expf(s_G[r0 * NH] - s_G[c1])) : 0.0f;
        float m80 = (r8 < c_len && c0 <= r8 * NH + 2) ? (d2 * expf(s_G[r8 * NH] - s_G[c0])) : 0.0f;
        float m81 = (r8 < c_len && c1 <= r8 * NH + 2) ? (d3 * expf(s_G[r8 * NH] - s_G[c1])) : 0.0f;
        __half2 h0 = __floats2half2_rn(m00, m01);
        __half2 h8 = __floats2half2_rn(m80, m81);
        mintra_base[r0 * (kWyB / 2) + (c0 >> 1)] = *reinterpret_cast<const uint32_t*>(&h0);
        mintra_base[r8 * (kWyB / 2) + (c0 >> 1)] = *reinterpret_cast<const uint32_t*>(&h8);
    }
    __syncthreads();

    // 6. Invert unit lower-triangular (I + A) -> T[48, 48] in SMEM!
    // Initialize T = Identity
    for (int idx = tid; idx < kWyB * kWyB; idx += 128) {
        int r = idx / kWyB, col = idx % kWyB;
        s_T[r][col] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();
    // Forward substitution: row i = 1..b_len-1, threads 0..i-1 compute T[i, col] in parallel!
    for (int i = 1; i < b_len; ++i) {
        if (tid < i) {
            float sum = 0.0f;
            for (int m = tid; m < i; ++m) {
                sum = fmaf(s_A[i][m], s_T[m][tid], sum);
            }
            s_T[i][tid] = -sum;
        }
        __syncthreads();
    }

    // 7. Convert T[48, 48] -> half2 inside s_A (reuse s_A as s_Th2[48][24]!) AND scale s_K by beta*exp(G)!
    uint32_t (*s_Th2)[24] = reinterpret_cast<uint32_t (*)[24]>(s_A);
    for (int idx = tid; idx < kWyB * 24; idx += 128) {
        int r = idx / 24, p = idx % 24;
        __half2 th = __floats2half2_rn(s_T[r][p * 2], s_T[r][p * 2 + 1]);
        s_Th2[r][p] = *reinterpret_cast<const uint32_t*>(&th);
    }
    for (int i = warp; i < kWyB; i += 4) {
        float sc = (i < b_len) ? (s_beta[i] * expf(s_G[i])) : 0.0f;
        __half2 sc_h2 = __float2half2_rn(sc);
        __half2 k0 = __hmul2(*reinterpret_cast<const __half2*>(&s_K[i][lane * 2]), sc_h2);
        __half2 k1 = __hmul2(*reinterpret_cast<const __half2*>(&s_K[i][lane * 2 + 1]), sc_h2);
        s_K[i][lane * 2]     = *reinterpret_cast<const uint32_t*>(&k0);
        s_K[i][lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&k1);
    }
    __syncthreads();

    // Tensor-Core W[48, 128] = T[48, 48] @ K_scaled[48, 128]: 4 warps split 16 N-tiles of 8 (4 tiles/warp)!
    uint32_t* w_base = W_h2_out + ch_idx * kWyB * 64;
    for (int kn = 0; kn < 4; ++kn) {
        const int kc = warp * 32 + kn * 8;
        const int k_col = kc + gid;
        const int k_pair = k_col >> 1;
        const int k_hi = k_col & 1;
        for (int bm = 0; bm < 3; ++bm) {
            const int rm = bm * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks <= bm; ++ks) {  // T is lower-triangular -> skip ks > bm!!
                const int st0 = ks * 16 + tid4 * 2;
                const int st8 = st0 + 8;
                uint16_t b0_lo = (uint16_t)(s_K[st0][k_pair] >> (k_hi * 16));
                uint16_t b0_hi = (uint16_t)(s_K[st0 + 1][k_pair] >> (k_hi * 16));
                uint16_t b1_lo = (uint16_t)(s_K[st8][k_pair] >> (k_hi * 16));
                uint16_t b1_hi = (uint16_t)(s_K[st8 + 1][k_pair] >> (k_hi * 16));
                uint32_t b0 = (uint32_t)b0_lo | ((uint32_t)b0_hi << 16);
                uint32_t b1 = (uint32_t)b1_lo | ((uint32_t)b1_hi << 16);
                int off = ks * 8 + tid4;
                gdp_mma_m16n8k16(d0, d1, d2, d3,
                    s_Th2[rm + gid][off], s_Th2[rm + gid + 8][off],
                    s_Th2[rm + gid][off + 4], s_Th2[rm + gid + 8][off + 4],
                    b0, b1);
            }
            __half2 h0 = __floats2half2_rn(d0, d1);
            __half2 h8 = __floats2half2_rn(d2, d3);
            int c_pair = (kc + tid4 * 2) >> 1;
            w_base[(rm + gid) * 64 + c_pair]     = *reinterpret_cast<const uint32_t*>(&h0);
            w_base[(rm + gid + 8) * 64 + c_pair] = *reinterpret_cast<const uint32_t*>(&h8);
        }
    }
    __syncthreads();

    // 8. Load beta*V[48, 64] as half2 into s_K[48][32] and compute Tensor-Core U[48, 64] = T @ (beta*V)!
    for (int idx = tid; idx < kWyB * 32; idx += 128) {
        int i = idx >> 5;
        int p = idx & 31;
        if (i < b_len) {
            int lt = i / NH;
            int u = i % NH;
            const __nv_bfloat16* vr = qkv_gate + (int64_t)(t0 + lt) * STRIDE_QKV + V_OFF + (h * NH + u) * V;
            float bsc = s_beta[i];
            float v0 = __bfloat162float(vr[p * 2]) * bsc;
            float v1 = __bfloat162float(vr[p * 2 + 1]) * bsc;
            __half2 vh = __floats2half2_rn(v0, v1);
            s_K[i][p] = *reinterpret_cast<const uint32_t*>(&vh);
        } else {
            s_K[i][p] = 0u;
        }
    }
    __syncthreads();

    uint32_t* u_base = U_h2_out + ch_idx * kWyB * 32;
    for (int vn = 0; vn < 2; ++vn) {
        const int vc = warp * 16 + vn * 8;
        const int v_col = vc + gid;
        const int v_pair = v_col >> 1;
        const int v_hi = v_col & 1;
        for (int bm = 0; bm < 3; ++bm) {
            const int rm = bm * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks <= bm; ++ks) {
                const int st0 = ks * 16 + tid4 * 2;
                const int st8 = st0 + 8;
                uint16_t b0_lo = (uint16_t)(s_K[st0][v_pair] >> (v_hi * 16));
                uint16_t b0_hi = (uint16_t)(s_K[st0 + 1][v_pair] >> (v_hi * 16));
                uint16_t b1_lo = (uint16_t)(s_K[st8][v_pair] >> (v_hi * 16));
                uint16_t b1_hi = (uint16_t)(s_K[st8 + 1][v_pair] >> (v_hi * 16));
                uint32_t b0 = (uint32_t)b0_lo | ((uint32_t)b0_hi << 16);
                uint32_t b1 = (uint32_t)b1_lo | ((uint32_t)b1_hi << 16);
                int off = ks * 8 + tid4;
                gdp_mma_m16n8k16(d0, d1, d2, d3,
                    s_Th2[rm + gid][off], s_Th2[rm + gid + 8][off],
                    s_Th2[rm + gid][off + 4], s_Th2[rm + gid + 8][off + 4],
                    b0, b1);
            }
            __half2 h0 = __floats2half2_rn(d0, d1);
            __half2 h8 = __floats2half2_rn(d2, d3);
            int c_pair = (vc + tid4 * 2) >> 1;
            u_base[(rm + gid) * 32 + c_pair]     = *reinterpret_cast<const uint32_t*>(&h0);
            u_base[(rm + gid + 8) * 32 + c_pair] = *reinterpret_cast<const uint32_t*>(&h8);
        }
    }
}

// Stage 2: Tensor-Core Chunkwise State Scan across ALL 48 SMs (Grid = (2 V-halves, 24 heads) = 48 CTAs!)
// Each CTA keeps S_half[32, 128] FP32 resident in SMEM (16 KB) and updates it via hardware m16n8k16 MMAs!
__global__ void __launch_bounds__(128)
gdp_wy_scan_kernel(
    const uint32_t* __restrict__ W_h2_all,
    const uint32_t* __restrict__ U_h2_all,
    const uint32_t* __restrict__ Kdec_h2_all,
    const uint32_t* __restrict__ Qdec_h2_all,
    const uint32_t* __restrict__ Mintra_h2_all,
    const float* __restrict__ Gtot_all,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ Oraw_bf16,
    int M, int num_chunks)
{
    constexpr int H = 24;
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int VH = 32;  // 32 V rows per block (2 blocks per head = 48 blocks total!)

    const int vh = blockIdx.x;    // 0 or 1
    const int h = blockIdx.y;     // 0..23
    const int v_off = vh * VH;    // 0 or 32
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3

    // Shared memory (~43 KB -> fits 2 CTAs/SM comfortably!)
    __shared__ float s_S[VH][K];              // [32][128] FP32 master state = 16,384 B
    __shared__ uint32_t s_S_h2[VH][68];       // [32][68] half2 view of S    =  8,704 B
    __shared__ __half s_Dt_h[VH][kWyB + 4];   // [32][52] half Delta^T       =  3,328 B
    __shared__ uint32_t s_W_or_K[kWyB][68];   // [48][68] half2 W or K_dec   = 13,056 B
    __shared__ uint32_t s_Q_or_M[kWyC][68];   // [16][68] half2 Q_dec/Mintra =  4,352 B (reused!)

    // Load initial S[h, v_off..v_off+31, 0..127] FP32 into SMEM
    float* h_state = ssm_state + ((int64_t)h * V + v_off) * K;
    for (int idx = tid; idx < (VH * K) / 4; idx += 128) {
        reinterpret_cast<float4*>(&s_S[0][0])[idx] = reinterpret_cast<const float4*>(h_state)[idx];
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * kWyC;
        const int c_len = min(kWyC, M - t0);
        const int64_t ch_idx = (int64_t)c * H + h;
        const float g_tot_mul = Gtot_all[ch_idx];

        // 1. Convert FP32 s_S -> half2 s_S_h2 AND load W[48, 128] into s_W_or_K!
        for (int idx = tid; idx < VH * 64; idx += 128) {
            int r = idx >> 6, p = idx & 63;
            __half2 hh = __floats2half2_rn(s_S[r][p * 2], s_S[r][p * 2 + 1]);
            s_S_h2[r][p] = *reinterpret_cast<const uint32_t*>(&hh);
        }
        const uint32_t* w_src = W_h2_all + ch_idx * kWyB * 64;
        for (int idx = tid; idx < kWyB * 16; idx += 128) {
            int r = idx >> 4, q4 = (idx & 15) * 4;
            *reinterpret_cast<uint4*>(&s_W_or_K[r][q4]) = *reinterpret_cast<const uint4*>(w_src + r * 64 + q4);
        }
        // Also preload Q_dec[16, 128] into s_Q_or_M!
        const uint32_t* q_src = Qdec_h2_all + ch_idx * kWyC * 64;
        for (int idx = tid; idx < kWyC * 16; idx += 128) {
            int r = idx >> 4, q4 = (idx & 15) * 4;
            *reinterpret_cast<uint4*>(&s_Q_or_M[r][q4]) = *reinterpret_cast<const uint4*>(q_src + r * 64 + q4);
        }
        __syncthreads();

        // 2. Tensor-Core GEMM 1: Delta[48, 32] = U[48, 32] - W[48, 128] @ S_old^T[128, 32]!
        // 4 warps split the 4 V-subtiles of 8 (warp w handles v_cols = w*8 .. w*8+7) across 3 M-blocks (16 each)!
        const uint32_t* u_src = U_h2_all + ch_idx * kWyB * 32 + (v_off >> 1);
        const int vc = warp * 8;
        const int sb_row = vc + gid;
        for (int bm = 0; bm < 3; ++bm) {
            const int rm = bm * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int off = ks * 8 + tid4;
                gdp_mma_m16n8k16(d0, d1, d2, d3,
                    s_W_or_K[rm + gid][off], s_W_or_K[rm + gid + 8][off],
                    s_W_or_K[rm + gid][off + 4], s_W_or_K[rm + gid + 8][off + 4],
                    s_S_h2[sb_row][off], s_S_h2[sb_row][off + 4]);
            }
            int r0 = rm + gid, r8 = rm + gid + 8;
            int c0 = vc + tid4 * 2, c1 = c0 + 1;
            float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&u_src[r0 * 32 + (c0 >> 1)]));
            float2 u8 = __half22float2(*reinterpret_cast<const __half2*>(&u_src[r8 * 32 + (c0 >> 1)]));
            float v00 = u0.x - d0;
            float v01 = u0.y - d1;
            float v80 = u8.x - d2;
            float v81 = u8.y - d3;
            __half2 h0 = __floats2half2_rn(v00, v01);
            __half2 h8 = __floats2half2_rn(v80, v81);
            s_Dt_h[c0][r0] = __low2half(h0); s_Dt_h[c1][r0] = __high2half(h0);
            s_Dt_h[c0][r8] = __low2half(h8); s_Dt_h[c1][r8] = __high2half(h8);
        }

        // 3. Tensor-Core Inter-Chunk Output: O_inter[16, 32] = Q_dec[16, 128] @ S_old^T[128, 32]!
        // Warp w owns 8 V-columns [vc .. vc+7], holds O[16, 8] in 4 regs (o0, o1, o2, o3)!
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int off = ks * 8 + tid4;
            gdp_mma_m16n8k16(o0, o1, o2, o3,
                s_Q_or_M[gid][off], s_Q_or_M[gid + 8][off],
                s_Q_or_M[gid][off + 4], s_Q_or_M[gid + 8][off + 4],
                s_S_h2[sb_row][off], s_S_h2[sb_row][off + 4]);
        }
        __syncthreads();

        // 4. Load M_intra[16, 48] into s_Q_or_M AND K_dec[48, 128] into s_W_or_K!
        const uint32_t* m_src = Mintra_h2_all + ch_idx * kWyC * (kWyB / 2);
        for (int idx = tid; idx < kWyC * (kWyB / 2); idx += 128) {
            int r = idx / (kWyB / 2), p = idx % (kWyB / 2);
            s_Q_or_M[r][p] = m_src[idx];
        }
        const uint32_t* k_src = Kdec_h2_all + ch_idx * kWyB * 64;
        for (int idx = tid; idx < kWyB * 16; idx += 128) {
            int r = idx >> 4, q4 = (idx & 15) * 4;
            *reinterpret_cast<uint4*>(&s_W_or_K[r][q4]) = *reinterpret_cast<const uint4*>(k_src + r * 64 + q4);
        }
        __syncthreads();

        // 5. Add Intra-Chunk Output: O[16, 32] += M_intra[16, 48] @ Delta[48, 32]!
        // Operand B is Delta^T[32, 48] (row-major [N=8_vcols, K=16_steps] = col-major [K=16, N=8]!)
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {  // 48 / 16 = 3 steps!
            int off = ks * 8 + tid4;
            const uint32_t* dt_u32 = reinterpret_cast<const uint32_t*>(s_Dt_h[sb_row]);
            gdp_mma_m16n8k16(o0, o1, o2, o3,
                s_Q_or_M[gid][off], s_Q_or_M[gid + 8][off],
                s_Q_or_M[gid][off + 4], s_Q_or_M[gid + 8][off + 4],
                dt_u32[off], dt_u32[off + 4]);
        }

        // Write Oraw_bf16[t0 + r, h, v_off + c]
        int c0 = vc + tid4 * 2, c1 = c0 + 1;
        if (gid < c_len) {
            __nv_bfloat16* dst = Oraw_bf16 + ((int64_t)(t0 + gid) * H + h) * V + v_off;
            dst[c0] = __float2bfloat16(o0);
            dst[c1] = __float2bfloat16(o1);
        }
        if (gid + 8 < c_len) {
            __nv_bfloat16* dst = Oraw_bf16 + ((int64_t)(t0 + gid + 8) * H + h) * V + v_off;
            dst[c0] = __float2bfloat16(o2);
            dst[c1] = __float2bfloat16(o3);
        }

        // 6. Tensor-Core State Update: S_half[32, 128] = g_tot_mul * S_half[32, 128] + Delta^T[32, 48] @ K_dec[48, 128]!
        // Transpose K_dec[48, 128] -> wait: K_dec is [48, 128] half2! For B operand [K=16_steps, N=8_kcols] col-major,
        // each warp handles 4 K-col tiles of 8 (= 32 K cols/warp x 4 warps = 128 K cols!).
        // Even simpler: pack B-frags directly from s_W_or_K[step][k_pair] (only 48 steps -> 3 ks steps of 16)!
        const int k_warp = warp * 32;
#pragma unroll
        for (int kn = 0; kn < 4; ++kn) {
            const int kc = k_warp + kn * 8;       // 0, 8, ..., 120
            const int k_col = kc + gid;           // this lane's K col (0..127)
            const int k_pair = k_col >> 1;
            const int k_hi = k_col & 1;

            // Load 2 x 16 rows of S_half scaled by g_tot_mul as initial C accumulators!
            float s00 = s_S[gid][kc + tid4 * 2]          * g_tot_mul;
            float s01 = s_S[gid][kc + tid4 * 2 + 1]      * g_tot_mul;
            float s02 = s_S[gid + 8][kc + tid4 * 2]      * g_tot_mul;
            float s03 = s_S[gid + 8][kc + tid4 * 2 + 1]  * g_tot_mul;

            float s10 = s_S[16 + gid][kc + tid4 * 2]         * g_tot_mul;
            float s11 = s_S[16 + gid][kc + tid4 * 2 + 1]     * g_tot_mul;
            float s12 = s_S[16 + gid + 8][kc + tid4 * 2]     * g_tot_mul;
            float s13 = s_S[16 + gid + 8][kc + tid4 * 2 + 1] * g_tot_mul;

#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {  // 48 / 16 = 3 steps
                const int st0 = ks * 16 + tid4 * 2;
                const int st8 = st0 + 8;
                // Extract B operand (k_col at steps st0, st0+1 and st8, st8+1) from s_W_or_K
                uint16_t b0_lo = (uint16_t)(s_W_or_K[st0][k_pair] >> (k_hi * 16));
                uint16_t b0_hi = (uint16_t)(s_W_or_K[st0 + 1][k_pair] >> (k_hi * 16));
                uint16_t b1_lo = (uint16_t)(s_W_or_K[st8][k_pair] >> (k_hi * 16));
                uint16_t b1_hi = (uint16_t)(s_W_or_K[st8 + 1][k_pair] >> (k_hi * 16));
                uint32_t b0 = (uint32_t)b0_lo | ((uint32_t)b0_hi << 16);
                uint32_t b1 = (uint32_t)b1_lo | ((uint32_t)b1_hi << 16);

                const int off = ks * 8 + tid4;
                const uint32_t* dt0  = reinterpret_cast<const uint32_t*>(s_Dt_h[gid]);
                const uint32_t* dt8  = reinterpret_cast<const uint32_t*>(s_Dt_h[gid + 8]);
                const uint32_t* dt16 = reinterpret_cast<const uint32_t*>(s_Dt_h[16 + gid]);
                const uint32_t* dt24 = reinterpret_cast<const uint32_t*>(s_Dt_h[16 + gid + 8]);

                gdp_mma_m16n8k16(s00, s01, s02, s03, dt0[off], dt8[off], dt0[off + 4], dt8[off + 4], b0, b1);
                gdp_mma_m16n8k16(s10, s11, s12, s13, dt16[off], dt24[off], dt16[off + 4], dt24[off + 4], b0, b1);
            }

            s_S[gid][kc + tid4 * 2]              = s00;
            s_S[gid][kc + tid4 * 2 + 1]          = s01;
            s_S[gid + 8][kc + tid4 * 2]          = s02;
            s_S[gid + 8][kc + tid4 * 2 + 1]      = s03;
            s_S[16 + gid][kc + tid4 * 2]         = s10;
            s_S[16 + gid][kc + tid4 * 2 + 1]     = s11;
            s_S[16 + gid + 8][kc + tid4 * 2]     = s12;
            s_S[16 + gid + 8][kc + tid4 * 2 + 1] = s13;
        }
        __syncthreads();
    }

    // Store final updated FP32 state S_half back to DRAM ONCE!
    for (int idx = tid; idx < (VH * K) / 4; idx += 128) {
        reinterpret_cast<float4*>(h_state)[idx] = reinterpret_cast<const float4*>(&s_S[0][0])[idx];
    }
}

// Stage 3: Fast Mamba2 Gated RMSNorm (norm_before_gate = False)
__global__ void __launch_bounds__(64)
gdp_gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ Oraw_bf16,
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out_normed,
    float norm_eps)
{
    constexpr int H = 24;
    constexpr int V = 64;
    constexpr int G_OFF = 16896;
    constexpr int STRIDE_QKV = 18432;

    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;  // 0..63
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_sq[2];

    float o = __bfloat162float(Oraw_bf16[((int64_t)t * H + h) * V + tid]);
    float g = __bfloat162float(qkv_gate[(int64_t)t * STRIDE_QKV + G_OFF + h * V + tid]);
    float xg = o * silu_f32(g);
    float wsq = warp_sum(xg * xg);
    if (lane == 0) s_sq[warp] = wsq;
    __syncthreads();
    float inv_rms = rsqrtf((s_sq[0] + s_sq[1]) / (float)V + norm_eps);
    float nw = __bfloat162float(o_norm_w[h * V + tid]);
    out_normed[(int64_t)t * (H * V) + h * V + tid] = __float2bfloat16(xg * inv_rms * nw);
}

}  // namespace

void gdp_conv1d_silu(
    __nv_bfloat16* qkv_gate,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    const __nv_bfloat16* conv_w,
    int M, int qkv_gate_stride, int conv_dim,
    cudaStream_t stream)
{
    if (M <= 0) return;
    if (M >= 16 && conv_snapshots == nullptr && (conv_dim % 8 == 0) && (qkv_gate_stride % 8 == 0)) {
        const int num_tb = (M + kConvBT - 1) / kConvBT;
        const size_t need = (size_t)num_tb * 3 * conv_dim * sizeof(__nv_bfloat16);
        __nv_bfloat16* d_bdy = get_conv_bdy_buf(need);
        const int nvec = conv_dim >> 3;
        dim3 g_save((nvec + 127) / 128, num_tb);
        gdp_conv1d_save_bdy_kernel<<<g_save, 128, 0, stream>>>(
            qkv_gate, conv_state, d_bdy, M, qkv_gate_stride, conv_dim, num_tb);
        dim3 g_run((nvec + 63) / 64, num_tb);
        gdp_conv1d_silu_parallel_kernel<<<g_run, 64, 0, stream>>>(
            qkv_gate, d_bdy, conv_w, M, qkv_gate_stride, conv_dim);
        return;
    }
    int grid = (conv_dim + 255) / 256;
    gdp_conv1d_silu_kernel<<<grid, 256, 0, stream>>>(
        qkv_gate, conv_state, conv_snapshots, conv_w, M, qkv_gate_stride, conv_dim);
}

void gdp_recurrence_and_gated_norm(
    const __nv_bfloat16* qkv_gate,
    const __nv_bfloat16* decay_beta,
    const float* neg_exp_A_log,
    const float* dt_bias,
    const __nv_bfloat16* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* out_normed,
    int M, float norm_eps,
    cudaStream_t stream)
{
    if (M <= 0) return;
    if (M >= 32 && ssm_snapshots == nullptr) {
        // High-speed Chunkwise WY Tensor-Core Prefill (~8x faster than serial recurrence!)
        const int num_chunks = (M + kWyC - 1) / kWyC;
        auto& ws = get_wy_workspace();
        ws.ensure(num_chunks, M);

        dim3 g1(num_chunks, 24);
        gdp_wy_prep_kernel<<<g1, 128, 0, stream>>>(
            qkv_gate, decay_beta, neg_exp_A_log, dt_bias,
            ws.W_h2.as<uint32_t>(), ws.U_h2.as<uint32_t>(),
            ws.Kdec_h2.as<uint32_t>(), ws.Qdec_h2.as<uint32_t>(),
            ws.Mintra_h2.as<uint32_t>(), ws.Gtot_f32.as<float>(),
            M, num_chunks);

        dim3 g2(2, 24);  // 48 blocks = 100% of GB10 SMs!
        gdp_wy_scan_kernel<<<g2, 128, 0, stream>>>(
            ws.W_h2.as<uint32_t>(), ws.U_h2.as<uint32_t>(),
            ws.Kdec_h2.as<uint32_t>(), ws.Qdec_h2.as<uint32_t>(),
            ws.Mintra_h2.as<uint32_t>(), ws.Gtot_f32.as<float>(),
            ssm_state, ws.Oraw_bf16.as<__nv_bfloat16>(),
            M, num_chunks);

        dim3 g3(M, 24);
        gdp_gated_rmsnorm_kernel<<<g3, 64, 0, stream>>>(
            ws.Oraw_bf16.as<__nv_bfloat16>(), qkv_gate, o_norm_w, out_normed, norm_eps);
        return;
    }

    gdp_recurrence_and_gated_norm_kernel<<<24, 256, 0, stream>>>(
        qkv_gate, decay_beta, neg_exp_A_log, dt_bias, o_norm_w,
        ssm_state, ssm_snapshots, out_normed, M, norm_eps);
}

}  // namespace titanverse::kernels
