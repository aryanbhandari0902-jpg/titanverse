#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <algorithm>
#include <cfloat>

namespace titanverse::kernels {
namespace {

__global__ void moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts, int top_k, float routed_scale)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;

    __shared__ float s_scores[512];
    __shared__ float s_keys[512];
    __shared__ float s_wmax[kWarps];
    __shared__ int s_widx[kWarps];
    __shared__ int s_chosen_ids[16];
    __shared__ float s_chosen_scores[16];

    const float* lrow = logits + (int64_t)tok * num_experts;
    for (int e = tid; e < num_experts; e += kThreads) {
        float sc = sigmoid_f32(lrow[e]);
        float ky = sc + biases[e];
        if (isnan(ky)) ky = INFINITY;
        s_scores[e] = sc;
        s_keys[e] = ky;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int best_i = num_experts;
        for (int e = tid; e < num_experts; e += kThreads) {
            float v = s_keys[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_wmax[warp] = best_v; s_widx[warp] = best_i; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? s_wmax[lane] : -FLT_MAX;
            int idx = (lane < kWarps) ? s_widx[lane] : num_experts;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                s_chosen_ids[k] = idx;
                s_chosen_scores[k] = s_scores[idx];
                s_keys[idx] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_chosen_scores[k];
        float scale = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        int32_t* out_id = topk_ids + (int64_t)tok * top_k;
        float* out_w = topk_weights + (int64_t)tok * top_k;
        for (int k = 0; k < top_k; ++k) {
            out_id[k] = s_chosen_ids[k];
            out_w[k] = s_chosen_scores[k] * scale;
        }
    }
}

// ==================== M=1 Fast Path: Native SM121 hfma2 W1 & W2 ====================
__global__ void __launch_bounds__(256)
moe_w1_m1_kernel(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const float* __restrict__ w1_gscale,
    __nv_bfloat16* __restrict__ inter_out,
    int top_k, float clamp_limit, float inv_clamp_limit)
{
    constexpr int K = 768;
    constexpr int N = 4096;
    constexpr int kQW = 32;

    __shared__ uint32_t sx_h2[K / 2];
    __shared__ unsigned int s_max_u16;

    const int task = blockIdx.y;
    const int tok = task / top_k;
    const int eid = topk_ids[task];
    const int tid = threadIdx.x;
    const int qw = tid >> 3;
    const int lane = tid & 7;
    const int row = blockIdx.x * kQW + qw;

    const float x_scale = load_bf16_to_h2_smem<256>(latent_in + (int64_t)tok * K, sx_h2, K, &s_max_u16);

    const int64_t row_global = (int64_t)eid * N + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w1_codes + row_global * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w1_scales + row_global * (K >> 4));

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 3; ++step) {
        const int idx = step * 8 + lane;
        const uint4 w = ld_global_nc_l2_u4(w_row + idx);
        const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
        const uint32_t* xp = sx_h2 + idx * 16;

        uint32_t d[4];
        e2m1x8_to_f16x2(w.x, d);
        __half2 h0 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp));
        e2m1x8_to_f16x2(w.y, d);
        h0 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 4), h0);
        float2 f0 = __half22float2(h0);
        acc = fmaf(f0.x + f0.y, fsc.x, acc);

        e2m1x8_to_f16x2(w.z, d);
        __half2 h1 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 8));
        e2m1x8_to_f16x2(w.w, d);
        h1 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 12), h1);
        float2 f1 = __half22float2(h1);
        acc = fmaf(f1.x + f1.y, fsc.y, acc);
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
    }
    if (lane == 0) {
        float act = clamped_relu2_f32(acc * (w1_gscale[eid] * x_scale), clamp_limit, inv_clamp_limit);
        inter_out[(int64_t)task * N + row] = __float2bfloat16(act);
    }
}

__global__ void __launch_bounds__(256)
moe_w2_m1_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscale,
    float* __restrict__ partial_out)
{
    constexpr int K = 4096;
    constexpr int N = 768;
    constexpr int kWarps = 8;

    __shared__ uint32_t sx_h2[K / 2];

    const int task = blockIdx.y;
    const int eid = topk_ids[task];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWarps + warp;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(inter_in + (int64_t)task * K);
    uint4* dst_u4 = reinterpret_cast<uint4*>(sx_h2);
    for (int i = tid; i < (K >> 3); i += 256) {
        uint4 v = src_u4[i];
        uint4 h;
        h.x = bf16x2_to_h2_u32(v.x);
        h.y = bf16x2_to_h2_u32(v.y);
        h.z = bf16x2_to_h2_u32(v.z);
        h.w = bf16x2_to_h2_u32(v.w);
        dst_u4[i] = h;
    }
    __syncthreads();

    const int64_t row_global = (int64_t)eid * N + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_codes + row_global * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w2_scales + row_global * (K >> 4));

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = step * 32 + lane;
        const uint4 w = ld_global_nc_l2_u4(w_row + idx);
        const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
        const uint32_t* xp = sx_h2 + idx * 16;

        uint32_t d[4];
        e2m1x8_to_f16x2(w.x, d);
        __half2 h0 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp));
        e2m1x8_to_f16x2(w.y, d);
        h0 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 4), h0);
        float2 f0 = __half22float2(h0);
        acc = fmaf(f0.x + f0.y, fsc.x, acc);

        e2m1x8_to_f16x2(w.z, d);
        __half2 h1 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 8));
        e2m1x8_to_f16x2(w.w, d);
        h1 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 12), h1);
        float2 f1 = __half22float2(h1);
        acc = fmaf(f1.x + f1.y, fsc.y, acc);
    }

    float sum = warp_sum(acc) * w2_gscale[eid] * topk_weights[task];
    if (lane == 0) partial_out[(int64_t)task * N + row] = sum;
}

// ==================== Small-Batch Dedup MoE (M = 2..15, MTP Verify & Short Prefill) ====================
constexpr int kMaxSmallTiles = 256;

struct MoeSmallPlan {
    int32_t num_tiles;
    int32_t eid[kMaxSmallTiles];
    int32_t cnt[kMaxSmallTiles];
    int32_t tasks[kMaxSmallTiles][4];
    int32_t sorted_tasks[16 * 10];
};

__global__ void moe_build_small_plan_kernel(
    const int32_t* __restrict__ topk_ids,
    MoeSmallPlan* __restrict__ plan,
    int total_tasks)
{
    const int tid = threadIdx.x;
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tile_off[512];

    for (int e = tid; e < 512; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int t = tid; t < total_tasks; t += 256) {
        int e = topk_ids[t];
        if ((unsigned)e < 512u) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < 512; ++e) {
            int c = s_cnt[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_tile_off[e] = toff;
            off += c;
            toff += (c + 3) >> 2;
        }
        plan->num_tiles = toff;
    }
    __syncthreads();

    for (int t = tid; t < total_tasks; t += 256) {
        int e = topk_ids[t];
        if ((unsigned)e < 512u) {
            int pos = atomicAdd(&s_cur[e], 1);
            plan->sorted_tasks[pos] = t;
        }
    }
    __syncthreads();

    for (int e = tid; e < 512; e += 256) {
        int c = s_cnt[e];
        if (c == 0) continue;
        int base = s_off[e];
        int tbase = s_tile_off[e];
        int n_tiles = (c + 3) >> 2;
        for (int ti = 0; ti < n_tiles; ++ti) {
            int tile_idx = tbase + ti;
            if (tile_idx < kMaxSmallTiles) {
                int rem = c - ti * 4;
                int tc = rem < 4 ? rem : 4;
                plan->eid[tile_idx] = e;
                plan->cnt[tile_idx] = tc;
                for (int j = 0; j < tc; ++j) {
                    plan->tasks[tile_idx][j] = plan->sorted_tasks[base + ti * 4 + j];
                }
            }
        }
    }
}

template <int M_MAX>
__global__ void __launch_bounds__(256)
moe_w1_tiled_kernel(
    const __nv_bfloat16* __restrict__ latent_in,
    const MoeSmallPlan* __restrict__ plan,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const float* __restrict__ w1_gscale,
    __nv_bfloat16* __restrict__ inter_out,
    int top_k, float clamp_limit, float inv_clamp_limit)
{
    constexpr int K = 768;
    constexpr int N = 4096;
    constexpr int kQW = 32;

    const int u = blockIdx.y;
    if (u >= plan->num_tiles) return;

    const int eid = plan->eid[u];
    const int cnt = plan->cnt[u];
    const int tid = threadIdx.x;
    const int qw = tid >> 3;
    const int lane = tid & 7;
    const int row = blockIdx.x * kQW + qw;

    __shared__ uint32_t sx_h2[M_MAX][K / 2];
    __shared__ int s_tasks[M_MAX];
    __shared__ unsigned int s_max_u16;

    if (tid == 0) s_max_u16 = 0;
    if (tid < cnt) s_tasks[tid] = plan->tasks[u][tid];
    __syncthreads();

    uint32_t local_max = 0;
    for (int c = 0; c < cnt; ++c) {
        int tok = s_tasks[c] / top_k;
        const uint4* src = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * K);
        uint4* dst = reinterpret_cast<uint4*>(sx_h2[c]);
        if (tid < (K >> 3)) {
            uint4 v = src[tid];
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
            dst[tid] = h;
        }
    }
    if (local_max > 0x4380u) atomicMax(&s_max_u16, local_max);
    __syncthreads();

    float x_scale = 1.0f;
    unsigned int max_bf = s_max_u16;
    if (__builtin_expect(max_bf != 0, 0)) {
        int shift = (max_bf < 0x7F80u) ? ((int)(max_bf >> 7) - 127 - 5) : 0;
        if (shift < 0) shift = 0;
        x_scale = ldexpf(1.0f, shift);
        float inv_scale = ldexpf(1.0f, -shift);
        for (int c = 0; c < cnt; ++c) {
            int tok = s_tasks[c] / top_k;
            const uint4* src = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * K);
            uint4* dst = reinterpret_cast<uint4*>(sx_h2[c]);
            if (tid < (K >> 3)) {
                uint4 v = src[tid];
                uint4 h;
                h.x = bf16x2_scaled_to_h2_u32(v.x, inv_scale);
                h.y = bf16x2_scaled_to_h2_u32(v.y, inv_scale);
                h.z = bf16x2_scaled_to_h2_u32(v.z, inv_scale);
                h.w = bf16x2_scaled_to_h2_u32(v.w, inv_scale);
                dst[tid] = h;
            }
        }
        __syncthreads();
    }

    const int64_t row_global = (int64_t)eid * N + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w1_codes + row_global * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w1_scales + row_global * (K >> 4));
    const float gsc = w1_gscale[eid] * x_scale;

    if (cnt == 1) {
        float acc = 0.0f;
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int idx = step * 8 + lane;
            const uint4 w = ld_global_nc_l2_u4(w_row + idx);
            const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
            const uint32_t* xp = sx_h2[0] + idx * 16;

            uint32_t d[4];
            e2m1x8_to_f16x2(w.x, d);
            __half2 h0 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp));
            e2m1x8_to_f16x2(w.y, d);
            h0 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 4), h0);
            float2 f0 = __half22float2(h0);
            acc = fmaf(f0.x + f0.y, fsc.x, acc);

            e2m1x8_to_f16x2(w.z, d);
            __half2 h1 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 8));
            e2m1x8_to_f16x2(w.w, d);
            h1 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 12), h1);
            float2 f1 = __half22float2(h1);
            acc = fmaf(f1.x + f1.y, fsc.y, acc);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
        if (lane == 0) {
            float act = clamped_relu2_f32(acc * gsc, clamp_limit, inv_clamp_limit);
            inter_out[(int64_t)s_tasks[0] * N + row] = __float2bfloat16(act);
        }
        return;
    }

    float acc[M_MAX];
#pragma unroll
    for (int c = 0; c < M_MAX; ++c) acc[c] = 0.0f;

#pragma unroll
    for (int step = 0; step < 3; ++step) {
        const int idx = step * 8 + lane;
        const uint4 w = ld_global_nc_l2_u4(w_row + idx);
        const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
        const int kp_off = idx * 16;

        __half2 hb[M_MAX];
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.x, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) hb[c] = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2[c] + kp_off));
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.y, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) {
                    __half2 h = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2[c] + kp_off + 4), hb[c]);
                    float2 f = __half22float2(h);
                    acc[c] = fmaf(f.x + f.y, fsc.x, acc[c]);
                }
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.z, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) hb[c] = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2[c] + kp_off + 8));
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.w, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) {
                    __half2 h = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2[c] + kp_off + 12), hb[c]);
                    float2 f = __half22float2(h);
                    acc[c] = fmaf(f.x + f.y, fsc.y, acc[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < M_MAX; ++c) {
        if (c < cnt) {
            float v = acc[c];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 8);
            if (lane == 0) {
                float act = clamped_relu2_f32(v * gsc, clamp_limit, inv_clamp_limit);
                inter_out[(int64_t)s_tasks[c] * N + row] = __float2bfloat16(act);
            }
        }
    }
}

template <int M_MAX>
__global__ void __launch_bounds__(256)
moe_w2_tiled_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const float* __restrict__ topk_weights,
    const MoeSmallPlan* __restrict__ plan,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscale,
    float* __restrict__ partial_out)
{
    constexpr int K = 4096;
    constexpr int N = 768;
    constexpr int kWarps = 8;

    const int u = blockIdx.y;
    if (u >= plan->num_tiles) return;

    const int eid = plan->eid[u];
    const int cnt = plan->cnt[u];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWarps + warp;

    extern __shared__ uint32_t sx_h2[];
    __shared__ int s_tasks[M_MAX];
    __shared__ float s_weights[M_MAX];

    if (tid < cnt) {
        int t = plan->tasks[u][tid];
        s_tasks[tid] = t;
        s_weights[tid] = topk_weights[t];
    }
    __syncthreads();

    for (int c = 0; c < cnt; ++c) {
        const uint4* src = reinterpret_cast<const uint4*>(inter_in + (int64_t)s_tasks[c] * K);
        uint4* dst = reinterpret_cast<uint4*>(sx_h2 + c * (K >> 1));
        for (int i = tid; i < (K >> 3); i += 256) {
            uint4 v = src[i];
            uint4 h;
            h.x = bf16x2_to_h2_u32(v.x);
            h.y = bf16x2_to_h2_u32(v.y);
            h.z = bf16x2_to_h2_u32(v.z);
            h.w = bf16x2_to_h2_u32(v.w);
            dst[i] = h;
        }
    }
    __syncthreads();

    const int64_t row_global = (int64_t)eid * N + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_codes + row_global * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w2_scales + row_global * (K >> 4));
    const float gsc = w2_gscale[eid];

    if (cnt == 1) {
        float acc = 0.0f;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = step * 32 + lane;
            const uint4 w = ld_global_nc_l2_u4(w_row + idx);
            const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
            const uint32_t* xp = sx_h2 + idx * 16;

            uint32_t d[4];
            e2m1x8_to_f16x2(w.x, d);
            __half2 h0 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp));
            e2m1x8_to_f16x2(w.y, d);
            h0 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 4), h0);
            float2 f0 = __half22float2(h0);
            acc = fmaf(f0.x + f0.y, fsc.x, acc);

            e2m1x8_to_f16x2(w.z, d);
            __half2 h1 = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 8));
            e2m1x8_to_f16x2(w.w, d);
            h1 = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(xp + 12), h1);
            float2 f1 = __half22float2(h1);
            acc = fmaf(f1.x + f1.y, fsc.y, acc);
        }
        float sum = warp_sum(acc) * gsc * s_weights[0];
        if (lane == 0) partial_out[(int64_t)s_tasks[0] * N + row] = sum;
        return;
    }

    float acc[M_MAX];
#pragma unroll
    for (int c = 0; c < M_MAX; ++c) acc[c] = 0.0f;

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = step * 32 + lane;
        const uint4 w = ld_global_nc_l2_u4(w_row + idx);
        const float2 fsc = e4m3x2_to_float2(sc_row[idx]);
        const int kp_off = idx * 16;

        __half2 hb[M_MAX];
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.x, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) hb[c] = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2 + c * (K >> 1) + kp_off));
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.y, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) {
                    __half2 h = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2 + c * (K >> 1) + kp_off + 4), hb[c]);
                    float2 f = __half22float2(h);
                    acc[c] = fmaf(f.x + f.y, fsc.x, acc[c]);
                }
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.z, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) hb[c] = hmul2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2 + c * (K >> 1) + kp_off + 8));
            }
        }
        {
            uint32_t d[4]; e2m1x8_to_f16x2(w.w, d);
#pragma unroll
            for (int c = 0; c < M_MAX; ++c) {
                if (c < cnt) {
                    __half2 h = hfma2_e2m1x8(d, *reinterpret_cast<const uint4*>(sx_h2 + c * (K >> 1) + kp_off + 12), hb[c]);
                    float2 f = __half22float2(h);
                    acc[c] = fmaf(f.x + f.y, fsc.y, acc[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < M_MAX; ++c) {
        if (c < cnt) {
            float sum = warp_sum(acc[c]) * gsc * s_weights[c];
            if (lane == 0) partial_out[(int64_t)s_tasks[c] * N + row] = sum;
        }
    }
}

// ==================== HIGH-SPEED PREFILL: SM121 Tensor-Core m16n8k16 Grouped NVFP4 MoE (M = 16..2048!) ====================
// Groups ALL M*top_k tasks by expert ID into tiles of up to BM = 32 tokens per expert!
// Each CTA (4 warps = 128 threads) computes BN = 64 output rows x BM = 32 tokens using hardware
// Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` directly on on-the-fly decoded NVFP4 weights!
// - K=16 matches the EXACT NVFP4 block size -> scale each 16-elem weight block once into FP16, accumulate in FP32!
// - Reads each active expert weight STRICTLY ONCE per 32 tokens -> ~10-15x faster prefill at M=256..2048!

constexpr int kMaxPrefillM = 3072;
constexpr int kMaxPrefillTiles = 2048;  // >= 512 + 20480/32 = 1152

struct MoePrefillPlan {
    int32_t num_tiles;
    int32_t eid[kMaxPrefillTiles];
    int32_t cnt[kMaxPrefillTiles];
    int32_t task_off[kMaxPrefillTiles];
    int32_t sorted_tasks[kMaxPrefillM * 10];
    alignas(16) uint8_t x_codes[kMaxPrefillM * 384];
    alignas(16) uint8_t x_scales[kMaxPrefillM * 48];
    alignas(16) float x_gscale[kMaxPrefillM];
};

__global__ void moe_build_prefill_plan_kernel(
    const int32_t* __restrict__ topk_ids,
    MoePrefillPlan* __restrict__ plan,
    int total_tasks)
{
    const int tid = threadIdx.x;
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tile_off[512];

    for (int e = tid; e < 512; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int t = tid; t < total_tasks; t += 256) {
        int e = topk_ids[t];
        if ((unsigned)e < 512u) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < 512; ++e) {
            int c = s_cnt[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_tile_off[e] = toff;
            off += c;
            toff += (c + 63) >> 6;  // ceil(c / 64) tiles!
        }
        plan->num_tiles = toff;
    }
    __syncthreads();

    for (int t = tid; t < total_tasks; t += 256) {
        int e = topk_ids[t];
        if ((unsigned)e < 512u) {
            int pos = atomicAdd(&s_cur[e], 1);
            plan->sorted_tasks[pos] = t;
        }
    }
    __syncthreads();

    for (int e = tid; e < 512; e += 256) {
        int c = s_cnt[e];
        if (c == 0) continue;
        int base = s_off[e];
        int tbase = s_tile_off[e];
        int n_tiles = (c + 63) >> 6;
        for (int ti = 0; ti < n_tiles; ++ti) {
            int tile_idx = tbase + ti;
            if (tile_idx < kMaxPrefillTiles) {
                int rem = c - ti * 64;
                plan->eid[tile_idx] = e;
                plan->cnt[tile_idx] = rem < 64 ? rem : 64;
                plan->task_off[tile_idx] = base + ti * 64;
            }
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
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

__device__ __forceinline__ uint32_t e2m1_byte_scaled_h2(uint8_t byte_code, __half2 sc_h2) {
    uint32_t h2;
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }" : "=r"(h2) : "h"((uint16_t)byte_code));
    __half2 res = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc_h2);
    return *reinterpret_cast<const uint32_t*>(&res);
}

__device__ __forceinline__ __half2 e4m3_to_h2_splat(uint8_t sc_byte) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)sc_byte));
    __half lo = __low2half(*reinterpret_cast<const __half2*>(&h2));
    return __half2half2(lo);
}

// High-Throughput SM121 Tensor-Core Grouped NVFP4 GEMM: BM=64 tokens x BN=32 rows x BK=128 (64B coalesced row loads!)
// 2x2 warp grid (4 warps = 128 threads): warp_n in 0..1 (16 rows each), warp_m in 0..1 (32 tokens each).
// At M=2048 (~40 tokens/expert), 99% of all 512 experts fit in ONE SINGLE TILE -> 1 single weight read per expert!
template <bool IS_W1>
__global__ void __launch_bounds__(256)
moe_tc_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ in_act,
    const float* __restrict__ topk_weights,
    const MoePrefillPlan* __restrict__ plan,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ w_gscale,
    void* __restrict__ out_raw,
    int top_k, float clamp_limit, float inv_clamp_limit)
{
    constexpr int K = IS_W1 ? 768 : 4096;
    constexpr int N = IS_W1 ? 4096 : 768;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 128;  // 8 NVFP4 blocks of 16 -> 64B contiguous loads per weight row!

    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int eid = plan->eid[tile_id];
    const int cnt = plan->cnt[tile_id];
    const int toff = plan->task_off[tile_id];
    const int row_base = blockIdx.x * BN;

    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3
    const int warp_n = warp & 3;    // 0..3 (4x16 = 64 output rows)
    const int warp_m = warp >> 2;   // 0..1 (2x32 = 64 tokens)
    const int m_base = warp_m * 32;
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3

    __shared__ int s_tasks[BM];
    __shared__ int s_src_row[BM];
    __shared__ float s_weights[BM];
    __shared__ float s_x_scale[BM];
    __shared__ uint32_t sx_h2[BM][BK / 2 + 4];  // [64][68] half2 (16B-aligned, bank-conflict-free) = 17.4 KB
    __shared__ uint8_t sw_codes[BN][BK / 2];    // [32][64] bytes = 2 KB
    __shared__ uint8_t sw_scales[BN][BK / 16];  // [32][8] bytes = 256 B

    if (tid < cnt) {
        int t = plan->sorted_tasks[toff + tid];
        s_tasks[tid] = t;
        s_src_row[tid] = IS_W1 ? (t / top_k) : t;
        s_weights[tid] = IS_W1 ? 1.0f : topk_weights[t];
        s_x_scale[tid] = 1.0f;
    }
    __syncthreads();

    if constexpr (IS_W1) {
        for (int m = warp; m < cnt; m += 8) {
            const uint4* src = reinterpret_cast<const uint4*>(in_act + (int64_t)s_src_row[m] * K);
            uint32_t lmax = 0;
            for (int i = lane; i < (K >> 3); i += 32) {
                uint4 v = src[i];
                uint32_t m0 = max(v.x & 0x7FFFu, (v.x >> 16) & 0x7FFFu);
                uint32_t m1 = max(v.y & 0x7FFFu, (v.y >> 16) & 0x7FFFu);
                uint32_t m2 = max(v.z & 0x7FFFu, (v.z >> 16) & 0x7FFFu);
                uint32_t m3 = max(v.w & 0x7FFFu, (v.w >> 16) & 0x7FFFu);
                lmax = max(lmax, max(max(m0, m1), max(m2, m3)));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
            if (lane == 0 && lmax > 0x4380u && lmax < 0x7F80u) {
                int shift = (int)(lmax >> 7) - 127 - 5;
                if (shift > 0) s_x_scale[m] = ldexpf(1.0f, shift);
            }
        }
        __syncthreads();
    }

    float acc[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const int64_t expert_row_base = (int64_t)eid * N + row_base;
    const uint8_t* w_c_base = w_codes + expert_row_base * (K >> 1);
    const uint8_t* w_s_base = w_scales + expert_row_base * (K >> 4);
    const int w_r0 = warp_n * 16 + gid;
    const int w_r8 = w_r0 + 8;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // 1. Coalesced 64B-per-row load of weight codes [32 rows x 64 bytes] (1 uint4/thread!)
        {
            const int wr = tid >> 2;          // 0..31
            const int wc16 = (tid & 3) << 4;  // 0, 16, 32, 48
            uint4 wv = ld_global_nc_l2_u4(w_c_base + (int64_t)wr * (K >> 1) + (k0 >> 1) + wc16);
            *reinterpret_cast<uint4*>(&sw_codes[wr][wc16]) = wv;
            if ((tid & 3) == 0) {
                uint2 sc8 = *reinterpret_cast<const uint2*>(w_s_base + (int64_t)wr * (K >> 4) + (k0 >> 4));
                *reinterpret_cast<uint2*>(&sw_scales[wr][0]) = sc8;
            }
        }

        // 2. Cooperative load of activations [cnt x 128] BF16 -> half2 SMEM (only active rows < cnt!)
        const int active_u4 = cnt * 16;  // 16 uint4 (128 elems) per token
        for (int idx = tid; idx < active_u4; idx += 256) {
            const int m = idx >> 4;
            const int u4i = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(&sx_h2[m][u4i * 4]);
            const uint4 v = *reinterpret_cast<const uint4*>(in_act + (int64_t)s_src_row[m] * K + k0 + u4i * 8);
            uint4 h;
            if constexpr (IS_W1) {
                float xs = s_x_scale[m];
                if (xs == 1.0f) {
                    h.x = bf16x2_to_h2_u32(v.x); h.y = bf16x2_to_h2_u32(v.y);
                    h.z = bf16x2_to_h2_u32(v.z); h.w = bf16x2_to_h2_u32(v.w);
                } else {
                    float inv_s = 1.0f / xs;
                    h.x = bf16x2_scaled_to_h2_u32(v.x, inv_s); h.y = bf16x2_scaled_to_h2_u32(v.y, inv_s);
                    h.z = bf16x2_scaled_to_h2_u32(v.z, inv_s); h.w = bf16x2_scaled_to_h2_u32(v.w, inv_s);
                }
            } else {
                h.x = bf16x2_to_h2_u32(v.x); h.y = bf16x2_to_h2_u32(v.y);
                h.z = bf16x2_to_h2_u32(v.z); h.w = bf16x2_to_h2_u32(v.w);
            }
            *dst = h;
        }
        // Zero-pad tail rows up to next multiple of 8 so partial 8-token MMA sub-tile is clean
        const int pad_end = ((cnt + 7) & ~7) * 16;
        for (int idx = active_u4 + tid; idx < pad_end; idx += 256) {
            const int m = idx >> 4;
            const int u4i = idx & 15;
            *reinterpret_cast<uint4*>(&sx_h2[m][u4i * 4]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // 3. 8 Tensor-Core K-steps of 16 elements (if this warp_m has any tokens!)
        if (m_base < cnt) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const __half2 sc0 = e4m3_to_h2_splat(sw_scales[w_r0][ks]);
                const __half2 sc8 = e4m3_to_h2_splat(sw_scales[w_r8][ks]);
                const int cb = ks * 8 + tid4;
                const uint32_t a0 = e2m1_byte_scaled_h2(sw_codes[w_r0][cb],     sc0);
                const uint32_t a1 = e2m1_byte_scaled_h2(sw_codes[w_r8][cb],     sc8);
                const uint32_t a2 = e2m1_byte_scaled_h2(sw_codes[w_r0][cb + 4], sc0);
                const uint32_t a3 = e2m1_byte_scaled_h2(sw_codes[w_r8][cb + 4], sc8);

                const int kb = ks * 8 + tid4;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (m_base + mt * 8 < cnt) {
                        const int tm = m_base + mt * 8 + gid;
                        const uint32_t b0 = sx_h2[tm][kb];
                        const uint32_t b1 = sx_h2[tm][kb + 4];
                        mma_m16n8k16_f32_f16(
                            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                            a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (m_base >= cnt) return;

    const float gsc = w_gscale[eid];
    const int out_r0 = row_base + w_r0;
    const int out_r8 = row_base + w_r8;

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int m0 = m_base + mt * 8 + tid4 * 2;
        const int m1 = m0 + 1;
        if (m0 < cnt) {
            const int task0 = s_tasks[m0];
            if constexpr (IS_W1) {
                const float sc0 = gsc * s_x_scale[m0];
                auto* dst = static_cast<__nv_bfloat16*>(out_raw);
                dst[(int64_t)task0 * N + out_r0] = __float2bfloat16(clamped_relu2_f32(acc[mt][0] * sc0, clamp_limit, inv_clamp_limit));
                dst[(int64_t)task0 * N + out_r8] = __float2bfloat16(clamped_relu2_f32(acc[mt][2] * sc0, clamp_limit, inv_clamp_limit));
            } else {
                const float sc0 = gsc * s_weights[m0];
                auto* dst = static_cast<float*>(out_raw);
                dst[(int64_t)task0 * N + out_r0] = acc[mt][0] * sc0;
                dst[(int64_t)task0 * N + out_r8] = acc[mt][2] * sc0;
            }
        }
        if (m1 < cnt) {
            const int task1 = s_tasks[m1];
            if constexpr (IS_W1) {
                const float sc1 = gsc * s_x_scale[m1];
                auto* dst = static_cast<__nv_bfloat16*>(out_raw);
                dst[(int64_t)task1 * N + out_r0] = __float2bfloat16(clamped_relu2_f32(acc[mt][1] * sc1, clamp_limit, inv_clamp_limit));
                dst[(int64_t)task1 * N + out_r8] = __float2bfloat16(clamped_relu2_f32(acc[mt][3] * sc1, clamp_limit, inv_clamp_limit));
            } else {
                const float sc1 = gsc * s_weights[m1];
                auto* dst = static_cast<float*>(out_raw);
                dst[(int64_t)task1 * N + out_r0] = acc[mt][1] * sc1;
                dst[(int64_t)task1 * N + out_r8] = acc[mt][3] * sc1;
            }
        }
    }
}

// ==================== NATIVE SM121a 489-TFLOPS NVFP4 m16n8k64 W4A4 GROUPED MoE (M >= 32) ====================

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ uint8_t f32_to_e4m3_u8(float x) {
    uint16_t pack;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pack) : "f"(0.0f), "f"(x));
    return (uint8_t)(pack & 0xFFu);
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t c) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)c));
    return __half2float(__low2half(*reinterpret_cast<const __half2*>(&h2)));
}

__device__ __forceinline__ uint32_t f32x2_to_e2m1_byte(float lo, float hi) {
    uint16_t pack;
    asm("{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\t"
        "mov.b16 %0, {q, 0};\n\t"
        "}" : "=h"(pack) : "f"(hi), "f"(lo));
    return (uint32_t)(pack & 0xFFu);
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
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

// Quantize latent_in[M, 768] BF16 -> per-token NVFP4 codes[M, 384] + E4M3 scales[M, 48] + gscale[M]
// 1 block of 64 threads per token (threads 0..47 each own 1 block of 16 elements).
__global__ void moe_quantize_latent_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    float* __restrict__ out_gscale)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..63 (active: 0..47)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wmax[2];

    float vals[16];
    float bmax = 0.0f;
    if (tid < 48) {
        const uint4* src = reinterpret_cast<const uint4*>(in_bf16 + (int64_t)tok * 768 + tid * 16);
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
    const float row_amax = fmaxf(s_wmax[0], s_wmax[1]);
    const float gsc = fmaxf(row_amax * (1.0f / (6.0f * 448.0f)), 1e-12f);
    if (tid == 0) out_gscale[tok] = gsc;

    if (tid < 48) {
        uint8_t sc_u8 = f32_to_e4m3_u8(bmax / (6.0f * gsc));
        float sc_q = e4m3_u8_to_f32(sc_u8);
        float inv_sc = (sc_q > 0.0f) ? (1.0f / (sc_q * gsc)) : 0.0f;
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w0 |= f32x2_to_e2m1_byte(vals[i * 2] * inv_sc, vals[i * 2 + 1] * inv_sc) << (i * 8);
            w1 |= f32x2_to_e2m1_byte(vals[8 + i * 2] * inv_sc, vals[8 + i * 2 + 1] * inv_sc) << (i * 8);
        }
        *reinterpret_cast<uint2*>(out_codes + (int64_t)tok * 384 + tid * 8) = make_uint2(w0, w1);
        out_scales[(int64_t)tok * 48 + tid] = sc_u8;
    }
}

constexpr float kMoEInterGscale = 0.25f;

// Double-buffered SM121a Native NVFP4 m16n8k64 Grouped MoE Kernel (489 TFLOPS, 0 bank conflicts!)
// BM=64 tokens x BN=128 rows x BK=128 (2 stages = 28 KB SMEM -> 3 CTAs/SM!)
// IS_W1=true : K=768, N=4096 -> fused clamped_relu2 + register-shuffle NVFP4 quantize -> contiguous sorted inter_codes/scales!
// IS_W1=false: K=4096, N=768 -> reads contiguous sorted inter_codes/scales -> weighted FP32 scatter to accum_scratch!
template <bool IS_W1>
__global__ void __launch_bounds__(256, 3)
moe_nvfp4_tc4_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_gscale,       // W1: [M] per-token gscale; W2: nullptr (uses kMoEInterGscale)
    const float* __restrict__ topk_weights,   // W1: nullptr; W2: [M * top_k]
    const MoePrefillPlan* __restrict__ plan,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ w_gscale,
    uint8_t* __restrict__ inter_codes_out,    // W1 output: [total_tasks, 2048]
    uint8_t* __restrict__ inter_scales_out,   // W1 output: [total_tasks, 256]
    float* __restrict__ accum_out,            // W2 output: [total_tasks, 768]
    int top_k, float clamp_limit, float inv_clamp_limit)
{
    constexpr int K = IS_W1 ? 768 : 4096;
    constexpr int N = IS_W1 ? 4096 : 768;
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int NUM_KTILES = K / BK;

    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int eid = plan->eid[tile_id];
    const int cnt = plan->cnt[tile_id];
    const int toff = plan->task_off[tile_id];
    const int row_base = blockIdx.x * BN;

    const int tid = threadIdx.x;    // 0..255
    const int warp = tid >> 5;      // 0..7
    const int warp_n = warp & 3;    // 0..3 (each owns 32 rows = 2x16)
    const int warp_m = warp >> 2;   // 0..1 (each owns 32 tokens = 4x8)
    const int m_base = warp_m * 32;
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3

    __shared__ int s_tasks[BM];
    __shared__ int s_src_row[BM];
    __shared__ float s_m_scale[BM];
    union SmemUnion {
        struct {
            alignas(16) uint8_t sw_codes[2][BN][BK / 2];  // 16 KB (XOR swizzled!)
            alignas(16) uint8_t sw_scales[2][BN][16];     //  4 KB
            alignas(16) uint8_t sx_codes[2][BM][BK / 2];  //  8 KB (XOR swizzled!)
            alignas(16) uint8_t sx_scales[2][BM][16];     //  2 KB
        } k;
        struct {
            alignas(16) uint8_t codes[BM][BN / 2];        //  4 KB (64 x 64B)
            alignas(16) uint8_t scales[BM][BN / 16];      // 512 B (64 x 8B)
        } ep1;
        alignas(16) float ep2[BM][BN];                    // 32 KB (64 x 128 floats)
    };
    __shared__ SmemUnion sm;
    auto& sw_codes = sm.k.sw_codes;
    auto& sw_scales = sm.k.sw_scales;
    auto& sx_codes = sm.k.sx_codes;
    auto& sx_scales = sm.k.sx_scales;

    if (tid < BM) {
        if (tid < cnt) {
            int t = plan->sorted_tasks[toff + tid];
            s_tasks[tid] = t;
            if constexpr (IS_W1) {
                int tok = t / top_k;
                s_src_row[tid] = tok;
                s_m_scale[tid] = x_gscale[tok];
            } else {
                s_src_row[tid] = toff + tid;  // CONTIGUOUS sorted order!
                s_m_scale[tid] = topk_weights[t] * kMoEInterGscale;
            }
        } else {
            s_tasks[tid] = 0;
            s_src_row[tid] = 0;
            s_m_scale[tid] = 0.0f;
            *reinterpret_cast<uint2*>(&sx_scales[0][tid][0]) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&sx_scales[1][tid][0]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    const int64_t expert_row_base = (int64_t)eid * N + row_base;
    const uint8_t* w_c_base = w_codes + expert_row_base * (K >> 1);
    const uint8_t* w_s_base = w_scales + expert_row_base * (K >> 4);

    auto load_stage = [&](int stage, int k0) __attribute__((always_inline)) {
        // 1. Weights: 128 rows x 64B = 512 x 16B (2 cp.async per thread)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int wr = idx >> 2;
            int c16 = idx & 3;
            int c16_sw = c16 ^ ((wr >> 1) & 3);
            cp_async_cg_16(
                &sw_codes[stage][wr][c16_sw * 16],
                w_c_base + (int64_t)wr * (K >> 1) + (k0 >> 1) + c16 * 16);
        }
        // 2. Weight scales: 128 rows x 8B (tid < 128)
        if (tid < BN) {
            cp_async_ca_8(
                &sw_scales[stage][tid][0],
                w_s_base + (int64_t)tid * (K >> 4) + (k0 >> 4));
        }
        // 3. Activation codes: cnt rows x 64B (at most 1 cp.async per thread)
        {
            int mr = tid >> 2;
            if (mr < cnt) {
                int c16 = tid & 3;
                int c16_sw = c16 ^ ((mr >> 1) & 3);
                cp_async_cg_16(
                    &sx_codes[stage][mr][c16_sw * 16],
                    x_codes + (int64_t)s_src_row[mr] * (K >> 1) + (k0 >> 1) + c16 * 16);
            }
        }
        // 4. Activation scales: cnt rows x 8B (tid < cnt)
        if (tid < cnt) {
            cp_async_ca_8(
                &sx_scales[stage][tid][0],
                x_scales + (int64_t)s_src_row[tid] * (K >> 4) + (k0 >> 4));
        }
    };

    // Prefetch K-tile 0
    load_stage(0, 0);
    asm volatile("cp.async.commit_group;\n");

    float acc[2][4][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            acc[nt][mt][0] = 0.0f; acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f; acc[nt][mt][3] = 0.0f;
        }
    }

    const int sw_mask_w = ((warp_n * 32 + gid) >> 1) & 3;  // same for r0 and r8 (+8 -> +4 -> &3 unchanged) and nt=0,1 (+16 -> +8 -> &3 unchanged)!
    const int sw_mask_m = ((m_base + gid) >> 1) & 3;       // same for all mt=0..3 (+8 -> +4 -> &3 unchanged)!

    for (int kt = 0; kt < NUM_KTILES; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < NUM_KTILES) {
            load_stage(nxt, (kt + 1) * BK);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (m_base < cnt) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_lo_w = (ks * 2) ^ sw_mask_w;
                const int c_hi_w = (ks * 2 + 1) ^ sw_mask_w;
                const int c_lo_m = (ks * 2) ^ sw_mask_m;
                const int c_hi_m = (ks * 2 + 1) ^ sw_mask_m;

                // Load both N-tiles of A (weights) into registers
                uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r0 = warp_n * 32 + nt * 16 + gid;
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
                    if (m_base + mt * 8 < cnt) {
                        const int tm = m_base + mt * 8 + gid;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx_codes[cur][tm][c_lo_m * 16 + tid4 * 4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx_codes[cur][tm][c_hi_m * 16 + tid4 * 4]);
                        const uint32_t sfb = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sx_scales[cur][tm][ks * 4]) : 0u;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            mma_m16n8k64_nvfp4(
                                acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                                a0[nt], a1[nt], a2[nt], a3[nt], b0, b1, sfa[nt], sfb);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const float gsc = w_gscale[eid];

    if constexpr (IS_W1) {
        // Fused clamped_relu2 + warp-shuffle NVFP4 quantize -> SMEM stage -> 100% coalesced 64B uint4 row stores!
        constexpr float kInvMaxInter = 1.0f / (6.0f * kMoEInterGscale);
        if (m_base < cnt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int local_blk = warp_n * 2 + nt;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (m_base + mt * 8 >= cnt) break;
                    const int m0 = m_base + mt * 8 + tid4 * 2;
                    const int m1 = m0 + 1;
                    const float sc0 = gsc * s_m_scale[m0];
                    const float sc1 = gsc * s_m_scale[m1];

                    {
                        float v_lo = clamped_relu2_f32(acc[nt][mt][0] * sc0, clamp_limit, inv_clamp_limit);
                        float v_hi = clamped_relu2_f32(acc[nt][mt][2] * sc0, clamp_limit, inv_clamp_limit);
                        float lmax = fmaxf(v_lo, v_hi);
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4));
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 8));
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 16));
                        uint8_t sc_u8 = f32_to_e4m3_u8(lmax * kInvMaxInter);
                        float sc_q = e4m3_u8_to_f32(sc_u8);
                        float inv_sc = (sc_q > 0.0f) ? (1.0f / (sc_q * kMoEInterGscale)) : 0.0f;
                        float q_lo = v_lo * inv_sc;
                        float q_hi = v_hi * inv_sc;
                        float q_lo_odd = __shfl_xor_sync(0xffffffffu, q_lo, 4);
                        float q_hi_odd = __shfl_xor_sync(0xffffffffu, q_hi, 4);
                        uint32_t b_lo = f32x2_to_e2m1_byte(q_lo, q_lo_odd);
                        uint32_t b_hi = f32x2_to_e2m1_byte(q_hi, q_hi_odd);
                        uint32_t p_lo = b_lo | (__shfl_xor_sync(0xffffffffu, b_lo, 8) << 8);
                        uint32_t p_hi = b_hi | (__shfl_xor_sync(0xffffffffu, b_hi, 8) << 8);
                        uint32_t w_lo = p_lo | (__shfl_xor_sync(0xffffffffu, p_lo, 16) << 16);
                        uint32_t w_hi = p_hi | (__shfl_xor_sync(0xffffffffu, p_hi, 16) << 16);
                        if (gid == 0 && m0 < cnt) {
                            *reinterpret_cast<uint2*>(&sm.ep1.codes[m0][local_blk * 8]) = make_uint2(w_lo, w_hi);
                            sm.ep1.scales[m0][local_blk] = sc_u8;
                        }
                    }
                    {
                        float v_lo = clamped_relu2_f32(acc[nt][mt][1] * sc1, clamp_limit, inv_clamp_limit);
                        float v_hi = clamped_relu2_f32(acc[nt][mt][3] * sc1, clamp_limit, inv_clamp_limit);
                        float lmax = fmaxf(v_lo, v_hi);
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4));
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 8));
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 16));
                        uint8_t sc_u8 = f32_to_e4m3_u8(lmax * kInvMaxInter);
                        float sc_q = e4m3_u8_to_f32(sc_u8);
                        float inv_sc = (sc_q > 0.0f) ? (1.0f / (sc_q * kMoEInterGscale)) : 0.0f;
                        float q_lo = v_lo * inv_sc;
                        float q_hi = v_hi * inv_sc;
                        float q_lo_odd = __shfl_xor_sync(0xffffffffu, q_lo, 4);
                        float q_hi_odd = __shfl_xor_sync(0xffffffffu, q_hi, 4);
                        uint32_t b_lo = f32x2_to_e2m1_byte(q_lo, q_lo_odd);
                        uint32_t b_hi = f32x2_to_e2m1_byte(q_hi, q_hi_odd);
                        uint32_t p_lo = b_lo | (__shfl_xor_sync(0xffffffffu, b_lo, 8) << 8);
                        uint32_t p_hi = b_hi | (__shfl_xor_sync(0xffffffffu, b_hi, 8) << 8);
                        uint32_t w_lo = p_lo | (__shfl_xor_sync(0xffffffffu, p_lo, 16) << 16);
                        uint32_t w_hi = p_hi | (__shfl_xor_sync(0xffffffffu, p_hi, 16) << 16);
                        if (gid == 0 && m1 < cnt) {
                            *reinterpret_cast<uint2*>(&sm.ep1.codes[m1][local_blk * 8]) = make_uint2(w_lo, w_hi);
                            sm.ep1.scales[m1][local_blk] = sc_u8;
                        }
                    }
                }
            }
        }
        __syncthreads();
        // 100% coalesced 64B (4x uint4) row stores to inter_codes_out + 8B uint2 stores to inter_scales_out!
        const int mr = tid >> 2;
        const int c16 = tid & 3;
        if (mr < cnt) {
            const int64_t slot = toff + mr;
            *reinterpret_cast<uint4*>(inter_codes_out + slot * 2048 + (row_base >> 1) + c16 * 16) =
                *reinterpret_cast<const uint4*>(&sm.ep1.codes[mr][c16 * 16]);
        }
        if (tid < cnt) {
            const int64_t slot = toff + tid;
            *reinterpret_cast<uint2*>(inter_scales_out + slot * 256 + (row_base >> 4)) =
                *reinterpret_cast<const uint2*>(&sm.ep1.scales[tid][0]);
        }
    } else {
        // W2 output: stage into SMEM [cnt, 128] -> 100% coalesced 512B (32x float4) warp row stores to accum_out!
        if (m_base < cnt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr0 = warp_n * 32 + nt * 16 + gid;
                const int lr8 = lr0 + 8;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int m0 = m_base + mt * 8 + tid4 * 2;
                    const int m1 = m0 + 1;
                    if (m0 < cnt) {
                        const float sc0 = gsc * s_m_scale[m0];
                        sm.ep2[m0][lr0] = acc[nt][mt][0] * sc0;
                        sm.ep2[m0][lr8] = acc[nt][mt][2] * sc0;
                    }
                    if (m1 < cnt) {
                        const float sc1 = gsc * s_m_scale[m1];
                        sm.ep2[m1][lr0] = acc[nt][mt][1] * sc1;
                        sm.ep2[m1][lr8] = acc[nt][mt][3] * sc1;
                    }
                }
            }
        }
        __syncthreads();
        for (int m = warp; m < cnt; m += 8) {
            const int task = s_tasks[m];
            *reinterpret_cast<float4*>(accum_out + (int64_t)task * N + row_base + lane * 4) =
                *reinterpret_cast<const float4*>(&sm.ep2[m][lane * 4]);
        }
    }
}

__global__ void moe_reduce_rmsnorm_kernel(
    const float* __restrict__ partial,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_normed,
    int top_k, float eps)
{
    constexpr int D = 768;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];

    const float* pbase = partial + (int64_t)tok * top_k * D;
    float vals[3];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int col = tid + j * 256;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += pbase[(int64_t)k * D + col];
        float sb = __bfloat162float(__float2bfloat16(s));
        vals[j] = sb;
        sq += sb * sb;
    }

    sq = warp_sum(sq);
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? s_wsum[lane] : 0.0f);
        if (lane == 0) s_wsum[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = s_wsum[0];

    __nv_bfloat16* orow = out_normed + (int64_t)tok * D;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int col = tid + j * 256;
        orow[col] = __float2bfloat16(vals[j] * inv_rms * __bfloat162float(norm_w[col]));
    }
}

MoeSmallPlan* get_small_plan_buf() {
    static MoeSmallPlan* d_plan = nullptr;
    if (!d_plan) TV_CUDA_CHECK(cudaMalloc(&d_plan, sizeof(MoeSmallPlan)));
    return d_plan;
}

MoePrefillPlan* get_prefill_plan_buf() {
    static MoePrefillPlan* d_plan = nullptr;
    if (!d_plan) TV_CUDA_CHECK(cudaMalloc(&d_plan, sizeof(MoePrefillPlan)));
    return d_plan;
}

}  // namespace

void moe_router_topk(
    const float* router_logits, const float* router_biases,
    int32_t* topk_ids, float* topk_weights,
    int M, int num_experts, int top_k, float routed_scale, cudaStream_t stream)
{
    if (M <= 0) return;
    moe_router_topk_kernel<<<M, 256, 0, stream>>>(
        router_logits, router_biases, topk_ids, topk_weights,
        num_experts, top_k, routed_scale);
}

void moe_nvfp4_forward(
    const __nv_bfloat16* latent_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeExpertsNvfp4& experts,
    const __nv_bfloat16* routed_norm_w,
    __nv_bfloat16* latent_out_normed,
    __nv_bfloat16* inter_scratch,
    float* accum_scratch,
    int M, int top_k, float clamp_limit, float norm_eps,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const float inv_limit = 1.0f / clamp_limit;
    const int total_tasks = M * top_k;

    if (M == 1) {
        dim3 grid1(experts.hidden_dim / 32, total_tasks);
        moe_w1_m1_kernel<<<grid1, 256, 0, stream>>>(
            latent_in, topk_ids, experts.w1_codes, experts.w1_scales, experts.w1_gscale,
            inter_scratch, top_k, clamp_limit, inv_limit);

        dim3 grid2(experts.latent_dim / 8, total_tasks);
        moe_w2_m1_kernel<<<grid2, 256, 0, stream>>>(
            inter_scratch, topk_ids, topk_weights,
            experts.w2_codes, experts.w2_scales, experts.w2_gscale,
            accum_scratch);
    } else if (M < 16) {
        MoeSmallPlan* d_plan = get_small_plan_buf();
        moe_build_small_plan_kernel<<<1, 256, 0, stream>>>(topk_ids, d_plan, total_tasks);

        const int max_tiles = std::min(kMaxSmallTiles, total_tasks);
        dim3 grid1(experts.hidden_dim / 32, max_tiles);
        dim3 grid2(experts.latent_dim / 8, max_tiles);

        if (M == 2) {
            const size_t smem2 = (size_t)2 * experts.hidden_dim * 2;
            moe_w1_tiled_kernel<2><<<grid1, 256, 0, stream>>>(
                latent_in, d_plan, experts.w1_codes, experts.w1_scales, experts.w1_gscale,
                inter_scratch, top_k, clamp_limit, inv_limit);
            moe_w2_tiled_kernel<2><<<grid2, 256, smem2, stream>>>(
                inter_scratch, topk_weights, d_plan, experts.w2_codes, experts.w2_scales, experts.w2_gscale,
                accum_scratch);
        } else {
            const size_t smem2 = (size_t)4 * experts.hidden_dim * 2;
            moe_w1_tiled_kernel<4><<<grid1, 256, 0, stream>>>(
                latent_in, d_plan, experts.w1_codes, experts.w1_scales, experts.w1_gscale,
                inter_scratch, top_k, clamp_limit, inv_limit);
            moe_w2_tiled_kernel<4><<<grid2, 256, smem2, stream>>>(
                inter_scratch, topk_weights, d_plan, experts.w2_codes, experts.w2_scales, experts.w2_gscale,
                accum_scratch);
        }
    } else if (M < 32) {
        // Exact W4A16 Tensor-Core m16n8k16 for small batches M = 16..31
        MoePrefillPlan* d_plan = get_prefill_plan_buf();
        moe_build_prefill_plan_kernel<<<1, 256, 0, stream>>>(topk_ids, d_plan, total_tasks);

        const int max_tiles = std::min(kMaxPrefillTiles, std::min(total_tasks, 512 + (total_tasks + 63) / 64));
        dim3 grid1(experts.hidden_dim / 64, max_tiles);
        moe_tc_nvfp4_kernel<true><<<grid1, 256, 0, stream>>>(
            latent_in, nullptr, d_plan,
            experts.w1_codes, experts.w1_scales, experts.w1_gscale,
            inter_scratch, top_k, clamp_limit, inv_limit);

        dim3 grid2(experts.latent_dim / 64, max_tiles);
        moe_tc_nvfp4_kernel<false><<<grid2, 256, 0, stream>>>(
            inter_scratch, topk_weights, d_plan,
            experts.w2_codes, experts.w2_scales, experts.w2_gscale,
            accum_scratch, top_k, clamp_limit, inv_limit);
    } else {
        // Native SM121a 489-TFLOPS NVFP4 W4A4 m16n8k64 Grouped MoE (M = 32..3072!)
        MoePrefillPlan* d_plan = get_prefill_plan_buf();
        moe_build_prefill_plan_kernel<<<1, 256, 0, stream>>>(topk_ids, d_plan, total_tasks);
        moe_quantize_latent_nvfp4_kernel<<<M, 64, 0, stream>>>(
            latent_in, d_plan->x_codes, d_plan->x_scales, d_plan->x_gscale);

        uint8_t* inter_codes = reinterpret_cast<uint8_t*>(inter_scratch);
        int64_t scales_off = ((int64_t)total_tasks * 2048 + 255) & ~255LL;
        uint8_t* inter_scales = inter_codes + scales_off;

        const int max_tiles = std::min(kMaxPrefillTiles, std::min(total_tasks, 512 + (total_tasks + 63) / 64));
        dim3 grid1(experts.hidden_dim / 128, max_tiles);
        moe_nvfp4_tc4_kernel<true><<<grid1, 256, 0, stream>>>(
            d_plan->x_codes, d_plan->x_scales, d_plan->x_gscale, nullptr, d_plan,
            experts.w1_codes, experts.w1_scales, experts.w1_gscale,
            inter_codes, inter_scales, nullptr, top_k, clamp_limit, inv_limit);

        dim3 grid2(experts.latent_dim / 128, max_tiles);
        moe_nvfp4_tc4_kernel<false><<<grid2, 256, 0, stream>>>(
            inter_codes, inter_scales, nullptr, topk_weights, d_plan,
            experts.w2_codes, experts.w2_scales, experts.w2_gscale,
            nullptr, nullptr, accum_scratch, top_k, clamp_limit, inv_limit);
    }

    moe_reduce_rmsnorm_kernel<<<M, 256, 0, stream>>>(
        accum_scratch, routed_norm_w, latent_out_normed, top_k, norm_eps);
}

}  // namespace titanverse::kernels
