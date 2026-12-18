#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <cfloat>

namespace titanverse::kernels {
namespace {

// ==================== Standard LayerNorm (with weight & bias, eps=1e-6) ====================
__global__ void __launch_bounds__(256)
layer_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int dim, float eps)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8], sv[8];

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + (int64_t)tok * dim);
    const int npairs = dim >> 1;

    float sum = 0.0f;
    for (int i = tid; i < npairs; i += 256) {
        float2 f = bf16x2_to_f2(xp[i]);
        sum += f.x + f.y;
    }
    sum = warp_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = t / (float)dim;
    }
    __syncthreads();
    const float mean = sm[0];

    float var = 0.0f;
    for (int i = tid; i < npairs; i += 256) {
        float2 f = bf16x2_to_f2(xp[i]);
        float d0 = f.x - mean;
        float d1 = f.y - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
    }
    var = warp_sum(var);
    if (lane == 0) sv[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? sv[lane] : 0.0f);
        if (lane == 0) sv[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_std = sv[0];

    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(b);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + (int64_t)tok * dim);
    for (int i = tid; i < npairs; i += 256) {
        float2 f = bf16x2_to_f2(xp[i]);
        float2 wf = bf16x2_to_f2(wp[i]);
        float2 bf = bf16x2_to_f2(bp[i]);
        float y0 = (f.x - mean) * inv_std * wf.x + bf.x;
        float y1 = (f.y - mean) * inv_std * wf.y + bf.y;
        __nv_bfloat162 r = __floats2bfloat162_rn(y0, y1);
        op[i] = *reinterpret_cast<uint32_t*>(&r);
    }
}

// ==================== Indexer K LayerNorm(128) + FP8 UE8M0 Cache Write ====================
// 1 block (128 threads) per token
__global__ void __launch_bounds__(128)
dsa_indexer_write_k_kernel(
    const __nv_bfloat16* __restrict__ wk_weights_out,  // [M, 132]
    const __nv_bfloat16* __restrict__ k_norm_w,        // [128]
    const __nv_bfloat16* __restrict__ k_norm_b,        // [128]
    uint8_t* __restrict__ idx_k_fp8_cache,             // [max_ctx, 128]
    float* __restrict__ idx_k_scale_cache,             // [max_ctx]
    int start_pos_val, const int32_t* d_start_pos, float eps)
{
    constexpr int D = 128;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    const int pos = start_pos + tok;

    __shared__ float sw[4];

    const float x = __bfloat162float(wk_weights_out[(int64_t)tok * 132 + tid]);
    float s = warp_sum(x);
    if (lane == 0) sw[warp] = s;
    __syncthreads();
    const float mean = (sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / (float)D);

    const float diff = x - mean;
    float v = warp_sum(diff * diff);
    if (lane == 0) sw[warp] = v;
    __syncthreads();
    const float inv_std = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / (float)D) + eps);

    const float kw = __bfloat162float(k_norm_w[tid]);
    const float kb = __bfloat162float(k_norm_b[tid]);
    // Exact BF16 rounding before FP8 quant (matching indexer.py line 349)
    const float normed = __bfloat162float(__float2bfloat16(diff * inv_std * kw + kb));

    float amax = warp_max(fabsf(normed));
    if (lane == 0) sw[warp] = amax;
    __syncthreads();
    const float total_amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
    const float scale = ue8m0_scale_from_amax(total_amax, 1e-10f, 448.0f);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    idx_k_fp8_cache[(int64_t)pos * D + tid] =
        (uint8_t)__nv_cvt_float_to_fp8(normed * inv_scale, __NV_SATFINITE, __NV_E4M3);
    if (tid == 0) {
        idx_k_scale_cache[pos] = scale;
    }
}

// ==================== DSA Indexer Q Quant + Score All Causal Keys + Radix Top-2048 ====================
// Computes scores[tok, 0..pos] ONLY when (start_pos + tok + 1) > topk!
// Grid: (ceil(max_pos/128), M) -> each thread scores 1 key position s across all 4 heads!
__global__ void __launch_bounds__(128)
dsa_indexer_score_kernel(
    const __nv_bfloat16* __restrict__ idx_q,           // [M, 4, 128]
    const __nv_bfloat16* __restrict__ wk_weights_out,  // [M, 132]
    const uint8_t* __restrict__ idx_k_fp8_cache,       // [max_ctx, 128]
    const float* __restrict__ idx_k_scale_cache,       // [max_ctx]
    float* __restrict__ scores,                        // [M, score_stride]
    int start_pos_val, const int32_t* d_start_pos, int topk, int score_stride)
{
    constexpr int NH = 4;
    constexpr int D = 128;
    constexpr float WEIGHTS_SCALE = 0.04419417382415922f;  // 128^-0.5 * 4^-0.5

    const int tok = blockIdx.y;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    const int seq_len = start_pos + tok + 1;
    if (seq_len <= topk) return;  // short context: no indexing needed!

    __shared__ uint8_t sq_fp8[NH][D];
    __shared__ float sw_eff[NH];
    __shared__ float s_tmp[4];

    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int h = 0; h < NH; ++h) {
        float qv = __bfloat162float(idx_q[((int64_t)tok * NH + h) * D + tid]);
        float am = warp_max(fabsf(qv));
        if (lane == 0) s_tmp[warp] = am;
        __syncthreads();
        float total_am = fmaxf(fmaxf(s_tmp[0], s_tmp[1]), fmaxf(s_tmp[2], s_tmp[3]));
        float q_sc = ue8m0_scale_from_amax(total_am, 1e-10f, 448.0f);
        float inv_q = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
        sq_fp8[h][tid] = (uint8_t)__nv_cvt_float_to_fp8(qv * inv_q, __NV_SATFINITE, __NV_E4M3);
        if (tid == 0) {
            float w = __bfloat162float(wk_weights_out[(int64_t)tok * 132 + 128 + h]);
            sw_eff[h] = w * q_sc * WEIGHTS_SCALE;
        }
        __syncthreads();
    }

    const int stride_s = gridDim.x * blockDim.x;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < seq_len; s += stride_s) {
        const uint32_t* k_row = reinterpret_cast<const uint32_t*>(idx_k_fp8_cache + (int64_t)s * D);
        float dots[NH] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 32; ++i) {
            uint32_t kw = k_row[i];
            uint32_t kh0, kh1;
            e4m3x4_to_f16x2(kw, kh0, kh1);
            float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0));
            float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                uint32_t qw = reinterpret_cast<const uint32_t*>(sq_fp8[h])[i];
                uint32_t qh0, qh1;
                e4m3x4_to_f16x2(qw, qh0, qh1);
                float2 qf0 = __half22float2(*reinterpret_cast<const __half2*>(&qh0));
                float2 qf1 = __half22float2(*reinterpret_cast<const __half2*>(&qh1));
                dots[h] = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, fmaf(qf1.y, kf1.y, dots[h]))));
            }
        }
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            total = fmaf(sw_eff[h], fmaxf(0.0f, dots[h]), total);
        }
        scores[(int64_t)tok * score_stride + s] = total * idx_k_scale_cache[s];
    }
}


// SM121 Tensor-Core DSA Indexer Score Kernel for Prefill (M >= 16):
// Each CTA (4 warps = 128 threads) handles BM = 16 query tokens x BK = 32 keys (grid-strided over seq_len!)
// across all 4 indexer heads using hardware mma.sync.aligned.m16n8k16! (~5-6x faster than scalar CUDA core indexer!)
__global__ void __launch_bounds__(128)
dsa_indexer_score_tc_kernel(
    const __nv_bfloat16* __restrict__ idx_q,           // [M, 4, 128]
    const __nv_bfloat16* __restrict__ wk_weights_out,  // [M, 132]
    const uint8_t* __restrict__ idx_k_fp8_cache,       // [max_ctx, 128]
    const float* __restrict__ idx_k_scale_cache,       // [max_ctx]
    float* __restrict__ scores,                        // [M, score_stride]
    int start_pos, int M, int topk, int score_stride)
{
    constexpr int NH = 4;
    constexpr int D = 128;
    constexpr int BM = 16;
    constexpr int BK = 32;
    constexpr float WEIGHTS_SCALE = 0.04419417382415922f;

    const int q_base = blockIdx.y * BM;
    const int q_cnt = min(BM, M - q_base);
    const int max_seq_in_tile = start_pos + q_base + q_cnt;
    if (max_seq_in_tile <= topk) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3

    // Shared memory: s_Q[4][16][68] half2 (17.4 KB) + s_K[32][68] half2 (8.7 KB) + sw_eff[16][4] + s_ksc[32] = 26.5 KB!
    __shared__ uint32_t s_Q[NH][BM][D / 2 + 4];
    __shared__ uint32_t s_K[BK][D / 2 + 4];
    __shared__ float sw_eff[BM][NH];
    __shared__ float s_ksc[BK];

    // 1. Quantize Q[q_base..q_base+q_cnt-1, 4, 128] to exact UE8M0 FP8 -> half2 in s_Q!
    //    4 warps handle (m, h) pairs: 64 pairs total -> 16 pairs/warp, 32 lanes x 4 elems = 128!
    for (int mh = warp; mh < BM * NH; mh += 4) {
        const int m = mh >> 2;
        const int h = mh & 3;
        if (m < q_cnt) {
            const int tok = q_base + m;
            const __nv_bfloat16* qr = idx_q + ((int64_t)tok * NH + h) * D;
            uint2 v = reinterpret_cast<const uint2*>(qr)[lane];
            float2 f0 = bf16x2_to_f2(v.x), f1 = bf16x2_to_f2(v.y);
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = warp_max(am);
            float q_sc = ue8m0_scale_from_amax(am, 1e-10f, 448.0f);
            float inv_q = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            // Exact FP8 E4M3 quantization round-trip -> half2 (preserves bit-exact FP8 indexer values!)
            uint8_t b0 = (uint8_t)__nv_cvt_float_to_fp8(f0.x * inv_q, __NV_SATFINITE, __NV_E4M3);
            uint8_t b1 = (uint8_t)__nv_cvt_float_to_fp8(f0.y * inv_q, __NV_SATFINITE, __NV_E4M3);
            uint8_t b2 = (uint8_t)__nv_cvt_float_to_fp8(f1.x * inv_q, __NV_SATFINITE, __NV_E4M3);
            uint8_t b3 = (uint8_t)__nv_cvt_float_to_fp8(f1.y * inv_q, __NV_SATFINITE, __NV_E4M3);
            uint32_t packed = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            uint32_t h0, h1;
            e4m3x4_to_f16x2(packed, h0, h1);
            s_Q[h][m][lane * 2]     = h0;
            s_Q[h][m][lane * 2 + 1] = h1;
            if (lane == 0) {
                float w = __bfloat162float(wk_weights_out[(int64_t)tok * 132 + 128 + h]);
                sw_eff[m][h] = w * q_sc * WEIGHTS_SCALE;
            }
        } else {
            s_Q[h][m][lane * 2] = 0u; s_Q[h][m][lane * 2 + 1] = 0u;
            if (lane == 0) sw_eff[m][h] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Grid-stride over K tiles of BK=32 keys across [0 .. max_seq_in_tile)
    const int k_stride = gridDim.x * BK;
    const int k_warp = warp * 8;
    const int kb_row = k_warp + gid;

    for (int k0 = blockIdx.x * BK; k0 < max_seq_in_tile; k0 += k_stride) {
        // Load 32 FP8 K rows -> half2 in s_K (128 threads: 32 rows x 32 uint32 = 1024 uint32 -> 8 per thread!)
        if (tid < BK) {
            int s = k0 + tid;
            s_ksc[tid] = (s < max_seq_in_tile) ? idx_k_scale_cache[s] : 0.0f;
        }
        for (int idx = tid; idx < BK * 32; idx += 128) {
            int r = idx >> 5;   // 0..31
            int w4 = idx & 31;  // 0..31 (4 FP8 bytes = 2 half2)
            int s = k0 + r;
            uint32_t h0 = 0u, h1 = 0u;
            if (s < max_seq_in_tile) {
                uint32_t kw = *reinterpret_cast<const uint32_t*>(idx_k_fp8_cache + (int64_t)s * D + w4 * 4);
                e4m3x4_to_f16x2(kw, h0, h1);
            }
            s_K[r][w4 * 2]     = h0;
            s_K[r][w4 * 2 + 1] = h1;
        }
        __syncthreads();

        // Accumulate sum_{h=0..3} sw_eff[m][h] * ReLU(Q[h, m] . K[s]) via Tensor Cores!
        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {  // 128 / 16 = 8 steps!
                int off = ks * 8 + tid4;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(s_Q[h][gid][off]), "r"(s_Q[h][gid + 8][off]),
                      "r"(s_Q[h][gid][off + 4]), "r"(s_Q[h][gid + 8][off + 4]),
                      "r"(s_K[kb_row][off]), "r"(s_K[kb_row][off + 4]));
            }
            float w0 = sw_eff[gid][h];
            float w8 = sw_eff[gid + 8][h];
            tot0 = fmaf(w0, fmaxf(0.0f, d0), tot0);
            tot1 = fmaf(w0, fmaxf(0.0f, d1), tot1);
            tot2 = fmaf(w8, fmaxf(0.0f, d2), tot2);
            tot3 = fmaf(w8, fmaxf(0.0f, d3), tot3);
        }

        const int kc0 = k_warp + tid4 * 2;
        const int kc1 = kc0 + 1;
        const int s0 = k0 + kc0;
        const int s1 = k0 + kc1;
        const float ks0 = s_ksc[kc0];
        const float ks1 = s_ksc[kc1];

        if (gid < q_cnt) {
            int tok0 = q_base + gid;
            int seq0 = start_pos + tok0 + 1;
            if (seq0 > topk) {
                if (s0 < seq0) scores[(int64_t)tok0 * score_stride + s0] = tot0 * ks0;
                if (s1 < seq0) scores[(int64_t)tok0 * score_stride + s1] = tot1 * ks1;
            }
        }
        if (gid + 8 < q_cnt) {
            int tok8 = q_base + gid + 8;
            int seq8 = start_pos + tok8 + 1;
            if (seq8 > topk) {
                if (s0 < seq8) scores[(int64_t)tok8 * score_stride + s0] = tot2 * ks0;
                if (s1 < seq8) scores[(int64_t)tok8 * score_stride + s1] = tot3 * ks1;
            }
        }
        __syncthreads();
    }
}

// Order-preserving float -> uint32 mapping for radix top-K
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact O(N) 4-pass 8-bit GPU Radix Top-K selection per token (1 block x 256 threads per token)
__global__ void __launch_bounds__(256)
dsa_radix_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_indices,
    int start_pos_val, const int32_t* d_start_pos, int topk, int score_stride)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    const int seq_len = start_pos + tok + 1;
    if (seq_len <= topk) return;

    const float* srow = scores + (int64_t)tok * score_stride;
    int32_t* out = topk_indices + (int64_t)tok * topk;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_write_cnt;

    if (tid == 0) {
        s_prefix = 0;
        s_rem = topk;
        s_write_cnt = 0;
    }
    __syncthreads();

    // 4 passes of 8-bit MSB-first radix selection to find exact K-th largest threshold!
    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        for (int i = tid; i < seq_len; i += 256) {
            uint32_t key = float_to_ordered_u32(srow[i]);
            if ((key & mask) == pref) {
                uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = (int)s_hist[b];
                if (c >= rem) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | ((uint32_t)chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix;

    // Pass 1: collect all indices strictly greater than threshold
    for (int i = tid; i < seq_len; i += 256) {
        if (float_to_ordered_u32(srow[i]) > thresh) {
            int pos = atomicAdd(&s_write_cnt, 1);
            if (pos < topk) out[pos] = i;
        }
    }
    __syncthreads();

    // Pass 2: fill ties equal to threshold up to exact topk
    for (int i = tid; i < seq_len; i += 256) {
        if (float_to_ordered_u32(srow[i]) == thresh) {
            int pos = atomicAdd(&s_write_cnt, 1);
            if (pos < topk) out[pos] = i;
        }
    }
}

// ==================== FP8 KV Cache Write (fp8_ds_mla exact format: 2x128 groups for K and V) ====================
__global__ void __launch_bounds__(128)
dsa_write_kv_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [M, 4608]: Q(4096) | K(256) | V(256)
    uint8_t* __restrict__ kv_fp8_cache,     // [max_ctx, 512]
    float* __restrict__ kv_scale_cache,     // [max_ctx, 4]
    int start_pos_val, const int32_t* d_start_pos)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    const int pos = start_pos + tok;

    __shared__ float sw[4];
    const __nv_bfloat16* kv_src = qkv + (int64_t)tok * 4608 + 4096;  // K(256)|V(256)
    uint8_t* dst = kv_fp8_cache + (int64_t)pos * 512;
    float* dst_sc = kv_scale_cache + (int64_t)pos * 4;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float val = __bfloat162float(kv_src[g * 128 + tid]);
        float am = warp_max(fabsf(val));
        if (lane == 0) sw[warp] = am;
        __syncthreads();
        float total_am = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
        float sc = ue8m0_scale_from_amax(total_am, 0.0f, 448.0f);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dst[g * 128 + tid] = (uint8_t)__nv_cvt_float_to_fp8(val * inv_sc, __NV_SATFINITE, __NV_E4M3);
        if (tid == 0) dst_sc[g] = sc;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
dsa_write_kv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ kv_bf16_cache,
    int start_pos_val, const int32_t* d_start_pos)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    const int pos = start_pos + tok;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(qkv + (int64_t)tok * 4608 + 4096);
    uint32_t* dst = reinterpret_cast<uint32_t*>(kv_bf16_cache + (int64_t)pos * 512);
    dst[tid] = src[tid];  // 256 threads x 2 bf16 = 512 bf16 exact!
}

// ==================== Ultra-Fast Shared-KV Sparse MQA Attention (FP8 & BF16) ====================
// 16 Q heads : 1 KV head, head_dim = 256, NoPE, scale = 0.0625f
// 1 block = 256 threads = 16 half-warps (1 half-warp of 16 threads per Q head)!
// Every KV row is loaded ONCE into shared memory and reused across ALL 16 Q heads (16x KV bandwidth win!!).
// Supports Split-K (`num_splits > 1`) for maximum SM utilization during decode!

template <bool IS_FP8, int NUM_SPLITS>
__global__ void __launch_bounds__(256)
dsa_sparse_mqa_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [M, 4608] (Q at offset 0: [M, 16, 256])
    const void* __restrict__ kv_cache_raw,         // FP8: uint8[max_ctx, 512]; BF16: bf16[max_ctx, 512]
    const float* __restrict__ kv_scale_cache,      // FP8 only: [max_ctx, 4]
    const int32_t* __restrict__ topk_indices,      // [M, topk] (used when seq_len > topk)
    __nv_bfloat16* __restrict__ attn_out,          // [M, 4096] (written directly if NUM_SPLITS == 1)
    float* __restrict__ split_scratch,             // [M, NUM_SPLITS, 16, 258] (acc[256], m, l) if NUM_SPLITS > 1
    int start_pos_val, const int32_t* d_start_pos, int topk)
{
    constexpr int NH = 16;
    constexpr int D = 256;
    constexpr float SCALE = 0.0625f;  // 256^-0.5

    const int split_id = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255
    const int h = tid >> 4;       // 0..15 (Q head)
    const int lane = tid & 15;    // 0..15 (owns 16 dims: lane*16 .. lane*16+15)

    const int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    const int seq_len = start_pos + tok + 1;
    const bool use_topk = (seq_len > topk);
    const int total_kv = use_topk ? topk : seq_len;

    const int kv_per_split = (total_kv + NUM_SPLITS - 1) / NUM_SPLITS;
    const int kv_begin = split_id * kv_per_split;
    const int kv_end = min(total_kv, kv_begin + kv_per_split);

    // Load Q[tok, h, lane*16 .. lane*16+15] into registers (scaled by 0.0625f!)
    float q[16];
    const uint4* q_ptr = reinterpret_cast<const uint4*>(
        qkv + (int64_t)tok * 4608 + h * D + lane * 16);
    uint4 qv0 = q_ptr[0];
    uint4 qv1 = q_ptr[1];
    float2 p;
    p = bf16x2_to_f2(qv0.x); q[0] = p.x * SCALE;  q[1] = p.y * SCALE;
    p = bf16x2_to_f2(qv0.y); q[2] = p.x * SCALE;  q[3] = p.y * SCALE;
    p = bf16x2_to_f2(qv0.z); q[4] = p.x * SCALE;  q[5] = p.y * SCALE;
    p = bf16x2_to_f2(qv0.w); q[6] = p.x * SCALE;  q[7] = p.y * SCALE;
    p = bf16x2_to_f2(qv1.x); q[8] = p.x * SCALE;  q[9] = p.y * SCALE;
    p = bf16x2_to_f2(qv1.y); q[10] = p.x * SCALE; q[11] = p.y * SCALE;
    p = bf16x2_to_f2(qv1.z); q[12] = p.x * SCALE; q[13] = p.y * SCALE;
    p = bf16x2_to_f2(qv1.w); q[14] = p.x * SCALE; q[15] = p.y * SCALE;

    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    // 4-row tiled shared-KV staging (8 KB SMEM): 4x fewer __syncthreads() barriers + vectorized 4B loads!
    constexpr int BK_ROWS = 4;
    __shared__ float s_k[BK_ROWS][D];
    __shared__ float s_v[BK_ROWS][D];
    __shared__ int s_valid[BK_ROWS];

    const int32_t* idx_row = use_topk ? (topk_indices + (int64_t)tok * topk) : nullptr;
    const int load_r = tid >> 6;          // 0..3 (which of the 4 rows this thread loads)
    const int load_c4 = (tid & 63) << 2;  // 0, 4, 8, ..., 252 (4 elements per thread!)

    for (int step = kv_begin; step < kv_end; step += BK_ROWS) {
        const int n_tile = min(BK_ROWS, kv_end - step);
        if (tid < BK_ROWS) {
            int p_idx = -1;
            if (tid < n_tile) {
                int kp = use_topk ? idx_row[step + tid] : (step + tid);
                if (kp >= 0 && kp < seq_len) p_idx = kp;
            }
            s_valid[tid] = p_idx;
        }
        __syncthreads();

        // All 256 threads load 4 KV rows in parallel (64 threads per row x 4 elems = 256 dims of K & V!)
        const int kv_pos = s_valid[load_r];
        if (kv_pos >= 0) {
            if constexpr (IS_FP8) {
                const uint8_t* row_u8 = static_cast<const uint8_t*>(kv_cache_raw) + (int64_t)kv_pos * 512;
                const float* sc = kv_scale_cache + (int64_t)kv_pos * 4;
                const int grp = load_c4 >> 7;
                const float sc_k = sc[grp];
                const float sc_v = sc[2 + grp];
                uint32_t wk = *reinterpret_cast<const uint32_t*>(row_u8 + load_c4);
                uint32_t wv = *reinterpret_cast<const uint32_t*>(row_u8 + 256 + load_c4);
                uint32_t kh0, kh1, vh0, vh1;
                e4m3x4_to_f16x2(wk, kh0, kh1);
                e4m3x4_to_f16x2(wv, vh0, vh1);
                float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0));
                float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
                float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vh0));
                float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vh1));
                *reinterpret_cast<float4*>(&s_k[load_r][load_c4]) = make_float4(kf0.x * sc_k, kf0.y * sc_k, kf1.x * sc_k, kf1.y * sc_k);
                *reinterpret_cast<float4*>(&s_v[load_r][load_c4]) = make_float4(vf0.x * sc_v, vf0.y * sc_v, vf1.x * sc_v, vf1.y * sc_v);
            } else {
                const __nv_bfloat16* row_bf = static_cast<const __nv_bfloat16*>(kv_cache_raw) + (int64_t)kv_pos * 512;
                uint2 wk = *reinterpret_cast<const uint2*>(row_bf + load_c4);
                uint2 wv = *reinterpret_cast<const uint2*>(row_bf + 256 + load_c4);
                float2 kf0 = bf16x2_to_f2(wk.x), kf1 = bf16x2_to_f2(wk.y);
                float2 vf0 = bf16x2_to_f2(wv.x), vf1 = bf16x2_to_f2(wv.y);
                *reinterpret_cast<float4*>(&s_k[load_r][load_c4]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                *reinterpret_cast<float4*>(&s_v[load_r][load_c4]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();

        // Compute 4 Q.K dots + fused tile online softmax + V accumulation!
        float dots[BK_ROWS];
        float tile_max = m_max;
#pragma unroll
        for (int r = 0; r < BK_ROWS; ++r) {
            if (s_valid[r] >= 0) {
                float dot = 0.0f;
                const float4* kl4 = reinterpret_cast<const float4*>(s_k[r] + lane * 16);
                float4 k0 = kl4[0], k1 = kl4[1], k2 = kl4[2], k3 = kl4[3];
                dot = fmaf(q[0], k0.x, fmaf(q[1], k0.y, fmaf(q[2], k0.z, fmaf(q[3], k0.w, dot))));
                dot = fmaf(q[4], k1.x, fmaf(q[5], k1.y, fmaf(q[6], k1.z, fmaf(q[7], k1.w, dot))));
                dot = fmaf(q[8], k2.x, fmaf(q[9], k2.y, fmaf(q[10], k2.z, fmaf(q[11], k2.w, dot))));
                dot = fmaf(q[12], k3.x, fmaf(q[13], k3.y, fmaf(q[14], k3.z, fmaf(q[15], k3.w, dot))));
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off, 16);
                }
                dots[r] = dot;
                tile_max = fmaxf(tile_max, dot);
            } else {
                dots[r] = -FLT_MAX;
            }
        }

        float rescale = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - tile_max);
        l_sum *= rescale;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] *= rescale;
        m_max = tile_max;

#pragma unroll
        for (int r = 0; r < BK_ROWS; ++r) {
            if (s_valid[r] >= 0) {
                float p_val = expf(dots[r] - tile_max);
                l_sum += p_val;
                const float4* vl4 = reinterpret_cast<const float4*>(s_v[r] + lane * 16);
                float4 v0 = vl4[0], v1 = vl4[1], v2 = vl4[2], v3 = vl4[3];
                acc[0] = fmaf(p_val, v0.x, acc[0]); acc[1] = fmaf(p_val, v0.y, acc[1]);
                acc[2] = fmaf(p_val, v0.z, acc[2]); acc[3] = fmaf(p_val, v0.w, acc[3]);
                acc[4] = fmaf(p_val, v1.x, acc[4]); acc[5] = fmaf(p_val, v1.y, acc[5]);
                acc[6] = fmaf(p_val, v1.z, acc[6]); acc[7] = fmaf(p_val, v1.w, acc[7]);
                acc[8] = fmaf(p_val, v2.x, acc[8]); acc[9] = fmaf(p_val, v2.y, acc[9]);
                acc[10] = fmaf(p_val, v2.z, acc[10]); acc[11] = fmaf(p_val, v2.w, acc[11]);
                acc[12] = fmaf(p_val, v3.x, acc[12]); acc[13] = fmaf(p_val, v3.y, acc[13]);
                acc[14] = fmaf(p_val, v3.z, acc[14]); acc[15] = fmaf(p_val, v3.w, acc[15]);
            }
        }
        __syncthreads();
    }

    if constexpr (NUM_SPLITS == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* out_h = attn_out + (int64_t)tok * 4096 + h * D + lane * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_h[i] = __float2bfloat16(acc[i] * inv_l);
        }
    } else {
        // Store partial (acc[256], m_max, l_sum) to split_scratch[tok, split_id, h, 258]
        float* dst = split_scratch + (((int64_t)tok * NUM_SPLITS + split_id) * NH + h) * 258;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[lane * 16 + i] = acc[i];
        }
        if (lane == 0) {
            dst[256] = m_max;
            dst[257] = l_sum;
        }
    }
}

template <int NUM_SPLITS>
__global__ void __launch_bounds__(256)
dsa_merge_splits_kernel(
    const float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ attn_out)
{
    constexpr int NH = 16;
    constexpr int D = 256;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int h = tid >> 4;
    const int lane = tid & 15;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < NUM_SPLITS; ++sp) {
        const float* src = split_scratch + (((int64_t)tok * NUM_SPLITS + sp) * NH + h) * 258;
        g_max = fmaxf(g_max, src[256]);
    }

    float g_l = 0.0f;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int sp = 0; sp < NUM_SPLITS; ++sp) {
        const float* src = split_scratch + (((int64_t)tok * NUM_SPLITS + sp) * NH + h) * 258;
        float m = src[256];
        float l = src[257];
        if (l <= 0.0f) continue;
        float w = expf(m - g_max);
        g_l += l * w;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] = fmaf(src[lane * 16 + i], w, acc[i]);
        }
    }

    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    __nv_bfloat16* out_h = attn_out + (int64_t)tok * 4096 + h * D + lane * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_h[i] = __float2bfloat16(acc[i] * inv_l);
    }
}

void launch_indexer_topk_impl(
    const __nv_bfloat16* idx_q, const __nv_bfloat16* wk_weights_out,
    const uint8_t* idx_k_fp8_cache, const float* idx_k_scale_cache,
    int32_t* topk_indices, float* scores_scratch,
    int start_pos, const int32_t* d_start_pos, int M, int topk, int max_score_len,
    cudaStream_t stream)
{
    if (M <= 0) return;
    if (!d_start_pos && (start_pos + M) <= topk) return;  // fast short-context skip!

    // For indirect (CUDA Graph) mode, launch enough blocks to cover max_score_len;
    // when seq_len <= topk, kernels return immediately on instruction 1 (<1 us)!
    int score_stride = max_score_len;
    if (!d_start_pos && M >= 16) {
        int n_qtiles = (M + 15) / 16;
        int grid_x = std::min((score_stride + 31) / 32, 96);
        dim3 grid(std::max(1, grid_x), n_qtiles);
        dsa_indexer_score_tc_kernel<<<grid, 128, 0, stream>>>(
            idx_q, wk_weights_out, idx_k_fp8_cache, idx_k_scale_cache,
            scores_scratch, start_pos, M, topk, score_stride);
    } else {
        int grid_x = std::min((score_stride + 127) / 128, 384);
        dim3 grid(grid_x, M);
        dsa_indexer_score_kernel<<<grid, 128, 0, stream>>>(
            idx_q, wk_weights_out, idx_k_fp8_cache, idx_k_scale_cache,
            scores_scratch, start_pos, d_start_pos, topk, score_stride);
    }
    dsa_radix_topk_kernel<<<M, 256, 0, stream>>>(
        scores_scratch, topk_indices, start_pos, d_start_pos, topk, score_stride);
}


// ==================== SM121 Tensor-Core Flash-MQA Prefill (M > 8, 16 Q heads : 1 KV head, D=256) ====================
__device__ __forceinline__ void dsa_mma_m16n8k16(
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

template <bool IS_FP8>
__global__ void __launch_bounds__(128)
dsa_flash_mqa_tc_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [M, 4608]
    const void* __restrict__ kv_cache_raw,         // FP8 [max_ctx, 512] or BF16 [max_ctx, 512]
    const float* __restrict__ kv_scale_cache,      // FP8 [max_ctx, 4] or nullptr
    const int32_t* __restrict__ topk_indices,      // [M, topk]
    __nv_bfloat16* __restrict__ attn_out,          // [M, 4096]
    int start_pos, int topk)
{
    constexpr int NH = 16;
    constexpr int D = 256;
    constexpr int BK = 32;
    constexpr float SCALE = 0.0625f;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;   // 0..127
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;     // 0..31
    const int gid = lane >> 2;     // 0..7
    const int tid4 = lane & 3;     // 0..3

    const int seq_len = start_pos + tok + 1;
    const bool use_topk = (seq_len > topk);
    const int total_kv = use_topk ? topk : seq_len;
    const int32_t* idx_row = use_topk ? (topk_indices + (int64_t)tok * topk) : nullptr;

    __shared__ uint32_t s_q[NH][D / 2 + 4];
    __shared__ union {
        uint32_t k_h2[BK][D / 2 + 4];
        __half vt_h[D][BK + 2];
    } s_kv;
    __shared__ float s_scores[NH][BK];
    __shared__ uint32_t s_p_h2[NH][BK / 2 + 2];
    __shared__ int s_kv_pos[BK];
    __shared__ __half2 s_ksc[BK][2];
    __shared__ __half2 s_vsc[BK][2];
    __shared__ float s_m[NH];
    __shared__ float s_l[NH];
    __shared__ float s_rescale[NH];

    const uint32_t* q_base = reinterpret_cast<const uint32_t*>(qkv + (int64_t)tok * 4608);
    for (int idx = tid; idx < NH * (D / 2); idx += 128) {
        int h = idx >> 7;
        int c2 = idx & 127;
        float2 f = bf16x2_to_f2(q_base[h * 128 + c2]);
        __half2 hh = __floats2half2_rn(f.x * SCALE, f.y * SCALE);
        s_q[h][c2] = *reinterpret_cast<const uint32_t*>(&hh);
    }
    if (tid < NH) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }

    for (int k0 = 0; k0 < total_kv; k0 += BK) {
        const int tile_len = min(BK, total_kv - k0);
        if (tid < BK) {
            int kp = -1;
            if (tid < tile_len) {
                int cand = use_topk ? idx_row[k0 + tid] : (k0 + tid);
                if (cand >= 0 && cand < seq_len) kp = cand;
            }
            s_kv_pos[tid] = kp;
            if constexpr (IS_FP8) {
                if (kp >= 0) {
                    float4 sc4 = *reinterpret_cast<const float4*>(kv_scale_cache + (int64_t)kp * 4);
                    s_ksc[tid][0] = __float2half2_rn(sc4.x);
                    s_ksc[tid][1] = __float2half2_rn(sc4.y);
                    s_vsc[tid][0] = __float2half2_rn(sc4.z);
                    s_vsc[tid][1] = __float2half2_rn(sc4.w);
                } else {
                    __half2 z = __float2half2_rn(0.0f);
                    s_ksc[tid][0] = z; s_ksc[tid][1] = z;
                    s_vsc[tid][0] = z; s_vsc[tid][1] = z;
                }
            }
        }
        __syncthreads();

        // 16B uint4 coalesced K loads: 32 rows x 16 uint4 (16 FP8 elems each) = 512 loads -> 4/thread!
        if constexpr (IS_FP8) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4;
                const int c16 = (idx & 15) << 4;
                const int kv_pos = s_kv_pos[r];
                uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0);
                if (kv_pos >= 0) {
                    const uint8_t* row_u8 = static_cast<const uint8_t*>(kv_cache_raw) + (int64_t)kv_pos * 512;
                    const __half2 sc_h2 = s_ksc[r][c16 >> 7];
                    uint4 wk = *reinterpret_cast<const uint4*>(row_u8 + c16);
                    uint32_t kh[8];
                    e4m3x4_to_f16x2(wk.x, kh[0], kh[1]);
                    e4m3x4_to_f16x2(wk.y, kh[2], kh[3]);
                    e4m3x4_to_f16x2(wk.z, kh[4], kh[5]);
                    e4m3x4_to_f16x2(wk.w, kh[6], kh[7]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        __half2 res = __hmul2(*reinterpret_cast<const __half2*>(&kh[j]), sc_h2);
                        kh[j] = *reinterpret_cast<const uint32_t*>(&res);
                    }
                    o0 = make_uint4(kh[0], kh[1], kh[2], kh[3]);
                    o1 = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                }
                *reinterpret_cast<uint4*>(&s_kv.k_h2[r][(c16 >> 1) + 0]) = o0;
                *reinterpret_cast<uint4*>(&s_kv.k_h2[r][(c16 >> 1) + 4]) = o1;
            }
        } else {
            for (int idx = tid; idx < BK * 32; idx += 128) {
                const int r = idx >> 5;
                const int c8 = (idx & 31) << 3;
                const int kv_pos = s_kv_pos[r];
                uint4 o0 = make_uint4(0, 0, 0, 0);
                if (kv_pos >= 0) {
                    const __nv_bfloat16* row_bf = static_cast<const __nv_bfloat16*>(kv_cache_raw) + (int64_t)kv_pos * 512;
                    uint4 wk = *reinterpret_cast<const uint4*>(row_bf + c8);
                    o0 = make_uint4(bf16x2_to_h2_u32(wk.x), bf16x2_to_h2_u32(wk.y),
                                    bf16x2_to_h2_u32(wk.z), bf16x2_to_h2_u32(wk.w));
                }
                *reinterpret_cast<uint4*>(&s_kv.k_h2[r][c8 >> 1]) = o0;
            }
        }
        __syncthreads();

        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        const int k_warp = warp * 8;
        const int kb_row = k_warp + gid;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int c_off = ks * 8 + tid4;
            const uint32_t a0 = s_q[gid][c_off];
            const uint32_t a1 = s_q[gid + 8][c_off];
            const uint32_t a2 = s_q[gid][c_off + 4];
            const uint32_t a3 = s_q[gid + 8][c_off + 4];
            const uint32_t b0 = s_kv.k_h2[kb_row][c_off];
            const uint32_t b1 = s_kv.k_h2[kb_row][c_off + 4];
            dsa_mma_m16n8k16(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
        }
        const int kc0 = k_warp + tid4 * 2;
        const int kc1 = kc0 + 1;
        s_scores[gid][kc0]     = (s_kv_pos[kc0] >= 0) ? sc0 : -FLT_MAX;
        s_scores[gid][kc1]     = (s_kv_pos[kc1] >= 0) ? sc1 : -FLT_MAX;
        s_scores[gid + 8][kc0] = (s_kv_pos[kc0] >= 0) ? sc2 : -FLT_MAX;
        s_scores[gid + 8][kc1] = (s_kv_pos[kc1] >= 0) ? sc3 : -FLT_MAX;
        __syncthreads();

        {
            const int h = tid >> 3;
            const int tl = tid & 7;
            const float* srow = s_scores[h] + tl * 4;
            float v0 = srow[0], v1 = srow[1], v2 = srow[2], v3 = srow[3];
            float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off, 8));

            const float old_m = s_m[h];
            const float new_m = fmaxf(old_m, lmax);
            const float rescale = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
            float p0 = (v0 > -1e30f) ? __expf(v0 - new_m) : 0.0f;
            float p1 = (v1 > -1e30f) ? __expf(v1 - new_m) : 0.0f;
            float p2 = (v2 > -1e30f) ? __expf(v2 - new_m) : 0.0f;
            float p3 = (v3 > -1e30f) ? __expf(v3 - new_m) : 0.0f;
            float lsum = p0 + p1 + p2 + p3;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off, 8);

            __half2 ph0 = __floats2half2_rn(p0, p1);
            __half2 ph1 = __floats2half2_rn(p2, p3);
            s_p_h2[h][tl * 2]     = *reinterpret_cast<const uint32_t*>(&ph0);
            s_p_h2[h][tl * 2 + 1] = *reinterpret_cast<const uint32_t*>(&ph1);
            if (tl == 0) {
                s_m[h] = new_m;
                s_l[h] = s_l[h] * rescale + lsum;
                s_rescale[h] = rescale;
            }
        }

        // 16B uint4 coalesced V loads -> zero-bank-conflict vt_h[D][BK+2]!
        if constexpr (IS_FP8) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4;
                const int c16 = (idx & 15) << 4;
                const int kv_pos = s_kv_pos[r];
                __half vh[16];
                if (kv_pos >= 0) {
                    const uint8_t* row_u8 = static_cast<const uint8_t*>(kv_cache_raw) + (int64_t)kv_pos * 512;
                    const __half2 sc_h2 = s_vsc[r][c16 >> 7];
                    uint4 wv = *reinterpret_cast<const uint4*>(row_u8 + 256 + c16);
                    uint32_t tmp[8];
                    e4m3x4_to_f16x2(wv.x, tmp[0], tmp[1]);
                    e4m3x4_to_f16x2(wv.y, tmp[2], tmp[3]);
                    e4m3x4_to_f16x2(wv.z, tmp[4], tmp[5]);
                    e4m3x4_to_f16x2(wv.w, tmp[6], tmp[7]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        __half2 res = __hmul2(*reinterpret_cast<const __half2*>(&tmp[j]), sc_h2);
                        vh[j * 2]     = __low2half(res);
                        vh[j * 2 + 1] = __high2half(res);
                    }
                } else {
                    __half zh = __float2half(0.0f);
#pragma unroll
                    for (int j = 0; j < 16; ++j) vh[j] = zh;
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) s_kv.vt_h[c16 + j][r] = vh[j];
            }
        } else {
            for (int idx = tid; idx < BK * 32; idx += 128) {
                const int r = idx >> 5;
                const int c8 = (idx & 31) << 3;
                const int kv_pos = s_kv_pos[r];
                __half vh[8];
                if (kv_pos >= 0) {
                    const __nv_bfloat16* row_bf = static_cast<const __nv_bfloat16*>(kv_cache_raw) + (int64_t)kv_pos * 512;
                    uint4 wv = *reinterpret_cast<const uint4*>(row_bf + 256 + c8);
                    uint32_t tmp[4] = {
                        bf16x2_to_h2_u32(wv.x), bf16x2_to_h2_u32(wv.y),
                        bf16x2_to_h2_u32(wv.z), bf16x2_to_h2_u32(wv.w)
                    };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        vh[j * 2]     = __low2half(*reinterpret_cast<const __half2*>(&tmp[j]));
                        vh[j * 2 + 1] = __high2half(*reinterpret_cast<const __half2*>(&tmp[j]));
                    }
                } else {
                    __half zh = __float2half(0.0f);
#pragma unroll
                    for (int j = 0; j < 8; ++j) vh[j] = zh;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) s_kv.vt_h[c8 + j][r] = vh[j];
            }
        }
        __syncthreads();

        const float rs0 = s_rescale[gid];
        const float rs8 = s_rescale[gid + 8];
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o_acc[dn][0] *= rs0; o_acc[dn][1] *= rs0;
            o_acc[dn][2] *= rs8; o_acc[dn][3] *= rs8;
        }

        const int d_warp = warp * 64;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int pk = ks * 8 + tid4;
            const uint32_t a0 = s_p_h2[gid][pk];
            const uint32_t a1 = s_p_h2[gid + 8][pk];
            const uint32_t a2 = s_p_h2[gid][pk + 4];
            const uint32_t a3 = s_p_h2[gid + 8][pk + 4];
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const int d_row = d_warp + dn * 8 + gid;
                const uint32_t* vt_u32 = reinterpret_cast<const uint32_t*>(s_kv.vt_h[d_row]);
                const uint32_t b0 = vt_u32[pk];
                const uint32_t b1 = vt_u32[pk + 4];
                dsa_mma_m16n8k16(
                    o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (s_l[gid] > 0.0f) ? (1.0f / s_l[gid]) : 0.0f;
    const float inv_l8 = (s_l[gid + 8] > 0.0f) ? (1.0f / s_l[gid + 8]) : 0.0f;
    const int d_warp = warp * 64;
    __nv_bfloat16* out_base = attn_out + (int64_t)tok * 4096;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        const int d0 = d_warp + dn * 8 + tid4 * 2;
        out_base[gid * D + d0]           = __float2bfloat16(o_acc[dn][0] * inv_l0);
        out_base[gid * D + d0 + 1]       = __float2bfloat16(o_acc[dn][1] * inv_l0);
        out_base[(gid + 8) * D + d0]     = __float2bfloat16(o_acc[dn][2] * inv_l8);
        out_base[(gid + 8) * D + d0 + 1] = __float2bfloat16(o_acc[dn][3] * inv_l8);
    }
}

template <bool IS_FP8>
void launch_sparse_mqa_impl(
    const __nv_bfloat16* qkv, const void* kv_cache, const float* kv_scales,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    int start_pos, const int32_t* d_start_pos, int M, int topk, cudaStream_t stream)
{
    if (M <= 0) return;
    if (M <= 8) {
        constexpr int kSplits = 16;
        dim3 grid(kSplits, M);
        dsa_sparse_mqa_kernel<IS_FP8, kSplits><<<grid, 256, 0, stream>>>(
            qkv, kv_cache, kv_scales, topk_indices, attn_out, split_scratch,
            start_pos, d_start_pos, topk);
        dsa_merge_splits_kernel<kSplits><<<M, 256, 0, stream>>>(split_scratch, attn_out);
    } else if (!d_start_pos) {
        dsa_flash_mqa_tc_kernel<IS_FP8><<<M, 128, 0, stream>>>(
            qkv, kv_cache, kv_scales, topk_indices, attn_out, start_pos, topk);
    } else {
        dim3 grid(1, M);
        dsa_sparse_mqa_kernel<IS_FP8, 1><<<grid, 256, 0, stream>>>(
            qkv, kv_cache, kv_scales, topk_indices, attn_out, nullptr,
            start_pos, d_start_pos, topk);
    }
}

}  // namespace

void layer_norm(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
    __nv_bfloat16* out, int M, int dim, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    layer_norm_kernel<<<M, 256, 0, stream>>>(x, weight, bias, out, dim, eps);
}

void dsa_indexer_write_k(
    const __nv_bfloat16* wk_weights_out, const __nv_bfloat16* k_norm_w, const __nv_bfloat16* k_norm_b,
    uint8_t* idx_k_fp8_cache, float* idx_k_scale_cache,
    int start_pos, int M, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    dsa_indexer_write_k_kernel<<<M, 128, 0, stream>>>(
        wk_weights_out, k_norm_w, k_norm_b, idx_k_fp8_cache, idx_k_scale_cache, start_pos, nullptr, eps);
}

void dsa_indexer_write_k_indirect(
    const __nv_bfloat16* wk_weights_out, const __nv_bfloat16* k_norm_w, const __nv_bfloat16* k_norm_b,
    uint8_t* idx_k_fp8_cache, float* idx_k_scale_cache,
    const int32_t* d_start_pos, int M, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    dsa_indexer_write_k_kernel<<<M, 128, 0, stream>>>(
        wk_weights_out, k_norm_w, k_norm_b, idx_k_fp8_cache, idx_k_scale_cache, 0, d_start_pos, eps);
}

void dsa_indexer_topk(
    const __nv_bfloat16* idx_q, const __nv_bfloat16* wk_weights_out,
    const uint8_t* idx_k_fp8_cache, const float* idx_k_scale_cache,
    int32_t* topk_indices, float* scores_scratch,
    int start_pos, int M, int topk, cudaStream_t stream)
{
    launch_indexer_topk_impl(idx_q, wk_weights_out, idx_k_fp8_cache, idx_k_scale_cache,
                             topk_indices, scores_scratch, start_pos, nullptr, M, topk,
                             start_pos + M, stream);
}

void dsa_indexer_topk_indirect(
    const __nv_bfloat16* idx_q, const __nv_bfloat16* wk_weights_out,
    const uint8_t* idx_k_fp8_cache, const float* idx_k_scale_cache,
    int32_t* topk_indices, float* scores_scratch,
    const int32_t* d_start_pos, int M, int topk, int max_ctx, cudaStream_t stream)
{
    launch_indexer_topk_impl(idx_q, wk_weights_out, idx_k_fp8_cache, idx_k_scale_cache,
                             topk_indices, scores_scratch, 0, d_start_pos, M, topk,
                             max_ctx, stream);
}

void dsa_write_kv_fp8(
    const __nv_bfloat16* qkv, uint8_t* kv_fp8_cache, float* kv_scale_cache,
    int start_pos, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    dsa_write_kv_fp8_kernel<<<M, 128, 0, stream>>>(qkv, kv_fp8_cache, kv_scale_cache, start_pos, nullptr);
}

void dsa_write_kv_fp8_indirect(
    const __nv_bfloat16* qkv, uint8_t* kv_fp8_cache, float* kv_scale_cache,
    const int32_t* d_start_pos, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    dsa_write_kv_fp8_kernel<<<M, 128, 0, stream>>>(qkv, kv_fp8_cache, kv_scale_cache, 0, d_start_pos);
}

void dsa_write_kv_bf16(
    const __nv_bfloat16* qkv, __nv_bfloat16* kv_bf16_cache,
    int start_pos, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    dsa_write_kv_bf16_kernel<<<M, 256, 0, stream>>>(qkv, kv_bf16_cache, start_pos, nullptr);
}

void dsa_write_kv_bf16_indirect(
    const __nv_bfloat16* qkv, __nv_bfloat16* kv_bf16_cache,
    const int32_t* d_start_pos, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    dsa_write_kv_bf16_kernel<<<M, 256, 0, stream>>>(qkv, kv_bf16_cache, 0, d_start_pos);
}

void dsa_sparse_mqa_fp8(
    const __nv_bfloat16* qkv, const uint8_t* kv_fp8_cache, const float* kv_scale_cache,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    int start_pos, int M, int topk, cudaStream_t stream)
{
    launch_sparse_mqa_impl<true>(qkv, kv_fp8_cache, kv_scale_cache, topk_indices, attn_out,
                                 split_scratch, start_pos, nullptr, M, topk, stream);
}

void dsa_sparse_mqa_fp8_indirect(
    const __nv_bfloat16* qkv, const uint8_t* kv_fp8_cache, const float* kv_scale_cache,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    const int32_t* d_start_pos, int M, int topk, cudaStream_t stream)
{
    launch_sparse_mqa_impl<true>(qkv, kv_fp8_cache, kv_scale_cache, topk_indices, attn_out,
                                 split_scratch, 0, d_start_pos, M, topk, stream);
}

void dsa_sparse_mqa_bf16(
    const __nv_bfloat16* qkv, const __nv_bfloat16* kv_bf16_cache,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    int start_pos, int M, int topk, cudaStream_t stream)
{
    launch_sparse_mqa_impl<false>(qkv, kv_bf16_cache, nullptr, topk_indices, attn_out,
                                  split_scratch, start_pos, nullptr, M, topk, stream);
}

void dsa_sparse_mqa_bf16_indirect(
    const __nv_bfloat16* qkv, const __nv_bfloat16* kv_bf16_cache,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    const int32_t* d_start_pos, int M, int topk, cudaStream_t stream)
{
    launch_sparse_mqa_impl<false>(qkv, kv_bf16_cache, nullptr, topk_indices, attn_out,
                                  split_scratch, 0, d_start_pos, M, topk, stream);
}

}  // namespace titanverse::kernels
