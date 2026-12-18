#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <cfloat>
#include <cmath>

namespace titanverse::kernels {
namespace {

constexpr int kSampleBlocks = 256;

struct ValIdx {
    float val;
    int32_t idx;
};

struct SpecStats {
    float max_p;
    float max_q;
    float sum_p;
    float sum_q;
};

__device__ __forceinline__ float splitmix_u01(uint64_t seed, uint64_t idx) {
    uint64_t z = seed + idx * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) + 1ULL) * (1.0f / 16777217.0f);  // strictly in (0, 1)
}

// ==================== Two-Stage 256-Block Parallel Argmax (~8 us) ====================

__global__ void __launch_bounds__(256)
argmax_stage1_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    ValIdx* __restrict__ partials)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = bid * 256 + tid; i < vocab_size; i += kSampleBlocks * 256) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) partials[bid] = ValIdx{v, idx};
    }
}

__global__ void __launch_bounds__(256)
argmax_stage2_kernel(
    const ValIdx* __restrict__ partials,
    int32_t* __restrict__ out_token,
    float* __restrict__ out_max_val)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = partials[tid].val;
    int32_t best_i = partials[tid].idx;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            if (out_token) *out_token = idx;
            if (out_max_val) *out_max_val = v;
        }
    }
}

// ==================== 256-Block Parallel Gumbel-MinP Sampler (~18 us!) ====================

__global__ void __launch_bounds__(256)
gumbel_minp_stage1_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ d_max_logit,
    int vocab_size,
    float inv_temp,
    float log_min_p,
    uint64_t seed,
    ValIdx* __restrict__ partials)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;

    const float max_logit = *d_max_logit;
    const float thresh = (log_min_p > -1e30f) ? (max_logit + log_min_p / inv_temp) : -FLT_MAX;

    float best_g = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = bid * 256 + tid; i < vocab_size; i += kSampleBlocks * 256) {
        float lv = logits[i];
        if (lv < thresh) continue;
        float u = splitmix_u01(seed, (uint64_t)i);
        float gumbel = -logf(-logf(u));
        float score = (lv - max_logit) * inv_temp + gumbel;
        if (score > best_g) {
            best_g = score;
            best_i = i;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_g) { best_g = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_g; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) partials[bid] = ValIdx{v, idx};
    }
}

// ==================== Exact Lossless Stochastic Speculative Verification (MTP at temp > 0!) ====================

__global__ void __launch_bounds__(256)
spec_max_stage1_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    int vocab_size,
    float* __restrict__ part_p,
    float* __restrict__ part_q)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;

    float mp = -FLT_MAX, mq = -FLT_MAX;
    for (int i = bid * 256 + tid; i < vocab_size; i += kSampleBlocks * 256) {
        mp = fmaxf(mp, target_logits[i]);
        mq = fmaxf(mq, draft_logits[i]);
    }
    mp = warp_max(mp);
    mq = warp_max(mq);
    __shared__ float sp[8], sq[8];
    if (lane == 0) { sp[warp] = mp; sq[warp] = mq; }
    __syncthreads();
    if (warp == 0) {
        float vp = warp_max((lane < 8) ? sp[lane] : -FLT_MAX);
        float vq = warp_max((lane < 8) ? sq[lane] : -FLT_MAX);
        if (lane == 0) { part_p[bid] = vp; part_q[bid] = vq; }
    }
}

__global__ void __launch_bounds__(256)
spec_max_stage2_kernel(
    const float* __restrict__ part_p,
    const float* __restrict__ part_q,
    SpecStats* __restrict__ stats)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float mp = warp_max(part_p[tid]);
    float mq = warp_max(part_q[tid]);
    __shared__ float sp[8], sq[8];
    if (lane == 0) { sp[warp] = mp; sq[warp] = mq; }
    __syncthreads();
    if (warp == 0) {
        float vp = warp_max((lane < 8) ? sp[lane] : -FLT_MAX);
        float vq = warp_max((lane < 8) ? sq[lane] : -FLT_MAX);
        if (lane == 0) {
            stats->max_p = vp;
            stats->max_q = vq;
            stats->sum_p = 0.0f;
            stats->sum_q = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256)
spec_sum_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    int vocab_size,
    float inv_temp,
    float log_min_p,
    SpecStats* __restrict__ stats)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;

    const float max_p = stats->max_p;
    const float max_q = stats->max_q;
    const float thresh_p = (log_min_p > -1e30f) ? (max_p + log_min_p / inv_temp) : -FLT_MAX;
    const float thresh_q = (log_min_p > -1e30f) ? (max_q + log_min_p / inv_temp) : -FLT_MAX;

    float sp_loc = 0.0f, sq_loc = 0.0f;
    for (int i = bid * 256 + tid; i < vocab_size; i += kSampleBlocks * 256) {
        float lp = target_logits[i];
        float lq = draft_logits[i];
        if (lp >= thresh_p) sp_loc += __expf((lp - max_p) * inv_temp);
        if (lq >= thresh_q) sq_loc += __expf((lq - max_q) * inv_temp);
    }
    sp_loc = warp_sum(sp_loc);
    sq_loc = warp_sum(sq_loc);
    __shared__ float sp[8], sq[8];
    if (lane == 0) { sp[warp] = sp_loc; sq[warp] = sq_loc; }
    __syncthreads();
    if (warp == 0) {
        float vp = warp_sum((lane < 8) ? sp[lane] : 0.0f);
        float vq = warp_sum((lane < 8) ? sq[lane] : 0.0f);
        if (lane == 0) {
            atomicAdd(&stats->sum_p, vp);
            atomicAdd(&stats->sum_q, vq);
        }
    }
}

__global__ void __launch_bounds__(256)
spec_resid_stage1_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const SpecStats* __restrict__ stats,
    int vocab_size,
    float inv_temp,
    float log_min_p,
    uint64_t resample_seed,
    ValIdx* __restrict__ partials)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;

    const float max_p = stats->max_p;
    const float max_q = stats->max_q;
    const float thresh_p = (log_min_p > -1e30f) ? (max_p + log_min_p / inv_temp) : -FLT_MAX;
    const float thresh_q = (log_min_p > -1e30f) ? (max_q + log_min_p / inv_temp) : -FLT_MAX;
    const float inv_sp = 1.0f / fmaxf(stats->sum_p, 1e-30f);
    const float inv_sq = 1.0f / fmaxf(stats->sum_q, 1e-30f);

    float best_g = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = bid * 256 + tid; i < vocab_size; i += kSampleBlocks * 256) {
        float lp = target_logits[i];
        if (lp < thresh_p) continue;
        float pi = __expf((lp - max_p) * inv_temp) * inv_sp;
        float lq = draft_logits[i];
        float qi = (lq >= thresh_q) ? (__expf((lq - max_q) * inv_temp) * inv_sq) : 0.0f;
        float diff = pi - qi;
        if (diff > 1e-30f) {
            float u = splitmix_u01(resample_seed, (uint64_t)i);
            float score = logf(diff) - logf(-logf(u));
            if (score > best_g) {
                best_g = score;
                best_i = i;
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_g) { best_g = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_g; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) partials[bid] = ValIdx{v, idx};
    }
}

__global__ void __launch_bounds__(256)
spec_verify_finalize_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const int32_t* __restrict__ d_draft_tok,
    const SpecStats* __restrict__ stats,
    const ValIdx* __restrict__ partials,
    float inv_temp,
    float log_min_p,
    uint64_t accept_seed,
    int32_t* __restrict__ d_accepted_out,
    int32_t* __restrict__ d_token_out)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_g = partials[tid].val;
    int32_t best_i = partials[tid].idx;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_g) { best_g = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_g; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            const int32_t dtok = *d_draft_tok;
            const float max_p = stats->max_p;
            const float max_q = stats->max_q;
            const float thresh_p = (log_min_p > -1e30f) ? (max_p + log_min_p / inv_temp) : -FLT_MAX;
            const float thresh_q = (log_min_p > -1e30f) ? (max_q + log_min_p / inv_temp) : -FLT_MAX;
            const float lp = target_logits[dtok];
            const float lq = draft_logits[dtok];
            const float p_tok = (lp >= thresh_p) ? (__expf((lp - max_p) * inv_temp) / fmaxf(stats->sum_p, 1e-30f)) : 0.0f;
            const float q_tok = (lq >= thresh_q) ? (__expf((lq - max_q) * inv_temp) / fmaxf(stats->sum_q, 1e-30f)) : 0.0f;
            const float u = splitmix_u01(accept_seed, (uint64_t)dtok + 1337ULL);
            const bool accept = (p_tok > 0.0f) && (q_tok > 0.0f) && (u * q_tok <= p_tok);
            if (accept || v <= -1e30f) {
                *d_accepted_out = 1;
                *d_token_out = dtok;
            } else {
                *d_accepted_out = 0;
                *d_token_out = idx;
            }
        }
    }
}

struct SamplerWorkspace {
    ValIdx* partials = nullptr;
    float* max_val = nullptr;
    float* part_p = nullptr;
    float* part_q = nullptr;
    SpecStats* stats = nullptr;
};

SamplerWorkspace& get_sampler_ws() {
    static SamplerWorkspace ws;
    if (!ws.partials) {
        TV_CUDA_CHECK(cudaMalloc(&ws.partials, kSampleBlocks * sizeof(ValIdx)));
        TV_CUDA_CHECK(cudaMalloc(&ws.max_val, sizeof(float)));
        TV_CUDA_CHECK(cudaMalloc(&ws.part_p, kSampleBlocks * sizeof(float)));
        TV_CUDA_CHECK(cudaMalloc(&ws.part_q, kSampleBlocks * sizeof(float)));
        TV_CUDA_CHECK(cudaMalloc(&ws.stats, sizeof(SpecStats)));
    }
    return ws;
}

}  // namespace

void sample_token(
    const float* logits_f32,
    int vocab_size,
    float temperature, float top_p, float min_p,
    uint64_t rng_seed,
    int32_t* d_out_token,
    float* /*scratch_f32*/,
    cudaStream_t stream)
{
    auto& ws = get_sampler_ws();
    if (temperature <= 1e-6f) {
        argmax_stage1_kernel<<<kSampleBlocks, 256, 0, stream>>>(logits_f32, vocab_size, ws.partials);
        argmax_stage2_kernel<<<1, 256, 0, stream>>>(ws.partials, d_out_token, nullptr);
    } else {
        float log_min_p = (min_p > 0.0f) ? logf(min_p) : -FLT_MAX;
        (void)top_p;
        argmax_stage1_kernel<<<kSampleBlocks, 256, 0, stream>>>(logits_f32, vocab_size, ws.partials);
        argmax_stage2_kernel<<<1, 256, 0, stream>>>(ws.partials, nullptr, ws.max_val);
        gumbel_minp_stage1_kernel<<<kSampleBlocks, 256, 0, stream>>>(
            logits_f32, ws.max_val, vocab_size, 1.0f / temperature, log_min_p, rng_seed, ws.partials);
        argmax_stage2_kernel<<<1, 256, 0, stream>>>(ws.partials, d_out_token, nullptr);
    }
}

void speculative_verify_one_step(
    const float* target_logits,
    const float* draft_logits,
    const int32_t* d_draft_tok,
    int vocab_size,
    float temperature, float min_p,
    uint64_t accept_seed,
    uint64_t resample_seed,
    int32_t* d_accepted_out,
    int32_t* d_token_out,
    cudaStream_t stream)
{
    auto& ws = get_sampler_ws();
    const float inv_temp = 1.0f / temperature;
    const float log_min_p = (min_p > 0.0f) ? logf(min_p) : -FLT_MAX;
    spec_max_stage1_kernel<<<kSampleBlocks, 256, 0, stream>>>(
        target_logits, draft_logits, vocab_size, ws.part_p, ws.part_q);
    spec_max_stage2_kernel<<<1, 256, 0, stream>>>(ws.part_p, ws.part_q, ws.stats);
    spec_sum_kernel<<<kSampleBlocks, 256, 0, stream>>>(
        target_logits, draft_logits, vocab_size, inv_temp, log_min_p, ws.stats);
    spec_resid_stage1_kernel<<<kSampleBlocks, 256, 0, stream>>>(
        target_logits, draft_logits, ws.stats, vocab_size, inv_temp, log_min_p, resample_seed, ws.partials);
    spec_verify_finalize_kernel<<<1, 256, 0, stream>>>(
        target_logits, draft_logits, d_draft_tok, ws.stats, ws.partials,
        inv_temp, log_min_p, accept_seed, d_accepted_out, d_token_out);
}

}  // namespace titanverse::kernels
