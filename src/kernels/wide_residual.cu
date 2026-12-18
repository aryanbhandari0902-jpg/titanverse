#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

namespace titanverse::kernels {
namespace {

__global__ void embed_wide_residual_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ streams,
    int M, int dim)
{
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int32_t id = token_ids[tok];
    const uint4* src = reinterpret_cast<const uint4*>(table + (int64_t)id * dim);
    const int nvec = dim >> 3;
    for (int s = 0; s < 3; ++s) {
        uint4* dst = reinterpret_cast<uint4*>(streams + ((int64_t)tok * 3 + s) * dim);
        for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void embed_tokens_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int M, int dim)
{
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int32_t id = token_ids[tok];
    const uint4* src = reinterpret_cast<const uint4*>(table + (int64_t)id * dim);
    uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)tok * dim);
    const int nvec = dim >> 3;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Fused 3-stream Wide Residual Write + Read1/RMSNorm1 + optional Read2/RMSNorm2
// Exact match to Mistral wide_residual.py::_fused_wide_read_rms_norm_kernel!
// dim = 3072 -> 256 threads x 12 elements (or 384 uint4 loads -> 6 float2s per thread)
template <bool DO_WRITE, bool HAS_EXTRA, bool DO_READ2>
__global__ void __launch_bounds__(128)
wide_residual_fused_kernel(
    __nv_bfloat16* __restrict__ streams,           // [M, 3, dim]
    const __nv_bfloat16* __restrict__ update,      // [M, dim]
    const __nv_bfloat16* __restrict__ extra_upd,   // [M, dim]
    const float* __restrict__ write_logit,         // [3]
    const float* __restrict__ retention_logit,     // [3]
    float max_forget,
    const float* __restrict__ read_logit1,         // [3]
    const __nv_bfloat16* __restrict__ norm_w1,     // [dim]
    __nv_bfloat16* __restrict__ out1,              // [M, dim]
    const float* __restrict__ read_logit2,         // [3]
    const __nv_bfloat16* __restrict__ norm_w2,     // [dim]
    __nv_bfloat16* __restrict__ out2,              // [M, dim]
    int dim, float eps)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 4;

    __shared__ float s_wsum1[kWarps];
    __shared__ float s_wsum2[kWarps];

    float w_sc[3], ret_sc[3];
    if constexpr (DO_WRITE) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            w_sc[s] = 2.0f * sigmoid_f32(write_logit[s]);
            ret_sc[s] = fmaf(sigmoid_f32(-retention_logit[s]), -max_forget, 1.0f);
        }
    }
    float r1[3], r2[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        r1[s] = __bfloat162float(__float2bfloat16(sigmoid_f32(read_logit1[s])));
        if constexpr (DO_READ2) {
            r2[s] = __bfloat162float(__float2bfloat16(sigmoid_f32(read_logit2[s])));
        }
    }

    // 128-bit uint4 loads/stores (8 BF16 = 4 pairs/vec): dim=3072 -> 384 uint4 -> exactly 3 uint4/thread!
    constexpr int kMaxVecs = 4;  // supports up to dim = 4096
    float2 m1[kMaxVecs][4];
    float2 m2[kMaxVecs][4];

    const int nvec = dim >> 3;
    uint4* s0_p = reinterpret_cast<uint4*>(streams + ((int64_t)tok * 3 + 0) * dim);
    uint4* s1_p = reinterpret_cast<uint4*>(streams + ((int64_t)tok * 3 + 1) * dim);
    uint4* s2_p = reinterpret_cast<uint4*>(streams + ((int64_t)tok * 3 + 2) * dim);
    const uint4* upd_p = DO_WRITE ? reinterpret_cast<const uint4*>(update + (int64_t)tok * dim) : nullptr;
    const uint4* ext_p = (DO_WRITE && HAS_EXTRA) ? reinterpret_cast<const uint4*>(extra_upd + (int64_t)tok * dim) : nullptr;

    float sq1 = 0.0f, sq2 = 0.0f;
    int vi = 0;
    for (int i = tid; i < nvec; i += 128, ++vi) {
        uint4 v0 = s0_p[i], v1 = s1_p[i], v2 = s2_p[i];
        uint4 vu = DO_WRITE ? upd_p[i] : make_uint4(0, 0, 0, 0);
        uint4 ve = (DO_WRITE && HAS_EXTRA) ? ext_p[i] : make_uint4(0, 0, 0, 0);
        uint32_t* p0 = reinterpret_cast<uint32_t*>(&v0);
        uint32_t* p1 = reinterpret_cast<uint32_t*>(&v1);
        uint32_t* p2 = reinterpret_cast<uint32_t*>(&v2);
        const uint32_t* pu = reinterpret_cast<const uint32_t*>(&vu);
        const uint32_t* pe = reinterpret_cast<const uint32_t*>(&ve);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 x0 = bf16x2_to_f2(p0[k]);
            float2 x1 = bf16x2_to_f2(p1[k]);
            float2 x2 = bf16x2_to_f2(p2[k]);
            if constexpr (DO_WRITE) {
                float2 u = bf16x2_to_f2(pu[k]);
                if constexpr (HAS_EXTRA) {
                    float2 e = bf16x2_to_f2(pe[k]);
                    u.x += e.x; u.y += e.y;
                }
                __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(u.x, w_sc[0], x0.x * ret_sc[0]),
                                                          fmaf(u.y, w_sc[0], x0.y * ret_sc[0]));
                __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(u.x, w_sc[1], x1.x * ret_sc[1]),
                                                          fmaf(u.y, w_sc[1], x1.y * ret_sc[1]));
                __nv_bfloat162 n2 = __floats2bfloat162_rn(fmaf(u.x, w_sc[2], x2.x * ret_sc[2]),
                                                          fmaf(u.y, w_sc[2], x2.y * ret_sc[2]));
                p0[k] = *reinterpret_cast<uint32_t*>(&n0);
                p1[k] = *reinterpret_cast<uint32_t*>(&n1);
                p2[k] = *reinterpret_cast<uint32_t*>(&n2);
                x0 = __bfloat1622float2(n0);
                x1 = __bfloat1622float2(n1);
                x2 = __bfloat1622float2(n2);
            }
            __nv_bfloat162 mb1 = __floats2bfloat162_rn(
                r1[0] * x0.x + r1[1] * x1.x + r1[2] * x2.x,
                r1[0] * x0.y + r1[1] * x1.y + r1[2] * x2.y);
            float2 mf1 = __bfloat1622float2(mb1);
            m1[vi][k] = mf1;
            sq1 = fmaf(mf1.x, mf1.x, fmaf(mf1.y, mf1.y, sq1));
            if constexpr (DO_READ2) {
                __nv_bfloat162 mb2 = __floats2bfloat162_rn(
                    r2[0] * x0.x + r2[1] * x1.x + r2[2] * x2.x,
                    r2[0] * x0.y + r2[1] * x1.y + r2[2] * x2.y);
                float2 mf2 = __bfloat1622float2(mb2);
                m2[vi][k] = mf2;
                sq2 = fmaf(mf2.x, mf2.x, fmaf(mf2.y, mf2.y, sq2));
            }
        }
        if constexpr (DO_WRITE) {
            s0_p[i] = v0; s1_p[i] = v1; s2_p[i] = v2;
        }
    }

    sq1 = warp_sum(sq1);
    if constexpr (DO_READ2) sq2 = warp_sum(sq2);
    if (lane == 0) {
        s_wsum1[warp] = sq1;
        if constexpr (DO_READ2) s_wsum2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        float v1 = (lane < kWarps) ? s_wsum1[lane] : 0.0f;
#pragma unroll
        for (int off = 2; off > 0; off >>= 1) v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        if (lane == 0) s_wsum1[0] = rsqrtf(v1 / (float)dim + eps);
        if constexpr (DO_READ2) {
            float v2 = (lane < kWarps) ? s_wsum2[lane] : 0.0f;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) v2 += __shfl_xor_sync(0xffffffffu, v2, off);
            if (lane == 0) s_wsum2[0] = rsqrtf(v2 / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_rms1 = s_wsum1[0];
    const float inv_rms2 = DO_READ2 ? s_wsum2[0] : 0.0f;

    const uint4* w1_p = reinterpret_cast<const uint4*>(norm_w1);
    uint4* o1_p = reinterpret_cast<uint4*>(out1 + (int64_t)tok * dim);
    const uint4* w2_p = DO_READ2 ? reinterpret_cast<const uint4*>(norm_w2) : nullptr;
    uint4* o2_p = DO_READ2 ? reinterpret_cast<uint4*>(out2 + (int64_t)tok * dim) : nullptr;

    vi = 0;
    for (int i = tid; i < nvec; i += 128, ++vi) {
        uint4 wv1 = w1_p[i];
        const uint32_t* pw1 = reinterpret_cast<const uint32_t*>(&wv1);
        uint4 ov1; uint32_t* po1 = reinterpret_cast<uint32_t*>(&ov1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = bf16x2_to_f2(pw1[k]);
            __nv_bfloat162 r = __floats2bfloat162_rn(m1[vi][k].x * inv_rms1 * wf.x,
                                                     m1[vi][k].y * inv_rms1 * wf.y);
            po1[k] = *reinterpret_cast<uint32_t*>(&r);
        }
        o1_p[i] = ov1;
        if constexpr (DO_READ2) {
            uint4 wv2 = w2_p[i];
            const uint32_t* pw2 = reinterpret_cast<const uint32_t*>(&wv2);
            uint4 ov2; uint32_t* po2 = reinterpret_cast<uint32_t*>(&ov2);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 wf = bf16x2_to_f2(pw2[k]);
                __nv_bfloat162 r = __floats2bfloat162_rn(m2[vi][k].x * inv_rms2 * wf.x,
                                                         m2[vi][k].y * inv_rms2 * wf.y);
                po2[k] = *reinterpret_cast<uint32_t*>(&r);
            }
            o2_p[i] = ov2;
        }
    }
}

__global__ void rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int dim, float eps)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sw[8];

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + (int64_t)tok * dim);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + (int64_t)tok * dim);
    const int npairs = dim >> 1;

    float sq = 0.0f;
    for (int i = tid; i < npairs; i += 256) {
        float2 xf = bf16x2_to_f2(xp[i]);
        sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
    }
    sq = warp_sum(sq);
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sw[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = sw[0];
    for (int i = tid; i < npairs; i += 256) {
        float2 xf = bf16x2_to_f2(xp[i]);
        float2 wf = bf16x2_to_f2(wp[i]);
        __nv_bfloat162 r = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        op[i] = *reinterpret_cast<uint32_t*>(&r);
    }
}

__global__ void rms_norm_residual_add_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int dim, float eps)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sw[8];

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + (int64_t)tok * dim);
    uint32_t* rp = reinterpret_cast<uint32_t*>(res + (int64_t)tok * dim);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + (int64_t)tok * dim);
    const int npairs = dim >> 1;

    float sq = 0.0f;
    for (int i = tid; i < npairs; i += 256) {
        float2 xf = bf16x2_to_f2(xp[i]);
        float2 rf = bf16x2_to_f2(rp[i]);
        __nv_bfloat162 sum = __floats2bfloat162_rn(xf.x + rf.x, xf.y + rf.y);
        rp[i] = *reinterpret_cast<uint32_t*>(&sum);
        float2 sf = __bfloat1622float2(sum);
        sq = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sq));
    }
    sq = warp_sum(sq);
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sw[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = sw[0];
    for (int i = tid; i < npairs; i += 256) {
        float2 sf = bf16x2_to_f2(rp[i]);
        float2 wf = bf16x2_to_f2(wp[i]);
        __nv_bfloat162 r = __floats2bfloat162_rn(sf.x * inv_rms * wf.x, sf.y * inv_rms * wf.y);
        op[i] = *reinterpret_cast<uint32_t*>(&r);
    }
}

__global__ void mtp_prep_concat_norm_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ norm_e_w,
    const __nv_bfloat16* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_concat,
    int dim, float eps)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float se[8], sh[8];

    const uint32_t* ep = reinterpret_cast<const uint32_t*>(embed + (int64_t)tok * dim);
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(hidden + (int64_t)tok * dim);
    const uint32_t* we = reinterpret_cast<const uint32_t*>(norm_e_w);
    const uint32_t* wh = reinterpret_cast<const uint32_t*>(norm_h_w);
    uint32_t* oe = reinterpret_cast<uint32_t*>(out_concat + (int64_t)tok * (2 * dim));
    uint32_t* oh = reinterpret_cast<uint32_t*>(out_concat + (int64_t)tok * (2 * dim) + dim);
    const int npairs = dim >> 1;

    float sqe = 0.0f, sqh = 0.0f;
    for (int i = tid; i < npairs; i += 256) {
        float2 ef = bf16x2_to_f2(ep[i]);
        float2 hf = bf16x2_to_f2(hp[i]);
        sqe = fmaf(ef.x, ef.x, fmaf(ef.y, ef.y, sqe));
        sqh = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sqh));
    }
    sqe = warp_sum(sqe);
    sqh = warp_sum(sqh);
    if (lane == 0) { se[warp] = sqe; sh[warp] = sqh; }
    __syncthreads();
    if (warp == 0) {
        float ve = warp_sum((lane < 8) ? se[lane] : 0.0f);
        float vh = warp_sum((lane < 8) ? sh[lane] : 0.0f);
        if (lane == 0) {
            se[0] = rsqrtf(ve / (float)dim + eps);
            sh[0] = rsqrtf(vh / (float)dim + eps);
        }
    }
    __syncthreads();
    const float ie = se[0], ih = sh[0];
    for (int i = tid; i < npairs; i += 256) {
        float2 ef = bf16x2_to_f2(ep[i]);
        float2 wef = bf16x2_to_f2(we[i]);
        __nv_bfloat162 re = __floats2bfloat162_rn(ef.x * ie * wef.x, ef.y * ie * wef.y);
        oe[i] = *reinterpret_cast<uint32_t*>(&re);

        float2 hf = bf16x2_to_f2(hp[i]);
        float2 whf = bf16x2_to_f2(wh[i]);
        __nv_bfloat162 rh = __floats2bfloat162_rn(hf.x * ih * whf.x, hf.y * ih * whf.y);
        oh[i] = *reinterpret_cast<uint32_t*>(&rh);
    }
}

__global__ void clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t npairs, float limit, float inv_limit)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs) return;
    uint32_t raw = reinterpret_cast<const uint32_t*>(x)[i];
    float2 f = bf16x2_to_f2(raw);
    float y0 = clamped_relu2_f32(f.x, limit, inv_limit);
    float y1 = clamped_relu2_f32(f.y, limit, inv_limit);
    __nv_bfloat162 r = __floats2bfloat162_rn(y0, y1);
    reinterpret_cast<uint32_t*>(out)[i] = *reinterpret_cast<uint32_t*>(&r);
}

__global__ void add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ dst,
    int64_t npairs)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs) return;
    float2 fa = bf16x2_to_f2(reinterpret_cast<const uint32_t*>(a)[i]);
    float2 fb = bf16x2_to_f2(reinterpret_cast<const uint32_t*>(b)[i]);
    __nv_bfloat162 r = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    reinterpret_cast<uint32_t*>(dst)[i] = *reinterpret_cast<uint32_t*>(&r);
}

}  // namespace

void embed_wide_residual(
    const int32_t* token_ids, const __nv_bfloat16* embed_table,
    __nv_bfloat16* streams, int M, int dim, cudaStream_t stream)
{
    if (M <= 0) return;
    embed_wide_residual_kernel<<<M, 256, 0, stream>>>(token_ids, embed_table, streams, M, dim);
}

void embed_tokens(
    const int32_t* token_ids, const __nv_bfloat16* embed_table,
    __nv_bfloat16* out, int M, int dim, cudaStream_t stream)
{
    if (M <= 0) return;
    embed_tokens_kernel<<<M, 256, 0, stream>>>(token_ids, embed_table, out, M, dim);
}

void wide_residual_write_read_norm(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const __nv_bfloat16* norm_w1,
    __nv_bfloat16* out1,
    const float* read_logit2,
    const __nv_bfloat16* norm_w2,
    __nv_bfloat16* out2,
    int M, int dim, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    const bool do_write = (update != nullptr);
    const bool has_extra = (extra_update != nullptr);
    const bool do_read2 = (out2 != nullptr);

    if (!do_write && !do_read2) {
        wide_residual_fused_kernel<false, false, false><<<M, 128, 0, stream>>>(
            streams, nullptr, nullptr, nullptr, nullptr, 0.0f,
            read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, dim, eps);
    } else if (!do_write && do_read2) {
        wide_residual_fused_kernel<false, false, true><<<M, 128, 0, stream>>>(
            streams, nullptr, nullptr, nullptr, nullptr, 0.0f,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, dim, eps);
    } else if (do_write && !has_extra && !do_read2) {
        wide_residual_fused_kernel<true, false, false><<<M, 128, 0, stream>>>(
            streams, update, nullptr, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, dim, eps);
    } else if (do_write && !has_extra && do_read2) {
        wide_residual_fused_kernel<true, false, true><<<M, 128, 0, stream>>>(
            streams, update, nullptr, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, dim, eps);
    } else if (do_write && has_extra && !do_read2) {
        wide_residual_fused_kernel<true, true, false><<<M, 128, 0, stream>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, dim, eps);
    } else {
        wide_residual_fused_kernel<true, true, true><<<M, 128, 0, stream>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, dim, eps);
    }
}

void rms_norm(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
    int M, int dim, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    rms_norm_kernel<<<M, 256, 0, stream>>>(x, weight, out, dim, eps);
}

void rms_norm_residual_add(
    const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int M, int dim, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    rms_norm_residual_add_kernel<<<M, 256, 0, stream>>>(x, residual, weight, out, dim, eps);
}

void mtp_prep_concat_norm(
    const __nv_bfloat16* embed, const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_e_w, const __nv_bfloat16* norm_h_w,
    __nv_bfloat16* out_concat, int M, int dim, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    mtp_prep_concat_norm_kernel<<<M, 256, 0, stream>>>(
        embed, hidden, norm_e_w, norm_h_w, out_concat, dim, eps);
}

void clamped_relu2(
    const __nv_bfloat16* x, __nv_bfloat16* out, int64_t numel,
    float limit, cudaStream_t stream)
{
    if (numel <= 0) return;
    int64_t npairs = numel >> 1;
    int grid = (int)((npairs + 255) / 256);
    clamped_relu2_kernel<<<grid, 256, 0, stream>>>(x, out, npairs, limit, 1.0f / limit);
}

void add_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* dst,
    int64_t numel, cudaStream_t stream)
{
    if (numel <= 0) return;
    int64_t npairs = numel >> 1;
    int grid = (int)((npairs + 255) / 256);
    add_bf16_kernel<<<grid, 256, 0, stream>>>(a, b, dst, npairs);
}

}  // namespace titanverse::kernels
