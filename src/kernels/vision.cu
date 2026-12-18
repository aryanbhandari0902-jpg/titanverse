#include "titanverse/kernels.hpp"
#include "ptx_sm121.cuh"

#include <cmath>
#include <cfloat>

namespace titanverse::kernels {
namespace {

// ==================== Pixtral 30-Layer Vision Transformer Kernels ====================

__global__ void vit_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, float eps)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_sum[8];

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + (int64_t)row * D);
    const int npairs = D >> 1;
    float sq = 0.0f;
    for (int i = tid; i < npairs; i += 256) {
        float2 f = bf16x2_to_f2(xp[i]);
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    sq = warp_sum(sq);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? s_sum[lane] : 0.0f);
        if (lane == 0) s_sum[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + (int64_t)row * D);
    for (int i = tid; i < npairs; i += 256) {
        float2 xv = bf16x2_to_f2(xp[i]);
        float2 wv = bf16x2_to_f2(wp[i]);
        __nv_bfloat162 b = __floats2bfloat162_rn(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y);
        op[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
}

// Exact Pixtral 2D RoPE on Q and K [N, 16, 128]:
// freqs[k] = 1 / theta^(2k / 128) for k=0..63
// First 32 complex pairs (dims 0..63):  angle = row * freqs[2*j]
// Second 32 complex pairs (dims 64..127): angle = col * freqs[2*j + 1]
// Complex multiply on interleaved pairs (2p, 2p+1) matching torch.view_as_complex!
__global__ void vit_rope_2d_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    int h_patches, int w_patches,
    int n_heads, int head_dim, float rope_theta)
{
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x;  // 0 .. head_dim/2 - 1 (= 63)
    const int half_d = head_dim >> 1;  // 64
    const int quarter_d = half_d >> 1; // 32

    const int row = tok / w_patches;
    const int col = tok % w_patches;

    float angle;
    if (p < quarter_d) {
        // freqs_h uses freqs[::2] -> index 2*p -> exponent (2*(2*p)) / head_dim = 4*p / head_dim
        float freq = 1.0f / powf(rope_theta, (float)(4 * p) / (float)head_dim);
        angle = (float)row * freq;
    } else {
        int j = p - quarter_d;
        // freqs_w uses freqs[1::2] -> index 2*j+1 -> exponent (2*(2*j+1)) / head_dim
        float freq = 1.0f / powf(rope_theta, (float)(4 * j + 2) / (float)head_dim);
        angle = (float)col * freq;
    }
    float c, s;
    __sincosf(angle, &s, &c);

    const int64_t off = ((int64_t)tok * n_heads + h) * head_dim + 2 * p;
    {
        float re = __bfloat162float(q[off]);
        float im = __bfloat162float(q[off + 1]);
        q[off]     = __float2bfloat16(re * c - im * s);
        q[off + 1] = __float2bfloat16(re * s + im * c);
    }
    {
        float re = __bfloat162float(k[off]);
        float im = __bfloat162float(k[off + 1]);
        k[off]     = __float2bfloat16(re * c - im * s);
        k[off + 1] = __float2bfloat16(re * s + im * c);
    }
}

// Flash-style O(1)-memory tiled bidirectional Multi-Head Self-Attention for ViT (head_dim = 128)!
// Each block handles 1 query token & 1 head (128 threads, 1 thread per head_dim element).
// Tiles K, V in SMEM (32 keys per tile -> 32*128*2*2 = 16 KB SMEM -> high occupancy on GB10!).
__global__ void __launch_bounds__(128)
vit_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q,   // [N, 16, 128]
    const __nv_bfloat16* __restrict__ k,   // [N, 16, 128]
    const __nv_bfloat16* __restrict__ v,   // [N, 16, 128]
    __nv_bfloat16* __restrict__ out,       // [N, 16, 128]
    int N, int n_heads)
{
    constexpr int D = 128;
    constexpr int BK = 32;
    const float scale = rsqrtf((float)D);

    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ __nv_bfloat16 sk[BK][D];
    __shared__ __nv_bfloat16 sv[BK][D];
    __shared__ float s_scores[BK];
    __shared__ float s_wdot[4];

    const float qv = __bfloat162float(q[((int64_t)qi * n_heads + h) * D + tid]) * scale;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_run = 0.0f;

    for (int k0 = 0; k0 < N; k0 += BK) {
        const int tile_len = min(BK, N - k0);
        // Cooperatively load K and V tiles into SMEM
        for (int j = 0; j < tile_len; ++j) {
            const int64_t base = ((int64_t)(k0 + j) * n_heads + h) * D + tid;
            sk[j][tid] = k[base];
            sv[j][tid] = v[base];
        }
        __syncthreads();

        // Compute dot products q . k[j] for j = 0..tile_len-1
        for (int j = 0; j < tile_len; ++j) {
            float prod = qv * __bfloat162float(sk[j][tid]);
            float ws = warp_sum(prod);
            if (lane == 0) s_wdot[warp] = ws;
            __syncthreads();
            if (tid == 0) {
                s_scores[j] = s_wdot[0] + s_wdot[1] + s_wdot[2] + s_wdot[3];
            }
            __syncthreads();
        }

        // Online softmax update over tile
        float tile_max = m_run;
        for (int j = 0; j < tile_len; ++j) tile_max = fmaxf(tile_max, s_scores[j]);
        float alpha = expf(m_run - tile_max);
        l_run *= alpha;
        o_run *= alpha;
        for (int j = 0; j < tile_len; ++j) {
            float p = expf(s_scores[j] - tile_max);
            l_run += p;
            o_run = fmaf(p, __bfloat162float(sv[j][tid]), o_run);
        }
        m_run = tile_max;
        __syncthreads();
    }

    out[((int64_t)qi * n_heads + h) * D + tid] = __float2bfloat16(o_run / fmaxf(l_run, 1e-12f));
}

__global__ void vit_add_residual_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ r,
    int64_t numel)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(r[idx]));
}

__global__ void vit_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16(silu_f32(g) * u);
}

// Exact Pixtral PatchMerger unfold permutation matching pixtral.py get_sub_grids:
// Input x: [h_p, w_p, D]
// Output unfolded: [(h_p/2)*(w_p/2), D * 4] where for each merged patch (rh, rw),
//   col = c * 4 + (dy * 2 + dx) reads x[(2*rh + dy) * w_p + (2*rw + dx), c]
__global__ void vit_patch_merger_unfold_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int h_p, int w_p, int D)
{
    const int wm = w_p >> 1;
    const int mp = blockIdx.x;  // 0 .. hm*wm - 1
    const int rh = mp / wm;
    const int rw = mp % wm;
    const int tid = threadIdx.x;

    const __nv_bfloat16* p00 = x + ((int64_t)(2 * rh + 0) * w_p + (2 * rw + 0)) * D;
    const __nv_bfloat16* p01 = x + ((int64_t)(2 * rh + 0) * w_p + (2 * rw + 1)) * D;
    const __nv_bfloat16* p10 = x + ((int64_t)(2 * rh + 1) * w_p + (2 * rw + 0)) * D;
    const __nv_bfloat16* p11 = x + ((int64_t)(2 * rh + 1) * w_p + (2 * rw + 1)) * D;
    __nv_bfloat16* dst = out + (int64_t)mp * (D * 4);

    for (int c = tid; c < D; c += 256) {
        dst[c * 4 + 0] = p00[c];
        dst[c * 4 + 1] = p01[c];
        dst[c * 4 + 2] = p10[c];
        dst[c * 4 + 3] = p11[c];
    }
}

// Exact GELU with tanh approximation (projector_gelu_tanh_approximate: true)
__global__ void vit_gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float v = __bfloat162float(x[idx]);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    float g = 0.5f * v * (1.0f + tanhf(inner));
    x[idx] = __float2bfloat16(g);
}

__global__ void scatter_vision_wide_kernel(
    const __nv_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_slot_map,
    __nv_bfloat16* __restrict__ streams_3xD,
    int M, int D)
{
    const int tok = blockIdx.x;
    const int slot = img_slot_map[tok];
    if (slot < 0) return;

    const __nv_bfloat16* src = img_embeds + (int64_t)slot * D;
    __nv_bfloat16* dst = streams_3xD + (int64_t)tok * 3 * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        __nv_bfloat16 v = src[i];
        dst[i] = v;
        dst[D + i] = v;
        dst[2 * D + i] = v;
    }
}

__global__ void scatter_vision_flat_kernel(
    const __nv_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_slot_map,
    __nv_bfloat16* __restrict__ embeds_D,
    int M, int D)
{
    const int tok = blockIdx.x;
    const int slot = img_slot_map[tok];
    if (slot < 0) return;

    const __nv_bfloat16* src = img_embeds + (int64_t)slot * D;
    __nv_bfloat16* dst = embeds_D + (int64_t)tok * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        dst[i] = src[i];
    }
}

void cublas_bf16_gemm(
    cublasHandle_t cublas, cudaStream_t stream,
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    TV_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    TV_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

}  // namespace

void vision_encode_image(
    const __nv_bfloat16* patches_bf16,
    int h_patches, int w_patches,
    const VisionWeights& vw,
    const ModelConfig& cfg,
    __nv_bfloat16* out_embeds,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    const int N = h_patches * w_patches;
    const int N_merged = (h_patches / 2) * (w_patches / 2);
    const int vD = cfg.vision_hidden_size;        // 2048
    const int vI = cfg.vision_intermediate_size;  // 6144
    const int nH = cfg.vision_num_heads;          // 16
    const int hD = vD / nH;                       // 128
    const int pdim = 3 * cfg.vision_patch_size * cfg.vision_patch_size;  // 588
    const int llmD = cfg.dim;                     // 3072

    // Transient per-image activation workspace (freed immediately on return; ~150-350 MB max for 1540x1540!)
    GpuBuf x_buf((size_t)N * vD * 2);
    GpuBuf norm_buf((size_t)N * vD * 2);
    GpuBuf q_buf((size_t)N * vD * 2);
    GpuBuf k_buf((size_t)N * vD * 2);
    GpuBuf v_buf((size_t)N * vD * 2);
    GpuBuf attn_buf((size_t)N * vD * 2);
    GpuBuf gate_buf((size_t)N * vI * 2);
    GpuBuf up_buf((size_t)N * vI * 2);
    GpuBuf unfold_buf((size_t)N_merged * (vD * 4) * 2);
    GpuBuf merged_buf((size_t)N_merged * vD * 2);
    GpuBuf adap_buf((size_t)N_merged * llmD * 2);

    // 1. Patch Conv (linear on flattened patches [N, 588] -> [N, 2048]) + ln_pre RMSNorm
    cublas_bf16_gemm(cublas, stream, patches_bf16, vw.patch_conv, norm_buf.as<__nv_bfloat16>(), N, vD, pdim);
    vit_rmsnorm_kernel<<<N, 256, 0, stream>>>(norm_buf.as<__nv_bfloat16>(), vw.ln_pre_w, x_buf.as<__nv_bfloat16>(), vD, 1e-5f);

    // 2. 30 Pixtral Vision Transformer layers
    for (int l = 0; l < cfg.vision_num_layers; ++l) {
        const auto& vl = vw.layers[l];
        vit_rmsnorm_kernel<<<N, 256, 0, stream>>>(x_buf.as<__nv_bfloat16>(), vl.attn_norm_w, norm_buf.as<__nv_bfloat16>(), vD, 1e-5f);

        cublas_bf16_gemm(cublas, stream, norm_buf.as<__nv_bfloat16>(), vl.wq, q_buf.as<__nv_bfloat16>(), N, vD, vD);
        cublas_bf16_gemm(cublas, stream, norm_buf.as<__nv_bfloat16>(), vl.wk, k_buf.as<__nv_bfloat16>(), N, vD, vD);
        cublas_bf16_gemm(cublas, stream, norm_buf.as<__nv_bfloat16>(), vl.wv, v_buf.as<__nv_bfloat16>(), N, vD, vD);

        dim3 rope_grid(N, nH);
        vit_rope_2d_kernel<<<rope_grid, hD / 2, 0, stream>>>(
            q_buf.as<__nv_bfloat16>(), k_buf.as<__nv_bfloat16>(),
            h_patches, w_patches, nH, hD, cfg.vision_rope_theta);

        dim3 attn_grid(N, nH);
        vit_flash_attn_kernel<<<attn_grid, hD, 0, stream>>>(
            q_buf.as<__nv_bfloat16>(), k_buf.as<__nv_bfloat16>(), v_buf.as<__nv_bfloat16>(),
            attn_buf.as<__nv_bfloat16>(), N, nH);

        cublas_bf16_gemm(cublas, stream, attn_buf.as<__nv_bfloat16>(), vl.wo, norm_buf.as<__nv_bfloat16>(), N, vD, vD);
        int64_t n_vd = (int64_t)N * vD;
        vit_add_residual_kernel<<<(int)((n_vd + 255) / 256), 256, 0, stream>>>(
            x_buf.as<__nv_bfloat16>(), norm_buf.as<__nv_bfloat16>(), n_vd);

        vit_rmsnorm_kernel<<<N, 256, 0, stream>>>(x_buf.as<__nv_bfloat16>(), vl.ffn_norm_w, norm_buf.as<__nv_bfloat16>(), vD, 1e-5f);
        cublas_bf16_gemm(cublas, stream, norm_buf.as<__nv_bfloat16>(), vl.w1, gate_buf.as<__nv_bfloat16>(), N, vI, vD);
        cublas_bf16_gemm(cublas, stream, norm_buf.as<__nv_bfloat16>(), vl.w3, up_buf.as<__nv_bfloat16>(), N, vI, vD);
        int64_t n_vi = (int64_t)N * vI;
        vit_swiglu_kernel<<<(int)((n_vi + 255) / 256), 256, 0, stream>>>(
            gate_buf.as<__nv_bfloat16>(), up_buf.as<__nv_bfloat16>(), gate_buf.as<__nv_bfloat16>(), n_vi);
        cublas_bf16_gemm(cublas, stream, gate_buf.as<__nv_bfloat16>(), vl.w2, norm_buf.as<__nv_bfloat16>(), N, vD, vI);
        vit_add_residual_kernel<<<(int)((n_vd + 255) / 256), 256, 0, stream>>>(
            x_buf.as<__nv_bfloat16>(), norm_buf.as<__nv_bfloat16>(), n_vd);
    }

    // 3. Pre-MM Projector RMSNorm (eps = cfg.rms_norm_eps = 1e-5)
    vit_rmsnorm_kernel<<<N, 256, 0, stream>>>(
        x_buf.as<__nv_bfloat16>(), vw.pre_mm_norm_w, norm_buf.as<__nv_bfloat16>(), vD, cfg.rms_norm_eps);

    // 4. PatchMerger 2x2 unfold + linear [N_merged, 8192] -> [N_merged, 2048]
    vit_patch_merger_unfold_kernel<<<N_merged, 256, 0, stream>>>(
        norm_buf.as<__nv_bfloat16>(), unfold_buf.as<__nv_bfloat16>(), h_patches, w_patches, vD);
    cublas_bf16_gemm(cublas, stream, unfold_buf.as<__nv_bfloat16>(), vw.patch_merger_w, merged_buf.as<__nv_bfloat16>(), N_merged, vD, vD * 4);

    // 5. VisionLanguageAdapter: w_in [3072, 2048] -> GELU(tanh) -> w_out [3072, 3072]
    cublas_bf16_gemm(cublas, stream, merged_buf.as<__nv_bfloat16>(), vw.adapter_w_in, adap_buf.as<__nv_bfloat16>(), N_merged, llmD, vD);
    int64_t n_ad = (int64_t)N_merged * llmD;
    vit_gelu_tanh_kernel<<<(int)((n_ad + 255) / 256), 256, 0, stream>>>(adap_buf.as<__nv_bfloat16>(), n_ad);
    cublas_bf16_gemm(cublas, stream, adap_buf.as<__nv_bfloat16>(), vw.adapter_w_out, out_embeds, N_merged, llmD, llmD);

    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void scatter_vision_embeds_wide(
    const int32_t* /*d_token_ids*/,
    const __nv_bfloat16* d_img_embeds,
    const int32_t* d_img_slot_map,
    __nv_bfloat16* streams_3xD,
    int M, int D, cudaStream_t stream)
{
    if (M <= 0 || !d_img_embeds || !d_img_slot_map) return;
    scatter_vision_wide_kernel<<<M, 256, 0, stream>>>(d_img_embeds, d_img_slot_map, streams_3xD, M, D);
}

void scatter_vision_embeds_flat(
    const __nv_bfloat16* d_img_embeds,
    const int32_t* d_img_slot_map,
    __nv_bfloat16* embeds_D,
    int M, int D, cudaStream_t stream)
{
    if (M <= 0 || !d_img_embeds || !d_img_slot_map) return;
    scatter_vision_flat_kernel<<<M, 256, 0, stream>>>(d_img_embeds, d_img_slot_map, embeds_D, M, D);
}

}  // namespace titanverse::kernels
