#pragma once

#include "titanverse/cuda_utils.hpp"
#include "titanverse/weights.hpp"

#include <cstdint>

namespace titanverse::kernels {

// ==================== Load-Time GPU Quantizers ====================

// Quantize BF16 [rows, cols] -> FP8 E4M3 per-row + float row_scales[rows]
void quantize_bf16_to_fp8_per_row(
    const __nv_bfloat16* src, uint8_t* dst_fp8, float* dst_scales,
    int rows, int cols, cudaStream_t stream);

// Quantize BF16 [rows, cols] -> NVFP4 E2M1 [rows, cols/2] + E4M3 block-16 scales [rows, cols/16] + float global_scale
// global_scale_out is a host pointer (written via sync or device scalar)
void quantize_bf16_to_nvfp4(
    const __nv_bfloat16* src, uint8_t* dst_codes, uint8_t* dst_scales,
    float* d_amax_scratch, float* out_global_scale_host,
    int rows, int cols, cudaStream_t stream);
void reduce_amax_bf16_accum(const __nv_bfloat16* src, int64_t numel, float* d_amax_accum, cudaStream_t stream);
void quantize_bf16_to_nvfp4_with_gscale(
    const __nv_bfloat16* src, uint8_t* dst_codes, uint8_t* dst_scales,
    float global_scale, int rows, int cols, cudaStream_t stream);

// ==================== Linear Projections (GEMV + GEMM) ====================

// NVFP4 W4A16 linear: Y[M, N] = X[M, K] @ W[N, K]^T (X, Y in BF16)
void linear_nvfp4(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, __nv_bfloat16* dequant_scratch, cudaStream_t stream);

// FP8 per-row W8A16 linear: Y[M, N] = X[M, K] @ W[N, K]^T (X, Y in BF16)
void linear_fp8(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, __nv_bfloat16* dequant_scratch, cudaStream_t stream);

// FP8 per-row LM Head -> FP32 logits: Y[M, N] (FP32) = X[M, K] (BF16) @ W[N, K]^T
void lm_head_fp8_f32(
    const __nv_bfloat16* x, const LinearWeight& w, float* logits_f32,
    int M, cudaStream_t stream);

// NVFP4 W4A16 LM Head -> FP32 logits (for ultra-fast 100%-lossless MTP drafting!)
void lm_head_nvfp4_f32(
    const __nv_bfloat16* x, const LinearWeight& w, float* logits_f32,
    int M, cudaStream_t stream);

// BF16 linear: Y[M, N] (BF16) = X[M, K] (BF16) @ W[N, K]^T
void linear_bf16(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, cudaStream_t stream);

// BF16 linear with FP32 output (used for MoE router & BF16 LM head):
void linear_bf16_f32(
    const __nv_bfloat16* x, const LinearWeight& w, float* y_f32,
    int M, cublasHandle_t cublas, cudaStream_t stream);

// Unified dispatch for any LinearWeight (NVFP4 / FP8_PER_ROW / BF16) -> BF16 output
void linear_bf16_out(
    const __nv_bfloat16* x, const LinearWeight& w, __nv_bfloat16* y,
    int M, cublasHandle_t cublas, __nv_bfloat16* dequant_scratch, cudaStream_t stream);

// ==================== Embedding & Wide 3-Stream Residual ====================

// Embed token_ids[M] -> streams[M, 3, dim] (replicates embedding across all 3 residual streams)
void embed_wide_residual(
    const int32_t* token_ids, const __nv_bfloat16* embed_table,
    __nv_bfloat16* streams, int M, int dim, cudaStream_t stream);

// Simple embedding lookup (for MTP): token_ids[M] -> out[M, dim]
void embed_tokens(
    const int32_t* token_ids, const __nv_bfloat16* embed_table,
    __nv_bfloat16* out, int M, int dim, cudaStream_t stream);

// Fused Wide-Residual Write (optional) + Read1 + RMSNorm1 + optional Read2 + RMSNorm2
// If write_update != nullptr: updates `streams` in-place with update (+ optional extra_update)
// Always computes out1 = RMSNorm(read(streams, read_logit1), norm_w1, eps)
// If out2 != nullptr: computes out2 = RMSNorm(read(streams, read_logit2), norm_w2, eps)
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
    int M, int dim, float eps, cudaStream_t stream);

// Standalone RMSNorm (BF16 -> BF16), optionally fused with residual add: res += x; out = rmsnorm(res)
void rms_norm(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
    int M, int dim, float eps, cudaStream_t stream);

void rms_norm_residual_add(
    const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int M, int dim, float eps, cudaStream_t stream);

// Fused MTP input preparation: concat(RMSNorm(embed, norm_e), RMSNorm(hidden, norm_h)) -> out[M, 2*dim]
void mtp_prep_concat_norm(
    const __nv_bfloat16* embed, const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_e_w, const __nv_bfloat16* norm_h_w,
    __nv_bfloat16* out_concat, int M, int dim, float eps, cudaStream_t stream);

// Clamped squared ReLU: out = relu(limit * tanh(x / limit))^2 (in-place supported)
void clamped_relu2(
    const __nv_bfloat16* x, __nv_bfloat16* out, int64_t numel,
    float limit, cudaStream_t stream);

// Elementwise add: dst[i] = a[i] + b[i]
void add_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* dst,
    int64_t numel, cudaStream_t stream);

// ==================== Shortcut Latent MoE (NVFP4 W4A16) ====================

// Normalized-sigmoid router with score-space bias:
// keys = sigmoid(logits) + bias; top-K ids; weights = (sigmoid(logits[ids]) / sum) * routed_scale
void moe_router_topk(
    const float* router_logits, const float* router_biases,
    int32_t* topk_ids, float* topk_weights,
    int M, int num_experts, int top_k, float routed_scale, cudaStream_t stream);

// Fused NVFP4 W4A16 MoE:
// For each token t in 0..M-1:
//   For k in 0..top_k-1:
//     h[t, k, :] = clamped_relu2(W1[id] @ latent_in[t], 16.0)
//   latent_out[t, :] = RMSNorm(sum_k topk_weights[t, k] * (W2[id] @ h[t, k, :]), routed_norm_w, eps)
void moe_nvfp4_forward(
    const __nv_bfloat16* latent_in,     // [M, 768]
    const int32_t* topk_ids,            // [M, 10]
    const float* topk_weights,          // [M, 10]
    const MoeExpertsNvfp4& experts,
    const __nv_bfloat16* routed_norm_w, // [768]
    __nv_bfloat16* latent_out_normed,   // [M, 768]
    __nv_bfloat16* inter_scratch,       // [M * top_k * 4096] BF16 scratch
    float* accum_scratch,               // [M * 768] FP32 scratch
    int M, int top_k, float clamp_limit, float norm_eps,
    cudaStream_t stream);

// ==================== GDP Linear Attention (32 blocks) ====================

// Fused Causal Conv1d (width 4, SiLU) on mixed_qkv[M, 16896] for one sequence (or batched decode)
// Updates conv_state in-place.
// If conv_state_backup != nullptr (MTP verify): snapshots pre-step conv_state before updating.
void gdp_conv1d_silu(
    __nv_bfloat16* qkv_gate,            // [M, 18432] (first 16896 cols updated in-place!)
    __nv_bfloat16* conv_state,          // [16896, 3]
    __nv_bfloat16* conv_snapshots,      // optional [M, 16896, 3] for MTP rollback
    const __nv_bfloat16* conv_w,        // [16896, 4]
    int M, int qkv_gate_stride, int conv_dim,
    cudaStream_t stream);

// Fused GDP 3-Householder Recurrent Update + State Read + Mamba2 Gated RMSNorm (norm_before_gate=False)
// Single-sequence sequential over t = 0..M-1 (handles both M=1 decode, M=2..4 MTP verify, and M=prefill!)
// If ssm_snapshots != nullptr (size [M, 24, 64, 128]): saves state after each token t for MTP rollback!
void gdp_recurrence_and_gated_norm(
    const __nv_bfloat16* qkv_gate,      // [M, 18432]: Q(3072)|K(9216)|V(4608)|Gate(1536)
    const __nv_bfloat16* decay_beta,    // [M, 96]: decay(24)|beta(72)
    const float* neg_exp_A_log,         // [24]
    const float* dt_bias,               // [24]
    const __nv_bfloat16* o_norm_w,      // [1536]
    float* ssm_state,                   // [24, 64, 128] FP32 (updated in-place!)
    float* ssm_snapshots,               // optional [M, 24, 64, 128] FP32 for MTP rollback
    __nv_bfloat16* out_normed,          // [M, 1536] BF16 (ready for o_proj!)
    int M, float norm_eps, cudaStream_t stream);

// ==================== DSA Sparse MQA Attention + Lightning Indexer ====================

// Fused LayerNorm (with bias, eps=1e-6) for indexer q_input_norm [M, 3072]
void layer_norm(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
    __nv_bfloat16* out, int M, int dim, float eps, cudaStream_t stream);

// Indexer K LayerNorm + FP8 UE8M0 quantization + append into indexer K cache
// Indexer K cache layout: k_fp8[max_ctx, 128] (uint8 E4M3) + k_scale[max_ctx] (float)
void dsa_indexer_write_k(
    const __nv_bfloat16* wk_weights_out, // [M, 132]: k(128) | w(4)
    const __nv_bfloat16* k_norm_w,       // [128]
    const __nv_bfloat16* k_norm_b,       // [128]
    uint8_t* idx_k_fp8_cache,            // [max_ctx, 128]
    float* idx_k_scale_cache,            // [max_ctx]
    int start_pos, int M, float eps, cudaStream_t stream);

// Indexer Q FP8 quant + weight scaling + MQA ReLU logits + causal top-K selection
// Writes topk_indices[M, topk] (int32, -1 padded). If seq_len <= topk, selects 0..pos directly!
void dsa_indexer_topk(
    const __nv_bfloat16* idx_q,          // [M, 4, 128]
    const __nv_bfloat16* wk_weights_out, // [M, 132] (weights at offset 128)
    const uint8_t* idx_k_fp8_cache,      // [max_ctx, 128]
    const float* idx_k_scale_cache,      // [max_ctx]
    int32_t* topk_indices,               // [M, topk]
    float* scores_scratch,               // [M, max_ctx] (used only when total_len > topk)
    int start_pos, int M, int topk, cudaStream_t stream);

// Write K, V [M, 256] into FP8 KV cache (fp8_ds_mla exact format: 2x128-group UE8M0 power-of-2 scales)
// kv_fp8_cache: [max_ctx, 512] uint8 (K[256] | V[256])
// kv_scale_cache: [max_ctx, 4] float (scale_K0, scale_K1, scale_V0, scale_V1)
void dsa_write_kv_fp8(
    const __nv_bfloat16* qkv,            // [M, 4608]: Q(4096) | K(256) | V(256)
    uint8_t* kv_fp8_cache,               // [max_ctx, 512]
    float* kv_scale_cache,               // [max_ctx, 4]
    int start_pos, int M, cudaStream_t stream);

// Write K, V [M, 256] into BF16 KV cache (for MTP layer where fp8_kv_cache=false)
void dsa_write_kv_bf16(
    const __nv_bfloat16* qkv,            // [M, 4608]
    __nv_bfloat16* kv_bf16_cache,        // [max_ctx, 512]
    int start_pos, int M, cudaStream_t stream);

// Sparse MQA Attention over FP8 KV cache (NoPE, 16 Q heads, 1 KV head, head_dim=256)
void dsa_sparse_mqa_fp8(
    const __nv_bfloat16* qkv,            // [M, 4608] (reads Q at offset 0: [M, 16, 256])
    const uint8_t* kv_fp8_cache,         // [max_ctx, 512]
    const float* kv_scale_cache,         // [max_ctx, 4]
    const int32_t* topk_indices,         // [M, topk] (may be nullptr when start_pos + M <= topk)
    __nv_bfloat16* attn_out,             // [M, 4096]
    float* split_scratch,                // scratch for split-K decode reduction
    int start_pos, int M, int topk, cudaStream_t stream);

// Sparse MQA Attention over BF16 KV cache (for MTP)
void dsa_sparse_mqa_bf16(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* kv_bf16_cache,
    const int32_t* topk_indices,
    __nv_bfloat16* attn_out,
    float* split_scratch,
    int start_pos, int M, int topk, cudaStream_t stream);

// ==================== Sampling ====================

// Fast GPU sampling: supports greedy (temp <= 0) or temp + top_p + min_p
void sample_token(
    const float* logits_f32,             // [vocab_size]
    int vocab_size,
    float temperature, float top_p, float min_p,
    uint64_t rng_seed,
    int32_t* d_out_token,                // [1] on GPU
    float* scratch_f32,                  // [vocab_size] scratch for probs (only if temp > 0)
    cudaStream_t stream);

// Exact lossless stochastic speculative verification step (Leviathan/Chen rejection sampling with min_p + temp)
void speculative_verify_one_step(
    const float* target_logits,          // [vocab_size]
    const float* draft_logits,           // [vocab_size]
    const int32_t* d_draft_tok,          // [1] on GPU
    int vocab_size,
    float temperature, float min_p,
    uint64_t accept_seed,
    uint64_t resample_seed,
    int32_t* d_accepted_out,             // [1] on GPU (1 = accept, 0 = reject)
    int32_t* d_token_out,                // [1] on GPU (draft_tok or exact residual sample)
    cudaStream_t stream);

// Device-pointer-driven position / graph-friendly variants for CUDA Graph capture!
void dsa_indexer_write_k_indirect(
    const __nv_bfloat16* wk_weights_out,
    const __nv_bfloat16* k_norm_w, const __nv_bfloat16* k_norm_b,
    uint8_t* idx_k_fp8_cache, float* idx_k_scale_cache,
    const int32_t* d_start_pos, int M, float eps, cudaStream_t stream);

void dsa_indexer_topk_indirect(
    const __nv_bfloat16* idx_q, const __nv_bfloat16* wk_weights_out,
    const uint8_t* idx_k_fp8_cache, const float* idx_k_scale_cache,
    int32_t* topk_indices, float* scores_scratch,
    const int32_t* d_start_pos, int M, int topk, int max_ctx, cudaStream_t stream);

void dsa_write_kv_fp8_indirect(
    const __nv_bfloat16* qkv, uint8_t* kv_fp8_cache, float* kv_scale_cache,
    const int32_t* d_start_pos, int M, cudaStream_t stream);

void dsa_write_kv_bf16_indirect(
    const __nv_bfloat16* qkv, __nv_bfloat16* kv_bf16_cache,
    const int32_t* d_start_pos, int M, cudaStream_t stream);

void dsa_sparse_mqa_fp8_indirect(
    const __nv_bfloat16* qkv, const uint8_t* kv_fp8_cache, const float* kv_scale_cache,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    const int32_t* d_start_pos, int M, int topk, cudaStream_t stream);

void dsa_sparse_mqa_bf16_indirect(
    const __nv_bfloat16* qkv, const __nv_bfloat16* kv_bf16_cache,
    const int32_t* topk_indices, __nv_bfloat16* attn_out, float* split_scratch,
    const int32_t* d_start_pos, int M, int topk, cudaStream_t stream);

// ==================== Pixtral 30-Layer Vision Encoder + PatchMerger + Adapter ====================

void vision_encode_image(
    const __nv_bfloat16* patches_bf16,
    int h_patches, int w_patches,
    const VisionWeights& vw,
    const ModelConfig& cfg,
    __nv_bfloat16* out_embeds,
    cublasHandle_t cublas,
    cudaStream_t stream);

void scatter_vision_embeds_wide(
    const int32_t* d_token_ids,
    const __nv_bfloat16* d_img_embeds,
    const int32_t* d_img_slot_map,
    __nv_bfloat16* streams_3xD,
    int M, int D, cudaStream_t stream);

void scatter_vision_embeds_flat(
    const __nv_bfloat16* d_img_embeds,
    const int32_t* d_img_slot_map,
    __nv_bfloat16* embeds_D,
    int M, int D, cudaStream_t stream);

}  // namespace titanverse::kernels
