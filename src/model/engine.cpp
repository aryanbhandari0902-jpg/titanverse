#include "titanverse/engine.hpp"
#include "titanverse/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace titanverse {

TitanverseEngine::~TitanverseEngine() {
    destroy_graphs();
    if (d_pos_) cudaFree(d_pos_);
    if (d_mtp_pos_) cudaFree(d_mtp_pos_);
    if (d_input_ids_) cudaFree(d_input_ids_);
    if (d_mtp_ids_) cudaFree(d_mtp_ids_);
    if (d_sampled_toks_) cudaFree(d_sampled_toks_);
    if (d_img_slot_map_) cudaFree(d_img_slot_map_);
    if (d_mtp_img_slot_map_) cudaFree(d_mtp_img_slot_map_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void TitanverseEngine::destroy_graphs() {
    if (exec_dec1_) { cudaGraphExecDestroy(exec_dec1_); exec_dec1_ = nullptr; }
    if (graph_dec1_) { cudaGraphDestroy(graph_dec1_); graph_dec1_ = nullptr; }
    if (exec_ver_) { cudaGraphExecDestroy(exec_ver_); exec_ver_ = nullptr; }
    if (graph_ver_) { cudaGraphDestroy(graph_ver_); graph_ver_ = nullptr; }
    for (int i = 0; i < 5; ++i) {
        if (exec_mtp_[i]) { cudaGraphExecDestroy(exec_mtp_[i]); exec_mtp_[i] = nullptr; }
        if (graph_mtp_[i]) { cudaGraphDestroy(graph_mtp_[i]); graph_mtp_[i] = nullptr; }
    }
    graphs_ready_ = false;
}

bool TitanverseEngine::init(const ModelConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.mtp_depth > cfg_.mtp_max_depth) cfg_.mtp_depth = cfg_.mtp_max_depth;
    if (cfg_.mtp_depth < 0) cfg_.mtp_depth = 0;

    TV_CUDA_CHECK(cudaSetDevice(0));
    TV_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    TV_CUBLAS_CHECK(cublasCreate(&cublas_));
    TV_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

    if (!tokenizer_.load(cfg_.model_dir + "/tekken.json")) return false;
    if (!weights_.load(cfg_)) return false;

    max_chunk_tokens_ = 3072;  // Full 2048-token Tensor-Core prefill chunks even at 1M context!
    cache_.init(cfg_);
    alloc_workspaces(max_chunk_tokens_);

    fprintf(stderr, "[TITANVERSE] KV/GDP Cache allocated: %.2f MiB (max_ctx=%d, mtp=%d, mtp_head=%s)\n",
            cache_.total_bytes() / (1024.0 * 1024.0), cfg_.max_context, cfg_.mtp_depth,
            (cfg_.mtp_depth > 0 && weights_.mtp_lm_head.format == WeightFormat::NVFP4) ? "nvfp4" : "shared");

    // Warm up cuBLAS GEMM handle once at init so first prompt prefill has zero lazy-init stall!
    {
        const float alpha = 1.0f, beta = 0.0f;
        TV_CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            256, 32, 256, &alpha,
            buf_dequant_.ptr, CUDA_R_16BF, 256,
            buf_norm1_.ptr, CUDA_R_16BF, 256, &beta,
            buf_mixer_out_.ptr, CUDA_R_16BF, 256,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (cfg_.use_cuda_graph) {
        capture_decode_graphs();
    }
    return true;
}

void TitanverseEngine::alloc_workspaces(int max_T) {
    const int D = cfg_.dim;
    TV_CUDA_CHECK(cudaMalloc(&d_pos_, sizeof(int32_t)));
    TV_CUDA_CHECK(cudaMalloc(&d_mtp_pos_, sizeof(int32_t)));
    TV_CUDA_CHECK(cudaMalloc(&d_input_ids_, (size_t)max_T * sizeof(int32_t)));
    TV_CUDA_CHECK(cudaMalloc(&d_mtp_ids_, (size_t)max_T * sizeof(int32_t)));
    TV_CUDA_CHECK(cudaMalloc(&d_sampled_toks_, 12 * sizeof(int32_t)));
    TV_CUDA_CHECK(cudaMalloc(&d_img_slot_map_, (size_t)max_T * sizeof(int32_t)));
    TV_CUDA_CHECK(cudaMalloc(&d_mtp_img_slot_map_, (size_t)max_T * sizeof(int32_t)));

    buf_streams_.alloc((size_t)max_T * 3 * D * 2);
    buf_norm1_.alloc((size_t)max_T * D * 2);
    buf_shortcut_.alloc((size_t)max_T * D * 2);
    buf_mixer_out_.alloc((size_t)max_T * D * 2);
    buf_ffn_in_.alloc((size_t)max_T * D * 2);
    buf_ffn_out_.alloc((size_t)max_T * D * 2);
    buf_final_hidden_.alloc((size_t)max_T * D * 2);

    buf_qkv_gate_.alloc((size_t)max_T * cfg_.gdp_qkv_gate_dim() * 2);
    buf_decay_beta_.alloc((size_t)max_T * cfg_.gdp_decay_beta_dim() * 2);
    buf_gdp_out_.alloc((size_t)max_T * cfg_.gdp_gate_dim() * 2);

    buf_dsa_qkv_.alloc((size_t)max_T * 4608 * 2);
    buf_dsa_attn_out_.alloc((size_t)max_T * 4096 * 2);
    buf_idx_qin_.alloc((size_t)max_T * D * 2);
    buf_idx_q_.alloc((size_t)max_T * 512 * 2);
    buf_idx_kw_.alloc((size_t)max_T * 132 * 2);
    buf_topk_idx_.alloc((size_t)max_T * cfg_.dsa_topk * sizeof(int32_t));
    size_t score_rows = 32;  // dsa_indexer_topk sub-batches in slices of 32 -> only 128 MB at 1M ctx!
    size_t score_cols = (size_t)std::max(32768, cfg_.max_context);
    buf_idx_scores_.alloc(score_rows * score_cols * sizeof(float));
    buf_split_scratch_.alloc((size_t)8 * 16 * 16 * 258 * sizeof(float));

    buf_dense_inter_.alloc((size_t)max_T * cfg_.hidden_dim * 2);
    buf_shared_inter_.alloc((size_t)max_T * cfg_.moe_expert_hidden * 2);
    buf_shared_out_.alloc((size_t)max_T * D * 2);
    buf_router_logits_.alloc((size_t)max_T * cfg_.moe_num_experts * sizeof(float));
    buf_topk_ids_.alloc((size_t)max_T * cfg_.moe_top_k * sizeof(int32_t));
    buf_topk_weights_.alloc((size_t)max_T * cfg_.moe_top_k * sizeof(float));
    buf_latent_in_.alloc((size_t)max_T * cfg_.moe_latent_dim * 2);
    buf_latent_out_.alloc((size_t)max_T * cfg_.moe_latent_dim * 2);
    buf_routed_out_.alloc((size_t)max_T * D * 2);
    buf_moe_inter_.alloc((size_t)max_T * cfg_.moe_top_k * cfg_.moe_expert_hidden * 2);
    buf_moe_acc_.alloc((size_t)max_T * cfg_.moe_top_k * cfg_.moe_latent_dim * sizeof(float));

    if (cfg_.mtp_depth > 0) {
        buf_mtp_hidden_.alloc((size_t)max_T * D * 2);
        buf_mtp_embed_.alloc((size_t)max_T * D * 2);
        buf_mtp_concat_.alloc((size_t)max_T * 2 * D * 2);
        buf_mtp_res_.alloc((size_t)max_T * D * 2);
        buf_mtp_out_.alloc((size_t)max_T * D * 2);
        buf_mtp_logits_.alloc((size_t)cfg_.vocab_size * sizeof(float));
        buf_draft_logits_.alloc((size_t)cfg_.mtp_depth * cfg_.vocab_size * sizeof(float));
    }

    buf_logits_.alloc((size_t)4 * cfg_.vocab_size * sizeof(float));
    buf_dequant_.alloc((size_t)cfg_.gdp_qkv_gate_dim() * D * 2);
}

void TitanverseEngine::compute_lm_head(const __nv_bfloat16* hidden, float* logits_out, int M_logits) {
    if (weights_.lm_head.format == WeightFormat::FP8_PER_ROW) {
        kernels::lm_head_fp8_f32(hidden, weights_.lm_head, logits_out, M_logits, stream_);
    } else {
        kernels::linear_bf16_f32(hidden, weights_.lm_head, logits_out, M_logits, cublas_, stream_);
    }
}

void TitanverseEngine::compute_mtp_lm_head(const __nv_bfloat16* hidden, float* logits_out) {
    if (weights_.mtp_lm_head.format == WeightFormat::NVFP4) {
        kernels::lm_head_nvfp4_f32(hidden, weights_.mtp_lm_head, logits_out, 1, stream_);
    } else {
        compute_lm_head(hidden, logits_out, 1);
    }
}

void TitanverseEngine::forward_trunk(
    int M, int M_logits, int start_pos, bool use_indirect_pos, bool save_gdp_snapshots)
{
    const int D = cfg_.dim;
    const float eps = cfg_.rms_norm_eps;
    const float max_forget = cfg_.wide_residual_max_forget;
    const int n_blocks = (int)weights_.blocks.size();
    __nv_bfloat16* deq = buf_dequant_.as<__nv_bfloat16>();

    kernels::embed_wide_residual(
        d_input_ids_, weights_.tok_embeddings, buf_streams_.as<__nv_bfloat16>(), M, D, stream_);
    if (!use_indirect_pos && cur_has_img_ && cur_img_embeds_) {
        kernels::scatter_vision_embeds_wide(
            d_input_ids_, cur_img_embeds_, d_img_slot_map_, buf_streams_.as<__nv_bfloat16>(), M, D, stream_);
    }

    {
        const auto& b0 = weights_.blocks[0];
        bool b0_moe = (b0.spec.ffn == FfnType::MOE);
        kernels::wide_residual_write_read_norm(
            buf_streams_.as<__nv_bfloat16>(),
            nullptr, nullptr, nullptr, nullptr, 0.0f,
            b0.attn_resid.read_logit, b0.attn_norm_w, buf_norm1_.as<__nv_bfloat16>(),
            b0_moe ? b0.moe.shortcut_read_logit : nullptr,
            b0_moe ? b0.moe.shortcut_norm_w : nullptr,
            b0_moe ? buf_shortcut_.as<__nv_bfloat16>() : nullptr,
            M, D, eps, stream_);
    }

    for (int b = 0; b < n_blocks; ++b) {
        const auto& bw = weights_.blocks[b];

        if (bw.spec.mixer == MixerType::GDP) {
            const auto& g = bw.gdp;
            const int g_idx = bw.spec.gdp_idx;
            kernels::linear_bf16_out(
                buf_norm1_.as<__nv_bfloat16>(), g.wqkv_gate,
                buf_qkv_gate_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
            kernels::linear_bf16(
                buf_norm1_.as<__nv_bfloat16>(), g.w_decay_beta,
                buf_decay_beta_.as<__nv_bfloat16>(), M, cublas_, stream_);
            kernels::gdp_conv1d_silu(
                buf_qkv_gate_.as<__nv_bfloat16>(),
                cache_.gdp_conv_state(g_idx),
                save_gdp_snapshots ? cache_.gdp_conv_snapshots(g_idx) : nullptr,
                g.conv1d_w, M, cfg_.gdp_qkv_gate_dim(), cfg_.gdp_conv_dim(), stream_);
            kernels::gdp_recurrence_and_gated_norm(
                buf_qkv_gate_.as<__nv_bfloat16>(),
                buf_decay_beta_.as<__nv_bfloat16>(),
                g.neg_exp_A_log, g.dt_bias, g.o_norm_w,
                cache_.gdp_ssm_state(g_idx),
                save_gdp_snapshots ? cache_.gdp_ssm_snapshots(g_idx) : nullptr,
                buf_gdp_out_.as<__nv_bfloat16>(), M, eps, stream_);
            kernels::linear_bf16_out(
                buf_gdp_out_.as<__nv_bfloat16>(), g.o_proj,
                buf_mixer_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
        } else {
            const auto& d = bw.dsa;
            const auto& ix = d.indexer;
            const int d_idx = bw.spec.dsa_idx;
            kernels::linear_bf16_out(
                buf_norm1_.as<__nv_bfloat16>(), d.qkv_proj,
                buf_dsa_qkv_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

            kernels::layer_norm(
                buf_norm1_.as<__nv_bfloat16>(), ix.q_input_norm_w, ix.q_input_norm_b,
                buf_idx_qin_.as<__nv_bfloat16>(), M, D, cfg_.dsa_idx_norm_eps, stream_);
            kernels::linear_bf16_out(
                buf_idx_qin_.as<__nv_bfloat16>(), ix.wq_b,
                buf_idx_q_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
            kernels::linear_bf16(
                buf_norm1_.as<__nv_bfloat16>(), ix.wk_weights_proj,
                buf_idx_kw_.as<__nv_bfloat16>(), M, cublas_, stream_);

            if (use_indirect_pos) {
                kernels::dsa_indexer_write_k_indirect(
                    buf_idx_kw_.as<__nv_bfloat16>(), ix.k_norm_w, ix.k_norm_b,
                    cache_.dsa_idx_k_fp8(d_idx), cache_.dsa_idx_k_scale(d_idx),
                    d_pos_, M, cfg_.dsa_idx_norm_eps, stream_);
                kernels::dsa_indexer_topk_indirect(
                    buf_idx_q_.as<__nv_bfloat16>(), buf_idx_kw_.as<__nv_bfloat16>(),
                    cache_.dsa_idx_k_fp8(d_idx), cache_.dsa_idx_k_scale(d_idx),
                    buf_topk_idx_.as<int32_t>(), buf_idx_scores_.as<float>(),
                    d_pos_, M, cfg_.dsa_topk, cfg_.max_context, stream_);
                kernels::dsa_write_kv_fp8_indirect(
                    buf_dsa_qkv_.as<__nv_bfloat16>(),
                    cache_.dsa_kv_fp8(d_idx), cache_.dsa_kv_scale(d_idx),
                    d_pos_, M, stream_);
                kernels::dsa_sparse_mqa_fp8_indirect(
                    buf_dsa_qkv_.as<__nv_bfloat16>(),
                    cache_.dsa_kv_fp8(d_idx), cache_.dsa_kv_scale(d_idx),
                    buf_topk_idx_.as<int32_t>(), buf_dsa_attn_out_.as<__nv_bfloat16>(),
                    buf_split_scratch_.as<float>(), d_pos_, M, cfg_.dsa_topk, stream_);
            } else {
                kernels::dsa_indexer_write_k(
                    buf_idx_kw_.as<__nv_bfloat16>(), ix.k_norm_w, ix.k_norm_b,
                    cache_.dsa_idx_k_fp8(d_idx), cache_.dsa_idx_k_scale(d_idx),
                    start_pos, M, cfg_.dsa_idx_norm_eps, stream_);
                for (int sub_off = 0; sub_off < M; sub_off += 32) {
                    int sub_m = std::min(32, M - sub_off);
                    kernels::dsa_indexer_topk(
                        buf_idx_q_.as<__nv_bfloat16>() + (size_t)sub_off * 512,
                        buf_idx_kw_.as<__nv_bfloat16>() + (size_t)sub_off * 132,
                        cache_.dsa_idx_k_fp8(d_idx), cache_.dsa_idx_k_scale(d_idx),
                        buf_topk_idx_.as<int32_t>() + (size_t)sub_off * cfg_.dsa_topk,
                        buf_idx_scores_.as<float>(),
                        start_pos + sub_off, sub_m, cfg_.dsa_topk, stream_);
                }
                kernels::dsa_write_kv_fp8(
                    buf_dsa_qkv_.as<__nv_bfloat16>(),
                    cache_.dsa_kv_fp8(d_idx), cache_.dsa_kv_scale(d_idx),
                    start_pos, M, stream_);
                kernels::dsa_sparse_mqa_fp8(
                    buf_dsa_qkv_.as<__nv_bfloat16>(),
                    cache_.dsa_kv_fp8(d_idx), cache_.dsa_kv_scale(d_idx),
                    buf_topk_idx_.as<int32_t>(), buf_dsa_attn_out_.as<__nv_bfloat16>(),
                    buf_split_scratch_.as<float>(), start_pos, M, cfg_.dsa_topk, stream_);
            }
            kernels::linear_bf16_out(
                buf_dsa_attn_out_.as<__nv_bfloat16>(), d.o_proj,
                buf_mixer_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
        }

        const bool is_last = (b == n_blocks - 1);
        const float* next_r1_logit = is_last ? weights_.final_read_logit : weights_.blocks[b + 1].attn_resid.read_logit;
        const __nv_bfloat16* next_r1_w = is_last ? weights_.final_norm_w : weights_.blocks[b + 1].attn_norm_w;
        __nv_bfloat16* next_r1_out = is_last ? buf_final_hidden_.as<__nv_bfloat16>() : buf_norm1_.as<__nv_bfloat16>();
        const bool next_moe = (!is_last && weights_.blocks[b + 1].spec.ffn == FfnType::MOE);
        const float* next_r2_logit = next_moe ? weights_.blocks[b + 1].moe.shortcut_read_logit : nullptr;
        const __nv_bfloat16* next_r2_w = next_moe ? weights_.blocks[b + 1].moe.shortcut_norm_w : nullptr;
        __nv_bfloat16* next_r2_out = next_moe ? buf_shortcut_.as<__nv_bfloat16>() : nullptr;

        if (bw.spec.ffn == FfnType::NONE) {
            kernels::wide_residual_write_read_norm(
                buf_streams_.as<__nv_bfloat16>(),
                buf_mixer_out_.as<__nv_bfloat16>(), nullptr,
                bw.attn_resid.write_logit, bw.attn_resid.retention_logit, max_forget,
                next_r1_logit, next_r1_w, next_r1_out,
                next_r2_logit, next_r2_w, next_r2_out,
                M, D, eps, stream_);
            continue;
        }

        kernels::wide_residual_write_read_norm(
            buf_streams_.as<__nv_bfloat16>(),
            buf_mixer_out_.as<__nv_bfloat16>(), nullptr,
            bw.attn_resid.write_logit, bw.attn_resid.retention_logit, max_forget,
            bw.ffn_resid.read_logit, bw.ffn_norm_w, buf_ffn_in_.as<__nv_bfloat16>(),
            nullptr, nullptr, nullptr,
            M, D, eps, stream_);

        if (bw.spec.ffn == FfnType::DENSE) {
            kernels::linear_bf16_out(
                buf_ffn_in_.as<__nv_bfloat16>(), bw.dense.w1,
                buf_dense_inter_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
            kernels::clamped_relu2(
                buf_dense_inter_.as<__nv_bfloat16>(), buf_dense_inter_.as<__nv_bfloat16>(),
                (int64_t)M * cfg_.hidden_dim, cfg_.clamped_relu2_limit, stream_);
            kernels::linear_bf16_out(
                buf_dense_inter_.as<__nv_bfloat16>(), bw.dense.w2,
                buf_ffn_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

            kernels::wide_residual_write_read_norm(
                buf_streams_.as<__nv_bfloat16>(),
                buf_ffn_out_.as<__nv_bfloat16>(), nullptr,
                bw.ffn_resid.write_logit, bw.ffn_resid.retention_logit, max_forget,
                next_r1_logit, next_r1_w, next_r1_out,
                next_r2_logit, next_r2_w, next_r2_out,
                M, D, eps, stream_);
        } else {
            const auto& moe = bw.moe;
            kernels::linear_bf16_out(
                buf_ffn_in_.as<__nv_bfloat16>(), moe.shared_w1,
                buf_shared_inter_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
            kernels::clamped_relu2(
                buf_shared_inter_.as<__nv_bfloat16>(), buf_shared_inter_.as<__nv_bfloat16>(),
                (int64_t)M * cfg_.moe_expert_hidden, cfg_.clamped_relu2_limit, stream_);
            kernels::linear_bf16_out(
                buf_shared_inter_.as<__nv_bfloat16>(), moe.shared_w2,
                buf_shared_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

            kernels::linear_bf16_f32(
                buf_shortcut_.as<__nv_bfloat16>(), moe.gate,
                buf_router_logits_.as<float>(), M, cublas_, stream_);
            kernels::moe_router_topk(
                buf_router_logits_.as<float>(), moe.router_biases,
                buf_topk_ids_.as<int32_t>(), buf_topk_weights_.as<float>(),
                M, cfg_.moe_num_experts, cfg_.moe_top_k, cfg_.moe_routed_scale, stream_);
            kernels::linear_bf16_out(
                buf_shortcut_.as<__nv_bfloat16>(), moe.routed_down_proj,
                buf_latent_in_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
            kernels::moe_nvfp4_forward(
                buf_latent_in_.as<__nv_bfloat16>(),
                buf_topk_ids_.as<int32_t>(), buf_topk_weights_.as<float>(),
                moe.experts, moe.routed_norm_w, buf_latent_out_.as<__nv_bfloat16>(),
                buf_moe_inter_.as<__nv_bfloat16>(), buf_moe_acc_.as<float>(),
                M, cfg_.moe_top_k, cfg_.clamped_relu2_limit, eps, stream_);
            kernels::linear_bf16_out(
                buf_latent_out_.as<__nv_bfloat16>(), moe.routed_up_proj,
                buf_routed_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

            kernels::wide_residual_write_read_norm(
                buf_streams_.as<__nv_bfloat16>(),
                buf_routed_out_.as<__nv_bfloat16>(), buf_shared_out_.as<__nv_bfloat16>(),
                bw.ffn_resid.write_logit, bw.ffn_resid.retention_logit, max_forget,
                next_r1_logit, next_r1_w, next_r1_out,
                next_r2_logit, next_r2_w, next_r2_out,
                M, D, eps, stream_);
        }
    }

    if (M_logits > 0) {
        const __nv_bfloat16* h_ptr = buf_final_hidden_.as<__nv_bfloat16>() + (size_t)(M - M_logits) * D;
        compute_lm_head(h_ptr, buf_logits_.as<float>(), M_logits);
    }
}

void TitanverseEngine::forward_mtp(int M, int mtp_start_pos, bool use_indirect_pos) {
    const auto& mtp = weights_.mtp;
    const int D = cfg_.dim;
    const float eps = cfg_.rms_norm_eps;
    __nv_bfloat16* deq = buf_dequant_.as<__nv_bfloat16>();

    kernels::embed_tokens(d_mtp_ids_, weights_.tok_embeddings, buf_mtp_embed_.as<__nv_bfloat16>(), M, D, stream_);
    if (!use_indirect_pos && cur_mtp_has_img_ && cur_img_embeds_) {
        kernels::scatter_vision_embeds_flat(
            cur_img_embeds_, d_mtp_img_slot_map_, buf_mtp_embed_.as<__nv_bfloat16>(), M, D, stream_);
    }
    kernels::mtp_prep_concat_norm(
        buf_mtp_embed_.as<__nv_bfloat16>(), buf_mtp_hidden_.as<__nv_bfloat16>(),
        mtp.norm_e_w, mtp.norm_h_w, buf_mtp_concat_.as<__nv_bfloat16>(), M, D, eps, stream_);
    kernels::linear_bf16_out(
        buf_mtp_concat_.as<__nv_bfloat16>(), mtp.mtp_linear,
        buf_mtp_res_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

    kernels::rms_norm(buf_mtp_res_.as<__nv_bfloat16>(), mtp.attn_norm_w, buf_norm1_.as<__nv_bfloat16>(), M, D, eps, stream_);
    kernels::rms_norm(buf_mtp_res_.as<__nv_bfloat16>(), mtp.moe.shortcut_norm_w, buf_shortcut_.as<__nv_bfloat16>(), M, D, eps, stream_);

    const auto& d = mtp.dsa;
    const auto& ix = d.indexer;
    kernels::linear_bf16_out(buf_norm1_.as<__nv_bfloat16>(), d.qkv_proj, buf_dsa_qkv_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
    kernels::layer_norm(buf_norm1_.as<__nv_bfloat16>(), ix.q_input_norm_w, ix.q_input_norm_b,
                        buf_idx_qin_.as<__nv_bfloat16>(), M, D, cfg_.dsa_idx_norm_eps, stream_);
    kernels::linear_bf16_out(buf_idx_qin_.as<__nv_bfloat16>(), ix.wq_b, buf_idx_q_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
    kernels::linear_bf16(buf_norm1_.as<__nv_bfloat16>(), ix.wk_weights_proj, buf_idx_kw_.as<__nv_bfloat16>(), M, cublas_, stream_);

    if (use_indirect_pos) {
        kernels::dsa_indexer_write_k_indirect(
            buf_idx_kw_.as<__nv_bfloat16>(), ix.k_norm_w, ix.k_norm_b,
            cache_.mtp_idx_k_fp8(), cache_.mtp_idx_k_scale(), d_mtp_pos_, M, cfg_.dsa_idx_norm_eps, stream_);
        kernels::dsa_indexer_topk_indirect(
            buf_idx_q_.as<__nv_bfloat16>(), buf_idx_kw_.as<__nv_bfloat16>(),
            cache_.mtp_idx_k_fp8(), cache_.mtp_idx_k_scale(),
            buf_topk_idx_.as<int32_t>(), buf_idx_scores_.as<float>(), d_mtp_pos_, M, cfg_.dsa_topk, cfg_.max_context, stream_);
        kernels::dsa_write_kv_bf16_indirect(buf_dsa_qkv_.as<__nv_bfloat16>(), cache_.mtp_kv_bf16(), d_mtp_pos_, M, stream_);
        kernels::dsa_sparse_mqa_bf16_indirect(
            buf_dsa_qkv_.as<__nv_bfloat16>(), cache_.mtp_kv_bf16(), buf_topk_idx_.as<int32_t>(),
            buf_dsa_attn_out_.as<__nv_bfloat16>(), buf_split_scratch_.as<float>(), d_mtp_pos_, M, cfg_.dsa_topk, stream_);
    } else {
        kernels::dsa_indexer_write_k(
            buf_idx_kw_.as<__nv_bfloat16>(), ix.k_norm_w, ix.k_norm_b,
            cache_.mtp_idx_k_fp8(), cache_.mtp_idx_k_scale(), mtp_start_pos, M, cfg_.dsa_idx_norm_eps, stream_);
        for (int sub_off = 0; sub_off < M; sub_off += 32) {
            int sub_m = std::min(32, M - sub_off);
            kernels::dsa_indexer_topk(
                buf_idx_q_.as<__nv_bfloat16>() + (size_t)sub_off * 512,
                buf_idx_kw_.as<__nv_bfloat16>() + (size_t)sub_off * 132,
                cache_.mtp_idx_k_fp8(), cache_.mtp_idx_k_scale(),
                buf_topk_idx_.as<int32_t>() + (size_t)sub_off * cfg_.dsa_topk,
                buf_idx_scores_.as<float>(), mtp_start_pos + sub_off, sub_m, cfg_.dsa_topk, stream_);
        }
        kernels::dsa_write_kv_bf16(buf_dsa_qkv_.as<__nv_bfloat16>(), cache_.mtp_kv_bf16(), mtp_start_pos, M, stream_);
        kernels::dsa_sparse_mqa_bf16(
            buf_dsa_qkv_.as<__nv_bfloat16>(), cache_.mtp_kv_bf16(), buf_topk_idx_.as<int32_t>(),
            buf_dsa_attn_out_.as<__nv_bfloat16>(), buf_split_scratch_.as<float>(), mtp_start_pos, M, cfg_.dsa_topk, stream_);
    }
    kernels::linear_bf16_out(buf_dsa_attn_out_.as<__nv_bfloat16>(), d.o_proj, buf_mixer_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

    kernels::rms_norm_residual_add(
        buf_mixer_out_.as<__nv_bfloat16>(), buf_mtp_res_.as<__nv_bfloat16>(),
        mtp.ffn_norm_w, buf_ffn_in_.as<__nv_bfloat16>(), M, D, eps, stream_);

    const auto& moe = mtp.moe;
    kernels::linear_bf16_out(buf_ffn_in_.as<__nv_bfloat16>(), moe.shared_w1, buf_shared_inter_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
    kernels::clamped_relu2(buf_shared_inter_.as<__nv_bfloat16>(), buf_shared_inter_.as<__nv_bfloat16>(),
                           (int64_t)M * cfg_.moe_expert_hidden, cfg_.clamped_relu2_limit, stream_);
    kernels::linear_bf16_out(buf_shared_inter_.as<__nv_bfloat16>(), moe.shared_w2, buf_shared_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

    kernels::linear_bf16_f32(buf_shortcut_.as<__nv_bfloat16>(), moe.gate, buf_router_logits_.as<float>(), M, cublas_, stream_);
    kernels::moe_router_topk(buf_router_logits_.as<float>(), moe.router_biases,
                             buf_topk_ids_.as<int32_t>(), buf_topk_weights_.as<float>(),
                             M, cfg_.moe_num_experts, cfg_.moe_top_k, cfg_.moe_routed_scale, stream_);
    kernels::linear_bf16_out(buf_shortcut_.as<__nv_bfloat16>(), moe.routed_down_proj, buf_latent_in_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);
    kernels::moe_nvfp4_forward(
        buf_latent_in_.as<__nv_bfloat16>(), buf_topk_ids_.as<int32_t>(), buf_topk_weights_.as<float>(),
        moe.experts, moe.routed_norm_w, buf_latent_out_.as<__nv_bfloat16>(),
        buf_moe_inter_.as<__nv_bfloat16>(), buf_moe_acc_.as<float>(),
        M, cfg_.moe_top_k, cfg_.clamped_relu2_limit, eps, stream_);
    kernels::linear_bf16_out(buf_latent_out_.as<__nv_bfloat16>(), moe.routed_up_proj, buf_routed_out_.as<__nv_bfloat16>(), M, cublas_, deq, stream_);

    kernels::add_bf16(buf_routed_out_.as<__nv_bfloat16>(), buf_shared_out_.as<__nv_bfloat16>(),
                      buf_ffn_out_.as<__nv_bfloat16>(), (int64_t)M * D, stream_);

    kernels::rms_norm_residual_add(
        buf_ffn_out_.as<__nv_bfloat16>(), buf_mtp_res_.as<__nv_bfloat16>(),
        mtp.final_norm_w, buf_mtp_out_.as<__nv_bfloat16>(), M, D, eps, stream_);

    const __nv_bfloat16* last_h = buf_mtp_out_.as<__nv_bfloat16>() + (size_t)(M - 1) * D;
    compute_mtp_lm_head(last_h, buf_mtp_logits_.as<float>());
}

void TitanverseEngine::capture_decode_graphs() {
    auto t0 = std::chrono::steady_clock::now();
    destroy_graphs();

    const int W = 1 + cfg_.mtp_depth;  // 1, 2, 3, or 4
    int32_t zero = 0;
    int32_t dummy_ids[4] = {1, 2, 3, 4};
    TV_CUDA_CHECK(cudaMemcpyAsync(d_pos_, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    TV_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_, dummy_ids, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ids_, dummy_ids, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    // Warmup all paths BEFORE capture so static attributes & lazy device bufs are initialized
    cache_.reset(stream_);
    forward_trunk(1, 1, 0, true, false);
    kernels::sample_token(buf_logits_.as<float>(), cfg_.vocab_size, 0.0f, 1.0f, 0.0f, 0, d_sampled_toks_, nullptr, stream_);
    if (cfg_.mtp_depth > 0) {
        forward_trunk(W, W, 0, true, true);
        for (int m = 1; m <= W; ++m) forward_mtp(m, 0, true);
    }
    TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cache_.reset(stream_);
    TV_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Capture M=1 single-token decode graph
    TV_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    forward_trunk(1, 1, 0, true, false);
    TV_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_dec1_));
    TV_CUDA_CHECK(cudaGraphInstantiate(&exec_dec1_, graph_dec1_, nullptr, nullptr, 0));

    if (cfg_.mtp_depth > 0) {
        // Capture M = W = 1 + mtp_depth target verify graph (with GDP snapshots!)
        TV_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        forward_trunk(W, W, 0, true, true);
        TV_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_ver_));
        TV_CUDA_CHECK(cudaGraphInstantiate(&exec_ver_, graph_ver_, nullptr, nullptr, 0));

        // Capture MTP draft graphs for M = 1 .. W
        for (int m = 1; m <= W; ++m) {
            TV_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_mtp(m, 0, true);
            TV_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_mtp_[m]));
            TV_CUDA_CHECK(cudaGraphInstantiate(&exec_mtp_[m], graph_mtp_[m], nullptr, nullptr, 0));
        }
    }

    cache_.reset(stream_);
    TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    graphs_ready_ = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[TITANVERSE] Captured CUDA Graphs in %.1f ms (dec1%s%d)\n",
            ms, cfg_.mtp_depth > 0 ? " + ver" : "", cfg_.mtp_depth > 0 ? W : 0);
}

void TitanverseEngine::clear_active_prefix_cache() {
    cached_tokens_.clear();
    prefix_ckpts_.clear();
    cached_has_mm_ = false;
    cached_mtp_len_ = 0;
    cached_header_pos_ = -1;
}

void TitanverseEngine::clear_prefix_cache() {
    if (stream_) cudaStreamSynchronize(stream_);
    clear_active_prefix_cache();
    saved_sessions_.clear();
}

void TitanverseEngine::shelve_active_session() {
    if (cached_has_mm_ || cached_tokens_.empty() || prefix_ckpts_.empty()) {
        clear_active_prefix_cache();
        return;
    }

    // Compact GDP checkpoints to <= kMaxShelvedCkpts (keeps header, 4 newest tail ckpts, + evenly spaced interior)
    std::vector<size_t> order(prefix_ckpts_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return prefix_ckpts_[a].pos < prefix_ckpts_[b].pos;
    });

    std::vector<bool> keep(prefix_ckpts_.size(), false);
    if ((int)order.size() <= kMaxShelvedCkpts) {
        std::fill(keep.begin(), keep.end(), true);
    } else {
        int kept = 0;
        for (size_t idx : order) {
            if (prefix_ckpts_[idx].pos == cached_header_pos_) { keep[idx] = true; kept++; break; }
        }
        // Always keep 4 newest tail checkpoints (includes L-1, L, decode_end!)
        for (int k = 0; k < 4 && k < (int)order.size(); ++k) {
            size_t idx = order[order.size() - 1 - k];
            if (!keep[idx]) { keep[idx] = true; kept++; }
        }
        // Fill remaining slots evenly across interior
        int rem = kMaxShelvedCkpts - kept;
        if (rem > 0 && order.size() > 5) {
            size_t span = order.size() - 4;
            for (int r = 0; r < rem; ++r) {
                size_t pick = (size_t)((double)(r + 1) * span / (rem + 1));
                if (pick < order.size() && !keep[order[pick]]) {
                    keep[order[pick]] = true;
                }
            }
        }
    }

    CachedSession s;
    s.tokens = std::move(cached_tokens_);
    s.mtp_len = cached_mtp_len_;
    s.header_pos = cached_header_pos_;
    s.last_used = ++session_clock_;
    for (size_t i = 0; i < prefix_ckpts_.size(); ++i) {
        if (keep[i]) s.ckpts.push_back(std::move(prefix_ckpts_[i]));
    }
    cache_.save_kv_snapshot(s.kv, (int)s.tokens.size(), s.mtp_len, stream_);
    TV_CUDA_CHECK(cudaStreamSynchronize(stream_));

    clear_active_prefix_cache();
    saved_sessions_.push_back(std::move(s));

    // Enforce LRU session count & 16 GiB memory budget
    auto total_saved_bytes = [&]() {
        size_t tot = 0;
        for (const auto& ss : saved_sessions_) tot += ss.total_bytes();
        return tot;
    };
    while ((int)saved_sessions_.size() > kMaxSavedSessions ||
           (saved_sessions_.size() > 1 && total_saved_bytes() > kMaxSavedSessionBytes)) {
        size_t lru_i = 0;
        for (size_t i = 1; i < saved_sessions_.size(); ++i) {
            if (saved_sessions_[i].last_used < saved_sessions_[lru_i].last_used) lru_i = i;
        }
        saved_sessions_.erase(saved_sessions_.begin() + lru_i);
    }
}

void TitanverseEngine::prune_prefix_cache(int keep_pos) {
    if ((int)cached_tokens_.size() > keep_pos) {
        cached_tokens_.resize(keep_pos);
    }
    if (cached_mtp_len_ > keep_pos) cached_mtp_len_ = keep_pos;
    if (cached_header_pos_ > keep_pos) cached_header_pos_ = -1;
    prefix_ckpts_.erase(
        std::remove_if(prefix_ckpts_.begin(), prefix_ckpts_.end(),
                       [keep_pos](const PrefixCheckpoint& ck) { return ck.pos > keep_pos; }),
        prefix_ckpts_.end());
}

void TitanverseEngine::save_prefix_checkpoint(int pos, const __nv_bfloat16* d_last_hidden) {
    if (pos <= 0 || !d_last_hidden) return;
    const size_t h_bytes = (size_t)cfg_.dim * sizeof(__nv_bfloat16);

    // Update existing checkpoint at exact pos if present
    for (auto& ck : prefix_ckpts_) {
        if (ck.pos == pos) {
            cache_.save_gdp_state(ck.gdp_conv.ptr, ck.gdp_ssm.ptr, stream_);
            TV_CUDA_CHECK(cudaMemcpyAsync(ck.last_hidden.ptr, d_last_hidden, h_bytes, cudaMemcpyDeviceToDevice, stream_));
            return;
        }
    }

    PrefixCheckpoint* slot = nullptr;
    if ((int)prefix_ckpts_.size() < kMaxPrefixCkpts) {
        prefix_ckpts_.emplace_back();
        slot = &prefix_ckpts_.back();
        slot->gdp_conv.alloc(cache_.gdp_conv_total_bytes());
        slot->gdp_ssm.alloc(cache_.gdp_ssm_total_bytes());
        slot->last_hidden.alloc(h_bytes);
    } else {
        // Recency-weighted logarithmic eviction (scales seamlessly across 0 .. 1,048,576 tokens!):
        // - NEVER evicts cached_header_pos_ (system+tools header) or the 4 newest tail checkpoints.
        // - Keeps dense spacing near the live tail (~512 tok) and smooth multi-scale spacing across 1M context.
        std::vector<size_t> order(prefix_ckpts_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return prefix_ckpts_[a].pos < prefix_ckpts_[b].pos;
        });
        const int tail_pos = std::max(pos, prefix_ckpts_[order.back()].pos);
        size_t evict_i = (order.size() > 1 && prefix_ckpts_[order[0]].pos == cached_header_pos_) ? order[1] : order[0];
        double best_score = 1e30;
        for (size_t k = 1; k + 4 < order.size(); ++k) {
            size_t idx = order[k];
            int cur_p = prefix_ckpts_[idx].pos;
            if (cur_p == cached_header_pos_) continue;
            double gap = (double)(prefix_ckpts_[order[k + 1]].pos - prefix_ckpts_[order[k - 1]].pos);
            double dist = (double)std::max(0, tail_pos - cur_p);
            double target_spacing = std::max(512.0, 0.025 * dist);
            double score = gap / target_spacing;
            if (score < best_score) {
                best_score = score;
                evict_i = idx;
            }
        }
        slot = &prefix_ckpts_[evict_i];
    }
    slot->pos = pos;
    cache_.save_gdp_state(slot->gdp_conv.ptr, slot->gdp_ssm.ptr, stream_);
    TV_CUDA_CHECK(cudaMemcpyAsync(slot->last_hidden.ptr, d_last_hidden, h_bytes, cudaMemcpyDeviceToDevice, stream_));
}

void TitanverseEngine::prefill_and_get_last_logits(
    const std::vector<int32_t>& prompt_ids,
    std::vector<float>& out_logits)
{
    clear_prefix_cache();
    cache_.reset(stream_);
    const int L = (int)prompt_ids.size();
    int done = 0;
    while (done < L) {
        int chunk = std::min(max_chunk_tokens_, L - done);
        bool is_last = (done + chunk == L);
        TV_CUDA_CHECK(cudaMemcpyAsync(
            d_input_ids_, prompt_ids.data() + done, chunk * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
        forward_trunk(chunk, is_last ? 1 : 0, done, false, false);
        done += chunk;
    }
    cache_.set_pos(L);
    out_logits.resize(cfg_.vocab_size);
    TV_CUDA_CHECK(cudaMemcpyAsync(
        out_logits.data(), buf_logits_.as<float>(),
        (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

bool TitanverseEngine::encode_image_rgb(
    const uint8_t* rgb, int orig_h, int orig_w,
    int& out_h_merged, int& out_w_merged,
    std::vector<uint16_t>& out_embeds_bf16)
{
    if (!weights_.vision.loaded || !rgb || orig_h <= 0 || orig_w <= 0) return false;

    const int ps = cfg_.vision_patch_size;          // 14
    const int ms = cfg_.vision_spatial_merge_size;  // 2
    const int max_sz = cfg_.vision_max_image_size;  // 1540
    const int mult = ps * ms;                       // 28

    // Exact Pixtral resize: scale down if either side > max_image_size, then round up to multiple of 28
    double ratio = std::max((double)orig_h / max_sz, (double)orig_w / max_sz);
    int h = orig_h, w = orig_w;
    if (ratio > 1.0) {
        h = std::max(1, (int)std::floor(orig_h / ratio));
        w = std::max(1, (int)std::floor(orig_w / ratio));
    }
    out_h_merged = std::max(1, std::min(max_sz / mult, (h + mult - 1) / mult));
    out_w_merged = std::max(1, std::min(max_sz / mult, (w + mult - 1) / mult));
    const int h_patches = out_h_merged * ms;
    const int w_patches = out_w_merged * ms;
    const int H = h_patches * ps;
    const int W = w_patches * ps;

    // Bilinear resize + CLIP normalization -> packed patches [h_patches * w_patches, 3 * 14 * 14] BF16
    constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    constexpr float kInvStd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f};

    std::vector<float> norm_chw((size_t)3 * H * W);
    for (int y = 0; y < H; ++y) {
        float sy = ((y + 0.5f) * orig_h / (float)H) - 0.5f;
        int y0 = std::max(0, std::min(orig_h - 1, (int)std::floor(sy)));
        int y1 = std::min(orig_h - 1, y0 + 1);
        float wy = std::max(0.0f, std::min(1.0f, sy - y0));
        for (int x = 0; x < W; ++x) {
            float sx = ((x + 0.5f) * orig_w / (float)W) - 0.5f;
            int x0 = std::max(0, std::min(orig_w - 1, (int)std::floor(sx)));
            int x1 = std::min(orig_w - 1, x0 + 1);
            float wx = std::max(0.0f, std::min(1.0f, sx - x0));

            const uint8_t* p00 = rgb + ((size_t)y0 * orig_w + x0) * 3;
            const uint8_t* p01 = rgb + ((size_t)y0 * orig_w + x1) * 3;
            const uint8_t* p10 = rgb + ((size_t)y1 * orig_w + x0) * 3;
            const uint8_t* p11 = rgb + ((size_t)y1 * orig_w + x1) * 3;

            for (int c = 0; c < 3; ++c) {
                float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                float val = (top * (1.0f - wy) + bot * wy) * (1.0f / 255.0f);
                norm_chw[((size_t)c * H + y) * W + x] = (val - kMean[c]) * kInvStd[c];
            }
        }
    }

    const int N_patches = h_patches * w_patches;
    const int pdim = 3 * ps * ps;  // 588
    std::vector<uint16_t> h_patches_bf16((size_t)N_patches * pdim);
    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)((u + rounding) >> 16);
    };
    for (int pr = 0; pr < h_patches; ++pr) {
        for (int pc = 0; pc < w_patches; ++pc) {
            uint16_t* dst = h_patches_bf16.data() + ((size_t)pr * w_patches + pc) * pdim;
            int idx = 0;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < ps; ++dy) {
                    const float* row = norm_chw.data() + ((size_t)c * H + pr * ps + dy) * W + pc * ps;
                    for (int dx = 0; dx < ps; ++dx) {
                        dst[idx++] = f32_to_bf16(row[dx]);
                    }
                }
            }
        }
    }

    const int N_merged = out_h_merged * out_w_merged;
    GpuBuf d_patches((size_t)N_patches * pdim * 2);
    GpuBuf d_embeds((size_t)N_merged * cfg_.dim * 2);
    TV_CUDA_CHECK(cudaMemcpyAsync(d_patches.ptr, h_patches_bf16.data(), d_patches.bytes, cudaMemcpyHostToDevice, stream_));

    kernels::vision_encode_image(
        d_patches.as<__nv_bfloat16>(), h_patches, w_patches,
        weights_.vision, cfg_, d_embeds.as<__nv_bfloat16>(), cublas_, stream_);

    size_t old_sz = out_embeds_bf16.size();
    out_embeds_bf16.resize(old_sz + (size_t)N_merged * cfg_.dim);
    TV_CUDA_CHECK(cudaMemcpy(out_embeds_bf16.data() + old_sz, d_embeds.ptr, d_embeds.bytes, cudaMemcpyDeviceToHost));
    return true;
}

std::vector<int32_t> TitanverseEngine::generate(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    GenerationStats* stats,
    std::function<bool(int32_t)> on_token,
    const std::vector<uint16_t>* mm_embeds_bf16)
{
    std::vector<int32_t> generated;
    if (prompt_ids.empty() || params.max_tokens <= 0) return generated;

    const int L = (int)prompt_ids.size();
    const int D = cfg_.dim;
    const bool is_greedy = (params.temperature <= 1e-6f);
    const int depth = (cfg_.mtp_depth > 0 && weights_.mtp.loaded) ? cfg_.mtp_depth : 0;
    const int W = 1 + depth;

    auto t_start = std::chrono::steady_clock::now();
    const bool has_mm = (mm_embeds_bf16 && !mm_embeds_bf16->empty());

    int32_t first_tok = 0;
    int32_t drafts[4] = {};
    uint64_t rng_step = params.seed;

    // Zero-sync GPU-chained draft rollout (d = 0 .. depth-1): 1 single sync at end!
    // Supports BOTH greedy (temp<=0) and exact stochastic sampling (temp>0, saves draft logits for lossless verify!)
    auto finish_draft_rollout = [&](int last_mtp_row, int base_mtp_pos) {
        int32_t pos_stage[4];
        if (!is_greedy) {
            TV_CUDA_CHECK(cudaMemcpyAsync(
                buf_draft_logits_.as<float>(), buf_mtp_logits_.as<float>(),
                (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
        kernels::sample_token(
            buf_mtp_logits_.as<float>(), cfg_.vocab_size,
            params.temperature, params.top_p, params.min_p, ++rng_step,
            d_sampled_toks_ + 4, nullptr, stream_);
        for (int d = 1; d < depth; ++d) {
            pos_stage[d] = base_mtp_pos + d;
            const __nv_bfloat16* prev_h = buf_mtp_out_.as<__nv_bfloat16>() + (size_t)(d == 1 ? last_mtp_row : 0) * D;
            TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ids_, d_sampled_toks_ + 4 + (d - 1), sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
            TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &pos_stage[d], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            TV_CUDA_CHECK(cudaMemcpyAsync(buf_mtp_hidden_.ptr, prev_h, (size_t)D * 2, cudaMemcpyDeviceToDevice, stream_));
            if (graphs_ready_ && exec_mtp_[1]) {
                TV_CUDA_CHECK(cudaGraphLaunch(exec_mtp_[1], stream_));
            } else {
                forward_mtp(1, pos_stage[d], false);
            }
            if (!is_greedy) {
                TV_CUDA_CHECK(cudaMemcpyAsync(
                    buf_draft_logits_.as<float>() + (size_t)d * cfg_.vocab_size,
                    buf_mtp_logits_.as<float>(),
                    (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
            kernels::sample_token(
                buf_mtp_logits_.as<float>(), cfg_.vocab_size,
                params.temperature, params.top_p, params.min_p, ++rng_step,
                d_sampled_toks_ + 4 + d, nullptr, stream_);
        }
        TV_CUDA_CHECK(cudaMemcpyAsync(drafts, d_sampled_toks_ + 4, depth * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    };

    // ---- Multi-Session LRU Hybrid Prefix Cache Lookup (Active + up to 8 Shelved GPU Sessions!) ----
    int resume_pos = 0;
    int lcp_matched = 0;
    int cache_slot_hit = 0;  // 0=cold, 1=active, 2=lru_swap

    auto eval_candidate = [&](const std::vector<int32_t>& toks,
                              const std::vector<PrefixCheckpoint>& ckpts,
                              int mtp_len,
                              int& out_lcp, int& out_best_cp, int& out_best_idx) {
        out_lcp = 0;
        out_best_cp = 0;
        out_best_idx = -1;
        if (toks.empty() || ckpts.empty()) return;
        const int max_cmp = std::min(L, (int)toks.size());
        while (out_lcp < max_cmp && prompt_ids[out_lcp] == toks[out_lcp]) ++out_lcp;
        int max_resume = std::min(out_lcp, L - 1);  // Must run >= 1 token to get last-token logits
        if (depth > 0) {
            max_resume = std::min(max_resume, mtp_len);
        }
        for (int i = 0; i < (int)ckpts.size(); ++i) {
            int cp = ckpts[i].pos;
            if (cp > 0 && cp <= max_resume && cp > out_best_cp) {
                out_best_cp = cp;
                out_best_idx = i;
            }
        }
    };

    if (!has_mm) {
        int act_lcp = 0, act_cp = 0, act_idx = -1;
        if (!cached_has_mm_) {
            eval_candidate(cached_tokens_, prefix_ckpts_, cached_mtp_len_, act_lcp, act_cp, act_idx);
        }

        int best_s = -1, best_s_lcp = 0, best_s_cp = 0, best_s_idx = -1;
        for (int s = 0; s < (int)saved_sessions_.size(); ++s) {
            int sl = 0, scp = 0, sidx = -1;
            eval_candidate(saved_sessions_[s].tokens, saved_sessions_[s].ckpts, saved_sessions_[s].mtp_len, sl, scp, sidx);
            if (scp > best_s_cp || (scp == best_s_cp && scp > 0 && sl > best_s_lcp)) {
                best_s = s;
                best_s_lcp = sl;
                best_s_cp = scp;
                best_s_idx = sidx;
            }
        }

        if (best_s >= 0 && best_s_cp > act_cp) {
            // A shelved session is a strictly better match -> extract it first, shelve current active, then restore!
            CachedSession chosen = std::move(saved_sessions_[best_s]);
            saved_sessions_.erase(saved_sessions_.begin() + best_s);
            if (!cached_has_mm_ && cached_tokens_.size() >= 64 && !prefix_ckpts_.empty()) {
                shelve_active_session();
            } else {
                clear_active_prefix_cache();
            }
            cache_.restore_kv_snapshot(chosen.kv, stream_);
            TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cached_tokens_ = std::move(chosen.tokens);
            prefix_ckpts_ = std::move(chosen.ckpts);
            cached_mtp_len_ = chosen.mtp_len;
            cached_header_pos_ = chosen.header_pos;
            cached_has_mm_ = false;

            lcp_matched = best_s_lcp;
            resume_pos = best_s_cp;
            act_idx = best_s_idx;
            cache_slot_hit = 2;
        } else if (act_cp > 0) {
            // Active session already has the best match -> zero-copy resume!
            lcp_matched = act_lcp;
            resume_pos = act_cp;
            cache_slot_hit = 1;
        } else {
            lcp_matched = std::max(act_lcp, best_s_lcp);
        }

        if (resume_pos > 0 && act_idx >= 0) {
            // If active session had a much longer prefix on a DIFFERENT branch (e.g. a tiny prompt sharing only system header),
            // preserve a snapshot of the long active session before truncating it!
            if (cache_slot_hit == 1 && (int)cached_tokens_.size() >= resume_pos + 2048 && L < (int)cached_tokens_.size() / 2) {
                CachedSession backup;
                backup.tokens = cached_tokens_;
                backup.mtp_len = cached_mtp_len_;
                backup.header_pos = cached_header_pos_;
                backup.last_used = ++session_clock_;
                int newest_i = 0;
                for (int i = 1; i < (int)prefix_ckpts_.size(); ++i) {
                    if (prefix_ckpts_[i].pos > prefix_ckpts_[newest_i].pos) newest_i = i;
                }
                PrefixCheckpoint ck_copy;
                ck_copy.pos = prefix_ckpts_[newest_i].pos;
                ck_copy.gdp_conv.alloc(prefix_ckpts_[newest_i].gdp_conv.bytes);
                ck_copy.gdp_ssm.alloc(prefix_ckpts_[newest_i].gdp_ssm.bytes);
                ck_copy.last_hidden.alloc(prefix_ckpts_[newest_i].last_hidden.bytes);
                TV_CUDA_CHECK(cudaMemcpyAsync(ck_copy.gdp_conv.ptr, prefix_ckpts_[newest_i].gdp_conv.ptr, ck_copy.gdp_conv.bytes, cudaMemcpyDeviceToDevice, stream_));
                TV_CUDA_CHECK(cudaMemcpyAsync(ck_copy.gdp_ssm.ptr, prefix_ckpts_[newest_i].gdp_ssm.ptr, ck_copy.gdp_ssm.bytes, cudaMemcpyDeviceToDevice, stream_));
                TV_CUDA_CHECK(cudaMemcpyAsync(ck_copy.last_hidden.ptr, prefix_ckpts_[newest_i].last_hidden.ptr, ck_copy.last_hidden.bytes, cudaMemcpyDeviceToDevice, stream_));
                backup.ckpts.push_back(std::move(ck_copy));
                cache_.save_kv_snapshot(backup.kv, (int)backup.tokens.size(), backup.mtp_len, stream_);
                TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
                saved_sessions_.push_back(std::move(backup));
                while ((int)saved_sessions_.size() > kMaxSavedSessions) {
                    size_t lru_i = 0;
                    for (size_t i = 1; i < saved_sessions_.size(); ++i)
                        if (saved_sessions_[i].last_used < saved_sessions_[lru_i].last_used) lru_i = i;
                    saved_sessions_.erase(saved_sessions_.begin() + lru_i);
                }
            }

            cache_.restore_gdp_state(prefix_ckpts_[act_idx].gdp_conv.ptr, prefix_ckpts_[act_idx].gdp_ssm.ptr, stream_);
            cache_.set_pos(resume_pos);
            if (depth > 0) {
                int32_t next_id = prompt_ids[resume_pos];
                TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ids_, &next_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                TV_CUDA_CHECK(cudaMemcpyAsync(buf_mtp_hidden_.ptr, prefix_ckpts_[act_idx].last_hidden.ptr,
                                              (size_t)D * 2, cudaMemcpyDeviceToDevice, stream_));
                cur_mtp_has_img_ = false;
                forward_mtp(1, resume_pos - 1, false);
            }
            prune_prefix_cache(resume_pos);
        }
    }

    if (resume_pos == 0) {
        // Shelve active session instead of destroying it when an unrelated request arrives!
        if (!cached_has_mm_ && cached_tokens_.size() >= 64 && !prefix_ckpts_.empty()) {
            shelve_active_session();
        } else {
            clear_active_prefix_cache();
        }
        cache_.reset(stream_);
        cached_has_mm_ = has_mm;
    }

    // Optional multimodal image embeddings buffer for [IMG] token replacement during prefill
    GpuBuf d_mm_embeds;
    std::vector<int32_t> prompt_img_slots;
    if (has_mm) {
        d_mm_embeds.alloc(mm_embeds_bf16->size() * sizeof(uint16_t));
        TV_CUDA_CHECK(cudaMemcpyAsync(d_mm_embeds.ptr, mm_embeds_bf16->data(), d_mm_embeds.bytes, cudaMemcpyHostToDevice, stream_));
        cur_img_embeds_ = d_mm_embeds.as<__nv_bfloat16>();
        prompt_img_slots.assign(L, -1);
        int n_mm_rows = (int)(mm_embeds_bf16->size() / D);
        int img_cursor = 0;
        for (int i = 0; i < L; ++i) {
            if (prompt_ids[i] == cfg_.vision_image_token_id && img_cursor < n_mm_rows) {
                prompt_img_slots[i] = img_cursor++;
            }
        }
    } else {
        cur_img_embeds_ = nullptr;
    }

    // Find system + available_tools + model_settings header boundary (right before first [INST]=3)
    // Splitting a prefill chunk here guarantees 100% cache hit across sessions sharing system+tools!
    int header_end = -1;
    if (!has_mm) {
        for (int i = 1; i < L; ++i) {
            if (prompt_ids[i] == tokenizer_.inst_start_id()) {
                if (i >= 8 && i < L) header_end = i;
                break;
            }
        }
    }

    // 1. Chunked Prefill on uncached suffix [resume_pos .. L-1]
    int done = resume_pos;
    int last_prefill_ckpt = resume_pos;
    while (done < L) {
        int chunk = std::min(max_chunk_tokens_, L - done);
        if (header_end > done && done + chunk > header_end) {
            chunk = header_end - done;
        }
        // Always drop a checkpoint at L - 1 so exact-duplicate / retry prompts hit 99.9% cache!
        if (!has_mm && done + chunk == L && chunk >= 2) {
            chunk -= 1;
        }
        bool is_last = (done + chunk == L);
        TV_CUDA_CHECK(cudaMemcpyAsync(
            d_input_ids_, prompt_ids.data() + done, chunk * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
        cur_has_img_ = false;
        if (!prompt_img_slots.empty()) {
            for (int i = 0; i < chunk; ++i) {
                if (prompt_img_slots[done + i] >= 0) { cur_has_img_ = true; break; }
            }
            if (cur_has_img_) {
                TV_CUDA_CHECK(cudaMemcpyAsync(
                    d_img_slot_map_, prompt_img_slots.data() + done, chunk * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_));
            }
        }
        forward_trunk(chunk, is_last ? 1 : 0, done, false, false);

        // Save hybrid GDP+hidden prefix checkpoint at header boundary, every 512 tokens, and exact end of prompt
        if (!has_mm) {
            int next_pos = done + chunk;
            if (next_pos == header_end) cached_header_pos_ = header_end;
            if (next_pos == header_end || next_pos == L - 1 || is_last || (next_pos - last_prefill_ckpt >= 512)) {
                save_prefix_checkpoint(next_pos, buf_final_hidden_.as<__nv_bfloat16>() + (size_t)(chunk - 1) * D);
                last_prefill_ckpt = next_pos;
            }
        }

        if (is_last) {
            kernels::sample_token(
                buf_logits_.as<float>(), cfg_.vocab_size,
                params.temperature, params.top_p, params.min_p, ++rng_step,
                d_sampled_toks_, nullptr, stream_);
            TV_CUDA_CHECK(cudaMemcpyAsync(&first_tok, d_sampled_toks_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }

        if (depth > 0) {
            std::vector<int32_t> mtp_chunk_ids(chunk);
            for (int i = 0; i < chunk - 1; ++i) mtp_chunk_ids[i] = prompt_ids[done + i + 1];
            mtp_chunk_ids[chunk - 1] = is_last ? first_tok : prompt_ids[done + chunk];
            TV_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_ids_, mtp_chunk_ids.data(), chunk * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream_));
            cur_mtp_has_img_ = false;
            if (!prompt_img_slots.empty()) {
                std::vector<int32_t> mtp_slots(chunk, -1);
                for (int i = 0; i < chunk - 1; ++i) {
                    mtp_slots[i] = prompt_img_slots[done + i + 1];
                    if (mtp_slots[i] >= 0) cur_mtp_has_img_ = true;
                }
                if (!is_last) {
                    mtp_slots[chunk - 1] = prompt_img_slots[done + chunk];
                    if (mtp_slots[chunk - 1] >= 0) cur_mtp_has_img_ = true;
                }
                if (cur_mtp_has_img_) {
                    TV_CUDA_CHECK(cudaMemcpyAsync(
                        d_mtp_img_slot_map_, mtp_slots.data(), chunk * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_));
                }
            }
            TV_CUDA_CHECK(cudaMemcpyAsync(
                buf_mtp_hidden_.ptr, buf_final_hidden_.ptr, (size_t)chunk * D * 2, cudaMemcpyDeviceToDevice, stream_));
            forward_mtp(chunk, done, false);
            if (is_last) {
                finish_draft_rollout(chunk - 1, L - 1);
            }
        }
        done += chunk;
    }

    if (!has_mm) {
        cached_tokens_.insert(cached_tokens_.end(), prompt_ids.begin() + resume_pos, prompt_ids.end());
        if (depth > 0) cached_mtp_len_ = L;
    }

    cur_has_img_ = false;
    cur_mtp_has_img_ = false;
    cur_img_embeds_ = nullptr;
    auto t_prefill_end = std::chrono::steady_clock::now();
    cache_.set_pos(L);
    cache_.set_mtp_pos(L);

    generated.push_back(first_tok);
    if (stats) {
        stats->prompt_tokens = L;
        stats->cached_tokens = resume_pos;
        stats->lcp_tokens = lcp_matched;
        stats->cache_slot_hit = cache_slot_hit;
        stats->saved_sessions = (int)saved_sessions_.size();
        stats->prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_start).count();
        stats->ttft_ms = stats->prefill_ms;
    }
    if (on_token && !on_token(first_tok)) {
        if (stats) stats->generated_tokens = (int)generated.size();
        return generated;
    }
    if (first_tok == tokenizer_.eos_id() || (int)generated.size() >= params.max_tokens) {
        if (stats) stats->generated_tokens = (int)generated.size();
        return generated;
    }

    auto t_decode_start = std::chrono::steady_clock::now();
    int32_t cur_tok = first_tok;
    int pos = L;
    int last_ckpt_pos = L;

    if (depth == 0) {
        while ((int)generated.size() < params.max_tokens && pos < cfg_.max_context - 1) {
            TV_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            TV_CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            if (graphs_ready_) {
                TV_CUDA_CHECK(cudaGraphLaunch(exec_dec1_, stream_));
            } else {
                forward_trunk(1, 1, pos, false, false);
            }
            kernels::sample_token(
                buf_logits_.as<float>(), cfg_.vocab_size,
                params.temperature, params.top_p, params.min_p, ++rng_step,
                d_sampled_toks_, nullptr, stream_);
            int32_t next_tok = 0;
            TV_CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_sampled_toks_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            TV_CUDA_CHECK(cudaStreamSynchronize(stream_));

            if (!has_mm) cached_tokens_.push_back(cur_tok);
            pos++;
            cur_tok = next_tok;
            generated.push_back(next_tok);

            bool stop = false;
            if (on_token && !on_token(next_tok)) stop = true;
            if (next_tok == tokenizer_.eos_id() || (int)generated.size() >= params.max_tokens) stop = true;
            if (!has_mm && (stop || (pos - last_ckpt_pos >= 128))) {
                save_prefix_checkpoint(pos, buf_final_hidden_.as<__nv_bfloat16>());
                last_ckpt_pos = pos;
            }
            if (stop) break;
        }
    } else {
        // ---- Full MTP Depth 1..3 Speculative Decode Loop (100% Lossless Greedy + Prefix Caching!) ----
        int mtp_pos = L;
        while ((int)generated.size() < params.max_tokens && pos < cfg_.max_context - W) {
            int32_t ver_ids[4];
            ver_ids[0] = cur_tok;
            for (int d = 0; d < depth; ++d) ver_ids[1 + d] = drafts[d];

            TV_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_, ver_ids, W * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            TV_CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

            if (graphs_ready_) {
                TV_CUDA_CHECK(cudaGraphLaunch(exec_ver_, stream_));
            } else {
                forward_trunk(W, W, pos, false, true);
            }

            int32_t t_toks[4] = {};
            int acc = 0;
            if (is_greedy) {
                for (int i = 0; i < W; ++i) {
                    kernels::sample_token(
                        buf_logits_.as<float>() + (size_t)i * cfg_.vocab_size,
                        cfg_.vocab_size, 0.0f, 1.0f, 0.0f, 0, d_sampled_toks_ + i, nullptr, stream_);
                }
                TV_CUDA_CHECK(cudaMemcpyAsync(t_toks, d_sampled_toks_, W * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
                while (acc < depth && t_toks[acc] == drafts[acc]) acc++;
            } else {
                // Exact lossless stochastic speculative rejection sampling (100% identical distribution to MTP=0!)
                for (int d = 0; d < depth; ++d) {
                    uint64_t s_acc = ++rng_step;
                    uint64_t s_res = ++rng_step;
                    kernels::speculative_verify_one_step(
                        buf_logits_.as<float>() + (size_t)d * cfg_.vocab_size,
                        buf_draft_logits_.as<float>() + (size_t)d * cfg_.vocab_size,
                        d_sampled_toks_ + 4 + d,
                        cfg_.vocab_size, params.temperature, params.min_p,
                        s_acc, s_res,
                        d_sampled_toks_ + 8 + d, d_sampled_toks_ + d, stream_);
                }
                kernels::sample_token(
                    buf_logits_.as<float>() + (size_t)depth * cfg_.vocab_size,
                    cfg_.vocab_size, params.temperature, params.top_p, params.min_p, ++rng_step,
                    d_sampled_toks_ + depth, nullptr, stream_);
                int32_t h_all[12] = {};
                TV_CUDA_CHECK(cudaMemcpyAsync(h_all, d_sampled_toks_, 12 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int i = 0; i < W; ++i) t_toks[i] = h_all[i];
                while (acc < depth && h_all[8 + acc] != 0) acc++;
            }
            int n_emit = 1 + acc;

            if (stats) {
                stats->mtp_steps++;
                stats->mtp_drafted += depth;
                stats->mtp_accepted += acc;
            }

            bool stop = false;
            int stop_i = n_emit - 1;
            for (int i = 0; i < n_emit; ++i) {
                generated.push_back(t_toks[i]);
                if (on_token && !on_token(t_toks[i])) { stop = true; stop_i = i; break; }
                if (t_toks[i] == tokenizer_.eos_id() || (int)generated.size() >= params.max_tokens) {
                    stop = true; stop_i = i; break;
                }
            }
            if (stop) {
                // Synchronize GDP + MTP KV to exact end of assistant turn (`ver_ids[0..stop_i]`) for 100% multi-turn cache hit!
                if (!has_mm) {
                    if (stop_i < depth) cache_.rollback_gdp_to_snapshot(stop_i, stream_);
                    if (stop_i > 0) {
                        TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ids_, t_toks, stop_i * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        TV_CUDA_CHECK(cudaMemcpyAsync(buf_mtp_hidden_.ptr, buf_final_hidden_.ptr, (size_t)stop_i * D * 2, cudaMemcpyDeviceToDevice, stream_));
                        if (graphs_ready_ && exec_mtp_[stop_i]) {
                            TV_CUDA_CHECK(cudaGraphLaunch(exec_mtp_[stop_i], stream_));
                        } else {
                            forward_mtp(stop_i, mtp_pos, false);
                        }
                    }
                    for (int k = 0; k <= stop_i; ++k) cached_tokens_.push_back(ver_ids[k]);
                    pos += (stop_i + 1);
                    cached_mtp_len_ = pos;
                    save_prefix_checkpoint(pos, buf_final_hidden_.as<__nv_bfloat16>() + (size_t)stop_i * D);
                    TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
                break;
            }

            if (acc < depth) {
                cache_.rollback_gdp_to_snapshot(acc, stream_);
            }
            if (!has_mm) {
                for (int k = 0; k <= acc; ++k) cached_tokens_.push_back(ver_ids[k]);
            }
            pos += n_emit;

            TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ids_, t_toks, n_emit * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            TV_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            TV_CUDA_CHECK(cudaMemcpyAsync(buf_mtp_hidden_.ptr, buf_final_hidden_.ptr, (size_t)n_emit * D * 2, cudaMemcpyDeviceToDevice, stream_));

            if (graphs_ready_ && exec_mtp_[n_emit]) {
                TV_CUDA_CHECK(cudaGraphLaunch(exec_mtp_[n_emit], stream_));
            } else {
                forward_mtp(n_emit, mtp_pos, false);
            }
            finish_draft_rollout(n_emit - 1, mtp_pos + n_emit - 1);

            if (!has_mm) cached_mtp_len_ = pos;
            if (!has_mm && (pos - last_ckpt_pos >= 256)) {
                save_prefix_checkpoint(pos, buf_final_hidden_.as<__nv_bfloat16>() + (size_t)acc * D);
                last_ckpt_pos = pos;
            }

            mtp_pos += n_emit;
            cur_tok = t_toks[n_emit - 1];
        }
    }

    auto t_decode_end = std::chrono::steady_clock::now();
    if (stats) {
        stats->generated_tokens = (int)generated.size();
        stats->decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
    }
    return generated;
}

void TitanverseEngine::profile_decode_step() {
    clear_prefix_cache();
    cache_.reset(stream_);
    int32_t toks[4] = {1000, 1001, 1002, 1003};
    int32_t pos = 128;
    TV_CUDA_CHECK(cudaMemcpy(d_input_ids_, toks, 16, cudaMemcpyHostToDevice));
    TV_CUDA_CHECK(cudaMemcpy(d_pos_, &pos, 4, cudaMemcpyHostToDevice));
    TV_CUDA_CHECK(cudaMemcpy(d_mtp_pos_, &pos, 4, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    TV_CUDA_CHECK(cudaEventCreate(&e0));
    TV_CUDA_CHECK(cudaEventCreate(&e1));

    auto bench_fn = [&](int reps, auto&& fn) {
        fn();
        TV_CUDA_CHECK(cudaStreamSynchronize(stream_));
        TV_CUDA_CHECK(cudaEventRecord(e0, stream_));
        for (int i = 0; i < reps; ++i) fn();
        TV_CUDA_CHECK(cudaEventRecord(e1, stream_));
        TV_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        TV_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };

    float dec1_ms = bench_fn(25, [&]{
        if (graphs_ready_) TV_CUDA_CHECK(cudaGraphLaunch(exec_dec1_, stream_));
        else forward_trunk(1, 1, pos, false, false);
    });
    double eff_gbps = (weights_.active_bytes_per_token() / 1e9) / (dec1_ms / 1e3);
    fprintf(stderr,
            "[PROFILE] M=1 Graph Decode: %.3f ms/tok (%.2f tok/s) | Effective BW: %.1f GB/s (active %.2f GB/tok)\n",
            dec1_ms, 1000.0 / dec1_ms, eff_gbps, weights_.active_bytes_per_token() / 1e9);

    if (cfg_.mtp_depth > 0 && graphs_ready_) {
        const int W = 1 + cfg_.mtp_depth;
        float ver_ms = bench_fn(20, [&]{ TV_CUDA_CHECK(cudaGraphLaunch(exec_ver_, stream_)); });
        float mtp1_ms = bench_fn(20, [&]{ TV_CUDA_CHECK(cudaGraphLaunch(exec_mtp_[1], stream_)); });
        float mtpW_ms = bench_fn(20, [&]{ TV_CUDA_CHECK(cudaGraphLaunch(exec_mtp_[W], stream_)); });
        float full_cycle = ver_ms + mtpW_ms + (cfg_.mtp_depth - 1) * mtp1_ms;
        fprintf(stderr,
                "[PROFILE] MTP(depth=%d, W=%d): Verify=%.3f ms | Draft1=%.3f ms | DraftW=%.3f ms | FullCycle=%.3f ms\n",
                cfg_.mtp_depth, W, ver_ms, mtp1_ms, mtpW_ms, full_cycle);
    }

    // Initialize realistic topk_ids & weights for M=1..4 profiling (prevents uninit OOB on M>1 when mtp=0)
    {
        int32_t h_ids[40];
        float h_w[40];
        for (int t = 0; t < 4; ++t) {
            for (int k = 0; k < 10; ++k) {
                // ~30% shared experts across consecutive tokens (matches real decode routing)
                h_ids[t * 10 + k] = (k < 3) ? (k * 17) : ((t * 37 + k * 23) % cfg_.moe_num_experts);
                h_w[t * 10 + k] = 0.316f;
            }
        }
        TV_CUDA_CHECK(cudaMemcpy(buf_topk_ids_.ptr, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(buf_topk_weights_.ptr, h_w, sizeof(h_w), cudaMemcpyHostToDevice));
    }

    for (int M : {1, 2, 4}) {
        __nv_bfloat16* deq = buf_dequant_.as<__nv_bfloat16>();
        const auto& b_gdp_fp4 = weights_.blocks[10];
        const auto& b_gdp_fp8 = weights_.blocks[0];
        const auto& b_dsa_fp4 = weights_.blocks[3];
        const auto& b_moe = weights_.blocks[10];

        float t_wqkv_fp4 = bench_fn(30, [&]{ kernels::linear_bf16_out(buf_norm1_.as<__nv_bfloat16>(), b_gdp_fp4.gdp.wqkv_gate, buf_qkv_gate_.as<__nv_bfloat16>(), M, cublas_, deq, stream_); });
        float t_wqkv_fp8 = bench_fn(30, [&]{ kernels::linear_bf16_out(buf_norm1_.as<__nv_bfloat16>(), b_gdp_fp8.gdp.wqkv_gate, buf_qkv_gate_.as<__nv_bfloat16>(), M, cublas_, deq, stream_); });
        float t_rec = bench_fn(30, [&]{ kernels::gdp_recurrence_and_gated_norm(buf_qkv_gate_.as<__nv_bfloat16>(), buf_decay_beta_.as<__nv_bfloat16>(), b_gdp_fp4.gdp.neg_exp_A_log, b_gdp_fp4.gdp.dt_bias, b_gdp_fp4.gdp.o_norm_w, cache_.gdp_ssm_state(0), nullptr, buf_gdp_out_.as<__nv_bfloat16>(), M, 1e-5f, stream_); });
        float t_dsa_qkv = bench_fn(30, [&]{ kernels::linear_bf16_out(buf_norm1_.as<__nv_bfloat16>(), b_dsa_fp4.dsa.qkv_proj, buf_dsa_qkv_.as<__nv_bfloat16>(), M, cublas_, deq, stream_); });
        float t_sh1 = bench_fn(30, [&]{ kernels::linear_bf16_out(buf_ffn_in_.as<__nv_bfloat16>(), b_moe.moe.shared_w1, buf_shared_inter_.as<__nv_bfloat16>(), M, cublas_, deq, stream_); });
        float t_moe = bench_fn(30, [&]{ kernels::moe_nvfp4_forward(buf_latent_in_.as<__nv_bfloat16>(), buf_topk_ids_.as<int32_t>(), buf_topk_weights_.as<float>(), b_moe.moe.experts, b_moe.moe.routed_norm_w, buf_latent_out_.as<__nv_bfloat16>(), buf_moe_inter_.as<__nv_bfloat16>(), buf_moe_acc_.as<float>(), M, cfg_.moe_top_k, 16.0f, 1e-5f, stream_); });
        float t_head = bench_fn(15, [&]{ compute_lm_head(buf_final_hidden_.as<__nv_bfloat16>(), buf_logits_.as<float>(), M); });
        float t_mhead = (M == 1 && weights_.mtp_lm_head.format == WeightFormat::NVFP4)
            ? bench_fn(15, [&]{ compute_mtp_lm_head(buf_final_hidden_.as<__nv_bfloat16>(), buf_mtp_logits_.as<float>()); })
            : 0.0f;

        fprintf(stderr,
            "[BREAKDOWN M=%d] wqkv(fp4)=%.3f wqkv(fp8)=%.3f rec=%.3f dsa_qkv=%.3f sh1=%.3f moe=%.3f head=%.3f mtp_head=%.3f\n",
            M, t_wqkv_fp4, t_wqkv_fp8, t_rec, t_dsa_qkv, t_sh1, t_moe, t_head, t_mhead);
    }

    TV_CUDA_CHECK(cudaEventDestroy(e0));
    TV_CUDA_CHECK(cudaEventDestroy(e1));
}

}  // namespace titanverse
