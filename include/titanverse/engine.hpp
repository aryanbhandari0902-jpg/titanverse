#pragma once

#include "titanverse/config.hpp"
#include "titanverse/cuda_utils.hpp"
#include "titanverse/kv_cache.hpp"
#include "titanverse/tokenizer.hpp"
#include "titanverse/weights.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace titanverse {

struct SamplingParams {
    float temperature = 0.0f;   // 0 = greedy
    float top_p = 1.0f;
    float min_p = 0.005f;
    int max_tokens = 512;
    uint64_t seed = 42;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int lcp_tokens = 0;
    int cache_slot_hit = 0;   // 0=cold, 1=active, 2=lru_swap
    int saved_sessions = 0;
    int generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ttft_ms = 0.0;
    int mtp_steps = 0;
    int mtp_accepted = 0;
    int mtp_drafted = 0;

    double prefill_tok_s() const { return prefill_ms > 0 ? prompt_tokens / (prefill_ms / 1000.0) : 0.0; }
    double decode_tok_s() const { return decode_ms > 0 ? std::max(0, generated_tokens - 1) / (decode_ms / 1000.0) : 0.0; }
    double mtp_accept_rate() const { return mtp_drafted > 0 ? (double)mtp_accepted / mtp_drafted : 0.0; }
};

class TitanverseEngine {
public:
    TitanverseEngine() = default;
    ~TitanverseEngine();

    TitanverseEngine(const TitanverseEngine&) = delete;
    TitanverseEngine& operator=(const TitanverseEngine&) = delete;

    bool init(const ModelConfig& cfg);

    // Encode RGB uint8 image (H x W x 3) -> GPU BF16 embeddings [h_merged * w_merged, 3072]
    // Appends flattened BF16 embeddings to `out_embeds_host` (or returns merged dims)
    bool encode_image_rgb(
        const uint8_t* rgb, int orig_h, int orig_w,
        int& out_h_merged, int& out_w_merged,
        std::vector<uint16_t>& out_embeds_bf16);

    // Run full generation from token IDs (optional multimodal image embeddings for [IMG] tokens)
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        GenerationStats* stats = nullptr,
        std::function<bool(int32_t)> on_token = nullptr,
        const std::vector<uint16_t>* mm_embeds_bf16 = nullptr);

    // Expose low-level prefill & logits for verification/perplexity evaluation
    void prefill_and_get_last_logits(
        const std::vector<int32_t>& prompt_ids,
        std::vector<float>& out_logits);

    // Run detailed per-component GPU profiling for 1 decode step
    void profile_decode_step();

    // Clear hybrid prefix cache (for cold benchmarking / testing)
    void clear_prefix_cache();
    int prefix_cache_tokens() const { return (int)cached_tokens_.size(); }
    int prefix_cache_checkpoints() const { return (int)prefix_ckpts_.size(); }

    const ModelConfig& config() const { return cfg_; }
    const TekkenTokenizer& tokenizer() const { return tokenizer_; }
    const ModelWeights& weights() const { return weights_; }

private:
    void alloc_workspaces(int max_batch_tokens);
    void capture_decode_graphs();
    void destroy_graphs();

    // Forward target 40-block trunk on d_input_ids_[0..M-1]
    // Computes logits for the last `M_logits` rows (1 for prefill, M for decode/verify)
    void forward_trunk(
        int M, int M_logits, int start_pos, bool use_indirect_pos, bool save_gdp_snapshots);

    // Forward 1-layer MTP drafter on d_mtp_ids_[0..M-1] and d_mtp_hidden_[0..M-1]
    // Computes draft logits for the LAST token (row M-1) only!
    void forward_mtp(
        int M, int mtp_start_pos, bool use_indirect_pos);

    void compute_lm_head(const __nv_bfloat16* hidden, float* logits_out, int M_logits);
    void compute_mtp_lm_head(const __nv_bfloat16* hidden, float* logits_out);

    ModelConfig cfg_;
    TekkenTokenizer tokenizer_;
    ModelWeights weights_;
    SequenceCache cache_;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    // Max tokens supported per prefill chunk
    int max_chunk_tokens_ = 3072;

    // Device control scalars for CUDA Graph indirect addressing
    int32_t* d_pos_ = nullptr;
    int32_t* d_mtp_pos_ = nullptr;
    int32_t* d_input_ids_ = nullptr;      // [max_chunk_tokens]
    int32_t* d_mtp_ids_ = nullptr;        // [max_chunk_tokens]
    int32_t* d_sampled_toks_ = nullptr;   // [8]
    int32_t* d_img_slot_map_ = nullptr;   // [max_chunk_tokens]
    int32_t* d_mtp_img_slot_map_ = nullptr; // [max_chunk_tokens]
    const __nv_bfloat16* cur_img_embeds_ = nullptr;
    bool cur_has_img_ = false;
    bool cur_mtp_has_img_ = false;

    // Hybrid GDP + DSA + MTP Prefix Cache:
    // DSA & MTP KV caches remain live in SequenceCache for `cached_tokens_[0..N-1]`.
    // Each PrefixCheckpoint stores the exact 32-layer GDP conv+ssm state (~28.4 MB) + last trunk hidden [3072] BF16 (6 KB)
    // at strategic positions (system+tools boundary, every 256 prefill tokens, end-of-prompt, and end-of-generation).
    struct PrefixCheckpoint {
        int pos = 0;
        GpuBuf gdp_conv;
        GpuBuf gdp_ssm;
        GpuBuf last_hidden;  // [dim] BF16 (hidden state of token pos-1, used to seed MTP slot pos-1 on resume!)
    };
    std::vector<int32_t> cached_tokens_;
    std::vector<PrefixCheckpoint> prefix_ckpts_;
    bool cached_has_mm_ = false;
    int cached_mtp_len_ = 0;
    int cached_header_pos_ = -1;
    static constexpr int kMaxPrefixCkpts = 256;

    // Multi-Session LRU Prefix Cache Pool (protects active long sessions from interleaved background requests!)
    struct CachedSession {
        std::vector<int32_t> tokens;
        int mtp_len = 0;
        int header_pos = -1;
        uint64_t last_used = 0;
        std::vector<PrefixCheckpoint> ckpts;
        SequenceCache::KvSnapshot kv;

        size_t total_bytes() const {
            size_t b = kv.total_bytes();
            for (const auto& c : ckpts) {
                b += c.gdp_conv.bytes + c.gdp_ssm.bytes + c.last_hidden.bytes;
            }
            return b;
        }
    };
    std::vector<CachedSession> saved_sessions_;
    uint64_t session_clock_ = 0;
    static constexpr int kMaxSavedSessions = 8;
    static constexpr int kMaxShelvedCkpts = 12;
    static constexpr size_t kMaxSavedSessionBytes = 16ULL * 1024 * 1024 * 1024;  // 16 GiB cap

    void clear_active_prefix_cache();
    void shelve_active_session();
    void save_prefix_checkpoint(int pos, const __nv_bfloat16* d_last_hidden);
    void prune_prefix_cache(int keep_pos);

    // Reusable activation workspaces (allocated ONCE at init!)
    GpuBuf buf_streams_;        // [max_T, 3, 3072] BF16
    GpuBuf buf_norm1_;          // [max_T, 3072] BF16
    GpuBuf buf_shortcut_;       // [max_T, 3072] BF16
    GpuBuf buf_mixer_out_;      // [max_T, 3072] BF16
    GpuBuf buf_ffn_in_;         // [max_T, 3072] BF16
    GpuBuf buf_ffn_out_;        // [max_T, 3072] BF16
    GpuBuf buf_final_hidden_;   // [max_T, 3072] BF16

    // GDP scratch
    GpuBuf buf_qkv_gate_;       // [max_T, 18432] BF16
    GpuBuf buf_decay_beta_;     // [max_T, 96] BF16
    GpuBuf buf_gdp_out_;        // [max_T, 1536] BF16

    // DSA scratch
    GpuBuf buf_dsa_qkv_;        // [max_T, 4608] BF16
    GpuBuf buf_dsa_attn_out_;   // [max_T, 4096] BF16
    GpuBuf buf_idx_qin_;        // [max_T, 3072] BF16
    GpuBuf buf_idx_q_;          // [max_T, 512] BF16
    GpuBuf buf_idx_kw_;         // [max_T, 132] BF16
    GpuBuf buf_topk_idx_;       // [max_T, 2048] int32
    GpuBuf buf_idx_scores_;     // [max_T, max_ctx] float (or [8, max_ctx] for decode)
    GpuBuf buf_split_scratch_;  // [8, 16, 16, 258] float

    // Dense & MoE scratch
    GpuBuf buf_dense_inter_;    // [max_T, 12288] BF16
    GpuBuf buf_shared_inter_;   // [max_T, 4096] BF16
    GpuBuf buf_shared_out_;     // [max_T, 3072] BF16
    GpuBuf buf_router_logits_;  // [max_T, 512] float
    GpuBuf buf_topk_ids_;       // [max_T, 10] int32
    GpuBuf buf_topk_weights_;   // [max_T, 10] float
    GpuBuf buf_latent_in_;      // [max_T, 768] BF16
    GpuBuf buf_latent_out_;     // [max_T, 768] BF16
    GpuBuf buf_routed_out_;     // [max_T, 3072] BF16
    GpuBuf buf_moe_inter_;      // [max_T * 10, 4096] BF16
    GpuBuf buf_moe_acc_;        // [max_T * 10, 768] float

    // MTP scratch
    GpuBuf buf_mtp_hidden_;     // [max_T, 3072] BF16
    GpuBuf buf_mtp_embed_;      // [max_T, 3072] BF16
    GpuBuf buf_mtp_concat_;     // [max_T, 6144] BF16
    GpuBuf buf_mtp_res_;        // [max_T, 3072] BF16
    GpuBuf buf_mtp_out_;        // [max_T, 3072] BF16

    // Logits & dequant scratch
    GpuBuf buf_logits_;         // [4, 262144] float
    GpuBuf buf_mtp_logits_;
    GpuBuf buf_draft_logits_;     // [1, 262144] float
    GpuBuf buf_dequant_;        // [18432 * 3072] BF16 (~113 MB for prefill cuBLAS dequant)

    // Captured CUDA Graphs (zero CPU dispatch overhead during decode & MTP!)
    bool graphs_ready_ = false;
    cudaGraph_t graph_dec1_ = nullptr;
    cudaGraphExec_t exec_dec1_ = nullptr;
    cudaGraph_t graph_ver_ = nullptr;      // Verify graph for W = 1 + mtp_depth (2, 3, or 4)
    cudaGraphExec_t exec_ver_ = nullptr;
    cudaGraph_t graph_mtp_[5] = {};        // MTP draft graphs for M = 1..4 (indexed by M)
    cudaGraphExec_t exec_mtp_[5] = {};
};

}  // namespace titanverse
