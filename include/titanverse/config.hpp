#pragma once

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace titanverse {

enum class MixerType : uint8_t {
    GDP = 0,  // Gated DeltaProduct linear attention
    DSA = 1,  // Dynamic Sparse MQA Attention + Lightning Indexer
};

enum class FfnType : uint8_t {
    NONE = 0,
    DENSE = 1,
    MOE = 2,
};

enum class TrunkQuantMode : uint8_t {
    NVFP4_MIXED = 0,  // Default: 152 projections NVFP4 W4A16 + rest FP8 W8A16 (fastest + higher quality than W4A4)
    FP8 = 1,          // All trunk linears FP8 W8A16
    BF16 = 2,         // Unquantized BF16 trunk (reference mode)
};

enum class HeadQuantMode : uint8_t {
    FP8 = 0,   // Per-channel FP8 -> FP32 logits (default, 0.805 GB)
    BF16 = 1,  // Unquantized BF16 -> FP32 logits (1.611 GB)
};

struct BlockSpec {
    int block_idx = 0;       // 0..39
    int attn_sublayer = -1;  // safetensors layers.<N> for mixer (and MoE when fused)
    int ffn_sublayer = -1;   // safetensors layers.<N> for FFN (same as attn_sublayer for MoE, separate for dense)
    MixerType mixer = MixerType::GDP;
    FfnType ffn = FfnType::NONE;
    int gdp_idx = -1;        // 0..31 if GDP
    int dsa_idx = -1;        // 0..7 if DSA
    int moe_idx = -1;        // 0..27 if MoE
};

// Exact Mistral 5 Nano Preview (NemoChonk 95B-A7B Preview) constants
struct ModelConfig {
    // Core dimensions
    int dim = 3072;
    int hidden_dim = 12288;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-5f;
    float clamped_relu2_limit = 16.0f;

    // Wide 3-stream residual
    int num_residual_streams = 3;
    float wide_residual_max_forget = 0.1f;

    // GDP linear attention (32 blocks)
    int gdp_n_qk_heads = 24;
    int gdp_n_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;
    int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }                          // 3072
    int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }    // 9216
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }      // 4608
    int gdp_gate_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }                         // 1536
    int gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }                // 16896
    int gdp_qkv_gate_dim() const { return gdp_conv_dim() + gdp_gate_dim(); }                    // 18432
    int gdp_decay_beta_dim() const { return gdp_n_v_heads * (1 + gdp_num_householder); }        // 96

    // DSA sparse MQA attention (8 blocks)
    int dsa_n_heads = 16;
    int dsa_n_kv_heads = 1;
    int dsa_head_dim = 256;
    int dsa_topk = 2048;
    int dsa_idx_n_heads = 4;
    int dsa_idx_head_dim = 128;
    float dsa_idx_norm_eps = 1e-6f;
    bool dsa_fp8_kv_cache = true;

    // Shortcut Latent MoE (28 blocks + 1 MTP)
    int moe_num_experts = 512;
    int moe_top_k = 10;
    int moe_expert_hidden = 4096;
    int moe_latent_dim = 768;
    int moe_num_shared = 1;
    float moe_routed_scale = 3.16f;

    // MTP drafter
    int mtp_n_layers = 1;
    int mtp_max_depth = 3;
    bool mtp_fp8_kv_cache = false;

    // Vision encoder (Pixtral 30L + PatchMerge x2 + GELU-tanh Adapter)
    int vision_num_layers = 30;
    int vision_hidden_size = 2048;
    int vision_intermediate_size = 6144;
    int vision_num_heads = 16;
    int vision_patch_size = 14;
    int vision_max_image_size = 1540;
    int vision_spatial_merge_size = 2;
    float vision_rope_theta = 10000.0f;
    int vision_image_token_id = 10;
    int vision_image_break_id = 12;
    int vision_image_end_id = 13;

    // Block layout (40 blocks from 72-char hybrid_layer_pattern)
    std::string hybrid_layer_pattern;
    std::vector<BlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_layers = 0;

    // Runtime engine options
    std::string model_dir;
    std::string fp4_modules_path;
    TrunkQuantMode trunk_quant = TrunkQuantMode::NVFP4_MIXED;
    HeadQuantMode head_quant = HeadQuantMode::FP8;
    int mtp_depth = 1;
    bool mtp_nvfp4_head = true;     // Use NVFP4 draft LM head for MTP (100% lossless via target verify!)              // 0 = off, 1 = default sweet spot on GB10, 2..3 optional
    int max_context = 32768;        // KV cache context length per slot (scalable up to 1M)
    int max_seqs = 4;               // Concurrent sequences
    bool use_cuda_graph = true;
    bool enable_vision = false;
    bool profile_layers = false;

    // Set of module prefixes quantized to NVFP4 in NVFP4_MIXED mode
    // Key format: "layers.<block_idx>.<module>" e.g. "layers.3.self_attn.qkv_proj"
    std::unordered_set<std::string> fp4_modules;

    bool load_from_dir(const std::string& dir, const std::string& fp4_json = "");
    bool is_fp4_module(int block_idx, const std::string& suffix) const;
};

}  // namespace titanverse
