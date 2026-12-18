#pragma once

#include "titanverse/config.hpp"
#include "titanverse/cuda_utils.hpp"
#include "titanverse/safetensors.hpp"

#include <cstdint>
#include <vector>

namespace titanverse {

enum class WeightFormat : uint8_t {
    NONE = 0,
    BF16 = 1,
    FP8_PER_ROW = 2,
    NVFP4 = 3,
};

// Unified linear projection weight on GPU (always row-major [rows=out, cols=in])
struct LinearWeight {
    WeightFormat format = WeightFormat::NONE;
    int rows = 0;  // N (output dim)
    int cols = 0;  // K (input dim)

    // BF16: data is __nv_bfloat16[rows * cols]
    // FP8_PER_ROW: data is uint8_t[rows * cols] (E4M3), row_scales is float[rows]
    // NVFP4: data is uint8_t[rows * (cols/2)], block_scales is uint8_t[rows * (cols/16)] (E4M3), global_scale is float
    void* data = nullptr;
    void* scales = nullptr;       // float* (FP8_PER_ROW) or uint8_t* (NVFP4 E4M3)
    float global_scale = 1.0f;    // NVFP4 per-matrix multiplier (weight_scale_2)

    size_t weight_bytes() const {
        if (format == WeightFormat::BF16) return (size_t)rows * cols * 2;
        if (format == WeightFormat::FP8_PER_ROW) return (size_t)rows * cols + (size_t)rows * 4;
        if (format == WeightFormat::NVFP4) return (size_t)rows * (cols / 2) + (size_t)rows * (cols / 16);
        return 0;
    }
};

struct WideResidualWeights {
    float* read_logit = nullptr;       // [3] FP32
    float* write_logit = nullptr;      // [3] FP32
    float* retention_logit = nullptr;  // [3] FP32
};

struct GdpWeights {
    LinearWeight wqkv_gate;          // [18432, 3072] -> Q(3072) | K(9216) | V(4608) | Gate(1536)
    LinearWeight w_decay_beta;       // [96, 3072] BF16 -> decay(24) | beta(72)
    __nv_bfloat16* conv1d_w = nullptr;  // [16896, 4] BF16
    float* neg_exp_A_log = nullptr;     // [24] FP32 = -exp(A_log)
    float* dt_bias = nullptr;           // [24] FP32
    __nv_bfloat16* o_norm_w = nullptr;  // [1536] BF16
    LinearWeight o_proj;             // [3072, 1536]
};

struct DsaIndexerWeights {
    __nv_bfloat16* q_input_norm_w = nullptr;  // [3072]
    __nv_bfloat16* q_input_norm_b = nullptr;  // [3072]
    LinearWeight wq_b;                        // [512, 3072] (FP8 or BF16)
    LinearWeight wk_weights_proj;             // [132, 3072] BF16 -> k(128) | weights(4)
    __nv_bfloat16* k_norm_w = nullptr;        // [128]
    __nv_bfloat16* k_norm_b = nullptr;        // [128]
};

struct DsaWeights {
    LinearWeight qkv_proj;           // [4608, 3072] -> Q(4096) | K(256) | V(256)
    LinearWeight o_proj;             // [3072, 4096]
    DsaIndexerWeights indexer;
};

struct DenseFfnWeights {
    LinearWeight w1;                 // [12288, 3072]
    LinearWeight w2;                 // [3072, 12288]
};

// Contiguous slab of 512 NVFP4 experts for one MoE layer (zero pointer chasing!)
struct MoeExpertsNvfp4 {
    int num_experts = 512;
    int hidden_dim = 4096;
    int latent_dim = 768;

    uint8_t* w1_codes = nullptr;   // [512, 4096, 384]  (stride_e = 4096 * 384 = 1,572,864)
    uint8_t* w1_scales = nullptr;  // [512, 4096, 48]   (stride_e = 4096 * 48  = 196,608)
    float* w1_gscale = nullptr;    // [512]             (weight_scale_2)

    uint8_t* w2_codes = nullptr;   // [512, 768, 2048]  (stride_e = 768 * 2048 = 1,572,864)
    uint8_t* w2_scales = nullptr;  // [512, 768, 256]   (stride_e = 768 * 256  = 196,608)
    float* w2_gscale = nullptr;    // [512]             (weight_scale_2)
};

struct MoeWeights {
    float* shortcut_read_logit = nullptr;         // [3] FP32 (nullptr for MTP)
    __nv_bfloat16* shortcut_norm_w = nullptr;     // [3072] BF16
    LinearWeight gate;                            // [512, 3072] BF16 (FP32 compute)
    float* router_biases = nullptr;               // [512] FP32
    LinearWeight routed_down_proj;                // [768, 3072]
    __nv_bfloat16* routed_norm_w = nullptr;       // [768] BF16
    LinearWeight routed_up_proj;                  // [3072, 768]
    LinearWeight shared_w1;                       // [4096, 3072]
    LinearWeight shared_w2;                       // [3072, 4096]
    MoeExpertsNvfp4 experts;
};

struct BlockWeights {
    BlockSpec spec;
    WideResidualWeights attn_resid;
    __nv_bfloat16* attn_norm_w = nullptr;  // [3072]
    GdpWeights gdp;
    DsaWeights dsa;

    WideResidualWeights ffn_resid;
    __nv_bfloat16* ffn_norm_w = nullptr;   // [3072]
    DenseFfnWeights dense;
    MoeWeights moe;
};

struct VisionLayerWeights {
    __nv_bfloat16* attn_norm_w = nullptr;  // [2048]
    __nv_bfloat16* wq = nullptr;           // [2048, 2048]
    __nv_bfloat16* wk = nullptr;           // [2048, 2048]
    __nv_bfloat16* wv = nullptr;           // [2048, 2048]
    __nv_bfloat16* wo = nullptr;           // [2048, 2048]
    __nv_bfloat16* ffn_norm_w = nullptr;   // [2048]
    __nv_bfloat16* w1 = nullptr;           // [6144, 2048]
    __nv_bfloat16* w3 = nullptr;           // [6144, 2048]
    __nv_bfloat16* w2 = nullptr;           // [2048, 6144]
};

struct VisionWeights {
    bool loaded = false;
    __nv_bfloat16* patch_conv = nullptr;           // [2048, 3*14*14 = 588]
    __nv_bfloat16* ln_pre_w = nullptr;             // [2048]
    std::vector<VisionLayerWeights> layers;        // 30 layers
    __nv_bfloat16* pre_mm_norm_w = nullptr;        // [2048]
    __nv_bfloat16* patch_merger_w = nullptr;       // [2048, 8192]
    __nv_bfloat16* adapter_w_in = nullptr;         // [3072, 2048]
    __nv_bfloat16* adapter_w_out = nullptr;        // [3072, 3072]
};

struct MtpWeights {
    bool loaded = false;
    __nv_bfloat16* norm_e_w = nullptr;     // [3072]
    __nv_bfloat16* norm_h_w = nullptr;     // [3072]
    LinearWeight mtp_linear;               // [3072, 6144]
    __nv_bfloat16* attn_norm_w = nullptr;  // [3072]
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm_w = nullptr;   // [3072]
    MoeWeights moe;
    __nv_bfloat16* final_norm_w = nullptr; // [3072]
};

class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights() = default;

    bool load(const ModelConfig& cfg);

    __nv_bfloat16* tok_embeddings = nullptr;     // [262144, 3072] BF16
    float* final_read_logit = nullptr;           // [3] FP32
    __nv_bfloat16* final_norm_w = nullptr;       // [3072] BF16
    LinearWeight lm_head;                        // [262144, 3072] (FP8 or BF16)
    LinearWeight mtp_lm_head;                    // Optional NVFP4 draft head [262144, 3072] (453 MB)

    std::vector<BlockWeights> blocks;            // 40 blocks
    MtpWeights mtp;
    VisionWeights vision;

    size_t total_gpu_bytes() const { return trunk_arena_.used() + expert_arena_.used(); }
    size_t active_bytes_per_token() const { return active_bytes_per_tok_; }

private:
    GpuArena trunk_arena_;
    GpuArena expert_arena_;
    size_t active_bytes_per_tok_ = 0;
};

}  // namespace titanverse
