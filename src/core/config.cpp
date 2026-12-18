#include "titanverse/config.hpp"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace titanverse {

using json = nlohmann::json;

bool ModelConfig::load_from_dir(const std::string& dir, const std::string& fp4_json) {
    model_dir = dir;
    std::string params_path = dir + "/params.json";
    std::ifstream ifs(params_path);
    if (!ifs.is_open()) {
        fprintf(stderr, "[TITANVERSE] Failed to open %s\n", params_path.c_str());
        return false;
    }

    json j;
    ifs >> j;

    dim = j.value("dim", 3072);
    hidden_dim = j.value("hidden_dim", 12288);
    vocab_size = j.value("vocab_size", 262144);
    max_position_embeddings = j.value("max_position_embeddings", 1048576);
    rms_norm_eps = j.value("norm_eps", 1e-5f);
    clamped_relu2_limit = j.value("squared_relu_tanh_clamp_scale", 16.0f);

    if (j.contains("residual") && j["residual"].contains("wide_residual")) {
        auto& wr = j["residual"]["wide_residual"];
        num_residual_streams = wr.value("num_residuals", 3);
        if (wr.contains("retention")) {
            wide_residual_max_forget = wr["retention"].value("max_forget", 0.1f);
        }
    }

    if (j.contains("gdp")) {
        auto& g = j["gdp"];
        gdp_n_qk_heads = g.value("n_qk_heads", 24);
        gdp_n_v_heads = g.value("n_v_heads", 24);
        gdp_qk_head_dim = g.value("qk_head_dim", 128);
        gdp_v_head_dim = g.value("v_head_dim", 64);
        gdp_conv_kernel = g.value("conv_kernel_size", 4);
        gdp_num_householder = g.value("num_householder", 3);
    }

    dsa_n_heads = j.value("n_heads", 16);
    dsa_n_kv_heads = j.value("n_kv_heads", 1);
    dsa_head_dim = j.value("head_dim", 256);
    if (j.contains("dsa") && !j["dsa"].is_null()) {
        auto& d = j["dsa"];
        dsa_topk = d.value("topk", 2048);
        dsa_idx_n_heads = d.value("n_heads", 4);
        dsa_idx_head_dim = d.value("head_dim", 128);
        dsa_idx_norm_eps = d.value("norm_eps", 1e-6f);
        dsa_fp8_kv_cache = d.value("fp8_kv_cache", true);
    }

    if (j.contains("moe") && !j["moe"].is_null()) {
        auto& m = j["moe"];
        moe_num_experts = m.value("num_experts", 512);
        moe_top_k = m.value("num_experts_per_tok", 10);
        moe_expert_hidden = m.value("expert_hidden_dim", 4096);
        moe_latent_dim = m.value("expert_latent_dim", 768);
        moe_num_shared = m.value("num_shared_experts", 1);
        moe_routed_scale = m.value("routed_scale", 3.16f);
    }

    if (j.contains("mtp") && !j["mtp"].is_null()) {
        auto& mtp = j["mtp"];
        mtp_n_layers = mtp.value("n_layers", 1);
        mtp_max_depth = mtp.value("depth", 3);
        if (mtp.contains("dsa") && !mtp["dsa"].is_null()) {
            mtp_fp8_kv_cache = mtp["dsa"].value("fp8_kv_cache", false);
        }
    }

    // Parse hybrid_layer_pattern into 40 blocks matching Mistral consolidated safetensors
    hybrid_layer_pattern = j.at("hybrid_layer_pattern").get<std::string>();
    blocks.clear();
    num_gdp_layers = num_dsa_layers = num_moe_layers = num_dense_layers = 0;

    for (int sub = 0; sub < (int)hybrid_layer_pattern.size(); ++sub) {
        char c = hybrid_layer_pattern[sub];
        if (c == 'M' || c == '*') {
            BlockSpec bs{};
            bs.block_idx = (int)blocks.size();
            bs.attn_sublayer = sub;
            bs.ffn_sublayer = -1;
            if (c == 'M') {
                bs.mixer = MixerType::GDP;
                bs.gdp_idx = num_gdp_layers++;
            } else {
                bs.mixer = MixerType::DSA;
                bs.dsa_idx = num_dsa_layers++;
            }
            blocks.push_back(bs);
        } else if (c == '-') {
            auto& bs = blocks.back();
            bs.ffn = FfnType::DENSE;
            bs.ffn_sublayer = sub;  // Dense FFNs are stored in their own layers.<sublayer>
            num_dense_layers++;
        } else if (c == 'E') {
            auto& bs = blocks.back();
            bs.ffn = FfnType::MOE;
            // MoE tensors in NemoChonk safetensors are colocated with the mixer sublayer index!
            bs.ffn_sublayer = bs.attn_sublayer;
            bs.moe_idx = num_moe_layers++;
        } else {
            fprintf(stderr, "[TITANVERSE] Unknown pattern char %c at %d\n", c, sub);
            return false;
        }
    }

    // Load fp4-modules.json if provided (or default path)
    fp4_modules.clear();
    std::string fp4_file = fp4_json;
    if (fp4_file.empty()) {
        // Try local config/fp4-modules.json next to repo
        fp4_file = "/home/aryan/titanverse/config/fp4-modules.json";
    }
    fp4_modules_path = fp4_file;
    std::ifstream f4(fp4_file);
    if (f4.is_open()) {
        json fj;
        f4 >> fj;
        const std::string prefix = "language_model.model.";
        for (auto it = fj.begin(); it != fj.end(); ++it) {
            std::string k = it.key();
            if (k.rfind(prefix, 0) == 0) {
                k = k.substr(prefix.size());
            }
            fp4_modules.insert(k);
        }
    }

    return true;
}

bool ModelConfig::is_fp4_module(int block_idx, const std::string& suffix) const {
    if (trunk_quant != TrunkQuantMode::NVFP4_MIXED) return false;
    std::string key = "layers." + std::to_string(block_idx) + "." + suffix;
    return fp4_modules.count(key) > 0;
}

}  // namespace titanverse
