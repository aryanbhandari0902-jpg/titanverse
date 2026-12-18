#include "titanverse/weights.hpp"
#include "titanverse/kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace titanverse {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

WeightFormat pick_trunk_format(const ModelConfig& cfg, int block_idx, const std::string& mod) {
    if (cfg.trunk_quant == TrunkQuantMode::BF16) return WeightFormat::BF16;
    if (cfg.trunk_quant == TrunkQuantMode::NVFP4_MIXED && cfg.is_fp4_module(block_idx, mod)) {
        return WeightFormat::NVFP4;
    }
    return WeightFormat::FP8_PER_ROW;
}

WeightFormat pick_mtp_format(const ModelConfig& cfg) {
    if (cfg.trunk_quant == TrunkQuantMode::BF16) return WeightFormat::BF16;
    return WeightFormat::FP8_PER_ROW;
}

size_t linear_arena_bytes(WeightFormat fmt, int rows, int cols) {
    if (fmt == WeightFormat::BF16) {
        return align_up((size_t)rows * cols * 2);
    } else if (fmt == WeightFormat::FP8_PER_ROW) {
        return align_up((size_t)rows * cols) + align_up((size_t)rows * sizeof(float));
    } else if (fmt == WeightFormat::NVFP4) {
        return align_up((size_t)rows * (cols / 2)) + align_up((size_t)rows * (cols / 16));
    }
    return 0;
}

void alloc_linear(GpuArena& arena, LinearWeight& w, WeightFormat fmt, int rows, int cols) {
    w.format = fmt;
    w.rows = rows;
    w.cols = cols;
    w.global_scale = 1.0f;
    if (fmt == WeightFormat::BF16) {
        w.data = arena.alloc((size_t)rows * cols * 2);
        w.scales = nullptr;
    } else if (fmt == WeightFormat::FP8_PER_ROW) {
        w.data = arena.alloc((size_t)rows * cols);
        w.scales = arena.alloc((size_t)rows * sizeof(float));
    } else if (fmt == WeightFormat::NVFP4) {
        w.data = arena.alloc((size_t)rows * (cols / 2));
        w.scales = arena.alloc((size_t)rows * (cols / 16));
    }
}

struct CopyJob {
    int shard_idx;
    size_t src_offset;
    const uint8_t* src_ptr;
    void* dst_gpu;
    size_t nbytes;
};

// Helper to upload raw BF16 tensor(s) stacked row-wise into LinearWeight (with GPU quantization)
void load_and_quantize_linear(
    const SafeTensorsArchive& st,
    const std::vector<std::string>& names,
    LinearWeight& dst,
    __nv_bfloat16* gpu_stage,
    size_t stage_bytes,
    float* d_amax_scratch,
    cudaStream_t stream)
{
    const size_t total_bf16_bytes = (size_t)dst.rows * dst.cols * 2;

    if (dst.format == WeightFormat::BF16) {
        size_t off = 0;
        for (const auto& nm : names) {
            const auto& ti = st.require(nm);
            TV_CUDA_CHECK(cudaMemcpyAsync(
                static_cast<uint8_t*>(dst.data) + off,
                st.data_ptr(ti), ti.nbytes, cudaMemcpyHostToDevice, stream));
            off += ti.nbytes;
        }
        return;
    }

    if (dst.format == WeightFormat::FP8_PER_ROW && total_bf16_bytes > stage_bytes) {
        // Chunked row-wise upload + FP8 quantize (used for massive lm_head [262144, 3072]!)
        const int max_chunk_rows = static_cast<int>(stage_bytes / ((size_t)dst.cols * 2));
        int row_cursor = 0;
        for (const auto& nm : names) {
            const auto& ti = st.require(nm);
            const int t_rows = static_cast<int>(ti.shape[0]);
            const uint8_t* base = st.data_ptr(ti);
            int done = 0;
            while (done < t_rows) {
                int chunk = std::min(max_chunk_rows, t_rows - done);
                size_t bytes = (size_t)chunk * dst.cols * 2;
                TV_CUDA_CHECK(cudaMemcpyAsync(
                    gpu_stage, base + (size_t)done * dst.cols * 2, bytes,
                    cudaMemcpyHostToDevice, stream));
                kernels::quantize_bf16_to_fp8_per_row(
                    gpu_stage,
                    static_cast<uint8_t*>(dst.data) + (size_t)(row_cursor + done) * dst.cols,
                    static_cast<float*>(dst.scales) + (row_cursor + done),
                    chunk, dst.cols, stream);
                TV_CUDA_CHECK(cudaStreamSynchronize(stream));
                done += chunk;
            }
            row_cursor += t_rows;
        }
        return;
    }

    // Fits in staging buffer: copy all parts into gpu_stage, then quantize on GPU
    size_t off = 0;
    for (const auto& nm : names) {
        const auto& ti = st.require(nm);
        TV_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(gpu_stage) + off,
            st.data_ptr(ti), ti.nbytes, cudaMemcpyHostToDevice, stream));
        off += ti.nbytes;
    }
    if (dst.format == WeightFormat::FP8_PER_ROW) {
        kernels::quantize_bf16_to_fp8_per_row(
            gpu_stage,
            static_cast<uint8_t*>(dst.data),
            static_cast<float*>(dst.scales),
            dst.rows, dst.cols, stream);
    } else if (dst.format == WeightFormat::NVFP4) {
        kernels::quantize_bf16_to_nvfp4(
            gpu_stage,
            static_cast<uint8_t*>(dst.data),
            static_cast<uint8_t*>(dst.scales),
            d_amax_scratch, &dst.global_scale,
            dst.rows, dst.cols, stream);
    }
    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void load_bf16_tensor(const SafeTensorsArchive& st, const std::string& name,
                      __nv_bfloat16* dst, cudaStream_t stream) {
    const auto& ti = st.require(name);
    TV_CUDA_CHECK(cudaMemcpyAsync(dst, st.data_ptr(ti), ti.nbytes, cudaMemcpyHostToDevice, stream));
}

void load_bf16_to_f32_vec(const SafeTensorsArchive& st, const std::string& name,
                          float* dst_gpu, cudaStream_t stream, bool neg_exp = false) {
    const auto& ti = st.require(name);
    int64_t n = ti.numel();
    std::vector<float> tmp(n);
    if (ti.dtype == TensorDType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(st.data_ptr(ti));
        for (int64_t i = 0; i < n; ++i) {
            float v = bf16_bits_to_f32(p[i]);
            tmp[i] = neg_exp ? -std::exp(v) : v;
        }
    } else {
        const float* p = reinterpret_cast<const float*>(st.data_ptr(ti));
        for (int64_t i = 0; i < n; ++i) {
            tmp[i] = neg_exp ? -std::exp(p[i]) : p[i];
        }
    }
    TV_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

bool ModelWeights::load(const ModelConfig& cfg) {
    auto t0 = std::chrono::steady_clock::now();

    SafeTensorsArchive st;
    if (!st.open_dir(cfg.model_dir)) return false;

    const int D = cfg.dim;
    const int V = cfg.vocab_size;
    const int n_blocks = (int)cfg.blocks.size();
    const bool load_mtp = cfg.mtp_depth > 0;

    // 1. Pre-calculate exact GPU arena sizes
    size_t trunk_bytes = 0;
    trunk_bytes += align_up((size_t)V * D * 2);  // tok_embeddings
    trunk_bytes += align_up(cfg.num_residual_streams * sizeof(float));  // final_read_logit
    trunk_bytes += align_up((size_t)D * 2);  // final_norm_w
    WeightFormat head_fmt = (cfg.head_quant == HeadQuantMode::FP8) ? WeightFormat::FP8_PER_ROW : WeightFormat::BF16;
    trunk_bytes += linear_arena_bytes(head_fmt, V, D);
    if (load_mtp && cfg.mtp_nvfp4_head) {
        trunk_bytes += linear_arena_bytes(WeightFormat::NVFP4, V, D);
    }

    for (int b = 0; b < n_blocks; ++b) {
        const auto& bs = cfg.blocks[b];
        trunk_bytes += 3 * align_up(cfg.num_residual_streams * sizeof(float));  // attn_resid
        trunk_bytes += align_up((size_t)D * 2);  // attn_norm
        if (bs.mixer == MixerType::GDP) {
            trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "self_attn.wqkv_gate"), cfg.gdp_qkv_gate_dim(), D);
            trunk_bytes += linear_arena_bytes(WeightFormat::BF16, cfg.gdp_decay_beta_dim(), D);
            trunk_bytes += align_up((size_t)cfg.gdp_conv_dim() * cfg.gdp_conv_kernel * 2);
            trunk_bytes += 2 * align_up(cfg.gdp_n_v_heads * sizeof(float));
            trunk_bytes += align_up((size_t)cfg.gdp_gate_dim() * 2);
            trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "self_attn.o_proj"), D, cfg.gdp_gate_dim());
        } else {
            int qkv_out = cfg.dsa_n_heads * cfg.dsa_head_dim + 2 * cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
            int o_in = cfg.dsa_n_heads * cfg.dsa_head_dim;
            trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "self_attn.qkv_proj"), qkv_out, D);
            trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "self_attn.o_proj"), D, o_in);
            // Indexer (wq_b stays FP8/BF16, wk_weights stays BF16)
            trunk_bytes += 2 * align_up((size_t)D * 2);
            trunk_bytes += linear_arena_bytes(cfg.trunk_quant == TrunkQuantMode::BF16 ? WeightFormat::BF16 : WeightFormat::FP8_PER_ROW,
                                              cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim, D);
            trunk_bytes += linear_arena_bytes(WeightFormat::BF16, cfg.dsa_idx_head_dim + cfg.dsa_idx_n_heads, D);
            trunk_bytes += 2 * align_up((size_t)cfg.dsa_idx_head_dim * 2);
        }

        if (bs.ffn != FfnType::NONE) {
            trunk_bytes += 3 * align_up(cfg.num_residual_streams * sizeof(float));  // ffn_resid
            trunk_bytes += align_up((size_t)D * 2);  // ffn_norm
            if (bs.ffn == FfnType::DENSE) {
                trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "mlp.w1"), cfg.hidden_dim, D);
                trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "mlp.w2"), D, cfg.hidden_dim);
            } else {
                trunk_bytes += align_up(cfg.num_residual_streams * sizeof(float));  // shortcut_read_logit
                trunk_bytes += align_up((size_t)D * 2);  // shortcut_norm_w
                trunk_bytes += linear_arena_bytes(WeightFormat::BF16, cfg.moe_num_experts, D);  // gate
                trunk_bytes += align_up(cfg.moe_num_experts * sizeof(float));  // router_biases
                trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "mlp.routed_expert_down_proj"), cfg.moe_latent_dim, D);
                trunk_bytes += align_up((size_t)cfg.moe_latent_dim * 2);  // routed_norm_w
                trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "mlp.routed_expert_up_proj"), D, cfg.moe_latent_dim);
                trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "mlp.shared_experts.w1"), cfg.moe_expert_hidden, D);
                trunk_bytes += linear_arena_bytes(pick_trunk_format(cfg, b, "mlp.shared_experts.w2"), D, cfg.moe_expert_hidden);
            }
        }
    }

    if (load_mtp) {
        WeightFormat mfmt = pick_mtp_format(cfg);
        trunk_bytes += 5 * align_up((size_t)D * 2);  // norm_e, norm_h, attn_norm, ffn_norm, final_norm
        trunk_bytes += linear_arena_bytes(mfmt, D, 2 * D);  // mtp_linear
        int qkv_out = cfg.dsa_n_heads * cfg.dsa_head_dim + 2 * cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
        int o_in = cfg.dsa_n_heads * cfg.dsa_head_dim;
        trunk_bytes += linear_arena_bytes(mfmt, qkv_out, D);
        trunk_bytes += linear_arena_bytes(mfmt, D, o_in);
        trunk_bytes += 2 * align_up((size_t)D * 2);
        trunk_bytes += linear_arena_bytes(mfmt, cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim, D);
        trunk_bytes += linear_arena_bytes(WeightFormat::BF16, cfg.dsa_idx_head_dim + cfg.dsa_idx_n_heads, D);
        trunk_bytes += 2 * align_up((size_t)cfg.dsa_idx_head_dim * 2);
        trunk_bytes += align_up((size_t)D * 2);  // shortcut_norm_w
        trunk_bytes += linear_arena_bytes(WeightFormat::BF16, cfg.moe_num_experts, D);
        trunk_bytes += align_up(cfg.moe_num_experts * sizeof(float));
        trunk_bytes += linear_arena_bytes(mfmt, cfg.moe_latent_dim, D);
        trunk_bytes += align_up((size_t)cfg.moe_latent_dim * 2);
        trunk_bytes += linear_arena_bytes(mfmt, D, cfg.moe_latent_dim);
        trunk_bytes += linear_arena_bytes(mfmt, cfg.moe_expert_hidden, D);
        trunk_bytes += linear_arena_bytes(mfmt, D, cfg.moe_expert_hidden);
    }

    const bool load_vision = cfg.enable_vision && st.has("vision_encoder.patch_conv.weight");
    if (load_vision) {
        const size_t vD = cfg.vision_hidden_size;          // 2048
        const size_t vI = cfg.vision_intermediate_size;    // 6144
        const size_t pdim = 3ULL * cfg.vision_patch_size * cfg.vision_patch_size;  // 588
        trunk_bytes += align_up(vD * pdim * 2);            // patch_conv
        trunk_bytes += align_up(vD * 2);                   // ln_pre
        for (int l = 0; l < cfg.vision_num_layers; ++l) {
            trunk_bytes += 2 * align_up(vD * 2);           // attn_norm, ffn_norm
            trunk_bytes += 4 * align_up(vD * vD * 2);      // wq, wk, wv, wo
            trunk_bytes += 3 * align_up(vI * vD * 2);      // w1, w3, w2
        }
        trunk_bytes += align_up(vD * 2);                   // pre_mm_projector_norm
        trunk_bytes += align_up(vD * (vD * 4) * 2);        // patch_merger [2048, 8192]
        trunk_bytes += align_up((size_t)D * vD * 2);       // adapter w_in [3072, 2048]
        trunk_bytes += align_up((size_t)D * D * 2);        // adapter w_out [3072, 3072]
    }

    const int total_moe_slabs = cfg.num_moe_layers + (load_mtp ? 1 : 0);
    const size_t w1_codes_per_e = (size_t)cfg.moe_expert_hidden * (cfg.moe_latent_dim / 2);
    const size_t w1_scales_per_e = (size_t)cfg.moe_expert_hidden * (cfg.moe_latent_dim / 16);
    const size_t w2_codes_per_e = (size_t)cfg.moe_latent_dim * (cfg.moe_expert_hidden / 2);
    const size_t w2_scales_per_e = (size_t)cfg.moe_latent_dim * (cfg.moe_expert_hidden / 16);
    const size_t slab_bytes =
        align_up(cfg.moe_num_experts * w1_codes_per_e) +
        align_up(cfg.moe_num_experts * w1_scales_per_e) +
        align_up(cfg.moe_num_experts * sizeof(float)) +
        align_up(cfg.moe_num_experts * w2_codes_per_e) +
        align_up(cfg.moe_num_experts * w2_scales_per_e) +
        align_up(cfg.moe_num_experts * sizeof(float));
    const size_t expert_bytes = (size_t)total_moe_slabs * slab_bytes;

    trunk_arena_.init(trunk_bytes + 4 * 1024 * 1024);
    expert_arena_.init(expert_bytes + 4 * 1024 * 1024);

    // Reusable 160 MB GPU staging buffer for BF16->FP8/NVFP4 load-time quantization
    const size_t stage_bytes = 160ULL * 1024 * 1024;
    GpuBuf gpu_stage(stage_bytes);
    GpuBuf d_amax(sizeof(float));
    cudaStream_t stream = nullptr;
    TV_CUDA_CHECK(cudaStreamCreate(&stream));

    // 2. Allocate & load global weights
    tok_embeddings = trunk_arena_.alloc_t<__nv_bfloat16>((size_t)V * D);
    load_bf16_tensor(st, "tok_embeddings.weight", tok_embeddings, stream);

    final_read_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
    load_bf16_to_f32_vec(st, "wide_residual_readout.read_logit", final_read_logit, stream);

    final_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
    load_bf16_tensor(st, "norm.weight", final_norm_w, stream);

    alloc_linear(trunk_arena_, lm_head, head_fmt, V, D);
    load_and_quantize_linear(st, {"output.weight"}, lm_head, gpu_stage.as<__nv_bfloat16>(),
                             stage_bytes, d_amax.as<float>(), stream);

    if (load_mtp && cfg.mtp_nvfp4_head) {
        alloc_linear(trunk_arena_, mtp_lm_head, WeightFormat::NVFP4, V, D);
        const auto& ti = st.require("output.weight");
        const uint8_t* base = st.data_ptr(ti);
        const int max_chunk_rows = static_cast<int>(stage_bytes / ((size_t)D * 2));
        TV_CUDA_CHECK(cudaMemsetAsync(d_amax.ptr, 0, sizeof(float), stream));
        for (int done = 0; done < V; ) {
            int chunk = std::min(max_chunk_rows, V - done);
            TV_CUDA_CHECK(cudaMemcpyAsync(gpu_stage.ptr, base + (size_t)done * D * 2, (size_t)chunk * D * 2, cudaMemcpyHostToDevice, stream));
            kernels::reduce_amax_bf16_accum(gpu_stage.as<__nv_bfloat16>(), (int64_t)chunk * D, d_amax.as<float>(), stream);
            TV_CUDA_CHECK(cudaStreamSynchronize(stream));
            done += chunk;
        }
        float h_amax = 0.0f;
        TV_CUDA_CHECK(cudaMemcpy(&h_amax, d_amax.ptr, sizeof(float), cudaMemcpyDeviceToHost));
        mtp_lm_head.global_scale = (h_amax > 1e-12f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
        for (int done = 0; done < V; ) {
            int chunk = std::min(max_chunk_rows, V - done);
            TV_CUDA_CHECK(cudaMemcpyAsync(gpu_stage.ptr, base + (size_t)done * D * 2, (size_t)chunk * D * 2, cudaMemcpyHostToDevice, stream));
            kernels::quantize_bf16_to_nvfp4_with_gscale(
                gpu_stage.as<__nv_bfloat16>(),
                static_cast<uint8_t*>(mtp_lm_head.data) + (size_t)done * (D / 2),
                static_cast<uint8_t*>(mtp_lm_head.scales) + (size_t)done * (D / 16),
                mtp_lm_head.global_scale, chunk, D, stream);
            TV_CUDA_CHECK(cudaStreamSynchronize(stream));
            done += chunk;
        }
    }

    // 3. Allocate all 40 blocks & load trunk weights; queue NVFP4 expert copies for sequential streaming
    blocks.resize(n_blocks);
    std::vector<CopyJob> expert_jobs;
    expert_jobs.reserve((size_t)total_moe_slabs * cfg.moe_num_experts * 6);

    auto queue_experts = [&](const std::string& prefix, MoeExpertsNvfp4& ex) {
        ex.num_experts = cfg.moe_num_experts;
        ex.hidden_dim = cfg.moe_expert_hidden;
        ex.latent_dim = cfg.moe_latent_dim;
        ex.w1_codes = expert_arena_.alloc_t<uint8_t>((size_t)ex.num_experts * w1_codes_per_e);
        ex.w1_scales = expert_arena_.alloc_t<uint8_t>((size_t)ex.num_experts * w1_scales_per_e);
        ex.w1_gscale = expert_arena_.alloc_t<float>(ex.num_experts);
        ex.w2_codes = expert_arena_.alloc_t<uint8_t>((size_t)ex.num_experts * w2_codes_per_e);
        ex.w2_scales = expert_arena_.alloc_t<uint8_t>((size_t)ex.num_experts * w2_scales_per_e);
        ex.w2_gscale = expert_arena_.alloc_t<float>(ex.num_experts);

        auto add_job = [&](const std::string& tname, void* dst) {
            const auto& ti = st.require(tname);
            expert_jobs.push_back(CopyJob{ti.shard_idx, ti.data_offset, st.data_ptr(ti), dst, ti.nbytes});
        };

        for (int e = 0; e < ex.num_experts; ++e) {
            std::string ep = prefix + "experts." + std::to_string(e) + ".";
            add_job(ep + "w1.weight",         ex.w1_codes + (size_t)e * w1_codes_per_e);
            add_job(ep + "w1.weight_scale",   ex.w1_scales + (size_t)e * w1_scales_per_e);
            add_job(ep + "w1.weight_scale_2", ex.w1_gscale + e);
            add_job(ep + "w2.weight",         ex.w2_codes + (size_t)e * w2_codes_per_e);
            add_job(ep + "w2.weight_scale",   ex.w2_scales + (size_t)e * w2_scales_per_e);
            add_job(ep + "w2.weight_scale_2", ex.w2_gscale + e);
        }
    };

    size_t trunk_active_bytes = lm_head.weight_bytes();

    for (int b = 0; b < n_blocks; ++b) {
        auto& bw = blocks[b];
        bw.spec = cfg.blocks[b];
        const std::string ap = "layers." + std::to_string(bw.spec.attn_sublayer) + ".";

        bw.attn_resid.read_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
        bw.attn_resid.write_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
        bw.attn_resid.retention_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
        load_bf16_to_f32_vec(st, ap + "attention_connection.reader.read_logit", bw.attn_resid.read_logit, stream);
        load_bf16_to_f32_vec(st, ap + "attention_connection.writer.write_logit", bw.attn_resid.write_logit, stream);
        load_bf16_to_f32_vec(st, ap + "attention_connection.writer.discount.retention_logit", bw.attn_resid.retention_logit, stream);

        bw.attn_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        load_bf16_tensor(st, ap + "attention_norm.weight", bw.attn_norm_w, stream);

        if (bw.spec.mixer == MixerType::GDP) {
            auto& g = bw.gdp;
            alloc_linear(trunk_arena_, g.wqkv_gate, pick_trunk_format(cfg, b, "self_attn.wqkv_gate"), cfg.gdp_qkv_gate_dim(), D);
            load_and_quantize_linear(st, {ap + "attention.wq.weight", ap + "attention.wk.weight",
                                          ap + "attention.wv.weight", ap + "attention.wo_gate.weight"},
                                     g.wqkv_gate, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            alloc_linear(trunk_arena_, g.w_decay_beta, WeightFormat::BF16, cfg.gdp_decay_beta_dim(), D);
            load_and_quantize_linear(st, {ap + "attention.w_decay.weight", ap + "attention.w_beta.weight"},
                                     g.w_decay_beta, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            g.conv1d_w = trunk_arena_.alloc_t<__nv_bfloat16>((size_t)cfg.gdp_conv_dim() * cfg.gdp_conv_kernel);
            {
                const auto& tq = st.require(ap + "attention.q_conv1d.weight");
                const auto& tk = st.require(ap + "attention.k_conv1d.weight");
                const auto& tv = st.require(ap + "attention.v_conv1d.weight");
                uint8_t* dst = reinterpret_cast<uint8_t*>(g.conv1d_w);
                TV_CUDA_CHECK(cudaMemcpyAsync(dst, st.data_ptr(tq), tq.nbytes, cudaMemcpyHostToDevice, stream));
                TV_CUDA_CHECK(cudaMemcpyAsync(dst + tq.nbytes, st.data_ptr(tk), tk.nbytes, cudaMemcpyHostToDevice, stream));
                TV_CUDA_CHECK(cudaMemcpyAsync(dst + tq.nbytes + tk.nbytes, st.data_ptr(tv), tv.nbytes, cudaMemcpyHostToDevice, stream));
            }

            g.neg_exp_A_log = trunk_arena_.alloc_t<float>(cfg.gdp_n_v_heads);
            g.dt_bias = trunk_arena_.alloc_t<float>(cfg.gdp_n_v_heads);
            load_bf16_to_f32_vec(st, ap + "attention.decay.A_log", g.neg_exp_A_log, stream, /*neg_exp=*/true);
            load_bf16_to_f32_vec(st, ap + "attention.decay.dt_bias", g.dt_bias, stream);

            g.o_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.gdp_gate_dim());
            load_bf16_tensor(st, ap + "attention.o_norm.weight", g.o_norm_w, stream);

            alloc_linear(trunk_arena_, g.o_proj, pick_trunk_format(cfg, b, "self_attn.o_proj"), D, cfg.gdp_gate_dim());
            load_and_quantize_linear(st, {ap + "attention.wo.weight"},
                                     g.o_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            trunk_active_bytes += g.wqkv_gate.weight_bytes() + g.w_decay_beta.weight_bytes() + g.o_proj.weight_bytes();
        } else {
            auto& d = bw.dsa;
            int qkv_out = cfg.dsa_n_heads * cfg.dsa_head_dim + 2 * cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
            int o_in = cfg.dsa_n_heads * cfg.dsa_head_dim;
            alloc_linear(trunk_arena_, d.qkv_proj, pick_trunk_format(cfg, b, "self_attn.qkv_proj"), qkv_out, D);
            load_and_quantize_linear(st, {ap + "attention.wq.weight", ap + "attention.wk.weight", ap + "attention.wv.weight"},
                                     d.qkv_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            alloc_linear(trunk_arena_, d.o_proj, pick_trunk_format(cfg, b, "self_attn.o_proj"), D, o_in);
            load_and_quantize_linear(st, {ap + "attention.wo.weight"},
                                     d.o_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            auto& ix = d.indexer;
            ix.q_input_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
            ix.q_input_norm_b = trunk_arena_.alloc_t<__nv_bfloat16>(D);
            load_bf16_tensor(st, ap + "attention.indexer.q_input_norm.weight", ix.q_input_norm_w, stream);
            load_bf16_tensor(st, ap + "attention.indexer.q_input_norm.bias", ix.q_input_norm_b, stream);

            WeightFormat ixfmt = (cfg.trunk_quant == TrunkQuantMode::BF16) ? WeightFormat::BF16 : WeightFormat::FP8_PER_ROW;
            alloc_linear(trunk_arena_, ix.wq_b, ixfmt, cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim, D);
            load_and_quantize_linear(st, {ap + "attention.indexer.wq_b.weight"},
                                     ix.wq_b, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            alloc_linear(trunk_arena_, ix.wk_weights_proj, WeightFormat::BF16, cfg.dsa_idx_head_dim + cfg.dsa_idx_n_heads, D);
            load_and_quantize_linear(st, {ap + "attention.indexer.wk.weight", ap + "attention.indexer.weights_proj.weight"},
                                     ix.wk_weights_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

            ix.k_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.dsa_idx_head_dim);
            ix.k_norm_b = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.dsa_idx_head_dim);
            load_bf16_tensor(st, ap + "attention.indexer.k_norm.weight", ix.k_norm_w, stream);
            load_bf16_tensor(st, ap + "attention.indexer.k_norm.bias", ix.k_norm_b, stream);

            trunk_active_bytes += d.qkv_proj.weight_bytes() + d.o_proj.weight_bytes() +
                                  ix.wq_b.weight_bytes() + ix.wk_weights_proj.weight_bytes();
        }

        if (bw.spec.ffn != FfnType::NONE) {
            const std::string fp = "layers." + std::to_string(bw.spec.ffn_sublayer) + ".";
            bw.ffn_resid.read_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
            bw.ffn_resid.write_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
            bw.ffn_resid.retention_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
            load_bf16_to_f32_vec(st, fp + "ffn_connection.reader.read_logit", bw.ffn_resid.read_logit, stream);
            load_bf16_to_f32_vec(st, fp + "ffn_connection.writer.write_logit", bw.ffn_resid.write_logit, stream);
            load_bf16_to_f32_vec(st, fp + "ffn_connection.writer.discount.retention_logit", bw.ffn_resid.retention_logit, stream);

            bw.ffn_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
            load_bf16_tensor(st, fp + "ffn_norm.weight", bw.ffn_norm_w, stream);

            if (bw.spec.ffn == FfnType::DENSE) {
                alloc_linear(trunk_arena_, bw.dense.w1, pick_trunk_format(cfg, b, "mlp.w1"), cfg.hidden_dim, D);
                load_and_quantize_linear(st, {fp + "ffn.ffn.w1.weight"},
                                         bw.dense.w1, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                alloc_linear(trunk_arena_, bw.dense.w2, pick_trunk_format(cfg, b, "mlp.w2"), D, cfg.hidden_dim);
                load_and_quantize_linear(st, {fp + "ffn.ffn.w2.weight"},
                                         bw.dense.w2, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                trunk_active_bytes += bw.dense.w1.weight_bytes() + bw.dense.w2.weight_bytes();
            } else {
                auto& m = bw.moe;
                m.shortcut_read_logit = trunk_arena_.alloc_t<float>(cfg.num_residual_streams);
                load_bf16_to_f32_vec(st, fp + "shortcut_moe_reader.read_logit", m.shortcut_read_logit, stream);

                m.shortcut_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
                load_bf16_tensor(st, fp + "shortcut_moe_pre_norm.weight", m.shortcut_norm_w, stream);

                alloc_linear(trunk_arena_, m.gate, WeightFormat::BF16, cfg.moe_num_experts, D);
                load_and_quantize_linear(st, {fp + "gate.weight"}, m.gate, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                m.router_biases = trunk_arena_.alloc_t<float>(cfg.moe_num_experts);
                load_bf16_to_f32_vec(st, fp + "router_biases", m.router_biases, stream);

                alloc_linear(trunk_arena_, m.routed_down_proj, pick_trunk_format(cfg, b, "mlp.routed_expert_down_proj"), cfg.moe_latent_dim, D);
                load_and_quantize_linear(st, {fp + "routed_expert_down_proj.weight"}, m.routed_down_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                m.routed_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.moe_latent_dim);
                load_bf16_tensor(st, fp + "routed_expert_norm.weight", m.routed_norm_w, stream);

                alloc_linear(trunk_arena_, m.routed_up_proj, pick_trunk_format(cfg, b, "mlp.routed_expert_up_proj"), D, cfg.moe_latent_dim);
                load_and_quantize_linear(st, {fp + "routed_expert_up_proj.weight"}, m.routed_up_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                alloc_linear(trunk_arena_, m.shared_w1, pick_trunk_format(cfg, b, "mlp.shared_experts.w1"), cfg.moe_expert_hidden, D);
                load_and_quantize_linear(st, {fp + "shared_experts.w1.weight"}, m.shared_w1, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                alloc_linear(trunk_arena_, m.shared_w2, pick_trunk_format(cfg, b, "mlp.shared_experts.w2"), D, cfg.moe_expert_hidden);
                load_and_quantize_linear(st, {fp + "shared_experts.w2.weight"}, m.shared_w2, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

                queue_experts(fp, m.experts);

                trunk_active_bytes += m.gate.weight_bytes() + m.routed_down_proj.weight_bytes() +
                                      m.routed_up_proj.weight_bytes() + m.shared_w1.weight_bytes() +
                                      m.shared_w2.weight_bytes() +
                                      (size_t)cfg.moe_top_k * (w1_codes_per_e + w1_scales_per_e + w2_codes_per_e + w2_scales_per_e);
            }
        }
    }

    // 4. Load MTP weights if enabled
    if (load_mtp) {
        mtp.loaded = true;
        WeightFormat mfmt = pick_mtp_format(cfg);
        const std::string mp = "mtp_layers.0.";

        mtp.norm_e_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        mtp.norm_h_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        mtp.attn_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        mtp.ffn_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        mtp.final_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        load_bf16_tensor(st, "mtp_norm_e.weight", mtp.norm_e_w, stream);
        load_bf16_tensor(st, "mtp_norm_h.weight", mtp.norm_h_w, stream);
        load_bf16_tensor(st, mp + "attention_norm.weight", mtp.attn_norm_w, stream);
        load_bf16_tensor(st, mp + "ffn_norm.weight", mtp.ffn_norm_w, stream);
        load_bf16_tensor(st, "mtp_norm.weight", mtp.final_norm_w, stream);

        alloc_linear(trunk_arena_, mtp.mtp_linear, mfmt, D, 2 * D);
        load_and_quantize_linear(st, {"mtp_linear.weight"}, mtp.mtp_linear, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        int qkv_out = cfg.dsa_n_heads * cfg.dsa_head_dim + 2 * cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
        int o_in = cfg.dsa_n_heads * cfg.dsa_head_dim;
        alloc_linear(trunk_arena_, mtp.dsa.qkv_proj, mfmt, qkv_out, D);
        load_and_quantize_linear(st, {mp + "attention.wq.weight", mp + "attention.wk.weight", mp + "attention.wv.weight"},
                                 mtp.dsa.qkv_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        alloc_linear(trunk_arena_, mtp.dsa.o_proj, mfmt, D, o_in);
        load_and_quantize_linear(st, {mp + "attention.wo.weight"},
                                 mtp.dsa.o_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        auto& ix = mtp.dsa.indexer;
        ix.q_input_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        ix.q_input_norm_b = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        load_bf16_tensor(st, mp + "attention.indexer.q_input_norm.weight", ix.q_input_norm_w, stream);
        load_bf16_tensor(st, mp + "attention.indexer.q_input_norm.bias", ix.q_input_norm_b, stream);

        alloc_linear(trunk_arena_, ix.wq_b, mfmt, cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim, D);
        load_and_quantize_linear(st, {mp + "attention.indexer.wq_b.weight"},
                                 ix.wq_b, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        alloc_linear(trunk_arena_, ix.wk_weights_proj, WeightFormat::BF16, cfg.dsa_idx_head_dim + cfg.dsa_idx_n_heads, D);
        load_and_quantize_linear(st, {mp + "attention.indexer.wk.weight", mp + "attention.indexer.weights_proj.weight"},
                                 ix.wk_weights_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        ix.k_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.dsa_idx_head_dim);
        ix.k_norm_b = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.dsa_idx_head_dim);
        load_bf16_tensor(st, mp + "attention.indexer.k_norm.weight", ix.k_norm_w, stream);
        load_bf16_tensor(st, mp + "attention.indexer.k_norm.bias", ix.k_norm_b, stream);

        auto& m = mtp.moe;
        m.shortcut_read_logit = nullptr;
        m.shortcut_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(D);
        load_bf16_tensor(st, mp + "shortcut_moe_pre_norm.weight", m.shortcut_norm_w, stream);

        alloc_linear(trunk_arena_, m.gate, WeightFormat::BF16, cfg.moe_num_experts, D);
        load_and_quantize_linear(st, {mp + "gate.weight"}, m.gate, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        m.router_biases = trunk_arena_.alloc_t<float>(cfg.moe_num_experts);
        load_bf16_to_f32_vec(st, mp + "router_biases", m.router_biases, stream);

        alloc_linear(trunk_arena_, m.routed_down_proj, mfmt, cfg.moe_latent_dim, D);
        load_and_quantize_linear(st, {mp + "routed_expert_down_proj.weight"}, m.routed_down_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        m.routed_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(cfg.moe_latent_dim);
        load_bf16_tensor(st, mp + "routed_expert_norm.weight", m.routed_norm_w, stream);

        alloc_linear(trunk_arena_, m.routed_up_proj, mfmt, D, cfg.moe_latent_dim);
        load_and_quantize_linear(st, {mp + "routed_expert_up_proj.weight"}, m.routed_up_proj, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        alloc_linear(trunk_arena_, m.shared_w1, mfmt, cfg.moe_expert_hidden, D);
        load_and_quantize_linear(st, {mp + "shared_experts.w1.weight"}, m.shared_w1, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        alloc_linear(trunk_arena_, m.shared_w2, mfmt, D, cfg.moe_expert_hidden);
        load_and_quantize_linear(st, {mp + "shared_experts.w2.weight"}, m.shared_w2, gpu_stage.as<__nv_bfloat16>(), stage_bytes, d_amax.as<float>(), stream);

        queue_experts(mp, m.experts);
    }

    // Load 30-layer Pixtral Vision Encoder + PatchMerger + Adapter (3.11 GiB BF16) if enabled
    if (load_vision) {
        const size_t vD = cfg.vision_hidden_size;
        const size_t vI = cfg.vision_intermediate_size;
        const size_t pdim = 3ULL * cfg.vision_patch_size * cfg.vision_patch_size;
        vision.loaded = true;
        vision.patch_conv = trunk_arena_.alloc_t<__nv_bfloat16>(vD * pdim);
        load_bf16_tensor(st, "vision_encoder.patch_conv.weight", vision.patch_conv, stream);
        vision.ln_pre_w = trunk_arena_.alloc_t<__nv_bfloat16>(vD);
        load_bf16_tensor(st, "vision_encoder.ln_pre.weight", vision.ln_pre_w, stream);

        vision.layers.resize(cfg.vision_num_layers);
        for (int l = 0; l < cfg.vision_num_layers; ++l) {
            auto& vl = vision.layers[l];
            std::string lp = "vision_encoder.transformer.layers." + std::to_string(l);
            vl.attn_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(vD);
            vl.wq = trunk_arena_.alloc_t<__nv_bfloat16>(vD * vD);
            vl.wk = trunk_arena_.alloc_t<__nv_bfloat16>(vD * vD);
            vl.wv = trunk_arena_.alloc_t<__nv_bfloat16>(vD * vD);
            vl.wo = trunk_arena_.alloc_t<__nv_bfloat16>(vD * vD);
            vl.ffn_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(vD);
            vl.w1 = trunk_arena_.alloc_t<__nv_bfloat16>(vI * vD);
            vl.w3 = trunk_arena_.alloc_t<__nv_bfloat16>(vI * vD);
            vl.w2 = trunk_arena_.alloc_t<__nv_bfloat16>(vD * vI);
            load_bf16_tensor(st, lp + ".attention_norm.weight", vl.attn_norm_w, stream);
            load_bf16_tensor(st, lp + ".attention.wq.weight", vl.wq, stream);
            load_bf16_tensor(st, lp + ".attention.wk.weight", vl.wk, stream);
            load_bf16_tensor(st, lp + ".attention.wv.weight", vl.wv, stream);
            load_bf16_tensor(st, lp + ".attention.wo.weight", vl.wo, stream);
            load_bf16_tensor(st, lp + ".ffn_norm.weight", vl.ffn_norm_w, stream);
            load_bf16_tensor(st, lp + ".feed_forward.w1.weight", vl.w1, stream);
            load_bf16_tensor(st, lp + ".feed_forward.w3.weight", vl.w3, stream);
            load_bf16_tensor(st, lp + ".feed_forward.w2.weight", vl.w2, stream);
        }

        vision.pre_mm_norm_w = trunk_arena_.alloc_t<__nv_bfloat16>(vD);
        load_bf16_tensor(st, "pre_mm_projector_norm.weight", vision.pre_mm_norm_w, stream);
        vision.patch_merger_w = trunk_arena_.alloc_t<__nv_bfloat16>(vD * vD * 4);
        load_bf16_tensor(st, "patch_merger.merging_layer.weight", vision.patch_merger_w, stream);
        vision.adapter_w_in = trunk_arena_.alloc_t<__nv_bfloat16>((size_t)D * vD);
        load_bf16_tensor(st, "vision_language_adapter.w_in.weight", vision.adapter_w_in, stream);
        vision.adapter_w_out = trunk_arena_.alloc_t<__nv_bfloat16>((size_t)D * D);
        load_bf16_tensor(st, "vision_language_adapter.w_out.weight", vision.adapter_w_out, stream);
    }

    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
    TV_CUDA_CHECK(cudaStreamDestroy(stream));
    gpu_stage.free();
    d_amax.free();

    // 5. Stream ALL NVFP4 expert slabs in strict sequential shard/offset order using parallel workers!
    std::sort(expert_jobs.begin(), expert_jobs.end(), [](const CopyJob& a, const CopyJob& b) {
        if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
        return a.src_offset < b.src_offset;
    });

    // Partition by shard so we can madvise(MADV_DONTNEED) each finished shard immediately!
    const int n_threads = 8;
    const size_t n_shards = st.num_shards();
    size_t cursor = 0;
    for (size_t s = 0; s < n_shards; ++s) {
        size_t end = cursor;
        while (end < expert_jobs.size() && expert_jobs[end].shard_idx == (int)s) ++end;
        if (end > cursor) {
            std::atomic<size_t> next_idx{cursor};
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (int t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    TV_CUDA_CHECK(cudaSetDevice(0));
                    cudaStream_t wstream;
                    TV_CUDA_CHECK(cudaStreamCreateWithFlags(&wstream, cudaStreamNonBlocking));
                    // Double-buffered 8 MB pinned staging per thread: packs many expert tensors per sync!
                    constexpr size_t kBounce = 8ULL * 1024 * 1024;
                    uint8_t* h_buf[2] = {nullptr, nullptr};
                    cudaEvent_t ev[2];
                    for (int b = 0; b < 2; ++b) {
                        TV_CUDA_CHECK(cudaHostAlloc(&h_buf[b], kBounce, cudaHostAllocDefault));
                        TV_CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
                        TV_CUDA_CHECK(cudaEventRecord(ev[b], wstream));
                    }
                    int cur = 0;
                    size_t used = 0;
                    auto flush_buf = [&]() {
                        if (used > 0) {
                            TV_CUDA_CHECK(cudaEventRecord(ev[cur], wstream));
                            cur ^= 1;
                            TV_CUDA_CHECK(cudaEventSynchronize(ev[cur]));
                            used = 0;
                        }
                    };
                    while (true) {
                        size_t idx = next_idx.fetch_add(32, std::memory_order_relaxed);
                        if (idx >= end) break;
                        size_t stop = std::min(idx + 32, end);
                        for (size_t j = idx; j < stop; ++j) {
                            const auto& job = expert_jobs[j];
                            if (job.nbytes <= kBounce) {
                                if (used + job.nbytes > kBounce) flush_buf();
                                std::memcpy(h_buf[cur] + used, job.src_ptr, job.nbytes);
                                TV_CUDA_CHECK(cudaMemcpyAsync(job.dst_gpu, h_buf[cur] + used, job.nbytes,
                                                              cudaMemcpyHostToDevice, wstream));
                                used += align_up(job.nbytes, 16);
                            } else {
                                TV_CUDA_CHECK(cudaMemcpyAsync(job.dst_gpu, job.src_ptr, job.nbytes,
                                                              cudaMemcpyHostToDevice, wstream));
                            }
                        }
                    }
                    flush_buf();
                    TV_CUDA_CHECK(cudaStreamSynchronize(wstream));
                    for (int b = 0; b < 2; ++b) {
                        TV_CUDA_CHECK(cudaEventDestroy(ev[b]));
                        TV_CUDA_CHECK(cudaFreeHost(h_buf[b]));
                    }
                    TV_CUDA_CHECK(cudaStreamDestroy(wstream));
                });
            }
            for (auto& th : workers) th.join();
        }
        // Immediately drop OS page cache for this shard to keep unified memory low!
        st.advise_dontneed((int)s);
        cursor = end;
    }

    st.close();
    active_bytes_per_tok_ = trunk_active_bytes;

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    fprintf(stderr,
            "[TITANVERSE] Loaded Mistral 5 Nano in %.2fs | GPU weights: %.2f GiB (trunk %.2f GiB + experts %.2f GiB) | Active/tok: %.2f GB (ceiling @273GB/s: %.1f tok/s)\n",
            secs,
            total_gpu_bytes() / (1024.0 * 1024.0 * 1024.0),
            trunk_arena_.used() / (1024.0 * 1024.0 * 1024.0),
            expert_arena_.used() / (1024.0 * 1024.0 * 1024.0),
            active_bytes_per_tok_ / 1e9,
            273.0 / (active_bytes_per_tok_ / 1e9));
    return true;
}

}  // namespace titanverse
