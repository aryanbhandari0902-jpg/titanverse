#pragma once

#include "titanverse/config.hpp"
#include "titanverse/cuda_utils.hpp"

#include <cstdint>
#include <vector>

namespace titanverse {

// Per-sequence recurrent & KV cache state for Mistral 5 Nano:
// - 32 GDP layers: conv_state [16896, 3] BF16 + ssm_state [24, 64, 128] FP32
// - Optional MTP rollback snapshots for GDP (when mtp_depth > 0)
// - 8 DSA layers: FP8 KV cache [max_ctx, 512] + [max_ctx, 4] scales + Indexer FP8 K [max_ctx, 128] + [max_ctx] scales
// - 1 MTP DSA layer: BF16 KV cache [max_ctx, 512] + Indexer FP8 K [max_ctx, 128] + [max_ctx] scales
class SequenceCache {
public:
    SequenceCache() = default;
    ~SequenceCache() = default;

    void init(const ModelConfig& cfg);
    void reset(cudaStream_t stream = nullptr);

    // GDP accessors (layer_idx in 0..31)
    __nv_bfloat16* gdp_conv_state(int gdp_idx) const {
        return gdp_conv_.as<__nv_bfloat16>() + (size_t)gdp_idx * gdp_conv_elems_;
    }
    float* gdp_ssm_state(int gdp_idx) const {
        return gdp_ssm_.as<float>() + (size_t)gdp_idx * gdp_ssm_elems_;
    }
    __nv_bfloat16* gdp_conv_snapshots(int gdp_idx) const {
        if (!gdp_conv_snap_.ptr) return nullptr;
        return gdp_conv_snap_.as<__nv_bfloat16>() + (size_t)gdp_idx * snap_width_ * gdp_conv_elems_;
    }
    float* gdp_ssm_snapshots(int gdp_idx) const {
        if (!gdp_ssm_snap_.ptr) return nullptr;
        return gdp_ssm_snap_.as<float>() + (size_t)gdp_idx * snap_width_ * gdp_ssm_elems_;
    }

    // Roll back all 32 GDP conv & ssm states to snapshot index `snap_idx` (0 .. snap_width_-1)
    // Called after MTP verify only when accepted < verify_width!
    void rollback_gdp_to_snapshot(int snap_idx, cudaStream_t stream);

    // Hybrid Prefix Cache support: fast D2D snapshot/restore of all 32 GDP conv+ssm states (~28.4 MB -> 0.10 ms!)
    size_t gdp_conv_total_bytes() const { return gdp_conv_.bytes; }
    size_t gdp_ssm_total_bytes() const { return gdp_ssm_.bytes; }
    struct KvSnapshot {
        int kv_len = 0;
        int mtp_len = 0;
        GpuBuf dsa_kv_fp8;
        GpuBuf dsa_kv_scale;
        GpuBuf dsa_idx_k_fp8;
        GpuBuf dsa_idx_k_scale;
        GpuBuf mtp_kv_bf16;
        GpuBuf mtp_idx_k_fp8;
        GpuBuf mtp_idx_k_scale;

        size_t total_bytes() const {
            return dsa_kv_fp8.bytes + dsa_kv_scale.bytes +
                   dsa_idx_k_fp8.bytes + dsa_idx_k_scale.bytes +
                   mtp_kv_bf16.bytes + mtp_idx_k_fp8.bytes + mtp_idx_k_scale.bytes;
        }
    };

    void save_kv_snapshot(KvSnapshot& snap, int kv_len, int mtp_len, cudaStream_t stream) const;
    void restore_kv_snapshot(const KvSnapshot& snap, cudaStream_t stream);

    void save_gdp_state(void* dst_conv, void* dst_ssm, cudaStream_t stream) const;
    void restore_gdp_state(const void* src_conv, const void* src_ssm, cudaStream_t stream);

    // DSA accessors (dsa_idx in 0..7)
    uint8_t* dsa_kv_fp8(int dsa_idx) const {
        return dsa_kv_fp8_.as<uint8_t>() + (size_t)dsa_idx * max_ctx_ * 512;
    }
    float* dsa_kv_scale(int dsa_idx) const {
        return dsa_kv_scale_.as<float>() + (size_t)dsa_idx * max_ctx_ * 4;
    }
    uint8_t* dsa_idx_k_fp8(int dsa_idx) const {
        return dsa_idx_k_fp8_.as<uint8_t>() + (size_t)dsa_idx * max_ctx_ * 128;
    }
    float* dsa_idx_k_scale(int dsa_idx) const {
        return dsa_idx_k_scale_.as<float>() + (size_t)dsa_idx * max_ctx_;
    }

    // MTP DSA accessors
    __nv_bfloat16* mtp_kv_bf16() const { return mtp_kv_bf16_.as<__nv_bfloat16>(); }
    uint8_t* mtp_idx_k_fp8() const { return mtp_idx_k_fp8_.as<uint8_t>(); }
    float* mtp_idx_k_scale() const { return mtp_idx_k_scale_.as<float>(); }

    int max_ctx() const { return max_ctx_; }
    int cur_pos() const { return cur_pos_; }
    int mtp_pos() const { return mtp_pos_; }
    void set_pos(int p) { cur_pos_ = p; }
    void set_mtp_pos(int p) { mtp_pos_ = p; }
    size_t total_bytes() const;

private:
    int num_gdp_ = 32;
    int num_dsa_ = 8;
    int max_ctx_ = 0;
    int snap_width_ = 0;
    size_t gdp_conv_elems_ = 0;  // 16896 * 3
    size_t gdp_ssm_elems_ = 0;   // 24 * 64 * 128

    int cur_pos_ = 0;
    int mtp_pos_ = 0;

    GpuBuf gdp_conv_;
    GpuBuf gdp_ssm_;
    GpuBuf gdp_conv_snap_;
    GpuBuf gdp_ssm_snap_;

    GpuBuf dsa_kv_fp8_;
    GpuBuf dsa_kv_scale_;
    GpuBuf dsa_idx_k_fp8_;
    GpuBuf dsa_idx_k_scale_;

    GpuBuf mtp_kv_bf16_;
    GpuBuf mtp_idx_k_fp8_;
    GpuBuf mtp_idx_k_scale_;
};

}  // namespace titanverse
