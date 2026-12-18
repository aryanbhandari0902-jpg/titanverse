#include "titanverse/kv_cache.hpp"

#include <algorithm>
#include <cstdio>

namespace titanverse {

void SequenceCache::init(const ModelConfig& cfg) {
    num_gdp_ = cfg.num_gdp_layers;
    num_dsa_ = cfg.num_dsa_layers;
    max_ctx_ = cfg.max_context;
    gdp_conv_elems_ = (size_t)cfg.gdp_conv_dim() * (cfg.gdp_conv_kernel - 1);  // 16896 * 3
    gdp_ssm_elems_ = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;  // 24*64*128

    gdp_conv_.alloc((size_t)num_gdp_ * gdp_conv_elems_ * sizeof(__nv_bfloat16));
    gdp_ssm_.alloc((size_t)num_gdp_ * gdp_ssm_elems_ * sizeof(float));

    snap_width_ = (cfg.mtp_depth > 0) ? (1 + cfg.mtp_depth) : 0;
    if (snap_width_ > 0) {
        gdp_conv_snap_.alloc((size_t)num_gdp_ * snap_width_ * gdp_conv_elems_ * sizeof(__nv_bfloat16));
        gdp_ssm_snap_.alloc((size_t)num_gdp_ * snap_width_ * gdp_ssm_elems_ * sizeof(float));
    }

    dsa_kv_fp8_.alloc((size_t)num_dsa_ * max_ctx_ * 512);
    dsa_kv_scale_.alloc((size_t)num_dsa_ * max_ctx_ * 4 * sizeof(float));
    dsa_idx_k_fp8_.alloc((size_t)num_dsa_ * max_ctx_ * 128);
    dsa_idx_k_scale_.alloc((size_t)num_dsa_ * max_ctx_ * sizeof(float));

    if (cfg.mtp_depth > 0) {
        mtp_kv_bf16_.alloc((size_t)max_ctx_ * 512 * sizeof(__nv_bfloat16));
        mtp_idx_k_fp8_.alloc((size_t)max_ctx_ * 128);
        mtp_idx_k_scale_.alloc((size_t)max_ctx_ * sizeof(float));
    }

    reset(nullptr);
}

void SequenceCache::reset(cudaStream_t stream) {
    gdp_conv_.zero(stream);
    gdp_ssm_.zero(stream);
    cur_pos_ = 0;
    mtp_pos_ = 0;
}

void SequenceCache::rollback_gdp_to_snapshot(int snap_idx, cudaStream_t stream) {
    if (snap_idx < 0 || snap_idx >= snap_width_) return;
    const size_t conv_bytes = gdp_conv_elems_ * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = gdp_ssm_elems_ * sizeof(float);
    for (int l = 0; l < num_gdp_; ++l) {
        TV_CUDA_CHECK(cudaMemcpyAsync(
            gdp_conv_state(l),
            gdp_conv_snapshots(l) + (size_t)snap_idx * gdp_conv_elems_,
            conv_bytes, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpyAsync(
            gdp_ssm_state(l),
            gdp_ssm_snapshots(l) + (size_t)snap_idx * gdp_ssm_elems_,
            ssm_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void SequenceCache::save_kv_snapshot(KvSnapshot& snap, int kv_len, int mtp_len, cudaStream_t stream) const {
    kv_len = std::max(0, std::min(kv_len, max_ctx_));
    mtp_len = std::max(0, std::min(mtp_len, max_ctx_));
    snap.kv_len = kv_len;
    snap.mtp_len = mtp_len;

    if (kv_len > 0) {
        snap.dsa_kv_fp8.alloc((size_t)num_dsa_ * kv_len * 512);
        snap.dsa_kv_scale.alloc((size_t)num_dsa_ * kv_len * 4 * sizeof(float));
        snap.dsa_idx_k_fp8.alloc((size_t)num_dsa_ * kv_len * 128);
        snap.dsa_idx_k_scale.alloc((size_t)num_dsa_ * kv_len * sizeof(float));

        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            snap.dsa_kv_fp8.ptr, (size_t)kv_len * 512,
            dsa_kv_fp8_.ptr, (size_t)max_ctx_ * 512,
            (size_t)kv_len * 512, num_dsa_, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            snap.dsa_kv_scale.ptr, (size_t)kv_len * 4 * sizeof(float),
            dsa_kv_scale_.ptr, (size_t)max_ctx_ * 4 * sizeof(float),
            (size_t)kv_len * 4 * sizeof(float), num_dsa_, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            snap.dsa_idx_k_fp8.ptr, (size_t)kv_len * 128,
            dsa_idx_k_fp8_.ptr, (size_t)max_ctx_ * 128,
            (size_t)kv_len * 128, num_dsa_, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            snap.dsa_idx_k_scale.ptr, (size_t)kv_len * sizeof(float),
            dsa_idx_k_scale_.ptr, (size_t)max_ctx_ * sizeof(float),
            (size_t)kv_len * sizeof(float), num_dsa_, cudaMemcpyDeviceToDevice, stream));
    }

    if (mtp_len > 0 && mtp_kv_bf16_.ptr != nullptr) {
        snap.mtp_kv_bf16.alloc((size_t)mtp_len * 512 * sizeof(__nv_bfloat16));
        snap.mtp_idx_k_fp8.alloc((size_t)mtp_len * 128);
        snap.mtp_idx_k_scale.alloc((size_t)mtp_len * sizeof(float));

        TV_CUDA_CHECK(cudaMemcpyAsync(
            snap.mtp_kv_bf16.ptr, mtp_kv_bf16_.ptr, snap.mtp_kv_bf16.bytes, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpyAsync(
            snap.mtp_idx_k_fp8.ptr, mtp_idx_k_fp8_.ptr, snap.mtp_idx_k_fp8.bytes, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpyAsync(
            snap.mtp_idx_k_scale.ptr, mtp_idx_k_scale_.ptr, snap.mtp_idx_k_scale.bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void SequenceCache::restore_kv_snapshot(const KvSnapshot& snap, cudaStream_t stream) {
    const int kv_len = std::min(snap.kv_len, max_ctx_);
    const int mtp_len = std::min(snap.mtp_len, max_ctx_);

    if (kv_len > 0 && snap.dsa_kv_fp8.ptr != nullptr) {
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            dsa_kv_fp8_.ptr, (size_t)max_ctx_ * 512,
            snap.dsa_kv_fp8.ptr, (size_t)kv_len * 512,
            (size_t)kv_len * 512, num_dsa_, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            dsa_kv_scale_.ptr, (size_t)max_ctx_ * 4 * sizeof(float),
            snap.dsa_kv_scale.ptr, (size_t)kv_len * 4 * sizeof(float),
            (size_t)kv_len * 4 * sizeof(float), num_dsa_, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            dsa_idx_k_fp8_.ptr, (size_t)max_ctx_ * 128,
            snap.dsa_idx_k_fp8.ptr, (size_t)kv_len * 128,
            (size_t)kv_len * 128, num_dsa_, cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpy2DAsync(
            dsa_idx_k_scale_.ptr, (size_t)max_ctx_ * sizeof(float),
            snap.dsa_idx_k_scale.ptr, (size_t)kv_len * sizeof(float),
            (size_t)kv_len * sizeof(float), num_dsa_, cudaMemcpyDeviceToDevice, stream));
    }

    if (mtp_len > 0 && snap.mtp_kv_bf16.ptr != nullptr && mtp_kv_bf16_.ptr != nullptr) {
        TV_CUDA_CHECK(cudaMemcpyAsync(
            mtp_kv_bf16_.ptr, snap.mtp_kv_bf16.ptr, (size_t)mtp_len * 512 * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpyAsync(
            mtp_idx_k_fp8_.ptr, snap.mtp_idx_k_fp8.ptr, (size_t)mtp_len * 128,
            cudaMemcpyDeviceToDevice, stream));
        TV_CUDA_CHECK(cudaMemcpyAsync(
            mtp_idx_k_scale_.ptr, snap.mtp_idx_k_scale.ptr, (size_t)mtp_len * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }
}

void SequenceCache::save_gdp_state(void* dst_conv, void* dst_ssm, cudaStream_t stream) const {
    TV_CUDA_CHECK(cudaMemcpyAsync(dst_conv, gdp_conv_.ptr, gdp_conv_.bytes, cudaMemcpyDeviceToDevice, stream));
    TV_CUDA_CHECK(cudaMemcpyAsync(dst_ssm, gdp_ssm_.ptr, gdp_ssm_.bytes, cudaMemcpyDeviceToDevice, stream));
}

void SequenceCache::restore_gdp_state(const void* src_conv, const void* src_ssm, cudaStream_t stream) {
    TV_CUDA_CHECK(cudaMemcpyAsync(gdp_conv_.ptr, src_conv, gdp_conv_.bytes, cudaMemcpyDeviceToDevice, stream));
    TV_CUDA_CHECK(cudaMemcpyAsync(gdp_ssm_.ptr, src_ssm, gdp_ssm_.bytes, cudaMemcpyDeviceToDevice, stream));
}

size_t SequenceCache::total_bytes() const {
    return gdp_conv_.bytes + gdp_ssm_.bytes + gdp_conv_snap_.bytes + gdp_ssm_snap_.bytes +
           dsa_kv_fp8_.bytes + dsa_kv_scale_.bytes + dsa_idx_k_fp8_.bytes + dsa_idx_k_scale_.bytes +
           mtp_kv_bf16_.bytes + mtp_idx_k_fp8_.bytes + mtp_idx_k_scale_.bytes;
}

}  // namespace titanverse
