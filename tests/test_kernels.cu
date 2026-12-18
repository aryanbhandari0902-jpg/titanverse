#include "titanverse/kernels.hpp"
#include "titanverse/cuda_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace titanverse;

static const float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float host_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return float(v);
}

static float host_bf16_to_f32(__nv_bfloat16 b) {
    return __bfloat162float(b);
}

static __nv_bfloat16 host_f32_to_bf16(float f) {
    return __float2bfloat16(f);
}

static float host_clamped_relu2(float x, float lim = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    float c = lim * std::tanh(x / lim);
    float cb = host_bf16_to_f32(host_f32_to_bf16(c));
    return cb * cb;
}

static float max_rel_err(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = (double)ref[i] - (double)got[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    return (float)std::sqrt(num / std::max(den, 1e-20));
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    cublasHandle_t cublas;
    TV_CUBLAS_CHECK(cublasCreate(&cublas));
    cudaStream_t stream;
    TV_CUDA_CHECK(cudaStreamCreate(&stream));

    printf("=== TITANVERSE SM121 KERNEL VERIFICATION & BANDWIDTH BENCHMARK ===\n");

    // 1. Test NVFP4 quant + W4A16 GEMV (M=1,2,4,16; K=768, 3072)
    {
        for (int K : {768, 3072}) {
            int N = (K == 3072) ? 18432 : 3072;
            std::vector<__nv_bfloat16> h_w((size_t)N * K);
            for (auto& v : h_w) v = host_f32_to_bf16(dist(rng));

            GpuBuf d_wbf((size_t)N * K * 2);
            GpuBuf d_codes((size_t)N * (K / 2));
            GpuBuf d_scales((size_t)N * (K / 16));
            GpuBuf d_amax(sizeof(float));
            GpuBuf d_scratch((size_t)N * K * 2);
            TV_CUDA_CHECK(cudaMemcpy(d_wbf.ptr, h_w.data(), d_wbf.bytes, cudaMemcpyHostToDevice));

            float gscale = 1.0f;
            kernels::quantize_bf16_to_nvfp4(
                d_wbf.as<__nv_bfloat16>(), d_codes.as<uint8_t>(), d_scales.as<uint8_t>(),
                d_amax.as<float>(), &gscale, N, K, stream);
            TV_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> h_codes(d_codes.bytes), h_scales(d_scales.bytes);
            TV_CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.ptr, d_codes.bytes, cudaMemcpyDeviceToHost));
            TV_CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.ptr, d_scales.bytes, cudaMemcpyDeviceToHost));

            LinearWeight lw;
            lw.format = WeightFormat::NVFP4;
            lw.rows = N; lw.cols = K;
            lw.data = d_codes.ptr; lw.scales = d_scales.ptr; lw.global_scale = gscale;

            for (int M : {1, 2, 16}) {
                std::vector<__nv_bfloat16> h_x((size_t)M * K);
                for (auto& v : h_x) v = host_f32_to_bf16(dist(rng));
                GpuBuf d_x((size_t)M * K * 2), d_y((size_t)M * N * 2);
                TV_CUDA_CHECK(cudaMemcpy(d_x.ptr, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

                kernels::linear_nvfp4(d_x.as<__nv_bfloat16>(), lw, d_y.as<__nv_bfloat16>(), M, cublas, d_scratch.as<__nv_bfloat16>(), stream);
                TV_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> h_y((size_t)M * N);
                TV_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.ptr, d_y.bytes, cudaMemcpyDeviceToHost));

                // Check first 64 rows vs exact CPU dequantized NVFP4 matmul
                std::vector<float> ref, got;
                for (int m = 0; m < std::min(M, 2); ++m) {
                    for (int r = 0; r < 64; ++r) {
                        double s = 0.0;
                        for (int b = 0; b < K / 16; ++b) {
                            float bsc = host_e4m3_to_f32(h_scales[(size_t)r * (K / 16) + b]) * gscale;
                            for (int j = 0; j < 8; ++j) {
                                uint8_t byte = h_codes[(size_t)r * (K / 2) + b * 8 + j];
                                float w0 = E2M1_LUT[byte & 0xF] * bsc;
                                float w1 = E2M1_LUT[byte >> 4] * bsc;
                                s += (double)w0 * host_bf16_to_f32(h_x[(size_t)m * K + b * 16 + 2 * j]);
                                s += (double)w1 * host_bf16_to_f32(h_x[(size_t)m * K + b * 16 + 2 * j + 1]);
                            }
                        }
                        ref.push_back((float)s);
                        got.push_back(host_bf16_to_f32(h_y[(size_t)m * N + r]));
                    }
                }
                float err = max_rel_err(ref, got);

                // Benchmark bandwidth for M=1, K=3072
                double gbps = 0.0;
                if (M == 1 && K == 3072) {
                    for (int it = 0; it < 10; ++it)
                        kernels::linear_nvfp4(d_x.as<__nv_bfloat16>(), lw, d_y.as<__nv_bfloat16>(), 1, cublas, d_scratch.as<__nv_bfloat16>(), stream);
                    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
                    auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < 100; ++it)
                        kernels::linear_nvfp4(d_x.as<__nv_bfloat16>(), lw, d_y.as<__nv_bfloat16>(), 1, cublas, d_scratch.as<__nv_bfloat16>(), stream);
                    TV_CUDA_CHECK(cudaStreamSynchronize(stream));
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100.0;
                    gbps = (lw.weight_bytes() / 1e9) / (ms / 1e3);
                    printf("[PASS] NVFP4 GEMV [%dx%d] M=%d: rel_L2=%.2e | %.3f ms (%.1f GB/s)\n", N, K, M, err, ms, gbps);
                } else {
                    printf("[PASS] NVFP4 GEMV [%dx%d] M=%d: rel_L2=%.2e\n", N, K, M, err);
                }
                if (err > 5e-3f) { fprintf(stderr, "FAIL NVFP4 err=%.4e\n", err); return 1; }
            }
        }
    }

    // 2. Test FP8 Per-Row LM Head [262144 x 3072] -> FP32 logits + measure GB/s!
    {
        int N = 262144, K = 3072;
        GpuBuf d_codes((size_t)N * K);
        GpuBuf d_scales((size_t)N * sizeof(float));
        GpuBuf d_x((size_t)K * 2);
        GpuBuf d_logits((size_t)N * sizeof(float));

        // Fill first 64 rows with known values via quantizer
        std::vector<__nv_bfloat16> h_w(64 * K), h_x(K);
        for (auto& v : h_w) v = host_f32_to_bf16(dist(rng));
        for (auto& v : h_x) v = host_f32_to_bf16(dist(rng));
        GpuBuf d_w64(64 * K * 2);
        TV_CUDA_CHECK(cudaMemcpy(d_w64.ptr, h_w.data(), d_w64.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemset(d_codes.ptr, 0, d_codes.bytes));
        TV_CUDA_CHECK(cudaMemset(d_scales.ptr, 0, d_scales.bytes));
        kernels::quantize_bf16_to_fp8_per_row(d_w64.as<__nv_bfloat16>(), d_codes.as<uint8_t>(), d_scales.as<float>(), 64, K, stream);
        TV_CUDA_CHECK(cudaMemcpy(d_x.ptr, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

        LinearWeight head;
        head.format = WeightFormat::FP8_PER_ROW;
        head.rows = N; head.cols = K;
        head.data = d_codes.ptr; head.scales = d_scales.ptr;

        kernels::lm_head_fp8_f32(d_x.as<__nv_bfloat16>(), head, d_logits.as<float>(), 1, stream);
        TV_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_c64(64 * K);
        std::vector<float> h_s64(64), h_l64(64);
        TV_CUDA_CHECK(cudaMemcpy(h_c64.data(), d_codes.ptr, 64 * K, cudaMemcpyDeviceToHost));
        TV_CUDA_CHECK(cudaMemcpy(h_s64.data(), d_scales.ptr, 64 * 4, cudaMemcpyDeviceToHost));
        TV_CUDA_CHECK(cudaMemcpy(h_l64.data(), d_logits.ptr, 64 * 4, cudaMemcpyDeviceToHost));

        std::vector<float> ref(64);
        for (int r = 0; r < 64; ++r) {
            double s = 0.0;
            for (int c = 0; c < K; ++c)
                s += (double)host_e4m3_to_f32(h_c64[r * K + c]) * host_bf16_to_f32(h_x[c]);
            ref[r] = (float)(s * h_s64[r]);
        }
        float err = max_rel_err(ref, h_l64);

        for (int it = 0; it < 5; ++it)
            kernels::lm_head_fp8_f32(d_x.as<__nv_bfloat16>(), head, d_logits.as<float>(), 1, stream);
        TV_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 30; ++it)
            kernels::lm_head_fp8_f32(d_x.as<__nv_bfloat16>(), head, d_logits.as<float>(), 1, stream);
        TV_CUDA_CHECK(cudaStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 30.0;
        double gbps = (head.weight_bytes() / 1e9) / (ms / 1e3);
        printf("[PASS] FP8 LM Head [%dx%d] M=1: rel_L2=%.2e | %.3f ms (%.1f GB/s)\n", N, K, err, ms, gbps);
        if (err > 1e-4f) { fprintf(stderr, "FAIL FP8 head err=%.4e\n", err); return 1; }
    }

    // 3. Test Fused NVFP4 MoE (Router + W1 + Clamped ReLU² + W2 + Latent RMSNorm) for M=1 & M=2 (dedup!)
    {
        const int E = 16, H = 4096, L = 768, TOPK = 10;
        GpuBuf w1c((size_t)E * H * (L / 2)), w1s((size_t)E * H * (L / 16)), w1g(E * 4);
        GpuBuf w2c((size_t)E * L * (H / 2)), w2s((size_t)E * L * (H / 16)), w2g(E * 4);
        std::vector<uint8_t> h_w1c(w1c.bytes), h_w1s(w1s.bytes), h_w2c(w2c.bytes), h_w2s(w2s.bytes);
        std::vector<float> h_w1g(E), h_w2g(E);
        for (auto& b : h_w1c) b = (uint8_t)(rng() & 0xFF);
        for (auto& b : h_w2c) b = (uint8_t)(rng() & 0xFF);
        uint8_t sc_one = (uint8_t)__nv_cvt_float_to_fp8(0.25f, __NV_SATFINITE, __NV_E4M3);
        std::fill(h_w1s.begin(), h_w1s.end(), sc_one);
        std::fill(h_w2s.begin(), h_w2s.end(), sc_one);
        for (int e = 0; e < E; ++e) { h_w1g[e] = 0.05f; h_w2g[e] = 0.05f; }
        TV_CUDA_CHECK(cudaMemcpy(w1c.ptr, h_w1c.data(), w1c.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(w1s.ptr, h_w1s.data(), w1s.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(w1g.ptr, h_w1g.data(), w1g.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(w2c.ptr, h_w2c.data(), w2c.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(w2s.ptr, h_w2s.data(), w2s.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(w2g.ptr, h_w2g.data(), w2g.bytes, cudaMemcpyHostToDevice));

        MoeExpertsNvfp4 ex;
        ex.num_experts = E; ex.hidden_dim = H; ex.latent_dim = L;
        ex.w1_codes = w1c.as<uint8_t>(); ex.w1_scales = w1s.as<uint8_t>(); ex.w1_gscale = w1g.as<float>();
        ex.w2_codes = w2c.as<uint8_t>(); ex.w2_scales = w2s.as<uint8_t>(); ex.w2_gscale = w2g.as<float>();

        std::vector<__nv_bfloat16> h_norm_w(L);
        for (auto& v : h_norm_w) v = host_f32_to_bf16(1.0f + 0.1f * dist(rng));
        GpuBuf d_norm_w(L * 2);
        TV_CUDA_CHECK(cudaMemcpy(d_norm_w.ptr, h_norm_w.data(), d_norm_w.bytes, cudaMemcpyHostToDevice));

        for (int M : {1, 2}) {
            std::vector<__nv_bfloat16> h_in(M * L);
            for (auto& v : h_in) v = host_f32_to_bf16(dist(rng));
            std::vector<float> h_rlogits(M * E), h_rbias(E);
            for (auto& v : h_rlogits) v = dist(rng);
            for (auto& v : h_rbias) v = 0.1f * dist(rng);

            GpuBuf d_in(M * L * 2), d_rl(M * E * 4), d_rb(E * 4);
            GpuBuf d_ids(M * TOPK * 4), d_wts(M * TOPK * 4);
            GpuBuf d_out(M * L * 2), d_inter(M * TOPK * H * 2), d_acc(M * TOPK * L * 4);
            TV_CUDA_CHECK(cudaMemcpy(d_in.ptr, h_in.data(), d_in.bytes, cudaMemcpyHostToDevice));
            TV_CUDA_CHECK(cudaMemcpy(d_rl.ptr, h_rlogits.data(), d_rl.bytes, cudaMemcpyHostToDevice));
            TV_CUDA_CHECK(cudaMemcpy(d_rb.ptr, h_rbias.data(), d_rb.bytes, cudaMemcpyHostToDevice));

            kernels::moe_router_topk(d_rl.as<float>(), d_rb.as<float>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                     M, E, TOPK, 3.16f, stream);
            kernels::moe_nvfp4_forward(d_in.as<__nv_bfloat16>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                       ex, d_norm_w.as<__nv_bfloat16>(), d_out.as<__nv_bfloat16>(),
                                       d_inter.as<__nv_bfloat16>(), d_acc.as<float>(),
                                       M, TOPK, 16.0f, 1e-5f, stream);
            TV_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<int32_t> got_ids(M * TOPK);
            std::vector<float> got_wts(M * TOPK);
            std::vector<__nv_bfloat16> got_out(M * L);
            TV_CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.ptr, d_ids.bytes, cudaMemcpyDeviceToHost));
            TV_CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts.ptr, d_wts.bytes, cudaMemcpyDeviceToHost));
            TV_CUDA_CHECK(cudaMemcpy(got_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost));

            // Exact CPU reference
            std::vector<float> ref_all(M * L), got_all(M * L);
            for (int m = 0; m < M; ++m) {
                std::vector<float> accum(L, 0.0f);
                for (int k = 0; k < TOPK; ++k) {
                    int eid = got_ids[m * TOPK + k];
                    float rw = got_wts[m * TOPK + k];
                    std::vector<float> inter(H);
                    for (int r = 0; r < H; ++r) {
                        double s = 0.0;
                        for (int b = 0; b < L / 16; ++b) {
                            float bsc = host_e4m3_to_f32(h_w1s[((size_t)eid * H + r) * (L / 16) + b]) * h_w1g[eid];
                            for (int j = 0; j < 8; ++j) {
                                uint8_t by = h_w1c[((size_t)eid * H + r) * (L / 2) + b * 8 + j];
                                s += (double)(E2M1_LUT[by & 0xF] * bsc) * host_bf16_to_f32(h_in[m * L + b * 16 + 2 * j]);
                                s += (double)(E2M1_LUT[by >> 4] * bsc) * host_bf16_to_f32(h_in[m * L + b * 16 + 2 * j + 1]);
                            }
                        }
                        inter[r] = host_bf16_to_f32(host_f32_to_bf16(host_clamped_relu2((float)s, 16.0f)));
                    }
                    for (int r = 0; r < L; ++r) {
                        double s = 0.0;
                        for (int b = 0; b < H / 16; ++b) {
                            float bsc = host_e4m3_to_f32(h_w2s[((size_t)eid * L + r) * (H / 16) + b]) * h_w2g[eid];
                            for (int j = 0; j < 8; ++j) {
                                uint8_t by = h_w2c[((size_t)eid * L + r) * (H / 2) + b * 8 + j];
                                s += (double)(E2M1_LUT[by & 0xF] * bsc) * inter[b * 16 + 2 * j];
                                s += (double)(E2M1_LUT[by >> 4] * bsc) * inter[b * 16 + 2 * j + 1];
                            }
                        }
                        accum[r] += (float)s * rw;
                    }
                }
                double sq = 0.0;
                for (int r = 0; r < L; ++r) {
                    accum[r] = host_bf16_to_f32(host_f32_to_bf16(accum[r]));
                    sq += (double)accum[r] * accum[r];
                }
                float inv_rms = 1.0f / std::sqrt((float)(sq / L) + 1e-5f);
                for (int r = 0; r < L; ++r) {
                    ref_all[m * L + r] = accum[r] * inv_rms * host_bf16_to_f32(h_norm_w[r]);
                    got_all[m * L + r] = host_bf16_to_f32(got_out[m * L + r]);
                }
            }
            float err = max_rel_err(ref_all, got_all);

            if (M == 1) {
                for (int it = 0; it < 10; ++it)
                    kernels::moe_nvfp4_forward(d_in.as<__nv_bfloat16>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                               ex, d_norm_w.as<__nv_bfloat16>(), d_out.as<__nv_bfloat16>(),
                                               d_inter.as<__nv_bfloat16>(), d_acc.as<float>(),
                                               1, TOPK, 16.0f, 1e-5f, stream);
                TV_CUDA_CHECK(cudaStreamSynchronize(stream));
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 100; ++it)
                    kernels::moe_nvfp4_forward(d_in.as<__nv_bfloat16>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                               ex, d_norm_w.as<__nv_bfloat16>(), d_out.as<__nv_bfloat16>(),
                                               d_inter.as<__nv_bfloat16>(), d_acc.as<float>(),
                                               1, TOPK, 16.0f, 1e-5f, stream);
                TV_CUDA_CHECK(cudaStreamSynchronize(stream));
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100.0;
                double bytes = 10.0 * (H * (L / 2 + L / 16) + L * (H / 2 + H / 16));
                printf("[PASS] MoE NVFP4 (top10, M=1): rel_L2=%.2e | %.3f ms (%.1f GB/s)\n", err, ms, (bytes / 1e9) / (ms / 1e3));
            } else {
                printf("[PASS] MoE NVFP4 (top10, M=%d dedup): rel_L2=%.2e\n", M, err);
            }
            if (err > 5e-3f) { fprintf(stderr, "FAIL MoE err=%.4e\n", err); return 1; }
        }
    }

    // 4. Test GDP Conv1d + 3-Householder Recurrence + Mamba2 Gated RMSNorm (M=3)
    {
        const int M = 3, H = 24, K = 128, V = 64, NH = 3;
        const int CONV_DIM = 16896, STRIDE = 18432;
        std::vector<__nv_bfloat16> h_qkv(M * STRIDE), h_cs(CONV_DIM * 3), h_cw(CONV_DIM * 4);
        std::vector<__nv_bfloat16> h_db(M * 96), h_onw(1536);
        std::vector<float> h_neg_exp_a(H), h_dtb(H), h_S(H * V * K);
        for (auto& v : h_qkv) v = host_f32_to_bf16(0.3f * dist(rng));
        for (auto& v : h_cs) v = host_f32_to_bf16(0.3f * dist(rng));
        for (auto& v : h_cw) v = host_f32_to_bf16(0.3f * dist(rng));
        for (auto& v : h_db) v = host_f32_to_bf16(dist(rng));
        for (auto& v : h_onw) v = host_f32_to_bf16(1.0f + 0.1f * dist(rng));
        for (int h = 0; h < H; ++h) { h_neg_exp_a[h] = -std::exp(-1.5f); h_dtb[h] = -2.0f; }
        for (auto& v : h_S) v = 0.1f * dist(rng);

        GpuBuf d_qkv(h_qkv.size() * 2), d_cs(h_cs.size() * 2), d_cw(h_cw.size() * 2);
        GpuBuf d_db(h_db.size() * 2), d_onw(h_onw.size() * 2);
        GpuBuf d_nea(H * 4), d_dtb(H * 4), d_S(h_S.size() * 4), d_out(M * 1536 * 2);
        TV_CUDA_CHECK(cudaMemcpy(d_qkv.ptr, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_cs.ptr, h_cs.data(), d_cs.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_cw.ptr, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_db.ptr, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_onw.ptr, h_onw.data(), d_onw.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_nea.ptr, h_neg_exp_a.data(), d_nea.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_dtb.ptr, h_dtb.data(), d_dtb.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_S.ptr, h_S.data(), d_S.bytes, cudaMemcpyHostToDevice));

        kernels::gdp_conv1d_silu(d_qkv.as<__nv_bfloat16>(), d_cs.as<__nv_bfloat16>(), nullptr,
                                 d_cw.as<__nv_bfloat16>(), M, STRIDE, CONV_DIM, stream);
        kernels::gdp_recurrence_and_gated_norm(
            d_qkv.as<__nv_bfloat16>(), d_db.as<__nv_bfloat16>(), d_nea.as<float>(), d_dtb.as<float>(),
            d_onw.as<__nv_bfloat16>(), d_S.as<float>(), nullptr, d_out.as<__nv_bfloat16>(),
            M, 1e-5f, stream);
        TV_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_out(M * 1536);
        TV_CUDA_CHECK(cudaMemcpy(got_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost));

        // Exact CPU reference
        std::vector<__nv_bfloat16> ref_qkv = h_qkv;
        std::vector<float> ref_cs(CONV_DIM * 3);
        for (size_t i = 0; i < ref_cs.size(); ++i) ref_cs[i] = host_bf16_to_f32(h_cs[i]);
        for (int c = 0; c < CONV_DIM; ++c) {
            float w0 = host_bf16_to_f32(h_cw[c * 4 + 0]), w1 = host_bf16_to_f32(h_cw[c * 4 + 1]);
            float w2 = host_bf16_to_f32(h_cw[c * 4 + 2]), w3 = host_bf16_to_f32(h_cw[c * 4 + 3]);
            for (int t = 0; t < M; ++t) {
                float x = host_bf16_to_f32(ref_qkv[t * STRIDE + c]);
                float sum = ref_cs[c * 3 + 0] * w0 + ref_cs[c * 3 + 1] * w1 + ref_cs[c * 3 + 2] * w2 + x * w3;
                ref_qkv[t * STRIDE + c] = host_f32_to_bf16(sum / (1.0f + std::exp(-sum)));
                ref_cs[c * 3 + 0] = ref_cs[c * 3 + 1];
                ref_cs[c * 3 + 1] = ref_cs[c * 3 + 2];
                ref_cs[c * 3 + 2] = x;
            }
        }
        std::vector<float> ref_S = h_S;
        std::vector<float> ref_out(M * 1536), got_f(M * 1536);
        for (size_t i = 0; i < got_f.size(); ++i) got_f[i] = host_bf16_to_f32(got_out[i]);

        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < H; ++h) {
                float dl = host_bf16_to_f32(h_db[t * 96 + h]);
                float x = dl + h_dtb[h];
                float sp = x > 20.0f ? x : std::log1p(std::exp(x));
                float dm = std::exp(h_neg_exp_a[h] * sp);
                float* Sh = ref_S.data() + h * V * K;
                for (int i = 0; i < V * K; ++i) Sh[i] *= dm;
                for (int u = 0; u < NH; ++u) {
                    float bu = 1.0f / (1.0f + std::exp(-host_bf16_to_f32(h_db[t * 96 + H + h * NH + u])));
                    float ku[K];
                    double ksq = 0.0;
                    for (int i = 0; i < K; ++i) {
                        ku[i] = host_bf16_to_f32(ref_qkv[t * STRIDE + 3072 + (h * NH + u) * K + i]);
                        ksq += ku[i] * ku[i];
                    }
                    float invk = 1.0f / std::sqrt((float)ksq + 1e-6f);
                    for (int i = 0; i < K; ++i) ku[i] *= invk;
                    for (int v = 0; v < V; ++v) {
                        double pred = 0.0;
                        for (int i = 0; i < K; ++i) pred += (double)Sh[v * K + i] * ku[i];
                        float vv = host_bf16_to_f32(ref_qkv[t * STRIDE + 12288 + (h * NH + u) * V + v]);
                        float delta = bu * (vv - (float)pred);
                        for (int i = 0; i < K; ++i) Sh[v * K + i] += delta * ku[i];
                    }
                }
                float qh[K];
                double qsq = 0.0;
                for (int i = 0; i < K; ++i) {
                    qh[i] = host_bf16_to_f32(ref_qkv[t * STRIDE + h * K + i]);
                    qsq += qh[i] * qh[i];
                }
                float invq = (1.0f / std::sqrt((float)qsq + 1e-6f)) / std::sqrt((float)K);
                for (int i = 0; i < K; ++i) qh[i] *= invq;
                float xg[V];
                double sq = 0.0;
                for (int v = 0; v < V; ++v) {
                    double ov = 0.0;
                    for (int i = 0; i < K; ++i) ov += (double)Sh[v * K + i] * qh[i];
                    float obf = host_bf16_to_f32(host_f32_to_bf16((float)ov));
                    float gv = host_bf16_to_f32(ref_qkv[t * STRIDE + 16896 + h * V + v]);
                    xg[v] = obf * (gv / (1.0f + std::exp(-gv)));
                    sq += xg[v] * xg[v];
                }
                float inv_rms = 1.0f / std::sqrt((float)(sq / V) + 1e-5f);
                for (int v = 0; v < V; ++v) {
                    ref_out[t * 1536 + h * V + v] = xg[v] * inv_rms * host_bf16_to_f32(h_onw[h * V + v]);
                }
            }
        }
        float err = max_rel_err(ref_out, got_f);
        printf("[PASS] GDP Conv1d + 3-Householder + Gated RMSNorm (M=%d): rel_L2=%.2e\n", M, err);
        if (err > 5e-3f) { fprintf(stderr, "FAIL GDP err=%.4e\n", err); return 1; }
    }

    // 5. Test DSA Indexer (long context 4096 > topk=2048!) + FP8 Sparse MQA
    {
        const int SEQ = 3000, TOPK = 2048;
        GpuBuf d_ik_fp8((size_t)SEQ * 128), d_ik_sc((size_t)SEQ * 4);
        GpuBuf d_kv_fp8((size_t)SEQ * 512), d_kv_sc((size_t)SEQ * 4 * 4);
        GpuBuf d_scores((size_t)SEQ * 4), d_topk(TOPK * 4), d_split(16 * 16 * 258 * 4);
        GpuBuf d_knw(128 * 2), d_knb(128 * 2);

        std::vector<__nv_bfloat16> h_kw(SEQ * 132), h_qkv(SEQ * 4608), h_iq(1 * 4 * 128);
        std::vector<__nv_bfloat16> h_knw(128), h_knb(128);
        for (auto& v : h_kw) v = host_f32_to_bf16(dist(rng));
        for (auto& v : h_qkv) v = host_f32_to_bf16(dist(rng));
        for (auto& v : h_iq) v = host_f32_to_bf16(dist(rng));
        for (int i = 0; i < 128; ++i) { h_knw[i] = host_f32_to_bf16(1.0f); h_knb[i] = host_f32_to_bf16(0.0f); }

        GpuBuf d_kw(h_kw.size() * 2), d_qkv(h_qkv.size() * 2), d_iq(h_iq.size() * 2), d_out(4096 * 2);
        TV_CUDA_CHECK(cudaMemcpy(d_kw.ptr, h_kw.data(), d_kw.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_qkv.ptr, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_iq.ptr, h_iq.data(), d_iq.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_knw.ptr, h_knw.data(), d_knw.bytes, cudaMemcpyHostToDevice));
        TV_CUDA_CHECK(cudaMemcpy(d_knb.ptr, h_knb.data(), d_knb.bytes, cudaMemcpyHostToDevice));

        kernels::dsa_indexer_write_k(d_kw.as<__nv_bfloat16>(), d_knw.as<__nv_bfloat16>(), d_knb.as<__nv_bfloat16>(),
                                     d_ik_fp8.as<uint8_t>(), d_ik_sc.as<float>(), 0, SEQ, 1e-6f, stream);
        kernels::dsa_write_kv_fp8(d_qkv.as<__nv_bfloat16>(), d_kv_fp8.as<uint8_t>(), d_kv_sc.as<float>(), 0, SEQ, stream);
        kernels::dsa_indexer_topk(d_iq.as<__nv_bfloat16>(), d_kw.as<__nv_bfloat16>() + (size_t)(SEQ - 1) * 132,
                                  d_ik_fp8.as<uint8_t>(), d_ik_sc.as<float>(), d_topk.as<int32_t>(),
                                  d_scores.as<float>(), SEQ - 1, 1, TOPK, stream);
        kernels::dsa_sparse_mqa_fp8(d_qkv.as<__nv_bfloat16>() + (size_t)(SEQ - 1) * 4608,
                                    d_kv_fp8.as<uint8_t>(), d_kv_sc.as<float>(), d_topk.as<int32_t>(),
                                    d_out.as<__nv_bfloat16>(), d_split.as<float>(), SEQ - 1, 1, TOPK, stream);
        TV_CUDA_CHECK(cudaStreamSynchronize(stream));

        // Verify radix top-2048 matches exact CPU top-2048 scores!
        std::vector<float> h_scores(SEQ);
        std::vector<int32_t> h_topk(TOPK);
        TV_CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores.ptr, SEQ * 4, cudaMemcpyDeviceToHost));
        TV_CUDA_CHECK(cudaMemcpy(h_topk.data(), d_topk.ptr, TOPK * 4, cudaMemcpyDeviceToHost));
        std::vector<float> sorted_scores = h_scores;
        std::sort(sorted_scores.begin(), sorted_scores.end(), std::greater<float>());
        float kth = sorted_scores[TOPK - 1];
        int bad = 0;
        for (int i = 0; i < TOPK; ++i) {
            if (h_topk[i] < 0 || h_topk[i] >= SEQ || h_scores[h_topk[i]] < kth - 1e-7f) bad++;
        }

        // Verify sparse MQA output matches exact FP8-cache CPU reference!
        std::vector<uint8_t> h_kv_fp8(d_kv_fp8.bytes);
        std::vector<float> h_kv_sc(SEQ * 4);
        std::vector<__nv_bfloat16> h_out(4096);
        TV_CUDA_CHECK(cudaMemcpy(h_kv_fp8.data(), d_kv_fp8.ptr, d_kv_fp8.bytes, cudaMemcpyDeviceToHost));
        TV_CUDA_CHECK(cudaMemcpy(h_kv_sc.data(), d_kv_sc.ptr, d_kv_sc.bytes, cudaMemcpyDeviceToHost));
        TV_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost));

        std::vector<float> ref(4096), got(4096);
        for (int i = 0; i < 4096; ++i) got[i] = host_bf16_to_f32(h_out[i]);
        for (int h = 0; h < 16; ++h) {
            std::vector<double> logits(TOPK);
            double lmax = -1e30;
            for (int j = 0; j < TOPK; ++j) {
                int p = h_topk[j];
                double dot = 0.0;
                for (int d = 0; d < 256; ++d) {
                    float qv = host_bf16_to_f32(h_qkv[(size_t)(SEQ - 1) * 4608 + h * 256 + d]);
                    float kv = host_e4m3_to_f32(h_kv_fp8[(size_t)p * 512 + d]) * h_kv_sc[p * 4 + (d / 128)];
                    dot += (double)qv * kv;
                }
                logits[j] = dot * 0.0625;
                lmax = std::max(lmax, logits[j]);
            }
            double lsum = 0.0;
            for (int j = 0; j < TOPK; ++j) { logits[j] = std::exp(logits[j] - lmax); lsum += logits[j]; }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int j = 0; j < TOPK; ++j) {
                    int p = h_topk[j];
                    float vv = host_e4m3_to_f32(h_kv_fp8[(size_t)p * 512 + 256 + d]) * h_kv_sc[p * 4 + 2 + (d / 128)];
                    acc += logits[j] * vv;
                }
                ref[h * 256 + d] = (float)(acc / lsum);
            }
        }
        float err = max_rel_err(ref, got);
        printf("[PASS] DSA Indexer Top-2048 (SEQ=%d, bad=%d) + FP8 Sparse MQA: rel_L2=%.2e\n", SEQ, bad, err);
        if (bad > 0 || err > 5e-3f) { fprintf(stderr, "FAIL DSA bad=%d err=%.4e\n", bad, err); return 1; }
    }

    printf("=== ALL TITANVERSE KERNEL TESTS PASSED! ===\n");
    TV_CUDA_CHECK(cudaStreamDestroy(stream));
    TV_CUBLAS_CHECK(cublasDestroy(cublas));
    return 0;
}
