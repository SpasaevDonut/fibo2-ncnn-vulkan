#include "custom_layers.h"
#include "graph_builder.h"
#include "lora.h"
#include "runtime.h"
#include "safetensors.h"
#include "gpu.h"
#include "net.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace fibo2;

int main(int argc, char** argv) {
    if (ncnn::create_gpu_instance() != 0) {
        fprintf(stderr, "Vulkan init failed\n");
        return 1;
    }

    const std::string model_dir = (argc > 1 && argv[1][0]) ? std::string(argv[1]) : "";
    ModelPaths paths;
    std::string err;
    if (!resolve_model_paths(model_dir, "", "", "", "", paths, &err)) {
        fprintf(stderr, "resolve_model_paths failed (pass model dir as argv[1] or set FIBO2_MODEL_DIR): %s\n", err.c_str());
        ncnn::destroy_gpu_instance();
        return 1;
    }
    const std::string dit_path = paths.dit_path;
    SafetensorsFile st;
    if (!st.open(dit_path, &err)) {
        fprintf(stderr, "open failed: %s\n", err.c_str());
        return 1;
    }
    printf("Opened %s (%zu tensors)\n", dit_path.c_str(), st.tensors().size());

    // Build a real single-layer graph for layers.0.attention.out (3584 -> 3584, INT8 ConvRot)
    const std::string prefix = "layers.0.attention.out";
    ComfyQuantInfo qi;
    st.read_comfy_quant(prefix, qi);
    printf("Quant info for %s: int8=%d convrot=%d groupsize=%d\n", prefix.c_str(), qi.is_int8, qi.convrot, qi.convrot_groupsize);

    GraphBuilder gb;
    gb.add_input("in0");
    if (!gb.add_linear("in0", "out0", prefix, st, false)) {
        fprintf(stderr, "add_linear failed\n");
        return 1;
    }

    RuntimeConfig cfg;
    cfg.use_vulkan = true;
    cfg.gpu_id = 0;
    cfg.use_bf16 = true;

    // Generate test input X [M=16, K=3584]
    constexpr int M = 16, K = 3584;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.f, 1.f);
    ncnn::Mat in0(K, M);
    for (int i = 0; i < M * K; i++) in0[i] = dist(rng);

    ncnn::Mat out_vk;
    {
        ncnn::Net net;
        net.opt = make_ncnn_option(cfg, false);
        if (!gb.load_into(net, &err)) {
            fprintf(stderr, "load_into failed: %s\n", err.c_str());
            return 1;
        }
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in0", in0) != 0 || ex.extract("out0", out_vk) != 0) {
            fprintf(stderr, "Vulkan extract failed\n");
            return 1;
        }
    }

    // Exact comfy_kitchen eager reference:
    // Dequantize W = (W_i8 * W_scale) @ H_256^T, then compute X @ W^T
    const TensorInfo* wi = st.find(prefix + ".weight");
    const int8_t* w_i8 = reinterpret_cast<const int8_t*>(st.raw_data(*wi));
    std::vector<float> w_scale;
    st.read_f32(prefix + ".weight_scale", w_scale);

    // Check first 64 output channels against exact dequantized FP32 matmul
    double mse = 0.0, ref_pow = 0.0;
    for (int n = 0; n < 64; n++) {
        std::vector<float> w_row(K);
        float sc = w_scale[n];
        for (int k = 0; k < K; k++) w_row[k] = (float)w_i8[(size_t)n * K + k] * sc;
        convrot256_cpu_inplace(w_row.data(), K / 256); // unrotate W_rot -> W
        for (int m = 0; m < M; m++) {
            float acc = 0.f;
            const float* xp = in0.row(m);
            for (int k = 0; k < K; k++) acc += xp[k] * w_row[k];
            double diff = (double)out_vk.row(m)[n] - (double)acc;
            mse += diff * diff;
            ref_pow += (double)acc * (double)acc;
        }
    }
    double rel_rmse = std::sqrt(mse / ref_pow);
    printf("Real Fibo2 weight layers.0.attention.out Vulkan INT8-CM vs exact FP32 unrotated: rel_rmse=%.5f\n", rel_rmse);

    // Test 2: Verify ForceEdit LoRA stacked onto fused layers.0.attention.qkv (to_q + to_k + to_v slices!)
    const std::string lora_path = (std::filesystem::path(paths.lora_dir) / "fibo2_forceedit.safetensors").string();
    double lora_rel_rmse = 0.0;
    if (std::filesystem::is_regular_file(lora_path)) {
        LoraStack lstack;
        if (!lstack.load({LoraSpec{lora_path, 1.0f}}, "", &err)) {
            fprintf(stderr, "LoraStack load failed: %s\n", err.c_str());
            return 1;
        }
        printf("ForceEdit LoRA matched=%d skipped=%d\n", lstack.total_matched_pairs(), lstack.total_unmatched_pairs());
        if (lstack.total_matched_pairs() != 220 || lstack.total_unmatched_pairs() != 0) {
            fprintf(stderr, "Unexpected ForceEdit LoRA match count!\n");
            return 1;
        }

        const std::string qkv_prefix = "layers.0.attention.qkv";
        GraphBuilder gbl;
        gbl.set_lora_stack(&lstack);
        gbl.add_input("in0");
        if (!gbl.add_linear("in0", "out0", qkv_prefix, st, false)) {
            fprintf(stderr, "add_linear with LoRA failed\n");
            return 1;
        }

        ncnn::Mat out_lora_vk;
        {
            ncnn::Net net;
            net.opt = make_ncnn_option(cfg, false);
            if (!gbl.load_into(net, &err)) {
                fprintf(stderr, "LoRA net load failed: %s\n", err.c_str());
                return 1;
            }
            ncnn::Extractor ex = net.create_extractor();
            if (ex.input("in0", in0) != 0 || ex.extract("out0", out_lora_vk) != 0) {
                fprintf(stderr, "LoRA net extract failed\n");
                return 1;
            }
        }

        // Exact FP32 reference for Q, K, V slices (check 16 channels in each of Q, K, V!)
        const TensorInfo* qw = st.find(qkv_prefix + ".weight");
        const int8_t* qw_i8 = reinterpret_cast<const int8_t*>(st.raw_data(*qw));
        std::vector<float> qw_scale;
        st.read_f32(qkv_prefix + ".weight_scale", qw_scale);

        int tot_r = 0;
        std::vector<float> lA, lB;
        if (!lstack.build_combined(qkv_prefix, 10752, K, tot_r, lA, lB) || tot_r != 48) {
            fprintf(stderr, "build_combined failed (tot_r=%d)\n", tot_r);
            return 1;
        }
        // Precompute X @ lA^T [M, tot_r]
        std::vector<float> xA((size_t)M * tot_r, 0.f);
        for (int m = 0; m < M; m++) {
            const float* xp = in0.row(m);
            for (int r = 0; r < tot_r; r++) {
                float s = 0.f;
                const float* ar = lA.data() + (size_t)r * K;
                for (int k = 0; k < K; k++) s += xp[k] * ar[k];
                xA[(size_t)m * tot_r + r] = s;
            }
        }

        double lmse = 0.0, lpow = 0.0;
        const int sample_offsets[3] = {0, 3584, 7168};
        for (int blk = 0; blk < 3; blk++) {
            for (int j = 0; j < 16; j++) {
                int n = sample_offsets[blk] + j;
                std::vector<float> w_row(K);
                float sc = qw_scale[n];
                for (int k = 0; k < K; k++) w_row[k] = (float)qw_i8[(size_t)n * K + k] * sc;
                convrot256_cpu_inplace(w_row.data(), K / 256);
                const float* br = lB.data() + (size_t)n * tot_r;
                for (int m = 0; m < M; m++) {
                    float acc = 0.f;
                    const float* xp = in0.row(m);
                    for (int k = 0; k < K; k++) acc += xp[k] * w_row[k];
                    for (int r = 0; r < tot_r; r++) acc += xA[(size_t)m * tot_r + r] * br[r];
                    double diff = (double)out_lora_vk.row(m)[n] - (double)acc;
                    lmse += diff * diff;
                    lpow += (double)acc * (double)acc;
                }
            }
        }
        lora_rel_rmse = std::sqrt(lmse / lpow);
        printf("Fused layers.0.attention.qkv + ForceEdit LoRA (Q+K+V, r=48) vs exact FP32: rel_rmse=%.5f\n", lora_rel_rmse);
    }

    ncnn::destroy_gpu_instance();
    return (rel_rmse < 0.025 && lora_rel_rmse < 0.025) ? 0 : 1;
}
