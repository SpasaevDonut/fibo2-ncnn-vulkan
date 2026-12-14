#include "qwen3vl.h"
#include "custom_layers.h"
#include "graph_builder.h"
#include "tokenizer.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>

namespace fibo2 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Vision encoder constants for Qwen3-VL-4B
constexpr int kVisHidden = 1024;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 64;
constexpr int kVisDepth = 24;
constexpr int kVisPatchDim = 3 * 2 * 16 * 16; // 1536
constexpr int kVisPosSide = 48; // 48 * 48 = 2304
constexpr int kVisDeepstackLayers[3] = {5, 11, 17};

// LLM constants for Qwen3-VL-4B
constexpr int kLlmHidden = 2560;
constexpr int kLlmHeads = 32;
constexpr int kLlmKvHeads = 8;
constexpr int kLlmHeadDim = 128;
constexpr int kLlmRunLayers = 35; // max tap is 35 (before layer 35 = output of layer 34)
constexpr int kLlmTotalLayers = 36; // full Qwen3-VL-4B-Instruct depth for autoregressive generation
constexpr float kLlmEps = 1e-6f;
constexpr double kLlmRopeTheta = 5000000.0;

constexpr int kTapLayers[15] = {5, 7, 9, 11, 13, 16, 18, 20, 22, 24, 27, 29, 31, 33, 35};
// Maps each bundle (0..5) x 3 layers -> index into kTapLayers (0..14)
constexpr int kBundleTapIdx[6][3] = {
    {2, 7, 12},  // (9, 20, 31) -> Perceiver
    {0, 5, 10},  // (5, 16, 27) -> DiT layer 6
    {1, 6, 11},  // (7, 18, 29) -> DiT layer 14
    {2, 7, 12},  // (9, 20, 31) -> DiT layer 22
    {3, 8, 13},  // (11, 22, 33) -> DiT layer 30
    {4, 9, 14},  // (13, 24, 35) -> DiT layer 38
};

struct VisionImageFeatures {
    int merged_tokens = 0;
    ncnn::Mat merged;         // (w=2560, h=merged_tokens)
    ncnn::Mat deepstack[3];   // each (w=2560, h=merged_tokens)
};

// Build Qwen3-VL-4B Vision Encoder graph (runs one image per forward pass -> exact per-image attention!)
bool build_vision_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_patch"); // (w=1536, h=patch_tokens)
    gb.add_input("in_pos");   // (w=1024, h=patch_tokens)
    gb.add_input("in_cos");   // (w=32,   h=patch_tokens)
    gb.add_input("in_sin");   // (w=32,   h=patch_tokens)

    std::string x = gb.next_blob("v_emb");
    if (!gb.add_linear_explicit("in_patch", x, "model.visual.patch_embed.proj.weight",
                                "model.visual.patch_embed.proj.bias", st))
        return false;

    std::string h = gb.next_blob("v_h");
    gb.add_binaryop(x, "in_pos", h, 0);

    int ds_idx = 0;
    for (int i = 0; i < kVisDepth; i++) {
        const std::string p = "model.visual.blocks." + std::to_string(i);

        // norm1 -> qkv -> split Q,K,V -> RoPE -> SDPA -> proj -> residual
        std::string n1 = gb.next_blob("vn1");
        if (!gb.add_layernorm(h, n1, p + ".norm1.weight", p + ".norm1.bias", st, kVisHidden, 1e-6f))
            return false;

        std::string qkv = gb.next_blob("vqkv");
        if (!gb.add_linear(n1, qkv, p + ".attn.qkv", st, true))
            return false;

        std::string q2 = gb.next_blob("vq"), k2 = gb.next_blob("vk"), v2 = gb.next_blob("vv");
        gb.add_slice(qkv, {q2, k2, v2}, {kVisHidden, kVisHidden, kVisHidden}, 1);

        std::string q3 = gb.next_blob("vq3"), k3 = gb.next_blob("vk3"), v3 = gb.next_blob("vv3");
        gb.add_reshape_3d(q2, q3, kVisHeadDim, kVisHeads, -1);
        gb.add_reshape_3d(k2, k3, kVisHeadDim, kVisHeads, -1);
        gb.add_reshape_3d(v2, v3, kVisHeadDim, kVisHeads, -1);

        std::string qp = gb.next_blob("vqp"), kp = gb.next_blob("vkp"), vp = gb.next_blob("vvp");
        gb.add_permute(q3, qp, 2); // (64, S, 16)
        gb.add_permute(k3, kp, 2);
        gb.add_permute(v3, vp, 2);

        std::string qr = gb.next_blob("vqr"), kr = gb.next_blob("vkr");
        gb.add_rotary(qp, "in_cos", "in_sin", qr, false);
        gb.add_rotary(kp, "in_cos", "in_sin", kr, false);

        std::string attn3 = gb.next_blob("va3");
        gb.add_sdpa(qr, kr, vp, "", attn3, 0.f);

        std::string attn_p = gb.next_blob("vap");
        gb.add_permute(attn3, attn_p, 2); // (64, 16, S)
        std::string attn2 = gb.next_blob("va2");
        gb.add_reshape_2d(attn_p, attn2, kVisHidden, -1);

        std::string attn_out = gb.next_blob("vao");
        if (!gb.add_linear(attn2, attn_out, p + ".attn.proj", st, true))
            return false;

        std::string h1 = gb.next_blob("vh1");
        gb.add_binaryop(h, attn_out, h1, 0);

        // norm2 -> fc1 -> gelu(tanh) -> fc2 -> residual
        std::string n2 = gb.next_blob("vn2");
        if (!gb.add_layernorm(h1, n2, p + ".norm2.weight", p + ".norm2.bias", st, kVisHidden, 1e-6f))
            return false;

        std::string fc1 = gb.next_blob("vfc1");
        if (!gb.add_linear(n2, fc1, p + ".mlp.linear_fc1", st, true))
            return false;
        std::string act = gb.next_blob("vact");
        gb.add_gelu(fc1, act, true); // Qwen35VisionMLP uses approximate="tanh"
        std::string fc2 = gb.next_blob("vfc2");
        if (!gb.add_linear(act, fc2, p + ".mlp.linear_fc2", st, true))
            return false;

        h = gb.next_blob("vh2");
        gb.add_binaryop(h1, fc2, h, 0);

        // DeepStack tap at layers {5, 11, 17}: post-shuffle LayerNorm(4096) -> fc1 -> gelu(exact) -> fc2
        if (ds_idx < 3 && i == kVisDeepstackLayers[ds_idx]) {
            const std::string dp = "model.visual.deepstack_merger_list." + std::to_string(ds_idx);
            std::string merged4 = gb.next_blob("vds_m");
            gb.add_reshape_2d(h, merged4, kVisHidden * 4, -1);
            std::string dn = gb.next_blob("vds_n");
            if (!gb.add_layernorm(merged4, dn, dp + ".norm.weight", dp + ".norm.bias", st, kVisHidden * 4, 1e-6f))
                return false;
            std::string df1 = gb.next_blob("vds_f1");
            if (!gb.add_linear(dn, df1, dp + ".linear_fc1", st, true))
                return false;
            std::string da = gb.next_blob("vds_a");
            gb.add_gelu(df1, da, false); // exact F.gelu
            std::string out_name = "out_deep" + std::to_string(ds_idx);
            if (!gb.add_linear(da, out_name, dp + ".linear_fc2", st, true))
                return false;
            ds_idx++;
        }
    }

    // Final main merger: pre-shuffle LayerNorm(1024) -> reshape(4096) -> fc1 -> gelu(exact) -> fc2
    std::string mn = gb.next_blob("vm_n");
    if (!gb.add_layernorm(h, mn, "model.visual.merger.norm.weight", "model.visual.merger.norm.bias", st, kVisHidden, 1e-6f))
        return false;
    std::string m4 = gb.next_blob("vm_4");
    gb.add_reshape_2d(mn, m4, kVisHidden * 4, -1);
    std::string mf1 = gb.next_blob("vm_f1");
    if (!gb.add_linear(m4, mf1, "model.visual.merger.linear_fc1", st, true))
        return false;
    std::string ma = gb.next_blob("vm_a");
    gb.add_gelu(mf1, ma, false);
    if (!gb.add_linear(ma, "out_merged", "model.visual.merger.linear_fc2", st, true))
        return false;

    return true;
}

void prepare_vision_inputs(const PreparedEditImage& img, const std::vector<float>& pos_table,
                           ncnn::Mat& patch_mat, ncnn::Mat& pos_mat, ncnn::Mat& cos_mat, ncnn::Mat& sin_mat) {
    const int grid_h = img.grid_h;
    const int grid_w = img.grid_w;
    const int tokens = grid_h * grid_w;
    const int width = img.vision_image.width;
    const uint8_t* rgb = img.vision_image.rgb.data();

    patch_mat.create(kVisPatchDim, tokens);
    pos_mat.create(kVisHidden, tokens);
    cos_mat.create(kVisHeadDim / 2, tokens);
    sin_mat.create(kVisHeadDim / 2, tokens);

    // Precompute vision inv_freq (16 freqs, dim=32, theta=10000)
    double inv_freq[16];
    for (int i = 0; i < 16; i++)
        inv_freq[i] = 1.0 / std::pow(10000.0, (double)(2 * i) / 32.0);

    const int block_w = grid_w / 2;
    #pragma omp parallel for
    for (int token = 0; token < tokens; token++) {
        const int in_col = token % 2;
        const int in_row = (token / 2) % 2;
        const int block_col = (token / 4) % block_w;
        const int block_row = token / (4 * block_w);
        const int row = block_row * 2 + in_row;
        const int col = block_col * 2 + in_col;

        // Patch values: [channel 0..2, temporal 0..1, py 0..15, px 0..15], normalized to [-1, 1]
        float* patch = patch_mat.row(token);
        int idx = 0;
        for (int c = 0; c < 3; c++) {
            for (int t = 0; t < 2; t++) {
                for (int py = 0; py < 16; py++) {
                    const int y = row * 16 + py;
                    for (int px = 0; px < 16; px++) {
                        const int x = col * 16 + px;
                        patch[idx++] = rgb[((size_t)y * width + x) * 3 + c] / 127.5f - 1.f;
                    }
                }
            }
        }

        // Bilinearly interpolated 48x48 pos_embed (align_corners=True)
        const double sy = grid_h <= 1 ? 0.0 : (double)row * (kVisPosSide - 1) / (grid_h - 1);
        const double sx = grid_w <= 1 ? 0.0 : (double)col * (kVisPosSide - 1) / (grid_w - 1);
        const int y0 = std::max(0, std::min(kVisPosSide - 1, (int)std::floor(sy)));
        const int x0 = std::max(0, std::min(kVisPosSide - 1, (int)std::floor(sx)));
        const int y1 = std::min(kVisPosSide - 1, y0 + 1);
        const int x1 = std::min(kVisPosSide - 1, x0 + 1);
        const float fy = (float)(sy - std::floor(sy));
        const float fx = (float)(sx - std::floor(sx));
        const float w00 = (1.f - fy) * (1.f - fx);
        const float w01 = (1.f - fy) * fx;
        const float w10 = fy * (1.f - fx);
        const float w11 = fy * fx;
        const float* p00 = pos_table.data() + (size_t)(y0 * kVisPosSide + x0) * kVisHidden;
        const float* p01 = pos_table.data() + (size_t)(y0 * kVisPosSide + x1) * kVisHidden;
        const float* p10 = pos_table.data() + (size_t)(y1 * kVisPosSide + x0) * kVisHidden;
        const float* p11 = pos_table.data() + (size_t)(y1 * kVisPosSide + x1) * kVisHidden;
        float* pos = pos_mat.row(token);
        for (int c = 0; c < kVisHidden; c++)
            pos[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];

        // 2D Vision RoPE: [row_freqs(16), col_freqs(16)]
        float* cp = cos_mat.row(token);
        float* sp = sin_mat.row(token);
        for (int i = 0; i < 16; i++) {
            double ah = row * inv_freq[i];
            double aw = col * inv_freq[i];
            cp[i] = (float)std::cos(ah);
            sp[i] = (float)std::sin(ah);
            cp[16 + i] = (float)std::cos(aw);
            sp[16 + i] = (float)std::sin(aw);
        }
    }
}

// CPU embedding lookup from Qwen3-VL embed_tokens (supports INT8+ConvRot and BF16/F32)
bool lookup_embeddings(const SafetensorsFile& st, const std::vector<int>& ids,
                       const std::vector<VisionImageFeatures>& vis_feats,
                       ncnn::Mat& out_embeds, ncnn::Mat out_deep[3], std::string* error) {
    const TensorInfo* w_info = st.find("model.language_model.embed_tokens.weight");
    if (!w_info || w_info->shape.size() != 2 || w_info->shape[1] != kLlmHidden) {
        if (error) *error = "missing or invalid model.language_model.embed_tokens.weight";
        return false;
    }
    const int vocab = (int)w_info->shape[0];
    const int seq = (int)ids.size();

    ComfyQuantInfo qi;
    const bool is_int8 = (w_info->dtype == TensorDType::I8);
    std::vector<float> scales;
    if (is_int8) {
        st.read_comfy_quant("model.language_model.embed_tokens", qi);
        if (!st.read_f32("model.language_model.embed_tokens.weight_scale", scales)) {
            if (error) *error = "missing model.language_model.embed_tokens.weight_scale";
            return false;
        }
    }

    out_embeds.create(kLlmHidden, seq);
    for (int k = 0; k < 3; k++) {
        out_deep[k].create(kLlmHidden, seq);
        out_deep[k].fill(0.f);
    }

    // Flatten vision features across all edit images
    int total_vis = 0;
    for (const auto& vf : vis_feats) total_vis += vf.merged_tokens;

    const uint8_t* raw = st.raw_data(*w_info);
    size_t vis_img = 0;
    int vis_row = 0;

    for (int t = 0; t < seq; t++) {
        int id = ids[t];
        if (id == kTokenImagePad && total_vis > 0) {
            while (vis_img < vis_feats.size() && vis_row >= vis_feats[vis_img].merged_tokens) {
                vis_img++;
                vis_row = 0;
            }
            if (vis_img >= vis_feats.size()) {
                if (error) *error = "more <|image_pad|> tokens than vision features";
                return false;
            }
            std::memcpy(out_embeds.row(t), vis_feats[vis_img].merged.row(vis_row), (size_t)kLlmHidden * sizeof(float));
            for (int k = 0; k < 3; k++)
                std::memcpy(out_deep[k].row(t), vis_feats[vis_img].deepstack[k].row(vis_row), (size_t)kLlmHidden * sizeof(float));
            vis_row++;
            continue;
        }

        if (id < 0 || id >= vocab) id = 0;
        float* dst = out_embeds.row(t);
        if (is_int8) {
            const int8_t* row_i8 = reinterpret_cast<const int8_t*>(raw) + (size_t)id * kLlmHidden;
            const float sc = scales.size() == (size_t)vocab ? scales[id] : scales[0];
            for (int c = 0; c < kLlmHidden; c++) dst[c] = (float)row_i8[c] * sc;
            if (qi.convrot)
                convrot256_cpu_inplace(dst, kLlmHidden / 256);
        } else if (w_info->dtype == TensorDType::BF16) {
            const uint16_t* row_bf16 = reinterpret_cast<const uint16_t*>(raw) + (size_t)id * kLlmHidden;
            for (int c = 0; c < kLlmHidden; c++) dst[c] = bf16_to_f32(row_bf16[c]);
        } else if (w_info->dtype == TensorDType::F16) {
            const uint16_t* row_f16 = reinterpret_cast<const uint16_t*>(raw) + (size_t)id * kLlmHidden;
            for (int c = 0; c < kLlmHidden; c++) dst[c] = f16_to_f32(row_f16[c]);
        } else {
            const float* row_f32 = reinterpret_cast<const float*>(raw) + (size_t)id * kLlmHidden;
            std::memcpy(dst, row_f32, (size_t)kLlmHidden * sizeof(float));
        }
    }
    st.advise_dontneed(*w_info);
    return true;
}

void build_llm_mrope_and_mask(const std::vector<int>& ids,
                              const std::vector<PreparedEditImage>& edit_images,
                              ncnn::Mat& cos_mat, ncnn::Mat& sin_mat, ncnn::Mat& mask_mat,
                              int* out_next_pos = nullptr) {
    const int seq = (int)ids.size();
    std::vector<int> pos0(seq, 0), pos1(seq, 0), pos2(seq, 0);

    int cur = 0;
    size_t img_idx = 0;
    int t = 0;
    while (t < seq) {
        if (ids[t] != kTokenImagePad || img_idx >= edit_images.size()) {
            int begin = t;
            while (t < seq && (ids[t] != kTokenImagePad || img_idx >= edit_images.size())) t++;
            for (int i = begin; i < t; i++)
                pos0[i] = pos1[i] = pos2[i] = cur + (i - begin);
            cur += (t - begin);
        } else {
            int begin = t;
            while (t < seq && ids[t] == kTokenImagePad) t++;
            int count = t - begin;
            int gh = edit_images[img_idx].grid_h / 2;
            int gw = edit_images[img_idx].grid_w / 2;
            int r = 0;
            for (int y = 0; y < gh && r < count; y++) {
                for (int x = 0; x < gw && r < count; x++, r++) {
                    pos0[begin + r] = cur;
                    pos1[begin + r] = cur + y;
                    pos2[begin + r] = cur + x;
                }
            }
            cur += std::max(gh, gw);
            img_idx++;
        }
    }
    if (out_next_pos) *out_next_pos = cur;

    cos_mat.create(kLlmHeadDim / 2, seq);
    sin_mat.create(kLlmHeadDim / 2, seq);
    double inv_freq[64];
    for (int i = 0; i < 64; i++)
        inv_freq[i] = 1.0 / std::pow(kLlmRopeTheta, (double)(2 * i) / (double)kLlmHeadDim);

    // Interleaved MRoPE sections [24, 20, 20] (matches comfy/text_encoders/llama.py lines 658-666)
    for (int token = 0; token < seq; token++) {
        float* cp = cos_mat.row(token);
        float* sp = sin_mat.row(token);
        for (int i = 0; i < 64; i++) {
            int pos = pos0[token];
            if (i >= 1 && i < 60 && (i % 3 == 1))
                pos = pos1[token];
            else if (i >= 2 && i < 60 && (i % 3 == 2))
                pos = pos2[token];
            double ang = (double)pos * inv_freq[i];
            cp[i] = (float)std::cos(ang);
            sp[i] = (float)std::sin(ang);
        }
    }

    mask_mat.create(seq, seq);
    mask_mat.fill(-1.0e30f);
    for (int q = 0; q < seq; q++) {
        float* row = mask_mat.row(q);
        std::fill(row, row + q + 1, 0.f);
    }
}

bool build_llm_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_embeds"); // (w=2560, h=seq)
    gb.add_input("in_cos");    // (w=64,   h=seq)
    gb.add_input("in_sin");    // (w=64,   h=seq)
    gb.add_input("in_mask");   // (w=seq,  h=seq)
    gb.add_input("in_deep0");  // (w=2560, h=seq)
    gb.add_input("in_deep1");  // (w=2560, h=seq)
    gb.add_input("in_deep2");  // (w=2560, h=seq)

    std::string x = "in_embeds";
    int tap_cursor = 0;

    for (int i = 0; i < kLlmRunLayers; i++) {
        // TAP_LAYERS are captured BEFORE layer i (matching llama.py line 1138-1140)
        if (tap_cursor < 15 && i == kTapLayers[tap_cursor]) {
            gb.add_rmsnorm_no_weight(x, "tap_" + std::to_string(tap_cursor), kLlmHidden, kLlmEps);
            tap_cursor++;
        }

        const std::string p = "model.language_model.layers." + std::to_string(i);

        // Attention block
        std::string n1 = gb.next_blob("ln1");
        if (!gb.add_rmsnorm(x, n1, p + ".input_layernorm.weight", st, kLlmHidden, kLlmEps))
            return false;

        std::string q2 = gb.next_blob("q"), k2 = gb.next_blob("k"), v2 = gb.next_blob("v");
        if (!gb.add_linear(n1, q2, p + ".self_attn.q_proj", st, false)) return false;
        if (!gb.add_linear(n1, k2, p + ".self_attn.k_proj", st, false)) return false;
        if (!gb.add_linear(n1, v2, p + ".self_attn.v_proj", st, false)) return false;

        std::string q3 = gb.next_blob("q3"), k3 = gb.next_blob("k3"), v3 = gb.next_blob("v3");
        gb.add_reshape_3d(q2, q3, kLlmHeadDim, kLlmHeads, -1);
        gb.add_reshape_3d(k2, k3, kLlmHeadDim, kLlmKvHeads, -1);
        gb.add_reshape_3d(v2, v3, kLlmHeadDim, kLlmKvHeads, -1);

        std::string qp = gb.next_blob("qp"), kp = gb.next_blob("kp"), vp = gb.next_blob("vp");
        gb.add_permute(q3, qp, 2); // (128, S, 32)
        gb.add_permute(k3, kp, 2); // (128, S, 8)
        gb.add_permute(v3, vp, 2); // (128, S, 8)

        std::string qn = gb.next_blob("qn"), kn = gb.next_blob("kn");
        if (!gb.add_rmsnorm(qp, qn, p + ".self_attn.q_norm.weight", st, kLlmHeadDim, kLlmEps)) return false;
        if (!gb.add_rmsnorm(kp, kn, p + ".self_attn.k_norm.weight", st, kLlmHeadDim, kLlmEps)) return false;

        std::string qr = gb.next_blob("qr"), kr = gb.next_blob("kr");
        gb.add_rotary(qn, "in_cos", "in_sin", qr, false);
        gb.add_rotary(kn, "in_cos", "in_sin", kr, false);

        std::string attn3 = gb.next_blob("a3");
        gb.add_sdpa(qr, kr, vp, "in_mask", attn3, 0.f);

        std::string attnp = gb.next_blob("ap");
        gb.add_permute(attn3, attnp, 2);
        std::string attn2 = gb.next_blob("a2");
        gb.add_reshape_2d(attnp, attn2, kLlmHeads * kLlmHeadDim, -1);

        std::string o = gb.next_blob("o");
        if (!gb.add_linear(attn2, o, p + ".self_attn.o_proj", st, false)) return false;

        std::string h1 = gb.next_blob("h1");
        gb.add_binaryop(x, o, h1, 0);

        // MLP block: down(silu(gate(n2)) * up(n2))
        std::string n2 = gb.next_blob("ln2");
        if (!gb.add_rmsnorm(h1, n2, p + ".post_attention_layernorm.weight", st, kLlmHidden, kLlmEps))
            return false;

        std::string gate = gb.next_blob("gate"), up = gb.next_blob("up");
        if (!gb.add_linear(n2, gate, p + ".mlp.gate_proj", st, false)) return false;
        if (!gb.add_linear(n2, up, p + ".mlp.up_proj", st, false)) return false;

        std::string sg = gb.next_blob("sg");
        gb.add_swish(gate, sg);
        std::string mul = gb.next_blob("mul");
        gb.add_binaryop(sg, up, mul, 2);

        std::string down = gb.next_blob("down");
        if (!gb.add_linear(mul, down, p + ".mlp.down_proj", st, false)) return false;

        x = gb.next_blob("h2");
        gb.add_binaryop(h1, down, x, 0);

        // DeepStack injection after layers 0, 1, 2
        if (i < 3) {
            std::string xd = gb.next_blob("hd");
            gb.add_binaryop(x, "in_deep" + std::to_string(i), xd, 0);
            x = xd;
        }
    }

    // Capture tap 35 (output of layer 34 = input before layer 35)
    if (tap_cursor < 15 && kLlmRunLayers == kTapLayers[tap_cursor]) {
        gb.add_rmsnorm_no_weight(x, "tap_" + std::to_string(tap_cursor), kLlmHidden, kLlmEps);
        tap_cursor++;
    }
    return tap_cursor == 15;
}

void assemble_bundles(const ncnn::Mat taps[15], int seq, Fibo2TextCond& out) {
    out.seq_len = seq;
    for (int b = 0; b < 6; b++) {
        out.bundles[b].create(kLlmHidden * 3, seq);
        for (int s = 0; s < seq; s++) {
            float* dst = out.bundles[b].row(s);
            for (int k = 0; k < 3; k++) {
                const float* src = taps[kBundleTapIdx[b][k]].row(s);
                float* d = dst + k * kLlmHidden;
                // Match Fibo2TEModel: round unit-RMSNorm output to BF16 precision
                for (int c = 0; c < kLlmHidden; c++)
                    d[c] = bf16_to_f32(f32_to_bf16(src[c]));
            }
        }
    }
}

} // namespace

bool encode_fibo2_conditions(const std::string& te_safetensors_path,
                             const RuntimeConfig& config,
                             const std::vector<int>& pos_ids,
                             const std::vector<PreparedEditImage>& edit_images,
                             Fibo2TextCond& out_pos,
                             const std::vector<int>* neg_ids,
                             Fibo2TextCond* out_neg,
                             double* vision_ms,
                             double* text_ms,
                             std::string* error) {
    SafetensorsFile st;
    if (!st.open(te_safetensors_path, error))
        return false;

    // ------------------------------------------------------------------------
    // Stage 1: Qwen3-VL Vision Encoder (only when editing with images)
    // ------------------------------------------------------------------------
    std::vector<VisionImageFeatures> vis_feats;
    if (!edit_images.empty()) {
        const auto t0 = Clock::now();
        std::vector<float> pos_table;
        if (!st.read_f32("model.visual.pos_embed.weight", pos_table) ||
            pos_table.size() != (size_t)kVisPosSide * kVisPosSide * kVisHidden) {
            if (error) *error = "failed to read model.visual.pos_embed.weight";
            return false;
        }

        GraphBuilder vgb;
        if (!build_vision_graph(st, vgb)) {
            if (error) *error = "failed to build Qwen3-VL vision encoder graph";
            return false;
        }

        ScopedVkAllocators vk_allocs(config);
        ncnn::Net vnet;
        bool v_host = (config.low_vram > 0);
        vnet.opt = make_ncnn_option(config, v_host);
        vk_allocs.attach(vnet);
        if (!vgb.load_into(vnet, error))
            return false;

        vis_feats.resize(edit_images.size());
        for (size_t i = 0; i < edit_images.size(); i++) {
            ncnn::Mat patch_m, pos_m, cos_m, sin_m;
            prepare_vision_inputs(edit_images[i], pos_table, patch_m, pos_m, cos_m, sin_m);
            vis_feats[i].merged_tokens = edit_images[i].merged_tokens;
            {
                ncnn::Extractor ex = vnet.create_extractor();
                if (ex.input("in_patch", patch_m) != 0 ||
                    ex.input("in_pos", pos_m) != 0 ||
                    ex.input("in_cos", cos_m) != 0 ||
                    ex.input("in_sin", sin_m) != 0) {
                    if (error) *error = "vision encoder input failed";
                    return false;
                }
                if (ex.extract("out_merged", vis_feats[i].merged) != 0 ||
                    ex.extract("out_deep0", vis_feats[i].deepstack[0]) != 0 ||
                    ex.extract("out_deep1", vis_feats[i].deepstack[1]) != 0 ||
                    ex.extract("out_deep2", vis_feats[i].deepstack[2]) != 0) {
                    if (error) *error = "vision encoder extract failed";
                    return false;
                }
            }
            if (edit_images.size() > 1)
                vk_allocs.clear();
        }
        // vnet goes out of scope here, releasing VRAM before loading LLM!
        if (vision_ms) *vision_ms = ms_since(t0);
    }

    // ------------------------------------------------------------------------
    // Stage 2: Qwen3-VL-4B Language Model (layers 0..34, 15 tapped layers)
    // ------------------------------------------------------------------------
    const auto t1 = Clock::now();

    ncnn::Mat pos_embeds, pos_deep[3], pos_cos, pos_sin, pos_mask;
    if (!lookup_embeddings(st, pos_ids, vis_feats, pos_embeds, pos_deep, error))
        return false;
    build_llm_mrope_and_mask(pos_ids, edit_images, pos_cos, pos_sin, pos_mask);

    const bool run_neg = (neg_ids != nullptr && out_neg != nullptr && !neg_ids->empty());
    ncnn::Mat neg_embeds, neg_deep[3], neg_cos, neg_sin, neg_mask;
    if (run_neg) {
        std::vector<VisionImageFeatures> no_vis;
        std::vector<PreparedEditImage> no_imgs;
        if (!lookup_embeddings(st, *neg_ids, no_vis, neg_embeds, neg_deep, error))
            return false;
        build_llm_mrope_and_mask(*neg_ids, no_imgs, neg_cos, neg_sin, neg_mask);
    }

    // Decide VRAM vs host placement for Qwen3-VL-4B LLM (~3.6 GB INT8 or ~7.2 GB BF16)
    bool te_host = (config.low_vram > 0);
#if NCNN_VULKAN
    if (config.use_vulkan && config.low_vram < 0) {
        const TensorInfo* probe = st.find("model.language_model.layers.0.mlp.gate_proj.weight");
        uint64_t est_bytes = (probe && probe->dtype == TensorDType::I8)
            ? 3700ull * 1024 * 1024 : 7400ull * 1024 * 1024;
        uint64_t budget = query_gpu_budget(config);
        uint64_t reserve = (768ull + (uint64_t)pos_ids.size() / 2) * 1024ull * 1024ull;
        if (est_bytes + reserve > budget)
            te_host = true;
        fprintf(stderr, "text_encoder: weights=%s (est=%llu MB, budget=%llu MB)\n",
                te_host ? "host" : "vram",
                (unsigned long long)(est_bytes >> 20), (unsigned long long)(budget >> 20));
    }
#endif

    GraphBuilder lgb;
    if (!build_llm_graph(st, lgb)) {
        if (error) *error = "failed to build Qwen3-VL-4B LLM graph";
        return false;
    }

    {
        ScopedVkAllocators vk_allocs(config);
        ncnn::Net lnet;
        lnet.opt = make_ncnn_option(config, te_host);
        vk_allocs.attach(lnet);
        if (!lgb.load_into(lnet, error))
            return false;
        st.advise_dontneed_all();

        auto run_one = [&](const ncnn::Mat& embeds, const ncnn::Mat deep[3],
                           const ncnn::Mat& cos_m, const ncnn::Mat& sin_m, const ncnn::Mat& mask_m,
                           int seq, Fibo2TextCond& out) -> bool {
            ncnn::Extractor ex = lnet.create_extractor();
            if (ex.input("in_embeds", embeds) != 0 ||
                ex.input("in_cos", cos_m) != 0 ||
                ex.input("in_sin", sin_m) != 0 ||
                ex.input("in_mask", mask_m) != 0 ||
                ex.input("in_deep0", deep[0]) != 0 ||
                ex.input("in_deep1", deep[1]) != 0 ||
                ex.input("in_deep2", deep[2]) != 0) {
                if (error) *error = "text encoder LLM input failed";
                return false;
            }
            ncnn::Mat taps[15];
            for (int k = 0; k < 15; k++) {
                std::string name = "tap_" + std::to_string(k);
                if (ex.extract(name.c_str(), taps[k]) != 0 ||
                    taps[k].dims != 2 || taps[k].w != kLlmHidden || taps[k].h != seq) {
                    if (error) *error = "text encoder extract failed for " + name;
                    return false;
                }
            }
            assemble_bundles(taps, seq, out);
            return true;
        };

        if (!run_one(pos_embeds, pos_deep, pos_cos, pos_sin, pos_mask, (int)pos_ids.size(), out_pos))
            return false;
        if (run_neg) {
            if (!run_one(neg_embeds, neg_deep, neg_cos, neg_sin, neg_mask, (int)neg_ids->size(), *out_neg))
                return false;
        }
    }

    if (text_ms) *text_ms = ms_since(t1);
    return true;
}

namespace {

bool build_llm_gen_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_embeds"); // (w=2560, h=cur_seq)
    gb.add_input("in_cos");    // (w=64,   h=cur_seq)
    gb.add_input("in_sin");    // (w=64,   h=cur_seq)
    gb.add_input("in_mask");   // (w=dst_seq, h=cur_seq)
    gb.add_input("in_deep0");  // (w=2560, h=cur_seq)
    gb.add_input("in_deep1");  // (w=2560, h=cur_seq)
    gb.add_input("in_deep2");  // (w=2560, h=cur_seq)
    for (int i = 0; i < kLlmTotalLayers; i++) {
        const std::string si = std::to_string(i);
        gb.add_input("past_k_" + si);
        gb.add_input("past_v_" + si);
    }

    std::string x = "in_embeds";
    for (int i = 0; i < kLlmTotalLayers; i++) {
        const std::string si = std::to_string(i);
        const std::string p = "model.language_model.layers." + si;

        std::string n1 = gb.next_blob("ln1");
        if (!gb.add_rmsnorm(x, n1, p + ".input_layernorm.weight", st, kLlmHidden, kLlmEps))
            return false;

        std::string q2 = gb.next_blob("q"), k2 = gb.next_blob("k"), v2 = gb.next_blob("v");
        if (!gb.add_linear(n1, q2, p + ".self_attn.q_proj", st, false)) return false;
        if (!gb.add_linear(n1, k2, p + ".self_attn.k_proj", st, false)) return false;
        if (!gb.add_linear(n1, v2, p + ".self_attn.v_proj", st, false)) return false;

        std::string q3 = gb.next_blob("q3"), k3 = gb.next_blob("k3"), v3 = gb.next_blob("v3");
        gb.add_reshape_3d(q2, q3, kLlmHeadDim, kLlmHeads, -1);
        gb.add_reshape_3d(k2, k3, kLlmHeadDim, kLlmKvHeads, -1);
        gb.add_reshape_3d(v2, v3, kLlmHeadDim, kLlmKvHeads, -1);

        std::string qp = gb.next_blob("qp"), kp = gb.next_blob("kp"), vp = gb.next_blob("vp");
        gb.add_permute(q3, qp, 2); // (128, S, 32)
        gb.add_permute(k3, kp, 2); // (128, S, 8)
        gb.add_permute(v3, vp, 2); // (128, S, 8)

        std::string qn = gb.next_blob("qn"), kn = gb.next_blob("kn");
        if (!gb.add_rmsnorm(qp, qn, p + ".self_attn.q_norm.weight", st, kLlmHeadDim, kLlmEps)) return false;
        if (!gb.add_rmsnorm(kp, kn, p + ".self_attn.k_norm.weight", st, kLlmHeadDim, kLlmEps)) return false;

        std::string qr = gb.next_blob("qr"), kr = gb.next_blob("kr");
        gb.add_rotary(qn, "in_cos", "in_sin", qr, false);
        gb.add_rotary(kn, "in_cos", "in_sin", kr, false);

        std::string attn3 = gb.next_blob("a3");
        gb.add_sdpa_kvcache(qr, kr, vp, "in_mask",
                            "past_k_" + si, "past_v_" + si,
                            attn3, "out_k_" + si, "out_v_" + si, 0.f);

        std::string attnp = gb.next_blob("ap");
        gb.add_permute(attn3, attnp, 2);
        std::string attn2 = gb.next_blob("a2");
        gb.add_reshape_2d(attnp, attn2, kLlmHeads * kLlmHeadDim, -1);

        std::string o = gb.next_blob("o");
        if (!gb.add_linear(attn2, o, p + ".self_attn.o_proj", st, false)) return false;

        std::string h1 = gb.next_blob("h1");
        gb.add_binaryop(x, o, h1, 0);

        std::string n2 = gb.next_blob("ln2");
        if (!gb.add_rmsnorm(h1, n2, p + ".post_attention_layernorm.weight", st, kLlmHidden, kLlmEps))
            return false;

        std::string gate = gb.next_blob("gate"), up = gb.next_blob("up");
        if (!gb.add_linear(n2, gate, p + ".mlp.gate_proj", st, false)) return false;
        if (!gb.add_linear(n2, up, p + ".mlp.up_proj", st, false)) return false;

        std::string sg = gb.next_blob("sg");
        gb.add_swish(gate, sg);
        std::string mul = gb.next_blob("mul");
        gb.add_binaryop(sg, up, mul, 2);

        std::string down = gb.next_blob("down");
        if (!gb.add_linear(mul, down, p + ".mlp.down_proj", st, false)) return false;

        x = gb.next_blob("h2");
        gb.add_binaryop(h1, down, x, 0);

        if (i < 3) {
            std::string xd = gb.next_blob("hd");
            gb.add_binaryop(x, "in_deep" + std::to_string(i), xd, 0);
            x = xd;
        }
    }

    return gb.add_rmsnorm(x, "out_hidden", "model.language_model.norm.weight", st, kLlmHidden, kLlmEps);
}

bool build_lm_head_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_h"); // (w=2560, h=1)
    const std::string prefix = st.find("lm_head.weight") ? "lm_head" : "model.language_model.embed_tokens";
    return gb.add_linear("in_h", "out_logits", prefix, st, false, 1);
}

int sample_next_token(const float* logits, int vocab,
                      const std::vector<int>& recent_ids,
                      const Qwen3VLGenParams& gp,
                      std::mt19937_64& rng) {
    // Fast O(V) top-k selection without allocating/sorting a 152K index array every token
    auto get_score = [&](int id) -> float { return logits[id]; };
    std::vector<std::pair<float, int>> top;
    const bool greedy = (gp.temperature <= 1e-4f);
    const int k = greedy ? 1 : ((gp.top_k > 0 && gp.top_k < vocab) ? gp.top_k : std::min(vocab, 64));

    // Apply repetition penalty in a tiny temporary patch map for recent tokens only
    std::vector<int> pen_ids;
    std::vector<float> pen_vals;
    if (gp.repetition_penalty > 1.001f && !recent_ids.empty()) {
        const size_t start = recent_ids.size() > 128 ? recent_ids.size() - 128 : 0;
        pen_ids.reserve(recent_ids.size() - start);
        for (size_t i = start; i < recent_ids.size(); i++) {
            int id = recent_ids[i];
            if (id >= 0 && id < vocab &&
                std::find(pen_ids.begin(), pen_ids.end(), id) == pen_ids.end()) {
                pen_ids.push_back(id);
                float v = logits[id];
                pen_vals.push_back(v > 0.f ? (v / gp.repetition_penalty) : (v * gp.repetition_penalty));
            }
        }
    }

    if (greedy) {
        int best_id = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab; i++) {
            float v = get_score(i);
            if (v > best_v) { best_v = v; best_id = i; }
        }
        // Re-check penalized ids in case best_id was penalized
        if (!pen_ids.empty()) {
            best_v = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < vocab; i++) {
                float v = logits[i];
                for (size_t j = 0; j < pen_ids.size(); j++) {
                    if (pen_ids[j] == i) { v = pen_vals[j]; break; }
                }
                if (v > best_v) { best_v = v; best_id = i; }
            }
        }
        return best_id;
    }

    top.reserve((size_t)k + 1);
    float min_top = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if ((int)top.size() >= k && v <= min_top) continue;
        // Only check penalty if this candidate could enter top-k
        for (size_t j = 0; j < pen_ids.size(); j++) {
            if (pen_ids[j] == i) { v = pen_vals[j]; break; }
        }
        if ((int)top.size() < k) {
            top.push_back({v, i});
            if ((int)top.size() == k) {
                std::make_heap(top.begin(), top.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
                min_top = top.front().first;
            }
        } else if (v > min_top) {
            std::pop_heap(top.begin(), top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });
            min_top = top.front().first;
        }
    }
    std::sort(top.begin(), top.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / gp.temperature;
    const float max_s = top[0].first * inv_t;
    std::vector<double> probs(top.size());
    double sum = 0.0;
    for (size_t i = 0; i < top.size(); i++) {
        double p = std::exp((double)top[i].first * inv_t - (double)max_s);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0 || !std::isfinite(sum))
        return top[0].second;

    const double top_p = std::max(0.05, std::min(1.0, (double)gp.top_p));
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < top.size(); i++) {
        probs[i] /= sum;
        cum += probs[i];
        keep = i + 1;
        if (cum >= top_p) break;
    }

    std::uniform_real_distribution<double> uni(0.0, cum);
    double r = uni(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; i++) {
        acc += probs[i];
        if (r <= acc) return top[i].second;
    }
    return top[keep - 1].second;
}

bool root_json_is_closed(const std::string& text, int initial_depth = 0) {
    // Skip any <think>...</think> preamble if present (only when not prefilled inside JSON)
    size_t pos = 0;
    if (initial_depth == 0) {
        size_t th_open = text.find("<think>");
        if (th_open != std::string::npos) {
            size_t th_close = text.find("</think>", th_open + 7);
            if (th_close == std::string::npos) return false;
            pos = th_close + 8;
        }
    }
    bool started = (initial_depth > 0);
    bool in_str = false;
    bool esc = false;
    int depth = initial_depth;
    for (size_t i = pos; i < text.size(); i++) {
        char c = text[i];
        if (in_str) {
            if (esc) { esc = false; }
            else if (c == '\\') { esc = true; }
            else if (c == '"') { in_str = false; }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{') {
            started = true;
            depth++;
        } else if (c == '}' && started) {
            depth--;
            if (depth == 0) return true;
        }
    }
    return false;
}

} // namespace

bool qwen3vl_generate_text(const std::string& te_safetensors_path,
                           const RuntimeConfig& config,
                           const Qwen3VLTokenizer& tokenizer,
                           const std::vector<int>& prompt_ids,
                           const std::vector<PreparedEditImage>& edit_images,
                           const Qwen3VLGenParams& gen_params,
                           std::string& out_text,
                           int* out_num_tokens,
                           double* out_elapsed_ms,
                           const std::function<void(int, int)>& progress_cb,
                           const std::atomic<bool>* cancel_flag,
                           std::string* error) {
    out_text.clear();
    if (out_num_tokens) *out_num_tokens = 0;
    const auto t_start = Clock::now();

    auto is_cancelled = [&]() -> bool {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            if (error) *error = "Enhancement cancelled";
            return true;
        }
        return false;
    };
    if (is_cancelled()) return false;

    SafetensorsFile st;
    if (!st.open(te_safetensors_path, error))
        return false;

    const TensorInfo* emb_info = st.find("model.language_model.embed_tokens.weight");
    if (!emb_info || emb_info->shape.size() != 2 || emb_info->shape[1] != kLlmHidden) {
        if (error) *error = "qwen3vl_generate_text: missing embed_tokens.weight";
        return false;
    }
    const int vocab_size = (int)emb_info->shape[0];
    const bool emb_is_int8 = (emb_info->dtype == TensorDType::I8);
    ComfyQuantInfo emb_qi;
    std::vector<float> emb_scales;
    if (emb_is_int8) {
        st.read_comfy_quant("model.language_model.embed_tokens", emb_qi);
        if (!st.read_f32("model.language_model.embed_tokens.weight_scale", emb_scales)) {
            if (error) *error = "qwen3vl_generate_text: missing embed_tokens.weight_scale";
            return false;
        }
    }

    auto lookup_one_token = [&](int id, ncnn::Mat& out_row) {
        if (id < 0 || id >= vocab_size) id = 0;
        out_row.create(kLlmHidden, 1);
        float* dst = out_row.row(0);
        const uint8_t* raw = st.raw_data(*emb_info);
        if (emb_is_int8) {
            const int8_t* row_i8 = reinterpret_cast<const int8_t*>(raw) + (size_t)id * kLlmHidden;
            const float sc = emb_scales.size() == (size_t)vocab_size ? emb_scales[id] : emb_scales[0];
            for (int c = 0; c < kLlmHidden; c++) dst[c] = (float)row_i8[c] * sc;
            if (emb_qi.convrot)
                convrot256_cpu_inplace(dst, kLlmHidden / 256);
        } else if (emb_info->dtype == TensorDType::BF16) {
            const uint16_t* row_bf16 = reinterpret_cast<const uint16_t*>(raw) + (size_t)id * kLlmHidden;
            for (int c = 0; c < kLlmHidden; c++) dst[c] = bf16_to_f32(row_bf16[c]);
        } else if (emb_info->dtype == TensorDType::F16) {
            const uint16_t* row_f16 = reinterpret_cast<const uint16_t*>(raw) + (size_t)id * kLlmHidden;
            for (int c = 0; c < kLlmHidden; c++) dst[c] = f16_to_f32(row_f16[c]);
        } else {
            const float* row_f32 = reinterpret_cast<const float*>(raw) + (size_t)id * kLlmHidden;
            std::memcpy(dst, row_f32, (size_t)kLlmHidden * sizeof(float));
        }
    };

    // 1. Optional Vision Encoder pass (unloaded before loading 36-layer LLM)
    std::vector<VisionImageFeatures> vis_feats;
    if (!edit_images.empty()) {
        std::vector<float> pos_table;
        if (!st.read_f32("model.visual.pos_embed.weight", pos_table) ||
            pos_table.size() != (size_t)kVisPosSide * kVisPosSide * kVisHidden) {
            if (error) *error = "failed to read model.visual.pos_embed.weight";
            return false;
        }
        GraphBuilder vgb;
        if (!build_vision_graph(st, vgb)) {
            if (error) *error = "failed to build Qwen3-VL vision encoder graph";
            return false;
        }
        ScopedVkAllocators vk_allocs(config);
        ncnn::Net vnet;
        vnet.opt = make_ncnn_option(config, config.low_vram > 0);
        vk_allocs.attach(vnet);
        if (!vgb.load_into(vnet, error))
            return false;

        vis_feats.resize(edit_images.size());
        for (size_t i = 0; i < edit_images.size(); i++) {
            if (is_cancelled()) return false;
            ncnn::Mat patch_m, pos_m, cos_m, sin_m;
            prepare_vision_inputs(edit_images[i], pos_table, patch_m, pos_m, cos_m, sin_m);
            vis_feats[i].merged_tokens = edit_images[i].merged_tokens;
            {
                ncnn::Extractor ex = vnet.create_extractor();
                if (ex.input("in_patch", patch_m) != 0 ||
                    ex.input("in_pos", pos_m) != 0 ||
                    ex.input("in_cos", cos_m) != 0 ||
                    ex.input("in_sin", sin_m) != 0 ||
                    ex.extract("out_merged", vis_feats[i].merged) != 0 ||
                    ex.extract("out_deep0", vis_feats[i].deepstack[0]) != 0 ||
                    ex.extract("out_deep1", vis_feats[i].deepstack[1]) != 0 ||
                    ex.extract("out_deep2", vis_feats[i].deepstack[2]) != 0) {
                    if (error) *error = "vision encoder failed during prompt enhance";
                    return false;
                }
            }
            if (edit_images.size() > 1)
                vk_allocs.clear();
        }
    }
    if (is_cancelled()) return false;

    // 2. Build prefill inputs
    ncnn::Mat pre_embeds, pre_deep[3], pre_cos, pre_sin, pre_mask;
    if (!lookup_embeddings(st, prompt_ids, vis_feats, pre_embeds, pre_deep, error))
        return false;
    vis_feats.clear();
    int next_rope_pos = 0;
    build_llm_mrope_and_mask(prompt_ids, edit_images, pre_cos, pre_sin, pre_mask, &next_rope_pos);

    const int max_new = std::max(1, std::min(2048, gen_params.max_new_tokens));
    const int prefill_len = (int)prompt_ids.size();
    const int max_total_seq = prefill_len + max_new + 4;

    double inv_freq[64];
    for (int i = 0; i < 64; i++)
        inv_freq[i] = 1.0 / std::pow(kLlmRopeTheta, (double)(2 * i) / (double)kLlmHeadDim);

    // 3. Decide VRAM vs host placement for 36-layer LLM + lm_head (~4.2 GB INT8 or ~8.4 GB BF16) + KV cache
    bool llm_host = (config.low_vram > 0);
    bool use_vulkan = false;
#if NCNN_VULKAN
    int gpu_id = config.gpu_id;
    ncnn::VulkanDevice* vkdev = nullptr;
    if (config.use_vulkan && ncnn::get_gpu_count() > 0) {
        if (gpu_id < 0 || gpu_id >= ncnn::get_gpu_count())
            gpu_id = ncnn::get_default_gpu_index();
        vkdev = ncnn::get_gpu_device(gpu_id);
        use_vulkan = (vkdev != nullptr);
    }
    if (use_vulkan && config.low_vram < 0) {
        const TensorInfo* probe = st.find("model.language_model.layers.0.mlp.gate_proj.weight");
        uint64_t est_bytes = (probe && probe->dtype == TensorDType::I8)
            ? 4300ull * 1024 * 1024 : 8600ull * 1024 * 1024;
        uint64_t kv_bytes = (uint64_t)kLlmTotalLayers * 2ull * (uint64_t)max_total_seq * (uint64_t)(kLlmKvHeads * kLlmHeadDim) * 2ull;
        uint64_t reserve = 900ull * 1024 * 1024 + kv_bytes;
        uint64_t budget = query_gpu_budget(config);
        if (est_bytes + reserve > budget)
            llm_host = true;
        fprintf(stderr, "qwen3vl_gen: weights=%s (est=%llu MB, kv=%llu MB, budget=%llu MB)\n",
                llm_host ? "host" : "vram",
                (unsigned long long)(est_bytes >> 20),
                (unsigned long long)(kv_bytes >> 20),
                (unsigned long long)(budget >> 20));
    }
#endif

    GraphBuilder lgb;
    if (!build_llm_gen_graph(st, lgb)) {
        if (error) *error = "failed to build Qwen3-VL autoregressive LLM graph";
        return false;
    }
    GraphBuilder hgb;
    if (!build_lm_head_graph(st, hgb)) {
        if (error) *error = "failed to build Qwen3-VL lm_head graph";
        return false;
    }

    uint64_t seed = gen_params.seed;
    if (seed == 0) {
        std::random_device rd;
        seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    }
    std::mt19937_64 rng(seed);
    std::vector<int> generated_ids;
    generated_ids.reserve((size_t)max_new);

    ncnn::Mat zero_deep(kLlmHidden, 1);
    zero_deep.fill(0.f);

#if NCNN_VULKAN
    if (use_vulkan) {
        // Declare allocators BEFORE Nets and VkMats so destructors run in safe reverse order.
        ncnn::VkBlobAllocator blob_alloc(vkdev);
        ncnn::VkBlobAllocator kv_alloc(vkdev);
        ncnn::VkStagingAllocator staging_alloc(vkdev);
        ncnn::Net lnet;
        ncnn::Net head_net;

        lnet.opt = make_ncnn_option(config, llm_host);
        lnet.set_vulkan_device(gpu_id);
        lnet.opt.blob_vkallocator = &blob_alloc;
        lnet.opt.workspace_vkallocator = &blob_alloc;
        lnet.opt.staging_vkallocator = &staging_alloc;
        if (!lgb.load_into(lnet, error))
            return false;

        head_net.opt = make_ncnn_option(config, llm_host);
        head_net.set_vulkan_device(gpu_id);
        head_net.opt.blob_vkallocator = &blob_alloc;
        head_net.opt.workspace_vkallocator = &blob_alloc;
        head_net.opt.staging_vkallocator = &staging_alloc;
        if (!hgb.load_into(head_net, error))
            return false;

        std::array<ncnn::VkMat, kLlmTotalLayers> kv_k, kv_v;

        auto run_head = [&](const ncnn::Mat& h_row, ncnn::Mat& logits) -> bool {
            ncnn::Extractor hex = head_net.create_extractor();
            if (hex.input("in_h", h_row) != 0 || hex.extract("out_logits", logits) != 0 ||
                logits.w < vocab_size) {
                if (error) *error = "qwen3vl_generate_text: lm_head forward failed";
                return false;
            }
            return true;
        };

        auto run_llm_step = [&](const ncnn::Mat& embeds, const ncnn::Mat deep[3],
                                const ncnn::Mat& cos_m, const ncnn::Mat& sin_m, const ncnn::Mat& mask_m,
                                bool has_past, ncnn::Mat& out_hidden) -> bool {
            std::array<ncnn::VkMat, kLlmTotalLayers> next_k, next_v;
            {
                ncnn::VkCompute cmd(vkdev);
                ncnn::Extractor ex = lnet.create_extractor();
                ex.set_kvcache_vkallocator(&kv_alloc);
                ex.set_kvcache_max_seqlen_hint(max_total_seq);
                ex.set_blob_vkallocator(&blob_alloc);
                ex.set_workspace_vkallocator(&blob_alloc);
                ex.set_staging_vkallocator(&staging_alloc);

                int ret = ex.input("in_embeds", embeds) |
                          ex.input("in_cos", cos_m) |
                          ex.input("in_sin", sin_m) |
                          ex.input("in_mask", mask_m) |
                          ex.input("in_deep0", deep[0]) |
                          ex.input("in_deep1", deep[1]) |
                          ex.input("in_deep2", deep[2]);
                if (has_past) {
                    for (int i = 0; i < kLlmTotalLayers; i++) {
                        const std::string si = std::to_string(i);
                        ret |= ex.input(("past_k_" + si).c_str(), kv_k[i]);
                        ret |= ex.input(("past_v_" + si).c_str(), kv_v[i]);
                        kv_k[i].release();
                        kv_v[i].release();
                    }
                }
                if (ret != 0) {
                    if (error) *error = "qwen3vl_generate_text: LLM input failed";
                    return false;
                }

                ncnn::VkMat hidden_vk;
                if (ex.extract("out_hidden", hidden_vk, cmd) != 0 || hidden_vk.empty()) {
                    if (error) *error = "qwen3vl_generate_text: LLM hidden extract failed";
                    return false;
                }
                for (int i = 0; i < kLlmTotalLayers; i++) {
                    const std::string si = std::to_string(i);
                    if (ex.extract(("out_k_" + si).c_str(), next_k[i], cmd) != 0 ||
                        ex.extract(("out_v_" + si).c_str(), next_v[i], cmd) != 0) {
                        if (error) *error = "qwen3vl_generate_text: KV extract failed at layer " + si;
                        return false;
                    }
                }
                cmd.record_download(hidden_vk, out_hidden, lnet.opt);
                if (cmd.submit_and_wait() != 0) {
                    if (error) *error = "qwen3vl_generate_text: Vulkan submit failed";
                    return false;
                }
            }
            for (int i = 0; i < kLlmTotalLayers; i++) {
                kv_k[i] = next_k[i];
                kv_v[i] = next_v[i];
            }
            return true;
        };

        // Prefill
        ncnn::Mat pre_hidden;
        if (!run_llm_step(pre_embeds, pre_deep, pre_cos, pre_sin, pre_mask, false, pre_hidden))
            return false;
        // Free prefill activation slabs immediately (KV cache lives safely in kv_alloc!)
        blob_alloc.clear();
        pre_embeds.release();
        for (int k = 0; k < 3; k++) pre_deep[k].release();
        pre_cos.release(); pre_sin.release(); pre_mask.release();

        ncnn::Mat last_h(kLlmHidden, 1);
        std::memcpy(last_h.row(0), pre_hidden.row(prefill_len - 1), (size_t)kLlmHidden * sizeof(float));
        pre_hidden.release();

        ncnn::Mat logits;
        if (!run_head(last_h, logits))
            return false;
        int next_id = sample_next_token(logits.row(0), vocab_size, generated_ids, gen_params, rng);

        // Autoregressive decode loop
        int past_len = prefill_len;
        ncnn::Mat dec_deep[3] = {zero_deep, zero_deep, zero_deep};
        ncnn::Mat dec_cos(kLlmHeadDim / 2, 1), dec_sin(kLlmHeadDim / 2, 1);

        for (int step = 0; step < max_new; step++) {
            if (is_cancelled()) return false;
            if (next_id == kTokenImEnd || next_id == kTokenEndOfText)
                break;

            generated_ids.push_back(next_id);
            if (progress_cb && ((step & 7) == 0 || step + 1 == max_new))
                progress_cb((int)generated_ids.size(), max_new);

            if (gen_params.stop_on_json_close && generated_ids.size() >= 12) {
                std::string partial = tokenizer.decode(generated_ids, false);
                if (root_json_is_closed(partial, gen_params.json_initial_depth))
                    break;
            }
            if (step + 1 >= max_new)
                break;

            ncnn::Mat dec_emb;
            lookup_one_token(next_id, dec_emb);
            float* cp = dec_cos.row(0);
            float* sp = dec_sin.row(0);
            const double pos = (double)(next_rope_pos++);
            for (int i = 0; i < 64; i++) {
                double ang = pos * inv_freq[i];
                cp[i] = (float)std::cos(ang);
                sp[i] = (float)std::sin(ang);
            }
            ncnn::Mat dec_mask(past_len + 1, 1);
            dec_mask.fill(0.f);

            ncnn::Mat dec_hidden;
            if (!run_llm_step(dec_emb, dec_deep, dec_cos, dec_sin, dec_mask, true, dec_hidden))
                return false;
            past_len++;

            if (!run_head(dec_hidden, logits))
                return false;
            next_id = sample_next_token(logits.row(0), vocab_size, generated_ids, gen_params, rng);
        }

        for (int i = 0; i < kLlmTotalLayers; i++) {
            kv_k[i].release();
            kv_v[i].release();
        }
        kv_alloc.clear();
        blob_alloc.clear();
        staging_alloc.clear();
    } else
#endif
    {
        // CPU path with native ncnn SDPA KV-cache
        ncnn::UnlockedPoolAllocator cpu_kv_alloc;
        ncnn::Net lnet;
        ncnn::Net head_net;
        lnet.opt = make_ncnn_option(config, false);
        lnet.opt.use_vulkan_compute = false;
        if (!lgb.load_into(lnet, error))
            return false;
        head_net.opt = make_ncnn_option(config, false);
        head_net.opt.use_vulkan_compute = false;
        if (!hgb.load_into(head_net, error))
            return false;

        std::array<ncnn::Mat, kLlmTotalLayers> kv_k, kv_v;
        auto run_head = [&](const ncnn::Mat& h_row, ncnn::Mat& logits) -> bool {
            ncnn::Extractor hex = head_net.create_extractor();
            if (hex.input("in_h", h_row) != 0 || hex.extract("out_logits", logits) != 0 || logits.w < vocab_size) {
                if (error) *error = "qwen3vl_generate_text: CPU lm_head failed";
                return false;
            }
            return true;
        };
        auto run_llm_step = [&](const ncnn::Mat& embeds, const ncnn::Mat deep[3],
                                const ncnn::Mat& cos_m, const ncnn::Mat& sin_m, const ncnn::Mat& mask_m,
                                bool has_past, ncnn::Mat& out_hidden) -> bool {
            ncnn::Extractor ex = lnet.create_extractor();
            ex.set_kvcache_allocator(&cpu_kv_alloc);
            ex.set_kvcache_max_seqlen_hint(max_total_seq);
            int ret = ex.input("in_embeds", embeds) |
                      ex.input("in_cos", cos_m) |
                      ex.input("in_sin", sin_m) |
                      ex.input("in_mask", mask_m) |
                      ex.input("in_deep0", deep[0]) |
                      ex.input("in_deep1", deep[1]) |
                      ex.input("in_deep2", deep[2]);
            if (has_past) {
                for (int i = 0; i < kLlmTotalLayers; i++) {
                    const std::string si = std::to_string(i);
                    ret |= ex.input(("past_k_" + si).c_str(), kv_k[i]);
                    ret |= ex.input(("past_v_" + si).c_str(), kv_v[i]);
                    kv_k[i].release();
                    kv_v[i].release();
                }
            }
            if (ret != 0 || ex.extract("out_hidden", out_hidden) != 0) {
                if (error) *error = "qwen3vl_generate_text: CPU LLM step failed";
                return false;
            }
            for (int i = 0; i < kLlmTotalLayers; i++) {
                const std::string si = std::to_string(i);
                if (ex.extract(("out_k_" + si).c_str(), kv_k[i]) != 0 ||
                    ex.extract(("out_v_" + si).c_str(), kv_v[i]) != 0) {
                    if (error) *error = "qwen3vl_generate_text: CPU KV extract failed";
                    return false;
                }
            }
            return true;
        };

        ncnn::Mat pre_hidden;
        if (!run_llm_step(pre_embeds, pre_deep, pre_cos, pre_sin, pre_mask, false, pre_hidden))
            return false;
        ncnn::Mat last_h(kLlmHidden, 1);
        std::memcpy(last_h.row(0), pre_hidden.row(prefill_len - 1), (size_t)kLlmHidden * sizeof(float));
        ncnn::Mat logits;
        if (!run_head(last_h, logits))
            return false;
        int next_id = sample_next_token(logits.row(0), vocab_size, generated_ids, gen_params, rng);

        int past_len = prefill_len;
        ncnn::Mat dec_deep[3] = {zero_deep, zero_deep, zero_deep};
        ncnn::Mat dec_cos(kLlmHeadDim / 2, 1), dec_sin(kLlmHeadDim / 2, 1);
        for (int step = 0; step < max_new; step++) {
            if (is_cancelled()) return false;
            if (next_id == kTokenImEnd || next_id == kTokenEndOfText)
                break;
            generated_ids.push_back(next_id);
            if (progress_cb && ((step & 7) == 0 || step + 1 == max_new))
                progress_cb((int)generated_ids.size(), max_new);
            if (gen_params.stop_on_json_close && generated_ids.size() >= 12) {
                std::string partial = tokenizer.decode(generated_ids, false);
                if (root_json_is_closed(partial, gen_params.json_initial_depth))
                    break;
            }
            if (step + 1 >= max_new)
                break;
            ncnn::Mat dec_emb;
            lookup_one_token(next_id, dec_emb);
            float* cp = dec_cos.row(0);
            float* sp = dec_sin.row(0);
            const double pos = (double)(next_rope_pos++);
            for (int i = 0; i < 64; i++) {
                double ang = pos * inv_freq[i];
                cp[i] = (float)std::cos(ang);
                sp[i] = (float)std::sin(ang);
            }
            ncnn::Mat dec_mask(past_len + 1, 1);
            dec_mask.fill(0.f);
            ncnn::Mat dec_hidden;
            if (!run_llm_step(dec_emb, dec_deep, dec_cos, dec_sin, dec_mask, true, dec_hidden))
                return false;
            past_len++;
            if (!run_head(dec_hidden, logits))
                return false;
            next_id = sample_next_token(logits.row(0), vocab_size, generated_ids, gen_params, rng);
        }
    }

    st.close();
    trim_host_memory();

    out_text = tokenizer.decode(generated_ids, true);
    if (out_num_tokens) *out_num_tokens = (int)generated_ids.size();
    if (out_elapsed_ms) *out_elapsed_ms = ms_since(t_start);
    return true;
}

} // namespace fibo2
