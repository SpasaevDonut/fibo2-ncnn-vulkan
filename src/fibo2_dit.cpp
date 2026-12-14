#include "fibo2_dit.h"

#include "graph_builder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#if NCNN_VULKAN
#include "gpu.h"
#endif

namespace fibo2 {

namespace {

constexpr int kInChannels = 128;
constexpr int kDim = 3584;
constexpr int kHeads = 28;
constexpr int kHeadDim = 128;
constexpr int kLayers = 44;
constexpr int kRefinerLayers = 2;
constexpr int kInjectionLayers[5] = {6, 14, 22, 30, 38};
constexpr int kPerceiverLayers = 2;
constexpr int kMaxGistTokens = 512;
constexpr int kFfnDim = 9728;
constexpr float kNormEps = 1e-5f;
constexpr float kFinalNormEps = 1e-6f;
constexpr int kRopeAxes[3] = {32, 48, 48};
constexpr double kRopeTheta = 256.0;
constexpr int kBlocksPerChunk = 4; // 4 blocks per resident VRAM chunk (~660 MB)
constexpr int kBlocksPerStreamChunk = 1; // 1 block per streamed chunk (~165 MB), double-buffered async on queueT!

int injection_slot_for_layer(int layer_idx) {
    for (int j = 0; j < 5; j++) {
        if (kInjectionLayers[j] == layer_idx) return j;
    }
    return -1;
}

void encode_split_bf16_safe(int noisy_start, int noisy_end, ncnn::Mat& out_split) {
    out_split.create(4);
    float* p = out_split;
    p[0] = (float)(noisy_start / 256);
    p[1] = (float)(noisy_start % 256);
    p[2] = (float)(noisy_end / 256);
    p[3] = (float)(noisy_end % 256);
}

void build_3d_axial_rope(int num_gist,
                         int H, int W,
                         const std::vector<ncnn::Mat>& ref_latents,
                         ncnn::Mat& cos_all, ncnn::Mat& sin_all,
                         ncnn::Mat& cos_img, ncnn::Mat& sin_img) {
    int total_img = H * W;
    for (const auto& ref : ref_latents)
        total_img += ref.h * ref.w;
    const int total_seq = num_gist + total_img;

    cos_all.create(kHeadDim / 2, total_seq);
    sin_all.create(kHeadDim / 2, total_seq);

    // Precompute omega for each axis: axes_dim = [32, 48, 48], theta = 256.0
    double omega0[16], omega1[24], omega2[24];
    for (int i = 0; i < 16; i++)
        omega0[i] = 1.0 / std::pow(kRopeTheta, (double)(2 * i) / 32.0);
    for (int i = 0; i < 24; i++)
        omega1[i] = 1.0 / std::pow(kRopeTheta, (double)(2 * i) / 48.0);
    for (int i = 0; i < 24; i++)
        omega2[i] = 1.0 / std::pow(kRopeTheta, (double)(2 * i) / 48.0);

    auto write_pos = [&](int row, double pt, double py, double px) {
        float* cp = cos_all.row(row);
        float* sp = sin_all.row(row);
        for (int i = 0; i < 16; i++) {
            double a = pt * omega0[i];
            cp[i] = (float)std::cos(a);
            sp[i] = (float)std::sin(a);
        }
        for (int i = 0; i < 24; i++) {
            double a = py * omega1[i];
            cp[16 + i] = (float)std::cos(a);
            sp[16 + i] = (float)std::sin(a);
        }
        for (int i = 0; i < 24; i++) {
            double a = px * omega2[i];
            cp[40 + i] = (float)std::cos(a);
            sp[40 + i] = (float)std::sin(a);
        }
    };

    // Gist tokens: (t = 1..num_gist, y = 0, x = 0)
    for (int g = 0; g < num_gist; g++)
        write_pos(g, (double)(g + 1), 0.0, 0.0);

    // Target image tokens: plane = max_gist_tokens + 1 = 513
    const double plane = (double)(kMaxGistTokens + 1);
    int cursor = num_gist;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++)
            write_pos(cursor++, plane, (double)y, (double)x);
    }

    // Reference images: plane + 1 + k
    for (size_t k = 0; k < ref_latents.size(); k++) {
        const double ref_plane = plane + 1.0 + (double)k;
        const int rh = ref_latents[k].h;
        const int rw = ref_latents[k].w;
        for (int y = 0; y < rh; y++) {
            for (int x = 0; x < rw; x++)
                write_pos(cursor++, ref_plane, (double)y, (double)x);
        }
    }

    // Slice image-only RoPE (rows num_gist .. total_seq-1) for noise_refiner
    cos_img.create(kHeadDim / 2, total_img);
    sin_img.create(kHeadDim / 2, total_img);
    for (int r = 0; r < total_img; r++) {
        std::memcpy(cos_img.row(r), cos_all.row(num_gist + r), (size_t)(kHeadDim / 2) * sizeof(float));
        std::memcpy(sin_img.row(r), sin_all.row(num_gist + r), (size_t)(kHeadDim / 2) * sizeof(float));
    }
}

bool emit_ffn(GraphBuilder& gb, const SafetensorsFile& st,
              const std::string& in_blob, const std::string& out_blob,
              const std::string& prefix) {
    if (st.find(prefix + ".w13.weight") != nullptr) {
        const TensorInfo* w13_info = st.find(prefix + ".w13.weight");
        const int ffn_hidden = (int)(w13_info->shape[0] / 2);
        bool w13_rot = false, w13_pc = false;
        bool w13_fuse = gb.linear_can_fuse_int8(prefix + ".w13", st, w13_rot, w13_pc);
        bool w2_rot = false, w2_pc = false;
        bool w2_fuse = gb.linear_can_fuse_int8(prefix + ".w2", st, w2_rot, w2_pc);
        const bool fuse_swg = w2_fuse && w2_rot && (ffn_hidden % 256 == 0);

        std::string w13 = gb.next_blob("w13");
        std::vector<float> w13_rel;
        if (!gb.add_linear_fused(in_blob, w13, prefix + ".w13", st, false, w13_fuse && w13_pc && fuse_swg, &w13_rel))
            return false;
        std::string act = gb.next_blob("swg");
        if (fuse_swg) {
            gb.add_swiglu_convrot(w13, act, ffn_hidden, w13_rel);
            return gb.add_linear_fused(act, out_blob, prefix + ".w2", st, true, false);
        }
        gb.add_swiglu(w13, act);
        return gb.add_linear(act, out_blob, prefix + ".w2", st, false, 1);
    }
    std::string w1 = gb.next_blob("w1"), w3 = gb.next_blob("w3");
    if (!gb.add_linear(in_blob, w1, prefix + ".w1", st, false, 1)) return false;
    if (!gb.add_linear(in_blob, w3, prefix + ".w3", st, false, 1)) return false;
    std::string s1 = gb.next_blob("s1");
    gb.add_swish(w1, s1);
    std::string mul = gb.next_blob("fmul");
    gb.add_binaryop(s1, w3, mul, 2);
    return gb.add_linear(mul, out_blob, prefix + ".w2", st, false, 1);
}

bool emit_no_rope_attention(GraphBuilder& gb, const SafetensorsFile& st,
                            const std::string& q_in, const std::string& kv_in,
                            const std::string& out_blob, const std::string& prefix) {
    std::string q2 = gb.next_blob("pq");
    if (!gb.add_linear(q_in, q2, prefix + ".to_q", st, false, 1)) return false;
    std::string kv2 = gb.next_blob("pkv");
    if (!gb.add_linear(kv_in, kv2, prefix + ".to_kv", st, false, 1)) return false;

    std::string k2 = gb.next_blob("pk"), v2 = gb.next_blob("pv");
    gb.add_slice(kv2, {k2, v2}, {kDim, kDim}, 1);

    std::string q3 = gb.next_blob("pq3"), k3 = gb.next_blob("pk3"), v3 = gb.next_blob("pv3");
    gb.add_reshape_3d(q2, q3, kHeadDim, kHeads, -1);
    gb.add_reshape_3d(k2, k3, kHeadDim, kHeads, -1);
    gb.add_reshape_3d(v2, v3, kHeadDim, kHeads, -1);

    std::string qp = gb.next_blob("pqp"), kp = gb.next_blob("pkp"), vp = gb.next_blob("pvp");
    gb.add_permute(q3, qp, 2); // (128, S, 28)
    gb.add_permute(k3, kp, 2);
    gb.add_permute(v3, vp, 2);

    std::string qn = gb.next_blob("pqn"), kn = gb.next_blob("pkn");
    if (!gb.add_rmsnorm(qp, qn, prefix + ".norm_q.weight", st, kHeadDim, kNormEps)) return false;
    if (!gb.add_rmsnorm(kp, kn, prefix + ".norm_k.weight", st, kHeadDim, kNormEps)) return false;

    std::string a2 = gb.next_blob("pa2");
    gb.add_fibo_flash_attn(qn, kn, vp, "", "", a2, true, 0.f);

    return gb.add_linear(a2, out_blob, prefix + ".to_out", st, false, 1);
}

bool emit_dit_block(GraphBuilder& gb, const SafetensorsFile& st,
                    const std::string& x_in, const std::string& x_out,
                    const std::string& cos_blob, const std::string& sin_blob,
                    const std::string& adaln_blob, const std::string& split_blob,
                    const std::string& prefix,
                    const std::string& cross_k_blob = "",
                    const std::string& cross_v_blob = "",
                    const std::string& kref_in = "",
                    const std::string& vref_in = "",
                    const std::string& ref_marker_blob = "",
                    const std::string& cap_k_out = "",
                    const std::string& cap_v_out = "") {
    // adaLN_modulation(adaln_input) -> 4 chunks of 3584 (elempack=1)
    std::string ada = gb.next_blob("ada");
    if (!gb.add_linear(adaln_blob, ada, prefix + ".adaLN_modulation.0", st, true, 1))
        return false;
    std::string scale_msa = gb.next_blob("smsa");
    std::string gate_msa = gb.next_blob("gmsa");
    std::string scale_mlp = gb.next_blob("smlp");
    std::string gate_mlp = gb.next_blob("gmlp");
    gb.add_slice(ada, {scale_msa, gate_msa, scale_mlp, gate_mlp}, {kDim, kDim, kDim, kDim}, 1);

    // 1. Fused Self-Attention branch:
    //    FiboNormModRot -> Gemm_i8(qkv, 12=1) -> FiboQKVPrep -> [lazy FiboSliceTail] -> FiboFlashAttn(out_2d=1)
    //    -> Gemm_i8(out, 12=1) -> FiboNormGateRes
    bool qkv_rot = false, qkv_pc = false;
    const bool qkv_fuse = gb.linear_can_fuse_int8(prefix + ".attention.qkv", st, qkv_rot, qkv_pc);
    std::string am1 = gb.next_blob("am1");
    if (!gb.add_fibo_norm_mod_rot(x_in, scale_msa, split_blob, am1,
                                  prefix + ".attention_norm1.weight", st, kDim, kNormEps, qkv_fuse && qkv_rot))
        return false;

    std::string qkv = gb.next_blob("qkv");
    std::vector<float> qkv_rel;
    if (!gb.add_linear_fused(am1, qkv, prefix + ".attention.qkv", st,
                             qkv_fuse && qkv_rot, qkv_fuse && qkv_pc, &qkv_rel))
        return false;

    std::string qr = gb.next_blob("qr"), kr = gb.next_blob("kr"), vp = gb.next_blob("vp");
    if (!gb.add_fibo_qkv_prep(qkv, cos_blob, sin_blob, qr, kr, vp,
                              prefix + ".attention.q_norm.weight", prefix + ".attention.k_norm.weight",
                              st, kHeads, kHeadDim, kNormEps, qkv_rel))
        return false;

    if (!cap_k_out.empty() && !cap_v_out.empty() && !ref_marker_blob.empty()) {
        gb.add_fibo_slice_tail(kr, ref_marker_blob, cap_k_out);
        gb.add_fibo_slice_tail(vp, ref_marker_blob, cap_v_out);
    }

    std::string a2 = gb.next_blob("a2");
    gb.add_fibo_flash_attn(qr, kr, vp, kref_in, vref_in, a2, true, 0.f);

    bool out_rot = false, out_pc = false;
    const bool out_fuse = gb.linear_can_fuse_int8(prefix + ".attention.out", st, out_rot, out_pc);
    std::string ao = gb.next_blob("ao");
    std::vector<float> out_rel;
    if (!gb.add_linear_fused(a2, ao, prefix + ".attention.out", st, false, out_fuse && out_pc, &out_rel))
        return false;

    std::string x1 = gb.next_blob("x1");
    if (!gb.add_fibo_norm_gateres(x_in, ao, gate_msa, split_blob, x1,
                                  prefix + ".attention_norm2.weight", st, kDim, kNormEps, out_rel))
        return false;

    // 2. Optional Cross-Attention branch (injection layers {6, 14, 22, 30, 38}) using precomputed K,V
    std::string x_cur = x1;
    if (!cross_k_blob.empty() && !cross_v_blob.empty()) {
        std::string cn1 = gb.next_blob("cn1");
        if (!gb.add_rmsnorm(x_cur, cn1, prefix + ".cross_attn_norm1.weight", st, kDim, kNormEps)) return false;
        std::string cq2 = gb.next_blob("cq2");
        if (!gb.add_linear(cn1, cq2, prefix + ".cross_attention.to_q", st, false, 1)) return false;
        std::string cq3 = gb.next_blob("cq3");
        gb.add_reshape_3d(cq2, cq3, kHeadDim, kHeads, -1);
        std::string cqp = gb.next_blob("cqp");
        gb.add_permute(cq3, cqp, 2);
        std::string cqn = gb.next_blob("cqn");
        if (!gb.add_rmsnorm(cqp, cqn, prefix + ".cross_attention.norm_q.weight", st, kHeadDim, kNormEps)) return false;

        std::string ca2 = gb.next_blob("ca2");
        gb.add_fibo_flash_attn(cqn, cross_k_blob, cross_v_blob, "", "", ca2, true, 0.f);

        bool co_rot = false, co_pc = false;
        const bool co_fuse = gb.linear_can_fuse_int8(prefix + ".cross_attention.to_out", st, co_rot, co_pc);
        std::string cao = gb.next_blob("cao");
        std::vector<float> co_rel;
        if (!gb.add_linear_fused(ca2, cao, prefix + ".cross_attention.to_out", st, false, co_fuse && co_pc, &co_rel))
            return false;

        const TensorInfo* g_info = st.find(prefix + ".cross_attn_gate");
        if (!g_info || g_info->numel() != 1) {
            fprintf(stderr, "Fibo2DiT: missing %s.cross_attn_gate\n", prefix.c_str());
            return false;
        }
        std::vector<float> g_val;
        if (!st.read_f32(prefix + ".cross_attn_gate", g_val) || g_val.empty()) {
            fprintf(stderr, "Fibo2DiT: failed reading %s.cross_attn_gate\n", prefix.c_str());
            return false;
        }
        std::string x2 = gb.next_blob("x2");
        if (!gb.add_fibo_norm_gateres(x_cur, cao, "", "", x2,
                                      prefix + ".cross_attn_norm2.weight", st, kDim, kNormEps, co_rel, true, g_val[0]))
            return false;
        x_cur = x2;
    }

    // 3. Fused FFN branch:
    //    FiboNormModRot -> Gemm_i8(w13, 12=1) -> SwiGLUConvRot -> Gemm_i8(w2, 12=1) -> FiboNormGateRes
    const TensorInfo* w13_info = st.find(prefix + ".feed_forward.w13.weight");
    if (w13_info != nullptr) {
        const int ffn_hidden = (int)(w13_info->shape[0] / 2);
        bool w13_rot = false, w13_pc = false;
        const bool w13_fuse = gb.linear_can_fuse_int8(prefix + ".feed_forward.w13", st, w13_rot, w13_pc);
        bool w2_rot = false, w2_pc = false;
        const bool w2_fuse = gb.linear_can_fuse_int8(prefix + ".feed_forward.w2", st, w2_rot, w2_pc);
        const bool fuse_swg = w2_fuse && w2_rot && (ffn_hidden % 256 == 0);

        std::string fm1 = gb.next_blob("fm1");
        if (!gb.add_fibo_norm_mod_rot(x_cur, scale_mlp, split_blob, fm1,
                                      prefix + ".ffn_norm1.weight", st, kDim, kNormEps, w13_fuse && w13_rot))
            return false;

        std::string w13 = gb.next_blob("w13");
        std::vector<float> w13_rel;
        if (!gb.add_linear_fused(fm1, w13, prefix + ".feed_forward.w13", st,
                                 w13_fuse && w13_rot, w13_fuse && w13_pc && fuse_swg, &w13_rel))
            return false;

        std::string swg = gb.next_blob("swg");
        if (fuse_swg)
            gb.add_swiglu_convrot(w13, swg, ffn_hidden, w13_rel);
        else
            gb.add_swiglu(w13, swg);

        std::string fo = gb.next_blob("fo");
        std::vector<float> w2_rel;
        if (!gb.add_linear_fused(swg, fo, prefix + ".feed_forward.w2", st,
                                 fuse_swg, w2_fuse && w2_pc, &w2_rel))
            return false;

        return gb.add_fibo_norm_gateres(x_cur, fo, gate_mlp, split_blob, x_out,
                                        prefix + ".ffn_norm2.weight", st, kDim, kNormEps, w2_rel);
    }

    // Fallback for split w1/w3 checkpoints
    std::string fm1 = gb.next_blob("fm1");
    if (!gb.add_fibo_norm_mod_rot(x_cur, scale_mlp, split_blob, fm1,
                                  prefix + ".ffn_norm1.weight", st, kDim, kNormEps, false))
        return false;
    std::string fo = gb.next_blob("fo");
    if (!emit_ffn(gb, st, fm1, fo, prefix + ".feed_forward")) return false;
    return gb.add_fibo_norm_gateres(x_cur, fo, gate_mlp, split_blob, x_out,
                                    prefix + ".ffn_norm2.weight", st, kDim, kNormEps);
}

bool build_perceiver_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_q");   // (w=3584, h=num_gist)
    gb.add_input("in_ctx"); // (w=7680, h=text_len)

    std::string x = "in_q";
    for (int l = 0; l < kPerceiverLayers; l++) {
        const std::string p = "perceiver.layers." + std::to_string(l);

        // Cross-attention
        std::string cn = gb.next_blob("pcn");
        if (!gb.add_rmsnorm(x, cn, p + ".cross_attn_norm.weight", st, kDim, kNormEps)) return false;
        std::string co = gb.next_blob("pco");
        if (!emit_no_rope_attention(gb, st, cn, "in_ctx", co, p + ".cross_attention")) return false;
        std::string x1 = gb.next_blob("px1");
        gb.add_binaryop(x, co, x1, 0);

        // Self-attention
        std::string sn = gb.next_blob("psn");
        if (!gb.add_rmsnorm(x1, sn, p + ".self_attn_norm.weight", st, kDim, kNormEps)) return false;
        std::string so = gb.next_blob("pso");
        if (!emit_no_rope_attention(gb, st, sn, sn, so, p + ".self_attention")) return false;
        std::string x2 = gb.next_blob("px2");
        gb.add_binaryop(x1, so, x2, 0);

        // FFN
        std::string fn = gb.next_blob("pfn");
        if (!gb.add_rmsnorm(x2, fn, p + ".ffn_norm.weight", st, kDim, kNormEps)) return false;
        std::string fo = gb.next_blob("pfo");
        if (!emit_ffn(gb, st, fn, fo, p + ".ffn")) return false;
        x = gb.next_blob("px3");
        gb.add_binaryop(x2, fo, x, 0);
    }

    return gb.add_rmsnorm(x, "out_gist", "perceiver.norm_out.weight", st, kDim, kNormEps);
}

bool build_kv_proj_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    for (int j = 0; j < 5; j++) {
        const std::string in_name = "in_b" + std::to_string(j);
        gb.add_input(in_name);
        const std::string p = "layers." + std::to_string(kInjectionLayers[j]) + ".cross_attention";
        std::string kv2 = gb.next_blob("ckv");
        if (!gb.add_linear(in_name, kv2, p + ".to_kv", st, false)) return false;
        std::string k2 = gb.next_blob("ck2"), v2 = gb.next_blob("cv2");
        gb.add_slice(kv2, {k2, v2}, {kDim, kDim}, 1);
        std::string k3 = gb.next_blob("ck3"), v3 = gb.next_blob("cv3");
        gb.add_reshape_3d(k2, k3, kHeadDim, kHeads, -1);
        gb.add_reshape_3d(v2, v3, kHeadDim, kHeads, -1);
        std::string kp = gb.next_blob("ckp");
        gb.add_permute(k3, kp, 2); // (128, text_len, 28)
        if (!gb.add_rmsnorm(kp, "out_k" + std::to_string(j), p + ".norm_k.weight", st, kHeadDim, kNormEps))
            return false;
        gb.add_permute(v3, "out_v" + std::to_string(j), 2);
    }
    return true;
}

bool build_refiner_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_tokens");     // (w=128, h=n_img [+ n_ref])
    gb.add_input("in_cos");        // (w=64,  h=n_img [+ n_ref])
    gb.add_input("in_sin");        // (w=64,  h=n_img [+ n_ref])
    gb.add_input("in_adaln");      // (w=256, h=2)
    gb.add_input("in_split");      // (w=4)
    gb.add_input("in_ref_marker"); // (w=n_ref) only used when extracting cap_k/v
    for (int i = 0; i < kRefinerLayers; i++) {
        gb.add_input("in_kref_" + std::to_string(i));
        gb.add_input("in_vref_" + std::to_string(i));
    }

    std::string x = gb.next_blob("xemb");
    if (!gb.add_linear("in_tokens", x, "x_embedder", st, true, 1)) return false;

    for (int i = 0; i < kRefinerLayers; i++) {
        std::string next_x = (i + 1 == kRefinerLayers) ? "out_img" : gb.next_blob("ref");
        const std::string si = std::to_string(i);
        if (!emit_dit_block(gb, st, x, next_x, "in_cos", "in_sin", "in_adaln", "in_split",
                            "noise_refiner." + si, "", "",
                            "in_kref_" + si, "in_vref_" + si,
                            "in_ref_marker", "cap_k_" + si, "cap_v_" + si))
            return false;
        x = next_x;
    }
    return true;
}

bool build_chunk_graph(const SafetensorsFile& st, GraphBuilder& gb,
                       int start_layer, int end_layer,
                       std::vector<int>& out_inj_indices) {
    out_inj_indices.clear();
    gb.add_input("in_x");          // (w=3584, h=total_seq)
    gb.add_input("in_cos");        // (w=64,   h=total_seq)
    gb.add_input("in_sin");        // (w=64,   h=total_seq)
    gb.add_input("in_adaln");      // (w=256,  h=2)
    gb.add_input("in_split");      // (w=4)
    gb.add_input("in_ref_marker"); // (w=n_ref) only used when extracting cap_k/v

    for (int i = start_layer; i < end_layer; i++) {
        const std::string si = std::to_string(i);
        gb.add_input("in_kref_" + si);
        gb.add_input("in_vref_" + si);
        int slot = injection_slot_for_layer(i);
        if (slot >= 0) {
            out_inj_indices.push_back(slot);
            gb.add_input("in_ck" + std::to_string(slot));
            gb.add_input("in_cv" + std::to_string(slot));
        }
    }

    std::string x = "in_x";
    for (int i = start_layer; i < end_layer; i++) {
        const std::string si = std::to_string(i);
        int slot = injection_slot_for_layer(i);
        std::string ck = slot >= 0 ? ("in_ck" + std::to_string(slot)) : "";
        std::string cv = slot >= 0 ? ("in_cv" + std::to_string(slot)) : "";
        std::string next_x = (i + 1 == end_layer) ? "out_x" : gb.next_blob("blk");
        if (!emit_dit_block(gb, st, x, next_x, "in_cos", "in_sin", "in_adaln", "in_split",
                            "layers." + si, ck, cv,
                            "in_kref_" + si, "in_vref_" + si,
                            "in_ref_marker", "cap_k_" + si, "cap_v_" + si))
            return false;
        x = next_x;
    }
    return true;
}

bool build_final_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_x");     // (w=3584, h=n_img)
    gb.add_input("in_adaln"); // (w=256,  h=1)

    std::string act = gb.next_blob("fsilu");
    gb.add_swish("in_adaln", act);
    std::string scale = gb.next_blob("fsc");
    if (!gb.add_linear(act, scale, "final_layer.adaLN_modulation.1", st, true)) return false;

    std::string ln = gb.next_blob("fln");
    if (!gb.add_layernorm("in_x", ln, "", "", st, kDim, kFinalNormEps, false)) return false;

    std::string mod = gb.next_blob("fmod");
    gb.add_fibo_modulate(ln, scale, "", mod);

    return gb.add_linear(mod, "out_tokens", "final_layer.linear", st, true);
}

double estimate_gb_weight_mb(const GraphBuilder& gb) {
    size_t bytes = 0;
    for (const auto& c : gb.chunks())
        bytes += c.size();
    return (double)bytes / (1024.0 * 1024.0);
}

void quantize_kv_mat(const ncnn::Mat& src, QuantizedKVMat& dst) {
    dst.w = src.w;
    dst.h = src.h;
    dst.c = src.c;
    dst.is_bf16 = (src.elemsize == 2u);
    const int W = src.w;
    const int H = src.h;
    const int C = src.c;
    const int rows = C * H;
    dst.q.resize((size_t)rows * W);
    dst.scales.resize((size_t)rows);

    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < rows; idx++) {
        const int ci = idx / H;
        const int r = idx % H;
        int8_t* qrow = dst.q.data() + (size_t)idx * W;
        float amax = 0.0f;
        if (dst.is_bf16) {
            const uint16_t* srow = src.channel(ci).row<const uint16_t>(r);
            for (int k = 0; k < W; k++) {
                float v = std::fabs(bf16_to_f32(srow[k]));
                if (v > amax) amax = v;
            }
            const float scale = amax / 127.0f;
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            dst.scales[idx] = scale;
            for (int k = 0; k < W; k++) {
                float s = bf16_to_f32(srow[k]) * inv;
                int qi = (int)std::lrintf(s);
                if (qi > 127) qi = 127;
                else if (qi < -127) qi = -127;
                qrow[k] = (int8_t)qi;
            }
        } else {
            const float* srow = src.channel(ci).row(r);
            for (int k = 0; k < W; k++) {
                float v = std::fabs(srow[k]);
                if (v > amax) amax = v;
            }
            const float scale = amax / 127.0f;
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            dst.scales[idx] = scale;
            for (int k = 0; k < W; k++) {
                float s = srow[k] * inv;
                int qi = (int)std::lrintf(s);
                if (qi > 127) qi = 127;
                else if (qi < -127) qi = -127;
                qrow[k] = (int8_t)qi;
            }
        }
    }
}

void dequantize_kv_mat(const QuantizedKVMat& src, ncnn::Mat& dst) {
    const int W = src.w;
    const int H = src.h;
    const int C = src.c;
    const int rows = C * H;
    if (src.is_bf16)
        dst.create(W, H, C, (size_t)2u, 1);
    else
        dst.create(W, H, C);

    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < rows; idx++) {
        const int ci = idx / H;
        const int r = idx % H;
        const int8_t* qrow = src.q.data() + (size_t)idx * W;
        const float scale = src.scales[idx];
        if (src.is_bf16) {
            uint16_t* drow = dst.channel(ci).row<uint16_t>(r);
            for (int k = 0; k < W; k++)
                drow[k] = f32_to_bf16((float)qrow[k] * scale);
        } else {
            float* drow = dst.channel(ci).row(r);
            for (int k = 0; k < W; k++)
                drow[k] = (float)qrow[k] * scale;
        }
    }
}

void evict_weight_chunks(const std::vector<WeightChunk>& chunks) {
    for (const auto& c : chunks) {
        if (c.st && c.info)
            c.st->advise_dontneed(*c.info);
    }
}

} // namespace

int fibo2_gist_count(int text_len, int max_gist) {
    const double ratio = std::min(1.0, std::max(0.0, (double)(text_len - 256) / (2048.0 - 256.0)));
    const int g = (int)std::ceil((256.0 + ratio * (max_gist - 256)) / 64.0) * 64;
    return std::max(256, std::min(max_gist, g));
}

Fibo2DiT::Fibo2DiT() = default;

Fibo2DiT::~Fibo2DiT() {
    unload();
}

void Fibo2DiT::unload() {
    refiner_net_.reset();
    chunks_.clear();
    final_net_.reset();
#if NCNN_VULKAN
    shared_pipeline_cache_.reset();
    shared_blob_vkalloc_.reset();
    handoff_vkalloc_.reset();
    shared_staging_vkalloc_.reset();
    vkdev_ = nullptr;
#endif
    st_.close();
    t_fc0_w_.clear();
    t_fc0_b_.clear();
    t_fc2_w_.clear();
    t_fc2_b_.clear();
    loaded_ = false;
    vram_blocks_ = 0;
    host_blocks_ = 0;
    stream_in_host_ = false;
    trim_host_memory();
}

bool Fibo2DiT::precompute_conds(const std::string& dit_path,
                                const RuntimeConfig& cfg,
                                const std::vector<const Fibo2TextCond*>& text_conds,
                                std::vector<Fibo2DiTCond>& out_conds,
                                const LoraStack* loras,
                                std::string* error) {
    out_conds.clear();
    if (text_conds.empty()) return true;

    SafetensorsFile st;
    if (!st.open(dit_path, error))
        return false;

    const TensorInfo* lq_info = st.find("perceiver.latent_queries");
    if (!lq_info || lq_info->shape.size() != 2 || lq_info->shape[1] != kDim) {
        if (error) *error = "Fibo2DiT: missing perceiver.latent_queries";
        return false;
    }
    const int max_gist = (int)lq_info->shape[0];
    std::vector<float> latent_queries;
    if (!st.read_f32("perceiver.latent_queries", latent_queries)) {
        if (error) *error = "Fibo2DiT: failed reading perceiver.latent_queries";
        return false;
    }

    double budget_mb = 0.0;
#if NCNN_VULKAN
    if (cfg.use_vulkan && cfg.gpu_id >= 0 && ncnn::get_gpu_count() > 0)
        budget_mb = (double)query_gpu_budget(cfg) / (1024.0 * 1024.0);
#endif
    const bool perc_host = cfg.low_vram == 1 || (cfg.low_vram == -1 && budget_mb > 0.0 && budget_mb < 1500.0);
    const bool kv_host = cfg.low_vram == 1 || (cfg.low_vram == -1 && budget_mb > 0.0 && budget_mb < 1200.0);

    out_conds.resize(text_conds.size());

    // 1. Run Perceiver (~475 MB) for all text_conds, then immediately unload it.
    {
        GraphBuilder gb;
        gb.set_lora_stack(loras);
        if (!build_perceiver_graph(st, gb)) {
            if (error) *error = "Fibo2DiT: failed to build Perceiver graph";
            return false;
        }
        ScopedVkAllocators vk_allocs(cfg);
        ncnn::Net net;
        net.opt = make_ncnn_option(cfg, perc_host);
        vk_allocs.attach(net);
        if (!gb.load_into(net, error))
            return false;

        for (size_t idx = 0; idx < text_conds.size(); idx++) {
            const Fibo2TextCond& tc = *text_conds[idx];
            const int num_gist = fibo2_gist_count(tc.seq_len, max_gist);
            out_conds[idx].num_gist = num_gist;
            out_conds[idx].text_len = tc.seq_len;

            ncnn::Mat q_in(kDim, num_gist);
            std::memcpy(q_in.data, latent_queries.data(), (size_t)num_gist * kDim * sizeof(float));

            ncnn::Extractor ex = net.create_extractor();
            if (ex.input("in_q", q_in) != 0 || ex.input("in_ctx", tc.bundles[0]) != 0 ||
                ex.extract("out_gist", out_conds[idx].gist) != 0) {
                if (error) *error = "Fibo2DiT: Perceiver inference failed";
                return false;
            }
        }
    }

    // 2. Run 5 injection to_kv + norm_k projections (~275 MB), then immediately unload.
    {
        GraphBuilder gb;
        gb.set_lora_stack(loras);
        if (!build_kv_proj_graph(st, gb)) {
            if (error) *error = "Fibo2DiT: failed to build cross-attn KV projection graph";
            return false;
        }
        ScopedVkAllocators vk_allocs(cfg);
        ncnn::Net net;
        net.opt = make_ncnn_option(cfg, kv_host);
        vk_allocs.attach(net);
        if (!gb.load_into(net, error))
            return false;

        for (size_t idx = 0; idx < text_conds.size(); idx++) {
            const Fibo2TextCond& tc = *text_conds[idx];
            ncnn::Extractor ex = net.create_extractor();
            for (int j = 0; j < 5; j++) {
                if (ex.input(("in_b" + std::to_string(j)).c_str(), tc.bundles[j + 1]) != 0) {
                    if (error) *error = "Fibo2DiT: KV proj input failed";
                    return false;
                }
            }
            for (int j = 0; j < 5; j++) {
                if (ex.extract(("out_k" + std::to_string(j)).c_str(), out_conds[idx].cross_k[j]) != 0 ||
                    ex.extract(("out_v" + std::to_string(j)).c_str(), out_conds[idx].cross_v[j]) != 0) {
                    if (error) *error = "Fibo2DiT: KV proj extract failed";
                    return false;
                }
            }
        }
    }

    return true;
}

bool Fibo2DiT::load(const std::string& dit_path, const RuntimeConfig& cfg, int max_seq_len,
                    const LoraStack* loras, std::string* error) {
    unload();

    if (!st_.open(dit_path, error))
        return false;
    cfg_ = cfg;

    // Load tiny t_embedder weights to CPU FP32
    auto load_vec = [&](const char* key, std::vector<float>& dst, size_t expected) -> bool {
        const TensorInfo* info = st_.find(key);
        if (!info || info->numel() != expected) {
            if (error) *error = std::string("Fibo2DiT: missing or bad shape ") + key;
            return false;
        }
        return st_.read_f32(key, dst);
    };
    if (!load_vec("t_embedder.mlp.0.weight", t_fc0_w_, 1024 * 256) ||
        !load_vec("t_embedder.mlp.0.bias", t_fc0_b_, 1024) ||
        !load_vec("t_embedder.mlp.2.weight", t_fc2_w_, 256 * 1024) ||
        !load_vec("t_embedder.mlp.2.bias", t_fc2_b_, 256))
        return false;
    if (loras && !loras->empty()) {
        loras->apply_to_cpu_weight("t_embedder.mlp.0", 1024, 256, t_fc0_w_);
        loras->apply_to_cpu_weight("t_embedder.mlp.2", 256, 1024, t_fc2_w_);
    }

    gpu_id_ = cfg.gpu_id;
    use_vulkan_ = false;
    double budget_mb = 0.0;
#if NCNN_VULKAN
    if (cfg.use_vulkan && cfg.gpu_id >= 0 && ncnn::get_gpu_count() > 0) {
        use_vulkan_ = true;
        vkdev_ = ncnn::get_gpu_device(cfg.gpu_id);
        shared_pipeline_cache_.reset(new ncnn::PipelineCache(vkdev_));
        shared_blob_vkalloc_.reset(new ncnn::VkBlobAllocator(vkdev_));
        handoff_vkalloc_.reset(new ncnn::VkBlobAllocator(vkdev_));
        shared_staging_vkalloc_.reset(new ncnn::VkStagingAllocator(vkdev_));
        // Query live free VRAM budget right now (after TE & Perceiver have been unloaded!)
        budget_mb = (double)query_gpu_budget(cfg) / (1024.0 * 1024.0);
    }
#endif

    // Hybrid Resident-VRAM + Async Ping-Pong Streaming-VRAM budget calculation:
    // Fused kernels (FiboFlashAttn + FiboQKVPrep + SwiGLUConvRot + FiboNormModRot + FiboNormGateRes
    // + elempack=1 GEMMs) cut peak activation VRAM by >2x, letting many more blocks stay resident!
    // Remaining overflow blocks stream 1-at-a-time (~165 MB) via async double-buffering on queueT.
    const double kv_headroom_mb = (max_seq_len > 5000) ? 0.16 * (double)(max_seq_len - 4096) : 0.0;
    const double base_headroom_mb = 1100.0 + 0.14 * (double)std::max(max_seq_len, 4096) + kv_headroom_mb;
    const bool needs_streaming = use_vulkan_ && (cfg.low_vram == 1 || (cfg.low_vram == -1 && budget_mb < base_headroom_mb + 8500.0));
    // Fall back to host-memory weights for streamed blocks only on extreme sequences (e.g. 5+ 1024px refs)
    // where activation headroom alone leaves < 200 MB VRAM.
    stream_in_host_ = use_vulkan_ && (cfg.low_vram == 1 || (cfg.low_vram == -1 && budget_mb < base_headroom_mb + 200.0));
    // Reserve ~450 MB VRAM window for 2x 1-block async ping-pong streaming (~330 MB + margin)
    const double headroom_mb = base_headroom_mb + (needs_streaming && !stream_in_host_ ? 450.0 : 0.0);

    double vram_weight_budget_mb = 0.0;
    if (use_vulkan_) {
        if (cfg.low_vram == 1)
            vram_weight_budget_mb = 0.0;
        else if (cfg.low_vram == 0)
            vram_weight_budget_mb = 1e9;
        else
            vram_weight_budget_mb = std::max(0.0, budget_mb - headroom_mb);
    }
    double vram_used_mb = 0.0;
    constexpr double kWeightOverhead = 1.10;

    auto configure_shared = [&](ncnn::Net& net, bool in_host) {
        net.opt = make_ncnn_option(cfg, in_host);
#if NCNN_VULKAN
        if (use_vulkan_) {
            net.set_vulkan_device(gpu_id_);
            net.opt.pipeline_cache = shared_pipeline_cache_.get();
            net.opt.blob_vkallocator = shared_blob_vkalloc_.get();
            net.opt.workspace_vkallocator = shared_blob_vkalloc_.get();
            net.opt.staging_vkallocator = shared_staging_vkalloc_.get();
        }
#endif
    };

    // 1. x_embedder + noise_refiner (2 blocks, ~330 MB) - always VRAM if budget permits
    {
        GraphBuilder gb;
        gb.set_lora_stack(loras);
        if (!build_refiner_graph(st_, gb)) {
            if (error) *error = "Fibo2DiT: failed to build noise_refiner graph";
            return false;
        }
        const double mb = estimate_gb_weight_mb(gb) * kWeightOverhead;
        const bool in_host = use_vulkan_ && (vram_used_mb + mb > vram_weight_budget_mb);
        if (!in_host && use_vulkan_) vram_used_mb += mb;

        refiner_net_.reset(new ncnn::Net);
        configure_shared(*refiner_net_, in_host);
        if (!gb.load_into(*refiner_net_, error)) {
            unload();
            return false;
        }
    }

    // 2. final_layer (~15 MB)
    {
        GraphBuilder gb;
        gb.set_lora_stack(loras);
        if (!build_final_graph(st_, gb)) {
            if (error) *error = "Fibo2DiT: failed to build final_layer graph";
            return false;
        }
        const double mb = estimate_gb_weight_mb(gb) * kWeightOverhead;
        const bool in_host = use_vulkan_ && (vram_used_mb + mb > vram_weight_budget_mb);
        if (!in_host && use_vulkan_) vram_used_mb += mb;

        final_net_.reset(new ncnn::Net);
        configure_shared(*final_net_, in_host);
        if (!gb.load_into(*final_net_, error)) {
            unload();
            return false;
        }
    }

    // 3. 44 main DiT blocks:
    //    - Resident VRAM chunks: 4 blocks each while fitting in vram_weight_budget_mb
    //    - Streaming VRAM chunks: 2 blocks each (param + mmap descriptors, uploaded into VRAM on-demand!)
    vram_blocks_ = 0;
    host_blocks_ = 0;
    bool hit_vram_limit = false;
    int layer = 0;
    while (layer < kLayers) {
        // First try a 4-block resident chunk if on CPU or if we haven't hit VRAM budget yet
        bool can_resident = !use_vulkan_;
        int res_end = std::min(kLayers, layer + kBlocksPerChunk);
        GraphBuilder gb_res;
        std::vector<int> inj_res;
        double mb_res = 0.0;
        if (!hit_vram_limit) {
            gb_res.set_lora_stack(loras);
            if (!build_chunk_graph(st_, gb_res, layer, res_end, inj_res)) {
                if (error) *error = "Fibo2DiT: failed to build block chunk " + std::to_string(layer);
                unload();
                return false;
            }
            mb_res = estimate_gb_weight_mb(gb_res) * kWeightOverhead;
            if (use_vulkan_) {
                can_resident = (vram_used_mb + mb_res <= vram_weight_budget_mb);
                if (!can_resident) hit_vram_limit = true;
            }
        }

        if (can_resident) {
            ChunkNet cn;
            cn.start_layer = layer;
            cn.end_layer = res_end;
            cn.streamed = false;
            cn.injection_indices = std::move(inj_res);
            cn.net.reset(new ncnn::Net);
            configure_shared(*cn.net, false);
            if (!gb_res.load_into(*cn.net, error)) {
                unload();
                return false;
            }
            if (use_vulkan_) {
                vram_used_mb += mb_res;
                vram_blocks_ += (res_end - layer);
            }
            chunks_.push_back(std::move(cn));
            layer = res_end;
        } else {
            // Remaining blocks become 2-block Streaming VRAM chunks
            const int st_end = std::min(kLayers, layer + kBlocksPerStreamChunk);
            ChunkNet cn;
            cn.start_layer = layer;
            cn.end_layer = st_end;
            cn.streamed = true;

            GraphBuilder gb_st;
            gb_st.set_lora_stack(loras);
            if (!build_chunk_graph(st_, gb_st, layer, st_end, cn.injection_indices)) {
                if (error) *error = "Fibo2DiT: failed to build stream chunk " + std::to_string(layer);
                unload();
                return false;
            }
            cn.param_str = gb_st.build_param();
            cn.weight_chunks = gb_st.take_chunks_keep_cached();
            host_blocks_ += (st_end - layer);
            chunks_.push_back(std::move(cn));
            layer = st_end;
        }
    }

    if (use_vulkan_) {
        fprintf(stderr, "fibo2_dit: hybrid placement (seq=%d, headroom=%.0f MB) -> %d/%d blocks resident VRAM (%.0f MB / %.0f MB budget), %d blocks async-streamed (1/chunk)\n",
                max_seq_len, headroom_mb, vram_blocks_, kLayers, vram_used_mb, budget_mb, host_blocks_);
    } else {
        fprintf(stderr, "fibo2_dit: loaded %d blocks on CPU\n", kLayers);
    }

    loaded_ = true;
    return true;
}

void Fibo2DiT::compute_t_embed(float sigma, ncnn::Mat& adaln_mixed, ncnn::Mat& adaln_noisy) const {
    const float t_vals[2] = {0.0f, sigma * 1000.0f};
    constexpr int half = 128;
    float freqs[half];
    for (int i = 0; i < half; i++)
        freqs[i] = std::exp(-std::log(10000.0f) * (float)i / (float)half);

    adaln_mixed.create(256, 2);
    adaln_noisy.create(256, 1);

    for (int row = 0; row < 2; row++) {
        float emb[256];
        for (int i = 0; i < half; i++) {
            float a = t_vals[row] * freqs[i];
            emb[i] = std::cos(a);
            emb[half + i] = std::sin(a);
        }
        float h[1024];
        for (int o = 0; o < 1024; o++) {
            const float* w = t_fc0_w_.data() + (size_t)o * 256;
            float sum = t_fc0_b_[o];
            for (int k = 0; k < 256; k++) sum += emb[k] * w[k];
            h[o] = sum / (1.0f + std::exp(-sum)); // SiLU
        }
        float* dst = adaln_mixed.row(row);
        for (int o = 0; o < 256; o++) {
            const float* w = t_fc2_w_.data() + (size_t)o * 1024;
            float sum = t_fc2_b_[o];
            for (int k = 0; k < 1024; k++) sum += h[k] * w[k];
            dst[o] = sum;
        }
    }
    std::memcpy(adaln_noisy.row(0), adaln_mixed.row(1), 256 * sizeof(float));
}

bool Fibo2DiT::forward(const ncnn::Mat& latent,
                       float sigma,
                       const Fibo2DiTCond& cond,
                       const std::vector<ncnn::Mat>& ref_latents,
                       ncnn::Mat& out_velocity,
                       const std::function<void(int, int)>& block_cb,
                       std::string* error,
                       Fibo2RefKVCache* ref_kv_cache,
                       const std::atomic<bool>* cancel_flag) const {
    auto is_cancelled = [&]() -> bool {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            if (error) *error = "Generation cancelled";
            return true;
        }
        return false;
    };
    if (is_cancelled()) return false;
    if (!loaded_) {
        if (error) *error = "Fibo2DiT: model not loaded";
        return false;
    }
    if (latent.dims != 3 || latent.c != kInChannels) {
        if (error) *error = "Fibo2DiT: expected latent (W, H, 128)";
        return false;
    }

    const int W = latent.w;
    const int H = latent.h;
    const int n_img = H * W;
    int n_ref = 0;
    for (const auto& r : ref_latents) n_ref += r.w * r.h;

    // Reference-Image KV Cache mode (FluxKVCache / KV-Edit, INT8 per-head-vector):
    //   - reuse_kv:   Steps 1..N-1 run only [gist, target] while attending to cached (K_ref, V_ref)
    //   - capture_kv: Step 0 runs full [gist, target, refs] and captures trailing n_ref rows of (K, V)
    // Compact INT8 + per-row FP32 scale = (3584 + 28*4) = 3696 B/token/tensor (~1.3 GB for 1-ref, ~2.6 GB for 2-ref).
    const double est_kv_cache_mb = (double)(kRefinerLayers + kLayers) * 2.0 * (double)n_ref
                                   * ((double)kDim + (double)kHeads * 4.0) / (1024.0 * 1024.0);
    const double avail_ram_mb = query_host_available_ram_mb();
    // Keep >= 3.0 GiB host RAM headroom so Linux kswapd0 never pushes desktop apps into swap.
    const double max_kv_ram_mb = (avail_ram_mb > 0.0)
        ? std::min(5600.0, std::max(0.0, avail_ram_mb - 3000.0))
        : 5600.0;
    const bool reuse_kv = (ref_kv_cache != nullptr && ref_kv_cache->valid && n_ref > 0 && ref_kv_cache->n_ref == n_ref);
    const bool capture_kv = (ref_kv_cache != nullptr && !reuse_kv && n_ref > 0 && est_kv_cache_mb <= max_kv_ram_mb);
    if (capture_kv) {
        ref_kv_cache->clear();
        ref_kv_cache->n_ref = n_ref;
    }

    // Decide whether streamed overflow blocks should be evicted from OS page cache
    // immediately after GPU upload: if keeping all streamed blocks + KV cache in RAM
    // would squeeze host MemAvailable below 3.5 GiB, evict per-block (NVMe cold read
    // ~80 ms/block is completely hidden behind GPU block compute via async prefetch!).
    const double est_streamed_mb = (double)host_blocks_ * 175.0;
    const double pending_kv_mb = capture_kv ? est_kv_cache_mb : 0.0;
    const bool evict_streamed = (host_blocks_ > 0 && avail_ram_mb > 0.0 &&
                                 (est_streamed_mb + pending_kv_mb + 1000.0 > avail_ram_mb - 3500.0));

    const std::vector<ncnn::Mat> empty_refs;
    const std::vector<ncnn::Mat>& active_refs = reuse_kv ? empty_refs : ref_latents;
    const int total_img = n_img + (reuse_kv ? 0 : n_ref);

    // 1. Pack latent [+ ref_latents when not reusing KV cache] into token matrix (w=128, h=total_img)
    ncnn::Mat tokens_mat(kInChannels, total_img);
    auto pack_latent = [&](const ncnn::Mat& lat, int row_offset) {
        const int lw = lat.w, lh = lat.h;
        for (int y = 0; y < lh; y++) {
            for (int x = 0; x < lw; x++) {
                float* dst = tokens_mat.row(row_offset + y * lw + x);
                for (int c = 0; c < kInChannels; c++)
                    dst[c] = lat.channel(c).row(y)[x];
            }
        }
    };
    pack_latent(latent, 0);
    if (!reuse_kv) {
        int cur_off = n_img;
        for (const auto& r : ref_latents) {
            pack_latent(r, cur_off);
            cur_off += r.w * r.h;
        }
    }

    // 2. Build 3D axial RoPE & timestep embedding
    ncnn::Mat cos_all, sin_all, cos_img, sin_img;
    build_3d_axial_rope(cond.num_gist, H, W, active_refs, cos_all, sin_all, cos_img, sin_img);

    ncnn::Mat adaln_mixed, adaln_noisy;
    compute_t_embed(sigma, adaln_mixed, adaln_noisy);

    ncnn::Mat split_refiner, split_main;
    encode_split_bf16_safe(0, n_img, split_refiner);
    encode_split_bf16_safe(cond.num_gist, cond.num_gist + n_img, split_main);

    ncnn::Mat dummy_ref(1);
    dummy_ref[0] = 0.f;
    ncnn::Mat ref_marker;
    if (capture_kv) {
        ref_marker.create(n_ref);
        ref_marker.fill(0.f);
    }

    // 3. Run x_embedder + noise_refiner
    ncnn::Mat img_mat;
#if NCNN_VULKAN
    if (use_vulkan_) {
        auto upload_p1 = [&](ncnn::VkCompute& ucmd, const ncnn::Mat& m, ncnn::VkMat& dst, ncnn::VkAllocator* alloc) {
            ncnn::Option uopt = refiner_net_->opt;
            uopt.blob_vkallocator = alloc;
            uopt.workspace_vkallocator = alloc;
            uopt.staging_vkallocator = shared_staging_vkalloc_.get();
            ncnn::VkMat tmp;
            ucmd.record_upload(m, tmp, uopt);
            if (tmp.elempack != 1)
                vkdev_->convert_packing(tmp, dst, 1, ucmd, uopt);
            else
                dst = tmp;
        };

        {
            ncnn::VkCompute cmd(vkdev_);
            ncnn::VkMat tok_vk, cos_ivk, sin_ivk, ada_vk, spl_vk, dum_vk, rmk_vk;
            upload_p1(cmd, tokens_mat, tok_vk, shared_blob_vkalloc_.get());
            upload_p1(cmd, cos_img, cos_ivk, shared_blob_vkalloc_.get());
            upload_p1(cmd, sin_img, sin_ivk, shared_blob_vkalloc_.get());
            upload_p1(cmd, adaln_mixed, ada_vk, shared_blob_vkalloc_.get());
            upload_p1(cmd, split_refiner, spl_vk, shared_blob_vkalloc_.get());
            upload_p1(cmd, dummy_ref, dum_vk, shared_blob_vkalloc_.get());
            if (capture_kv)
                upload_p1(cmd, ref_marker, rmk_vk, shared_blob_vkalloc_.get());

            ncnn::Option opt_kv_clone = refiner_net_->opt;
            opt_kv_clone.blob_vkallocator = shared_blob_vkalloc_.get();
            opt_kv_clone.staging_vkallocator = shared_staging_vkalloc_.get();

            std::array<ncnn::Mat, kRefinerLayers> rk_tmp, rv_tmp;
            std::array<ncnn::VkMat, kRefinerLayers> rk_vk, rv_vk;
            if (reuse_kv) {
                for (int i = 0; i < kRefinerLayers; i++) {
                    dequantize_kv_mat(ref_kv_cache->refiner_k[i], rk_tmp[i]);
                    dequantize_kv_mat(ref_kv_cache->refiner_v[i], rv_tmp[i]);
                    cmd.record_clone(rk_tmp[i], rk_vk[i], opt_kv_clone);
                    cmd.record_clone(rv_tmp[i], rv_vk[i], opt_kv_clone);
                }
            }

            ncnn::Extractor ex = refiner_net_->create_extractor();
            int ret = ex.input("in_tokens", tok_vk) |
                      ex.input("in_cos", cos_ivk) |
                      ex.input("in_sin", sin_ivk) |
                      ex.input("in_adaln", ada_vk) |
                      ex.input("in_split", spl_vk);
            if (capture_kv)
                ret |= ex.input("in_ref_marker", rmk_vk);
            for (int i = 0; i < kRefinerLayers; i++) {
                const std::string si = std::to_string(i);
                ret |= ex.input(("in_kref_" + si).c_str(), reuse_kv ? rk_vk[i] : dum_vk);
                ret |= ex.input(("in_vref_" + si).c_str(), reuse_kv ? rv_vk[i] : dum_vk);
            }
            ncnn::VkMat img_vk;
            if (ret != 0 || ex.extract("out_img", img_vk, cmd) != 0 || img_vk.empty()) {
                if (error) *error = "Fibo2DiT: noise_refiner failed";
                return false;
            }

            ncnn::Option dopt_f32 = refiner_net_->opt;
            dopt_f32.use_packing_layout = false;
            cmd.record_download(img_vk, img_mat, dopt_f32);

            std::array<ncnn::Mat, kRefinerLayers> raw_rk, raw_rv;
            if (capture_kv) {
                ncnn::Option dopt_raw = refiner_net_->opt;
                dopt_raw.use_bf16_storage = false;
                dopt_raw.use_bf16_packed = false;
                dopt_raw.use_fp16_storage = false;
                dopt_raw.use_fp16_packed = false;
                dopt_raw.use_packing_layout = false;
                for (int i = 0; i < kRefinerLayers; i++) {
                    const std::string si = std::to_string(i);
                    ncnn::VkMat ck_vk, cv_vk;
                    if (ex.extract(("cap_k_" + si).c_str(), ck_vk, cmd) != 0 ||
                        ex.extract(("cap_v_" + si).c_str(), cv_vk, cmd) != 0) {
                        if (error) *error = "Fibo2DiT: noise_refiner KV capture failed";
                        return false;
                    }
                    cmd.record_download(ck_vk, raw_rk[i], dopt_raw);
                    cmd.record_download(cv_vk, raw_rv[i], dopt_raw);
                }
            }
            if (cmd.submit_and_wait() != 0) {
                if (error) *error = "Fibo2DiT: noise_refiner submit failed";
                return false;
            }
            if (capture_kv) {
                for (int i = 0; i < kRefinerLayers; i++) {
                    quantize_kv_mat(raw_rk[i], ref_kv_cache->refiner_k[i]);
                    raw_rk[i].release();
                    quantize_kv_mat(raw_rv[i], ref_kv_cache->refiner_v[i]);
                    raw_rv[i].release();
                }
            }
        }
        if (shared_blob_vkalloc_)
            shared_blob_vkalloc_->clear();
    } else
#endif
    {
        std::array<ncnn::Mat, kRefinerLayers> rk_cpu, rv_cpu;
        if (reuse_kv) {
            for (int i = 0; i < kRefinerLayers; i++) {
                dequantize_kv_mat(ref_kv_cache->refiner_k[i], rk_cpu[i]);
                dequantize_kv_mat(ref_kv_cache->refiner_v[i], rv_cpu[i]);
            }
        }
        ncnn::Extractor ex = refiner_net_->create_extractor();
        int ret = ex.input("in_tokens", tokens_mat) |
                  ex.input("in_cos", cos_img) |
                  ex.input("in_sin", sin_img) |
                  ex.input("in_adaln", adaln_mixed) |
                  ex.input("in_split", split_refiner);
        if (capture_kv)
            ret |= ex.input("in_ref_marker", ref_marker);
        for (int i = 0; i < kRefinerLayers; i++) {
            const std::string si = std::to_string(i);
            ret |= ex.input(("in_kref_" + si).c_str(), reuse_kv ? rk_cpu[i] : dummy_ref);
            ret |= ex.input(("in_vref_" + si).c_str(), reuse_kv ? rv_cpu[i] : dummy_ref);
        }
        if (ret != 0 || ex.extract("out_img", img_mat) != 0) {
            if (error) *error = "Fibo2DiT: noise_refiner failed";
            return false;
        }
        if (capture_kv) {
            for (int i = 0; i < kRefinerLayers; i++) {
                const std::string si = std::to_string(i);
                ncnn::Mat ck, cv;
                if (ex.extract(("cap_k_" + si).c_str(), ck) != 0 ||
                    ex.extract(("cap_v_" + si).c_str(), cv) != 0) {
                    if (error) *error = "Fibo2DiT: noise_refiner CPU KV capture failed";
                    return false;
                }
                quantize_kv_mat(ck, ref_kv_cache->refiner_k[i]);
                quantize_kv_mat(cv, ref_kv_cache->refiner_v[i]);
            }
        }
    }

    // 4. Concatenate gist + img -> joint (w=3584, h=num_gist + total_img)
    const int total_seq = cond.num_gist + total_img;
    ncnn::Mat joint_mat(kDim, total_seq);
    for (int r = 0; r < cond.num_gist; r++)
        std::memcpy(joint_mat.row(r), cond.gist.row(r), (size_t)kDim * sizeof(float));
    for (int r = 0; r < total_img; r++)
        std::memcpy(joint_mat.row(cond.num_gist + r), img_mat.row(r), (size_t)kDim * sizeof(float));
    img_mat.release();

    // 5. Run 44 main blocks across chunks (pre-uploaded VkMats + async ping-pong streaming + RefKVCache!)
    ncnn::Mat final_x;
#if NCNN_VULKAN
    if (use_vulkan_) {
        using Clk = std::chrono::steady_clock;
        double res_run_ms = 0.0, st_load_ms = 0.0, st_run_ms = 0.0;

        // Ensure step allocators are always cleared on exit (after VkMats below are destroyed),
        // even on cancellation or error!
        struct StepAllocGuard {
            ncnn::VkBlobAllocator* blob;
            ncnn::VkBlobAllocator* handoff;
            ncnn::VkStagingAllocator* staging;
            ~StepAllocGuard() {
                if (blob) blob->clear();
                if (handoff) handoff->clear();
                if (staging) staging->clear();
            }
        } step_guard{shared_blob_vkalloc_.get(), handoff_vkalloc_.get(), shared_staging_vkalloc_.get()};

        // Pre-upload all step-constant inputs ONCE into handoff_vkalloc_ (elempack=1)!
        ncnn::VkMat x_vk, cos_vk, sin_vk, adaln_vk, split_vk, dummy_vk, rmarker_vk;
        std::array<ncnn::VkMat, 5> ck_vk, cv_vk;
        {
            auto upload_p1 = [&](ncnn::VkCompute& ucmd, const ncnn::Mat& m, ncnn::VkMat& dst) {
                ncnn::Option uopt_tmp = make_ncnn_option(cfg_, false);
                uopt_tmp.blob_vkallocator = shared_blob_vkalloc_.get();
                uopt_tmp.workspace_vkallocator = shared_blob_vkalloc_.get();
                uopt_tmp.staging_vkallocator = shared_staging_vkalloc_.get();
                ncnn::Option uopt_dst = uopt_tmp;
                uopt_dst.blob_vkallocator = handoff_vkalloc_.get();
                ncnn::VkMat tmp;
                ucmd.record_upload(m, tmp, uopt_tmp);
                if (tmp.elempack != 1)
                    vkdev_->convert_packing(tmp, dst, 1, ucmd, uopt_dst);
                else
                    ucmd.record_clone(tmp, dst, uopt_dst);
            };
            {
                ncnn::VkCompute ucmd(vkdev_);
                upload_p1(ucmd, joint_mat, x_vk);
                upload_p1(ucmd, cos_all, cos_vk);
                upload_p1(ucmd, sin_all, sin_vk);
                upload_p1(ucmd, adaln_mixed, adaln_vk);
                upload_p1(ucmd, split_main, split_vk);
                upload_p1(ucmd, dummy_ref, dummy_vk);
                if (capture_kv)
                    upload_p1(ucmd, ref_marker, rmarker_vk);
                for (int j = 0; j < 5; j++) {
                    upload_p1(ucmd, cond.cross_k[j], ck_vk[j]);
                    upload_p1(ucmd, cond.cross_v[j], cv_vk[j]);
                }
                if (ucmd.submit_and_wait() != 0) {
                    if (error) *error = "Fibo2DiT: step input upload failed";
                    return false;
                }
            }
            if (shared_blob_vkalloc_)
                shared_blob_vkalloc_->clear();
        }
        joint_mat.release();

        // Dedicated background staging allocator + async 1-block prefetch state
        ncnn::VkStagingAllocator bg_staging_alloc(vkdev_);
        struct PrefetchState {
            std::thread th;
            std::unique_ptr<ncnn::Net> net;
            std::string err;
            bool ok = false;
            bool active = false;
            void join_if_active() {
                if (active && th.joinable()) th.join();
                active = false;
            }
            ~PrefetchState() { join_if_active(); }
        } prefetch;

        auto launch_prefetch = [&](size_t target_ci) {
            prefetch.join_if_active();
            prefetch.net.reset();
            prefetch.err.clear();
            prefetch.ok = false;
            prefetch.active = true;
            const auto& target_cn = chunks_[target_ci];
            prefetch.th = std::thread([this, &prefetch, &bg_staging_alloc, &target_cn, evict_streamed]() {
                std::unique_ptr<ncnn::Net> net(new ncnn::Net);
                net->opt = make_ncnn_option(cfg_, stream_in_host_);
                net->set_vulkan_device(gpu_id_);
                net->opt.pipeline_cache = shared_pipeline_cache_.get();
                // Do NOT touch shared_blob_vkalloc_ on bg thread; assigned after join!
                net->opt.blob_vkallocator = nullptr;
                net->opt.workspace_vkallocator = nullptr;
                net->opt.staging_vkallocator = &bg_staging_alloc;
                std::string lerr;
                bool ok = GraphBuilder::load_prebuilt_into(*net, target_cn.param_str, target_cn.weight_chunks, &lerr);
                if (ok && evict_streamed)
                    evict_weight_chunks(target_cn.weight_chunks);
                prefetch.ok = ok;
                if (ok) prefetch.net = std::move(net);
                else prefetch.err = std::move(lerr);
            });
        };

        for (size_t ci = 0; ci < chunks_.size(); ci++) {
            if (is_cancelled()) return false;
            const auto& cn = chunks_[ci];
            const bool is_last = (ci + 1 == chunks_.size());
            const bool next_is_streamed = (!is_last && chunks_[ci + 1].streamed);

            std::unique_ptr<ncnn::Net> stream_net;
            const ncnn::Net* active_net = cn.net.get();
            if (cn.streamed) {
                const auto tl0 = Clk::now();
                if (prefetch.active) {
                    prefetch.join_if_active();
                    if (!prefetch.ok) {
                        if (error) *error = prefetch.err.empty() ? "Fibo2DiT: async stream load failed" : prefetch.err;
                        return false;
                    }
                    stream_net = std::move(prefetch.net);
                    stream_net->opt.blob_vkallocator = shared_blob_vkalloc_.get();
                    stream_net->opt.workspace_vkallocator = shared_blob_vkalloc_.get();
                    stream_net->opt.staging_vkallocator = shared_staging_vkalloc_.get();
                } else {
                    stream_net.reset(new ncnn::Net);
                    stream_net->opt = make_ncnn_option(cfg_, stream_in_host_);
                    stream_net->set_vulkan_device(gpu_id_);
                    stream_net->opt.pipeline_cache = shared_pipeline_cache_.get();
                    stream_net->opt.blob_vkallocator = shared_blob_vkalloc_.get();
                    stream_net->opt.workspace_vkallocator = shared_blob_vkalloc_.get();
                    stream_net->opt.staging_vkallocator = shared_staging_vkalloc_.get();
                    if (!GraphBuilder::load_prebuilt_into(*stream_net, cn.param_str, cn.weight_chunks, error))
                        return false;
                    if (evict_streamed)
                        evict_weight_chunks(cn.weight_chunks);
                }
                active_net = stream_net.get();
                st_load_ms += std::chrono::duration<double, std::milli>(Clk::now() - tl0).count();
            }

            const auto tr0 = Clk::now();
            {
                ncnn::VkCompute cmd(vkdev_);
                ncnn::Option opt_kv_clone = active_net->opt;
                opt_kv_clone.blob_vkallocator = shared_blob_vkalloc_.get();
                opt_kv_clone.staging_vkallocator = shared_staging_vkalloc_.get();

                const int num_blks = cn.end_layer - cn.start_layer;
                std::vector<ncnn::Mat> lkr_tmp(reuse_kv ? num_blks : 0), lvr_tmp(reuse_kv ? num_blks : 0);
                std::vector<ncnn::VkMat> lkr_vk(num_blks), lvr_vk(num_blks);
                if (reuse_kv) {
                    for (int b = 0; b < num_blks; b++) {
                        const int li = cn.start_layer + b;
                        dequantize_kv_mat(ref_kv_cache->layer_k[li], lkr_tmp[b]);
                        dequantize_kv_mat(ref_kv_cache->layer_v[li], lvr_tmp[b]);
                        cmd.record_clone(lkr_tmp[b], lkr_vk[b], opt_kv_clone);
                        cmd.record_clone(lvr_tmp[b], lvr_vk[b], opt_kv_clone);
                    }
                }

                ncnn::Extractor ex = active_net->create_extractor();
                int ret = ex.input("in_x", x_vk) |
                          ex.input("in_cos", cos_vk) |
                          ex.input("in_sin", sin_vk) |
                          ex.input("in_adaln", adaln_vk) |
                          ex.input("in_split", split_vk);
                if (capture_kv)
                    ret |= ex.input("in_ref_marker", rmarker_vk);
                for (int b = 0; b < num_blks; b++) {
                    const std::string si = std::to_string(cn.start_layer + b);
                    ret |= ex.input(("in_kref_" + si).c_str(), reuse_kv ? lkr_vk[b] : dummy_vk);
                    ret |= ex.input(("in_vref_" + si).c_str(), reuse_kv ? lvr_vk[b] : dummy_vk);
                }
                for (int slot : cn.injection_indices) {
                    ret |= ex.input(("in_ck" + std::to_string(slot)).c_str(), ck_vk[slot]);
                    ret |= ex.input(("in_cv" + std::to_string(slot)).c_str(), cv_vk[slot]);
                }
                if (ret != 0) {
                    if (error) *error = "Fibo2DiT: chunk input failed at layer " + std::to_string(cn.start_layer);
                    return false;
                }

                // Extract cap_k/v IN LAYER ORDER BEFORE out_x so ncnn frees each block's full K/V
                // immediately after its FiboSliceTail + FiboFlashAttn instead of pinning all 4 blocks!
                std::vector<ncnn::Mat> raw_lk(capture_kv ? num_blks : 0), raw_lv(capture_kv ? num_blks : 0);
                if (capture_kv) {
                    ncnn::Option dopt_raw = active_net->opt;
                    dopt_raw.use_bf16_storage = false;
                    dopt_raw.use_bf16_packed = false;
                    dopt_raw.use_fp16_storage = false;
                    dopt_raw.use_fp16_packed = false;
                    dopt_raw.use_packing_layout = false;
                    for (int b = 0; b < num_blks; b++) {
                        const int li = cn.start_layer + b;
                        const std::string si = std::to_string(li);
                        ncnn::VkMat cap_k_vk, cap_v_vk;
                        if (ex.extract(("cap_k_" + si).c_str(), cap_k_vk, cmd) != 0 ||
                            ex.extract(("cap_v_" + si).c_str(), cap_v_vk, cmd) != 0) {
                            if (error) *error = "Fibo2DiT: KV capture failed at layer " + si;
                            return false;
                        }
                        cmd.record_download(cap_k_vk, raw_lk[b], dopt_raw);
                        cmd.record_download(cap_v_vk, raw_lv[b], dopt_raw);
                    }
                }

                ncnn::VkMat next_vk;
                if (ex.extract("out_x", next_vk, cmd) != 0 || next_vk.empty()) {
                    if (error) *error = "Fibo2DiT: chunk forward failed at layer " + std::to_string(cn.start_layer);
                    return false;
                }

                ncnn::VkMat x_vk_next;
                if (is_last) {
                    ncnn::Option dopt_f32 = active_net->opt;
                    dopt_f32.use_packing_layout = false;
                    cmd.record_download(next_vk, final_x, dopt_f32);
                } else {
                    ncnn::Option opt_handoff = active_net->opt;
                    opt_handoff.blob_vkallocator = handoff_vkalloc_.get();
                    cmd.record_clone(next_vk, x_vk_next, opt_handoff);
                }

                // Overlap CPU INT8 weight repacking + queueT DMA upload of chunk[ci+1]
                // with GPU Tensor Core compute of chunk[ci] on queueC!
                if (next_is_streamed)
                    launch_prefetch(ci + 1);

                if (cmd.submit_and_wait() != 0) {
                    if (error) *error = "Fibo2DiT: chunk submit failed at layer " + std::to_string(cn.start_layer);
                    return false;
                }
                if (capture_kv) {
                    for (int b = 0; b < num_blks; b++) {
                        const int li = cn.start_layer + b;
                        quantize_kv_mat(raw_lk[b], ref_kv_cache->layer_k[li]);
                        raw_lk[b].release();
                        quantize_kv_mat(raw_lv[b], ref_kv_cache->layer_v[li]);
                        raw_lv[b].release();
                    }
                }
                if (is_last) x_vk.release();
                else x_vk = x_vk_next;
            }
            // stream_net & Extractor destroyed here; reclaim activation slabs immediately!
            if ((cn.streamed || next_is_streamed || capture_kv || reuse_kv || !cn.injection_indices.empty()) && shared_blob_vkalloc_)
                shared_blob_vkalloc_->clear();
            const double run_dt = std::chrono::duration<double, std::milli>(Clk::now() - tr0).count();
            if (cn.streamed) st_run_ms += run_dt; else res_run_ms += run_dt;

            if (block_cb)
                block_cb(cn.end_layer, kLayers);
        }
        prefetch.join_if_active();
        x_vk.release(); cos_vk.release(); sin_vk.release(); adaln_vk.release();
        split_vk.release(); dummy_vk.release(); rmarker_vk.release();
        for (int j = 0; j < 5; j++) { ck_vk[j].release(); cv_vk[j].release(); }
        if (shared_blob_vkalloc_)
            shared_blob_vkalloc_->clear();
        if (handoff_vkalloc_)
            handoff_vkalloc_->clear();
        if (shared_staging_vkalloc_)
            shared_staging_vkalloc_->clear();
        bg_staging_alloc.clear();
        if (std::getenv("FIBO2_PROFILE")) {
            fprintf(stderr, "\n  [step profile%s] res_run=%.2fs (%d blks) | stream_wait=%.2fs stream_run=%.2fs (%d blks)\n",
                    reuse_kv ? " kv-reuse" : (capture_kv ? " kv-capture" : ""),
                    res_run_ms / 1000.0, vram_blocks_, st_load_ms / 1000.0, st_run_ms / 1000.0, host_blocks_);
        }
    } else
#endif
    {
        ncnn::Mat cur = joint_mat;
        for (size_t ci = 0; ci < chunks_.size(); ci++) {
            if (is_cancelled()) return false;
            const auto& cn = chunks_[ci];
            const int num_blks = cn.end_layer - cn.start_layer;
            std::vector<ncnn::Mat> lk_cpu(reuse_kv ? num_blks : 0), lv_cpu(reuse_kv ? num_blks : 0);
            if (reuse_kv) {
                for (int b = 0; b < num_blks; b++) {
                    dequantize_kv_mat(ref_kv_cache->layer_k[cn.start_layer + b], lk_cpu[b]);
                    dequantize_kv_mat(ref_kv_cache->layer_v[cn.start_layer + b], lv_cpu[b]);
                }
            }
            ncnn::Extractor ex = cn.net->create_extractor();
            int ret = ex.input("in_x", cur) |
                      ex.input("in_cos", cos_all) |
                      ex.input("in_sin", sin_all) |
                      ex.input("in_adaln", adaln_mixed) |
                      ex.input("in_split", split_main);
            if (capture_kv)
                ret |= ex.input("in_ref_marker", ref_marker);
            for (int b = 0; b < num_blks; b++) {
                const std::string si = std::to_string(cn.start_layer + b);
                ret |= ex.input(("in_kref_" + si).c_str(), reuse_kv ? lk_cpu[b] : dummy_ref);
                ret |= ex.input(("in_vref_" + si).c_str(), reuse_kv ? lv_cpu[b] : dummy_ref);
            }
            for (int slot : cn.injection_indices) {
                ret |= ex.input(("in_ck" + std::to_string(slot)).c_str(), cond.cross_k[slot]);
                ret |= ex.input(("in_cv" + std::to_string(slot)).c_str(), cond.cross_v[slot]);
            }
            ncnn::Mat next;
            if (ret != 0 || ex.extract("out_x", next) != 0) {
                if (error) *error = "Fibo2DiT: CPU chunk forward failed at layer " + std::to_string(cn.start_layer);
                return false;
            }
            if (capture_kv) {
                for (int li = cn.start_layer; li < cn.end_layer; li++) {
                    const std::string si = std::to_string(li);
                    ncnn::Mat ck, cv;
                    if (ex.extract(("cap_k_" + si).c_str(), ck) != 0 ||
                        ex.extract(("cap_v_" + si).c_str(), cv) != 0) {
                        if (error) *error = "Fibo2DiT: CPU KV capture failed at layer " + si;
                        return false;
                    }
                    quantize_kv_mat(ck, ref_kv_cache->layer_k[li]);
                    quantize_kv_mat(cv, ref_kv_cache->layer_v[li]);
                }
            }
            cur = next;
            if (block_cb)
                block_cb(cn.end_layer, kLayers);
        }
        final_x = cur;
    }

    if (is_cancelled()) return false;
    if (capture_kv)
        ref_kv_cache->valid = true;

    // 6. Slice target noisy image tokens [num_gist, num_gist + n_img) -> final_layer
    ncnn::Mat img_final(kDim, n_img);
    for (int r = 0; r < n_img; r++)
        std::memcpy(img_final.row(r), final_x.row(cond.num_gist + r), (size_t)kDim * sizeof(float));
    final_x.release();

    ncnn::Mat out_tokens;
    {
        ncnn::Extractor ex = final_net_->create_extractor();
        if (ex.input("in_x", img_final) != 0 ||
            ex.input("in_adaln", adaln_noisy) != 0 ||
            ex.extract("out_tokens", out_tokens) != 0) {
            if (error) *error = "Fibo2DiT: final_layer failed";
            return false;
        }
    }
#if NCNN_VULKAN
    if (shared_blob_vkalloc_)
        shared_blob_vkalloc_->clear();
#endif

    // 7. Unpack (w=128, h=H*W) -> (w=W, h=H, c=128)
    out_velocity.create(W, H, kInChannels);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const float* src = out_tokens.row(y * W + x);
            for (int c = 0; c < kInChannels; c++)
                out_velocity.channel(c).row(y)[x] = src[c];
        }
    }
    return true;
}

} // namespace fibo2
