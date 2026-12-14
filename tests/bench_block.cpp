#include "custom_layers.h"
#include "graph_builder.h"
#include "runtime.h"
#include "safetensors.h"
#include "gpu.h"
#include "net.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace fibo2;

static void compare_mats(const char* label, const ncnn::Mat& a, const ncnn::Mat& b) {
    if (a.total() != b.total() || a.w != b.w || a.h != b.h || a.c != b.c) {
        printf("  [COMPARE %s] SHAPE MISMATCH (%d,%d,%d) vs (%d,%d,%d)\n",
               label, a.w, a.h, a.c, b.w, b.h, b.c);
        return;
    }
    const float* pa = (const float*)a.data;
    const float* pb = (const float*)b.data;
    double sum_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    int nan_a = 0, nan_b = 0;
    for (size_t i = 0; i < a.total(); i++) {
        if (!std::isfinite(pa[i])) { nan_a++; continue; }
        if (!std::isfinite(pb[i])) { nan_b++; continue; }
        double d = (double)pa[i] - (double)pb[i];
        sum_sq += d * d;
        ref_sq += (double)pa[i] * (double)pa[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    double rel_rmse = std::sqrt(sum_sq / (ref_sq + 1e-12));
    printf("  [COMPARE %s] rel_rmse=%.6f  max_abs=%.6f  nan=(%d,%d)\n",
           label, rel_rmse, max_abs, nan_a, nan_b);
}

static void fill_deterministic(ncnn::Mat& m, float scale, int seed) {
    float* p = (float*)m.data;
    uint32_t s = (uint32_t)seed;
    for (size_t i = 0; i < m.total(); i++) {
        s = s * 1664525u + 1013904223u;
        float u = ((s >> 8) * (1.f / 16777216.f)) * 2.f - 1.f;
        p[i] = u * scale;
    }
}

int main(int argc, char** argv) {
    if (ncnn::create_gpu_instance() != 0) return 1;
    {
        const std::string model_dir = (argc > 1 && argv[1][0]) ? std::string(argv[1]) : "";
        ModelPaths paths;
        std::string err;
        if (!resolve_model_paths(model_dir, "", "", "", "", paths, &err)) {
            fprintf(stderr, "resolve_model_paths failed (pass model dir as argv[1] or set FIBO2_MODEL_DIR): %s\n", err.c_str());
            return 1;
        }
        const std::string dit_path = paths.dit_path;
        SafetensorsFile st;
        if (!st.open(dit_path, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

        const std::string prefix = "layers.0";
        constexpr int kDim = 3584, kHeads = 28, kHeadDim = 128, kHidden = 9728;
        constexpr float kNormEps = 1e-5f;

        RuntimeConfig cfg;
        cfg.use_vulkan = true;
        cfg.gpu_id = 0;
        cfg.use_bf16 = true;

        ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
        ncnn::VkBlobAllocator blob_alloc(vkdev);
        ncnn::VkStagingAllocator stage_alloc(vkdev);

        // -----------------------------------------------------------------
        // 1. Build ORIGINAL (unfused) 1-block graph
        // -----------------------------------------------------------------
        GraphBuilder gb_ref;
        gb_ref.add_input("in_x");
        gb_ref.add_input("in_cos");
        gb_ref.add_input("in_sin");
        gb_ref.add_input("in_adaln");
        gb_ref.add_input("in_split");

        {
            std::string ada = gb_ref.next_blob("ada");
            gb_ref.add_linear("in_adaln", ada, prefix + ".adaLN_modulation.0", st, true);
            std::string smsa = gb_ref.next_blob("smsa"), gmsa = gb_ref.next_blob("gmsa"),
                        smlp = gb_ref.next_blob("smlp"), gmlp = gb_ref.next_blob("gmlp");
            gb_ref.add_slice(ada, {smsa, gmsa, smlp, gmlp}, {kDim, kDim, kDim, kDim}, 1);

            std::string an1 = gb_ref.next_blob("an1");
            gb_ref.add_rmsnorm("in_x", an1, prefix + ".attention_norm1.weight", st, kDim, kNormEps);
            std::string am1 = gb_ref.next_blob("am1");
            gb_ref.add_fibo_modulate(an1, smsa, "in_split", am1);

            std::string qkv = gb_ref.next_blob("qkv");
            gb_ref.add_linear(am1, qkv, prefix + ".attention.qkv", st, false);
            std::string q2 = gb_ref.next_blob("q"), k2 = gb_ref.next_blob("k"), v2 = gb_ref.next_blob("v");
            gb_ref.add_slice(qkv, {q2, k2, v2}, {kDim, kDim, kDim}, 1);
            std::string q3 = gb_ref.next_blob("q3"), k3 = gb_ref.next_blob("k3"), v3 = gb_ref.next_blob("v3");
            gb_ref.add_reshape_3d(q2, q3, kHeadDim, kHeads, -1);
            gb_ref.add_reshape_3d(k2, k3, kHeadDim, kHeads, -1);
            gb_ref.add_reshape_3d(v2, v3, kHeadDim, kHeads, -1);
            std::string qp = gb_ref.next_blob("qp"), kp = gb_ref.next_blob("kp"), vp = gb_ref.next_blob("vp");
            gb_ref.add_permute(q3, qp, 2);
            gb_ref.add_permute(k3, kp, 2);
            gb_ref.add_permute(v3, vp, 2);
            std::string qn = gb_ref.next_blob("qn"), kn = gb_ref.next_blob("kn");
            gb_ref.add_rmsnorm(qp, qn, prefix + ".attention.q_norm.weight", st, kHeadDim, kNormEps);
            gb_ref.add_rmsnorm(kp, kn, prefix + ".attention.k_norm.weight", st, kHeadDim, kNormEps);
            std::string qr = gb_ref.next_blob("qr"), kr = gb_ref.next_blob("kr");
            gb_ref.add_rotary(qn, "in_cos", "in_sin", qr, true);
            gb_ref.add_rotary(kn, "in_cos", "in_sin", kr, true);
            std::string a3 = gb_ref.next_blob("a3");
            gb_ref.add_sdpa(qr, kr, vp, "", a3, 0.f);
            std::string ap = gb_ref.next_blob("ap");
            gb_ref.add_permute(a3, ap, 2);
            std::string a2 = gb_ref.next_blob("a2");
            gb_ref.add_reshape_2d(ap, a2, kDim, -1);
            std::string ao = gb_ref.next_blob("ao");
            gb_ref.add_linear(a2, ao, prefix + ".attention.out", st, false);
            std::string an2 = gb_ref.next_blob("an2");
            gb_ref.add_rmsnorm(ao, an2, prefix + ".attention_norm2.weight", st, kDim, kNormEps);
            std::string x1 = gb_ref.next_blob("x1");
            gb_ref.add_fibo_gateres("in_x", an2, gmsa, "in_split", x1);

            std::string fn1 = gb_ref.next_blob("fn1");
            gb_ref.add_rmsnorm(x1, fn1, prefix + ".ffn_norm1.weight", st, kDim, kNormEps);
            std::string fm1 = gb_ref.next_blob("fm1");
            gb_ref.add_fibo_modulate(fn1, smlp, "in_split", fm1);
            std::string w13 = gb_ref.next_blob("w13");
            gb_ref.add_linear(fm1, w13, prefix + ".feed_forward.w13", st, false);
            std::string swg = gb_ref.next_blob("swg");
            gb_ref.add_swiglu(w13, swg);
            std::string fo = gb_ref.next_blob("fo");
            gb_ref.add_linear(swg, fo, prefix + ".feed_forward.w2", st, false);
            std::string fn2 = gb_ref.next_blob("fn2");
            gb_ref.add_rmsnorm(fo, fn2, prefix + ".ffn_norm2.weight", st, kDim, kNormEps);
            gb_ref.add_fibo_gateres(x1, fn2, gmlp, "in_split", "out_x");
        }

        // -----------------------------------------------------------------
        // 2. Build FUSED 1-block graph
        // -----------------------------------------------------------------
        GraphBuilder gb_fast;
        gb_fast.add_input("in_x");
        gb_fast.add_input("in_cos");
        gb_fast.add_input("in_sin");
        gb_fast.add_input("in_adaln");
        gb_fast.add_input("in_split");

        std::vector<std::pair<std::string, std::string>> fast_cps;
        {
            std::string ada = gb_fast.next_blob("ada");
            gb_fast.add_linear("in_adaln", ada, prefix + ".adaLN_modulation.0", st, true);
            std::string smsa = gb_fast.next_blob("smsa"), gmsa = gb_fast.next_blob("gmsa"),
                        smlp = gb_fast.next_blob("smlp"), gmlp = gb_fast.next_blob("gmlp");
            gb_fast.add_slice(ada, {smsa, gmsa, smlp, gmlp}, {kDim, kDim, kDim, kDim}, 1);

            bool qkv_rot = false, qkv_pc = false;
            bool qkv_fuse = gb_fast.linear_can_fuse_int8(prefix + ".attention.qkv", st, qkv_rot, qkv_pc);
            std::string am1 = gb_fast.next_blob("am1");
            gb_fast.add_fibo_norm_mod_rot("in_x", smsa, "in_split", am1,
                                          prefix + ".attention_norm1.weight", st, kDim, kNormEps, qkv_fuse && qkv_rot);
            fast_cps.push_back({"after_nmr1", am1});

            std::string qkv = gb_fast.next_blob("qkv");
            std::vector<float> qkv_rel;
            gb_fast.add_linear_fused(am1, qkv, prefix + ".attention.qkv", st,
                                     qkv_fuse && qkv_rot, qkv_fuse && qkv_pc, &qkv_rel);
            fast_cps.push_back({"after_qkv", qkv});

            std::string qr = gb_fast.next_blob("qr"), kr = gb_fast.next_blob("kr"), vr = gb_fast.next_blob("vr");
            gb_fast.add_fibo_qkv_prep(qkv, "in_cos", "in_sin", qr, kr, vr,
                                      prefix + ".attention.q_norm.weight", prefix + ".attention.k_norm.weight",
                                      st, kHeads, kHeadDim, kNormEps, qkv_rel);
            fast_cps.push_back({"after_qkv_prep", qr});

            std::string a2 = gb_fast.next_blob("a2");
            gb_fast.add_fibo_flash_attn(qr, kr, vr, "", "", a2, true, 0.f);
            fast_cps.push_back({"after_flash_attn", a2});

            bool out_rot = false, out_pc = false;
            bool out_fuse = gb_fast.linear_can_fuse_int8(prefix + ".attention.out", st, out_rot, out_pc);
            std::string ao = gb_fast.next_blob("ao");
            std::vector<float> out_rel;
            gb_fast.add_linear_fused(a2, ao, prefix + ".attention.out", st, false, out_fuse && out_pc, &out_rel);
            fast_cps.push_back({"after_attn_out", ao});

            std::string x1 = gb_fast.next_blob("x1");
            gb_fast.add_fibo_norm_gateres("in_x", ao, gmsa, "in_split", x1,
                                          prefix + ".attention_norm2.weight", st, kDim, kNormEps, out_rel);
            fast_cps.push_back({"after_x1", x1});

            bool w13_rot = false, w13_pc = false;
            bool w13_fuse = gb_fast.linear_can_fuse_int8(prefix + ".feed_forward.w13", st, w13_rot, w13_pc);
            std::string fm1 = gb_fast.next_blob("fm1");
            gb_fast.add_fibo_norm_mod_rot(x1, smlp, "in_split", fm1,
                                          prefix + ".ffn_norm1.weight", st, kDim, kNormEps, w13_fuse && w13_rot);
            fast_cps.push_back({"after_nmr2", fm1});

            std::string w13 = gb_fast.next_blob("w13");
            std::vector<float> w13_rel;
            gb_fast.add_linear_fused(fm1, w13, prefix + ".feed_forward.w13", st,
                                     w13_fuse && w13_rot, w13_fuse && w13_pc, &w13_rel);
            fast_cps.push_back({"after_w13", w13});

            bool w2_rot = false, w2_pc = false;
            bool w2_fuse = gb_fast.linear_can_fuse_int8(prefix + ".feed_forward.w2", st, w2_rot, w2_pc);
            std::string swg = gb_fast.next_blob("swg");
            if (w2_fuse && w2_rot) {
                gb_fast.add_swiglu_convrot(w13, swg, kHidden, w13_rel);
            } else {
                gb_fast.add_swiglu(w13, swg);
            }
            fast_cps.push_back({"after_swgrot", swg});

            std::string fo = gb_fast.next_blob("fo");
            std::vector<float> w2_rel;
            gb_fast.add_linear_fused(swg, fo, prefix + ".feed_forward.w2", st,
                                     w2_fuse && w2_rot, w2_fuse && w2_pc, &w2_rel);
            fast_cps.push_back({"after_w2", fo});

            gb_fast.add_fibo_norm_gateres(x1, fo, gmlp, "in_split", "out_x",
                                          prefix + ".ffn_norm2.weight", st, kDim, kNormEps, w2_rel);
            fast_cps.push_back({"after_out", "out_x"});
        }

        auto make_net = [&](const GraphBuilder& gb, ncnn::Net& net) -> bool {
            net.opt = make_ncnn_option(cfg, false);
            net.set_vulkan_device(0);
            net.opt.blob_vkallocator = &blob_alloc;
            net.opt.workspace_vkallocator = &blob_alloc;
            net.opt.staging_vkallocator = &stage_alloc;
            if (!gb.load_into(net, &err)) { fprintf(stderr, "load_into failed: %s\n", err.c_str()); return false; }
            return true;
        };

        ncnn::Net net_ref, net_fast;
        if (!make_net(gb_ref, net_ref)) return 1;
        if (!make_net(gb_fast, net_fast)) return 1;

        for (int S : {4352, 8512}) {
            ncnn::Mat x(kDim, S), cos_m(64, S), sin_m(64, S), adaln(256, 2), split(4);
            fill_deterministic(x, 0.8f, 100 + S);
            for (int i = 0; i < S; i++) {
                float* cp = cos_m.row(i);
                float* sp = sin_m.row(i);
                for (int d = 0; d < 64; d++) {
                    float ang = (float)(i % 64) * 0.05f + (float)d * 0.1f;
                    cp[d] = std::cos(ang);
                    sp[d] = std::sin(ang);
                }
            }
            fill_deterministic(adaln, 0.5f, 200 + S);
            split[0] = 1; split[1] = 0; split[2] = 17; split[3] = 0; // [256, 4352)

            ncnn::VkMat x_vk, cos_vk, sin_vk, adaln_vk, split_vk;
            {
                ncnn::Option opt_p1 = net_fast.opt;
                opt_p1.use_packing_layout = false;
                ncnn::VkCompute ucmd(vkdev);
                ucmd.record_upload(x, x_vk, opt_p1);
                ucmd.record_upload(cos_m, cos_vk, opt_p1);
                ucmd.record_upload(sin_m, sin_vk, opt_p1);
                ucmd.record_upload(adaln, adaln_vk, opt_p1);
                ucmd.record_upload(split, split_vk, opt_p1);
                ucmd.submit_and_wait();
            }

            auto run_and_time = [&](ncnn::Net& net, ncnn::Mat& out_cpu) -> double {
                double best_ms = 1e9;
                for (int iter = 0; iter < 3; iter++) {
                    auto t0 = std::chrono::steady_clock::now();
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::VkMat out_vk;
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input("in_x", x_vk);
                    ex.input("in_cos", cos_vk);
                    ex.input("in_sin", sin_vk);
                    ex.input("in_adaln", adaln_vk);
                    ex.input("in_split", split_vk);
                    int ret = ex.extract("out_x", out_vk, cmd);
                    if (ret != 0) { fprintf(stderr, "extract failed: %d\n", ret); return -1.0; }
                    if (iter == 2) {
                        ncnn::VkMat out_p1 = out_vk;
                        if (out_vk.elempack != 1) {
                            vkdev->convert_packing(out_vk, out_p1, 1, cmd, net.opt);
                        }
                        cmd.record_download(out_p1, out_cpu, net.opt);
                    }
                    cmd.submit_and_wait();
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (iter < 2 && ms < best_ms) best_ms = ms;
                }
                return best_ms;
            };

            ncnn::Mat out_ref, out_fast;
            double ms_ref = run_and_time(net_ref, out_ref);
            double ms_fast = run_and_time(net_fast, out_fast);
            printf("\n=== S=%d ===\n", S);
            printf("  UNFUSED: %.2f ms  |  FUSED: %.2f ms  |  SPEEDUP: %.2fx\n",
                   ms_ref, ms_fast, ms_ref / ms_fast);
            compare_mats("FUSED vs UNFUSED", out_ref, out_fast);

            double prev_ms = 0.0;
            printf("  FUSED Breakdown for S=%d:\n", S);
            for (const auto& cp : fast_cps) {
                double best_ms = 1e9;
                for (int r = 0; r < 2; r++) {
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::VkMat out_vk;
                    ncnn::Extractor ex = net_fast.create_extractor();
                    ex.input("in_x", x_vk);
                    ex.input("in_cos", cos_vk);
                    ex.input("in_sin", sin_vk);
                    ex.input("in_adaln", adaln_vk);
                    ex.input("in_split", split_vk);
                    auto t0 = std::chrono::steady_clock::now();
                    int cret = ex.extract(cp.second.c_str(), out_vk, cmd);
                    cmd.submit_and_wait();
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (cret != 0) printf("    [%s] FAILED ret=%d\n", cp.first.c_str(), cret);
                    if (ms < best_ms) best_ms = ms;
                }
                printf("    %-18s cumul=%6.2f ms  delta=%+6.2f ms\n", cp.first.c_str(), best_ms, best_ms - prev_ms);
                prev_ms = best_ms;
            }

            x_vk.release(); cos_vk.release(); sin_vk.release(); adaln_vk.release(); split_vk.release();
            blob_alloc.clear();
        }

        // -----------------------------------------------------------------
        // 3. Test Dual-KV FiboFlashAttn (Q, K_main, V_main, K_ref, V_ref) vs Full (Q, [K_main;K_ref], [V_main;V_ref])
        // -----------------------------------------------------------------
        {
            printf("\n=== Testing Dual-KV FiboFlashAttn ===\n");
            GraphBuilder gb_full, gb_dual;
            gb_full.add_input("Q"); gb_full.add_input("K"); gb_full.add_input("V");
            gb_full.add_fibo_flash_attn("Q", "K", "V", "", "", "O", true, 0.f);

            gb_dual.add_input("Q"); gb_dual.add_input("Km"); gb_dual.add_input("Vm");
            gb_dual.add_input("Kr"); gb_dual.add_input("Vr");
            gb_dual.add_fibo_flash_attn("Q", "Km", "Vm", "Kr", "Vr", "O", true, 0.f);

            ncnn::Net n_full, n_dual;
            if (!make_net(gb_full, n_full) || !make_net(gb_dual, n_dual)) return 1;

            const int Sq = 4352, Sm = 4352, Sr = 4160, H = 28, D = 128;
            ncnn::Mat Q(D, Sq, H), Km(D, Sm, H), Vm(D, Sm, H), Kr(D, Sr, H), Vr(D, Sr, H);
            ncnn::Mat Kfull(D, Sm + Sr, H), Vfull(D, Sm + Sr, H);
            fill_deterministic(Q, 1.0f, 1);
            fill_deterministic(Km, 1.0f, 2);
            fill_deterministic(Vm, 1.0f, 3);
            fill_deterministic(Kr, 1.0f, 4);
            fill_deterministic(Vr, 1.0f, 5);
            for (int h = 0; h < H; h++) {
                std::memcpy(Kfull.channel(h).row(0), Km.channel(h).row(0), (size_t)Sm * D * sizeof(float));
                std::memcpy(Kfull.channel(h).row(Sm), Kr.channel(h).row(0), (size_t)Sr * D * sizeof(float));
                std::memcpy(Vfull.channel(h).row(0), Vm.channel(h).row(0), (size_t)Sm * D * sizeof(float));
                std::memcpy(Vfull.channel(h).row(Sm), Vr.channel(h).row(0), (size_t)Sr * D * sizeof(float));
            }
            ncnn::Mat O_full, O_dual;
            {
                ncnn::Extractor ex = n_full.create_extractor();
                ex.input("Q", Q); ex.input("K", Kfull); ex.input("V", Vfull);
                ex.extract("O", O_full);
            }
            {
                ncnn::Extractor ex = n_dual.create_extractor();
                ex.input("Q", Q); ex.input("Km", Km); ex.input("Vm", Vm);
                ex.input("Kr", Kr); ex.input("Vr", Vr);
                ex.extract("O", O_dual);
            }
            compare_mats("Dual-KV vs Concat-KV", O_full, O_dual);

            // Also test dummy 1D Kr/Vr => behaves identically to no-ref!
            ncnn::Mat O_noref, O_dummy;
            {
                ncnn::Extractor ex = n_full.create_extractor();
                ex.input("Q", Q); ex.input("K", Km); ex.input("V", Vm);
                ex.extract("O", O_noref);
            }
            {
                ncnn::Mat dummy(1); dummy[0] = 0.f;
                ncnn::Extractor ex = n_dual.create_extractor();
                ex.input("Q", Q); ex.input("Km", Km); ex.input("Vm", Vm);
                ex.input("Kr", dummy); ex.input("Vr", dummy);
                ex.extract("O", O_dummy);
            }
            compare_mats("Dual-KV(dummy) vs NoRef", O_noref, O_dummy);
            blob_alloc.clear();
        }
    }
    ncnn::destroy_gpu_instance();
    return 0;
}
