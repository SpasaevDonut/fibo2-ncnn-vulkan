#include "fibo2_prompt.h"
#include "flux2_vae.h"
#include "gpu.h"
#include "image_io.h"
#include "qwen3vl.h"
#include "runtime.h"
#include "tokenizer.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace fibo2;

int main(int argc, char** argv) {
    if (ncnn::create_gpu_instance() != 0) {
        fprintf(stderr, "Vulkan init failed\n");
        return 1;
    }

    int rc = 0;
    {
        RuntimeConfig cfg;
        cfg.use_vulkan = true;
        cfg.gpu_id = 0;
        cfg.use_bf16 = true;
        init_runtime_budget(cfg);

        const std::string model_dir = (argc > 1 && argv[1][0]) ? std::string(argv[1]) : "";
        const std::string exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path().string();
        ModelPaths paths;
        std::string err;
        if (!resolve_model_paths(model_dir, "", "", "", exe_dir, paths, &err)) {
            fprintf(stderr, "resolve_model_paths failed (pass model dir as argv[1] or set FIBO2_MODEL_DIR): %s\n", err.c_str());
            rc = 1;
            goto done;
        }
        printf("Resolved:\n  DiT: %s\n  TE:  %s\n  VAE: %s\n  Voc: %s\n",
               paths.dit_path.c_str(), paths.te_path.c_str(),
               paths.vae_path.c_str(), paths.tokenizer_vocab.c_str());

        // 1. Test FLUX.2 VAE encode -> decode roundtrip on a smooth synthetic colorful 512x512 image
        RgbImage test_img;
        test_img.width = 512;
        test_img.height = 512;
        test_img.rgb.resize(512 * 512 * 3);
        for (int y = 0; y < 512; y++) {
            for (int x = 0; x < 512; x++) {
                float u = x / 511.f, v = y / 511.f;
                float r = 0.5f + 0.4f * std::sin(u * 12.f) * std::cos(v * 8.f);
                float g = 0.5f + 0.4f * std::cos((u + v) * 9.f);
                float b = 0.2f + 0.7f * u * (1.f - v * 0.5f);
                size_t idx = ((size_t)y * 512 + x) * 3;
                test_img.rgb[idx + 0] = (uint8_t)std::lround(r * 255.f);
                test_img.rgb[idx + 1] = (uint8_t)std::lround(g * 255.f);
                test_img.rgb[idx + 2] = (uint8_t)std::lround(b * 255.f);
            }
        }

        ncnn::Mat lat;
        double enc_ms = 0, dec_ms = 0;
        if (!flux2_vae_encode(paths.vae_path, cfg, test_img, lat, &enc_ms, &err)) {
            fprintf(stderr, "VAE encode failed: %s\n", err.c_str());
            rc = 1;
            goto done;
        }
        printf("VAE encode OK: latent=(%d,%d,%d) time=%.1f ms\n", lat.w, lat.h, lat.c, enc_ms);

        // Compute latent stats
        double lsum = 0, lsq = 0;
        for (int c = 0; c < lat.c; c++) {
            const float* p = lat.channel(c);
            for (int i = 0; i < lat.w * lat.h; i++) {
                lsum += p[i];
                lsq += (double)p[i] * p[i];
            }
        }
        double nlat = (double)lat.w * lat.h * lat.c;
        double lmean = lsum / nlat;
        double lstd = std::sqrt(std::max(0.0, lsq / nlat - lmean * lmean));
        printf("VAE latent stats: mean=%.4f std=%.4f\n", lmean, lstd);

        RgbImage recon;
        if (!flux2_vae_decode(paths.vae_path, cfg, lat, recon, &dec_ms, &err)) {
            fprintf(stderr, "VAE decode failed: %s\n", err.c_str());
            rc = 1;
            goto done;
        }
        double mse = 0.0;
        for (size_t i = 0; i < test_img.rgb.size(); i++) {
            double d = (double)test_img.rgb[i] - (double)recon.rgb[i];
            mse += d * d;
        }
        mse /= test_img.rgb.size();
        double psnr = 10.0 * std::log10(255.0 * 255.0 / std::max(1e-9, mse));
        printf("VAE decode OK: img=(%dx%d) time=%.1f ms PSNR=%.2f dB\n", recon.width, recon.height, dec_ms, psnr);
        if (psnr < 28.0) {
            fprintf(stderr, "VAE PSNR too low!\n");
            rc = 1;
            goto done;
        }

        // 2. Test Tokenizer + Qwen3-VL-4B (both T2I and Edit with Vision + DeepStack!)
        Qwen3VLTokenizer tok;
        if (!tok.load(paths.tokenizer_vocab, paths.tokenizer_merges, &err)) {
            fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str());
            rc = 1;
            goto done;
        }
        printf("Tokenizer loaded: vocab=%zu\n", tok.vocab_size());

        // Test Edit (Vision + DeepStack + LLM)
        int ew = 512, eh = 512;
        std::vector<PreparedEditImage> edit_imgs;
        if (!prepare_fibo2_edit_images({test_img}, ew, eh, edit_imgs)) {
            fprintf(stderr, "prepare_fibo2_edit_images failed\n");
            rc = 1;
            goto done;
        }
        printf("Prepared edit image: vae=%dx%d vision=%dx%d grid=%dx%d merged_tokens=%d\n",
               edit_imgs[0].vae_image.width, edit_imgs[0].vae_image.height,
               edit_imgs[0].vision_image.width, edit_imgs[0].vision_image.height,
               edit_imgs[0].grid_h, edit_imgs[0].grid_w, edit_imgs[0].merged_tokens);

        std::vector<int> pos_ids = tokenize_fibo2_positive(tok, "Change the colors to warm sunset tones.", edit_imgs);
        std::vector<int> neg_ids = tokenize_fibo2_negative(tok, "");
        printf("Tokenized: pos_ids=%zu neg_ids=%zu\n", pos_ids.size(), neg_ids.size());

        Fibo2TextCond cond_pos, cond_neg;
        double vis_ms = 0, te_ms = 0;
        if (!encode_fibo2_conditions(paths.te_path, cfg, pos_ids, edit_imgs, cond_pos, &neg_ids, &cond_neg, &vis_ms, &te_ms, &err)) {
            fprintf(stderr, "encode_fibo2_conditions failed: %s\n", err.c_str());
            rc = 1;
            goto done;
        }

        // Verify no NaN/Inf and unit RMS ~ 1.0
        for (int b = 0; b < 6; b++) {
            const ncnn::Mat& m = cond_pos.bundles[b];
            double rms_sum = 0.0;
            int bad = 0;
            for (int r = 0; r < m.h; r++) {
                const float* p = m.row(r);
                double sq = 0.0;
                for (int c = 0; c < m.w; c++) {
                    if (!std::isfinite(p[c])) bad++;
                    sq += (double)p[c] * p[c];
                }
                rms_sum += std::sqrt(sq / m.w);
            }
            printf("  pos bundle[%d] shape=(%d,%d) mean_rms=%.4f bad=%d\n", b, m.w, m.h, rms_sum / m.h, bad);
            if (bad > 0 || std::fabs(rms_sum / m.h - 1.0) > 0.05) {
                fprintf(stderr, "Invalid bundle stats!\n");
                rc = 1;
                goto done;
            }
        }
        printf("Qwen3-VL-4B Vision=%.1f ms, LLM (pos+neg)=%.1f ms — PASS!\n", vis_ms, te_ms);
    }

done:
    ncnn::destroy_gpu_instance();
    return rc;
}
