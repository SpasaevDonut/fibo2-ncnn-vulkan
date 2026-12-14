#include "pipeline.h"

#include "fibo2_dit.h"
#include "fibo2_prompt.h"
#include "flux2_vae.h"
#include "qwen3vl.h"
#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

namespace fibo2 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void generate_gaussian_latent(ncnn::Mat& latent, int w, int h, int c, uint64_t seed) {
    latent.create(w, h, c);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const size_t total = (size_t)w * h * c;
    float* ptr = latent;
    // Box-Muller transform for deterministic cross-platform N(0, 1) noise
    size_t i = 0;
    while (i < total) {
        double u1 = std::max(1e-12, uni(rng));
        double u2 = uni(rng);
        double r = std::sqrt(-2.0 * std::log(u1));
        double theta = 6.28318530717958647692 * u2;
        ptr[i++] = (float)(r * std::cos(theta));
        if (i < total)
            ptr[i++] = (float)(r * std::sin(theta));
    }
}

bool check_cancelled(const std::atomic<bool>* cancel_flag, std::string* error) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        if (error) *error = "Generation cancelled";
        return true;
    }
    return false;
}

} // namespace

Fibo2Pipeline::Fibo2Pipeline(const ModelPaths& paths, const RuntimeConfig& cfg)
    : paths_(paths), cfg_(cfg) {}

Fibo2Pipeline::~Fibo2Pipeline() = default;

bool Fibo2Pipeline::is_turbo_model() const {
    std::string lower;
    lower.reserve(paths_.dit_path.size());
    for (unsigned char c : paths_.dit_path) lower.push_back((char)std::tolower(c));
    return lower.find("turbo") != std::string::npos;
}

bool Fibo2Pipeline::generate(const GenerateParams& params,
                             GenerateResult& out,
                             const std::function<void(const ProgressEvent&)>& progress_cb,
                             const std::atomic<bool>* cancel_flag,
                             std::string* error) const {
    const auto t_total0 = Clock::now();
    out = GenerateResult{};

    const bool turbo = is_turbo_model();
    const bool is_edit = !params.input_images.empty();
    const int steps = params.steps > 0 ? params.steps : (turbo ? 4 : 50);
    const float cfg_scale = params.cfg >= 0.0f ? params.cfg : (turbo ? 1.0f : 5.0f);
    const bool use_cfg = (cfg_scale > 1.001f);
    const int batch = std::max(1, params.batch_size);

    uint64_t seed = params.seed;
    if (params.random_seed) {
        std::random_device rd;
        seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    }

    // Resolve output resolution (exact ComfyUI TextEncodeFibo2 logic)
    int out_w = params.width;
    int out_h = params.height;
    std::vector<PreparedEditImage> edit_images;
    if (is_edit) {
        if (!prepare_fibo2_edit_images(params.input_images, out_w, out_h, edit_images)) {
            if (error) *error = "Failed to prepare input images for editing";
            return false;
        }
    } else {
        if (out_w <= 0) out_w = 1024;
        if (out_h <= 0) out_h = 1024;
        out_w = std::max(64, (out_w / 16) * 16);
        out_h = std::max(64, (out_h / 16) * 16);
    }

    out.width = out_w;
    out.height = out_h;
    out.steps = steps;
    out.cfg = cfg_scale;
    out.seed = seed;
    out.is_edit = is_edit;

    auto emit_progress = [&](const std::string& stage, const std::string& msg,
                             float frac, int step = 0, int total_steps = 0,
                             int block = 0, int total_blocks = 0) {
        if (progress_cb) {
            ProgressEvent ev;
            ev.stage = stage;
            ev.message = msg;
            ev.step = step;
            ev.total_steps = total_steps;
            ev.block = block;
            ev.total_blocks = total_blocks;
            ev.fraction = std::max(0.0f, std::min(1.0f, frac));
            progress_cb(ev);
        }
    };

    // ------------------------------------------------------------------------
    // Stage 1: Tokenize & Qwen3-VL-4B Text (+ Vision) Encoding
    // ------------------------------------------------------------------------
    if (check_cancelled(cancel_flag, error)) return false;
    emit_progress("text_encode", is_edit ? "Encoding prompt + reference image(s) with Qwen3-VL..." : "Encoding prompt with Qwen3-VL...", 0.03f);
    const auto t_te0 = Clock::now();

    // Lazy-load and reuse tokenizer across generations (avoids re-parsing 151K vocab + 167K merges)
    {
        std::lock_guard<std::mutex> lk(tok_mu_);
        if (!tokenizer_) {
            std::unique_ptr<Qwen3VLTokenizer> t(new Qwen3VLTokenizer());
            if (!t->load(paths_.tokenizer_vocab, paths_.tokenizer_merges, error))
                return false;
            tokenizer_ = std::move(t);
        }
    }

    const std::vector<int> pos_ids = tokenize_fibo2_positive(*tokenizer_, params.prompt, edit_images);
    std::vector<int> neg_ids;
    if (use_cfg)
        neg_ids = tokenize_fibo2_negative(*tokenizer_, params.negative_prompt);

    Fibo2TextCond pos_tc, neg_tc;
    if (!encode_fibo2_conditions(paths_.te_path, cfg_, pos_ids, edit_images, pos_tc,
                                 use_cfg ? &neg_ids : nullptr,
                                 use_cfg ? &neg_tc : nullptr,
                                 nullptr, nullptr, error))
        return false;
    out.timings.text_encode_ms = elapsed_ms(t_te0);
    trim_host_memory();

    // ------------------------------------------------------------------------
    // Stage 2: FLUX.2 VAE Reference Image Encoding (Edit mode only)
    // ------------------------------------------------------------------------
    std::vector<ncnn::Mat> ref_latents;
    if (is_edit) {
        if (check_cancelled(cancel_flag, error)) return false;
        emit_progress("vae_encode", "Encoding reference image(s) with FLUX.2 VAE...", 0.14f);
        const auto t_ve0 = Clock::now();

        std::vector<RgbImage> vae_imgs;
        vae_imgs.reserve(edit_images.size());
        for (const auto& ei : edit_images) vae_imgs.push_back(ei.vae_image);

        if (!flux2_vae_encode_batch(paths_.vae_path, cfg_, vae_imgs, ref_latents, nullptr, error))
            return false;
        out.timings.vae_encode_ms = elapsed_ms(t_ve0);
    }
    // Free prepared RGB reference copies now that vision + VAE latents are encoded
    std::vector<PreparedEditImage>().swap(edit_images);

    // ------------------------------------------------------------------------
    // Stage 3: Load LoRA Stack (if any) + DiT Perceiver & Cross-Attention KV Precomputation
    // ------------------------------------------------------------------------
    if (check_cancelled(cancel_flag, error)) return false;

    LoraStack lora_stack;
    const LoraStack* lora_ptr = nullptr;
    if (!params.loras.empty()) {
        emit_progress("dit_precompute", "Loading LoRA adapter(s)...", 0.16f);
        std::string ldir = !params.lora_dir.empty() ? params.lora_dir : paths_.lora_dir;
        if (!lora_stack.load(params.loras, ldir, error))
            return false;
        if (!lora_stack.empty())
            lora_ptr = &lora_stack;
    }

    emit_progress("dit_precompute", "Running DiT Perceiver & text KV projection...", 0.18f);
    const auto t_pre0 = Clock::now();

    std::vector<const Fibo2TextCond*> tc_ptrs = {&pos_tc};
    if (use_cfg) tc_ptrs.push_back(&neg_tc);
    std::vector<Fibo2DiTCond> dit_conds;
    if (!Fibo2DiT::precompute_conds(paths_.dit_path, cfg_, tc_ptrs, dit_conds, lora_ptr, error))
        return false;
    // Free raw 7680-dim bundles immediately
    pos_tc = Fibo2TextCond{};
    neg_tc = Fibo2TextCond{};
    out.timings.dit_precompute_ms = elapsed_ms(t_pre0);

    // ------------------------------------------------------------------------
    // Stage 4: Load Fibo 2.0 DiT Backbone & Denoise
    // ------------------------------------------------------------------------
    if (check_cancelled(cancel_flag, error)) return false;
    emit_progress("dit_load", "Loading Fibo 2.0 8.2B DiT backbone...", 0.24f);
    const auto t_load0 = Clock::now();

    const int lat_w = out_w / 16;
    const int lat_h = out_h / 16;
    int max_seq_len = dit_conds[0].num_gist + lat_w * lat_h;
    for (const auto& r : ref_latents)
        max_seq_len += r.w * r.h;
    if (use_cfg && dit_conds.size() > 1)
        max_seq_len = std::max(max_seq_len, dit_conds[1].num_gist + lat_w * lat_h + (int)(max_seq_len - dit_conds[0].num_gist - lat_w * lat_h));

    std::vector<ncnn::Mat> denoised_latents((size_t)batch);
    {
        Fibo2DiT dit;
        if (!dit.load(paths_.dit_path, cfg_, max_seq_len, lora_ptr, error))
            return false;
        // Free CPU FP32 LoRA tables immediately now that DiT graphs/chunks are built
        lora_stack.clear();
        lora_ptr = nullptr;
        trim_host_memory();
        out.vram_blocks = dit.vram_blocks();
        out.host_blocks = dit.host_blocks();
        out.timings.dit_load_ms = elapsed_ms(t_load0);

        const std::vector<float> sigmas = compute_sigmas(params.scheduler, steps, params.shift, out_w, out_h);

        const auto t_den0 = Clock::now();
        const int total_passes = batch * steps * (use_cfg ? 2 : 1);
        int pass_done = 0;

        for (int b = 0; b < batch; b++) {
            ncnn::Mat lat;
            generate_gaussian_latent(lat, lat_w, lat_h, 128, seed + (uint64_t)b);

            const bool enable_kv = params.use_ref_kv_cache && !ref_latents.empty() && steps > 1;
            Fibo2RefKVCache kv_pos, kv_neg;

            for (int s = 0; s < steps; s++) {
                if (check_cancelled(cancel_flag, error)) return false;
                const float sigma = sigmas[s];
                const float sigma_next = sigmas[s + 1];
                const float dt = sigma_next - sigma;

                auto make_blk_cb = [&](int cur_pass) {
                    return [&, cur_pass, s, b](int done_blk, int total_blk) {
                        float step_prog = ((float)cur_pass + (float)done_blk / (float)total_blk) / (float)total_passes;
                        char msg[128];
                        if (batch > 1)
                            std::snprintf(msg, sizeof(msg), "Denoising [%d/%d] step %d/%d (%d/%d blocks)...",
                                          b + 1, batch, s + 1, steps, done_blk, total_blk);
                        else
                            std::snprintf(msg, sizeof(msg), "Denoising step %d/%d (%d/%d blocks)...",
                                          s + 1, steps, done_blk, total_blk);
                        emit_progress("denoise", msg, 0.30f + 0.62f * step_prog, s + 1, steps, done_blk, total_blk);
                    };
                };

                ncnn::Mat v_pos;
                if (!dit.forward(lat, sigma, dit_conds[0], ref_latents, v_pos, make_blk_cb(pass_done), error,
                                 enable_kv ? &kv_pos : nullptr, cancel_flag))
                    return false;
                pass_done++;

                if (use_cfg) {
                    if (check_cancelled(cancel_flag, error)) return false;
                    ncnn::Mat v_neg;
                    if (!dit.forward(lat, sigma, dit_conds[1], ref_latents, v_neg, make_blk_cb(pass_done), error,
                                     enable_kv ? &kv_neg : nullptr, cancel_flag))
                        return false;
                    pass_done++;

                    const size_t total = (size_t)lat_w * lat_h * 128;
                    float* lp = lat;
                    const float* vp = v_pos;
                    const float* vn = v_neg;
                    #pragma omp parallel for
                    for (size_t i = 0; i < total; i++) {
                        const float v = vn[i] + cfg_scale * (vp[i] - vn[i]);
                        lp[i] += dt * v;
                    }
                } else {
                    const size_t total = (size_t)lat_w * lat_h * 128;
                    float* lp = lat;
                    const float* vp = v_pos;
                    #pragma omp parallel for
                    for (size_t i = 0; i < total; i++)
                        lp[i] += dt * vp[i];
                }
            }
            kv_pos.clear();
            kv_neg.clear();
            trim_host_memory();
            denoised_latents[b] = lat;
        }
        out.timings.denoise_ms = elapsed_ms(t_den0);
        dit.unload();
    }

    // ------------------------------------------------------------------------
    // Stage 5: FLUX.2 VAE Decoding
    // ------------------------------------------------------------------------
    if (check_cancelled(cancel_flag, error)) return false;
    emit_progress("vae_decode", "Decoding latent to image with FLUX.2 VAE...", 0.94f);
    const auto t_vd0 = Clock::now();

    if (!flux2_vae_decode_batch(paths_.vae_path, cfg_, denoised_latents, out.images, nullptr, error))
        return false;
    out.timings.vae_decode_ms = elapsed_ms(t_vd0);
    out.timings.total_ms = elapsed_ms(t_total0);
    trim_host_memory();

    emit_progress("done", "Complete", 1.0f, steps, steps);
    return true;
}

bool Fibo2Pipeline::enhance_prompt(const EnhanceConfig& ecfg,
                                   const std::string& prompt,
                                   const std::vector<RgbImage>& input_images,
                                   EnhanceResult& out,
                                   const std::function<void(const std::string&, float)>& progress_cb,
                                   const std::atomic<bool>* cancel_flag,
                                   std::string* error) const {
    const Qwen3VLTokenizer* tok = nullptr;
    if (ecfg.backend == EnhanceBackend::Builtin ||
        (ecfg.backend == EnhanceBackend::Auto && ecfg.llama_model.empty())) {
        std::lock_guard<std::mutex> lk(tok_mu_);
        if (!tokenizer_) {
            std::unique_ptr<Qwen3VLTokenizer> t(new Qwen3VLTokenizer());
            if (!t->load(paths_.tokenizer_vocab, paths_.tokenizer_merges, error))
                return false;
            tokenizer_ = std::move(t);
        }
        tok = tokenizer_.get();
    }
    return enhance_fibo2_prompt(paths_, cfg_, ecfg, prompt, input_images, out, tok,
                                progress_cb, cancel_flag, error);
}

} // namespace fibo2
