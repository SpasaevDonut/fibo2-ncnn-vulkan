#pragma once

#include "image_io.h"
#include "lora.h"
#include "prompt_enhancer.h"
#include "runtime.h"
#include "scheduler.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace fibo2 {

class Qwen3VLTokenizer;

struct GenerateParams {
    std::string prompt;
    std::string negative_prompt;
    std::vector<RgbImage> input_images; // empty => Text-to-Image; 1..16 => Image Editing
    int width = 0;                      // 0 => auto (1024 for T2I, trained_size for Edit)
    int height = 0;                     // 0 => auto
    int steps = 0;                      // 0 => auto (4 for turbo, 50 for dev)
    float cfg = -1.0f;                  // <0 => auto (1.0 for turbo, 5.0 for dev)
    float shift = 1.15f;                // ModelSamplingFlux shift (default 1.15)
    SchedulerType scheduler = SchedulerType::Simple;
    uint64_t seed = 0;
    bool random_seed = false;
    int batch_size = 1;
    std::vector<LoraSpec> loras;        // 0..N LoRA adapters stacked on DiT
    std::string lora_dir;               // optional override for resolving relative LoRA filenames
    bool use_ref_kv_cache = true;       // Cache reference-image K/V after step 0 (FluxKVCache / KV-Edit)
};

struct ProgressEvent {
    std::string stage;    // "text_encode", "vae_encode", "dit_precompute", "dit_load", "denoise", "vae_decode", "done"
    std::string message;
    int step = 0;
    int total_steps = 0;
    int block = 0;
    int total_blocks = 0;
    float fraction = 0.0f; // 0.0 .. 1.0 overall progress
};

struct StageTimings {
    double text_encode_ms = 0.0;
    double vae_encode_ms = 0.0;
    double dit_precompute_ms = 0.0;
    double dit_load_ms = 0.0;
    double denoise_ms = 0.0;
    double vae_decode_ms = 0.0;
    double total_ms = 0.0;
};

struct GenerateResult {
    std::vector<RgbImage> images;
    int width = 0;
    int height = 0;
    int steps = 0;
    float cfg = 1.0f;
    uint64_t seed = 0;
    bool is_edit = false;
    int vram_blocks = 0;
    int host_blocks = 0;
    StageTimings timings;
};

class Fibo2Pipeline {
public:
    Fibo2Pipeline(const ModelPaths& paths, const RuntimeConfig& cfg);
    ~Fibo2Pipeline();

    bool is_turbo_model() const;

    bool generate(const GenerateParams& params,
                  GenerateResult& out,
                  const std::function<void(const ProgressEvent&)>& progress_cb = nullptr,
                  const std::atomic<bool>* cancel_flag = nullptr,
                  std::string* error = nullptr) const;

    bool enhance_prompt(const EnhanceConfig& ecfg,
                        const std::string& prompt,
                        const std::vector<RgbImage>& input_images,
                        EnhanceResult& out,
                        const std::function<void(const std::string& msg, float frac)>& progress_cb = nullptr,
                        const std::atomic<bool>* cancel_flag = nullptr,
                        std::string* error = nullptr) const;

private:
    ModelPaths paths_;
    RuntimeConfig cfg_;
    mutable std::mutex tok_mu_;
    mutable std::unique_ptr<Qwen3VLTokenizer> tokenizer_;
};

} // namespace fibo2
