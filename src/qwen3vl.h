#pragma once

#include "fibo2_prompt.h"
#include "mat.h"
#include "runtime.h"
#include "safetensors.h"

#include <array>
#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace fibo2 {

class Qwen3VLTokenizer;

// Six 7680-dim text conditioning bundles output by Fibo 2.0's Qwen3-VL-4B encoder:
//   bundle[0] -> Perceiver       : layers (9, 20, 31)
//   bundle[1] -> DiT layer  6 CA : layers (5, 16, 27)
//   bundle[2] -> DiT layer 14 CA : layers (7, 18, 29)
//   bundle[3] -> DiT layer 22 CA : layers (9, 20, 31)
//   bundle[4] -> DiT layer 30 CA : layers (11, 22, 33)
//   bundle[5] -> DiT layer 38 CA : layers (13, 24, 35)
struct Fibo2TextCond {
    int seq_len = 0;
    std::array<ncnn::Mat, 6> bundles; // each is 2D (w=7680, h=seq_len), F32 (BF16-rounded)
};

// Encodes positive (and optional negative) prompts with optional edit images using Qwen3-VL-4B.
// Loads Vision Encoder only when edit_images is non-empty, unloads it before loading LLM,
// and unloads LLM completely before returning so VRAM is 100% free for VAE & DiT.
bool encode_fibo2_conditions(const std::string& te_safetensors_path,
                             const RuntimeConfig& config,
                             const std::vector<int>& pos_ids,
                             const std::vector<PreparedEditImage>& edit_images,
                             Fibo2TextCond& out_pos,
                             const std::vector<int>* neg_ids = nullptr,
                             Fibo2TextCond* out_neg = nullptr,
                             double* vision_ms = nullptr,
                             double* text_ms = nullptr,
                             std::string* error = nullptr);

struct Qwen3VLGenParams {
    int max_new_tokens = 768;
    float temperature = 0.6f;        // <= 0 => greedy argmax
    float top_p = 0.9f;
    int top_k = 40;
    float repetition_penalty = 1.05f;
    uint64_t seed = 0;               // 0 => random
    bool stop_on_json_close = false; // stop immediately once root {...} closes
    int json_initial_depth = 0;      // 1 if assistant prompt was prefilled with "{"
};

// Autoregressive text (+ vision) generation using the full 36-layer Qwen3-VL-4B-Instruct
// checkpoint (with native ncnn Vulkan SDPA KV-cache) and tied embed_tokens lm_head.
// Unloads all models & KV-cache VRAM completely before returning.
bool qwen3vl_generate_text(const std::string& te_safetensors_path,
                           const RuntimeConfig& config,
                           const Qwen3VLTokenizer& tokenizer,
                           const std::vector<int>& prompt_ids,
                           const std::vector<PreparedEditImage>& edit_images,
                           const Qwen3VLGenParams& gen_params,
                           std::string& out_text,
                           int* out_num_tokens = nullptr,
                           double* out_elapsed_ms = nullptr,
                           const std::function<void(int generated_tokens, int max_tokens)>& progress_cb = nullptr,
                           const std::atomic<bool>* cancel_flag = nullptr,
                           std::string* error = nullptr);

} // namespace fibo2
