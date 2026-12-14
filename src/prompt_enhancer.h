#pragma once

#include "image_io.h"
#include "runtime.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace fibo2 {

class Qwen3VLTokenizer;

enum class EnhanceBackend {
    Auto,     // Uses LlamaCpp if llama_bin + llama_model are configured, otherwise Builtin Qwen3-VL
    Builtin,  // Autoregressive generation on the built-in Qwen3-VL-4B checkpoint (--te)
    LlamaCpp, // External llama.cpp binary (llama-cli / llama-mtmd-cli / llama-completion) + GGUF model
};

enum class EnhanceMode {
    VglJson,  // Structured Fibo 2.0 VGL JSON blueprint (T2I or Edit)
    RichText, // Detailed natural-language prompt expansion
};

struct EnhanceConfig {
    EnhanceBackend backend = EnhanceBackend::Auto;
    EnhanceMode mode = EnhanceMode::VglJson;

    // External llama.cpp settings (used when backend == LlamaCpp or Auto with model set)
    std::string llama_bin;    // e.g. "llama-cli", "llama-mtmd-cli", or "/path/to/llama-cli"
    std::string llama_model;  // path to .gguf model (e.g. FIBO-VLM-prompt-to-JSON.gguf, Qwen3-VL.gguf, etc.)
    std::string llama_mmproj; // optional path to .gguf vision projector (for reference images in Edit mode)
    std::string llama_args;   // optional extra CLI flags (e.g. "-ngl 99 -c 4096")

    int max_tokens = 768;
    float temperature = 0.6f;
    uint64_t seed = 0;        // 0 => random
};

struct EnhanceResult {
    std::string enhanced_prompt;
    std::string raw_output;
    std::string backend_used; // "builtin" or "llama.cpp"
    int generated_tokens = 0;
    double elapsed_ms = 0.0;
};

EnhanceBackend parse_enhance_backend(const std::string& s);
EnhanceMode parse_enhance_mode(const std::string& s);
const char* enhance_backend_name(EnhanceBackend b);
const char* enhance_mode_name(EnhanceMode m);

// Enhance a user prompt (and optional reference images in Edit mode) into a Fibo 2.0
// VGL JSON blueprint or rich natural-language description.
// Supports both built-in autoregressive Qwen3-VL-4B (zero extra downloads, multimodal)
// and calling an external llama.cpp binary with any GGUF (+ optional mmproj).
bool enhance_fibo2_prompt(const ModelPaths& paths,
                          const RuntimeConfig& rcfg,
                          const EnhanceConfig& ecfg,
                          const std::string& prompt,
                          const std::vector<RgbImage>& input_images,
                          EnhanceResult& out,
                          const Qwen3VLTokenizer* shared_tokenizer = nullptr,
                          const std::function<void(const std::string& status_msg, float frac)>& progress_cb = nullptr,
                          const std::atomic<bool>* cancel_flag = nullptr,
                          std::string* error = nullptr);

} // namespace fibo2
