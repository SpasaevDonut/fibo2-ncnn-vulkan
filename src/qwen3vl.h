#pragma once

#include "fibo2_prompt.h"
#include "mat.h"
#include "runtime.h"
#include "safetensors.h"

#include <array>
#include <string>
#include <vector>

namespace fibo2 {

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

} // namespace fibo2
