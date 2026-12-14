#pragma once

#include "image_io.h"
#include "tokenizer.h"

#include <string>
#include <utility>
#include <vector>

namespace fibo2 {

struct PreparedEditImage {
    RgbImage vae_image;     // cropped/resized to target or trained_size (multiple of 16)
    RgbImage vision_image;  // thumbnail(768) -> smart_resize(32, 3136, 1605632)
    int grid_h = 0;         // vision_image.height / 16
    int grid_w = 0;         // vision_image.width / 16
    int merged_tokens = 0;  // (grid_h / 2) * (grid_w / 2)
};

// Bria Fibo 2.0 trained resolution (~1 MP multiple of 16) for a given aspect ratio.
std::pair<int, int> fibo2_trained_size(double aspect_ratio);

// Qwen3-VL smart_resize(height, width, factor=32, min_pixels=3136, max_pixels=1605632).
std::pair<int, int> qwen3vl_smart_resize(int height, int width,
                                         int factor = 32,
                                         int min_pixels = 3136,
                                         int max_pixels = 1605632);

// Prepare input images for Fibo 2.0 editing (matches ComfyUI TextEncodeFibo2).
// If req_width / req_height == 0, computes trained_size from images[0].
bool prepare_fibo2_edit_images(const std::vector<RgbImage>& raw_images,
                               int& width, int& height,
                               std::vector<PreparedEditImage>& out_images);

// Format positive prompt (plain text or structured JSON caption, T2I or Edit)
// into the exact Qwen3-VL chat turn string and tokenize it with expanded <|image_pad|> tokens.
std::vector<int> tokenize_fibo2_positive(const Qwen3VLTokenizer& tokenizer,
                                         const std::string& prompt,
                                         const std::vector<PreparedEditImage>& edit_images);

// Format negative prompt (empty -> Fibo 2.0 NULL_CAPTION; non-empty -> raw in chat template, no images).
std::vector<int> tokenize_fibo2_negative(const Qwen3VLTokenizer& tokenizer,
                                         const std::string& negative_prompt);

} // namespace fibo2
