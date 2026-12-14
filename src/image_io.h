#pragma once

#include "mat.h"

#include <cstdint>
#include <string>
#include <vector>

namespace fibo2 {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // width * height * 3, RGB order [0..255]
};

bool load_rgb_image(const std::string& path, RgbImage& out);
bool load_rgb_image_memory(const uint8_t* data, size_t size, RgbImage& out);
bool save_rgb_image(const std::string& path, const RgbImage& img);
bool save_rgb_float_image(const std::string& path, const ncnn::Mat& rgb_chw_01);
bool encode_rgb_png_memory(const RgbImage& img, std::vector<uint8_t>& out_png);

// High-quality resamplers matching PIL / ComfyUI:
//   Lanczos-3 (for VAE ref image scale + center crop)
//   Bicubic Catmull-Rom antialiased (for Qwen3-VL vision encoder input)
bool resize_rgb_lanczos(const RgbImage& src, int dst_w, int dst_h, RgbImage& dst);
bool resize_rgb_bicubic(const RgbImage& src, int dst_w, int dst_h, RgbImage& dst);
// Scale to cover (dst_w, dst_h) with Lanczos, then center crop (matches ComfyUI common_upscale(..., "lanczos", "center"))
bool resize_crop_center_lanczos(const RgbImage& src, int dst_w, int dst_h, RgbImage& dst);

std::string make_batch_output_path(const std::string& base_path, int index, int batch);

} // namespace fibo2
