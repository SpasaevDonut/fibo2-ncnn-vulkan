#pragma once

#include "image_io.h"
#include "mat.h"
#include "runtime.h"

#include <string>

namespace fibo2 {

// FLUX.2 VAE Encoder: RGB image (W, H multiples of 16) -> packed & BN-normalized latent
// Output shape: 3D ncnn::Mat (w=W/16, h=H/16, c=128), F32.
bool flux2_vae_encode(const std::string& vae_safetensors_path,
                      const RuntimeConfig& config,
                      const RgbImage& img,
                      ncnn::Mat& out_latent,
                      double* elapsed_ms = nullptr,
                      std::string* error = nullptr);

// Encode multiple images in one VAE session (loads encoder once, unloads before returning).
bool flux2_vae_encode_batch(const std::string& vae_safetensors_path,
                            const RuntimeConfig& config,
                            const std::vector<RgbImage>& imgs,
                            std::vector<ncnn::Mat>& out_latents,
                            double* elapsed_ms = nullptr,
                            std::string* error = nullptr);

// FLUX.2 VAE Decoder: packed & BN-normalized latent (w=W/16, h=H/16, c=128) -> RGB image (W, H).
// Automatically uses spatial tiling if VRAM is tight or resolution is very large.
bool flux2_vae_decode(const std::string& vae_safetensors_path,
                      const RuntimeConfig& config,
                      const ncnn::Mat& latent,
                      RgbImage& out_img,
                      double* elapsed_ms = nullptr,
                      std::string* error = nullptr);

// Decode a batch of latents in one VAE session.
bool flux2_vae_decode_batch(const std::string& vae_safetensors_path,
                            const RuntimeConfig& config,
                            const std::vector<ncnn::Mat>& latents,
                            std::vector<RgbImage>& out_imgs,
                            double* elapsed_ms = nullptr,
                            std::string* error = nullptr);

} // namespace fibo2
