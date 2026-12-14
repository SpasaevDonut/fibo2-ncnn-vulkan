#pragma once

#include "layer.h"
#include "net.h"

namespace fibo2 {

// Group-wise regular Hadamard transform (ConvRot, default group_size=256).
// Applies H_256 = (H_4 \otimes H_4 \otimes H_4 \otimes H_4) / 16 along the last axis (w).
// Symmetric & orthogonal: H = H^T, H^2 = I.
void convrot256_cpu_inplace(float* data, int count_groups);

class ConvRotLayer : public ncnn::Layer {
public:
    ConvRotLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    int group_size_;
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_;
#endif
};

// In-place per-column scaling for 2D matrices (w=N, h=M): y[m, n] *= scale[n].
// Supports pack1 and pack4 in BF16/FP32 storage.
class ChannelScaleLayer : public ncnn::Layer {
public:
    ChannelScaleLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward_inplace(ncnn::Mat& bottom_top_blob, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward_inplace(ncnn::VkMat& bottom_top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    int channels_;
    ncnn::Mat scale_data_;
#if NCNN_VULKAN
    ncnn::VkMat scale_data_gpu_;
    ncnn::Pipeline* pipeline_pack1_;
    ncnn::Pipeline* pipeline_pack4_;
#endif
};

// Fused SwiGLU for 2D matrices (w=2*H, h=M) -> (w=H, h=M): silu(x[:, :H]) * x[:, H:].
class SwiGLULayer : public ncnn::Layer {
public:
    SwiGLULayer();
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_;
#endif
};

// Fibo2 adaLN modulation with optional clean/noisy token range split.
// Inputs:
//   [0] x:      (w=D, h=S)
//   [1] scale:  (w=D, h=1 or 2)  row 0 = clean (t=0), row 1 = noisy (t=sigma*1000)
//   [2] split:  (w=2)            [noisy_start, noisy_end] as floats (if h==1, row 0 used for all)
// Output: x * (1 + scale[is_noisy])
class FiboModulateLayer : public ncnn::Layer {
public:
    FiboModulateLayer();
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_;
#endif
};

// Fibo2 gated residual: x + tanh(gate[is_noisy]) * y
// Inputs:
//   [0] x:      (w=D, h=S)
//   [1] y:      (w=D, h=S)
//   [2] gate:   (w=D, h=1 or 2) or (w=1, h=1) scalar gate (omitted if param 1=1 fixed scalar gate)
//   [3] split:  (w=2 or 4) [noisy_start, noisy_end] or [s_hi, s_lo, e_hi, e_lo] (optional)
class FiboGateResLayer : public ncnn::Layer {
public:
    FiboGateResLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    float fixed_gate_;
    int use_fixed_gate_;
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_;
#endif
};

// Fibo2 FlashAttention (head_dim=128 BF16 KHR Cooperative Matrix, 64x64 tiles, 4 warps,
// zero Q reloads, zero register spill, optional zero-copy K_ref/V_ref cache, optional direct 2D output).
// Params: 0=scale (0 => 1/sqrt(D)), 1=out_2d (0 => 3D (D,S,H), 1 => 2D (H*D,S))
// Inputs: Q, K, V [, K_ref, V_ref]
class FiboFlashAttnLayer : public ncnn::Layer {
public:
    FiboFlashAttnLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    float scale_;
    int out_2d_;
#if NCNN_VULKAN
    bool use_fast_cm_;
    ncnn::Pipeline* pipeline_fa_;
    ncnn::Layer* fallback_sdpa_;
#endif
};

// Fused SwiGLU + optional pre-ChannelScale(2*H) + ConvRot256(H).
// Params: 0=H, 1=use_scale (0 or 1; if 1, ModelBin has 2*H floats)
class SwiGLUConvRotLayer : public ncnn::Layer {
public:
    SwiGLUConvRotLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    int hidden_;
    int use_scale_;
    ncnn::Mat scale_data_;
#if NCNN_VULKAN
    ncnn::VkMat scale_data_gpu_;
    ncnn::Pipeline* pipeline_;
#endif
};

// Fused QKV prep: optional ChannelScale(3*D) + Split(Q,K,V) + Reshape/Permute + QK-RMSNorm + Interleaved RoPE.
// Params: 0=num_heads, 1=head_dim, 2=eps, 3=use_scale (0 or 1)
// ModelBin: q_norm[head_dim], k_norm[head_dim] [, qkv_scale[3*num_heads*head_dim]]
// Inputs: qkv (3*D, S), cos (head_dim/2, S), sin (head_dim/2, S)
// Outputs: Q (head_dim, S, num_heads), K (head_dim, S, num_heads), V (head_dim, S, num_heads)
class FiboQKVPrepLayer : public ncnn::Layer {
public:
    FiboQKVPrepLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    int num_heads_;
    int head_dim_;
    float eps_;
    int use_scale_;
    ncnn::Mat q_norm_, k_norm_, qkv_scale_;
#if NCNN_VULKAN
    ncnn::VkMat q_norm_gpu_, k_norm_gpu_, qkv_scale_gpu_;
    ncnn::Pipeline* pipeline_;
#endif
};

// Fused RMSNorm + FiboModulate + optional ConvRot256.
// Params: 0=D, 1=eps, 2=do_rot (0 or 1)
// ModelBin: norm_weight[D]
// Inputs: x (D, S), scale (D, 1 or 2) [, split (4)]
class FiboNormModRotLayer : public ncnn::Layer {
public:
    FiboNormModRotLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    int dim_;
    float eps_;
    int do_rot_;
    ncnn::Mat norm_w_;
#if NCNN_VULKAN
    ncnn::VkMat norm_w_gpu_;
    ncnn::Pipeline* pipeline_;
#endif
};

// Fused optional ChannelScale(y) + RMSNorm(y) + FiboGateRes(x, y, gate, split).
// Params: 0=D, 1=eps, 2=use_scale (0 or 1), 3=use_fixed_gate (0 or 1), 4=fixed_raw_gate (float)
// ModelBin: norm_weight[D] [, in_scale[D]]
// Inputs: x (D, S), y (D, S) [, gate (D, 1 or 2), split (4)]
class FiboNormGateResLayer : public ncnn::Layer {
public:
    FiboNormGateResLayer();
    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
    int dim_;
    float eps_;
    int use_scale_;
    int use_fixed_gate_;
    float fixed_gate_;
    ncnn::Mat norm_w_, in_scale_;
#if NCNN_VULKAN
    ncnn::VkMat norm_w_gpu_, in_scale_gpu_;
    ncnn::Pipeline* pipeline_;
#endif
};

// Slices the trailing n_ref rows of a 3D (D, S, H) tensor -> (D, n_ref, H), where n_ref = bottom[1].w.
// Used lazily on Edit Step 0 to capture Reference-Image (K_ref, V_ref) cache without downloading non-ref tokens.
class FiboSliceTailLayer : public ncnn::Layer {
public:
    FiboSliceTailLayer();
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif
private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_;
#endif
};

// Register all Fibo2 custom layers on a Net.
void register_fibo2_custom_layers(ncnn::Net& net);

#if NCNN_VULKAN
int compile_spirv_cached(const char* name, const char* glsl_src, const ncnn::Option& opt, std::vector<uint32_t>& out_spirv);
#endif

} // namespace fibo2
