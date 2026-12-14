#pragma once

#include "datareader.h"
#include "net.h"
#include "safetensors.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace fibo2 {

struct WeightChunk {
    enum class Kind {
        OwnedBytes,       // raw bytes in owned_bytes
        SafetensorsRaw,   // zero-copy slice from SafetensorsFile (padded with zeros to align4)
        SafetensorsAsF32, // converted on-the-fly from BF16/F16/F32 to F32
    };

    Kind kind = Kind::OwnedBytes;
    std::vector<uint8_t> owned_bytes;
    const SafetensorsFile* st = nullptr;
    const TensorInfo* info = nullptr;
    size_t padded_size = 0; // total bytes exposed by this chunk
    bool dontneed_after = false;

    size_t size() const {
        if (kind == Kind::OwnedBytes) return owned_bytes.size();
        return padded_size;
    }
};

// Streaming ncnn::DataReader backed by WeightChunks (zero-copy mmap for INT8/BF16/F32 tensors).
class ChunkedDataReader : public ncnn::DataReader {
public:
    explicit ChunkedDataReader(const std::vector<WeightChunk>& chunks);
    size_t read(void* dst, size_t size) const override;
    size_t reference(size_t size, const void** pdata) const override;

private:
    void materialize_chunk(size_t idx) const;

    const std::vector<WeightChunk>& chunks_;
    mutable size_t chunk_idx_ = 0;
    mutable size_t chunk_off_ = 0;
    mutable size_t cached_f32_idx_ = (size_t)-1;
    mutable std::vector<uint8_t> cached_f32_buf_;
};

class LoraStack;

// Programmatic ncnn graph + weight stream builder.
// Guarantees 1:1 alignment between .param layer definitions and weight chunks.
class GraphBuilder {
public:
    GraphBuilder() = default;

    void set_lora_stack(const LoraStack* loras) { lora_stack_ = loras; }

    std::string next_blob(const std::string& hint = "t");
    std::string next_layer(const std::string& hint = "l");

    void add_input(const std::string& name);
    void add_memory_data_1d(const std::string& out_blob, const std::vector<float>& vals);
    void add_memory_data_2d(const std::string& out_blob, int w, int h, const std::vector<float>& vals);

    // Emit Linear layer (y = x @ W^T + b):
    // Automatically handles INT8+ConvRot (ConvRot -> Gemm INT8 -> ChannelScale),
    // plain INT8, or BF16/FP32 weights from safetensors.
    bool add_linear(const std::string& in_blob, const std::string& out_blob,
                    const std::string& prefix, const SafetensorsFile& st,
                    bool has_bias = false, int out_elempack = 0);

    // Inspect whether a bias-free linear layer can fuse pre-ConvRot256 and/or post-ChannelScale
    // with neighboring fused layers (false if LoRA targets this layer or weight is not INT8).
    bool linear_can_fuse_int8(const std::string& prefix, const SafetensorsFile& st,
                              bool& out_has_convrot256, bool& out_has_per_channel_scale) const;

    // Emit Linear layer with optional skipped pre-ConvRot256 and/or skipped post-ChannelScale.
    // When skip_post_scale is true and per-channel scale is skipped, out_rel_scale receives the N scales.
    bool add_linear_fused(const std::string& in_blob, const std::string& out_blob,
                          const std::string& prefix, const SafetensorsFile& st,
                          bool skip_convrot, bool skip_post_scale,
                          std::vector<float>* out_rel_scale = nullptr);

    // Emit Linear directly from explicit weight/bias tensor names (for non-quantized weights like patch_embed).
    bool add_linear_explicit(const std::string& in_blob, const std::string& out_blob,
                             const std::string& weight_key, const std::string& bias_key,
                             const SafetensorsFile& st, int out_elempack = 0);

    bool add_rmsnorm(const std::string& in_blob, const std::string& out_blob,
                     const std::string& weight_key, const SafetensorsFile& st,
                     int dim, float eps);
    void add_rmsnorm_no_weight(const std::string& in_blob, const std::string& out_blob,
                               int dim, float eps);

    bool add_layernorm(const std::string& in_blob, const std::string& out_blob,
                       const std::string& weight_key, const std::string& bias_key,
                       const SafetensorsFile& st, int dim, float eps, bool affine = true);

    bool add_groupnorm(const std::string& in_blob, const std::string& out_blob,
                       const std::string& weight_key, const std::string& bias_key,
                       const SafetensorsFile& st, int groups, int channels, float eps);

    bool add_conv2d(const std::string& in_blob, const std::string& out_blob,
                    const std::string& weight_key, const std::string& bias_key,
                    const SafetensorsFile& st, int kernel, int stride, int pad);

    void add_padding(const std::string& in_blob, const std::string& out_blob,
                     int top, int bottom, int left, int right, float value = 0.f);
    void add_interp_nearest_2x(const std::string& in_blob, const std::string& out_blob);

    void add_reshape_2d(const std::string& in_blob, const std::string& out_blob, int w, int h);
    void add_reshape_3d(const std::string& in_blob, const std::string& out_blob, int w, int h, int c);
    void add_reshape_expr(const std::vector<std::string>& in_blobs, const std::string& out_blob, const std::string& expr);
    void add_permute(const std::string& in_blob, const std::string& out_blob, int order_type);
    void add_slice(const std::string& in_blob, const std::vector<std::string>& out_blobs,
                   const std::vector<int>& slices, int axis);
    void add_concat(const std::vector<std::string>& in_blobs, const std::string& out_blob, int axis);
    void add_split(const std::string& in_blob, const std::vector<std::string>& out_blobs);

    // BinaryOp: op_type 0=ADD, 1=SUB, 2=MUL, 3=DIV
    void add_binaryop(const std::string& a, const std::string& b, const std::string& out_blob, int op_type);
    void add_binaryop_scalar(const std::string& a, const std::string& out_blob, int op_type, float scalar);

    void add_swish(const std::string& in_blob, const std::string& out_blob);
    void add_gelu(const std::string& in_blob, const std::string& out_blob, bool fast_tanh);
    void add_swiglu(const std::string& in_blob, const std::string& out_blob);

    void add_rotary(const std::string& x_blob, const std::string& cos_blob, const std::string& sin_blob,
                    const std::string& out_blob, bool interleaved);
    void add_sdpa(const std::string& q_blob, const std::string& k_blob, const std::string& v_blob,
                  const std::string& mask_blob, const std::string& out_blob, float scale = 0.f);
    void add_sdpa_kvcache(const std::string& q_blob, const std::string& k_blob, const std::string& v_blob,
                          const std::string& mask_blob,
                          const std::string& past_k_blob, const std::string& past_v_blob,
                          const std::string& out_blob,
                          const std::string& out_k_blob, const std::string& out_v_blob,
                          float scale = 0.f);

    void add_fibo_modulate(const std::string& x_blob, const std::string& scale_blob,
                           const std::string& split_blob, const std::string& out_blob);
    void add_fibo_gateres(const std::string& x_blob, const std::string& y_blob,
                          const std::string& gate_blob, const std::string& split_blob,
                          const std::string& out_blob);
    void add_fibo_fixed_gateres(const std::string& x_blob, const std::string& y_blob,
                                float raw_gate, const std::string& out_blob);

    // Fused high-speed Fibo 2.0 operators
    void add_fibo_flash_attn(const std::string& q_blob, const std::string& k_blob, const std::string& v_blob,
                             const std::string& kref_blob, const std::string& vref_blob,
                             const std::string& out_blob, bool out_2d = true, float scale = 0.f);
    void add_swiglu_convrot(const std::string& in_blob, const std::string& out_blob,
                            int hidden, const std::vector<float>& rel_scale = {});
    bool add_fibo_qkv_prep(const std::string& qkv_blob, const std::string& cos_blob, const std::string& sin_blob,
                           const std::string& q_out, const std::string& k_out, const std::string& v_out,
                           const std::string& q_norm_key, const std::string& k_norm_key,
                           const SafetensorsFile& st, int num_heads, int head_dim, float eps,
                           const std::vector<float>& rel_scale = {});
    bool add_fibo_norm_mod_rot(const std::string& x_blob, const std::string& scale_blob,
                               const std::string& split_blob, const std::string& out_blob,
                               const std::string& norm_weight_key, const SafetensorsFile& st,
                               int dim, float eps, bool do_rot);
    bool add_fibo_norm_gateres(const std::string& x_blob, const std::string& y_blob,
                               const std::string& gate_blob, const std::string& split_blob,
                               const std::string& out_blob, const std::string& norm_weight_key,
                               const SafetensorsFile& st, int dim, float eps,
                               const std::vector<float>& rel_scale = {},
                               bool use_fixed_gate = false, float fixed_raw_gate = 0.f);
    void add_fibo_slice_tail(const std::string& in_blob, const std::string& ref_marker_blob,
                             const std::string& out_blob);

    // Finalize and load into an ncnn::Net (automatically registers custom layers).
    bool load_into(ncnn::Net& net, std::string* error = nullptr) const;
    static bool load_prebuilt_into(ncnn::Net& net, const std::string& param,
                                   const std::vector<WeightChunk>& chunks,
                                   std::string* error = nullptr);

    std::string build_param() const;
    const std::vector<WeightChunk>& chunks() const { return chunks_; }
    std::vector<WeightChunk> take_chunks_keep_cached();

private:
    void add_layer_line(const std::string& type, const std::string& name,
                        const std::vector<std::string>& bottoms,
                        const std::vector<std::string>& tops,
                        const std::string& params = "");

    void push_u32(uint32_t val);
    void push_f32(float val);
    void push_f32_vec(const std::vector<float>& vals);
    void push_bf16_vec(const std::vector<float>& vals);
    void push_tensor_type0(const SafetensorsFile& st, const TensorInfo& info, bool dontneed = true);
    void push_tensor_f32(const SafetensorsFile& st, const TensorInfo& info, bool dontneed = false);

    struct LayerDef {
        std::string type;
        std::string name;
        std::vector<std::string> bottoms;
        std::vector<std::string> tops;
        std::string params;
    };

    std::vector<LayerDef> layers_;
    std::vector<WeightChunk> chunks_;
    const LoraStack* lora_stack_ = nullptr;
    int counter_ = 0;
};

} // namespace fibo2
