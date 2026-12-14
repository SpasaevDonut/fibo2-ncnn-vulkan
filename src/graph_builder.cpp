#include "graph_builder.h"
#include "custom_layers.h"
#include "lora.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <unordered_map>

namespace fibo2 {

// ============================================================================
// ChunkedDataReader
// ============================================================================

ChunkedDataReader::ChunkedDataReader(const std::vector<WeightChunk>& chunks)
    : chunks_(chunks) {}

void ChunkedDataReader::materialize_chunk(size_t idx) const {
    if (cached_f32_idx_ == idx) return;
    const WeightChunk& c = chunks_[idx];
    const TensorInfo& info = *c.info;
    const int64_t n = info.numel();
    cached_f32_buf_.resize((size_t)n * sizeof(float));
    float* dst = reinterpret_cast<float*>(cached_f32_buf_.data());
    const uint8_t* ptr = c.st->raw_data(info);
    switch (info.dtype) {
    case TensorDType::F32:
        std::memcpy(dst, ptr, (size_t)n * sizeof(float));
        break;
    case TensorDType::BF16: {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(p16[i]);
        break;
    }
    case TensorDType::F16: {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; i++) dst[i] = f16_to_f32(p16[i]);
        break;
    }
    default:
        std::memset(dst, 0, cached_f32_buf_.size());
        break;
    }
    cached_f32_idx_ = idx;
}

size_t ChunkedDataReader::read(void* dst, size_t size) const {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t total_read = 0;
    while (total_read < size && chunk_idx_ < chunks_.size()) {
        const WeightChunk& c = chunks_[chunk_idx_];
        const size_t csize = c.size();
        const size_t avail = csize - chunk_off_;
        const size_t take = std::min(avail, size - total_read);

        if (c.kind == WeightChunk::Kind::OwnedBytes) {
            std::memcpy(out + total_read, c.owned_bytes.data() + chunk_off_, take);
        } else if (c.kind == WeightChunk::Kind::SafetensorsRaw) {
            const uint8_t* src = c.st->raw_data(*c.info);
            const size_t raw_n = c.info->nbytes;
            if (chunk_off_ < raw_n) {
                const size_t raw_take = std::min(take, raw_n - chunk_off_);
                std::memcpy(out + total_read, src + chunk_off_, raw_take);
                if (raw_take < take)
                    std::memset(out + total_read + raw_take, 0, take - raw_take);
            } else {
                std::memset(out + total_read, 0, take);
            }
        } else {
            materialize_chunk(chunk_idx_);
            std::memcpy(out + total_read, cached_f32_buf_.data() + chunk_off_, take);
        }

        total_read += take;
        chunk_off_ += take;
        if (chunk_off_ >= csize) {
            if (c.dontneed_after && c.st && c.info)
                c.st->advise_dontneed(*c.info);
            if (cached_f32_idx_ == chunk_idx_) {
                cached_f32_idx_ = (size_t)-1;
                cached_f32_buf_.clear();
            }
            chunk_idx_++;
            chunk_off_ = 0;
        }
    }
    return total_read;
}

size_t ChunkedDataReader::reference(size_t size, const void** pdata) const {
    if (chunk_idx_ >= chunks_.size()) return 0;
    const WeightChunk& c = chunks_[chunk_idx_];
    const size_t csize = c.size();
    const size_t avail = csize - chunk_off_;
    if (avail < size) return 0;

    if (c.kind == WeightChunk::Kind::SafetensorsRaw && c.info->nbytes == c.padded_size) {
        *pdata = c.st->raw_data(*c.info) + chunk_off_;
        chunk_off_ += size;
        if (chunk_off_ >= csize) {
            chunk_idx_++;
            chunk_off_ = 0;
        }
        return size;
    }
    if (c.kind == WeightChunk::Kind::OwnedBytes) {
        *pdata = c.owned_bytes.data() + chunk_off_;
        chunk_off_ += size;
        if (chunk_off_ >= csize) {
            chunk_idx_++;
            chunk_off_ = 0;
        }
        return size;
    }
    return 0;
}

// ============================================================================
// GraphBuilder
// ============================================================================

std::string GraphBuilder::next_blob(const std::string& hint) {
    return hint + "_" + std::to_string(counter_++);
}

std::string GraphBuilder::next_layer(const std::string& hint) {
    return hint + "_" + std::to_string(counter_++);
}

void GraphBuilder::add_layer_line(const std::string& type, const std::string& name,
                                  const std::vector<std::string>& bottoms,
                                  const std::vector<std::string>& tops,
                                  const std::string& params) {
    layers_.push_back({type, name, bottoms, tops, params});
}

void GraphBuilder::push_u32(uint32_t val) {
    WeightChunk c;
    c.kind = WeightChunk::Kind::OwnedBytes;
    c.owned_bytes.resize(4);
    std::memcpy(c.owned_bytes.data(), &val, 4);
    chunks_.push_back(std::move(c));
}

void GraphBuilder::push_f32(float val) {
    WeightChunk c;
    c.kind = WeightChunk::Kind::OwnedBytes;
    c.owned_bytes.resize(4);
    std::memcpy(c.owned_bytes.data(), &val, 4);
    chunks_.push_back(std::move(c));
}

void GraphBuilder::push_f32_vec(const std::vector<float>& vals) {
    WeightChunk c;
    c.kind = WeightChunk::Kind::OwnedBytes;
    c.owned_bytes.resize(vals.size() * sizeof(float));
    if (!vals.empty())
        std::memcpy(c.owned_bytes.data(), vals.data(), c.owned_bytes.size());
    chunks_.push_back(std::move(c));
}

void GraphBuilder::push_bf16_vec(const std::vector<float>& vals) {
    WeightChunk c;
    c.kind = WeightChunk::Kind::OwnedBytes;
    const size_t raw_bytes = vals.size() * sizeof(uint16_t);
    const size_t padded = (raw_bytes + 3) & ~size_t(3);
    c.owned_bytes.assign(padded, 0);
    uint16_t* dst = reinterpret_cast<uint16_t*>(c.owned_bytes.data());
    for (size_t i = 0; i < vals.size(); i++)
        dst[i] = f32_to_bf16(vals[i]);
    chunks_.push_back(std::move(c));
}

void GraphBuilder::push_tensor_type0(const SafetensorsFile& st, const TensorInfo& info, bool dontneed) {
    if (info.dtype == TensorDType::I8) {
        push_u32(0x000D4B38u);
        WeightChunk c;
        c.kind = WeightChunk::Kind::SafetensorsRaw;
        c.st = &st;
        c.info = &info;
        c.padded_size = (info.nbytes + 3) & ~size_t(3);
        c.dontneed_after = dontneed;
        chunks_.push_back(std::move(c));
    } else if (info.dtype == TensorDType::BF16) {
        push_u32(0x01348B83u);
        WeightChunk c;
        c.kind = WeightChunk::Kind::SafetensorsRaw;
        c.st = &st;
        c.info = &info;
        c.padded_size = (info.nbytes + 3) & ~size_t(3);
        c.dontneed_after = dontneed;
        chunks_.push_back(std::move(c));
    } else if (info.dtype == TensorDType::F16) {
        push_u32(0x01306B47u);
        WeightChunk c;
        c.kind = WeightChunk::Kind::SafetensorsRaw;
        c.st = &st;
        c.info = &info;
        c.padded_size = (info.nbytes + 3) & ~size_t(3);
        c.dontneed_after = dontneed;
        chunks_.push_back(std::move(c));
    } else {
        push_u32(0x00000000u);
        WeightChunk c;
        c.kind = WeightChunk::Kind::SafetensorsRaw;
        c.st = &st;
        c.info = &info;
        c.padded_size = info.nbytes;
        c.dontneed_after = dontneed;
        chunks_.push_back(std::move(c));
    }
}

void GraphBuilder::push_tensor_f32(const SafetensorsFile& st, const TensorInfo& info, bool dontneed) {
    WeightChunk c;
    if (info.dtype == TensorDType::F32) {
        c.kind = WeightChunk::Kind::SafetensorsRaw;
        c.padded_size = info.nbytes;
    } else {
        c.kind = WeightChunk::Kind::SafetensorsAsF32;
        c.padded_size = (size_t)info.numel() * sizeof(float);
    }
    c.st = &st;
    c.info = &info;
    c.dontneed_after = dontneed;
    chunks_.push_back(std::move(c));
}

void GraphBuilder::add_input(const std::string& name) {
    add_layer_line("Input", name, {}, {name});
}

void GraphBuilder::add_memory_data_1d(const std::string& out_blob, const std::vector<float>& vals) {
    add_layer_line("MemoryData", next_layer("mem"), {}, {out_blob}, "0=" + std::to_string(vals.size()));
    push_f32_vec(vals);
}

void GraphBuilder::add_memory_data_2d(const std::string& out_blob, int w, int h, const std::vector<float>& vals) {
    add_layer_line("MemoryData", next_layer("mem"), {}, {out_blob},
                   "0=" + std::to_string(w) + " 1=" + std::to_string(h));
    push_f32_vec(vals);
}

bool GraphBuilder::add_linear(const std::string& in_blob, const std::string& out_blob,
                              const std::string& prefix, const SafetensorsFile& st,
                              bool has_bias, int out_elempack) {
    const TensorInfo* w_info = st.find(prefix + ".weight");
    if (!w_info || w_info->shape.size() != 2) {
        fprintf(stderr, "GraphBuilder: missing 2D weight %s.weight\n", prefix.c_str());
        return false;
    }
    const int N = (int)w_info->shape[0];
    const int K = (int)w_info->shape[1];

    const TensorInfo* b_info = has_bias ? st.find(prefix + ".bias") : nullptr;
    if (has_bias && !b_info) {
        fprintf(stderr, "GraphBuilder: missing bias %s.bias\n", prefix.c_str());
        return false;
    }

    // Check if any active LoRA adapter(s) target this canonical linear layer
    int lora_rank = 0;
    std::vector<float> lora_A, lora_B;
    const bool has_lora = lora_stack_ && lora_stack_->build_combined(prefix, N, K, lora_rank, lora_A, lora_B);
    const std::string base_out = has_lora ? next_blob("lbase") : out_blob;

    auto emit_lora_merge = [&]() {
        if (!has_lora) return;
        std::string h_lora = next_blob("la");
        std::ostringstream psa;
        psa << "3=1 5=1 8=" << lora_rank << " 9=" << K << " 12=1";
        add_layer_line("Gemm", next_layer("lora_a"), {in_blob}, {h_lora}, psa.str());
        push_u32(0x01348B83u); // BF16 weights (half RAM & VRAM, exact for BF16 LoRAs)
        push_bf16_vec(lora_A);

        std::string d_lora = next_blob("lb");
        std::ostringstream psb;
        psb << "3=1 5=1 8=" << N << " 9=" << lora_rank << " 12=1";
        add_layer_line("Gemm", next_layer("lora_b"), {h_lora}, {d_lora}, psb.str());
        push_u32(0x01348B83u);
        push_bf16_vec(lora_B);

        add_binaryop(base_out, d_lora, out_blob, 0);
    };

    ComfyQuantInfo qinfo;
    const bool is_int8 = (w_info->dtype == TensorDType::I8);
    if (is_int8)
        st.read_comfy_quant(prefix, qinfo);

    if (is_int8) {
        std::vector<float> w_scale;
        if (!st.read_f32(prefix + ".weight_scale", w_scale)) {
            fprintf(stderr, "GraphBuilder: missing %s.weight_scale\n", prefix.c_str());
            return false;
        }
        const bool per_channel = (w_scale.size() == (size_t)N);
        float max_scale = 0.f;
        for (float v : w_scale) max_scale = std::max(max_scale, std::fabs(v));
        if (max_scale == 0.f) max_scale = 1.f;

        std::string cur = in_blob;
        if (qinfo.convrot) {
            std::string rot_blob = next_blob("rot");
            add_layer_line("ConvRot", next_layer("convrot"), {cur}, {rot_blob},
                           "0=" + std::to_string(qinfo.convrot_groupsize));
            cur = rot_blob;
        }

        const bool need_post_scale = per_channel;
        const bool need_post_bias = has_bias && need_post_scale;
        std::string gemm_out = (need_post_scale || need_post_bias) ? next_blob("gemm") : base_out;

        std::ostringstream ps;
        ps << "3=1 5=1 8=" << N << " 9=" << K << " 18=1";
        if (has_bias && !need_post_bias) ps << " 6=1 10=4";
        if (out_elempack > 0) ps << " 12=" << out_elempack;
        add_layer_line("Gemm", next_layer("gemm_i8"), {cur}, {gemm_out}, ps.str());

        // Gemm INT8 load_model order: B_data (type 0), [C_data (type 0)], B_data_int8_scale (type 1, 1 float)
        push_tensor_type0(st, *w_info, true);
        if (has_bias && !need_post_bias)
            push_tensor_type0(st, *b_info, false);
        push_f32(1.f / max_scale);

        cur = gemm_out;
        if (need_post_scale) {
            std::string sc_out = need_post_bias ? next_blob("sc") : base_out;
            add_layer_line("ChannelScale", next_layer("cscale"), {cur}, {sc_out}, "0=" + std::to_string(N));
            std::vector<float> rel(N);
            for (int i = 0; i < N; i++) rel[i] = w_scale[i] / max_scale;
            push_f32_vec(rel);
            cur = sc_out;
        }
        if (need_post_bias) {
            std::vector<float> bias_vals;
            st.read_f32(prefix + ".bias", bias_vals);
            std::string b_blob = next_blob("bias");
            add_memory_data_1d(b_blob, bias_vals);
            add_binaryop(cur, b_blob, base_out, 0);
        }
        emit_lora_merge();
        return true;
    }

    // Standard BF16/FP32 Linear via Gemm (transB=1, constantB=1, optional constantC=1 broadcast_type=4)
    std::ostringstream ps;
    ps << "3=1 5=1 8=" << N << " 9=" << K;
    if (has_bias) ps << " 6=1 10=4";
    if (out_elempack > 0 && !has_lora) ps << " 12=" << out_elempack;
    add_layer_line("Gemm", next_layer("gemm"), {in_blob}, {base_out}, ps.str());
    push_tensor_type0(st, *w_info, true);
    if (has_bias)
        push_tensor_type0(st, *b_info, false);
    emit_lora_merge();
    return true;
}

bool GraphBuilder::linear_can_fuse_int8(const std::string& prefix, const SafetensorsFile& st,
                                        bool& out_has_convrot256, bool& out_has_per_channel_scale) const {
    out_has_convrot256 = false;
    out_has_per_channel_scale = false;
    const TensorInfo* w_info = st.find(prefix + ".weight");
    if (!w_info || w_info->shape.size() != 2 || w_info->dtype != TensorDType::I8)
        return false;
    if (lora_stack_ && lora_stack_->find(prefix) != nullptr)
        return false;
    ComfyQuantInfo qinfo;
    st.read_comfy_quant(prefix, qinfo);
    out_has_convrot256 = qinfo.convrot && (qinfo.convrot_groupsize == 256);
    const TensorInfo* sc_info = st.find(prefix + ".weight_scale");
    if (!sc_info) return false;
    out_has_per_channel_scale = (sc_info->numel() == w_info->shape[0]);
    return true;
}

bool GraphBuilder::add_linear_fused(const std::string& in_blob, const std::string& out_blob,
                                    const std::string& prefix, const SafetensorsFile& st,
                                    bool skip_convrot, bool skip_post_scale,
                                    std::vector<float>* out_rel_scale) {
    if (out_rel_scale) out_rel_scale->clear();
    if (!skip_convrot && !skip_post_scale)
        return add_linear(in_blob, out_blob, prefix, st, false, 1);

    bool has_rot = false, has_pc = false;
    if (!linear_can_fuse_int8(prefix, st, has_rot, has_pc)) {
        // Cannot skip ConvRot if caller already rotated; caller must check linear_can_fuse_int8!
        if (skip_convrot) {
            fprintf(stderr, "GraphBuilder: add_linear_fused(skip_convrot=true) called on non-fusable %s\n", prefix.c_str());
            return false;
        }
        return add_linear(in_blob, out_blob, prefix, st, false, 1);
    }

    const TensorInfo* w_info = st.find(prefix + ".weight");
    const int N = (int)w_info->shape[0];
    const int K = (int)w_info->shape[1];
    ComfyQuantInfo qinfo;
    st.read_comfy_quant(prefix, qinfo);

    std::vector<float> w_scale;
    if (!st.read_f32(prefix + ".weight_scale", w_scale)) {
        fprintf(stderr, "GraphBuilder: missing %s.weight_scale\n", prefix.c_str());
        return false;
    }
    const bool per_channel = (w_scale.size() == (size_t)N);
    float max_scale = 0.f;
    for (float v : w_scale) max_scale = std::max(max_scale, std::fabs(v));
    if (max_scale == 0.f) max_scale = 1.f;

    std::string cur = in_blob;
    if (qinfo.convrot && !skip_convrot) {
        std::string rot_blob = next_blob("rot");
        add_layer_line("ConvRot", next_layer("convrot"), {cur}, {rot_blob},
                       "0=" + std::to_string(qinfo.convrot_groupsize));
        cur = rot_blob;
    }

    const bool emit_post_scale = per_channel && !skip_post_scale;
    std::string gemm_out = emit_post_scale ? next_blob("gemm") : out_blob;

    std::ostringstream ps;
    ps << "3=1 5=1 8=" << N << " 9=" << K << " 12=1 18=1";
    add_layer_line("Gemm", next_layer("gemm_i8"), {cur}, {gemm_out}, ps.str());
    push_tensor_type0(st, *w_info, true);
    push_f32(1.f / max_scale);

    if (per_channel) {
        std::vector<float> rel(N);
        for (int i = 0; i < N; i++) rel[i] = w_scale[i] / max_scale;
        if (emit_post_scale) {
            add_layer_line("ChannelScale", next_layer("cscale"), {gemm_out}, {out_blob}, "0=" + std::to_string(N));
            push_f32_vec(rel);
        } else if (out_rel_scale) {
            *out_rel_scale = std::move(rel);
        }
    }
    return true;
}

bool GraphBuilder::add_linear_explicit(const std::string& in_blob, const std::string& out_blob,
                                       const std::string& weight_key, const std::string& bias_key,
                                       const SafetensorsFile& st, int out_elempack) {
    const TensorInfo* w_info = st.find(weight_key);
    if (!w_info || w_info->shape.empty()) {
        fprintf(stderr, "GraphBuilder: missing weight %s\n", weight_key.c_str());
        return false;
    }
    const int N = (int)w_info->shape[0];
    const int K = (int)(w_info->numel() / N);
    const bool has_bias = !bias_key.empty();
    const TensorInfo* b_info = has_bias ? st.find(bias_key) : nullptr;
    if (has_bias && !b_info) {
        fprintf(stderr, "GraphBuilder: missing bias %s\n", bias_key.c_str());
        return false;
    }

    std::ostringstream ps;
    ps << "3=1 5=1 8=" << N << " 9=" << K;
    if (has_bias) ps << " 6=1 10=4";
    if (out_elempack > 0) ps << " 12=" << out_elempack;
    add_layer_line("Gemm", next_layer("gemm"), {in_blob}, {out_blob}, ps.str());
    push_tensor_type0(st, *w_info, true);
    if (has_bias)
        push_tensor_type0(st, *b_info, false);
    return true;
}

bool GraphBuilder::add_rmsnorm(const std::string& in_blob, const std::string& out_blob,
                               const std::string& weight_key, const SafetensorsFile& st,
                               int dim, float eps) {
    const TensorInfo* w_info = st.find(weight_key);
    if (!w_info || w_info->numel() != dim) {
        fprintf(stderr, "GraphBuilder: missing RMSNorm weight %s (dim=%d)\n", weight_key.c_str(), dim);
        return false;
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%.9g 2=1", dim, eps);
    add_layer_line("RMSNorm", next_layer("rms"), {in_blob}, {out_blob}, buf);
    push_tensor_f32(st, *w_info, false);
    return true;
}

void GraphBuilder::add_rmsnorm_no_weight(const std::string& in_blob, const std::string& out_blob,
                                         int dim, float eps) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%.9g 2=0", dim, eps);
    add_layer_line("RMSNorm", next_layer("rms0"), {in_blob}, {out_blob}, buf);
}

bool GraphBuilder::add_layernorm(const std::string& in_blob, const std::string& out_blob,
                                 const std::string& weight_key, const std::string& bias_key,
                                 const SafetensorsFile& st, int dim, float eps, bool affine) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%.9g 2=%d", dim, eps, affine ? 1 : 0);
    add_layer_line("LayerNorm", next_layer("ln"), {in_blob}, {out_blob}, buf);
    if (affine) {
        const TensorInfo* w_info = st.find(weight_key);
        const TensorInfo* b_info = st.find(bias_key);
        if (!w_info || !b_info || w_info->numel() != dim || b_info->numel() != dim) {
            fprintf(stderr, "GraphBuilder: missing LayerNorm weights %s / %s\n", weight_key.c_str(), bias_key.c_str());
            return false;
        }
        push_tensor_f32(st, *w_info, false);
        push_tensor_f32(st, *b_info, false);
    }
    return true;
}

bool GraphBuilder::add_groupnorm(const std::string& in_blob, const std::string& out_blob,
                                 const std::string& weight_key, const std::string& bias_key,
                                 const SafetensorsFile& st, int groups, int channels, float eps) {
    const TensorInfo* w_info = st.find(weight_key);
    const TensorInfo* b_info = st.find(bias_key);
    if (!w_info || !b_info || w_info->numel() != channels || b_info->numel() != channels) {
        fprintf(stderr, "GraphBuilder: missing GroupNorm weights %s / %s\n", weight_key.c_str(), bias_key.c_str());
        return false;
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%d 2=%.9g 3=1", groups, channels, eps);
    add_layer_line("GroupNorm", next_layer("gn"), {in_blob}, {out_blob}, buf);
    push_tensor_f32(st, *w_info, false);
    push_tensor_f32(st, *b_info, false);
    return true;
}

bool GraphBuilder::add_conv2d(const std::string& in_blob, const std::string& out_blob,
                              const std::string& weight_key, const std::string& bias_key,
                              const SafetensorsFile& st, int kernel, int stride, int pad) {
    const TensorInfo* w_info = st.find(weight_key);
    if (!w_info || w_info->shape.size() != 4) {
        fprintf(stderr, "GraphBuilder: missing Conv2d weight %s\n", weight_key.c_str());
        return false;
    }
    const int out_ch = (int)w_info->shape[0];
    const int64_t w_size = w_info->numel();
    const bool has_bias = !bias_key.empty();
    const TensorInfo* b_info = has_bias ? st.find(bias_key) : nullptr;
    if (has_bias && !b_info) {
        fprintf(stderr, "GraphBuilder: missing Conv2d bias %s\n", bias_key.c_str());
        return false;
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%d 2=1 3=%d 4=%d 5=%d 6=%lld",
                  out_ch, kernel, stride, pad, has_bias ? 1 : 0, (long long)w_size);
    add_layer_line("Convolution", next_layer("conv"), {in_blob}, {out_blob}, buf);
    push_tensor_type0(st, *w_info, false);
    if (has_bias)
        push_tensor_f32(st, *b_info, false);
    return true;
}

void GraphBuilder::add_padding(const std::string& in_blob, const std::string& out_blob,
                               int top, int bottom, int left, int right, float value) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%d 2=%d 3=%d 4=0 5=%.9g", top, bottom, left, right, value);
    add_layer_line("Padding", next_layer("pad"), {in_blob}, {out_blob}, buf);
}

void GraphBuilder::add_interp_nearest_2x(const std::string& in_blob, const std::string& out_blob) {
    add_layer_line("Interp", next_layer("up2x"), {in_blob}, {out_blob}, "0=1 1=2.0 2=2.0");
}

void GraphBuilder::add_reshape_2d(const std::string& in_blob, const std::string& out_blob, int w, int h) {
    add_layer_line("Reshape", next_layer("r2d"), {in_blob}, {out_blob},
                   "0=" + std::to_string(w) + " 1=" + std::to_string(h));
}

void GraphBuilder::add_reshape_3d(const std::string& in_blob, const std::string& out_blob, int w, int h, int c) {
    add_layer_line("Reshape", next_layer("r3d"), {in_blob}, {out_blob},
                   "0=" + std::to_string(w) + " 1=" + std::to_string(h) + " 2=" + std::to_string(c));
}

void GraphBuilder::add_reshape_expr(const std::vector<std::string>& in_blobs, const std::string& out_blob, const std::string& expr) {
    add_layer_line("Reshape", next_layer("rexpr"), in_blobs, {out_blob}, "6=\"" + expr + "\"");
}

void GraphBuilder::add_permute(const std::string& in_blob, const std::string& out_blob, int order_type) {
    add_layer_line("Permute", next_layer("perm"), {in_blob}, {out_blob}, "0=" + std::to_string(order_type));
}

void GraphBuilder::add_slice(const std::string& in_blob, const std::vector<std::string>& out_blobs,
                             const std::vector<int>& slices, int axis) {
    std::ostringstream ps;
    ps << "-23300=" << slices.size();
    for (int s : slices) ps << "," << s;
    ps << " 1=" << axis;
    add_layer_line("Slice", next_layer("slice"), {in_blob}, out_blobs, ps.str());
}

void GraphBuilder::add_concat(const std::vector<std::string>& in_blobs, const std::string& out_blob, int axis) {
    add_layer_line("Concat", next_layer("cat"), in_blobs, {out_blob}, "0=" + std::to_string(axis));
}

void GraphBuilder::add_split(const std::string& in_blob, const std::vector<std::string>& out_blobs) {
    add_layer_line("Split", next_layer("split"), {in_blob}, out_blobs);
}

void GraphBuilder::add_binaryop(const std::string& a, const std::string& b, const std::string& out_blob, int op_type) {
    add_layer_line("BinaryOp", next_layer("bin"), {a, b}, {out_blob}, "0=" + std::to_string(op_type));
}

void GraphBuilder::add_binaryop_scalar(const std::string& a, const std::string& out_blob, int op_type, float scalar) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "0=%d 1=1 2=%.9g", op_type, scalar);
    add_layer_line("BinaryOp", next_layer("bins"), {a}, {out_blob}, buf);
}

void GraphBuilder::add_swish(const std::string& in_blob, const std::string& out_blob) {
    add_layer_line("Swish", next_layer("silu"), {in_blob}, {out_blob});
}

void GraphBuilder::add_gelu(const std::string& in_blob, const std::string& out_blob, bool fast_tanh) {
    add_layer_line("GELU", next_layer("gelu"), {in_blob}, {out_blob}, fast_tanh ? "0=1" : "0=0");
}

void GraphBuilder::add_swiglu(const std::string& in_blob, const std::string& out_blob) {
    add_layer_line("SwiGLU", next_layer("swiglu"), {in_blob}, {out_blob});
}

void GraphBuilder::add_rotary(const std::string& x_blob, const std::string& cos_blob, const std::string& sin_blob,
                              const std::string& out_blob, bool interleaved) {
    add_layer_line("RotaryEmbed", next_layer("rope"), {x_blob, cos_blob, sin_blob}, {out_blob},
                   interleaved ? "0=1" : "0=0");
}

void GraphBuilder::add_sdpa(const std::string& q_blob, const std::string& k_blob, const std::string& v_blob,
                            const std::string& mask_blob, const std::string& out_blob, float scale) {
    std::vector<std::string> inputs = {q_blob, k_blob, v_blob};
    std::ostringstream ps;
    if (!mask_blob.empty()) {
        inputs.push_back(mask_blob);
        ps << "5=1";
    } else {
        ps << "5=0";
    }
    if (scale > 0.f) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), " 6=%.9g", scale);
        ps << buf;
    }
    add_layer_line("SDPA", next_layer("sdpa"), inputs, {out_blob}, ps.str());
}

void GraphBuilder::add_sdpa_kvcache(const std::string& q_blob, const std::string& k_blob, const std::string& v_blob,
                                    const std::string& mask_blob,
                                    const std::string& past_k_blob, const std::string& past_v_blob,
                                    const std::string& out_blob,
                                    const std::string& out_k_blob, const std::string& out_v_blob,
                                    float scale) {
    std::vector<std::string> inputs = {q_blob, k_blob, v_blob};
    std::ostringstream ps;
    if (!mask_blob.empty()) {
        inputs.push_back(mask_blob);
        ps << "5=1";
    } else {
        ps << "5=0";
    }
    inputs.push_back(past_k_blob);
    inputs.push_back(past_v_blob);
    ps << " 7=1";
    if (scale > 0.f) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), " 6=%.9g", scale);
        ps << buf;
    }
    add_layer_line("SDPA", next_layer("sdpakv"), inputs, {out_blob, out_k_blob, out_v_blob}, ps.str());
}

void GraphBuilder::add_fibo_modulate(const std::string& x_blob, const std::string& scale_blob,
                                     const std::string& split_blob, const std::string& out_blob) {
    std::vector<std::string> inputs = {x_blob, scale_blob};
    if (!split_blob.empty()) inputs.push_back(split_blob);
    add_layer_line("FiboModulate", next_layer("mod"), inputs, {out_blob});
}

void GraphBuilder::add_fibo_gateres(const std::string& x_blob, const std::string& y_blob,
                                    const std::string& gate_blob, const std::string& split_blob,
                                    const std::string& out_blob) {
    std::vector<std::string> inputs = {x_blob, y_blob, gate_blob};
    if (!split_blob.empty()) inputs.push_back(split_blob);
    add_layer_line("FiboGateRes", next_layer("gres"), inputs, {out_blob});
}

void GraphBuilder::add_fibo_fixed_gateres(const std::string& x_blob, const std::string& y_blob,
                                          float raw_gate, const std::string& out_blob) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "0=%.9g 1=1", raw_gate);
    add_layer_line("FiboGateRes", next_layer("gresf"), {x_blob, y_blob}, {out_blob}, buf);
}

void GraphBuilder::add_fibo_flash_attn(const std::string& q_blob, const std::string& k_blob, const std::string& v_blob,
                                       const std::string& kref_blob, const std::string& vref_blob,
                                       const std::string& out_blob, bool out_2d, float scale) {
    std::vector<std::string> inputs = {q_blob, k_blob, v_blob};
    if (!kref_blob.empty() && !vref_blob.empty()) {
        inputs.push_back(kref_blob);
        inputs.push_back(vref_blob);
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "0=%.9g 1=%d", scale, out_2d ? 1 : 0);
    add_layer_line("FiboFlashAttn", next_layer("ffa"), inputs, {out_blob}, buf);
}

void GraphBuilder::add_swiglu_convrot(const std::string& in_blob, const std::string& out_blob,
                                      int hidden, const std::vector<float>& rel_scale) {
    const int use_scale = (!rel_scale.empty() && (int)rel_scale.size() == hidden * 2) ? 1 : 0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%d", hidden, use_scale);
    add_layer_line("SwiGLUConvRot", next_layer("swgrot"), {in_blob}, {out_blob}, buf);
    if (use_scale) push_f32_vec(rel_scale);
}

bool GraphBuilder::add_fibo_qkv_prep(const std::string& qkv_blob, const std::string& cos_blob, const std::string& sin_blob,
                                     const std::string& q_out, const std::string& k_out, const std::string& v_out,
                                     const std::string& q_norm_key, const std::string& k_norm_key,
                                     const SafetensorsFile& st, int num_heads, int head_dim, float eps,
                                     const std::vector<float>& rel_scale) {
    const TensorInfo* qn_info = st.find(q_norm_key);
    const TensorInfo* kn_info = st.find(k_norm_key);
    if (!qn_info || !kn_info || qn_info->numel() != head_dim || kn_info->numel() != head_dim) {
        fprintf(stderr, "GraphBuilder: missing QK norm weights %s / %s\n", q_norm_key.c_str(), k_norm_key.c_str());
        return false;
    }
    const int use_scale = (!rel_scale.empty() && (int)rel_scale.size() == 3 * num_heads * head_dim) ? 1 : 0;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%d 2=%.9g 3=%d", num_heads, head_dim, eps, use_scale);
    add_layer_line("FiboQKVPrep", next_layer("qkvp"), {qkv_blob, cos_blob, sin_blob}, {q_out, k_out, v_out}, buf);
    push_tensor_f32(st, *qn_info, false);
    push_tensor_f32(st, *kn_info, false);
    if (use_scale) push_f32_vec(rel_scale);
    return true;
}

bool GraphBuilder::add_fibo_norm_mod_rot(const std::string& x_blob, const std::string& scale_blob,
                                         const std::string& split_blob, const std::string& out_blob,
                                         const std::string& norm_weight_key, const SafetensorsFile& st,
                                         int dim, float eps, bool do_rot) {
    const TensorInfo* nw_info = st.find(norm_weight_key);
    if (!nw_info || nw_info->numel() != dim) {
        fprintf(stderr, "GraphBuilder: missing norm weight %s\n", norm_weight_key.c_str());
        return false;
    }
    std::vector<std::string> inputs = {x_blob, scale_blob};
    if (!split_blob.empty()) inputs.push_back(split_blob);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%.9g 2=%d", dim, eps, do_rot ? 1 : 0);
    add_layer_line("FiboNormModRot", next_layer("nmr"), inputs, {out_blob}, buf);
    push_tensor_f32(st, *nw_info, false);
    return true;
}

bool GraphBuilder::add_fibo_norm_gateres(const std::string& x_blob, const std::string& y_blob,
                                         const std::string& gate_blob, const std::string& split_blob,
                                         const std::string& out_blob, const std::string& norm_weight_key,
                                         const SafetensorsFile& st, int dim, float eps,
                                         const std::vector<float>& rel_scale,
                                         bool use_fixed_gate, float fixed_raw_gate) {
    const TensorInfo* nw_info = st.find(norm_weight_key);
    if (!nw_info || nw_info->numel() != dim) {
        fprintf(stderr, "GraphBuilder: missing norm weight %s\n", norm_weight_key.c_str());
        return false;
    }
    const int use_scale = (!rel_scale.empty() && (int)rel_scale.size() == dim) ? 1 : 0;
    std::vector<std::string> inputs = {x_blob, y_blob};
    if (!use_fixed_gate) {
        inputs.push_back(gate_blob);
        if (!split_blob.empty()) inputs.push_back(split_blob);
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "0=%d 1=%.9g 2=%d 3=%d 4=%.9g",
                  dim, eps, use_scale, use_fixed_gate ? 1 : 0, fixed_raw_gate);
    add_layer_line("FiboNormGateRes", next_layer("ngr"), inputs, {out_blob}, buf);
    push_tensor_f32(st, *nw_info, false);
    if (use_scale) push_f32_vec(rel_scale);
    return true;
}

void GraphBuilder::add_fibo_slice_tail(const std::string& in_blob, const std::string& ref_marker_blob,
                                       const std::string& out_blob) {
    add_layer_line("FiboSliceTail", next_layer("sltail"), {in_blob, ref_marker_blob}, {out_blob});
}

std::string GraphBuilder::build_param() const {
    // Auto-insert Split layers wherever a blob is consumed by more than one layer!
    // (In ncnn, every blob must have a single consumer unless explicitly Split.)
    std::unordered_map<std::string, int> use_count;
    for (const auto& l : layers_) {
        for (const auto& b : l.bottoms) use_count[b]++;
    }

    // Build split rename maps for multi-consumer blobs
    std::unordered_map<std::string, std::vector<std::string>> split_names;
    std::unordered_map<std::string, int> split_cursor;
    for (const auto& kv : use_count) {
        if (kv.second > 1) {
            std::vector<std::string> names;
            names.reserve(kv.second);
            for (int i = 0; i < kv.second; i++)
                names.push_back(kv.first + "__s" + std::to_string(i));
            split_names[kv.first] = std::move(names);
            split_cursor[kv.first] = 0;
        }
    }

    std::vector<LayerDef> final_layers;
    final_layers.reserve(layers_.size() + split_names.size());
    int split_id = 0;

    for (const auto& l : layers_) {
        LayerDef copy = l;
        for (auto& b : copy.bottoms) {
            auto it = split_names.find(b);
            if (it != split_names.end()) {
                int idx = split_cursor[b]++;
                b = it->second[idx];
            }
        }
        final_layers.push_back(copy);

        for (const auto& t : copy.tops) {
            auto it = split_names.find(t);
            if (it != split_names.end()) {
                final_layers.push_back({"Split", "_autosplit_" + std::to_string(split_id++), {t}, it->second, ""});
            }
        }
    }

    std::unordered_set<std::string> all_blobs;
    for (const auto& l : final_layers) {
        for (const auto& b : l.bottoms) all_blobs.insert(b);
        for (const auto& t : l.tops) all_blobs.insert(t);
    }

    std::ostringstream os;
    os << "7767517\n";
    os << final_layers.size() << " " << all_blobs.size() << "\n";
    for (const auto& l : final_layers) {
        os << l.type << " " << l.name << " " << l.bottoms.size() << " " << l.tops.size();
        for (const auto& b : l.bottoms) os << " " << b;
        for (const auto& t : l.tops) os << " " << t;
        if (!l.params.empty()) os << " " << l.params;
        os << "\n";
    }
    return os.str();
}

bool GraphBuilder::load_prebuilt_into(ncnn::Net& net, const std::string& param,
                                      const std::vector<WeightChunk>& chunks,
                                      std::string* error) {
    register_fibo2_custom_layers(net);
    if (net.load_param_mem(param.c_str()) != 0) {
        if (error) *error = "ncnn::Net::load_param_mem failed";
        return false;
    }
    ChunkedDataReader dr(chunks);
    if (net.load_model(dr) != 0) {
        if (error) *error = "ncnn::Net::load_model failed";
        return false;
    }
    // On Vulkan, weights loaded via zero-copy reference() have now been copied into
    // GPU VkWeightAllocator buffers. Evict resident chunks from process RSS and OS
    // page cache so they do not bloat RAM / trigger swap (streamed chunks have
    // dontneed_after == false so they stay warm in page cache across steps).
    if (net.opt.use_vulkan_compute) {
        for (const auto& c : chunks) {
            if (c.dontneed_after && c.st && c.info)
                c.st->advise_dontneed(*c.info);
        }
    }
    return true;
}

bool GraphBuilder::load_into(ncnn::Net& net, std::string* error) const {
    const std::string param = build_param();
    return load_prebuilt_into(net, param, chunks_, error);
}

std::vector<WeightChunk> GraphBuilder::take_chunks_keep_cached() {
    std::vector<WeightChunk> out = std::move(chunks_);
    for (auto& c : out) c.dontneed_after = false;
    return out;
}

} // namespace fibo2
