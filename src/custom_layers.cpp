#include "custom_layers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "gpu.h"
#include "pipeline.h"
#endif

namespace fibo2 {

#if NCNN_VULKAN
int compile_spirv_cached(const char* name, const char* glsl_src, const ncnn::Option& opt, std::vector<uint32_t>& out_spirv)
{
    std::string key = std::string(name)
        + ":" + (opt.use_bf16_storage ? "1" : "0")
        + (opt.use_bf16_packed ? "1" : "0")
        + (opt.use_fp16_storage ? "1" : "0")
        + (opt.use_fp16_packed ? "1" : "0")
        + (opt.use_fp16_arithmetic ? "1" : "0")
        + (opt.use_int8_storage ? "1" : "0");

    static std::mutex g_mu;
    static std::unordered_map<std::string, std::vector<uint32_t>> g_cache;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_cache.find(key);
        if (it != g_cache.end())
        {
            out_spirv = it->second;
            return 0;
        }
    }

    std::vector<uint32_t> compiled;
    int ret = ncnn::compile_spirv_module(glsl_src, opt, compiled);
    if (ret != 0)
        return ret;

    {
        std::lock_guard<std::mutex> lock(g_mu);
        g_cache[key] = compiled;
    }
    out_spirv = std::move(compiled);
    return 0;
}
#endif

void convrot256_cpu_inplace(float* data, int count_groups)
{
    constexpr int kGroup = 256;
    constexpr int kStrides[4] = {1, 4, 16, 64};
    for (int g = 0; g < count_groups; g++)
    {
        float* y = data + (size_t)g * kGroup;
        for (int stage = 0; stage < 4; stage++)
        {
            const int stride = kStrides[stage];
            const int step = stride * 4;
            for (int base = 0; base < kGroup; base += step)
            {
                for (int k = 0; k < stride; k++)
                {
                    const int i0 = base + k;
                    const int i1 = i0 + stride;
                    const int i2 = i1 + stride;
                    const int i3 = i2 + stride;
                    const float a = y[i0];
                    const float b = y[i1];
                    const float c = y[i2];
                    const float d = y[i3];
                    const float s = a + b + c + d;
                    y[i0] = s - 2.f * d;
                    y[i1] = s - 2.f * c;
                    y[i2] = s - 2.f * b;
                    y[i3] = s - 2.f * a;
                }
            }
        }
        for (int i = 0; i < kGroup; i++)
            y[i] *= 0.0625f;
    }
}

// ============================================================================
// ConvRotLayer
// ============================================================================

ConvRotLayer::ConvRotLayer()
    : group_size_(256)
#if NCNN_VULKAN
    , pipeline_(nullptr)
#endif
{
    one_blob_only = true;
    support_inplace = false;
    support_packing = false;
    support_bf16_storage = false;
    support_fp16_storage = false;
    support_int8_storage = false;
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;
}

int ConvRotLayer::load_param(const ncnn::ParamDict& pd)
{
    group_size_ = pd.get(0, 256);
    if (group_size_ != 256)
        return -1;
    return 0;
}

int ConvRotLayer::forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w % 256 != 0 || bottom_blob.elempack != 1 || bottom_blob.elemsize != 4u)
        return -1;
    const int K = bottom_blob.w;
    const int M = bottom_blob.h;
    const int groups_per_row = K / 256;

    top_blob.create(K, M, 4u, 1, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < M; row++)
    {
        const float* src = bottom_blob.row(row);
        float* dst = top_blob.row(row);
        std::memcpy(dst, src, (size_t)K * sizeof(float));
        convrot256_cpu_inplace(dst, groups_per_row);
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_convrot256_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };

layout(push_constant) uniform parameter
{
    int K;
    int M;
    int groups_per_row;
} p;

shared float smem[256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int group_idx = int(gl_WorkGroupID.x);
    const int row = int(gl_WorkGroupID.y);
    if (group_idx >= p.groups_per_row || row >= p.M)
        return;

    const int base_offset = row * p.K + group_idx * 256;

    smem[tid * 4 + 0] = float(buffer_ld1(bottom_blob_data, base_offset + tid * 4 + 0));
    smem[tid * 4 + 1] = float(buffer_ld1(bottom_blob_data, base_offset + tid * 4 + 1));
    smem[tid * 4 + 2] = float(buffer_ld1(bottom_blob_data, base_offset + tid * 4 + 2));
    smem[tid * 4 + 3] = float(buffer_ld1(bottom_blob_data, base_offset + tid * 4 + 3));
    barrier();

    // Stage 0: stride = 1
    {
        int i0 = tid * 4;
        float a = smem[i0 + 0];
        float b = smem[i0 + 1];
        float c = smem[i0 + 2];
        float d = smem[i0 + 3];
        float s = a + b + c + d;
        smem[i0 + 0] = s - 2.0 * d;
        smem[i0 + 1] = s - 2.0 * c;
        smem[i0 + 2] = s - 2.0 * b;
        smem[i0 + 3] = s - 2.0 * a;
    }
    barrier();

    // Stage 1: stride = 4
    {
        int grp = tid >> 2;
        int k = tid & 3;
        int i0 = grp * 16 + k;
        float a = smem[i0 + 0];
        float b = smem[i0 + 4];
        float c = smem[i0 + 8];
        float d = smem[i0 + 12];
        float s = a + b + c + d;
        smem[i0 + 0]  = s - 2.0 * d;
        smem[i0 + 4]  = s - 2.0 * c;
        smem[i0 + 8]  = s - 2.0 * b;
        smem[i0 + 12] = s - 2.0 * a;
    }
    barrier();

    // Stage 2: stride = 16
    {
        int grp = tid >> 4;
        int k = tid & 15;
        int i0 = grp * 64 + k;
        float a = smem[i0 + 0];
        float b = smem[i0 + 16];
        float c = smem[i0 + 32];
        float d = smem[i0 + 48];
        float s = a + b + c + d;
        smem[i0 + 0]  = s - 2.0 * d;
        smem[i0 + 16] = s - 2.0 * c;
        smem[i0 + 32] = s - 2.0 * b;
        smem[i0 + 48] = s - 2.0 * a;
    }
    barrier();

    // Stage 3: stride = 64
    {
        int i0 = tid;
        float a = smem[i0 + 0];
        float b = smem[i0 + 64];
        float c = smem[i0 + 128];
        float d = smem[i0 + 192];
        float s = a + b + c + d;
        smem[i0 + 0]   = (s - 2.0 * d) * 0.0625;
        smem[i0 + 64]  = (s - 2.0 * c) * 0.0625;
        smem[i0 + 128] = (s - 2.0 * b) * 0.0625;
        smem[i0 + 192] = (s - 2.0 * a) * 0.0625;
    }
    barrier();

    buffer_st1(top_blob_data, base_offset + tid * 4 + 0, smem[tid * 4 + 0]);
    buffer_st1(top_blob_data, base_offset + tid * 4 + 1, smem[tid * 4 + 1]);
    buffer_st1(top_blob_data, base_offset + tid * 4 + 2, smem[tid * 4 + 2]);
    buffer_st1(top_blob_data, base_offset + tid * 4 + 3, smem[tid * 4 + 3]);
}
)glsl";

int ConvRotLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;

    std::vector<uint32_t> spirv;
    int ret = compile_spirv_cached("convrot256", k_convrot256_shader, opt, spirv);
    if (ret != 0)
        return ret;

    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_local_size_xyz(64, 1, 1);
    ret = pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
    if (ret != 0)
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return ret;
    }
    return 0;
}

int ConvRotLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int ConvRotLayer::forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w % 256 != 0 || bottom_blob.elempack != 1)
        return -1;
    const int K = bottom_blob.w;
    const int M = bottom_blob.h;
    const int groups_per_row = K / 256;

    top_blob.create(K, M, bottom_blob.elemsize, 1, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = K;
    constants[1].i = M;
    constants[2].i = groups_per_row;

    ncnn::VkMat dispatcher;
    dispatcher.w = groups_per_row * 64;
    dispatcher.h = M;
    dispatcher.c = 1;

    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// ChannelScaleLayer
// ============================================================================

ChannelScaleLayer::ChannelScaleLayer()
    : channels_(0)
#if NCNN_VULKAN
    , pipeline_pack1_(nullptr)
    , pipeline_pack4_(nullptr)
#endif
{
    one_blob_only = true;
    support_inplace = true;
    support_packing = false;
    support_bf16_storage = false;
    support_fp16_storage = false;
    support_int8_storage = false;
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = false;
}

int ChannelScaleLayer::load_param(const ncnn::ParamDict& pd)
{
    channels_ = pd.get(0, 0);
    if (channels_ <= 0)
        return -1;
    return 0;
}

int ChannelScaleLayer::load_model(const ncnn::ModelBin& mb)
{
    scale_data_ = mb.load(channels_, 1);
    if (scale_data_.empty())
        return -100;
    return 0;
}

int ChannelScaleLayer::forward_inplace(ncnn::Mat& bottom_top_blob, const ncnn::Option& opt) const
{
    if (bottom_top_blob.dims != 2 || bottom_top_blob.w != channels_ || bottom_top_blob.elempack != 1 || bottom_top_blob.elemsize != 4u)
        return -1;
    const int M = bottom_top_blob.h;
    const float* s = scale_data_;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < M; row++)
    {
        float* ptr = bottom_top_blob.row(row);
        for (int c = 0; c < channels_; c++)
            ptr[c] *= s[c];
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_channel_scale_pack1_shader[] = R"glsl(
#version 450

layout(binding = 0) buffer bottom_top_blob { sfp bottom_top_blob_data[]; };
layout(binding = 1) readonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.w || gy >= p.h)
        return;

    const int gi = gy * p.w + gx;
    const float v = float(buffer_ld1(bottom_top_blob_data, gi)) * scale_data[gx];
    buffer_st1(bottom_top_blob_data, gi, v);
}
)glsl";

static const char k_channel_scale_pack4_shader[] = R"glsl(
#version 450

layout(binding = 0) buffer bottom_top_blob { sfpvec4 bottom_top_blob_data[]; };
layout(binding = 1) readonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.w || gy >= p.h)
        return;

    const int gi = gy * p.w + gx;
    const vec4 v = vec4(buffer_ld4(bottom_top_blob_data, gi)) * scale_data[gx];
    buffer_st4(bottom_top_blob_data, gi, afpvec4(v));
}
)glsl";

int ChannelScaleLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;

    {
        std::vector<uint32_t> spirv;
        int ret = compile_spirv_cached("cscale1", k_channel_scale_pack1_shader, opt, spirv);
        if (ret != 0)
            return ret;
        pipeline_pack1_ = new ncnn::Pipeline(vkdev);
        pipeline_pack1_->set_optimal_local_size_xyz(16, 16, 1);
        ret = pipeline_pack1_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
        if (ret != 0)
            return ret;
    }
    {
        std::vector<uint32_t> spirv;
        int ret = compile_spirv_cached("cscale4", k_channel_scale_pack4_shader, opt, spirv);
        if (ret != 0)
            return ret;
        pipeline_pack4_ = new ncnn::Pipeline(vkdev);
        pipeline_pack4_->set_optimal_local_size_xyz(16, 16, 1);
        ret = pipeline_pack4_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
        if (ret != 0)
            return ret;
    }
    return 0;
}

int ChannelScaleLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_pack1_;
    pipeline_pack1_ = nullptr;
    delete pipeline_pack4_;
    pipeline_pack4_ = nullptr;
    return 0;
}

int ChannelScaleLayer::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    ncnn::Option opt_fp32 = opt;
    opt_fp32.use_fp16_packed = false;
    opt_fp32.use_fp16_storage = false;
    opt_fp32.use_bf16_packed = false;
    opt_fp32.use_bf16_storage = false;
    cmd.record_upload(scale_data_, scale_data_gpu_, opt_fp32);
    if (opt.lightmode)
        scale_data_.release();
    return 0;
}

int ChannelScaleLayer::forward_inplace(ncnn::VkMat& bottom_top_blob, ncnn::VkCompute& cmd, const ncnn::Option&) const
{
    if (bottom_top_blob.dims != 2 || bottom_top_blob.w != channels_)
        return -1;
    if (bottom_top_blob.elempack != 1 && bottom_top_blob.elempack != 4)
        return -1;

    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = bottom_top_blob;
    bindings[1] = scale_data_gpu_;

    std::vector<ncnn::vk_constant_type> constants(2);
    constants[0].i = bottom_top_blob.w;
    constants[1].i = bottom_top_blob.h;

    ncnn::VkMat dispatcher;
    dispatcher.w = bottom_top_blob.w;
    dispatcher.h = bottom_top_blob.h;
    dispatcher.c = 1;

    ncnn::Pipeline* pipe = bottom_top_blob.elempack == 4 ? pipeline_pack4_ : pipeline_pack1_;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// SwiGLULayer
// ============================================================================

SwiGLULayer::SwiGLULayer()
#if NCNN_VULKAN
    : pipeline_(nullptr)
#endif
{
    one_blob_only = true;
    support_inplace = false;
    support_packing = false;
    support_bf16_storage = false;
    support_fp16_storage = false;
    support_int8_storage = false;
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;
}

int SwiGLULayer::forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w % 2 != 0 || bottom_blob.elempack != 1 || bottom_blob.elemsize != 4u)
        return -1;
    const int H = bottom_blob.w / 2;
    const int M = bottom_blob.h;
    top_blob.create(H, M, 4u, 1, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < M; row++)
    {
        const float* src = bottom_blob.row(row);
        float* dst = top_blob.row(row);
        for (int c = 0; c < H; c++)
        {
            const float g = src[c];
            const float u = src[H + c];
            dst[c] = (g / (1.f + std::exp(-g))) * u;
        }
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_swiglu_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };

layout(push_constant) uniform parameter
{
    int H;
    int M;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.H || gy >= p.M)
        return;

    const int src_row = gy * (p.H * 2);
    const float g = float(buffer_ld1(bottom_blob_data, src_row + gx));
    const float u = float(buffer_ld1(bottom_blob_data, src_row + p.H + gx));
    const float v = (g / (1.0 + exp(-g))) * u;
    buffer_st1(top_blob_data, gy * p.H + gx, v);
}
)glsl";

int SwiGLULayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;
    std::vector<uint32_t> spirv;
    int ret = compile_spirv_cached("swiglu", k_swiglu_shader, opt, spirv);
    if (ret != 0)
        return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_optimal_local_size_xyz(16, 16, 1);
    ret = pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
    if (ret != 0)
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return ret;
    }
    return 0;
}

int SwiGLULayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int SwiGLULayer::forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w % 2 != 0 || bottom_blob.elempack != 1)
        return -1;
    const int H = bottom_blob.w / 2;
    const int M = bottom_blob.h;
    top_blob.create(H, M, bottom_blob.elemsize, 1, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(2);
    constants[0].i = H;
    constants[1].i = M;

    ncnn::VkMat dispatcher;
    dispatcher.w = H;
    dispatcher.h = M;
    dispatcher.c = 1;

    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// FiboModulateLayer
// ============================================================================

FiboModulateLayer::FiboModulateLayer()
#if NCNN_VULKAN
    : pipeline_(nullptr)
#endif
{
    one_blob_only = false;
    support_inplace = false;
    support_packing = false;
    support_bf16_storage = false;
    support_fp16_storage = false;
    support_int8_storage = false;
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;
}

int FiboModulateLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 2)
        return -1;
    const ncnn::Mat& x = bottom_blobs[0];
    const ncnn::Mat& scale = bottom_blobs[1];
    if (x.dims != 2 || scale.w != x.w || x.elempack != 1 || x.elemsize != 4u)
        return -1;

    const int D = x.w;
    const int S = x.h;
    const int scale_rows = scale.dims == 2 ? scale.h : 1;
    int noisy_start = 0;
    int noisy_end = S;
    if (bottom_blobs.size() >= 3)
    {
        const float* sp = bottom_blobs[2];
        if (bottom_blobs[2].w >= 4)
        {
            noisy_start = (int)std::lround(sp[0]) * 256 + (int)std::lround(sp[1]);
            noisy_end = (int)std::lround(sp[2]) * 256 + (int)std::lround(sp[3]);
        }
        else if (bottom_blobs[2].w >= 2)
        {
            noisy_start = (int)std::lround(sp[0]);
            noisy_end = (int)std::lround(sp[1]);
        }
    }

    ncnn::Mat& top_blob = top_blobs[0];
    top_blob.create(D, S, 4u, 1, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < S; row++)
    {
        const int sr = (scale_rows >= 2 && row >= noisy_start && row < noisy_end) ? 1 : 0;
        const float* sc = scale_rows >= 2 ? scale.row(sr) : (const float*)scale.data;
        const float* src = x.row(row);
        float* dst = top_blob.row(row);
        for (int c = 0; c < D; c++)
            dst[c] = src[c] * (1.f + sc[c]);
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_modulate_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout(binding = 1) readonly buffer s_blob { sfp s_data[]; };
layout(binding = 2) readonly buffer split_blob { sfp split_data[]; };
layout(binding = 3) writeonly buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int D;
    int S;
    int scale_rows;
    int split_w;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.D || gy >= p.S)
        return;

    int sr = 0;
    if (p.scale_rows >= 2 && p.split_w >= 2)
    {
        int noisy_start;
        int noisy_end;
        if (p.split_w >= 4)
        {
            noisy_start = int(round(float(buffer_ld1(split_data, 0)))) * 256 + int(round(float(buffer_ld1(split_data, 1))));
            noisy_end = int(round(float(buffer_ld1(split_data, 2)))) * 256 + int(round(float(buffer_ld1(split_data, 3))));
        }
        else
        {
            noisy_start = int(round(float(buffer_ld1(split_data, 0))));
            noisy_end = int(round(float(buffer_ld1(split_data, 1))));
        }
        if (gy >= noisy_start && gy < noisy_end)
            sr = 1;
    }

    const int gi = gy * p.D + gx;
    const float x = float(buffer_ld1(x_data, gi));
    const float sc = float(buffer_ld1(s_data, sr * p.D + gx));
    buffer_st1(out_data, gi, x * (1.0 + sc));
}
)glsl";

int FiboModulateLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;
    std::vector<uint32_t> spirv;
    int ret = compile_spirv_cached("fibo_modulate", k_fibo_modulate_shader, opt, spirv);
    if (ret != 0)
        return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_optimal_local_size_xyz(16, 16, 1);
    ret = pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
    if (ret != 0)
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return ret;
    }
    return 0;
}

int FiboModulateLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int FiboModulateLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 2)
        return -1;
    const ncnn::VkMat& x = bottom_blobs[0];
    const ncnn::VkMat& scale = bottom_blobs[1];
    if (x.dims != 2 || scale.w != x.w || x.elempack != 1 || scale.elempack != 1)
        return -1;

    ncnn::VkMat& top_blob = top_blobs[0];
    top_blob.create(x.w, x.h, x.elemsize, 1, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    const bool has_split = bottom_blobs.size() >= 3;
    std::vector<ncnn::VkMat> bindings(4);
    bindings[0] = x;
    bindings[1] = scale;
    bindings[2] = has_split ? bottom_blobs[2] : scale;
    bindings[3] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = x.w;
    constants[1].i = x.h;
    constants[2].i = scale.dims == 2 ? scale.h : 1;
    constants[3].i = has_split ? bottom_blobs[2].w : 0;

    ncnn::VkMat dispatcher;
    dispatcher.w = x.w;
    dispatcher.h = x.h;
    dispatcher.c = 1;

    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// FiboGateResLayer
// ============================================================================

FiboGateResLayer::FiboGateResLayer()
    : fixed_gate_(0.f)
    , use_fixed_gate_(0)
#if NCNN_VULKAN
    , pipeline_(nullptr)
#endif
{
    one_blob_only = false;
    support_inplace = false;
    support_packing = false;
    support_bf16_storage = false;
    support_fp16_storage = false;
    support_int8_storage = false;
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;
}

int FiboGateResLayer::load_param(const ncnn::ParamDict& pd)
{
    fixed_gate_ = pd.get(0, 0.f);
    use_fixed_gate_ = pd.get(1, 0);
    return 0;
}

int FiboGateResLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < (use_fixed_gate_ ? 2u : 3u))
        return -1;
    const ncnn::Mat& x = bottom_blobs[0];
    const ncnn::Mat& y = bottom_blobs[1];
    if (x.dims != 2 || y.dims != 2 || x.w != y.w || x.h != y.h || x.elempack != 1 || y.elempack != 1)
        return -1;

    const int D = x.w;
    const int S = x.h;

    ncnn::Mat& top_blob = top_blobs[0];
    top_blob.create(D, S, 4u, 1, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    if (use_fixed_gate_)
    {
        const float g = std::tanh(fixed_gate_);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int row = 0; row < S; row++)
        {
            const float* xp = x.row(row);
            const float* yp = y.row(row);
            float* dst = top_blob.row(row);
            for (int c = 0; c < D; c++)
                dst[c] = xp[c] + g * yp[c];
        }
        return 0;
    }

    const ncnn::Mat& gate = bottom_blobs[2];
    const bool scalar_gate = (gate.w == 1 && gate.h == 1);
    const int gate_rows = gate.dims == 2 ? gate.h : 1;
    int noisy_start = 0;
    int noisy_end = S;
    if (bottom_blobs.size() >= 4)
    {
        const float* sp = bottom_blobs[3];
        if (bottom_blobs[3].w >= 4)
        {
            noisy_start = (int)std::lround(sp[0]) * 256 + (int)std::lround(sp[1]);
            noisy_end = (int)std::lround(sp[2]) * 256 + (int)std::lround(sp[3]);
        }
        else if (bottom_blobs[3].w >= 2)
        {
            noisy_start = (int)std::lround(sp[0]);
            noisy_end = (int)std::lround(sp[1]);
        }
    }

    if (scalar_gate)
    {
        const float g = std::tanh(((const float*)gate.data)[0]);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int row = 0; row < S; row++)
        {
            const float* xp = x.row(row);
            const float* yp = y.row(row);
            float* dst = top_blob.row(row);
            for (int c = 0; c < D; c++)
                dst[c] = xp[c] + g * yp[c];
        }
        return 0;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < S; row++)
    {
        const int gr = (gate_rows >= 2 && row >= noisy_start && row < noisy_end) ? 1 : 0;
        const float* gp = gate_rows >= 2 ? gate.row(gr) : (const float*)gate.data;
        const float* xp = x.row(row);
        const float* yp = y.row(row);
        float* dst = top_blob.row(row);
        for (int c = 0; c < D; c++)
            dst[c] = xp[c] + std::tanh(gp[c]) * yp[c];
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_gateres_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout(binding = 1) readonly buffer y_blob { sfp y_data[]; };
layout(binding = 2) readonly buffer g_blob { sfp g_data[]; };
layout(binding = 3) readonly buffer split_blob { sfp split_data[]; };
layout(binding = 4) writeonly buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int D;
    int S;
    int gate_rows;
    int scalar_gate;
    int split_w;
    int use_fixed_gate;
    float fixed_tanh_gate;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.D || gy >= p.S)
        return;

    float g;
    if (p.use_fixed_gate != 0)
    {
        g = p.fixed_tanh_gate;
    }
    else if (p.scalar_gate != 0)
    {
        g = tanh(float(buffer_ld1(g_data, 0)));
    }
    else
    {
        int gr = 0;
        if (p.gate_rows >= 2 && p.split_w >= 2)
        {
            int noisy_start;
            int noisy_end;
            if (p.split_w >= 4)
            {
                noisy_start = int(round(float(buffer_ld1(split_data, 0)))) * 256 + int(round(float(buffer_ld1(split_data, 1))));
                noisy_end = int(round(float(buffer_ld1(split_data, 2)))) * 256 + int(round(float(buffer_ld1(split_data, 3))));
            }
            else
            {
                noisy_start = int(round(float(buffer_ld1(split_data, 0))));
                noisy_end = int(round(float(buffer_ld1(split_data, 1))));
            }
            if (gy >= noisy_start && gy < noisy_end)
                gr = 1;
        }
        g = tanh(float(buffer_ld1(g_data, gr * p.D + gx)));
    }

    const int gi = gy * p.D + gx;
    const float xv = float(buffer_ld1(x_data, gi));
    const float yv = float(buffer_ld1(y_data, gi));
    buffer_st1(out_data, gi, xv + g * yv);
}
)glsl";

int FiboGateResLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;
    std::vector<uint32_t> spirv;
    int ret = compile_spirv_cached("fibo_gateres", k_fibo_gateres_shader, opt, spirv);
    if (ret != 0)
        return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_optimal_local_size_xyz(16, 16, 1);
    ret = pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
    if (ret != 0)
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return ret;
    }
    return 0;
}

int FiboGateResLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int FiboGateResLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < (use_fixed_gate_ ? 2u : 3u))
        return -1;
    const ncnn::VkMat& x = bottom_blobs[0];
    const ncnn::VkMat& y = bottom_blobs[1];
    if (x.dims != 2 || y.dims != 2 || x.w != y.w || x.h != y.h || x.elempack != 1 || y.elempack != 1)
        return -1;
    if (!use_fixed_gate_ && bottom_blobs[2].elempack != 1)
        return -1;

    ncnn::VkMat& top_blob = top_blobs[0];
    top_blob.create(x.w, x.h, x.elemsize, 1, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    const bool has_gate = !use_fixed_gate_;
    const bool scalar_gate = has_gate && (bottom_blobs[2].w == 1 && bottom_blobs[2].h == 1);
    const bool has_split = has_gate && bottom_blobs.size() >= 4;

    std::vector<ncnn::VkMat> bindings(5);
    bindings[0] = x;
    bindings[1] = y;
    bindings[2] = has_gate ? bottom_blobs[2] : x;
    bindings[3] = has_split ? bottom_blobs[3] : x;
    bindings[4] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(7);
    constants[0].i = x.w;
    constants[1].i = x.h;
    constants[2].i = has_gate ? (bottom_blobs[2].dims == 2 ? bottom_blobs[2].h : 1) : 1;
    constants[3].i = scalar_gate ? 1 : 0;
    constants[4].i = has_split ? bottom_blobs[3].w : 0;
    constants[5].i = use_fixed_gate_ ? 1 : 0;
    constants[6].f = std::tanh(fixed_gate_);

    ncnn::VkMat dispatcher;
    dispatcher.w = x.w;
    dispatcher.h = x.h;
    dispatcher.c = 1;

    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

static ncnn::Layer* create_convrot(void*) { return new ConvRotLayer; }
static ncnn::Layer* create_channel_scale(void*) { return new ChannelScaleLayer; }
static ncnn::Layer* create_swiglu(void*) { return new SwiGLULayer; }
static ncnn::Layer* create_fibo_modulate(void*) { return new FiboModulateLayer; }
static ncnn::Layer* create_fibo_gateres(void*) { return new FiboGateResLayer; }
static ncnn::Layer* create_fibo_flash_attn(void*) { return new FiboFlashAttnLayer; }
static ncnn::Layer* create_swiglu_convrot(void*) { return new SwiGLUConvRotLayer; }
static ncnn::Layer* create_fibo_qkv_prep(void*) { return new FiboQKVPrepLayer; }
static ncnn::Layer* create_fibo_norm_mod_rot(void*) { return new FiboNormModRotLayer; }
static ncnn::Layer* create_fibo_norm_gateres(void*) { return new FiboNormGateResLayer; }
static ncnn::Layer* create_fibo_slice_tail(void*) { return new FiboSliceTailLayer; }

void register_fibo2_custom_layers(ncnn::Net& net)
{
    net.register_custom_layer("ConvRot", create_convrot);
    net.register_custom_layer("ChannelScale", create_channel_scale);
    net.register_custom_layer("SwiGLU", create_swiglu);
    net.register_custom_layer("FiboModulate", create_fibo_modulate);
    net.register_custom_layer("FiboGateRes", create_fibo_gateres);
    net.register_custom_layer("FiboFlashAttn", create_fibo_flash_attn);
    net.register_custom_layer("SwiGLUConvRot", create_swiglu_convrot);
    net.register_custom_layer("FiboQKVPrep", create_fibo_qkv_prep);
    net.register_custom_layer("FiboNormModRot", create_fibo_norm_mod_rot);
    net.register_custom_layer("FiboNormGateRes", create_fibo_norm_gateres);
    net.register_custom_layer("FiboSliceTail", create_fibo_slice_tail);
}

} // namespace fibo2
