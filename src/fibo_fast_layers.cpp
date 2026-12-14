#include "custom_layers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if NCNN_VULKAN
#include "gpu.h"
#include "layer_type.h"
#include "pipeline.h"
#endif

namespace fibo2 {

// ============================================================================
// FiboFlashAttnLayer
// Hyper-optimized head_dim=128 FlashAttention for BF16 KHR Cooperative Matrix:
//   - 4 warps/workgroup (128 threads), 64x64 Q x KV tiles (16 Q rows per warp)
//   - Preloads Q tile ONCE into qm[8] registers before the K/V loop (0 Q reloads!)
//   - 8 FP32 accumulators/warp (zero register spill vs 16 in ncnn sdpa_fa_cm!)
//   - Only 4 workgroup barriers per 64 K/V tokens (vs 68 in ncnn sdpa_fa_cm!)
//   - Built-in zero-copy dual KV (K,V + optional K_ref,V_ref) for Ref KV caching
//   - Optional direct 2D output (w=num_heads*128, h=src_seq), eliminating Permute+Reshape
// ============================================================================

FiboFlashAttnLayer::FiboFlashAttnLayer()
    : scale_(0.f)
    , out_2d_(0)
#if NCNN_VULKAN
    , use_fast_cm_(false)
    , pipeline_fa_(nullptr)
    , fallback_sdpa_(nullptr)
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

int FiboFlashAttnLayer::load_param(const ncnn::ParamDict& pd)
{
    scale_ = pd.get(0, 0.f);
    out_2d_ = pd.get(1, 0);
    return 0;
}

int FiboFlashAttnLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 3) return -1;
    const ncnn::Mat& Q = bottom_blobs[0];
    const ncnn::Mat& K = bottom_blobs[1];
    const ncnn::Mat& V = bottom_blobs[2];
    const bool has_ref = bottom_blobs.size() >= 5 && bottom_blobs[3].dims == 3 && bottom_blobs[3].w == Q.w && bottom_blobs[3].h > 0;
    const ncnn::Mat& Kref = has_ref ? bottom_blobs[3] : ncnn::Mat();
    const ncnn::Mat& Vref = has_ref ? bottom_blobs[4] : ncnn::Mat();

    const int D = Q.w;
    const int src_seq = Q.h;
    const int heads = Q.c;
    const int dst_seq = K.h;
    const int ref_seq = has_ref ? Kref.h : 0;
    const int kv_heads = K.c;
    const int group = heads / kv_heads;
    const float sc = scale_ > 0.f ? scale_ : (1.f / std::sqrt((float)D));

    ncnn::Mat& top = top_blobs[0];
    if (out_2d_)
        top.create(heads * D, src_seq, 4u, 1, opt.blob_allocator);
    else
        top.create(D, src_seq, heads, 4u, 1, opt.blob_allocator);
    if (top.empty()) return -100;

    const int total_dst = dst_seq + ref_seq;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int h = 0; h < heads; h++)
    {
        const ncnn::Mat qh = Q.channel(h);
        const ncnn::Mat kh = K.channel(h / group);
        const ncnn::Mat vh = V.channel(h / group);
        const ncnn::Mat krh = has_ref ? Kref.channel(h / group) : ncnn::Mat();
        const ncnn::Mat vrh = has_ref ? Vref.channel(h / group) : ncnn::Mat();

        std::vector<float> scores(total_dst);
        std::vector<float> out_row(D);

        for (int i = 0; i < src_seq; i++)
        {
            const float* qp = qh.row(i);
            float max_s = -1e38f;
            for (int j = 0; j < total_dst; j++)
            {
                const float* kp = (j < dst_seq) ? kh.row(j) : krh.row(j - dst_seq);
                float dot = 0.f;
                for (int d = 0; d < D; d++) dot += qp[d] * kp[d];
                dot *= sc;
                scores[j] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.f;
            for (int j = 0; j < total_dst; j++)
            {
                float e = std::exp(scores[j] - max_s);
                scores[j] = e;
                sum_e += e;
            }
            float inv_s = 1.f / sum_e;
            std::fill(out_row.begin(), out_row.end(), 0.f);
            for (int j = 0; j < total_dst; j++)
            {
                float w = scores[j] * inv_s;
                const float* vp = (j < dst_seq) ? vh.row(j) : vrh.row(j - dst_seq);
                for (int d = 0; d < D; d++) out_row[d] += w * vp[d];
            }
            float* dst = out_2d_ ? (top.row(i) + h * D) : top.channel(h).row(i);
            std::memcpy(dst, out_row.data(), (size_t)D * sizeof(float));
        }
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_flash_attn_bf16_cm_shader[] = R"glsl(
#version 450

#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_cooperative_matrix : require

layout(binding = 0) readonly buffer Q_blob { uvec4 Q_data[]; };
layout(binding = 1) readonly buffer K_blob { uvec4 K_data[]; };
layout(binding = 2) readonly buffer V_blob { uvec4 V_data[]; };
layout(binding = 3) readonly buffer Kref_blob { uvec4 Kref_data[]; };
layout(binding = 4) readonly buffer Vref_blob { uvec4 Vref_data[]; };
layout(binding = 5) writeonly buffer O_blob { uvec4 O_data[]; };

layout(push_constant) uniform parameter
{
    float scale_log2e;
    int src_seqlen;
    int dst_seqlen;
    int ref_seqlen;
    int num_heads;
    int num_heads_per_group;
    int Q_cstep_d8;
    int K_cstep_d8;
    int V_cstep_d8;
    int Kref_cstep_d8;
    int Vref_cstep_d8;
    int O_cstep_d8;
    int out_2d;
} p;

// 8 warps (256 threads), 128x32 Q x KV tiles, D = 128 (padded stride = 17 uvec4)
// 2x lower K+V memory bandwidth (128 Q rows reuse every 32-token K/V tile!),
// Full-rate GeForce Blackwell FP16xFP16->FP16 Tensor Core MMA for BOTH QK^T and P@V,
// scale-invariant normalized online softmax, 32-reg om[8], ONLY 2 workgroup barriers/tile!
// Total shared memory: 8704 + 8704 + 8192 + 1280 = 26,880 bytes!
const uint KV_STRIDE = 17u;
shared uvec4 s_k[32 * 17];
shared uvec4 s_v[32 * 17];
shared uint s_s[128 * 16]; // 128 rows x 32 float16_t packed as uint (in-place S -> P!)
shared float s_rmax[128];
shared float s_rsum[128];
shared float16_t s_corr_h[128];

uint bf16x2_to_fp16x2(uint w)
{
    float f0 = clamp(uintBitsToFloat(w << 16), -65000.0f, 65000.0f);
    float f1 = clamp(uintBitsToFloat(w & 0xFFFF0000u), -65000.0f, 65000.0f);
    return packHalf2x16(vec2(f0, f1));
}

uvec4 bf16x8_to_fp16x8(uvec4 v)
{
    return uvec4(bf16x2_to_fp16x2(v.x), bf16x2_to_fp16x2(v.y),
                 bf16x2_to_fp16x2(v.z), bf16x2_to_fp16x2(v.w));
}

uint bf16x2_to_fp16x2_scaled(uint w, float s)
{
    float f0 = clamp(uintBitsToFloat(w << 16) * s, -65000.0f, 65000.0f);
    float f1 = clamp(uintBitsToFloat(w & 0xFFFF0000u) * s, -65000.0f, 65000.0f);
    return packHalf2x16(vec2(f0, f1));
}

uvec4 bf16x8_to_fp16x8_scaled(uvec4 v, float s)
{
    return uvec4(bf16x2_to_fp16x2_scaled(v.x, s), bf16x2_to_fp16x2_scaled(v.y, s),
                 bf16x2_to_fp16x2_scaled(v.z, s), bf16x2_to_fp16x2_scaled(v.w, s));
}

uint f32_to_bf16_u16(float x)
{
    uint u = floatBitsToUint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

uint fp16x2_to_bf16x2(uint w)
{
    vec2 f = unpackHalf2x16(w);
    return f32_to_bf16_u16(f.x) | (f32_to_bf16_u16(f.y) << 16);
}

uvec4 fp16x8_to_bf16x8(uvec4 v)
{
    return uvec4(fp16x2_to_bf16x2(v.x), fp16x2_to_bf16x2(v.y),
                 fp16x2_to_bf16x2(v.z), fp16x2_to_bf16x2(v.w));
}

void main()
{
    const int gz = int(gl_GlobalInvocationID.z);
    if (gz >= p.num_heads)
        return;

    const uint wgi = gl_WorkGroupID.x;
    const uint sgi = gl_SubgroupID;          // 0..7
    const uint li = gl_LocalInvocationID.x;  // 0..255
    const uint si = gl_SubgroupInvocationID; // 0..31

    const uint q_base = wgi * 128u;
    if (q_base >= uint(p.src_seqlen))
        return;

    const int kv_head = gz / p.num_heads_per_group;
    const uint total_dst = uint(p.dst_seqlen + p.ref_seqlen);
    const uint num_kv_blocks = (total_dst + 31u) / 32u;
    const uint k_head_off = uint(kv_head) * uint(p.K_cstep_d8);
    const uint v_head_off = uint(kv_head) * uint(p.V_cstep_d8);
    const uint kref_head_off = uint(kv_head) * uint(p.Kref_cstep_d8);
    const uint vref_head_off = uint(kv_head) * uint(p.Vref_cstep_d8);

    if (li < 128u)
    {
        s_rmax[li] = -1.0e30f;
        s_rsum[li] = 0.0f;
        s_corr_h[li] = float16_t(0.0);
    }

    // 1. Preload 128x128 Q tile ONCE into qm[8] registers in two 64-row halves using s_k + s_v
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qm[8];

    [[unroll]] for (uint idx = li; idx < 32u * 16u; idx += 256u)
    {
        const uint row = idx >> 4;
        const uint col = idx & 15u;
        const uint gm0 = q_base + row;
        const uint gm1 = q_base + 32u + row;
        uvec4 v0 = (gm0 < uint(p.src_seqlen)) ? Q_data[uint(gz) * uint(p.Q_cstep_d8) + gm0 * 16u + col] : uvec4(0);
        uvec4 v1 = (gm1 < uint(p.src_seqlen)) ? Q_data[uint(gz) * uint(p.Q_cstep_d8) + gm1 * 16u + col] : uvec4(0);
        s_k[row * KV_STRIDE + col] = bf16x8_to_fp16x8_scaled(v0, p.scale_log2e);
        s_v[row * KV_STRIDE + col] = bf16x8_to_fp16x8_scaled(v1, p.scale_log2e);
    }
    barrier();
    if (sgi < 2u)
    {
        [[unroll]] for (uint k = 0u; k < 8u; k++)
            coopMatLoad(qm[k], s_k, (sgi * 16u) * KV_STRIDE + k * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
    }
    else if (sgi < 4u)
    {
        [[unroll]] for (uint k = 0u; k < 8u; k++)
            coopMatLoad(qm[k], s_v, ((sgi - 2u) * 16u) * KV_STRIDE + k * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();

    [[unroll]] for (uint idx = li; idx < 32u * 16u; idx += 256u)
    {
        const uint row = idx >> 4;
        const uint col = idx & 15u;
        const uint gm0 = q_base + 64u + row;
        const uint gm1 = q_base + 96u + row;
        uvec4 v0 = (gm0 < uint(p.src_seqlen)) ? Q_data[uint(gz) * uint(p.Q_cstep_d8) + gm0 * 16u + col] : uvec4(0);
        uvec4 v1 = (gm1 < uint(p.src_seqlen)) ? Q_data[uint(gz) * uint(p.Q_cstep_d8) + gm1 * 16u + col] : uvec4(0);
        s_k[row * KV_STRIDE + col] = bf16x8_to_fp16x8_scaled(v0, p.scale_log2e);
        s_v[row * KV_STRIDE + col] = bf16x8_to_fp16x8_scaled(v1, p.scale_log2e);
    }
    barrier();
    if (sgi >= 4u && sgi < 6u)
    {
        [[unroll]] for (uint k = 0u; k < 8u; k++)
            coopMatLoad(qm[k], s_k, ((sgi - 4u) * 16u) * KV_STRIDE + k * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
    }
    else if (sgi >= 6u)
    {
        [[unroll]] for (uint k = 0u; k < 8u; k++)
            coopMatLoad(qm[k], s_v, ((sgi - 6u) * 16u) * KV_STRIDE + k * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
    }

    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> om[8];
    [[unroll]] for (uint c = 0u; c < 8u; c++)
        om[c] = coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(float16_t(0.0));

    barrier();

    const uint warp_s_base_u32 = sgi * 16u * 16u;

    // 2. Main FlashAttention loop over 32-token K/V tiles (ONLY 2 workgroup barriers per tile!)
    [[dont_unroll]] for (uint bj = 0u; bj < num_kv_blocks; bj++)
    {
        const uint kv_base = bj * 32u;

        if (kv_base + 32u <= uint(p.dst_seqlen))
        {
            [[unroll]] for (uint idx = li; idx < 32u * 16u; idx += 256u)
            {
                const uint row = idx >> 4;
                const uint col = idx & 15u;
                const uint gn = kv_base + row;
                s_k[row * KV_STRIDE + col] = bf16x8_to_fp16x8(K_data[k_head_off + gn * 16u + col]);
                s_v[row * KV_STRIDE + col] = bf16x8_to_fp16x8(V_data[v_head_off + gn * 16u + col]);
            }
        }
        else if (kv_base >= uint(p.dst_seqlen) && kv_base + 32u <= total_dst)
        {
            const uint rbase = kv_base - uint(p.dst_seqlen);
            [[unroll]] for (uint idx = li; idx < 32u * 16u; idx += 256u)
            {
                const uint row = idx >> 4;
                const uint col = idx & 15u;
                const uint rn = rbase + row;
                s_k[row * KV_STRIDE + col] = bf16x8_to_fp16x8(Kref_data[kref_head_off + rn * 16u + col]);
                s_v[row * KV_STRIDE + col] = bf16x8_to_fp16x8(Vref_data[vref_head_off + rn * 16u + col]);
            }
        }
        else
        {
            [[unroll]] for (uint idx = li; idx < 32u * 16u; idx += 256u)
            {
                const uint row = idx >> 4;
                const uint col = idx & 15u;
                const uint gn = kv_base + row;
                uvec4 vk = uvec4(0);
                uvec4 vv = uvec4(0);
                if (gn < uint(p.dst_seqlen))
                {
                    vk = bf16x8_to_fp16x8(K_data[k_head_off + gn * 16u + col]);
                    vv = bf16x8_to_fp16x8(V_data[v_head_off + gn * 16u + col]);
                }
                else if (gn < total_dst)
                {
                    const uint rn = gn - uint(p.dst_seqlen);
                    vk = bf16x8_to_fp16x8(Kref_data[kref_head_off + rn * 16u + col]);
                    vv = bf16x8_to_fp16x8(Vref_data[vref_head_off + rn * 16u + col]);
                }
                s_k[row * KV_STRIDE + col] = vk;
                s_v[row * KV_STRIDE + col] = vv;
            }
        }
        barrier(); // Barrier #1: K and V ready

        // Compute QK^T (16x32) on FULL-RATE FP16xFP16->FP16 Tensor Cores
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> qkm0 =
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(float16_t(0.0));
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> qkm1 =
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(float16_t(0.0));

        [[unroll]] for (uint k = 0u; k < 8u; k++)
        {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> km0, km1;
            coopMatLoad(km0, s_k, 0u * KV_STRIDE + k * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(km1, s_k, 16u * KV_STRIDE + k * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            qkm0 = coopMatMulAdd(qm[k], km0, qkm0);
            qkm1 = coopMatMulAdd(qm[k], km1, qkm1);
        }

        coopMatStore(qkm0, s_s, warp_s_base_u32 + 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(qkm1, s_s, warp_s_base_u32 + 8u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupBarrier();

        // Warp-local scale-invariant online softmax (dont_unroll to keep register count < 100!)
        const bool in_col = (kv_base + si) < total_dst;
        const uint half_idx = si >> 1;
        const bool is_even = (si & 1u) == 0u;

        [[dont_unroll]] for (uint r = 0u; r < 16u; r++)
        {
            const uint row_idx = sgi * 16u + r;
            const uint slot = warp_s_base_u32 + r * 16u + half_idx;
            const vec2 pair_f = unpackHalf2x16(s_s[slot]);
            const float v = in_col ? (is_even ? pair_f.x : pair_f.y) : -1.0e30f;

            const float tile_max = subgroupMax(v);
            const float old_max = s_rmax[row_idx];
            const float new_max = max(old_max, tile_max);
            const float corr = exp2(old_max - new_max);

            const float pv = in_col ? exp2(v - new_max) : 0.0f;
            const float tile_sum = subgroupAdd(pv);
            const float old_sum_scaled = s_rsum[row_idx] * corr;
            const float new_sum = old_sum_scaled + tile_sum;
            const float inv_new_sum = 1.0f / new_sum;

            if (si == 0u)
            {
                s_corr_h[row_idx] = float16_t(old_sum_scaled * inv_new_sum);
                s_rmax[row_idx] = new_max;
                s_rsum[row_idx] = new_sum;
            }

            const float p_eff = pv * inv_new_sum;
            const float p_neighbor = subgroupShuffleXor(p_eff, 1u);
            if (is_even)
                s_s[slot] = packHalf2x16(vec2(p_eff, p_neighbor));
        }
        subgroupBarrier();

        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pm0, pm1;
        coopMatLoad(pm0, s_s, warp_s_base_u32 + 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(pm1, s_s, warp_s_base_u32 + 8u, 16u, gl_CooperativeMatrixLayoutRowMajor);

        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> cc;
        coopMatLoad(cc, s_corr_h, sgi * 16u, 0u, gl_CooperativeMatrixLayoutColumnMajor);

        // Compute om = om * w_old + P_eff @ V directly on FULL-RATE FP16 Tensor Cores!
        [[unroll]] for (uint c = 0u; c < 8u; c++)
        {
            om[c] = om[c] * cc;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vm0, vm1;
            coopMatLoad(vm0, s_v, 0u * KV_STRIDE + c * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            om[c] = coopMatMulAdd(pm0, vm0, om[c]);
            coopMatLoad(vm1, s_v, 16u * KV_STRIDE + c * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            om[c] = coopMatMulAdd(pm1, vm1, om[c]);
        }
        barrier(); // Barrier #2: all warps finished reading s_k and s_v
    }

    // 3. om[c] is ALREADY normalized! Store FP16 -> s_k/s_v in two 64-row halves, convert FP16 -> BF16!
    if (sgi < 4u)
    {
        if (sgi < 2u)
        {
            [[unroll]] for (uint c = 0u; c < 8u; c++)
                coopMatStore(om[c], s_k, (sgi * 16u) * KV_STRIDE + c * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            subgroupBarrier();
            [[unroll]] for (uint idx = si; idx < 16u * 16u; idx += 32u)
            {
                const uint r = idx >> 4;
                const uint col = idx & 15u;
                const uint gm = q_base + sgi * 16u + r;
                if (gm < uint(p.src_seqlen))
                {
                    const uvec4 v = fp16x8_to_bf16x8(s_k[(sgi * 16u + r) * KV_STRIDE + col]);
                    if (p.out_2d != 0)
                        O_data[gm * (uint(p.num_heads) * 16u) + uint(gz) * 16u + col] = v;
                    else
                        O_data[uint(gz) * uint(p.O_cstep_d8) + gm * 16u + col] = v;
                }
            }
        }
        else
        {
            const uint lsgi = sgi - 2u;
            [[unroll]] for (uint c = 0u; c < 8u; c++)
                coopMatStore(om[c], s_v, (lsgi * 16u) * KV_STRIDE + c * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            subgroupBarrier();
            [[unroll]] for (uint idx = si; idx < 16u * 16u; idx += 32u)
            {
                const uint r = idx >> 4;
                const uint col = idx & 15u;
                const uint gm = q_base + sgi * 16u + r;
                if (gm < uint(p.src_seqlen))
                {
                    const uvec4 v = fp16x8_to_bf16x8(s_v[(lsgi * 16u + r) * KV_STRIDE + col]);
                    if (p.out_2d != 0)
                        O_data[gm * (uint(p.num_heads) * 16u) + uint(gz) * 16u + col] = v;
                    else
                        O_data[uint(gz) * uint(p.O_cstep_d8) + gm * 16u + col] = v;
                }
            }
        }
    }
    barrier();
    if (sgi >= 4u)
    {
        if (sgi < 6u)
        {
            const uint lsgi = sgi - 4u;
            [[unroll]] for (uint c = 0u; c < 8u; c++)
                coopMatStore(om[c], s_k, (lsgi * 16u) * KV_STRIDE + c * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            subgroupBarrier();
            [[unroll]] for (uint idx = si; idx < 16u * 16u; idx += 32u)
            {
                const uint r = idx >> 4;
                const uint col = idx & 15u;
                const uint gm = q_base + sgi * 16u + r;
                if (gm < uint(p.src_seqlen))
                {
                    const uvec4 v = fp16x8_to_bf16x8(s_k[(lsgi * 16u + r) * KV_STRIDE + col]);
                    if (p.out_2d != 0)
                        O_data[gm * (uint(p.num_heads) * 16u) + uint(gz) * 16u + col] = v;
                    else
                        O_data[uint(gz) * uint(p.O_cstep_d8) + gm * 16u + col] = v;
                }
            }
        }
        else
        {
            const uint lsgi = sgi - 6u;
            [[unroll]] for (uint c = 0u; c < 8u; c++)
                coopMatStore(om[c], s_v, (lsgi * 16u) * KV_STRIDE + c * 2u, KV_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            subgroupBarrier();
            [[unroll]] for (uint idx = si; idx < 16u * 16u; idx += 32u)
            {
                const uint r = idx >> 4;
                const uint col = idx & 15u;
                const uint gm = q_base + sgi * 16u + r;
                if (gm < uint(p.src_seqlen))
                {
                    const uvec4 v = fp16x8_to_bf16x8(s_v[(lsgi * 16u + r) * KV_STRIDE + col]);
                    if (p.out_2d != 0)
                        O_data[gm * (uint(p.num_heads) * 16u) + uint(gz) * 16u + col] = v;
                    else
                        O_data[uint(gz) * uint(p.O_cstep_d8) + gm * 16u + col] = v;
                }
            }
        }
    }
}
)glsl";

int FiboFlashAttnLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;

    use_fast_cm_ = false;
    if (vkdev->info.support_VK_KHR_cooperative_matrix() &&
        vkdev->info.support_bf16_cooperative_matrix() &&
        opt.use_bf16_storage &&
        opt.use_cooperative_matrix &&
        vkdev->info.subgroup_size() == 32 &&
        vkdev->info.max_shared_memory_size() >= 28000)
    {
        int cm = 0, cn = 0, ck = 0, csg = 0;
        vkdev->info.get_optimal_cooperative_matrix_mnk(1024, 1024, 1024,
            VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_SCOPE_SUBGROUP_KHR, cm, cn, ck, csg);
        if (cm == 16 && cn == 16 && ck == 16 && csg == 32)
        {
            std::vector<uint32_t> spirv;
            int ret = compile_spirv_cached("fibo_fa_fp16_128x32", k_fibo_flash_attn_bf16_cm_shader, opt, spirv);
            if (ret == 0)
            {
                pipeline_fa_ = new ncnn::Pipeline(vkdev);
                pipeline_fa_->set_subgroup_size(32);
                pipeline_fa_->set_local_size_xyz(256, 1, 1);
                if (pipeline_fa_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()) == 0)
                {
                    use_fast_cm_ = true;
                }
                else
                {
                    delete pipeline_fa_;
                    pipeline_fa_ = nullptr;
                }
            }
        }
    }

    if (!use_fast_cm_)
    {
        fallback_sdpa_ = ncnn::create_layer_vulkan(ncnn::LayerType::SDPA);
        fallback_sdpa_->vkdev = vkdev;
        ncnn::ParamDict pd;
        pd.set(5, 0);
        if (scale_ > 0.f) pd.set(6, scale_);
        fallback_sdpa_->load_param(pd);
        fallback_sdpa_->create_pipeline(opt);
    }
    return 0;
}

int FiboFlashAttnLayer::destroy_pipeline(const ncnn::Option& opt)
{
    delete pipeline_fa_;
    pipeline_fa_ = nullptr;
    if (fallback_sdpa_)
    {
        fallback_sdpa_->destroy_pipeline(opt);
        delete fallback_sdpa_;
        fallback_sdpa_ = nullptr;
    }
    use_fast_cm_ = false;
    return 0;
}

int FiboFlashAttnLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 3) return -1;
    const ncnn::VkMat& Q = bottom_blobs[0];
    const ncnn::VkMat& K = bottom_blobs[1];
    const ncnn::VkMat& V = bottom_blobs[2];
    const bool has_ref = bottom_blobs.size() >= 5 && bottom_blobs[3].dims == 3 && bottom_blobs[3].w == 128 && bottom_blobs[3].h > 0;

    if (use_fast_cm_ && Q.dims == 3 && Q.w == 128 && K.w == 128 && V.w == 128 &&
        Q.elemsize == 2u && Q.elempack == 1 && K.elempack == 1 && V.elempack == 1)
    {
        const int src_seq = Q.h;
        const int heads = Q.c;
        const int dst_seq = K.h;
        const int ref_seq = has_ref ? bottom_blobs[3].h : 0;

        ncnn::VkMat& top = top_blobs[0];
        if (out_2d_)
            top.create(heads * 128, src_seq, 2u, 1, opt.blob_vkallocator);
        else
            top.create(128, src_seq, heads, 2u, 1, opt.blob_vkallocator);
        if (top.empty()) return -100;

        std::vector<ncnn::VkMat> bindings(6);
        bindings[0] = Q;
        bindings[1] = K;
        bindings[2] = V;
        bindings[3] = has_ref ? bottom_blobs[3] : K;
        bindings[4] = has_ref ? bottom_blobs[4] : V;
        bindings[5] = top;

        std::vector<ncnn::vk_constant_type> constants(13);
        const float sc = scale_ > 0.f ? scale_ : (1.f / std::sqrt(128.f));
        constants[0].f = sc * 1.4426950408889634f; // pre-multiply by log2(e) for native exp2()!
        constants[1].i = src_seq;
        constants[2].i = dst_seq;
        constants[3].i = ref_seq;
        constants[4].i = heads;
        constants[5].i = heads / K.c;
        constants[6].i = (int)(Q.cstep / 8);
        constants[7].i = (int)(K.cstep / 8);
        constants[8].i = (int)(V.cstep / 8);
        constants[9].i = has_ref ? (int)(bottom_blobs[3].cstep / 8) : 0;
        constants[10].i = has_ref ? (int)(bottom_blobs[4].cstep / 8) : 0;
        constants[11].i = out_2d_ ? 0 : (int)(top.cstep / 8);
        constants[12].i = out_2d_;

        const int blocks_m = (src_seq + 127) / 128;
        ncnn::VkMat dispatcher;
        dispatcher.w = blocks_m * 256;
        dispatcher.h = 1;
        dispatcher.c = heads;

        cmd.record_pipeline(pipeline_fa_, bindings, constants, dispatcher);
        return 0;
    }

    if (fallback_sdpa_ && !has_ref && !out_2d_)
    {
        return fallback_sdpa_->forward(bottom_blobs, top_blobs, cmd, opt);
    }
    return -1;
}
#endif

// ============================================================================
// SwiGLUConvRotLayer: fused [optional ChannelScale(2*H)] + SwiGLU + ConvRot256
// ============================================================================

SwiGLUConvRotLayer::SwiGLUConvRotLayer()
    : hidden_(0)
    , use_scale_(0)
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

int SwiGLUConvRotLayer::load_param(const ncnn::ParamDict& pd)
{
    hidden_ = pd.get(0, 0);
    use_scale_ = pd.get(1, 0);
    if (hidden_ <= 0 || (hidden_ % 256) != 0) return -1;
    return 0;
}

int SwiGLUConvRotLayer::load_model(const ncnn::ModelBin& mb)
{
    if (use_scale_)
    {
        scale_data_ = mb.load(hidden_ * 2, 1);
        if (scale_data_.empty()) return -100;
    }
    return 0;
}

int SwiGLUConvRotLayer::forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w != hidden_ * 2 || bottom_blob.elempack != 1) return -1;
    const int M = bottom_blob.h;
    top_blob.create(hidden_, M, 4u, 1, opt.blob_allocator);
    if (top_blob.empty()) return -100;
    const float* sc = use_scale_ ? (const float*)scale_data_ : nullptr;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < M; row++)
    {
        const float* src = bottom_blob.row(row);
        float* dst = top_blob.row(row);
        for (int i = 0; i < hidden_; i++)
        {
            float g = sc ? (src[i] * sc[i]) : src[i];
            float u = sc ? (src[hidden_ + i] * sc[hidden_ + i]) : src[hidden_ + i];
            dst[i] = (g / (1.f + std::exp(-g))) * u;
        }
        convrot256_cpu_inplace(dst, hidden_ / 256);
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_swiglu_convrot_bf16_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require

// Vectorized BF16 uvec4 (8 bf16 = 16 bytes) fast path:
// 1 warp (32 threads) per 256-elem group, ZERO workgroup barrier(), 100% coalesced 512B LDG.128/STG.128!
layout(binding = 0) readonly buffer bottom_blob { uvec4 bottom_data[]; };
layout(binding = 1) readonly buffer scale_blob { vec4 scale_data[]; };
layout(binding = 2) writeonly buffer top_blob { uvec4 top_data[]; };

layout(push_constant) uniform parameter
{
    int H;
    int M;
    int groups;
    int use_scale;
} p;

shared float smem[256];

uint f32_to_bf16_u16(float x)
{
    uint u = floatBitsToUint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

uint f32x2_to_bf16x2(float a, float b)
{
    return f32_to_bf16_u16(a) | (f32_to_bf16_u16(b) << 16);
}

void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..31 (each owns 8 contiguous elems = 1 uvec4!)
    const uint g = gl_WorkGroupID.x;
    const uint m = gl_WorkGroupID.y;
    if (g >= uint(p.groups) || m >= uint(p.M))
        return;

    const uint Hd8 = uint(p.H) >> 3;
    const uint Hd4 = uint(p.H) >> 2;
    const uint src_row_d8 = m * (Hd8 * 2u);
    const uint col_d8 = g * 32u + tid;

    const uvec4 gv_raw = bottom_data[src_row_d8 + col_d8];
    const uvec4 uv_raw = bottom_data[src_row_d8 + Hd8 + col_d8];

    vec4 g0 = vec4(uintBitsToFloat(gv_raw.x << 16), uintBitsToFloat(gv_raw.x & 0xFFFF0000u),
                   uintBitsToFloat(gv_raw.y << 16), uintBitsToFloat(gv_raw.y & 0xFFFF0000u));
    vec4 g1 = vec4(uintBitsToFloat(gv_raw.z << 16), uintBitsToFloat(gv_raw.z & 0xFFFF0000u),
                   uintBitsToFloat(gv_raw.w << 16), uintBitsToFloat(gv_raw.w & 0xFFFF0000u));
    vec4 u0 = vec4(uintBitsToFloat(uv_raw.x << 16), uintBitsToFloat(uv_raw.x & 0xFFFF0000u),
                   uintBitsToFloat(uv_raw.y << 16), uintBitsToFloat(uv_raw.y & 0xFFFF0000u));
    vec4 u1 = vec4(uintBitsToFloat(uv_raw.z << 16), uintBitsToFloat(uv_raw.z & 0xFFFF0000u),
                   uintBitsToFloat(uv_raw.w << 16), uintBitsToFloat(uv_raw.w & 0xFFFF0000u));

    if (p.use_scale != 0)
    {
        const uint sd = col_d8 * 2u;
        g0 *= scale_data[sd + 0u];
        g1 *= scale_data[sd + 1u];
        u0 *= scale_data[Hd4 + sd + 0u];
        u1 *= scale_data[Hd4 + sd + 1u];
    }

    // SwiGLU + Stage 1 radix-4 Hadamard directly in registers!
    const vec4 a0 = (g0 / (vec4(1.0) + exp(-g0))) * u0;
    const vec4 a1 = (g1 / (vec4(1.0) + exp(-g1))) * u1;

    const float s0 = a0.x + a0.y + a0.z + a0.w;
    smem[tid * 8u + 0u] = s0 - 2.0 * a0.w;
    smem[tid * 8u + 1u] = s0 - 2.0 * a0.z;
    smem[tid * 8u + 2u] = s0 - 2.0 * a0.y;
    smem[tid * 8u + 3u] = s0 - 2.0 * a0.x;

    const float s1 = a1.x + a1.y + a1.z + a1.w;
    smem[tid * 8u + 4u] = s1 - 2.0 * a1.w;
    smem[tid * 8u + 5u] = s1 - 2.0 * a1.z;
    smem[tid * 8u + 6u] = s1 - 2.0 * a1.y;
    smem[tid * 8u + 7u] = s1 - 2.0 * a1.x;
    subgroupBarrier();

    // Stage 2 (stride 4)
    for (uint q = 0u; q < 2u; q++)
    {
        const uint b = tid * 2u + q;
        const uint i0 = (b >> 2) * 16u + (b & 3u);
        const float a = smem[i0], b1 = smem[i0 + 4u], c = smem[i0 + 8u], d = smem[i0 + 12u];
        const float s = a + b1 + c + d;
        smem[i0] = s - 2.0 * d; smem[i0 + 4u] = s - 2.0 * c;
        smem[i0 + 8u] = s - 2.0 * b1; smem[i0 + 12u] = s - 2.0 * a;
    }
    subgroupBarrier();

    // Stage 3 (stride 16)
    for (uint q = 0u; q < 2u; q++)
    {
        const uint b = tid * 2u + q;
        const uint i0 = (b >> 4) * 64u + (b & 15u);
        const float a = smem[i0], b1 = smem[i0 + 16u], c = smem[i0 + 32u], d = smem[i0 + 48u];
        const float s = a + b1 + c + d;
        smem[i0] = s - 2.0 * d; smem[i0 + 16u] = s - 2.0 * c;
        smem[i0 + 32u] = s - 2.0 * b1; smem[i0 + 48u] = s - 2.0 * a;
    }
    subgroupBarrier();

    // Stage 4 (stride 64)
    for (uint q = 0u; q < 2u; q++)
    {
        const uint i0 = tid + q * 32u;
        const float a = smem[i0], b1 = smem[i0 + 64u], c = smem[i0 + 128u], d = smem[i0 + 192u];
        const float s = a + b1 + c + d;
        smem[i0]        = (s - 2.0 * d) * 0.0625;
        smem[i0 + 64u]  = (s - 2.0 * c) * 0.0625;
        smem[i0 + 128u] = (s - 2.0 * b1) * 0.0625;
        smem[i0 + 192u] = (s - 2.0 * a) * 0.0625;
    }
    subgroupBarrier();

    // Coalesced 16-byte uvec4 store!
    const uint base = tid * 8u;
    top_data[m * Hd8 + col_d8] = uvec4(
        f32x2_to_bf16x2(smem[base + 0u], smem[base + 1u]),
        f32x2_to_bf16x2(smem[base + 2u], smem[base + 3u]),
        f32x2_to_bf16x2(smem[base + 4u], smem[base + 5u]),
        f32x2_to_bf16x2(smem[base + 6u], smem[base + 7u])
    );
}
)glsl";

static const char k_swiglu_convrot_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require

layout(binding = 0) readonly buffer bottom_blob { sfp bottom_data[]; };
layout(binding = 1) readonly buffer scale_blob { float scale_data[]; };
layout(binding = 2) writeonly buffer top_blob { sfp top_data[]; };

layout(push_constant) uniform parameter
{
    int H;
    int M;
    int groups;
    int use_scale;
} p;

shared float smem[256];

// 1 warp (32 threads) per 256-elem group: ZERO workgroup barrier(), Stage 1 in registers!
void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..31
    const uint g = gl_WorkGroupID.x;
    const uint m = gl_WorkGroupID.y;
    if (g >= uint(p.groups) || m >= uint(p.M))
        return;

    const uint src_row = m * uint(p.H * 2);
    const uint g_off = g * 256u;

    for (uint q = 0u; q < 2u; q++)
    {
        const uint b = tid * 2u + q; // 0..63
        const uint c0 = g_off + b * 4u;
        float v0, v1, v2, v3;
        {
            const uint col = c0 + 0u;
            float gv = float(buffer_ld1(bottom_data, src_row + col));
            float uv = float(buffer_ld1(bottom_data, src_row + uint(p.H) + col));
            if (p.use_scale != 0) { gv *= scale_data[col]; uv *= scale_data[uint(p.H) + col]; }
            v0 = (gv / (1.0 + exp(-gv))) * uv;
        }
        {
            const uint col = c0 + 1u;
            float gv = float(buffer_ld1(bottom_data, src_row + col));
            float uv = float(buffer_ld1(bottom_data, src_row + uint(p.H) + col));
            if (p.use_scale != 0) { gv *= scale_data[col]; uv *= scale_data[uint(p.H) + col]; }
            v1 = (gv / (1.0 + exp(-gv))) * uv;
        }
        {
            const uint col = c0 + 2u;
            float gv = float(buffer_ld1(bottom_data, src_row + col));
            float uv = float(buffer_ld1(bottom_data, src_row + uint(p.H) + col));
            if (p.use_scale != 0) { gv *= scale_data[col]; uv *= scale_data[uint(p.H) + col]; }
            v2 = (gv / (1.0 + exp(-gv))) * uv;
        }
        {
            const uint col = c0 + 3u;
            float gv = float(buffer_ld1(bottom_data, src_row + col));
            float uv = float(buffer_ld1(bottom_data, src_row + uint(p.H) + col));
            if (p.use_scale != 0) { gv *= scale_data[col]; uv *= scale_data[uint(p.H) + col]; }
            v3 = (gv / (1.0 + exp(-gv))) * uv;
        }
        const float s = v0 + v1 + v2 + v3;
        smem[b * 4u + 0u] = s - 2.0 * v3;
        smem[b * 4u + 1u] = s - 2.0 * v2;
        smem[b * 4u + 2u] = s - 2.0 * v1;
        smem[b * 4u + 3u] = s - 2.0 * v0;
    }
    subgroupBarrier();

    for (uint q = 0u; q < 2u; q++)
    {
        const uint b = tid * 2u + q;
        const uint i0 = (b >> 2) * 16u + (b & 3u);
        const float a = smem[i0], b1 = smem[i0 + 4u], c = smem[i0 + 8u], d = smem[i0 + 12u];
        const float s = a + b1 + c + d;
        smem[i0] = s - 2.0 * d; smem[i0 + 4u] = s - 2.0 * c;
        smem[i0 + 8u] = s - 2.0 * b1; smem[i0 + 12u] = s - 2.0 * a;
    }
    subgroupBarrier();

    for (uint q = 0u; q < 2u; q++)
    {
        const uint b = tid * 2u + q;
        const uint i0 = (b >> 4) * 64u + (b & 15u);
        const float a = smem[i0], b1 = smem[i0 + 16u], c = smem[i0 + 32u], d = smem[i0 + 48u];
        const float s = a + b1 + c + d;
        smem[i0] = s - 2.0 * d; smem[i0 + 16u] = s - 2.0 * c;
        smem[i0 + 32u] = s - 2.0 * b1; smem[i0 + 48u] = s - 2.0 * a;
    }
    subgroupBarrier();

    const uint dst_row = m * uint(p.H) + g_off;
    for (uint q = 0u; q < 2u; q++)
    {
        const uint i0 = tid + q * 32u;
        const float a = smem[i0], b1 = smem[i0 + 64u], c = smem[i0 + 128u], d = smem[i0 + 192u];
        const float s = a + b1 + c + d;
        buffer_st1(top_data, dst_row + i0 + 0u,   (s - 2.0 * d) * 0.0625);
        buffer_st1(top_data, dst_row + i0 + 64u,  (s - 2.0 * c) * 0.0625);
        buffer_st1(top_data, dst_row + i0 + 128u, (s - 2.0 * b1) * 0.0625);
        buffer_st1(top_data, dst_row + i0 + 192u, (s - 2.0 * a) * 0.0625);
    }
}
)glsl";

int SwiGLUConvRotLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute) return 0;
    std::vector<uint32_t> spirv;
    int ret = opt.use_bf16_storage
        ? compile_spirv_cached("swiglu_convrot256_bf16_uvec4", k_swiglu_convrot_bf16_shader, opt, spirv)
        : compile_spirv_cached("swiglu_convrot256_w1", k_swiglu_convrot_shader, opt, spirv);
    if (ret != 0) return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_local_size_xyz(32, 1, 1);
    return pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int SwiGLUConvRotLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int SwiGLUConvRotLayer::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    if (use_scale_ && !scale_data_.empty())
    {
        ncnn::Option opt_f32 = opt;
        opt_f32.use_fp16_packed = opt_f32.use_fp16_storage = opt_f32.use_bf16_packed = opt_f32.use_bf16_storage = false;
        cmd.record_upload(scale_data_, scale_data_gpu_, opt_f32);
        if (opt.lightmode) scale_data_.release();
    }
    return 0;
}

int SwiGLUConvRotLayer::forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w != hidden_ * 2 || bottom_blob.elempack != 1) return -1;
    const int M = bottom_blob.h;
    const int groups = hidden_ / 256;
    top_blob.create(hidden_, M, bottom_blob.elemsize, 1, opt.blob_vkallocator);
    if (top_blob.empty()) return -100;

    std::vector<ncnn::VkMat> bindings(3);
    bindings[0] = bottom_blob;
    bindings[1] = use_scale_ ? scale_data_gpu_ : bottom_blob;
    bindings[2] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = hidden_;
    constants[1].i = M;
    constants[2].i = groups;
    constants[3].i = use_scale_;

    ncnn::VkMat dispatcher;
    dispatcher.w = groups * 32;
    dispatcher.h = M;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// FiboQKVPrepLayer: fused [ChannelScale(qkv)] + Split + Permute + QK-RMSNorm + RoPE
// ============================================================================

FiboQKVPrepLayer::FiboQKVPrepLayer()
    : num_heads_(28)
    , head_dim_(128)
    , eps_(1e-5f)
    , use_scale_(0)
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

int FiboQKVPrepLayer::load_param(const ncnn::ParamDict& pd)
{
    num_heads_ = pd.get(0, 28);
    head_dim_ = pd.get(1, 128);
    eps_ = pd.get(2, 1e-5f);
    use_scale_ = pd.get(3, 0);
    if (num_heads_ <= 0 || head_dim_ != 128) return -1;
    return 0;
}

int FiboQKVPrepLayer::load_model(const ncnn::ModelBin& mb)
{
    q_norm_ = mb.load(head_dim_, 1);
    k_norm_ = mb.load(head_dim_, 1);
    if (q_norm_.empty() || k_norm_.empty()) return -100;
    if (use_scale_)
    {
        qkv_scale_ = mb.load(3 * num_heads_ * head_dim_, 1);
        if (qkv_scale_.empty()) return -100;
    }
    return 0;
}

int FiboQKVPrepLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 3) return -1;
    const ncnn::Mat& qkv = bottom_blobs[0];
    const ncnn::Mat& cos_m = bottom_blobs[1];
    const ncnn::Mat& sin_m = bottom_blobs[2];
    const int D = num_heads_ * head_dim_;
    const int S = qkv.h;
    if (qkv.dims != 2 || qkv.w != 3 * D) return -1;

    top_blobs[0].create(head_dim_, S, num_heads_, 4u, 1, opt.blob_allocator);
    top_blobs[1].create(head_dim_, S, num_heads_, 4u, 1, opt.blob_allocator);
    top_blobs[2].create(head_dim_, S, num_heads_, 4u, 1, opt.blob_allocator);
    if (top_blobs[0].empty() || top_blobs[1].empty() || top_blobs[2].empty()) return -100;

    const float* qw = q_norm_;
    const float* kw = k_norm_;
    const float* sc = use_scale_ ? (const float*)qkv_scale_ : nullptr;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int h = 0; h < num_heads_; h++)
    {
        ncnn::Mat Q = top_blobs[0].channel(h);
        ncnn::Mat K = top_blobs[1].channel(h);
        ncnn::Mat V = top_blobs[2].channel(h);
        const int h_off = h * head_dim_;

        for (int s = 0; s < S; s++)
        {
            const float* src = qkv.row(s);
            const float* cp = cos_m.row(s);
            const float* sp = sin_m.row(s);
            float* qo = Q.row(s);
            float* ko = K.row(s);
            float* vo = V.row(s);

            float qtmp[128], ktmp[128];
            float qsq = 0.f, ksq = 0.f;
            for (int d = 0; d < 128; d++)
            {
                float qv = src[h_off + d] * (sc ? sc[h_off + d] : 1.f);
                float kv = src[D + h_off + d] * (sc ? sc[D + h_off + d] : 1.f);
                float vv = src[2 * D + h_off + d] * (sc ? sc[2 * D + h_off + d] : 1.f);
                qtmp[d] = qv; ktmp[d] = kv; vo[d] = vv;
                qsq += qv * qv; ksq += kv * kv;
            }
            float qinv = 1.f / std::sqrt(qsq / 128.f + eps_);
            float kinv = 1.f / std::sqrt(ksq / 128.f + eps_);
            for (int p = 0; p < 64; p++)
            {
                float c = cp[p], sn = sp[p];
                float q0 = qtmp[2 * p] * qinv * qw[2 * p];
                float q1 = qtmp[2 * p + 1] * qinv * qw[2 * p + 1];
                qo[2 * p] = q0 * c - q1 * sn;
                qo[2 * p + 1] = q0 * sn + q1 * c;

                float k0 = ktmp[2 * p] * kinv * kw[2 * p];
                float k1 = ktmp[2 * p + 1] * kinv * kw[2 * p + 1];
                ko[2 * p] = k0 * c - k1 * sn;
                ko[2 * p + 1] = k0 * sn + k1 * c;
            }
        }
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_qkv_prep_bf16_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

// Vectorized BF16 uvec2 (4 bf16 = 8 bytes) fast path:
// 1 warp (32 threads) per (s, h) = 256-byte coalesced LDG.64/STG.64, ZERO smem, ZERO barrier()!
layout(binding = 0) readonly buffer qkv_blob { uvec2 qkv_data[]; };
layout(binding = 1) readonly buffer cos_blob { uint cos_data[]; };
layout(binding = 2) readonly buffer sin_blob { uint sin_data[]; };
layout(binding = 3) readonly buffer qn_blob { vec4 qn_data[]; };
layout(binding = 4) readonly buffer kn_blob { vec4 kn_data[]; };
layout(binding = 5) readonly buffer sc_blob { vec4 sc_data[]; };
layout(binding = 6) writeonly buffer Q_blob { uvec2 Q_data[]; };
layout(binding = 7) writeonly buffer K_blob { uvec2 K_data[]; };
layout(binding = 8) writeonly buffer V_blob { uvec2 V_data[]; };

layout(push_constant) uniform parameter
{
    int S;
    int num_heads;
    int D;
    int out_cstep;
    float eps;
    int use_scale;
} p;

vec4 unpack_bf16x4(uvec2 v)
{
    return vec4(uintBitsToFloat(v.x << 16), uintBitsToFloat(v.x & 0xFFFF0000u),
                uintBitsToFloat(v.y << 16), uintBitsToFloat(v.y & 0xFFFF0000u));
}

uint f32_to_bf16_u16(float x)
{
    uint u = floatBitsToUint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

uvec2 pack_bf16x4(vec4 v)
{
    return uvec2(f32_to_bf16_u16(v.x) | (f32_to_bf16_u16(v.y) << 16),
                 f32_to_bf16_u16(v.z) | (f32_to_bf16_u16(v.w) << 16));
}

void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..31 (4 elems = 1 uvec2 = 2 RoPE pairs)
    const uint s = gl_WorkGroupID.x;
    const uint h = gl_WorkGroupID.y;
    if (s >= uint(p.S) || h >= uint(p.num_heads))
        return;

    const uint Dd4 = uint(p.D) >> 2;
    const uint h_off_d4 = h * 32u + tid;
    const uint row_base_d4 = s * (Dd4 * 3u);

    vec4 qv = unpack_bf16x4(qkv_data[row_base_d4 + h_off_d4]);
    vec4 kv = unpack_bf16x4(qkv_data[row_base_d4 + Dd4 + h_off_d4]);
    vec4 vv = unpack_bf16x4(qkv_data[row_base_d4 + Dd4 * 2u + h_off_d4]);

    if (p.use_scale != 0)
    {
        qv *= sc_data[h_off_d4];
        kv *= sc_data[Dd4 + h_off_d4];
        vv *= sc_data[Dd4 * 2u + h_off_d4];
    }

    const uint dst_idx = h * (uint(p.out_cstep) >> 2) + s * 32u + tid;
    V_data[dst_idx] = pack_bf16x4(vv);

    const float qinv = inversesqrt(subgroupAdd(dot(qv, qv)) * (1.0 / 128.0) + p.eps);
    const float kinv = inversesqrt(subgroupAdd(dot(kv, kv)) * (1.0 / 128.0) + p.eps);

    qv *= qinv * qn_data[tid];
    kv *= kinv * kn_data[tid];

    const uint cs_idx = s * 32u + tid;
    const uint cw = cos_data[cs_idx];
    const uint sw = sin_data[cs_idx];
    const float c0 = uintBitsToFloat(cw << 16);
    const float c1 = uintBitsToFloat(cw & 0xFFFF0000u);
    const float s0 = uintBitsToFloat(sw << 16);
    const float s1 = uintBitsToFloat(sw & 0xFFFF0000u);

    Q_data[dst_idx] = pack_bf16x4(vec4(qv.x * c0 - qv.y * s0, qv.x * s0 + qv.y * c0,
                                       qv.z * c1 - qv.w * s1, qv.z * s1 + qv.w * c1));
    K_data[dst_idx] = pack_bf16x4(vec4(kv.x * c0 - kv.y * s0, kv.x * s0 + kv.y * c0,
                                       kv.z * c1 - kv.w * s1, kv.z * s1 + kv.w * c1));
}
)glsl";

static const char k_fibo_qkv_prep_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(binding = 0) readonly buffer qkv_blob { sfp qkv_data[]; };
layout(binding = 1) readonly buffer cos_blob { sfp cos_data[]; };
layout(binding = 2) readonly buffer sin_blob { sfp sin_data[]; };
layout(binding = 3) readonly buffer qn_blob { float qn_data[]; };
layout(binding = 4) readonly buffer kn_blob { float kn_data[]; };
layout(binding = 5) readonly buffer sc_blob { float sc_data[]; };
layout(binding = 6) writeonly buffer Q_blob { sfp Q_data[]; };
layout(binding = 7) writeonly buffer K_blob { sfp K_data[]; };
layout(binding = 8) writeonly buffer V_blob { sfp V_data[]; };

layout(push_constant) uniform parameter
{
    int S;
    int num_heads;
    int D;
    int out_cstep;
    float eps;
    int use_scale;
} p;

// 1 warp (32 threads) per (s, h): each lane handles 4 elems (2 RoPE pairs), ZERO shared mem, ZERO barrier()!
void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..31
    const uint s = gl_WorkGroupID.x;
    const uint h = gl_WorkGroupID.y;
    if (s >= uint(p.S) || h >= uint(p.num_heads))
        return;

    const uint d = tid * 4u;
    const uint h_off = h * 128u;
    const uint row_base = s * uint(p.D * 3);
    const uint q_off = row_base + h_off + d;
    const uint k_off = q_off + uint(p.D);
    const uint v_off = k_off + uint(p.D);

    vec4 qv = vec4(float(buffer_ld1(qkv_data, q_off + 0u)), float(buffer_ld1(qkv_data, q_off + 1u)),
                   float(buffer_ld1(qkv_data, q_off + 2u)), float(buffer_ld1(qkv_data, q_off + 3u)));
    vec4 kv = vec4(float(buffer_ld1(qkv_data, k_off + 0u)), float(buffer_ld1(qkv_data, k_off + 1u)),
                   float(buffer_ld1(qkv_data, k_off + 2u)), float(buffer_ld1(qkv_data, k_off + 3u)));
    vec4 vv = vec4(float(buffer_ld1(qkv_data, v_off + 0u)), float(buffer_ld1(qkv_data, v_off + 1u)),
                   float(buffer_ld1(qkv_data, v_off + 2u)), float(buffer_ld1(qkv_data, v_off + 3u)));

    if (p.use_scale != 0)
    {
        const uint sd_q = h_off + d;
        const uint sd_k = uint(p.D) + sd_q;
        const uint sd_v = uint(p.D * 2) + sd_q;
        qv *= vec4(sc_data[sd_q], sc_data[sd_q + 1u], sc_data[sd_q + 2u], sc_data[sd_q + 3u]);
        kv *= vec4(sc_data[sd_k], sc_data[sd_k + 1u], sc_data[sd_k + 2u], sc_data[sd_k + 3u]);
        vv *= vec4(sc_data[sd_v], sc_data[sd_v + 1u], sc_data[sd_v + 2u], sc_data[sd_v + 3u]);
    }

    const uint dst_base = h * uint(p.out_cstep) + s * 128u + d;
    buffer_st1(V_data, dst_base + 0u, vv.x);
    buffer_st1(V_data, dst_base + 1u, vv.y);
    buffer_st1(V_data, dst_base + 2u, vv.z);
    buffer_st1(V_data, dst_base + 3u, vv.w);

    const float qinv = inversesqrt(subgroupAdd(dot(qv, qv)) * (1.0 / 128.0) + p.eps);
    const float kinv = inversesqrt(subgroupAdd(dot(kv, kv)) * (1.0 / 128.0) + p.eps);

    qv *= qinv * vec4(qn_data[d], qn_data[d + 1u], qn_data[d + 2u], qn_data[d + 3u]);
    kv *= kinv * vec4(kn_data[d], kn_data[d + 1u], kn_data[d + 2u], kn_data[d + 3u]);

    const uint cs_off = s * 64u + tid * 2u;
    const float c0 = float(buffer_ld1(cos_data, cs_off + 0u));
    const float c1 = float(buffer_ld1(cos_data, cs_off + 1u));
    const float s0 = float(buffer_ld1(sin_data, cs_off + 0u));
    const float s1 = float(buffer_ld1(sin_data, cs_off + 1u));

    buffer_st1(Q_data, dst_base + 0u, qv.x * c0 - qv.y * s0);
    buffer_st1(Q_data, dst_base + 1u, qv.x * s0 + qv.y * c0);
    buffer_st1(Q_data, dst_base + 2u, qv.z * c1 - qv.w * s1);
    buffer_st1(Q_data, dst_base + 3u, qv.z * s1 + qv.w * c1);

    buffer_st1(K_data, dst_base + 0u, kv.x * c0 - kv.y * s0);
    buffer_st1(K_data, dst_base + 1u, kv.x * s0 + kv.y * c0);
    buffer_st1(K_data, dst_base + 2u, kv.z * c1 - kv.w * s1);
    buffer_st1(K_data, dst_base + 3u, kv.z * s1 + kv.w * c1);
}
)glsl";

int FiboQKVPrepLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute) return 0;
    std::vector<uint32_t> spirv;
    int ret = opt.use_bf16_storage
        ? compile_spirv_cached("fibo_qkv_prep_bf16_uvec2", k_fibo_qkv_prep_bf16_shader, opt, spirv)
        : compile_spirv_cached("fibo_qkv_prep_sg", k_fibo_qkv_prep_shader, opt, spirv);
    if (ret != 0) return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_local_size_xyz(32, 1, 1);
    return pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int FiboQKVPrepLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int FiboQKVPrepLayer::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    ncnn::Option opt_f32 = opt;
    opt_f32.use_fp16_packed = opt_f32.use_fp16_storage = opt_f32.use_bf16_packed = opt_f32.use_bf16_storage = false;
    cmd.record_upload(q_norm_, q_norm_gpu_, opt_f32);
    cmd.record_upload(k_norm_, k_norm_gpu_, opt_f32);
    if (use_scale_ && !qkv_scale_.empty())
        cmd.record_upload(qkv_scale_, qkv_scale_gpu_, opt_f32);
    if (opt.lightmode)
    {
        q_norm_.release();
        k_norm_.release();
        qkv_scale_.release();
    }
    return 0;
}

int FiboQKVPrepLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 3) return -1;
    const ncnn::VkMat& qkv = bottom_blobs[0];
    const ncnn::VkMat& cos_m = bottom_blobs[1];
    const ncnn::VkMat& sin_m = bottom_blobs[2];
    const int D = num_heads_ * head_dim_;
    const int S = qkv.h;
    if (qkv.dims != 2 || qkv.w != 3 * D || qkv.elempack != 1) return -1;

    top_blobs[0].create(head_dim_, S, num_heads_, qkv.elemsize, 1, opt.blob_vkallocator);
    top_blobs[1].create(head_dim_, S, num_heads_, qkv.elemsize, 1, opt.blob_vkallocator);
    top_blobs[2].create(head_dim_, S, num_heads_, qkv.elemsize, 1, opt.blob_vkallocator);
    if (top_blobs[0].empty() || top_blobs[1].empty() || top_blobs[2].empty()) return -100;

    std::vector<ncnn::VkMat> bindings(9);
    bindings[0] = qkv;
    bindings[1] = cos_m;
    bindings[2] = sin_m;
    bindings[3] = q_norm_gpu_;
    bindings[4] = k_norm_gpu_;
    bindings[5] = use_scale_ ? qkv_scale_gpu_ : q_norm_gpu_;
    bindings[6] = top_blobs[0];
    bindings[7] = top_blobs[1];
    bindings[8] = top_blobs[2];

    std::vector<ncnn::vk_constant_type> constants(6);
    constants[0].i = S;
    constants[1].i = num_heads_;
    constants[2].i = D;
    constants[3].i = (int)top_blobs[0].cstep;
    constants[4].f = eps_;
    constants[5].i = use_scale_;

    ncnn::VkMat dispatcher;
    dispatcher.w = S * 32;
    dispatcher.h = num_heads_;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// FiboNormModRotLayer: fused RMSNorm + FiboModulate + optional ConvRot256
// ============================================================================

FiboNormModRotLayer::FiboNormModRotLayer()
    : dim_(0)
    , eps_(1e-5f)
    , do_rot_(0)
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

int FiboNormModRotLayer::load_param(const ncnn::ParamDict& pd)
{
    dim_ = pd.get(0, 0);
    eps_ = pd.get(1, 1e-5f);
    do_rot_ = pd.get(2, 0);
    if (dim_ <= 0 || (do_rot_ && (dim_ % 256) != 0)) return -1;
    return 0;
}

int FiboNormModRotLayer::load_model(const ncnn::ModelBin& mb)
{
    norm_w_ = mb.load(dim_, 1);
    return norm_w_.empty() ? -100 : 0;
}

int FiboNormModRotLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 2) return -1;
    const ncnn::Mat& x = bottom_blobs[0];
    const ncnn::Mat& scale = bottom_blobs[1];
    if (x.dims != 2 || x.w != dim_ || scale.w != dim_) return -1;
    const int S = x.h;
    const int scale_rows = scale.dims == 2 ? scale.h : 1;
    int noisy_start = 0, noisy_end = S;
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

    ncnn::Mat& top = top_blobs[0];
    top.create(dim_, S, 4u, 1, opt.blob_allocator);
    if (top.empty()) return -100;
    const float* nw = norm_w_;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < S; row++)
    {
        const float* src = x.row(row);
        float sq = 0.f;
        for (int c = 0; c < dim_; c++) sq += src[c] * src[c];
        const float inv = 1.f / std::sqrt(sq / (float)dim_ + eps_);
        const int sr = (scale_rows >= 2 && row >= noisy_start && row < noisy_end) ? 1 : 0;
        const float* sc = scale_rows >= 2 ? scale.row(sr) : (const float*)scale.data;
        float* dst = top.row(row);
        for (int c = 0; c < dim_; c++)
            dst[c] = (src[c] * inv * nw[c]) * (1.f + sc[c]);
        if (do_rot_)
            convrot256_cpu_inplace(dst, dim_ / 256);
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_norm_mod_rot_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout(binding = 1) readonly buffer s_blob { sfp s_data[]; };
layout(binding = 2) readonly buffer split_blob { sfp split_data[]; };
layout(binding = 3) readonly buffer nw_blob { float nw_data[]; };
layout(binding = 4) writeonly buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int D;
    int S;
    int scale_rows;
    int split_w;
    int do_rot;
    float eps;
} p;

shared float smem[256];

void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..63
    const uint row = gl_WorkGroupID.x;
    if (row >= uint(p.S))
        return;

    const uint row_base = row * uint(p.D);
    float sq = 0.0;
    for (uint c = tid; c < uint(p.D); c += 64u)
    {
        const float v = float(buffer_ld1(x_data, row_base + c));
        sq += v * v;
    }
    smem[tid] = sq;
    barrier();
    for (uint stride = 32u; stride > 0u; stride >>= 1)
    {
        if (tid < stride) smem[tid] += smem[tid + stride];
        barrier();
    }
    const float inv_rms = inversesqrt(smem[0] / float(p.D) + p.eps);

    int sr = 0;
    if (p.scale_rows >= 2 && p.split_w >= 2)
    {
        int ns, ne;
        if (p.split_w >= 4)
        {
            ns = int(round(float(buffer_ld1(split_data, 0)))) * 256 + int(round(float(buffer_ld1(split_data, 1))));
            ne = int(round(float(buffer_ld1(split_data, 2)))) * 256 + int(round(float(buffer_ld1(split_data, 3))));
        }
        else
        {
            ns = int(round(float(buffer_ld1(split_data, 0))));
            ne = int(round(float(buffer_ld1(split_data, 1))));
        }
        if (int(row) >= ns && int(row) < ne) sr = 1;
    }
    const uint s_base = uint(sr) * uint(p.D);

    if (p.do_rot == 0)
    {
        for (uint c = tid; c < uint(p.D); c += 64u)
        {
            const float xv = float(buffer_ld1(x_data, row_base + c));
            const float sc = float(buffer_ld1(s_data, s_base + c));
            buffer_st1(out_data, row_base + c, (xv * inv_rms * nw_data[c]) * (1.0 + sc));
        }
        return;
    }

    const uint groups = uint(p.D) / 256u;
    for (uint g = 0u; g < groups; g++)
    {
        const uint col_base = g * 256u + tid * 4u;
        for (uint r = 0u; r < 4u; r++)
        {
            const uint col = col_base + r;
            const float xv = float(buffer_ld1(x_data, row_base + col));
            const float sc = float(buffer_ld1(s_data, s_base + col));
            smem[tid * 4u + r] = (xv * inv_rms * nw_data[col]) * (1.0 + sc);
        }
        barrier();

        {
            const uint i0 = tid * 4u;
            const float a = smem[i0], b = smem[i0 + 1u], c = smem[i0 + 2u], d = smem[i0 + 3u];
            const float s = a + b + c + d;
            smem[i0] = s - 2.0 * d; smem[i0 + 1u] = s - 2.0 * c;
            smem[i0 + 2u] = s - 2.0 * b; smem[i0 + 3u] = s - 2.0 * a;
        }
        barrier();
        {
            const uint i0 = (tid >> 2) * 16u + (tid & 3u);
            const float a = smem[i0], b = smem[i0 + 4u], c = smem[i0 + 8u], d = smem[i0 + 12u];
            const float s = a + b + c + d;
            smem[i0] = s - 2.0 * d; smem[i0 + 4u] = s - 2.0 * c;
            smem[i0 + 8u] = s - 2.0 * b; smem[i0 + 12u] = s - 2.0 * a;
        }
        barrier();
        {
            const uint i0 = (tid >> 4) * 64u + (tid & 15u);
            const float a = smem[i0], b = smem[i0 + 16u], c = smem[i0 + 32u], d = smem[i0 + 48u];
            const float s = a + b + c + d;
            smem[i0] = s - 2.0 * d; smem[i0 + 16u] = s - 2.0 * c;
            smem[i0 + 32u] = s - 2.0 * b; smem[i0 + 48u] = s - 2.0 * a;
        }
        barrier();
        {
            const uint i0 = tid;
            const float a = smem[i0], b = smem[i0 + 64u], c = smem[i0 + 128u], d = smem[i0 + 192u];
            const float s = a + b + c + d;
            smem[i0] = (s - 2.0 * d) * 0.0625; smem[i0 + 64u] = (s - 2.0 * c) * 0.0625;
            smem[i0 + 128u] = (s - 2.0 * b) * 0.0625; smem[i0 + 192u] = (s - 2.0 * a) * 0.0625;
        }
        barrier();

        buffer_st1(out_data, row_base + col_base + 0u, smem[tid * 4u + 0u]);
        buffer_st1(out_data, row_base + col_base + 1u, smem[tid * 4u + 1u]);
        buffer_st1(out_data, row_base + col_base + 2u, smem[tid * 4u + 2u]);
        buffer_st1(out_data, row_base + col_base + 3u, smem[tid * 4u + 3u]);
        barrier();
    }
}
)glsl";

int FiboNormModRotLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute) return 0;
    std::vector<uint32_t> spirv;
    int ret = compile_spirv_cached("fibo_norm_mod_rot", k_fibo_norm_mod_rot_shader, opt, spirv);
    if (ret != 0) return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_local_size_xyz(64, 1, 1);
    return pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int FiboNormModRotLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int FiboNormModRotLayer::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    ncnn::Option opt_f32 = opt;
    opt_f32.use_fp16_packed = opt_f32.use_fp16_storage = opt_f32.use_bf16_packed = opt_f32.use_bf16_storage = false;
    cmd.record_upload(norm_w_, norm_w_gpu_, opt_f32);
    if (opt.lightmode) norm_w_.release();
    return 0;
}

int FiboNormModRotLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 2) return -1;
    const ncnn::VkMat& x = bottom_blobs[0];
    const ncnn::VkMat& scale = bottom_blobs[1];
    if (x.dims != 2 || x.w != dim_ || scale.w != dim_ || x.elempack != 1 || scale.elempack != 1) return -1;

    ncnn::VkMat& top = top_blobs[0];
    top.create(dim_, x.h, x.elemsize, 1, opt.blob_vkallocator);
    if (top.empty()) return -100;

    const bool has_split = bottom_blobs.size() >= 3;
    std::vector<ncnn::VkMat> bindings(5);
    bindings[0] = x;
    bindings[1] = scale;
    bindings[2] = has_split ? bottom_blobs[2] : scale;
    bindings[3] = norm_w_gpu_;
    bindings[4] = top;

    std::vector<ncnn::vk_constant_type> constants(6);
    constants[0].i = dim_;
    constants[1].i = x.h;
    constants[2].i = scale.dims == 2 ? scale.h : 1;
    constants[3].i = has_split ? bottom_blobs[2].w : 0;
    constants[4].i = do_rot_;
    constants[5].f = eps_;

    ncnn::VkMat dispatcher;
    dispatcher.w = x.h * 64;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// FiboNormGateResLayer: fused [ChannelScale(y)] + RMSNorm(y) + FiboGateRes(x, y)
// ============================================================================

FiboNormGateResLayer::FiboNormGateResLayer()
    : dim_(0)
    , eps_(1e-5f)
    , use_scale_(0)
    , use_fixed_gate_(0)
    , fixed_gate_(0.f)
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

int FiboNormGateResLayer::load_param(const ncnn::ParamDict& pd)
{
    dim_ = pd.get(0, 0);
    eps_ = pd.get(1, 1e-5f);
    use_scale_ = pd.get(2, 0);
    use_fixed_gate_ = pd.get(3, 0);
    fixed_gate_ = pd.get(4, 0.f);
    return dim_ > 0 ? 0 : -1;
}

int FiboNormGateResLayer::load_model(const ncnn::ModelBin& mb)
{
    norm_w_ = mb.load(dim_, 1);
    if (norm_w_.empty()) return -100;
    if (use_scale_)
    {
        in_scale_ = mb.load(dim_, 1);
        if (in_scale_.empty()) return -100;
    }
    return 0;
}

int FiboNormGateResLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < (use_fixed_gate_ ? 2u : 3u)) return -1;
    const ncnn::Mat& x = bottom_blobs[0];
    const ncnn::Mat& y = bottom_blobs[1];
    if (x.dims != 2 || y.dims != 2 || x.w != dim_ || y.w != dim_ || x.h != y.h) return -1;
    const int S = x.h;

    ncnn::Mat& top = top_blobs[0];
    top.create(dim_, S, 4u, 1, opt.blob_allocator);
    if (top.empty()) return -100;

    const float* nw = norm_w_;
    const float* sc = use_scale_ ? (const float*)in_scale_ : nullptr;
    const float fg = std::tanh(fixed_gate_);
    const int gate_rows = (!use_fixed_gate_ && bottom_blobs[2].dims == 2) ? bottom_blobs[2].h : 1;
    int noisy_start = 0, noisy_end = S;
    if (!use_fixed_gate_ && bottom_blobs.size() >= 4)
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

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int row = 0; row < S; row++)
    {
        const float* xp = x.row(row);
        const float* yp = y.row(row);
        float* dst = top.row(row);

        float sq = 0.f;
        for (int c = 0; c < dim_; c++)
        {
            float yv = sc ? (yp[c] * sc[c]) : yp[c];
            sq += yv * yv;
        }
        const float inv = 1.f / std::sqrt(sq / (float)dim_ + eps_);
        if (use_fixed_gate_)
        {
            for (int c = 0; c < dim_; c++)
            {
                float yv = (sc ? (yp[c] * sc[c]) : yp[c]) * inv * nw[c];
                dst[c] = xp[c] + fg * yv;
            }
        }
        else
        {
            const int gr = (gate_rows >= 2 && row >= noisy_start && row < noisy_end) ? 1 : 0;
            const float* gp = gate_rows >= 2 ? bottom_blobs[2].row(gr) : (const float*)bottom_blobs[2].data;
            for (int c = 0; c < dim_; c++)
            {
                float yv = (sc ? (yp[c] * sc[c]) : yp[c]) * inv * nw[c];
                dst[c] = xp[c] + std::tanh(gp[c]) * yv;
            }
        }
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_norm_gateres_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout(binding = 1) readonly buffer y_blob { sfp y_data[]; };
layout(binding = 2) readonly buffer g_blob { sfp g_data[]; };
layout(binding = 3) readonly buffer split_blob { sfp split_data[]; };
layout(binding = 4) readonly buffer nw_blob { float nw_data[]; };
layout(binding = 5) readonly buffer sc_blob { float sc_data[]; };
layout(binding = 6) writeonly buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int D;
    int S;
    int gate_rows;
    int split_w;
    int use_scale;
    int use_fixed_gate;
    float fixed_tanh_gate;
    float eps;
} p;

shared float smem[64];

void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..63
    const uint row = gl_WorkGroupID.x;
    if (row >= uint(p.S))
        return;

    const uint row_base = row * uint(p.D);
    float sq = 0.0;
    for (uint c = tid; c < uint(p.D); c += 64u)
    {
        float yv = float(buffer_ld1(y_data, row_base + c));
        if (p.use_scale != 0) yv *= sc_data[c];
        sq += yv * yv;
    }
    smem[tid] = sq;
    barrier();
    for (uint stride = 32u; stride > 0u; stride >>= 1)
    {
        if (tid < stride) smem[tid] += smem[tid + stride];
        barrier();
    }
    const float inv_rms = inversesqrt(smem[0] / float(p.D) + p.eps);

    int gr = 0;
    if (p.use_fixed_gate == 0 && p.gate_rows >= 2 && p.split_w >= 2)
    {
        int ns, ne;
        if (p.split_w >= 4)
        {
            ns = int(round(float(buffer_ld1(split_data, 0)))) * 256 + int(round(float(buffer_ld1(split_data, 1))));
            ne = int(round(float(buffer_ld1(split_data, 2)))) * 256 + int(round(float(buffer_ld1(split_data, 3))));
        }
        else
        {
            ns = int(round(float(buffer_ld1(split_data, 0))));
            ne = int(round(float(buffer_ld1(split_data, 1))));
        }
        if (int(row) >= ns && int(row) < ne) gr = 1;
    }
    const uint g_base = uint(gr) * uint(p.D);

    for (uint c = tid; c < uint(p.D); c += 64u)
    {
        float yv = float(buffer_ld1(y_data, row_base + c));
        if (p.use_scale != 0) yv *= sc_data[c];
        yv = yv * inv_rms * nw_data[c];
        const float g = (p.use_fixed_gate != 0) ? p.fixed_tanh_gate : tanh(float(buffer_ld1(g_data, g_base + c)));
        const float xv = float(buffer_ld1(x_data, row_base + c));
        buffer_st1(out_data, row_base + c, xv + g * yv);
    }
}
)glsl";

int FiboNormGateResLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute) return 0;
    std::vector<uint32_t> spirv;
    int ret = compile_spirv_cached("fibo_norm_gateres", k_fibo_norm_gateres_shader, opt, spirv);
    if (ret != 0) return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_local_size_xyz(64, 1, 1);
    return pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int FiboNormGateResLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int FiboNormGateResLayer::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    ncnn::Option opt_f32 = opt;
    opt_f32.use_fp16_packed = opt_f32.use_fp16_storage = opt_f32.use_bf16_packed = opt_f32.use_bf16_storage = false;
    cmd.record_upload(norm_w_, norm_w_gpu_, opt_f32);
    if (use_scale_ && !in_scale_.empty())
        cmd.record_upload(in_scale_, in_scale_gpu_, opt_f32);
    if (opt.lightmode)
    {
        norm_w_.release();
        in_scale_.release();
    }
    return 0;
}

int FiboNormGateResLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < (use_fixed_gate_ ? 2u : 3u)) return -1;
    const ncnn::VkMat& x = bottom_blobs[0];
    const ncnn::VkMat& y = bottom_blobs[1];
    if (x.dims != 2 || y.dims != 2 || x.w != dim_ || y.w != dim_ || x.h != y.h || x.elempack != 1 || y.elempack != 1) return -1;

    ncnn::VkMat& top = top_blobs[0];
    top.create(dim_, x.h, x.elemsize, 1, opt.blob_vkallocator);
    if (top.empty()) return -100;

    const bool has_gate = !use_fixed_gate_;
    const bool has_split = has_gate && bottom_blobs.size() >= 4;

    std::vector<ncnn::VkMat> bindings(7);
    bindings[0] = x;
    bindings[1] = y;
    bindings[2] = has_gate ? bottom_blobs[2] : x;
    bindings[3] = has_split ? bottom_blobs[3] : x;
    bindings[4] = norm_w_gpu_;
    bindings[5] = use_scale_ ? in_scale_gpu_ : norm_w_gpu_;
    bindings[6] = top;

    std::vector<ncnn::vk_constant_type> constants(8);
    constants[0].i = dim_;
    constants[1].i = x.h;
    constants[2].i = has_gate ? (bottom_blobs[2].dims == 2 ? bottom_blobs[2].h : 1) : 1;
    constants[3].i = has_split ? bottom_blobs[3].w : 0;
    constants[4].i = use_scale_;
    constants[5].i = use_fixed_gate_;
    constants[6].f = std::tanh(fixed_gate_);
    constants[7].f = eps_;

    ncnn::VkMat dispatcher;
    dispatcher.w = x.h * 64;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

// ============================================================================
// FiboSliceTailLayer: slice trailing n_ref rows of 3D (D, S, H) -> (D, n_ref, H)
// ============================================================================

FiboSliceTailLayer::FiboSliceTailLayer()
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

int FiboSliceTailLayer::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 2) return -1;
    const ncnn::Mat& x = bottom_blobs[0];
    const int n_ref = bottom_blobs[1].dims == 1 ? bottom_blobs[1].w : bottom_blobs[1].h;
    if (x.dims != 3 || n_ref <= 0 || n_ref > x.h) return -1;

    ncnn::Mat& top = top_blobs[0];
    top.create(x.w, n_ref, x.c, x.elemsize, 1, opt.blob_allocator);
    if (top.empty()) return -100;

    const int start_row = x.h - n_ref;
    const size_t row_bytes = (size_t)x.w * x.elemsize;
    for (int h = 0; h < x.c; h++)
    {
        std::memcpy(top.channel(h).row(0), x.channel(h).row(start_row), (size_t)n_ref * row_bytes);
    }
    return 0;
}

#if NCNN_VULKAN
static const char k_fibo_slice_tail_bf16_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer in_blob { uvec4 in_data[]; };
layout(binding = 1) writeonly buffer out_blob { uvec4 out_data[]; };

layout(push_constant) uniform parameter
{
    int wd8;
    int start_row;
    int n_ref;
    int heads;
    int in_cstep_d8;
    int out_cstep_d8;
} p;

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint gy = gl_GlobalInvocationID.y;
    const uint gz = gl_GlobalInvocationID.z;
    if (gx >= uint(p.wd8) || gy >= uint(p.n_ref) || gz >= uint(p.heads))
        return;

    const uint src_i = gz * uint(p.in_cstep_d8) + (uint(p.start_row) + gy) * uint(p.wd8) + gx;
    const uint dst_i = gz * uint(p.out_cstep_d8) + gy * uint(p.wd8) + gx;
    out_data[dst_i] = in_data[src_i];
}
)glsl";

static const char k_fibo_slice_tail_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer in_blob { sfp in_data[]; };
layout(binding = 1) writeonly buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int start_row;
    int n_ref;
    int heads;
    int in_cstep;
    int out_cstep;
} p;

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint gy = gl_GlobalInvocationID.y;
    const uint gz = gl_GlobalInvocationID.z;
    if (gx >= uint(p.w) || gy >= uint(p.n_ref) || gz >= uint(p.heads))
        return;

    const uint src_i = gz * uint(p.in_cstep) + (uint(p.start_row) + gy) * uint(p.w) + gx;
    const uint dst_i = gz * uint(p.out_cstep) + gy * uint(p.w) + gx;
    buffer_cp1(out_data, dst_i, in_data, src_i);
}
)glsl";

int FiboSliceTailLayer::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute) return 0;
    std::vector<uint32_t> spirv;
    int ret = opt.use_bf16_storage
        ? compile_spirv_cached("fibo_slice_tail_bf16", k_fibo_slice_tail_bf16_shader, opt, spirv)
        : compile_spirv_cached("fibo_slice_tail_sfp", k_fibo_slice_tail_shader, opt, spirv);
    if (ret != 0) return ret;
    pipeline_ = new ncnn::Pipeline(vkdev);
    pipeline_->set_local_size_xyz(16, 4, 1);
    return pipeline_->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int FiboSliceTailLayer::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    return 0;
}

int FiboSliceTailLayer::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (bottom_blobs.size() < 2) return -1;
    const ncnn::VkMat& x = bottom_blobs[0];
    const int n_ref = bottom_blobs[1].dims == 1 ? bottom_blobs[1].w : bottom_blobs[1].h;
    if (x.dims != 3 || x.elempack != 1 || n_ref <= 0 || n_ref > x.h) return -1;

    ncnn::VkMat& top = top_blobs[0];
    top.create(x.w, n_ref, x.c, x.elemsize, 1, opt.blob_vkallocator);
    if (top.empty()) return -100;

    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = x;
    bindings[1] = top;

    const bool bf16_vec = (x.elemsize == 2u && (x.w % 8 == 0));
    std::vector<ncnn::vk_constant_type> constants(6);
    constants[0].i = bf16_vec ? (x.w / 8) : x.w;
    constants[1].i = x.h - n_ref;
    constants[2].i = n_ref;
    constants[3].i = x.c;
    constants[4].i = bf16_vec ? (int)(x.cstep / 8) : (int)x.cstep;
    constants[5].i = bf16_vec ? (int)(top.cstep / 8) : (int)top.cstep;

    ncnn::VkMat dispatcher;
    dispatcher.w = bf16_vec ? (x.w / 8) : x.w;
    dispatcher.h = n_ref;
    dispatcher.c = x.c;
    cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
    return 0;
}
#endif

} // namespace fibo2
