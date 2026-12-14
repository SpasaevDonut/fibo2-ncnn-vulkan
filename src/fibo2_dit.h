#pragma once

#include "graph_builder.h"
#include "lora.h"
#include "qwen3vl.h"
#include "runtime.h"
#include "safetensors.h"

#include "mat.h"
#include "net.h"
#if NCNN_VULKAN
#include "pipelinecache.h"
#endif

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fibo2 {

// Precomputed per-prompt DiT conditioning (invariant across denoising steps!).
struct Fibo2DiTCond {
    int num_gist = 0;
    int text_len = 0;
    ncnn::Mat gist;                       // (w=3584, h=num_gist)
    std::array<ncnn::Mat, 5> cross_k;     // each (w=128, h=text_len, c=28) after norm_k
    std::array<ncnn::Mat, 5> cross_v;     // each (w=128, h=text_len, c=28)
};

// Compact per-head-vector symmetric INT8 storage for cached reference (K_ref, V_ref):
// cuts RefKVCache host RAM in half (~1.3 GB for 1024x1024, ~2.6 GB for 2x1024x1024)
// with >50 dB SNR relative to raw BF16 because K/V vectors are RMSNorm'd per head!
struct QuantizedKVMat {
    int w = 0;
    int h = 0;
    int c = 0;
    bool is_bf16 = true;
    std::vector<int8_t> q;     // c * h * w
    std::vector<float> scales; // c * h

    void clear() {
        w = h = c = 0;
        std::vector<int8_t>().swap(q);
        std::vector<float>().swap(scales);
    }
    bool empty() const { return q.empty(); }
};

// Reference-Image KV Cache (FluxKVCache / KV-Edit, arXiv:2502.17363):
// Step 0 captures post-norm, post-RoPE (K_ref, V_ref) for all clean reference tokens
// and stores them in compact per-head-row INT8; Steps 1..N-1 run only [gist, target]
// tokens while streaming/attending to cached (K_ref, V_ref) zero-copy!
struct Fibo2RefKVCache {
    int n_ref = 0;
    bool valid = false;
    std::array<QuantizedKVMat, 2> refiner_k;
    std::array<QuantizedKVMat, 2> refiner_v;
    std::array<QuantizedKVMat, 44> layer_k;
    std::array<QuantizedKVMat, 44> layer_v;

    void clear() {
        n_ref = 0;
        valid = false;
        for (auto& m : refiner_k) m.clear();
        for (auto& m : refiner_v) m.clear();
        for (auto& m : layer_k) m.clear();
        for (auto& m : layer_v) m.clear();
    }
};

// Fibo 2.0 8.2B DiT (INT8-ConvRot or BF16/FP32) with automatic Hybrid VRAM/Host split.
class Fibo2DiT {
public:
    Fibo2DiT();
    ~Fibo2DiT();

    // Step 1 (before loading backbone): run Perceiver + 5 injection to_kv projections
    // once for each Fibo2TextCond, then immediately free Perceiver/to_kv (~750 MB) from VRAM!
    static bool precompute_conds(const std::string& dit_path,
                                 const RuntimeConfig& cfg,
                                 const std::vector<const Fibo2TextCond*>& text_conds,
                                 std::vector<Fibo2DiTCond>& out_conds,
                                 const LoraStack* loras = nullptr,
                                 std::string* error = nullptr);

    // Step 2: load denoising backbone (x_embedder + noise_refiner + 44 layers + final_layer)
    // using Hybrid VRAM/Host placement based on live VRAM budget and sequence length.
    bool load(const std::string& dit_path, const RuntimeConfig& cfg, int max_seq_len = 4608,
              const LoraStack* loras = nullptr, std::string* error = nullptr);
    void unload();

    // Run one velocity prediction: v = Fibo2(latent, sigma, cond, ref_latents).
    // latent: (w=W, h=H, c=128), ref_latents: optional list of (w=Wr, h=Hr, c=128).
    // If ref_kv_cache != nullptr and !ref_latents.empty():
    //   - when !ref_kv_cache->valid: captures K_ref, V_ref into ref_kv_cache (Step 0)
    //   - when  ref_kv_cache->valid: reuses cached K_ref, V_ref on [gist, target] only (Steps 1..N-1)
    bool forward(const ncnn::Mat& latent,
                 float sigma,
                 const Fibo2DiTCond& cond,
                 const std::vector<ncnn::Mat>& ref_latents,
                 ncnn::Mat& out_velocity,
                 const std::function<void(int done_blocks, int total_blocks)>& block_cb = nullptr,
                 std::string* error = nullptr,
                 Fibo2RefKVCache* ref_kv_cache = nullptr,
                 const std::atomic<bool>* cancel_flag = nullptr) const;

    bool is_loaded() const { return loaded_; }
    int vram_blocks() const { return vram_blocks_; }
    int host_blocks() const { return host_blocks_; }

private:
    bool loaded_ = false;
    bool use_vulkan_ = false;
    RuntimeConfig cfg_;
    int gpu_id_ = 0;
    int vram_blocks_ = 0;
    int host_blocks_ = 0;
    bool stream_in_host_ = false;

    SafetensorsFile st_; // kept open for zero-copy streaming of overflow blocks

    // t_embedder weights on CPU (tiny <0.6 MB, exact FP32 execution in <0.05 ms)
    std::vector<float> t_fc0_w_, t_fc0_b_; // [1024, 256], [1024]
    std::vector<float> t_fc2_w_, t_fc2_b_; // [256, 1024], [256]

    struct ChunkNet {
        int start_layer = 0;
        int end_layer = 0; // exclusive
        bool streamed = false; // true => stream 2 blocks into VRAM on-demand instead of PCIe host-thrash!
        std::vector<int> injection_indices; // indices in 0..4 present in this chunk
        std::unique_ptr<ncnn::Net> net; // non-null when resident in VRAM or CPU
        std::string param_str;          // populated when streamed==true
        std::vector<WeightChunk> weight_chunks; // populated when streamed==true
    };

    std::unique_ptr<ncnn::Net> refiner_net_;
    std::vector<ChunkNet> chunks_;
    std::unique_ptr<ncnn::Net> final_net_;

#if NCNN_VULKAN
    ncnn::VulkanDevice* vkdev_ = nullptr;
    std::unique_ptr<ncnn::PipelineCache> shared_pipeline_cache_;
    std::unique_ptr<ncnn::VkBlobAllocator> shared_blob_vkalloc_;
    std::unique_ptr<ncnn::VkBlobAllocator> handoff_vkalloc_;
    std::unique_ptr<ncnn::VkStagingAllocator> shared_staging_vkalloc_;
#endif

    void compute_t_embed(float sigma, ncnn::Mat& adaln_mixed, ncnn::Mat& adaln_noisy) const;
};

int fibo2_gist_count(int text_len, int max_gist = 512);

} // namespace fibo2
