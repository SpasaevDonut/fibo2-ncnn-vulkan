#pragma once

#include "net.h"

#include <cstdint>
#include <memory>
#include <string>

namespace fibo2 {

struct RuntimeConfig {
    bool use_vulkan = true;
    int gpu_id = 0; // -1 for CPU
    int num_threads = 0; // 0 = ncnn default
    bool use_bf16 = true;
    int low_vram = -1; // -1 = auto, 0 = force VRAM, 1 = force host memory
    uint64_t gpu_memory_budget = UINT64_MAX;
};

struct ModelPaths {
    std::string dit_path;
    std::string te_path;
    std::string vae_path;
    std::string lora_dir;
    std::string tokenizer_vocab;
    std::string tokenizer_merges;
};

bool resolve_model_paths(const std::string& model_dir,
                         const std::string& dit_override,
                         const std::string& te_override,
                         const std::string& vae_override,
                         const std::string& exe_dir,
                         ModelPaths& out,
                         std::string* error = nullptr);

bool init_runtime_budget(RuntimeConfig& config);

ncnn::Option make_ncnn_option(const RuntimeConfig& config, bool weights_in_host_memory, bool is_vae = false);

// Return unused glibc malloc arena pages back to the OS.
void trim_host_memory();

// Query live available host RAM in MiB (MemAvailable on Linux; 0 if unavailable).
double query_host_available_ram_mb();

// Scoped per-stage Vulkan blob + staging allocators.
// Declare BEFORE ncnn::Net so Net/Extractor destructors run first, ensuring all
// device-local activation and staging slabs are freed immediately on stage exit
// instead of staying cached forever in VulkanDevice's global allocator pool.
class ScopedVkAllocators {
public:
    explicit ScopedVkAllocators(const RuntimeConfig& config);
    ~ScopedVkAllocators();

    ScopedVkAllocators(const ScopedVkAllocators&) = delete;
    ScopedVkAllocators& operator=(const ScopedVkAllocators&) = delete;

    void attach(ncnn::Net& net) const;
    void clear();

private:
#if NCNN_VULKAN
    int gpu_id_ = -1;
    std::unique_ptr<ncnn::VkBlobAllocator> blob_;
    std::unique_ptr<ncnn::VkStagingAllocator> staging_;
#endif
};

#if NCNN_VULKAN
uint64_t query_gpu_budget(const RuntimeConfig& config);
bool has_separate_host_heap(int gpu_id);
#endif

} // namespace fibo2
