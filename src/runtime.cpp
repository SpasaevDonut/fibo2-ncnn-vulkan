#include "runtime.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace fibo2 {
namespace fs = std::filesystem;

namespace {

std::string find_first_safetensors(const fs::path& dir, const std::vector<std::string>& prefer_substrs) {
    if (!fs::is_directory(dir)) return "";
    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        std::string p = entry.path().string();
        if (p.size() > 12 && p.compare(p.size() - 12, 12, ".safetensors") == 0)
            found.push_back(p);
    }
    std::sort(found.begin(), found.end());
    for (const std::string& kw : prefer_substrs) {
        for (const std::string& p : found) {
            if (p.find(kw) != std::string::npos) return p;
        }
    }
    return found.empty() ? "" : found.front();
}

bool find_tokenizer_files(const std::string& model_dir, const std::string& exe_dir,
                          std::string& vocab_path, std::string& merges_path) {
    std::vector<fs::path> candidates = {
        fs::path(model_dir) / "tokenizer",
        fs::path(model_dir) / "processor",
        fs::path(model_dir),
        fs::path(exe_dir) / "assets" / "tokenizer",
        fs::path(exe_dir) / ".." / "assets" / "tokenizer",
        fs::path(exe_dir) / "tokenizer",
        fs::current_path() / "assets" / "tokenizer",
    };
    for (const fs::path& c : candidates) {
        fs::path vj = c / "vocab.json";
        fs::path vt = c / "vocab.txt";
        fs::path m = c / "merges.txt";
        if (fs::is_regular_file(vj) && fs::is_regular_file(m)) {
            vocab_path = vj.string();
            merges_path = m.string();
            return true;
        }
        if (fs::is_regular_file(vt) && fs::is_regular_file(m)) {
            vocab_path = vt.string();
            merges_path = m.string();
            return true;
        }
    }
    return false;
}

} // namespace

bool resolve_model_paths(const std::string& model_dir,
                         const std::string& dit_override,
                         const std::string& te_override,
                         const std::string& vae_override,
                         const std::string& exe_dir,
                         ModelPaths& out,
                         std::string* error) {
    out = ModelPaths();
    std::string effective_dir = model_dir;
    if (effective_dir.empty()) {
        std::vector<std::string> candidates;
        if (const char* env_dir = std::getenv("FIBO2_MODEL_DIR")) {
            if (*env_dir) candidates.push_back(env_dir);
        }
        candidates.push_back((fs::current_path() / "models" / "fibo2").string());
        candidates.push_back((fs::current_path() / "models").string());
        if (!exe_dir.empty()) {
            candidates.push_back((fs::path(exe_dir) / "models" / "fibo2").string());
            candidates.push_back((fs::path(exe_dir) / ".." / "models" / "fibo2").string());
        }
        for (const auto& c : candidates) {
            if (fs::is_directory(fs::path(c) / "diffusion_models")) {
                effective_dir = c;
                break;
            }
        }
        if (effective_dir.empty()) effective_dir = ".";
    }
    fs::path root(effective_dir);

    out.dit_path = !dit_override.empty()
        ? dit_override
        : find_first_safetensors(root / "diffusion_models", {"fibo2_edit_turbo", "fibo2", "int8_convrot"});
    if (out.dit_path.empty())
        out.dit_path = find_first_safetensors(root, {"fibo2"});

    out.te_path = !te_override.empty()
        ? te_override
        : find_first_safetensors(root / "text_encoders", {"qwen3vl_4b", "qwen3vl", "qwen"});

    out.vae_path = !vae_override.empty()
        ? vae_override
        : find_first_safetensors(root / "vae", {"flux2-vae", "flux2", "vae"});

    if (out.dit_path.empty() || !fs::is_regular_file(out.dit_path)) {
        if (error) *error = "Fibo2 diffusion model .safetensors not found in " + effective_dir;
        return false;
    }
    if (out.te_path.empty() || !fs::is_regular_file(out.te_path)) {
        if (error) *error = "Qwen3-VL-4B text encoder .safetensors not found in " + effective_dir;
        return false;
    }
    if (out.vae_path.empty() || !fs::is_regular_file(out.vae_path)) {
        if (error) *error = "FLUX.2 VAE .safetensors not found in " + effective_dir;
        return false;
    }
    if (!find_tokenizer_files(effective_dir, exe_dir, out.tokenizer_vocab, out.tokenizer_merges)) {
        if (error) *error = "Qwen3-VL tokenizer vocab.json / merges.txt not found";
        return false;
    }
    fs::path ldir = fs::path(effective_dir) / "loras";
    if (!fs::is_directory(ldir) && !out.dit_path.empty()) {
        fs::path alt = fs::path(out.dit_path).parent_path().parent_path() / "loras";
        if (fs::is_directory(alt)) ldir = alt;
    }
    out.lora_dir = ldir.string();
    return true;
}

bool init_runtime_budget(RuntimeConfig& config) {
    config.gpu_memory_budget = UINT64_MAX;
#if NCNN_VULKAN
    if (config.use_vulkan) {
        if (ncnn::get_gpu_count() == 0) return false;
        if (config.gpu_id < 0 || config.gpu_id >= ncnn::get_gpu_count())
            config.gpu_id = ncnn::get_default_gpu_index();
    }
#endif
    return true;
}

ScopedVkAllocators::ScopedVkAllocators(const RuntimeConfig& config) {
#if NCNN_VULKAN
    if (config.use_vulkan && ncnn::get_gpu_count() > 0) {
        gpu_id_ = (config.gpu_id >= 0 && config.gpu_id < ncnn::get_gpu_count())
            ? config.gpu_id : ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(gpu_id_);
        if (vkdev) {
            blob_.reset(new ncnn::VkBlobAllocator(vkdev));
            staging_.reset(new ncnn::VkStagingAllocator(vkdev));
        }
    }
#else
    (void)config;
#endif
}

ScopedVkAllocators::~ScopedVkAllocators() = default;

void ScopedVkAllocators::attach(ncnn::Net& net) const {
#if NCNN_VULKAN
    if (blob_ && staging_ && gpu_id_ >= 0) {
        net.set_vulkan_device(gpu_id_);
        net.opt.blob_vkallocator = blob_.get();
        net.opt.workspace_vkallocator = blob_.get();
        net.opt.staging_vkallocator = staging_.get();
    }
#else
    (void)net;
#endif
}

void ScopedVkAllocators::clear() {
#if NCNN_VULKAN
    if (blob_) blob_->clear();
    if (staging_) staging_->clear();
#endif
}

void trim_host_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

double query_host_available_ram_mb() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val_kb = 0;
    std::string unit;
    while (f >> key >> val_kb >> unit) {
        if (key == "MemAvailable:")
            return (double)val_kb / 1024.0;
    }
#endif
    return 0.0;
}

#if NCNN_VULKAN
uint64_t query_gpu_budget(const RuntimeConfig& config) {
    if (config.gpu_memory_budget != UINT64_MAX) return config.gpu_memory_budget;
    if (!config.use_vulkan || ncnn::get_gpu_count() == 0) return 0;
    int dev = (config.gpu_id >= 0 && config.gpu_id < ncnn::get_gpu_count())
        ? config.gpu_id : ncnn::get_default_gpu_index();
    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(dev);
    if (!vkdev) return 0;

    if (vkdev->info.support_VK_EXT_memory_budget() && ncnn::vkGetPhysicalDeviceMemoryProperties2KHR) {
        const VkPhysicalDeviceMemoryProperties& props = vkdev->info.physicalDeviceMemoryProperties();
        uint32_t heap_idx = 0;
        VkDeviceSize max_sz = 0;
        for (uint32_t i = 0; i < props.memoryHeapCount; i++) {
            if ((props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                props.memoryHeaps[i].size > max_sz) {
                max_sz = props.memoryHeaps[i].size;
                heap_idx = i;
            }
        }
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props{};
        budget_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2KHR mem_props{};
        mem_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
        mem_props.pNext = &budget_props;
        ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(vkdev->info.physicalDevice(), &mem_props);
        const uint64_t budget = budget_props.heapBudget[heap_idx];
        const uint64_t usage = budget_props.heapUsage[heap_idx];
        return (budget > usage) ? (budget - usage) : 0ull;
    }

    return (uint64_t)vkdev->get_heap_budget() * 1024ull * 1024ull;
}

bool has_separate_host_heap(int gpu_id) {
    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(gpu_id);
    if (!vkdev) return false;
    const VkPhysicalDeviceMemoryProperties& props = vkdev->info.physicalDeviceMemoryProperties();
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        const VkMemoryType& t = props.memoryTypes[i];
        if ((t.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            !(props.memoryHeaps[t.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
            return true;
    }
    return false;
}
#endif

ncnn::Option make_ncnn_option(const RuntimeConfig& config, bool weights_in_host_memory, bool is_vae) {
    ncnn::Option opt;
    if (config.num_threads > 0)
        opt.num_threads = config.num_threads;
    opt.use_vulkan_compute = config.use_vulkan;
    opt.vulkan_device_index = config.gpu_id;

    opt.use_fp16_storage = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_arithmetic = false;
    opt.use_fp16_uniform = false;

    opt.use_bf16_storage = config.use_bf16;
    opt.use_bf16_packed = config.use_bf16;

    opt.use_int8_inference = true;
    opt.use_int8_packed = true;
    opt.use_int8_storage = true;
    opt.use_int8_arithmetic = true;
    opt.use_int8_uniform = true;

    opt.use_packing_layout = true;
    opt.use_local_pool_allocator = true;
    opt.use_weights_in_host_memory = weights_in_host_memory;
    opt.use_cooperative_matrix = true;
    opt.use_shader_local_memory = true;
    opt.use_subgroup_ops = true;
    opt.lightmode = true;

    if (is_vae) {
        opt.use_winograd_convolution = false;
    }
    return opt;
}

} // namespace fibo2
