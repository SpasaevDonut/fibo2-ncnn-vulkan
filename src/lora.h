#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fibo2 {

struct LoraSpec {
    std::string path;     // absolute path or filename inside lora_dir
    float strength = 1.0f;
};

struct LoraFileInfo {
    std::string filename;
    std::string path;
    double size_mb = 0.0;
    int pairs = 0;
    int matched_pairs = 0;
    int rank = 0;
    bool compatible = false;
};

// One low-rank adapter contribution on output slice [out_offset, out_offset + out_size)
// of a canonical Fibo 2.0 linear layer (y = x @ W^T + scale * (x @ A^T) @ B^T).
struct LoraAdapterSlice {
    int out_offset = 0;
    int out_size = 0;
    int rank = 0;
    int in_dim = 0;
    float scale = 1.0f;
    std::vector<float> A; // [rank, in_dim], row-major
    std::vector<float> B; // [out_size, rank], row-major
};

class LoraStack {
public:
    LoraStack() = default;

    // Load and merge 1..N LoRA safetensors files into the stack.
    // Resolves relative filenames against lora_dir if provided.
    bool load(const std::vector<LoraSpec>& specs,
              const std::string& lora_dir,
              std::string* error = nullptr);

    void clear() {
        adapters_.clear();
        total_matched_pairs_ = 0;
        total_unmatched_pairs_ = 0;
    }
    bool empty() const { return adapters_.empty(); }
    int total_matched_pairs() const { return total_matched_pairs_; }
    int total_unmatched_pairs() const { return total_unmatched_pairs_; }

    const std::vector<LoraAdapterSlice>* find(const std::string& canonical_prefix) const;

    // Build stacked low-rank matrices for a linear layer (N x K):
    //   A_cat: [total_rank, K]
    //   B_cat: [N, total_rank] (with scale folded into B_cat)
    // Returns false if no adapters match this prefix/shape.
    bool build_combined(const std::string& canonical_prefix,
                        int N, int K,
                        int& out_total_rank,
                        std::vector<float>& out_A,
                        std::vector<float>& out_B) const;

    // In-place delta application for small CPU-side FP32 linear weights (e.g. t_embedder).
    void apply_to_cpu_weight(const std::string& canonical_prefix,
                             int N, int K,
                             std::vector<float>& weight_nk) const;

private:
    std::unordered_map<std::string, std::vector<LoraAdapterSlice>> adapters_;
    int total_matched_pairs_ = 0;
    int total_unmatched_pairs_ = 0;
};

// Resolve the default loras directory next to the model directory.
std::string resolve_lora_dir(const std::string& model_dir,
                             const std::string& dit_path,
                             const std::string& lora_dir_override = "");

// Scan a directory for .safetensors LoRA files and inspect their compatibility / rank.
std::vector<LoraFileInfo> list_available_loras(const std::string& lora_dir);

// Parse "name_or_path[:strength]" syntax (e.g. "fibo2_forceedit.safetensors:0.8").
LoraSpec parse_lora_cli_arg(const std::string& arg);

} // namespace fibo2
