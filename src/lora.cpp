#include "lora.h"

#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unordered_set>

namespace fibo2 {

namespace {

namespace fs = std::filesystem;

constexpr int kDim = 3584;
constexpr int kFfnDim = 9728;

bool starts_with(const std::string& s, const char* pre) {
    size_t n = std::strlen(pre);
    return s.size() >= n && s.compare(0, n, pre) == 0;
}

bool ends_with(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

std::string strip_prefix(const std::string& s, const char* pre) {
    size_t n = std::strlen(pre);
    return starts_with(s, pre) ? s.substr(n) : s;
}

std::string strip_suffix(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return ends_with(s, suf) ? s.substr(0, s.size() - n) : s;
}

// Convert Kohya/SimpleTuner underscore-joined keys like
// "lora_unet_layers_0_attention_to_q" -> "layers.0.attention.to_q"
std::string normalize_kohya_key(const std::string& raw) {
    std::string s = raw;
    if (starts_with(s, "lora_unet_")) s = s.substr(10);
    else if (starts_with(s, "lycoris_")) s = s.substr(8);
    else return s;

    // Replace known compound tokens with dots cleanly
    auto rep_all = [&](const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    // Preserve compound identifiers with underscores using temporary placeholders
    const std::pair<const char*, const char*> keep[] = {
        {"noise_refiner", "NOISEREFINER"},
        {"cross_attention", "CROSSATTENTION"},
        {"self_attention", "SELFATTENTION"},
        {"feed_forward", "FEEDFORWARD"},
        {"final_layer", "FINALLAYER"},
        {"adaLN_modulation", "ADALNMOD"},
        {"x_embedder", "XEMBEDDER"},
        {"t_embedder", "TEMBEDDER"},
        {"to_q", "TOQ"},
        {"to_k", "TOK"},
        {"to_v", "TOV"},
        {"to_kv", "TOKV"},
        {"to_out", "TOOUT"},
        {"q_proj", "QPROJ"},
        {"k_proj", "KPROJ"},
        {"v_proj", "VPROJ"},
        {"out_proj", "OUTPROJ"},
    };
    for (const auto& kv : keep) rep_all(kv.first, kv.second);
    std::replace(s.begin(), s.end(), '_', '.');
    for (const auto& kv : keep) rep_all(kv.second, kv.first);
    return s;
}

struct CanonicalTarget {
    std::string prefix;
    int out_offset = 0;
    int out_size = 0;
};

// Map any Fibo 2.0 LoRA module name (Diffusers PEFT, ComfyUI native, Kohya, etc.)
// to our canonical safetensors linear prefix + output slice offset.
bool map_to_canonical_fibo2(const std::string& raw_mod,
                            int out_dim, int in_dim,
                            CanonicalTarget& out) {
    std::string m = raw_mod;
    // Strip common outer wrappers repeatedly
    bool changed = true;
    while (changed) {
        changed = false;
        for (const char* pre : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "dit."}) {
            if (starts_with(m, pre)) {
                m = m.substr(std::strlen(pre));
                changed = true;
            }
        }
    }
    if (starts_with(m, "lora_unet_") || starts_with(m, "lycoris_"))
        m = normalize_kohya_key(m);

    // Strip ".processor." if Diffusers attention processor style
    {
        size_t p = m.find(".processor.");
        if (p != std::string::npos) m.replace(p, 11, ".");
    }

    // 1. Top-level modules
    if (m == "x_embedder") {
        out = {"x_embedder", 0, out_dim};
        return in_dim == 128 && out_dim == kDim;
    }
    if (m == "t_embedder.mlp.0" || m == "t_embedder.mlp.2" ||
        m == "final_layer.adaLN_modulation.1" || m == "final_layer.linear") {
        out = {m, 0, out_dim};
        return true;
    }

    // 2. Perceiver layers: perceiver.layers.{i}.*
    if (starts_with(m, "perceiver.layers.")) {
        size_t p2 = m.find('.', 17);
        if (p2 == std::string::npos) return false;
        std::string head = m.substr(0, p2); // perceiver.layers.{i}
        std::string tail = m.substr(p2 + 1);

        if (tail == "cross_attention.to_q" || tail == "cross_attention.q_proj") {
            out = {head + ".cross_attention.to_q", 0, kDim};
            return out_dim == kDim;
        }
        if (tail == "cross_attention.to_kv") {
            out = {head + ".cross_attention.to_kv", 0, 2 * kDim};
            return out_dim == 2 * kDim;
        }
        if (tail == "cross_attention.to_k" || tail == "cross_attention.k_proj") {
            out = {head + ".cross_attention.to_kv", 0, kDim};
            return out_dim == kDim;
        }
        if (tail == "cross_attention.to_v" || tail == "cross_attention.v_proj") {
            out = {head + ".cross_attention.to_kv", kDim, kDim};
            return out_dim == kDim;
        }
        if (tail == "cross_attention.to_out" || tail == "cross_attention.to_out.0" ||
            tail == "cross_attention.out" || tail == "cross_attention.out_proj") {
            out = {head + ".cross_attention.to_out", 0, kDim};
            return out_dim == kDim;
        }

        if (tail == "self_attention.to_q" || tail == "self_attention.q_proj") {
            out = {head + ".self_attention.to_q", 0, kDim};
            return out_dim == kDim;
        }
        if (tail == "self_attention.to_kv") {
            out = {head + ".self_attention.to_kv", 0, 2 * kDim};
            return out_dim == 2 * kDim;
        }
        if (tail == "self_attention.to_k" || tail == "self_attention.k_proj") {
            out = {head + ".self_attention.to_kv", 0, kDim};
            return out_dim == kDim;
        }
        if (tail == "self_attention.to_v" || tail == "self_attention.v_proj") {
            out = {head + ".self_attention.to_kv", kDim, kDim};
            return out_dim == kDim;
        }
        if (tail == "self_attention.to_out" || tail == "self_attention.to_out.0" ||
            tail == "self_attention.out" || tail == "self_attention.out_proj") {
            out = {head + ".self_attention.to_out", 0, kDim};
            return out_dim == kDim;
        }

        if (tail == "ffn.w13") {
            out = {head + ".ffn.w13", 0, 2 * kFfnDim};
            return out_dim == 2 * kFfnDim;
        }
        if (tail == "ffn.w1") {
            out = {head + ".ffn.w13", 0, kFfnDim};
            return out_dim == kFfnDim;
        }
        if (tail == "ffn.w3") {
            out = {head + ".ffn.w13", kFfnDim, kFfnDim};
            return out_dim == kFfnDim;
        }
        if (tail == "ffn.w2") {
            out = {head + ".ffn.w2", 0, kDim};
            return out_dim == kDim;
        }
        return false;
    }

    // 3. Main blocks & noise_refiner blocks: layers.{i}.* or noise_refiner.{i}.*
    std::string head, tail;
    if (starts_with(m, "layers.")) {
        size_t p2 = m.find('.', 7);
        if (p2 == std::string::npos) return false;
        head = m.substr(0, p2);
        tail = m.substr(p2 + 1);
    } else if (starts_with(m, "noise_refiner.")) {
        size_t p2 = m.find('.', 14);
        if (p2 == std::string::npos) return false;
        head = m.substr(0, p2);
        tail = m.substr(p2 + 1);
    } else {
        return false;
    }

    // Self-attention (fused qkv in ComfyUI/safetensors, often split to_q/to_k/to_v in Diffusers LoRAs)
    if (tail == "attention.qkv") {
        out = {head + ".attention.qkv", 0, 3 * kDim};
        return out_dim == 3 * kDim;
    }
    if (tail == "attention.to_q" || tail == "attention.q_proj") {
        out = {head + ".attention.qkv", 0, kDim};
        return out_dim == kDim;
    }
    if (tail == "attention.to_k" || tail == "attention.k_proj") {
        out = {head + ".attention.qkv", kDim, kDim};
        return out_dim == kDim;
    }
    if (tail == "attention.to_v" || tail == "attention.v_proj") {
        out = {head + ".attention.qkv", 2 * kDim, kDim};
        return out_dim == kDim;
    }
    if (tail == "attention.out" || tail == "attention.to_out.0" ||
        tail == "attention.to_out" || tail == "attention.out_proj") {
        out = {head + ".attention.out", 0, kDim};
        return out_dim == kDim;
    }

    // Cross-attention (injection layers {6, 14, 22, 30, 38})
    if (tail == "cross_attention.to_q" || tail == "cross_attention.q_proj") {
        out = {head + ".cross_attention.to_q", 0, kDim};
        return out_dim == kDim;
    }
    if (tail == "cross_attention.to_kv") {
        out = {head + ".cross_attention.to_kv", 0, 2 * kDim};
        return out_dim == 2 * kDim;
    }
    if (tail == "cross_attention.to_k" || tail == "cross_attention.k_proj") {
        out = {head + ".cross_attention.to_kv", 0, kDim};
        return out_dim == kDim;
    }
    if (tail == "cross_attention.to_v" || tail == "cross_attention.v_proj") {
        out = {head + ".cross_attention.to_kv", kDim, kDim};
        return out_dim == kDim;
    }
    if (tail == "cross_attention.to_out" || tail == "cross_attention.to_out.0" ||
        tail == "cross_attention.out" || tail == "cross_attention.out_proj") {
        out = {head + ".cross_attention.to_out", 0, kDim};
        return out_dim == kDim;
    }

    // FFN (fused w13 or split w1/w3)
    if (tail == "feed_forward.w13") {
        out = {head + ".feed_forward.w13", 0, 2 * kFfnDim};
        return out_dim == 2 * kFfnDim;
    }
    if (tail == "feed_forward.w1" || tail == "feed_forward.net.0.proj") {
        out = {head + ".feed_forward.w13", 0, kFfnDim};
        return out_dim == kFfnDim;
    }
    if (tail == "feed_forward.w3") {
        out = {head + ".feed_forward.w13", kFfnDim, kFfnDim};
        return out_dim == kFfnDim;
    }
    if (tail == "feed_forward.w2" || tail == "feed_forward.net.2") {
        out = {head + ".feed_forward.w2", 0, kDim};
        return out_dim == kDim;
    }

    // adaLN modulation
    if (tail == "adaLN_modulation.0" || tail == "adaLN_modulation") {
        out = {head + ".adaLN_modulation.0", 0, 4 * kDim};
        return out_dim == 4 * kDim;
    }

    return false;
}

struct ParsedPairKeys {
    std::string down_key;
    std::string up_key;
    std::string alpha_key;
};

void collect_lora_pairs(const SafetensorsFile& st,
                        std::unordered_map<std::string, ParsedPairKeys>& pairs) {
    pairs.clear();
    static const char* kDownSufs[] = {
        ".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight", ".lora.down.weight"
    };
    static const char* kUpSufs[] = {
        ".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight", ".lora.up.weight"
    };
    static const char* kAlphaSufs[] = {
        ".alpha", ".lora_alpha"
    };

    for (const auto& kv : st.tensors()) {
        const std::string& k = kv.first;
        bool matched = false;
        for (const char* suf : kDownSufs) {
            if (ends_with(k, suf)) {
                pairs[strip_suffix(k, suf)].down_key = k;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        for (const char* suf : kUpSufs) {
            if (ends_with(k, suf)) {
                pairs[strip_suffix(k, suf)].up_key = k;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        for (const char* suf : kAlphaSufs) {
            if (ends_with(k, suf)) {
                pairs[strip_suffix(k, suf)].alpha_key = k;
                break;
            }
        }
    }
}

std::string resolve_single_lora_path(const std::string& spec_path, const std::string& lora_dir) {
    std::error_code ec;
    if (fs::is_regular_file(spec_path, ec)) return spec_path;
    if (!lora_dir.empty()) {
        fs::path cand = fs::path(lora_dir) / spec_path;
        if (fs::is_regular_file(cand, ec)) return cand.string();
        if (!ends_with(spec_path, ".safetensors")) {
            fs::path cand2 = fs::path(lora_dir) / (spec_path + ".safetensors");
            if (fs::is_regular_file(cand2, ec)) return cand2.string();
        }
    }
    return spec_path;
}

} // namespace

bool LoraStack::load(const std::vector<LoraSpec>& specs,
                     const std::string& lora_dir,
                     std::string* error) {
    adapters_.clear();
    total_matched_pairs_ = 0;
    total_unmatched_pairs_ = 0;

    for (const auto& spec : specs) {
        if (std::fabs(spec.strength) < 1e-6f) continue;

        const std::string full_path = resolve_single_lora_path(spec.path, lora_dir);
        SafetensorsFile st;
        if (!st.open(full_path, error))
            return false;

        std::unordered_map<std::string, ParsedPairKeys> pairs;
        collect_lora_pairs(st, pairs);

        int file_matched = 0;
        int file_unmatched = 0;
        int file_rank = 0;

        for (const auto& kv : pairs) {
            const std::string& raw_mod = kv.first;
            const ParsedPairKeys& pk = kv.second;
            if (pk.down_key.empty() || pk.up_key.empty()) {
                file_unmatched++;
                continue;
            }
            const TensorInfo* a_info = st.find(pk.down_key);
            const TensorInfo* b_info = st.find(pk.up_key);
            if (!a_info || !b_info || a_info->shape.size() != 2 || b_info->shape.size() != 2) {
                file_unmatched++;
                continue;
            }
            const int rank = (int)a_info->shape[0];
            const int in_dim = (int)a_info->shape[1];
            const int out_dim = (int)b_info->shape[0];
            const int b_rank = (int)b_info->shape[1];
            if (rank <= 0 || rank != b_rank) {
                file_unmatched++;
                continue;
            }

            CanonicalTarget target;
            if (!map_to_canonical_fibo2(raw_mod, out_dim, in_dim, target)) {
                file_unmatched++;
                continue;
            }

            float alpha = (float)rank; // Diffusers PEFT & ComfyUI default when .alpha absent
            if (!pk.alpha_key.empty()) {
                std::vector<float> av;
                if (st.read_f32(pk.alpha_key, av) && !av.empty())
                    alpha = av[0];
            }

            LoraAdapterSlice slice;
            slice.out_offset = target.out_offset;
            slice.out_size = target.out_size;
            slice.rank = rank;
            slice.in_dim = in_dim;
            slice.scale = spec.strength * (alpha / (float)rank);
            if (!st.read_f32(pk.down_key, slice.A) || !st.read_f32(pk.up_key, slice.B)) {
                if (error) *error = "LoRA failed reading tensors from " + full_path;
                return false;
            }

            adapters_[target.prefix].push_back(std::move(slice));
            file_matched++;
            if (file_rank == 0) file_rank = rank;
        }

        total_matched_pairs_ += file_matched;
        total_unmatched_pairs_ += file_unmatched;
        fprintf(stderr, "lora: loaded %s (strength=%.2f, rank=%d, matched=%d, skipped=%d)\n",
                fs::path(full_path).filename().string().c_str(),
                spec.strength, file_rank, file_matched, file_unmatched);

        if (file_matched == 0) {
            if (error) *error = "LoRA has no compatible Fibo 2.0 layers: " + full_path;
            return false;
        }
    }
    return true;
}

const std::vector<LoraAdapterSlice>* LoraStack::find(const std::string& canonical_prefix) const {
    auto it = adapters_.find(canonical_prefix);
    return it == adapters_.end() ? nullptr : &it->second;
}

bool LoraStack::build_combined(const std::string& canonical_prefix,
                               int N, int K,
                               int& out_total_rank,
                               std::vector<float>& out_A,
                               std::vector<float>& out_B) const {
    const auto* list = find(canonical_prefix);
    if (!list || list->empty()) return false;

    int total_r = 0;
    for (const auto& s : *list) {
        if (s.in_dim != K || s.out_offset < 0 || s.out_offset + s.out_size > N)
            continue;
        total_r += s.rank;
    }
    if (total_r <= 0) return false;

    out_total_rank = total_r;
    out_A.assign((size_t)total_r * (size_t)K, 0.0f);
    out_B.assign((size_t)N * (size_t)total_r, 0.0f);

    int r_off = 0;
    for (const auto& s : *list) {
        if (s.in_dim != K || s.out_offset < 0 || s.out_offset + s.out_size > N)
            continue;
        // Copy A [rank, K] into rows [r_off .. r_off + rank - 1]
        std::memcpy(out_A.data() + (size_t)r_off * K, s.A.data(), (size_t)s.rank * K * sizeof(float));
        // Copy scale * B [out_size, rank] into rows [out_offset .. out_offset + out_size - 1], cols [r_off .. r_off + rank - 1]
        for (int o = 0; o < s.out_size; o++) {
            float* dst = out_B.data() + (size_t)(s.out_offset + o) * total_r + r_off;
            const float* src = s.B.data() + (size_t)o * s.rank;
            for (int r = 0; r < s.rank; r++)
                dst[r] = src[r] * s.scale;
        }
        r_off += s.rank;
    }
    return true;
}

void LoraStack::apply_to_cpu_weight(const std::string& canonical_prefix,
                                    int N, int K,
                                    std::vector<float>& weight_nk) const {
    const auto* list = find(canonical_prefix);
    if (!list || list->empty() || weight_nk.size() != (size_t)N * (size_t)K) return;

    for (const auto& s : *list) {
        if (s.in_dim != K || s.out_offset < 0 || s.out_offset + s.out_size > N) continue;
        for (int o = 0; o < s.out_size; o++) {
            float* w_row = weight_nk.data() + (size_t)(s.out_offset + o) * K;
            const float* b_row = s.B.data() + (size_t)o * s.rank;
            for (int r = 0; r < s.rank; r++) {
                const float bs = b_row[r] * s.scale;
                const float* a_row = s.A.data() + (size_t)r * K;
                for (int k = 0; k < K; k++)
                    w_row[k] += bs * a_row[k];
            }
        }
    }
}

std::string resolve_lora_dir(const std::string& model_dir,
                             const std::string& dit_path,
                             const std::string& lora_dir_override) {
    std::error_code ec;
    if (!lora_dir_override.empty()) return lora_dir_override;

    std::vector<fs::path> candidates;
    if (!model_dir.empty()) candidates.push_back(fs::path(model_dir) / "loras");
    if (!dit_path.empty()) {
        fs::path dp = fs::path(dit_path).parent_path();
        candidates.push_back(dp.parent_path() / "loras");
        candidates.push_back(dp / "loras");
    }
    candidates.push_back(fs::current_path() / "loras");
    if (const char* env_dir = std::getenv("FIBO2_MODEL_DIR")) {
        if (*env_dir) candidates.push_back(fs::path(env_dir) / "loras");
    }
    candidates.push_back(fs::current_path() / "models" / "fibo2" / "loras");

    for (const auto& c : candidates) {
        if (fs::is_directory(c, ec)) return c.string();
    }
    return candidates.empty() ? "loras" : candidates.front().string();
}

std::vector<LoraFileInfo> list_available_loras(const std::string& lora_dir) {
    std::vector<LoraFileInfo> out;
    std::error_code ec;
    if (lora_dir.empty() || !fs::is_directory(lora_dir, ec)) return out;

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(lora_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fn = entry.path().filename().string();
        if (ends_with(fn, ".safetensors")) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    for (const auto& p : files) {
        LoraFileInfo info;
        info.filename = p.filename().string();
        info.path = p.string();
        info.size_mb = std::round((double)fs::file_size(p, ec) / (1024.0 * 1024.0) * 10.0) / 10.0;

        SafetensorsFile st;
        if (st.open(info.path)) {
            std::unordered_map<std::string, ParsedPairKeys> pairs;
            collect_lora_pairs(st, pairs);
            info.pairs = (int)pairs.size();
            for (const auto& kv : pairs) {
                const ParsedPairKeys& pk = kv.second;
                if (pk.down_key.empty() || pk.up_key.empty()) continue;
                const TensorInfo* a = st.find(pk.down_key);
                const TensorInfo* b = st.find(pk.up_key);
                if (!a || !b || a->shape.size() != 2 || b->shape.size() != 2) continue;
                int rank = (int)a->shape[0];
                int in_dim = (int)a->shape[1];
                int out_dim = (int)b->shape[0];
                if (rank <= 0 || rank != (int)b->shape[1]) continue;
                CanonicalTarget tgt;
                if (map_to_canonical_fibo2(kv.first, out_dim, in_dim, tgt)) {
                    info.matched_pairs++;
                    if (info.rank == 0) info.rank = rank;
                }
            }
            info.compatible = (info.matched_pairs > 0);
        }
        out.push_back(std::move(info));
    }
    return out;
}

LoraSpec parse_lora_cli_arg(const std::string& arg) {
    LoraSpec spec;
    spec.path = arg;
    spec.strength = 1.0f;
    // Allow "path:strength" without breaking Windows-like paths or paths with colons before filename
    size_t colon = arg.rfind(':');
    if (colon != std::string::npos && colon + 1 < arg.size()) {
        std::string rhs = arg.substr(colon + 1);
        char* endp = nullptr;
        float val = std::strtof(rhs.c_str(), &endp);
        if (endp && *endp == '\0') {
            spec.path = arg.substr(0, colon);
            spec.strength = val;
        }
    }
    return spec;
}

} // namespace fibo2
