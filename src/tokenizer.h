#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fibo2 {

constexpr int kTokenEndOfText = 151643;
constexpr int kTokenImStart   = 151644;
constexpr int kTokenImEnd     = 151645;
constexpr int kTokenVisionStart = 151652;
constexpr int kTokenVisionEnd   = 151653;
constexpr int kTokenVisionPad   = 151654;
constexpr int kTokenImagePad    = 151655;
constexpr int kTokenVideoPad    = 151656;

class Qwen3VLTokenizer {
public:
    bool load(const std::string& vocab_path, const std::string& merges_path, std::string* error = nullptr);
    bool is_loaded() const { return !id_to_token_.empty(); }
    size_t vocab_size() const { return id_to_token_.size(); }

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const;

private:
    void init_byte_maps();
    std::string byte_encode(const std::string& text) const;
    std::string byte_decode(const std::string& text) const;
    static std::vector<std::string> pretokenize_byte_level(const std::string& text);
    const std::vector<std::string>& bpe_cached(const std::string& piece) const;
    std::vector<std::string> bpe_piece(const std::string& piece) const;

    static bool is_unicode_space(uint32_t cp);
    static bool next_utf8(const std::string& s, size_t& i, uint32_t& cp, size_t& cp_len);
    static std::vector<std::string> utf8_chars(const std::string& s);
    static std::string pair_key(const std::string& a, const std::string& b);

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> merges_rank_;

    std::vector<std::string> special_tokens_;
    std::vector<int> special_token_ids_;
    std::unordered_set<int> special_id_set_;

    std::vector<uint32_t> byte_encoder_;
    std::map<uint32_t, uint8_t> byte_decoder_;

    mutable std::unordered_map<std::string, std::vector<std::string>> bpe_cache_;
    mutable std::mutex cache_mu_;
};

} // namespace fibo2
