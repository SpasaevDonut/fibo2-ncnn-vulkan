#include "tokenizer.h"
#include "json.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace fibo2 {

namespace {

std::string trim_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) b++;
    while (e > b && std::isspace((unsigned char)s[e - 1])) e--;
    return s.substr(b, e - b);
}

bool ends_with(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

} // namespace

bool Qwen3VLTokenizer::is_unicode_space(uint32_t cp) {
    if (cp <= 0x7F)
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
    switch (cp) {
    case 0x00A0: case 0x1680:
    case 0x2000: case 0x2001: case 0x2002: case 0x2003:
    case 0x2004: case 0x2005: case 0x2006: case 0x2007:
    case 0x2008: case 0x2009: case 0x200A:
    case 0x2028: case 0x2029:
    case 0x202F: case 0x205F: case 0x3000:
        return true;
    default:
        return false;
    }
}

bool Qwen3VLTokenizer::next_utf8(const std::string& s, size_t& i, uint32_t& cp, size_t& cp_len) {
    if (i >= s.size()) return false;
    unsigned char c0 = (unsigned char)s[i];
    if (c0 < 0x80) {
        cp = c0; cp_len = 1; i += 1; return true;
    } else if ((c0 >> 5) == 0x6 && i + 1 < s.size()) {
        unsigned char c1 = (unsigned char)s[i + 1];
        if ((c1 & 0xC0) != 0x80) return false;
        cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
        cp_len = 2; i += 2; return true;
    } else if ((c0 >> 4) == 0xE && i + 2 < s.size()) {
        unsigned char c1 = (unsigned char)s[i + 1];
        unsigned char c2 = (unsigned char)s[i + 2];
        if (((c1 & 0xC0) != 0x80) || ((c2 & 0xC0) != 0x80)) return false;
        cp = ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
        cp_len = 3; i += 3; return true;
    } else if ((c0 >> 3) == 0x1E && i + 3 < s.size()) {
        unsigned char c1 = (unsigned char)s[i + 1];
        unsigned char c2 = (unsigned char)s[i + 2];
        unsigned char c3 = (unsigned char)s[i + 3];
        if (((c1 & 0xC0) != 0x80) || ((c2 & 0xC0) != 0x80) || ((c3 & 0xC0) != 0x80)) return false;
        cp = ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
        cp_len = 4; i += 4; return true;
    }
    return false;
}

std::vector<std::string> Qwen3VLTokenizer::utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t start = i;
        uint32_t cp = 0; size_t len = 0;
        if (!next_utf8(s, i, cp, len)) break;
        out.emplace_back(s.substr(start, i - start));
    }
    return out;
}

void Qwen3VLTokenizer::init_byte_maps() {
    byte_encoder_.assign(256, 0);
    byte_decoder_.clear();
    auto is_printable = [](int b) {
        return (b >= '!' && b <= '~') || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    };
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (is_printable(b)) {
            byte_encoder_[b] = (uint32_t)b;
        } else {
            byte_encoder_[b] = (uint32_t)(256 + n++);
        }
        byte_decoder_[byte_encoder_[b]] = (uint8_t)b;
    }
}

std::string Qwen3VLTokenizer::byte_encode(const std::string& text) const {
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char b : text) {
        uint32_t cp = byte_encoder_[b];
        if (cp < 0x80) {
            out += (char)cp;
        } else if (cp < 0x800) {
            out += (char)((cp >> 6) | 0xC0);
            out += (char)((cp & 0x3F) | 0x80);
        } else {
            out += (char)((cp >> 12) | 0xE0);
            out += (char)(((cp >> 6) & 0x3F) | 0x80);
            out += (char)((cp & 0x3F) | 0x80);
        }
    }
    return out;
}

std::string Qwen3VLTokenizer::byte_decode(const std::string& text) const {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    uint32_t cp = 0; size_t len = 0;
    while (i < text.size()) {
        if (!next_utf8(text, i, cp, len)) break;
        auto it = byte_decoder_.find(cp);
        if (it != byte_decoder_.end()) out += (char)it->second;
    }
    return out;
}

std::vector<std::string> Qwen3VLTokenizer::pretokenize_byte_level(const std::string& text) {
    auto is_letter = [](uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')
            || (cp >= 0x00c0 && cp <= 0x02ff)
            || (cp >= 0x0370 && cp <= 0x052f)
            || (cp >= 0x1e00 && cp <= 0x1eff)
            || (cp >= 0x3040 && cp <= 0x30ff)
            || (cp >= 0x3400 && cp <= 0x4dbf)
            || (cp >= 0x4e00 && cp <= 0x9fff)
            || (cp >= 0xa000 && cp <= 0xa4cf)
            || (cp >= 0xac00 && cp <= 0xd7af)
            || (cp >= 0xf900 && cp <= 0xfaff)
            || (cp >= 0x10000 && cp <= 0x1efff);
    };
    auto is_number = [](uint32_t cp) {
        return (cp >= '0' && cp <= '9')
            || (cp >= 0x0660 && cp <= 0x0669)
            || (cp >= 0x06f0 && cp <= 0x06f9)
            || (cp >= 0x0966 && cp <= 0x096f)
            || (cp >= 0xff10 && cp <= 0xff19);
    };
    auto is_newline = [](uint32_t cp) { return cp == '\r' || cp == '\n'; };
    auto lower_ascii = [](char c) { return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c; };
    auto next_cp = [&](size_t p, uint32_t& cp, size_t& end) {
        size_t q = p, dummy = 0;
        if (!next_utf8(text, q, cp, dummy)) return false;
        end = q;
        return true;
    };

    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < text.size()) {
        if (text[pos] == '\'') {
            static const char* suffixes[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
            bool matched = false;
            for (const char* suf : suffixes) {
                size_t n = std::strlen(suf);
                if (pos + n > text.size()) continue;
                bool ok = true;
                for (size_t i = 0; i < n; i++)
                    if (lower_ascii(text[pos + i]) != lower_ascii(suf[i])) { ok = false; break; }
                if (ok) {
                    out.emplace_back(text.substr(pos, n));
                    pos += n;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }

        uint32_t cp = 0;
        size_t next = pos;
        if (!next_cp(pos, cp, next)) break;

        uint32_t qcp = cp;
        size_t qnext = next;
        if (!is_newline(cp) && !is_letter(cp) && !is_number(cp)) {
            uint32_t nl = 0; size_t after = qnext;
            if (next_cp(qnext, nl, after) && is_letter(nl)) {
                qcp = nl;
                qnext = after;
            }
        }
        if (is_letter(qcp)) {
            size_t end = qnext;
            while (end < text.size()) {
                uint32_t c = 0; size_t e = end;
                if (!next_cp(end, c, e) || !is_letter(c)) break;
                end = e;
            }
            out.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        if (is_number(cp)) {
            out.emplace_back(text.substr(pos, next - pos));
            pos = next;
            continue;
        }

        size_t punct = pos;
        if (cp == ' ') {
            uint32_t after_sp = 0; size_t after = next;
            if (next_cp(next, after_sp, after) && !is_unicode_space(after_sp) &&
                !is_letter(after_sp) && !is_number(after_sp))
                punct = next;
        }
        uint32_t pc = 0; size_t pe = punct;
        if (next_cp(punct, pc, pe) && !is_unicode_space(pc) && !is_letter(pc) &&
            !is_number(pc) && !is_newline(pc)) {
            size_t end = pe;
            while (end < text.size()) {
                uint32_t c = 0; size_t e = end;
                if (!next_cp(end, c, e) || is_unicode_space(c) || is_letter(c) ||
                    is_number(c) || is_newline(c))
                    break;
                end = e;
            }
            while (end < text.size()) {
                uint32_t c = 0; size_t e = end;
                if (!next_cp(end, c, e) || !is_newline(c)) break;
                end = e;
            }
            out.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        if (is_unicode_space(cp)) {
            size_t end = pos;
            while (end < text.size()) {
                uint32_t c = 0; size_t e = end;
                if (!next_cp(end, c, e) || !is_unicode_space(c)) break;
                end = e;
            }
            out.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        out.emplace_back(text.substr(pos, next - pos));
        pos = next;
    }
    return out;
}

std::string Qwen3VLTokenizer::pair_key(const std::string& a, const std::string& b) {
    std::string k;
    k.reserve(a.size() + 1 + b.size());
    k.append(a);
    k.push_back('\t');
    k.append(b);
    return k;
}

std::vector<std::string> Qwen3VLTokenizer::bpe_cached(const std::string& piece) const {
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = bpe_cache_.find(piece);
        if (it != bpe_cache_.end()) return it->second;
    }
    auto toks = bpe_piece(piece);
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (bpe_cache_.size() >= 16384)
        bpe_cache_.clear();
    return bpe_cache_.emplace(piece, std::move(toks)).first->second;
}

std::vector<std::string> Qwen3VLTokenizer::bpe_piece(const std::string& piece) const {
    std::vector<std::string> syms = utf8_chars(piece);
    if (syms.size() <= 1) return syms;
    while (syms.size() >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        int best_i = -1;
        for (int i = 0; i + 1 < (int)syms.size(); i++) {
            auto it = merges_rank_.find(pair_key(syms[i], syms[i + 1]));
            if (it != merges_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        syms[best_i] += syms[best_i + 1];
        syms.erase(syms.begin() + best_i + 1);
    }
    return syms;
}

bool Qwen3VLTokenizer::load(const std::string& vocab_path, const std::string& merges_path, std::string* error) {
    id_to_token_.clear();
    token_to_id_.clear();
    merges_rank_.clear();
    special_tokens_.clear();
    special_token_ids_.clear();
    special_id_set_.clear();
    bpe_cache_.clear();

    if (ends_with(vocab_path, ".json")) {
        std::ifstream ifs(vocab_path, std::ios::binary);
        if (!ifs) {
            if (error) *error = "failed to open vocab.json: " + vocab_path;
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string content = ss.str();
        JsonValue j;
        std::string jerr;
        if (!json_parse(content, j, &jerr) || !j.is_object()) {
            if (error) *error = "failed to parse vocab.json: " + jerr;
            return false;
        }
        int max_id = -1;
        for (const auto& kv : j.obj_val) {
            int id = (int)kv.second.as_int64(-1);
            if (id > max_id) max_id = id;
        }
        if (max_id < 0) {
            if (error) *error = "vocab.json has no valid token IDs";
            return false;
        }
        id_to_token_.resize((size_t)max_id + 1);
        token_to_id_.reserve(j.obj_val.size() * 2);
        for (const auto& kv : j.obj_val) {
            int id = (int)kv.second.as_int64(-1);
            if (id >= 0) {
                id_to_token_[id] = kv.first;
                token_to_id_[kv.first] = id;
            }
        }
    } else {
        std::ifstream ifs(vocab_path, std::ios::binary);
        if (!ifs) {
            if (error) *error = "failed to open vocab file: " + vocab_path;
            return false;
        }
        id_to_token_.reserve(151669);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            int id = (int)id_to_token_.size();
            token_to_id_.emplace(line, id);
            id_to_token_.push_back(std::move(line));
        }
    }

    // Load merges.txt
    {
        std::ifstream ifs(merges_path);
        if (!ifs) {
            if (error) *error = "failed to open merges.txt: " + merges_path;
            return false;
        }
        merges_rank_.reserve(160000);
        std::string line;
        int rank = 0;
        while (std::getline(ifs, line)) {
            line = trim_ws(line);
            if (line.empty() || line[0] == '#') continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string a = line.substr(0, sp);
            std::string b = trim_ws(line.substr(sp + 1));
            if (a.empty() || b.empty()) continue;
            merges_rank_.emplace(pair_key(a, b), rank++);
        }
    }

    init_byte_maps();

    // Register exact Qwen3-VL added special tokens in exact ID order (151643..151668)
    static const char* kSpecials[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>",
        "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
        "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
        "<tool_response>", "</tool_response>", "<think>", "</think>",
    };
    for (int idx = 0; idx < (int)(sizeof(kSpecials) / sizeof(kSpecials[0])); idx++) {
        const std::string tok = kSpecials[idx];
        const int expected_id = 151643 + idx;
        auto it = token_to_id_.find(tok);
        int id = -1;
        if (it != token_to_id_.end()) {
            id = it->second;
        } else {
            if ((int)id_to_token_.size() <= expected_id)
                id_to_token_.resize((size_t)expected_id + 1);
            id = expected_id;
            id_to_token_[id] = tok;
            token_to_id_[tok] = id;
        }
        special_tokens_.push_back(tok);
        special_token_ids_.push_back(id);
        special_id_set_.insert(id);
    }

    return true;
}

std::vector<int> Qwen3VLTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    ids.reserve(text.size() / 2 + 8);
    std::string buf;
    buf.reserve(text.size());

    auto flush = [&]() {
        if (buf.empty()) return;
        for (const std::string& piece : pretokenize_byte_level(buf)) {
            std::string enc = byte_encode(piece);
            const auto& toks = bpe_cached(enc);
            for (const std::string& t : toks) {
                auto it = token_to_id_.find(t);
                if (it != token_to_id_.end()) ids.push_back(it->second);
            }
        }
        buf.clear();
    };

    size_t i = 0, n = text.size();
    while (i < n) {
        int matched = -1;
        size_t matched_len = 0;
        for (size_t k = 0; k < special_tokens_.size(); k++) {
            const std::string& sp = special_tokens_[k];
            if (sp.size() > matched_len && i + sp.size() <= n && text.compare(i, sp.size(), sp) == 0) {
                matched = (int)k;
                matched_len = sp.size();
            }
        }
        if (matched >= 0) {
            flush();
            ids.push_back(special_token_ids_[matched]);
            i += matched_len;
        } else {
            buf.push_back(text[i++]);
        }
    }
    flush();
    return ids;
}

std::string Qwen3VLTokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
    std::string raw;
    for (int id : ids) {
        if (id < 0 || id >= (int)id_to_token_.size()) continue;
        if (skip_special_tokens && special_id_set_.count(id)) continue;
        raw += id_to_token_[id];
    }
    return byte_decode(raw);
}

} // namespace fibo2
