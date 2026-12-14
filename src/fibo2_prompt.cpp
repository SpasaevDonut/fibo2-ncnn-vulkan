#include "fibo2_prompt.h"
#include "json.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace fibo2 {
namespace {

const char* kVisionMarker = "<|vision_start|><|image_pad|><|vision_end|>";
const char* kNullCaptionBody =
    "{\"short_description\":\"\",\"objects\":[],\"background_setting\":\"\","
    "\"lighting\":{},\"aesthetics\":{},\"photographic_characteristics\":{},"
    "\"style_medium\":\"\",\"context\":\"\",\"artistic_style\":\"\"}";

std::string wrap_chat_template(const std::string& body) {
    if (body.compare(0, 12, "<|im_start|>") == 0)
        return body;
    return std::string("<|im_start|>user\n") + body + "<|im_end|>\n<|im_start|>assistant\n";
}

bool is_score_key(const std::string& k) {
    return k == "aesthetic_score" || k == "preference_score";
}

bool is_empty_json(const JsonValue& v) {
    switch (v.type) {
    case JsonValue::Type::Null: return true;
    case JsonValue::Type::Number: return std::isnan(v.num_val);
    case JsonValue::Type::String: return v.str_val.empty();
    case JsonValue::Type::Array: return v.arr_val.empty();
    case JsonValue::Type::Object: return v.obj_val.empty();
    default: return false;
    }
}

JsonValue clean_json(const JsonValue& v) {
    if (v.is_object()) {
        JsonValue out = JsonValue::make_object();
        for (const auto& kv : v.obj_val) {
            JsonValue cv = clean_json(kv.second);
            if (!is_empty_json(cv))
                out.set(kv.first, std::move(cv));
        }
        return out;
    }
    if (v.is_array()) {
        JsonValue out = JsonValue::make_array();
        for (const auto& e : v.arr_val) {
            JsonValue ce = clean_json(e);
            if (!is_empty_json(ce))
                out.arr_val.push_back(std::move(ce));
        }
        return out;
    }
    return v;
}

// Matches comfy/text_encoders/fibo2.py parse_prompt()
struct ParsedPrompt {
    bool is_json_caption = false;
    JsonValue caption;       // valid if is_json_caption
    bool has_text_caption = false;
    std::string text_caption;
    bool has_instruction = false;
    std::string instruction;
};

ParsedPrompt parse_fibo2_prompt(const std::string& prompt) {
    ParsedPrompt res;
    JsonValue j;
    if (!json_parse(prompt, j) || !j.is_object()) {
        res.has_text_caption = true;
        res.text_caption = prompt;
        return res;
    }

    if (JsonValue* inst = j.find("edit_instruction")) {
        if (inst->is_string() && !inst->str_val.empty()) {
            res.has_instruction = true;
            res.instruction = inst->str_val;
        }
        j.erase("edit_instruction");
    }

    if (JsonValue* sc = j.find("structured_caption")) {
        JsonValue inner = *sc;
        if (!inner.is_object()) {
            if (inner.is_string() && !inner.str_val.empty()) {
                res.has_text_caption = true;
                res.text_caption = inner.str_val;
            }
            return res;
        }
        j = std::move(inner);
    }

    // Record original key set before cleaning
    bool exactly_short_and_text = (j.obj_val.size() == 2 && j.contains("short_description") && j.contains("text_render"));

    // Strip aesthetic_score and preference_score at top level and 1 level inside dicts
    JsonValue stripped = JsonValue::make_object();
    for (const auto& kv : j.obj_val) {
        if (is_score_key(kv.first)) continue;
        if (kv.second.is_object()) {
            JsonValue sub = JsonValue::make_object();
            for (const auto& skv : kv.second.obj_val) {
                if (!is_score_key(skv.first)) sub.set(skv.first, skv.second);
            }
            stripped.set(kv.first, std::move(sub));
        } else {
            stripped.set(kv.first, kv.second);
        }
    }

    JsonValue cleaned = clean_json(stripped);
    if (exactly_short_and_text) {
        JsonValue kept = JsonValue::make_object();
        const JsonValue* sd = cleaned.find("short_description");
        const JsonValue* tr = cleaned.find("text_render");
        kept.set("short_description", sd ? *sd : JsonValue::make_string(""));
        kept.set("text_render", tr ? *tr : JsonValue::make_array());
        cleaned = std::move(kept);
    }

    if (!is_empty_json(cleaned)) {
        res.is_json_caption = true;
        res.caption = std::move(cleaned);
    }
    return res;
}

std::string trim_copy(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) b++;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) e--;
    return s.substr(b, e - b);
}

std::vector<int> expand_image_pads(const std::vector<int>& raw_ids,
                                   const std::vector<PreparedEditImage>& edit_images) {
    if (edit_images.empty()) return raw_ids;
    std::vector<int> out;
    out.reserve(raw_ids.size() + edit_images.size() * 512);
    size_t img_idx = 0;
    for (int id : raw_ids) {
        if (id == kTokenImagePad && img_idx < edit_images.size()) {
            int cnt = edit_images[img_idx++].merged_tokens;
            for (int k = 0; k < cnt; k++) out.push_back(kTokenImagePad);
        } else {
            out.push_back(id);
        }
    }
    return out;
}

} // namespace

std::pair<int, int> fibo2_trained_size(double aspect_ratio) {
    constexpr int area = 1024 * 1024;
    auto best_key = std::make_tuple(std::numeric_limits<double>::infinity(), std::numeric_limits<int>::max(), 0);
    int best_w = 1024, best_h = 1024;
    for (int w = 64; w < 2 * area / 64; w += 16) {
        int h_min = std::max(64, 16 * (int)std::ceil(0.9 * area / (double)w / 16.0));
        int h_max = 16 * (int)std::floor(1.1 * area / (double)w / 16.0);
        for (int h = h_min; h <= h_max; h += 16) {
            double crop_loss = 1.0 - std::min(((double)w / h) / aspect_ratio, aspect_ratio * ((double)h / w));
            double crop_rounded = std::round(crop_loss * 1e9) / 1e9;
            int area_diff = std::abs(w * h - area);
            auto key = std::make_tuple(crop_rounded, area_diff, -w);
            if (key < best_key) {
                best_key = key;
                best_w = w;
                best_h = h;
            }
        }
    }
    return {best_w, best_h};
}

std::pair<int, int> qwen3vl_smart_resize(int height, int width, int factor, int min_pixels, int max_pixels) {
    auto round_by_factor = [factor](double v) { return (int)std::lround(v / factor) * factor; };
    auto floor_by_factor = [factor](double v) { return (int)std::floor(v / factor) * factor; };
    auto ceil_by_factor = [factor](double v) { return (int)std::ceil(v / factor) * factor; };

    int h_bar = std::max(factor, round_by_factor((double)height));
    int w_bar = std::max(factor, round_by_factor((double)width));
    if ((int64_t)h_bar * w_bar > max_pixels) {
        double beta = std::sqrt((double)height * width / (double)max_pixels);
        h_bar = std::max(factor, floor_by_factor((double)height / beta));
        w_bar = std::max(factor, floor_by_factor((double)width / beta));
    } else if ((int64_t)h_bar * w_bar < min_pixels) {
        double beta = std::sqrt((double)min_pixels / ((double)height * width));
        h_bar = std::max(factor, ceil_by_factor((double)height * beta));
        w_bar = std::max(factor, ceil_by_factor((double)width * beta));
    }
    return {h_bar, w_bar};
}

bool prepare_fibo2_edit_images(const std::vector<RgbImage>& raw_images,
                               int& width, int& height,
                               std::vector<PreparedEditImage>& out_images) {
    out_images.clear();
    if (raw_images.empty()) {
        if (width <= 0) width = 1024;
        if (height <= 0) height = 1024;
        width = std::max(16, width / 16 * 16);
        height = std::max(16, height / 16 * 16);
        return true;
    }

    auto def = fibo2_trained_size((double)raw_images[0].width / raw_images[0].height);
    if (width <= 0) width = def.first;
    if (height <= 0) height = def.second;
    width = std::max(16, width / 16 * 16);
    height = std::max(16, height / 16 * 16);

    out_images.resize(raw_images.size());
    for (size_t i = 0; i < raw_images.size(); i++) {
        int tw = width, th = height;
        if (raw_images.size() > 1) {
            auto sz = fibo2_trained_size((double)raw_images[i].width / raw_images[i].height);
            tw = sz.first;
            th = sz.second;
        }
        PreparedEditImage& dst = out_images[i];
        if (!resize_crop_center_lanczos(raw_images[i], tw, th, dst.vae_image))
            return false;

        // Thumbnail to max side 768 (matches comfy/text_encoders/fibo2.py thumbnail())
        RgbImage thumb = dst.vae_image;
        int max_side = std::max(thumb.width, thumb.height);
        if (max_side > 768) {
            double sc = 768.0 / max_side;
            int rw = std::max(1, (int)std::lround(thumb.width * sc));
            int rh = std::max(1, (int)std::lround(thumb.height * sc));
            if (!resize_rgb_bicubic(dst.vae_image, rw, rh, thumb))
                return false;
        }
        auto [vh, vw] = qwen3vl_smart_resize(thumb.height, thumb.width, 32, 3136, 1605632);
        if (!resize_rgb_bicubic(thumb, vw, vh, dst.vision_image))
            return false;
        dst.grid_h = vh / 16;
        dst.grid_w = vw / 16;
        dst.merged_tokens = (dst.grid_h / 2) * (dst.grid_w / 2);
    }
    return true;
}

std::vector<int> tokenize_fibo2_positive(const Qwen3VLTokenizer& tokenizer,
                                         const std::string& prompt,
                                         const std::vector<PreparedEditImage>& edit_images) {
    if (trim_copy(prompt).empty()) {
        return tokenizer.encode(wrap_chat_template(kNullCaptionBody));
    }

    ParsedPrompt parsed = parse_fibo2_prompt(prompt);
    std::string body;

    if (!edit_images.empty()) {
        std::string instruction = parsed.has_instruction ? parsed.instruction : prompt;
        bool use_caption = parsed.has_instruction && (parsed.is_json_caption || parsed.has_text_caption);

        JsonValue edit = JsonValue::make_object();
        if (edit_images.size() == 1) {
            edit.set("image", JsonValue::make_string(kVisionMarker));
        } else {
            for (size_t k = 0; k < edit_images.size(); k++) {
                edit.set("image_" + std::to_string(k + 1), JsonValue::make_string(kVisionMarker));
            }
        }
        if (use_caption) {
            if (parsed.is_json_caption)
                edit.set("structured_caption", parsed.caption);
            else
                edit.set("structured_caption", JsonValue::make_string(parsed.text_caption));
        }
        edit.set("edit_instruction", JsonValue::make_string(instruction));
        body = json_dumps(edit);
    } else {
        if (parsed.is_json_caption)
            body = json_dumps(parsed.caption);
        else if (parsed.has_text_caption)
            body = parsed.text_caption;
        else
            body = "{}";
    }

    std::vector<int> raw_ids = tokenizer.encode(wrap_chat_template(body));
    return expand_image_pads(raw_ids, edit_images);
}

std::vector<int> tokenize_fibo2_negative(const Qwen3VLTokenizer& tokenizer,
                                         const std::string& negative_prompt) {
    if (trim_copy(negative_prompt).empty())
        return tokenizer.encode(wrap_chat_template(kNullCaptionBody));
    return tokenizer.encode(wrap_chat_template(negative_prompt));
}

} // namespace fibo2
