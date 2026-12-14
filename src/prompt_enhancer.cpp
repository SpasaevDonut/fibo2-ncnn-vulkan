#include "prompt_enhancer.h"

#include "fibo2_prompt.h"
#include "json.h"
#include "qwen3vl.h"
#include "tokenizer.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>

namespace fibo2 {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trim_copy(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) b++;
    while (e > b && std::isspace((unsigned char)s[e - 1])) e--;
    return s.substr(b, e - b);
}

void append_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
            break;
        }
    }
    out.push_back('"');
}

void pretty_json_impl(const JsonValue& v, std::string& out, int indent) {
    auto pad = [&](int n) { out.append((size_t)n, ' '); };
    switch (v.type) {
    case JsonValue::Type::Null:
        out += "null";
        return;
    case JsonValue::Type::Bool:
        out += v.bool_val ? "true" : "false";
        return;
    case JsonValue::Type::Number:
        out += json_dumps(v);
        return;
    case JsonValue::Type::String:
        append_json_escaped(out, v.str_val);
        return;
    case JsonValue::Type::Array: {
        if (v.arr_val.empty()) { out += "[]"; return; }
        bool all_scalar = true;
        for (const auto& e : v.arr_val) {
            if (e.is_object() || e.is_array()) { all_scalar = false; break; }
        }
        if (all_scalar && v.arr_val.size() <= 4) {
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); i++) {
                if (i) out += ", ";
                pretty_json_impl(v.arr_val[i], out, indent);
            }
            out.push_back(']');
            return;
        }
        out += "[\n";
        for (size_t i = 0; i < v.arr_val.size(); i++) {
            pad(indent + 2);
            pretty_json_impl(v.arr_val[i], out, indent + 2);
            if (i + 1 < v.arr_val.size()) out.push_back(',');
            out.push_back('\n');
        }
        pad(indent);
        out.push_back(']');
        return;
    }
    case JsonValue::Type::Object: {
        if (v.obj_val.empty()) { out += "{}"; return; }
        out += "{\n";
        for (size_t i = 0; i < v.obj_val.size(); i++) {
            pad(indent + 2);
            append_json_escaped(out, v.obj_val[i].first);
            out += ": ";
            pretty_json_impl(v.obj_val[i].second, out, indent + 2);
            if (i + 1 < v.obj_val.size()) out.push_back(',');
            out.push_back('\n');
        }
        pad(indent);
        out.push_back('}');
        return;
    }
    }
}

std::string json_pretty(const JsonValue& v) {
    std::string out;
    out.reserve(1024);
    pretty_json_impl(v, out, 0);
    return out;
}

// Strip <think>...</think> blocks produced by reasoning/thinking LLMs.
std::string strip_think_blocks(const std::string& raw) {
    std::string s = raw;
    for (;;) {
        size_t a = s.find("<think>");
        if (a == std::string::npos) break;
        size_t b = s.find("</think>", a + 7);
        if (b == std::string::npos) {
            s.erase(a);
            break;
        }
        s.erase(a, (b + 8) - a);
    }
    return trim_copy(s);
}

// Strip common llama.cpp CLI banners / EOF markers / markdown code fences.
std::string clean_llm_text(const std::string& raw) {
    std::string s = strip_think_blocks(raw);
    // Remove llama.cpp trailing "[end of text]" or "> " prompts if echoed
    const char* suffixes[] = {"[end of text]", "<|im_end|>", "<|endoftext|>"};
    for (const char* suf : suffixes) {
        size_t p = s.rfind(suf);
        if (p != std::string::npos && p + std::strlen(suf) + 8 >= s.size())
            s = trim_copy(s.substr(0, p));
    }
    // Strip wrapping ```...``` fences
    if (s.rfind("```", 0) == 0) {
        size_t nl = s.find('\n');
        if (nl != std::string::npos) {
            s = s.substr(nl + 1);
            size_t end_fence = s.rfind("```");
            if (end_fence != std::string::npos)
                s = s.substr(0, end_fence);
            s = trim_copy(s);
        }
    }
    return s;
}

// Replace curly/fullwidth quotes and CJK punctuation that multilingual LLMs occasionally emit.
std::string normalize_json_punctuation(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c = (unsigned char)s[i];
        if (c == 0xE2 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80) {
            unsigned char c2 = (unsigned char)s[i + 2];
            if (c2 == 0x9C || c2 == 0x9D || c2 == 0x9E) { // “ ” „
                out.push_back('"');
                i += 3;
                continue;
            }
            if (c2 == 0x98 || c2 == 0x99) { // ‘ ’
                out.push_back('\'');
                i += 3;
                continue;
            }
        }
        if (c == 0xEF && i + 2 < s.size() && (unsigned char)s[i + 1] == 0xBC) {
            unsigned char c2 = (unsigned char)s[i + 2];
            if (c2 == 0x9A) { out.push_back(':'); i += 3; continue; } // ：
            if (c2 == 0x8C) { out.push_back(','); i += 3; continue; } // ，
            if (c2 == 0x82) { out.push_back('"'); i += 3; continue; } // ＂
        }
        out.push_back(s[i++]);
    }
    return out;
}

// Extract the cleanest valid JSON object from LLM output and pretty-print it.
bool extract_and_format_json(const std::string& raw, std::string& out_pretty) {
    auto try_parse_from = [&](const std::string& text) -> bool {
        JsonValue parsed;
        if (json_parse(text, parsed) && parsed.is_object() && !parsed.obj_val.empty()) {
            out_pretty = json_pretty(parsed);
            return true;
        }
        // Scan for balanced top-level {...} candidates (prefer the last valid object)
        std::vector<std::string> candidates;
        bool in_str = false;
        bool esc = false;
        int depth = 0;
        size_t start = std::string::npos;
        for (size_t i = 0; i < text.size(); i++) {
            char c = text[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == '{') {
                if (depth == 0) start = i;
                depth++;
            } else if (c == '}' && depth > 0) {
                depth--;
                if (depth == 0 && start != std::string::npos) {
                    candidates.push_back(text.substr(start, i - start + 1));
                    start = std::string::npos;
                }
            }
        }
        for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
            JsonValue v;
            if (json_parse(*it, v) && v.is_object() && !v.obj_val.empty()) {
                out_pretty = json_pretty(v);
                return true;
            }
        }
        return false;
    };

    std::string cleaned = clean_llm_text(raw);
    if (try_parse_from(cleaned)) return true;
    std::string norm = normalize_json_punctuation(cleaned);
    return try_parse_from(norm);
}

std::string build_system_prompt(EnhanceMode mode, bool is_edit, int num_images, bool has_vision) {
    if (mode == EnhanceMode::VglJson) {
        if (is_edit) {
            std::string s =
                "You are an expert Bria Fibo 2.0 VGL prompt engineer for image editing. "
                "Inspect the user's edit request";
            if (has_vision) {
                s += (num_images > 1)
                    ? " and the attached reference images (<image_1>, <image_2>, ...)"
                    : " and the attached reference image";
            }
            s += ". Describe the actual subject, scene, and exact requested edit in a single compact single-line valid ASCII JSON object "
                 "(standard ASCII \" quotes and : colons, no newlines, no markdown). "
                 "Required keys: edit_instruction (specific concrete edit preserving unchanged subject, pose, and background) and "
                 "structured_caption (containing short_description, objects array of {description,location,shape_and_color,texture}, "
                 "background_setting, lighting {conditions,direction,shadows}, aesthetics {composition,color_scheme,mood_atmosphere}, "
                 "photographic_characteristics {depth_of_field,focus,camera_angle,lens_focal_length}, style_medium, artistic_style). "
                 "Fill every value specifically for the actual image and requested edit. Output compact ASCII JSON only.";
            return s;
        }
        return
            "You are an expert Bria Fibo 2.0 VGL prompt engineer. "
            "Expand the user's short prompt into a vivid, concrete Visual GenAI Language (VGL) JSON blueprint. "
            "Output ONLY a compact single-line valid ASCII JSON object (standard ASCII \" quotes and : colons, no newlines, no markdown). "
            "Required keys: short_description, objects (array of {description,location,relative_size,shape_and_color,texture,appearance_details}), "
            "background_setting, lighting {conditions,direction,shadows}, aesthetics {composition,color_scheme,mood_atmosphere}, "
            "photographic_characteristics {depth_of_field,focus,camera_angle,lens_focal_length}, style_medium, context, artistic_style. "
            "Fill every value with specific, vivid visual details matching the user's prompt. Output compact ASCII JSON only.";
    }

    // RichText mode
    if (is_edit) {
        return
            "You are an expert image editing prompt writer for Bria Fibo 2.0. "
            "Rewrite the user's edit request into one clear, detailed, unambiguous editing instruction "
            "that specifies exact visual changes (materials, colors, lighting, placement) while explicitly "
            "preserving unchanged subjects, pose, perspective, and background. "
            "Output ONLY the final rewritten instruction in 1-3 concise sentences, with no preamble or quotes.";
    }
    return
        "You are an expert image generation prompt writer for Bria Fibo 2.0. "
        "Expand the user's short idea into a vivid, concrete, photographic/artistic description covering subject details, "
        "composition, environment, lighting, color palette, lens/camera feel, and textures. "
        "Output ONLY the enhanced prompt as 1 compact paragraph (3-5 sentences), with no preamble, bullet points, or quotes.";
}

std::string build_user_prompt(const std::string& prompt, EnhanceMode mode, bool is_edit, int num_images) {
    if (is_edit) {
        std::string s;
        if (num_images > 1)
            s = "Edit request using " + std::to_string(num_images) + " reference images (<image_1>..<image_" + std::to_string(num_images) + ">): ";
        else
            s = "Edit request: ";
        s += prompt;
        if (mode == EnhanceMode::VglJson)
            s += "\nRespond with the complete Fibo 2.0 VGL JSON object only.";
        return s;
    }
    if (mode == EnhanceMode::VglJson)
        return "Create the Fibo 2.0 VGL JSON blueprint for this prompt: " + prompt;
    return "Expand this image prompt: " + prompt;
}

// Parse shell-like argument string into argv tokens (respects single/double quotes and backslash escapes).
std::vector<std::string> split_extra_args(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    bool in_single = false, in_double = false, has_tok = false;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (in_single) {
            if (c == '\'') in_single = false;
            else cur.push_back(c);
        } else if (in_double) {
            if (c == '"') in_double = false;
            else if (c == '\\' && i + 1 < s.size()) cur.push_back(s[++i]);
            else cur.push_back(c);
        } else {
            if (std::isspace((unsigned char)c)) {
                if (has_tok) {
                    out.push_back(std::move(cur));
                    cur.clear();
                    has_tok = false;
                }
            } else if (c == '\'') {
                in_single = true;
                has_tok = true;
            } else if (c == '"') {
                in_double = true;
                has_tok = true;
            } else if (c == '\\' && i + 1 < s.size()) {
                cur.push_back(s[++i]);
                has_tok = true;
            } else {
                cur.push_back(c);
                has_tok = true;
            }
        }
    }
    if (has_tok) out.push_back(std::move(cur));
    return out;
}

std::string find_executable_in_path(const std::string& name) {
    if (name.empty()) return "";
    if (name.find('/') != std::string::npos) {
        return ::access(name.c_str(), X_OK) == 0 ? name : "";
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return "";
    std::istringstream iss(path_env);
    std::string dir;
    while (std::getline(iss, dir, ':')) {
        if (dir.empty()) dir = ".";
        std::string cand = dir + "/" + name;
        if (::access(cand.c_str(), X_OK) == 0)
            return cand;
    }
    return "";
}

struct TempFilesGuard {
    std::vector<std::string> paths;
    ~TempFilesGuard() {
        std::error_code ec;
        for (const auto& p : paths)
            fs::remove(p, ec);
    }
};

bool run_llama_cpp_enhancer(const EnhanceConfig& ecfg,
                            const std::string& prompt,
                            const std::vector<RgbImage>& input_images,
                            EnhanceResult& out,
                            const std::function<void(const std::string&, float)>& progress_cb,
                            const std::atomic<bool>* cancel_flag,
                            std::string* error) {
    const auto t0 = Clock::now();
    const bool is_edit = !input_images.empty();
    const bool want_vision = is_edit && !ecfg.llama_mmproj.empty();

    std::string bin_path = ecfg.llama_bin;
    if (bin_path.empty()) {
        if (want_vision) bin_path = find_executable_in_path("llama-mtmd-cli");
        if (bin_path.empty()) bin_path = find_executable_in_path("llama-cli");
        if (bin_path.empty()) bin_path = find_executable_in_path("llama-completion");
    } else {
        std::string resolved = find_executable_in_path(bin_path);
        if (!resolved.empty()) bin_path = resolved;
    }
    if (bin_path.empty() || ::access(bin_path.c_str(), X_OK) != 0) {
        if (error) *error = "llama.cpp binary not found or not executable: '" +
                            (ecfg.llama_bin.empty() ? std::string("llama-cli / llama-mtmd-cli") : ecfg.llama_bin) + "'";
        return false;
    }
    std::error_code ec;
    if (ecfg.llama_model.empty() || !fs::is_regular_file(ecfg.llama_model, ec)) {
        if (error) *error = "llama.cpp GGUF model not found: '" + ecfg.llama_model + "'";
        return false;
    }
    if (want_vision && !fs::is_regular_file(ecfg.llama_mmproj, ec)) {
        if (error) *error = "llama.cpp mmproj file not found: '" + ecfg.llama_mmproj + "'";
        return false;
    }

    TempFilesGuard tmp_guard;
    if (want_vision) {
        static std::atomic<uint64_t> g_tmp_seq{1};
        const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const pid_t self_pid = ::getpid();
        const size_t max_imgs = std::min<size_t>(input_images.size(), 4);
        for (size_t i = 0; i < max_imgs; i++) {
            RgbImage thumb = input_images[i];
            int ms = std::max(thumb.width, thumb.height);
            if (ms > 768) {
                double sc = 768.0 / ms;
                int rw = std::max(16, (int)std::lround(thumb.width * sc));
                int rh = std::max(16, (int)std::lround(thumb.height * sc));
                RgbImage resized;
                if (resize_rgb_bicubic(input_images[i], rw, rh, resized))
                    thumb = std::move(resized);
            }
            std::string tp = "/tmp/fibo2_enh_" + std::to_string((long)self_pid) + "_" +
                             std::to_string((unsigned long long)seq) + "_" + std::to_string(i) + ".png";
            if (!save_rgb_image(tp, thumb)) {
                if (error) *error = "Failed to stage temporary image for llama.cpp vision";
                return false;
            }
            tmp_guard.paths.push_back(tp);
        }
    }

    const std::string sys_prompt = build_system_prompt(ecfg.mode, is_edit, (int)input_images.size(), want_vision);
    std::string user_prompt = build_user_prompt(prompt, ecfg.mode, is_edit, (int)input_images.size());
    if (want_vision) {
        // llama-mtmd-cli uses <__media__> placeholders in -p for each --image
        std::string media_prefix;
        for (size_t i = 0; i < tmp_guard.paths.size(); i++)
            media_prefix += "<__media__>\n";
        user_prompt = media_prefix + user_prompt;
    }

    const std::string bin_name = to_lower_copy(fs::path(bin_path).filename().string());
    const bool is_mtmd = (bin_name.find("mtmd") != std::string::npos || bin_name.find("llava") != std::string::npos);

    std::vector<std::string> argv_str;
    argv_str.push_back(bin_path);
    argv_str.push_back("-m");
    argv_str.push_back(ecfg.llama_model);
    if (want_vision) {
        argv_str.push_back("--mmproj");
        argv_str.push_back(ecfg.llama_mmproj);
        for (const auto& ip : tmp_guard.paths) {
            argv_str.push_back("--image");
            argv_str.push_back(ip);
        }
    }
    argv_str.push_back("-n");
    argv_str.push_back(std::to_string(std::max(32, std::min(4096, ecfg.max_tokens))));
    {
        char tbuf[32];
        std::snprintf(tbuf, sizeof(tbuf), "%.3g", std::max(0.0f, ecfg.temperature));
        argv_str.push_back("--temp");
        argv_str.push_back(tbuf);
    }
    argv_str.push_back("--top-p");
    argv_str.push_back("0.9");
    if (ecfg.seed != 0) {
        argv_str.push_back("-s");
        argv_str.push_back(std::to_string((unsigned long long)ecfg.seed));
    }
    if (!is_mtmd) {
        argv_str.push_back("--no-display-prompt");
    }
    argv_str.push_back("--log-disable");
    argv_str.push_back("-sys");
    argv_str.push_back(sys_prompt);
    argv_str.push_back("-p");
    argv_str.push_back(user_prompt);

    for (const auto& extra : split_extra_args(ecfg.llama_args))
        argv_str.push_back(extra);

    if (progress_cb)
        progress_cb("Running " + fs::path(bin_path).filename().string() + " (" + fs::path(ecfg.llama_model).filename().string() + ")...", 0.15f);

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
        if (err_pipe[0] >= 0) { ::close(err_pipe[0]); ::close(err_pipe[1]); }
        if (error) *error = "pipe() failed launching llama.cpp";
        return false;
    }

    std::vector<char*> c_argv;
    c_argv.reserve(argv_str.size() + 1);
    for (auto& a : argv_str) c_argv.push_back(const_cast<char*>(a.c_str()));
    c_argv.push_back(nullptr);

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        if (error) *error = "fork() failed launching llama.cpp";
        return false;
    }
    if (pid == 0) {
        // Child: redirect stdin -> /dev/null (guarantees single-turn exit on EOF), stdout/stderr -> pipes
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        ::execvp(c_argv[0], c_argv.data());
        ::_exit(127);
    }

    // Parent
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    ::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    ::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    std::string stdout_buf;
    std::string stderr_buf;
    bool out_eof = false, err_eof = false;
    bool cancelled = false;
    bool timed_out = false;
    constexpr double kTimeoutSec = 180.0;
    char rbuf[4096];

    while (!out_eof || !err_eof) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            cancelled = true;
            ::kill(pid, SIGTERM);
            break;
        }
        double elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
        if (elapsed_s > kTimeoutSec) {
            timed_out = true;
            ::kill(pid, SIGTERM);
            break;
        }

        struct pollfd pfds[2];
        int nfds = 0;
        if (!out_eof) { pfds[nfds].fd = out_pipe[0]; pfds[nfds].events = POLLIN; nfds++; }
        if (!err_eof) { pfds[nfds].fd = err_pipe[0]; pfds[nfds].events = POLLIN; nfds++; }
        int pr = ::poll(pfds, nfds, 50);
        if (pr <= 0) continue;

        for (int i = 0; i < nfds; i++) {
            if (pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                ssize_t n = ::read(pfds[i].fd, rbuf, sizeof(rbuf));
                if (n > 0) {
                    if (pfds[i].fd == out_pipe[0]) {
                        if (stdout_buf.size() < 2 * 1024 * 1024)
                            stdout_buf.append(rbuf, (size_t)n);
                    } else {
                        if (stderr_buf.size() < 256 * 1024)
                            stderr_buf.append(rbuf, (size_t)n);
                    }
                } else if (n == 0) {
                    if (pfds[i].fd == out_pipe[0]) out_eof = true;
                    else err_eof = true;
                }
            }
        }
    }

    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    if (cancelled || timed_out) {
        // Give child 500ms after SIGTERM, then SIGKILL so we never leave a hung process
        bool reaped = false;
        for (int i = 0; i < 10; i++) {
            if (::waitpid(pid, &status, WNOHANG) == pid) { reaped = true; break; }
            usleep(50000);
        }
        if (!reaped) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
        }
        if (error) *error = cancelled ? "Enhancement cancelled" : "llama.cpp timed out after 180s";
        return false;
    }

    ::waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        std::string tail = trim_copy(stderr_buf);
        if (tail.size() > 400) tail = tail.substr(tail.size() - 400);
        if (error) {
            *error = "llama.cpp exited with code " + std::to_string(code) +
                     (tail.empty() ? "" : (": " + tail));
        }
        return false;
    }

    out.raw_output = stdout_buf;
    out.backend_used = "llama.cpp";
    out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    out.generated_tokens = (int)(stdout_buf.size() / 4);

    if (ecfg.mode == EnhanceMode::VglJson) {
        if (!extract_and_format_json(stdout_buf, out.enhanced_prompt)) {
            // Fall back cleanly to cleaned text if model returned non-JSON
            out.enhanced_prompt = clean_llm_text(stdout_buf);
        }
    } else {
        out.enhanced_prompt = clean_llm_text(stdout_buf);
    }

    if (out.enhanced_prompt.empty()) {
        if (error) *error = "llama.cpp returned empty output";
        return false;
    }
    return true;
}

bool run_builtin_enhancer(const ModelPaths& paths,
                          const RuntimeConfig& rcfg,
                          const EnhanceConfig& ecfg,
                          const std::string& prompt,
                          const std::vector<RgbImage>& input_images,
                          EnhanceResult& out,
                          const Qwen3VLTokenizer* shared_tokenizer,
                          const std::function<void(const std::string&, float)>& progress_cb,
                          const std::atomic<bool>* cancel_flag,
                          std::string* error) {
    const auto t0 = Clock::now();
    const bool is_edit = !input_images.empty();

    std::unique_ptr<Qwen3VLTokenizer> local_tok;
    const Qwen3VLTokenizer* tok = shared_tokenizer;
    if (!tok) {
        local_tok.reset(new Qwen3VLTokenizer());
        if (!local_tok->load(paths.tokenizer_vocab, paths.tokenizer_merges, error))
            return false;
        tok = local_tok.get();
    }

    // Prepare edit images for Qwen3-VL Vision Encoder when editing
    std::vector<PreparedEditImage> edit_images;
    if (is_edit) {
        int dummy_w = 0, dummy_h = 0;
        std::vector<RgbImage> limited(input_images.begin(),
                                      input_images.begin() + std::min<size_t>(input_images.size(), 4));
        if (!prepare_fibo2_edit_images(limited, dummy_w, dummy_h, edit_images)) {
            if (error) *error = "Failed to prepare reference image(s) for vision enhancement";
            return false;
        }
    }

    const std::string sys_prompt = build_system_prompt(ecfg.mode, is_edit, (int)edit_images.size(), is_edit);
    std::string user_body;
    if (is_edit) {
        for (size_t i = 0; i < edit_images.size(); i++) {
            if (edit_images.size() > 1)
                user_body += "<image_" + std::to_string(i + 1) + ">: ";
            user_body += "<|vision_start|><|image_pad|><|vision_end|>\n";
        }
    }
    user_body += build_user_prompt(prompt, ecfg.mode, is_edit, (int)edit_images.size());

    // Force immediate JSON object start when generating VGL JSON (prevents chatty preambles!)
    const bool prefill_brace = (ecfg.mode == EnhanceMode::VglJson);
    std::string chat =
        "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n"
        "<|im_start|>user\n" + user_body + "<|im_end|>\n"
        "<|im_start|>assistant\n" + (prefill_brace ? "{" : "");

    std::vector<int> raw_ids = tok->encode(chat);
    // Expand <|image_pad|> tokens to exact merged_tokens per image
    std::vector<int> prompt_ids;
    if (!edit_images.empty()) {
        prompt_ids.reserve(raw_ids.size() + edit_images.size() * 512);
        size_t img_idx = 0;
        for (int id : raw_ids) {
            if (id == kTokenImagePad && img_idx < edit_images.size()) {
                int cnt = edit_images[img_idx++].merged_tokens;
                for (int k = 0; k < cnt; k++) prompt_ids.push_back(kTokenImagePad);
            } else {
                prompt_ids.push_back(id);
            }
        }
    } else {
        prompt_ids = std::move(raw_ids);
    }

    if (progress_cb)
        progress_cb(is_edit ? "Enhancing prompt with built-in Qwen3-VL (vision + autoregressive)..."
                            : "Enhancing prompt with built-in Qwen3-VL (autoregressive)...", 0.10f);

    Qwen3VLGenParams gp;
    gp.max_new_tokens = std::max(64, std::min(1536, ecfg.max_tokens));
    gp.temperature = ecfg.temperature;
    gp.top_p = 0.9f;
    gp.top_k = 40;
    gp.repetition_penalty = 1.05f;
    gp.seed = ecfg.seed;
    gp.stop_on_json_close = prefill_brace;
    gp.json_initial_depth = prefill_brace ? 1 : 0;

    std::string gen_text;
    int gen_toks = 0;
    double gen_ms = 0.0;
    auto tok_cb = [&](int done, int total) {
        if (progress_cb) {
            float frac = 0.15f + 0.80f * std::min(1.0f, (float)done / (float)std::max(1, total));
            progress_cb("Generating enhanced prompt (" + std::to_string(done) + " tokens)...", frac);
        }
    };
    if (!qwen3vl_generate_text(paths.te_path, rcfg, *tok, prompt_ids, edit_images, gp,
                               gen_text, &gen_toks, &gen_ms, tok_cb, cancel_flag, error))
        return false;

    const std::string full_text = prefill_brace ? ("{" + gen_text) : gen_text;
    out.raw_output = full_text;
    out.backend_used = "builtin";
    out.generated_tokens = gen_toks;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    if (ecfg.mode == EnhanceMode::VglJson) {
        if (!extract_and_format_json(full_text, out.enhanced_prompt))
            out.enhanced_prompt = clean_llm_text(full_text);
    } else {
        out.enhanced_prompt = clean_llm_text(full_text);
    }

    if (out.enhanced_prompt.empty()) {
        if (error) *error = "Built-in Qwen3-VL returned empty output";
        return false;
    }
    return true;
}

} // namespace

EnhanceBackend parse_enhance_backend(const std::string& s) {
    std::string l = to_lower_copy(s);
    if (l == "llama" || l == "llama.cpp" || l == "llamacpp" || l == "gguf")
        return EnhanceBackend::LlamaCpp;
    if (l == "builtin" || l == "qwen" || l == "qwen3vl" || l == "native")
        return EnhanceBackend::Builtin;
    return EnhanceBackend::Auto;
}

EnhanceMode parse_enhance_mode(const std::string& s) {
    std::string l = to_lower_copy(s);
    if (l == "text" || l == "rich" || l == "richtext" || l == "plain")
        return EnhanceMode::RichText;
    return EnhanceMode::VglJson;
}

const char* enhance_backend_name(EnhanceBackend b) {
    switch (b) {
    case EnhanceBackend::Builtin:  return "builtin";
    case EnhanceBackend::LlamaCpp: return "llama";
    default:                       return "auto";
    }
}

const char* enhance_mode_name(EnhanceMode m) {
    return m == EnhanceMode::RichText ? "text" : "vgl";
}

bool enhance_fibo2_prompt(const ModelPaths& paths,
                          const RuntimeConfig& rcfg,
                          const EnhanceConfig& ecfg,
                          const std::string& prompt,
                          const std::vector<RgbImage>& input_images,
                          EnhanceResult& out,
                          const Qwen3VLTokenizer* shared_tokenizer,
                          const std::function<void(const std::string&, float)>& progress_cb,
                          const std::atomic<bool>* cancel_flag,
                          std::string* error) {
    out = EnhanceResult{};
    if (trim_copy(prompt).empty()) {
        if (error) *error = "Prompt is empty";
        return false;
    }

    EnhanceBackend chosen = ecfg.backend;
    if (chosen == EnhanceBackend::Auto) {
        chosen = !ecfg.llama_model.empty() ? EnhanceBackend::LlamaCpp : EnhanceBackend::Builtin;
    }

    if (chosen == EnhanceBackend::LlamaCpp) {
        return run_llama_cpp_enhancer(ecfg, prompt, input_images, out, progress_cb, cancel_flag, error);
    }
    return run_builtin_enhancer(paths, rcfg, ecfg, prompt, input_images, out, shared_tokenizer, progress_cb, cancel_flag, error);
}

} // namespace fibo2
