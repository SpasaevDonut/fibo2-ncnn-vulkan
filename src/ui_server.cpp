#include "ui_server.h"

#include "image_io.h"
#include "json.h"
#include "lora.h"
#include "ui_html.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fibo2 {

namespace {

namespace fs = std::filesystem;

std::atomic<bool> g_stop_server{false};

void handle_signal(int) {
    g_stop_server.store(true, std::memory_order_relaxed);
}

bool send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) return false;
        p += n;
        len -= (size_t)n;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_response(int fd, int status, const char* status_text,
                        const char* content_type, const void* body, size_t body_len) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    if (!send_str(fd, h)) return;
    if (body && body_len > 0) send_all(fd, body, body_len);
}

void send_json(int fd, int status, const JsonValue& v) {
    std::string s = json_dumps(v);
    send_http_response(fd, status, status == 200 ? "OK" : (status == 400 ? "Bad Request" : (status == 404 ? "Not Found" : (status == 409 ? "Conflict" : "Error"))),
                       "application/json; charset=utf-8", s.data(), s.size());
}

bool is_safe_filename(const std::string& name) {
    if (name.empty() || name.size() > 160) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.'))
            return false;
    }
    return true;
}

bool decode_base64_image(const std::string& input, std::vector<uint8_t>& out) {
    out.clear();
    size_t start = 0;
    size_t comma = input.find(',');
    if (comma != std::string::npos && comma < 64 && input.compare(0, 5, "data:") == 0)
        start = comma + 1;

    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };

    out.reserve((input.size() - start) * 3 / 4);
    uint32_t val = 0;
    int valb = -8;
    for (size_t i = start; i < input.size(); i++) {
        unsigned char c = (unsigned char)input[i];
        int8_t d = kDec[c];
        if (d == -1) continue;
        if (d == -2) break;
        val = (val << 6) | (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    struct timeval tv;
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    struct timeval stv;
    stv.tv_sec = 15;
    stv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, (size_t)n);
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 65536 && header_end == std::string::npos) return false;
    }

    const std::string hdrs = raw.substr(0, header_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string version;
        if (!(iss >> req.method >> req.path >> version)) return false;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path = req.path.substr(0, q);
    }

    size_t content_length = 0;
    {
        std::istringstream hss(hdrs);
        std::string line;
        std::getline(hss, line);
        while (std::getline(hss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t col = line.find(':');
            if (col == std::string::npos) continue;
            std::string k = line.substr(0, col);
            for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
            if (k == "content-length") {
                std::string v = line.substr(col + 1);
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            }
        }
    }

    constexpr size_t kMaxBody = 128ull * 1024 * 1024;
    if (content_length > kMaxBody) return false;

    req.body = raw.substr(header_end + 4);
    req.body.reserve(content_length);
    while (req.body.size() < content_length) {
        size_t want = std::min(sizeof(buf), content_length - req.body.size());
        ssize_t n = ::recv(fd, buf, want, 0);
        if (n <= 0) return false;
        req.body.append(buf, (size_t)n);
    }
    if (req.body.size() > content_length)
        req.body.resize(content_length);
    return true;
}

std::string make_timestamp_id() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm_val{};
    localtime_r(&tt, &tm_val);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d_%03lld",
                  tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday,
                  tm_val.tm_hour, tm_val.tm_min, tm_val.tm_sec, (long long)ms);
    return buf;
}

std::string read_file_str(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct SseEvent {
    uint64_t seq = 0;
    std::string type;
    std::string json_data;
};

struct StudioState {
    ModelPaths paths;
    RuntimeConfig rcfg;
    UiServerConfig ucfg;
    Fibo2Pipeline pipeline;

    std::mutex mu;
    std::condition_variable cv;
    bool busy = false;
    std::thread worker;
    std::atomic<int> active_clients{0};
    std::string current_job_id;
    ProgressEvent last_progress;
    std::atomic<bool> cancel_flag{false};
    uint64_t next_seq = 1;
    std::deque<SseEvent> events;

    StudioState(const ModelPaths& p, const RuntimeConfig& r, const UiServerConfig& u)
        : paths(p), rcfg(r), ucfg(u), pipeline(p, r) {}

    ~StudioState() {
        if (worker.joinable()) worker.join();
    }

    void push_event(const std::string& type, const JsonValue& payload) {
        std::lock_guard<std::mutex> lk(mu);
        SseEvent ev;
        ev.seq = next_seq++;
        ev.type = type;
        ev.json_data = json_dumps(payload);
        events.push_back(std::move(ev));
        while (events.size() > 128) events.pop_front();
        cv.notify_all();
    }

    JsonValue list_gallery() const {
        JsonValue arr = JsonValue::make_array();
        std::error_code ec;
        if (!fs::is_directory(ucfg.output_dir, ec)) return arr;

        std::vector<fs::path> meta_files;
        for (const auto& entry : fs::directory_iterator(ucfg.output_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            std::string name = entry.path().filename().string();
            if (name.size() > 5 && name.compare(name.size() - 5, 5, ".json") == 0)
                meta_files.push_back(entry.path());
        }
        std::sort(meta_files.begin(), meta_files.end(),
                  [](const fs::path& a, const fs::path& b) { return a.filename() > b.filename(); });

        for (const auto& mp : meta_files) {
            std::string raw = read_file_str(mp);
            JsonValue meta;
            if (json_parse(raw, meta) && meta.is_object()) {
                const JsonValue* fn = meta.find("filename");
                if (fn && fn->is_string() && fs::is_regular_file(fs::path(ucfg.output_dir) / fn->str_val, ec)) {
                    arr.arr_val.push_back(std::move(meta));
                    if (arr.arr_val.size() >= 100) break;
                }
            }
        }
        return arr;
    }

    JsonValue build_info_json() {
        JsonValue info = JsonValue::make_object();
        info.set("turbo", JsonValue::make_bool(pipeline.is_turbo_model()));
        info.set("default_steps", JsonValue::make_number(pipeline.is_turbo_model() ? 4 : 50));
        info.set("default_cfg", JsonValue::make_number(pipeline.is_turbo_model() ? 1.0 : 5.0));
        info.set("dit_model", JsonValue::make_string(fs::path(paths.dit_path).filename().string()));
        info.set("te_model", JsonValue::make_string(fs::path(paths.te_path).filename().string()));
        info.set("vae_model", JsonValue::make_string(fs::path(paths.vae_path).filename().string()));
        info.set("lora_dir", JsonValue::make_string(paths.lora_dir));
        info.set("output_dir", JsonValue::make_string(ucfg.output_dir));

        std::string gpu_name = "CPU";
        double vram_mb = 0.0;
#if NCNN_VULKAN
        if (rcfg.use_vulkan && rcfg.gpu_id >= 0 && ncnn::get_gpu_count() > 0) {
            ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(rcfg.gpu_id);
            gpu_name = vkdev->info.device_name();
            vram_mb = (double)vkdev->get_heap_budget();
        }
#endif
        info.set("gpu_name", JsonValue::make_string(gpu_name));
        info.set("vram_budget_mb", JsonValue::make_number((int)vram_mb));

        JsonValue enh = JsonValue::make_object();
        enh.set("backend", JsonValue::make_string(enhance_backend_name(ucfg.default_enhance.backend)));
        enh.set("mode", JsonValue::make_string(enhance_mode_name(ucfg.default_enhance.mode)));
        enh.set("llama_bin", JsonValue::make_string(ucfg.default_enhance.llama_bin));
        enh.set("llama_model", JsonValue::make_string(ucfg.default_enhance.llama_model));
        enh.set("llama_mmproj", JsonValue::make_string(ucfg.default_enhance.llama_mmproj));
        enh.set("llama_args", JsonValue::make_string(ucfg.default_enhance.llama_args));
        enh.set("max_tokens", JsonValue::make_number(ucfg.default_enhance.max_tokens));
        enh.set("temperature", JsonValue::make_number(ucfg.default_enhance.temperature));
        info.set("enhance", std::move(enh));

        {
            std::lock_guard<std::mutex> lk(mu);
            info.set("busy", JsonValue::make_bool(busy));
            info.set("job_id", JsonValue::make_string(current_job_id));
        }
        return info;
    }
};

void handle_client(int fd, StudioState& state) {
    HttpRequest req;
    if (!read_http_request(fd, req)) {
        ::close(fd);
        return;
    }

    if (req.method == "OPTIONS") {
        std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n"
            "Connection: close\r\n\r\n";
        send_str(fd, resp);
        ::close(fd);
        return;
    }

    // 1. Serve Studio HTML
    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
        std::string html;
        if (!state.ucfg.ui_dir.empty()) {
            fs::path p = fs::path(state.ucfg.ui_dir) / "index.html";
            if (fs::is_regular_file(p))
                html = read_file_str(p);
        }
        if (html.empty())
            html.assign(kEmbeddedUiHtml, kEmbeddedUiHtmlLen);
        send_http_response(fd, 200, "OK", "text/html; charset=utf-8", html.data(), html.size());
        ::close(fd);
        return;
    }

    // 2. GET /api/info
    if (req.method == "GET" && req.path == "/api/info") {
        send_json(fd, 200, state.build_info_json());
        ::close(fd);
        return;
    }

    // 2b. GET /api/loras (live scan of loras directory)
    if (req.method == "GET" && req.path == "/api/loras") {
        JsonValue res = JsonValue::make_object();
        res.set("lora_dir", JsonValue::make_string(state.paths.lora_dir));
        JsonValue items = JsonValue::make_array();
        for (const auto& lf : list_available_loras(state.paths.lora_dir)) {
            JsonValue obj = JsonValue::make_object();
            obj.set("filename", JsonValue::make_string(lf.filename));
            obj.set("name", JsonValue::make_string(fs::path(lf.filename).stem().string()));
            obj.set("size_mb", JsonValue::make_number(lf.size_mb));
            obj.set("rank", JsonValue::make_number(lf.rank));
            obj.set("pairs", JsonValue::make_number(lf.pairs));
            obj.set("matched_pairs", JsonValue::make_number(lf.matched_pairs));
            obj.set("compatible", JsonValue::make_bool(lf.compatible));
            items.arr_val.push_back(std::move(obj));
        }
        res.set("items", std::move(items));
        send_json(fd, 200, res);
        ::close(fd);
        return;
    }

    // 3. GET /api/gallery
    if (req.method == "GET" && req.path == "/api/gallery") {
        JsonValue res = JsonValue::make_object();
        res.set("items", state.list_gallery());
        send_json(fd, 200, res);
        ::close(fd);
        return;
    }

    // 4. GET / DELETE /api/image/<filename>
    if (req.path.rfind("/api/image/", 0) == 0) {
        std::string fname = req.path.substr(11);
        if (!is_safe_filename(fname)) {
            JsonValue e = JsonValue::make_object();
            e.set("error", JsonValue::make_string("Invalid filename"));
            send_json(fd, 400, e);
            ::close(fd);
            return;
        }
        fs::path img_path = fs::path(state.ucfg.output_dir) / fname;
        if (req.method == "GET") {
            std::string data = read_file_str(img_path);
            if (data.empty()) {
                send_http_response(fd, 404, "Not Found", "text/plain", "Not Found", 9);
            } else {
                const char* mime = "image/png";
                if (fname.size() > 4 && fname.compare(fname.size() - 4, 4, ".jpg") == 0) mime = "image/jpeg";
                else if (fname.size() > 5 && fname.compare(fname.size() - 5, 5, ".webp") == 0) mime = "image/webp";
                send_http_response(fd, 200, "OK", mime, data.data(), data.size());
            }
            ::close(fd);
            return;
        }
        if (req.method == "DELETE") {
            std::error_code ec;
            fs::remove(img_path, ec);
            fs::path meta_path = img_path;
            meta_path.replace_extension(".json");
            // Also clean up any stored ref image if present
            std::string raw = read_file_str(meta_path);
            JsonValue meta;
            if (json_parse(raw, meta) && meta.is_object()) {
                const JsonValue* ref_fn = meta.find("ref_filename");
                if (ref_fn && ref_fn->is_string() && is_safe_filename(ref_fn->str_val))
                    fs::remove(fs::path(state.ucfg.output_dir) / ref_fn->str_val, ec);
            }
            fs::remove(meta_path, ec);
            JsonValue ok = JsonValue::make_object();
            ok.set("deleted", JsonValue::make_bool(true));
            send_json(fd, 200, ok);
            ::close(fd);
            return;
        }
    }

    // 5. POST /api/cancel
    if (req.method == "POST" && req.path == "/api/cancel") {
        state.cancel_flag.store(true, std::memory_order_relaxed);
        JsonValue ok = JsonValue::make_object();
        ok.set("cancelling", JsonValue::make_bool(true));
        send_json(fd, 200, ok);
        ::close(fd);
        return;
    }

    // 6. GET /api/events (Server-Sent Events)
    if (req.method == "GET" && req.path == "/api/events") {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n"
            ": connected\n\n";
        if (!send_str(fd, hdr)) {
            ::close(fd);
            return;
        }

        uint64_t last_seen = 0;
        {
            std::lock_guard<std::mutex> lk(state.mu);
            last_seen = state.next_seq - 1;
            if (state.busy) {
                JsonValue p = JsonValue::make_object();
                p.set("job_id", JsonValue::make_string(state.current_job_id));
                p.set("stage", JsonValue::make_string(state.last_progress.stage));
                p.set("message", JsonValue::make_string(state.last_progress.message));
                p.set("step", JsonValue::make_number(state.last_progress.step));
                p.set("total_steps", JsonValue::make_number(state.last_progress.total_steps));
                p.set("block", JsonValue::make_number(state.last_progress.block));
                p.set("total_blocks", JsonValue::make_number(state.last_progress.total_blocks));
                p.set("fraction", JsonValue::make_number(state.last_progress.fraction));
                std::string msg = "event: progress\ndata: " + json_dumps(p) + "\n\n";
                if (!send_str(fd, msg)) {
                    ::close(fd);
                    return;
                }
            }
        }

        while (!g_stop_server.load(std::memory_order_relaxed)) {
            std::vector<SseEvent> batch;
            {
                std::unique_lock<std::mutex> lk(state.mu);
                state.cv.wait_for(lk, std::chrono::seconds(15), [&] {
                    return g_stop_server.load(std::memory_order_relaxed) ||
                           (!state.events.empty() && state.events.back().seq > last_seen);
                });
                for (const auto& ev : state.events) {
                    if (ev.seq > last_seen) {
                        batch.push_back(ev);
                        last_seen = ev.seq;
                    }
                }
            }
            if (g_stop_server.load(std::memory_order_relaxed)) break;
            if (batch.empty()) {
                if (!send_str(fd, ": ping\n\n")) break;
            } else {
                bool alive = true;
                for (const auto& ev : batch) {
                    std::string chunk = "event: " + ev.type + "\ndata: " + ev.json_data + "\n\n";
                    if (!send_str(fd, chunk)) {
                        alive = false;
                        break;
                    }
                }
                if (!alive) break;
            }
        }
        ::close(fd);
        return;
    }

    // 6b. POST /api/enhance (Prompt Enhancement via built-in Qwen3-VL or external llama.cpp)
    if (req.method == "POST" && req.path == "/api/enhance") {
        JsonValue body;
        std::string parse_err;
        if (!json_parse(req.body, body, &parse_err) || !body.is_object()) {
            JsonValue e = JsonValue::make_object();
            e.set("error", JsonValue::make_string("Invalid JSON body: " + parse_err));
            send_json(fd, 400, e);
            ::close(fd);
            return;
        }

        std::string prompt;
        if (const JsonValue* v = body.find("prompt"); v && v->is_string())
            prompt = v->str_val;
        if (prompt.empty()) {
            JsonValue e = JsonValue::make_object();
            e.set("error", JsonValue::make_string("Prompt is required"));
            send_json(fd, 400, e);
            ::close(fd);
            return;
        }

        EnhanceConfig ecfg = state.ucfg.default_enhance;
        if (const JsonValue* v = body.find("backend"); v && v->is_string() && !v->str_val.empty())
            ecfg.backend = parse_enhance_backend(v->str_val);
        if (const JsonValue* v = body.find("mode"); v && v->is_string() && !v->str_val.empty())
            ecfg.mode = parse_enhance_mode(v->str_val);
        if (const JsonValue* v = body.find("llama_bin"); v && v->is_string())
            ecfg.llama_bin = v->str_val;
        if (const JsonValue* v = body.find("llama_model"); v && v->is_string())
            ecfg.llama_model = v->str_val;
        if (const JsonValue* v = body.find("llama_mmproj"); v && v->is_string())
            ecfg.llama_mmproj = v->str_val;
        if (const JsonValue* v = body.find("llama_args"); v && v->is_string())
            ecfg.llama_args = v->str_val;
        if (const JsonValue* v = body.find("max_tokens"); v && v->is_number())
            ecfg.max_tokens = std::max(64, std::min(2048, (int)v->num_val));
        if (const JsonValue* v = body.find("temperature"); v && v->is_number())
            ecfg.temperature = std::max(0.0f, std::min(2.0f, (float)v->num_val));
        if (const JsonValue* v = body.find("seed"); v && v->is_number())
            ecfg.seed = (uint64_t)std::max(0.0, v->num_val);

        std::vector<RgbImage> input_images;
        if (const JsonValue* imgs = body.find("images"); imgs && imgs->is_array()) {
            for (const auto& item : imgs->arr_val) {
                if (!item.is_string() || item.str_val.empty()) continue;
                std::vector<uint8_t> raw_bytes;
                if (!decode_base64_image(item.str_val, raw_bytes)) {
                    JsonValue e = JsonValue::make_object();
                    e.set("error", JsonValue::make_string("Failed to decode base64 image"));
                    send_json(fd, 400, e);
                    ::close(fd);
                    return;
                }
                RgbImage rgb;
                if (!load_rgb_image_memory(raw_bytes.data(), raw_bytes.size(), rgb)) {
                    JsonValue e = JsonValue::make_object();
                    e.set("error", JsonValue::make_string("Unsupported reference image format (use PNG/JPEG/WebP)"));
                    send_json(fd, 400, e);
                    ::close(fd);
                    return;
                }
                input_images.push_back(std::move(rgb));
                if (input_images.size() >= 4) break;
            }
        }

        std::string job_id = "enh_" + make_timestamp_id();
        std::thread prev_worker;
        {
            std::lock_guard<std::mutex> lk(state.mu);
            if (state.busy) {
                JsonValue e = JsonValue::make_object();
                e.set("error", JsonValue::make_string("Another job is already running"));
                send_json(fd, 409, e);
                ::close(fd);
                return;
            }
            state.busy = true;
            state.current_job_id = job_id;
            state.cancel_flag.store(false, std::memory_order_relaxed);
            state.last_progress = ProgressEvent{"enhance", "Enhancing prompt...", 0, 0, 0, 0, 0.05f};
            prev_worker = std::move(state.worker);
        }
        if (prev_worker.joinable())
            prev_worker.join();

        JsonValue ack = JsonValue::make_object();
        ack.set("job_id", JsonValue::make_string(job_id));
        send_json(fd, 200, ack);
        ::close(fd);

        {
            std::lock_guard<std::mutex> lk(state.mu);
            if (g_stop_server.load(std::memory_order_relaxed)) {
                state.busy = false;
                return;
            }
            state.worker = std::thread([&state, ecfg, prompt = std::move(prompt),
                                        input_images = std::move(input_images), job_id]() mutable {
                EnhanceResult res;
                std::string err;
                auto prog_cb = [&](const std::string& msg, float frac) {
                    ProgressEvent ev{"enhance", msg, 0, 0, 0, 0, frac};
                    {
                        std::lock_guard<std::mutex> lk(state.mu);
                        state.last_progress = ev;
                    }
                    JsonValue p = JsonValue::make_object();
                    p.set("job_id", JsonValue::make_string(job_id));
                    p.set("stage", JsonValue::make_string("enhance"));
                    p.set("message", JsonValue::make_string(msg));
                    p.set("fraction", JsonValue::make_number(frac));
                    state.push_event("progress", p);
                };

                bool ok = state.pipeline.enhance_prompt(ecfg, prompt, input_images, res, prog_cb, &state.cancel_flag, &err);
                if (ok) {
                    JsonValue done = JsonValue::make_object();
                    done.set("job_id", JsonValue::make_string(job_id));
                    done.set("enhanced_prompt", JsonValue::make_string(res.enhanced_prompt));
                    done.set("backend", JsonValue::make_string(res.backend_used));
                    done.set("tokens", JsonValue::make_number(res.generated_tokens));
                    done.set("elapsed_s", JsonValue::make_number(std::round(res.elapsed_ms / 10.0) / 100.0));
                    {
                        std::lock_guard<std::mutex> lk(state.mu);
                        state.busy = false;
                    }
                    state.push_event("enhance_complete", done);
                } else {
                    const bool was_cancelled = state.cancel_flag.load(std::memory_order_relaxed);
                    JsonValue ev = JsonValue::make_object();
                    ev.set("job_id", JsonValue::make_string(job_id));
                    ev.set("error", JsonValue::make_string(err));
                    {
                        std::lock_guard<std::mutex> lk(state.mu);
                        state.busy = false;
                    }
                    state.push_event(was_cancelled ? "cancelled" : "error", ev);
                }
            });
        }
        return;
    }

    // 7. POST /api/generate
    if (req.method == "POST" && req.path == "/api/generate") {
        JsonValue body;
        std::string parse_err;
        if (!json_parse(req.body, body, &parse_err) || !body.is_object()) {
            JsonValue e = JsonValue::make_object();
            e.set("error", JsonValue::make_string("Invalid JSON body: " + parse_err));
            send_json(fd, 400, e);
            ::close(fd);
            return;
        }

        GenerateParams params;
        if (const JsonValue* v = body.find("prompt"); v && v->is_string())
            params.prompt = v->str_val;
        if (params.prompt.empty()) {
            JsonValue e = JsonValue::make_object();
            e.set("error", JsonValue::make_string("Prompt is required"));
            send_json(fd, 400, e);
            ::close(fd);
            return;
        }
        if (const JsonValue* v = body.find("negative_prompt"); v && v->is_string())
            params.negative_prompt = v->str_val;
        if (const JsonValue* v = body.find("width"); v && v->is_number())
            params.width = (int)v->num_val;
        if (const JsonValue* v = body.find("height"); v && v->is_number())
            params.height = (int)v->num_val;
        if (const JsonValue* v = body.find("steps"); v && v->is_number())
            params.steps = (int)v->num_val;
        if (const JsonValue* v = body.find("cfg"); v && v->is_number())
            params.cfg = (float)v->num_val;
        if (const JsonValue* v = body.find("shift"); v && v->is_number())
            params.shift = (float)v->num_val;
        if (const JsonValue* v = body.find("scheduler"); v && v->is_string())
            params.scheduler = parse_scheduler_type(v->str_val);
        if (const JsonValue* v = body.find("kv_cache"); v && v->is_bool())
            params.use_ref_kv_cache = v->bool_val;
        if (const JsonValue* v = body.find("batch_size"); v && v->is_number())
            params.batch_size = std::max(1, std::min(4, (int)v->num_val));
        if (const JsonValue* v = body.find("random_seed"); v && v->is_bool())
            params.random_seed = v->bool_val;
        if (const JsonValue* v = body.find("seed"); v && v->is_number())
            params.seed = (uint64_t)std::max(0.0, v->num_val);
        else if (const JsonValue* v = body.find("seed"); v && v->is_string() && !v->str_val.empty())
            params.seed = std::strtoull(v->str_val.c_str(), nullptr, 10);

        if (const JsonValue* loras = body.find("loras"); loras && loras->is_array()) {
            for (const auto& item : loras->arr_val) {
                if (!item.is_object()) continue;
                const JsonValue* fn = item.find("filename");
                if (!fn || !fn->is_string() || !is_safe_filename(fn->str_val)) continue;
                float strength = 1.0f;
                if (const JsonValue* sv = item.find("strength"); sv && sv->is_number())
                    strength = (float)sv->num_val;
                params.loras.push_back(LoraSpec{fn->str_val, strength});
            }
        }
        params.lora_dir = state.paths.lora_dir;

        if (const JsonValue* imgs = body.find("images"); imgs && imgs->is_array()) {
            for (const auto& item : imgs->arr_val) {
                if (!item.is_string() || item.str_val.empty()) continue;
                std::vector<uint8_t> raw_bytes;
                if (!decode_base64_image(item.str_val, raw_bytes)) {
                    JsonValue e = JsonValue::make_object();
                    e.set("error", JsonValue::make_string("Failed to decode base64 image"));
                    send_json(fd, 400, e);
                    ::close(fd);
                    return;
                }
                RgbImage rgb;
                if (!load_rgb_image_memory(raw_bytes.data(), raw_bytes.size(), rgb)) {
                    JsonValue e = JsonValue::make_object();
                    e.set("error", JsonValue::make_string("Unsupported reference image format (use PNG/JPEG/WebP)"));
                    send_json(fd, 400, e);
                    ::close(fd);
                    return;
                }
                params.input_images.push_back(std::move(rgb));
                if (params.input_images.size() >= 16) break;
            }
        }

        std::string job_id = make_timestamp_id();
        std::thread prev_worker;
        {
            std::lock_guard<std::mutex> lk(state.mu);
            if (state.busy) {
                JsonValue e = JsonValue::make_object();
                e.set("error", JsonValue::make_string("A generation is already running"));
                send_json(fd, 409, e);
                ::close(fd);
                return;
            }
            state.busy = true;
            state.current_job_id = job_id;
            state.cancel_flag.store(false, std::memory_order_relaxed);
            state.last_progress = ProgressEvent{"text_encode", "Starting...", 0, 0, 0, 0, 0.01f};
            prev_worker = std::move(state.worker);
        }
        if (prev_worker.joinable())
            prev_worker.join();

        JsonValue ack = JsonValue::make_object();
        ack.set("job_id", JsonValue::make_string(job_id));
        send_json(fd, 200, ack);
        ::close(fd);

        // Launch joinable generation worker thread under mutex so shutdown can never miss it
        {
            std::lock_guard<std::mutex> lk(state.mu);
            if (g_stop_server.load(std::memory_order_relaxed)) {
                state.busy = false;
                return;
            }
            state.worker = std::thread([&state, params = std::move(params), job_id]() mutable {
            std::error_code ec;
            fs::create_directories(state.ucfg.output_dir, ec);

            GenerateResult res;
            std::string err;
            auto prog_cb = [&](const ProgressEvent& ev) {
                {
                    std::lock_guard<std::mutex> lk(state.mu);
                    state.last_progress = ev;
                }
                JsonValue p = JsonValue::make_object();
                p.set("job_id", JsonValue::make_string(job_id));
                p.set("stage", JsonValue::make_string(ev.stage));
                p.set("message", JsonValue::make_string(ev.message));
                p.set("step", JsonValue::make_number(ev.step));
                p.set("total_steps", JsonValue::make_number(ev.total_steps));
                p.set("block", JsonValue::make_number(ev.block));
                p.set("total_blocks", JsonValue::make_number(ev.total_blocks));
                p.set("fraction", JsonValue::make_number(ev.fraction));
                state.push_event("progress", p);
            };

            bool ok = state.pipeline.generate(params, res, prog_cb, &state.cancel_flag, &err);

            if (ok) {
                // If edit mode, save cropped first reference image for instant Before/After split compare
                std::string ref_filename;
                if (res.is_edit && !params.input_images.empty()) {
                    RgbImage ref_cropped;
                    if (params.input_images.size() == 1 &&
                        (params.input_images[0].width != res.width || params.input_images[0].height != res.height)) {
                        resize_crop_center_lanczos(params.input_images[0], res.width, res.height, ref_cropped);
                    } else {
                        ref_cropped = params.input_images[0];
                    }
                    ref_filename = job_id + "_ref.png";
                    save_rgb_image((fs::path(state.ucfg.output_dir) / ref_filename).string(), ref_cropped);
                }

                JsonValue items = JsonValue::make_array();
                for (size_t b = 0; b < res.images.size(); b++) {
                    std::string fname = (res.images.size() > 1)
                        ? (job_id + "_" + std::to_string(b) + ".png")
                        : (job_id + ".png");
                    fs::path out_img_path = fs::path(state.ucfg.output_dir) / fname;
                    save_rgb_image(out_img_path.string(), res.images[b]);

                    JsonValue meta = JsonValue::make_object();
                    meta.set("id", JsonValue::make_string(fname));
                    meta.set("filename", JsonValue::make_string(fname));
                    meta.set("url", JsonValue::make_string("/api/image/" + fname));
                    if (!ref_filename.empty()) {
                        meta.set("ref_filename", JsonValue::make_string(ref_filename));
                        meta.set("ref_url", JsonValue::make_string("/api/image/" + ref_filename));
                    }
                    meta.set("mode", JsonValue::make_string(res.is_edit ? "edit" : "generate"));
                    meta.set("ref_count", JsonValue::make_number((int)params.input_images.size()));
                    meta.set("prompt", JsonValue::make_string(params.prompt));
                    meta.set("negative_prompt", JsonValue::make_string(params.negative_prompt));
                    meta.set("width", JsonValue::make_number(res.width));
                    meta.set("height", JsonValue::make_number(res.height));
                    meta.set("steps", JsonValue::make_number(res.steps));
                    meta.set("cfg", JsonValue::make_number(res.cfg));
                    meta.set("shift", JsonValue::make_number(params.shift));
                    meta.set("kv_cache", JsonValue::make_bool(params.use_ref_kv_cache));
                    meta.set("seed", JsonValue::make_string(std::to_string(res.seed + b)));
                    meta.set("total_s", JsonValue::make_number(std::round(res.timings.total_ms / 10.0) / 100.0));
                    meta.set("te_s", JsonValue::make_number(std::round(res.timings.text_encode_ms / 10.0) / 100.0));
                    meta.set("denoise_s", JsonValue::make_number(std::round(res.timings.denoise_ms / 10.0) / 100.0));
                    meta.set("vae_s", JsonValue::make_number(std::round((res.timings.vae_encode_ms + res.timings.vae_decode_ms) / 10.0) / 100.0));
                    if (!params.loras.empty()) {
                        JsonValue la = JsonValue::make_array();
                        for (const auto& ls : params.loras) {
                            JsonValue lo = JsonValue::make_object();
                            lo.set("filename", JsonValue::make_string(fs::path(ls.path).filename().string()));
                            lo.set("strength", JsonValue::make_number(std::round(ls.strength * 100.0) / 100.0));
                            la.arr_val.push_back(std::move(lo));
                        }
                        meta.set("loras", std::move(la));
                    }

                    fs::path meta_path = out_img_path;
                    meta_path.replace_extension(".json");
                    std::ofstream mf(meta_path);
                    if (mf) mf << json_dumps(meta);

                    items.arr_val.push_back(std::move(meta));
                }

                JsonValue done = JsonValue::make_object();
                done.set("job_id", JsonValue::make_string(job_id));
                done.set("items", std::move(items));
                {
                    std::lock_guard<std::mutex> lk(state.mu);
                    state.busy = false;
                }
                state.push_event("complete", done);
            } else {
                const bool was_cancelled = state.cancel_flag.load(std::memory_order_relaxed);
                JsonValue ev = JsonValue::make_object();
                ev.set("job_id", JsonValue::make_string(job_id));
                ev.set("error", JsonValue::make_string(err));
                {
                    std::lock_guard<std::mutex> lk(state.mu);
                    state.busy = false;
                }
                state.push_event(was_cancelled ? "cancelled" : "error", ev);
            }
        });
        }
        return;
    }

    send_http_response(fd, 404, "Not Found", "text/plain", "Not Found", 9);
    ::close(fd);
}

} // namespace

int run_ui_server(const ModelPaths& paths,
                  const RuntimeConfig& rcfg,
                  const UiServerConfig& ucfg) {
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_signal);
    ::signal(SIGTERM, handle_signal);
    g_stop_server.store(false, std::memory_order_relaxed);

    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        fprintf(stderr, "UI server: socket() failed\n");
        return 1;
    }
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)ucfg.port);
    if (::inet_pton(AF_INET, ucfg.host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }

    if (::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        fprintf(stderr, "UI server: failed to bind %s:%d (port already in use?)\n", ucfg.host.c_str(), ucfg.port);
        ::close(server_fd);
        return 1;
    }
    if (::listen(server_fd, 32) < 0) {
        fprintf(stderr, "UI server: listen() failed\n");
        ::close(server_fd);
        return 1;
    }

    StudioState state(paths, rcfg, ucfg);

    fprintf(stderr, "\n============================================================\n");
    fprintf(stderr, "  Fibo 2.0 Studio UI running at: http://%s:%d\n", ucfg.host.c_str(), ucfg.port);
    fprintf(stderr, "  Output directory: %s\n", ucfg.output_dir.c_str());
    fprintf(stderr, "  Press Ctrl+C to stop.\n");
    fprintf(stderr, "============================================================\n\n");
    fflush(stderr);

    // Timeout accept() every 250ms so SIGINT shuts down cleanly
    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = 250000;
    ::setsockopt(server_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    while (!g_stop_server.load(std::memory_order_relaxed)) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(server_fd, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) continue;
        state.active_clients.fetch_add(1, std::memory_order_relaxed);
        std::thread([cfd, &state]() {
            handle_client(cfd, state);
            state.active_clients.fetch_sub(1, std::memory_order_relaxed);
        }).detach();
    }

    fprintf(stderr, "\nShutting down Fibo 2.0 Studio UI...\n");
    state.cancel_flag.store(true, std::memory_order_relaxed);
    state.cv.notify_all();
    ::close(server_fd);

    // Join active generation worker cleanly so Vulkan resources are fully released
    // before main() calls ncnn::destroy_gpu_instance().
    std::thread final_worker;
    {
        std::lock_guard<std::mutex> lk(state.mu);
        final_worker = std::move(state.worker);
    }
    if (final_worker.joinable())
        final_worker.join();

    // Wait briefly for SSE / HTTP handler threads to exit after cv.notify_all()
    for (int i = 0; i < 50 && state.active_clients.load(std::memory_order_relaxed) > 0; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    return 0;
}

} // namespace fibo2
