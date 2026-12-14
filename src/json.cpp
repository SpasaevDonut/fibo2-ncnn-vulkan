#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace fibo2 {

const JsonValue* JsonValue::find(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj_val)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

JsonValue* JsonValue::find(const std::string& key) {
    if (type != Type::Object) return nullptr;
    for (auto& kv : obj_val)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

void JsonValue::set(const std::string& key, JsonValue val) {
    if (type != Type::Object) {
        type = Type::Object;
        obj_val.clear();
    }
    for (auto& kv : obj_val) {
        if (kv.first == key) {
            kv.second = std::move(val);
            return;
        }
    }
    obj_val.emplace_back(key, std::move(val));
}

bool JsonValue::erase(const std::string& key) {
    if (type != Type::Object) return false;
    for (auto it = obj_val.begin(); it != obj_val.end(); ++it) {
        if (it->first == key) {
            obj_val.erase(it);
            return true;
        }
    }
    return false;
}

namespace {

struct Parser {
    const char* s;
    size_t n;
    size_t p;
    std::string* err;

    bool fail(const char* msg) {
        if (err) *err = msg;
        return false;
    }

    void skip_ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r'))
            p++;
    }

    bool parse_hex4(uint32_t& out) {
        if (p + 4 > n) return false;
        out = 0;
        for (int i = 0; i < 4; i++) {
            char c = s[p++];
            uint32_t d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
            else return false;
            out = (out << 4) | d;
        }
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_string(std::string& out) {
        if (p >= n || s[p] != '"') return fail("expected '\"'");
        p++;
        out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return fail("unterminated escape");
                char e = s[p++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return fail("invalid \\u escape");
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                        p += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low)) return fail("invalid surrogate pair");
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail("unknown escape char");
                }
            } else {
                out.push_back(c);
            }
        }
        return fail("unterminated string");
    }

    bool parse_number(double& out) {
        size_t start = p;
        if (p < n && s[p] == '-') p++;
        if (p >= n) return fail("invalid number");
        if (s[p] == '0') {
            p++;
        } else if (s[p] >= '1' && s[p] <= '9') {
            while (p < n && s[p] >= '0' && s[p] <= '9') p++;
        } else {
            return fail("invalid number");
        }
        if (p < n && s[p] == '.') {
            p++;
            if (p >= n || s[p] < '0' || s[p] > '9') return fail("invalid fraction");
            while (p < n && s[p] >= '0' && s[p] <= '9') p++;
        }
        if (p < n && (s[p] == 'e' || s[p] == 'E')) {
            p++;
            if (p < n && (s[p] == '+' || s[p] == '-')) p++;
            if (p >= n || s[p] < '0' || s[p] > '9') return fail("invalid exponent");
            while (p < n && s[p] >= '0' && s[p] <= '9') p++;
        }
        std::string tmp(s + start, p - start);
        char* endptr = nullptr;
        out = std::strtod(tmp.c_str(), &endptr);
        if (!endptr || *endptr != '\0') return fail("strtod failed");
        return true;
    }

    bool parse_value(JsonValue& out, int depth = 0) {
        if (depth > 128) return fail("json nesting too deep");
        skip_ws();
        if (p >= n) return fail("unexpected end of json");
        char c = s[p];
        if (c == '"') {
            out = JsonValue();
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == '{') {
            p++;
            out = JsonValue::make_object();
            skip_ws();
            if (p < n && s[p] == '}') { p++; return true; }
            std::unordered_map<std::string, size_t> key_index;
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p >= n || s[p] != ':') return fail("expected ':'");
                p++;
                JsonValue val;
                if (!parse_value(val, depth + 1)) return false;
                if (out.obj_val.size() < 16 && key_index.empty()) {
                    out.set(key, std::move(val));
                } else {
                    if (key_index.empty()) {
                        key_index.reserve(64);
                        for (size_t i = 0; i < out.obj_val.size(); i++)
                            key_index[out.obj_val[i].first] = i;
                    }
                    auto it = key_index.find(key);
                    if (it != key_index.end()) {
                        out.obj_val[it->second].second = std::move(val);
                    } else {
                        size_t idx = out.obj_val.size();
                        out.obj_val.emplace_back(std::move(key), std::move(val));
                        key_index.emplace(out.obj_val[idx].first, idx);
                    }
                }
                skip_ws();
                if (p >= n) return fail("unterminated object");
                if (s[p] == '}') { p++; return true; }
                if (s[p] != ',') return fail("expected ',' or '}'");
                p++;
            }
        }
        if (c == '[') {
            p++;
            out = JsonValue::make_array();
            skip_ws();
            if (p < n && s[p] == ']') { p++; return true; }
            while (true) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws();
                if (p >= n) return fail("unterminated array");
                if (s[p] == ']') { p++; return true; }
                if (s[p] != ',') return fail("expected ',' or ']'");
                p++;
            }
        }
        if (c == 't' && p + 4 <= n && std::memcmp(s + p, "true", 4) == 0) {
            p += 4;
            out = JsonValue::make_bool(true);
            return true;
        }
        if (c == 'f' && p + 5 <= n && std::memcmp(s + p, "false", 5) == 0) {
            p += 5;
            out = JsonValue::make_bool(false);
            return true;
        }
        if (c == 'n' && p + 4 <= n && std::memcmp(s + p, "null", 4) == 0) {
            p += 4;
            out = JsonValue::make_null();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            double num = 0.0;
            if (!parse_number(num)) return false;
            out = JsonValue::make_number(num);
            return true;
        }
        return fail("unexpected character");
    }
};

void dump_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
            break;
        }
    }
    out.push_back('"');
}

void dump_value(const JsonValue& v, std::string& out) {
    switch (v.type) {
    case JsonValue::Type::Null:
        out += "null";
        break;
    case JsonValue::Type::Bool:
        out += v.bool_val ? "true" : "false";
        break;
    case JsonValue::Type::Number: {
        if (!std::isfinite(v.num_val)) {
            out += "null";
        } else if (std::floor(v.num_val) == v.num_val && std::fabs(v.num_val) < 9e15) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%lld", (long long)v.num_val);
            out += buf;
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.15g", v.num_val);
            out += buf;
        }
        break;
    }
    case JsonValue::Type::String:
        dump_string(v.str_val, out);
        break;
    case JsonValue::Type::Array:
        out.push_back('[');
        for (size_t i = 0; i < v.arr_val.size(); i++) {
            if (i) out.push_back(',');
            dump_value(v.arr_val[i], out);
        }
        out.push_back(']');
        break;
    case JsonValue::Type::Object:
        out.push_back('{');
        for (size_t i = 0; i < v.obj_val.size(); i++) {
            if (i) out.push_back(',');
            dump_string(v.obj_val[i].first, out);
            out.push_back(':');
            dump_value(v.obj_val[i].second, out);
        }
        out.push_back('}');
        break;
    }
}

} // namespace

bool json_parse(const char* data, size_t len, JsonValue& out, std::string* error) {
    Parser parser{data, len, 0, error};
    if (!parser.parse_value(out)) return false;
    parser.skip_ws();
    if (parser.p != parser.n) {
        if (error) *error = "trailing characters after json";
        return false;
    }
    return true;
}

std::string json_dumps(const JsonValue& val) {
    std::string out;
    dump_value(val, out);
    return out;
}

} // namespace fibo2
