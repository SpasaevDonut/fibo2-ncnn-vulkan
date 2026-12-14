#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace fibo2 {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    // Preserve insertion order for deterministic JSON serialization
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    static JsonValue make_null() { return JsonValue(); }
    static JsonValue make_bool(bool b) { JsonValue v; v.type = Type::Bool; v.bool_val = b; return v; }
    static JsonValue make_number(double d) { JsonValue v; v.type = Type::Number; v.num_val = d; return v; }
    static JsonValue make_string(std::string s) { JsonValue v; v.type = Type::String; v.str_val = std::move(s); return v; }
    static JsonValue make_array() { JsonValue v; v.type = Type::Array; return v; }
    static JsonValue make_object() { JsonValue v; v.type = Type::Object; return v; }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const JsonValue* find(const std::string& key) const;
    JsonValue* find(const std::string& key);
    bool contains(const std::string& key) const { return find(key) != nullptr; }
    void set(const std::string& key, JsonValue val);
    bool erase(const std::string& key);

    int64_t as_int64(int64_t fallback = 0) const { return is_number() ? (int64_t)num_val : fallback; }
    double as_double(double fallback = 0.0) const { return is_number() ? num_val : fallback; }
    bool as_bool(bool fallback = false) const { return is_bool() ? bool_val : fallback; }
    const std::string& as_string() const { return str_val; }
};

bool json_parse(const char* data, size_t len, JsonValue& out, std::string* error = nullptr);
inline bool json_parse(const std::string& s, JsonValue& out, std::string* error = nullptr) {
    return json_parse(s.data(), s.size(), out, error);
}
std::string json_dumps(const JsonValue& val);

} // namespace fibo2
