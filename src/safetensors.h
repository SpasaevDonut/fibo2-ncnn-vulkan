#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fibo2 {

enum class TensorDType {
    F32,
    BF16,
    F16,
    I8,
    U8,
    I32,
    I64,
    Unknown,
};

struct TensorInfo {
    std::string name;
    TensorDType dtype = TensorDType::Unknown;
    std::vector<int64_t> shape;
    size_t offset = 0; // relative to data_start
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t p = 1;
        for (int64_t d : shape) p *= d;
        return p;
    }
};

struct ComfyQuantInfo {
    bool is_int8 = false;
    bool convrot = false;
    int convrot_groupsize = 256;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    bool open(const std::string& path, std::string* error = nullptr);
    void close();
    bool is_open() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }

    const TensorInfo* find(const std::string& name) const;
    bool contains(const std::string& name) const { return find(name) != nullptr; }
    const uint8_t* raw_data(const TensorInfo& info) const;

    // Decode tensor values into float32 (supports F32, BF16, F16, I8, U8).
    bool read_f32(const std::string& name, std::vector<float>& out) const;
    // Decode U8 JSON tensor like "<prefix>.comfy_quant".
    bool read_comfy_quant(const std::string& prefix, ComfyQuantInfo& out) const;

    // Advise kernel to drop file pages for a tensor after GPU upload.
    void advise_dontneed(const TensorInfo& info) const;
    void advise_dontneed_all() const;

    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

private:
    std::string path_;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    size_t data_start_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

float bf16_to_f32(uint16_t bits);
float f16_to_f32(uint16_t bits);
uint16_t f32_to_bf16(float value);

} // namespace fibo2
