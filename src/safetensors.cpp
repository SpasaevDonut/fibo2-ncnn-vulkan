#include "safetensors.h"
#include "json.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fibo2 {

float bf16_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((bits >> 16) | 0x0040u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static TensorDType parse_dtype(const std::string& s) {
    if (s == "F32") return TensorDType::F32;
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16") return TensorDType::F16;
    if (s == "I8") return TensorDType::I8;
    if (s == "U8") return TensorDType::U8;
    if (s == "I32") return TensorDType::I32;
    if (s == "I64") return TensorDType::I64;
    return TensorDType::Unknown;
}

SafetensorsFile::~SafetensorsFile() {
    close();
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      base_(other.base_),
      file_size_(other.file_size_),
      data_start_(other.data_start_),
      tensors_(std::move(other.tensors_)) {
    other.fd_ = -1;
    other.base_ = nullptr;
    other.file_size_ = 0;
    other.data_start_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        base_ = other.base_;
        file_size_ = other.file_size_;
        data_start_ = other.data_start_;
        tensors_ = std::move(other.tensors_);
        other.fd_ = -1;
        other.base_ = nullptr;
        other.file_size_ = 0;
        other.data_start_ = 0;
    }
    return *this;
}

void SafetensorsFile::close() {
    if (base_) {
        munmap(base_, file_size_);
        base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    data_start_ = 0;
    tensors_.clear();
}

bool SafetensorsFile::open(const std::string& path, std::string* error) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (error) *error = "failed to open safetensors: " + path;
        return false;
    }
    struct stat st;
    if (fstat(fd_, &st) != 0 || st.st_size < 8) {
        if (error) *error = "invalid safetensors file size: " + path;
        close();
        return false;
    }
    file_size_ = (size_t)st.st_size;
    void* mapped = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        if (error) *error = "mmap failed for: " + path;
        close();
        return false;
    }
    base_ = static_cast<uint8_t*>(mapped);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base_, 8);
    if (hdr_len == 0 || hdr_len > file_size_ - 8 || hdr_len > 256ull * 1024 * 1024) {
        if (error) *error = "invalid safetensors header length";
        close();
        return false;
    }
    data_start_ = 8 + (size_t)hdr_len;

    JsonValue hdr;
    std::string jerr;
    if (!json_parse(reinterpret_cast<const char*>(base_ + 8), (size_t)hdr_len, hdr, &jerr) || !hdr.is_object()) {
        if (error) *error = "failed to parse safetensors header JSON: " + jerr;
        close();
        return false;
    }

    for (const auto& kv : hdr.obj_val) {
        if (kv.first == "__metadata__") continue;
        if (!kv.second.is_object()) continue;
        const JsonValue* dt = kv.second.find("dtype");
        const JsonValue* sh = kv.second.find("shape");
        const JsonValue* off = kv.second.find("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->arr_val.size() != 2)
            continue;
        TensorInfo info;
        info.name = kv.first;
        info.dtype = parse_dtype(dt->str_val);
        for (const auto& d : sh->arr_val)
            info.shape.push_back(d.as_int64());
        size_t s = (size_t)off->arr_val[0].as_int64();
        size_t e = (size_t)off->arr_val[1].as_int64();
        if (e < s || data_start_ + e > file_size_) {
            if (error) *error = "tensor offsets out of range: " + kv.first;
            close();
            return false;
        }
        info.offset = s;
        info.nbytes = e - s;
        tensors_[info.name] = std::move(info);
    }
    return true;
}

const TensorInfo* SafetensorsFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const uint8_t* SafetensorsFile::raw_data(const TensorInfo& info) const {
    return base_ + data_start_ + info.offset;
}

bool SafetensorsFile::read_f32(const std::string& name, std::vector<float>& out) const {
    const TensorInfo* info = find(name);
    if (!info) return false;
    const int64_t n = info->numel();
    out.resize((size_t)n);
    const uint8_t* ptr = raw_data(*info);
    switch (info->dtype) {
    case TensorDType::F32:
        std::memcpy(out.data(), ptr, (size_t)n * sizeof(float));
        return true;
    case TensorDType::BF16: {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; i++) out[i] = bf16_to_f32(p16[i]);
        return true;
    }
    case TensorDType::F16: {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; i++) out[i] = f16_to_f32(p16[i]);
        return true;
    }
    case TensorDType::I8: {
        const int8_t* p8 = reinterpret_cast<const int8_t*>(ptr);
        for (int64_t i = 0; i < n; i++) out[i] = (float)p8[i];
        return true;
    }
    case TensorDType::U8: {
        for (int64_t i = 0; i < n; i++) out[i] = (float)ptr[i];
        return true;
    }
    default:
        return false;
    }
}

bool SafetensorsFile::read_comfy_quant(const std::string& prefix, ComfyQuantInfo& out) const {
    out = ComfyQuantInfo();
    const TensorInfo* info = find(prefix + ".comfy_quant");
    if (!info || info->dtype != TensorDType::U8) return false;
    const char* ptr = reinterpret_cast<const char*>(raw_data(*info));
    JsonValue j;
    if (!json_parse(ptr, info->nbytes, j) || !j.is_object()) return false;
    const JsonValue* fmt = j.find("format");
    if (fmt && fmt->is_string() && fmt->str_val == "int8_tensorwise") {
        out.is_int8 = true;
    }
    const JsonValue* cr = j.find("convrot");
    if (cr && cr->is_bool()) out.convrot = cr->bool_val;
    const JsonValue* gs = j.find("convrot_groupsize");
    if (gs && gs->is_number()) out.convrot_groupsize = (int)gs->as_int64(256);
    return true;
}

void SafetensorsFile::advise_dontneed(const TensorInfo& info) const {
    if (!base_ || info.nbytes < 65536) return;
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uintptr_t start = (uintptr_t)(base_ + data_start_ + info.offset);
    uintptr_t end = start + info.nbytes;
    uintptr_t aligned_start = (start + page - 1) & ~(page - 1);
    uintptr_t aligned_end = end & ~(page - 1);
    if (aligned_end > aligned_start) {
        madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, MADV_DONTNEED);
    }
}

void SafetensorsFile::advise_dontneed_all() const {
    if (!base_ || file_size_ == 0) return;
    madvise(base_, file_size_, MADV_DONTNEED);
}

} // namespace fibo2
