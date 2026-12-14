#include "image_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <png.h>
#include <jpeglib.h>
#include <webp/decode.h>
#include <webp/encode.h>

namespace fibo2 {
namespace {

constexpr uint64_t kMaxImageDim = 32768;
constexpr uint64_t kMaxImagePixels = 100ull * 1000 * 1000;

struct SafeJpegErrorMgr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

void safe_jpeg_error_exit(j_common_ptr cinfo) {
    auto* myerr = reinterpret_cast<SafeJpegErrorMgr*>(cinfo->err);
    longjmp(myerr->setjmp_buffer, 1);
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& buf) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    buf.resize((size_t)sz);
    f.seekg(0, std::ios::beg);
    return (bool)f.read(reinterpret_cast<char*>(buf.data()), sz);
}

struct PngMemRead {
    const uint8_t* data;
    size_t size;
    size_t offset;
};

void png_read_cb(png_structp png, png_bytep out, png_size_t len) {
    PngMemRead* r = static_cast<PngMemRead*>(png_get_io_ptr(png));
    if (r->offset + len > r->size) {
        png_error(png, "EOF in PNG");
        return;
    }
    std::memcpy(out, r->data + r->offset, len);
    r->offset += len;
}

void png_write_vec_cb(png_structp png, png_bytep data, png_size_t len) {
    auto* v = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(png));
    v->insert(v->end(), data, data + len);
}

void png_flush_noop(png_structp) {}

bool decode_png_mem(const uint8_t* data, size_t size, RgbImage& out) {
    if (size < 8 || png_sig_cmp(data, 0, 8) != 0) return false;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        return false;
    }
    // Declare C++ buffers BEFORE setjmp so their destructors always run if libpng longjmps.
    std::vector<uint8_t> rgba;
    std::vector<png_bytep> rows;
    PngMemRead reader{data, size, 0};
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    png_set_read_fn(png, &reader, png_read_cb);
    png_read_info(png, info);

    png_uint_32 w = png_get_image_width(png, info);
    png_uint_32 h = png_get_image_height(png, info);
    if (w == 0 || h == 0 || w > kMaxImageDim || h > kMaxImageDim || (uint64_t)w * h > kMaxImagePixels) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    int bit_depth = png_get_bit_depth(png, info);
    int color_type = png_get_color_type(png, info);

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    if (!(color_type & PNG_COLOR_MASK_ALPHA))
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);

    png_read_update_info(png, info);
    rgba.resize((size_t)w * h * 4);
    rows.resize(h);
    for (png_uint_32 y = 0; y < h; y++) rows[y] = rgba.data() + (size_t)y * w * 4;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);

    out.width = (int)w;
    out.height = (int)h;
    out.rgb.resize((size_t)w * h * 3);
    // Composite RGBA over white if transparent (matches ComfyUI / PIL)
    for (size_t i = 0; i < (size_t)w * h; i++) {
        int a = rgba[i * 4 + 3];
        if (a == 255) {
            out.rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out.rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out.rgb[i * 3 + 2] = rgba[i * 4 + 2];
        } else {
            for (int c = 0; c < 3; c++)
                out.rgb[i * 3 + c] = (uint8_t)((rgba[i * 4 + c] * a + 255 * (255 - a) + 127) / 255);
        }
    }
    return true;
}

bool decode_jpeg_mem(const uint8_t* data, size_t size, RgbImage& out) {
    if (size < 3 || data[0] != 0xFF || data[1] != 0xD8) return false;
    jpeg_decompress_struct cinfo{};
    SafeJpegErrorMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = safe_jpeg_error_exit;
    if (setjmp(jerr.setjmp_buffer)) {
        jpeg_destroy_decompress(&cinfo);
        out = RgbImage{};
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), (unsigned long)size);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    if (cinfo.output_width == 0 || cinfo.output_height == 0 ||
        cinfo.output_width > kMaxImageDim || cinfo.output_height > kMaxImageDim ||
        (uint64_t)cinfo.output_width * cinfo.output_height > kMaxImagePixels) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    out.width = (int)cinfo.output_width;
    out.height = (int)cinfo.output_height;
    out.rgb.resize((size_t)out.width * out.height * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
        unsigned char* row = out.rgb.data() + (size_t)cinfo.output_scanline * out.width * 3;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

bool decode_webp_mem(const uint8_t* data, size_t size, RgbImage& out) {
    if (size < 12 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WEBP", 4) != 0)
        return false;
    int w = 0, h = 0;
    if (!WebPGetInfo(data, size, &w, &h) || w <= 0 || h <= 0 ||
        (uint64_t)w > kMaxImageDim || (uint64_t)h > kMaxImageDim ||
        (uint64_t)w * (uint64_t)h > kMaxImagePixels)
        return false;
    uint8_t* rgba = WebPDecodeRGBA(data, size, &w, &h);
    if (!rgba || w <= 0 || h <= 0) {
        if (rgba) WebPFree(rgba);
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; i++) {
        int a = rgba[i * 4 + 3];
        for (int c = 0; c < 3; c++)
            out.rgb[i * 3 + c] = a == 255 ? rgba[i * 4 + c]
                                          : (uint8_t)((rgba[i * 4 + c] * a + 255 * (255 - a) + 127) / 255);
    }
    WebPFree(rgba);
    return true;
}

struct AxisTap {
    int index;
    double weight;
};

enum class FilterKind { Lanczos, Bicubic };

double sinc(double x) {
    if (std::abs(x) < 1e-12) return 1.0;
    double pix = 3.14159265358979323846 * x;
    return std::sin(pix) / pix;
}

double filter_eval(double x, FilterKind kind) {
    double d = std::abs(x);
    if (kind == FilterKind::Lanczos) {
        if (d >= 3.0) return 0.0;
        return sinc(d) * sinc(d / 3.0);
    }
    // Catmull-Rom cubic (a = -0.5, matches PIL / torch bicubic)
    if (d < 1.0) return (1.5 * d - 2.5) * d * d + 1.0;
    if (d < 2.0) return ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0;
    return 0.0;
}

std::vector<AxisTap> compute_taps(int src_n, int dst_n, int dst_i, FilterKind kind) {
    if (src_n <= 1) return {{0, 1.0}};
    double scale = (double)src_n / dst_n;
    double filter_scale = std::max(1.0, scale);
    double support = (kind == FilterKind::Lanczos ? 3.0 : 2.0) * filter_scale;
    double center = (dst_i + 0.5) * scale - 0.5;
    int first = (int)std::ceil(center - support);
    int last = (int)std::floor(center + support);
    std::vector<AxisTap> taps;
    taps.reserve((size_t)std::max(1, last - first + 1));
    double sum = 0.0;
    for (int s = first; s <= last; s++) {
        double w = filter_eval((s - center) / filter_scale, kind) / filter_scale;
        if (w == 0.0) continue;
        int clamped = std::max(0, std::min(src_n - 1, s));
        bool merged = false;
        for (auto& t : taps) {
            if (t.index == clamped) { t.weight += w; merged = true; break; }
        }
        if (!merged) taps.push_back({clamped, w});
        sum += w;
    }
    if (sum == 0.0)
        return {{std::max(0, std::min(src_n - 1, (int)std::lround(center))), 1.0}};
    for (auto& t : taps) t.weight /= sum;
    return taps;
}

bool resize_rgb_impl(const RgbImage& src, int dst_w, int dst_h, FilterKind kind, RgbImage& dst) {
    if (src.width <= 0 || src.height <= 0 || dst_w <= 0 || dst_h <= 0 ||
        src.rgb.size() != (size_t)src.width * src.height * 3)
        return false;
    if (src.width == dst_w && src.height == dst_h) {
        dst = src;
        return true;
    }

    std::vector<std::vector<AxisTap>> x_taps(dst_w);
    for (int x = 0; x < dst_w; x++) x_taps[x] = compute_taps(src.width, dst_w, x, kind);
    std::vector<std::vector<AxisTap>> y_taps(dst_h);
    for (int y = 0; y < dst_h; y++) y_taps[y] = compute_taps(src.height, dst_h, y, kind);

    std::vector<float> tmp((size_t)src.height * dst_w * 3);
    #pragma omp parallel for
    for (int y = 0; y < src.height; y++) {
        const uint8_t* srow = src.rgb.data() + (size_t)y * src.width * 3;
        float* drow = tmp.data() + (size_t)y * dst_w * 3;
        for (int x = 0; x < dst_w; x++) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (const AxisTap& t : x_taps[x]) {
                const uint8_t* p = srow + (size_t)t.index * 3;
                r += t.weight * p[0];
                g += t.weight * p[1];
                b += t.weight * p[2];
            }
            drow[x * 3 + 0] = (float)r;
            drow[x * 3 + 1] = (float)g;
            drow[x * 3 + 2] = (float)b;
        }
    }

    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize((size_t)dst_w * dst_h * 3);
    #pragma omp parallel for
    for (int y = 0; y < dst_h; y++) {
        uint8_t* drow = dst.rgb.data() + (size_t)y * dst_w * 3;
        for (int x = 0; x < dst_w; x++) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (const AxisTap& t : y_taps[y]) {
                const float* p = tmp.data() + ((size_t)t.index * dst_w + x) * 3;
                r += t.weight * p[0];
                g += t.weight * p[1];
                b += t.weight * p[2];
            }
            drow[x * 3 + 0] = (uint8_t)std::lround(std::max(0.0, std::min(255.0, r)));
            drow[x * 3 + 1] = (uint8_t)std::lround(std::max(0.0, std::min(255.0, g)));
            drow[x * 3 + 2] = (uint8_t)std::lround(std::max(0.0, std::min(255.0, b)));
        }
    }
    return true;
}

std::string lower_ext(const std::string& path) {
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot + 1);
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    return ext;
}

} // namespace

bool load_rgb_image_memory(const uint8_t* data, size_t size, RgbImage& out) {
    if (decode_png_mem(data, size, out)) return true;
    if (decode_jpeg_mem(data, size, out)) return true;
    if (decode_webp_mem(data, size, out)) return true;
    return false;
}

bool load_rgb_image(const std::string& path, RgbImage& out) {
    std::vector<uint8_t> buf;
    if (!read_file_bytes(path, buf)) return false;
    return load_rgb_image_memory(buf.data(), buf.size(), out);
}

bool encode_rgb_png_memory(const RgbImage& img, std::vector<uint8_t>& out_png) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * img.height * 3)
        return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        return false;
    }
    std::vector<png_const_bytep> rows(img.height);
    for (int y = 0; y < img.height; y++)
        rows[y] = img.rgb.data() + (size_t)y * img.width * 3;
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        return false;
    }
    out_png.clear();
    png_set_write_fn(png, &out_png, png_write_vec_cb, png_flush_noop);
    png_set_IHDR(png, info, img.width, img.height, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    return true;
}

bool save_rgb_image(const std::string& path, const RgbImage& img) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * img.height * 3)
        return false;
    std::string ext = lower_ext(path);
    if (ext == "jpg" || ext == "jpeg") {
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        jpeg_compress_struct cinfo{};
        SafeJpegErrorMgr jerr{};
        cinfo.err = jpeg_std_error(&jerr.pub);
        jerr.pub.error_exit = safe_jpeg_error_exit;
        if (setjmp(jerr.setjmp_buffer)) {
            jpeg_destroy_compress(&cinfo);
            std::fclose(fp);
            return false;
        }
        jpeg_create_compress(&cinfo);
        jpeg_stdio_dest(&cinfo, fp);
        cinfo.image_width = img.width;
        cinfo.image_height = img.height;
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
        jpeg_set_defaults(&cinfo);
        jpeg_set_quality(&cinfo, 95, TRUE);
        jpeg_start_compress(&cinfo, TRUE);
        while (cinfo.next_scanline < cinfo.image_height) {
            unsigned char* row = const_cast<unsigned char*>(img.rgb.data() + (size_t)cinfo.next_scanline * img.width * 3);
            jpeg_write_scanlines(&cinfo, &row, 1);
        }
        jpeg_finish_compress(&cinfo);
        jpeg_destroy_compress(&cinfo);
        return std::fclose(fp) == 0;
    }
    if (ext == "webp") {
        uint8_t* out = nullptr;
        size_t sz = WebPEncodeLosslessRGB(img.rgb.data(), img.width, img.height, img.width * 3, &out);
        if (!out || sz == 0) return false;
        std::ofstream f(path, std::ios::binary);
        bool ok = (bool)f.write(reinterpret_cast<const char*>(out), (std::streamsize)sz);
        WebPFree(out);
        return ok;
    }
    std::vector<uint8_t> png_bytes;
    if (!encode_rgb_png_memory(img, png_bytes)) return false;
    std::ofstream f(path, std::ios::binary);
    return (bool)f.write(reinterpret_cast<const char*>(png_bytes.data()), (std::streamsize)png_bytes.size());
}

bool save_rgb_float_image(const std::string& path, const ncnn::Mat& rgb_chw_01) {
    if (rgb_chw_01.empty() || rgb_chw_01.dims != 3 || rgb_chw_01.c != 3 ||
        rgb_chw_01.elempack != 1 || rgb_chw_01.elemsize != 4u)
        return false;
    RgbImage img;
    img.width = rgb_chw_01.w;
    img.height = rgb_chw_01.h;
    img.rgb.resize((size_t)img.width * img.height * 3);
    const float* r = rgb_chw_01.channel(0);
    const float* g = rgb_chw_01.channel(1);
    const float* b = rgb_chw_01.channel(2);
    const size_t n = (size_t)img.width * img.height;
    for (size_t i = 0; i < n; i++) {
        img.rgb[i * 3 + 0] = (uint8_t)std::lround(std::max(0.f, std::min(1.f, r[i])) * 255.f);
        img.rgb[i * 3 + 1] = (uint8_t)std::lround(std::max(0.f, std::min(1.f, g[i])) * 255.f);
        img.rgb[i * 3 + 2] = (uint8_t)std::lround(std::max(0.f, std::min(1.f, b[i])) * 255.f);
    }
    return save_rgb_image(path, img);
}

bool resize_rgb_lanczos(const RgbImage& src, int dst_w, int dst_h, RgbImage& dst) {
    return resize_rgb_impl(src, dst_w, dst_h, FilterKind::Lanczos, dst);
}

bool resize_rgb_bicubic(const RgbImage& src, int dst_w, int dst_h, RgbImage& dst) {
    return resize_rgb_impl(src, dst_w, dst_h, FilterKind::Bicubic, dst);
}

bool resize_crop_center_lanczos(const RgbImage& src, int dst_w, int dst_h, RgbImage& dst) {
    if (src.width == dst_w && src.height == dst_h) {
        dst = src;
        return true;
    }
    // ComfyUI common_upscale(..., "lanczos", "center"): crop to target aspect ratio first, then resize
    double old_ar = (double)src.width / src.height;
    double new_ar = (double)dst_w / dst_h;
    int crop_x = 0, crop_y = 0, crop_w = src.width, crop_h = src.height;
    if (old_ar > new_ar) {
        crop_w = std::max(1, (int)std::lround(src.height * new_ar));
        crop_x = (src.width - crop_w) / 2;
    } else if (old_ar < new_ar) {
        crop_h = std::max(1, (int)std::lround(src.width / new_ar));
        crop_y = (src.height - crop_h) / 2;
    }
    RgbImage cropped;
    cropped.width = crop_w;
    cropped.height = crop_h;
    cropped.rgb.resize((size_t)crop_w * crop_h * 3);
    for (int y = 0; y < crop_h; y++) {
        std::memcpy(cropped.rgb.data() + (size_t)y * crop_w * 3,
                    src.rgb.data() + ((size_t)(crop_y + y) * src.width + crop_x) * 3,
                    (size_t)crop_w * 3);
    }
    return resize_rgb_lanczos(cropped, dst_w, dst_h, dst);
}

std::string make_batch_output_path(const std::string& base_path, int index, int batch) {
    if (batch <= 1) return base_path;
    size_t slash = base_path.find_last_of("/\\");
    size_t dot = base_path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
        return base_path + "-" + std::to_string(index);
    return base_path.substr(0, dot) + "-" + std::to_string(index) + base_path.substr(dot);
}

} // namespace fibo2
