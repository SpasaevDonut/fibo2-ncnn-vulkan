#include "flux2_vae.h"
#include "graph_builder.h"
#include "safetensors.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace fibo2 {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float kVaeGnEps = 1e-6f;
constexpr float kVaeBnEps = 1e-4f;
constexpr int kVaeGnGroups = 32;

double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool emit_resnet_block(GraphBuilder& gb, const SafetensorsFile& st,
                       const std::string& prefix, int in_ch, int out_ch,
                       const std::string& in_blob, const std::string& out_blob) {
    std::string n1 = gb.next_blob("gn1");
    if (!gb.add_groupnorm(in_blob, n1, prefix + ".norm1.weight", prefix + ".norm1.bias", st, kVaeGnGroups, in_ch, kVaeGnEps))
        return false;
    std::string a1 = gb.next_blob("sw1");
    gb.add_swish(n1, a1);
    std::string c1 = gb.next_blob("cv1");
    if (!gb.add_conv2d(a1, c1, prefix + ".conv1.weight", prefix + ".conv1.bias", st, 3, 1, 1))
        return false;

    std::string n2 = gb.next_blob("gn2");
    if (!gb.add_groupnorm(c1, n2, prefix + ".norm2.weight", prefix + ".norm2.bias", st, kVaeGnGroups, out_ch, kVaeGnEps))
        return false;
    std::string a2 = gb.next_blob("sw2");
    gb.add_swish(n2, a2);
    std::string c2 = gb.next_blob("cv2");
    if (!gb.add_conv2d(a2, c2, prefix + ".conv2.weight", prefix + ".conv2.bias", st, 3, 1, 1))
        return false;

    std::string shortcut = in_blob;
    if (in_ch != out_ch) {
        shortcut = gb.next_blob("sc");
        if (!gb.add_conv2d(in_blob, shortcut, prefix + ".nin_shortcut.weight", prefix + ".nin_shortcut.bias", st, 1, 1, 0))
            return false;
    }
    gb.add_binaryop(shortcut, c2, out_blob, 0);
    return true;
}

bool emit_attn_block(GraphBuilder& gb, const SafetensorsFile& st,
                     const std::string& prefix, int ch,
                     const std::string& in_blob, const std::string& out_blob) {
    std::string h = gb.next_blob("an");
    if (!gb.add_groupnorm(in_blob, h, prefix + ".norm.weight", prefix + ".norm.bias", st, kVaeGnGroups, ch, kVaeGnEps))
        return false;

    std::string q = gb.next_blob("aq"), k = gb.next_blob("ak"), v = gb.next_blob("av");
    if (!gb.add_conv2d(h, q, prefix + ".q.weight", prefix + ".q.bias", st, 1, 1, 0)) return false;
    if (!gb.add_conv2d(h, k, prefix + ".k.weight", prefix + ".k.bias", st, 1, 1, 0)) return false;
    if (!gb.add_conv2d(h, v, prefix + ".v.weight", prefix + ".v.bias", st, 1, 1, 0)) return false;

    // Reshape (W, H, C=512) -> (H*W, 512) -> Permute(1) -> (512, H*W) -> (512, H*W, 1)
    auto to_seq = [&](const std::string& b) {
        std::string r2 = gb.next_blob("ar2");
        gb.add_reshape_2d(b, r2, -1, ch);
        std::string p2 = gb.next_blob("ap2");
        gb.add_permute(r2, p2, 1); // (w=512, h=H*W)
        std::string r3 = gb.next_blob("ar3");
        gb.add_reshape_3d(p2, r3, ch, -1, 1);
        return r3;
    };

    std::string qs = to_seq(q), ks = to_seq(k), vs = to_seq(v);
    std::string ao = gb.next_blob("asdp");
    gb.add_sdpa(qs, ks, vs, "", ao, 1.f / std::sqrt((float)ch));

    // (512, H*W, 1) -> (512, H*W) -> Permute(1) -> (H*W, 512) -> Reshape_expr to (in.w, in.h, in.c)
    std::string ao2 = gb.next_blob("ao2");
    gb.add_reshape_2d(ao, ao2, ch, -1);
    std::string aop = gb.next_blob("aop");
    gb.add_permute(ao2, aop, 1); // (w=H*W, h=512)
    std::string ao3 = gb.next_blob("ao3");
    gb.add_reshape_expr({aop, in_blob}, ao3, "1w,1h,1c");

    std::string proj = gb.next_blob("aproj");
    if (!gb.add_conv2d(ao3, proj, prefix + ".proj_out.weight", prefix + ".proj_out.bias", st, 1, 1, 0))
        return false;
    gb.add_binaryop(in_blob, proj, out_blob, 0);
    return true;
}

bool build_vae_encoder_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_img"); // (w=W, h=H, c=3), normalized [-1, 1]

    std::string x = gb.next_blob("ec_in");
    if (!gb.add_conv2d("in_img", x, "encoder.conv_in.weight", "encoder.conv_in.bias", st, 3, 1, 1))
        return false;

    const int ch_mult[4] = {128, 256, 512, 512};
    int cur_ch = 128;
    for (int lvl = 0; lvl < 4; lvl++) {
        int out_ch = ch_mult[lvl];
        for (int b = 0; b < 2; b++) {
            std::string bp = "encoder.down." + std::to_string(lvl) + ".block." + std::to_string(b);
            std::string nx = gb.next_blob("ed");
            if (!emit_resnet_block(gb, st, bp, cur_ch, out_ch, x, nx)) return false;
            x = nx;
            cur_ch = out_ch;
        }
        if (lvl < 3) {
            // Downsample: asymmetric pad (top=0, bottom=1, left=0, right=1), stride-2 conv3x3 pad=0
            std::string pd = gb.next_blob("epd");
            gb.add_padding(x, pd, 0, 1, 0, 1, 0.f);
            std::string ds = gb.next_blob("eds");
            std::string dp = "encoder.down." + std::to_string(lvl) + ".downsample.conv";
            if (!gb.add_conv2d(pd, ds, dp + ".weight", dp + ".bias", st, 3, 2, 0)) return false;
            x = ds;
        }
    }

    // Mid: block_1 -> attn_1 -> block_2
    std::string m1 = gb.next_blob("em1");
    if (!emit_resnet_block(gb, st, "encoder.mid.block_1", 512, 512, x, m1)) return false;
    std::string ma = gb.next_blob("ema");
    if (!emit_attn_block(gb, st, "encoder.mid.attn_1", 512, m1, ma)) return false;
    std::string m2 = gb.next_blob("em2");
    if (!emit_resnet_block(gb, st, "encoder.mid.block_2", 512, 512, ma, m2)) return false;

    std::string no = gb.next_blob("eno");
    if (!gb.add_groupnorm(m2, no, "encoder.norm_out.weight", "encoder.norm_out.bias", st, kVaeGnGroups, 512, kVaeGnEps))
        return false;
    std::string ao = gb.next_blob("eao");
    gb.add_swish(no, ao);
    std::string co = gb.next_blob("eco");
    if (!gb.add_conv2d(ao, co, "encoder.conv_out.weight", "encoder.conv_out.bias", st, 3, 1, 1))
        return false;
    std::string qc = gb.next_blob("eqc");
    if (!gb.add_conv2d(co, qc, "encoder.quant_conv.weight", "encoder.quant_conv.bias", st, 1, 1, 0))
        return false;

    // Slice mean (first 32 channels) out of 64 (mean + logvar)
    std::string logvar_unused = gb.next_blob("elogvar");
    gb.add_slice(qc, {"out_z", logvar_unused}, {32, 32}, 0);
    return true;
}

bool build_vae_decoder_graph(const SafetensorsFile& st, GraphBuilder& gb) {
    gb.add_input("in_z"); // (w=W/8, h=H/8, c=32)

    std::string pqc = gb.next_blob("dpqc");
    if (!gb.add_conv2d("in_z", pqc, "decoder.post_quant_conv.weight", "decoder.post_quant_conv.bias", st, 1, 1, 0))
        return false;
    std::string x = gb.next_blob("dc_in");
    if (!gb.add_conv2d(pqc, x, "decoder.conv_in.weight", "decoder.conv_in.bias", st, 3, 1, 1))
        return false;

    // Mid: block_1 -> attn_1 -> block_2
    std::string m1 = gb.next_blob("dm1");
    if (!emit_resnet_block(gb, st, "decoder.mid.block_1", 512, 512, x, m1)) return false;
    std::string ma = gb.next_blob("dma");
    if (!emit_attn_block(gb, st, "decoder.mid.attn_1", 512, m1, ma)) return false;
    std::string m2 = "mid_out";
    if (!emit_resnet_block(gb, st, "decoder.mid.block_2", 512, 512, ma, m2)) return false;

    x = m2;
    const int ch_mult[4] = {128, 256, 512, 512};
    int cur_ch = 512;
    for (int lvl = 3; lvl >= 0; lvl--) {
        int out_ch = ch_mult[lvl];
        for (int b = 0; b < 3; b++) {
            std::string bp = "decoder.up." + std::to_string(lvl) + ".block." + std::to_string(b);
            std::string nx = gb.next_blob("du");
            if (!emit_resnet_block(gb, st, bp, cur_ch, out_ch, x, nx)) return false;
            x = nx;
            cur_ch = out_ch;
        }
        if (lvl > 0) {
            std::string up = gb.next_blob("dup");
            gb.add_interp_nearest_2x(x, up);
            std::string uc = gb.next_blob("duc");
            std::string up_p = "decoder.up." + std::to_string(lvl) + ".upsample.conv";
            if (!gb.add_conv2d(up, uc, up_p + ".weight", up_p + ".bias", st, 3, 1, 1)) return false;
            x = uc;
        }
    }

    std::string no = gb.next_blob("dno");
    if (!gb.add_groupnorm(x, no, "decoder.norm_out.weight", "decoder.norm_out.bias", st, kVaeGnGroups, 128, kVaeGnEps))
        return false;
    std::string ao = gb.next_blob("dao");
    gb.add_swish(no, ao);
    if (!gb.add_conv2d(ao, "out_img", "decoder.conv_out.weight", "decoder.conv_out.bias", st, 3, 1, 1))
        return false;
    return true;
}

// 2x2 patchify + BatchNorm: z(32, 2*lh, 2*lw) -> out(128, lh, lw)
void patchify_and_bn(const ncnn::Mat& z, const std::vector<float>& bn_mean, const std::vector<float>& bn_var, ncnn::Mat& out) {
    const int lw = z.w / 2;
    const int lh = z.h / 2;
    out.create(lw, lh, 128);
    for (int c = 0; c < 32; c++) {
        const ncnn::Mat src = z.channel(c);
        for (int pi = 0; pi < 2; pi++) {
            for (int pj = 0; pj < 2; pj++) {
                const int oc = c * 4 + pi * 2 + pj;
                const float mean = bn_mean[oc];
                const float inv_std = 1.f / std::sqrt(bn_var[oc] + kVaeBnEps);
                ncnn::Mat dst = out.channel(oc);
                for (int y = 0; y < lh; y++) {
                    const float* srow = src.row(y * 2 + pi);
                    float* drow = dst.row(y);
                    for (int x = 0; x < lw; x++)
                        drow[x] = (srow[x * 2 + pj] - mean) * inv_std;
                }
            }
        }
    }
}

// Inverse BatchNorm + 2x2 unpatchify: lat(128, lh, lw) -> z(32, 2*lh, 2*lw)
void inv_bn_and_unpatchify(const ncnn::Mat& lat, const std::vector<float>& bn_mean, const std::vector<float>& bn_var, ncnn::Mat& z) {
    const int lw = lat.w;
    const int lh = lat.h;
    z.create(lw * 2, lh * 2, 32);
    for (int c = 0; c < 32; c++) {
        ncnn::Mat dst = z.channel(c);
        for (int pi = 0; pi < 2; pi++) {
            for (int pj = 0; pj < 2; pj++) {
                const int ic = c * 4 + pi * 2 + pj;
                const float mean = bn_mean[ic];
                const float std_v = std::sqrt(bn_var[ic] + kVaeBnEps);
                const ncnn::Mat src = lat.channel(ic);
                for (int y = 0; y < lh; y++) {
                    const float* srow = src.row(y);
                    float* drow = dst.row(y * 2 + pi);
                    for (int x = 0; x < lw; x++)
                        drow[x * 2 + pj] = srow[x] * std_v + mean;
                }
            }
        }
    }
}

ncnn::Mat rgb_to_vae_input(const RgbImage& img) {
    ncnn::Mat m(img.width, img.height, 3);
    float* r = m.channel(0);
    float* g = m.channel(1);
    float* b = m.channel(2);
    const size_t n = (size_t)img.width * img.height;
    for (size_t i = 0; i < n; i++) {
        r[i] = img.rgb[i * 3 + 0] / 127.5f - 1.f;
        g[i] = img.rgb[i * 3 + 1] / 127.5f - 1.f;
        b[i] = img.rgb[i * 3 + 2] / 127.5f - 1.f;
    }
    return m;
}

void vae_output_to_rgb(const ncnn::Mat& m, RgbImage& img) {
    img.width = m.w;
    img.height = m.h;
    img.rgb.resize((size_t)m.w * m.h * 3);
    const float* r = m.channel(0);
    const float* g = m.channel(1);
    const float* b = m.channel(2);
    const size_t n = (size_t)m.w * m.h;
    for (size_t i = 0; i < n; i++) {
        auto to_u8 = [](float v) -> uint8_t {
            float u = (v + 1.f) * 0.5f;
            u = std::max(0.f, std::min(1.f, u));
            return (uint8_t)std::lround(u * 255.f);
        };
        img.rgb[i * 3 + 0] = to_u8(r[i]);
        img.rgb[i * 3 + 1] = to_u8(g[i]);
        img.rgb[i * 3 + 2] = to_u8(b[i]);
    }
}

bool decode_single_tiled(const ncnn::Net& net, const ncnn::Mat& z_unpatched,
                         int tile_z_size, ncnn::Mat& out_img) {
    const int zw = z_unpatched.w;
    const int zh = z_unpatched.h;
    const int out_w = zw * 8;
    const int out_h = zh * 8;

    // If fits in a single tile, run whole image directly (fastest & exact)
    if (zw <= tile_z_size && zh <= tile_z_size) {
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in_z", z_unpatched) != 0 || ex.extract("out_img", out_img) != 0)
            return false;
        return out_img.dims == 3 && out_img.c == 3 && out_img.w == out_w && out_img.h == out_h;
    }

    // Two-stage tiled decode preserving exact global mid-block attention!
    // Stage A: run full-res bottleneck up to mid_out (512, zh, zw)
    ncnn::Mat mid_out;
    {
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in_z", z_unpatched) != 0 || ex.extract("mid_out", mid_out) != 0)
            return false;
    }

    // Stage B: decode overlapping tiles of mid_out through up.3..0 + conv_out
    constexpr int pad_z = 8; // 64 px halo eliminates any conv/GN seam
    out_img.create(out_w, out_h, 3);
    for (int y0 = 0; y0 < zh; y0 += tile_z_size) {
        int y1 = std::min(zh, y0 + tile_z_size);
        int top = std::max(0, y0 - pad_z);
        int bottom = std::min(zh, y1 + pad_z);
        for (int x0 = 0; x0 < zw; x0 += tile_z_size) {
            int x1 = std::min(zw, x0 + tile_z_size);
            int left = std::max(0, x0 - pad_z);
            int right = std::min(zw, x1 + pad_z);

            ncnn::Mat tile_mid;
            ncnn::copy_cut_border(mid_out, tile_mid, top, zh - bottom, left, zw - right);
            ncnn::Mat tile_out;
            {
                ncnn::Extractor ex = net.create_extractor();
                if (ex.input("mid_out", tile_mid) != 0 || ex.extract("out_img", tile_out) != 0)
                    return false;
            }
            const int cy0 = (y0 - top) * 8;
            const int cx0 = (x0 - left) * 8;
            const int cw = (x1 - x0) * 8;
            const int ch_h = (y1 - y0) * 8;
            for (int c = 0; c < 3; c++) {
                const ncnn::Mat src = tile_out.channel(c);
                ncnn::Mat dst = out_img.channel(c);
                for (int y = 0; y < ch_h; y++)
                    std::memcpy(dst.row(y0 * 8 + y) + x0 * 8, src.row(cy0 + y) + cx0, (size_t)cw * sizeof(float));
            }
        }
    }
    return true;
}

} // namespace

bool flux2_vae_encode_batch(const std::string& vae_safetensors_path,
                            const RuntimeConfig& config,
                            const std::vector<RgbImage>& imgs,
                            std::vector<ncnn::Mat>& out_latents,
                            double* elapsed_ms,
                            std::string* error) {
    const auto t0 = Clock::now();
    out_latents.clear();
    if (imgs.empty()) return true;

    SafetensorsFile st;
    if (!st.open(vae_safetensors_path, error)) return false;

    std::vector<float> bn_mean, bn_var;
    if (!st.read_f32("bn.running_mean", bn_mean) || !st.read_f32("bn.running_var", bn_var) ||
        bn_mean.size() != 128 || bn_var.size() != 128) {
        if (error) *error = "FLUX.2 VAE missing bn.running_mean / bn.running_var [128]";
        return false;
    }

    GraphBuilder gb;
    if (!build_vae_encoder_graph(st, gb)) {
        if (error) *error = "failed to build FLUX.2 VAE encoder graph";
        return false;
    }

    {
        ScopedVkAllocators vk_allocs(config);
        ncnn::Net net;
        net.opt = make_ncnn_option(config, config.low_vram > 0, true);
        vk_allocs.attach(net);
        if (!gb.load_into(net, error)) return false;

        out_latents.resize(imgs.size());
        for (size_t i = 0; i < imgs.size(); i++) {
            if (imgs[i].width <= 0 || imgs[i].height <= 0 || imgs[i].width % 16 || imgs[i].height % 16) {
                if (error) *error = "VAE encode image dimensions must be multiples of 16";
                return false;
            }
            ncnn::Mat in_img = rgb_to_vae_input(imgs[i]);
            ncnn::Mat z;
            {
                ncnn::Extractor ex = net.create_extractor();
                if (ex.input("in_img", in_img) != 0 || ex.extract("out_z", z) != 0 ||
                    z.dims != 3 || z.c != 32 || z.w != imgs[i].width / 8 || z.h != imgs[i].height / 8) {
                    if (error) *error = "FLUX.2 VAE encoder inference failed";
                    return false;
                }
            }
            patchify_and_bn(z, bn_mean, bn_var, out_latents[i]);
            if (imgs.size() > 1)
                vk_allocs.clear();
        }
    }

    if (elapsed_ms) *elapsed_ms = ms_since(t0);
    return true;
}

bool flux2_vae_encode(const std::string& vae_safetensors_path,
                      const RuntimeConfig& config,
                      const RgbImage& img,
                      ncnn::Mat& out_latent,
                      double* elapsed_ms,
                      std::string* error) {
    std::vector<ncnn::Mat> lats;
    if (!flux2_vae_encode_batch(vae_safetensors_path, config, {img}, lats, elapsed_ms, error))
        return false;
    out_latent = lats[0];
    return true;
}

bool flux2_vae_decode_batch(const std::string& vae_safetensors_path,
                            const RuntimeConfig& config,
                            const std::vector<ncnn::Mat>& latents,
                            std::vector<RgbImage>& out_imgs,
                            double* elapsed_ms,
                            std::string* error) {
    const auto t0 = Clock::now();
    out_imgs.clear();
    if (latents.empty()) return true;

    SafetensorsFile st;
    if (!st.open(vae_safetensors_path, error)) return false;

    std::vector<float> bn_mean, bn_var;
    if (!st.read_f32("bn.running_mean", bn_mean) || !st.read_f32("bn.running_var", bn_var) ||
        bn_mean.size() != 128 || bn_var.size() != 128) {
        if (error) *error = "FLUX.2 VAE missing bn.running_mean / bn.running_var [128]";
        return false;
    }

    // Choose automatic tile size in z-space (1/8 pixel space) based on GPU memory budget
    int tile_z = 128; // 1024 px default
#if NCNN_VULKAN
    if (config.use_vulkan) {
        uint64_t budget_mb = query_gpu_budget(config) >> 20;
        if (budget_mb < 3072) tile_z = 64;       // 512 px tiles on <= 3 GB VRAM
        else if (budget_mb < 6144) tile_z = 96;  // 768 px tiles on 4-6 GB VRAM
        else tile_z = 160;                       // up to 1280 px untiled on 8+ GB VRAM
    }
#endif

    GraphBuilder gb;
    if (!build_vae_decoder_graph(st, gb)) {
        if (error) *error = "failed to build FLUX.2 VAE decoder graph";
        return false;
    }

    {
        ScopedVkAllocators vk_allocs(config);
        ncnn::Net net;
        net.opt = make_ncnn_option(config, config.low_vram > 0, true);
        vk_allocs.attach(net);
        if (!gb.load_into(net, error)) return false;

        out_imgs.resize(latents.size());
        for (size_t i = 0; i < latents.size(); i++) {
            const ncnn::Mat& lat = latents[i];
            if (lat.dims != 3 || lat.c != 128) {
                if (error) *error = "VAE decode expects latent (w, h, 128)";
                return false;
            }
            ncnn::Mat z_unpatched;
            inv_bn_and_unpatchify(lat, bn_mean, bn_var, z_unpatched);
            ncnn::Mat img_f32;
            if (!decode_single_tiled(net, z_unpatched, tile_z, img_f32)) {
                if (error) *error = "FLUX.2 VAE decoder inference failed";
                return false;
            }
            vae_output_to_rgb(img_f32, out_imgs[i]);
            if (latents.size() > 1)
                vk_allocs.clear();
        }
    }

    if (elapsed_ms) *elapsed_ms = ms_since(t0);
    return true;
}

bool flux2_vae_decode(const std::string& vae_safetensors_path,
                      const RuntimeConfig& config,
                      const ncnn::Mat& latent,
                      RgbImage& out_img,
                      double* elapsed_ms,
                      std::string* error) {
    std::vector<RgbImage> imgs;
    if (!flux2_vae_decode_batch(vae_safetensors_path, config, {latent}, imgs, elapsed_ms, error))
        return false;
    out_img = std::move(imgs[0]);
    return true;
}

} // namespace fibo2
