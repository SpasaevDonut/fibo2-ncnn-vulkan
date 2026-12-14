#include "image_io.h"
#include "pipeline.h"
#include "runtime.h"
#include "ui_server.h"

#include "gpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [options]\n\n"
            "Fibo 2.0 inference engine on ncnn + Vulkan (Generation & Image Editing)\n\n"
            "Prompt & Mode:\n"
            "  -p, --prompt TEXT        Prompt (plain text or Fibo 2.0 VGL JSON; prefix @file to read from file)\n"
            "  -n, --negative TEXT      Negative prompt (used when CFG > 1.0; empty => official Fibo 2.0 null caption)\n"
            "  -i, --input IMAGE        Reference image for editing (repeatable up to 16 images)\n"
            "  -o, --output PATH        Output image path (.png/.jpg/.webp, default: output.png)\n\n"
            "Prompt Enhancement (Built-in Qwen3-VL autoregressive OR external llama.cpp):\n"
            "      --enhance [BACKEND]  Enhance prompt before generation: auto (default), builtin, or llama\n"
            "      --enhance-only       Only run prompt enhancement, print result to stdout, and exit\n"
            "      --enhance-mode MODE  vgl (Fibo 2.0 VGL JSON, default) or text (rich natural language)\n"
            "      --enhance-tokens N   Max tokens for enhancement (default: 768)\n"
            "      --enhance-temp F     Sampling temperature for enhancement (default: 0.6; 0=greedy)\n"
            "      --llama-bin PATH     Path to llama.cpp binary (llama-cli / llama-mtmd-cli / llama-completion)\n"
            "      --llama-model PATH   Path to .gguf model for llama.cpp prompt enhancement\n"
            "      --llama-mmproj PATH  Optional .gguf vision mmproj for llama.cpp in Edit mode\n"
            "      --llama-args STR     Extra flags forwarded to llama.cpp (e.g. \"-ngl 99 -c 4096\")\n\n"
            "Sampling:\n"
            "  -s, --size W,H           Output width,height (default: 0,0 = 1024,1024 for T2I, trained size for Edit)\n"
            "  -l, --steps N            Sampling steps (default: 4 for turbo, 50 for dev)\n"
            "  -w, --cfg SCALE          CFG guidance scale (default: 1.0 for turbo, 5.0 for dev)\n"
            "  -r, --seed N             Random seed (default: random)\n"
            "  -b, --batch N            Batch size (default: 1)\n"
            "      --shift FLOAT        ModelSamplingFlux shift (default: 1.15)\n"
            "      --scheduler NAME     simple (default) or flux2\n"
            "      --no-kv-cache        Disable Reference-Image KV Caching in Edit mode (slower)\n\n"
            "Models & Hardware:\n"
            "  -m, --model-dir DIR      Model directory (default: $FIBO2_MODEL_DIR or ./models/fibo2)\n"
            "      --dit PATH           Override DiT safetensors path\n"
            "      --te PATH            Override Qwen3-VL text encoder safetensors path\n"
            "      --vae PATH           Override FLUX.2 VAE safetensors path\n"
            "      --lora SPEC          Apply LoRA file[:strength] (repeatable, e.g. --lora fibo2_forceedit.safetensors:1.0)\n"
            "      --lora-dir DIR       Override LoRA directory (default: <model-dir>/loras)\n"
            "  -g, --gpu ID             Vulkan GPU index, or -1 for CPU (default: 0)\n"
            "      --low-vram MODE      -1=auto hybrid (default), 0=force VRAM, 1=force host RAM\n"
            "  -j, --threads N          CPU OpenMP threads (default: auto)\n\n"
            "Studio Web UI:\n"
            "      --ui                 Launch built-in Studio Web UI (generation + editing + keybinds)\n"
            "      --host ADDR          UI bind address (default: 127.0.0.1)\n"
            "      --port PORT          UI HTTP port (default: 7860)\n"
            "      --output-dir DIR     UI gallery output directory (default: outputs)\n\n"
            "Misc:\n"
            "  -q, --quiet              Minimal console output\n"
            "  -h, --help               Show this help\n",
            prog);
}

bool parse_size(const std::string& s, int& w, int& h) {
    auto pos = s.find(',');
    if (pos == std::string::npos) pos = s.find('x');
    if (pos == std::string::npos) pos = s.find('X');
    if (pos == std::string::npos) return false;
    w = std::atoi(s.substr(0, pos).c_str());
    h = std::atoi(s.substr(pos + 1).c_str());
    return w >= 0 && h >= 0;
}

std::string maybe_read_at_file(const std::string& s) {
    if (s.size() > 1 && s[0] == '@') {
        std::ifstream f(s.substr(1));
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            return ss.str();
        }
    }
    return s;
}

} // namespace

int main(int argc, char** argv) {
    fibo2::GenerateParams params;
    params.random_seed = true;
    fibo2::RuntimeConfig rcfg;
    fibo2::UiServerConfig ucfg;
    fibo2::EnhanceConfig ecfg;
    bool do_enhance = false;
    bool enhance_only = false;
    bool ui_mode = false;
    bool verbose = true;

    std::string model_dir;
    std::string dit_override, te_override, vae_override, lora_dir_override;
    std::string output_path = "output.png";
    std::vector<std::string> input_paths;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-p" || arg == "--prompt") {
            params.prompt = maybe_read_at_file(need(arg.c_str()));
        } else if (arg == "-n" || arg == "--negative") {
            params.negative_prompt = maybe_read_at_file(need(arg.c_str()));
        } else if (arg == "-i" || arg == "--input") {
            input_paths.push_back(need(arg.c_str()));
        } else if (arg == "-o" || arg == "--output") {
            output_path = need(arg.c_str());
        } else if (arg == "-s" || arg == "--size") {
            std::string sv = need(arg.c_str());
            if (!parse_size(sv, params.width, params.height)) {
                fprintf(stderr, "Invalid size '%s' (expected W,H or WxH)\n", sv.c_str());
                return 2;
            }
        } else if (arg == "-l" || arg == "--steps") {
            params.steps = std::atoi(need(arg.c_str()).c_str());
        } else if (arg == "-w" || arg == "--cfg") {
            params.cfg = (float)std::atof(need(arg.c_str()).c_str());
        } else if (arg == "-r" || arg == "--seed") {
            params.seed = std::strtoull(need(arg.c_str()).c_str(), nullptr, 10);
            params.random_seed = false;
        } else if (arg == "-b" || arg == "--batch") {
            params.batch_size = std::max(1, std::atoi(need(arg.c_str()).c_str()));
        } else if (arg == "--shift") {
            params.shift = (float)std::atof(need(arg.c_str()).c_str());
        } else if (arg == "--scheduler") {
            params.scheduler = fibo2::parse_scheduler_type(need(arg.c_str()));
        } else if (arg == "--no-kv-cache") {
            params.use_ref_kv_cache = false;
        } else if (arg == "--enhance") {
            do_enhance = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                ecfg.backend = fibo2::parse_enhance_backend(argv[++i]);
            }
        } else if (arg == "--enhance-only") {
            do_enhance = true;
            enhance_only = true;
        } else if (arg == "--enhance-mode") {
            ecfg.mode = fibo2::parse_enhance_mode(need(arg.c_str()));
        } else if (arg == "--enhance-tokens") {
            ecfg.max_tokens = std::max(64, std::atoi(need(arg.c_str()).c_str()));
        } else if (arg == "--enhance-temp") {
            ecfg.temperature = std::max(0.0f, (float)std::atof(need(arg.c_str()).c_str()));
        } else if (arg == "--llama-bin") {
            ecfg.llama_bin = need(arg.c_str());
        } else if (arg == "--llama-model") {
            ecfg.llama_model = need(arg.c_str());
        } else if (arg == "--llama-mmproj") {
            ecfg.llama_mmproj = need(arg.c_str());
        } else if (arg == "--llama-args") {
            ecfg.llama_args = need(arg.c_str());
        } else if (arg == "-m" || arg == "--model-dir") {
            model_dir = need(arg.c_str());
        } else if (arg == "--dit") {
            dit_override = need(arg.c_str());
        } else if (arg == "--te") {
            te_override = need(arg.c_str());
        } else if (arg == "--vae") {
            vae_override = need(arg.c_str());
        } else if (arg == "--lora") {
            params.loras.push_back(fibo2::parse_lora_cli_arg(need(arg.c_str())));
        } else if (arg == "--lora-dir") {
            lora_dir_override = need(arg.c_str());
        } else if (arg == "-g" || arg == "--gpu") {
            rcfg.gpu_id = std::atoi(need(arg.c_str()).c_str());
            rcfg.use_vulkan = (rcfg.gpu_id >= 0);
        } else if (arg == "--low-vram") {
            rcfg.low_vram = std::atoi(need(arg.c_str()).c_str());
        } else if (arg == "-j" || arg == "--threads") {
            rcfg.num_threads = std::atoi(need(arg.c_str()).c_str());
        } else if (arg == "--ui") {
            ui_mode = true;
        } else if (arg == "--host") {
            ucfg.host = need(arg.c_str());
        } else if (arg == "--port") {
            ucfg.port = std::atoi(need(arg.c_str()).c_str());
        } else if (arg == "--output-dir") {
            ucfg.output_dir = need(arg.c_str());
        } else if (arg == "-q" || arg == "--quiet") {
            verbose = false;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!ui_mode && params.prompt.empty()) {
        fprintf(stderr, "Error: -p / --prompt is required (or pass --ui to launch Studio UI).\n\n");
        print_usage(argv[0]);
        return 2;
    }

    int exit_code = 0;
#if NCNN_VULKAN
    if (rcfg.gpu_id >= 0)
        ncnn::create_gpu_instance();
#endif

    {
        std::string err;
        fibo2::init_runtime_budget(rcfg);
        std::string exe_dir;
        {
            std::error_code ec;
            auto p = std::filesystem::canonical(argv[0], ec);
            if (!ec) exe_dir = p.parent_path().string();
        }
        fibo2::ModelPaths paths;
        if (!fibo2::resolve_model_paths(model_dir, dit_override, te_override, vae_override, exe_dir, paths, &err)) {
            fprintf(stderr, "Error: %s\n", err.c_str());
            exit_code = 1;
        } else if (ui_mode) {
            if (!lora_dir_override.empty()) paths.lora_dir = lora_dir_override;
            ucfg.default_enhance = ecfg;
            if (!exe_dir.empty()) {
                std::filesystem::path ui_cand = std::filesystem::path(exe_dir) / ".." / "ui";
                if (std::filesystem::is_regular_file(ui_cand / "index.html"))
                    ucfg.ui_dir = ui_cand.string();
            }
            exit_code = fibo2::run_ui_server(paths, rcfg, ucfg);
        } else {
            if (!lora_dir_override.empty()) {
                paths.lora_dir = lora_dir_override;
                params.lora_dir = lora_dir_override;
            }
            // Load input images if editing
            bool ok = true;
            for (const auto& ip : input_paths) {
                fibo2::RgbImage img;
                if (!fibo2::load_rgb_image(ip, img)) {
                    fprintf(stderr, "Error loading input image '%s'\n", ip.c_str());
                    ok = false;
                    break;
                }
                if (verbose)
                    fprintf(stderr, "Input image: %s (%dx%d)\n", ip.c_str(), img.width, img.height);
                params.input_images.push_back(std::move(img));
            }

            if (ok) {
                if (verbose) {
                    fprintf(stderr, "Models:\n  DiT: %s\n  TE:  %s\n  VAE: %s\n",
                            paths.dit_path.c_str(), paths.te_path.c_str(), paths.vae_path.c_str());
                }

                fibo2::Fibo2Pipeline pipeline(paths, rcfg);

                if (do_enhance) {
                    fibo2::EnhanceResult eres;
                    if (!params.random_seed && ecfg.seed == 0)
                        ecfg.seed = params.seed;
                    auto ecb = [&](const std::string& msg, float frac) {
                        if (!verbose) return;
                        fprintf(stderr, "\r[%3.0f%%] %-60s", frac * 100.0f, msg.c_str());
                        fflush(stderr);
                    };
                    if (!pipeline.enhance_prompt(ecfg, params.prompt, params.input_images, eres, ecb, nullptr, &err)) {
                        if (verbose) fprintf(stderr, "\n");
                        fprintf(stderr, "Prompt enhancement failed: %s\n", err.c_str());
                        exit_code = 1;
                        ok = false;
                    } else {
                        if (verbose) {
                            fprintf(stderr, "\nEnhanced prompt via %s (%d tokens, %.2fs)\n",
                                    eres.backend_used.c_str(), eres.generated_tokens, eres.elapsed_ms / 1000.0);
                        }
                        params.prompt = eres.enhanced_prompt;
                        if (enhance_only) {
                            fprintf(stdout, "%s\n", params.prompt.c_str());
                            fflush(stdout);
                            ok = false; // skip image generation, exit_code remains 0
                        } else if (verbose) {
                            fprintf(stderr, "--- Enhanced Prompt ---\n%s\n-----------------------\n", params.prompt.c_str());
                        }
                    }
                }

                if (ok) {
                fibo2::GenerateResult res;
                std::string last_stage;
                auto prog_cb = [&](const fibo2::ProgressEvent& ev) {
                    if (!verbose) return;
                    if (ev.stage == "denoise") {
                        fprintf(stderr, "\r[%3.0f%%] %-60s", ev.fraction * 100.0f, ev.message.c_str());
                        fflush(stderr);
                    } else if (ev.stage != last_stage) {
                        if (last_stage == "denoise") fprintf(stderr, "\n");
                        fprintf(stderr, "[%3.0f%%] %s\n", ev.fraction * 100.0f, ev.message.c_str());
                    }
                    last_stage = ev.stage;
                };

                if (!pipeline.generate(params, res, prog_cb, nullptr, &err)) {
                    if (last_stage == "denoise") fprintf(stderr, "\n");
                    fprintf(stderr, "Generation failed: %s\n", err.c_str());
                    exit_code = 1;
                } else {
                    for (size_t b = 0; b < res.images.size(); b++) {
                        std::string out_file = fibo2::make_batch_output_path(output_path, (int)b, (int)res.images.size());
                        if (!fibo2::save_rgb_image(out_file, res.images[b])) {
                            fprintf(stderr, "Failed to save '%s'\n", out_file.c_str());
                            exit_code = 1;
                            break;
                        }
                        fprintf(stderr, "Saved %s (%dx%d, seed=%llu)\n",
                                out_file.c_str(), res.width, res.height, (unsigned long long)(res.seed + b));
                    }
                    if (verbose) {
                        fprintf(stderr,
                                "Timings: TE=%.2fs%s Pre=%.2fs Load=%.2fs Denoise=%.2fs VAE_Dec=%.2fs | Total=%.2fs\n",
                                res.timings.text_encode_ms / 1000.0,
                                res.is_edit ? (" VAE_Enc=" + std::to_string(res.timings.vae_encode_ms / 1000.0).substr(0, 4) + "s").c_str() : "",
                                res.timings.dit_precompute_ms / 1000.0,
                                res.timings.dit_load_ms / 1000.0,
                                res.timings.denoise_ms / 1000.0,
                                res.timings.vae_decode_ms / 1000.0,
                                res.timings.total_ms / 1000.0);
                    }
                }
                } // if (ok)
            } else {
                exit_code = 1;
            }
        }
    }

#if NCNN_VULKAN
    if (rcfg.gpu_id >= 0)
        ncnn::destroy_gpu_instance();
#endif
    return exit_code;
}
