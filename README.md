# fibo2-ncnn-vulkan

**English** | [Русский](README.ru.md)

Standalone C++17 inference engine for **Bria Fibo 2.0** (Text-to-Image and Single/Multi-Image Editing) built on **ncnn + Vulkan**, inspired by [qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan).

Loads standard `.safetensors` checkpoints directly with zero Python, PyTorch, or CUDA dependencies — runs on any Vulkan GPU (NVIDIA / AMD / Intel) as well as CPU (`-g -1`).

## Features

- **Text-to-Image Generation**:
  - Plain-text prompts and structured Fibo 2.0 VGL JSON descriptions.
  - Arbitrary resolutions divisible by 16 (`1024×1024`, `1280×720`, `720×1280`, etc.).
- **Single & Multi-Image Editing**:
  - Pixel-aligned single-image editing (`-i image.png`).
  - Multi-reference image editing with up to 16 reference images (`-i a.png -i b.png`, referencing `<image_1>`, `<image_2>` in the prompt).
  - Complete end-to-end pipeline: Qwen3-VL-4B Vision (24 ViT blocks + 3 DeepStack mergers) + Qwen3-VL-4B LLM (35 layers, 6× 7680-dim bundles) + FLUX.2 AutoencoderKL VAE + Fibo 2.0 8.2B DiT (Perceiver + 44 transformer blocks + 5 cross-attention injections + 3D Axial RoPE).
- **Deep Vulkan Tensor Core Optimizations (INT8-ConvRot + FP16-TC FlashAttention + Ref KV Cache)**:
  - **Custom `FiboFlashAttn` (`128×32`, 8 warps, `FP16×FP16→FP16` KHR Cooperative Matrix)** with scale-invariant online softmax, 2 barriers per tile, and zero register spilling (**3.1–3.4×** faster than stock `sdpa_fa_cm`), featuring direct 2D output and zero-copy dual-KV support `(K, V) + (K_ref, V_ref)`.
  - **Operator Kernel Fusion** + end-to-end `elempack=1` layout (zero redundant `Packing` copies): `FiboNormModRot` (`RMSNorm + Modulate + ConvRot256`), `FiboQKVPrep` (`ChannelScale + Slice + Reshape/Permute + QK-Norm + 3D Axial RoPE` in a single barrier-free warp pass), `SwiGLUConvRot` (`ChannelScale + SwiGLU + ConvRot256` with 16-byte `uvec4` loads/stores), `FiboNormGateRes` (`ChannelScale + RMSNorm + GateRes`).
  - **Reference-Image KV Caching (`FluxKVCache` / `KV-Edit`, arXiv:2502.17363)** for editing: step 0 captures `(K_ref, V_ref)` for clean reference tokens in raw BF16 (`FiboSliceTail`), and steps 1..N-1 run only `[gist, target]` tokens while attending zero-copy to the cached reference K/V (**~2×** faster edit steps, `PSNR = 28.4 dB` vs uncached; toggleable via `--no-kv-cache` or in the UI).
  - **L1-cached 16×32 INT8 weight repacking** in `Gemm_vulkan` (**3×** faster model loading, **8×** faster streaming) + **async double-buffered ping-pong streaming** (`std::thread` + DMA transfer queue `queueT` overlapped with compute queue `queueC` → `stream_wait ≈ 0.00s` at 1024×1024).
  - Zero-copy `mmap` weight loading directly from `.safetensors` (supports both `INT8-ConvRot` / `INT8` and `BF16` / `FP16` / `FP32` checkpoints).
- **Multi-LoRA Support (`--lora` & Multi-Select UI Dropdown)**:
  - Auto-discovers any compatible Fibo 2.0 LoRAs in `loras/` (Diffusers PEFT `transformer.*`, ComfyUI `diffusion_model.*`, Kohya/LyCORIS, split `to_q/to_k/to_v`/`to_out.0`/`w1`/`w3` and fused `qkv`/`to_kv`/`w13`).
  - Exact BF16/FP32 low-rank parallel branch over INT8-ConvRot weights with zero requantization loss (covers `Perceiver`, `cross_attention`, `noise_refiner`, and all 44 DiT blocks).
- **Prompt Enhancement (Built-in Qwen3-VL Autoregressive & External `llama.cpp`)**:
  - **Built-in autoregressive `Qwen3-VL-4B`** running directly on the already-present `--te` checkpoint using ncnn's native Vulkan `SDPA` KV-cache — zero extra downloads, full Vision understanding of reference images in Edit mode, expanding short prompts into valid Fibo 2.0 **VGL JSON** blueprints or rich text.
  - **External `llama.cpp` runner** (`--llama-bin`, `--llama-model`, optional `--llama-mmproj` + `--llama-args`) supporting any GGUF model (`FIBO-VLM-prompt-to-JSON`, `Qwen3-VL`, `Gemma 3`, etc.) via `llama-cli` / `llama-mtmd-cli` / `llama-completion`, configurable both via CLI and directly inside Studio UI (`✦ Enhance`, hotkey `X` / `Ctrl+Shift+E`).
- **Embedded Studio Web UI (`--ui`)**:
  - Single self-contained binary (embedded HTTP + SSE server, zero runtime dependencies).
  - Generate & Edit modes, drag-and-drop and clipboard paste (`Ctrl+V`) for reference images, interactive Before/After split comparator (`Space`), hold-to-peek original (`B`), send output straight back to Edit (`S`), searchable multi-LoRA dropdown with per-adapter strength sliders (`A`), gallery history with metadata restore (`U`), and full keyboard shortcuts.

## Building

Dependencies: `cmake`, `ninja` (or `make`), C++17 compiler, `glslang`, `libpng`, `libjpeg`, `libwebp`, Vulkan SDK / loader.

```bash
git clone --recursive https://github.com/SpasaevDonut/fibo2-ncnn-vulkan.git
cd fibo2-ncnn-vulkan
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

> During configuration, CMake automatically applies [`patches/ncnn-fast-int8-repack.patch`](patches/ncnn-fast-int8-repack.patch) to the `third_party/ncnn` submodule for L1-cached INT8 weight repacking.

Output binary: `./build/fibo2-ncnn-vulkan`.

## Model Weights (Download)

Works out-of-the-box with all files from the official **[Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0)** repository (`int8_convrot` is recommended for 8–12 GB GPUs; `bf16` is also supported directly without conversion):

| Component | Recommended (`INT8-ConvRot`) | Alternative (`BF16`) | Target Directory |
|---|---|---|---|
| **DiT (Edit + T2I, 4 steps)** | [`fibo2_edit_turbo_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors) *(8.4 GB)* | [`fibo2_edit_turbo_bf16.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/diffusion_models/fibo2_edit_turbo_bf16.safetensors) / `fibo2_dev_*` | `models/fibo2/diffusion_models/` |
| **Text Encoder (Qwen3-VL-4B)** | [`qwen3vl_4b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors) *(4.9 GB)* | [`qwen3vl_4b_bf16.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors) | `models/fibo2/text_encoders/` |
| **VAE (FLUX.2)** | [`flux2-vae.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/vae/flux2-vae.safetensors) *(336 MB)* | — | `models/fibo2/vae/` |
| **LoRA *(optional, recommended for Edit)*** | **[ForceEdit-Fibo-2.0-edit-turbo](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo)** ([`pytorch_lora_weights.safetensors`](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo/resolve/main/pytorch_lora_weights.safetensors), *52 MB*) — preserves color & consistency across multi-turn edits | any compatible Fibo 2.0 LoRA (e.g. [`fibo_2.0_turbo_lora`](https://huggingface.co/Comfy-Org/Fibo-2.0/tree/main/loras)) | `models/fibo2/loras/` |

Quick download of the minimal INT8-ConvRot set:

```bash
huggingface-cli download Comfy-Org/Fibo-2.0 \
  diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors \
  text_encoders/qwen3vl_4b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir models/fibo2

# Optional: ForceEdit LoRA for drift-free iterative editing
mkdir -p models/fibo2/loras
curl -L https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo/resolve/main/pytorch_lora_weights.safetensors \
  -o models/fibo2/loras/fibo2_forceedit.safetensors
```

## CLI Usage

Model paths are resolved in the following priority order:
1. Explicit CLI flags: `-m / --model-dir <dir>` or individual overrides `--dit`, `--te`, `--vae`, `--lora-dir`.
2. Environment variable: `FIBO2_MODEL_DIR=/path/to/fibo2`.
3. Auto-detection in `./models/fibo2` or `./models` (expecting `diffusion_models/`, `text_encoders/`, `vae/`, and optional `loras/`).

### Text-to-Image Generation

```bash
./build/fibo2-ncnn-vulkan \
  -p "A cinematic close-up photo of an orange tabby cat wearing vintage brass aviator goggles on a wooden workbench" \
  -s 1024,1024 -r 42 -o cat.png
```

Structured VGL JSON prompt (inline or via `@prompt.json`):

```bash
./build/fibo2-ncnn-vulkan -p @prompt.json -s 1280,720 -o wide.png
```

### Image Editing (Single & Multi-Reference)

```bash
# Edit with ForceEdit LoRA (prevents color drift / warm cast over iterative edits)
./build/fibo2-ncnn-vulkan \
  -i cat.png \
  --lora fibo2_forceedit.safetensors:1.0 \
  -p "Give the cat a cozy knitted dark green wool scarf around its neck" \
  -o cat_scarf.png

# Stack multiple LoRAs (repeat --lora as needed)
./build/fibo2-ncnn-vulkan \
  -i cat.png \
  --lora fibo2_forceedit.safetensors:1.0 \
  --lora another_style.safetensors:0.7 \
  -p "..." -o out.png

# Multi-reference editing (up to 16 input images)
./build/fibo2-ncnn-vulkan \
  -i cat.png -i car.png \
  -p "Place the orange cat from <image_1> sitting on the hood of the red car from <image_2>" \
  -s 1024,768 -o composite.png
```

### Prompt Enhancement (VGL JSON / Rich Text)

```bash
# Built-in autoregressive Qwen3-VL-4B (uses your existing --te weights, no extra download)
./build/fibo2-ncnn-vulkan --enhance builtin -p "cyberpunk cat eating ramen in rainy Tokyo" -o cat.png

# Vision-aware Edit enhancement (sees the input image, outputs Edit VGL JSON)
./build/fibo2-ncnn-vulkan -i cat.png --enhance builtin --enhance-only -p "add a red knitted scarf"

# External llama.cpp binary with any GGUF (+ optional --llama-mmproj for vision in Edit mode)
./build/fibo2-ncnn-vulkan \
  --enhance llama \
  --llama-bin /path/to/llama-mtmd-cli \
  --llama-model /path/to/FIBO-VLM-prompt-to-JSON.gguf \
  --llama-mmproj /path/to/mmproj.gguf \
  --llama-args "-ngl 99 -c 4096" \
  -p "a cozy mountain cabin at dusk" -o cabin.png
```

### CLI Options

| Flag | Description |
|---|---|
| `-p, --prompt TEXT` | Prompt (plain text, Fibo 2.0 VGL JSON, or `@file`) |
| `-n, --negative TEXT` | Negative prompt (active when `CFG > 1.0`; empty → official null caption) |
| `-i, --input IMAGE` | Reference image for editing (repeatable up to 16 images) |
| `-o, --output PATH` | Output path (`.png` / `.jpg` / `.webp`, default: `output.png`) |
| `-s, --size W,H` | Output resolution (`0,0` = `1024×1024` for T2I, trained ~1MP size for Edit) |
| `-l, --steps N` | Sampling steps (auto: `4` for Turbo, `50` for Dev) |
| `-w, --cfg SCALE` | CFG scale (auto: `1.0` for Turbo, `5.0` for Dev) |
| `-r, --seed N` | Random seed (default: random) |
| `-b, --batch N` | Batch size |
| `--shift FLOAT` | `ModelSamplingFlux` shift (default: `1.15`) |
| `--scheduler NAME` | `simple` (default) or `flux2` |
| `--no-kv-cache` | Disable Reference-Image KV Caching in Edit mode (full token pass on every step) |
| `--enhance [BACKEND]` | Enhance prompt before generation (`auto`, `builtin`, or `llama`) |
| `--enhance-only` | Run prompt enhancement only, print result to stdout, and exit |
| `--enhance-mode MODE` | `vgl` (Fibo 2.0 VGL JSON, default) or `text` (rich natural language) |
| `--enhance-tokens N` | Max generated tokens for enhancement (default: `768`) |
| `--enhance-temp F` | Sampling temperature for enhancement (default: `0.6`; `0` = greedy) |
| `--llama-bin PATH` | Path to `llama.cpp` binary (`llama-cli`, `llama-mtmd-cli`, `llama-completion`) |
| `--llama-model PATH` | Path to `.gguf` model for `llama.cpp` prompt enhancement |
| `--llama-mmproj PATH` | Optional `.gguf` vision projector for `llama.cpp` in Edit mode |
| `--llama-args STR` | Extra CLI arguments forwarded to `llama.cpp` (e.g. `"-ngl 99 -c 4096"`) |
| `-m, --model-dir DIR` | Model root directory |
| `--lora FILE[:STRENGTH]` | Apply LoRA adapter with optional strength (default `1.0`, repeatable) |
| `--lora-dir DIR` | Override LoRA directory (default: `<model-dir>/loras`) |
| `-g, --gpu ID` | Vulkan GPU index, or `-1` for CPU |
| `--low-vram MODE` | `-1` auto hybrid (default), `0` force resident VRAM, `1` full streaming |

## Studio Web UI & Keybinds

```bash
./build/fibo2-ncnn-vulkan --ui --port 7860 --output-dir ./outputs
```

Open `http://127.0.0.1:7860` in your browser.

### Keyboard Shortcuts

| Key | Action |
|---|---|
| `Ctrl+Enter` | Run generation / edit (works directly inside text fields) |
| `/` | Focus prompt box |
| `G` / `Alt+G` | Switch to **Generate** mode |
| `E` / `Alt+E` | Switch to **Edit** mode |
| `Ctrl+V` | Paste clipboard image as reference (auto-switches to Edit) |
| `O` | Open file picker to add reference image(s) |
| `S` | Send current output to **Edit** (iterative editing loop) |
| `Space` | Toggle interactive **Before / After** split comparison |
| `B` *(hold)* | Quick peek at original reference image |
| `1` – `6` | Aspect ratio presets (`Auto`, `1:1`, `16:9`, `9:16`, `4:3`, `3:2`) |
| `R` / `L` | Randomize seed / lock seed |
| `J` | Insert / format Fibo 2.0 VGL JSON template |
| `X` / `Ctrl+Shift+E` | Enhance prompt into VGL JSON or rich text (Built-in Qwen3-VL or `llama.cpp`) |
| `A` | Toggle multi-select LoRA dropdown |
| `U` / `C` / `D` | Reuse parameters from history / copy seed / download PNG |
| `←` / `→` | Navigate gallery history |
| `+` / `-` / `F` | Zoom in / zoom out / fit to viewport |
| `Esc` | Blur input / close popover / cancel active generation |
| `?` | Show shortcut cheat sheet |

## Benchmarks (NVIDIA GeForce RTX 5050 Laptop 8 GB, `fibo2_edit_turbo_int8_convrot`, 4 steps)

| Workload | Total Time | DiT Denoise | Breakdown (`TE / Pre / Load / VAE`) |
|---|---:|---:|---|
| `512×512` Generate (T2I) | **13.6s** | **7.4s** | `TE 2.0s`, `Pre 0.5s`, `Load 2.0s`, `VAE 1.3s` |
| `512×512` Edit (1 ref, KV Cache) | **19.2s** | **10.0s** | `TE 3.8s`, `VAE_Enc 0.7s`, `Load 2.4s`, `VAE_Dec 1.3s` |
| `1024×1024` Generate (T2I) | **35.2s** | **25.8s** | `TE 2.1s`, `Pre 0.5s`, `Load 1.9s`, `VAE 4.6s` |
| `1024×1024` Edit (1 ref, KV Cache) | **53.6s** | **40.4s** | `TE 4.0s`, `VAE_Enc 2.2s`, `Load 1.4s`, `VAE_Dec 4.7s` |
| `1024×1024` Edit + `ForceEdit` LoRA | **61.8s** | **48.5s** | `TE 4.1s`, `VAE_Enc 2.2s`, `Load 1.4s`, `VAE_Dec 4.6s` |
| `768×512` Multi-Edit (2 refs, `seq=10176`) | **77.2s** | **63.7s** | `TE 5.0s`, `VAE_Enc 4.2s`, `Load 1.5s`, `VAE_Dec 1.9s` |
