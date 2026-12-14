# fibo2-ncnn-vulkan

[English](README.md) | **Русский**

Нативная C++17 реализация инференса **Bria Fibo 2.0** (Text-to-Image и Single/Multi-Image Editing) на базе **ncnn + Vulkan**, вдохновлённая [qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan).

Работает напрямую с оригинальными `.safetensors` весами без Python, PyTorch и CUDA — на любом Vulkan GPU (NVIDIA / AMD / Intel) и на CPU (`-g -1`).

## Возможности

- **Генерация изображений (Text-to-Image)**:
  - Обычные текстовые промпты и структурированные Fibo 2.0 VGL JSON-описания.
  - Любые разрешения, кратные 16 (`1024×1024`, `1280×720`, `720×1280` и т.д.).
- **Редактирование изображений (Image Editing)**:
  - Одиночное редактирование с попиксельным выравниванием (`-i image.png`).
  - Мульти-референсное редактирование до 16 изображений (`-i a.png -i b.png`, ссылки `<image_1>`, `<image_2>` в инструкции).
  - Полный пайплайн Qwen3-VL-4B Vision (24 ViT-блока + 3 DeepStack-мерджера) + Qwen3-VL-4B LLM (35 слоёв, 6 бандлов по 7680) + FLUX.2 AutoencoderKL VAE + Fibo 2.0 8.2B DiT (Perceiver + 44 блока + 5 cross-attention инъекций + 3D Axial RoPE).
- **Глубокая оптимизация под Vulkan Tensor Cores (INT8-ConvRot + FP16-TC FlashAttention + Ref KV Cache)**:
  - **Кастомный `FiboFlashAttn` (`128×32`, 8 warps, FP16×FP16→FP16 KHR Cooperative Matrix)** со scale-invariant онлайн-softmax, 2 барьерами на тайл и нулевым регистровым спиллингом (**3.1–3.4×** быстрее штатного `sdpa_fa_cm`), с прямым 2D-выходом и встроенной zero-copy поддержкой двойного KV `(K, V) + (K_ref, V_ref)`.
  - **Слияние операторов (Kernel Fusion)** + сквозной `elempack=1` (ноль лишних `Packing`-копий): `FiboNormModRot` (`RMSNorm + Modulate + ConvRot256`), `FiboQKVPrep` (`ChannelScale + Slice + Reshape/Permute + QK-Norm + 3D Axial RoPE` за 1 warp-проход без барьеров), `SwiGLUConvRot` (`ChannelScale + SwiGLU + ConvRot256` с 16-байтным `uvec4`), `FiboNormGateRes` (`ChannelScale + RMSNorm + GateRes`).
  - **Reference-Image KV Caching (`FluxKVCache` / `KV-Edit`, arXiv:2502.17363)** для редактирования: шаг 0 кэширует `(K_ref, V_ref)` чистых референсных токенов в сыром BF16 (`FiboSliceTail`), а шаги 1..N-1 прогоняют только `[gist, target]` с zero-copy вниманием к кэшу (**~2×** ускорение шагов Edit, `PSNR = 28.4 dB`, отключается флагом `--no-kv-cache` или галочкой в UI).
  - **L1-кэшируемая 16×32 перепаковка INT8-весов** в `Gemm_vulkan` (**3×** быстрее загрузки и **8×** быстрее стриминга) + **асинхронный double-buffered ping-pong стриминг** (`std::thread` + DMA-очередь `queueT` параллельно с compute-очередью `queueC` → `stream_wait ≈ 0.00s` на 1024×1024).
  - Zero-copy `mmap` загрузка весов напрямую из `.safetensors` (поддержка и INT8-ConvRot, и BF16/FP32 чекпоинтов).
- **Поддержка нескольких LoRA одновременно (`--lora` и мульти-дропдаун в UI)**:
  - Автоматически распознаёт любые совместимые Fibo 2.0 LoRA из папки `loras/` (Diffusers PEFT `transformer.*`, ComfyUI `diffusion_model.*`, Kohya/LyCORIS, раздельные `to_q/to_k/to_v`/`to_out.0`/`w1`/`w3` и объединённые `qkv`/`to_kv`/`w13`).
  - Точная низкоранговая ветка в BF16/FP32 поверх INT8-ConvRot весов без потерь на повторное квантование (включая `Perceiver`, `cross_attention`, `noise_refiner` и все 44 блока).
- **Prompt Enhancement (встроенная авторегрессионка Qwen3-VL и внешний `llama.cpp`)**:
  - **Встроенный авторегрессионный `Qwen3-VL-4B`** прямо на уже скачанном `--te` чекпоинте с нативным Vulkan `SDPA` KV-cache в ncnn — без дополнительных моделей, с полным Vision-анализом референсов в Edit-режиме; разворачивает короткий промпт в валидный **VGL JSON** Fibo 2.0 или подробный текст.
  - **Вызов внешнего бинаря `llama.cpp`** (`--llama-bin`, `--llama-model`, опциональный `--llama-mmproj` + `--llama-args`) с любой GGUF-моделью (`FIBO-VLM-prompt-to-JSON`, `Qwen3-VL`, `Gemma 3` и др.) через `llama-cli` / `llama-mtmd-cli` / `llama-completion`, настраивается и флагами CLI, и прямо в Studio UI (`✦ Enhance`, хоткей `X` / `Ctrl+Shift+E`).
- **Встроенный Studio Web UI (`--ui`)**:
  - Один самодостаточный бинарь (встроенный HTTP+SSE сервер без внешних зависимостей).
  - Режимы Generate и Edit, drag-and-drop и вставка референсов из буфера обмена (`Ctrl+V`), интерактивный сплит-компаратор «До / После» (`Space`) и быстрый просмотр оригинала (удержание `B`), отправка результата обратно в Edit (`S`), галерея истории с сохранением метаданных и удобные кейбинды.

## Сборка

Зависимости: `cmake`, `ninja` (или `make`), компилятор C++17, `glslang`, `libpng`, `libjpeg`, `libwebp`, Vulkan SDK / loader.

```bash
git clone --recursive https://github.com/SpasaevDonut/fibo2-ncnn-vulkan.git
cd fibo2-ncnn-vulkan
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

> При конфигурировании CMake автоматически применяет патч [`patches/ncnn-fast-int8-repack.patch`](patches/ncnn-fast-int8-repack.patch) к сабмодулю `third_party/ncnn` для ускорения перепаковки INT8-весов.

Исполняемый файл: `./build/fibo2-ncnn-vulkan`.

## Веса (Download)

Движок работает напрямую со всеми файлами из официального репозитория **[Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0)** (`int8_convrot` рекомендуется для 8–12 GB GPU, `bf16` тоже поддерживается без конвертации):

| Компонент | Файл (рекомендуемый INT8-ConvRot) | Альтернатива (BF16) | Папка |
|---|---|---|---|
| **DiT (Edit + T2I, 4 шага)** | [`fibo2_edit_turbo_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors) *(8.4 GB)* | [`fibo2_edit_turbo_bf16.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/diffusion_models/fibo2_edit_turbo_bf16.safetensors) / `fibo2_dev_*` | `models/fibo2/diffusion_models/` |
| **Text Encoder (Qwen3-VL-4B)** | [`qwen3vl_4b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors) *(4.9 GB)* | [`qwen3vl_4b_bf16.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors) | `models/fibo2/text_encoders/` |
| **VAE (FLUX.2)** | [`flux2-vae.safetensors`](https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/vae/flux2-vae.safetensors) *(336 MB)* | — | `models/fibo2/vae/` |
| **LoRA *(опционально, рекомендуется для Edit)*** | **[ForceEdit-Fibo-2.0-edit-turbo](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo)** ([`pytorch_lora_weights.safetensors`](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo/resolve/main/pytorch_lora_weights.safetensors), *52 MB*) — сохраняет цвета и консистентность при многошаговом редактировании | любые совместимые Fibo 2.0 LoRA (например [`fibo_2.0_turbo_lora`](https://huggingface.co/Comfy-Org/Fibo-2.0/tree/main/loras)) | `models/fibo2/loras/` |

Быстрая загрузка минимального комплекта (`hf` / `huggingface-cli`):

```bash
huggingface-cli download Comfy-Org/Fibo-2.0 \
  diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors \
  text_encoders/qwen3vl_4b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir models/fibo2

# Опционально: ForceEdit LoRA для чистого многошагового редактирования
mkdir -p models/fibo2/loras
curl -L https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo/resolve/main/pytorch_lora_weights.safetensors \
  -o models/fibo2/loras/fibo2_forceedit.safetensors
```

## Использование (CLI)

Пути к весам задаются одним из способов (в порядке приоритета):
1. Явными флагами `-m / --model-dir <dir>` или `--dit` / `--te` / `--vae` / `--lora-dir`.
2. Переменной окружения `FIBO2_MODEL_DIR=/path/to/fibo2`.
3. Автоматическим поиском в `./models/fibo2` или `./models` (ожидается структура `diffusion_models/`, `text_encoders/`, `vae/`, опционально `loras/`).

### Генерация (Text-to-Image)

```bash
./build/fibo2-ncnn-vulkan \
  -p "A cinematic close-up photo of an orange tabby cat wearing vintage brass aviator goggles on a wooden workbench" \
  -s 1024,1024 -r 42 -o cat.png
```

Структурированный VGL JSON-промпт (или `@prompt.json`):

```bash
./build/fibo2-ncnn-vulkan -p @prompt.json -s 1280,720 -o wide.png
```

### Редактирование (Single & Multi-Image Edit)

```bash
# Редактирование с ForceEdit LoRA (против дрейфа / жёлтого фильтра)
./build/fibo2-ncnn-vulkan \
  -i cat.png \
  --lora fibo2_forceedit.safetensors:1.0 \
  -p "Give the cat a cozy knitted dark green wool scarf around its neck" \
  -o cat_scarf.png

# Несколько LoRA сразу (флаг --lora можно указывать многократно)
./build/fibo2-ncnn-vulkan \
  -i cat.png \
  --lora fibo2_forceedit.safetensors:1.0 \
  --lora another_style.safetensors:0.7 \
  -p "..." -o out.png

# Мульти-референсное редактирование (до 16 изображений)
./build/fibo2-ncnn-vulkan \
  -i cat.png -i car.png \
  -p "Place the orange cat from <image_1> sitting on the hood of the red car from <image_2>" \
  -s 1024,768 -o composite.png
```

### Улучшение промпта (VGL JSON / Rich Text)

```bash
# Встроенный авторегрессионный Qwen3-VL-4B (на уже скачанных --te весах, без доп. моделей)
./build/fibo2-ncnn-vulkan --enhance builtin -p "cyberpunk cat eating ramen in rainy Tokyo" -o cat.png

# Vision-анализ референса для Edit (видит картинку, выдаёт Edit VGL JSON)
./build/fibo2-ncnn-vulkan -i cat.png --enhance builtin --enhance-only -p "add a red knitted scarf"

# Внешний бинарь llama.cpp с любой GGUF (+ опциональный --llama-mmproj для vision в Edit)
./build/fibo2-ncnn-vulkan \
  --enhance llama \
  --llama-bin /path/to/llama-mtmd-cli \
  --llama-model /path/to/FIBO-VLM-prompt-to-JSON.gguf \
  --llama-mmproj /path/to/mmproj.gguf \
  --llama-args "-ngl 99 -c 4096" \
  -p "a cozy mountain cabin at dusk" -o cabin.png
```

### Основные флаги CLI

| Флаг | Описание |
|---|---|
| `-p, --prompt TEXT` | Промпт (текст, VGL JSON или `@file`) |
| `-n, --negative TEXT` | Негативный промпт (при `CFG > 1.0`; пустой → официальный null caption) |
| `-i, --input IMAGE` | Референсное изображение для редактирования (можно повторять до 16 раз) |
| `-o, --output PATH` | Выходной файл (`.png` / `.jpg` / `.webp`, по умолчанию `output.png`) |
| `-s, --size W,H` | Размер (`0,0` = `1024×1024` для T2I, trained ~1MP размер для Edit) |
| `-l, --steps N` | Число шагов (авто: `4` для Turbo, `50` для Dev) |
| `-w, --cfg SCALE` | CFG scale (авто: `1.0` для Turbo, `5.0` для Dev) |
| `-r, --seed N` | Сид генерации (по умолчанию случайный) |
| `-b, --batch N` | Размер батча |
| `--shift FLOAT` | Shift для `ModelSamplingFlux` (по умолчанию `1.15`) |
| `--scheduler NAME` | `simple` (по умолчанию) или `flux2` |
| `--no-kv-cache` | Отключить кэширование KV референсов в Edit (полный прогон всех токенов) |
| `--enhance [BACKEND]` | Улучшить промпт перед генерацией (`auto`, `builtin` или `llama`) |
| `--enhance-only` | Только улучшить промпт, вывести результат в stdout и выйти |
| `--enhance-mode MODE` | `vgl` (Fibo 2.0 VGL JSON, по умолчанию) или `text` (подробный текст) |
| `--enhance-tokens N` | Максимум токенов генерации промпта (по умолчанию `768`) |
| `--enhance-temp F` | Температура сэмплирования (по умолчанию `0.6`; `0` = greedy) |
| `--llama-bin PATH` | Путь к бинарю `llama.cpp` (`llama-cli`, `llama-mtmd-cli`, `llama-completion`) |
| `--llama-model PATH` | Путь к `.gguf` модели для `llama.cpp` |
| `--llama-mmproj PATH` | Опциональный `.gguf` vision-проектор для `llama.cpp` в Edit-режиме |
| `--llama-args STR` | Дополнительные флаги для `llama.cpp` (например `"-ngl 99 -c 4096"`) |
| `-m, --model-dir DIR` | Папка с весами |
| `--lora FILE[:STRENGTH]` | Подключить LoRA с весом (по умолчанию `1.0`, можно повторять) |
| `--lora-dir DIR` | Папка с LoRA (по умолчанию `<model-dir>/loras`) |
| `-g, --gpu ID` | Индекс Vulkan GPU или `-1` для CPU |
| `--low-vram MODE` | `-1` авто-гибрид (по умолчанию), `0` всё в VRAM, `1` потоковый режим |

## Studio Web UI и кейбинды

```bash
./build/fibo2-ncnn-vulkan --ui --port 7860 --output-dir ./outputs
```

Откройте `http://127.0.0.1:7860` в браузере.

### Горячие клавиши

| Клавиша | Действие |
|---|---|
| `Ctrl+Enter` | Запустить генерацию / редактирование (работает прямо из поля ввода) |
| `/` | Фокус на поле промпта |
| `G` / `Alt+G` | Переключить в режим **Generate** |
| `E` / `Alt+E` | Переключить в режим **Edit** |
| `Ctrl+V` | Вставить изображение из буфера обмена как референс (автопереход в Edit) |
| `O` | Добавить референсные изображения через диалог |
| `S` | Отправить текущий результат в **Edit** (итеративное редактирование) |
| `Space` | Включить / выключить сплит-сравнение **До / После** |
| `B` *(удерживать)* | Быстрый просмотр оригинального изображения |
| `1` – `6` | Пресеты пропорций (`Auto`, `1:1`, `16:9`, `9:16`, `4:3`, `3:2`) |
| `R` / `L` | Случайный сид / заблокировать сид |
| `J` | Вставить шаблон / отформатировать Fibo 2.0 VGL JSON |
| `X` / `Ctrl+Shift+E` | Улучшить промпт в VGL JSON или текст (встроенный Qwen3-VL или `llama.cpp`) |
| `A` | Открыть дропдаун мульти-выбора LoRA |
| `U` / `C` / `D` | Подставить параметры с фото / скопировать сид / скачать PNG |
| `←` / `→` | Навигация по галерее истории |
| `+` / `-` / `F` | Приблизить / отдалить / подогнать под экран |
| `Esc` | Убрать фокус / закрыть окно / отменить генерацию |
| `?` | Показать шпаргалку по всем горячим клавишам |

## Замеры (NVIDIA GeForce RTX 5050 Laptop 8 GB, `fibo2_edit_turbo_int8_convrot`, 4 шага)

| Режим | Полное время | DiT Denoise | Прочее (`TE / Pre / Load / VAE`) |
|---|---:|---:|---|
| `512×512` Generate (T2I) | **13.6с** | **7.4с** | `TE 2.0s`, `Pre 0.5s`, `Load 2.0s`, `VAE 1.3s` |
| `512×512` Edit (1 референс, KV Cache) | **19.2с** | **10.0с** | `TE 3.8s`, `VAE_Enc 0.7s`, `Load 2.4s`, `VAE_Dec 1.3s` |
| `1024×1024` Generate (T2I) | **35.2с** | **25.8с** | `TE 2.1s`, `Pre 0.5s`, `Load 1.9s`, `VAE 4.6s` |
| `1024×1024` Edit (1 референс, KV Cache) | **53.6с** | **40.4с** | `TE 4.0s`, `VAE_Enc 2.2s`, `Load 1.4s`, `VAE_Dec 4.7s` |
| `1024×1024` Edit + `ForceEdit` LoRA | **61.8с** | **48.5с** | `TE 4.1s`, `VAE_Enc 2.2s`, `Load 1.4s`, `VAE_Dec 4.6s` |
| `768×512` Multi-Edit (2 референса, `seq=10176`) | **77.2с** | **63.7с** | `TE 5.0s`, `VAE_Enc 4.2s`, `Load 1.5s`, `VAE_Dec 1.9s` |
