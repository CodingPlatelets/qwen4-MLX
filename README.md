# Qwen4 MLX

Run Qwen4-35B-A3B-FP8 on Apple Silicon with MLX and MLX-VLM built from source. This repository provides Hugging Face FP8 checkpoint conversion, serving with MTP and prefix caching, Instruments profiling, and optional Xcode Metal replay.

The `mlx/` and `mlx-vlm/` submodules pin exact commits from the project's GitHub forks. The `qwen4` branch in the MLX-VLM fork carries the Qwen4 MTP scheduling and decode fusion changes. The CMake dependencies for the Apple build are included in `third_party/`. [MLX fork](https://github.com/CodingPlatelets/mlx/tree/qwen4) · [MLX-VLM fork](https://github.com/CodingPlatelets/mlx-vlm/tree/qwen4)

## Performance (Apple M5 Ultra, 96 GB)

The canonical single-request multimodal benchmark (`chatgpt/benchmark.py`) runs 1 salted `X-APC-Cache: bypass` warmup followed by 1 zero-cache request on the `2048×2048` screenshot and `43,984`-token Andarium architecture prompt, generating `128` greedy tokens with a `1,048,576`-token context limit, NVFP4 4-bit KV, an FP8 pooled QSA indexer, and a 1-layer adaptive MTP drafter (deterministic output SHA-256 `bece3c8209acdc013cbd88a3d7b0f61c26507313518c9c3ece414892534853f7`).

| Metric | Measured result |
| --- | --- |
| **Uncached prefill** (`43,984` tok, 0 prefix/vision cache) | **`5.15 – 5.17 s` (`8,509 – 8,542 tok/s`)** with exact APC snapshot · **`4.78 s` (`9,202 tok/s`)** pure prefill |
| **Uncached TTFT** | **`5.45 – 5.51 s`** (`6.70 – 6.77 s` total 128-token request wall) |
| **APC warm hit** (`43,983 / 43,984` tok cached, 100%) | **`0.079 – 0.083 s` TTFT** (`15.6 ms` prefill · **`1.30 – 1.32 s` / `97.3 – 98.1 tok/s`** end-to-end wall) |
| **Decode throughput / TPOT** (`128` tok technical prose) | **`101.4 – 106.4 tok/s` (`9.40 – 9.86 ms` TPOT)** uncached · **`103.6 – 107.0 tok/s` (`9.35 – 9.65 ms` TPOT)** APC warm (`69 / 152` MTP drafts accepted = `45.4%` across `58` rounds) |
| **Prefill GPU utilization** (`xctrace`) | **`98.41%` GPU-span utilization (`1.59%` bubble)** · `274` command buffers |
| **Kernel efficiency & memory footprint** | Grouped MXFP8 MoE prefill **`88.3%–90.3%` MFU** · Multi-route MXFP8 decode QMV **`989.1 GB/s`** · ViT unpadded `BD=80` NAX SDPA **`89.9%` effective NAX util** · QSA NVFP4 sparse prefill **`64.0%–67.3%` MFU** · 44K KV + GDN state **`429 MiB`** (`6.04 GB` main KV at `1M` context) |

### Key Optimizations

- **GDN & MTP Replay**: Staged NAX `C=16` GDN prefill and `GDNReplay` `T=1..4` (`B0 + B1` ReplaySSM) with native sequential split-K verify parity.
- **MoE & Dense Projections**: Grouped MXFP8 MoE GEMM, `uint4` multi-route decode QMV, and 161-TG retiled/packed BF16 projections with native sequential split-K parity.
- **Attention & KV Compression**: QSA NVFP4 4-bit KV, FP8 pooled indexer, and `10/10` in-place buffer donation.
- **Vision & Residual Fusion**: Unpadded `BD=80` NAX ViT SDPA alongside 4-stream HC NAX/SIMD and SLC-normalized short-sequence fusion.
- **Runtime & Prefix Caching**: Lock-free Mach `host_statistics64` memory admission paired with post-TTFT async APC persistence.

## Build

You need an Apple Silicon Mac with macOS 27, Xcode with the Metal toolchain, Git, CMake, Ninja, and uv.

```sh
git clone --recurse-submodules https://github.com/CodingPlatelets/qwen4-MLX.git
cd qwen4-MLX
./chatgpt/build.sh
```

In an existing checkout, run `git submodule update --init --recursive` from the repository root after pulling changes to the pinned revisions.

Make source changes on the `qwen4` branch in the corresponding fork. To update the pin, check out the reviewed fork commit in the submodule and commit the submodule path here.

The build script creates three independent uv environments and builds the MLX Python extension and Metal kernels from the local submodules and bundled CMake dependencies. CMake source downloads are disabled for the Apple build. On the first run, uv can install CPython and Python dependencies. Xcode provides the system SDK and Metal toolchain. [Source revisions and licenses](NOTICE.md)

## Convert the checkpoint and start the server

These commands download the official FP8 checkpoint from Hugging Face, convert it to the main model and a separate MTP drafter under the sibling `../models/` directory, and start the server. Conversion requires enough disk space for the source checkpoint, converted weights, and temporary shards at the same time.

```sh
./mlx-vlm/.venv/bin/python chatgpt/prepare-checkpoint.py
./chatgpt/service.sh start
./chatgpt/.venv/bin/python chatgpt/debug.py --health-only
```

To use an existing Hugging Face snapshot, pass `--source /path/to/hf/snapshot` to the conversion script. Downloads use a pinned official FP8 revision by default. Pass `--revision <hf-commit>` to select a different revision. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)

The default endpoint is `http://127.0.0.1:18081/v1`, and the model ID is `qwen4-35b-a3b`. `chatgpt/serve.sh` enables MTP and in-memory APC prefix caching and defaults to native 4-bit NVFP4 KV storage (`--kv-quant-scheme nvfp4`), FP8 pooled QSA indexer keys (`--qsa-indexer-kv-dtype fp8`), and a 1,048,576-token context limit (`--max-kv-size 1048576`). Raw indexer keys stay BF16.

## Benchmark and profile

Run the canonical 128-token Andarium multimodal benchmark (uncached + follow-up APC warm hit) against the running server:

```sh
./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp --include-apc-warm
```

To prepare a local screenshot fixture and record a lightweight Instruments `.trace` (or pass `--include-prefill` / `--perfetto` for prefill or Perfetto export):

```sh
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

See the [Serving and profiling guide](chatgpt/README.md) for server environment flags, Instruments / Xcode Metal replay capture options, and MTP sweep tooling, and [Roofline calculator](qwen4_roofline_calculator.csv) for hardware roofline parameters.

Model weights, replay packages, profiler traces, build products, and benchmark image and text fixtures are prepared or generated locally. The project uses the MIT License. Dependencies, external models, and the benchmark inputs are governed by their respective upstream licenses. [MIT License](LICENSE) · [Third-party notices](NOTICE.md)
