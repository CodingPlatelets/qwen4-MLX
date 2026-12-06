# Qwen4 MLX

Run Qwen4-35B-A3B-FP8 on Apple Silicon with MLX and MLX-VLM built from source. This repository provides Hugging Face FP8 checkpoint conversion, serving with MTP and prefix caching, Instruments profiling, and optional Xcode Metal replay.

The `mlx/` and `mlx-vlm/` submodules pin exact commits from the project's GitHub forks. The `qwen4` branch in the MLX-VLM fork carries the Qwen4 MTP scheduling and decode fusion changes. The CMake dependencies for the Apple build are included in `third_party/`. [MLX fork](https://github.com/CodingPlatelets/mlx/tree/qwen4) · [MLX-VLM fork](https://github.com/CodingPlatelets/mlx-vlm/tree/qwen4)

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

The default endpoint is `http://127.0.0.1:18081/v1`, and the model ID is `qwen4-35b-a3b`. MTP and in-memory prefix caching are enabled.

## Profile performance

Provide a local PNG. The preparation script downloads the pinned Andarium README and verifies its hash. You can also supply the same file locally with `--readme`. To reproduce the published case, use the original screenshot and pass `--require-original`. For comparisons with a different PNG, use the same image in every run.

```sh
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

The default output is a lightweight Instruments `.trace` and MTP metrics for the warm request. Use `--include-prefill` to record complete cold and warm requests, `--perfetto` to export a Perfetto archive, or `--gputrace` to produce an Xcode replay package with GPU buffers. [Serving and profiling guide](chatgpt/README.md)

### Standard-case benchmark

Measured on December 6, 2026, on an Apple M5 Ultra with 96 GB of memory and macOS 27.2.1. The fixed Andarium case uses the original screenshot and pinned README. A single Qwen4-35B-A3B MXFP8 instance serves requests sequentially with the MTP drafter, in-memory prefix caching, asynchronous MLX scheduling, and 2,048-token chunked prefill. The table records measurements from the source snapshot that preceded the submodule migration. [Benchmarked source snapshot](https://github.com/CodingPlatelets/qwen4-MLX/tree/c8fa3b39d27afa79415dfe39f765980a8b19335b) · [Benchmark results commit](https://github.com/CodingPlatelets/qwen4-MLX/commit/11bbcfa13d7a306a2f65a453ef3311df24d59300)

| Prefix cache | ISL (tokens) | Cached tokens | TTFT (s) | TPOT (ms/token) |
| --- | ---: | ---: | ---: | ---: |
| Cold | 43,975 | 0 | 13.496 | 13.05 |
| Warm | 43,975 | 43,974 | 0.590 | 14.15 |

Each pair starts with a cold request under a fresh cache tenant and then repeats the same input. Each request generates 20 tokens. Results are medians of three measured pairs after one warm-up pair. TTFT measures the time from request submission to the first text output. TPOT divides the time from the first to the last text output by 19. After preparing the fixed inputs, run `./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp` to measure one pair without recording a trace.

Model weights, replay packages, profiler traces, build products, and benchmark image and text fixtures are prepared or generated locally. The project uses the MIT License. Dependencies, external models, and the benchmark inputs are governed by their respective upstream licenses. [MIT License](LICENSE) · [Third-party notices](NOTICE.md)
