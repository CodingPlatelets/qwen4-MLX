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

The default endpoint is `http://127.0.0.1:18081/v1`, and the model ID is `qwen4-35b-a3b`. `chatgpt/serve.sh` enables MTP and in-memory APC prefix caching and defaults to native 4-bit NVFP4 KV storage (`--kv-quant-scheme nvfp4`), FP8 pooled QSA indexer keys (`--qsa-indexer-kv-dtype fp8`), and a 1,048,576-token context limit (`--max-kv-size 1048576`). Raw indexer keys stay BF16.

## Profile performance

Provide a local PNG. The preparation script downloads the pinned Andarium README and verifies its hash. You can also supply the same file locally with `--readme`. To reproduce the published case, use the original screenshot and pass `--require-original`. For comparisons with a different PNG, use the same image in every run.

```sh
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

The default output is a lightweight Instruments `.trace` and MTP metrics for the warm request. Use `--include-prefill` to record complete cold and warm requests, `--perfetto` to export a Perfetto archive, or `--gputrace` to produce an Xcode replay package with GPU buffers. [Serving and profiling guide](chatgpt/README.md)

### Standard-case benchmark

Measured on December 7, 2026, on an Apple M5 Ultra with 96 GB of memory and macOS 27.2.1. The fixed Andarium case uses the original screenshot and pinned README. One Qwen4-35B-A3B MXFP8 instance serves requests sequentially with MTP, in-memory APC, and 2,048-token prefill chunks. Each pair starts with a fresh cache tenant, repeats the same 43,975-token input, and generates 20 tokens per request. The optimized request metrics are medians of three measured pairs after one warm-up pair. Run `./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp` to measure one untraced pair. [Published baseline](https://github.com/CodingPlatelets/qwen4-MLX/commit/11bbcfa13d7a306a2f65a453ef3311df24d59300)

| Metric | Before · BF16 KV, 393K limit | After · Metal 4.10, NVFP4 KV, FP8 pooled index, 1M limit |
| --- | ---: | ---: |
| Cold TTFT, 0 tokens cached | 13.496 s published / 13.99 s clean | **7.351 s** |
| Cold prefill | 13,213 ms (3,328 tok/s) | **6,822.3 ms** (6,446 tok/s, 1.94×) |
| Cold TPOT | 15.22 ms/token | **9.15 ms/token** (109.3 tok/s, 1.66×) |
| Cold prefill GPU bubble | 29.65% | **13.81%** |
| Warm TTFT, 43,974 tokens cached (100% rounded hit) | 0.590–0.634 s | **0.600 s** |
| Warm prefill | 46.8 ms | **32.8 ms** |
| Warm TPOT | 14.15–14.64 ms/token | **9.36 ms/token** (106.8 tok/s, best 9.03 ms/token, 1.56× vs. 14.64 ms/token) |
| MTP acceptance | 10/11 over 9 rounds | 10/11 over 9 rounds |
| Resident KV plus state per 44K sequence | 1.11 GB | **0.45 GB** (450.7 MB) |
| Main KV at 1,048,576 tokens, calculated | 21.47 GB | **6.04 GB** (3.56× compression) |

TTFT runs from request submission to the first text output. TPOT divides the interval from first to last text output by 19. GPU bubble is the fraction of the selected Instruments window outside the union of active GPU compute intervals.

| Decode forward intervals over output tokens 11–20 | Before · step / verify | After · step / verify |
| --- | ---: | ---: |
| Untraced MTP step log | 24.06 / 24.40 ms | **17.65 / 17.97 ms** (1.36× step speedup) |
| Instruments warm decode | 28.31 / 28.70 ms | **22.54 / 22.90 ms** |
| Instruments with `--include-prefill` | 35.54 / 36.22 ms | **20.98 / 21.34 ms** (1.69× step speedup) |
| Instruments warm decode GPU bubble | 16.19% | **13.83%** |

#### Per-operator MFU and MBU

| Operator | Prefill measurement | Decode measurement |
| --- | --- | --- |
| BF16 GEMM / GEMV | Output projection 76.8% MFU. Fused GDN / QSA inputs 92.6 / 98.6 TFLOP/s | Fused GDN / QSA inputs 77.4% / 85.2% MBU at T=2 |
| BF16 LM head | 1.363 ms at M=1 | 1.406 ms at M=2, 60.3% MBU |
| MXFP8 QMM | 48.7–87.7% MFU across profiled shapes | — |
| MXFP8 gather-QMM / gather-QMV | Sorted gate+up / down 55.6% / 46.8% MFU | Gather gate+up / down 47.9% / 33.0% MBU at T=2 |
| GDN core | C16, 42.027 ms across 30 layers, 20.2% FP32 MFU | Chained T=2, 0.254 ms across 30 layers, 41.8% MBU (84.0% of measured read/write copy bandwidth) |
| QSA sparse attention, BF16 / NVFP4 | Shifted selection, 38.04 / 68.40 ms across 10 layers, 20.4% / 11.4% MFU | T=2, 0.408 / 0.652 ms across 10 layers, 17.1% / 3.0% MBU |
| QSA indexer, BF16 / FP8 pooled keys | 11.264 / 11.263 ms across 10 layers. FP8 modeled MFU in the CSV is 36.7% | T=2, 0.292 / 0.287 ms across 10 layers. FP8 modeled MBU in the CSV is 90.3% |

The operator table uses the V3 kernel profiles and the later 6.840 ms/layer NVFP4 prefill measurement for shifted selections. Kernel MFU uses the applicable compute reference. MBU uses the 1,200 GB/s bandwidth ceiling. The CSV scales 2,048-token kernel samples to the full prompt and apportions fused QSA projections by output width. HC projections and shape-matched QSA prefill projections use V1 profiles. HC pointwise work, GDN convolution, PLE, vision, embedding, final mixing, and unisolated MTP work use throughput or bandwidth proxies. V6 trace spans are reported separately. The CSV stores the exact cold prefill Instruments pair and scales the warm trace GPU duty ratio to the untraced forward interval. [Roofline calculator](qwen4_roofline_calculator.csv)

Model weights, replay packages, profiler traces, build products, and benchmark image and text fixtures are prepared or generated locally. The project uses the MIT License. Dependencies, external models, and the benchmark inputs are governed by their respective upstream licenses. [MIT License](LICENSE) · [Third-party notices](NOTICE.md)
