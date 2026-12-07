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

Measured on December 7, 2026, on an Apple M5 Ultra with 96 GB of memory and macOS 27.2.1. The fixed Andarium case (`ISL = 43,975` tokens) uses the original screenshot and pinned README. One Qwen4-35B-A3B MXFP8 instance serves requests sequentially with `1,048,576` context, NVFP4 4-bit KV, FP8 pooled indexer, APC ON, MTP-3 ON, `MLX_GATED_DELTA_STAGED=1`, and `QWEN4_GDN_REPLAY=1` (100% coherent output verified: `'Kernarium\n\n1,2,3,4,5,6...'`). Each pair starts with a fresh cache tenant, repeats the same 43,975-token prompt, and generates 20 tokens per request; optimized request metrics are 3-pair means after one warm-up pair. Run `./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp` to measure one untraced pair. [Published baseline](https://github.com/CodingPlatelets/qwen4-MLX/commit/11bbcfa13d7a306a2f65a453ef3311df24d59300)

| Metric | Before · BF16 KV, 393K limit | After · Staged NAX + ReplaySSM, NVFP4 KV, FP8 index, 1M limit |
| --- | ---: | ---: |
| Cold TTFT, 0 tokens cached | 13.496 s published / 13.99 s clean | **8.266 s** (3-pair mean) |
| Cold prefill (`43,975` tok) | 13,213 ms (3,328 tok/s) | **7,753.7 ms** (`7,758.00 / 7,745.07 / 7,758.03 ms`, **5,672 tok/s**, 1.70×) |
| Cold decode (`MTP-3`, `10/11` accepted) | 15.22 ms/token | **107.3 tok/s** (`TPOT 9.79 ms`, `avg_step_wall 19.85 ms`, 1.55×) |
| Cold prefill GPU util / bubble | 70.35% / 29.65% | **79.7% util / 20.3% bubble** (`7,043.39 ms` GPU active / `8,837.73 ms` wall) |
| Warm TTFT (`43,974` cached, 100% hit) | 0.590–0.634 s | **0.576 s** (3-pair mean) |
| Warm APC prefill | 46.8 ms | **33.40 ms** (`33.26 / 33.45 / 33.48 ms`, **232×** vs. cold) |
| Warm decode (`MTP-3`, `10/11` accepted) | 14.15–14.64 ms/token | **104.2 tok/s** (`TPOT 10.08 ms`, `avg_step_wall 19.49 ms`, 1.45× vs. 14.64 ms) |
| Warm decode GPU util / bubble (5 MTP-3 steps) | 83.81% / 16.19% | **85.4% util / 14.6% bubble** (`102.01 / 119.45 ms`, `20.40 ms/step` GPU; decode-only trace **88.5%** util) |
| MTP acceptance | 10/11 over 9 rounds | 10/11 over 9 rounds |
| Resident KV + state (44K) / Main KV (1M) | 1.11 GB / 21.47 GB | **0.45 GB** (450.7 MB) / **6.04 GB** (3.56× compression) |

TTFT runs from request submission to the first text output. TPOT divides the interval from first to last text output by 19. Instruments GPU utilization and bubble come from `baseline-20261207-041319` and `decode-timeline-20261207-041250` using the union of active GPU compute intervals.

#### Engineering milestones & ReplaySSM A/B

1. **MLX Staged NAX GDN Numerical Fix** (`mlx/mlx/backend/metal/kernels/gated_delta_update_nax.h`): replaced repeated-squaring NAX inversion (`L -> L^2 -> L^4 -> L^8`, which exploded on correlated keys / high $\beta$ to `NaN` / `'!'` collapse at `T >= ~800`) with pre-decay exact IEEE-754 FP32 forward substitution plus M5 NAX 10-bit mantissa truncation compensation. Verified zero `NaN`/`Inf` across 966 grid cases and real Qwen4 Layer-0 through `T=4096` (`max_y_err=9.77e-4`, `max_s_err=2.67e-4`), with `+0.9%` latency (`0.734 -> 0.740 ms` at `T=2048`, 29% faster than legacy NAX `1.042 ms`).
2. **MTP-3 GDN Replay (`B0` + `B1` ReplaySSM, `arXiv:2610.13778v1`)** (`mlx-vlm/mlx_vlm/models/qwen4_exp/gdn_replay.py`, `cache.py`, `fused_ops.py`, `language.py`, `ar.py`): stores base FP32 checkpoint state in `B0` and compact transition inputs (`81 KiB/layer/T4` with FP32 corrections, window `L=16`) in `B1`. Cuts recurrent SSM cache traffic by **73.1%** (`314.57 -> 84.75 MB/step`, non-flush `1R+0W`, O(1) cursor rollback, single-dispatch fused flush+verify `1R+1W`). Microbench 30L improves `0.857 -> 0.534 ms` (**1.61×**; non-flush `0.495 ms` / **1.73×**); pipelined Metal 30L runs **`0.351 ms`** non-flush / **`0.365 ms`** flush vs. `0.423 ms` legacy.

| A/B on identical fixed MLX (2 pairs, `QWEN4_GDN_REPLAY=1` vs. `0`) | `REPLAY=0` | `REPLAY=1` (3-pair mean) | Delta |
| --- | ---: | ---: | ---: |
| Warm decode (`MTP-3`) | 98.25 tok/s (`20.78 ms/step`) | **104.2 tok/s (`19.49 ms/step`)** | **+6.1% (`-1.29 ms/step`)** |
| Cold decode (`MTP-3`) | 104.0 tok/s (`20.23 ms/step`) | **107.3 tok/s (`19.85 ms/step`)** | **+3.2% (`-0.38 ms/step`)** |

#### Per-operator MFU and MBU

Computed from `per_op_profile_20261207.json` against the M5 Ultra roofline in [qwen4_roofline_calculator.csv](qwen4_roofline_calculator.csv) (`94.4 TFLOP/s` MXFP8, `88.4 TFLOP/s` BF16, `26.5 TFLOP/s` FP32, `1,200 GB/s` decimal memory bandwidth):

| Operator | Prefill (`T=2048` chunk) | Decode (`MTP-3` verify `T=4` + draft `T=1`) |
| --- | --- | --- |
| BF16 GEMM / GEMV (target) | **114.470 ms** (`63.90 TFLOP/s`, **72.3% BF16 MFU**; GDN/QSA proj 86.3–107.2%) | **7.868 ms** (`4.61 GB`, **48.8% MBU**; `lm_head` `1.075 ms`, **79.0% MBU**) |
| MXFP8 MoE (40L routed) | **80.992 ms** (`50.91 TFLOP/s`, **53.9% MXFP8 MFU**) | **4.328 ms** (`3.98 GB` at 30.53 uniq experts, **76.7% MBU**; 80.3% at 32 uniq) |
| GDN Core (30L) | **23.079 ms** staged NAX C16 (`9.77 TFLOP/s`, **36.9% FP32 MFU**) | **0.351 ms** ReplaySSM non-flush / **0.365 ms** flush vs. `0.423 ms` legacy (`87.72 MB/step`, **20.8% MBU**) |
| QSA NVFP4 (10L, 4-bit KV) | **61.690 ms** (`11.14 TFLOP/s`, **12.6% BF16 MFU**) | **1.041 ms** (`47.95 MB`, **3.8% MBU**) |
| QSA Indexer (10L, FP8 pooled) | **9.338 ms** (`44.2%` causal-avg / `93.9%` dense FP32 MFU) | **0.356 ms** (`14.19 MB` FP8 1-pass, **3.3% MBU**; 72.9% vs. BF16-key model) |
| PLE (1L) | **4.404 ms** (`19.53 TFLOP/s`, **22.1% BF16 MFU**) | **0.115 ms** (`43.28 MB`, **31.4% MBU**) |
| RMSNorm / Elementwise | **42.065 ms** (`rms_norm` 4.504, `hc` 24.512, `gdn` 3.057, `moe` 9.992) | **5.263 ms** (`rms_norm` 0.940, `hc` 2.360, `gdn` 0.807, `moe` 1.156) |
| Total Target Verify / Prefill Chunk | **336.038 ms** (`40.9%` chunk MFU, `22.1%` MBU) | **19.322 ms** verify + **1.164 ms/draft** (`22.814 ms` GPU op sum; real warm step wall **19.49 ms**) |

[Roofline calculator](qwen4_roofline_calculator.csv) stores full-ISL (`43,975` tokens) scaled prefill times, `T=4 + 3 drafts` MTP-3 decode models with ReplaySSM `B0+B1`, the exact `baseline-20261207-041319` cold prefill Instruments span, and scaled warm GPU busy intervals.

Model weights, replay packages, profiler traces, build products, and benchmark image and text fixtures are prepared or generated locally. The project uses the MIT License. Dependencies, external models, and the benchmark inputs are governed by their respective upstream licenses. [MIT License](LICENSE) · [Third-party notices](NOTICE.md)
