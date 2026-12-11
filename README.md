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

The default output is a lightweight Instruments `.trace` and MTP metrics for the warm decode request. Use `--include-prefill` to record one uncached request after a separate salted warmup, or `--perfetto` to export a Perfetto archive. See the profiling guide for the Xcode replay capture requirements. [Serving and profiling guide](chatgpt/README.md)

### 128-token Project Analysis standard case

The Andarium Project Architecture Analysis & Technical Interpretation case sends the original screenshot (`2048×2048`) and pinned README (`43,984` prompt tokens). It asks the model to explain the screenshot project's relationship to Andarium and analyze its architecture, execution workflow, and engineering trade-offs. Each run of `./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp` sends **1 salted warmup** (pixel LSB flip + text salt + fresh warmup tenant) followed by **1 normal uncached 128-token request** (`cached_tokens == 0`, `vision_cache_hits == 0`, greedy decoding with reasoning disabled), verifying the fixture and output SHA-256 digests (`bece3c8209acdc013cbd88a3d7b0f61c26507313518c9c3ece414892534853f7`), completion length, and actual MTP-3 acceptance. Pass `--include-apc-warm` to also measure a follow-up APC-warm request, `--print-output` to inspect the generated text, or `--skip-output-digest-check` to report digests without enforcing the pin.

Measured on Apple M5 Ultra (96 GB unified memory) on the Round 5 build (GDN `C=16` staged pipeline, ViT unpadded `BD=80` NAX attention, MXFP8 `uint4` multi-route decode QMV, 4-stream HC NAX/SIMD fusion, zero-net-RAM packed BF16 projections, `GDNReplay` `T=1..4` with native 16-way sequential split-K verify parity, QSA fused NVFP4 short pack + FP8 indexer + `10/10` in-place donation, and APC tail checkpoint pruning & async clone):

| Metric | Round 2 baseline | Round 4 untraced | Round 5 untraced (`serve.sh`) | Round 5 `xctrace` (`--include-prefill`) |
| --- | ---: | ---: | ---: | ---: |
| Uncached prefill (`43,984` tok) | 6,763.65 ms / 6,503.1 tok/s | 5,604.21–5,640.64 ms / 7,797.7–7,848.4 tok/s | **5,149.05–5,160.04 ms / 8,524.0–8,542.2 tok/s** | 5,327.25 ms / 8,256.4 tok/s |
| Uncached TTFT | 7.247 s | 6.165–6.170 s | **5.506–5.527 s** | 6.033 s |
| Decode / TPOT (`128` tok) | 84.22 / 84.89 tok/s · 11.87 ms | 90.35–92.49 / 91.06–93.22 tok/s · 10.81–11.06 ms | **100.57–102.45 / 101.36–103.26 tok/s · 9.76–9.94 ms** | 86.78 / 87.47 tok/s · 11.52 ms (traced) |
| APC warm (`43,983/43,984` hit) | — | — | **TTFT 0.179–0.216 s · prefill 16.56–16.94 ms · 103.26–103.48 / 104.07–104.29 tok/s (`9.66–9.68 ms`)** | — |
| End-to-end request wall | — | 7.538–7.576 s (`16.90–16.98 tok/s`) | **6.767–6.779 s (`18.88–18.92 tok/s`)** · warm **1.406–1.446 s (`88.50–91.04 tok/s`)** | 7.497 s (`17.07 tok/s`) |
| MTP-3 acceptance on technical prose | 64/163 (39.26%), 63 rounds | 70/153 (45.75%), 57 rounds | **69/152 (45.39%) over 58 rounds** | 64/151 (42.38%), 63 rounds (pre-split-K) |
| Prefill GPU-span util / bubble | — | — | — | **97.13% util / 2.87% bubble** (`5,450.00 / 5,610.97 ms`) |
| Prefill command buffers (`xctrace`) | — | — | — | **282** (`294` encoders; down from `21,185`, `-98.7%`) |

TTFT measures submission to the first text output. TPOT divides the first-to-last text interval by 127. The paired decode rates use 127 and 128 tokens over that interval, respectively. On the verified Round 5 untraced runs (`--print-output` and `--include-apc-warm`), uncached prefill completed in **5,149.05–5,160.04 ms** (`8,524.0–8,542.2 tok/s`), TTFT was **5.506–5.527 s**, TPOT was **9.76–9.94 ms** (`100.57–102.45 / 101.36–103.26 tok/s`), and total wall time was **6.767–6.779 s**. On the follow-up APC-warm request (`43,983/43,984` cached), prefill took **16.56–16.94 ms**, TTFT dropped to **0.179–0.216 s**, TPOT was **9.66–9.68 ms** (`103.26–103.48 / 104.07–104.29 tok/s`), and total wall time was **1.406–1.446 s**. In the `--include-prefill` Instruments capture (`run/round5-single-prefill`), client TTFT GPU utilization was **90.33%** (`96.02%` over server prefill), and GPU-span bubble was **`2.87%` (`< 3%`)**.

Compared with the Round 2 baseline, uncached prefill throughput rose **+31.4%** (from `6,503.1` to `8,542.2 tok/s`), TTFT fell **-24.0%** (`7.247 -> 5.506 s`), and TPOT dropped **-17.8%** (`11.87 -> 9.76 ms`). Compared with the historical 20-token counting case (`5,672 tok/s` / `7,753.7 ms`, `8.266 s` TTFT), uncached prefill throughput is **+50.6%** higher (`8,542.2 tok/s`).

| Kernel or pipeline optimization | Before | Round 4 | Round 5 |
| --- | ---: | ---: | ---: |
| QSA NVFP4 prefill MFU (`T=2048–4096`) + short pack / donation | 15.5%–20.2% MFU | 62.4%–67.3% MFU | **Fused NVFP4 short pack + FP8 indexer + `10/10` in-place donation** |
| Grouped MoE MXFP8 GEMM / decode QMV | 73.4% BF16 NAX GEMM MFU | 84.9%–90.3% MFU (88.3%–89.2% fused) | **MXFP8 `uint4` multi-route decode QMV + zero-net-RAM packed BF16** |
| MTP `GDNReplay` (`B0 + B1` ReplaySSM) & GDN prefill | `423 µs` legacy | `DEFAULT_WINDOW = 32`, non-flush 0-copy | **GDN `C=16` staged pipeline; `GDNReplay` `T=1..4` + native split-K parity** |
| ViT & 4-stream HC | `56.56 ms` ImageIO; `114.73 / 4.91 ms` HC | `12.87 / 0.30 ms` ImageIO; `96.55 / 3.27 ms` HC | **Unpadded `BD=80` NAX ViT attention; 4-stream HC NAX/SIMD fusion** |
| 38-layer MoE unsort/weighted-sum & APC | 26.19 ms | 5.86 ms (−77.6%) | **APC tail checkpoint pruning & async clone (`0.179–0.216 s` warm TTFT)** |

#### Historical 20-token counting benchmark

Measured on December 7, 2026, on an Apple M5 Ultra with 96 GB of memory and macOS 27.2.1. This earlier Andarium case used the same screenshot and pinned README with a counting instruction (`ISL = 43,975` tokens). One Qwen4-35B-A3B MXFP8 instance served each pair sequentially. The optimized configuration used `1,048,576` context, NVFP4 4-bit KV, an FP8 pooled indexer, APC, MTP-3, `MLX_GATED_DELTA_STAGED=1`, and `QWEN4_GDN_REPLAY=1`. Each pair used a fresh cache tenant, repeated the prompt, and generated 20 tokens per request. Optimized request metrics are 3-pair means after one warm-up pair. [Published baseline](https://github.com/CodingPlatelets/qwen4-MLX/commit/11bbcfa13d7a306a2f65a453ef3311df24d59300)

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

Historical TPOT divides the interval from first to last text output by 19. Instruments GPU utilization and bubble come from `baseline-20261207-041319` and `decode-timeline-20261207-041250` using the union of active GPU compute intervals.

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
