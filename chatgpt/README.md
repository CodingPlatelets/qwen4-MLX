# Qwen4 Serving and Profiling

The `mlx/`, `mlx-vlm/`, and `chatgpt/` directories each have an independent uv-managed `.venv`. All three use the CPython installation managed by uv in the repository's `.python/` directory. The server uses `mlx-vlm/.venv`, and the benchmark and trace tools use `chatgpt/.venv`. The default model directory is `../models` relative to the repository root. Set `QWEN4_MODELS_DIR` to use a different directory.

Follow the project README to clone the source submodules and prepare the Hugging Face checkpoint. Run these commands from the repository root. [Project README](../README.md)

```sh
git submodule update --init --recursive
./chatgpt/build.sh
./chatgpt/service.sh start
./chatgpt/.venv/bin/python chatgpt/debug.py --metrics
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

## Build and serve

`build.sh` requires uv, CMake, Ninja, Xcode, and the Metal shader toolchain. It builds the Python extension, shared libraries, and Metal kernels from the local `mlx/` submodule and the CMake sources bundled under `third_party/`. The server environment installs the local source trees in editable mode. After changing native code, rerun `build.sh`. After changing Python code under `mlx-vlm/`, restart the service.

CMake writes the compilation database at `mlx/build/compile_commands.json`, where clangd can find it. If `mlx/.venv` already exists, run `./chatgpt/build.sh --compile-commands-only` to refresh the database without installing Python packages or compiling MLX.

`service.sh` manages a `launchd` job in the current macOS login session and supports `start`, `restart`, `stop`, and `status`. The log is at `run/server.log`. Run `./chatgpt/serve.sh` directly to see foreground logs.

The server listens on `127.0.0.1:18081` with API prefix `/v1` and model ID `qwen4-35b-a3b`. The foreground and launchd defaults are a **1,048,576-token** context limit, **NVFP4** main KV, **FP8** pooled QSA index keys, and in-memory prefix caching. Override these with `QWEN4_MAX_KV_SIZE`, `QWEN4_KV_QUANT_SCHEME`, and `QWEN4_QSA_INDEXER_KV_DTYPE`. Stop and start the launchd job to apply environment changes.

`prepare-checkpoint.py` publishes both checkpoints together in `QWEN4_MODELS_DIR/qwen4-checkpoint/` with a manifest recording the source, config and index digests, and shard sizes. Serving discovers that bundle and also accepts the original sibling `qwen4-35b-a3b` and `qwen4-35b-a3b-mtp` directories directly under `QWEN4_MODELS_DIR`.

By default, prefill processes up to 4,096 tokens per step. One model instance can serve two sequences concurrently, and the scheduler can advance another request's prefill between decode steps. While any group is decoding, each group uses a 512-token per-step prefill cap. Set `QWEN4_PREFILL_STEP_SIZE` and `QWEN4_MIXED_PREFILL_STEP_SIZE` to change these budgets. The default request queue holds 64 entries and admission times out after 60 seconds. Set `MLX_VLM_REQUEST_QUEUE_SIZE` and `MLX_VLM_ADMISSION_TIMEOUT` to override them. Set `QWEN4_MAX_NUM_SEQS` to change the sequence limit. Stop and start the service to apply environment changes.

Run `./chatgpt/.venv/bin/python chatgpt/debug.py` to check worker liveness, context limits, cache layout, the loaded MTP drafter, prefix-cache statistics, and a short chat completion. The client environment skips the local Metal probe when MLX is absent. Use `--health-only` for the HTTP health checks alone, or run `./mlx-vlm/.venv/bin/python chatgpt/debug.py --imports-only` to check install paths, source origins, and local Metal computation.

## Benchmark and profile

`benchmark.py` defaults to the 128-token Andarium Project Architecture Analysis & Technical Interpretation case. Each run sends **1 salted warmup** (pixel LSB flip + text salt + fresh warmup tenant) followed by **1 normal uncached 128-token request** using the original screenshot at `cases/andarium/screenshot.png` and the full text at `cases/andarium/README.md`. The prompt asks for the screenshot project's relationship to Andarium and an analysis of its architecture, execution workflow, and engineering trade-offs, using greedy decoding with reasoning disabled. `cases/andarium/source.json` records the pinned README revision and SHA-256 hashes for the inputs. The uncached request verifies `cached_tokens == 0`, `vision_cache_hits == 0` (via `X-Vision-Cache: bypass`), the pinned output digest, `128` completion tokens, and actual MTP acceptance. Pass `--include-apc-warm` to also measure a warm request reusing the prompt up to the exact APC guard (defaulting to one token), or `--prefix-repeats` to use a synthetic text case.

Add `--print-output` to include the exact generated text in the JSON report. If a change shifts the greedy output, add `--skip-output-digest-check` to report the output digest while keeping the cache, length, and MTP checks active. Use `--expected-output-sha256` to validate a candidate digest before updating the pin.

### 128-token Project Analysis standard case

Run `./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp` to verify the Round 5 single-request baseline on Apple M5 Ultra (`43,984` prompt tokens, `0` APC cached tokens, `0` `vision_cache` hits, `128` completion tokens, output SHA-256 `bece3c8209acdc013cbd88a3d7b0f61c26507313518c9c3ece414892534853f7`):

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

| Kernel or pipeline optimization | Before | Round 4 | Round 5 |
| --- | ---: | ---: | ---: |
| QSA NVFP4 prefill MFU (`T=2048–4096`) + short pack / donation | 15.5%–20.2% MFU | 62.4%–67.3% MFU | **Fused NVFP4 short pack + FP8 indexer + `10/10` in-place donation** |
| Grouped MoE MXFP8 GEMM / decode QMV | 73.4% BF16 NAX GEMM MFU | 84.9%–90.3% MFU (88.3%–89.2% fused) | **MXFP8 `uint4` multi-route decode QMV + zero-net-RAM packed BF16** |
| MTP `GDNReplay` (`B0 + B1` ReplaySSM) & GDN prefill | `423 µs` legacy | `DEFAULT_WINDOW = 32`, non-flush 0-copy | **GDN `C=16` staged pipeline; `GDNReplay` `T=1..4` + native split-K parity** |
| ViT & 4-stream HC | `56.56 ms` ImageIO; `114.73 / 4.91 ms` HC | `12.87 / 0.30 ms` ImageIO; `96.55 / 3.27 ms` HC | **Unpadded `BD=80` NAX ViT attention; 4-stream HC NAX/SIMD fusion** |
| 38-layer MoE unsort/weighted-sum & APC | 26.19 ms | 5.86 ms (−77.6%) | **APC tail checkpoint pruning & async clone (`0.179–0.216 s` warm TTFT)** |

### Profiling tools

`profile-baseline.sh [output-dir]` records a lightweight decode timeline by default. It runs the uncached Andarium request to populate the prefix cache, attaches Instruments to the same server process, and records the APC-warm request. The `xctrace Metal System Trace` capture uses a five-second rolling window to limit its size. The default output directory is `run/decode-timeline-*`. Open `baseline.trace` in Instruments to see CPU stacks, Metal submissions, and the GPU Compute timeline. Metrics for generated tokens 11–20 are aligned to full MTP steps, so the first included step can span tokens 10 and 11. [Metal.jl external profiler](https://github.com/JuliaGPU/Metal.jl/blob/135264932fb9e10622ad0821ffcbe26171c952ae/src/utilities.jl#L324-L385) · [vllm-metal profiling](https://github.com/vllm-project/vllm-metal/blob/576f9b226ea9aa8f0fe51887b5a08c503f0fc6be/docs/profiling.md#L200-L211)

Pass `--include-prefill` to run a separate salted warmup first, then capture one complete uncached prefill and decode request in one Instruments trace. Its default output directory is `run/baseline-*`. Both Instruments modes save `benchmark.json`, `mtp-steps.jsonl`, and `decode-step-metrics.json`. The exporter joins MTP steps to the measured request by request ID and supports timestamp matching for legacy traces.

Pass `--perfetto` to export `qwen4-baseline.perfetto.tar.gz`. Select **Open trace file** in Perfetto to inspect the request, MTP step, GPU compute, CPU encoding, and command submission tracks. [Perfetto UI](https://ui.perfetto.dev/)

Run `./chatgpt/profile-metal.sh 15s` to record a separate Metal System Trace under `run/traces/`.

The `--gputrace` mode captures generated tokens 11–20 of a warm request for per-dispatch replay in Xcode. The capture server accepts request budgets of 20 tokens or more, including the 128-token standard case. The default output is `run/metal-replay-*/baseline.gputrace`. This mode temporarily switches the service to capture mode on the existing port and restores normal service when capture finishes. Capture stops on cancellation or worker shutdown and has a 120-second default deadline configurable through `QWEN4_METAL_CAPTURE_TIMEOUT`.

`benchmark-mtp-sweep.py --tenant <tenant> --output <report.json>` interleaves adaptive MTP with modes that propose three to seven draft tokens, using the same fixed input. Set `QWEN4_MTP_SWEEP_TENANT` to the same tenant when starting the test server. The report includes warm-cache decode TPOT, intervals between consecutive steps in the tokens 11–20 window, and the number of proposed and accepted tokens per step. MLX-VLM's MTP block size includes one target token, so a step can propose at most the block size minus one.
