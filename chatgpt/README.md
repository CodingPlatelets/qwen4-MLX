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

See [Project README — Performance](../README.md#performance-apple-m5-ultra-96-gb) for the Apple M5 Ultra 128-token Andarium benchmark summary.

### Profiling tools

`profile-baseline.sh [output-dir]` records a lightweight decode timeline by default. It runs the uncached Andarium request to populate the prefix cache, attaches Instruments to the same server process, and records the APC-warm request. The `xctrace Metal System Trace` capture uses a five-second rolling window to limit its size. The default output directory is `run/decode-timeline-*`. Open `baseline.trace` in Instruments to see CPU stacks, Metal submissions, and the GPU Compute timeline. Metrics for generated tokens 11–20 are aligned to full MTP steps, so the first included step can span tokens 10 and 11. [Metal.jl external profiler](https://github.com/JuliaGPU/Metal.jl/blob/135264932fb9e10622ad0821ffcbe26171c952ae/src/utilities.jl#L324-L385) · [vllm-metal profiling](https://github.com/vllm-project/vllm-metal/blob/576f9b226ea9aa8f0fe51887b5a08c503f0fc6be/docs/profiling.md#L200-L211)

Pass `--include-prefill` to run a separate salted warmup first, then capture one complete uncached prefill and decode request in one Instruments trace. Its default output directory is `run/baseline-*`. Both Instruments modes save `benchmark.json`, `mtp-steps.jsonl`, and `decode-step-metrics.json`. The exporter joins MTP steps to the measured request by request ID and supports timestamp matching for legacy traces.

Pass `--perfetto` to export `qwen4-baseline.perfetto.tar.gz`. Select **Open trace file** in Perfetto to inspect the request, MTP step, GPU compute, CPU encoding, and command submission tracks. [Perfetto UI](https://ui.perfetto.dev/)

Run `./chatgpt/profile-metal.sh 15s` to record a separate Metal System Trace under `run/traces/`.

The `--gputrace` mode captures generated tokens 11–20 of a warm request for per-dispatch replay in Xcode. The capture server accepts request budgets of 20 tokens or more, including the 128-token standard case. The default output is `run/metal-replay-*/baseline.gputrace`. This mode temporarily switches the service to capture mode on the existing port and restores normal service when capture finishes. Capture stops on cancellation or worker shutdown and has a 120-second default deadline configurable through `QWEN4_METAL_CAPTURE_TIMEOUT`.

`benchmark-mtp-sweep.py --tenant <tenant> --output <report.json>` interleaves adaptive MTP with modes that propose three to seven draft tokens, using the same fixed input. Set `QWEN4_MTP_SWEEP_TENANT` to the same tenant when starting the test server. The report includes warm-cache decode TPOT, intervals between consecutive steps in the tokens 11–20 window, and the number of proposed and accepted tokens per step. MLX-VLM's MTP block size includes one target token, so a step can propose at most the block size minus one.
