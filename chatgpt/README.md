# Qwen4 Serving and Profiling

The `mlx/`, `mlx-vlm/`, and `chatgpt/` directories each have an independent uv-managed `.venv`. All three use the CPython installation managed by uv in the repository's `.python/` directory. The server uses `mlx-vlm/.venv`, and the benchmark and trace tools use `chatgpt/.venv`. The converted main and MTP checkpoints live in `../models/qwen4-35b-a3b` and `../models/qwen4-35b-a3b-mtp`, relative to the repository root.

Follow the project README to clone the source submodules and prepare the Hugging Face checkpoint. Run these commands from the repository root. [Project README](../README.md)

```sh
git submodule update --init --recursive
./chatgpt/build.sh
./chatgpt/service.sh start
./mlx-vlm/.venv/bin/python chatgpt/debug.py --metrics
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

## Build and serve

`build.sh` requires uv, CMake, Ninja, Xcode, and the Metal shader toolchain. It builds the Python extension, shared libraries, and Metal kernels from the local `mlx/` submodule and the CMake sources bundled under `third_party/`. The server environment installs the local source trees in editable mode. After changing native code, rerun `build.sh`. After changing Python code under `mlx-vlm/`, restart the service.

CMake writes the compilation database at `mlx/build/compile_commands.json`, where clangd can find it. If `mlx/.venv` already exists, run `./chatgpt/build.sh --compile-commands-only` to refresh the database without installing Python packages or compiling MLX.

`service.sh` manages a `launchd` job in the current macOS login session and supports `start`, `restart`, `stop`, and `status`. The log is at `run/server.log`. Run `./chatgpt/serve.sh` directly to see foreground logs.

The server listens on `127.0.0.1:18081`, the port used by dsh, with API prefix `/v1` and model ID `qwen4-35b-a3b`. It resolves the main checkpoint from the sibling `../models/` directory and loads the MTP weights by absolute path. The launch script enables in-memory prefix caching and sets a context limit of 393,216 tokens.

By default, prefill processes up to 2,048 tokens per step. One model instance can serve two sequences concurrently, and the scheduler can advance another request's prefill between decode steps. When the batch contains an active decode, the prefill budget drops to 256 tokens per iteration. Set `QWEN4_MAX_NUM_SEQS` to change the sequence limit, then stop and start the service to apply the change.

Run `./mlx-vlm/.venv/bin/python chatgpt/debug.py --imports-only` to check the install paths, source origins, and Metal computation. Use `--health-only` to check model readiness and prefix-cache statistics.

## Benchmark and profile

`benchmark.py` uses the fixed Andarium case by default. Both streaming requests send the original screenshot at `cases/andarium/screenshot.png` and the full text at `cases/andarium/README.md`, and each generates 20 tokens. `cases/andarium/source.json` records the pinned README revision and SHA-256 hashes for the two inputs. Each run uses a fresh cache tenant and checks that the cold request hits zero cached tokens, the warm request hits the cache, and both requests accept MTP draft tokens. Pass `--prefix-repeats` to use a synthetic text case.

`profile-baseline.sh [output-dir]` records a lightweight decode timeline by default. It warms the prefix cache with the fixed Andarium case, attaches Instruments to the same server process, and records the warm request. The `xctrace Metal System Trace` capture uses a five-second rolling window to limit its size. The default output directory is `run/decode-timeline-*`. Open `baseline.trace` in Instruments to see CPU stacks, Metal submissions, and the GPU Compute timeline. Metrics for generated tokens 11–20 are aligned to full MTP steps, so the first included step can span tokens 10 and 11. [Metal.jl external profiler](https://github.com/JuliaGPU/Metal.jl/blob/135264932fb9e10622ad0821ffcbe26171c952ae/src/utilities.jl#L324-L385) · [vllm-metal profiling](https://github.com/vllm-project/vllm-metal/blob/576f9b226ea9aa8f0fe51887b5a08c503f0fc6be/docs/profiling.md#L200-L211)

Pass `--include-prefill` to capture both complete requests in one Instruments trace. Its default output directory is `run/baseline-*`. Both Instruments modes save `benchmark.json`, `mtp-steps.jsonl`, and `decode-step-metrics.json`.

Pass `--perfetto` to export `qwen4-baseline.perfetto.tar.gz`. Select **Open trace file** in Perfetto to inspect the request, MTP step, GPU compute, CPU encoding, and command submission tracks. [Perfetto UI](https://ui.perfetto.dev/)

Run `./chatgpt/profile-metal.sh 15s` to record a separate Metal System Trace under `run/traces/`.

Pass `--gputrace` to use MLX Metal Capture for generated tokens 11–20 of a warm request with the same inputs. The default output is `run/metal-replay-*/baseline.gputrace`, which contains the GPU buffers needed for per-dispatch replay in Xcode. This mode temporarily switches the single source-built service to capture mode on the existing port and restores normal service when capture finishes.

`benchmark-mtp-sweep.py --tenant <tenant> --output <report.json>` interleaves adaptive MTP with modes that propose three to seven draft tokens, using the same fixed input. Set `QWEN4_MTP_SWEEP_TENANT` to the same tenant when starting the test server. The report includes warm-cache decode TPOT, intervals between consecutive steps in the tokens 11–20 window, and the number of proposed and accepted tokens per step. MLX-VLM's MTP block size includes one target token, so a step can propose at most the block size minus one.
