# Qwen4 源码测试

`qwen4/mlx`、`qwen4/mlx-vlm` 和 `qwen4/chatgpt` 分别有一个 uv 管理的 `.venv`，使用 uv 安装在 `qwen4/.python` 的 CPython。服务使用 `mlx-vlm/.venv`，性能测试和 trace 分析使用 `chatgpt/.venv`。已转换的主权重和 MTP 权重分别位于 `ai/models/qwen4-35b-a3b` 和 `ai/models/qwen4-35b-a3b-mtp`。

先按 [仓库根目录说明](../README.md) 准备 HF 权重。在仓库根目录运行以下命令。

```sh
./chatgpt/build.sh
./chatgpt/service.sh start
mlx-vlm/.venv/bin/python chatgpt/debug.py --metrics
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

`build.sh` 需要 `uv`、CMake、Ninja、Xcode 和能编译着色器的 Metal 工具链。它使用本仓库的 `mlx/` 和 `third_party/` 构建 Python 扩展、动态库和 Metal 内核，服务环境以 editable 模式安装本地源码。修改 native 源码后重跑 `build.sh`。修改 `mlx-vlm/` 的 Python 源码后可直接重启服务。

构建完成后，CMake 会在 `mlx/build/compile_commands.json` 生成 clangd 可自动发现的编译数据库。已有 `mlx/.venv` 时，可以运行 `./chatgpt/build.sh --compile-commands-only` 单独刷新数据库，跳过 Python 包安装和 MLX 编译。

`service.sh` 管理当前 macOS 登录会话中的 `launchd` 任务，支持 `start`、`restart`、`stop` 和 `status`。日志写到 `qwen4/run/server.log`。也可以直接运行 `serve.sh` 查看前台日志。

服务监听 dsh 使用的 `127.0.0.1:18081`，API 路径为 `/v1`，模型 ID 为 `qwen4-35b-a3b`。服务从 `ai/models` 工作目录解析同名主 checkpoint，并以绝对路径加载 MTP 权重。启动脚本启用内存前缀缓存，上下文上限为 393,216 tokens。

Prefill 默认每步最多 2,048 个 token。同一个模型实例默认可同时处理两条序列，调度器能在生成 token 之间推进另一条请求的 prefill。同一批有活动 decode 时，prefill 预算降为每轮 256 个 token。`QWEN4_MAX_NUM_SEQS` 可调整序列上限，更改后需卸载再加载服务。

用 `debug.py --imports-only` 查看安装路径、源码来源和 Metal 计算结果。用 `--health-only` 查询模型就绪状态和前缀缓存统计。

`benchmark.py` 默认使用固定 Andarium 用例。两条流式请求都发送 `cases/andarium/screenshot.png` 的原始截图和 `cases/andarium/README.md` 的完整文本，各生成 20 个 token。`cases/andarium/source.json` 记录 README 的固定版本和两个文件的 SHA-256。每次测试使用新的缓存域，校验冷请求零命中、热请求有命中，以及两个请求均接受了 MTP draft token。用 `--prefix-repeats` 可显式切换到合成文本用例。

`profile-baseline.sh [output-dir]` 默认录制轻量的 decode 时间线。在启动录制前用固定 Andarium 用例预热 APC，再附加到同一个服务进程录制热请求。脚本沿用 [Metal.jl 外部 profiler](https://github.com/JuliaGPU/Metal.jl/blob/135264932fb9e10622ad0821ffcbe26171c952ae/src/utilities.jl#L324-L385) 和 [vllm-metal](https://github.com/vllm-project/vllm-metal/blob/576f9b226ea9aa8f0fe51887b5a08c503f0fc6be/docs/profiling.md#L200-L211) 的 `xctrace Metal System Trace` 流程，用 5 秒滚动窗口控制体积。默认保存到 `qwen4/run/decode-timeline-*`。在 Instruments 打开 `baseline.trace` 可查看 CPU 调用栈、Metal 提交和 GPU Compute 时间线。热请求生成 token 11–20 的统计按完整 MTP step 对齐，首轮可能跨 token 10 和 11。

加 `--include-prefill` 会在同一份 Instruments trace 中录制冷、热两条完整请求，默认保存到 `qwen4/run/baseline-*`。两种 Instruments 模式都保存 `benchmark.json`、`mtp-steps.jsonl` 和 `decode-step-metrics.json`。

传入 `--perfetto` 会额外生成 `qwen4-baseline.perfetto.tar.gz`。在 [Perfetto UI](https://ui.perfetto.dev/) 用 **Open trace file** 打开归档，可查看请求、MTP step、GPU compute、CPU 编码和命令提交轨道。

可用 `./chatgpt/profile-metal.sh 15s` 单独采集 Metal System Trace 到 `qwen4/run/traces/`。

加 `--gputrace` 会选用 MLX 的 Metal Capture 录制同一用例的热请求生成 token 11–20，默认产出 `qwen4/run/metal-replay-*/baseline.gputrace`，包含 Xcode 逐 dispatch 回放所需的 GPU buffer。该模式在原端口临时切换单个源码服务到采集模式，并在任务结束后恢复常规服务。

`benchmark-mtp-sweep.py --tenant <tenant> --output <report.json>` 用同一固定输入交错测量自适应模式和 3–7 个实际提议 token 的模式。启动测试服务时设置相同的 `QWEN4_MTP_SWEEP_TENANT`。报告包含热缓存下的 decode TPOT、生成 token 11–20 范围的相邻 step 间隔，以及每轮实际提议和接受数。MLX-VLM 的 MTP block size 包含一个目标 token，实际提议数上限为 block size 减一。
