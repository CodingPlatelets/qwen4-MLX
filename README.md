# Qwen4 MLX

在 Apple Silicon 上用源码版 MLX 和 MLX-VLM 运行 Qwen4-35B-A3B-FP8。仓库提供 HF FP8 权重转换、MTP 和 prefix-cache 服务、Instruments 性能采集，以及显式选择的 Xcode Metal 回放。

仓库包含完整的 [MLX](mlx/) 和 [MLX-VLM](mlx-vlm/) 源码。Qwen4 的 MTP 调度和 decode 融合已应用到 MLX-VLM。Apple 构建用到的 CMake 依赖位于 [third_party](third_party/)。

## 构建

需要 Apple Silicon Mac、macOS 27、带 Metal 工具链的 Xcode、Git、CMake、Ninja 和 uv。以下命令从仓库根目录执行。

```sh
./chatgpt/build.sh
```

脚本创建三个独立的 uv 环境，并从本仓库构建 MLX Python 扩展和 Metal kernel。CMake 禁止下载源码。首次运行时，uv 可以安装 CPython 和 Python 依赖，Xcode 提供系统 SDK 和 Metal 工具链。源码版本和许可证见 [开源声明](NOTICE.md)。

## 转换并启动

下面的命令从 Hugging Face 取得官方 FP8 权重，并在仓库旁的 `../models/` 生成主模型和独立的 MTP drafter。转换需要同时容纳源权重、输出和临时分片的磁盘空间。

```sh
./mlx-vlm/.venv/bin/python chatgpt/prepare-checkpoint.py
./chatgpt/service.sh start
./chatgpt/.venv/bin/python chatgpt/debug.py --health-only
```

已有 HF 快照时，给转换脚本加 `--source /path/to/hf/snapshot`。下载默认使用[固定的官方 FP8 版本](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)，可用 `--revision <hf-commit>` 选择其他版本。

服务默认监听 `http://127.0.0.1:18081/v1`，模型 ID 为 `qwen4-35b-a3b`，启用 MTP 和内存前缀缓存。

## 性能采集

先提供本地 PNG。用例脚本会下载固定版本的 Andarium README 并校验哈希，也可以用 `--readme` 提供相同的本地文件。复现实测图文用例时使用原截图并加 `--require-original`；使用其他 PNG 时，前后对比需保持输入一致。

```sh
./chatgpt/.venv/bin/python chatgpt/prepare-case.py /path/to/screenshot.png
./chatgpt/profile-baseline.sh
```

默认生成热请求的轻量 Instruments `.trace` 和 MTP 指标。加 `--include-prefill` 录制完整冷、热请求，加 `--perfetto` 导出 Perfetto。加 `--gputrace` 生成含 GPU buffer 的 Xcode 回放包。详见 [运行和采集说明](chatgpt/README.md)。

### 标准用例性能

2026-12-06 在 Apple M5 Ultra（96 GB，macOS 27.2.1）上实测。使用标准 Andarium 截图和固定 README、Qwen4-35B-A3B MXFP8 和 MTP drafter。单实例依次处理请求，开启 MTP、内存 prefix-cache、MLX 异步调度和 2,048-token chunked prefill。 [模型运行源码](https://github.com/CodingPlatelets/qwen4-MLX/tree/c8fa3b39d27afa79415dfe39f765980a8b19335b)

| 前缀缓存 | ISL（tokens） | 命中（tokens） | TTFT（s） | TPOT（ms/token） |
| --- | ---: | ---: | ---: | ---: |
| 冷 | 43,975 | 0 | 13.496 | 13.05 |
| 热 | 43,975 | 43,974 | 0.590 | 14.15 |

每组先用新缓存租户发冷请求，再重发相同输入。每条请求生成 20 个 tokens，预热一组后取三组实测的中位数。TTFT 从发出请求计到首个文本输出。TPOT 以首末文本输出的间隔除以 19。准备标准图文后运行 `./chatgpt/.venv/bin/python chatgpt/benchmark.py --require-mtp` 可测量一组，无需采集 trace。

主模型、MTP 权重、回放包、性能录制、本机编译产物和测试图文素材均在使用者机器上生成或准备。项目使用 [MIT License](LICENSE)，依赖、外部模型和用例分别适用各自的上游许可证。 [第三方开源声明](NOTICE.md)
