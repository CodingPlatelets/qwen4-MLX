# Third-party notices

The original tools and local changes are released under the [MIT License](LICENSE).

| Component | Upstream revision | License and copyright |
| --- | --- | --- |
| MLX | [`cfc675e9`](https://github.com/ml-explore/mlx/tree/cfc675e9e59cb6ee29a647cf8fe87ef844eff879) | [MIT](licenses/MLX-MIT.txt), Copyright © 2023 Apple Inc. |
| MLX-VLM | [`d3effe6d`](https://github.com/Neywa-Labs/mlx-vlm/tree/d3effe6db7dbb16747529738b985709da36b864f) | [MIT](licenses/MLX-VLM-MIT.txt), Copyright © 2025 Prince Canuma. The local Qwen4 changes are available as a [patch](patches/mlx-vlm-qwen4.patch). |

The conversion tool retrieves the [official Qwen4-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) separately under its Apache-2.0 license. The checkpoint and converted weights are stored locally.

The pinned [Andarium benchmark text](https://github.com/imxieyi/Kernarium/blob/5c56cc4684d16c94dcf04e27d112f885b4315993/Andarium/README.md) is retrieved separately under [Kernarium’s upstream licensing policy](https://github.com/imxieyi/Kernarium/blob/5c56cc4684d16c94dcf04e27d112f885b4315993/LICENSES/README.md), which defaults to GPL-2.0-or-later. Benchmark screenshots are provided locally.

The Instruments workflow follows the public examples from [Metal.jl](https://metal.juliagpu.org/stable/development/xcode/#timeline-profiling-with-instruments) and [vllm-metal](https://docs.vllm.ai/projects/vllm-metal/en/latest/profiling/#advanced-xctrace).
