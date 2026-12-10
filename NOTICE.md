# Third-party notices

The original tools and local changes are released under the [MIT License](LICENSE).

| Component | Upstream revision | License and copyright |
| --- | --- | --- |
| MLX | [`cfc675e9`](https://github.com/ml-explore/mlx/tree/cfc675e9e59cb6ee29a647cf8fe87ef844eff879) | [MIT](licenses/MLX-MIT.txt), Copyright © 2023 Apple Inc. The [Qwen4 fork](https://github.com/CodingPlatelets/mlx/tree/6e7c938c75b4c79b8172d667989a67a87480c0d0) uses the bundled CMake dependencies for Apple builds. |
| MLX-VLM | [`d3effe6d`](https://github.com/Neywa-Labs/mlx-vlm/tree/d3effe6db7dbb16747529738b985709da36b864f) | [MIT](licenses/MLX-VLM-MIT.txt), Copyright © 2025 Prince Canuma. The [Qwen4 fork](https://github.com/CodingPlatelets/mlx-vlm/tree/258bf2ef66e855af01ade3ab78088d6fedabcdec) carries the Qwen4 MTP and decode fusion changes. |
| Apple metal-cpp | [macOS 26 source archive](https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip) | [Apache-2.0](third_party/metal_cpp/LICENSE.txt) |
| nlohmann/json | [v3.11.3](https://github.com/nlohmann/json/releases/tag/v3.11.3) | [MIT](third_party/json/LICENSE.MIT) |
| fmt | [12.1.0](https://github.com/fmtlib/fmt/tree/407c905e45ad75fc29bf0f9bb7c5c2fd3475976f) | [MIT with exception](third_party/fmt/LICENSE) |
| gguf-tools | [`8fa6eb65`](https://github.com/antirez/gguf-tools/tree/8fa6eb65236618e28fd7710a0fba565f7faa1848) | [MIT](third_party/gguflib/LICENSE) |
| nanobind | [v3.1.0](https://github.com/wjakob/nanobind/tree/68480a9e6883bb1bf65e1925423321e2a89d07f9) | [BSD-3-Clause](third_party/nanobind/LICENSE) |
| robin-map | [v1.4.0](https://github.com/Tessil/robin-map/tree/4ec1bf19c6a96125ea22062f38c2cf5b958e448e) | [MIT](third_party/nanobind/ext/robin_map/LICENSE) |

The conversion tool retrieves the [official Qwen4-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) separately under its Apache-2.0 license. The checkpoint and converted weights are stored locally.

The pinned [Andarium benchmark text](https://github.com/imxieyi/Kernarium/blob/5c56cc4684d16c94dcf04e27d112f885b4315993/Andarium/README.md) is retrieved separately under [Kernarium’s upstream licensing policy](https://github.com/imxieyi/Kernarium/blob/5c56cc4684d16c94dcf04e27d112f885b4315993/LICENSES/README.md), which defaults to GPL-2.0-or-later. Benchmark screenshots are provided locally.

The Instruments workflow follows the public examples from [Metal.jl](https://metal.juliagpu.org/stable/development/xcode/#timeline-profiling-with-instruments) and [vllm-metal](https://docs.vllm.ai/projects/vllm-metal/en/latest/profiling/#advanced-xctrace).
