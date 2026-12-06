#!/bin/zsh
set -euo pipefail

project="${0:A:h:h}"
cd -- "$project"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$project/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="$project/.python"
export PYPI_RELEASE=1 MLX_BUILD_FRONTEND_PACKAGE=0 MLX_BUILD_BACKEND_PACKAGE=0
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-10}"
export CMAKE_ARGS="${CMAKE_ARGS:-} -DMLX_BUILD_METAL=ON -DMLX_BUILD_CUDA=OFF -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0"

mlx_python="$project/mlx/.venv/bin/python"

if [[ ! -f mlx/CMakeLists.txt || ! -f mlx-vlm/pyproject.toml ]]; then
  print -u2 "Initialize the pinned sources with git submodule update --init --recursive."
  exit 1
fi
if [[ ! -f third_party/metal_cpp/LICENSE.txt ]]; then
  print -u2 "The Qwen4 MLX checkout is missing its bundled CMake dependencies."
  exit 1
fi

configure_compile_commands() {
  local build_dir="$project/mlx/build"
  local build_type=Release
  if (( ${DEBUG:-0} )); then
    build_type=Debug
  fi

  # Editable installs configure in a temporary directory. Keep the database
  # and its dependency paths in a build tree that clangd can discover.
  cmake -S "$project/mlx" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE="$build_type" -DPython_EXECUTABLE="$mlx_python" \
    -DMLX_BUILD_PYTHON_BINDINGS=ON -DBUILD_SHARED_LIBS=ON \
    -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_EXAMPLES=OFF \
    ${=CMAKE_ARGS} -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  if [[ ! -s "$build_dir/compile_commands.json" ]]; then
    print -u2 "CMake did not generate $build_dir/compile_commands.json"
    return 1
  fi
  print -r -- "Compilation database: $build_dir/compile_commands.json"
}

if [[ "${1:-}" == --compile-commands-only && $# == 1 ]]; then
  if [[ ! -x "$mlx_python" ]]; then
    print -u2 "Run $0 first to create $mlx_python."
    exit 1
  fi
  configure_compile_commands
  exit 0
fi
if (( $# )); then
  print -u2 "Usage: $0 [--compile-commands-only]"
  exit 2
fi

python_version="${QWEN4_PYTHON_VERSION:-3.13.18}"
xcrun -sdk macosx metal --version >/dev/null
uv python install "$python_version" --no-bin
python=$(uv python find --system --managed-python "$python_version")
uv sync --project "$project/chatgpt" --locked --python "$python"

for source in mlx mlx-vlm; do
  uv venv --allow-existing --python "$python" "$source/.venv"
done

uv pip install --python "$mlx_python" --reinstall-package mlx --editable ./mlx
uv pip install --python mlx-vlm/.venv/bin/python --editable ./mlx --editable ./mlx-vlm
uv pip check --python "$mlx_python"
uv pip check --python mlx-vlm/.venv/bin/python
configure_compile_commands
