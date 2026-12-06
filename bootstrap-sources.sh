#!/bin/zsh
set -euo pipefail

root="${0:A:h}"
lock="$root/.source-bootstrap.lock"
if ! mkdir -- "$lock"; then
  print -u2 'Another source bootstrap owns the checkout.'
  exit 1
fi
trap 'rmdir -- "$lock"' EXIT

prepare_source() (
  local name="$1" url="$2" revision="$3" patch="${4:-}"
  local destination="$root/$name" stage
  if [[ -e "$destination" || -L "$destination" ]]; then
    if [[ ! -d "$destination/.git" ]] ||
      [[ "$(git -C "$destination" rev-parse HEAD)" != "$revision" ]]; then
      print -u2 "Expected $destination at $revision. Use a clean checkout to prepare the sources."
      return 1
    fi
    if [[ -n "$patch" ]] && ! git -C "$destination" apply --reverse --check "$patch" 2>/dev/null; then
      git -C "$destination" apply --check "$patch"
      git -C "$destination" apply "$patch"
    fi
  else
    stage=$(mktemp -d "$root/.source-$name.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$stage" init --quiet
    git -C "$stage" remote add origin "$url"
    git -C "$stage" fetch --quiet --depth=1 origin "$revision"
    git -C "$stage" checkout --quiet --detach "$revision"
    if [[ -n "$patch" ]]; then
      git -C "$stage" apply "$patch"
    fi
    mv -- "$stage" "$destination"
  fi
  print -r -- "$name ready at $revision"
)

prepare_source mlx https://github.com/ml-explore/mlx.git cfc675e9e59cb6ee29a647cf8fe87ef844eff879
prepare_source mlx-vlm https://github.com/Neywa-Labs/mlx-vlm.git d3effe6db7dbb16747529738b985709da36b864f \
  "$root/patches/mlx-vlm-qwen4.patch"
