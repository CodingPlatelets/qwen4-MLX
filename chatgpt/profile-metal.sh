#!/bin/zsh
set -euo pipefail

project="${0:A:h:h}"
job="gui/$(id -u)/local.qwen4-source"
pid=$( (launchctl print "$job" 2>/dev/null || true) | awk '$1 == "pid" && $2 == "=" && !found++ { print $3 }')
if [[ -z "$pid" ]]; then
  pid=$(lsof -nP -iTCP:"${QWEN4_PORT:-18081}" -sTCP:LISTEN -t 2>/dev/null | head -n 1 || true)
fi
if [[ -z "$pid" ]]; then
  print -u2 "The Qwen4 source service has no running process."
  exit 1
fi

trace="${QWEN4_TRACE_OUTPUT:-$project/run/traces/qwen4-$(date +%Y%m%d-%H%M%S).trace}"
mkdir -p -- "${trace:h}"
# The external profiler in Metal.jl also uses xctrace's Metal System Trace.
# https://github.com/JuliaGPU/Metal.jl/blob/135264932fb9e10622ad0821ffcbe26171c952ae/src/utilities.jl#L324-L385
window_args=()
if [[ -n "${2:-}" ]]; then window_args=(--window "$2"); fi
exec xcrun xctrace record --template 'Metal System Trace' \
  --attach "$pid" --time-limit "${1:-15s}" --output "$trace" "${window_args[@]}"
