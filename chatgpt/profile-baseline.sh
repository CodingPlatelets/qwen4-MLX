#!/bin/zsh
set -euo pipefail
unsetopt BG_NICE

script_name="${0:t}"
usage() {
  print -r -- "Usage: $script_name [--include-prefill|--decode-only] [--perfetto] [output-dir]"
  print -r -- "       $script_name --gputrace [output-dir]"
  print -r -- "  --decode-only      Record a lightweight Instruments trace of an APC-warm request (default)."
  print -r -- "  --include-prefill  Record one uncached prefill and decode after a separate salted warmup."
  print -r -- "  --perfetto         Also export the Instruments recording as a .tar.gz archive."
  print -r -- "  --gputrace         Capture decode tokens 11–20 with GPU buffers for Xcode replay."
}

export_perfetto=0
include_prefill=0
export_gputrace=0
while (( $# )); do
  case "$1" in
    --decode-only) include_prefill=0 ;;
    --include-prefill) include_prefill=1 ;;
    --perfetto) export_perfetto=1 ;;
    --gputrace) export_gputrace=1 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done
if (( $# > 1 )); then
  usage >&2
  exit 2
fi
if (( export_gputrace && (include_prefill || export_perfetto) )); then
  print -u2 -- '--gputrace cannot be combined with --include-prefill or --perfetto.'
  exit 2
fi

project="${0:A:h:h}"
output_name=decode-timeline
if (( include_prefill )); then output_name=baseline; fi
if (( export_gputrace )); then output_name=metal-replay; fi
output="${1:-$project/run/$output_name-$(date +%Y%m%d-%H%M%S)}"
output="${output:A}"
if (( export_gputrace )); then
  exec "$project/chatgpt/profile-decode-gpu.sh" "$output/baseline.gputrace"
fi

python="$project/chatgpt/.venv/bin/python"
port="${QWEN4_PORT:-18081}"
base="http://127.0.0.1:$port"
steps="$project/run/mtp-profile-steps.jsonl"

"$python" "$project/chatgpt/debug.py" --health-only --base-url "$base" >/dev/null
request_count() {
  "$python" - "$base" <<'PY'
import json
import sys
from urllib.request import urlopen

with urlopen(sys.argv[1] + "/metrics", timeout=5) as response:
    metrics = json.load(response)
if metrics["summary"]["in_flight"] or metrics["server"]["request_queue_depth"]:
    raise SystemExit("The Qwen4 service is busy.")
print(metrics["summary"]["requests_started"])
PY
}
request_count >/dev/null
mkdir -- "$output"
recording_args=(180s)
benchmark_args=(--base-url "$base" --no-warmup)
if (( include_prefill )); then
  "$python" "$project/chatgpt/benchmark.py" --base-url "$base" --warmup-only > "$output/warmup.json"
else
  tenant="qwen4-decode-$(uuidgen)"
  "$python" "$project/chatgpt/benchmark.py" --base-url "$base" \
    --tenant "$tenant" --no-warmup > /dev/null
  benchmark_args+=(--tenant "$tenant" --include-apc-warm --phase warm)
  recording_args=(30s 5s)
fi

if ! (setopt noclobber; : > "$steps"); then
  print -u2 "MTP profiling is already active at $steps"
  exit 1
fi
recorder=""
steps_active=1
trap 'if [[ -n "$recorder" ]]; then kill -INT "$recorder" 2>/dev/null || true; fi
      if (( steps_active )) && [[ -f "$steps" ]]; then mv -- "$steps" "$output/mtp-steps.jsonl"; fi' EXIT
before=$(request_count)

QWEN4_TRACE_OUTPUT="$output/baseline.trace" \
  "$project/chatgpt/profile-metal.sh" "${recording_args[@]}" > "$output/xctrace.log" 2>&1 &
recorder=$!
for attempt in {1..40}; do
  if grep -q 'Starting recording' "$output/xctrace.log"; then break; fi
  kill -0 "$recorder" 2>/dev/null || { cat "$output/xctrace.log" >&2; exit 1; }
  sleep 0.25
done
grep -q 'Starting recording' "$output/xctrace.log"
sleep 1

"$python" "$project/chatgpt/benchmark.py" "${benchmark_args[@]}" > "$output/benchmark.json"
test -s "$steps"
mv -- "$steps" "$output/mtp-steps.jsonl"
steps_active=0
after=$(request_count)
if (( after - before != 1 )); then
  print -u2 "Another request overlapped the benchmark. The captured timing is not an isolated baseline."
  exit 1
fi
kill -INT "$recorder" 2>/dev/null || true
wait "$recorder"
recorder=""

profile_outputs=(--summary-output "$output/decode-step-metrics.json")
if (( export_perfetto )); then
  profile_outputs+=(--output "$output/qwen4-baseline.perfetto.tar.gz")
fi
"$python" "$project/chatgpt/perfetto.py" \
  --trace "$output/baseline.trace" --benchmark "$output/benchmark.json" \
  --steps "$output/mtp-steps.jsonl" "${profile_outputs[@]}"
print -r -- "$output"
