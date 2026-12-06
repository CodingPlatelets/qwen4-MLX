#!/bin/zsh
set -euo pipefail

if (( $# > 1 )) || [[ "${1:-}" == -* ]]; then
  print -u2 "Usage: ${0:t} [output.gputrace]"
  exit 2
fi

project="${0:A:h:h}"
python="$project/chatgpt/.venv/bin/python"
service="$project/chatgpt/service.sh"
job="gui/$(id -u)/local.qwen4-source"
port="${QWEN4_PORT:-18081}"
base="http://127.0.0.1:$port"
output="${1:-$project/run/qwen4-andarium-decode-11-20-$(date +%Y%m%d-%H%M%S).gputrace}"
output="${output:A}"
if [[ "$output" != *.gputrace || -e "$output" ]]; then
  print -u2 'Choose a new .gputrace output path.'
  exit 2
fi
mkdir -p -- "${output:h}"
tenant="qwen4-metal-capture-$(uuidgen | tr '[:upper:]' '[:lower:]')"
stopping_pid=""

request_count() {
  curl -fsS --max-time 5 "$base/metrics" | "$python" -c '
import json, sys

metrics = json.load(sys.stdin)
if metrics["summary"]["in_flight"] or metrics["server"]["request_queue_depth"]:
    raise SystemExit("The Qwen4 service is busy.")
print(metrics["summary"]["requests_started"])
'
}

wait_ready() {
  for attempt in {1..90}; do
    if "$python" "$project/chatgpt/debug.py" --health-only --base-url "$base" \
      >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  print -u2 "The Qwen4 service did not become ready on port $port."
  return 1
}

stop_service() {
  stopping_pid=$(launchctl print "$job" | awk '$1 == "pid" && $2 == "=" && !found++ { print $3 }')
  "$service" stop || return 1
  if [[ -z "$stopping_pid" ]]; then return 0; fi
  for attempt in {1..90}; do
    if ! kill -0 "$stopping_pid" 2>/dev/null; then
      stopping_pid=""
      return 0
    fi
    sleep 1
  done
  print -u2 "Qwen4 PID $stopping_pid is still exiting."
  return 1
}

restore_service() {
  local result=$?
  local current_job
  trap - EXIT
  current_job=$(launchctl print "$job" 2>/dev/null) || current_job=""
  if [[ "$current_job" == *"QWEN4_METAL_CAPTURE_TENANT => $tenant"* ]]; then
    stop_service || exit 1
  fi
  if ! launchctl print "$job" >/dev/null 2>&1; then
    if [[ -n "$stopping_pid" ]] && kill -0 "$stopping_pid" 2>/dev/null; then exit 1; fi
    env -u QWEN4_METAL_CAPTURE_PATH -u QWEN4_METAL_CAPTURE_TENANT \
      QWEN4_PORT="$port" "$service" start && wait_ready || exit 1
  fi
  exit "$result"
}

job_info=$(launchctl print "$job")
if [[ "$job_info" == *QWEN4_METAL_CAPTURE_TENANT* ]]; then
  print -u2 'A Metal capture already owns the Qwen4 service.'
  exit 1
fi
request_count >/dev/null
trap restore_service EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
stop_service
QWEN4_PORT="$port" QWEN4_METAL_CAPTURE_PATH="$output" QWEN4_METAL_CAPTURE_TENANT="$tenant" \
  "$service" start
wait_ready
before=$(request_count)
"$python" "$project/chatgpt/benchmark.py" --base-url "$base" --tenant "$tenant" --timeout 7200 >&2
after=$(request_count)
if (( after - before != 2 )); then
  print -u2 'Another request overlapped the Metal capture.'
  exit 1
fi
if [[ ! -s "$output/capture" || ! -s "$output/index" || ! -s "$output/metadata" ]]; then
  print -u2 'Metal did not finish writing the capture package.'
  exit 1
fi
print -r -- "$output"
