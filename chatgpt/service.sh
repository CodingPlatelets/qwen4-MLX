#!/bin/zsh
set -euo pipefail

project="${0:A:h:h}"
run_dir="$project/run"
domain="gui/$(id -u)"
label=local.qwen4-source
job="$domain/$label"
plist="$run_dir/$label.plist"

case "${1:-}" in
  start)
    if launchctl print "$job" >/dev/null 2>&1; then
      exec launchctl kickstart "$job"
    fi
    mkdir -p -- "$run_dir"
    "$project/chatgpt/.venv/bin/python" - "$project" "$label" <<'PY'
import os
import plistlib
import sys
from pathlib import Path

root, label = Path(sys.argv[1]), sys.argv[2]
run = root / "run"
job = {
    "Label": label,
    "ProgramArguments": ["/bin/zsh", str(root / "chatgpt/serve.sh")],
    "EnvironmentVariables": {"QWEN4_PORT": os.environ.get("QWEN4_PORT", "18081")},
    "StandardOutPath": str(run / "server.log"),
    "StandardErrorPath": str(run / "server.log"),
    "RunAtLoad": True,
}
for key in (
    "QWEN4_MAX_NUM_SEQS",
    "QWEN4_METAL_CAPTURE_PATH",
    "QWEN4_METAL_CAPTURE_TENANT",
    "QWEN4_MTP_SWEEP_TENANT",
):
    if key in os.environ:
        job["EnvironmentVariables"][key] = os.environ[key]
with (run / f"{label}.plist").open("wb") as stream:
    plistlib.dump(job, stream)
PY
    exec launchctl bootstrap "$domain" "$plist"
    ;;
  restart) exec launchctl kickstart -k "$job" ;;
  stop) exec launchctl bootout "$job" ;;
  status) exec launchctl print "$job" ;;
  *) print -u2 "Usage: $0 {start|restart|stop|status}"; exit 2 ;;
esac
