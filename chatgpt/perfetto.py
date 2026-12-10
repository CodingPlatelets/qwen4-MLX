#!/usr/bin/env python3
"""Summarize an Instruments Metal profile and optionally export a Perfetto archive."""

import argparse
import heapq
import io
import json
import tarfile
from pathlib import Path

from timeline import (
    TRACKS,
    benchmark_phases,
    decode_phase,
    decode_steps,
    decode_summary,
    load_tracks,
    prefill_summary,
    trace_info,
)


class TraceEvents:
    def __init__(self, pid):
        self.pid = pid
        self.next_tid = 1
        self.metadata = [{
            "name": "process_name", "ph": "M", "pid": pid, "tid": 0,
            "args": {"name": "Qwen4 MLX · Metal"},
        }]
        self.events = []

    def track(self, name):
        tid = self.next_tid
        self.next_tid += 1
        self.metadata.append({
            "name": "thread_name", "ph": "M", "pid": self.pid, "tid": tid,
            "args": {"name": name},
        })
        return tid

    def span(self, tid, category, name, start, end, args=None):
        duration = round((end - start) * 1e6, 3)
        if duration <= 0:
            return
        event = {
            "name": name, "cat": category, "ph": "X", "pid": self.pid, "tid": tid,
            "ts": round(start * 1e6, 3), "dur": duration,
        }
        if args:
            event["args"] = args
        self.events.append(event)

    def intervals(self, category, name, spans):
        # Each display lane is non-overlapping, including concurrently submitted
        # CPU command buffers. Perfetto can therefore preserve every slice.
        lanes = []
        for start, end, details in sorted(spans, key=lambda span: span[:2]):
            if lanes and lanes[0][0] <= start:
                _, tid = heapq.heappop(lanes)
            else:
                suffix = f" [{len(lanes) + 1}]" if lanes else ""
                tid = self.track(name + suffix)
            self.span(tid, category, name, start, end, details)
            heapq.heappush(lanes, (end, tid))

    def save(self, output):
        ordered = sorted(self.events, key=lambda event: (event["ts"], event["tid"]))
        payload = json.dumps({"traceEvents": self.metadata + ordered, "displayTimeUnit": "ms"},
                             ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        member = tarfile.TarInfo(output.name.removesuffix(".tar.gz") + ".json")
        member.size = len(payload)
        with tarfile.open(output, "w:gz", format=tarfile.USTAR_FORMAT, compresslevel=6) as archive:
            archive.addfile(member, io.BytesIO(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="write a compressed Perfetto .tar.gz archive")
    parser.add_argument("--summary-output", type=Path, help="write the prefill and MTP decode metrics JSON")
    args = parser.parse_args()
    if args.output is None and args.summary_output is None:
        parser.error("choose --summary-output, --output, or both")
    if args.output is not None and not args.output.name.endswith(".tar.gz"):
        parser.error("--output must end in .tar.gz")

    start, duration, pid = trace_info(args.trace, 1, None)
    tracks = load_tracks(args.trace, 1, pid, with_details=args.output is not None)
    if not all(tracks):
        parser.error("the Instruments trace is missing one or more required Metal tracks")
    phases = benchmark_phases(args.benchmark, start)
    if any(times[0] < 0 or times[-1] > duration for _, _, times in phases):
        parser.error("the Instruments trace does not cover the measured benchmark requests")
    steps = decode_steps(args.steps, start, phases)
    covered = {token for first, last, _ in steps for token in range(max(11, first), min(20, last) + 1)}
    if covered != set(range(11, 21)) or len(steps) < 2:
        parser.error("the MTP records do not cover generated tokens 11–20 across multiple steps")
    decode_metrics = decode_summary(steps, [[span[:2] for span in track] for track in tracks])
    label, result, _ = decode_phase(phases)
    if result.get("request_id") is not None:
        decode_metrics["request_id"] = result["request_id"]
    if args.summary_output is not None:
        summary = dict(decode_metrics)
        prefill = prefill_summary(phases, tracks, start)
        if prefill is not None:
            summary["prefill_summary"] = prefill
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    if args.output is None:
        return

    out = TraceEvents(pid)
    requests = out.track("01  Requests and TTFT")
    decode = out.track(f"02  {label} MTP steps · tokens 11–20")
    host = out.track("03  MTP host scheduling and acceptance")
    for label, result, (begin, first, finish) in phases:
        out.span(requests, "Request", f"{label} · before first token", begin, first, result)
        out.span(requests, "Request", f"{label} · decode streaming", first, finish, result)

    for first_token, last_token, (begin, verify, submit, finish) in steps:
        name = f"MTP step · tokens {first_token}–{last_token}"
        out.span(decode, "MTP", name, begin, finish,
                 {"first_token": first_token, "last_token": last_token, **decode_metrics})
        out.span(host, "Host scheduling", "Build draft", begin, verify)
        out.span(host, "Host scheduling", "Verify graph and async submit", verify, submit)
        out.span(host, "Host scheduling", "Acceptance and cache commit", submit, finish)

    for index, ((schema, name, _), intervals) in enumerate(zip(TRACKS, tracks), 4):
        out.intervals(schema, f"{index:02d}  {name}", intervals)
    out.save(args.output)
    print(f"{args.output} | PID {pid} | {len(out.events):,} slices")


if __name__ == "__main__":
    main()
