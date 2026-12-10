#!/usr/bin/env python3
"""Render an Instruments Metal System Trace and optional benchmark phases as a PNG."""

import argparse
import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageDraw, ImageFont


TRACKS = (
    ("metal-gpu-intervals", "GPU compute", "#5e54c8"),
    ("metal-application-encoders-list", "CPU encoding", "#127d83"),
    ("metal-application-command-buffer-submissions", "Command submissions", "#3769af"),
)
METAL_DETAILS = (
    "event-label", "cmdbuffer-label", "encoder-label", "cmdbuffer-id", "encoder-id",
    "gpu-submission-id",
)


def xctrace_export(trace, *args):
    return subprocess.check_output(
        ["xcrun", "xctrace", "export", "--quiet", "--input", str(trace), *args]
    )


def trace_info(trace, run_number, pid):
    toc = ET.fromstring(xctrace_export(trace, "--toc"))
    run = toc.find(f"./run[@number='{run_number}']")
    if run is None:
        raise ValueError(f"trace run {run_number} is missing")
    if pid is None:
        process = run.find("./info/target/process")
        if process is None or "pid" not in process.attrib:
            raise ValueError("trace has no attached process, specify --pid")
        pid = int(process.attrib["pid"])
    start = datetime.fromisoformat(run.findtext("./info/summary/start-date"))
    duration = float(run.findtext("./info/summary/duration"))
    return start, duration, pid


def read_intervals(path, schema_name, pid, with_details=False):
    values = {}
    selected_columns = {}
    intervals = []
    gpu = schema_name == TRACKS[0][0]
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "schema":
            selected_columns = {col.findtext("mnemonic"): i for i, col in enumerate(element.findall("col"))}
        elif "id" in element.attrib and element.tag in (
            "start-time", "duration", "process", "gpu-channel-name", "gpu-state", "metal-nesting-level"
        ):
            values[element.attrib["id"]] = element.text or element.get("fmt", "")
        elif element.tag == "row":
            def get(column):
                child = element[selected_columns[column]]
                ref = child.get("ref")
                key = child.get("id")
                value = child.text or child.get("fmt", "")
                if key is not None:
                    return values.setdefault(key, value)
                return values.get(ref, value)

            details = ({key: get(key) for key in METAL_DETAILS if key in selected_columns}
                       if with_details else None)
            if get("process").endswith(f"({pid})") and (
                not gpu or (get("channel-name"), get("state"), get("event-depth")) == ("Compute", "Active", "0")
            ):
                start = int(get("start")) / 1e9
                duration = int(get("duration")) / 1e9
                if duration > 0 or (duration == 0 and not gpu):
                    intervals.append((start, start + duration, details) if with_details
                                     else (start, start + duration))
            element.clear()
    return intervals


def load_tracks(trace, run_number, pid, with_details=False):
    tracks = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "metal.xml"
        for schema, _, _ in TRACKS:
            xpath = f'/trace-toc/run[@number="{run_number}"]/data/table[@schema="{schema}"]'
            xctrace_export(trace, "--xpath", xpath, "--output", str(path))
            tracks.append(read_intervals(path, schema, pid, with_details))
            path.unlink()
    return tracks


def merge_overlaps(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def coverage(intervals, duration, bins):
    width = duration / bins
    occupied = [0.0] * bins
    for start, end in merge_overlaps(intervals):
        for index in range(max(0, int(start / width)), min(bins, math.ceil(end / width))):
            occupied[index] += max(0.0, min(end, (index + 1) * width) - max(start, index * width)) / width
    return occupied


def benchmark_phases(path, trace_start):
    if path is None:
        return []
    runs = json.loads(path.read_text())
    origin = trace_start.timestamp()
    return [
        (label.capitalize(), result, tuple(result[key] - origin for key in (
            "request_started_unix_s", "first_token_unix_s", "request_finished_unix_s",
        )))
        for label, result in runs.items()
        if label.lower() in {"uncached", "request", "cold", "warm"}
    ]


def uncached_phase(phases):
    return next((phase for phase in phases if phase[0] in {"Uncached", "Request", "Cold"}), None)


def decode_phase(phases):
    return next((phase for phase in phases if phase[0] == "Warm"), None) or uncached_phase(phases)


def decode_steps(path, trace_start, phases):
    phase = decode_phase(phases)
    if phase is None:
        raise ValueError("MTP steps require a measured request with benchmark timestamps")
    request_start, _, request_end = phase[2]
    origin_ns = round(trace_start.timestamp() * 1e9)
    request_id = phase[1].get("request_id")
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    id_match = bool(request_id and any(event.get("request_id") == request_id for event in events))
    steps = []
    for event in events:
        event_id = event.get("request_id")
        if request_id and (id_match or event_id) and event_id != request_id:
            continue
        first, last = event["first_token"], event["last_token"]
        times = tuple((event[key] - origin_ns) / 1e9 for key in (
            "started_unix_ns", "verified_unix_ns", "submitted_unix_ns", "finished_unix_ns",
        ))
        started, _, _, finished = times
        in_request = id_match or request_start <= started <= finished <= request_end
        if first <= 20 and last >= 11 and in_request:
            if tuple(sorted(times)) != times:
                raise ValueError(f"MTP timestamps are out of order for tokens {first}–{last}")
            steps.append((first, last, times))
    return sorted(steps, key=lambda step: step[2][0])


def prefill_summary(phases, tracks, trace_start):
    phase = uncached_phase(phases)
    if phase is None:
        return None
    _, result, (client_start, client_first, _) = phase
    origin = trace_start.timestamp()
    server_gpu_start = result.get("prefill_gpu_started_unix_s")
    server_finished = result.get("prefill_finished_unix_s")
    server_start = None if server_gpu_start is None else server_gpu_start - origin
    prefill_end = client_first if server_finished is None else server_finished - origin
    if client_first <= client_start or not client_start < prefill_end <= client_first + 0.05:
        return None

    def gpu_intervals(begin, finish):
        return merge_overlaps(
            (max(a, begin), min(b, finish)) for a, b, *_ in tracks[0]
            if a < finish and b > begin
        )

    gpu = gpu_intervals(client_start, prefill_end)
    if not gpu:
        return None
    first_gpu, last_gpu = gpu[0][0], gpu[-1][1]
    active = sum(b - a for a, b in gpu)
    client_active = sum(max(0, min(b, client_first) - a) for a, b in gpu)
    span = last_gpu - first_gpu
    gaps = sorted(
        ((next_start - end, end, next_start)
         for (_, end), (next_start, _) in zip(gpu, gpu[1:])),
        reverse=True,
    )

    def count(track):
        # Include CPU encoding which was underway at the window boundary as
        # well as point events, such as instantaneous command submissions.
        return sum(a < prefill_end and b >= client_start for a, b, *_ in track)

    summary = {
        "request_id": result.get("request_id"),
        "first_prefill_gpu_start_s": round(first_gpu, 6),
        "last_prefill_gpu_end_s": round(last_gpu, 6),
        "gpu_active_ms": round(active * 1000, 3),
        "gpu_span_ms": round(span * 1000, 3),
        "gpu_span_utilization_pct": round(100 * active / span, 3),
        "gpu_span_bubble_pct": round(100 * (1 - active / span), 3),
        "client_ttft_ms": round((client_first - client_start) * 1000, 3),
        "client_ttft_utilization_pct": round(
            100 * client_active / (client_first - client_start), 3
        ),
        "encoder_count": count(tracks[1]),
        "command_buffer_count": count(tracks[2]),
        "top_inter_interval_gaps": [
            {"start_s": round(a, 6), "end_s": round(b, 6), "duration_ms": round(gap * 1000, 3)}
            for gap, a, b in gaps[:10]
        ],
    }
    if server_finished is not None and server_start is not None and client_start <= server_start < prefill_end:
        server_span = prefill_end - server_start
        server_active = sum(b - a for a, b in gpu_intervals(server_start, prefill_end))
        summary.update(
            server_prefill_ms=round(server_span * 1000, 3),
            server_prefill_utilization_pct=round(100 * server_active / server_span, 3),
            server_prefill_bubble_pct=round(100 * (1 - server_active / server_span), 3),
        )
    return summary


def decode_summary(steps, tracks):
    starts = [times[0] for _, _, times in steps]
    verifies = [times[1] for _, _, times in steps]
    gaps = [(second - first) * 1000 for first, second in zip(starts, starts[1:])]
    verify_gaps = [(second - first) * 1000 for first, second in zip(verifies, verifies[1:])]
    begin, finish = starts[0], steps[-1][2][-1]
    gpu, cpu = [merge_overlaps((max(a, begin), min(b, finish))
                               for a, b in track if b > begin and a < finish)
                for track in tracks[:2]]
    overlap = sum(max(0.0, min(a_end, b_end) - max(a_start, b_start))
                  for a_start, a_end in gpu for b_start, b_end in cpu)
    return {
        "generated_token_window": [11, 20],
        "steps": len(steps),
        "adjacent_intervals": len(gaps),
        "mean_step_interval_ms": round(fmean(gaps), 3),
        "mean_verify_interval_ms": round(fmean(verify_gaps), 3),
        "cpu_encode_gpu_compute_overlap_ms": round(overlap * 1000, 3),
    }


def render(trace, output, start, duration, pid, tracks, phases, window=None, steps=()):
    canvas_width, left, right = 1440, 292, 1392
    width = right - left
    background, panel, ink, muted, grid = "#f5f7fb", "#ffffff", "#18223a", "#53627d", "#dce4ee"
    warmup, streaming = "#e59138", "#1a9c6e"
    verify_color, submit_color, finish_color = "#a154a7", "#5e54c8", "#258ca4"
    lane_height = 56
    top = 139
    bottom = top + lane_height * (len(phases) + len(steps) + len(tracks))
    visible_start, visible_end = window or (0, duration)
    span = visible_end - visible_start
    image = Image.new("RGB", (canvas_width, bottom + 125), background)
    draw = ImageDraw.Draw(image)
    small, body, title = [ImageFont.load_default(size) for size in (14, 18, 33)]

    def x(time):
        return round(left + min(span, max(0.0, time - visible_start)) * width / span)

    heading = f"Qwen4 · {phases[0][0]} decode tokens 11-20" if steps else "Qwen4 · Metal System Trace"
    draw.text((34, 23), heading, fill=ink, font=title)
    draw.text((35, 70), f"{trace.name}   |   PID {pid}   |   {start.isoformat(timespec='seconds')}   |   {duration:.2f} s", fill=muted, font=body)
    if steps:
        summary = decode_summary(steps, tracks)
        draw.text((35, 93), f"Mean step interval {summary['mean_step_interval_ms']:.2f} ms over {summary['adjacent_intervals']} intervals", fill=muted, font=small)
    draw.rounded_rectangle((25, 111, right + 15, bottom + 49), radius=12, fill=panel, outline=grid)
    rough_step = span / 10
    power = 10 ** math.floor(math.log10(rough_step))
    step = next(factor * power for factor in (1, 2, 5, 10) if factor * power >= rough_step)
    for index in range(math.ceil(visible_start / step), math.floor(visible_end / step) + 1):
        time = index * step
        position = x(time)
        draw.line((position, top - 14, position, bottom + 5), fill=grid)
        draw.text((position, bottom + 10), f"{time:g}", fill=muted, font=small, anchor="mt")
    draw.text((right, bottom + 27), "Seconds from trace start", fill=muted, font=small, anchor="ra")

    for lane, (label, result, (begin, first, finish)) in enumerate(phases):
        y = top + lane * lane_height
        draw.text((42, y), f"{label} request", fill=ink, font=body)
        ttft = result.get("ttft_seconds", first - begin)
        draw.text((42, y + 24), f"{result['cached_tokens']:,}/{result['prompt_tokens']:,} cached · {ttft:.2f}s TTFT", fill=muted, font=small)
        for a, b, color in ((begin, first, warmup), (first, finish, streaming)):
            if b > a and b > visible_start and a < visible_end:
                draw.rectangle((x(a), y + 7, x(b), y + 33), fill=color)
        if visible_start <= first <= visible_end:
            draw.line((x(first), y + 2, x(first), y + 38), fill=ink, width=2)

    for lane, (first, last, (started, verified, submitted, finished)) in enumerate(steps, len(phases)):
        y = top + lane * lane_height
        draw.text((42, y), f"MTP step {first}-{last}", fill=ink, font=body)
        draw.text((42, y + 24), f"{(finished - started) * 1000:.1f} ms elapsed", fill=muted, font=small)
        for a, b, color in ((started, verified, verify_color), (verified, submitted, submit_color), (submitted, finished, finish_color)):
            if b > a:
                draw.rectangle((x(a), y + 7, x(b), y + 33), fill=color)

    for lane, ((_, label, color), intervals) in enumerate(zip(TRACKS, tracks), len(phases) + len(steps)):
        y = top + lane * lane_height
        draw.text((42, y), label, fill=ink, font=body)
        clipped = [(max(begin, visible_start) - visible_start, min(end, visible_end) - visible_start)
                   for begin, end in intervals if end > visible_start and begin < visible_end]
        active = sum(end - begin for begin, end in merge_overlaps(clipped))
        draw.text((42, y + 24), f"{len(clipped):,} events · {active:.2f}s covered", fill=muted, font=small)
        draw.line((left, y + 35, right, y + 35), fill=grid)
        for offset, fraction in enumerate(coverage(clipped, span, width)):
            if fraction > 0:
                draw.line((left + offset, y + 35, left + offset, y + 35 - max(1, round(28 * min(fraction, 1)))), fill=color)

    legend = [(36, warmup, "Before first token"), (205, streaming, "After first token")] if phases else []
    if steps:
        legend.extend(((375, verify_color, "Before verify start"), (550, submit_color, "Verify start to submit"),
                       (755, finish_color, "Submit to step end")))
    for legend_x, color, label in legend:
        draw.rectangle((legend_x, bottom + 64, legend_x + 12, bottom + 76), fill=color)
        draw.text((legend_x + 19, bottom + 63), label, fill=muted, font=small)
    draw.text((36, bottom + 90), "Metal row height shows per-bin time coverage of the attached process's events.", fill=muted, font=small)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, help="benchmark.py JSON for aligning request phases")
    parser.add_argument("--output", type=Path, required=True, help="output PNG path")
    parser.add_argument("--steps", type=Path, help="server MTP step JSONL for a decode zoom")
    parser.add_argument("--zoom-output", type=Path, help="output PNG path for the optional decode zoom")
    parser.add_argument("--summary-output", type=Path, help="output JSON path for prefill and optional decode metrics")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--pid", type=int, help="override the trace's attached process")
    args = parser.parse_args()
    if (args.steps or args.summary_output) and not args.benchmark:
        parser.error("--steps and --summary-output require --benchmark")
    if args.zoom_output and not args.steps:
        parser.error("--zoom-output requires --steps")

    start, duration, pid = trace_info(args.trace, args.run, args.pid)
    tracks = load_tracks(args.trace, args.run, pid)
    if not tracks[0]:
        parser.error(f"trace has no active GPU Compute events for PID {pid}")
    phases = benchmark_phases(args.benchmark, start)
    workload = None
    if phases:
        workload = (max(0, min(times[0] for _, _, times in phases) - 0.5),
                    min(duration, max(times[-1] for _, _, times in phases) + 0.5))
        if any(times[0] < 0 or times[-1] > duration for _, _, times in phases):
            parser.error("trace does not cover the measured benchmark requests")
    render(args.trace, args.output, start, duration, pid, tracks, phases, workload)
    print(f"{args.output} | pid={pid} | compute={len(tracks[0])} encode={len(tracks[1])} submit={len(tracks[2])}")
    summary = {}
    prefill = prefill_summary(phases, tracks, start)
    if prefill is not None:
        summary["prefill_summary"] = prefill
    if args.steps:
        steps = decode_steps(args.steps, start, phases)
        covered = {token for first, last, _ in steps for token in range(max(11, first), min(20, last) + 1)}
        if covered != set(range(11, 21)):
            parser.error(f"decode is missing MTP steps for tokens {sorted(set(range(11, 21)) - covered)}")
        if len(steps) < 2:
            parser.error("the sample needs at least two decode steps")
        first, last = steps[0][2][0], max(step[2][-1] for step in steps)
        if first < 0 or last > duration or last <= first:
            parser.error("trace does not cover the full decode step window")
        pad = (last - first) * 0.05
        window = max(0, first - pad), min(duration, last + pad)
        zoom = args.zoom_output or args.output.with_stem(args.output.stem + ".decode")
        render(args.trace, zoom, start, duration, pid, tracks, [decode_phase(phases)], window, steps)
        summary.update(decode_summary(steps, tracks))
        print(f"{zoom} | MTP steps={len(steps)} | trace seconds={window[0]:.6f}–{window[1]:.6f}")
    if args.summary_output:
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
