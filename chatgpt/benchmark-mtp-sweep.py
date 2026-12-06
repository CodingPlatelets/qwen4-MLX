#!/usr/bin/env python3
"""Measure warm Andarium TPOT at actual MTP proposal counts of three to seven."""

import argparse
import json
import os
import re
import sys
import time
from contextvars import ContextVar
from pathlib import Path
from statistics import fmean, median
from urllib.request import urlopen

from benchmark import FIXED_OUTPUT_TOKENS, andarium_content, positive_int, stream_completion


PROPOSAL_COUNTS = (0, 3, 4, 5, 6, 7)
RUN_DIRECTORY = Path(__file__).resolve().parents[1] / "run"


def sweep_trace_path(tenant):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tenant):
        raise ValueError("Sweep tenant must contain only letters, digits, underscores, or hyphens")
    return RUN_DIRECTORY / f"mtp-sweep-{tenant}.jsonl"


def arm_sweep_server(tenant, trace):
    from mlx_vlm.server.generation import ResponseGenerator
    from mlx_vlm.speculative.mtp import MTPBatch

    context = ContextVar("qwen4_mtp_sweep_proposals", default=None)
    settings = {f"{tenant}:{count}": count for count in PROPOSAL_COUNTS}
    original_generate = ResponseGenerator.generate
    original_batch_key = ResponseGenerator._batch_key
    original_admit = ResponseGenerator._start_batch_request
    original_step_group = ResponseGenerator._step_group
    original_mtp_init = MTPBatch.__init__
    original_mtp_step = MTPBatch.step

    def generate(worker, prompt, images=None, audio=None, args=None, videos=None, session=None):
        count = settings.get(args.tenant_id) if args is not None else None
        if count is not None:
            # This is set before APC computes the tenant and pixel salt. All
            # variants reuse the identical prefill checkpoint.
            args.tenant_id = tenant
            args._qwen4_sweep_proposals = count
        return original_generate(worker, prompt, images, audio, args, videos, session)

    def batch_key(worker, request):
        key = original_batch_key(worker, request)
        count = getattr(request.args, "_qwen4_sweep_proposals", None)
        return key if count is None else key + (tenant, count)

    def admit(worker, request, engine, active, stream):
        count = getattr(request.args, "_qwen4_sweep_proposals", None)
        if count is None:
            return original_admit(worker, request, engine, active, stream)
        if active or worker.draft_kind != "mtp":
            raise RuntimeError("Sweep expects one tagged request using MTP")
        normal_size = worker.draft_block_size
        try:
            if count:
                worker.draft_block_size = count + 1  # Includes the bonus-token slot.
            engine = original_admit(worker, request, engine, active, stream)
            engine._qwen4_sweep_proposals = count
            return engine
        finally:
            worker.draft_block_size = normal_size

    def step_group(worker, engine, active):
        token = context.set(getattr(engine, "_qwen4_sweep_proposals", None))
        try:
            return original_step_group(worker, engine, active)
        finally:
            context.reset(token)

    def mtp_init(batch, *args, **kwargs):
        original_mtp_init(batch, *args, **kwargs)
        count = context.get()
        if count is None:
            return
        if len(batch.rows) != 1:
            raise RuntimeError("Sweep MTP telemetry requires one generation row")
        batch._qwen4_sweep_rounds = []
        if count:
            batch.rows[0].draft.prefer_requested_block_size = True

    def mtp_step(batch, budgets, positions, thinking_budget_criteria=None):
        count = context.get()
        if count is None:
            return original_mtp_step(batch, budgets, positions, thinking_budget_criteria)
        draft = batch.rows[0].draft
        rounds = batch._qwen4_sweep_rounds
        started = time.perf_counter_ns()
        tokens = original_mtp_step(batch, budgets, positions, thinking_budget_criteria)
        last = positions[0] + len(tokens[0])
        rounds.append({
            "first_token": positions[0] + 1,
            "last_token": last,
            "proposed": draft.draft_lens[-1],
            "accepted": int(draft.accept_lens[-1]),
            "started_ns": started,
        })
        if last == FIXED_OUTPUT_TOKENS:
            with trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"requested_proposals": count, "rounds": rounds}) + "\n")
        return tokens

    ResponseGenerator.generate = generate
    ResponseGenerator._batch_key = batch_key
    ResponseGenerator._start_batch_request = admit
    ResponseGenerator._step_group = step_group
    MTPBatch.__init__ = mtp_init
    MTPBatch.step = mtp_step


def request_count(base_url):
    with urlopen(f"{base_url}/metrics", timeout=5) as response:
        metrics = json.load(response)
    if metrics["summary"]["in_flight"] or metrics["server"]["request_queue_depth"]:
        raise RuntimeError("Qwen4 is busy")
    return metrics["summary"]["requests_started"]


def check_request(report, telemetry, count, cached_tokens):
    rounds = telemetry["rounds"]
    if (report["completion_tokens"] != FIXED_OUTPUT_TOKENS or report.get("draft_kind") != "mtp"
            or telemetry["requested_proposals"] != count or not rounds):
        raise RuntimeError("Sweep requires 20 output tokens and matching per-request MTP telemetry")
    if cached_tokens is not None and report["cached_tokens"] != cached_tokens:
        raise RuntimeError(f"Expected {cached_tokens} cached tokens, got {report['cached_tokens']}")
    proposed = sum(row["proposed"] for row in rounds)
    accepted = sum(row["accepted"] for row in rounds)
    if (proposed, accepted, len(rounds)) != (
        report.get("draft_n"), report.get("draft_n_accepted"), report.get("draft_rounds")
    ):
        raise RuntimeError("Per-round MTP counts disagree with the streamed server totals")
    if count and any(
        row["proposed"] != min(count, FIXED_OUTPUT_TOKENS - row["first_token"] + 1)
        for row in rounds
    ):
        raise RuntimeError(f"The server did not actually propose {count} drafts before budget capping")
    rate = report.get("decode_tokens_per_second", 0)
    if rate <= 0:
        raise RuntimeError("Server returned no decode-only rate")

    window = [row for row in rounds if row["last_token"] >= 11]
    starts = [row["started_ns"] for row in window]
    gaps = [(after - before) / 1e6 for before, after in zip(starts, starts[1:])]
    return {
        **report,
        "tpot_ms": 1000 / rate,
        "mean_window_step_interval_ms": fmean(gaps) if gaps else None,
        "proposals_per_round": [row["proposed"] for row in rounds],
        "accepts_per_round": [row["accepted"] for row in rounds],
    }


def run_sweep(args):
    path = sweep_trace_path(args.tenant)
    base = args.base_url.rstrip("/")
    before = request_count(base)
    content = andarium_content()
    request_total = 0
    with path.open("x+") as log:
        def measure(count, expected_cached=None):
            nonlocal request_total
            report = stream_completion(
                f"{base}/v1/chat/completions", args.model, content, FIXED_OUTPUT_TOKENS,
                f"{args.tenant}:{count}", args.timeout, decode_stats=True,
            )
            request_total += 1
            line = log.readline()
            if not line:
                raise RuntimeError("Sweep telemetry missing. Check the server's sweep tenant and mode.")
            return check_request(report, json.loads(line), count, expected_cached)

        cold = measure(0, expected_cached=0)
        warmups = {count: measure(count) for count in PROPOSAL_COUNTS}
        cached = warmups[0]["cached_tokens"]
        if cached <= 0 or any(row["cached_tokens"] != cached for row in warmups.values()):
            raise RuntimeError("Every setting must hit the same warm prefix cache checkpoint")
        reference = warmups[0]["output_sha256"]
        samples = {count: [] for count in PROPOSAL_COUNTS}
        for pass_index in range(args.repeats):
            shift = pass_index % len(PROPOSAL_COUNTS)
            for count in PROPOSAL_COUNTS[shift:] + PROPOSAL_COUNTS[:shift]:
                result = measure(count, expected_cached=cached)
                if result["output_sha256"] != reference:
                    raise RuntimeError(f"Output text changed with requested proposal count {count}")
                samples[count].append(result)

    if request_count(base) - before != request_total:
        raise RuntimeError("Another request overlapped this MTP sweep")
    baseline = median(row["tpot_ms"] for row in samples[0])
    forced_three = median(row["tpot_ms"] for row in samples[3])
    settings = []
    for count, runs in samples.items():
        tpot = median(row["tpot_ms"] for row in runs)
        intervals = [row["mean_window_step_interval_ms"] for row in runs
                     if row["mean_window_step_interval_ms"] is not None]
        total_proposals = sum(row["draft_n"] for row in runs)
        total_accepted = sum(row["draft_n_accepted"] for row in runs)
        total_rounds = sum(row["draft_rounds"] for row in runs)
        settings.append({
            "setting": f"{count} proposals" if count else "adaptive default",
            "requested_proposals": count or None,
            "block_size": count + 1 if count else None,
            "median_tpot_ms": tpot,
            "delta_vs_adaptive_ms": tpot - baseline,
            "delta_vs_adaptive_pct": 100 * (tpot / baseline - 1),
            "delta_vs_three_ms": tpot - forced_three,
            "median_window_step_interval_ms": median(intervals) if intervals else None,
            "total_draft_rounds": total_rounds,
            "total_draft_proposals": total_proposals,
            "total_draft_accepted": total_accepted,
            "mean_actual_proposals_per_round": total_proposals / total_rounds,
            "actual_acceptance_pct": 100 * total_accepted / total_proposals,
            "samples": runs,
        })
    report = {
        "case": "andarium",
        "generated_tokens": FIXED_OUTPUT_TOKENS,
        "generated_step_window": [11, 20],
        "cached_tokens": cached,
        "cold": cold,
        "warmup_requests": len(warmups),
        "repeats_per_setting": args.repeats,
        "settings": settings,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    path.unlink()
    print(args.output)


def main():
    if sys.argv[1:2] == ["--serve"]:
        from mlx_vlm.server import main as server_main

        del sys.argv[1]
        tenant = os.environ["QWEN4_MTP_SWEEP_TENANT"]
        arm_sweep_server(tenant, sweep_trace_path(tenant))
        server_main()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--timeout", type=positive_int, default=180)
    args = parser.parse_args()
    try:
        run_sweep(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Qwen4 MTP sweep failed: {error}\n")


if __name__ == "__main__":
    main()
