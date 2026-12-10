#!/usr/bin/env python3
"""Serve Qwen4 with one Metal capture armed for a tagged warm request."""

import os
from pathlib import Path
from threading import Lock, Timer

import mlx.core as mx
from mlx_vlm.generate.ar import BatchGenerator, SpeculativeGenerationBatch
from mlx_vlm.server import main
from mlx_vlm.server.generation import ResponseGenerator
from mlx_vlm.speculative.mtp import MTPBatch


def arm_metal_capture(output: Path, tenant: str) -> None:
    arm_count = 0
    selected_uid = None
    selected_batch = False
    capturing = False
    finished = False
    deadline = None
    timeout = float(os.getenv("QWEN4_METAL_CAPTURE_TIMEOUT", "120"))
    if timeout <= 0:
        raise ValueError("QWEN4_METAL_CAPTURE_TIMEOUT must be positive")
    lock = Lock()
    remove = BatchGenerator.remove
    worker_run = ResponseGenerator._run
    admit = ResponseGenerator._start_batch_request
    next_batch = SpeculativeGenerationBatch._next_continuous
    decode = MTPBatch.step

    def admit_tagged(worker, request, batch, active, stream, **kwargs):
        nonlocal arm_count, selected_uid
        tagged = request.args.tenant_id == tenant and request.args.max_tokens >= 20
        previous = set(active) if tagged else None
        result = admit(worker, request, batch, active, stream, **kwargs)
        if tagged and len(added := set(active) - previous) == 1:
            arm_count += 1
            if arm_count == 2:
                selected_uid = added.pop()
        return result

    def stop_capture(*, synchronize=True):
        nonlocal capturing, finished, deadline
        try:
            if synchronize and capturing:
                mx.synchronize()
        finally:
            with lock:
                finished = True
                if deadline is not None:
                    deadline.cancel()
                    deadline = None
                if capturing:
                    mx.metal.stop_capture()
                    capturing = False

    def remove_tagged(batch, uid):
        try:
            return remove(batch, uid)
        finally:
            if uid == selected_uid:
                stop_capture()

    def run_tagged(worker):
        try:
            return worker_run(worker)
        finally:
            stop_capture()

    def next_tagged(batch):
        nonlocal selected_batch
        selected_batch = (
            not finished and selected_uid is not None and batch.uids == [selected_uid]
            and batch.draft_kind == "mtp"
        )
        try:
            return next_batch(batch)
        finally:
            if selected_batch and capturing and not batch.uids:
                stop_capture()
            selected_batch = False

    def decode_tagged(batch, budgets, positions, thinking_budget_criteria=None):
        nonlocal capturing, deadline
        if not selected_batch or finished or len(positions) != 1 or positions[0] >= 20:
            return decode(batch, budgets, positions, thinking_budget_criteria)

        before = positions[0]
        if before < 10:
            # A speculative round may emit several tokens. End the unrecorded
            # warmup exactly at token 10 without changing the captured rounds.
            return decode(batch, [min(budgets[0], 10 - before)], positions, thinking_budget_criteria)

        if before == 10 and not capturing and not finished:
            mx.synchronize()
            with lock:
                mx.metal.start_capture(str(output))
                capturing = True
                deadline = Timer(timeout, lambda: stop_capture(synchronize=False))
                deadline.daemon = True
                deadline.start()
            # Roll the idle command buffer so the first captured dispatch is
            # encoded into a buffer created after Metal Capture starts.
            mx.synchronize()
            print(f"Metal capture started after generated token {before}", flush=True)

        try:
            tokens = decode(batch, [min(budgets[0], 20 - before)], positions, thinking_budget_criteria)
        except BaseException:
            if capturing:
                stop_capture()
            raise
        if capturing and before + len(tokens[0]) == 20:
            # The decode implementation keeps its async submissions. Drain
            # the stream only at the boundaries of the capture document.
            stop_capture()
            print(f"Metal capture completed for generated tokens 11–20: {output}", flush=True)
        return tokens

    BatchGenerator.remove = remove_tagged
    ResponseGenerator._run = run_tagged
    ResponseGenerator._start_batch_request = admit_tagged
    SpeculativeGenerationBatch._next_continuous = next_tagged
    MTPBatch.step = decode_tagged


if __name__ == "__main__":
    output = Path(os.environ["QWEN4_METAL_CAPTURE_PATH"]).resolve()
    tenant = os.environ["QWEN4_METAL_CAPTURE_TENANT"]
    if output.suffix != ".gputrace" or output.exists():
        raise SystemExit("Metal capture requires a new .gputrace output path")
    arm_metal_capture(output, tenant)
    main()
