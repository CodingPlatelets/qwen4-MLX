#!/usr/bin/env python3
"""Serve Qwen4 with one Metal capture armed for a tagged warm request."""

import os
from pathlib import Path

import mlx.core as mx
from mlx_vlm.generate.ar import SpeculativeGenerationBatch
from mlx_vlm.server import main
from mlx_vlm.server.generation import ResponseGenerator
from mlx_vlm.speculative.mtp import MTPBatch


def arm_metal_capture(output: Path, tenant: str) -> None:
    arm_count = 0
    selected_uid = None
    selected_batch = False
    capturing = False
    finished = False
    admit = ResponseGenerator._start_batch_request
    next_batch = SpeculativeGenerationBatch._next_continuous
    decode = MTPBatch.step

    def admit_tagged(worker, request, batch, active, stream):
        nonlocal arm_count, selected_uid
        tagged = request.args.tenant_id == tenant and request.args.max_tokens == 20
        previous = set(active) if tagged else None
        result = admit(worker, request, batch, active, stream)
        if tagged and len(added := set(active) - previous) == 1:
            arm_count += 1
            if arm_count == 2:
                selected_uid = added.pop()
        return result

    def stop_capture():
        nonlocal capturing
        try:
            mx.synchronize()
        finally:
            mx.metal.stop_capture()
            capturing = False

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
        nonlocal capturing, finished
        if not selected_batch or len(positions) != 1:
            return decode(batch, budgets, positions, thinking_budget_criteria)

        before = positions[0]
        if before < 10:
            # A speculative round may emit several tokens. End the unrecorded
            # warmup exactly at token 10 without changing the captured rounds.
            return decode(batch, [min(budgets[0], 10 - before)], positions, thinking_budget_criteria)

        if before == 10 and not capturing:
            mx.synchronize()
            mx.metal.start_capture(str(output))
            capturing = True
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
            finished = True
            print(f"Metal capture completed for generated tokens 11–20: {output}", flush=True)
        return tokens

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
