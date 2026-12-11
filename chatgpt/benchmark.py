#!/usr/bin/env python3
"""Measure one uncached Qwen4 request after warming the inference pipelines."""

import argparse
import base64
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4


CASE_DIRECTORY = Path(__file__).resolve().parent / "cases" / "andarium"
FIXED_OUTPUT_TOKENS = 128
ANDARIUM_OUTPUT_SHA256 = "bece3c8209acdc013cbd88a3d7b0f61c26507313518c9c3ece414892534853f7"


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def andarium_content():
    metadata = json.loads((CASE_DIRECTORY / "source.json").read_text())
    fixtures = {}
    for name in ("screenshot.png", "README.md"):
        payload = (CASE_DIRECTORY / name).read_bytes()
        expected = metadata.get(name, {}).get("sha256")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError(f"Andarium fixture digest mismatch: {name}")
        fixtures[name] = payload
    screenshot = base64.b64encode(fixtures["screenshot.png"]).decode("ascii")
    readme = fixtures["README.md"].decode("utf-8")
    instruction = (
        "Use the screenshot and the README above as context. Provide a technical analysis "
        "and interpretation of this project: explain the relationship between the main "
        "project shown in the screenshot and Andarium, analyze its core architecture, "
        "execution workflow, and key engineering design trade-offs."
    )
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot}"}},
        {"type": "text", "text": f"{readme}\n\n{instruction}"},
    ]


def salted_content(content, salt):
    prefix = f"[SALTWUP-{salt}]\n"
    if isinstance(content, str):
        return prefix + content

    from PIL import Image

    image, text = content
    png = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
    with Image.open(io.BytesIO(png)) as screenshot:
        # The canonical 2048x2048 input is already aligned to the patch grid.
        pixel = screenshot.getpixel((0, 0))
        salted = pixel ^ 1 if isinstance(pixel, int) else (pixel[0] ^ 1, *pixel[1:])
        screenshot.putpixel((0, 0), salted)
        encoded = io.BytesIO()
        screenshot.save(encoded, format="PNG")
    screenshot = base64.b64encode(encoded.getvalue()).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot}"}},
        {"type": "text", "text": prefix + text["text"]},
    ]


def stream_completion(
    url, model, content, output_tokens, tenant, timeout, *,
    decode_stats=False, print_output=False, bypass_vision_cache=False, bypass_apc_cache=False,
):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "reasoning_effort": "off",
        "temperature": 0,
        "max_tokens": output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request_id = uuid4().hex
    headers = {
        "Content-Type": "application/json", "X-APC-Tenant": tenant,
        "X-Request-ID": request_id,
    }
    if bypass_vision_cache:
        headers["X-Vision-Cache"] = "bypass"
    if bypass_apc_cache:
        headers["X-APC-Cache"] = "bypass"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    usage = first_token = last_token = None
    server_timings = {}
    output = hashlib.sha256()
    output_parts = [] if print_output else None
    first_token_unix = None
    complete = False
    started_unix = time.time()
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                complete = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
                timings = event.get("timings") or {}
                server_timings = {
                    key: timings[key]
                    for key in (
                        "draft_kind", "draft_rounds", "draft_n", "draft_n_accepted",
                        "vision_cache_hits", "prefill_gpu_started_unix_s",
                        "prefill_finished_unix_s",
                    )
                    if timings.get(key) is not None
                }
                if timings.get("prompt_ms") is not None:
                    server_timings["prefill_ms"] = timings["prompt_ms"]
                if timings.get("prompt_per_second") is not None:
                    server_timings["prefill_tokens_per_second"] = timings["prompt_per_second"]
                if decode_stats and timings.get("predicted_per_second") is not None:
                    server_timings["decode_tokens_per_second"] = timings["predicted_per_second"]
            for choice in event.get("choices", ()):
                delta_text = choice.get("delta", {}).get("content")
                if not delta_text:
                    continue
                last_token = time.perf_counter()
                if first_token is None:
                    first_token = last_token
                    first_token_unix = time.time()
                output.update(delta_text.encode("utf-8"))
                if output_parts is not None:
                    output_parts.append(delta_text)

    elapsed = time.perf_counter() - started
    finished_unix = time.time()
    if not complete or usage is None or first_token is None:
        raise RuntimeError("incomplete stream or missing generated text or token usage")
    prompt = usage["prompt_tokens"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    generated = usage["completion_tokens"]
    tpot_ms = None
    if generated > 1 and last_token > first_token:
        tpot_ms = round(1000 * (last_token - first_token) / (generated - 1), 2)
    report = {
        "request_id": request_id,
        "output_sha256": output.hexdigest(),
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cache_hit_pct": round(100 * cached / prompt, 2),
        "completion_tokens": generated,
        "ttft_seconds": round(first_token - started, 3),
        "tpot_ms": tpot_ms,
        "elapsed_seconds": round(elapsed, 3),
        "output_tokens_per_second_end_to_end": round(generated / elapsed, 2),
        "request_started_unix_s": started_unix,
        "first_token_unix_s": first_token_unix,
        "request_finished_unix_s": finished_unix,
        **server_timings,
    }
    if output_parts is not None:
        report["output_text"] = "".join(output_parts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--tenant", help="use this APC tenant for the measured request")
    warmup = parser.add_mutually_exclusive_group()
    warmup.add_argument("--warmup-only", action="store_true", help="send only the salted warmup")
    warmup.add_argument("--no-warmup", action="store_true", help="skip the salted warmup")
    parser.add_argument("--warmup-max-tokens", type=positive_int, default=48,
                        help="output budget for the salted warmup (default: 48)")
    parser.add_argument("--include-apc-warm", action="store_true",
                        help="also measure a request reusing the uncached request's APC prefix")
    parser.add_argument("--phase", choices=("warm",),
                        help="measure only the APC-warm request using an existing --tenant")
    parser.add_argument("--prefix-repeats", type=positive_int,
                        help="use the synthetic text case with this many filler words")
    parser.add_argument("--max-tokens", type=positive_int,
                        help="output budget for the synthetic case (default: 16)")
    parser.add_argument("--sustained-decode", action="store_true",
                        help="generate a counting sequence in the synthetic case")
    digest_check = parser.add_mutually_exclusive_group()
    digest_check.add_argument("--expected-output-sha256",
                              help="set the expected output digest for the fixed case")
    digest_check.add_argument("--skip-output-digest-check", action="store_true",
                              help="report the output digest without checking it against the baseline")
    parser.add_argument("--print-output", action="store_true",
                        help="include the generated text in the JSON report")
    parser.add_argument("--warm-uncached-tokens", type=positive_int, default=1,
                        help="expected exact-APC guard for the fixed case")
    parser.add_argument("--require-mtp", action="store_true",
                        help="fail unless measured requests actually accept MTP draft tokens")
    parser.add_argument("--timeout", type=positive_int, default=180, help="socket timeout in seconds")
    args = parser.parse_args()

    if args.phase == "warm" and (not args.include_apc_warm or not args.tenant):
        parser.error("--phase warm requires --include-apc-warm and an explicit --tenant")
    if args.warmup_only and args.include_apc_warm:
        parser.error("--warmup-only cannot be combined with --include-apc-warm")
    tenant = args.tenant or f"qwen4-apc-benchmark-{uuid4().hex}"
    fixed_case = args.prefix_repeats is None
    if fixed_case and args.max_tokens not in (None, FIXED_OUTPUT_TOKENS):
        parser.error(f"the Andarium case requires --max-tokens {FIXED_OUTPUT_TOKENS}")
    output_tokens = FIXED_OUTPUT_TOKENS if fixed_case else (args.max_tokens or 16)
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    reports = {}
    try:
        if fixed_case:
            prompt = andarium_content()
            apc_prompt = prompt
        else:
            prefix = f"Benchmark {tenant}. Ignore this filler:\n" + " status" * args.prefix_repeats
            def synthetic_content(word):
                instruction = f"Reply with only this word: {word}."
                if args.sustained_decode:
                    instruction = (
                        f"Print {word} then list the integers from 1 to 200, "
                        "separated by commas. Use no explanation."
                    )
                return f"{prefix}\nEnd of filler. {instruction}"

            prompt, apc_prompt = synthetic_content("ALPHA"), synthetic_content("BETA")
        if not args.no_warmup and args.phase is None:
            salt = uuid4().hex
            reports["warmup"] = stream_completion(
                url, args.model, salted_content(prompt, salt), args.warmup_max_tokens,
                f"qwen4-warmup-{salt}", args.timeout, print_output=args.print_output,
                bypass_apc_cache=True,
            )
        if not args.warmup_only and args.phase is None:
            reports["uncached"] = stream_completion(
                url, args.model, prompt, output_tokens, tenant, args.timeout,
                bypass_vision_cache=fixed_case, print_output=args.print_output,
            )
        if args.include_apc_warm:
            reports["warm"] = stream_completion(
                url, args.model, apc_prompt, output_tokens, tenant, args.timeout,
                print_output=args.print_output,
            )
    except urllib.error.HTTPError as exc:
        parser.exit(1, f"Qwen4 returned HTTP {exc.code}: {exc.read().decode(errors='replace')}\n")
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"Qwen4 benchmark failed: {exc}\n")

    print(json.dumps(reports, indent=2))
    if "uncached" in reports:
        uncached = reports["uncached"]
        if uncached["cached_tokens"] != 0:
            parser.exit(1, "Expected zero cached prefix tokens for the uncached request.\n")
        if fixed_case and uncached.get("vision_cache_hits") != 0:
            parser.exit(1, "Expected the server to report zero vision cache hits for Andarium.\n")
    if "warm" in reports and reports["warm"]["cached_tokens"] <= 0:
        parser.exit(1, "Expected a positive warm prefix cache hit.\n")
    if fixed_case and "warm" in reports:
        warm = reports["warm"]
        expected_depth = warm["prompt_tokens"] - args.warm_uncached_tokens
        if warm["cached_tokens"] != expected_depth:
            parser.exit(1, f"Expected {expected_depth} cached tokens for Andarium.\n")
    measured = [report for label, report in reports.items() if label != "warmup"]
    if fixed_case and not args.skip_output_digest_check:
        expected = args.expected_output_sha256 or ANDARIUM_OUTPUT_SHA256
        if any(report["output_sha256"] != expected for report in measured):
            parser.exit(1, f"Expected Andarium output digest {expected}.\n")
    if fixed_case and any(
        report["completion_tokens"] != FIXED_OUTPUT_TOKENS for report in measured
    ):
        parser.exit(1, f"Each measured Andarium request must generate {FIXED_OUTPUT_TOKENS} tokens.\n")
    if (fixed_case or args.require_mtp) and any(
        report.get("draft_kind") != "mtp" or report.get("draft_n_accepted", 0) <= 0
        for report in measured
    ):
        parser.exit(1, "Expected actual MTP token acceptance in each measured request.\n")


if __name__ == "__main__":
    main()
