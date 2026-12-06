#!/usr/bin/env python3
"""Compare Qwen4 streaming latency and cache usage for a shared prompt prefix."""

import argparse
import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4


CASE_DIRECTORY = Path(__file__).resolve().parent / "cases" / "andarium"
FIXED_OUTPUT_TOKENS = 20


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def andarium_content():
    screenshot = base64.b64encode((CASE_DIRECTORY / "screenshot.png").read_bytes()).decode("ascii")
    readme = (CASE_DIRECTORY / "README.md").read_bytes().decode("utf-8")
    instruction = (
        "Use the screenshot and the README above as context. Start with the main "
        "project heading visible in the screenshot, then list the integers from 1 to 200 "
        "separated by commas. Use no explanation."
    )
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot}"}},
        {"type": "text", "text": f"{readme}\n\n{instruction}"},
    ]


def stream_completion(url, model, content, output_tokens, tenant, timeout, *, decode_stats=False):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "reasoning_effort": "off",
        "temperature": 0,
        "max_tokens": output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-APC-Tenant": tenant},
    )
    usage = first_token = last_token = None
    server_timings = {}
    output = hashlib.sha256() if decode_stats else None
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
                    for key in ("draft_kind", "draft_rounds", "draft_n", "draft_n_accepted")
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
                if output is not None:
                    output.update(delta_text.encode("utf-8"))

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
    if output is not None:
        server_timings["output_sha256"] = output.hexdigest()
    return {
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--tenant", help="use this APC tenant for both benchmark requests")
    parser.add_argument("--phase", choices=("both", "cold", "warm"), default="both",
                        help="send only one phase using an explicit shared tenant")
    parser.add_argument("--prefix-repeats", type=positive_int,
                        help="use the synthetic text case with this many filler words")
    parser.add_argument("--max-tokens", type=positive_int,
                        help="output budget for the synthetic case (default: 16)")
    parser.add_argument("--sustained-decode", action="store_true",
                        help="generate a counting sequence in the synthetic case")
    parser.add_argument("--require-mtp", action="store_true",
                        help="fail unless both requests actually accept MTP draft tokens")
    parser.add_argument("--timeout", type=positive_int, default=180, help="socket timeout in seconds")
    args = parser.parse_args()

    if args.phase != "both" and not args.tenant:
        parser.error("--phase cold or warm requires an explicit --tenant")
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
        else:
            prefix = f"Benchmark {tenant}. Ignore this filler:\n" + " status" * args.prefix_repeats
        for label, word in (("cold", "ALPHA"), ("warm", "BETA")):
            if args.phase not in ("both", label):
                continue
            if not fixed_case:
                instruction = f"Reply with only this word: {word}."
                if args.sustained_decode:
                    instruction = (
                        f"Print {word} then list the integers from 1 to 200, "
                        "separated by commas. Use no explanation."
                    )
                prompt = f"{prefix}\nEnd of filler. {instruction}"
            reports[label] = stream_completion(
                url, args.model, prompt, output_tokens, tenant, args.timeout
            )
    except urllib.error.HTTPError as exc:
        parser.exit(1, f"Qwen4 returned HTTP {exc.code}: {exc.read().decode(errors='replace')}\n")
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"Qwen4 benchmark failed: {exc}\n")

    print(json.dumps(reports, indent=2))
    if "cold" in reports and reports["cold"]["cached_tokens"] != 0:
        parser.exit(1, "Expected zero cold cache hits.\n")
    if "warm" in reports and reports["warm"]["cached_tokens"] <= 0:
        parser.exit(1, "Expected a positive warm prefix cache hit.\n")
    if fixed_case and any(
        report["completion_tokens"] != FIXED_OUTPUT_TOKENS for report in reports.values()
    ):
        parser.exit(1, f"The Andarium case must generate {FIXED_OUTPUT_TOKENS} tokens in both requests.\n")
    if (fixed_case or args.require_mtp) and any(
        report.get("draft_kind") != "mtp" or report.get("draft_n_accepted", 0) <= 0
        for report in reports.values()
    ):
        parser.exit(1, "Expected actual MTP token acceptance in both requests.\n")


if __name__ == "__main__":
    main()
