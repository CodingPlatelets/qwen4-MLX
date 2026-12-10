#!/usr/bin/env python3
"""Inspect source provenance, exercise Metal, and check the Qwen4 service."""

import argparse
import importlib.metadata
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def package_info(name):
    try:
        dist = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    source = dist.read_text("direct_url.json")
    return {
        "version": dist.version,
        "location": str(dist.locate_file("").resolve()),
        "direct_url": json.loads(source) if source else None,
    }


def inspect_runtime():
    import mlx.core as mx
    import mlx_vlm

    with mx.stream(mx.gpu):
        result = mx.arange(4) * 2
        mx.eval(result)
    if result.tolist() != [0, 2, 4, 6]:
        raise RuntimeError(f"unexpected Metal result {result.tolist()}")

    core = Path(mx.__file__).resolve()
    native_artifacts = [core.parent / "lib" / name for name in ("libmlx.dylib", "mlx.metallib")]
    return {
        "python": sys.executable,
        "packages": {name: package_info(name) for name in ("mlx", "mlx-metal", "mlx-vlm")},
        "mlx_core": str(core),
        "mlx_vlm": str(Path(mlx_vlm.__file__).resolve()),
        "native_artifacts": {str(path): path.is_file() for path in native_artifacts},
        "device": mx.device_info(),
        "metal_smoke": result.tolist(),
    }


def inspect_server(base_url, metrics, *, check_completion=False):
    def get(path):
        with urllib.request.urlopen(base_url + path, timeout=5) as response:
            return json.load(response)

    health = get("/health")
    cache = get("/v1/cache/stats")
    layout = health.get("cache_layout", {})
    drafter = health.get("drafter", {})
    expected_scheme = os.getenv("QWEN4_KV_QUANT_SCHEME", "nvfp4")
    expected_context = int(os.getenv("QWEN4_MAX_KV_SIZE", "1048576"))
    expected_indexer = os.getenv("QWEN4_QSA_INDEXER_KV_DTYPE", "fp8")
    checks = {
        "model_ready": bool(health.get("model_ready")),
        "worker_alive": bool(health.get("worker_alive")),
        "prefix_cache_enabled": bool(health.get("apc_enabled") and cache.get("enabled")),
        "configured_context_limit": health.get("configured_context_limit") == expected_context,
        "effective_context_limit": health.get("effective_context_limit") == expected_context,
        "kv_quant_scheme": layout.get("kv_quant_scheme") in (
            (None, "uniform", "none") if expected_scheme == "none" else (expected_scheme,)
        ),
        "qsa_indexer_kv_dtype": layout.get("qsa_indexer_kv_dtype") == expected_indexer,
        "mtp_drafter_loaded": drafter.get("kind") == "mtp" and bool(drafter.get("loaded")),
    }
    report = {"health": health, "prefix_cache": cache, "checks": checks}
    if metrics:
        report["latest_request_metrics"] = get("/metrics").get("latest")
    if check_completion and all(checks.values()):
        request = urllib.request.Request(
            base_url + "/v1/chat/completions",
            data=json.dumps({
                "model": health.get("loaded_model") or "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "reasoning_effort": "off",
                "temperature": 0,
                "max_tokens": 8,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            completion = json.load(response)
        choices = completion.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        checks["chat_completion"] = isinstance(content, str) and bool(content.strip())
        report["completion"] = {
            "model": completion.get("model"),
            "finish_reason": choices[0].get("finish_reason") if choices else None,
            "usage": completion.get("usage"),
        }
    return report, all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=f"http://127.0.0.1:{os.getenv('QWEN4_PORT', '18081')}")
    parser.add_argument("--metrics", action="store_true", help="include latest request metrics")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--imports-only", action="store_true", help="check the local Python and Metal runtime")
    mode.add_argument("--health-only", action="store_true", help="query server health without running a completion or importing MLX")
    args = parser.parse_args()

    report = {}
    try:
        if not args.health_only:
            try:
                report["runtime"] = inspect_runtime()
            except ModuleNotFoundError as exc:
                if args.imports_only or exc.name not in {"mlx", "mlx.core", "mlx_vlm"}:
                    raise
                report["runtime"] = {
                    "python": sys.executable,
                    "skipped": f"{exc.name} is unavailable in this environment",
                }
        ready = True
        if not args.imports_only:
            report["server"], ready = inspect_server(
                args.base_url.rstrip("/"), args.metrics, check_completion=not args.health_only
            )
    except urllib.error.URLError as exc:
        parser.exit(1, f"Qwen4 service check failed: {exc}\n")
    except (ImportError, RuntimeError) as exc:
        parser.exit(1, f"Qwen4 runtime check failed: {exc}\n")

    print(json.dumps(report, indent=2))
    if not ready:
        parser.exit(1, "Qwen4 service checks failed. See the checks in the report.\n")


if __name__ == "__main__":
    main()
