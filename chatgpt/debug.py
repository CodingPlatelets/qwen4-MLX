#!/usr/bin/env python3
"""Inspect source provenance, exercise Metal, and check the Qwen4 service."""

import argparse
import importlib.metadata
import json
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


def inspect_server(base_url, metrics):
    def get(path):
        with urllib.request.urlopen(base_url + path, timeout=5) as response:
            return json.load(response)

    health = get("/health")
    cache = get("/v1/cache/stats")
    report = {"health": health, "prefix_cache": cache}
    if metrics:
        report["latest_request_metrics"] = get("/metrics").get("latest")
    ready = health.get("model_ready") and health.get("apc_enabled") and cache.get("enabled")
    return report, bool(ready)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--metrics", action="store_true", help="include latest request metrics")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--imports-only", action="store_true", help="check the local Python and Metal runtime")
    mode.add_argument("--health-only", action="store_true", help="query the server without importing MLX")
    args = parser.parse_args()

    report = {}
    try:
        if not args.health_only:
            report["runtime"] = inspect_runtime()
        ready = True
        if not args.imports_only:
            report["server"], ready = inspect_server(args.base_url.rstrip("/"), args.metrics)
    except urllib.error.URLError as exc:
        parser.exit(1, f"Qwen4 service check failed: {exc}\n")
    except (ImportError, RuntimeError) as exc:
        parser.exit(1, f"Qwen4 runtime check failed: {exc}\n")

    print(json.dumps(report, indent=2))
    if not ready:
        parser.exit(1, "Qwen4 must be ready with prefix caching enabled.\n")


if __name__ == "__main__":
    main()
