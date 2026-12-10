#!/usr/bin/env python3
"""Convert the official Qwen4 FP8 checkpoint and extract its native MTP head."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path


HF_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
HF_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
BASE_NAME = "qwen4-35b-a3b"
DRAFT_NAME = f"{BASE_NAME}-mtp"
BUNDLE_NAME = "qwen4-checkpoint"
NGRAM = ".ple.ple_embedding.ngram_embedding."
MODEL_FILES = (".json", ".py", ".model", ".tiktoken", ".txt", ".jinja")
DOCUMENT_PREFIXES = ("README", "LICENSE", "NOTICE")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_shard(path, scratch):
    import mlx.core as mx
    from mlx_vlm.utils import SAFETENSORS_DTYPE_FALLBACKS, _load_safetensors

    try:
        return mx.load(str(path))
    except RuntimeError as error:
        if not any(dtype in str(error) for dtype in SAFETENSORS_DTYPE_FALLBACKS):
            raise
    # The compatibility reader temporarily patches the file header. Give it a
    # private copy so even an interrupted conversion leaves the HF cache intact.
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        copy = Path(folder) / path.name
        shutil.copyfile(path, copy)
        values = _load_safetensors(str(copy))
        mx.eval(list(values.values()))
    return values


def convert_base(source, base):
    import mlx.core as mx
    from mlx_vlm.fp8 import make_quantization_config, transform_fp8_weights, validate_fp8_pairs
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import MTP_PREFIXES

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    quantization = make_quantization_config(config)
    if config.get("model_type") != "qwen4_moe" or quantization is None:
        raise ValueError("Expected a Qwen4 MoE E4M3 checkpoint with floating-point 128×128 block scales")

    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    shards = defaultdict(set)
    scale_suffix = "." + config["quantization_config"].get("scale_key", "weight_scale_inv")
    for key, name in weight_map.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard file name: {name!r}")
        shards[name].add(key)
        if key.endswith(scale_suffix):
            if weight_map.get(key.removesuffix(scale_suffix) + ".weight") != name:
                raise ValueError(f"Block-FP8 weight and scale must share a shard: {key}")

    compat = source / "tokenizer-compat"
    if not all((compat / name).is_file() for name in TOKENIZER_FILES[:2]):
        raise ValueError(f"Missing the Qwen tokenizer compatibility files in {compat}")

    mx.set_cache_limit(1024**3)
    ngram_scales = {}
    for name, keys in shards.items():
        scale_keys = {key for key in keys if NGRAM in key and key.endswith(".weight_scale")}
        if scale_keys:
            values = read_shard(source / name, base.parent)
            for key in scale_keys:
                scale = values[key].reshape(())
                mx.eval(scale)
                ngram_scales[key.removesuffix("weight_scale")] = scale
            del values
            mx.clear_cache()
    if not ngram_scales:
        raise ValueError("Missing FP8 n-gram scales")

    base.mkdir()
    result_map = {}
    total_size = 0
    for number, (name, expected) in enumerate(sorted(shards.items()), 1):
        values = read_shard(source / name, base.parent)
        if values.keys() != expected:
            raise ValueError(f"Shard tensors disagree with the index: {name}")
        validate_fp8_pairs(
            {key: value for key, value in values.items() if NGRAM not in key},
            scale_suffix,
        )
        weights = {}
        for key, weight in values.items():
            if key.startswith(MTP_PREFIXES):
                continue
            if NGRAM in key:
                if key.endswith(".weight_scale"):
                    continue
                if weight.dtype == mx.uint8:
                    prefix = key.split(NGRAM, 1)[0] + NGRAM
                    # Match the Qwen4 sanitizer's BF16 reconstruction while
                    # keeping the output n-gram tables mmap-compatible.
                    if prefix not in ngram_scales:
                        raise ValueError(f"Missing FP8 PLE scale for {key!r}.")
                    weight = mx.from_fp8(weight, dtype=mx.bfloat16) * ngram_scales[prefix]
            weights[key] = weight
        if weights:
            weights, _ = transform_fp8_weights(weights, config)
            mx.save_safetensors(str(base / name), weights, metadata={"format": "mlx"})
            result_map.update(dict.fromkeys(weights, name))
            total_size += sum(weight.nbytes for weight in weights.values())
        del weights, values, weight
        mx.clear_cache()
        print(f"Converted shard {number}/{len(shards)}", flush=True)

    config["quantization"] = quantization
    config["quantization_config"] = quantization
    write_json(base / "config.json", config)
    write_json(base / "model.safetensors.index.json", {
        "metadata": {"total_size": total_size}, "weight_map": result_map,
    })
    for item in source.iterdir():
        if (base / item.name).exists() or not item.is_file():
            continue
        if item.suffix in MODEL_FILES or item.name.startswith(DOCUMENT_PREFIXES):
            shutil.copy2(item, base / item.name)
    (base / compat.name).mkdir()
    for name in TOKENIZER_FILES:
        item = compat / name
        if item.is_file():
            shutil.copy2(item, base / compat.name / item.name)
            shutil.copy2(item, base / item.name)


def main():
    default_models = Path(__file__).resolve().parents[2] / "models"
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, help="read an existing local Hugging Face snapshot")
    inputs.add_argument("--revision", help=f"override the pinned Hugging Face revision of {HF_MODEL}")
    parser.add_argument("--models-dir", type=Path,
                        default=Path(os.environ.get("QWEN4_MODELS_DIR", default_models)),
                        help="write both MLX models here (default: ../models relative to the repo)")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from mlx_vlm.split_mtp import split_mtp

    models = args.models_dir.expanduser().resolve()
    bundle = models / BUNDLE_NAME
    if bundle.exists() or bundle.is_symlink():
        parser.exit(1, f"Output already exists: {bundle}\n")
    if args.source is None:
        source = Path(snapshot_download(
            repo_id=HF_MODEL,
            revision=args.revision or HF_REVISION,
            allow_patterns=[f"*{suffix}" for suffix in (*MODEL_FILES, ".safetensors")]
            + [f"{prefix}*" for prefix in DOCUMENT_PREFIXES],
        )).resolve()
    else:
        source = args.source.expanduser().resolve(strict=True)
    if not source.is_dir() or models.is_relative_to(source):
        parser.error("Use a snapshot directory and an output directory outside that snapshot")

    models.mkdir(parents=True, exist_ok=True)
    # The kernel releases this lock even when a converter is killed. Keep
    # staging on the same filesystem so one rename publishes both checkpoints.
    with (models / ".qwen4-checkpoint.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A Qwen4 checkpoint conversion is running in {models}\n")
        if bundle.exists() or bundle.is_symlink():
            parser.exit(1, f"Output already exists: {bundle}\n")
        with tempfile.TemporaryDirectory(prefix=".qwen4-stage-", dir=models) as temp:
            staged = Path(temp) / BUNDLE_NAME
            staged.mkdir()
            staged_base, staged_draft = staged / BASE_NAME, staged / DRAFT_NAME
            convert_base(source, staged_base)
            split_mtp(str(source), str(staged_draft), model_type="qwen4_moe")
            artifacts = {}
            for path in (staged_base, staged_draft):
                configs = [path / "config.json", *path.glob("*.safetensors.index.json")]
                shards = sorted(path.glob("*.safetensors"))
                if not shards:
                    raise ValueError(f"No checkpoint tensors were published under {path.name}")
                artifacts[path.name] = {
                    "metadata_sha256": {
                        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                        for file in configs
                    },
                    "shard_bytes": {file.name: file.stat().st_size for file in shards},
                }
            write_json(staged / "manifest.json", {
                "version": 1,
                "source": str(source) if args.source else HF_MODEL,
                "revision": source.name if source.parent.name == "snapshots" else args.revision,
                "artifacts": artifacts,
            })
            staged.rename(bundle)
    print(f"Base checkpoint: {bundle / BASE_NAME}\nMTP drafter: {bundle / DRAFT_NAME}")


if __name__ == "__main__":
    main()
