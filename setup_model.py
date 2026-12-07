r"""Download, split, and compress a Hugging Face model into AirLLM layer shards on M:\.

Uses streaming seek+read per layer instead of memory-mapping full 8+ GB shards
(avoiding Windows >4 GB safetensors mmap access violations and keeping peak RAM
under ~1.5 GB on 16 GB machines). Output format is 100% AirLLM-native so
airllm.AutoModel.from_pretrained() loads the shards directly.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path

from config import MODEL_PRESETS, configure_environment, patch_airllm_windows_cleanup, resolve_model


def _safetensors_dtype(dtype_name: str):
    import torch

    mapping = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }
    if hasattr(torch, "float8_e4m3fn"):
        mapping["F8_E4M3"] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        mapping["F8_E5M2"] = torch.float8_e5m2
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_name}")
    return mapping[dtype_name]


def _read_safetensors_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def _read_tensors_from_shard(path: Path, keys: list[str]) -> dict:
    """Read only the requested tensor keys from a safetensors shard via seek+read."""
    import torch

    data_start, header = _read_safetensors_header(path)
    tensors = {}
    with open(path, "rb") as fp:
        for key in keys:
            meta = header[key]
            start, end = meta["data_offsets"]
            fp.seek(data_start + start)
            raw = bytearray(fp.read(end - start))
            dtype = _safetensors_dtype(meta["dtype"])
            shape = tuple(meta["shape"])
            if len(raw) == 0:
                tensors[key] = torch.empty(shape, dtype=dtype)
            else:
                tensors[key] = torch.frombuffer(raw, dtype=dtype).reshape(shape)
    return tensors


def _delete_shard_and_blob(shard_path: Path) -> int:
    reclaimed = 0
    real = Path(os.path.realpath(str(shard_path)))
    if real.exists():
        reclaimed = real.stat().st_size
    if shard_path.exists() or shard_path.is_symlink():
        shard_path.unlink()
    if real != shard_path and real.exists():
        real.unlink()
    return reclaimed


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 ** 3)


def stream_split_model(
    repo_id: str,
    shard_dir: Path,
    compression: str | None,
    delete_original: bool,
    hf_token: str | None,
) -> tuple[Path, Path]:
    import huggingface_hub
    import torch
    from airllm.persist import ModelPersister
    from airllm.utils import clean_memory, compress_layer_state_dict, layer_owner
    from tqdm import tqdm

    patch_airllm_windows_cleanup()

    splitted_dir_name = "splitted_model" + (f".{compression}" if compression else "")
    saving_path = shard_dir / splitted_dir_name
    saving_path.mkdir(parents=True, exist_ok=True)

    # 1. Fetch config, tokenizer, and weight index without downloading massive shards yet.
    hf_cache_path = Path(
        huggingface_hub.snapshot_download(
            repo_id,
            token=hf_token,
            ignore_patterns=["*.safetensors", "*.bin"],
        )
    )

    index_file = hf_cache_path / "model.safetensors.index.json"
    if not index_file.exists():
        # Single-file safetensors repo
        hf_cache_path = Path(
            huggingface_hub.snapshot_download(
                repo_id,
                token=hf_token,
                allow_patterns=["model.safetensors"],
            )
        )
        _, header = _read_safetensors_header(hf_cache_path / "model.safetensors")
        index = {k: "model.safetensors" for k in header.keys() if k != "__metadata__"}
    else:
        with open(index_file, "r", encoding="utf-8") as fp:
            index = json.load(fp)["weight_map"]

    # Standard AirLLM layer names (matches AirLLMBaseModel.set_layer_names_dict)
    n_layers = len({int(k.split(".")[2]) for k in index.keys() if "model.layers." in k})
    layers = (
        ["model.embed_tokens."]
        + [f"model.layers.{i}." for i in range(n_layers)]
        + ["model.norm.", "lm_head."]
    )
    layers = [l for l in layers if any(k.startswith(l) for k in index.keys())]
    owned = {layer_owner(k, layers) for k in index}
    layers = [l for l in layers if l in owned]

    # Map each layer -> {shard_filename: [tensor_keys]}
    layer_shards: dict[str, dict[str, list[str]]] = {}
    shard_ref_count: dict[str, int] = defaultdict(int)

    persister = ModelPersister.get_model_persister()
    pending_layers: list[str] = []

    for layer in layers:
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k, shard_name in index.items():
            if layer_owner(k, layers) == layer:
                by_shard[shard_name].append(k)
        layer_shards[layer] = by_shard
        if not persister.model_persist_exist(layer, saving_path):
            pending_layers.append(layer)
            for shard_name in by_shard:
                shard_ref_count[shard_name] += 1

    if not pending_layers:
        print(f"All {len(layers)} layer shards already present in {saving_path}")
        return hf_cache_path, saving_path

    # Sort pending layers by their highest shard number so raw shards finish in order and delete early.
    def _max_shard_num(layer: str) -> int:
        nums = []
        for s in layer_shards[layer]:
            parts = s.split("-")
            if len(parts) > 1 and parts[1].isdigit():
                nums.append(int(parts[1]))
        return max(nums) if nums else 0

    pending_layers.sort(key=_max_shard_num)
    print(f"Splitting {len(pending_layers)}/{len(layers)} pending layers into {saving_path} ...")

    for layer in tqdm(pending_layers, desc="Splitting layers"):
        by_shard = layer_shards[layer]
        layer_state_dict = {}

        for shard_name, keys in sorted(by_shard.items()):
            local_shard = hf_cache_path / shard_name
            if not local_shard.exists():
                print(f"\nDownloading {shard_name} ...")
                huggingface_hub.snapshot_download(
                    repo_id,
                    allow_patterns=[shard_name],
                    token=hf_token,
                )
            layer_state_dict.update(_read_tensors_from_shard(local_shard, keys))

        if compression:
            layer_state_dict = compress_layer_state_dict(layer_state_dict, compression)

        persister.persist_model(layer_state_dict, layer, saving_path)

        del layer_state_dict
        clean_memory()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for shard_name in by_shard:
            shard_ref_count[shard_name] -= 1
            if delete_original and shard_ref_count[shard_name] == 0:
                local_shard = hf_cache_path / shard_name
                reclaimed = _delete_shard_and_blob(local_shard)
                if reclaimed:
                    print(f"Deleted raw shard {shard_name} (reclaimed {reclaimed / (1024 ** 3):.2f} GB)")

    return hf_cache_path, saving_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a model for AirLLM on M:\\")
    parser.add_argument(
        "--model",
        default="deepseek-r1-32b",
        help=f"Preset ({', '.join(MODEL_PRESETS)}) or Hugging Face repo ID",
    )
    parser.add_argument(
        "--compression",
        choices=["4bit", "8bit", "none"],
        default="4bit",
        help="AirLLM on-disk layer compression (default: 4bit)",
    )
    parser.add_argument(
        "--keep-original",
        action="store_true",
        help="Keep raw Hugging Face weight shards instead of deleting each after splitting",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face token for gated repos",
    )
    args = parser.parse_args()

    configure_environment()

    import torch

    repo_id, shard_dir = resolve_model(args.model)
    compression = None if args.compression == "none" else args.compression
    delete_original = not args.keep_original

    print(f"Model:           {repo_id}")
    print(f"Shard path:      {shard_dir}")
    print(f"Compression:     {compression or 'none'}")
    print(f"Delete original: {delete_original}")
    print(f"CUDA available:  {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    start = time.time()
    _, saving_path = stream_split_model(
        repo_id=repo_id,
        shard_dir=shard_dir,
        compression=compression,
        delete_original=delete_original,
        hf_token=args.hf_token,
    )
    elapsed = time.time() - start

    print(f"\nReady in {elapsed:.1f}s")
    print(f"Split shards dir: {saving_path} ({dir_size_gb(saving_path):.2f} GB)")
    free_gb = shutil.disk_usage(shard_dir).free / (1024 ** 3)
    print(f"Drive free space: {free_gb:.1f} GB")


if __name__ == "__main__":
    main()
