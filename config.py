r"""Shared paths and model presets for airllm-local.

All Hugging Face caches, temp files, and split AirLLM shards stay on the project's
drive (M:\) so C:\ is never filled.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
MODELS_DIR = REPO_DIR / "models"
HF_HOME_DIR = MODELS_DIR / "hf_cache"
SHARDS_ROOT = MODELS_DIR / "shards"
TMP_DIR = REPO_DIR / "cache" / "tmp"

MODEL_PRESETS: dict[str, dict[str, str]] = {
    "deepseek-r1-32b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "notes": "32B dense reasoning model (Qwen2.5 arch), ungated, ~18 GB in 4-bit shards",
    },
    "deepseek-r1-70b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        "notes": "70B dense reasoning model (Llama 3.3 arch), ungated, ~40 GB in 4-bit shards",
    },
    "qwen3-32b": {
        "repo_id": "Qwen/Qwen3-32B",
        "notes": "32B dense Qwen3 model, ungated, ~18 GB in 4-bit shards",
    },
    "qwen3-30b-a3b": {
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "notes": "30B MoE (3B active) Qwen3 model, ungated",
    },
}


def configure_environment() -> None:
    """Pin Hugging Face and temp caches inside the project folder on M: drive."""
    for directory in (HF_HOME_DIR, SHARDS_ROOT, TMP_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(HF_HOME_DIR)
    os.environ["HF_HUB_CACHE"] = str(HF_HOME_DIR / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HOME_DIR / "hub")
    os.environ["HF_XET_CACHE"] = str(HF_HOME_DIR / "xet")
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["TMP"] = str(TMP_DIR)
    os.environ["TEMP"] = str(TMP_DIR)


def patch_airllm_windows_cleanup() -> None:
    """Fix upstream airllm.utils.remove_real_and_linked_file on Windows.

    Upstream compares os.path.realpath(Path) != Path (str != Path is always True)
    and then deletes both paths, which raises FileNotFoundError on Windows when
    HF cache stores regular files instead of symlinks.
    """
    import airllm.utils as airllm_utils

    def _safe_remove(to_delete) -> None:
        p = Path(to_delete)
        real = Path(os.path.realpath(str(p)))
        if p.exists() or p.is_symlink():
            p.unlink()
        if real != p and real.exists():
            real.unlink()

    airllm_utils.remove_real_and_linked_file = _safe_remove


def resolve_model(name_or_repo: str) -> tuple[str, Path]:
    """Return (hf_repo_id, shard_saving_dir) for a preset name or raw HF repo ID."""
    if name_or_repo in MODEL_PRESETS:
        repo_id = MODEL_PRESETS[name_or_repo]["repo_id"]
        slug = name_or_repo
    else:
        repo_id = name_or_repo
        slug = repo_id.replace("/", "__").lower()

    shard_dir = SHARDS_ROOT / slug
    shard_dir.mkdir(parents=True, exist_ok=True)
    return repo_id, shard_dir
