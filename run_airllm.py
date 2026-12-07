"""Run local inference or interactive chat with AirLLM on RTX 3080."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from config import MODEL_PRESETS, configure_environment, patch_airllm_windows_cleanup, resolve_model


def list_models() -> None:
    print("Built-in presets:")
    for key, info in MODEL_PRESETS.items():
        _, shard_dir = resolve_model(key)
        installed = [p.name for p in shard_dir.iterdir() if p.is_dir() and p.name.startswith("splitted_model")]
        status = f"installed ({', '.join(installed)})" if installed else "not downloaded"
        print(f"  {key:18s} -> {info['repo_id']} [{status}]")
        print(f"  {'':18s}    {info['notes']}")


def generate_reply(model, messages: list[dict[str, str]], max_new_tokens: int, stream: bool = True) -> tuple[str, int, float]:
    import torch
    from transformers import TextStreamer

    inputs = model.tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    streamer = (
        TextStreamer(model.tokenizer, skip_prompt=True, skip_special_tokens=True)
        if stream
        else None
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        streamer=streamer,
    )
    elapsed = time.perf_counter() - t0

    sequences = output.sequences if hasattr(output, "sequences") else output
    new_tokens = sequences[0][input_ids.shape[1]:]
    reply = model.tokenizer.decode(new_tokens, skip_special_tokens=True)
    return reply, len(new_tokens), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AirLLM local inference on M: drive")
    parser.add_argument("--list", action="store_true", help="List presets and installed shards")
    parser.add_argument(
        "--model",
        default="deepseek-r1-32b",
        help=f"Preset ({', '.join(MODEL_PRESETS)}) or Hugging Face repo ID",
    )
    parser.add_argument("--compression", choices=["4bit", "8bit", "none"], default="4bit")
    parser.add_argument("--prompt", help="Single prompt to run and exit")
    parser.add_argument("--chat", action="store_true", help="Interactive multi-turn chat")
    parser.add_argument("--system", default="You are a concise, accurate assistant.", help="System prompt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Run gc.collect() + empty_cache() after every layer (slower, lower peak VRAM)",
    )
    parser.add_argument("--profile", action="store_true", help="Enable AirLLM layer profiling")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    configure_environment()

    if args.list:
        list_models()
        return

    if not args.prompt and not args.chat:
        parser.error("Provide --prompt '...' or --chat (or --list)")

    import torch
    from airllm import AutoModel

    patch_airllm_windows_cleanup()

    repo_id, shard_dir = resolve_model(args.model)
    compression = None if args.compression == "none" else args.compression

    print(f"Loading {repo_id} (compression={compression}, shards={shard_dir})...")
    model = AutoModel.from_pretrained(
        repo_id,
        compression=compression,
        layer_shards_saving_path=str(shard_dir),
        max_seq_len=args.max_seq_len,
        profiling_mode=args.profile,
        delete_original=True,
        clean_memory_per_layer=args.low_vram,
        hf_token=args.hf_token,
    )

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    def print_stats(n_tokens: int, elapsed: float) -> None:
        sec_per_tok = elapsed / max(n_tokens, 1)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        print(f"\n[{n_tokens} tokens in {elapsed:.1f}s | {sec_per_tok:.2f} s/tok | peak VRAM: {peak_gb:.2f} GB]")

    if args.prompt:
        messages.append({"role": "user", "content": args.prompt})
        _, n_tokens, elapsed = generate_reply(model, messages, args.max_new_tokens, stream=True)
        print_stats(n_tokens, elapsed)
        return

    print("Interactive AirLLM chat (type 'exit' or Ctrl+C to quit).")
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text or user_text.lower() in {"exit", "quit"}:
            break
        messages.append({"role": "user", "content": user_text})
        print("AI> ", end="", flush=True)
        reply, n_tokens, elapsed = generate_reply(model, messages, args.max_new_tokens, stream=True)
        messages.append({"role": "assistant", "content": reply})
        print_stats(n_tokens, elapsed)


if __name__ == "__main__":
    main()
