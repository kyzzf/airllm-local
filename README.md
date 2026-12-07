# airllm-local

Local layer-streaming LLM runner built on [lyogavin/airllm](https://github.com/lyogavin/airllm) for RTX 3080 (10 GB VRAM), with all Hugging Face caches, temp files, and 4-bit split shards stored under gitignored `models/` and `cache/` on `M:\`.

## Commands

List presets and installed shards:

```powershell
.\run.ps1 --list
```

Download and split a model into 4-bit shards (deleting raw shards as it goes):

```powershell
.\.venv\Scripts\python.exe setup_model.py --model deepseek-r1-32b --compression 4bit
.\.venv\Scripts\python.exe setup_model.py --model deepseek-r1-70b --compression 4bit
```

Run a one-shot prompt or interactive chat:

```powershell
.\run.ps1 --model deepseek-r1-32b --prompt "Explain AirLLM layer streaming in two sentences." --max-new-tokens 64
.\run.ps1 --model deepseek-r1-32b --chat
```

Pass `--low-vram` to force per-layer `gc.collect()` + `torch.cuda.empty_cache()` if other apps are using VRAM. Pass `--profile` for AirLLM timing breakdowns.
