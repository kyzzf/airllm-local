param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ArgsList
)

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $RepoDir ".venv\Scripts\python.exe"

$env:HF_HOME = Join-Path $RepoDir "models\hf_cache"
$env:HF_HUB_CACHE = Join-Path $RepoDir "models\hf_cache\hub"
$env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
$env:HF_XET_CACHE = Join-Path $RepoDir "models\hf_cache\xet"
$env:HF_XET_HIGH_PERFORMANCE = "1"
$env:TMP = Join-Path $RepoDir "cache\tmp"
$env:TEMP = $env:TMP

if (-not $ArgsList -or $ArgsList.Count -eq 0) {
    & $Python (Join-Path $RepoDir "run_airllm.py") --list
} else {
    & $Python (Join-Path $RepoDir "run_airllm.py") @ArgsList
}
