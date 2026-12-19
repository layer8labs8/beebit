# Local release check: everything that does not need Kaggle. Run before a commit that touches the
# engine and before every release. Nothing is downloaded; models come from -Models.
#
#   powershell -ExecutionPolicy Bypass -File scripts\check_local.ps1            # full (~25 min)
#   powershell -ExecutionPolicy Bypass -File scripts\check_local.ps1 -Quick     # unit + e2e (~3 min)
#
# 1. Release build.
# 2. All tests, with model-dependent tests required (a missing model fails instead of skipping).
# 3. Real-model regression: perplexity and a greedy answer of every GGUF in -Models must match the
#    snapshot in .beebit_regress\snapshot.txt (the first run records it). When a change is meant to
#    change output, check the differences, then record again:
#      $env:BEEBIT_REGRESS_UPDATE = "1"; cargo test --release --test regress_models -- --ignored --nocapture
#
# Kaggle is still needed for speed numbers and for models that do not fit this machine.

param(
    [string]$Models = "D:\models",
    [switch]$Quick
)

# Cargo writes progress to stderr; with "Stop", Windows PowerShell 5.1 can treat that as an error.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path $Models)) {
    Write-Host "Model folder not found: $Models (pass -Models <folder>)" -ForegroundColor Red
    exit 1
}
$env:BEEBIT_MODELS_DIR = $Models
$env:BEEBIT_REGRESS_MODELS = $Models
$env:BEEBIT_REQUIRE_MODELS = "1"
Remove-Item Env:BEEBIT_REGRESS_UPDATE -ErrorAction SilentlyContinue
Remove-Item Env:BEEBIT_BASELINE_EXE -ErrorAction SilentlyContinue

$results = @()
function Invoke-Step([string]$name, [string[]]$cargoArgs) {
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
    $t = [Diagnostics.Stopwatch]::StartNew()
    & cargo @cargoArgs
    $ok = ($LASTEXITCODE -eq 0)
    $script:results += [pscustomobject]@{ Step = $name; Result = $(if ($ok) { "PASS" } else { "FAIL" }); Minutes = [math]::Round($t.Elapsed.TotalMinutes, 1) }
    return $ok
}

$ok = Invoke-Step "Release build" @("build", "--release")
if ($ok) { $ok = Invoke-Step "All tests (models required)" @("test", "--release") }
if ($ok -and -not $Quick) {
    $ok = Invoke-Step "Real-model regression" @("test", "--release", "--test", "regress_models", "--", "--ignored", "--nocapture")
}

Write-Host ""
$results | Format-Table -AutoSize | Out-String | Write-Host
if ($ok) {
    Write-Host "LOCAL CHECK PASSED" -ForegroundColor Green
    exit 0
}
Write-Host "LOCAL CHECK FAILED" -ForegroundColor Red
exit 1
