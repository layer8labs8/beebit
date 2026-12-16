<#
.SYNOPSIS
  Speed + quality comparison of BeeBit against llama.cpp (the engine behind Ollama).

.DESCRIPTION
  For every model it measures, alternating BeeBit and llama.cpp to limit thermal bias:
    - pp512      prompt processing, tokens/s
    - tg128      generation on an empty context, tokens/s
    - tg128@512  generation after a 512-token context, tokens/s
    - PPL        perplexity on a local English text (llama.cpp method, same ctx/chunks)
  Results are printed and written to bench_results/<timestamp>.md.

  Requirements: cargo build --release, llama.cpp binaries in bench_tools/llama/.
  The evaluation text is built once from the offline Rust Book installed with rustup.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\compare.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\compare.ps1 -Models models\Qwen3-0.6B-Q4_0.gguf -Rounds 1 -SkipPpl
#>
param(
    [string[]]$Models = @("models\Qwen3-0.6B-Q4_0.gguf", "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
    [string[]]$Modes = @("turbo-dense", "dense"),
    [int]$Threads = 8,
    [int]$Reps = 3,
    [int]$Rounds = 2,
    [int]$PplCtx = 512,
    [int]$PplChunks = 4,
    [switch]$SkipPpl,
    [string]$Beebit = "target\release\beebit.exe",
    [string]$LlamaDir = "bench_tools\llama"
)

# Not "Stop": in Windows PowerShell 5.1 that turns any stderr line of a native tool into a fatal
# error. Failures this script cares about are raised explicitly with `throw`.
$ErrorActionPreference = "Continue"
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Fmt([double]$x, [int]$digits = 1) { return $x.ToString("F$digits", $inv) }
function Mean([double[]]$xs) { if ($xs.Count -eq 0) { return [double]::NaN }; return ($xs | Measure-Object -Average).Average }

# ---------------------------------------------------------------- inputs
if (-not (Test-Path $Beebit)) { throw "BeeBit binary not found: $Beebit (run: cargo build --release)" }
$llamaBench = Join-Path $LlamaDir "llama-bench.exe"
$llamaPpl = Join-Path $LlamaDir "llama-perplexity.exe"
foreach ($p in $llamaBench, $llamaPpl) { if (-not (Test-Path $p)) { throw "llama.cpp tool not found: $p" } }
foreach ($m in $Models) { if (-not (Test-Path $m)) { throw "model not found: $m" } }

$evalText = "bench_data\eval_rustbook.txt"
if (-not $SkipPpl -and -not (Test-Path $evalText)) {
    $book = Join-Path (& rustc --print sysroot) "share\doc\rust\html\book"
    if (-not (Test-Path $book)) { throw "offline Rust Book not found at $book (needed to build $evalText)" }
    $chapters = "ch00-00-introduction", "ch03-00-common-programming-concepts", "ch04-01-what-is-ownership",
        "ch06-00-enums", "ch08-00-common-collections", "ch09-00-error-handling", "ch10-00-generics",
        "ch13-00-functional-features", "ch15-00-smart-pointers", "ch16-00-concurrency",
        "ch17-00-async-await", "ch18-00-oop", "ch20-00-advanced-features"
    Add-Type -AssemblyName System.Web
    $paras = New-Object System.Collections.Generic.List[string]
    foreach ($ch in $chapters) {
        $f = Join-Path $book "$ch.html"
        if (-not (Test-Path $f)) { continue }
        $doc = [System.IO.File]::ReadAllText($f)
        $mm = [regex]::Match($doc, "<main>(.*?)</main>", "Singleline")
        $body = if ($mm.Success) { $mm.Groups[1].Value } else { $doc }
        foreach ($p in [regex]::Matches($body, "<p>(.*?)</p>", "Singleline")) {
            $t = [System.Web.HttpUtility]::HtmlDecode(($p.Groups[1].Value -replace "<[^>]+>", ""))
            $t = ($t -replace "\s+", " ").Trim()
            if ($t.Length -gt 80) { $paras.Add($t) }
        }
    }
    New-Item -ItemType Directory -Force (Split-Path $evalText) | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $root $evalText), ($paras -join "`n`n"), (New-Object System.Text.UTF8Encoding $false))
    Write-Host "built $evalText ($($paras.Count) paragraphs)"
}

# ---------------------------------------------------------------- runners
function Invoke-LlamaBench([string]$model) {
    $json = & $llamaBench -m $model -t $Threads -p 512 -n 128 -d "0,512" -r $Reps -o json 2>$null
    $rows = ($json -join "`n") | ConvertFrom-Json
    $r = @{}
    foreach ($x in $rows) {
        if ($x.n_prompt -eq 512 -and $x.n_depth -eq 0) { $r["pp512"] = [double]$x.avg_ts }
        if ($x.n_gen -eq 128 -and $x.n_depth -eq 0) { $r["tg128"] = [double]$x.avg_ts }
        if ($x.n_gen -eq 128 -and $x.n_depth -eq 512) { $r["tg128@512"] = [double]$x.avg_ts }
    }
    return $r
}

function Get-BeebitRate([string[]]$lines, [string]$test) {
    foreach ($l in $lines) {
        # Row looks like "| ... | pp512     |   187.79 +- 3.34 |" (the +- sign is not matched on purpose:
        # its encoding differs between consoles).
        $m = [regex]::Match($l, "\|\s*" + [regex]::Escape($test) + "\s*\|\s*([0-9.]+)\s")
        if ($m.Success) { return [double]::Parse($m.Groups[1].Value, $inv) }
    }
    throw "could not find '$test' in BeeBit output:`n$($lines -join "`n")"
}

function Invoke-BeebitBench([string]$model, [string]$mode) {
    $a = & $Beebit bench -m $model -p 512 -n 128 -t $Threads -r $Reps --mode $mode 2>$null
    $b = & $Beebit bench -m $model -p 512 -n 128 -t $Threads -r $Reps --mode $mode --pg 2>$null
    return @{
        "pp512"     = (Get-BeebitRate $a "pp512")
        "tg128"     = (Get-BeebitRate $a "tg128")
        "tg128@512" = (Get-BeebitRate $b "pg512+128")
    }
}

function Invoke-LlamaPpl([string]$model) {
    $out = & $llamaPpl -m $model -f $evalText -c $PplCtx --chunks $PplChunks -t $Threads 2>&1 | ForEach-Object { "$_" }
    $m = [regex]::Match(($out -join "`n"), "Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")
    if (-not $m.Success) { throw "llama-perplexity output not understood" }
    return [double]::Parse($m.Groups[1].Value, $inv)
}

function Invoke-BeebitPpl([string]$model, [string]$mode) {
    $out = & $Beebit ppl -m $model -f $evalText -c $PplCtx --chunks $PplChunks -t $Threads --mode $mode 2>$null
    $m = [regex]::Match(($out -join "`n"), "PPL = ([0-9.]+) \+/- ([0-9.]+)")
    if (-not $m.Success) { throw "beebit ppl output not understood" }
    return [double]::Parse($m.Groups[1].Value, $inv)
}

# ---------------------------------------------------------------- run
$tests = "pp512", "tg128", "tg128@512"
$report = New-Object System.Collections.Generic.List[string]
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$commit = (& git rev-parse --short HEAD 2>$null)
$dirty = if ((& git status --porcelain 2>$null | Measure-Object).Count -gt 0) { " (uncommitted changes)" } else { "" }
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$report.Add("# BeeBit vs llama.cpp - $stamp")
$report.Add("")
$report.Add("- BeeBit commit: ``$commit``$dirty")
$report.Add("- CPU: $cpu, threads: $Threads, reps: $Reps, rounds: $Rounds (llama.cpp and BeeBit alternated)")
$report.Add("- Speed in tokens/s (mean of rounds). PPL: ctx $PplCtx, $PplChunks chunks, ``$evalText``")
$report.Add("")

foreach ($model in $Models) {
    $name = [System.IO.Path]::GetFileNameWithoutExtension($model)
    Write-Host "== $name"
    $acc = @{ "llama.cpp" = @{} }
    foreach ($mode in $Modes) { $acc["beebit $mode"] = @{} }
    foreach ($k in $acc.Keys) { foreach ($t in $tests) { $acc[$k][$t] = New-Object System.Collections.Generic.List[double] } }

    for ($r = 1; $r -le $Rounds; $r++) {
        Write-Host "   round ${r}/${Rounds}: llama.cpp"
        $l = Invoke-LlamaBench $model
        foreach ($t in $tests) { if ($l.ContainsKey($t)) { $acc["llama.cpp"][$t].Add($l[$t]) } }
        foreach ($mode in $Modes) {
            Write-Host "   round ${r}/${Rounds}: beebit $mode"
            $b = Invoke-BeebitBench $model $mode
            foreach ($t in $tests) { $acc["beebit $mode"][$t].Add($b[$t]) }
        }
    }

    $ppl = @{}
    if (-not $SkipPpl) {
        Write-Host "   perplexity: llama.cpp"
        $ppl["llama.cpp"] = Invoke-LlamaPpl $model
        foreach ($mode in $Modes) {
            Write-Host "   perplexity: beebit $mode"
            $ppl["beebit $mode"] = Invoke-BeebitPpl $model $mode
        }
    }

    $base = @{}
    foreach ($t in $tests) { $base[$t] = Mean $acc["llama.cpp"][$t].ToArray() }
    $report.Add("## $name")
    $report.Add("")
    $report.Add("| engine | pp512 | tg128 | tg128@512 | PPL |")
    $report.Add("| --- | ---: | ---: | ---: | ---: |")
    foreach ($k in @("llama.cpp") + ($Modes | ForEach-Object { "beebit $_" })) {
        $cells = foreach ($t in $tests) {
            $v = Mean $acc[$k][$t].ToArray()
            if ($k -eq "llama.cpp") { Fmt $v } else { "{0} ({1}{2}%)" -f (Fmt $v), $(if ($v -ge $base[$t]) { "+" } else { "" }), (Fmt (100.0 * ($v / $base[$t] - 1.0)) 0) }
        }
        $p = if ($ppl.ContainsKey($k)) {
            if ($k -eq "llama.cpp") { Fmt $ppl[$k] 3 } else { "{0} ({1}{2}%)" -f (Fmt $ppl[$k] 3), $(if ($ppl[$k] -ge $ppl["llama.cpp"]) { "+" } else { "" }), (Fmt (100.0 * ($ppl[$k] / $ppl["llama.cpp"] - 1.0)) 1) }
        } else { "-" }
        $report.Add("| $k | $($cells -join ' | ') | $p |")
    }
    $report.Add("")
}

$report.Add("Percentages are relative to llama.cpp. Speed: higher is better. PPL: lower is better.")
$report.Add("Note: BeeBit ``turbo-dense`` picks the next token from ~1000 verified candidates (greedy only);")
$report.Add("``dense`` and llama.cpp compute the full vocabulary every step.")

New-Item -ItemType Directory -Force bench_results | Out-Null
$outFile = "bench_results\$stamp.md"
[System.IO.File]::WriteAllText((Join-Path $root $outFile), ($report -join "`n") + "`n", (New-Object System.Text.UTF8Encoding $false))
Write-Host ""
$report | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "saved: $outFile"
