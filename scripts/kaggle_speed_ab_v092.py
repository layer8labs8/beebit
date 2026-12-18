#!/usr/bin/env python3
"""
BeeBit speed A/B on one Kaggle machine: v0.9.1 against later commits, same hardware, same run.

Different Kaggle runs land on different hosts, so numbers from two reports can differ by 5-10%
for no code reason. This script builds every version side by side and interleaves them
(A B C D E, then E D C B A) so host noise hits all versions equally.

Source: a Kaggle dataset holding one folder per version, `src_<label>/` (git archive of that
commit). Measures, f16 KV (the default in every version):
  - `bench` pp512 / tg128
  - decode tok/s after a ~1800-token prompt (`run -f ... -c 4096`), where attention reads the
    whole KV cache.
Writes /kaggle/working/beebit_speed_ab.md and .json.
"""

import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import time
import urllib.request
import zipfile

IN_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path("/kaggle/working") if IN_KAGGLE else pathlib.Path.cwd() / "bench_results"
OUTDIR.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path("/tmp/beebit_ab")
TMP.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("BEEBIT_THREADS", str(os.cpu_count() or 4)))
REPS = 3
PASSES = 2  # each pass = forward + reverse order

# Oldest first. Labels must match the dataset folders src_<label>.
VERSIONS = ["v091", "56c4d10", "290c58c", "ba7fd9a", "head"]
NOTES = {
    "v091": "v0.9.1 release",
    "56c4d10": "embeddings API (before LM-head fix)",
    "290c58c": "special tokens scored exactly in fast LM head",
    "ba7fd9a": "first-run fixes (before context / q8 KV)",
    "head": "v0.9.2 candidate (context picker, KvCache refactor, q8 KV)",
}

MODELS = [
    {"name": "Qwen3-0.6B-Q4_0", "file": "Qwen3-0.6B-Q4_0.gguf",
     "url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf"},
    {"name": "Llama-3.2-1B-Q4_K_M", "file": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"},
    {"name": "DeepSeek-R1-Distill-1.5B-Q4_K_M", "file": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"},
    {"name": "BitNet-b1.58-2B-4T-i2_s", "file": None, "pull": "bitnet-2b"},
]

RESULTS = {"threads": THREADS, "hardware": {}, "versions": VERSIONS, "notes": NOTES, "models": {}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, cwd=None, env=None, timeout=3600, check=False):
    p = subprocess.run(cmd, cwd=cwd, env=env, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"failed (rc={p.returncode}): {cmd}\n{p.stdout[-3000:]}")
    return p


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log(f"download {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)
    return dest


def hardware():
    info = pathlib.Path("/proc/cpuinfo").read_text(errors="replace")
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "unknown")
    RESULTS["hardware"] = {"cpu": model, "vcpus": os.cpu_count()}
    log(f"CPU {model} | vCPUs {os.cpu_count()}")


def cargo_env():
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        log("installing Rust stable")
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=600, check=True)
    return env


def find_sources():
    found = {}
    for cargo in pathlib.Path("/kaggle/input").rglob("Cargo.toml"):
        for part in cargo.parts:
            if part.startswith("src_") and cargo.parent.name == part:
                found[part[4:]] = cargo.parent
    missing = [v for v in VERSIONS if v not in found]
    if missing:
        raise FileNotFoundError(f"missing source folders: {missing} (found {sorted(found)})")
    return found


def build(label, src_ro, env):
    src = TMP / f"src_{label}"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(src_ro, src)
    for bad in [src / "rust-toolchain.toml", src / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    t = time.time()
    run("cargo build --release --bin beebit", cwd=src, env=env, timeout=1800, check=True)
    bin_ = src / "target" / "release" / "beebit"
    log(f"built {label} in {time.time() - t:.0f}s ({bin_.stat().st_size // 1024} KiB)")
    return bin_


def bench(bin_, model):
    p = run([str(bin_), "bench", str(model), "-p", "512", "-n", "128", "-t", str(THREADS), "-r", str(REPS),
             "--gpu-layers", "0"], timeout=3600)
    out = {}
    for line in p.stdout.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    if not out:
        log(p.stdout[-1500:])
    return out


def deep_decode(bin_, model, prompt):
    p = run([str(bin_), "run", str(model), "-f", str(prompt), "-n", "128", "-c", "4096", "--temp", "0",
             "-t", str(THREADS), "--gpu-layers", "0"], timeout=3600)
    m = re.search(r"decode: \d+ tok in [0-9.]+ ms \([0-9.]+ ms/tok, ([0-9.]+) tok/s\)", p.stdout)
    pre = re.search(r"prefill: (\d+) tok \(\d+ new\) in ([0-9.]+) ms", p.stdout)
    if not m:
        log(p.stdout[-1500:])
    return {"decode": float(m.group(1)) if m else None,
            "prefill": round(int(pre.group(1)) / (float(pre.group(2)) / 1000), 2) if pre else None}


def pct(a, b):
    return f"{(a / b - 1) * 100:+.1f}%" if a and b else "—"


def report():
    hw = RESULTS["hardware"]
    lines = [
        "# BeeBit speed A/B — v0.9.1 vs later commits, same Kaggle machine",
        "",
        f"`{hw.get('cpu')}`, {hw.get('vcpus')} vCPUs, `-t {THREADS}`, f16 KV. "
        f"Order per pass: forward then reverse over all versions; {PASSES} passes; `bench -r {REPS}`. "
        "Median over runs. Change is against v0.9.1.",
        "",
        "Versions: " + "; ".join(f"`{v}` = {NOTES[v]}" for v in VERSIONS),
        "",
    ]
    for name, r in RESULTS["models"].items():
        lines += [f"## {name}", "", "| metric | " + " | ".join(VERSIONS) + " |",
                  "|---|" + "---|" * len(VERSIONS)]
        for metric in ["pp512", "tg128", "deep_prefill", "deep_decode"]:
            meds = {v: r[v]["median"].get(metric) for v in VERSIONS}
            base = meds["v091"]
            cells = []
            for v in VERSIONS:
                x = meds[v]
                cells.append("—" if x is None else (f"{x:.2f}" if v == "v091" else f"{x:.2f} ({pct(x, base)})"))
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUTDIR / "beebit_speed_ab.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTDIR / "beebit_speed_ab.json").write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")


def main():
    t0 = time.time()
    hardware()
    env = cargo_env()
    log(run("rustc --version", env=env).stdout.strip())
    sources = find_sources()
    bins = {v: build(v, sources[v], env) for v in VERSIONS}

    models_dir = TMP / "models"
    models_dir.mkdir(exist_ok=True)
    wt_zip = download("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
                      TMP / "wikitext-2-raw-v1.zip")
    with zipfile.ZipFile(wt_zip) as zf:
        zf.extractall(TMP / "wt2")
    wiki = next((TMP / "wt2").rglob("wiki.test.raw"))
    prompt = TMP / "long_prompt.txt"
    prompt.write_text(wiki.read_text(encoding="utf-8")[20000:27500] + "\n\nSummarize the text above in one paragraph.\n",
                      encoding="utf-8")

    for m in MODELS:
        name = m["name"]
        if m.get("pull"):
            run([str(bins["head"]), "pull", m["pull"], "--dir", str(models_dir)], timeout=1800, check=True)
            path = next(p for p in models_dir.glob("*.gguf") if "bitnet" in p.name.lower())
        else:
            path = download(m["url"], models_dir / m["file"])
        log(f"=== {name}")
        runs = {v: [] for v in VERSIONS}
        order = []
        for _ in range(PASSES):
            order += VERSIONS + VERSIONS[::-1]
        for v in order:
            b = bench(bins[v], path)
            d = deep_decode(bins[v], path, prompt)
            row = {"pp512": b.get("pp512"), "tg128": b.get("tg128"),
                   "deep_prefill": d["prefill"], "deep_decode": d["decode"]}
            runs[v].append(row)
            log(f"  {v:8s} pp512 {row['pp512']} | tg128 {row['tg128']} | deep prefill {row['deep_prefill']} "
                f"| deep decode {row['deep_decode']}")
        r = RESULTS["models"][name] = {}
        for v in VERSIONS:
            med = {}
            for metric in ["pp512", "tg128", "deep_prefill", "deep_decode"]:
                xs = [x[metric] for x in runs[v] if x[metric]]
                med[metric] = round(statistics.median(xs), 2) if xs else None
            r[v] = {"runs": runs[v], "median": med}
        base = r["v091"]["median"]
        log(f"  median vs v091: " + " | ".join(
            f"{v}: pp {pct(r[v]['median']['pp512'], base['pp512'])} tg {pct(r[v]['median']['tg128'], base['tg128'])} "
            f"deep {pct(r[v]['median']['deep_decode'], base['deep_decode'])}" for v in VERSIONS[1:]))
        report()
    RESULTS["minutes"] = round((time.time() - t0) / 60, 1)
    report()
    log(f"done in {RESULTS['minutes']} min")
    print((OUTDIR / "beebit_speed_ab.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
