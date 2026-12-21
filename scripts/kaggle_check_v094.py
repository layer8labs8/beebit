#!/usr/bin/env python3
"""
BeeBit v0.9.4 Kaggle check: "nothing got worse" gate for the quant formats + Gemma 3 / Phi-4-mini
release (the v0.9.2 gate plus the new families and a few low-bit files).

Runs on a Kaggle Linux CPU notebook (source from the private `beebit-src` dataset as
`beebit_src.tar.gz`) or from a local checkout (`python3 scripts/kaggle_check_v094.py`).

1. Build `beebit` and run the whole Rust test suite with SIMD and with `BEEBIT_SCALAR=1`.
2. End-to-end tests (`tests/e2e.rs`: CLI, every HTTP endpoint, MCP, C API, first run on a
   clean machine, determinism) against each model.
3. WikiText-2 perplexity, 20 x 512 (same protocol as the v0.9.1 report), f16 KV vs q8 KV,
   compared with the v0.9.1 numbers. Plus 4 x 2048 (long context, where KV precision matters).
   New models have no v0.9.1 number; their llama.cpp references are in
   bench_results/llama_ppl_reference.tsv (4096 x 4) and come from the beebit-gemma/phi4/iq jobs.
4. Speed, ABBA order (f16 -> q8 -> q8 -> f16): `bench` pp512/tg128, and decode speed deep in
   a long prompt (~1800 tokens of context), where attention reads the whole KV cache.
5. KV cache RAM at 4096 context, f16 vs q8.
"""

import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import tarfile
import time
import urllib.request
import zipfile

IN_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path("/kaggle/working") if IN_KAGGLE else pathlib.Path.cwd() / "bench_results"
OUTDIR.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path("/tmp/beebit_v094_check")
TMP.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("BEEBIT_THREADS", str(os.cpu_count() or 4)))
REPS = int(os.environ.get("BEEBIT_BENCH_REPS", "3"))

# v0.9.1 Kaggle report (bench_results/kaggle_v0.9.1_linux_cpu.md), WikiText-2 20x512, -t 4.
MODELS = [
    {"name": "Qwen3-0.6B-Q4_0", "file": "Qwen3-0.6B-Q4_0.gguf",
     "url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
     "v091_ppl": 25.4947},
    {"name": "Llama-3.2-1B-Q4_K_M", "file": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     "v091_ppl": 16.2172},
    {"name": "DeepSeek-R1-Distill-1.5B-Q4_K_M", "file": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
     "v091_ppl": 44.8417},
    {"name": "BitNet-b1.58-2B-4T-i2_s", "file": None, "pull": "bitnet-2b", "v091_ppl": 16.8362},
    # New in v0.9.4.
    {"name": "Gemma-3-1B-Q4_K_M", "file": None, "pull": "gemma3-1b", "match": "gemma-3", "v091_ppl": None},
    {"name": "Phi-4-mini-Q4_K_M", "file": "Phi-4-mini-instruct-Q4_K_M.gguf",
     "url": "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q4_K_M.gguf",
     "v091_ppl": None},
    {"name": "Qwen3-0.6B-Q3_K_M", "file": "Qwen3-0.6B-Q3_K_M.gguf",
     "url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q3_K_M.gguf",
     "v091_ppl": None},
    {"name": "Qwen3-0.6B-UD-IQ3_XXS", "file": "Qwen3-0.6B-UD-IQ3_XXS.gguf",
     "url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-UD-IQ3_XXS.gguf",
     "v091_ppl": None},
]

RESULTS = {"version": "0.9.4-candidate", "threads": THREADS, "hardware": {}, "tests": {}, "models": {}}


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
    info = pathlib.Path("/proc/cpuinfo").read_text(errors="replace") if pathlib.Path("/proc/cpuinfo").exists() else ""
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "unknown")
    flags = next((l.split(":", 1)[1].split() for l in info.splitlines() if l.startswith("flags")), [])
    mem = pathlib.Path("/proc/meminfo").read_text() if pathlib.Path("/proc/meminfo").exists() else ""
    total = next((int(l.split()[1]) // 1024 for l in mem.splitlines() if l.startswith("MemTotal")), 0)
    RESULTS["hardware"] = {"cpu": model, "vcpus": os.cpu_count(), "avx2": "avx2" in flags, "ram_mb": total}
    log(f"CPU {model} | vCPUs {os.cpu_count()} | AVX2 {'avx2' in flags} | RAM {total} MB")


def get_source():
    if not IN_KAGGLE:
        return pathlib.Path(__file__).resolve().parent.parent
    src = TMP / "src"
    if src.exists():
        shutil.rmtree(src)
    tars = list(pathlib.Path("/kaggle/input").rglob("beebit_src.tar.gz"))
    if tars:
        src.mkdir(parents=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            tf.extractall(src)
    else:
        # Kaggle unpacks uploaded archives: use the folder holding the top-level Cargo.toml.
        cargos = [p for p in pathlib.Path("/kaggle/input").rglob("Cargo.toml") if "crates" not in p.parts]
        if not cargos:
            raise FileNotFoundError("BeeBit source not found under /kaggle/input")
        shutil.copytree(cargos[0].parent, src)
    log(f"source: {src} ({sum(1 for _ in src.rglob('*.rs'))} .rs files)")
    for bad in [src / "rust-toolchain.toml", src / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    return src


def cargo_env():
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        log("installing Rust stable")
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=600, check=True)
    return env


def test_summary(out):
    passed = sum(int(m) for m in re.findall(r"test result: \w+\. (\d+) passed", out))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", out))
    fails = re.findall(r"^---- (\S+) .*stdout ----", out, re.M)
    return {"passed": passed, "failed": failed, "failing": fails}


def ppl(bin_, model, text, kv, ctx, chunks):
    p = run([str(bin_), "ppl", str(model), "-f", str(text), "-c", str(ctx), "--chunks", str(chunks),
             "-t", str(THREADS), "--gpu-layers", "0", "--kv-type", kv], timeout=7200)
    m = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+).*?([0-9.]+) s\)", p.stdout)
    if not m:
        log(p.stdout[-1500:])
        return None
    return {"ppl": float(m.group(1)), "se": float(m.group(2)), "secs": float(m.group(3))}


def bench(bin_, model, kv):
    p = run([str(bin_), "bench", str(model), "-p", "512", "-n", "128", "-t", str(THREADS), "-r", str(REPS),
             "--gpu-layers", "0", "--kv-type", kv], timeout=3600)
    out = {}
    for line in p.stdout.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def deep_decode(bin_, model, prompt, kv):
    """Decode tok/s after a long prompt, plus the KV size reported at load."""
    p = run([str(bin_), "run", str(model), "-f", str(prompt), "-n", "128", "-c", "4096", "--temp", "0",
             "-t", str(THREADS), "--gpu-layers", "0", "--kv-type", kv], timeout=3600)
    m = re.search(r"decode: \d+ tok in [0-9.]+ ms \([0-9.]+ ms/tok, ([0-9.]+) tok/s\)", p.stdout)
    pre = re.search(r"prefill: (\d+) tok", p.stdout)
    kvm = re.search(r"KV=(\w+) ([0-9.]+) MiB", p.stdout)
    text = p.stdout.split("[BeeBit Perf]")[0][-400:]
    return {"decode_tps": float(m.group(1)) if m else None, "prompt_tokens": int(pre.group(1)) if pre else None,
            "kv_mib": float(kvm.group(2)) if kvm else None, "tail": text}


def main():
    t_start = time.time()
    hardware()
    src = get_source()
    env = cargo_env()
    RESULTS["rustc"] = run("rustc --version", env=env).stdout.strip()
    log(RESULTS["rustc"])
    run("cargo build --release --bin beebit", cwd=src, env=env, timeout=1800, check=True)
    bin_ = src / "target" / "release" / "beebit"
    RESULTS["exe_bytes"] = bin_.stat().st_size

    for label, extra in [("simd", {}), ("scalar", {"BEEBIT_SCALAR": "1"})]:
        e = dict(env, **extra)
        e.pop("BEEBIT_TEST_MODEL", None)
        p = run("cargo test --release", cwd=src, env=e, timeout=3600)
        RESULTS["tests"][label] = test_summary(p.stdout)
        log(f"cargo test ({label}): {RESULTS['tests'][label]}")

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
        r = RESULTS["models"][name] = {}
        if m.get("pull"):
            run([str(bin_), "pull", m["pull"], "--dir", str(models_dir)], timeout=1800, check=True)
            key = m.get("match", m["pull"].split("-")[0])
            path = next(p for p in models_dir.glob("*.gguf") if key in p.name.lower())
        else:
            path = download(m["url"], models_dir / m["file"])
        log(f"=== {name}")

        e = dict(env, BEEBIT_TEST_MODEL=str(path))
        p = run("cargo test --release --test e2e -- --test-threads=1", cwd=src, env=e, timeout=3600)
        r["e2e"] = test_summary(p.stdout)
        log(f"e2e: {r['e2e']}")

        for kv in ["f16", "q8"]:
            r[f"ppl512_{kv}"] = ppl(bin_, path, wiki, kv, 512, 20)
            log(f"PPL 20x512 {kv}: {r[f'ppl512_{kv}']} (v0.9.1: {m['v091_ppl']})")
        for kv in ["f16", "q8"]:
            r[f"ppl2048_{kv}"] = ppl(bin_, path, wiki, kv, 2048, 4)
            log(f"PPL 4x2048 {kv}: {r[f'ppl2048_{kv}']}")

        runs = {"f16": [], "q8": []}
        deep = {"f16": [], "q8": []}
        for kv in ["f16", "q8", "q8", "f16"]:
            runs[kv].append(bench(bin_, path, kv))
            deep[kv].append(deep_decode(bin_, path, prompt, kv))
        for kv in ["f16", "q8"]:
            r[f"pp512_{kv}"] = statistics.median([x.get("pp512", 0) for x in runs[kv]])
            r[f"tg128_{kv}"] = statistics.median([x.get("tg128", 0) for x in runs[kv]])
            r[f"deep_tps_{kv}"] = statistics.median([d["decode_tps"] or 0 for d in deep[kv]])
            r[f"kv4096_mib_{kv}"] = deep[kv][0]["kv_mib"]
            r[f"deep_text_{kv}"] = deep[kv][0]["tail"]
        r["deep_prompt_tokens"] = deep["f16"][0]["prompt_tokens"]
        log(f"speed: pp512 {r['pp512_f16']} / {r['pp512_q8']} | tg128 {r['tg128_f16']} / {r['tg128_q8']} | "
            f"deep decode {r['deep_tps_f16']} / {r['deep_tps_q8']} | KV@4096 {r['kv4096_mib_f16']} / {r['kv4096_mib_q8']} MiB")
        (OUTDIR / "beebit_v094_check.json").write_text(json.dumps(RESULTS, indent=2))

    # Model-dependent tests that skip without the files (Gemma 3 tokens vs llama.cpp, batch == decode).
    e = dict(env, BEEBIT_MODELS_DIR=str(models_dir))
    p = run("cargo test --release --test engine_tests -- gemma3", cwd=src, env=e, timeout=3600)
    RESULTS["tests"]["gemma3 tokens"] = test_summary(p.stdout)
    p = run("cargo test --release --test batch_exact_tests -- --ignored", cwd=src, env=e, timeout=4 * 3600)
    RESULTS["tests"]["batch == decode (all models)"] = test_summary(p.stdout)

    RESULTS["minutes"] = round((time.time() - t_start) / 60, 1)
    (OUTDIR / "beebit_v094_check.json").write_text(json.dumps(RESULTS, indent=2))
    write_report()


def pct(a, b):
    return f"{(b - a) / a * 100:+.2f}%" if a and b else "n/a"


def write_report():
    hw = RESULTS["hardware"]
    L = [f"# BeeBit v0.9.4 check (Kaggle)", "",
         f"CPU `{hw.get('cpu')}`, {hw.get('vcpus')} vCPUs, `-t {THREADS}`, {RESULTS.get('rustc')}, "
         f"exe {RESULTS.get('exe_bytes', 0) / 1e6:.2f} MB, {RESULTS.get('minutes')} min.", "",
         "## Tests", "", "| Suite | Passed | Failed |", "| --- | ---: | ---: |"]
    for k, v in RESULTS["tests"].items():
        L.append(f"| cargo test ({k}) | {v['passed']} | {v['failed']} {' '.join(v['failing'])} |")
    for name, r in RESULTS["models"].items():
        e = r.get("e2e", {})
        L.append(f"| e2e {name} | {e.get('passed')} | {e.get('failed')} {' '.join(e.get('failing', []))} |")
    L += ["", "## Perplexity (WikiText-2, lower is better)", "",
          "| Model | v0.9.1 20x512 | f16 20x512 | q8 20x512 | q8 vs f16 | f16 4x2048 | q8 4x2048 | q8 vs f16 |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    base = {m["name"]: m["v091_ppl"] for m in MODELS}
    for name, r in RESULTS["models"].items():
        g = lambda k: (r.get(k) or {}).get("ppl")
        L.append(f"| {name} | {base[name]} | {g('ppl512_f16')} | {g('ppl512_q8')} | {pct(g('ppl512_f16'), g('ppl512_q8'))} "
                 f"| {g('ppl2048_f16')} | {g('ppl2048_q8')} | {pct(g('ppl2048_f16'), g('ppl2048_q8'))} |")
    L += ["", "## Speed (tok/s, median, ABBA f16 -> q8 -> q8 -> f16) and KV RAM", "",
          "| Model | pp512 f16 | pp512 q8 | tg128 f16 | tg128 q8 | deep decode f16 | deep decode q8 | KV@4096 f16 | KV@4096 q8 |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, r in RESULTS["models"].items():
        L.append(f"| {name} | {r.get('pp512_f16')} | {r.get('pp512_q8')} ({pct(r.get('pp512_f16'), r.get('pp512_q8'))}) "
                 f"| {r.get('tg128_f16')} | {r.get('tg128_q8')} ({pct(r.get('tg128_f16'), r.get('tg128_q8'))}) "
                 f"| {r.get('deep_tps_f16')} | {r.get('deep_tps_q8')} ({pct(r.get('deep_tps_f16'), r.get('deep_tps_q8'))}) "
                 f"| {r.get('kv4096_mib_f16')} MiB | {r.get('kv4096_mib_q8')} MiB |")
    L += ["", f"Deep decode = 128 greedy tokens after a ~{next(iter(RESULTS['models'].values()), {}).get('deep_prompt_tokens')}-token prompt."]
    (OUTDIR / "beebit_v094_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
