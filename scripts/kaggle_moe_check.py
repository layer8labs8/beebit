#!/usr/bin/env python3
"""
BeeBit mixture-of-experts check on Kaggle (Linux CPU, 4 vCPU, ~32 GB RAM).

Source comes from the private `beebit-src` dataset (Kaggle unpacks the archive), or from a
local checkout (`python3 scripts/kaggle_moe_check.py`).

1. Build `beebit`, run the whole Rust test suite (includes tests/moe_tests.rs).
2. For each MoE model, against a prebuilt llama.cpp CPU release:
   - WikiText-2 perplexity, 20 x 512, both engines (quality gate).
   - Speed, ABBA order (llama -> beebit -> beebit -> llama): pp512 / tg128.
   - Peak RSS of `beebit bench` and `llama-bench`.
   - One greedy chat answer from BeeBit (sanity check that the text is coherent).
"""

import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import tarfile
import threading
import time
import urllib.request
import zipfile

IN_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path("/kaggle/working") if IN_KAGGLE else pathlib.Path.cwd() / "bench_results"
OUTDIR.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path("/tmp/beebit_moe_check")
TMP.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("BEEBIT_THREADS", str(os.cpu_count() or 4)))
REPS = int(os.environ.get("BEEBIT_BENCH_REPS", "2"))
PPL_CHUNKS = int(os.environ.get("BEEBIT_PPL_CHUNKS", "20"))

MODELS = [
    {"name": "Qwen1.5-MoE-A2.7B-Chat-Q4_K_M", "file": "Qwen1.5-MoE-A2.7B-Chat.Q4_K_M.gguf",
     "url": "https://huggingface.co/RichardErkhov/Qwen_-_Qwen1.5-MoE-A2.7B-Chat-gguf/resolve/main/Qwen1.5-MoE-A2.7B-Chat.Q4_K_M.gguf",
     "note": "qwen2moe: 60 experts, top-4, shared expert with sigmoid gate, QKV bias"},
    {"name": "Qwen3-30B-A3B-Q4_K_M", "file": "Qwen3-30B-A3B-Q4_K_M.gguf",
     "url": "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
     "note": "qwen3moe: 128 experts, top-8, renormalized weights"},
]

RESULTS = {"threads": THREADS, "hardware": {}, "versions": {}, "tests": {}, "models": {}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, cwd=None, env=None, timeout=3600, check=False, peak=None):
    """Runs a command; with `peak` (a dict) also samples the process tree's peak RSS in MB."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    stop = threading.Event()
    if peak is not None:
        peak["mb"] = 0.0

        def sample():
            while not stop.is_set():
                peak["mb"] = max(peak["mb"], tree_rss_mb(p.pid))
                stop.wait(0.5)

        threading.Thread(target=sample, daemon=True).start()
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
        out += "\n[timeout]"
    stop.set()
    if check and p.returncode != 0:
        raise RuntimeError(f"failed (rc={p.returncode}): {cmd}\n{out[-3000:]}")
    return subprocess.CompletedProcess(cmd, p.returncode, out, None)


def tree_rss_mb(root):
    pids = {root}
    try:
        for e in os.listdir("/proc"):
            if e.isdigit():
                try:
                    st = pathlib.Path(f"/proc/{e}/stat").read_text()
                    if int(st.rsplit(")", 1)[1].split()[1]) in pids:
                        pids.add(int(e))
                except Exception:
                    pass
        kb = 0
        for pid in pids:
            try:
                for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        kb += int(line.split()[1])
            except Exception:
                pass
        return kb / 1024.0
    except Exception:
        return 0.0


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log(f"download {url}")
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "beebit-check"})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 8 << 20)
    tmp.rename(dest)
    log(f"downloaded {dest.name}: {dest.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    return dest


def hardware():
    info = pathlib.Path("/proc/cpuinfo").read_text(errors="replace") if pathlib.Path("/proc/cpuinfo").exists() else ""
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "unknown")
    flags = next((l.split(":", 1)[1].split() for l in info.splitlines() if l.startswith("flags")), [])
    mem = pathlib.Path("/proc/meminfo").read_text() if pathlib.Path("/proc/meminfo").exists() else ""
    total = next((int(l.split()[1]) // 1024 for l in mem.splitlines() if l.startswith("MemTotal")), 0)
    disk = shutil.disk_usage(str(TMP))
    RESULTS["hardware"] = {"cpu": model, "vcpus": os.cpu_count(), "avx2": "avx2" in flags,
                           "avx512": "avx512f" in flags, "ram_mb": total, "disk_free_gb": round(disk.free / 1e9, 1)}
    log(f"hardware: {RESULTS['hardware']}")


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
        cargos = [p for p in pathlib.Path("/kaggle/input").rglob("Cargo.toml") if "crates" not in p.parts]
        if not cargos:
            raise FileNotFoundError("BeeBit source not found under /kaggle/input")
        shutil.copytree(cargos[0].parent, src)
    for bad in [src / "rust-toolchain.toml", src / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    log(f"source: {src} ({sum(1 for _ in src.rglob('*.rs'))} .rs files)")
    return src


def cargo_env():
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        log("installing Rust stable")
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=600, check=True)
    return env


def llama_cpp():
    tools = TMP / "llama_cpp"
    tools.mkdir(exist_ok=True)
    tag, url, name = None, None, None
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                                 headers={"User-Agent": "beebit-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        for rel in json.loads(r.read().decode("utf-8")):
            a = next((a for a in rel.get("assets", [])
                      if "ubuntu-x64" in a["name"].lower() and a["name"].endswith(".tar.gz")), None)
            if a:
                tag, url, name = rel["tag_name"], a["browser_download_url"], a["name"]
                break
    arc = download(url, tools / name)
    with tarfile.open(arc, "r:gz") as tf:
        tf.extractall(tools)
    bins = {}
    for b in ["llama-bench", "llama-perplexity"]:
        bins[b] = next(tools.rglob(b))
        os.chmod(bins[b], 0o755)
    RESULTS["versions"]["llama.cpp"] = tag
    log(f"llama.cpp {tag}")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bins['llama-bench'].parent}:{env.get('LD_LIBRARY_PATH', '')}"
    return bins, env


def test_summary(out):
    passed = sum(int(m) for m in re.findall(r"test result: \w+\. (\d+) passed", out))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", out))
    fails = re.findall(r"^---- (\S+) .*stdout ----", out, re.M)
    return {"passed": passed, "failed": failed, "failing": fails}


def ppl_llama(bins, lenv, model, text):
    t0 = time.time()
    p = run([str(bins["llama-perplexity"]), "-m", str(model), "-f", str(text), "-c", "512",
             "--chunks", str(PPL_CHUNKS), "-t", str(THREADS), "-ngl", "0"], env=lenv, timeout=7200)
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
    if not m:
        log(p.stdout[-2000:])
        return None
    return {"ppl": float(m.group(1)), "se": float(m.group(2)), "secs": round(time.time() - t0, 1)}


def ppl_beebit(bin_, model, text):
    t0 = time.time()
    p = run([str(bin_), "ppl", "-m", str(model), "-f", str(text), "-c", "512", "--chunks", str(PPL_CHUNKS),
             "-t", str(THREADS), "--gpu-layers", "0"], timeout=14400)
    m = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
    if not m:
        log(p.stdout[-3000:])
        return None
    return {"ppl": float(m.group(1)), "se": float(m.group(2)), "secs": round(time.time() - t0, 1)}


def bench_beebit(bin_, model):
    peak = {}
    p = run([str(bin_), "bench", "-m", str(model), "-p", "512", "-n", "128", "-t", str(THREADS),
             "-r", str(REPS), "--gpu-layers", "0"], timeout=7200, peak=peak)
    out = {"rss_mb": round(peak["mb"])}
    for line in p.stdout.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    load = re.search(r"\|\s*beebit\s*\|[^|]*\|[^|]*\|[^|]*\|\s*([0-9.]+)\s*\|", p.stdout)
    out["load_s"] = round(float(load.group(1)) / 1000, 1) if load else None
    if "pp512" not in out:
        log(p.stdout[-3000:])
    return out


def bench_llama(bins, lenv, model):
    peak = {}
    p = run([str(bins["llama-bench"]), "-m", str(model), "-p", "512", "-n", "128", "-t", str(THREADS),
             "-ngl", "0", "-r", str(REPS), "-o", "json"], env=lenv, timeout=7200, peak=peak)
    out = {"rss_mb": round(peak["mb"])}
    raw = p.stdout
    i = raw.find("[")
    try:
        for r in json.loads(raw[i:raw.rfind("]") + 1]):
            n_p, n_g = int(r.get("n_prompt", 0)), int(r.get("n_gen", 0))
            key = f"pp{n_p}" if n_g == 0 else f"tg{n_g}"
            out[key] = float(r.get("avg_ts", 0.0))
    except Exception:
        log(raw[-2000:])
    return out


def chat_sample(bin_, model):
    p = run([str(bin_), "run", "-m", str(model), "--chat", "-p",
             "Explain in two sentences why the sky is blue.", "-n", "96", "--temp", "0",
             "-t", str(THREADS), "--gpu-layers", "0"], timeout=3600)
    text = p.stdout.split("[BeeBit Perf]")[0].strip()
    return text[-800:]


def med(xs):
    xs = [x for x in xs if x]
    return round(statistics.median(xs), 2) if xs else None


def main():
    t_start = time.time()
    hardware()
    src = get_source()
    env = cargo_env()
    RESULTS["versions"]["rustc"] = run("rustc --version", env=env).stdout.strip()
    run("cargo build --release --bin beebit", cwd=src, env=env, timeout=1800, check=True)
    bin_ = src / "target" / "release" / "beebit"
    p = run("cargo test --release", cwd=src, env=env, timeout=3600)
    RESULTS["tests"]["simd"] = test_summary(p.stdout)
    log(f"cargo test: {RESULTS['tests']['simd']}")

    bins, lenv = llama_cpp()
    wt_zip = download("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
                      TMP / "wikitext-2-raw-v1.zip")
    with zipfile.ZipFile(wt_zip) as zf:
        zf.extractall(TMP / "wt2")
    wiki = next((TMP / "wt2").rglob("wiki.test.raw"))

    models_dir = TMP / "models"
    models_dir.mkdir(exist_ok=True)
    for m in MODELS:
        name = m["name"]
        r = RESULTS["models"][name] = {"note": m["note"]}
        try:
            path = download(m["url"], models_dir / m["file"])
            log(f"=== {name}")
            r["chat"] = chat_sample(bin_, path)
            log(f"chat sample:\n{r['chat']}")
            r["ppl_llama"] = ppl_llama(bins, lenv, path, wiki)
            log(f"PPL llama.cpp: {r['ppl_llama']}")
            r["ppl_beebit"] = ppl_beebit(bin_, path, wiki)
            log(f"PPL beebit: {r['ppl_beebit']}")
            runs = {"llama": [], "beebit": []}
            for who in ["llama", "beebit", "beebit", "llama"]:
                res = bench_llama(bins, lenv, path) if who == "llama" else bench_beebit(bin_, path)
                runs[who].append(res)
                log(f"bench {who}: {res}")
            for who in runs:
                for k in ["pp512", "tg128", "rss_mb"]:
                    r[f"{k}_{who}"] = med([x.get(k) for x in runs[who]])
            r["load_s_beebit"] = med([x.get("load_s") for x in runs["beebit"]])
        except Exception as e:  # keep going with the next model
            r["error"] = repr(e)[:2000]
            log(f"{name} failed: {e}")
        (OUTDIR / "beebit_moe_check.json").write_text(json.dumps(RESULTS, indent=2))
        if IN_KAGGLE:
            for f in models_dir.glob("*.gguf"):
                f.unlink()

    RESULTS["minutes"] = round((time.time() - t_start) / 60, 1)
    (OUTDIR / "beebit_moe_check.json").write_text(json.dumps(RESULTS, indent=2))
    write_report()


def pct(a, b):
    return f"{(b - a) / a * 100:+.1f}%" if a and b else "n/a"


def write_report():
    hw = RESULTS["hardware"]
    L = ["# BeeBit MoE check (Kaggle)", "",
         f"CPU `{hw.get('cpu')}`, {hw.get('vcpus')} vCPUs, {hw.get('ram_mb')} MB RAM, `-t {THREADS}`, "
         f"{RESULTS['versions'].get('rustc')}, llama.cpp {RESULTS['versions'].get('llama.cpp')}, "
         f"{RESULTS.get('minutes')} min.", "",
         f"cargo test: {RESULTS['tests'].get('simd')}", "",
         "## Perplexity (WikiText-2, 20 x 512, lower is better)", "",
         "| Model | llama.cpp | BeeBit | Delta | Time llama / BeeBit |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, r in RESULTS["models"].items():
        a, b = r.get("ppl_llama") or {}, r.get("ppl_beebit") or {}
        L.append(f"| {name} | {a.get('ppl')} ± {a.get('se')} | {b.get('ppl')} ± {b.get('se')} | "
                 f"{pct(a.get('ppl'), b.get('ppl'))} | {a.get('secs')} s / {b.get('secs')} s |")
    L += ["", f"## Speed (tok/s, median of ABBA llama -> beebit -> beebit -> llama, {REPS} reps each) and peak RSS", "",
          "| Model | pp512 llama.cpp | pp512 BeeBit | tg128 llama.cpp | tg128 BeeBit | RSS llama.cpp | RSS BeeBit | BeeBit load |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, r in RESULTS["models"].items():
        L.append(f"| {name} | {r.get('pp512_llama')} | {r.get('pp512_beebit')} ({pct(r.get('pp512_llama'), r.get('pp512_beebit'))}) "
                 f"| {r.get('tg128_llama')} | {r.get('tg128_beebit')} ({pct(r.get('tg128_llama'), r.get('tg128_beebit'))}) "
                 f"| {r.get('rss_mb_llama')} MB | {r.get('rss_mb_beebit')} MB | {r.get('load_s_beebit')} s |")
    L += ["", "llama.cpp maps the file (RSS counts mapped pages); BeeBit copies weights into its own tiles.", "",
          "## Notes and greedy chat samples", ""]
    for name, r in RESULTS["models"].items():
        L += [f"### {name}", "", r.get("note", ""), ""]
        if r.get("error"):
            L += [f"Error: `{r['error']}`", ""]
        if r.get("chat"):
            L += ["```", r["chat"], "```", ""]
    (OUTDIR / "beebit_moe_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
