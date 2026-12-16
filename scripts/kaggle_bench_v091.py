#!/usr/bin/env python3
"""
BeeBit v0.9.1 Reproducible Linux CPU Benchmark & Perplexity Verification Suite.

Designed to run either:
  - Inside a Kaggle Linux x86-64 CPU notebook (auto-extracting /kaggle/input source), or
  - Directly from a local BeeBit checkout (`python3 scripts/kaggle_bench_v091.py`).

What this script measures (transparent, zero-cherry-pick protocol):
  1. Logs exact versions: `beebit --version`, `rustc --version`, `llama.cpp` tag,
     `ollama --version`, CPU model, physical core count vs vCPUs, kernel, RAM.
  2. Builds `beebit` (`--release`) + `libbeebit.so` (`--profile release-dll`) with
     0 warnings, and runs BOTH SIMD and Scalar (`BEEBIT_SCALAR=1`) test suites.
  3. Verifies v0.9.1 HTTP security live on Linux: DNS-rebinding `Host` header -> 403,
     cross-origin `Origin` -> 403, `beebit.localhost` -> 200, UTF-8 streaming (0 U+FFFD).
  4. Fair WikiText-2 Perplexity (`20 chunks x 512 ctx` = 10,240 tokens, identical text &
     identical BOS chunking on both `llama-perplexity` and `beebit ppl`) across 7 dense
     models (0.6B–8B: Qwen3, Llama-3.2, DeepSeek-R1-Distill, Qwen2.5, Llama-3.1) plus
     BitNet b1.58 2B (`I2_S`).
  5. Fair ABBA Speed (`llama -> beebit_td -> beebit_d -> beebit_td -> llama`, `-r 3` per
     block) at BOTH physical core count (`-t 2`) AND all vCPUs (`-t 4`), reporting median
     and mean +/- std so physical-core vs hyperthreading behavior is 100% transparent.
  6. CPU-only HTTP API comparison (`beebit serve` vs `ollama`, same GGUF, `temp=0` and
     `temp=0.8`, ABBA order, median decode tok/s and process tree RSS).
"""

import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

IN_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path("/kaggle/working") if IN_KAGGLE else pathlib.Path.cwd() / "bench_results"
OUTDIR.mkdir(parents=True, exist_ok=True)
TMP_RUN = pathlib.Path("/tmp/beebit_v091_bench")
TMP_RUN.mkdir(parents=True, exist_ok=True)

REPORT_MD = OUTDIR / "beebit_v091_report.md"
REPORT_JSON = OUTDIR / "beebit_v091_results.json"

PPL_CHUNKS = int(os.environ.get("BEEBIT_PPL_CHUNKS", "20"))
PPL_CTX = 512
BENCH_REPS = int(os.environ.get("BEEBIT_BENCH_REPS", "3"))
MODEL_FILTER = {
    x.strip().lower()
    for x in os.environ.get("BEEBIT_MODELS", "").split(",")
    if x.strip()
}
INCLUDE_BITNET = os.environ.get("BEEBIT_INCLUDE_BITNET", "1") == "1"
RUN_SECURITY = os.environ.get("BEEBIT_RUN_SECURITY", "1") == "1"
SKIP_TESTS = os.environ.get("BEEBIT_SKIP_TESTS", "0") == "1"

MODELS = [
    {
        "name": "Qwen3-0.6B-Q4_0",
        "short": "qwen3-0.6b",
        "filename": "Qwen3-0.6B-Q4_0.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
        "pp": 512, "tg": 128, "ollama": True, "ollama_n": 128,
    },
    {
        "name": "Llama-3.2-1B-Q4_K_M",
        "short": "llama3.2-1b",
        "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "pp": 512, "tg": 128, "ollama": True, "ollama_n": 128,
    },
    {
        "name": "DeepSeek-R1-Distill-1.5B-Q4_K_M",
        "short": "deepseek-r1-1.5b",
        "filename": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        "pp": 512, "tg": 128, "ollama": False, "ollama_n": 128,
    },
    {
        "name": "Llama-3.2-3B-Q4_K_M",
        "short": "llama3.2-3b",
        "filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "pp": 512, "tg": 64, "ollama": True, "ollama_n": 96,
    },
    {
        "name": "Qwen3-4B-Q4_K_M",
        "short": "qwen3-4b",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        "pp": 512, "tg": 64, "ollama": True, "ollama_n": 96,
    },
    {
        "name": "Qwen2.5-7B-Q4_K_M",
        "short": "qwen2.5-7b",
        "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "pp": 256, "tg": 64, "ollama": True, "ollama_n": 64,
    },
    {
        "name": "Llama-3.1-8B-Q4_K_M",
        "short": "llama3.1-8b",
        "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "pp": 256, "tg": 64, "ollama": True, "ollama_n": 64,
    },
]

RESULTS = {
    "version": "0.9.1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "ppl_chunks": PPL_CHUNKS,
    "ppl_ctx": PPL_CTX,
    "hardware": {},
    "versions": {},
    "build": {},
    "tests": {},
    "security_checks": {},
    "models": {},
    "bitnet_ppl": {},
    "errors": [],
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, cwd=None, env=None, timeout=3600, check=False, merge_stderr=True):
    shell = isinstance(cmd, str)
    p = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {cmd}\n--- OUTPUT ---\n{p.stdout[-2500:]}"
        )
    return p


def detect_hardware():
    cpuinfo = pathlib.Path("/proc/cpuinfo").read_text(errors="replace")
    model_name = "Unknown"
    flags = set()
    phys_pairs = set()
    cur_phys = None
    cur_core = None
    for line in cpuinfo.splitlines():
        if line.lower().startswith("model name") and model_name == "Unknown":
            model_name = line.split(":", 1)[1].strip()
        elif line.lower().startswith("flags"):
            flags.update(line.split(":", 1)[1].strip().split())
        elif line.lower().startswith("physical id"):
            cur_phys = line.split(":", 1)[1].strip()
        elif line.lower().startswith("core id"):
            cur_core = line.split(":", 1)[1].strip()
        elif not line.strip():
            if cur_phys is not None and cur_core is not None:
                phys_pairs.add((cur_phys, cur_core))
            cur_phys = None
            cur_core = None
    if cur_phys is not None and cur_core is not None:
        phys_pairs.add((cur_phys, cur_core))

    vcpus = os.cpu_count() or 4
    phys_cores = len(phys_pairs) if phys_pairs else max(1, vcpus // 2)
    return {
        "cpu_model": model_name,
        "physical_cores": phys_cores,
        "vcpus": vcpus,
        "has_avx2": "avx2" in flags,
        "has_fma": "fma" in flags,
        "has_f16c": "f16c" in flags,
        "has_avx512_vnni": "avx512_vnni" in flags,
        "uname": run("uname -a").stdout.strip(),
        "free": run("free -h").stdout.strip(),
    }


def proc_tree_rss_mb(root_pid):
    children = {root_pid}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                if ppid in children or pid == root_pid:
                    children.add(pid)
            except Exception:
                pass
        total_kb = 0
        for pid in children:
            try:
                for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        total_kb += int(line.split()[1])
                        break
            except Exception:
                pass
        return total_kb / 1024.0
    except Exception:
        return 0.0


def http_req(url, payload=None, headers=None, timeout=300, method=None):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
            return r.status, dict(r.headers.items()), body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, dict(e.headers.items()), body


def http_json(url, payload=None, timeout=300):
    status, _, body = http_req(url, payload=payload, timeout=timeout)
    if status >= 400:
        raise RuntimeError(f"HTTP {status} from {url}: {body[:400]}")
    return json.loads(body)


def download_file(url, dest_path):
    dest_path = pathlib.Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return dest_path
    t0 = time.time()
    run(["curl", "-fSL", "--retry", "3", "-o", str(dest_path), url], timeout=900, check=True)
    mb = dest_path.stat().st_size / (1024 * 1024)
    log(f"Downloaded {dest_path.name} ({mb:.1f} MiB) in {time.time() - t0:.1f}s")
    return dest_path


def step_build_and_test():
    log("=== 1. Hardware Discovery & BeeBit Build + Unit Tests ===")
    hw = detect_hardware()
    RESULTS["hardware"] = hw
    log(
        f"CPU: {hw['cpu_model']} | physical_cores={hw['physical_cores']} | vCPUs={hw['vcpus']} "
        f"| avx2={hw['has_avx2']} | avx512_vnni={hw['has_avx512_vnni']}"
    )

    src_dir = TMP_RUN / "src"
    if IN_KAGGLE:
        if src_dir.exists():
            shutil.rmtree(src_dir)
        input_root = pathlib.Path("/kaggle/input")
        candidates = list(input_root.rglob("beebit_src.tar.gz"))
        if candidates:
            src_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(candidates[0], "r:gz") as tf:
                tf.extractall(src_dir)
        else:
            cargos = [p for p in input_root.rglob("Cargo.toml") if "crates" not in p.parts]
            if not cargos:
                raise FileNotFoundError("Could not locate BeeBit source under /kaggle/input")
            shutil.copytree(cargos[0].parent, src_dir)
        for bad in [src_dir / "rust-toolchain.toml", src_dir / "kaggle api.txt"]:
            if bad.exists():
                bad.unlink()
    else:
        src_dir = pathlib.Path(__file__).resolve().parent.parent

    env = os.environ.copy()
    cargo_bin = str(pathlib.Path.home() / ".cargo" / "bin")
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        log("Installing Rust stable via rustup...")
        run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=300, check=True,
        )
    rustc_ver = run("rustc --version", env=env, check=True).stdout.strip()
    log(f"Toolchain: {rustc_ver}")

    t0 = time.time()
    p_bin = run("cargo build --release --bin beebit", cwd=src_dir, env=env, timeout=600, check=True)
    bin_s = time.time() - t0
    beebit_bin = src_dir / "target" / "release" / "beebit"
    bin_bytes = beebit_bin.stat().st_size
    bin_warns = sum(1 for l in p_bin.stdout.splitlines() if l.startswith("warning:"))

    if not SKIP_TESTS:
        t1 = time.time()
        p_so = run("cargo build --profile release-dll -p beebit-ffi", cwd=src_dir, env=env, timeout=600, check=True)
        so_s = time.time() - t1
        so_path = src_dir / "target" / "release-dll" / "libbeebit.so"
        so_bytes = so_path.stat().st_size
        so_warns = sum(1 for l in p_so.stdout.splitlines() if l.startswith("warning:"))
    else:
        so_s, so_bytes, so_warns = 0.0, 0, 0
    ver_out = run([str(beebit_bin), "--version"]).stdout.strip()

    RESULTS["versions"]["beebit"] = ver_out
    RESULTS["versions"]["rustc"] = rustc_ver
    RESULTS["build"] = {
        "bin_mib": round(bin_bytes / (1024 * 1024), 3),
        "bin_bytes": bin_bytes,
        "bin_warnings": bin_warns,
        "bin_build_s": round(bin_s, 1),
        "so_mib": round(so_bytes / (1024 * 1024), 3),
        "so_warnings": so_warns,
        "so_build_s": round(so_s, 1),
    }
    log(
        f"Built {ver_out}: beebit={bin_bytes/(1024*1024):.2f} MiB ({bin_warns} warn, {bin_s:.1f}s) | "
        f"libbeebit.so={so_bytes/(1024*1024):.3f} MiB ({so_warns} warn)"
    )

    if not SKIP_TESTS:
        p_simd = run("cargo test --release -- --skip test_opencl_gpu", cwd=src_dir, env=env, timeout=600, check=True)
        simd_sum = [l.strip() for l in p_simd.stdout.splitlines() if "test result:" in l]
        env_sc = env.copy()
        env_sc["BEEBIT_SCALAR"] = "1"
        p_sc = run("cargo test --release -- --skip test_opencl_gpu", cwd=src_dir, env=env_sc, timeout=600, check=True)
        sc_sum = [l.strip() for l in p_sc.stdout.splitlines() if "test result:" in l]
        RESULTS["tests"] = {"simd": simd_sum, "scalar": sc_sum}
        log(f"Tests PASS! SIMD={simd_sum} | Scalar={sc_sum}")
    return beebit_bin, hw["physical_cores"], hw["vcpus"]


def step_install_tools():
    log("=== 2. Installing Prerequisites (llama.cpp, Ollama, WikiText-2) ===")
    if IN_KAGGLE:
        run("apt-get update -qq || sleep 5 && apt-get update -qq || true; apt-get install -y -qq zstd", timeout=300, check=True)
    if not shutil.which("ollama"):
        run("curl -fsSL https://ollama.com/install.sh | sh", timeout=300, check=True)
    ol_ver = run("ollama --version").stdout.strip().splitlines()[-1]
    RESULTS["versions"]["ollama"] = ol_ver
    log(f"Ollama: {ol_ver}")

    ltools = TMP_RUN / "llama_cpp"
    ltools.mkdir(parents=True, exist_ok=True)
    tag = "b13335"
    dl_url = "https://github.com/ggml-org/llama.cpp/releases/download/b13335/llama-b13335-bin-ubuntu-x64.tar.gz"
    dl_name = "llama-b13335-bin-ubuntu-x64.tar.gz"
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
            headers={"User-Agent": "BeeBit-Bench/0.9.1"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            rels = json.loads(r.read().decode("utf-8"))
        for rel in rels:
            asset = next(
                (a for a in rel.get("assets", []) if "ubuntu-x64" in a["name"].lower() and a["name"].endswith(".tar.gz")),
                None,
            )
            if asset:
                tag = rel["tag_name"]
                dl_url = asset["browser_download_url"]
                dl_name = asset["name"]
                break
    except Exception as e:
        log(f"GitHub releases lookup fallback to {tag}: {e}")
    log(f"Downloading llama.cpp {tag}: {dl_name}")
    arc = download_file(dl_url, ltools / dl_name)
    with tarfile.open(arc, "r:gz") as tf:
        tf.extractall(ltools)
    llama_bench = next(ltools.rglob("llama-bench"))
    llama_ppl = next(ltools.rglob("llama-perplexity"))
    os.chmod(llama_bench, 0o755)
    os.chmod(llama_ppl, 0o755)
    RESULTS["versions"]["llama_cpp"] = tag
    log(f"llama.cpp {tag} ready")

    wt_zip = download_file(
        "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
        TMP_RUN / "wikitext-2-raw-v1.zip",
    )
    wt_dir = TMP_RUN / "wikitext2"
    with zipfile.ZipFile(wt_zip, "r") as zf:
        zf.extractall(wt_dir)
    wt_txt = next(wt_dir.rglob("wiki.test.raw"))
    log(f"WikiText-2 ready: {wt_txt.stat().st_size} bytes")
    return tag, llama_bench, llama_ppl, wt_txt


def parse_beebit_bench(stdout):
    out = {}
    for line in stdout.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", line)
        if m:
            out[m.group(1)] = {"mean": float(m.group(2)), "std": float(m.group(3))}
    return out


def run_beebit_bench(beebit_bin, model_path, threads, mode, pp, tg, reps=3):
    cmd = [
        str(beebit_bin), "bench",
        "-m", str(model_path),
        "-p", str(pp), "-n", str(tg),
        "-t", str(threads), "-r", str(reps),
        "--gpu-layers", "0", "--mode", mode,
    ]
    p = run(cmd, timeout=1200)
    return parse_beebit_bench(p.stdout), p.returncode


def run_llama_bench(llama_bin, model_path, threads, pp, tg, reps=3):
    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "-p", str(pp), "-n", str(tg),
        "-t", str(threads), "-ngl", "0",
        "-r", str(reps), "-o", "json",
    ]
    env = os.environ.copy()
    lib_dir = str(pathlib.Path(llama_bin).parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    p = run(cmd, env=env, timeout=1200, merge_stderr=False)
    res = {}
    raw = p.stdout.strip()
    idx = raw.find("[")
    if p.returncode == 0 and idx != -1:
        rows = json.loads(raw[idx:])
        for r in rows:
            n_p = int(r.get("n_prompt", 0))
            n_g = int(r.get("n_gen", 0))
            samples = r.get("samples_ts") or [float(r.get("avg_ts", 0.0))]
            samples = [float(x) for x in samples]
            if n_p > 0 and n_g == 0:
                res[f"pp{n_p}"] = samples
            elif n_g > 0 and n_p == 0:
                res[f"tg{n_g}"] = samples
    return res, p.returncode


def run_abba_speed(beebit_bin, llama_bench, model_path, threads, pp, tg, reps=BENCH_REPS):
    """Fair ABBA order: llama -> beebit(turbo-dense) -> beebit(dense) -> beebit(turbo-dense) -> llama."""
    log(f"ABBA speed start [{model_path.name} | -t {threads} | pp{pp}/tg{tg} | reps={reps}]...")
    l1, _ = run_llama_bench(llama_bench, model_path, threads, pp=pp, tg=tg, reps=reps)
    td1, _ = run_beebit_bench(beebit_bin, model_path, threads, "turbo-dense", pp=pp, tg=tg, reps=reps)
    d1, _ = run_beebit_bench(beebit_bin, model_path, threads, "dense", pp=pp, tg=tg, reps=reps)
    td2, _ = run_beebit_bench(beebit_bin, model_path, threads, "turbo-dense", pp=pp, tg=tg, reps=reps)
    l2, _ = run_llama_bench(llama_bench, model_path, threads, pp=pp, tg=tg, reps=reps)

    pp_k, tg_k = f"pp{pp}", f"tg{tg}"
    out = {"threads": threads, "pp_key": pp_k, "tg_key": tg_k}
    for k in (pp_k, tg_k):
        l_vals = (l1.get(k) or []) + (l2.get(k) or [])
        td_vals = [x[k]["mean"] for x in (td1, td2) if k in x]
        d_vals = [d1[k]["mean"]] if k in d1 else []
        l_med = round(statistics.median(l_vals), 2) if l_vals else None
        l_mean = round(statistics.mean(l_vals), 2) if l_vals else None
        l_std = round(statistics.stdev(l_vals), 2) if len(l_vals) >= 2 else 0.0
        td_med = round(statistics.median(td_vals), 2) if td_vals else None
        td_mean = round(statistics.mean(td_vals), 2) if td_vals else None
        d_med = round(statistics.median(d_vals), 2) if d_vals else None
        delta_td = round((td_med - l_med) / l_med * 100.0, 1) if (l_med and td_med) else None
        delta_d = round((d_med - l_med) / l_med * 100.0, 1) if (l_med and d_med) else None
        out[k] = {
            "llama_median": l_med,
            "llama_mean": l_mean,
            "llama_std": l_std,
            "beebit_td_median": td_med,
            "beebit_td_mean": td_mean,
            "beebit_d_median": d_med,
            "delta_td_pct": delta_td,
            "delta_d_pct": delta_d,
        }
    return out


def run_ppl_pair(beebit_bin, llama_ppl_bin, model_path, wt_txt, threads, chunks=PPL_CHUNKS, ctx=PPL_CTX):
    env = os.environ.copy()
    lib_dir = str(pathlib.Path(llama_ppl_bin).parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    log(f"PPL [{model_path.name}]: starting llama-perplexity ({chunks}x{ctx}, -t {threads})...")
    t0 = time.time()
    p_l = run(
        [
            str(llama_ppl_bin),
            "-m", str(model_path), "-f", str(wt_txt),
            "-c", str(ctx), "--chunks", str(chunks),
            "-t", str(threads), "-ngl", "0",
        ],
        env=env, timeout=3600,
    )
    llama_s = round(time.time() - t0, 1)
    m_l = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p_l.stdout)
    llama_ppl = float(m_l.group(1)) if m_l else None
    llama_se = float(m_l.group(2)) if m_l else None
    log(f"PPL [{model_path.name}]: llama-perplexity done -> {llama_ppl} +/- {llama_se} in {llama_s}s; starting beebit ppl...")

    t1 = time.time()
    p_b = run(
        [
            str(beebit_bin), "ppl",
            "-m", str(model_path), "-f", str(wt_txt),
            "-c", str(ctx), "--chunks", str(chunks),
            "-t", str(threads), "--gpu-layers", "0", "--mode", "turbo-dense",
        ],
        timeout=3600,
    )
    beebit_s = round(time.time() - t1, 1)
    m_b = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p_b.stdout)
    beebit_ppl = float(m_b.group(1)) if m_b else None
    beebit_se = float(m_b.group(2)) if m_b else None

    delta = round((beebit_ppl - llama_ppl) / llama_ppl * 100.0, 2) if (llama_ppl and beebit_ppl) else None
    log(
        f"PPL [{model_path.name} | {chunks}x{ctx}]: llama={llama_ppl} +/- {llama_se} ({llama_s}s) | "
        f"BeeBit={beebit_ppl} +/- {beebit_se} ({beebit_s}s) | delta={delta}%"
    )
    return {
        "chunks": chunks,
        "ctx": ctx,
        "llama_ppl": llama_ppl,
        "llama_se": llama_se,
        "llama_s": llama_s,
        "beebit_ppl": beebit_ppl,
        "beebit_se": beebit_se,
        "beebit_s": beebit_s,
        "delta_pct": delta,
    }


def start_ollama_server():
    ollama_env = os.environ.copy()
    ollama_env["OLLAMA_NUM_GPU"] = "0"
    ollama_env["CUDA_VISIBLE_DEVICES"] = ""
    ollama_env["OLLAMA_HOST"] = "127.0.0.1:11435"
    ollama_env["OLLAMA_KEEP_ALIVE"] = "10m"
    ollama_env["OLLAMA_MODELS"] = str(TMP_RUN / "ollama_models")
    ol_log = open(TMP_RUN / "ollama_v091.log", "w")
    proc = subprocess.Popen(["ollama", "serve"], env=ollama_env, stdout=ol_log, stderr=subprocess.STDOUT)
    for _ in range(40):
        try:
            http_json("http://127.0.0.1:11435/api/tags", timeout=2)
            return proc, ollama_env, ol_log
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("Ollama server failed to start")


def bench_ollama_vs_beebit(beebit_bin, fpath, short, threads, ollama_proc, ollama_env, num_predict, run_security=False):
    prompts = [
        "Explain in clear technical detail how CPU L1, L2, and L3 caches accelerate matrix multiplication:",
        "Describe step by step how TCP three-way handshake and congestion control operate over the internet:",
    ]
    ollama_name = f"bbv091-{short.replace('.', '-')}"
    mf = TMP_RUN / f"Modelfile.{short}"
    mf.write_text(f"FROM {fpath}\nPARAMETER num_gpu 0\nPARAMETER num_ctx 2048\nPARAMETER num_thread {threads}\n")
    run(["ollama", "create", ollama_name, "-f", str(mf)], env=ollama_env, timeout=300, check=True)

    bb_log = open(TMP_RUN / f"beebit_srv_{short}.log", "w")
    bb_proc = subprocess.Popen(
        [
            str(beebit_bin), "serve", "-m", str(fpath),
            "--port", "11434", "--host", "127.0.0.1",
            "--gpu-layers", "0", "-t", str(threads), "-c", "2048",
        ],
        stdout=bb_log, stderr=subprocess.STDOUT,
    )
    for _ in range(80):
        try:
            http_json("http://127.0.0.1:11434/api/tags", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    else:
        bb_proc.terminate()
        raise RuntimeError(f"BeeBit serve failed to start for {short}")

    res = {"threads": threads, "num_predict": num_predict}
    try:
        if run_security:
            s_host, _, _ = http_req("http://127.0.0.1:11434/api/tags", headers={"Host": "evil.attacker.com:11434"})
            s_lh, _, _ = http_req("http://127.0.0.1:11434/api/tags", headers={"Host": "beebit.localhost:11434"})
            s_orig, _, _ = http_req(
                "http://127.0.0.1:11434/api/generate",
                payload={"model": short, "prompt": "hi", "stream": False},
                headers={"Origin": "https://evil.example"},
            )
            s_utf, _, b_utf = http_req(
                "http://127.0.0.1:11434/v1/chat/completions",
                payload={
                    "model": short,
                    "messages": [{"role": "user", "content": "Repeat: 🚀 Azərbaycan 食物"}],
                    "temperature": 0.0, "max_tokens": 24, "stream": True,
                },
                timeout=120,
            )
            RESULTS["security_checks"] = {
                "evil_host_status": s_host,
                "beebit_localhost_status": s_lh,
                "evil_origin_status": s_orig,
                "utf8_stream_status": s_utf,
                "utf8_replacement_chars": b_utf.count("\ufffd"),
            }
            log(f"v0.9.1 Security checks: {RESULTS['security_checks']}")

        # Warmup both servers
        http_json(
            "http://127.0.0.1:11434/api/generate",
            {"model": short, "prompt": "Hello", "raw": True, "stream": False, "options": {"temperature": 0.0, "num_predict": 8}},
            timeout=300,
        )
        http_json(
            "http://127.0.0.1:11435/api/generate",
            {"model": ollama_name, "prompt": "Hello", "raw": True, "stream": False, "options": {"temperature": 0.0, "num_predict": 8, "num_thread": threads, "num_gpu": 0, "num_ctx": 2048}},
            timeout=300,
        )
        res["beebit_rss_mib"] = round(proc_tree_rss_mb(bb_proc.pid), 1)
        res["ollama_rss_mib"] = round(proc_tree_rss_mb(ollama_proc.pid), 1)

        for label, tval in [("t0", 0.0), ("t08", 0.8)]:
            bb_dec, ol_dec = [], []
            for p_idx, prm in enumerate(prompts):
                order = ("beebit", "ollama") if p_idx % 2 == 0 else ("ollama", "beebit")
                for eng in order:
                    if eng == "beebit":
                        t0 = time.perf_counter()
                        r = http_json(
                            "http://127.0.0.1:11434/api/generate",
                            {"model": short, "prompt": prm, "raw": True, "stream": False, "options": {"temperature": tval, "num_predict": num_predict, "seed": 42}},
                            timeout=600,
                        )
                        dt = time.perf_counter() - t0
                        ev = max(int(r.get("eval_count", 0)), 1)
                        ev_ns = int(r.get("eval_duration", 0))
                        bb_dec.append((ev / (ev_ns / 1e9)) if ev_ns > 0 else (ev / max(dt, 1e-6)))
                    else:
                        t0 = time.perf_counter()
                        r = http_json(
                            "http://127.0.0.1:11435/api/generate",
                            {"model": ollama_name, "prompt": prm, "raw": True, "stream": False, "options": {"temperature": tval, "num_predict": num_predict, "seed": 42, "num_thread": threads, "num_gpu": 0, "num_ctx": 2048}},
                            timeout=600,
                        )
                        dt = time.perf_counter() - t0
                        ev = max(int(r.get("eval_count", 0)), 1)
                        ev_ns = int(r.get("eval_duration", 0))
                        ol_dec.append((ev / (ev_ns / 1e9)) if ev_ns > 0 else (ev / max(dt, 1e-6)))
            bm = round(statistics.median(bb_dec), 2)
            om = round(statistics.median(ol_dec), 2)
            res[label] = {
                "beebit_decode": bm,
                "ollama_decode": om,
                "delta_pct": round((bm - om) / max(om, 1e-6) * 100.0, 1),
            }
            log(f"Ollama vs BeeBit [{short} | {label} | -t {threads}]: BeeBit={bm} vs Ollama={om} ({res[label]['delta_pct']:+.1f}%) | RSS {res['beebit_rss_mib']} vs {res['ollama_rss_mib']} MiB")
    finally:
        bb_proc.terminate()
        try:
            bb_proc.wait(timeout=10)
        except Exception:
            bb_proc.kill()
        bb_log.close()
        run(["ollama", "rm", ollama_name], env=ollama_env, timeout=60)
        time.sleep(1)
    return res


def write_reports():
    REPORT_JSON.write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
    hw = RESULTS["hardware"]
    ver = RESULTS["versions"]
    bld = RESULTS["build"]
    sec = RESULTS["security_checks"]

    lines = [
        "# BeeBit v0.9.1 — Fair Linux CPU Benchmark & >=20-Chunk Perplexity Report",
        "",
        f"- **Date (UTC):** `{RESULTS['timestamp_utc']}`",
        f"- **Hardware:** `{hw.get('cpu_model', '?')}` (`{hw.get('physical_cores', '?')}` physical cores / `{hw.get('vcpus', '?')}` vCPUs, AVX2={hw.get('has_avx2')}, AVX-512 VNNI={hw.get('has_avx512_vnni')})",
        f"- **Versions:** `{ver.get('beebit', '?')}` | `{ver.get('rustc', '?')}` | `llama.cpp {ver.get('llama_cpp', '?')}` | `{ver.get('ollama', '?')}`",
        f"- **Build:** `beebit` = `{bld.get('bin_mib')} MiB` (`{bld.get('bin_warnings')} warnings`), `libbeebit.so` = `{bld.get('so_mib')} MiB` (`{bld.get('so_warnings')} warnings`)",
        f"- **Security Checks:** evil `Host` -> `{sec.get('evil_host_status')}`, `beebit.localhost` -> `{sec.get('beebit_localhost_status')}`, evil `Origin` -> `{sec.get('evil_origin_status')}`, UTF-8 stream `U+FFFD` = `{sec.get('utf8_replacement_chars')}`",
        "",
        f"## 1. Fair WikiText-2 Perplexity (`{PPL_CHUNKS} chunks x {PPL_CTX} ctx`, BOS-matched)",
        "",
        "| Model | Chunks | `llama-perplexity` | BeeBit `ppl` | Delta | Time (BB vs llama) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in RESULTS["models"].items():
        p = m.get("ppl") or {}
        if p:
            lp = f"{p['llama_ppl']:.4f} ± {p['llama_se']:.4f}" if p.get("llama_ppl") else "—"
            bp = f"{p['beebit_ppl']:.4f} ± {p['beebit_se']:.4f}" if p.get("beebit_ppl") else "—"
            dl = f"{p['delta_pct']:+.2f}%" if p.get("delta_pct") is not None else "—"
            tm = f"{p.get('beebit_s', 0):.0f}s vs {p.get('llama_s', 0):.0f}s"
            lines.append(f"| `{name}` | {p['chunks']}×{p['ctx']} | {lp} | {bp} | {dl} | {tm} |")
    bn = RESULTS.get("bitnet_ppl") or {}
    if bn.get("beebit_ppl"):
        lines.append(
            f"| `BitNet-b1.58-2B-4T-i2_s` | {bn['chunks']}×{bn['ctx']} | *(unsupported by upstream)* | "
            f"{bn['beebit_ppl']:.4f} ± {bn['beebit_se']:.4f} | — | {bn.get('beebit_s', 0):.0f}s |"
        )

    for t_key, title in [("t_phys", "Physical Cores (`-t 2`)"), ("t_vcpu", "All vCPUs (`-t 4`)")]:
        lines += [
            "",
            f"## 2. Fair ABBA Speed vs `llama.cpp {ver.get('llama_cpp', '')}` — {title}",
            "",
            "| Model | Metric | `llama.cpp` median (mean ± std) | BeeBit `turbo-dense` median | Delta | BeeBit `dense` median | Delta |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, m in RESULTS["models"].items():
            sp = m.get(t_key)
            if not sp:
                continue
            for mk in (sp["pp_key"], sp["tg_key"]):
                d = sp.get(mk) or {}
                lm = f"{d['llama_median']:.2f} ({d['llama_mean']:.2f} ± {d['llama_std']:.2f})" if d.get("llama_median") else "—"
                td = f"{d['beebit_td_median']:.2f}" if d.get("beebit_td_median") else "—"
                dtd = f"{d['delta_td_pct']:+.1f}%" if d.get("delta_td_pct") is not None else "—"
                dn = f"{d['beebit_d_median']:.2f}" if d.get("beebit_d_median") else "—"
                ddn = f"{d['delta_d_pct']:+.1f}%" if d.get("delta_d_pct") is not None else "—"
                lines.append(f"| `{name}` | `{mk}` | {lm} | {td} | {dtd} | {dn} | {ddn} |")

    lines += [
        "",
        "## 3. `beebit serve` vs Ollama (Same GGUF, CPU-Only HTTP API, ABBA Median)",
        "",
        "| Model | Mode | BeeBit decode (tok/s) | Ollama decode (tok/s) | Delta | RSS (BeeBit vs Ollama) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in RESULTS["models"].items():
        ol = m.get("ollama")
        if not ol:
            continue
        for lbl, nice in [("t0", "`t=0`"), ("t08", "`t=0.8`")]:
            x = ol.get(lbl)
            if x:
                lines.append(
                    f"| `{name}` | {nice} | **{x['beebit_decode']:.2f}** | {x['ollama_decode']:.2f} | "
                    f"{x['delta_pct']:+.1f}% | {ol['beebit_rss_mib']} vs {ol['ollama_rss_mib']} MiB |"
                )

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    beebit_bin, phys_t, vcpu_t = step_build_and_test()
    _tag, llama_bench, llama_ppl, wt_txt = step_install_tools()
    ollama_proc, ollama_env, ol_log = start_ollama_server()
    models_dir = TMP_RUN / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    write_reports()

    selected = [
        s for s in MODELS
        if not MODEL_FILTER or s["short"].lower() in MODEL_FILTER or s["name"].lower() in MODEL_FILTER
    ]
    try:
        for idx, spec in enumerate(selected):
            name = spec["name"]
            fpath = models_dir / spec["filename"]
            log(f"=== Model {idx + 1}/{len(selected)}: {name} ===")
            m_res = {}
            RESULTS["models"][name] = m_res
            try:
                download_file(spec["url"], fpath)
                m_res["size_mib"] = round(fpath.stat().st_size / (1024 * 1024), 1)

                # 1. Exact >=20-chunk WikiText-2 PPL (both engines at vcpu_t)
                m_res["ppl"] = run_ppl_pair(beebit_bin, llama_ppl, fpath, wt_txt, threads=vcpu_t)
                write_reports()

                # 2. Fair ABBA speed at physical cores (-t 2) AND all vCPUs (-t 4)
                m_res["t_phys"] = run_abba_speed(beebit_bin, llama_bench, fpath, threads=phys_t, pp=spec["pp"], tg=spec["tg"])
                if vcpu_t != phys_t:
                    m_res["t_vcpu"] = run_abba_speed(beebit_bin, llama_bench, fpath, threads=vcpu_t, pp=spec["pp"], tg=spec["tg"])
                write_reports()

                # 3. Ollama HTTP comparison (selected models)
                if spec["ollama"]:
                    m_res["ollama"] = bench_ollama_vs_beebit(
                        beebit_bin, fpath, spec["short"], threads=vcpu_t,
                        ollama_proc=ollama_proc, ollama_env=ollama_env,
                        num_predict=spec["ollama_n"], run_security=(RUN_SECURITY and idx == 0),
                    )
                    write_reports()
            except Exception as e:
                log(f"ERROR on {name}: {e}")
                RESULTS["errors"].append(f"{name}: {e}")
                write_reports()
            finally:
                if fpath.exists():
                    fpath.unlink()

        # BitNet b1.58 2B 20-chunk WikiText-2 PPL
        if INCLUDE_BITNET:
          try:
            log("=== BitNet-b1.58-2B-4T 20-chunk WikiText-2 PPL ===")
            run([str(beebit_bin), "pull", "bitnet-2b", "--dir", str(models_dir)], timeout=300, check=True)
            bn_path = models_dir / "BitNet-b1.58-2B-4T-i2_s.gguf"
            t0 = time.time()
            p_bn = run(
                [
                    str(beebit_bin), "ppl",
                    "-m", str(bn_path), "-f", str(wt_txt),
                    "-c", str(PPL_CTX), "--chunks", str(PPL_CHUNKS),
                    "-t", str(vcpu_t), "--gpu-layers", "0", "--mode", "turbo-dense",
                ],
                timeout=3600,
            )
            bn_s = round(time.time() - t0, 1)
            m_bn = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p_bn.stdout)
            if m_bn:
                RESULTS["bitnet_ppl"] = {
                    "chunks": PPL_CHUNKS,
                    "ctx": PPL_CTX,
                    "beebit_ppl": float(m_bn.group(1)),
                    "beebit_se": float(m_bn.group(2)),
                    "beebit_s": bn_s,
                }
                log(f"BitNet 2B PPL ({PPL_CHUNKS}x{PPL_CTX}): {m_bn.group(1)} +/- {m_bn.group(2)} ({bn_s}s)")
            if bn_path.exists():
                bn_path.unlink()
          except Exception as e:
            log(f"ERROR on BitNet PPL: {e}")
            RESULTS["errors"].append(f"BitNet PPL: {e}")
        write_reports()
    finally:
        ollama_proc.terminate()
        try:
            ollama_proc.wait(timeout=10)
        except Exception:
            ollama_proc.kill()
        ol_log.close()

    log(f"ALL DONE! Reports saved to {REPORT_MD} and {REPORT_JSON}")


if __name__ == "__main__":
    main()
