#!/usr/bin/env python3
"""
Three CPU engines on one Kaggle machine, in RAM: BeeBit, llama.cpp and ik_llama.cpp (the llama.cpp
fork tuned for CPU), on Qwen3-30B-A3B Q4_K_M.

Every number in the report comes from this one machine and run, and the report says what the
machine is: CPU model, cores, caches, RAM size, and measured RAM bandwidth (a STREAM-style triad).
Decode speed of a MoE model is bound by RAM bandwidth, so the report also gives each engine's
decode speed as a share of the bandwidth ceiling (bandwidth / bytes read per token).

1. Machine info and RAM bandwidth.
2. Build BeeBit (and run its tests), download the llama.cpp CPU release, build ik_llama.cpp.
3. WikiText-2 perplexity, 10 x 512, all three (quality gate: same model, same text).
4. Speed pp512 / tg128, order llama -> ik -> beebit -> beebit -> ik -> llama; median per engine.
   ik_llama.cpp runs with its CPU MoE flags (`-fmoe 1 -rtr 1`) when its build accepts them.

Source comes from the private `beebit-src` dataset; nothing runs on the user's machine.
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
TMP = pathlib.Path("/tmp/beebit_moe_compare")
TMP.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("BEEBIT_THREADS", str(os.cpu_count() or 4)))
REPS = int(os.environ.get("BEEBIT_BENCH_REPS", "2"))
PPL_CHUNKS = int(os.environ.get("BEEBIT_PPL_CHUNKS", "10"))
IK_FLAGS = ["-fmoe", "1", "-rtr", "1"]

MODEL = {"name": "Qwen3-30B-A3B-Q4_K_M", "file": "Qwen3-30B-A3B-Q4_K_M.gguf",
         "url": "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"}

RESULTS = {"threads": THREADS, "machine": {}, "versions": {}, "tests": {}, "ppl": {}, "bench": {}, "notes": []}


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


def download(url, dest, expected=None):
    """Resumable download; checks the size against Content-Length."""
    if dest.exists() and dest.stat().st_size > 0 and (expected is None or dest.stat().st_size == expected):
        return dest
    log(f"download {url}")
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(8):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "beebit-check"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=600) as r:
                total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1] if have else r.headers.get("Content-Length")
                total = int(total) if total and total.isdigit() else None
                if have and r.status != 206:
                    have = 0
                with open(tmp, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 8 << 20)
            size = tmp.stat().st_size
            if total is None or size == total:
                break
            log(f"short download ({size} of {total} bytes), resuming")
        except Exception as e:
            log(f"download error ({e}), attempt {attempt + 1}")
            time.sleep(5)
    tmp.rename(dest)
    log(f"downloaded {dest.name}: {dest.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    return dest


# ---------------------------------------------------------------- machine

STREAM_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N (1L << 26)
int main(void) {
    double *a = malloc(N * sizeof(double)), *b = malloc(N * sizeof(double)), *c = malloc(N * sizeof(double));
    #pragma omp parallel for
    for (long i = 0; i < N; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.5; }
    double best_triad = 0, best_copy = 0;
    for (int k = 0; k < 12; k++) {
        double t = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < N; i++) a[i] = b[i] + 3.0 * c[i];
        t = omp_get_wtime() - t;
        double gbs = 3.0 * N * sizeof(double) / t / 1e9;
        if (gbs > best_triad) best_triad = gbs;
        t = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < N; i++) c[i] = a[i];
        t = omp_get_wtime() - t;
        gbs = 2.0 * N * sizeof(double) / t / 1e9;
        if (gbs > best_copy) best_copy = gbs;
    }
    printf("triad %.2f copy %.2f check %.1f\n", best_triad, best_copy, a[N / 2] + c[N / 3]);
    return 0;
}
"""


def machine():
    m = RESULTS["machine"]
    lscpu = run("lscpu").stdout
    for key, name in [("Model name", "cpu"), ("Socket(s)", "sockets"), ("Core(s) per socket", "cores_per_socket"),
                      ("Thread(s) per core", "threads_per_core"), ("CPU(s)", "logical_cpus"), ("L2 cache", "l2"),
                      ("L3 cache", "l3"), ("NUMA node(s)", "numa_nodes"), ("Hypervisor vendor", "hypervisor"),
                      ("CPU max MHz", "max_mhz")]:
        mm = re.search(rf"^{re.escape(key)}:\s*(.+)$", lscpu, re.M)
        if mm:
            m[name] = mm.group(1).strip()
    flags = re.search(r"^Flags:\s*(.+)$", lscpu, re.M)
    flags = flags.group(1).split() if flags else []
    m["simd"] = " ".join(f for f in ["avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile"] if f in flags)
    mem = pathlib.Path("/proc/meminfo").read_text()
    m["ram_gb"] = round(int(re.search(r"MemTotal:\s*(\d+)", mem).group(1)) / 1024 / 1024, 1)
    m["kernel"] = run("uname -r").stdout.strip()
    m["gcc"] = run("gcc --version").stdout.splitlines()[0] if shutil.which("gcc") else "none"
    # RAM bandwidth.
    c = TMP / "stream.c"
    c.write_text(STREAM_C)
    exe = TMP / "stream"
    p = run(["gcc", "-O3", "-march=native", "-fopenmp", str(c), "-o", str(exe)])
    if p.returncode == 0:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(THREADS)
        out = run([str(exe)], env=env).stdout
        mm = re.search(r"triad ([0-9.]+) copy ([0-9.]+)", out)
        if mm:
            m["ram_triad_gbs"], m["ram_copy_gbs"] = float(mm.group(1)), float(mm.group(2))
        env["OMP_NUM_THREADS"] = "1"
        mm = re.search(r"triad ([0-9.]+)", run([str(exe)], env=env).stdout)
        if mm:
            m["ram_triad_1thread_gbs"] = float(mm.group(1))
    else:
        RESULTS["notes"].append("RAM bandwidth test did not build: " + p.stdout[-300:])
    log(f"machine: {m}")


def bytes_per_token(model):
    """Weight bytes one decode step reads: all non-expert tensors except the embedding table, plus
    k / n_expert of the routed expert tensors."""
    run("pip install -q gguf", timeout=600)
    try:
        from gguf import GGUFReader
        r = GGUFReader(str(model))

        def field(name):
            f = r.fields.get(name)
            return int(f.parts[f.data[0]][0]) if f is not None else None

        n_exp, k = field("qwen3moe.expert_count"), field("qwen3moe.expert_used_count")
        total, per_tok = 0, 0.0
        for t in r.tensors:
            nb = int(t.n_bytes)
            total += nb
            if t.name == "token_embd.weight":
                continue
            per_tok += nb * k / n_exp if "_exps" in t.name else nb
        return {"file_gb": round(total / 1e9, 2), "read_per_token_gb": round(per_tok / 1e9, 3),
                "experts": n_exp, "active": k}
    except Exception as e:
        RESULTS["notes"].append(f"bytes per token not computed: {e!r}"[:300])
        return None


# ---------------------------------------------------------------- engines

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
            RESULTS["versions"]["beebit_commit"] = tf.pax_headers.get("comment", "unknown")
            tf.extractall(src)
    else:
        cargos = [p for p in pathlib.Path("/kaggle/input").rglob("Cargo.toml") if "crates" not in p.parts]
        if not cargos:
            raise FileNotFoundError("BeeBit source not found under /kaggle/input")
        shutil.copytree(cargos[0].parent, src)
    for bad in [src / "rust-toolchain.toml", src / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    log(f"source: {src}")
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
    RESULTS["versions"]["llama.cpp"] = f"{tag} (prebuilt CPU release)"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bins['llama-bench'].parent}:{env.get('LD_LIBRARY_PATH', '')}"
    log(f"llama.cpp {tag}")
    return bins, env


def ik_llama_cpp():
    """Builds ik_llama.cpp from its main branch for this CPU (-march=native)."""
    src = TMP / "ik_llama.cpp"
    if not src.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ikawrakow/ik_llama.cpp", str(src)],
            timeout=900, check=True)
    commit = run(["git", "-C", str(src), "log", "-1", "--format=%h %cs"]).stdout.strip()
    t0 = time.time()
    run(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_CUDA=OFF",
         "-DLLAMA_CURL=OFF"], cwd=src, timeout=900, check=True)
    run(["cmake", "--build", "build", "-j", str(os.cpu_count() or 4), "--target", "llama-bench",
         "llama-perplexity"], cwd=src, timeout=7200, check=True)
    bins = {b: next((src / "build").rglob(b)) for b in ["llama-bench", "llama-perplexity"]}
    RESULTS["versions"]["ik_llama.cpp"] = f"{commit} (built here with -march=native, {time.time() - t0:.0f} s)"
    env = os.environ.copy()
    libs = sorted({str(p.parent) for p in (src / "build").rglob("*.so")})
    env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")])
    log(f"ik_llama.cpp {RESULTS['versions']['ik_llama.cpp']}")
    return bins, env


# ---------------------------------------------------------------- measurements

def parse_bench_table(out):
    res = {}
    for line in out.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", line)
        if m:
            res[m.group(1)] = float(m.group(2))
    return res


def bench_llama_like(bins, env, model, extra):
    peak = {}
    cmd = [str(bins["llama-bench"]), "-m", str(model), "-p", "512", "-n", "128", "-t", str(THREADS),
           "-ngl", "0", "-r", str(REPS)] + extra
    p = run(cmd, env=env, timeout=7200, peak=peak)
    res = parse_bench_table(p.stdout)
    res["rss_mb"] = round(peak["mb"])
    if "tg128" not in res:
        log(p.stdout[-2500:])
    return res


def bench_beebit(bin_, model):
    peak = {}
    p = run([str(bin_), "bench", "-m", str(model), "-p", "512", "-n", "128", "-t", str(THREADS),
             "-r", str(REPS), "--gpu-layers", "0"], timeout=7200, peak=peak)
    res = parse_bench_table(p.stdout)
    res["rss_mb"] = round(peak["mb"])
    if "tg128" not in res:
        log(p.stdout[-2500:])
    return res


def ppl_llama_like(bins, env, model, text, extra):
    t0 = time.time()
    p = run([str(bins["llama-perplexity"]), "-m", str(model), "-f", str(text), "-c", "512",
             "--chunks", str(PPL_CHUNKS), "-t", str(THREADS), "-ngl", "0"] + extra, env=env, timeout=10800)
    # llama.cpp: "Final estimate: PPL = x +/- y"; ik_llama.cpp: "... for n_ctx=512 = x +/- y".
    m = re.search(r"Final estimate:\s*PPL[^=]*(?:n_ctx=\d+\s*)?=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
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


def med(xs):
    xs = [x for x in xs if x]
    return round(statistics.median(xs), 2) if xs else None


def main():
    t_start = time.time()
    machine()
    src = get_source()
    env = cargo_env()
    RESULTS["versions"]["rustc"] = run("rustc --version", env=env).stdout.strip()
    run("cargo build --release --bin beebit", cwd=src, env=env, timeout=1800, check=True)
    bee = src / "target" / "release" / "beebit"
    p = run("cargo test --release", cwd=src, env=env, timeout=3600)
    passed = sum(int(x) for x in re.findall(r"test result: \w+\. (\d+) passed", p.stdout))
    failed = sum(int(x) for x in re.findall(r"(\d+) failed", p.stdout))
    RESULTS["tests"] = {"passed": passed, "failed": failed}
    log(f"cargo test: {RESULTS['tests']}")

    lbins, lenv = llama_cpp()
    try:
        ibins, ienv = ik_llama_cpp()
    except Exception as e:
        ibins, ienv = None, None
        RESULTS["notes"].append(f"ik_llama.cpp build failed: {e!r}"[:1500])
        log(f"ik_llama.cpp build failed: {e}")

    wt_zip = download("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
                      TMP / "wikitext-2-raw-v1.zip")
    with zipfile.ZipFile(wt_zip) as zf:
        zf.extractall(TMP / "wt2")
    wiki = next((TMP / "wt2").rglob("wiki.test.raw"))
    model = download(MODEL["url"], TMP / MODEL["file"])
    RESULTS["model"] = {"name": MODEL["name"], **(bytes_per_token(model) or {})}
    log(f"model: {RESULTS['model']}")

    # ik_llama.cpp flags: keep them only if its llama-bench accepts them.
    ik_extra = IK_FLAGS
    if ibins:
        probe = run([str(ibins["llama-bench"]), "-m", str(model), "-p", "0", "-n", "4", "-r", "1",
                     "-t", str(THREADS), "-ngl", "0"] + IK_FLAGS, env=ienv, timeout=1800)
        if "tg4" not in probe.stdout:
            ik_extra = []
            RESULTS["notes"].append("ik_llama.cpp did not accept -fmoe 1 -rtr 1; ran with defaults")
    RESULTS["ik_flags"] = " ".join(ik_extra) or "defaults"

    def save():
        (OUTDIR / "beebit_moe_compare.json").write_text(json.dumps(RESULTS, indent=2))

    # Quality.
    RESULTS["ppl"]["llama.cpp"] = ppl_llama_like(lbins, lenv, model, wiki, [])
    log(f"PPL llama.cpp {RESULTS['ppl']['llama.cpp']}")
    if ibins:
        # In the common tools these are switches without a value.
        flags = [f for f in ik_extra if f.startswith("-")]
        RESULTS["ppl"]["ik_llama.cpp"] = ppl_llama_like(ibins, ienv, model, wiki, flags)
        if RESULTS["ppl"]["ik_llama.cpp"] is None and flags:
            RESULTS["notes"].append("ik_llama.cpp perplexity did not accept " + " ".join(flags) + "; ran with defaults")
            RESULTS["ppl"]["ik_llama.cpp"] = ppl_llama_like(ibins, ienv, model, wiki, [])
        log(f"PPL ik_llama.cpp {RESULTS['ppl']['ik_llama.cpp']}")
    RESULTS["ppl"]["BeeBit"] = ppl_beebit(bee, model, wiki)
    log(f"PPL BeeBit {RESULTS['ppl']['BeeBit']}")
    save()

    # Speed.
    order = ["llama.cpp", "ik_llama.cpp", "BeeBit", "BeeBit", "ik_llama.cpp", "llama.cpp"]
    runs = {k: [] for k in ["llama.cpp", "ik_llama.cpp", "BeeBit"]}
    for who in order:
        if who == "ik_llama.cpp" and not ibins:
            continue
        if who == "llama.cpp":
            res = bench_llama_like(lbins, lenv, model, [])
        elif who == "ik_llama.cpp":
            res = bench_llama_like(ibins, ienv, model, ik_extra)
        else:
            res = bench_beebit(bee, model)
        runs[who].append(res)
        log(f"bench {who}: {res}")
    for who, rs in runs.items():
        if rs:
            RESULTS["bench"][who] = {k: med([r.get(k) for r in rs]) for k in ["pp512", "tg128", "rss_mb"]}
            RESULTS["bench"][who]["runs"] = rs
    RESULTS["minutes"] = round((time.time() - t_start) / 60, 1)
    save()
    write_report()


def write_report():
    m, v, mo = RESULTS["machine"], RESULTS["versions"], RESULTS.get("model", {})
    cores = m.get("cores_per_socket")
    L = ["# Qwen3-30B-A3B on one CPU: BeeBit vs llama.cpp vs ik_llama.cpp (Kaggle)", "",
         "All numbers below come from the same machine in the same run.", "",
         "## Machine", "",
         f"- CPU: `{m.get('cpu')}`, {m.get('sockets')} socket(s), {cores} core(s) per socket, "
         f"{m.get('threads_per_core')} thread(s) per core, {m.get('logical_cpus')} logical CPUs"
         f"{', virtual machine (' + m['hypervisor'] + ')' if m.get('hypervisor') else ''}",
         f"- Caches: L2 {m.get('l2')}, L3 {m.get('l3')}; NUMA nodes: {m.get('numa_nodes')}; SIMD: {m.get('simd')}",
         f"- RAM: {m.get('ram_gb')} GB; measured bandwidth (STREAM-style, {THREADS} threads): "
         f"triad {m.get('ram_triad_gbs')} GB/s, copy {m.get('ram_copy_gbs')} GB/s; one thread: triad {m.get('ram_triad_1thread_gbs')} GB/s",
         f"- Linux {m.get('kernel')}, {m.get('gcc')}, {v.get('rustc')}",
         f"- Engines: BeeBit commit {v.get('beebit_commit', 'local')}, llama.cpp {v.get('llama.cpp')}, "
         f"ik_llama.cpp {v.get('ik_llama.cpp', 'not built')} with `{RESULTS.get('ik_flags')}`",
         f"- All engines: `-t {THREADS}`, CPU only, model in RAM. BeeBit tests on this machine: {RESULTS.get('tests')}",
         "",
         f"Model: {mo.get('name')}, {mo.get('file_gb')} GB file, {mo.get('experts')} experts, {mo.get('active')} active; "
         f"one decode step reads about {mo.get('read_per_token_gb')} GB of weights.", ""]
    ceiling = None
    if m.get("ram_triad_gbs") and mo.get("read_per_token_gb"):
        ceiling = m["ram_triad_gbs"] / mo["read_per_token_gb"]
        L += [f"Decode ceiling from bandwidth: {m['ram_triad_gbs']} / {mo['read_per_token_gb']} = "
              f"**{ceiling:.1f} tok/s** (weights only; attention and KV reads come on top).", ""]
    L += ["## Speed (tok/s, median; order llama.cpp, ik, BeeBit, BeeBit, ik, llama.cpp)", "",
          "| Engine | pp512 | tg128 | tg128 / ceiling | Peak RSS |", "| --- | ---: | ---: | ---: | ---: |"]
    for who, b in RESULTS["bench"].items():
        share = f"{b['tg128'] / ceiling * 100:.0f}%" if ceiling and b.get("tg128") else "n/a"
        L.append(f"| {who} | {b.get('pp512')} | {b.get('tg128')} | {share} | {b.get('rss_mb')} MB |")
    L += ["", f"## Perplexity (WikiText-2, {PPL_CHUNKS} x 512, lower is better)", "",
          "| Engine | PPL | Time |", "| --- | ---: | ---: |"]
    for who, p in RESULTS["ppl"].items():
        L.append(f"| {who} | {p['ppl']} ± {p['se']} | {p['secs']} s |" if p else f"| {who} | failed | |")
    L += ["", "llama.cpp and ik_llama.cpp map the file (RSS counts mapped pages); BeeBit copies weights into its own tiles."]
    if RESULTS["notes"]:
        L += ["", "## Notes", ""] + [f"- {n}" for n in RESULTS["notes"]]
    L.append(f"\nRun time: {RESULTS.get('minutes')} min.")
    (OUTDIR / "beebit_moe_compare.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
