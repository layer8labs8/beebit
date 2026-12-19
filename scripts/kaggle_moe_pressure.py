#!/usr/bin/env python3
"""
BeeBit vs llama.cpp on a simulated 16 GB PC (Kaggle, 4 vCPU, 32 GB RAM).

This script itself allocates and touches a "balloon" of anonymous memory (total RAM minus
16 GB), so the OS page cache and both engines share what a 16 GB machine would have. Engines run
with a raised `oom_score_adj`, so if memory runs out the engine is killed, not the balloon.

Model: Qwen3-30B-A3B Q4_K_M (18.6 GB file), which does not fit. BeeBit gets no flags: its
automatic choice must be expert streaming. llama.cpp uses its default mmap.
Order: llama.cpp -> BeeBit -> BeeBit -> llama.cpp for speed; then WikiText-2 PPL, 3 x 512.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import zipfile

IN_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path("/kaggle/working") if IN_KAGGLE else pathlib.Path.cwd() / "bench_results"
OUTDIR.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path("/tmp/beebit_moe_pressure")
TMP.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("BEEBIT_THREADS", str(os.cpu_count() or 4)))
TARGET_GB = 16
STEP_TIMEOUT = 2400

MODEL = {"name": "Qwen3-30B-A3B-Q4_K_M", "file": "Qwen3-30B-A3B-Q4_K_M.gguf",
         "url": "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"}

R = {"threads": THREADS, "target_gb": TARGET_GB, "hardware": {}, "versions": {}, "runs": [], "ppl": {}}
BALLOON = []


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def meminfo(key):
    mem = pathlib.Path("/proc/meminfo").read_text()
    return next((int(l.split()[1]) // 1024 for l in mem.splitlines() if l.startswith(key + ":")), 0)


def tree_rss_mb(root):
    total, todo, seen = 0, [root], set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
            todo.extend(int(k) for k in pathlib.Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
        except Exception:
            pass
    return total / 1024.0


def raise_oom_score():
    try:
        pathlib.Path("/proc/self/oom_score_adj").write_text("1000")
    except Exception:
        pass


def run(cmd, env=None, cwd=None, timeout=STEP_TIMEOUT, check=False, peak=None, engine=False):
    p = subprocess.Popen(cmd, cwd=cwd, env=env, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         preexec_fn=raise_oom_score if engine else None)
    stop = threading.Event()
    if peak is not None:
        peak["mb"] = 0.0

        def sample():
            while not stop.is_set():
                peak["mb"] = max(peak["mb"], tree_rss_mb(p.pid))
                time.sleep(0.2)

        threading.Thread(target=sample, daemon=True).start()
    t0 = time.time()
    timed_out = False
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        p.kill()
        out, _ = p.communicate()
    stop.set()
    if check and p.returncode != 0:
        print(out[-4000:])
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")
    status = "timeout" if timed_out else ("ok" if p.returncode == 0 else f"exit {p.returncode}")
    return out, round(time.time() - t0, 1), status


def download(url, dest, attempts=8):
    """Downloads with resume (HTTP Range) and checks the size against Content-Length."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log(f"download {url}")
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    expected = None
    for attempt in range(attempts):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "beebit-check"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=600) as r:
                if r.status == 206:
                    m = re.search(r"/(\d+)$", r.headers.get("Content-Range", ""))
                    expected = int(m.group(1)) if m else expected
                    mode = "ab"
                else:
                    cl = r.headers.get("Content-Length")
                    expected = int(cl) if cl else expected
                    mode = "wb"
                with open(tmp, mode) as f:
                    shutil.copyfileobj(r, f, 8 << 20)
        except Exception as e:
            log(f"download attempt {attempt + 1} failed: {e}")
        size = tmp.stat().st_size if tmp.exists() else 0
        if expected is not None and size == expected:
            break
        log(f"download incomplete: {size} of {expected} bytes, resuming")
        time.sleep(5)
    size = tmp.stat().st_size if tmp.exists() else 0
    if expected is None or size != expected:
        raise RuntimeError(f"download of {url} incomplete: {size} of {expected} bytes")
    tmp.rename(dest)
    log(f"downloaded {dest.name}: {size / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    return dest


def drop_cache(path):
    try:
        fd = os.open(str(path), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except Exception as e:
        log(f"posix_fadvise failed: {e}")


def inflate_balloon():
    total = meminfo("MemTotal")
    size_mb = total - TARGET_GB * 1024
    log(f"balloon: {size_mb} MB of {total} MB, MemAvailable before {meminfo('MemAvailable')} MB")
    for _ in range(size_mb // 1024):
        b = bytearray(1 << 30)
        b[::4096] = b"\x01" * len(range(0, 1 << 30, 4096))
        BALLOON.append(b)
    R["balloon_mb"] = size_mb
    R["avail_after_balloon_mb"] = meminfo("MemAvailable")
    log(f"balloon ready, MemAvailable {R['avail_after_balloon_mb']} MB, swap {meminfo('SwapTotal')} MB")


def setup():
    info = pathlib.Path("/proc/cpuinfo").read_text(errors="replace")
    R["hardware"] = {"cpu": next((l.split(":", 1)[1].strip() for l in info.splitlines()
                                  if l.startswith("model name")), "?"),
                     "vcpus": os.cpu_count(), "ram_mb": meminfo("MemTotal"), "swap_mb": meminfo("SwapTotal")}
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=600, check=True)
    src = TMP / "src"
    if src.exists():
        shutil.rmtree(src)
    tars = list(pathlib.Path("/kaggle/input").rglob("beebit_src.tar.gz"))
    if tars:
        src.mkdir(parents=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            tf.extractall(src)
    else:
        cargos = [c for c in pathlib.Path("/kaggle/input").rglob("Cargo.toml")
                  if "crates" not in c.parts and not any("_old" in part for part in c.parts)]
        shutil.copytree(cargos[0].parent, src)
    for bad in [src / "rust-toolchain.toml", src / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    run(["cargo", "build", "--release"], cwd=src, env=env, timeout=3600, check=True)
    R["versions"]["rustc"] = run(["rustc", "--version"], env=env)[0].strip()
    bee = src / "target" / "release" / "beebit"

    tools = TMP / "llama_cpp"
    tools.mkdir(exist_ok=True)
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                                 headers={"User-Agent": "beebit-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        for rel in json.loads(r.read().decode("utf-8")):
            a = next((a for a in rel.get("assets", [])
                      if "ubuntu-x64" in a["name"].lower() and a["name"].endswith(".tar.gz")), None)
            if a:
                tag, url, name = rel["tag_name"], a["browser_download_url"], a["name"]
                break
    with tarfile.open(download(url, tools / name), "r:gz") as tf:
        tf.extractall(tools)
    bins = {b: next(tools.rglob(b)) for b in ["llama-bench", "llama-perplexity"]}
    for b in bins.values():
        os.chmod(b, 0o755)
    lenv = os.environ.copy()
    lenv["LD_LIBRARY_PATH"] = f"{bins['llama-bench'].parent}:{lenv.get('LD_LIBRARY_PATH', '')}"
    R["versions"]["llama.cpp"] = tag

    model = download(MODEL["url"], TMP / MODEL["file"])
    wiki = TMP / "wiki.test.raw"
    if not wiki.exists():
        z = download("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
                     TMP / "wikitext-2-raw-v1.zip")
        with zipfile.ZipFile(z) as zf:
            wiki.write_bytes(zf.read(next(n for n in zf.namelist() if n.endswith("wiki.test.raw"))))
    return bee, bins, lenv, model, wiki


def bench_beebit(bee, model, prefetch=True):
    drop_cache(model)
    peak = {}
    env = os.environ.copy()
    if not prefetch:
        env["BEEBIT_MOE_PREFETCH"] = "0"
    out, secs, status = run([str(bee), "bench", "-m", str(model), "-p", "512", "-n", "128", "-t",
                             str(THREADS), "-r", "1", "--gpu-layers", "0"], env=env, peak=peak, engine=True)
    name = "BeeBit (auto)" if prefetch else "BeeBit (auto, no read-ahead)"
    row = {"engine": name, "status": status, "wall_s": secs, "rss_mb": round(peak["mb"])}
    row["cache"] = next((l.strip() for l in out.splitlines() if "MoE expert cache" in l), "")
    for line in out.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)", line)
        if m:
            row[m.group(1)] = float(m.group(2))
    row["loaded"] = next((l for l in out.splitlines() if "Loaded" in l), "")[:300]
    if "pp512" not in row:
        log(out[-2500:])
    R["runs"].append(row)
    log(f"run {row}")


def bench_llama(bins, lenv, model):
    drop_cache(model)
    peak = {}
    out, secs, status = run([str(bins["llama-bench"]), "-m", str(model), "-p", "512", "-n", "128", "-t",
                             str(THREADS), "-ngl", "0", "-r", "1", "-o", "json"], env=lenv, peak=peak,
                            engine=True)
    row = {"engine": "llama.cpp (mmap)", "status": status, "wall_s": secs, "rss_mb": round(peak["mb"])}
    try:
        i = out.find("[")
        for r in json.loads(out[i:out.rfind("]") + 1]):
            key = f"pp{r['n_prompt']}" if int(r.get("n_gen", 0)) == 0 else f"tg{r['n_gen']}"
            row[key] = round(float(r.get("avg_ts", 0.0)), 2)
    except Exception:
        log(out[-2500:])
    R["runs"].append(row)
    log(f"run {row}")


def ppl_pair(bee, bins, lenv, model, wiki):
    drop_cache(model)
    out, secs, status = run([str(bins["llama-perplexity"]), "-m", str(model), "-f", str(wiki), "-c", "512",
                             "--chunks", "3", "-t", str(THREADS), "-ngl", "0"], env=lenv, engine=True)
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    R["ppl"]["llama.cpp"] = {"ppl": m.group(1) if m else None, "secs": secs, "status": status}
    drop_cache(model)
    out, secs, status = run([str(bee), "ppl", "-m", str(model), "-f", str(wiki), "-c", "512", "--chunks", "3",
                             "-t", str(THREADS), "--gpu-layers", "0"], engine=True)
    m = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    R["ppl"]["BeeBit"] = {"ppl": m.group(1) if m else None, "secs": secs, "status": status}
    R["ppl_cache"] = next((l.strip() for l in out.splitlines() if "MoE expert cache" in l), "")
    log(f"ppl {R['ppl']}")


def write_report():
    (OUTDIR / "beebit_moe_pressure.json").write_text(json.dumps(R, indent=2))
    h = R["hardware"]
    L = ["# BeeBit vs llama.cpp on a simulated 16 GB PC (Kaggle)", "",
         f"CPU `{h.get('cpu')}`, {h.get('vcpus')} vCPUs, {h.get('ram_mb')} MB RAM of which "
         f"{R.get('balloon_mb')} MB held by a balloon process (MemAvailable after: "
         f"{R.get('avail_after_balloon_mb')} MB, swap {h.get('swap_mb')} MB), `-t {THREADS}`, "
         f"{R['versions'].get('rustc')}, llama.cpp {R['versions'].get('llama.cpp')}, {R.get('minutes')} min.",
         f"Model {MODEL['name']} (18.6 GB file). BeeBit without flags (automatic mode), llama.cpp default mmap. "
         f"Page cache dropped for the model before each run; {STEP_TIMEOUT} s limit per run.", "",
         "| Engine | Status | pp512 | tg128 | Peak RSS | Wall |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in R["runs"]:
        L.append(f"| {r['engine']} | {r['status']} | {r.get('pp512', '-')} | {r.get('tg128', '-')} "
                 f"| {r['rss_mb']} MB | {r['wall_s']} s |")
    L += ["", "WikiText-2 PPL, 3 x 512:", "", "| Engine | PPL | Time | Status |", "| --- | ---: | ---: | --- |"]
    for k, v in R["ppl"].items():
        L.append(f"| {k} | {v['ppl']} | {v['secs']} s | {v['status']} |")
    L += ["", "BeeBit expert cache:", ""]
    for r in R["runs"]:
        if r.get("cache"):
            L.append(f"- {r['engine']} bench: {r['cache']}")
    if R.get("ppl_cache"):
        L.append(f"- PPL run: {R['ppl_cache']}")
    L += ["",
          "llama.cpp RSS counts the model pages it has mapped in; BeeBit RSS is its own memory."]
    (OUTDIR / "beebit_moe_pressure.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    t0 = time.time()
    bee, bins, lenv, model, wiki = setup()
    inflate_balloon()
    try:
        bench_llama(bins, lenv, model)
        bench_beebit(bee, model)
        bench_beebit(bee, model, prefetch=False)
        bench_beebit(bee, model)
        bench_llama(bins, lenv, model)
        ppl_pair(bee, bins, lenv, model, wiki)
    finally:
        R["minutes"] = round((time.time() - t0) / 60, 1)
        write_report()
    if IN_KAGGLE:
        model.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
