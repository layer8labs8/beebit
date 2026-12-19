#!/usr/bin/env python3
"""
BeeBit MoE load-time and expert-streaming check on Kaggle (Linux CPU, 4 vCPU, ~32 GB RAM).

Inputs (private `beebit-src` dataset): `beebit_src.tar.gz` (new) and `beebit_src_old.tar.gz`
(the previous commit). Model: Qwen3-30B-A3B Q4_K_M.

1. Build both, run tests/moe_tests.rs on the new one.
2. Time to first token, order old -> new -> new -> old -> llama.cpp: wall time of a one-token run
   (BeeBit `run -n 1`, llama.cpp `llama-bench -p 0 -n 1 -r 1`), plus BeeBit's own load time.
3. WikiText-2 PPL 20 x 512 with the new build: must be identical to the old build.
4. Expert streaming with `--ram-budget-mb 12000` (a 16 GB PC): PPL on 3 chunks must equal the
   in-RAM PPL on 3 chunks; pp512 / tg128 and peak RSS. The file's pages are dropped from the page
   cache before each streamed run, but Kaggle has 32 GB, so the page cache refills during the run:
   streamed speed here is an upper bound for a real 16 GB machine.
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

IN_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path("/kaggle/working") if IN_KAGGLE else pathlib.Path.cwd() / "bench_results"
OUTDIR.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path("/tmp/beebit_moe_load")
TMP.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("BEEBIT_THREADS", str(os.cpu_count() or 4)))
BUDGET_MB = 12000

MODEL = {"name": "Qwen3-30B-A3B-Q4_K_M", "file": "Qwen3-30B-A3B-Q4_K_M.gguf",
         "url": "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"}

R = {"threads": THREADS, "budget_mb": BUDGET_MB, "hardware": {}, "versions": {}, "tests": {},
     "ttft": [], "ppl": {}, "stream": {}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tree_rss_mb(root):
    total = 0
    todo = [root]
    seen = set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
            kids = pathlib.Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
            todo.extend(int(k) for k in kids)
        except Exception:
            pass
    return total / 1024.0


def run(cmd, cwd=None, env=None, timeout=7200, check=False, peak=None):
    p = subprocess.Popen(cmd, cwd=cwd, env=env, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    stop = threading.Event()
    if peak is not None:
        peak["mb"] = 0.0

        def sample():
            while not stop.is_set():
                peak["mb"] = max(peak["mb"], tree_rss_mb(p.pid))
                time.sleep(0.2)

        threading.Thread(target=sample, daemon=True).start()
    t0 = time.time()
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
    stop.set()
    secs = time.time() - t0
    if check and p.returncode != 0:
        print(out[-4000:])
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")
    return subprocess.CompletedProcess(cmd, p.returncode, out, None), secs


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


def drop_cache(path):
    """Evicts the file's pages from the page cache (no root needed)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        return True
    except Exception as e:
        log(f"posix_fadvise failed: {e}")
        return False


def cached_mb():
    mem = pathlib.Path("/proc/meminfo").read_text()
    return next((int(l.split()[1]) // 1024 for l in mem.splitlines() if l.startswith("Cached:")), 0)


def hardware():
    info = pathlib.Path("/proc/cpuinfo").read_text(errors="replace")
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "?")
    mem = pathlib.Path("/proc/meminfo").read_text()
    total = next((int(l.split()[1]) // 1024 for l in mem.splitlines() if l.startswith("MemTotal")), 0)
    R["hardware"] = {"cpu": model, "vcpus": os.cpu_count(), "ram_mb": total}
    log(f"hardware: {R['hardware']}")


def cargo_env():
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        log("installing Rust stable")
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=600, check=True)
    return env


def unpack(name, dest):
    tars = list(pathlib.Path("/kaggle/input").rglob(name))
    if dest.exists():
        shutil.rmtree(dest)
    if tars:
        dest.mkdir(parents=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            tf.extractall(dest)
    else:
        # Kaggle may unpack archives into a folder named after them.
        stem = name.split(".")[0]
        want_old = stem.endswith("_old")
        cargos = [c for c in pathlib.Path("/kaggle/input").rglob("Cargo.toml")
                  if "crates" not in c.parts
                  and any(stem in part for part in c.parts)
                  and (want_old or not any(part.startswith(stem + "_old") for part in c.parts))]
        if not cargos:
            raise FileNotFoundError(f"{name} not found under /kaggle/input")
        shutil.copytree(cargos[0].parent, dest)
    for bad in [dest / "rust-toolchain.toml", dest / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    return dest


def build(src, env):
    run(["cargo", "build", "--release"], cwd=src, env=env, timeout=3600, check=True)
    return src / "target" / "release" / "beebit"


def llama_bench_bin():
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
    arc = download(url, tools / name)
    with tarfile.open(arc, "r:gz") as tf:
        tf.extractall(tools)
    b = next(tools.rglob("llama-bench"))
    os.chmod(b, 0o755)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{b.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    R["versions"]["llama.cpp"] = tag
    return b, env


def beebit_ttft(tag, bin_, model, extra=()):
    p, secs = run([str(bin_), "run", "-m", str(model), "-p", "Hello", "-n", "1", "--temp", "0",
                   "-t", str(THREADS), "--gpu-layers", "0", *extra], timeout=3600)
    m = re.search(r"Loaded .*? in ([0-9.]+) ms", p.stdout)
    load = round(float(m.group(1)) / 1000, 1) if m else None
    line = next((l for l in p.stdout.splitlines() if "Loaded" in l), "")
    row = {"engine": tag, "wall_s": round(secs, 1), "load_s": load, "page_cache_mb": cached_mb()}
    R["ttft"].append(row)
    log(f"ttft {row} | {line[:220]}")
    if load is None:
        log(p.stdout[-2000:])
    return line


def llama_ttft(b, env, model):
    p, secs = run([str(b), "-m", str(model), "-p", "0", "-n", "1", "-r", "1", "-t", str(THREADS),
                   "-ngl", "0"], env=env, timeout=3600)
    row = {"engine": "llama.cpp", "wall_s": round(secs, 1), "load_s": None, "page_cache_mb": cached_mb()}
    R["ttft"].append(row)
    log(f"ttft {row}")


def ppl(bin_, model, text, chunks, extra=()):
    p, secs = run([str(bin_), "ppl", "-m", str(model), "-f", str(text), "-c", "512", "--chunks",
                   str(chunks), "-t", str(THREADS), "--gpu-layers", "0", *extra], timeout=14400)
    m = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
    line = next((l for l in p.stdout.splitlines() if "Loaded" in l), "")
    if not m:
        log(p.stdout[-3000:])
        return None
    return {"ppl": m.group(1), "se": m.group(2), "secs": round(secs, 1), "loaded": line[:300]}


def bench(bin_, model, extra=()):
    peak = {}
    p, _ = run([str(bin_), "bench", "-m", str(model), "-p", "512", "-n", "128", "-t", str(THREADS),
                "-r", "1", "--gpu-layers", "0", *extra], timeout=7200, peak=peak)
    out = {"rss_mb": round(peak["mb"])}
    for line in p.stdout.splitlines():
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    if "pp512" not in out:
        log(p.stdout[-3000:])
    return out


def main():
    t_start = time.time()
    hardware()
    env = cargo_env()
    new_src = unpack("beebit_src.tar.gz", TMP / "new")
    old_src = unpack("beebit_src_old.tar.gz", TMP / "old")
    R["versions"]["rustc"] = run(["rustc", "--version"], env=env)[0].stdout.strip()
    new_bin = build(new_src, env)
    old_bin = build(old_src, env)
    p, _ = run(["cargo", "test", "--release", "--test", "moe_tests"], cwd=new_src, env=env, timeout=3600)
    R["tests"]["moe_tests"] = re.findall(r"test result: .*", p.stdout)
    log(f"tests: {R['tests']}")

    model = download(MODEL["url"], TMP / MODEL["file"])
    text = TMP / "wiki.test.raw"
    if not text.exists():
        raw = download("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
                       TMP / "wikitext-2-raw-v1.zip")
        import zipfile
        with zipfile.ZipFile(raw) as z:
            name = next(n for n in z.namelist() if n.endswith("wiki.test.raw"))
            text.write_bytes(z.read(name))
    lb, lenv = llama_bench_bin()

    # Time to first token (page cache stays warm between runs: same for every engine).
    beebit_ttft("old", old_bin, model)
    beebit_ttft("new", new_bin, model)
    beebit_ttft("new", new_bin, model)
    beebit_ttft("old", old_bin, model)
    llama_ttft(lb, lenv, model)
    llama_ttft(lb, lenv, model)

    # Quality: in-RAM PPL with the new build (old build gave 9.8402 +/- 0.4251 on 20 chunks).
    R["ppl"]["new_20"] = ppl(new_bin, model, text, 20)
    R["ppl"]["old_3"] = ppl(old_bin, model, text, 3)
    R["ppl"]["new_3"] = ppl(new_bin, model, text, 3)
    log(f"ppl: {R['ppl']}")

    # Expert streaming under a 12 GB budget.
    budget = ["--ram-budget-mb", str(BUDGET_MB)]
    drop_cache(model)
    R["stream"]["cache_before_mb"] = cached_mb()
    R["stream"]["ttft_line"] = beebit_ttft("new streamed", new_bin, model, budget)
    drop_cache(model)
    R["stream"]["ppl_3"] = ppl(new_bin, model, text, 3, budget)
    drop_cache(model)
    R["stream"]["bench"] = bench(new_bin, model, budget)
    R["stream"]["bench_ram"] = bench(new_bin, model)
    log(f"stream: {R['stream']}")

    R["minutes"] = round((time.time() - t_start) / 60, 1)
    write_report()
    if IN_KAGGLE:
        model.unlink(missing_ok=True)


def write_report():
    (OUTDIR / "beebit_moe_load.json").write_text(json.dumps(R, indent=2))
    h = R["hardware"]
    L = ["# BeeBit MoE load time and expert streaming (Kaggle)", "",
         f"CPU `{h.get('cpu')}`, {h.get('vcpus')} vCPUs, {h.get('ram_mb')} MB RAM, `-t {THREADS}`, "
         f"{R['versions'].get('rustc')}, llama.cpp {R['versions'].get('llama.cpp')}, "
         f"{R.get('minutes')} min. Model {MODEL['name']}.", "",
         f"moe_tests: {R['tests'].get('moe_tests')}", "",
         "## Time to first token (one-token run, wall time; page cache warm)", "",
         "| Engine | Wall | BeeBit load | Page cache |", "| --- | ---: | ---: | ---: |"]
    for r in R["ttft"]:
        L.append(f"| {r['engine']} | {r['wall_s']} s | {r['load_s'] if r['load_s'] is not None else '-'} s "
                 f"| {r['page_cache_mb']} MB |")
    L += ["", "## Quality (WikiText-2, 512 context)", "", "| Run | PPL | Time |", "| --- | ---: | ---: |"]
    for k, v in R["ppl"].items():
        if v:
            L.append(f"| {k} | {v['ppl']} ± {v['se']} | {v['secs']} s |")
    s = R["stream"]
    L += ["", f"## Expert streaming, `--ram-budget-mb {BUDGET_MB}`", "",
          f"Load line: `{s.get('ttft_line', '')}`", ""]
    if s.get("ppl_3"):
        L.append(f"PPL 3 chunks streamed: {s['ppl_3']['ppl']} ± {s['ppl_3']['se']} ({s['ppl_3']['secs']} s); "
                 f"in RAM: {R['ppl'].get('new_3', {}).get('ppl') if R['ppl'].get('new_3') else '-'}")
    b, br = s.get("bench", {}), s.get("bench_ram", {})
    L += ["", "| Mode | pp512 | tg128 | Peak RSS |", "| --- | ---: | ---: | ---: |",
          f"| in RAM | {br.get('pp512')} | {br.get('tg128')} | {br.get('rss_mb')} MB |",
          f"| streamed ({BUDGET_MB} MB budget) | {b.get('pp512')} | {b.get('tg128')} | {b.get('rss_mb')} MB |",
          "", "Kaggle has 32 GB, so the OS page cache refills while streaming: the streamed speed is an "
          "upper bound for a real 16 GB machine (there, expert reads come from the SSD)."]
    (OUTDIR / "beebit_moe_load.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
