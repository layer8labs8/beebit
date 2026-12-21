#!/usr/bin/env python3
"""
Long-context check on one Kaggle machine: BeeBit vs llama.cpp, same files, same prompts.

1. Build BeeBit, run its tests, download the llama.cpp CPU release.
2. Needle in a haystack (`tests/context_tests.rs`), dense models: 8K and 16K at depths
   0.1/0.5/0.9, 32K at depth 0.5. BitNet (trained for 4K) at 2K and 4K, BeeBit only.
3. Long-context perplexity on WikiText-2, -c 4096, dense models and Qwen3-30B-A3B.
4. Qwen3-30B-A3B needle at 8K (both engines).
5. Qwen3-30B-A3B at 32K on a simulated 16 GB PC: a balloon process holds the rest of the RAM, so
   BeeBit's automatic memory plan must fit experts + KV cache in 16 GB. BeeBit only.

Each step can run as its own Kaggle session (JOB below: qwen3, qwen25, llama, bitnet, moe, moe16;
"all" runs everything), so sessions run in parallel and one failure does not lose the rest.

Results go to /kaggle/working/context_report.md and context_results.json, saved after each step.
Source comes from the private `beebit-src` dataset; nothing runs on the user's machine.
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

OUT = pathlib.Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path("/tmp/beebit_ctx")
MODELS = TMP / "models"
MODELS.mkdir(parents=True, exist_ok=True)
THREADS = os.cpu_count() or 4
JOB = "all"
DO_PPL = True
PPL_ONLY = False  # True: skip the needle runs, measure only PPL at 4096
NEEDLE_TEXT = None
HF = "https://huggingface.co"
DENSE = {
    "Qwen3-1.7B-Q4_K_M.gguf": f"{HF}/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": f"{HF}/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf": f"{HF}/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf": f"{HF}/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf": f"{HF}/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": f"{HF}/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
}
# Low-bit K-quant files of the families BeeBit runs (job "lowq": PPL at 4096 vs llama.cpp).
LOWQ = {
    "Qwen3-0.6B-Q3_K_M.gguf": f"{HF}/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q3_K_M.gguf",
    "Qwen3-0.6B-Q2_K.gguf": f"{HF}/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q2_K.gguf",
    "Llama-3.2-1B-Instruct-Q3_K_M.gguf": f"{HF}/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q3_K_M.gguf",
    "Llama-3.2-1B-Instruct-Q2_K.gguf": f"{HF}/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q2_K.gguf",
    "qwen2.5-1.5b-instruct-q3_k_m.gguf": f"{HF}/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q3_k_m.gguf",
    "qwen2.5-1.5b-instruct-q2_k.gguf": f"{HF}/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q2_k.gguf",
}
BITNET = ("ggml-model-i2_s.gguf", f"{HF}/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf")
MOE = ("Qwen3-30B-A3B-Q4_K_M.gguf", f"{HF}/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf")
R = {"machine": {}, "versions": {}, "tests": {}, "needle": {}, "ppl": {}, "moe16": {}, "notes": []}
BALLOON = []


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def meminfo(key):
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) // 1024
    return 0


def tree_rss_mb(root):
    pids = {root}
    for _ in range(3):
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


def run(cmd, cwd=None, env=None, timeout=3600, check=False, peak=None):
    p = subprocess.Popen(cmd, cwd=cwd, env=env, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    stop = threading.Event()
    if peak is not None:
        peak["mb"] = 0.0

        def sample():
            while not stop.is_set():
                peak["mb"] = max(peak["mb"], tree_rss_mb(p.pid))
                stop.wait(1.0)

        threading.Thread(target=sample, daemon=True).start()
    lines = []
    deadline = time.time() + timeout
    for line in p.stdout:
        lines.append(line)
        if line.startswith(("Qwen", "qwen", "Llama", "ggml", "  [BeeBit")) or "test result" in line:
            print(line.rstrip(), flush=True)
        if time.time() > deadline:
            p.kill()
            lines.append("\n[timeout]")
            break
    p.wait()
    stop.set()
    out = "".join(lines)
    if check and p.returncode != 0:
        raise RuntimeError(f"failed (rc={p.returncode}): {cmd}\n{out[-3000:]}")
    return subprocess.CompletedProcess(cmd, p.returncode, out, None)


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log(f"download {url}")
    t0, tmp = time.time(), dest.with_suffix(dest.suffix + ".part")
    for attempt in range(8):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "beebit-check"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as r:
                total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1] if have else r.headers.get("Content-Length")
                total = int(total) if total and total.isdigit() else None
                if have and r.status != 206:
                    have = 0
                with open(tmp, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 8 << 20)
            if total is None or tmp.stat().st_size == total:
                break
        except Exception as e:
            log(f"download error ({e}), attempt {attempt + 1}")
            time.sleep(5)
    tmp.rename(dest)
    log(f"downloaded {dest.name}: {dest.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    return dest


def save():
    (OUT / "context_results.json").write_text(json.dumps(R, indent=2))
    L = ["# Long context: BeeBit vs llama.cpp (Kaggle)", "",
         f"Machine: {R['machine'].get('cpu')}, {R['machine'].get('vcpus')} vCPU, {R['machine'].get('ram_mb')} MB RAM, "
         f"`-t {THREADS}`. BeeBit commit {R['versions'].get('beebit_commit')}, llama.cpp {R['versions'].get('llama.cpp')}. "
         f"Tests: {R['tests']}.", "", "## Needle in a haystack", "",
         "One sentence with a secret number at the given depth of a long text (WikiText-2 test lines), greedy answer, "
         "both engines get the same formatted prompt file.", ""]
    for group, g in R["needle"].items():
        L += [f"### {group}", "", "```", *g.get("rows", []), "```", f"result: {g.get('result')}", ""]
    L += ["## Perplexity at -c 4096 (WikiText-2)", "", "| Model | Chunks | BeeBit | llama.cpp |", "|---|---:|---:|---:|"]
    for m, v in R["ppl"].items():
        f = lambda x: f"{x['ppl']:.4f} ± {x['se']:.4f} ({x['secs']:.0f} s)" if x else "n/a"
        L.append(f"| {m} | {v.get('chunks')} | {f(v.get('beebit'))} | {f(v.get('llama'))} |")
    L += ["", "## Qwen3-30B-A3B at 32K context on a simulated 16 GB PC", "", "```", json.dumps(R["moe16"], indent=2), "```"]
    if R["notes"]:
        L += ["", "## Notes", "", *[f"- {n}" for n in R["notes"]]]
    (OUT / "context_report.md").write_text("\n".join(L) + "\n")


def setup():
    info = pathlib.Path("/proc/cpuinfo").read_text(errors="replace")
    R["machine"] = {"cpu": next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "?"),
                    "vcpus": os.cpu_count(), "ram_mb": meminfo("MemTotal"), "swap_mb": meminfo("SwapTotal")}
    src = TMP / "src"
    if src.exists():
        shutil.rmtree(src)
    tars = list(pathlib.Path("/kaggle/input").rglob("beebit_src.tar.gz"))
    if tars:
        src.mkdir(parents=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            R["versions"]["beebit_commit"] = tf.pax_headers.get("comment", "unknown")
            tf.extractall(src)
    else:
        cargos = [p for p in pathlib.Path("/kaggle/input").rglob("Cargo.toml") if "crates" not in p.parts]
        shutil.copytree(cargos[0].parent, src)
        R["versions"]["beebit_commit"] = (src / ".beebit_commit").read_text().strip() if (src / ".beebit_commit").exists() else "dataset"
    for bad in [src / "rust-toolchain.toml", src / "kaggle api.txt"]:
        if bad.exists():
            bad.unlink()
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    if not shutil.which("cargo", path=env["PATH"]):
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env, timeout=600, check=True)
    run("cargo build --release --bin beebit", cwd=src, env=env, timeout=1800, check=True)
    if JOB not in ("all", "qwen3"):
        return src, env
    p = run("cargo test --release", cwd=src, env=env, timeout=3600)
    R["tests"] = {"passed": sum(int(x) for x in re.findall(r"test result: \w+\. (\d+) passed", p.stdout)),
                  "failed": sum(int(x) for x in re.findall(r"(\d+) failed", p.stdout))}
    log(f"cargo test: {R['tests']}")
    return src, env


def llama_cpp():
    tools = TMP / "llama_cpp"
    tools.mkdir(exist_ok=True)
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                                 headers={"User-Agent": "beebit-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        for rel in json.loads(r.read().decode("utf-8")):
            a = next((a for a in rel.get("assets", []) if "ubuntu-x64" in a["name"].lower() and a["name"].endswith(".tar.gz")), None)
            if a:
                break
    with tarfile.open(download(a["browser_download_url"], tools / a["name"]), "r:gz") as tf:
        tf.extractall(tools)
    bins = {b: next(tools.rglob(b)) for b in ["llama-completion", "llama-perplexity"]}
    for b in bins.values():
        os.chmod(b, 0o755)
    R["versions"]["llama.cpp"] = rel["tag_name"]
    lib = f"{bins['llama-completion'].parent}"
    os.environ["LD_LIBRARY_PATH"] = f"{lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    return bins


def needle(group, src, env, models, ctx, depths="0.1,0.5,0.9", llama=None, llama_max=None, peak=None, timeout=4 * 3600, gen=48):
    e = dict(env, BEEBIT_MODELS_DIR=str(MODELS), BEEBIT_NEEDLE_MODELS=",".join(models), BEEBIT_NEEDLE_CTX=ctx,
             BEEBIT_NEEDLE_DEPTHS=depths, BEEBIT_REGRESS_THREADS=str(THREADS), BEEBIT_NEEDLE_VERBOSE="1",
             LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""), BEEBIT_NEEDLE_TEXT=str(NEEDLE_TEXT),
             BEEBIT_NEEDLE_N=str(gen))
    if llama:
        e["BEEBIT_LLAMA_COMPLETION"] = str(llama)
    if llama_max:
        e["BEEBIT_LLAMA_MAX_CTX"] = str(llama_max)
    log(f"needle {group}")
    t0 = time.time()
    p = run("cargo test --release --test context_tests -- --ignored --nocapture", cwd=src, env=e, timeout=timeout, peak=peak)
    rows = [l.strip() for l in p.stdout.splitlines() if re.search(r"depth \d\.\d: BeeBit", l)]
    rows = list(dict.fromkeys(rows))  # each row is printed twice (live and in the summary)
    plan = [l.strip() for l in p.stdout.splitlines() if "[BeeBit" in l and ("MoE" in l or "Context" in l or "expert" in l.lower())]
    R["needle"][group] = {"rows": rows + list(dict.fromkeys(plan))[:6],
                          "result": "pass" if p.returncode == 0 else f"FAIL rc={p.returncode}: " + p.stdout[-1500:],
                          "minutes": round((time.time() - t0) / 60, 1)}
    save()
    return p


def llama_reference(bee, model_name, ctx, chunks):
    """llama.cpp PPL from bench_results/llama_ppl_reference.tsv (WikiText-2), or None."""
    tsv = bee.parents[2] / "bench_results" / "llama_ppl_reference.tsv"
    if not tsv.exists():
        return None
    for line in tsv.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) >= 7 and not line.startswith(("#", "model\t")) and f[0] == model_name and f[1] == "wikitext2" \
                and f[2] == str(ctx) and f[3] == str(chunks):
            return {"ppl": float(f[5]), "se": float(f[6]), "secs": 0.0, "stored": f[4]}
    return None


def ppl(bee, lbins, model, text, chunks):
    res = {"chunks": chunks}
    t0 = time.time()
    p = run([str(bee), "ppl", "-m", str(model), "-f", str(text), "-c", "4096", "--chunks", str(chunks), "-t", str(THREADS),
             "--gpu-layers", "0"], timeout=4 * 3600)
    m = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
    res["beebit"] = {"ppl": float(m.group(1)), "se": float(m.group(2)), "secs": time.time() - t0} if m else None
    ref = llama_reference(bee, model.name, 4096, chunks)
    if ref:
        # Stored llama.cpp value for the same file, text and settings: no need to rerun it.
        res["llama"] = ref
    else:
        t0 = time.time()
        p2 = run([str(lbins["llama-perplexity"]), "-m", str(model), "-f", str(text), "-c", "4096", "--chunks", str(chunks),
                  "-t", str(THREADS), "-ngl", "0"], timeout=4 * 3600)
        m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p2.stdout)
        res["llama"] = {"ppl": float(m.group(1)), "se": float(m.group(2)), "secs": time.time() - t0} if m else None
    if not res["beebit"]:
        R["notes"].append(f"beebit ppl {model.name}: {p.stdout[-800:]}")
    log(f"ppl {model.name}: {res}")
    R["ppl"][model.name] = res
    save()


def balloon_16gb():
    """Simulated 16 GB PC: this process holds the rest of the RAM."""
    size_mb = meminfo("MemTotal") - 16 * 1024
    for _ in range(max(0, size_mb) // 1024):
        b = bytearray(1 << 30)
        b[::4096] = b"\x01" * len(range(0, 1 << 30, 4096))
        BALLOON.append(b)
    R["moe16"]["balloon_mb"] = size_mb
    R["moe16"]["avail_mb_before"] = meminfo("MemAvailable")


def main():
    R["job"] = JOB
    src, env = setup()
    save()
    bee = src / "target" / "release" / "beebit"
    lbins = llama_cpp()
    llama = lbins["llama-completion"]
    global NEEDLE_TEXT
    wt = download(f"{HF}/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", TMP / "wt2.zip")
    with zipfile.ZipFile(wt) as zf:
        zf.extractall(TMP / "wt2")
    wiki = next((TMP / "wt2").rglob("wiki.test.raw"))
    NEEDLE_TEXT = wiki
    jobs = {"qwen3": "Qwen3-1.7B-Q4_K_M.gguf", "qwen25": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "llama": "Llama-3.2-1B-Instruct-Q4_K_M.gguf"}
    for job, name in jobs.items():
        if JOB in ("all", job):
            download(DENSE[name], MODELS / name)
            if not PPL_ONLY:
                needle(f"{name} 8K/16K", src, env, [name], "8192,16384", llama=llama)
                needle(f"{name} 32K", src, env, [name], "32768", depths="0.5", llama=llama)
            if DO_PPL:
                ppl(bee, lbins, MODELS / name, wiki, 4)
    # Families/sizes not covered above: needle at 4K/8K/16K plus PPL at 4096, each vs llama.cpp.
    more = {"llama3b": "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "deepseek": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            "qwen05": "qwen2.5-0.5b-instruct-q4_k_m.gguf"}
    for job, name in more.items():
        if JOB in ("all", "more", job):
            download(DENSE[name], MODELS / name)
            gen = 400 if job == "deepseek" else 48  # R1 thinks before it answers
            if not PPL_ONLY:
                needle(f"{name} 4K/8K/16K", src, env, [name], "4096,8192,16384", llama=llama, gen=gen)
            if DO_PPL:
                ppl(bee, lbins, MODELS / name, wiki, 4)
    if JOB == "lowq":
        for name, url in LOWQ.items():
            try:
                download(url, MODELS / name)
            except Exception as e:  # a missing file must not stop the others
                R["notes"].append(f"{name}: download failed: {e}")
                save()
                continue
            info = run([str(bee), "info", str(MODELS / name)], timeout=600)
            R["notes"].append(f"{name}: " + " | ".join(l.strip() for l in info.stdout.splitlines() if "tensors |" in l or l.startswith(("token_embd", "output.weight"))))
            ppl(bee, lbins, MODELS / name, wiki, 4)
            save()
    if JOB in ("all", "bitnet"):
        download(BITNET[1], MODELS / BITNET[0])
        needle("BitNet 2K/4K (BeeBit only)", src, env, [BITNET[0]], "2048,4096")
    if JOB in ("all", "moe"):
        moe = download(MOE[1], MODELS / MOE[0])
        if DO_PPL:
            ppl(bee, lbins, moe, wiki, 2)
        needle("Qwen3-30B-A3B 8K", src, env, [MOE[0]], "8192", llama=llama)
    if JOB in ("all", "moe16"):
        download(MOE[1], MODELS / MOE[0])
        balloon_16gb()
        peak = {}
        p = needle("Qwen3-30B-A3B 32K on 16 GB", src, env, [MOE[0]], "32768", depths="0.5", peak=peak, timeout=5 * 3600)
        R["moe16"].update({"peak_rss_mb": round(peak.get("mb", 0)), "rc": p.returncode,
                           "swap_used_mb": meminfo("SwapTotal") - meminfo("SwapFree")})
        save()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        R["notes"].append(f"aborted: {ex!r}"[:3000])
        save()
        raise
