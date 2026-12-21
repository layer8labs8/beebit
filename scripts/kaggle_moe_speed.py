#!/usr/bin/env python3
"""
MoE decode speed A/B on one Kaggle machine, same binary: an environment switch turns one change
off (A) and on (B), runs alternate A, B, A, B, ... and the report gives medians, the per-token
profile (`BEEBIT_PROFILE=1`) and perplexity with the switch off and on (must be identical).

Helpers (source, build, download) come from `scripts/kaggle_context.py` in the source dataset.
"""

import importlib.util
import json
import pathlib
import re
import statistics

SWITCH = "BEEBIT_MOE_ROUTER_SPLIT"  # "0" = A (off), "1" = B (on)
REPS = 3

spec = importlib.util.spec_from_file_location(
    "ctx", next(p for p in pathlib.Path("/kaggle/input").rglob("kaggle_context.py")))
ctx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctx)
ctx.JOB = "speed"  # skips the full test run in setup()


def bench(bee, model, on):
    env = dict(ctx.os.environ, BEEBIT_PROFILE="1", **{SWITCH: "1" if on else "0"})
    p = ctx.run([str(bee), "bench", "-m", str(model), "-p", "512", "-n", "128", "-t", str(ctx.THREADS),
                 "--gpu-layers", "0", "-r", "1"], env=env, timeout=3600)
    pp = re.search(r"pp512\s*\|\s*([0-9.]+)", p.stdout)
    tg = re.search(r"tg128\s*\|\s*([0-9.]+)", p.stdout)
    prof = [l for l in p.stdout.splitlines() if "[BeeBit Profile]" in l]
    return {"pp512": float(pp.group(1)) if pp else None, "tg128": float(tg.group(1)) if tg else None,
            "profile": prof[-1] if prof else None, "tail": None if tg else p.stdout[-1500:]}


def ppl(bee, model, wiki, on):
    env = dict(ctx.os.environ, **{SWITCH: "1" if on else "0"})
    p = ctx.run([str(bee), "ppl", "-m", str(model), "-f", str(wiki), "-c", "512", "--chunks", "3",
                 "-t", str(ctx.THREADS), "--gpu-layers", "0"], env=env, timeout=3600)
    m = re.search(r"PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
    return m.group(0) if m else p.stdout[-800:]


def main():
    R = {"switch": SWITCH, "runs": [], "ppl": {}}
    src, env = ctx.setup()
    R["machine"] = ctx.R["machine"]
    R["commit"] = ctx.R["versions"].get("beebit_commit")
    bee = src / "target" / "release" / "beebit"
    model = ctx.download(ctx.MOE[1], ctx.MODELS / ctx.MOE[0])
    wt = ctx.download(f"{ctx.HF}/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", ctx.TMP / "wt2.zip")
    ctx.zipfile.ZipFile(wt).extractall(ctx.TMP / "wt2")
    wiki = next((ctx.TMP / "wt2").rglob("wiki.test.raw"))
    bench(bee, model, True)  # warm the page cache
    for i in range(REPS):
        for on in (False, True):
            r = bench(bee, model, on)
            r["on"] = on
            R["runs"].append(r)
            ctx.log(f"{SWITCH}={'1' if on else '0'}: {r}")
            (ctx.OUT / "speed_results.json").write_text(json.dumps(R, indent=2))
    for on in (False, True):
        R["ppl"]["on" if on else "off"] = ppl(bee, model, wiki, on)
    med = lambda on, k: statistics.median([r[k] for r in R["runs"] if r["on"] == on and r[k]] or [0])
    R["median"] = {s: {k: med(on, k) for k in ("pp512", "tg128")} for s, on in (("off", False), ("on", True))}
    (ctx.OUT / "speed_results.json").write_text(json.dumps(R, indent=2))
    L = [f"# MoE speed A/B: {SWITCH}", "", f"{R['machine']}, commit {R['commit']}, Qwen3-30B-A3B Q4_K_M, -t {ctx.THREADS}", "",
         "| | pp512 | tg128 |", "|---|---:|---:|",
         *[f"| {s} | {v['pp512']:.2f} | {v['tg128']:.2f} |" for s, v in R["median"].items()], "",
         f"PPL off: {R['ppl']['off']}", f"PPL on: {R['ppl']['on']}", "", "Profiles:", "",
         *[f"- {'on ' if r['on'] else 'off'}: {r['profile']}" for r in R["runs"]]]
    (ctx.OUT / "speed_report.md").write_text("\n".join(L) + "\n")
    ctx.log("done")


main()
