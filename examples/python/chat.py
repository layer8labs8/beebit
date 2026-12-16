"""Minimal Python client for `beebit serve` (zero external dependencies)."""
import json
import sys
import urllib.request

URL = "http://127.0.0.1:11434/v1/chat/completions"
prompt = " ".join(sys.argv[1:]) or "What is 2 + 2? Reply with just the number."

body = json.dumps({
    "model": "beebit",
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0.0,
    "max_tokens": 64,
}).encode("utf-8")

req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as resp:
    data = json.loads(resp.read().decode("utf-8"))

print(data["choices"][0]["message"]["content"])
stats = data.get("beebit_stats", {})
if stats:
    print(f"\n[{stats.get('tok_s', 0):.1f} tok/s | TTFT {stats.get('ttft_ms', 0):.1f} ms]")
