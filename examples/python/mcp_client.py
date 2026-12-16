"""Minimal zero-dependency Python client speaking JSON-RPC 2.0 to `beebit mcp` over stdio."""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.environ.get("BEEBIT_BIN") or os.path.join(
    ROOT, "target", "release", "beebit.exe" if os.name == "nt" else "beebit"
)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b"


def send_rpc(proc, req_id, method, params=None):
    payload = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        payload["id"] = req_id
    if params is not None:
        payload["params"] = params
    line = json.dumps(payload) + "\n"
    proc.stdin.write(line.encode("utf-8"))
    proc.stdin.flush()
    if req_id is None:
        return None
    raw = proc.stdout.readline().decode("utf-8").strip()
    if not raw:
        raise RuntimeError(f"Empty EOF response from `beebit mcp` for {method}")
    resp = json.loads(raw)
    if "error" in resp:
        raise RuntimeError(f"MCP error on {method}: {resp['error']}")
    return resp


proc = subprocess.Popen(
    [BIN, "mcp", "-t", "6"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    cwd=ROOT,
)

try:
    init = send_rpc(
        proc,
        1,
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "beebit-python-mcp-smoke", "version": "1.0"},
        },
    )
    info = init["result"]["serverInfo"]
    print(f"[1] initialize OK: {info['name']} v{info['version']} (proto={init['result']['protocolVersion']})")

    send_rpc(proc, None, "notifications/initialized", {})
    ping = send_rpc(proc, "ping-1", "ping", {})
    assert ping["result"] == {}
    print("[2] notifications/initialized + ping OK")

    tools = send_rpc(proc, 2, "tools/list", {})
    tool_names = [t["name"] for t in tools["result"]["tools"]]
    print(f"[3] tools/list ({len(tool_names)}): {tool_names}")

    listed = send_rpc(proc, 3, "tools/call", {"name": "beebit_list_models", "arguments": {}})
    print("[4] beebit_list_models:\n" + listed["result"]["content"][0]["text"])

    tok = send_rpc(
        proc,
        4,
        "tools/call",
        {"name": "beebit_tokenize", "arguments": {"model": MODEL, "text": "The capital of France is"}},
    )
    print("[5] beebit_tokenize:\n" + tok["result"]["content"][0]["text"])

    gen = send_rpc(
        proc,
        5,
        "tools/call",
        {
            "name": "beebit_generate",
            "arguments": {
                "model": MODEL,
                "prompt": "What is 2 + 2? Reply with just the number.",
                "max_tokens": 32,
                "temperature": 0.0,
            },
        },
    )
    assert not gen["result"].get("isError", False), gen
    parts = [c["text"] for c in gen["result"]["content"]]
    print("[6] beebit_generate reply:\n" + parts[0])
    print("    " + parts[1])

    unloaded = send_rpc(proc, 6, "tools/call", {"name": "beebit_unload", "arguments": {}})
    print("[7] beebit_unload: " + unloaded["result"]["content"][0]["text"])
finally:
    if proc.stdin:
        proc.stdin.close()
    proc.wait(timeout=15)
