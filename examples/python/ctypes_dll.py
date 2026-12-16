"""Python ctypes example calling `beebit.dll` / `libbeebit.so` / `libbeebit.dylib` directly (zero dependencies)."""
import ctypes
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.name == "nt":
    LIB_NAME = "beebit.dll"
elif sys.platform == "darwin":
    LIB_NAME = "libbeebit.dylib"
else:
    LIB_NAME = "libbeebit.so"
DEFAULT_LIB = os.path.join(ROOT, "target", "release-dll", LIB_NAME)

lib_path = os.environ.get("BEEBIT_LIB", DEFAULT_LIB)
model_path = sys.argv[1] if len(sys.argv) > 1 else r"D:\models\Qwen3-0.6B-Q4_0.gguf"
prompt = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"

lib = ctypes.CDLL(lib_path)

CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p)

lib.beebit_load.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
lib.beebit_load.restype = ctypes.c_void_p

lib.beebit_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int32]
lib.beebit_tokenize.restype = ctypes.c_int32

lib.beebit_generate.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int32,
    ctypes.c_float,
    ctypes.c_uint64,
    ctypes.c_int32,
    CB_TYPE,
    ctypes.c_void_p,
]
lib.beebit_generate.restype = ctypes.c_int32

lib.beebit_free.argtypes = [ctypes.c_void_p]
lib.beebit_free.restype = None

lib.beebit_last_error.argtypes = []
lib.beebit_last_error.restype = ctypes.c_char_p

handle = lib.beebit_load(model_path.encode("utf-8"), 6, 512, 0)
if not handle:
    raise RuntimeError(f"beebit_load failed: {lib.beebit_last_error().decode('utf-8', 'replace')}")

try:
    n_tok = lib.beebit_tokenize(handle, prompt.encode("utf-8"), None, 0)
    buf = (ctypes.c_uint32 * n_tok)()
    lib.beebit_tokenize(handle, prompt.encode("utf-8"), buf, n_tok)
    print(f"Prompt tokens ({n_tok}): {list(buf)}")

    pieces = []

    @CB_TYPE
    def on_token(ptr, length, _user):
        chunk = ctypes.string_at(ptr, length).decode("utf-8", "replace")
        pieces.append(chunk)
        print(chunk, end="", flush=True)
        return 0

    print(prompt, end="", flush=True)
    generated = lib.beebit_generate(handle, prompt.encode("utf-8"), 16, 0.0, 0, 0, on_token, None)
    print(f"\n[generated {generated} tokens via {os.path.basename(lib_path)}]")
    if generated < 0:
        raise RuntimeError(lib.beebit_last_error().decode("utf-8", "replace"))
finally:
    lib.beebit_free(handle)
