#!/usr/bin/env python3
"""Compile translated kernel sources with NVRTC (the CUDA run-time compiler). No GPU is needed.

  cargo run --release -- dump-kernels -p kernels-out
  pip install nvidia-cuda-nvrtc-cu12
  python3 tools/nvrtc_check.py kernels-out/*.cuda.cu

Prints the number of kernels (PTX entry points) of each file, or the compiler errors.
"""
import ctypes, glob, os, sys, time

def find_nvrtc():
    cands = [os.environ.get("INK_NVRTC", "")]
    for base in sys.path + ["/usr/local/cuda/lib64"]:
        cands += sorted(glob.glob(os.path.join(base, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*")))
        cands += sorted(glob.glob(os.path.join(base, "libnvrtc.so*")))
    for c in cands:
        if c and os.path.isfile(c) and "builtins" not in c and ".alt." not in c:
            return c
    return "libnvrtc.so"

def compile_file(lib, path, opts):
    src = open(path, "rb").read()
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, os.path.basename(path).encode(), 0, None, None)
    assert rc == 0, f"nvrtcCreateProgram: {rc}"
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    t0 = time.time()
    rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    text = log.value.decode(errors="replace")
    if rc != 0:
        errs = [l for l in text.splitlines() if "error" in l]
        print(f"{path}: FAILED ({len(errs)} errors)")
        for l in errs[:40]:
            print("   ", l[:300])
        return False
    lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
    ptx = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetPTX(prog, ptx)
    entries = ptx.value.count(b".visible .entry")
    print(f"{path}: OK, {entries} kernels, {n.value >> 10} KiB of PTX, {time.time() - t0:.1f} s")
    if os.environ.get("INK_KEEP_PTX"):
        open(path + ".ptx", "wb").write(ptx.value)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return True

def main():
    lib = ctypes.CDLL(find_nvrtc())
    opts = ["--std=c++17", "--device-as-default-execution-space", "--disable-warnings"] + os.environ.get("INK_KERNEL_FLAGS", "").split()
    ok = all([compile_file(lib, p, opts) for p in sys.argv[1:]])
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
