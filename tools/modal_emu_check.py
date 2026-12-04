"""Check a change to the kernels or to the runtime header without a GPU, on a Modal CPU container:

  1. build with the CPU emulator (`--features emu`) and run `gpu-selftest` in it;
  2. `bench-mm` in the emulator with the tensor multiply as it is and with the generic loop (INK_MM_VARIANT=0):
     the two result hashes must be equal;
  3. compile the translated kernels with NVRTC (the CUDA run-time compiler): `--nvrtc selftest` or `--nvrtc all`.

    modal run tools/modal_emu_check.py                 # the local checkout, as it is on disk
    modal run tools/modal_emu_check.py --nvrtc all     # also the main library (about 3 minutes more)
"""
import os
import subprocess

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = ["target", ".git", "kernels-out", "third_party", "models", "**/*.gguf"]

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("curl", "git", "build-essential", "ca-certificates")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .pip_install("nvidia-cuda-nvrtc-cu12")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "CARGO_HOME": "/cache/cargo", "RUSTUP_HOME": "/root/.rustup",
          "CARGO_PROFILE_RELEASE_LTO": "off", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16", "CARGO_PROFILE_RELEASE_DEBUG": "0"})
    .add_local_dir(ROOT, "/src/engine", ignore=SKIP)
)
app = modal.App("inkling-emu-check")
cache = modal.Volume.from_name("inkling-build-cache", create_if_missing=True)


@app.function(image=image, cpu=16, memory=32768, timeout=3600, volumes={"/cache": cache})
def check(nvrtc: str) -> tuple[bool, str]:
    log, ok = [], True

    def sh(title, cmd, env=None, tail=40):
        nonlocal ok
        r = subprocess.run(cmd, shell=True, cwd="/work", text=True, capture_output=True, env={**os.environ, **(env or {})})
        out = [l for l in (r.stdout + r.stderr).split("\n") if l.strip() and not l.lstrip().startswith(("Compiling", "Downloading", "Downloaded", "Updating", "Locking"))]
        log.append(f"===== {title} (exit {r.returncode})\n" + "\n".join(out[-tail:]))
        ok = ok and r.returncode == 0
        return r.returncode == 0, "\n".join(out)

    subprocess.run("rm -rf /work && cp -r /src/engine /work", shell=True, check=True)
    emu = {"INK_BACKEND": "emu", "INK_BENCH_T": "40", "INK_BENCH_R": "128", "INK_BENCH_K": "96", "INK_BENCH_REPS": "1"}
    hashes = {}
    for variant, extra in (("as it is", {}), ("generic loop", {"CXXFLAGS": "-DINK_MM_VARIANT=0"})):
        tdir = "/cache/target-emu" + ("" if not extra else "-v0")
        built, _ = sh(f"build, emulator, tensor multiply: {variant}", "cargo build --release --features emu 2>&1 | tail -5", {**extra, "CARGO_TARGET_DIR": tdir}, tail=8)
        if not built:
            break
        if not extra:
            sh("gpu-selftest in the emulator", f"{tdir}/release/inkling gpu-selftest", emu, tail=20)
        good, out = sh(f"bench-mm in the emulator, tensor multiply: {variant}", f"{tdir}/release/inkling bench-mm", emu, tail=4)
        hashes[variant] = [w for w in out.replace(",", " ").split() if len(w) == 16 and all(c in "0123456789abcdef" for c in w)][-1:] if good else []
    if len(hashes) == 2:
        same = hashes["as it is"] == hashes["generic loop"] and hashes["as it is"]
        log.append(f"===== result hashes: {hashes} -> {'EQUAL' if same else 'DIFFERENT'}")
        ok = ok and bool(same)
    if nvrtc != "none" and os.path.exists("/cache/target-emu/release/inkling"):
        sh("dump the translated kernels", "rm -rf /tmp/k && /cache/target-emu/release/inkling dump-kernels -p /tmp/k && ls /tmp/k", tail=14)
        files = "/tmp/k/selftest.cuda.cu" if nvrtc == "selftest" else "/tmp/k/selftest.cuda.cu /tmp/k/main_ff1024.cuda.cu"
        sh("NVRTC compile", f"python3 tools/nvrtc_check.py {files}", tail=30)
    cache.commit()
    return ok, "\n".join(log)


@app.local_entrypoint()
def main(nvrtc: str = "selftest"):
    ok, log = check.remote(nvrtc)
    print(log)
    print("ALL OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)
