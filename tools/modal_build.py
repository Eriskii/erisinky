"""Build the Linux x86-64 `inkling` binary on Modal (CPU only) and bring it back as one archive:
target/release/inkling + ref/ + tools/. The archive is what a GPU pod needs besides the model files.

    modal run tools/modal_build.py --ref BRANCH --repo https://github.com/OWNER/erisinky --out inkling-linux.tar.gz

The build needs no GPU SDK, so one binary serves every pod: see tools/runpod_gpu_test.py, which sends the
archive to a pod instead of building there (a build on the pod needs the Rust toolchain and the compiler
packages first; on one host that took 8 minutes, against 45 seconds with the archive).

Ubuntu 22.04 (glibc 2.35), so the binary runs in the nvidia/cuda:*-ubuntu22.04 images and newer.
"""
import subprocess

import modal

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("curl", "git", "build-essential", "ca-certificates")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "CARGO_HOME": "/cache/cargo", "CARGO_TARGET_DIR": "/cache/target", "RUSTUP_HOME": "/root/.rustup"})
)
app = modal.App("inkling-build")
cache = modal.Volume.from_name("inkling-build-cache", create_if_missing=True)


@app.function(image=image, cpu=16, memory=16384, timeout=1800, volumes={"/cache": cache})
def build(ref: str, repo: str) -> tuple[str, bytes]:
    def sh(cmd, **kw):
        return subprocess.run(cmd, shell=True, check=True, text=True, capture_output=True, **kw).stdout

    sh("rm -rf /work && git clone -q --depth 1 -b %s %s /work" % (ref, repo))
    commit = sh("git log -1 --format='%h %s'", cwd="/work").strip()
    r = subprocess.run("cargo build --release 2>&1 | tail -4", shell=True, cwd="/work", text=True, capture_output=True)
    print(r.stdout)
    sh("mkdir -p /out/target/release && cp /cache/target/release/inkling /out/target/release/inkling && strip /out/target/release/inkling"
       " && cp -r /work/ref /work/tools /out/ && echo '%s' > /out/COMMIT" % commit.replace("'", ""))
    print(sh("ls -la /out/target/release/inkling && ldd /out/target/release/inkling"))
    sh("tar czf /tmp/inkling-linux.tar.gz -C /out .")
    cache.commit()
    return commit, open("/tmp/inkling-linux.tar.gz", "rb").read()


@app.local_entrypoint()
def main(ref: str = "main", repo: str = "https://github.com/Eriskii/erisinky", out: str = "inkling-linux.tar.gz"):
    commit, data = build.remote(ref, repo)
    open(out, "wb").write(data)
    print(f"built {commit}: {len(data) / 1e6:.1f} MB -> {out}")
