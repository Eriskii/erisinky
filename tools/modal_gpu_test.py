"""Run tools/gpu_test.sh on a rented NVIDIA GPU with Modal (https://modal.com).

    pip install modal && modal token new
    modal run tools/modal_gpu_test.py                      # T4, 16 GB
    modal run tools/modal_gpu_test.py --vram "15 12"       # also act as a 12 GB card
    INK_MODAL_GPU=L4 modal run tools/modal_gpu_test.py     # another GPU type

The job uploads this checkout, builds it, downloads Inkling-2-Mini-Q4_K_M.gguf from Hugging Face
into a Modal volume (kept between runs) and prints the test log. A T4 run takes about 20 minutes
the first time (most of it is the 16.3 GiB download and the kernel compilation).
This costs money on the Modal account: about USD 0.60 per hour for a T4.

Note: this script was written without a Modal account that can start GPU jobs, so it has not run yet.
"""
import os
import subprocess

import modal

GPU = os.environ.get("INK_MODAL_GPU", "T4")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("curl", "build-essential", "ca-certificates")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "INKLING_MODELS_DIR": "/models", "CARGO_TARGET_DIR": "/cache/target", "XDG_CACHE_HOME": "/cache/xdg"})
    .add_local_dir(ROOT, "/src", ignore=["target", "models", ".git", "third_party", "kernels-out"])
)
app = modal.App("inkling-gpu-test")
models = modal.Volume.from_name("inkling-models", create_if_missing=True)
cache = modal.Volume.from_name("inkling-build-cache", create_if_missing=True)


@app.function(gpu=GPU, image=image, timeout=3 * 3600, volumes={"/models": models, "/cache": cache}, memory=32768, cpu=8)
def gpu_test(vram: str = "") -> int:
    env = dict(os.environ)
    if vram:
        env["VRAM"] = vram
    subprocess.run("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv", shell=True)
    # the tests write nothing into the checkout; copy it so cargo can use a writable directory
    subprocess.run("rm -rf /work && cp -r /src /work", shell=True, check=True)
    rc = subprocess.run("bash tools/gpu_test.sh", shell=True, cwd="/work", env=env).returncode
    models.commit()
    cache.commit()
    return rc


@app.local_entrypoint()
def main(vram: str = ""):
    rc = gpu_test.remote(vram)
    print("exit code", rc)
    raise SystemExit(rc)
