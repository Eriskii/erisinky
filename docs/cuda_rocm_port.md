# CUDA and ROCm port

The engine was written for Metal 4 on Apple Silicon. This document describes the port to NVIDIA
GPUs (CUDA) and AMD GPUs (ROCm / HIP) on Linux: how to build and run it, how it handles cards
with 12 GB to 16 GB of memory, how it works, and what was tested.

## Quick start

```sh
cargo build --release                       # no GPU SDK is needed to build

./target/release/inkling gpu-selftest       # 12 backend checks, no model file needed
./target/release/inkling check-tokens       # argmax parity with llama.cpp (ref/haiku.tokens)
./target/release/inkling run --slow -p "Write a haiku about the sea."
```

Run-time requirements:

| GPU | Libraries the binary loads at run time |
|---|---|
| NVIDIA | `libcuda.so.1` (the driver) and `libnvrtc.so` (CUDA toolkit, or `pip install nvidia-cuda-nvrtc-cu12`) |
| AMD | `libamdhip64.so` and hiprtc (ROCm 5.7 or later; ROCm 7.2 was used for the compile checks) |

The binary chooses CUDA first, then HIP. Set `INK_BACKEND=cuda`, `hip` or `emu` to force one.
The first run compiles the kernels (about 2 minutes) and stores the result in
`~/.cache/inkling/kernels/`.

Options and environment variables:

| Name | Meaning |
|---|---|
| `--vram GB` (or `INK_VRAM=GB`) | GPU memory the engine may use. Default: the free memory of the device |
| `-c N` | Context length. The K/V cache for the full context is reserved before the expert pool is sized |
| `INK_CHUNK=N` | Prefill batch in tokens (default 1024 on CUDA / ROCm, 4096 on Apple Silicon) |
| `INK_DEVICE=N` | GPU ordinal |
| `INK_CUDA=path`, `INK_NVRTC=path`, `INK_HIP=path` | Explicit path of the CUDA driver library / the run-time compiler / the HIP runtime library |
| `INK_KERNEL_FLAGS="..."` | Extra flags for the kernel compiler |
| `INK_NO_KERNEL_CACHE=1` | Compile the kernels on every start |
| `INK_XPOOL_LOG=1` | Print one line per expert-pool fault |
| `INK_GPU_DEBUG=1` | Wait after every kernel launch and check every bound buffer first. A kernel that fails is named with its buffers (slow; for driver problems) |

## Cards with 12 GB to 16 GB

`Inkling-2-Mini-Q4_K_M.gguf` is 16.3 GiB. On Apple Silicon the file is one zero-copy buffer. A
discrete GPU cannot do that, and a 12 GB or 16 GB card cannot hold the file at all.

The model is a mixture of experts: 24 layers with 128 experts each, and one token uses 8 experts
per layer. The experts are 94% of the file:

| Part | Size |
|---|---:|
| Dense weights (embedding, attention, output head) | 1.08 GiB |
| Experts, layers 0-5 and 18-23 (`gate/up` Q4_K + `down` Q8_0), 5.5 MiB per expert | 8.3 GiB |
| Experts, layers 6-17 (`gate/up` Q4_K + `down` Q5_0), 4.6 MiB per expert | 6.9 GiB |

So the port keeps the dense weights on the GPU and keeps the experts in a **pool with a byte
budget**:

- pool budget = `--vram` minus the dense weights minus the K/V cache and prefill arena for the
  full context;
- an expert is loaded from the memory-mapped file when a kernel first needs it;
- when the pool is full, the expert that was not used for the longest time is replaced (a clock
  policy; the kernels set a use bit per expert);
- the result is exact. In the emulator a run with 9% of the experts in the pool (1,205 faults,
  3,764 evictions) produced logits that are bit-identical to a run with all weights resident.

Pool sizes for a given budget with the default context (`-c 16384`) and prefill batch (1024 tokens);
the K/V cache, prefill arena and staging take 1.23 GiB:

| Card | Budget (`--vram`) | Expert pool | Share of the 3,072 experts |
|---|---:|---:|---:|
| 24 GB | 23.5 GiB | 15.2 GiB | 100% |
| 16 GB | 15.2 GiB | 12.9 GiB | 86% |
| 12 GB | 11.5 GiB | 9.2 GiB | 61% |
| 8 GB | 7.5 GiB | 5.2 GiB | 35% |

The engine prints the actual numbers when it loads. With a smaller pool more tokens wait for an
expert load (about 5 MiB from the page cache per expert). A larger context or prefill batch leaves
less for the pool; `-c` and `INK_CHUNK` are the knobs. The host needs enough free memory for the
operating system to keep the model file in the page cache (16 GiB or more is best).

## How it works

### One kernel source for three compilers

The Metal kernels (`src/*.metal`, 26,000 lines) stay the single source. Nothing is rewritten by hand.

1. `src/msl2c.rs` translates Metal Shading Language to plain C++ when a kernel library is loaded:
   - a kernel signature with `[[buffer(N)]]` and thread-position attributes becomes a function
     that takes one pointer to a "bind block" (the Metal buffer table);
   - address-space qualifiers are removed; `threadgroup` declarations become shared memory;
   - `template [[host_name(..)]] kernel void k<..>(..);` becomes a wrapper kernel;
   - `matmul2d<matmul2d_descriptor(..), E>` becomes a template argument list.
2. `src/gpu/rt/ink_rt.h` supplies the Metal standard library for the target: vector types, fp16,
   32-lane simdgroup reductions and shuffles, barriers, atomics, 8x8 simdgroup matrices and the
   Metal 4 tensor `matmul2d` operations. A simdgroup is always 32 consecutive threads, on NVIDIA
   (warp = 32) and on AMD (shuffles limited to 32-lane halves of a 64-lane wavefront).
3. The result is compiled by NVRTC (CUDA), by hiprtc (ROCm), or by the host C++ compiler for the
   CPU emulator.

### Backend (`src/gpu/`)

`src/gpu/mod.rs` has the same API as `src/metal.rs`, so the engine code is the same on all
platforms (`crate::metal` is the Metal backend on macOS and this backend elsewhere).

- `cudalike.rs`: one driver for CUDA and HIP. It loads the vendor libraries with `dlopen`, so one
  binary runs on both and the build needs no SDK. A command buffer becomes a list of launches on
  one stream; the bind blocks and `setBytes` data go to the device in one copy per commit. CUDA
  limits a grid to 65,535 in y and z, so a larger dispatch becomes several launches; the kernels
  get the offset of their part.
- Every host-to-device copy runs in the stream (`cuMemcpyHtoDAsync` / `hipMemcpyHtoDAsync`). A plain
  `cuMemcpyHtoD` may return before the data is on the device, and it is not ordered with a
  non-blocking stream: on a Tesla T4 the first kernel of a model run started before its bind block
  had arrived and read zero addresses (CUDA error 700). The staging data goes through a
  page-locked host copy of the staging ring, so the stream copy does not wait for kernels that
  still run. A zero fill of a new buffer waits for the device for the same reason.
- Buffers from `Gpu::buffer` are CPU and GPU visible (managed memory), like Metal shared buffers.
  `Gpu::buffer_dev` gives device memory (the weight image uses it); `Gpu::read` / `Gpu::write`
  copy explicitly.
- `emu.rs` + `rt/ink_emu.cpp` (cargo feature `emu`): the same translated kernels run on the CPU
  with the GPU execution model (grid, blocks, 32-thread simdgroups as fibers, shared memory,
  barriers, shuffles). It reports shuffles that read a lane that is not at the same shuffle,
  which is undefined on a real GPU. It is slow (about 0.2 tokens per second) and exists for tests.

### Expert pool faults (`src/gpu/xpool.rs`)

Kernels take every expert address through the macro `INK_XW` (the identity on Metal).

1. A kernel that needs an expert that is not in the pool writes the expert id to a small record
   list and sets a fault flag to its launch number.
2. Every kernel checks the flag when it starts and returns at once if it is set. So device state
   stays as it was before the kernel that faulted.
3. When the host next waits for the queue it sees the flag, loads the missing experts, clears the
   flag and runs the launches again from the one that faulted.

Kernels that update state in place (the decode `down` kernels shift the conv state) check all
their experts before they change anything (`INK_XGUARD`). The other expert kernels only write
outputs, so they can run again safely.

## Tests

### Real GPU: NVIDIA Tesla T4 (16 GB), CUDA

Model: `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (7.74 GiB) from
`jakemannix/Inkling-2-Mini-Compressed-GGUF`. Driver 620.73.04, 14.6 GiB free. The dense weights take
1.09 GiB, the expert pool 6.67 GiB (all 3,072 experts), the reserve 1.23 GiB: about 9 GiB in total,
so this model is fully resident on a 12 GB card.

| Test | Result |
|---|---|
| `gpu-selftest` | 12 of 12 pass |
| Accumulator tests (`cargo test`) | 2 of 2 pass |
| Decode, 61 tokens, cold pool | 4.8 s; 1,156 faults repaired; logit hash `8403c064a3b8860a` |
| Same decode with `--vram 6` (pool 3.68 GiB, 55% of the experts, 613 evictions) | same logit hash |
| Prefill of 40 tokens + decode (`INK_PF=40`) | completes; 19/21 agreement with the stock-model reference (a different model) |
| Speculative verify path against decode (`INK_VT=8`, 32 positions) | argmax 32/32 |
| `run --slow` / `run` (fast mode) | 19.7 / 18.9 tokens/s, coherent text |
| `bench`, exact path, 2,394-token prompt | prefill 53 tokens/s, decode 28.4 tokens/s |
| `bench --fast` | prefill 36 tokens/s, decode 25.5 tokens/s |

The first 24 tokens of `run --slow` are the same text on the T4 and in the emulator. The emulator gives
31/32 in the verify test where the T4 gives 32/32: at position 18 the two best tokens are 0.2 apart
in the emulator, and the verify path and the decode path differ by up to 1.4 per logit (different
kernels, different order of the sums). This explanation is not confirmed: the per-position output of
the T4 was not compared yet (`docs/HANDOFF.md`).

Where the time goes on the T4, and where to tune: [`cuda_tuning.md`](cuda_tuning.md).

Not run on the T4 yet: the complete `tools/gpu_test.sh` with the compressed model reference
(`MODEL=... REF=ref/haiku.ff1024-healed-q2k`), the Q3_K model with `--vram 12`, and the stock `Q4_K_M`
model with a 12 GB budget. Two jobs for these were started; their results are not read.

### Emulator, compilers and mock drivers

These tests ran before a GPU was available:

| Test | Result |
|---|---|
| `gpu-selftest` in the emulator | 12 of 12 pass |
| Decode, `check-tokens --ref ref/haiku` (emulator, real `Q4_K_M` weights) | argmax parity with llama.cpp 39/39 |
| Prefill of 40 tokens + decode (`INK_PF=40`), portable GEMM kernels | parity 21/21 |
| Prefill of 40 tokens + decode, tensor kernels (the default path) | parity 21/21 |
| Speculative verify path against decode (`check-verify-tokens`, batches of 1, 4 and 8) | argmax 16/16; batch sizes 1 and 8 give the same values |
| `check-spec -n 10` (DSpark drafter + verify + rejection sampling, the `--fast` machinery; dense and sparse K/V engines) | passed: speculative output equals the exact verifier chain 10/10 on both; 87.5% of the drafted tokens accepted |
| 3 GiB budget (9% of the experts resident), decode | parity, logits bit-identical to the full run |
| Shuffles with missing lanes in all emulator runs | 0 |
| All kernels compile with NVRTC 12.9 | 360 + 60 kernels |
| All kernels compile with ROCm 7.2.4 clang for gfx1030, gfx1100, gfx1201 | 360 + 60 kernels |
| `gpu-selftest` through the CUDA driver code: mock driver library + the real NVRTC in the process | 12 of 12 pass |
| `gpu-selftest` through the HIP driver code: mock HIP runtime + the real hiprtc (ROCm 7.2.4) in the process | 12 of 12 pass |
| Real model through the CUDA driver code (mock driver, real NVRTC), weight image, 3 GiB budget | parity; 1,200 faults; logits bit-identical to the emulator run |
| Default `run` (fast mode: DSpark + WS3P + L17-Coda) with the weight image and an 8 GiB budget (42% of the experts) | completes; coherent text |
| HIP and hiprtc function signatures compared with the ROCm 7.2.4 headers | all match |
| `cargo check --target aarch64-apple-darwin` (the Metal build, Rust side) | compiles |

The mock driver (`tools/mock_cuda`) is a stand-in for `libcuda` / `libamdhip64` that runs each launch
in the emulator. With it the code in `cudalike.rs` runs end to end without a GPU: library loading,
run-time compilation with the vendor compiler, the kernel cache, staging, the launch log, indirect
dispatch, fault repair and replay.

Not tested: a run on a real AMD GPU (the HIP path is compile-tested with ROCm 7.2.4 and run against a
mock runtime only), and the stock model on a real NVIDIA GPU. The
changed Metal sources (the `INK_XW` macro, the new `selftest.metal`) were not compiled on a Mac. What
the mock cannot show is how the real drivers behave (managed memory, asynchronous execution, memory
limits). Start with `inkling gpu-selftest` on new hardware.

How to repeat the tests:

```sh
# emulator (needs a C++17 compiler)
cargo build --release --features emu
INK_BACKEND=emu ./target/release/inkling gpu-selftest
INK_BACKEND=emu ./target/release/inkling check-tokens --ref ref/haiku
INK_BACKEND=emu INK_PF=40 ./target/release/inkling check-tokens --ref ref/haiku
INK_BACKEND=emu INK_VT=8 ./target/release/inkling check-verify-tokens --ref ref/haiku -n 16
INK_BACKEND=emu INK_WIMAGE=1 INK_VRAM=3 INK_CHUNK=256 ./target/release/inkling check-tokens -c 4096 -n 26

# kernel compile checks without a GPU
./target/release/inkling dump-kernels -p kernels-out
python3 tools/nvrtc_check.py kernels-out/*.cuda.cu
ROCM_PATH=/opt/rocm tools/hip_check.sh kernels-out/*.hip.cpp

# the CUDA and HIP driver code without a GPU (mock driver + the real vendor compilers)
tools/mock_cuda/build.sh
RUSTFLAGS="-C link-arg=-rdynamic" cargo build --release --features emu
INK_BACKEND=cuda INK_CUDA=tools/mock_cuda/out/libmockcuda.so ./target/release/inkling gpu-selftest
INK_BACKEND=hip INK_HIP=tools/mock_cuda/out/libmockcuda.so LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/llvm/lib \
  INK_KERNEL_FLAGS=--offload-arch=gfx1100 ./target/release/inkling gpu-selftest

# a real GPU
tools/gpu_test.sh                           # or: modal run tools/modal_gpu_test.py
```

## Limits

- Linux only (the engine uses `mmap` and POSIX file calls).
- Buffers that the CPU also reads (K/V cache, activation arena, conv state) are managed memory
  (`cuMemAllocManaged` / `hipMallocManaged`). NVIDIA moves such pages to the side that uses them.
  ROCm does the same only on GPUs and kernels with HMM support; on other AMD cards managed memory
  stays in host memory and every kernel access crosses the bus. That is correct but slow. The fix is
  to keep these buffers in device memory and copy explicitly at the few places where the CPU reads
  them (`Gpu::buffer_dev`, `Gpu::read`, `Gpu::write` exist for this); it is not done yet.
- The emulator needs about 50 minutes to load the DSpark drafter (a 120-billion-operation fold of the output head that a
  GPU does in 80 ms), so emulator tests of `--fast` are slow.
- With the expert pool, `--fast` keeps the original down-projection weights: the Q4_0 repack of the down experts needs
  every expert on the GPU and a second 4.3 GiB copy.
- Performance is not tuned. The tensor operations are plain dot products per thread; NVIDIA
  tensor cores and AMD matrix instructions are not used.
- `--kv-disk` and the sparse 256K engine keep data out of the page cache with `F_NOCACHE` on
  macOS. Linux has no equivalent switch, so those files stay in the page cache.
- The weight-space tools (`ws_edit.rs`) use Apple Accelerate on macOS and plain Rust routines
  elsewhere (`src/linalg.rs`): correct, slower.
- Some development tools compile small inline kernel sources (`lazytest`, the MacroPack
  offloader). They work on CUDA / ROCm but not in the emulator, which only runs the libraries
  that `build.rs` compiled.
