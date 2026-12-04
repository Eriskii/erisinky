# CUDA and ROCm port

The engine was written for Metal 4 on Apple Silicon. This document describes the port to NVIDIA
GPUs (CUDA) and AMD GPUs (ROCm / HIP) on Linux: how to build and run it, how it handles cards
with 12 GB to 16 GB of memory, how it works, and what was tested.

## Quick start

New here with an NVIDIA card of 12 to 24 GB? [`nvidia_guide.md`](nvidia_guide.md) is the short version: which
model, which commands, how to pack and mount cartridges, what fits.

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
| AMD | `libamdhip64.so` and hiprtc (ROCm 5.7 or later; ROCm 7.2 was used for the compile checks, ROCm 7.13 on a real card) |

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

Driver 620.73.04, container `nvidia/cuda:12.4.1-devel-ubuntu22.04`, 14.7 GiB total, 14.6 GiB free. Each
table is one run of `tools/gpu_test.sh`. "Parity" compares the argmax at every generated position with
the reference tokens. The logit hash covers the bits of every logit of a run.

#### Stock model: `Inkling-2-Mini-Q4_K_M.gguf` (16.3 GiB)

The card cannot hold all experts. The reference tokens are from llama.cpp.

| Test | Default budget, 14.1 GiB (2,410 of 3,072 experts, 78%) | `--vram 12` (1,986 experts, 65%) |
|---|---|---|
| `gpu-selftest` | 12 of 12 pass | |
| Decode parity (`ref/haiku`, 61 tokens) | 39/39 | 39/39, same logit hash |
| Prefill of 40 tokens + decode (`INK_PF=40`) | 21/21 | 21/21, same logit hash |
| Long prompt (`ref/long`: 2,379 tokens prefilled, 24 decoded) | 23/23 | 23/23, same logit hash |
| Speculative verify path against decode (`INK_VT=8`, 32 positions) | argmax 32/32, largest top-1 logit difference 0.18 | the same |
| `bench`, exact path, 2,394-token prompt | prefill 40.0 tokens/s, decode 11.6 tokens/s | prefill 35.3 tokens/s, decode 8.3 tokens/s |
| `run --slow` / `run` (fast mode), 48 tokens | 8.9 / 10.5 tokens/s, coherent text | |

Every step of the script passes. The long prompt check runs with `-c 4096`, which leaves room for 2,487
and 2,063 experts. Logit hashes: decode `32ccfc93b79efdaa`, prefill `8af0b48f9135bfd4`, long
prompt `f4392459102b706f`.

The speeds include the expert loads. During the benchmark with the default budget the pool loaded 8,329
experts (42.6 GiB) in 18.9 s and replaced 5,919 of them; with `--vram 12` it loaded 11,523 experts
(57.4 GiB) in 30.3 s and replaced 9,537.

#### Compressed models (`jakemannix/Inkling-2-Mini-Compressed-GGUF`)

These models fit a 12 GB card with every expert on the GPU.

`Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (7.74 GiB): dense weights 1.09 GiB, expert pool 6.67 GiB
(all 3,072 experts), reserve 1.23 GiB, about 9 GiB in total. The reference tokens
(`ref/haiku.ff1024-healed-q2k.tokens`) were written by the decode path of this engine in the emulator
(`INK_REF_WRITE`), not by llama.cpp. So parity for this model means: the T4 produces the tokens that the
emulator produces.

| Test | Default budget (all experts) | `--vram 6` (1,694 experts, 55%) |
|---|---|---|
| `gpu-selftest` | 12 of 12 pass | |
| Decode parity (61 tokens) | 39/39 | 39/39, same logit hash |
| Prefill of 40 tokens + decode (`INK_PF=40`) | **20/21** (position 50 differs) | 20/21, same position, same logit hash |
| Speculative verify path against decode (`INK_VT=8`, 32 positions) | argmax 32/32, largest top-1 logit difference 2.59 | the same |
| `bench`, exact path, 2,394-token prompt | prefill 52.4 tokens/s, decode 28.0 tokens/s | prefill 46.2 tokens/s, decode 14.6 tokens/s |
| `bench --fast -n 128` | prefill 35.6 tokens/s, decode 25.0 tokens/s | |
| `run --slow` / `run` (fast mode), 48 tokens | 18.4 / 18.5 tokens/s, coherent text | |

The script reports a failure for this model because of the prefill row. Logit hashes: decode
`c05cd0e659d28a5a`, prefill `8516b37efb8d3746`.

`Inkling-2-Mini-FF1024-ZS-imatrix-Q3_K.gguf` (9.8 GiB) with `--vram 12`: expert pool 8.72 GiB (all experts);
`bench` gives prefill 51.1 tokens/s and decode 26.7 tokens/s; `run --slow` gives 16.9 tokens/s with coherent
text. No parity check ran for this model: it has no reference tokens.

### Real GPU: NVIDIA GeForce RTX 5080 (16 GB), CUDA

Driver 580.105.08, the same container (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, so NVRTC 12.4 compiles the
kernels for a card that is newer than the compiler), 15.5 GiB total, 15.1 GiB free, default budget 14.6 GiB.
One run of `tools/gpu_test.sh` per model.

| Test | Stock model, default budget (2,526 of 3,072 experts, 82%) | Stock model, `--vram 12` (65%) | Q2_K model (all experts) |
|---|---|---|---|
| `gpu-selftest` | 12 of 12 pass | | 12 of 12 pass |
| Decode parity (61 tokens) | 39/39 | 39/39 | 39/39 |
| Prefill of 40 tokens + decode (`INK_PF=40`) | 21/21 | 21/21 | **20/21** (position 50 differs) |
| Long prompt (2,379 tokens prefilled, 24 decoded) | 23/23 | 23/23 | not run (no reference tokens) |
| Speculative verify path against decode (32 positions) | argmax 32/32, largest difference 0.18 | the same | argmax 32/32, largest difference 2.59 |
| `bench`, exact path, 2,394-token prompt | prefill 171.9 tokens/s, decode 35.3 tokens/s | prefill 152.2 tokens/s, decode 23.7 tokens/s | prefill 221.2 tokens/s, decode 80.4 tokens/s |
| `run --slow` / `run` (fast mode), 48 tokens | 25.2 / 26.6 tokens/s | | 34.2 / 40.8 tokens/s |

Every logit hash is the same as on the T4: decode, prefill and long prompt, both models, both budgets. The
verify path gives the same value as the T4 at each of the 32 positions. So the CUDA backend produces
bit-identical logits on a card from 2018 (Turing) and a card from 2025 (Blackwell). The first start
compiles the kernels of a model geometry in 154 s.

### Real GPU: AMD Radeon RX 6750 XT (12 GB), ROCm

Run by a contributor (dave-9000ish) on their own card and reported in two pull requests on the fork
(`jakemannix/erisinky` 8 and 10): an RX 6750 XT (`gfx1031`, RDNA2, 12 GB, in an external enclosure) with the
user-space ROCm 7.13 packages (`libamdhip64.so.7`, `libhiprtc.so.7`). Their changes are in `src/gpu/cudalike.rs`,
`src/gpu/mod.rs` and `src/gpu/rt/ink_rt.h`. The numbers are from the head of the second pull request (before the
session forks were merged). The llama.cpp column is their run of llama.cpp's ROCm backend on the same card.

| Test | This engine | llama.cpp on the card |
|---|---|---|
| `gpu-selftest` | 14 of 14 pass | |
| Decode parity, Q2_K model (`check-tokens`) | 39/39, logit hash `999347e8caf9df2f` | (the reference tokens) |
| `bench-mm`, 1024 x 2048 x 2304 | 2.69 ms (3.59 TFLOPS) | |
| Q2_K model, prefill of 2,394 tokens | 259 tokens/s | 291 |
| Q2_K model, decode (`run` / `bench --slow`) | 78 / 90 tokens/s | 56 |
| 96-expert Q3_K model (7.62 GiB), prefill / decode | 254 / 60 to 66 tokens/s | 416 / 53 |
| `inkling-ikv check -n 32 -c 8192` | fp16 roundtrip bit-exact, 16/16 | |
| `read --sparse`, 3 cartridges (26,538 tokens), pool of 131,072 | mount 84 ms, first token after 537 ms, decode 57 tokens/s | |
| The same with a pool of 262,144 | every expert on the card; mount 82 ms, decode 57 tokens/s | |
| Pool after a mount on the GPU against the CPU decoder (`INK_IKV_POOL_HASH=1`) | the same seven hashes | |
| Fast mode (measured before the second pull request) | 7 tokens/s: use `--slow` | |

What it took on this card:

- **Shared buffers in device memory.** The card has no concurrent access to managed memory
  (`hipDeviceAttributeConcurrentManagedAccess` is 0): `hipMallocManaged` memory stays in host memory and every
  kernel access crosses the bus (decode ran at 3 tokens/s). The driver asks for that attribute; without it a
  "shared" buffer is device memory, and a host pointer into it (`contents()`) is a copy that the driver reads from
  the device when it is asked for and writes back before the next launch, read or write.
- **A matrix multiply for the hot prefill shape** from packed fp16 pairs and the two-element dot product
  instruction of RDNA2 and CDNA (`__builtin_amdgcn_fdot2`), `fmaf` otherwise.
- **Kernels compiled when first used, and events,** as on CUDA. Graphs (`hipGraph`) are wired and off by default
  (`INK_GRAPH=1`): launches without them were faster with ROCm 7.13.
- **No fused multiply-add in the two cartridge kernels** (`ink_mul_add_nofma`): hiprtc contracts `a * b + c`, and
  the mount on the GPU then differed from the CPU decoder in the last bit.

Limits of the host copies: a copy is the whole buffer, so code that takes a host pointer into a large buffer for
every token would be slow on such a card (the decode, prefill and cartridge paths take none); and a pointer kept
across a launch shows what the buffer held when the pointer was taken. Commands that were not run on this card:
the multi-stream and persona servers, the batched engine, `inkling-ikv serve`, and everything after the session
forks.

### Open: the batched kernels with the Q2_K model

Single-token decode of the Q2_K model agrees with the emulator in every run above. The kernels that work on
batches of tokens (prefill and the speculative verify step) give values that differ more than they do with
the stock model:

- Prefill check: after a prefill of 40 tokens, position 50 gives token 153247. Single-token decode gives
  token 30 at that position. Both budgets give the same result, so the expert pool is not the cause.
- Verify against decode on the T4: the argmax agrees at 32 of 32 positions, but the top-1 logit differs by up
  to 2.59. With the stock model the largest difference is 0.18.
- T4 against emulator, same model and same tokens: the decode logits agree within 0.003 at all 32 positions.
  The verify logits differ by up to 2.2 (position 23: 46.22 on the T4, 48.40 in the emulator). At position 18
  the verify path of the emulator prefers token 13 (30.28), where decode and the T4 prefer token 6 (30.07).
  That is why the emulator reports 31/32 in the verify test and the T4 reports 32/32.
- The RTX 5080 gives the same numbers as the T4 in all three checks, bit for bit. So the results do not vary
  between GPUs or between runs: the difference is between the CUDA build of the kernels and the host C++
  build that the emulator runs.
- Layer 0 of token 0 (`INK_VDBG=verify`, RTX 5080): the verify path agrees with decode to the precision of
  fp16. The layer input, q, k, v, the router logits and the layer output agree to about 4 parts in 10,000
  (layer output: mean absolute value 0.86469 against 0.86489). So the first layer of the Q2_K verify kernels
  has no gross error.
- Batch size: the verify path gives the same result for batches of 1, 2, 4 and 8 tokens (the largest
  difference to decode is 2.59 in each case).
- Prefill length: with a prefill of 1, 8, 16, 24, 32, 39, 41, 48 or 56 tokens, every decoded position agrees
  with the reference. Only a prefill of exactly 40 tokens gives the one difference, at position 50. A prefill
  batch of 256 tokens instead of 1,024 (`INK_CHUNK=256`) changes nothing: the logit hash is the same.
- Kernel path: with the portable GEMM kernels (`INK_NO_TENSOR=1`) the 40-token check passes 21/21. With
  `INK_NO_HGEMM=1` alone the difference at position 50 stays.

The cause is not confirmed. The last three points fit candidate (a) below: one close decision at one position,
which the rounding of one kernel path tips. They do not prove it, because the distance between the two tokens
at position 50 was not measured (`check-tokens` prints only the argmax). Two candidates: (a) the batched kernels keep intermediate values in fp16, and this
model reacts more strongly to the rounding than the stock model does; then Metal shows the same spread with
this model. (b) A defect in the Q2_K paths of the batched kernels, or in their translation. Checks that
decide between them: `INK_PF=40 check-tokens` and `INK_VT=8 check-verify-tokens` with this model on Apple
Silicon, and a comparison of decode and verify at every layer instead of layer 0 only (`INK_VDBG` prints
layer 0). If the difference grows evenly over the 72 layer passes, it is rounding. If it jumps at one layer,
it is a defect or a different choice of experts at that layer. The values that `INK_VDBG=prefill` prints
do not correspond to the layer 0 values of decode (the layer input differs), so that output cannot be
used for the comparison as it is.

Where the time goes on the T4 and on the RTX 5080, and where to tune: [`cuda_tuning.md`](cuda_tuning.md).

Not run on a real GPU yet: `bench --fast` with the stock model, and a card that has 12 GB (the 12 GB
columns above are 16 GB cards with `--vram 12`).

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
mock runtime only). The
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

# a rented consumer GPU (RunPod): build the binary once on Modal, send it to the pod, save the log
modal run tools/modal_build.py --ref BRANCH --repo REPOSITORY_URL --out inkling-linux.tar.gz
tools/runpod_gpu_test.py stock
tools/runpod_gpu_test.py run --gpu "NVIDIA GeForce RTX 5080" --archive inkling-linux.tar.gz --log rtx5080.log

# a real GPU in a container (the T4 runs above): image nvidia/cuda:12.4.1-devel-ubuntu22.04
apt-get update && apt-get install -y curl git build-essential ca-certificates
curl -sSf https://sh.rustup.rs | sh -s -- -y && . $HOME/.cargo/env
git clone --depth 1 REPOSITORY_URL /work && cd /work
VRAM='0 12' tools/gpu_test.sh               # the stock model: downloads 16.3 GiB on first use
# a compressed model with its own reference tokens:
mkdir -p $HOME/.inkling/models
curl -L -o $HOME/.inkling/models/M.gguf \
  https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF/resolve/main/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf
MODEL=$HOME/.inkling/models/M.gguf REF=ref/haiku.ff1024-healed-q2k VRAM='0 6' tools/gpu_test.sh
```

The first start of a model geometry compiles the kernels for 170 s to 240 s; later starts load the cache
in about 1 s.

## Limits

- Linux only (the engine uses `mmap` and POSIX file calls).
- Buffers that the CPU also reads (K/V cache, activation arena, conv state) are managed memory
  (`cuMemAllocManaged` / `hipMallocManaged`). NVIDIA moves such pages to the side that uses them, and so do AMD
  GPUs with concurrent managed access. On an AMD card without it (RDNA2, for one) managed memory stays in host
  memory, so there these buffers are device memory with a host copy made on demand (see the RX 6750 XT above for
  what that means for code that takes host pointers).
- The emulator needs about 50 minutes to load the DSpark drafter (a 120-billion-operation fold of the output head that a
  GPU does in 80 ms), so emulator tests of `--fast` are slow.
- With the expert pool, `--fast` keeps the original down-projection weights: the Q4_0 repack of the down experts needs
  every expert on the GPU and a second 4.3 GiB copy.
- Performance: NVIDIA cards with tensor cores have their own matrix paths and three rounds of tuning
  (`cuda_tuning.md`). AMD has one hand-written matrix multiply (the hot prefill shape); the other tensor
  operations there are plain loops, and only one AMD card has been measured.
- `--kv-disk` and the sparse 256K engine keep data out of the page cache with `F_NOCACHE` on
  macOS. Linux has no equivalent switch, so those files stay in the page cache.
- The weight-space tools (`ws_edit.rs`) use Apple Accelerate on macOS and plain Rust routines
  elsewhere (`src/linalg.rs`): correct, slower.
- Some development tools compile small inline kernel sources (`lazytest`, the MacroPack
  offloader). They work on CUDA / ROCm but not in the emulator, which only runs the libraries
  that `build.rs` compiled.
