# CUDA / ROCm port: where the time goes

This document is for the person who tunes the port. It gives the measured time per kernel on a real
GPU, what limits each part, and a ranked list of places to work on. The port itself is described in
[`cuda_rocm_port.md`](cuda_rocm_port.md).

All numbers: Tesla T4 (16 GB, 2018, 70 W; NVIDIA lists 8.1 TFLOPS single precision, 65 TFLOPS fp16 on
the tensor cores, 320 GB/s memory bandwidth), driver 620.73, CUDA 12.4 container, 8 CPU cores, model
`Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (7.74 GiB, all experts on the GPU), prompt
`ref/long_prompt.txt` (2,394 tokens), default settings unless a row says otherwise. The stock
`Q4_K_M` model has the same kernels with other weight formats; expect the same picture.

## How to measure

```sh
# time per kernel, printed for the prefill and for the decode part of the benchmark
INK_GPU_PROF=1 ./target/release/inkling bench -f ref/long_prompt.txt -n 64 --slow -m MODEL.gguf
INK_GPU_PROF=1 ./target/release/inkling bench -f ref/long_prompt.txt -n 64 --fast -m MODEL.gguf

# what a kernel costs without its matrix multiply (results are wrong; timing only)
INK_GPU_PROF=1 INK_KERNEL_FLAGS=-DINK_MATMUL_NOP ./target/release/inkling bench -f ref/long_prompt.txt -n 4 --slow -m MODEL.gguf
```

`INK_GPU_PROF=1` makes the driver wait after every launch and adds up the wall time per kernel
(`src/gpu/cudalike.rs`, `prof_mark`). The total with the switch is about 1% above the total without it for prefill and about 5% for decode,
so the launches do not overlap in normal operation either: the GPU is the limit, not the CPU.
`Gpu::prof_mark("label")` prints and clears the table; add calls around any code path of interest.
The column `avg us` is the time of one launch; a kernel near 8 microseconds does almost no work and
shows the fixed cost of a launch.

## Summary

| Part | T4, Q2_K model | Apple M5 Pro, stock model (README) | Limit on the T4 |
|---|---:|---:|---|
| Prefill, exact path | 53 tokens/s | 2,200 tokens/s | Four batch kernels; the multiply runs at about 6% of the fp32 rate of the card and does not use the tensor cores |
| Decode, exact path | 28.4 tokens/s | 63 tokens/s | Weight unpacking in the dot products; 539 launches per token |
| Decode, fast mode (`--fast`) | 25.5 tokens/s | see the README (`--fast`) | One verify step costs as much as 2 decode steps and accepts 1.15 tokens |
| First start of a model geometry | 170 s to 240 s kernel compile | - | One NVRTC unit with 371 kernels (cached afterwards: 1.2 s load) |

The decode path is within a factor of 2 to 3 of the Apple numbers. The prefill path is slower by a
factor of about 40. Prefill is the place to start.

## Prefill (exact path, 2,394 tokens, 3 batches of 1,024)

44.8 s in 3,838 launches; 0.8 s outside kernels.

| Kernel | Launches | Total | Share | One launch | What it is |
|---|---:|---:|---:|---:|---|
| `k_moe_sg8` | 306 | 15.4 s | 34.5% | 50 ms | Expert GEMM, groups of up to 128 tokens per expert (`prefill.metal`, `k_moe_sg<8>`) |
| `k_moe_sg4` | 370 | 12.9 s | 28.8% | 35 ms | The same for groups of up to 64 tokens |
| `k_gemm_sg8` | 570 | 11.1 s | 24.9% | 20 ms | Dense GEMMs (attention projections and the other dense matrices) |
| `k_attn_h` | 144 | 4.7 s | 10.6% | 33 ms | Attention: Q.K^T and P.V as tensor multiplies in threadgroup memory |
| all other kernels | 2,448 | 0.6 s | 1.3% | | |

Facts that explain the numbers:

- The expert GEMMs do 2,394 tokens x 48 layer passes x 8 experts x 7.08 million multiply-adds
  = 6.5 x 10^12 multiply-adds in 28.3 s. That is 0.46 TFLOPS: about 6% of the fp32 rate of the T4 and
  under 1% of its tensor-core rate.
- All four kernels use the Metal 4 tensor operation `matmul2d`. On Apple hardware that is a tuned
  primitive. In the port it is the template `matmul2d::run` in `src/gpu/rt/ink_rt.h`: every thread
  computes its output elements one after the other as scalar dot products. For the main shape
  (16 tokens x 64 rows x 32 columns per simdgroup and step) each of the 32 threads does 32 dot
  products of length 32, reads one operand from device memory and the other from shared memory one
  fp16 value at a time, converts each value to fp32, and computes its element index per element.
- The path without tensor operations is slower still: `INK_NO_TENSOR=1` gives 16.3 tokens/s and
  `INK_NO_HGEMM=1` gives 19.3 tokens/s. Those kernels use `simdgroup_multiply_accumulate` (8x8
  matrices), whose port is also a scalar loop per thread (`ink_sgm` in `ink_rt.h`).
- The batch size matters: `INK_CHUNK=256` 36.5 tokens/s, 1,024 (the default) 53.0, 4,096 59.1. The
  expert GEMM works on the tokens of one expert together. A batch of 1,024 tokens gives each of the
  128 experts 64 tokens on average, so many 128-token groups are half empty, and the weight tile
  is unpacked per group whether its simdgroups have tokens or not.
- `--fast` prefills in batches of about 240 tokens while the drafter follows. That is why the fast
  mode prefill is slower (36 tokens/s).

Not measured yet: the same profile with `INK_KERNEL_FLAGS=-DINK_MATMUL_NOP` (the multiply returns at
once). It shows how much of each batch kernel is the multiply and how much is weight unpacking and
token grouping. T4 job `6b10c5a2219d723235d57b64` runs it; see `docs/HANDOFF.md`.

## Decode (exact path, 64 tokens)

35.7 ms per token in 539 launches per token.

| Kernel | Launches per token | Time per token | Share | One launch | What it is |
|---|---:|---:|---:|---:|---|
| `k_mv` | 194 | 13.7 ms | 38.3% | 70 us | Matrix x vector with quantized rows (all dense matrices of a layer), `kernels.metal` |
| `k_moe_gu_q2k` | 49 | 8.8 ms | 24.5% | 180 us | Gate and up projection of the 8 chosen experts |
| `k_moe_down_q2k` | 49 | 4.6 ms | 13.0% | 95 us | Down projection of the 8 experts, conv state, residual |
| `k_attn` | 48 | 4.3 ms | 12.0% | 89 us | Attention over the K/V cache |
| `k_mix` | 98 | 2.6 ms | 7.4% | 27 us | Mixing of streams and normalization (little work per launch) |
| `k_ctrl_apply` | 48 | 1.1 ms | 3.1% | 23 us | Controller gates |
| `k_attn_combine` | 48 | 0.4 ms | 1.2% | 9 us | |
| other | 5 | 0.2 ms | 0.5% | | embedding, argmax |

Facts that explain the numbers:

- One `k_moe_gu_q2k` launch does 8 experts x 1,024 rows x 2 x 2,304 = 37.7 million multiply-adds in
  180 microseconds: 0.42 TFLOPS, about 5% of the fp32 rate. It reads 12.4 MB of weights, which is
  69 GB/s of the 320 GB/s the card has. So neither arithmetic nor memory bandwidth is the limit. The
  time goes into unpacking: `dot_q2k` / `dot_q3k` / `dot_q4k` / `dot_q6k` (`kernels.metal`) extract
  bit fields, convert bytes to float and apply scales for every weight. On Apple GPUs the
  `uchar4 -> float4` conversions are cheap vector operations; NVRTC emits several scalar instructions
  for each.
- Every simdgroup reads the input vector from device memory again (the comment in `k_mv` says so:
  "x is read straight from device memory (L1/L2 cached), no staging"). An NVIDIA GPU has no such
  cache in front of global memory; shared memory has that role.
- The smallest kernels take about 8 microseconds per launch. With 539 launches per token the fixed
  cost of launches is about 4.3 ms per token (12%).
- A cold expert pool costs time at the start of a session: the first 61 tokens ran at 12.7 tokens/s
  with 1,156 faults. After a fault the driver runs the rest of the command buffer again (320,000
  launches in that run; most return at once).

## Decode, fast mode

`bench --fast`: 25.5 tokens/s, against 28.4 tokens/s for the exact path. The log line says
`E[L]=1.15 (acc 88.9%, K=auto, draft 0.2ms, ver 76.5ms)`: a verify step takes 76.5 ms (a decode step
takes 35 ms) and accepts 1.15 tokens on average. So the fast mode does not pay on this card and model
yet. Two things to look at:

- The verify step for a small batch uses `k_gemm_tc16_bk64_4l` (13% of the fast decode time, 860
  microseconds per launch) and the `k_moe_u_*_p_q2k` kernels. These are batch kernels with the same
  multiply problem as prefill.
- The acceptance length. `K=auto` and the thresholds (`mass85%`, `rk8(50%)`) were chosen on Apple
  hardware with the stock model; the drafter (`mtp.safetensors`) was trained against the stock model,
  and this run used a compressed one. Compare `E[L]` with the stock model on the same card, and on a
  Mac with the same compressed model, before changing code.

Not measured yet: `bench --fast -n 128` on the T4 (same job), and fast mode with the stock model.

## Where to work, in order

1. **The tensor multiply in `ink_rt.h` (`matmul2d::run`, `ink_coop`).** 98.7% of prefill and the
   verify step of the fast mode go through it. Write the hot shapes by hand instead of the generic
   loop: (16, 64, 32) with `execution_simdgroup` (GEMM and expert GEMM) and the attention shapes
   (`AQ`/`AK`/`HD` in `prefill.metal`, `execution_threadgroup`). Load each operand tile once per step
   (fp16 pairs as one 32-bit load, convert once), keep the accumulators in registers in the layout
   that the epilogues read (`INK_ACC_WIDTH 4`, see `acc_read` in the kernels), and give the loops
   fixed trip counts. The self-test `tensor matmul (simdgroup)` / `(threadgroup)` in
   `src/selftest.metal` checks the layout; `INK_PF=40 check-tokens` checks the result.
2. **Tensor cores.** A hand-written fp32 loop can reach a few TFLOPS; the tensor cores give 65 TFLOPS
   in fp16. NVRTC has no call for them, so the route is cuBLAS (`cublasGemmStridedBatchedEx` or
   `cublasGemmEx`, loaded with `dlopen` like the driver) on unpacked fp16 weight tiles, with the
   token grouping that `k_moe_sg*` already has. That needs a scratch buffer for unpacked weights
   and an unpack kernel (`wstage` in `prefill.metal` has the code per format). rocBLAS is the same
   route on AMD.
3. **Unpacking in the decode dot products** (`dot_q2k`, `dot_q3k`, `dot_q4k`, `dot_q6k`, `down_rows`).
   Count instructions per weight in the PTX (`inkling dump-kernels`, then `INK_KEEP_PTX=1 python3 tools/nvrtc_check.py FILE`
   writes `FILE.ptx`). Ideas: unpack 4 weights with one table lookup, keep integer
   sums per sub-block and scale once, read the input vector from shared memory.
4. **Fewer launches per token.** 539 now. `k_mix` (98 per token), `k_attn_combine` and
   `k_ctrl_apply` do little work per launch; folding them into the kernel before or after saves
   their fixed cost (up to about 4 ms per token for all small kernels together).
5. **Batch size.** With enough free memory a prefill batch of 4,096 is 12% faster than 1,024. The
   default for CUDA / ROCm is 1,024 to keep the arena small on 12 GB cards with the stock model
   (`chunk_default` in `engine.rs`); it can depend on the memory left after the pool is sized.
6. **Fast mode**: see the section above.
7. **Start-up.** (a) The kernel compile: `Gpu::new` gets the list of kernels the engine uses
   (`KERNELS` in `engine.rs`); the translator could drop the others, or the library could be split
   into units that compile in parallel threads. (b) The cold pool: when the pool holds every expert
   (all compressed models on a 12 GB card), load them at start in a background thread instead of
   on first use.
8. **AMD.** Nothing here was timed on an AMD GPU. The same four prefill kernels will dominate. On
   cards without HMM support the managed-memory buffers are the first thing to check (see Limits in
   the port document).

## Other measurements

| Run | Result |
|---|---|
| `INK_CHUNK=256` / 1,024 / 4,096, exact prefill | 36.5 / 53.0 / 59.1 tokens/s |
| `INK_NO_TENSOR=1`, `INK_NO_HGEMM=1`, exact prefill | 16.3, 19.3 tokens/s |
| Prefill with the drafter (`--fast`) | 36.0 tokens/s |
| Short prompt (23 tokens), then 128 tokens | prefill 2.5 s, decode 24.2 tokens/s |
| Decode with a cold pool, first 61 tokens | 12.7 tokens/s (1,156 faults, 4.8 GiB loaded in 1.9 s) |
| Expert load rate (host page cache to GPU) | 2.5 GiB/s |

Not measured yet (T4 job `6b10c5a7219d723235d57b69`): the Q3_K model with `--vram 12`, and the stock
`Q4_K_M` model with the full card and with `--vram 12`.
