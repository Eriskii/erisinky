# CUDA / ROCm port: where the time goes

This document is for the person who tunes the port. It gives the measured time per kernel on a real
GPU, what limits each part, and a ranked list of places to work on. The port itself is described in
[`cuda_rocm_port.md`](cuda_rocm_port.md).

All numbers: Tesla T4 (16 GB, 2018, 70 W; NVIDIA lists 8.1 TFLOPS single precision, 65 TFLOPS fp16 on
the tensor cores, 320 GB/s memory bandwidth), driver 620.73, CUDA 12.4 container, 8 CPU cores, model
`Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (7.74 GiB, all experts on the GPU), prompt
`ref/long_prompt.txt` (2,394 tokens), default settings unless a row says otherwise. The stock
`Q4_K_M` model has the same kernels with other weight formats. Its numbers on the same card are in
"The expert pool with the stock model" below. "A current card: RTX 5080" has the same measurements on a
card from 2025.

## Optimization round 1: prefill (2026-12)

Card for every number in this section: RTX 4090 (24 GB, secure cloud), driver 595.112, NVRTC 12.4. Model:
`Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf`, every expert on the GPU, exact path. The sections after this one
describe the state before these changes (Tesla T4, RTX 5080); their analysis of the multiply is superseded by
"What was slow" below.

### Result

Prefill and decode against the length of the context (text: `src/engine.rs`, Rust source), 64 generated tokens:

| Context | Prefill before | Prefill now | Decode before | Decode now |
|---:|---:|---:|---:|---:|
| 23 tokens | 30 tokens/s (0.76 s) | 366 tokens/s (0.06 s) | 56 tokens/s | 95 tokens/s |
| 216 tokens | 137 tokens/s (1.58 s) | 1,371 tokens/s (0.16 s) | 65 tokens/s | 86 tokens/s |
| 1,820 tokens | 329 tokens/s | 3,138 tokens/s | 89 tokens/s | 92 tokens/s |
| 7,783 tokens | 346 tokens/s (22.5 s) | 3,278 tokens/s (2.4 s) | 84 tokens/s | 86 tokens/s |
| 15,642 tokens | 337 tokens/s (46.4 s) | 3,207 tokens/s (4.9 s) | 77 tokens/s | 79 tokens/s |
| 29,355 tokens | 325 tokens/s (90.4 s) | 3,057 tokens/s (9.6 s) | 67 tokens/s | 69 tokens/s |

(These rows are from before the Q2_K weight staging change, which adds about 5%: 3,300 tokens/s at 2,394 tokens.)
The stock `Q4_K_M` model, every expert on the GPU: 285 -> 2,779 tokens/s at 2,394 tokens; 2,905 tokens/s at 1,820
tokens and 3,074 tokens/s at 7,783 tokens.

With a precomputed `.ikv` cartridge (`inkling-ikv`, files from `tokio/src`; the cartridge replaces the prefill of
the files, the system prompt and the question are still prefilled):

| Tokens in the cartridge | Prefill without it, before -> now | Pack (once), before -> now | Time to first token with it, before -> now | Decode after the mount, before -> now |
|---:|---:|---:|---:|---:|
| 8,667 | 25.3 s -> 2.7 s | 28 s -> 3.7 s | 3.3 s -> 0.97 s | 45 -> 71 tokens/s |
| 15,088 | 44.2 s -> 4.7 s | 48 s -> 6.3 s | 3.5 s -> 1.23 s | 42 -> 66 tokens/s |
| 34,897 | 109.2 s -> 11.8 s | 118 s -> 15.0 s | 4.2 s -> 1.92 s | 38 -> 56 tokens/s |

### What was slow

1. **The accumulators were in stack memory.** `matmul2d::run` indexed the 32 accumulators of a thread with a loop
   variable. With a variable index anywhere in a kernel the compiler cannot keep the array in registers, so every
   multiply-add went through a load from and a store to the thread's stack (`ld.local` / `st.local` in the PTX). That
   traffic was the limit, not the arithmetic: a hand-written scalar loop and the tensor-core instruction first both
   measured 13 TFLOPS. This also means that the experiment with `INK_MATMUL_NOP` below overstated the multiply: with
   the multiply gone the compiler also removed the weight staging, whose result nobody read.
2. **The multiply was a scalar loop.** Tensor cores were not used.
3. **A cold expert pool.** A new process loaded experts on first use, and every fault made the driver run the
   launches after it again. A prefill of 14 tokens took 1.4 s, and the first tokens decoded at half speed.

### What changed

- **Compile-time dispatch, no fallback at run time** (`src/gpu/rt/ink_rt.h`, `matmul2d::run`). The hot shapes have
  their own code, chosen with `if constexpr`; a short last k-step is handled with zeros. No variable index into the
  accumulators is left in those kernels. The loops of the kernels over their accumulators have unroll hints.
  How to check a kernel: no `ld.local` in its PTX (`INK_KEEP_PTX=1 python3 tools/nvrtc_check.py FILE`).
- **Tensor cores** (NVIDIA, compute capability 8.0 and newer; `INK_TC=0` switches them off). The multiplies are the
  PTX instruction `mma.sync.aligned.m16n8k16` with f16 inputs and f32 accumulators: the fp16 GEMM of `k_gemm_sg` and
  `k_moe_sg`, and in `k_attn_h` the products Q.K^T and P.V. The register layout of that instruction is the "pair"
  layout the kernels already support for Apple M1-M4 (`INK_ACC_WIDTH 2`), so the kernels did not have to change.
  The accumulation order of the instruction is not that of the scalar loop: prefill logits differ in the low bits.
  Decode is not affected.
- **Other devices** (older NVIDIA cards, ROCm, the emulator): a scalar loop for the GEMM shape with the arithmetic
  of the old one. Same logit hashes as before; 963 tokens/s on the RTX 4090 with `INK_TC=0`.
- **The expert pool loads every expert at start** when it has room for all of them (`INK_XPOOL_PRELOAD=0` keeps
  the loading on demand): 6.8 GiB in 2.7 s for the Q2_K model, once per process.
- **Q2_K weight staging**: each weight picks one of the four values of its sub-block (same bits).

`inkling bench-mm` (the GEMM loop alone, no model): generic loop 4.6 TFLOPS, scalar loop 14.4, tensor cores 50.8.

| Prefill path, 2,394 tokens | Tokens/s | Logits |
|---|---:|---|
| Generic loop (before) | 329 | reference |
| Scalar loop, accumulators in registers (`INK_TC=0`) | 1,002 | the same bits |
| Tensor cores: GEMM | 2,048 | low bits differ |
| Tensor cores: GEMM and attention | 3,128 | low bits differ |
| + Q2_K weight staging | 3,300 | the same bits as the row above |

Parity with tensor cores (`tools/gpu_test.sh`): stock model decode 39/39, prefill 21/21 and long prompt 23/23 against
llama.cpp, verify path 32/32; Q2_K model decode 39/39 (same logit hash as before), prefill 21/21, verify path 32/32.

### Where the time goes now

Prefill of 2,394 tokens (0.74 s):

| Kernel | Share | What is left to do |
|---|---:|---|
| `k_gemm_sg8` | 20% | runs at about the 50 TFLOPS of `bench-mm`; more needs a different tile structure (two barriers per 32-k step) |
| `k_moe_sg8`, `k_moe_sg4` | 33% | the same, plus token groups that are not full |
| `k_attn_h` | 13% | 25% at 29,355 tokens. A few queries over a long context run in one threadgroup per head: 17 question tokens over 34,897 mounted tokens take 0.3 s. The key range should be split over threadgroups, as decode does |
| `k_tohalf` | 8% | 4 values per thread and about 90 instructions for them |
| `k_kvcopy`, `k_postconv_b`, `k_kvprep_b` | 18% | small kernels with a lot of index arithmetic per element |

Decode (10.8 ms per token at a short context, 533 launches): `k_mv` 31%, `k_moe_gu_q2k` 23%, `k_mix` 13%,
`k_attn` 13% (33% at 29,355 tokens), `k_moe_down_q2k` 9%. About 40% of the time is the fixed cost of the launches. (Wrong: see "What was measured first" in round 2.)
The fast mode is still slower than exact decode (73 against 93 tokens/s at a short prompt): a verify step costs
three decode steps.

Time to first token with a cartridge of 34,897 tokens (1.9 s): the mount is 1.3 s and runs on the CPU (no kernel
launches), the question prefill is 0.5 s (attention, see above), the system prompt 0.16 s.

### Next, in order

(Round 2 below took items 2, 3 (its decode part), 4 (partly) and 6, and found "fewer launches" in item 1 to be a wrong lead.)

1. Decode: fewer launches per token, and the Q2_K dot products (`k_mv`, `k_moe_gu_q2k`).
2. The verify step of the fast mode (small-batch kernels in `verify.metal` that still use the generic multiply).
3. `k_attn_h` with few queries over a long context; `k_attn` at long contexts.
4. The mount of a cartridge (CPU decode and copies into managed memory).
5. The small prefill kernels, then the tile structure of the GEMMs.
6. Kernel compile time at the first start (245 s with tensor cores, 406 s for the scalar library).

## Optimization round 2: fast mode, start-up, long context (2026-12-03)

Card for every number in this section: RTX 4090 (24 GB, secure cloud), 80-core Xeon host. Model:
`Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf`, every expert on the GPU, unless a row names the stock model.

### Result

| What | Before this round | Now |
|---|---:|---:|
| Exact decode, short context (`bench`, greedy) | 92 tokens/s | 157 tokens/s |
| Exact decode after a prompt of 2,394 tokens | 94 tokens/s | 135 tokens/s |
| Exact decode at 29,355 tokens (dense engine) | 69 tokens/s | 89 tokens/s |
| `run --slow`, temperature 1.0 (sampling) | 58 tokens/s (measured late in the round) | 143 tokens/s |
| Fast mode (`--slow --turbo ws3p`, K=auto), Rust AVL prompt, effort low, 350 tokens | 88 tokens/s | 137 tokens/s (141 before item 13, see there) |
| Fast mode on four other prompts, 300 tokens | 101 to 136 tokens/s before item 13 | 111 to 155 tokens/s |
| `run`, default fast mode, temperature 1.0, the AVL prompt | not measured at the start | 137 tokens/s |
| One verify step at K=7 / K=auto (about 3) | 42.0 / 33.1 ms | 18.6 / 13.6 ms |
| Stock `Q4_K_M` model: exact decode / fast mode | 75 / 76 tokens/s | 113 / 128 tokens/s |
| Prefill of 2,394 tokens | 3,300 tokens/s | 4,430 tokens/s |
| Prefill of 23 tokens | 62 ms | 51 ms |
| First run with a model on a device (kernels are compiled) | about 300 s | 5.6 s (decode), 18 s (decode + prefill) |
| `bench-256k`, one stream at 262,144 tokens | 39.5 tokens/s | 128 tokens/s |
| `inkling-ikv read --sparse`, cartridges mounted, decode at 62,828 tokens | 34.5 tokens/s | 117 tokens/s |
| ... at 119,854 tokens | 31.3 tokens/s | 114 tokens/s |
| ... at 257,586 tokens | 25.7 tokens/s | 108 tokens/s |
| `check-spec`, speculative decoding: dense greedy / sparse greedy | not measured | 178 / 170 to 210 tokens/s (plain 145 / 60; E[L] 3.94 / 4.70) |
| Mount of 257,555 tokens in 133 cartridges (`read --sparse`) | 58.7 s | 12.0 s (8.3 to 9.4 s with `INK_IKV_THREADS=16`) |
| Dense `read` of one cartridge of 34,897 tokens: decode | 56 tokens/s | 85 tokens/s |

On this card fast mode is now slower than exact decode on most prompts: a verify step costs 13.6 ms and the drafter gets
2.2 to 2.9 tokens accepted per step at K=auto, against 6.4 ms per token for exact decode. It was the other way
round only while exact decode lost a third of its time to page moves (item 9).

Checks after the changes: logit hash of the Q2_K model (`c05cd0e659d28a5a`) and of the stock model (`32ccfc93b79efdaa`)
unchanged for exact decode; prefill 21/21 (hash `f61627736e05dfdb`); verify path 38/38 in batches of 1, 3, 4 and 8
(Q2_K) and of 8 (stock); the stock model in a 12 GB pool gives the reference tokens; `check-spec`
passes on dense and sparse; `bench-256k` KL against the exact engine in the range it had (mean 0.012 to 0.017, argmax
16/16); the answer of `read --sparse` at 258k tokens is the same text with the faster mount as with the complete one.

### What was measured first

Two statements of round 1 were wrong: "about 40% of the decode time is the fixed cost of the launches", and (in the
notes of that round) that the drafter accepts fewer tokens with the compressed model. The measurements:

- **The host waits.** `INK_GPU_HOST=1`, decode of 256 tokens: 76% of the wall time in waits for the GPU, 12% in
  the launch calls (2.5 microseconds each), 11% in the rest of the host. Decode is limited by the GPU.
- **A launch is cheap, and so are threadgroups.** `inkling bench-launch` (2,000 launches queued, one wait), a
  kernel that does nothing:

  | Grid | With the fault check at kernel entry | Without it |
  |---|---:|---:|
  | 1 threadgroup of 32 threads | 2.5 to 3 us | 2.6 us |
  | 262,144 threads as 8,192 threadgroups of 32 | 53 us | 5.4 us |
  | ... as 2,048 threadgroups of 128 (the grid of `k_moe_gu_q2k`) | 20 us | 2.8 us |
  | ... as 256 threadgroups of 1,024 | 9.5 us | 2.7 us |

  The first column is what this section said first, under the heading "threadgroups are not cheap". It measured
  something else: a kernel of a pool that can fault starts with a check, and thread 0 of every threadgroup wrote
  the number of the launch into one word. Thousands of writes of one word from all processors of the GPU take that
  long. The engine's kernels do not have the check when every expert is resident (item 6 below), so in the engine
  the grid costs nothing, and that is why packing threadgroups (below) gained in the microbenchmark and not in the
  engine. The check now writes the word only where it is not there yet (item 12).

  The earlier figure of 8 us per launch came from the profile, which waits after every launch. Merging the 48
  `k_attn_combine` launches of a token into `k_attn` (`INK_FUSE_COMB=1`) changed nothing (92.2 against 92.3
  tokens/s): the merged kernel does the same serial work.
- **Memory.** Without the entry check the same benchmark reads 12.6 MB that no cache holds in 15.3 us from launch
  to launch, for every grid from 512 threadgroups of 128 threads to 256 of 1,024, and 100.7 MB in 108 us: about
  1,000 GB/s after the 2.7 us of a launch. One token reads 2.42 GB of weights (0.85 GB of experts: 48 layer passes
  x 8 experts; 1.15 GB of dense matrices; 0.38 GB for the output head): 2.4 ms. So the limit of this card for exact
  decode is near 3.5 ms per token (290 tokens/s).
- **What an instruction costs** (the same benchmark with other kernel bodies, `INK_KSRC` and `INK_BENCH_CASES`;
  no entry check):

  | In one simdgroup | Time |
  |---|---:|
  | multiply-add in a chain | about 1 ns |
  | a read of device memory whose result the next instruction needs: memory in no cache / in the L2 cache / in the cache of the processor | 58 / 30 / 5 ns |
  | four reads issued one after the other, then the first use | 48 ns for the four |
  | one read of 16 bytes per lane (`ld.global.v4`) | 150 ns (slower than four reads of 4 bytes) |
  | eight single bytes of one line | 111 ns |
  | a shuffle between lanes | 16 ns |
  | `simd_sum` (five shuffles) | 57 ns; 82 ns with 24 simdgroups on one processor |
  | threadgroup barrier | 28 ns; 42 ns with 24 simdgroups |
  | simdgroup barrier | 12 ns |
  | device fence (`__threadfence`, in `last_tg`) | 250 ns |
  | 1,000 multiply-adds in each of 24 simdgroups of one threadgroup | 1.6 us (one simdgroup alone: 1.0 us) |

  A simdgroup stops at the first instruction that needs a value that is still on its way, and reads that it issued
  before that point are in flight together. So the time of a small kernel is the number of such stops times 30 to
  60 ns, plus its reductions and fences, and not its arithmetic.
- **What a kernel costs in the pipeline** (`INK_KSKIP=k_mix` leaves a kernel out, `INK_KNOP=k_mix` launches an empty
  kernel on its grid; the output is garbage, the time is what is asked for). At 144 tokens/s (7.0 ms per token):

  | Kernel | Launches per token | Per launch | Per token |
  |---|---:|---:|---:|
  | `k_moe_gu_q2k` | 48 | 21.1 us | 1.01 ms |
  | `k_mv`, Q, K, V and gates (137,600 threads) | 48 | 21 us | 1.00 ms |
  | `k_mix` | 97 | 9.9 us | 0.96 ms |
  | `k_moe_down_q2k` | 48 | 18.5 us | 0.89 ms |
  | `k_mv`, router (leaving it out changes the routing: an upper bound) | 48 | 15.6 us | 0.75 ms |
  | `k_mv`, attention output (36,864 threads) | 48 | 10.6 us | 0.51 ms |
  | `k_mv`, controllers (3,072 and 1,024 threads) | 48 | 10 us | 0.48 ms |
  | `k_attn`, `k_attn_combine` | 96 | 4.8 us | 0.46 ms |
  | `k_mv`, output head | 1 | 430 us | 0.43 ms |
  | `k_ctrl_apply` | 48 | 7.1 us | 0.34 ms |
  | every kernel replaced by an empty one | 533 | 2.4 us | 1.6 ms (the host's launch calls) |

  An empty kernel in place of a small one costs 1 to 2 us in the pipeline.
- **The drafter is as good on the compressed models as on the stock model.** Tokens accepted per step (E[L]) at a
  fixed draft length of 7, Rust AVL prompt, effort low: stock 2.84, Healed Q2_K 3.39, QAD Q2_K 3.49. The fast mode
  was slower than exact decode because a verify step cost 42 ms against 10.8 ms for a decode step, not because of
  the drafter. With K=auto the reported E[L] is lower (1.2 to 2.8): the controller drafts less when a verify step
  is expensive.
- **Kernel compile time is the sum over kernels.** One translation unit for a library took 245 to 310 s; a unit
  with one kernel takes 0.3 s for the front end plus 0.3 to 1.1 s.
- **At 258k tokens three kernels took 30 of 40 ms per token**, each in 8 to 16 threadgroups: sparse attention
  (15.1 ms), page scoring (8.5 ms), tiered sliding-window attention (6.5 ms).

### What changed

1. **The verify step's multiply on tensor cores** (`ink_mm_tc_r16xt8` in `src/gpu/rt/ink_rt.h`). The shape of
   `k_gemm_tc16_bk64_4l` and its relatives (8 tokens x 16 rows, k-steps of 64) ran in the generic loop: 17 of the
   31 ms of a verify step. With `mma.sync.m16n8k16` the weight tile is the A operand and the token block the B
   operand; a thread holds rows g and g + 8 for tokens 2t and 2t + 1. 176 -> 37 us per launch.
2. **Kernels are compiled when they are first launched** (`INK_ONE` in the runtime header, `find_one` in
   `src/gpu/cudalike.rs`). Every kernel of a library is a template that nothing instantiates, and a translation unit
   ends with the entry of one kernel. Each kernel has its own cache file. A run compiles the kernels it uses:
   about 30 for `bench`, not 316. `INK_KERNEL_WHOLE=1` gives the old form.
3. **Split forms of the three long-context kernels** (`src/batch_opt.metal`, `src/kv256k.rs`). An NVIDIA GPU runs a
   threadgroup on one of its 128 processors, so a kernel with 8 threadgroups uses a sixteenth of the card. The
   kernels take the grid (NKV, B, nsplit): threadgroup z has every nsplit-th block of keys (or of pages) and writes
   its part of the online softmax (maximum, sum, weighted values); `k_attn_combine_wht_b` and
   `k_attn_combine_swa_tiered_b` merge the parts and apply the inverse transform and the gate. The page scorer
   writes its scores in the split launch and selects in a second one. Up to 16 threadgroups per head group
   (`INK_SPARSE_SPLIT`, `INK_SWA_SPLIT`; 1 switches a split off). Used on CUDA / ROCm only.

   | Kernel at 258k tokens | Per launch before | Now |
   |---|---:|---:|
   | `k_attn_sparse_wht_b` | 1,884 us | 134 us (+ 18 us combine) |
   | `k_score_pages_wht2` | 1,068 us | 52 us average of its two launches |
   | `k_attn_swa_tiered_b` | 162 us | 26 us (+ 15 us combine) |

4. **Mount of many cartridges** (`inkling-ikv`, `read --sparse`). A cartridge that ends before the last 1,024
   tokens is mounted without its sliding-window tail and conv state; the engine's scratch K/V buffers are kept for
   the whole loop instead of being allocated per cartridge (on this kind of GPU each new shared buffer costs page
   moves between host and device); buffer growth copies through the driver.
5. **Small things with the same bits:** the 24 softmax weights of `k_mix` are computed by four threads instead of by
   all 768 (16.9 -> 14.8 us per launch).
6. **No residency checks when every expert is on the GPU** (`INK_XALL` in the runtime header; the expert pool calls
   `Gpu::set_all_resident` after its preload, and the kernels, which are compiled at their first launch, are then
   compiled without the checks). With the checks every thread of an MoE kernel read the pool's table 16 times with
   volatile loads before it did anything, and every kernel thread read the fault flag. `k_moe_gu_q2k`: 63 -> 26 us
   per launch. Exact decode 93 -> 111 tokens/s (short context), 94 -> 121 (after 2,394 tokens); prefill 3,310 ->
   3,890 tokens/s; stock model 75 -> 88 tokens/s. Same logit hashes. `INK_XALL=0` keeps the checks; a pool that
   does not hold every expert (stock model on a 16 GB card) always has them. This came from the comparison with
   `inky-lambda` below.
7. **Fewer stops for indirect dispatches** (`src/gpu/cudalike.rs`, `Enc::dispatch_indirect_held`). A dispatch whose
   grid a kernel writes makes the driver wait for the queue and read the grid back. The verify step has two per
   layer (expert gate/up and down) and a prefill chunk has four; one kernel writes all grids of a layer. The driver
   now reads 256 bytes at the first of them and takes the grids of the following ones from that; with every expert
   resident it does not read the fault flag at each stop; a kernel that gets its bind block by value needs no copy
   of the grid to the device. Per stop that was one wait, two reads and one write. A verify step at K=7: 27.3 ->
   25.1 ms; fast mode 117 -> 128 tokens/s; prefill of 23 tokens 58 -> 53 ms.
8. **The bind block by value** (`INK_ENTRY` in the runtime header): a kernel compiled on its own takes the block as
   its parameter, so the buffer addresses are kernel parameters and not words each thread reads from device memory.
   Fast mode 114.7 -> 117 tokens/s; exact decode unchanged.
9. **No host pointers into shared buffers in the per-token paths.** On a GPU with memory of its own a shared buffer
   is managed memory: when the CPU reads or writes it through `contents()`, the driver moves the pages it touches to
   the host, and the next kernel that uses them moves them back, a few hundred microseconds per round. The engine
   did that every token: it wrote the token id (`k_embed` took 250 to 390 us for one row), read the logits when
   sampling, read verify results and drafts, rewrote the sparse pool's tables, and grew the K/V buffers by copying
   them through host pointers. All of these now copy through the driver (`Gpu::read`, `Gpu::write`, `Gpu::copy`,
   `metal::buf_read`); `Gpu::read` / `write` themselves used the host pointer for shared buffers before. The K/V
   buffers start at a full sliding window on such a GPU. `INK_GPU_HOST=1` prints the number of host pointers taken
   per phase, which is how the remaining places were found.
   Exact decode 111 -> 144 tokens/s; sampling 58 -> 135; fast mode 128 -> 141; prefill 3,940 -> 4,410 tokens/s;
   the mount of 258k tokens 25.4 -> 12.0 s (its "GPU time" was page moves); decode at 258k tokens 98 -> 102.
   One bug on the way, fixed in the next commit: a host copy of the token buffer for `token_at` missed the tokens
   that the greedy path writes on the GPU.
10. **Reads before arithmetic in `dot_q2k` and `dot_q4k`** (`src/kernels.metal`, CUDA / ROCm forms). The forms read
    a block's bytes where the arithmetic wants them (per row and block: two words of fields, eight scale bytes one
    by one, d and dmin), and each of those is a stop. The new forms issue every read of a block first, as words,
    and then do the same arithmetic. Same bits. 144 -> 149 tokens/s (`dot_q2k`: `k_moe_down_q2k` 18.0 -> 14 us per
    launch, `k_moe_gu_q2k` unchanged at 20 us), then 155 -> 158 (`dot_q4k`: the Q4_K matrices of the attention;
    stock model 113 -> 115).
11. **Fewer reductions in `k_mix`, batched reads in `k_ctrl_apply`.** `k_mix` did 34 `simd_sum` per simdgroup (60 to
    80 ns each), most of them over streams and queries that the job does not have, which are zeros: those are
    skipped (6 to 17 remain). The last threadgroup of `k_ctrl_apply` read 72 partial sums one per stop: now 24 at a
    time, added in the same order. Same bits. `k_mix` 0.96 -> 0.64 ms per token, `k_ctrl_apply` 0.34 -> 0.25;
    149 -> 155.5 tokens/s.
12. **The fault check at kernel entry writes its word once** (`INK_ENTER` in the runtime header; only kernels of a
    pool that can fault have it). An empty kernel with 2,048 threadgroups: 20 -> 13 us; with a stream of reads the
    check costs 1.2 us instead of 7. No measurable change for the stock model in a 12 GB budget, where loading
    experts is the cost (2,275 faults in 279 tokens, 27 tokens/s).
13. **The verify step's Q2_K expert kernels on tensor cores, with integers as the weight operand** (`utc_q2k_block`,
    `ugu_tc_q2k`, `udn_tc_q2k` in `src/verify.metal`). A Q2_K weight is d * (sc * q) - dmin * m with small integers
    and one (sc, m) per 16 weights, so a row times a token over a block of 256 is d * sum((sc q) x) - dmin * sum(m x),
    and both sums are tensor multiplies. The integer n goes into the bits of a half with exponent field 1
    (`0x0400 | n` is 2^-14 + n * 2^-24, exactly): a pair of weights becomes a register with a shift, a mask, a
    multiply and an OR, with no conversion; a third multiply with 2^-14 alone gives the part to subtract. Thread
    (g, t) of the first simdgroup holds gate row g and up row g for two tokens of the tile, so the activation needs
    no reduction over lanes. `k_moe_u_gu_p_q2k` 147 -> 82 us per launch, `k_moe_u_dn_p_q2k` 88 -> 39 us; the verify
    step 24.1 / 17.3 -> 18.6 / 13.6 ms (K=7 / K=auto). `check-spec` passes with the tokens and E[L] it had (dense
    greedy 139 -> 178 tokens/s, sparse 161 -> 170 to 210). On five prompts fast mode at K=auto is 5 to 14% faster
    (101-136 -> 111-155 tokens/s). The verify output changes in the last digits, a near-tie falls differently here
    and there, and the generated text and with it the acceptance changes: on the Rust AVL prompt E[L] went from 2.84
    to 2.25 and that row from 141 to 137 tokens/s; where the text is the same, E[L] is the same. See "Verify
    against exact decode" below for what the accuracy checks can and cannot show.
14. **Measuring switches.** `INK_KSKIP=kernel[@threads],...` leaves kernels out and `INK_KNOP=...` launches an empty
    kernel on their grid. `INK_KSRC=dir` reads `*.metal` and `ink_rt.h` from files instead of the copies in the
    binary, so a kernel variant runs on a GPU without a build (a changed library compiles its kernels again, about
    a second each). `INK_BENCH_CASES=threadgroups:threads:multiply-adds:reads,...` for `bench-launch`.

### What did not work

- **Packing several threadgroups into one device block** (`PACKED` in `src/gpu/mod.rs`, `INK_PACK=1`). A copy of the
  expert gate/up kernel in `inkling bench-dot` went from 32 to 26 us per launch in blocks of 512 threads; in the
  engine decode went from 91 to 86 tokens/s. Explained since: the microbenchmark's kernels had the fault check at
  kernel entry, whose cost grows with the number of threadgroups, and the engine's kernels do not. There is nothing
  for packing to gain. Off by default.
- **Other forms of the Q2_K dot product in `bench-dot`.** The numbers of that benchmark (32 us for the engine's
  form, 20 us for the best, "limit" 16) all contain the same entry check and say little about the engine. What did
  carry over is item 10.
- **One simdgroup per expert in the down kernels** (rows of an expert's product left in threadgroup memory and added
  in the order of the experts): the same bits, 153.9 against 155.1 tokens/s, 122.9 against 126.0 at 256k. Removed.
- **`ld.global.v4`** (one read of 16 bytes per lane): 150 ns against 48 ns for four reads of 4 bytes.
- **Integer operands for the Q4_K matrices of the verify step's dense multiply** (`k_gemm_tc16_bk64_4l`: 40 -> 27 us
  per launch, the verify step another 0.3 to 1.1 ms shorter). Four forms, all less close to exact decode on the
  38-token check than the existing one (largest top-1 logit difference 0.02 with the existing kernel): sc * q on
  the 2^-14 offset 0.54; the nibble alone on the offset with the scale outside 2.4 and, with the min term on the
  offset too, 0.17; true fp16 integers without offset 2.2. The tensor cores round the running sum toward zero, and a
  difference of two sums is only as good as their rounding is alike. Not kept (0.17 is where the verify step was
  before item 13, and on the long sequence below it makes no difference, but the stock model went from 0.14 to
  0.35). The same holds for the Q2_K expert kernels with true fp16 integers (2.0 for the down kernel): item 13 uses
  the offset form, where the three sums are within 5% of each other.
- **Subnormal fp16 operands**: the tensor cores read them as zero.
- **`k_embed`** took 250 to 390 us for one row of the embedding table; reading all blocks of the row first did not
  change that. It was the page of the token id (item 9): 64 us in the profile now.

### Where the time goes now

Exact decode at a short context: 6.4 ms per token (157 tokens/s). The host waits for the GPU about 70% of that
time; its 533 launch calls take 1.3 to 1.7 ms (2.4 to 3.1 us each) and overlap with the GPU's work. The table of
costs per kernel is in "What was measured first" (taken at 144 tokens/s); since then `k_mix` is 0.64 ms per token,
`k_ctrl_apply` 0.25 ms and `k_moe_down_q2k` about 0.7 ms. Reading the weights of a token takes 2.4 ms at the rate
of this card; `k_moe_gu_q2k` takes 20 us per launch where its 12.4 MB are 12.4 us plus a launch, which is not
explained yet.

A verify step at K=7 (18.6 ms; from the profile): `k_moe_u_gu_p_q2k` 3.9 ms (48 launches of 82 us),
`k_gemm_tc16_bk64_4l` 3.9 ms (96 of 40 us), `k_attn_verify_dense_4` 2.3 ms, the drafter's `k_ds_lin_q4` 2.0 ms,
`k_moe_u_dn_p_q2k` 1.9 ms, the output head 1.9 ms, `k_mix_verify` 1.7 ms (121 launches), the router 1.4 ms,
`k_mv_t_bf16_8` 1.3 ms, `k_ds_markov_gate_step` 1.1 ms.

Decode at 258k tokens with cartridges mounted is 9.3 ms per token. In the profile before items 9 to 11 (13.7 ms)
the order was the one of a short context (`k_mv` 23%, `k_moe_gu_q2k` 17%, `k_mix` 11%, `k_moe_down_hcs` 9%), then
sparse attention 8%, tiered sliding-window attention 8% + 4% for its combine kernel, page scoring 6%.

Mount of 257,555 tokens in 133 cartridges (12.0 s with 8 decoder threads): 8.5 s of it is the CPU decoding the
cartridges into fp16 (7.86 GiB; 5.9 s with 16 threads), the GPU waits are 0.3 s. The cartridge's WHT-KV4 is decoded
to fp16 and encoded again into the pool's WHT-KV4.

### Verify against exact decode

`inkling check-verify-tokens` decodes the tokens of a file step by step, runs the same tokens through the verify
path (what fast mode generates from) and compares every position. Q2_K model:

| Sequence | Before item 13 | With item 13 |
|---|---|---|
| the first 38 tokens of `ref/haiku` | argmax 38/38, largest top-1 logit difference 0.201 | 38/38, 0.025 |
| the first 200 tokens of `ref/long` (a prompt) | 186/200; where the argmax agrees, the top-1 logit differs by 0.39 (median), 0.94 (mean) | 185/200; 0.33, 1.19 |
| its first 600 tokens | 461/600; median 0.66 | 465/600; median 0.77 |

On the long sequence the verify path and exact decode are far apart, and that is not from this round: every build
of this port back to the first gives 186/200 to 189/200, also without tensor cores (189/200), with the residency
checks (186/200), in batches of 1 (186/200), and for the stock model (178/200). Of 18 positions looked at, the 6
where the model is sure (top-1 logit 35 to 50) have the same token in decode, verify and prefill, though the logit
of that token differs by 4 to 31 between decode and verify (50.6 against 19.1 at position 236). At the 12 unsure
ones (top-1 logit near 10) the paths go their own ways: prefill agrees with decode at 6, with verify at 3, with
neither at 3, and prefill with and without tensor cores disagree with each other at 7.

The cause is the routing. A layer visit takes the 8 experts with the highest router scores, and the two paths
compute those scores from fp32 (decode) and fp16 (verify, prefill) inputs. `INK_VSTEP=positions` (in
`check-verify-tokens`) prints the experts that each path takes at a position, layer visit by layer visit, each path
on its own history:

| Sequence, position | Top-1 logit, decode / verify | Visits (of 48) where the paths take other experts | First such visit: 8th - 9th router logit |
|---|---|---:|---:|
| `ref/haiku`, 5 / 20 / 37 | agree to 0.01 | 0 / 0 / 0 | |
| `ref/long`, 5 | 16.148 / 16.156 | 0 | |
| 20 | 35.29 / 35.50 | 1 | 0.103 |
| 40 | 41.82 / 42.36 | 9 | 0.005 |
| 200 | 49.48 / 51.24 | 11 | 0.015 |
| 158 | 22.73 / 25.71 | 18 | 0.023 |
| 194 | 39.37 / 31.68 | 21 | 0.067 |
| 86 | 40.76 / 21.30 | 24 | 0.036 |
| 236 | 50.56 / 31.92 | 26 | 0.024 |
| 143 | 36.80 / 43.09 | 31 | 0.047 |

Where the paths take the same experts in all 48 visits, their logits agree to 0.01; a visit that differs has one
expert of the eight exchanged (67 of the 71 visits that the runs printed; two in the other 4), at a place where the 8th and the 9th score
are close; and the more visits differ, the further apart the logits are. One exchanged expert changes the hidden
state, which moves the scores of the visits after it, and the K/V cache carries the difference to the positions
after it, so the number grows along the sequence. The stock model shows the same (0 visits at position 20, 7 to 15
at positions 54 to 236).

So this is a property of hard top-8 routing under two arithmetics, and nothing in the checks points at a fault
in the verify path. What follows: the 38-token check measures how close the arithmetic is and nothing else; on a
long text a kernel of the verify path cannot be told from its predecessor by argmax agreement; and fast mode writes
a different text than exact decode after some hundred tokens, with any set of kernels, each a valid run of the
model at its precision. The Metal backend has the same two paths and should show the same; that has not been run.

### Another CUDA port to compare with

`antstanley/inky-lambda` (GPL-3, like this repository; read at its commit `fce8754`) is a second port of the same
engine: about 5,200 lines of kernels written in CUDA C and compiled with `nvcc` when the program is built, made for
AWS (an L40S with 48 GB, several streams per GPU). All of its numbers are for the stock `Q4_K_M` model on an L40S,
so only the first row of this table compares like with like:

| | inky-lambda (L40S, stock `Q4_K_M`) | Here (RTX 4090) |
|---|---:|---:|
| Exact decode, short context | 119.6 tokens/s with a CUDA graph, 113.2 without | 113 (stock), 157 (Q2_K) |
| Prefill | 3,154 tokens/s (3,616 tokens), 3,467 (2,423 tokens) | 4,430 (Q2_K, 2,394 tokens) |
| Sparse decode near 256k tokens | 71 tokens/s at 240k | 108 at 258k (Q2_K) |
| Mount of a cartridge of 25k tokens | 25 ms | about 1.2 s at the rate of the 258k mount |

**Taken from it:** the residency checks (item 6 above: 93 -> 111 tokens/s) and the bind block by value (item 8).
Its decode kernels have the structure of the ones here (the same grids, the same dot products) and none of the
checks; that difference was the first thing to test.

**In both, made separately:** the sparse attention spread over up to 16 threadgroups with a combine kernel (its
`nsplit=16`; item 3 here), tensor cores for the prefill multiply, quantized blocks read in words before the
arithmetic.

**In it and not here** (when this was written; items 1, 2 and 4 and its loader were done in round 3, in other forms):

1. A token's launches replayed as a CUDA graph: 113.2 -> 119.6 tokens/s in its own table (6%).
2. `k_sample_filter`: a kernel leaves the sampler's candidates (softcapped score within 18 x temperature of the
   maximum), and the host reads about 320 bytes instead of the 800 KiB of logits. Exact decode with sampling here
   reads all logits every token (`eng.logits()` in `src/session.rs`): 143 tokens/s against 157 greedy, 0.6 ms per
   token.
3. Attention on tensor cores in prefill (`k_attn_wmma`) and a stream mix for a batch without barriers
   (`k_mix_b`): the forms to compare `k_attn_verify_dense_4` (2.3 ms of a verify step) and `k_mix_verify` with.
4. Cartridges in the pool's own format, copied into the pool (the last row of the table). Its files were not
   checked against `inkling-ikv`'s.
5. Outside the aim of this port: several streams that share one mounted cartridge, an HTTP / Lambda server, a model
   loader with pinned double buffers (16.28 GiB in 1.7 s), contexts up to 3.25M tokens in 48 GB.

**Here and not in it:** Q2_K (its loader asserts Q4_K for the experts' gate/up matrices and it has no Q2_K
kernels, so the compressed models do not load); the expert pool (its model must fit in VRAM whole, 16.3 GB for the
stock model, so no 12 GB or 16 GB card); the drafter and the verify path (no fast mode); one kernel source for
Metal, CUDA and ROCm with the logit hashes of the Metal engine (it checks against llama.cpp).

### Next, in order

1. **Verify against decode on a long text** (the section above): run `check-verify-tokens --ref ref/long -n 600`
   and `INK_VSTEP=20,236 ... -n 240` on the Metal backend, to see that it shows the same exchanges of experts.
2. **Fast mode.** It needs a verify step well under 13 ms to be worth having on this card. `k_gemm_tc16_bk64_4l`
   (3.9 ms: integer operands are faster and less accurate, see above; a form whose sums round alike for sc * q up to
   945 is missing), `k_attn_verify_dense_4` (2.3 ms), the drafter (`k_ds_lin_q4` 2.0 ms, `k_ds_markov_gate_step`
   1.1 ms), the output head (1.9 ms), `k_mix_verify` (121 launches).
3. **Decode.** `k_moe_gu_q2k` (20 us against 15); the router and controller `k_mv` (reads first in `dot_bf16`; the
   top-k in the last threadgroup has 16 reductions; `last_tg` has two device fences of 250 ns); `k_attn`.
   From the comparison above: a candidate filter on the GPU for sampling (0.6 ms per token), and a CUDA graph for
   the launches of a token.
4. **The mount**: copy a cartridge's pages into the pool without the round trip through fp16.

## Optimization round 3: a 12 GB card, and what another port had (2026-12-03)

Card for every number in this section: RTX 4070 Ti (12 GB, 60 processors, 504 GB/s of memory bandwidth, community
cloud), 64-core host. Model: `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (8.3 GB), unless a row names the stock
model. The round did two things: everything `antstanley/inky-lambda` does that this port lacked (see the comparison in
round 2), except several streams per GPU, its Lambda / HTTP server and contexts above 262,144 tokens; and the first
measurements on a card of the size the Q2_K model is made for.

### Result

| What | Start of this round | Now |
|---|---:|---:|
| Exact decode, short context, greedy | 120.6 tokens/s | 127.9 tokens/s |
| Exact decode with sampling (temperature 1.0) | 117.5 tokens/s | 126.1 tokens/s |
| Exact decode after a prompt of 2,394 tokens | 104.6 tokens/s | 110.2 tokens/s |
| Exact decode, 1,024 tokens generated (greedy / sampled) | not measured | 121.2 / 120.4 tokens/s |
| Dense engine at 33,274 tokens (`-c 49152`) | 70.3 tokens/s | 71.8 tokens/s |
| `read --sparse`, one cartridge of 29,399 tokens: mount / time to first token | 1,150 / 1,465 ms | 172 / 496 ms |
| ... 43 cartridges, 62,797 tokens | 1,900 / 2,185 ms | 311 / 641 ms |
| ... 133 cartridges, 257,555 tokens | 6,400 / 7,650 ms | 876 / 1,268 ms |
| Decode with 62,828 tokens mounted (pool of 65,536) | 96 tokens/s | 97 tokens/s |
| Decode with 119,854 tokens mounted (pool of 131,072) | 49.5 tokens/s | 93.9 tokens/s |
| Decode with 257,586 tokens mounted (pool of 262,144) | 49.7 tokens/s | 87.5 tokens/s |
| Expert preload at load (6.8 GiB) | 1,135 ms | 990 ms |
| Prefill, 2,394 tokens | 2,450 tokens/s | the same |
| Fast mode (`--turbo ws3p`, K=auto) | 100 tokens/s | 101 tokens/s |

Checks: the logit hashes of decode (`c05cd0e659d28a5a`) and prefill (`f61627736e05dfdb`) and of the stock model with
its pool of 57% of the experts (`32ccfc93b79efdaa`) are unchanged. The text of a greedy run and of sampled runs
(seeds 7 and 8, 200 tokens) is the same with the old path (host sampler, waits for the whole queue, no graphs) and the
new one. After a mount, the pool's packed K/V, its scales, its four sliding-window buffers and its conv state hash
the same with the CPU decoder and with the kernels (1, 43 and 133 cartridges), and the answers are the same.
`check-spec` passes on dense and sparse; `inkling-ikv check` passes.

### What a 12 GB card holds

The Q2_K model takes 7.76 GiB (1.09 dense, 6.67 for all 3,072 experts). A fresh 12 GB card has 11.3 GiB free; the
engine uses 10.8.

| Use | What fits | Decode |
|---|---|---:|
| Short context | everything | 128 tokens/s |
| Dense engine, `-c 49152` | a prompt of 33k tokens (1.27 GiB of fp16 K/V) | 72 tokens/s |
| Cartridges in the pool, `-c 65536` | 63k tokens mounted | 97 tokens/s |
| Cartridges in the pool, `-c 131072` | 120k tokens mounted | 94 tokens/s |
| Cartridges in the pool, `-c 262144` | 258k tokens mounted, 11.0 of 12.3 GiB in use | 87.5 tokens/s |
| Stock `Q4_K_M` model (16.3 GiB) | 57% of its experts | 26 to 31 tokens/s |

**The limit is all or nothing.** While every expert is on the device, the kernels are compiled without residency
checks, steps overlap in the queue and are sent as graphs. With one expert missing none of that holds, and the kernels
that need it fault: a pool of 196,608 tokens with 96% of the experts gave 56 tokens/s, the same as with 75%. The line
the engine prints at load shows which case a run is in (`... expert pool 6.67 GiB (3072 of 3072 experts, 100%)`).
Before this round a pool above 65,536 tokens was in the slow case on this card (item 6).

For this card the pool is the better place for a long context than the dense engine: at 30k tokens it decodes at 98
against 72 tokens/s and holds the K/V in a quarter of the memory.

### Cards with 16 and 24 GB

One pass with the build of this round on an RTX 4090 (24 GB, secure cloud, 32-core host), against the paths of the
start of the round on the same card (`INK_NO_MARKS=1 INK_GRAPH=0 INK_GPU_SAMPLE=0`, and for cartridges
`INK_IKV_GPU_DECODE=0 INK_SPARSE_DENSE_CTX=0`). No 16 GB card could be rented that day; the rows "16 GB budget" are
the RTX 4090 with `INK_VRAM=15`, which limits what the engine uses and not what the card is.

| What | Before | Now |
|---|---:|---:|
| Q2_K, exact decode, short context, greedy | 162.6 tokens/s | 177.0 tokens/s |
| Q2_K, exact decode with sampling | not measured there | 174.2 tokens/s |
| Q2_K, 133 cartridges (257,555 tokens): mount / time to first token | 4,050 / 4,309 ms | 382 / 639 ms |
| Q2_K, decode with those 257,586 tokens mounted | 111.3 tokens/s | 116.0 tokens/s |
| Q2_K, one cartridge of 29,399 tokens: mount / time to first token / decode | not measured there | 70 ms / 264 ms / 129.4 tokens/s |
| Q2_K, 16 GB budget: exact decode short; 257,586 tokens mounted | not measured | 177.1; 116.7 tokens/s (every expert resident) |
| Stock `Q4_K_M`, exact decode, short context | 116.8 tokens/s | 124.8 tokens/s |
| Stock `Q4_K_M`, 16 GB budget (85% of its experts) | not measured | 56.6 tokens/s |

The hashes, the verify check, `check-spec` and the pool hash after the mount are the ones of the 12 GB card; the
sampled text for seed 7 is the same on both cards. A cartridge packed on either card has the same hash.
The stock model on 16 GB is in the slow case (see "all or nothing" above); the Q2_K model is not, up to a pool of
262,144 tokens.

### What was measured first

- **The two steps "in flight" never overlapped.** `Session::generate` keeps two decode steps in the queue so that the
  host is not between them. On this backend `waitUntilCompleted` waited for the whole stream, and so did every
  `Gpu::read` (the token id). `INK_GPU_HOST=1`: 255 waits for the queue per 256 tokens; the GPU stood still while
  the host encoded the next step (0.25 ms per token on this host, 0.5 ms on the RTX 4090 host of round 2).
- **A kernel in a graph costs less than a kernel launched by itself.** With every step sent as a CUDA graph the
  token takes 0.29 ms less (533 kernels: 0.54 us each). The host has time to spare in both cases (it waits 97% of
  the time), so the difference is on the device.
- **A graph must survive a change of grids.** The first form recorded a graph per list of (kernel, grid, buffers):
  the attention grids change every 32 tokens, so 256 tokens recorded 16 graphs at 9 ms each and most of the gain was
  gone. The form that stayed keys a graph by its list of kernels and gives changed nodes new parameters
  (`cuGraphExecKernelNodeSetParams`): 2 graphs per run, 3 node updates per token.
- **A mount was host work.** One cartridge of 29,399 tokens: 1,229 ms, of which 72 ms in kernels. The CPU decoded
  0.90 GiB of fp16 (0.61 s with 16 threads) and copied it to the device. Of the 72 ms, 60 were
  `k_swa_load_from_engine`, and that was not the kernel: the sliding-window ring had been written through a host
  pointer, and the kernel's first reads moved its pages back to the device (1.2 ms once that was fixed).
- **Where the experts went.** `Engine::load` set aside room for dense fp16 K/V at the engine's context, which for a
  pool session was 65,536 to 131,072 tokens (2 to 4 GiB): the scratch space of the old mount. The pool itself was
  not in the account. Measured pool memory: its pages, scales and summaries plus 256 MiB.
- **The profile overstates small kernels.** `INK_GPU_PROF=1` waits after every launch, which adds about 5 us to
  each: the profile of a token sums to 10.45 ms, a token takes 7.82 ms. Subtracting 5 us per launch gives the table
  under "Where the time goes now".

### What changed

1. **Waits per command buffer** (`src/gpu/cudalike.rs`: marks; `src/gpu/mod.rs`). An event is recorded behind the
   launches of each command buffer; `waitUntilCompleted` waits for that event when no kernel can report a fault
   (every expert resident). `Gpu::read_done` / `Engine::token_at_done` read a finished result without waiting for
   what was queued later. 120.6 -> 123.4 tokens/s. `INK_NO_MARKS=1`: as before.
2. **CUDA graphs** (`submit_graph`; the idea is from inky-lambda). The second time a list of kernels is seen it is
   recorded: one copy of the setBytes data from a fixed host region to a fixed device region, then the kernels,
   their bind blocks by value. Later command buffers with the same kernels copy their setBytes data into the host
   region, update the nodes whose grid or bind block differs, and send the graph with one call. A graph is in use
   until its last launch is known complete, so two steps in the queue use two graphs. Only for command buffers
   without indirect dispatches, and only with every expert resident. 123.4 -> 127.9 tokens/s. `INK_GRAPH=0`: off.
3. **The sampler on the device** (`k_smp_thr`, `k_smp_collect`, `k_smp_draw` in `src/kernels.metal`; CUDA / ROCm).
   Sampling read 0.8 MB of logits per token and put the host between two steps. The kernels do what
   `src/sampler.rs` does and write the token where the next step reads it, so a sampled run is pipelined like a
   greedy one. The list of the K largest logits is exact: the K-th largest of 256 candidates (the 8 largest of each
   of 32 parts of the vocabulary) is a lower bound of the K-th largest logit, and every logit at or above it is
   collected. inky-lambda filters candidates on the device and samples on the host. 117.5 -> 126.1 tokens/s.
   `INK_GPU_SAMPLE=0`: the host sampler. Not enabled on Metal (not tried there).
4. **Cartridge pages go straight into the pool** (`k_ikv4_to_wht_compress`, `Kv256kPool::append_ikv4_kv`;
   `inkling-ikv`: `append_ikv4_pages`). The kernel takes the WHT-KV4 records of the file (132 bytes per K/V pair),
   undoes the cartridge's rotation, adds its K mean, rounds to fp16 as the CPU decoder does, and packs with the
   pool's own rotation and scale. The pool's format differs from the cartridge's (other signs, a uniform quantizer
   against Lloyd-Max levels), so this is a conversion on the device and not a copy; it gives the pool the bits the
   old path gave it. The level x scale products are a table (a product in the kernel would be fused into the first
   addition of the transform). The engine's K/V buffer is no longer the scratch space of a mount.
   `INK_IKV_GPU_DECODE=0`: the CPU decoder.
5. **The sliding-window tail on the device, and no host pointers in a mount** (`k_ikv4_swa_to_fp16`; `inkling-ikv`:
   `mount_swa_slice_gpu`, `mount_cs_into_engine`). The tail of 1,024 tokens took the CPU 166 ms; the kernel takes 16.
6. **The memory account of a session with a pool** (`DENSE_RESERVE_CTX`, `EXTRA_RESERVE_BYTES` in `src/engine.rs`;
   `inkling-ikv`: `set_sparse_reserve`). The session tells the engine the dense context it really uses (16,384
   tokens) and the bytes of its pool. If the experts then still do not all fit, but would with a prefill batch of
   256 tokens and dense K/V for 4,096, the engine takes those. A cartridge that is not mounted from its pages is
   stitched in slices of the dense context that was set aside.
7. **Weights through page-locked buffers** (`CudaDrv::h2d_many`; after inky-lambda's loader). Threads copy ranges
   of the mapped file into one of two page-locked buffers of 64 MiB while the stream copies the other to the
   device. 1,135 -> 990 ms for 6.8 GiB; 4 threads are as fast as 16 on this host (7 GiB/s to the device).

### What did not work

- **Ending the process without destructors.** A run of one token ends 1.2 s after its last line. That time is the
  driver freeing 8 GiB when the process goes; skipping the destructors and the exit handlers changes nothing.
- **Loads before sums in `dot_bf16`** (the router and controller matrices of `k_mv`). With the loads of 9 steps
  issued first those launches are 1 to 2 us faster, and the launches of the large matrices in the same kernel 9 us
  slower (more registers per thread): 127.9 -> 119.8 tokens/s. With 5 steps: no change in the total.
- **`k_mv` without the Q2_K and Q3_K paths** (a kernel with fewer branches): no change.
- **`k_attn_combine` merged into `k_attn`** (`INK_FUSE_COMB=1`, 48 launches fewer per token): 127.9 -> 126.8.
- **The batched copy (`write_many`) for the sliding-window tail of a dense stitch**, in place of 640 single
  copies: a stitch of 12 cartridges 570 -> 880 ms. Page-locking two buffers of 64 MiB per call costs more than the
  copies; the batched form stays for the weights, which are loaded once. (The dense stitch is about 130 ms slower
  than at the start of the round on a time to first token of 2 s: the single copies against writes through a host
  pointer. The pool path, which the guide recommends, does not use either.)
- **An fp16 sliding-window pool instead of the tiered one** (`use_tiered_swa: false`): 96.6 -> 93.5 tokens/s at 63k
  tokens, 93.9 -> 90.7 at 120k.

Measured and left as a switch, because it changes the answer: **fewer full-attention pages on the GPU**
(`INK_IKV_HOT_PAGES=N` of `inkling-ikv`). A page the scorer selects that is not on the GPU is attended through its
summary. With 1,024 of 4,104 pages, 258k tokens decode at 90.5 tokens/s with 9.4 GiB in use (87.4 and 11.0 GiB with
all pages), and the mount takes 3.9 s instead of 0.8. On a budget of 9.5 GiB (a 12 GB card with a desktop on it) and
a pool of 131,072 tokens it is the difference between 87% of the experts at 57 tokens/s and all of them at 96.

What the residency checks cost when nothing is missing (`INK_XALL=0`: checks in every kernel, no marks, no graphs):
128.4 -> 102.1 tokens/s. The rest of the way down to 56 with experts missing is faults.

### Where the time goes now

Exact decode at a short context, per token (profile less 5 us per launch; the token takes 7.82 ms):

| Kernel | Per token | What it is |
|---|---:|---|
| `k_mv`, q / k / v / gate / rel of a layer visit (48 launches) | 1.4 ms | 11 MB each: 22 us at the card's bandwidth, 30 measured |
| `k_mv`, output head (1) | 0.84 ms | 380 MB: 0.75 ms at the card's bandwidth |
| `k_mv`, attention output matrix (48) | 0.65 ms | 4 MB each |
| `k_mv`, router and controllers (96) | 0.77 ms | 0.6 MB each: latency, not bandwidth |
| `k_moe_gu_q2k` (48) | 1.65 ms | 8 experts each |
| `k_moe_down_q2k` (48) | 0.95 ms | |
| `k_mix` (97) | 0.67 ms | |
| `k_attn`, `k_attn_combine`, `k_ctrl_apply` | 0.8 ms | |

A token reads 2.42 GB of weights: 4.8 ms at 504 GB/s. This card is within a factor of 1.6 of its memory, the RTX 4090
(1,000 GB/s) within 2.2. On cards of this class the bytes per token are the lever, and the Q2_K model's are now
0.85 GB of experts, 1.15 GB of dense matrices (Q4_K, v in Q6_K) and 0.38 GB of output head (Q6_K).

Decode with cartridges mounted costs 2.2 ms per token more than a short context at 29k tokens and 2.9 ms more at 258k:
tiered sliding-window attention and its combine kernel (1.2 ms against 0.45 for the dense form), sparse attention
of the 8 full-attention visits (0.9 to 1.2 ms), page scoring (0.3 ms at 29k, 1.2 ms at 258k).

Around a mount, two small prefills now cost more than the mount: the system prompt of 14 tokens 176 ms (99 ms in
kernels, 85 ms in the host with 8 host pointers into shared buffers), the question of 17 tokens 132 ms (578 waits).

### What was run, and what was not

Run on the RTX 4070 Ti with the Q2_K model, with the result stated in this section:

- Exact decode, greedy and sampled (temperature 1.0, top-k 64, top-p 0.95), 256 and 1,024 tokens; prefill of 23 and
  2,394 tokens; the dense engine at 33k tokens. Logit hashes of decode and prefill; text of 200 tokens against the
  old path (greedy, seeds 7 and 8).
- The verify path check (32 positions in batches of 8), fast mode (`--turbo ws3p`, `run` with its defaults),
  `check-spec` on dense and sparse.
- `inkling-ikv read --sparse` with 1, 43, 64 and 133 cartridges; pools of 65,536, 131,072, 196,608 and 262,144
  tokens; budgets of 9.5 and 10 GiB (`INK_VRAM`). Pool and sliding-window hashes with the CPU decoder against the
  kernels. The CPU decoder with a scratch space smaller than the cartridge (slices): the same hashes.
- `inkling-ikv check`, `read --ikv` (dense), `pack`, `pack-list`; `bench-256k` with one stream.
- The stock model with a pool of 57% of its experts (fault path): hash and speed.
- The emulator build of every library and its self-test, and NVRTC on the self-test library
  (`tools/modal_emu_check.py`).

Run on the RTX 4090: the one pass of "Cards with 16 and 24 GB".

Not run:

- **Metal** was not run in this round. It was run afterwards: see "Regression on Metal" below.
- **ROCm / HIP.** Marks and graphs are off there (waits are for the whole stream, as before). The new kernels
  (sampler, cartridge pages, sliding-window tail) would be used; they compile in the emulator, they did not run
  on an AMD card.
- **A real 16 GB card**, and any 12 GB card other than the RTX 4070 Ti.
- **The harness** (`inkling-ikv` TUI and worker). `read --sparse` sets up its pool the same way, and
  `set_sparse_reserve` is called when the harness starts sparse; a session did not run.
- **Cartridges of the other codecs** (fp16, WHT-K3V2). They take the CPU decoder; the slice path for long ones
  ran only with WHT-KV4 cartridges forced onto it.
- **8-bit dense K/V** (`--kv8`): the sliding-window tail is decoded on the CPU there.
- **Several streams** in a pool or in the batched engine with marks and graphs; `--kv-disk`.
- **The sampler on the device with other settings:** top-k above 64 falls back to the host sampler (not run);
  other temperatures and top-p values, LoopCD, and a stop at an end-of-sequence token in a sampled run were not
  checked one by one.
- **A context that outgrows the memory account:** a system prompt longer than the dense context that was set aside
  for a pool session (16,384 tokens, or 4,096 after the automatic fit) takes managed memory beyond the account;
  what that costs was not measured.

### Next, in order

1. The two small prefills around a mount (above): with a mount of 70 to 170 ms they are most of the time to the
   first token.
2. The slow case: a card that misses a few experts loses half its speed. Softer forms: fewer pages on the GPU by
   choice of the engine (it changes the answer, see above), or kernels that check residency only for the experts
   of the step.
3. Decode with a pool: the tiered sliding-window attention (1.2 ms per token against 0.45 for the dense form).
4. Bytes per token on 12 GB cards: a question for the model (dense matrices and output head below Q4_K / Q6_K).
5. Fast mode: at 101 tokens/s against 128 for exact decode it is not worth using on this card either.
6. The items of "Not run" that matter to a user: the harness, a real 16 GB card.

## Regression on Metal (2026-12-03)

The port and the three optimization rounds are not meant to change what the Metal backend computes, or how fast.
This is the check of that, on a MacBook Pro with an Apple M4 Max (128 GB, macOS 26.6).

- **Baseline:** `feat/m1-m4-and-compressed-models` (`b103582`): upstream `main` (`41f3bd6`) with the support for
  M1 to M4. The port stack sits on top of it.
- **Under test:** `feat/session-forks`: `opt/cuda-kernels` (`fc823f4`) with the session forks of upstream's pull
  request 9 and `check-fork`.
- Both built with `cargo build --release` and run one after the other with the same model files.

| Check | Baseline | This stack |
|---|---|---|
| Logit hash, decode, stock `Q4_K_M` (`check-tokens --ref ref/haiku`) | `546384f34e0a1858`, 39/39 | the same |
| Logit hash, prefill of 40 tokens, stock (`INK_PF=40`) | `ddfecce66e84d269`, 21/21 | the same |
| Logit hash, decode, Q2_K (`--ref ref/haiku.ff1024-healed-q2k`) | `1a8f6ce5a0e33cc8`, 39/39 | the same |
| Logit hash, prefill of 40 tokens, Q2_K | `844b2b244b99f339`, 21/21 | the same |
| `check-spec` (speculative decoding, dense and sparse), both models | passes | passes |
| `bench-256k`, parts 1 to 4 (codec cosines, page scoring and needle recall, 48-layer KL and argmax, radix and LRU) | | the same text with the timings masked |
| `inkling-ikv check -n 32 -c 8192` (upstream `inkling-ikv` `4756286` on the baseline, the merged `cuda-port` on this stack, the same input files) | | no line differs with the timings masked |
| `check-fork`, both models | (does not exist) | passes |

The baseline has no `check-tokens`; the function was added to a scratch copy of it for the hashes.

Speed, stock model, the two builds run alternately (the machine was in use: the same binary varies by 20% from one
minute to the next, so only pairs are compared):

| | Baseline | This stack |
|---|---:|---:|
| Dense prefill of 2,394 tokens, four pairs | 675 to 730 tokens/s | 664 to 712 |
| Dense decode, two pairs | 55.0 and 58.9 tokens/s | 55.2 and 59.6 |
| Sparse pool at 262,144 tokens, one stream, time per step, ten pairs | median 32.0 ms | median 32.2 ms |

No difference beyond the noise of the machine.

What the Metal compiler sees differently from the baseline (found by removing the `#ifdef INK_RT_H` blocks from the
kernel sources of both and comparing): `INK_XW` in place of the expert address expression (it expands to the same
expression), nine `#pragma unroll` on accumulator loops of `prefill.metal`, and the split forms of the three
long-context kernels, whose number of parts is an argument (1 on Metal) and no longer a constant. None of them
shows in the timings above.

Not run on Metal: an M1, M2, M3 or M5; the batched engine beyond `bench-256k`; the multi-stream and persona
servers.

`tools/metal_smoke.sh` runs the short form of this (hashes, `check-spec`, `check-fork`, the cartridge check and
two requests through the server) in a few minutes.

## Regression on CUDA after the merges (2026-12-03, RTX 5080)

After upstream's `inkling-ikv` 0.2.1, the session forks and the ROCm pull request (8) were merged, the build of
the afternoon (engine `7632413`, `inkling-ikv` `4388ce0`: the state the round-3 numbers come from) and the merged
build (engine `054d084`, `inkling-ikv` `7339cb3`) ran the same commands on one pod: an RTX 5080 (16 GB, driver
580.178), Q2_K model. No RTX 4070 Ti was to be had that hour.

| | Afternoon build | Merged build |
|---|---|---|
| `gpu-selftest` | all pass | all pass |
| Logit hash, decode (`check-tokens`) | `c05cd0e659d28a5a`, 39/39 | the same |
| Logit hash, prefill of 40 tokens | `bb798b307d055011`, 20/21 | the same |
| Prefill of 2,394 tokens | 3,080 tokens/s | 3,075 |
| Decode after that prompt | 128.4 tokens/s | 128.4 |
| Decode, short context, greedy / sampled | 150.2 / 147.6 tokens/s | 149.9 / 147.6 |
| `check-spec`, kernels compiled: dense, sparse exact, sparse speculative | 108.4, 125.6, 115.5 tokens/s; passes | 108.3, 125.4, 115.5; passes |
| `inkling-ikv check -n 32 -c 8192` | | the same values (three more codec rows are printed) |
| 43 cartridges of the same files (62,797 tokens, `pack-list --kv-bits 4`) | | byte-identical files |
| `read --sparse` of them: hashes of packed K/V, scales, sliding window, conv state | | the same for the old build, the new build, the new build with the CPU decoder, and the new cartridges |
| Mount of the 43 cartridges / decode at 62,826 tokens | 109.2 tokens/s | 167 to 186 ms / 109.2 tokens/s |

(The prefill hash of this card is not the one of the RTX 4070 Ti and the RTX 4090, and one of 21 tokens differs
from the reference: the open item of the RTX 5080 in `cuda_rocm_port.md`. Both builds give it.)

New in the merged build, first run on CUDA:

- **`check-fork` passes** (a fork takes 19 ms at 2,400 tokens; 1 to 4 ms on an Apple GPU).
- **The server** (`inkling-ikv serve`, exact mode, pool of 65,536 tokens) with a test client: a prompt of 2,452
  tokens is read in 1.05 s; the next turn finds 2,451 of its tokens kept and reads 68 in 0.18 s; the answers
  come at 122 tokens/s. Tool calls (plain and streaming), stop sequences and the Anthropic and Ollama formats
  answer as on an Apple GPU.
- **With cartridges** (pool of 131,072): a first turn with a file in it mounts 7,993 tokens and reads 41 in
  0.35 s; the second turn keeps 8,033, mounts 7,202 and reads 28 in 0.34 s; a third takes 0.15 s. Answers at
  113 to 117 tokens/s. Idle packing of a file of 8,000 tokens takes 5.7 s.
- **Fast mode** in the server works (91 to 100 tokens/s; its first request compiles kernels).
- **The dense engine** keeps its one conversation too, at 0.27 to 0.57 s per request: its checkpoint is copied
  through host pointers into managed memory. Not optimized.
- **A 12 GB budget** (`INK_VRAM=11.6`): every expert stays on the device with pools of 65,536, 131,072 and
  262,144 tokens (9.4, 9.9 and 11.1 GiB in use), 122 tokens/s. The server now tells the engine what its pool
  needs before the model is loaded, as `read --sparse` does.

Not run that night: a card with 12 GB of its own; the stock model; Claude Code or OpenCode against the server on
CUDA (they ran against it on an Apple GPU); ROCm with the merged build (the author of pull request 8 ran its
head on an RX 6750 XT).

Merged after this run and not run on an NVIDIA card: the second ROCm pull request (10). It adds a path for AMD
cards without concurrent managed access and a matrix multiply for AMD; on NVIDIA it changes two things in the
host code (every launch, read and write asks whether host copies of buffers exist, and set-up buffers are copied
to the card explicitly), and the kernels NVIDIA compiles stay the ones measured here. Its AMD numbers (decode 78
to 90 tokens/s, prefill 259 on an RX 6750 XT) are in `cuda_rocm_port.md`.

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

The same profile with `INK_KERNEL_FLAGS=-DINK_MATMUL_NOP` (the multiply returns at once, the results are
wrong) shows how much of each batch kernel is the multiply and how much is weight unpacking and token
grouping. The prefill then takes 1.58 s in 3,453 launches instead of 44.8 s: the multiply is about 96% of
the prefill time.

| Kernel, multiply switched off | Launches | Total | One launch | One launch with the multiply |
|---|---:|---:|---:|---:|
| `k_moe_sg8` | 282 | 748 ms | 2.65 ms | 50 ms |
| `k_gemm_sg8` | 570 | 290 ms | 0.51 ms | 20 ms |
| `k_tohalf` | 144 | 87 ms | 0.61 ms | |
| `k_attn_h` | 144 | 77 ms | 0.53 ms | 33 ms |
| `k_postconv_b` | 288 | 69 ms | 0.24 ms | |
| `k_ctrl_gf` | 144 | 61 ms | 0.42 ms | |
| `k_kvcopy` | 200 | 36 ms | 0.18 ms | |

Compare the times of one launch, not the totals: with wrong results the tokens go to other experts, so
the launch counts differ from the table above (`k_moe_sg4` is not among the first seven rows here, and
the job kept only those). Weight unpacking and token grouping are about 5% of a `k_moe_sg8` launch and
about 3% of a `k_gemm_sg8` launch.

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

With 128 generated tokens instead of 64 (`bench --fast -n 128`): 25.0 tokens/s, `E[L]=1.09`, 58.8% of the
drafted tokens accepted, 75.6 ms per verify step. With 64 tokens 88.9% were accepted.

Short prompt (23 tokens), `run` against `run --slow`, 48 tokens: Q2_K model 18.5 against 18.4 tokens/s
(`E[L]=1.31`, 91.7% accepted); stock model 10.5 against 8.9 tokens/s (`E[L]=1.12`, 62.5% accepted).

Not measured yet: `bench --fast` with the stock model.

## Where to work, in order (before the optimization round)

Items 1 and 2 are done and item 7 (b) is done (see "Optimization round 1" at the top); the current list is there.

1. **The tensor multiply in `ink_rt.h` (`matmul2d::run`, `ink_coop`).** 98.7% of prefill and the
   verify step of the fast mode go through it, and the multiply itself is about 96% of the prefill
   time (see the profile with `INK_MATMUL_NOP` above). Write the hot shapes by hand instead of the generic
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
8. **The expert pool when the model does not fit.** See the next section: with the Q2_K model a pool
   that holds 55% of the experts halves the decode speed, and the stock model on a 16 GB card is in
   that situation (78%).
9. **AMD.** Nothing here was timed on an AMD GPU. The same four prefill kernels will dominate. On
   cards without HMM support the managed-memory buffers are the first thing to check (see Limits in
   the port document).

## The expert pool with the stock model

The stock `Q4_K_M` model (16.3 GiB) does not fit the card, so part of the experts load on demand. Same
benchmark as above (`bench --slow`, 2,394-token prompt, 64 generated tokens); the pool numbers are for the
whole benchmark, prefill and decode together.

| Model and budget | Experts on the GPU | Prefill | Decode | Faults | Experts loaded | Load time | Replaced | Launches run again |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2_K, default budget | 100% | 52.4 tokens/s | 28.0 tokens/s | 235 | 3,027 (6.5 GiB) | 2.7 s | 0 | 16,725 |
| Q2_K, `--vram 6` | 55% | 46.2 tokens/s | 14.6 tokens/s | 1,310 | 11,945 (25.8 GiB) | 9.7 s | 10,251 | 343,352 |
| Q3_K, `--vram 12` | 100% | 51.1 tokens/s | 26.7 tokens/s | 241 | 3,022 (8.6 GiB) | 3.6 s | 0 | 22,105 |
| Stock, default budget | 78% | 40.0 tokens/s | 11.6 tokens/s | 725 | 8,329 (42.6 GiB) | 18.9 s | 5,919 | 180,865 |
| Stock, `--vram 12` | 65% | 35.3 tokens/s | 8.3 tokens/s | 1,189 | 11,523 (57.4 GiB) | 30.3 s | 9,537 | 321,157 |

What the rows show:

- A long prompt uses almost every expert: the 2,394-token prompt touched 3,027 of the 3,072. So a pool
  that holds 78% of the experts replaces experts all the time during prefill, and decode starts with
  the experts that the end of the prompt left in the pool.
- With the stock model and the default budget the pool loaded 2.8 times the size of all experts
  (15.2 GiB) in one benchmark. The load rate is 1.9 to 2.7 GiB/s from the page cache.
- After a fault the driver runs the rest of the command buffer again: 250 to 270 launches per fault in
  the three rows where the pool is too small, 70 to 90 where it holds every expert.

Places to look: which experts the pool keeps when the prefill ends (the clock policy has no notion of
prefill and decode), the number of copies per fault round (the host loads a unit with two weight copies
and two table writes, `repair` in `src/gpu/xpool.rs`), and the number of launches between a fault and
the point where the host sees it.

## A current card: RTX 5080

RTX 5080 (16 GB), driver 580.105, the same container and compiler (NVRTC 12.4), 64 CPU cores. The same
benchmark as above.

| Part | T4 | RTX 5080 | Factor |
|---|---:|---:|---:|
| Q2_K model: prefill, exact path | 52.4 tokens/s | 221.2 tokens/s | 4.2 |
| Q2_K model: decode, exact path | 28.0 tokens/s | 80.4 tokens/s | 2.9 |
| Q2_K model: decode, fast mode (`bench --fast -n 128`) | 25.0 tokens/s | 68.9 tokens/s | 2.8 |
| Stock model, default budget: prefill / decode | 40.0 / 11.6 tokens/s | 171.9 / 35.3 tokens/s | 4.3 / 3.0 |
| Stock model, `--vram 12`: prefill / decode | 35.3 / 8.3 tokens/s | 152.2 / 23.7 tokens/s | 4.3 / 2.9 |
| Kernel compile at the first start (Q2_K geometry) | 184 s | 154 s | |
| Expert load rate | 1.9 to 2.7 GiB/s | 7.6 GiB/s | |

The picture is the same as on the T4, with one shift.

**Prefill** (Q2_K, 10.5 s in 3,838 launches): the same four kernels take 97% of the time.

| Kernel | Launches | Total | Share | One launch | One launch on the T4 |
|---|---:|---:|---:|---:|---:|
| `k_moe_sg8` | 306 | 3.36 s | 32.1% | 11.0 ms | 50 ms |
| `k_moe_sg4` | 370 | 3.19 s | 30.6% | 8.6 ms | 35 ms |
| `k_gemm_sg8` | 570 | 2.91 s | 27.8% | 5.1 ms | 20 ms |
| `k_attn_h` | 144 | 0.71 s | 6.8% | 4.9 ms | 33 ms |

The expert GEMMs do 6.5 x 10^12 multiply-adds in 6.55 s: about 1 TFLOPS. Item 1 of the list (the tensor
multiply) is the first thing to do on this card too.

**Decode** (Q2_K, 14.2 ms per token in 539 launches):

| Kernel | Launches per token | Share | One launch | One launch on the T4 |
|---|---:|---:|---:|---:|
| `k_mv` | 194 | 32.1% | 23.5 us | 70 us |
| `k_moe_gu_q2k` | 49 | 22.8% | 66.5 us | 180 us |
| `k_attn` | 48 | 13.1% | 38.4 us | 89 us |
| `k_mix` | 98 | 12.3% | 17.7 us | 27 us |
| `k_moe_down_q2k` | 49 | 9.8% | 28.6 us | 95 us |
| `k_ctrl_apply` | 48 | 5.4% | 15.9 us | 23 us |
| `k_attn_combine` | 48 | 3.0% | 8.7 us | 9 us |

The shift: the fixed cost of a launch is the same on both cards (the smallest kernels take 8.4 to 8.7
microseconds), while the work per launch became 2 to 3 times faster. 539 launches x 8.5 microseconds are
4.6 ms per token: 32% of the decode time on this card, against 12% on the T4. So item 4 (fewer launches per
token) weighs more on a current card than the T4 numbers suggest.

**Fast mode** (`bench --fast -n 128`, Q2_K): 68.9 tokens/s against 80.4 tokens/s for the exact path, `E[L]=1.18`,
52.8% of the drafted tokens accepted, 26.1 ms per verify step. As on the T4, the fast mode does not pay with
this model.

**Stock model, 82% of the experts on the GPU.** The decode part of the profile has 173,432 launches for 64
tokens. With every expert on the GPU (the Q2_K run) it has 34,469. The difference, about 139,000 launches,
is launches that run again after a fault; nearly all of them return at once. At the fixed cost of a launch
that is about 1.2 s of the 2.2 s that the decode kernels take. So with the stock model on a 16 GB card, more
than half of the decode time is the repetition of launches after faults, not the loading of experts (the
whole benchmark loads 37.6 GiB in 4.9 s). This is the first thing to change for that case: the launches
between a fault and the point where the host sees it (`drain` in `src/gpu/cudalike.rs` runs the log again
from the launch that faulted).

## Other measurements

| Run | Result |
|---|---|
| `INK_CHUNK=256` / 1,024 / 4,096, exact prefill | 36.5 / 53.0 / 59.1 tokens/s |
| `INK_NO_TENSOR=1`, `INK_NO_HGEMM=1`, exact prefill | 16.3, 19.3 tokens/s |
| Prefill with the drafter (`--fast`) | 36.0 tokens/s |
| Short prompt (23 tokens), then 128 tokens | prefill 2.5 s, decode 24.2 tokens/s |
| Decode with a cold pool, first 61 tokens | 12.7 tokens/s (1,156 faults, 4.8 GiB loaded in 1.9 s) |
| Expert load rate (host page cache to GPU) | 2.5 GiB/s |
| Q3_K model, `--vram 12`, short prompt (23 tokens), 48 tokens, exact path | 16.9 tokens/s |
| Stock model, default budget, short prompt (23 tokens), 48 tokens, exact path | 8.9 tokens/s |
| Kernel compile at the first start: Q2_K geometry / stock geometry | 184 s / 172 s |
| Second start of a model with the kernel cache (Q3_K) | 1.2 s |
