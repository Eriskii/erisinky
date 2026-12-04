# What this branch changes relative to upstream `main`, and what was tested where

Branch `multi-backend` of `jakemannix/erisinky`, on top of upstream `main` at `41f3bd6` (v0.2.1). 55 commits
(64 with merges), 62 files, 13,348 lines added and 869 removed; of those, `src/` is 41 files with 10,452 added
and 865 removed. Written 2026-12-03. This page is the map; the other documents have the detail.

## In short

- **Apple GPUs:** M1 to M4 run the engine (it needed an M5), macOS 15 works through Metal 3.2, and compressed
  models (Q2_K, Q3_K, fewer experts, narrower experts, variable loops) load. This part is also upstream's pull
  request 8.
- **NVIDIA (CUDA) and AMD (ROCm) on Linux:** a second backend. The Metal kernels stay the only kernel source; a
  translator turns them into C++ when the program starts, and the GPU vendor's runtime compiler builds them.
- **Speed on NVIDIA:** three rounds of work. The compressed Q2_K model runs at 128 tokens/s on a 12 GB card and
  177 on a 24 GB card, and keeps a 258,000-token context on the 12 GB card.
- **Speed on AMD:** a contributor's work on a 12 GB Radeon RX 6750 XT: 78 to 90 tokens/s decode and 259 tokens/s
  prefill with the Q2_K model, which is faster in decode than llama.cpp on that card.
- **Session forks** for the sparse pool (upstream's pull request 9, by jyn514, not merged upstream yet) and a
  check for them. The server of `inkling-ikv` uses them to keep a conversation between requests.
- **For someone on an M5:** nothing is meant to change. On an M4 Max the logits of this branch are bit-identical
  to those of the commit it starts from, and the speed is the same. An M5 has not run this branch.

## The parts, in the order of the commits

| Part | Where | What it does | What it means on Metal |
|---|---|---|---|
| 1. M1 to M4, macOS 15, compressed models (3 commits; upstream pull request 8) | `src/*.metal`, `src/engine.rs`, `src/metal.rs` | Accumulator layouts of Apple7 to Apple9 GPUs, a Metal 3.2 fallback, model dimensions per engine instead of constants, Q2_K and Q3_K kernels | Changes Metal by design. The M5 path keeps its accumulator width of 4 |
| 2. Backend-neutral layer | `src/metal.rs`, `src/platform.rs` | Every Metal and macOS call goes through these two files | A refactoring |
| 3. `INK_XW` | all `.metal` files with expert weights | Every expert address in a kernel goes through one macro | The macro expands to the expression that was there |
| 4. `msl2c` | `src/msl2c.rs`, `build.rs` | Translates Metal Shading Language kernels to C++ | Not used |
| 5. The backend | `src/gpu/` (`cudalike.rs`: CUDA and HIP driver; `emu.rs`: CPU emulator; `xpool.rs`: expert pool for cards that cannot hold the model; `rt/ink_rt.h`) | Buffers, command buffers and dispatches with the interface the engine used for Metal | Not compiled on macOS |
| 6. Documentation and tools | `docs/`, `tools/` | Port document, test scripts for a rented GPU, CPU-only build and emulator checks | None |
| 7. Speed on NVIDIA, rounds 1 to 3 | `src/gpu/`, kernels under `#ifdef INK_RT_H`, `src/kv256k.rs`, `src/engine.rs`, `src/session.rs` | Tensor cores, kernels compiled when first used, no host pointers into GPU buffers per token, the long-context kernels spread over the GPU, overlapping decode steps, CUDA graphs, the sampler on the GPU, cartridge pages converted on the GPU, memory accounting for 12 GB cards | Two things reach the Metal compiler: nine `#pragma unroll`, and the number of parts of three long-context kernels as an argument (1 on Metal). No effect measured |
| 8. ROCm on a real card (2 commits by dave-9000ish, 1 here) | `src/gpu/cudalike.rs`, `src/gpu/mod.rs`, `src/gpu/rt/ink_rt.h` | For AMD cards without concurrent managed access: shared buffers in device memory with a host copy on demand. A matrix multiply for the hot prefill shape with AMD's dot-product instruction. Kernels compiled when first used, events, graphs (off by default). The cartridge kernels without fused multiply-add | Not compiled on macOS. On NVIDIA: every launch, read and write first asks whether host copies exist (none do), and set-up buffers are copied to the card explicitly |
| 9. Session forks (2 commits by jyn514 from upstream's pull request 9; 2 commits here) | `src/kv256k.rs`, `src/main.rs` | `Kv256kPool::fork_session`: a checkpoint of a sparse session that shares its sealed pages. `check-fork` verifies it | Shared pool code. Verified on Metal and CUDA |

## What a Metal user gets

Measured on an Apple M4 Max against `feat/m1-m4-and-compressed-models` (part 1 alone), with the stock `Q4_K_M`
model and the compressed Q2_K model:

| Check | Result |
|---|---|
| Hash of all logits, decode and prefill, both models | the same four values as the baseline |
| `check-spec` (speculative decoding, dense and sparse) | passes |
| `bench-256k` (codec quality, page scoring, 48-layer KL and argmax) | prints the same values |
| `inkling-ikv check` | prints the same values as upstream's `inkling-ikv` on the baseline |
| Speed, in alternating runs | dense prefill and decode, and the sparse pool at 262,144 tokens: no difference beyond the machine's noise |

`docs/cuda_tuning.md`, "Regression on Metal", has the numbers and the method.

## Tested where

"This code" is the tree of this branch (the merges on top of it change no file).

| Hardware | Backend | Build | What ran | Result |
|---|---|---|---|---|
| Apple M4 Max, 128 GB, macOS 26.6 | Metal 4 | this code, 2026-12-03 | The regression above; `check-fork`; `tools/metal_smoke.sh`; `inkling-ikv serve` with Claude Code, OpenCode and the `ollama` client | passes; identical to the baseline |
| Apple M4 Max | Metal 4, and Metal 3.2 forced | part 1 | Speeds of three models, batched and sparse engines, variable loops (see upstream's pull request 8) | as reported there |
| NVIDIA RTX 5080, 16 GB | CUDA | this code, 2026-12-03 | The build before the last merges against this one: logit hashes, speeds, cartridges, pool hashes after a mount; `check-fork`; the server; a 12 GB budget | the two builds agree in everything; all pass |
| NVIDIA RTX 4070 Ti, 12 GB | CUDA | parts 1 to 7 | Round 3: decode 127.9 tokens/s, prefill 2,450, a context of 258,000 tokens at 87.5 with every expert on the card, 133 cartridges mounted in 0.9 s | `docs/cuda_tuning.md`, round 3 |
| NVIDIA RTX 4090, 24 GB | CUDA | parts 1 to 7 | Rounds 1 to 3: decode 177 tokens/s (Q2_K), 125 (stock), prefill 4,400 | `docs/cuda_tuning.md` |
| NVIDIA Tesla T4, 16 GB | CUDA | parts 1 to 6 | Token parity with llama.cpp for the stock and the Q2_K model, with the expert pool at two budgets | `docs/cuda_rocm_port.md`, "Tests" |
| AMD Radeon RX 6750 XT, 12 GB, ROCm 7.13 | HIP | parts 1 to 8 (by the author of part 8, on that part's head) | Self-test 14 of 14, token parity 39/39, decode 78 to 90 tokens/s, prefill 259, cartridges mounted on the GPU bit-identical to the CPU decoder, a pool of 262,144 tokens with every expert on the card | `docs/cuda_rocm_port.md`, "Tests" |
| No GPU: CPU emulator, NVRTC compile | | every build | Emulator self-test, compile of the translated kernels | passes |

Not tested:

- **An M5.** The author of the engine works on one; none ran this branch. An M1, M2 or M3 neither.
- macOS 15 (Metal 3.2) with parts 2 to 9.
- An NVIDIA card with 12 GB of its own after parts 8 and 9 (the RTX 5080 was limited to a 12 GB budget instead),
  and the stock model on CUDA after them.
- **NVIDIA after the second commit of part 8.** The RTX 5080 run above was before it. What that commit changes on
  NVIDIA is in the table of parts; the kernels NVIDIA compiles are the ones that were measured (the one helper
  it adds to two kernels expands to the expression they had). Checked without a GPU: the Linux build and the
  NVRTC compile.
- An AMD card after part 9, any AMD card other than the RX 6750 XT, and an AMD card with concurrent managed
  access (the path such a card takes is the first commit of part 8 alone).
- Windows. The CUDA / ROCm backend is for Linux.

## Check it on your machine

```sh
cargo build --release
STOCK=/path/Inkling-2-Mini-Q4_K_M.gguf Q2K=/path/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf \
MTP=/path/mtp.safetensors tools/metal_smoke.sh
```

It takes a few minutes. The hashes it expects are those of an M4 Max. On another chip run it with `EXPECT=none`
on a build of upstream `main` (or of the commit you trust) and on a build of this branch, and compare the two
outputs: the hash lines must be the same.

On an NVIDIA card: `tools/gpu_test.sh` (see `docs/cuda_rocm_port.md`), and `docs/nvidia_guide.md` for use.

## Known open points

- **RTX 5080 with the Q2_K model:** a prefill of 40 tokens gives 20 of 21 reference tokens (decode gives 39 of
  39). The RTX 4070 Ti and the RTX 4090 give 21 of 21.
- **ROCm:** one card has been measured, by one person. On it prefill is 259 tokens/s (llama.cpp: 291) and the
  96-expert Q3_K model prefills at 254 (llama.cpp: 416); decode is ahead of llama.cpp. On cards like it a host
  pointer into a GPU buffer is a copy of the whole buffer (`docs/cuda_rocm_port.md` says what that means).
- **Fast mode** (the default without `--slow`) generates fewer tokens per second than exact mode on NVIDIA and
  AMD cards. On Apple GPUs it is faster.
- **Recall of the sparse pool at long context** has not been measured on any backend here.

## The cartridge tool

`inkling-ikv` has a branch for this engine: `jakemannix/inkling-ikv`, branch `cuda-port` (upstream `main` at
`4756286` merged). It adds `read --sparse`, cartridge mounts on the GPU, and a server that a harness written for
the OpenAI, Anthropic or Ollama API can use as it is. Its README says what was run.

## Where to read more

- `docs/cuda_rocm_port.md`: how the backend works, and the first tests.
- `docs/cuda_tuning.md`: every measurement, round by round, with what was run and what was not.
- `docs/nvidia_guide.md`: a short guide for someone with an NVIDIA card.
