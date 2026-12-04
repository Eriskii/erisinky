# Inkling 2 Mini on an NVIDIA card: a short guide

(AMD cards: section 7.)

This page is for someone with a consumer NVIDIA card (12 to 24 GB) who wants to run the model and give it long
contexts. It says what to download, what to run, and what to expect. The measurements behind it are in
[`cuda_tuning.md`](cuda_tuning.md); how the port works is in [`cuda_rocm_port.md`](cuda_rocm_port.md).

## The short version

1. Use the compressed **Q2_K model** (8.3 GB). It fits whole on a 12 GB card. A model that fits whole runs about
   twice as fast as one that does not (see "The one rule" below).
2. Run in **exact mode** (`--slow`). The default fast mode generates fewer tokens per second than exact mode on
   NVIDIA cards today (section 6 says why).
3. For a long context, **pack your files into `.ikv` cartridges once** and mount them, instead of sending the text
   through the model every time. A cartridge of 29,000 tokens mounts in 0.2 s; reading the same text takes 14 s.

## 1. What you need

- Linux, an NVIDIA card with its driver, and NVRTC (it comes with the CUDA toolkit;
  `pip install nvidia-cuda-nvrtc-cu12` also provides it). A Rust toolchain to build. The speeds on this page are
  for the RTX 30 series and newer; older cards run, without the tensor-core paths.
- The model file `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` from
  [`jakemannix/Inkling-2-Mini-Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF).
- Enough free host memory to keep that file in the page cache (16 GB of RAM is comfortable).

Which model for which card:

| Card | Model | Why |
|---|---|---|
| 12 GB | Q2_K | The stock `Q4_K_M` model (16.3 GB) keeps 57% of its experts on the card: 26 to 31 tokens/s |
| 16 GB | Q2_K | The stock model keeps 85%: 57 tokens/s (measured with a 16 GB budget on a 24 GB card) |
| 24 GB | Q2_K for speed (177 tokens/s), or the stock model (125 tokens/s) | Both fit whole |

## 2. Build

The engine (`inkling`) and the cartridge tool (`inkling-ikv`) are two repositories, checked out side by side.
`inkling-ikv` finds the engine through the path in its `Cargo.toml`.

```sh
cd erisinky    && cargo build --release      # the engine: ./target/release/inkling
cd ../inkling-ikv && cargo build --release   # cartridges and the agent harness: ./target/release/inkling-ikv
```

No GPU toolkit is needed to build. The first run on a card compiles the kernels it uses (a few seconds, then cached
in `~/.cache/inkling/kernels/`).

## 3. Check it, then run it

```sh
M=/path/to/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf

./target/release/inkling gpu-selftest                              # backend checks, no model needed
./target/release/inkling run  --slow -m $M -p "Write a haiku about the sea."
./target/release/inkling chat --slow -m $M                         # multi-turn
```

When the model loads, the engine prints one line that tells you whether you are in the fast case:

```
[inkling] NVIDIA GeForce RTX 4070 Ti: 11.6 GiB total, budget 10.8 GiB -> dense weights 1.09 GiB
          + expert pool 6.67 GiB (3072 of 3072 experts, 100%) | reserved for K/V + prefill 1.23 GiB
```

**The one rule: you want `100%` in that line.** The model is a mixture of experts. While all of them are on the
card, decode runs at full speed. If even a few do not fit, every step has to check where its experts are and load the
missing ones, and the speed drops to about half. The engine prints a warning in that case. The cure is a smaller
context (`-c`), or the Q2_K model, or closing whatever else is using the card's memory.

What to expect (Q2_K model, exact mode, sampling at the default temperature):

| | RTX 4070 Ti (12 GB) | RTX 4090 (24 GB) |
|---|---:|---:|
| Generation, short context | 126 tokens/s | 174 tokens/s |
| Reading a prompt (prefill) | 2,450 tokens/s | 4,400 tokens/s |
| Time to load the model | 2 s | not measured |

## 4. Long contexts: cartridges

A cartridge (`.ikv`) is the model's memory of a document, computed once and stored on disk: about 10 KB per token.
Mounting it puts the document into the context without reading it again.

**Pack ahead of time.** Packing reads the text through the model once, at prefill speed.

```sh
IKV=../inkling-ikv/target/release/inkling-ikv

# one file or one directory -> one cartridge. -c must exceed the text's length in tokens (for code: bytes / 3)
$IKV pack -i src/engine.rs -o engine.ikv --kv-bits 4 -c 49152 -m $M

# many files -> one cartridge per file in a cache directory (this is what the agent harness does in the background)
find src -name '*.rs' > files.txt
$IKV pack-list -i files.txt --dir . --shadow .shadow-ikv --kv-bits 4 -c 65536 -m $M

$IKV inspect engine.ikv            # what is in a cartridge (no model needed)
```

Use `--kv-bits 4`. That is the format the NVIDIA build mounts directly on the card. The default (`3`) is smaller on
disk but is decoded on the CPU first.

**Mount and ask.** Cartridges are stitched in the order given; the question follows the last one.

```sh
$IKV read --sparse --ikv a.ikv,b.ikv,c.ikv -p "Where is the K/V cache resized?" -c 131072 -n 512 -m $M
```

`-c` is the size of the context pool in tokens. Pick it by the card:

| Card | `-c` | Measured with that much context mounted |
|---|---:|---|
| 12 GB with a desktop running on it | 65536 | 97 tokens/s at 63k tokens |
| 12 GB, nothing else on the card | 131072 | 94 tokens/s at 120k tokens |
| 12 GB, nothing else on the card | 262144 | 87 tokens/s at 258k tokens (11.0 of 12.3 GiB in use: no room to spare) |
| 16 GB, 24 GB | 262144 | 116 tokens/s at 258k tokens |

Mounting takes 0.2 s for 29,000 tokens and 0.9 s for 258,000 tokens in 133 cartridges on the 12 GB card (0.07 s and
0.4 s on an RTX 4090). From the start of the command's work to the first answer token, mount included, it is 0.5 s
and 1.3 s (0.26 s and 0.64 s on the RTX 4090).

Without `--sparse`, `read` uses the plain (dense) engine. It is exact and fine up to about 30,000 tokens on 12 GB,
but it is slower there (72 against 98 tokens/s) and takes four times the memory per token.

## 5. The agent harness

```sh
$IKV tui --dir /path/to/repo --sparse -c 131072 --pool-bits 4 --kv-bits 4 --no-sandbox -m $M
```

This is the interactive coding agent. It packs the files of the directory into `.shadow-ikv/` in the background and
mounts them when the model reads a file. On Linux it has no shell sandbox: `--no-sandbox` makes it ask
before it runs a command.

The harness uses the same pool and the same mount code as `read --sparse`, which is what the numbers above come
from. **A harness session itself has not been run on an NVIDIA card yet.**

**Your own harness.** If you already use Claude Code, OpenCode or anything written for Ollama or for the OpenAI
API, keep it and start the server instead:

```sh
$IKV serve --slow --dir /path/to/repo -c 131072 --pool-bits 4 --kv-bits 4 -m $M      # http://127.0.0.1:8080
```

It answers in three formats on one port: OpenAI chat completions (`/v1`), Anthropic Messages (`/v1/messages`) and
Ollama (`/api/chat`). It packs the files of the directory into cartridges in the background and mounts one when
its text shows up in a request, and it keeps the conversation in the context between requests, so a turn reads
only what is new. The README of `inkling-ikv` has the settings for each harness and what the server prints.
On an RTX 5080 a turn that finds its conversation kept starts its answer after 0.2 s, and a file of 8,000 tokens
that has a cartridge is mounted in 0.35 s. **The server was run on an RTX 5080 with a test client; Claude Code and
OpenCode were run against it on an Apple GPU only.**

## 6. Things to know

- **Leave memory to other programs** with `--vram GB` (or `INK_VRAM=GB`): the engine then plans with that much and
  the load line tells you whether everything still fits.
- **Fast mode** (the default without `--slow`) is three things: a small drafter proposes a few tokens, the model
  checks them in one pass, and a steering vector shortens the model's thinking. On these cards a check pass costs
  about 2.5 exact steps and confirms 2.2 tokens on average, so fast mode generates 101 against 128 tokens/s on the
  RTX 4070 Ti (137 against 177 on the RTX 4090). The shorter thinking is its own switch and also works in exact
  mode (`--slow --think-compress 5.0 --think-compress-coda`); what it saves on these cards was not measured.
- **A run ends about a second after its last line.** That is the driver freeing the card's memory.
- **If something looks wrong**, these switches turn the newer paths off one at a time: `INK_GRAPH=0` (CUDA graphs),
  `INK_NO_MARKS=1` (overlapping steps), `INK_GPU_SAMPLE=0` (sampler on the card), `INK_IKV_GPU_DECODE=0` (cartridge
  mount on the card). `INK_GPU_HOST=1` prints where the host's time goes; `INK_GPU_DEBUG=1` names a kernel that fails.
- **What has been tested and what has not** is listed in `changes_from_upstream.md` ("Tested where"), with the
  detail in `cuda_tuning.md`. In short: an RTX 4070 Ti and an RTX 4090 with the commands on this page, an RTX 5080
  (16 GB) for the regression and the server; not the interactive harness.

## 7. AMD cards

The same binary runs on AMD cards through ROCm: it needs `libamdhip64.so` and hiprtc at run time (ROCm 5.7 or
later; `INK_BACKEND=hip` forces it). Everything on this page applies, with other numbers. One card has been
measured, by a contributor: a Radeon RX 6750 XT (12 GB) with ROCm 7.13.

| | RX 6750 XT (12 GB), Q2_K model |
|---|---:|
| Generation, short context (`bench --slow`) | 90 tokens/s |
| Reading a prompt (prefill) | 259 tokens/s |
| Mount of 3 cartridges (26,538 tokens) | 84 ms |
| Generation with them mounted, pool of 131,072 or 262,144 | 57 tokens/s |

Every expert of the Q2_K model fits, also with a pool of 262,144 tokens. Use `--slow` there too (fast mode ran at
7 tokens/s). `cuda_rocm_port.md` ("Real GPU: AMD Radeon RX 6750 XT") has the full table and what does not work
well on such a card. The server (section 5) has not been run on an AMD card.
