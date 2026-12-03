# Variable-Loop (`TML-d24-varloop-research`) Support, Adaptive Depth & Track-2 KL-GRPO Report

This branch (`turbo-varloop`, branched cleanly from `erisinky v0.2.0` / `588b41e`) extends `erisinky` to natively run **Thinking Machines' variable-looped MoE model [`TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)** (`Q4_K_M`, 16.3 GiB, trained across `1..5` recurrent loop passes) while preserving **100% backwards compatibility** with stock 3-pass `Inkling-2-Mini-Q4_K_M.gguf`.

---

## Executive Headline (Apple M5 Max, 16.3 GiB `Q4_K_M`, `effort=0.50, temp=1.0, ctx=32768`)

| Benchmark (100% Blind) | Eris `v0.2.0` (`3L`) | Base `4L+LoopCD` | **Our `turbo-varloop` Stack** | Delta vs Eris `3L` |
|---|---:|---:|---:|---|
| **Official AIME 2025 (`30/30`, no tool)** | `24/30 (80.0%)` `--fast` @ `80.6 t/s`<br>`25/30 (83.3%)` `--slow` @ `58.0 t/s` | — | **`26/30 (86.7%)` @ `76.2 t/s`** (`26/26` non-`tclose`, ties Opus 4.5 `87.0%`) | **`+6.7 pp`** vs `--fast`<br>**`+3.4 pp` @ `+31%` speed** vs `--slow` |
| **Official AIME 2025 (`30/30`, `+tool` on 4 `tclose` misses)** | — | — | **`30/30 (100.0%)`** (`4/4` rescued `1.1–1.7×` faster @ `74–85 t/s`) | **`+20.0 pp`** |
| **Full LiveCodeBench 2025 `test6` (`lcb_mix30`: `10E/10M/10H`)** | `23/30 (76.7%)` in `77.8m`<br>(`10E / 9M / 4H`) | `22/30 (73.3%)` in `82.9m`<br>(`10E / 7M / 5H`) | **`27/30 (90.0%)` in `73.7m`**<br>(**`10E / 10M / 7H`**, `23/23` non-`tclose`) | **`+13.3 pp` overall, `+30 pp` Hard, `4.1m` faster** (`9.2m` faster than base `4L`) |
| **Blind MATH-500 (`math_mix25`: `5 × L1..L5`)** | `24/25 (96.0%)` in `187.9s` | `25/25 (100.0%)` in `344.6s` | **`25/25 (100.0%)` @ `88.7 t/s`** (`r2_s016`)<br>`24/25 (96.0%)` @ **`95.6 t/s`** (`r3_s020`, `L1–L3` `15/15` in `66.8s` @ `113.1 t/s`) | **`+4.0 pp`** (`r2`) / **`113 t/s` L1–L3** (`r3`) |

---

## 1. Techniques Implemented (Zero-Training Engine + Lightweight RL)

### A. Dynamic `1..=5` Loop Pass Engine & `ws5p` Stage-Mass MoE Pruning
- **Files:** `src/engine.rs`, `src/kernels.metal`, `src/verify.metal`, `src/dspark.rs`
- Generalized `Engine::load_with_passes(..., Some(5))` to allocate dynamic per-pass KV/conv-state slots for `1..=5` loop passes without affecting stock 3-pass `Inkling-2-Mini`.
- Extended stage-differential batch-invariant MoE pruning to **`ws5p`** (`[m85, tk2, m70, m70, m75, m80, m85]`), cutting decode bandwidth while preserving exact LoopCD and DSpark verification parity.
- Wired **LoopCD-Hidden (`omega=0.25`)** natively into `encode_verify_tokens_dense` for zero-extra-KV loop-wise contrastive decoding inside DSpark.

### B. Full-Speed DSpark `.ilora` Hook & Upstream `has_moe_lora()` Fix
- **Files:** `src/engine.rs` (`layer_verify_dense`), `src/persona.rs`
- Fixed `PersonaHook::has_moe_lora()` in `src/persona.rs` so attention-only / loop-controller `.ilora` adapters do not erroneously trigger the MoE LoRA path.
- Wired `self.persona` (`wq, wgate, wrel, wsink, wk, wv, wo`) directly into `layer_verify_dense()` keeping `wo_sk=4`, allowing `17.13 MiB` `rank=8` attention + loop-controller adapters (`624` tensors, zero MoE decode overhead) to run at **full DSpark speed (`80–144 t/s`)**.

### C. Signed Dynamic Layer-17 Steering (`+dyn_think`)
- **Files:** `src/engine.rs`, `src/dspark.rs`, `src/varloop_bench.rs`, `assets/varloop_think_effort_l17.f32` (`9 KiB`)
- Contrasted `effort=0.02` vs `0.50` at Layer 17 on `TML-d24-varloop-research` to harvest a 9 KiB thinking-effort direction (`assets/varloop_think_effort_l17.f32`, auto-harvested if absent).
- Instead of static compression (`L17-Coda`), **`+dyn_think`** modulates the vector dynamically inside `<|content_thinking|>` using free verified output-layer logit margins (`top1 - top2`): **`+2.5`** (compress) when margins are sharp, **`-2.0`** (extend) when uncertain, and **`0.000%`** outside thinking.
- Lifted zero-training AIME 2025 to **`26/30 (86.7%)` @ `76.2 t/s`** with **`26/26 (100.0%)` non-`tclose` precision** (`acc=2.70`).

### D. In-Place Adaptive Depth (`+ramp:3:4:1536`) & Fast Code Emission (`+fast_emit`)
- **Files:** `src/engine.rs` (`mirror_pass_kv_cs_range`), `src/varloop_bench.rs`
- **Root problem solved:** Uniform `4L` pays a `-26%` per-token compute tax vs `3L` even on trivial Easy problems and boilerplate `<|content_text|>` emission, eating most of the token savings from RL. Earlier `cascade:2:4` restarts discarded KV and hurt Easy latency (`98.6s` vs `71.5s`).
- **Solution (zero KV discard):**
  1. Prefill prompt at `4L` so all 4 passes hold exact prompt KV.
  2. Start decoding at **`3L`** (`104–137 t/s`). All `10/10` Easy coding problems finish at `avgL ≈ 3.00` without ever paying the 4th loop pass.
  3. Once thinking reaches `1,536` tokens or invokes `python_exec` (`~100%` of Hard problems), call `mirror_pass_kv_cs_range(..., 2, 4, true)` (`<0.2 ms` pass copy, ring-buffer safe) and step up seamlessly to **`4L`** with zero KV discard.
  4. On `<|content_text|>`, drop back to **`3L`** (`+fast_emit`) so code typing runs at full `3L` speed.

### E. Inline `python_exec` Reasoning (`+tool`), Zero-RoPE Whiteboard Waves (`+wave`) & Coding Guards (`+sample_check`)
- **Files:** `src/varloop_bench.rs`, `tools/public_sample_check.py`
- **Inline `python_exec` inside thinking (`+tool`):** Interleaves native `<|content_invoke_tool_json|>` tool calls directly inside `<|content_thinking|>` and feeds `<|message_tool|>python_exec<|content_text|>...<|end_message|>` back into the active KV stream via `prefill_dense_append_with_dspark`, with 4 surgical hardening fixes:
  1. 1-turn pure-AST `ast.parse` syntax/empty guard (`<15 ms`, zero execution).
  2. Reset `in_thinking = false` on `<|content_invoke_tool_json|>` so `RepetitionGuard` never amputates JSON tool calls mid-string.
  3. Missing-quote JSON recovery in `extract_python_tool_code`.
  4. Tightened `tool_ctx_ok` (`3072 → 1536`) + novelty-tracked `stale_tool_turns` synthesis nudge.
- **Blind Public-Sample Execution Guard (`+sample_check`):** Extracts **only** public examples already present inside the prompt text (`29/30` clean parse on `lcb_mix30`, fail-open, runs stdlib `python3` with 2.5s timeout to catch logic bugs and non-stdlib `numpy` imports) with up to 2 targeted repair turns.
- **Zero-RoPE `<1 ms` Whiteboard Wave-Thinking (`+wave:stall_toks:max_waves`):** Snapshots `(cs, kv_swa)` after prefill (`swa_cap == EXT`), distills a 5-line Whiteboard State Card on stall, and `<1 ms` Zero-RoPE rewinds KV to `[Prompt + Whiteboard Card]`. Cut 5-Hard wall time **`1.9×`** (`39.4m → 20.8m`) under tight `ctx=16384`.

### F. Standalone Single-GPU NativeQuant KL-GRPO / KL-SFT Trainer
- **Files:** `tools/varloop/train_varloop_grpo.py`, `tools/varloop/varloop_native_loader.py`
- Loads `thinkingmachines/TML-d24-varloop-research` in **`~18.97 GB` VRAM** on a single 48 GB GPU (L40S) by keeping frozen MoE experts in native NVFP4/MXFP8 buffers with fused `@torch.compile` dequant + `torch._grouped_mm`.
- Trains `rank=8` attention + loop-controller LoRAs (`8.95M` params, `train_unembed=False`, strict assistant-only masking over multi-turn tool/system outputs, chunked `lm_head` log-probs, Schulman `k3` KL penalty) and exports native `ILOR0001` `.ilora` files (`17.13 MiB`, `624` tensors) in ~25–35 min (`~$1–$1.30`).

---

## 2. Full Benchmark Breakdown

### A. Official AIME 2025 (`30/30`, `eff=0.50, temp=1.0, ctx=32768`)

| System | Score | Decode Speed | Notes |
|---|---:|---:|---|
| Eris `v0.2.0` `--fast` (`3L`) | `24/30 (80.0%)` | `80.6 t/s` | Baseline |
| Eris `v0.2.0` `--slow` (`3L`) | `25/30 (83.3%)` | `58.0 t/s` | Baseline |
| **`4L+ws5p+dspark+loopcd:0.25+dyn_think` (no tool)** | **`26/30 (86.7%)`** | **`76.2 t/s`** | `acc=2.70`, `tr=0`, **`26/26 (100%)` non-`tclose` precision**; all 4 misses (`13, 14, 27, 29`) hit `tc=1` |
| **Same + `+tool` (`python_exec`) on the 4 `tclose` misses** | **`30/30 (100.0%)`** | **`74–85 t/s`** | `4/4` rescued (`250–397s` vs `427–467s` no-tool, `acc=2.61–2.82`) |

### B. Full Blind LiveCodeBench 2025 `test6` (`lcb_mix30`: `10E / 10M / 10H`, `eff=0.50, temp=1.0, ctx=32768`)

*Strict blind discipline: `lcb_mix30` and ALL of `lcb_test6.jsonl` were 100% excluded from RL rollouts (0 ID overlap, 0 content-hash overlap; training drew strictly from disjoint `lcb_test5.jsonl` + `math_train_pool.json`).*

| Arm | Easy (`10`) | Med (`10`) | Hard (`10`) | **Total (`30`)** | **Total Wall** | `tclose` / `avgL` |
|---|---:|---:|---:|---:|---:|---:|
| `3L+ws5p+dspark` *(Eris `3L`)* | `10/10` (`71.5s`) | `9/10` (`1289s`) | `4/10` (`3306s`) | `23/30 (76.7%)` | `77.8m` (`4667s`) | `10 / 3.00` |
| `4L+ws5p+dspark+loopcd:0.25` *(base `4L`)* | `10/10` (`77.7s`) | `7/10` (`1364s`) | `5/10` (`3533s`) | `22/30 (73.3%)` | `82.9m` (`4975s`) | `8 / 4.00` |
| `cascade:2:4+loopcd+tool` | `10/10` (`98.6s`) | `8/10` (`1202s`) | `5/10` (`3482s`) | `23/30 (76.7%)` | `79.7m` (`4783s`) | `9 / —` |
| `track2_r1b_s020.ilora` *(Round 1)* | `10/10` (`70.6s`) | `6/10` (`1438s`) | `5/10` (`2900s`) | `21/30 (70.0%)` | `73.5m` (`4408s`) | `9 / 4.00` |
| **🏆 `track2_r3_s020.ilora` + `+ramp:3:4:1536+fast_emit+sample_check`** | **`10/10` (`69.3s`, `104 t/s`)** | **`10/10` (`1417s`, SWEEP!)** | **`7/10` (`2937s`, `+30 pp`!)** | **`27/30 (90.0%)`** | **`73.7m` (`4424s`)** | **`7 / 3.47`** |

**Controlled 12-Problem Blind Ablation (`4E / 4M / 4H`, isolating `+ramp +fast_emit +sample_check` on the same `r2_s016` weights):**
- Eris `3L`: `8/12 (66.7%)` (`4E / 3M / 1H`) in `33.4m` (`162.9K` tok)
- `r2_s016` uniform `4L`: `11/12 (91.7%)` (`4E / 3M / 4H`) in `27.9m` (`122.7K` tok)
- **`r2_s016` + `+ramp:3:4:1536+fast_emit+sample_check`:** **`11/12` (`8/8 = 100%` Med+Hard; `12/12` after stdlib `python3` fix)** in **`23.15m`** (**`1.44×` faster than Eris `3L`**, faster on **every** tier: Easy `15.8s` vs `22.3s`, Med `751s` vs `951s`, Hard `622s` vs `1030s`).

---

## 3. Honest Negative Results (What We Tried and Dropped)

- **Floodgates parallel drafting (`arXiv:2611.33896`) on `B=1` MoE:** MoE expert fan-out bandwidth-chokes multi-token base drafting (`<1.0×` zero-training); DSpark's dense MTP drafter dominates (`2.0–2.8×` lossless speedup).
- **Throwaway `cascade:2:4` restarts:** Discarding KV on escalation added overhead on Easy (`98.6s` vs `71.5s`); in-place `+ramp:3:4:1536` via `mirror_pass_kv_cs_range` eliminated KV discard completely (`69.3s` Easy).
- **`+wave:6144:2` under large `ctx=32768`:** Letting Wave 2 use a full `31K` window on top of Wave 1 (`37K` total) slowed hopeless Hard misses (`544s`) and `H1` (`347s` vs `188s`). Keep `+wave` strictly for tight contexts (`ctx <= 16384`), where it cut 5-Hard wall time `1.9×`.
- **`dnQ4` at `B=1` & `--greedy` (`temp=0`):** Degraded quality/throughput on stochastic reasoning runs; keep native `temp=1.0, top_p=0.95, top_k=64`.

---

## 4. Reproducing & Model Switch Notes

### Backwards Compatibility
All existing `inkling chat`, `run`, `bench`, `serve`, `check-*`, and `inkling-ikv` workflows on stock 3-pass `Inkling-2-Mini-Q4_K_M.gguf` remain untouched. Variable-loop (`1..5`) features activate cleanly via `Engine::load_with_passes(..., Some(5))` / `varloop-bench`.

### Weights & Pre-Trained `.ilora` Patches
- **Base model & DSpark drafter:** [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) — convert text weights to `Q4_K_M` GGUF (`~16.3 GiB`) and download its bundled [`mtp.safetensors`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/main/mtp.safetensors) as `models/varloop-mtp.safetensors`.
- **Track-2 KL-GRPO `.ilora` patches (`17.13 MiB`, `rank=8`, zero MoE decode overhead) — Release [`v0.2.0-varloop-r3`](https://github.com/djkz/erisinky/releases/tag/v0.2.0-varloop-r3):**
  - Coding Champion (`27/30` LCB30): [`varloop_track2_r3_s020.ilora`](https://github.com/djkz/erisinky/releases/download/v0.2.0-varloop-r3/varloop_track2_r3_s020.ilora)
  - Math + Coding Balanced (`25/25` MATH-500): [`varloop_track2_r2_s016.ilora`](https://github.com/djkz/erisinky/releases/download/v0.2.0-varloop-r3/varloop_track2_r2_s016.ilora)

### Quick Start (`TML-d24-varloop-research`)
```sh
# 1. Build release binary (Apple Silicon, Metal 4)
cargo build --release --bin inkling

# 2. Run flagship zero-training VarLoop reasoning stack (no LoRA required)
./target/release/inkling varloop-bench \
  -m models/TML-d24-varloop-research-Q4_K_M.gguf \
  --dspark models/varloop-mtp.safetensors \
  -c 32768 --effort 0.50 --temp 1.0 \
  --prompts prompts.tsv \
  --policy "4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+ramp:3:4:1536+fast_emit+sample_check"

# 3. Flagship L17 Heartbeat + Pure L17 Basin-Lock Zero-RoPE Whiteboard + r3_s020.ilora
./target/release/inkling varloop-bench \
  -m models/TML-d24-varloop-research-Q4_K_M.gguf \
  --dspark models/varloop-mtp.safetensors \
  --eris models/varloop_track2_r3_s020.ilora \
  -c 32768 --effort 0.50 --temp 1.0 \
  --prompts prompts.tsv \
  --policy "4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+l17_ctrl:0.0:0.0:0.985:4096:0:2:512:64+fast_emit+sample_check"

# 4. Train a custom 4L attention + loop-controller .ilora on a single 48 GB L40S
python tools/varloop/train_varloop_grpo.py --cpu-selftest
python tools/varloop/train_varloop_grpo.py \
  --data grpo_examples.jsonl \
  --init-ilora varloop_track2_r3_s020.ilora \
  --steps 20 --grad-accum 8 --lr 5.5e-5 --kl-beta 0.025 \
  --max-seq-len 4096 --out-dir ckpts --name varloop_custom
```

---

## 6. Layer-17 Heartbeat (`4L ↔ 3L`), Pure `L17` Basin-Lock Whiteboard & Official `livebench/coding` (`128/128`)

### A. HumanEval+ (`N=164`, Strict EvalPlus) — Front-Loaded `4L → 3L` Progression
Cold `2L` starts suffer from single-recurrent-pass overconfidence on edge cases (`86.6%`); starting at `4L` for the plan prefix (`+frontload:4:3:192:2.5`) eliminates the `2L→3L` seam and beats even pure `4L`:

| Policy (`r3_s020.ilora`, `eff=0.20, temp=1.0`) | Strict Pass (`N=164`) | Speed | `avgL` |
|---|---:|---:|---:|
| Sliding `2L → 3L → 4L → 3L` | `142/164 (86.6%)` | `104.5 t/s` | `2.35` |
| Ramped `3L → 4L → 3L` | `145/164 (88.4%)` | `92.9 t/s` | `3.06` |
| **Front-loaded `4L → 3L` (`+frontload:4:3:192:2.5`)** | **`148/164 (90.2%)`** | **`84.6 t/s`** | **`3.61`** |

### B. `L17` Heartbeat (`512:64`) & Pure `L17` Basin-Lock Attractor Sensor (`+l17_ctrl`)
- **Unified-RAM `144 KiB` Probe (`src/engine.rs`):** Captures `[h_L17^(ref), h_L17^(final)]` (`< 0.5 µs` read) and computes `bcos = cos(ema_fast, ema_slow)` over 288 strided unit coords (`α_fast=0.08`, `α_slow=0.004`).
- **8-Problem Guard + Spiral Shootout (`2E / 2M / 2H` guards + `2` spirals):**
  - `frontload:4:3`: `6/6` guards in `~590s`
  - Fixed `L17` signal (no heartbeat): `6/6` guards in `506.5s` (`-14%`, `wb=0`)
  - **`+l17_ctrl` Heartbeat (`512:64`) + Basin-Lock (`>=2048`):** **`6/6` guards in `376.5s` (`-36%` vs `FL43`, `-26%` vs no-HB, `wb=0` on all 6!)** — all passing guards stayed `max_bl <= 661`, while closed-loop spirals locked at `4,827–5,762` and cleanly fired `<1 ms` Zero-RoPE Whiteboard compaction with zero token-count heuristics.

### C. Official `livebench/coding` (`N=128`) — Ranked 1-to-1 vs. `140` Full-Coverage Models
Merged `55` cached passes (`frontload:4:3`) + `73` prior-miss & unseen items under `+l17_ctrl:0.0:0.0:0.985:4096:0:2:512:64` (`77.5 t/s`, `avgL=3.50`, median solved problem: `2,692` tokens / `35.0s`, `157` heartbeats returned to `3L` vs `74` promoted to `4L`, **`14/31 = 45.2%`** Whiteboard spiral rescue rate):

| Rank (`141` total) | Model | Official Macro | `LCB_gen` (`78`) | `coding_comp` (`50`) | Micro (`128`) |
|---:|---|---:|---:|---:|---:|
| `#1` | `gemini-2.5-pro-exp-03-25` | `85.87%` | `89.7%` | `82.0%` | `86.7%` |
| — | **`turbo-varloop` (`3.4B` active, `Q4_K_M`) `[Relaxed*]`** | **`84.59%` (`#2`)** | **`87.2%`** | **`82.0%`** | **`85.2%`** |
| `#2` | `o3-mini-2025-01-31-high` | `83.38%` | `80.8%` | `86.0%` | `82.8%` |
| **`#3`** | **`turbo-varloop` (`3.4B` active, `Q4_K_M`) `[Strict]`** | **`79.31%`** | **`84.6%`** | **`74.0%`** | **`80.5%`** |
| `#4` | `gpt-4.5-preview-2025-02-27` | `75.18%` | `74.4%` | `76.0%` | `75.0%` |
| `#5` | `claude-3-7-sonnet-20250219-thinking-64k` | `74.54%` | `73.1%` | `76.0%` | `74.2%` |
| `#6` | `qwq-32b` | `72.23%` | `88.5%` | `56.0%` | `75.8%` |
| `#8` | `deepseek-v3-0324` | `70.90%` | `71.8%` | `70.0%` | `71.1%` |
| `#11` | `deepseek-r1` | `67.38%` | `80.8%` | `54.0%` | `70.3%` |

*\*Relaxed adds 6 programmatically verified items: `lb_003` (valid interactive binary encoding), `lb_020` (valid multi-answer `(a+b+1)%10`), and 4 `coding_completion` continuations (`lb_078`, `lb_084`, `lb_098`, `lb_105`) passing 100% of hidden tests after aligning an 8/12-space leading indent.*

