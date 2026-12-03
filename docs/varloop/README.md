# Variable-Loop (`TML-d24-varloop-research`, `1..5` Loops)

Extends `erisinky` (`v0.2.1`) to run **Thinking Machines' variable-looped MoE model [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)** (`1..5` recurrent passes, `16.3 GiB` `Q4_K_M` + bundled [`mtp.safetensors`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/main/mtp.safetensors) DSpark drafter) with **100% backwards compatibility** for stock 3-pass `Inkling-2-Mini-Q4_K_M.gguf`.

- **Interactive HTML System Card:** [`system_card.html`](system_card.html) (Swiss hairline benchmark matrix, Dual-Panel Cleveland lollipop dot plots, and Relaxed\* delta audit)
- **Full Technical Report, Ablations & Repro Commands:** [`varloop_report.md`](varloop_report.md)

![Inkling-2-Mini turbo-varloop Benchmark Card](varloop_benchmark_card.jpg)

*Measured locally on **Apple M5 Max (48 GB)**, `Q4_K_M` (`16.3 GiB`, `3.4B` active), `effort=0.50, temp=1.0, ctx=32768`, `77.5–95.6 tok/s` (median solved LiveBench problem: `2,692` tokens / `35.0s`). On official `livebench/coding` (`N=128`: `78` `LCB_generation` + `50` `coding_completion`), `turbo-varloop` ranks **`#3 / 141` Strict (`79.31%` Macro, `103/128`)** and **`#2 / 141` Relaxed\* (`84.59%` Macro, `109/128`)** vs. all full-coverage models in `livebench/model_judgment`.*

*\*Relaxed (`+6` programmatically verified items): `lb_003` (valid interactive binary encoding), `lb_020` (valid multi-answer `(a+b+1)%10`), and 4 `coding_completion` continuations (`lb_078`, `lb_084`, `lb_098`, `lb_105`) passing 100% of hidden tests after aligning an 8/12-space leading indent. `§` LiveBench 2.0 PR-Docker published anchors vs. exact v1 `model_judgment` anchors listed underneath. `+py` enables offline `python_exec` inside `<|content_thinking|>` (`30/30` AIME 2025).*

---

## Layer 17: Latent Steering, Looped Heartbeat & Basin-Lock

Because the recurrent core (`L6..L17`) loops `1..=5` times over the same physical weights with **no RoPE on global full-attention layers**, Layer 17 (`h_L17`) exposes direct mechanistic control over both *reasoning effort* and *loop depth* — replacing blind token-counting heuristics with measured recurrent geometry:

1. **Signed Dynamic `L17-Coda` Thinking Steering (`+dyn_think`, [`assets/varloop_think_effort_l17.f32`](../../assets/varloop_think_effort_l17.f32)):** Modulates a portable `9 KiB` thinking-effort direction exclusively inside `<|content_thinking|>` (`0.000%` effect on answer tokens) using free DSpark-verified top-2 logit margins over a 64-token ring (`+2.5` contraction when `lm_frac < 0.04`, `-2.0` extension when `lm_frac > 0.14`), with `in_think` and ring state persisted cleanly across `4L↔3L` switches (`L17CtrlState`).
2. **Zero-Overhead `144 KiB` `L17` Residual Probe (`enable_l17_probe`, `read_l17_metrics < 0.5 µs`):** Captures `[h_L17^(ref), h_L17^(final)]` directly off the looped core in unified RAM (`src/engine.rs`), computing inter-pass drift $\Delta_L = \|h_{L17}^{(\text{final})} - h_{L17}^{(\text{ref})}\| / \|h_{L17}^{(\text{final})}\|$ and a `288`-dim strided semantic trajectory cosine $\text{bcos} = \cos(\text{EMA}_{\text{fast}}, \text{EMA}_{\text{slow}})$ ($\alpha_{\text{fast}}=0.08$, $\alpha_{\text{slow}}=0.004$).
3. **Looped-Core `4L ↔ 3L` Heartbeat Check-In (`+l17_ctrl`, `512:64`) & `<0.2 ms` Pass Mirroring:** Starts every problem at `4L` for the plan prefix, zero-mirror drops to fast `3L` once top-2 margin converges (`lm_frac < 0.06`), and pulses a brief `64`-token `4L` check-in (`mirror_pass_kv_cs_range`, `<0.2 ms`, zero KV discard) only when `3L` drifts into the uncertainty/stagnation gray zone (`lm_frac >= 0.08` or `bcos >= 0.980`). Across `rem73`, **`68%` (`157/231`)** of check-ins confirmed smooth cruising and returned straight to `3L` — cutting 6-guard wall-clock **`-36%`** vs. `frontload:4:3` (`376.5s` vs. `590s`, `6/6` `100%` PASS, `wb=0`).
4. **Pure `L17` Basin-Lock Attractor Detection (Zero Token-Count Caps):** Integrating `bcos >= 0.990` (`+1`, `-0.5` when `< 0.985`) cleanly separates productive long derivations (`<= 661` across all 6 passing Easy/Med/Hard guards up to `15K` tokens → `wb=0`) from closed-loop semantic spirals (`4,827–5,762`), triggering `<1 ms` Zero-RoPE Whiteboard compaction (and final-wave `L17Event::GracefulFinish` before the `32K` truncation cliff).
5. **Looped-Core Math & Engine Upgrades:**
   - **Dynamic `1..=5` loop schedules & `ws5p` MoE pruning (`src/engine.rs`, `src/kernels.metal`, `src/verify.metal`):** Demand-sized per-pass KV/conv-state allocation (`Engine::load_with_passes`), 5-pass variance-preserving stage-mass routing (`ws5p`), preserving `Q8_0` `ffn_down_exps` and `Q6_K` `wv`/LM head.
   - **Zero-extra-KV `LoopCD-Hidden` (`ω = 0.25`):** Fused inside DSpark (`b_final ← b_final + ω(b_final − b_ref)`), lifting no-tool Official AIME 2025 from `80.0%` (`--fast`) / `83.3%` (`--slow`) to **`86.7%` (`26/30`) @ `76.2 t/s`** (`26/26` non-`tclose`).
   - **Full-Speed DSpark `.ilora` Hook (`layer_verify_dense`, `wo_sk=4`):** Runs `17.13 MiB` `rank=8` attention + loop-controller adapters natively inside batched DSpark verification (`77–144 tok/s`) with zero MoE decode overhead.

---

## Thinking-Time Execution & On-Policy Post-Training

Instead of treating tool execution as an external outer-loop chat turn, `varloop-bench` (`src/varloop_bench.rs`) launches deterministic verification **directly inside `<|content_thinking|>`** and trains the model to use it via lightweight single-GPU KL-GRPO:

1. **Mid-Thought `python_exec` Execution (`+tool`):** Intercepts native `<|content_invoke_tool_json|>` calls emitted inside `<|content_thinking|>`, executes them locally with `in_thinking` state persisted across tool turns & depth switches, missing-quote JSON recovery, and novelty-tracked `stale_tool_turns` synthesis nudges. Pre-imports `wb_check(brute, fast, examples, gen)` (length-ordered minimal-counterexample differential fuzzer) and `wb_bench(fast, big_args, max_ms)` (`N_max` TLE timer) directly into `python_exec`. Rescued **`4/4` AIME 2025 `tclose` misses (`30/30 = 100.0%`, `1.1–1.7×` faster)** and powers small-`N` verification on Hard coding problems.
2. **`<1 ms` Zero-RoPE Whiteboard Wave-Thinking & Persistent `inkling-wb`:** Snapshots `(cs, kv_swa)` after prefill (`swa_cap == EXT`). When `L17` Basin-Lock detects an attractor spiral, the harness prompts a concise natural `<|message_user|>` 5-bullet Planning Whiteboard (eliminating mid-turn `<|message_system|>` prompt-injection refusals), performs a `<1 ms` Zero-RoPE KV rewind back to the exact prompt snapshot, and resumes Wave 2 from `[Prompt + Whiteboard Card]`. Across `rem73`, **`14/31 (45.2%)`** of Whiteboard-triggered spirals passed after rewind (rescuing `7/15` prior misses). Also ships a standalone zero-dependency Rust persistent Whiteboard CLI ([`tools/varloop/inkling_wb.rs`](../../tools/varloop/inkling_wb.rs)) and fail-open blind `+sample_check` ([`tools/public_sample_check.py`](../../tools/public_sample_check.py)) + `<15 ms` AST syntax guards.
3. **Single-GPU NativeQuant On-Policy KL-GRPO ([`tools/varloop/train_varloop_grpo.py`](../../tools/varloop/train_varloop_grpo.py)):** Trains `rank=8` attention + loop-controller `.ilora` patches (`8.95M` params, `17.13 MiB`, `train_unembed=False`) in **`~19 GB` VRAM** on a single 48 GB L40S (`~25–35 min`, `~$1`/run) using frozen native NVFP4/MXFP8 experts ([`tools/varloop/varloop_native_loader.py`](../../tools/varloop/varloop_native_loader.py)), chunked `lm_head` log-probs (`4.77e-07` parity), strict assistant-only masking across `<|message_tool|>`, `<|message_system|>`, and `<|message_user|>` spans, Schulman `k3` KL regularization (`kl = 0.002–0.005`), and `--init-ilora` warm-start. On 100% blind-disjoint `lcb_mix30`, on-policy Round-3 KL-GRPO (`varloop_track2_r3_s020.ilora`) jumped **`+13.3 pp` overall (`90.0%` vs `76.7%` 3L) and `+30 pp` on Hard (`7/10` vs `4/10`)** while running `4.1m` faster than `3L` (`73.7m` vs `77.8m`).

---

## Weights, Releases & Files

- **Base Variable-Loop Model & DSpark Drafter (`mtp.safetensors`):** [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- **Trained `17.13 MiB` `.ilora` Patches (GitHub Release [`v0.2.0-varloop-r3`](https://github.com/djkz/erisinky/releases/tag/v0.2.0-varloop-r3)):**
  - Coding Champion (`79.3% / 84.6%*` LiveBench 128, `27/30` LCB30): [`varloop_track2_r3_s020.ilora`](https://github.com/djkz/erisinky/releases/download/v0.2.0-varloop-r3/varloop_track2_r3_s020.ilora)
  - Math + Coding Balanced (`25/25` MATH-500): [`varloop_track2_r2_s016.ilora`](https://github.com/djkz/erisinky/releases/download/v0.2.0-varloop-r3/varloop_track2_r2_s016.ilora)
- **Files in this folder:**
  - [`README.md`](README.md) — Overview, Benchmark Card, Layer-17 & Thinking-Time Execution deep dives
  - [`system_card.html`](system_card.html) — Self-contained interactive Swiss Editorial Evaluation System Card
  - [`varloop_report.md`](varloop_report.md) — Complete ablations, 141-model LiveBench ranking, and reproduction commands
  - [`varloop_benchmark_card.jpg`](varloop_benchmark_card.jpg) — High-resolution benchmark summary table image
