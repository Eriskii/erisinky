# Several live sessions on one engine (`inkling::api`)

Branch `sessions`. One `Inkling` holds several conversations on one copy of the weights. One of them is current, and
every existing call acts on it. With one session the API behaves exactly as before.

## API

- `new_session(ctx) -> SessionId`: a new, empty session with up to `ctx` positions, at most the engine's. It gets its
  own `SeqState` (K/V reserved at `ctx` now, conv state, tokens, verify buffers) and, with DSpark, its own drafter
  context (`DsSeq`: three context K/V rings, the `f_rnn` row, the ingest positions; about 142 MiB). It starts at the
  policy's depth with seed 42.
- `switch(id)`: trades `Inkling::cur` (the session state), `Engine::seq` and the drafter rings by pointer. DSpark's
  `f_rnn` row (4.5 KiB) is copied. Then the session's depth is set on the engine. Nothing is copied in proportion to
  the context.
- `fork_session(from, ctx) -> SessionId` (branch `fork-session`): a new session made as `new_session(ctx)` makes one
  (`ctx` at least `from`'s position), holding a copy of `from`'s state at its position. The GPU copies the buffers
  (K/V, rings, conv state, tokens) with one blit encoder. The host copies the session state: history (4 B per token),
  the SAM (a clone, which grows with the tokens), the `f_rnn` row, L17 state and counters. `from` may be current or
  parked; the current session stays current, and the two are independent from then on. What it copies is in the
  per-field table's last column. `fork_session_timed` also returns `Forked` (position, bytes copied, allocation, GPU
  copy and host copy ms).
  - It refuses with the K/V disk tier on, with a query capture armed, for an unknown `from`, and for a `ctx` above the
    engine's or below `from`'s position.
  - Cost: full-attention K/V `[0, pos)` (about 48 KiB per position at 5 passes), plus a fixed part: the sliding-window
    rings (about 240 MiB), the drafter rings (about 142 MiB), the verify buffers (about 12 MiB), conv state and
    tokens. The fixed part is copied whole, as `snapshot` and `save_ctx` copy it.
- `drop_session(id)`: refused for the current session. Ids are never reused.
- `current()`, `sessions()`, `Snapshot::session()`.
- `step_many(&[(SessionId, anchor)], max, sampling, on_token(SessionId, tok) -> bool)`.
  - One job runs `generate` on that session: the single path, with DSpark when the policy has it.
  - Two to eight jobs at the same depth decode one token per session per step through
    `encode_verify_tokens_dense_multi`, without a drafter. Greedy keeps two steps in flight.
  - With think steering on (coda, dyn_think), each session's row takes its own scale, masked by its own tokens, and
    every token updates that session's `think` state as `generate` does (`dspark::DynThink`, one implementation for
    both). A step's scales follow the step before, so one step is on the GPU at a time; the next is encoded meanwhile
    as if no session stops and no scale changes, and encoded again when one does.
  - A session stops at EOS, at `max`, or when `on_token` returns false.
  - It returns one `GenOut` per job, with the same anchor, pending and next convention as `generate`. A session that
    stopped while its next step was already on the GPU (greedy, no steering) had its last token fed by that step: it
    reports `pending: None, next: Some(_)`.
  - It refuses (`Err`, never the engine's abort):
    - two jobs or more while the engine holds an adapter hook (`Engine::persona`), which would put every session
      under it (branch `multi-persona`; before, the multi verify refused any hook). `step_many_with` takes each
      session's hook;
    - while the engine runs a feature the multi verify does not (`Engine::multi_verify_blocker`, checked at the jobs'
      depth): LoopCD-Logits or -Adaptive (`loopcd_adapt`; the default's `loopcd:0.25` is LoopCD-Hidden and runs), an
      expert budget, sticky routing;
    - sessions at different depths;
    - more than 8 jobs;
    - while a query capture is armed.
- `step_many_with(&[(SessionId, anchor, Option<&PersonaHook>)], ...)` (branch `multi-persona`): `step_many` with each
  session under its own adapter hook, or none. The hooks stay outside the engine (a harness pool keeps them), and
  sessions under one hook share it. Each session's tokens are its T=1 verify chain's under its hook. Besides
  `step_many`'s refusals, it refuses:
  - while the engine holds a hook: every hook is passed per job, so take the engine's out first;
  - one job with a hook: one job runs `generate`, which computes under the engine's hook, so put the hook there and
    call `step_many`;
  - a hook that merges a router LoRA, beside another hook or none (below).
- The anchor is passed in, as `generate` takes it. The API stores no tail, so the harness's `Tail` stays the only copy.

## Per-field table (`Inkling` before -> now)

| Field | Now | How | `fork_session` |
|---|---|---|---|
| `eng.seq` (tokens, conv state, full and sliding-window K/V, verify buffers) | per session | swapped by pointer; parked ones get verify buffers in `step_many` (`ensure_verify_buf_of`) | GPU blit: full-attention K/V rows `[0, pos)` of every slot (block by block, since the two capacities differ), the rest whole (verify buffers when the source has them) |
| DSpark context rings, `f_rnn`, `ingested_pos`, `first_ingested_pos` | per session (`DsSeq`) | rings swapped by pointer, `f_rnn` copied | rings by GPU blit, whole; `f_rnn` and positions on the host. A current source's are the drafter's live ones, a parked source's are in its `DsSeq` |
| `loops` | per session | `apply_loops` on switch | copied |
| `synced` | per session | | copied (the K/V copy covers every slot, so passes above the depth keep what they had) |
| `think` (L17 state, dyn_think ring, `in_think`, L17 counters) | per session | | copied |
| `hist` | per session | | copied |
| `sam`, `sam_upto`, `static_len` | per session | | copied (`sam` cloned, cursors included) |
| `rng` | per session | new sessions start at 42 | copied: a sampled fork draws what its source would |
| `waves`, `hb_started`, `whiteboard_swaps`, `graceful_finishes` | per session | | copied |
| `splices` | per session | a snapshot's `gen` indexes its own session's list | empty: the fork has no snapshot yet |
| `ctx` (new) | per session | every context check reads it; session 0's is `eng.max_ctx`, as before | the `ctx` argument |
| snapshots / marks | tagged with their session | `restore`, `splice(base)` and `check_snapshot` refuse another session's | not copied: they stay the source's |
| weights, tokenizer, special ids | shared | | |
| policy (`use_dspark`, `base_lc`, `base_moe`, `base_loops`, `l17`) and `spec_k` | shared | engine flags follow the session's depth through `apply_loops` | |
| `zrk` paste cache | shared | content-addressed and position-free, so a block packed by one session pastes into another; its key has no adapter (see below) | |
| `seam_cap`, `splice_debug` | shared | settings | |
| `capture_tail` (engine `qcap`) | not per session | `switch` and `step_many` refuse while armed | refused while armed |
| engine K/V disk tier | not per session | `new_session` and `switch` refuse while it is on | refused while on |
| engine persona hook (adapter) | engine-global | not swapped by the API; the harness swaps it (`set_adapter`). `step_many_with` takes a hook per job instead, the engine's slot empty | |
| `think_steer_scales` | nothing to carry | `generate` sets them from `think` at its start and zeroes them at its end; `step_many` sets one per block row from each session's `think` and zeroes them at its end | |
| AdaptiveK, K0 tap ring, draft scratch | nothing to carry | local to one `generate` call | |
| DSpark shortlist | shared | the API never sets it | |

## Known limits

- `step_many` tokens are not ingested into the drafter. A DSpark session's next `generate` drafts without context
  until it has ingested its own tokens again. The output is the same, with fewer accepted drafts for about one
  window. The fix is to capture taps in the multi verify and ingest per session (or use `BatchDSpark`).
- Sampled `step_many` draws from each row's top 64, as the batched path does. `generate` draws from the full logits.
- Without DSpark, `generate` runs the plain decode (`eng.step`). `step_many` runs the dense verify. check-spec counts
  those as different kernels, so with no drafter the two may diverge late. With DSpark, both are the dense verify.
  The plain decode also has no think steering: without DSpark, `generate` ignores dyn_think.
- dyn_think follows step boundaries: `generate` with DSpark retunes after each draft chain, `step_many` after each
  token. The same session can differ between the two once a scale changes inside a chain.
- `step_many` keeps only the dyn_think fields of `think` (`in_think`, ring, seen, scale), not the `+l17_ctrl`
  controller (EMAs, stay counters, events). With steering off it keeps `in_think` from the fed tokens, as before.

## Checks

Without the GPU:
- the release build, its examples and `inkarus-engine-inkling` (pointed at this tree) compile with no warnings;
- the `api` unit tests pass;
- `examples/api_ab` (old API calls only) builds on d66f3d4 too.

On the GPU (`M`, `D`, `P` as in the multiseq runs; `A0` is `api_ab` built from d66f3d4):

| Command | Expect |
|---|---|
| `check-spec -m $M --dspark $D` | bit-exact as before (engine and DSpark edits) |
| `bench-multiseq -m $M --no-spec -b 1,2,3,4 -n 256 --prompts $P --check --n-pass 4 --ws5p` | every stream identical (the multi verify's precondition moved into `multi_verify_blocker`) |
| `api_ab` from d66f3d4 twice, then from this tree; stdout, `(ms N)` stripped, diffed | the two base runs agree (else the A/B proves nothing); this tree's run agrees with them (single-session API unchanged, under the inkarus default policy) |
| `bench-sessions -m $M --dspark $D --spec-k 3 -b 3 -n 256 --prompts $P` (and `-b 4`) | (a) and session 0 identical to their references; (b) identical to the T=1 chain, including the first call's stop (`B/B fed by the step in flight`) and the 32-token tail run alone on DSpark with a stale drafter; generate vs T=1 likely identical (both dense verify) |
| `bench-sessions -m $M --no-spec -b 3 -n 256 --prompts $P` | (a) identical; (b) identical to the T=1 chain up to its last 32 tokens (the tail runs alone on the plain decode, which may diverge); generate (plain decode) vs T=1 chain may diverge |
| `bench-sessions ... -b 2 -n 128 --policy 4L+ws5p+dspark+loopcd:0.25+dyn_think` | at 001d20b (b) refused (LoopCD; it runs on `multi-policy`, below); (a) identical to the same turns alone (per-session dyn_think state); generate vs in turns may diverge (dyn_think follows step boundaries) |

These runs do not exercise sampled `step_many` or its refusal of sessions at different depths.

### Branch `multi-policy`: the default policy batches

Without the GPU: the release build, its examples and `inkarus-engine-inkling` (pointed at this tree) compile; clippy
has no new warnings; the unit tests pass (`dyn_think_scale_follows_the_ring`, the `api` tests).

On the GPU (`S` this tree, `S0` the `sessions` worktree at 001d20b):

| Command | Expect |
|---|---|
| `check-spec -m $M --dspark $D` | bit-exact (the single verify's steering encodes the same commands) |
| `api_ab` from 001d20b twice, then from this tree; stdout, `(ms N)` stripped, diffed | the two base runs agree; this tree's run agrees with them (`DynThink` in `generate_spec_dense_varloop` is the same operations in the same order). Its think spans (about 105 tokens at effort 1) never reach the 192 tokens dyn_think needs before it steers, so the steered branch of `generate` is equal by reading and the `DynThink` unit test only |
| `bench-sessions -m $M --no-spec -b 3 -n 512 --prompts $P --policy 4L+ws5p+dyn_think` | (b) batched part identical to the T=1 chain; the prompts' line shows how many T=1 steps were steered (0 everywhere: the run did not reach a steered stretch, raise `-n`) |
| same with `--policy 4L+ws5p+loopcd:0.25+dyn_think` | the same, with LoopCD-Hidden |
| `bench-sessions -m $M --dspark $D --spec-k 3 -b 3 -n 512 --prompts $P --policy 4L+ws5p+dspark+loopcd:0.25+dyn_think` | (b) no longer refused; batched part identical to the T=1 chain; the tail (alone on DSpark) and generate vs T=1 may diverge (step boundaries) |
| `bench-sessions ... -b 2`, `-b 3`, `-b 4`, `-n 256`: the default policy, `4L+ws5p+dspark+loopcd:0.25`, `4L+ws5p+dspark` | speed: B=1 is `alone, generate` (DSpark) and `T=1 chain`; B=2..4 is (b). Default vs `+loopcd:0.25`: the cost of steering (one step on the GPU, the next encoded meanwhile); `+loopcd:0.25` vs `4L+ws5p+dspark`: the cost of LoopCD-Hidden. With steering, the first call's stop is fed by no step in flight (`0/B`) |

Parity under dyn_think means something only where the prompts' line shows steered T=1 steps above 0; those runs are
also the only ones that re-encode a step (a scale change).

### Branch `fork-session`: `fork_session`

Without the GPU: the release build, its examples and `inkarus-engine-inkling` (a scratch copy pointed at this tree)
compile with no warnings; the `api` unit tests pass. Clippy on the lib stops at `approx_constant` errors in
`kv_probe.rs` and `loopcd.rs` (untouched); with that lint allowed it has no warning in the new code. No kernel and no
`generate` path changed: `new_session` now makes its sequence through the same helper as the fork (same calls).

On the GPU (`B` is this tree's `target/release/inkling`; `S0` is `~/erisinky-wt/multi-policy`, at f4ec91a).
`bench-fork` prints, per run:
- `(f1) fork 0 -> 1 (0 current)` and `(f1) fork 0 -> 2 (0 parked)`: position, MiB copied, allocation, GPU copy and
  host copy ms, process footprint before and after;
- `N1 on session 0 vs the reference's`, then per fork `X<i> vs X0` with the drafter context hashes and the dyn_think
  state against session 0's right after the forks, then `X<i> vs no-fork reference` with verify steps and the
  dyn_think state after N2 against the reference's;
- `(f2)`: A (the source) and B (the fork, larger capacity) after `step_many`, each against its own T=1 chain, with the
  chain's steered steps under think steering;
- `fork at <p> tok`: the same cost line at 1K, 4K, 16K, 32K positions (those that fit `-c`).

| Command | Expect |
|---|---|
| `$B bench-fork -m $M --dspark $D --spec-k 3 --prompts $P -c 34816` | (f1) every line `identical`, drafter contexts and think states `identical`, verify steps equal (no `DIFFER`): the fork copied the drafter rings, `f_rnn` and SAM, not only K/V; (f2) A and B `identical` to their T=1 chains; cost lines: GPU copy grows with pos at about 48 KiB per position over about 400 MiB fixed, host copy grows with the tokens (SAM clone), footprint delta about the bytes copied (reserved, untouched K/V pages are not counted) |
| `$B bench-fork -m $M --dspark $D --spec-k 3 --prompts $P -n 512 --policy 4L+ws5p+dspark+loopcd:0.25+dyn_think` | (f1) the same (the forks and the reference make the same `generate` calls, so dyn_think retunes at the same steps); (f2) identical to the T=1 chains. The dyn_think copy shows in the tokens only where `dyn_scale` is not 0 after N2 or the chains' steered steps are above 0; elsewhere only the think-state comparison checks it |
| `$B bench-fork -m $M --no-spec --prompts $P` | (f1) identical, `no drafter`, steps equal (plain decode); (f2) identical to the T=1 chains |
| `$B check-spec -m $M --dspark $D` | bit-exact (no kernel or verify change) |
| `cargo run --release --example api_ab -- --model $M --dspark $D` in `S0` twice, then in this tree; stdout, `(ms N)` stripped, diffed | the two base runs agree; this tree's run agrees with them |

No run exercises: the RNG copy (greedy only), the refusals, `synced` above the depth after an L17 drop, and a fork
refusing its source's snapshots. They hold by reading.

### Branch `multi-persona`: an adapter per row in the multi verify

What a hook changes in the dense verify, and how a block under several hooks (none counted as one) runs it
(`Engine::encode_verify_tokens_dense_multi_hooks`; no new kernel):
- One hook over the whole block, or none: it is bound for every stage, as the single verify binds the engine's. These
  are the same commands as before (`encode_verify_tokens_dense_multi` puts the engine's hook on every row; `step_many`
  refuses a hook in the engine, so through the API a hook is always passed per job).
- Several: the base parameter buffer is bound, and each run of consecutive rows under one hook (a group) runs the
  stages that read the hook's tensors under its own:
  - LoRA deltas on wq, gate, wr, sink, wk, wv and wo (`encode_lin_at`, the group's rows);
  - the loop controllers' down, gain and forget, merged into the hook's `pb_live` (`ctrl_b_rows`: down, gain/forget
    and apply per group, three barriers each);
  - the depth-mix queries (AttnRes, message, output) in `pb_live` (`mix_groups`: one `k_mix_verify` per group, one
    barrier);
  - the conv weights (K/V, attention post, FFN post) in `pb_live`: those stages already run per sequence, and each
    binds its row's buffer.
  - Every other stage reads only what `pb_live` copies from the base (norms, clips, biases, the weights), so it runs
    once over the block.
- The router: a router LoRA is merged into `pb_live`, but the fused router/top-k/route kernel routes the whole block
  in one dispatch under one buffer. So a mixed block refuses a hook that merges one (`PersonaHook::merges_router`), and
  the engine asserts it. Splitting the logits per group is a kernel change to `k_router_topk_route_verify`: logits for
  a row range only, then one route over all rows.
- The experts' LoRA: the dense verify applies none, on the single path too (only decode and prefill do). The multi
  verify matches it. `bench-persona` prints whether the adapter has one.
- `pb_live` is a copy of the base taken at `set_blend`. A base edited after that (`apply_ws_patch`) would differ from
  it outside the patches; no inkarus policy edits it.

Without the GPU: the release build and its examples compile, and so does `inkarus-engine-inkling` (a scratch copy
pointed at this tree), all with no warnings. The lib unit tests pass, and clippy reports nothing in the changed lines.
On the single path, every changed function (`bind`, `ctrl_b`, `encode_lin`, the verify's mixes and LoRA) encodes the
same commands as before (row offset 0, one group).

On the GPU (`B` this tree's `target/release/inkling`, `S0` `~/erisinky-wt/fork-session` at 0a01606, `A` the adapter
`/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/track2_r3_8k/ckpts/varloop_track2_r3_s020.ilora`, which
has LoRA deltas and loop-controller LoRAs, and no router, expert or structural tensors). `bench-persona` prints the
references per prompt and adapter (generate alone tok/s, generate vs T=1 chain), then per prompt the T=1 chain with the
adapter vs without. After an untimed warm-up come the patterns `--`, `A-`, `AA`, `---`, `A-A`, `-AA`, `AA-`, `AAA`
(`step_many_with`): tok/s, the ratio to the no-adapter pattern at that B and to the sessions alone one after another,
and each row against its own T=1 chain. Last, three refusals.

`examples/persona_ab.rs` uses only calls 0a01606 has: under the hook in the engine, `generate` (DSpark) in one session
and the T=1 dense verify chain in another, from the same prefill. It is the single path under a hook, which `api_ab`
and `check-spec` never reach. To build it in `S0`, copy it into `S0/examples/` (a scratch copy of 0a01606 with it
builds).

| Command | Expect |
|---|---|
| `$B bench-persona -m $M --dspark $D --spec-k 3 --adapter $A --prompts $P -n 128 --policy 4L+ws5p+dspark` | per prompt, with vs without the adapter: `FIRST DIVERGENCE` (otherwise the parity says nothing about the adapter; raise `-n` or `--adapter-strength`). Every row of every pattern `identical` to its T=1 chain. `A-`, `A-A` exercise one-row groups, `-AA` and `AA-` a two-row group at row 1 or 0 beside a row without; `AA`, `AAA` the one-hook bind. Speed: `AA`/`AAA` vs no adapter is the LoRA's cost; the mixed patterns add the per-group controller barriers. Refusals: three messages, no `NOT REFUSED` |
| `$B bench-persona -m $M --dspark $D --spec-k 3 --adapter $A --prompts $P -n 512 --policy 4L+ws5p+dspark+loopcd:0.25+dyn_think` | the same under the default policy (dyn_think per row, LoopCD-Hidden's reference pass per group). generate vs T=1 chain may diverge (step boundaries) |
| `cargo run --release --example persona_ab -- --model $M --dspark $D --adapter $A` in `S0` (copied in) twice, then in this tree; stdout, `(ms N)` stripped, diffed | the two base runs agree; this tree's run agrees with them (the single path under a hook unchanged) |
| `$B check-spec -m $M --dspark $D` | bit-exact (no kernel changed; the single verify encodes the same commands) |
| `cargo run --release --example api_ab -- --model $M --dspark $D` in `S0` twice, then in this tree; stdout, `(ms N)` stripped, diffed | the two base runs agree; this tree's run agrees with them |

Not exercised: a hook with structural tensors (sconv, AttnRes queries), two different hooks in one block (the test
adapter is one hook without those), sampled `step_many_with`.

### Branch `ride-costs`: a rider's cost to main

Where the verify picks a kernel or path by row count, and what a fifth row (main's K+1 = 4 and one rider) changes:
- Fused lm-head top-k (`_4`/`_6`/`_8`): T=5 ran `_6` with a padded sixth row, T=7 `_8` with a padded eighth. Now exact
  5- and 7-row loops.
- Router dot (`k_router_topk_route_verify`): any T > 4 ran 8 rows. Now 5..7 run only their rows. Its top-k step runs 4
  tokens per round (4 simdgroups), so T=5..8 take two rounds: not changed.
- MoE tiles: an expert routed by 5..8 rows runs 8 accumulators, and gate-up drops its preload. Not changed: with one
  rider, a tile reaches 5 only when the rider picks an expert all 4 of main's rows picked.
- Flat or exact per row already: QKV/WO (one 8-row tensor tile), the controllers' bf16 matvec, mixes, gain/forget.
  Attention, K/V prep and post-convs run per sequence on its own row count, so main stays at 4 rows.
- Rejected: main on the 4-row kernels and riders in a second 1-row pass. It reads the lm-head and the dense weights
  twice, and the head alone (~0.5 GB) costs more than the padded rows.

The per-rider step cost was +2.4, +2.5, +2.9 ms for riders 1, 2 and 3 (07:50 run), with no step at 4 -> 5. Most of
it is likely the rider's own experts (EST): different roles share few experts (2 streams route to 1.6-1.7x one stream's
union), so most of a rider's token's experts are loads main's 4 rows do not make.

Under several hooks (`encode_verify_tokens_dense_multi_hooks`, a mixed block):
- The loop controllers run stage by stage across the row groups: down, gain/forget, apply, each one dispatch per group
  under its hook and one barrier. That is 3 barriers per controller call, not 3 per group (`ctrl_b_groups`).
- LoRA: each hooked group's stage A (`tmp = A.x`) is dispatched beside the base GEMM, which reads the same input. Each
  group has its own tmp rows (`plora_tmp + 256 * first row`). Then every group's stage B runs, with one barrier.
- `step_ride` orders the riders: those under no hook first (they join main's group), then each hook's riders together.
  `[A--]` was 3 groups and is now 2. `step_many_with` keeps the caller's order.
- A one-group block (the single verify, and any block under one hook or none) encodes the same commands as before.

Without the GPU: the release build and its examples compile with no warnings. The Metal source compiles with the
runtime compiler (Metal 4.0, fast math, as at load). The `api` and `dspark` unit tests pass. Clippy has no new warning
in the changed lines.

On the GPU (`B` this tree, `B0` the `ride-along` worktree at bfe7581; run base and branch alternately, since the same
arm differed by ~1 ms/step between two 07:50 runs):

| Command | Expect |
|---|---|
| `$B check-spec -m $M --dspark $D` | bit-exact (the 5/7-row loops add the same per-row arithmetic) |
| `api_ab` from `B0` twice, then from this tree; stdout, `(ms N)` stripped, diffed | the two base runs agree; this tree's agrees |
| `persona_ab -- --model $M --dspark $D --adapter $A` from `B0` twice, then this tree; diffed | agree (the single path under a hook, same commands) |
| `$B bench-persona -m $M --dspark $D --spec-k 3 --adapter $A --prompts $P -n 128 --policy 4L+ws5p+dspark` | every row of every pattern `identical`. `A-A` runs two groups under one hook at once (separate tmp rows). Mixed patterns faster than on `B0` |
| `bench-ride -m $M --dspark $D --policy 4L+ws5p+dspark --spec-k 3 --prompts $P -n 256`, `B0` / `B` / `B0` / `B` | every row `identical`; `[-]` and `[---]` ms/step at or below `B0`'s (the T=5/7 loops) |
| the same with `--adapter $A`, alternated | `identical`; `[A]` closer to `[-]` than on `B0` (31.98 vs 28.97 ms), `[A--]` below `B0`'s 38.34 |
| the same with `--policy 4L+ws5p+dspark+loopcd:0.25+dyn_think -n 1024` | `identical` |

## Inkarus side (design only)

- **`Model` trait.** Add `new_session(ctx) -> Res<Sid>`, `switch(Sid)`, `drop_session(Sid)`, and
  `generate_many(&[Sid], max, &Sampling, on_token(Sid, tok)) -> Res<Vec<Vec<u32>>>`. Every existing method stays and
  acts on the current session. A model without sessions returns an error from `new_session`, so the kernel falls back
  to asides.
- **`InklingModel` (`crates/engine-inkling`).** What is per conversation there becomes one struct per session, traded
  on switch like the engine's:
  - `tail`: the per-session anchor that `generate_many` takes;
  - `marks` (a mark records its session; the engine already refuses another's);
  - `seed`, decode/prefill stats, `last_loop_toks`;
  - the adapter in use (`adapter_id`).
  - Shared: `adapters` (the pool), `banks`, `zrk_dir`, `tk`.
  - RNG: `first_token` and sampled `generate` draw from the current session's RNG, so the harness switches before
    calling them. A new session sits at seed 42 until `reseed`; `InklingModel.seed` becomes per session.
- **Kernel `Depth` wrapper (`kernel/src/depth.rs`).** It keeps the last `set_loops` depth and whether a role's adapter
  is in, and puts both back on every rewind. Both become per session, and a switch re-applies them: the engine already
  sets the session's depth on `switch`, but not its adapter.
- **Adapters.** `switch` must also move the session's hook into `eng.persona`. The pool already makes that a pointer
  move.
  - The multi verify takes a hook per row (branch `multi-persona`, below): `generate_many` takes the main session's
    hook out of the engine slot and passes each session's hook (main's, a role's from the pool, or none) to
    `step_many_with`, then puts main's back. A lone session still runs `generate` under the slot's hook.
  - Paste cache: `set_kv_cache_dir` names the directory by model and the session's own adapter (`zrk_dir::cache_dir`)
    and replaces the engine's one cache. The in-memory key has no adapter id, and the cache is shared by every
    session. `append_cached` already falls back to a plain `append` while a role's adapter is in (`adapters.active()`).
    With sessions, that test becomes "this session's adapter is not the directory's". The other way is an adapter id
    in the key (engine).
  - `splice` picks its base among all marks with `check_snapshot`, which now also rejects another session's marks. So
    the shared mark map stays correct, but a per-session map is cheaper to search.
- **Policy.**
  - The default `4L+ws5p+dspark+loopcd:0.25+dyn_think` batches (branch `multi-policy`): dyn_think per row, and
    `loopcd:0.25` is LoopCD-Hidden, which is per row already. `loopcd_adapt` (LoopCD-Adaptive) is still refused.
  - L17 depth changes split a batch, because sessions must share a depth. Batched roles should run at a fixed depth,
    or the scheduler should group by depth.
- **Kernel (one core thread owns the model).** Roles become sessions, not asides. Today an aside marks main (about
  257 MB), appends on top of main's context, generates and rewinds, so it sees the whole conversation. A session sees
  only what was fed into it. Two ways to give a role its context:
  1. The role keeps its own transcript: a role system prompt plus what the kernel forwards. `append_cached` pastes
     blocks main already packed: the cache is shared and position-free.
  2. An engine primitive, `fork_session(from, ctx)`: a new session with the source's K/V `[0, pos)`, ring, conv state
     and drafter context copied on the GPU (EST: about 48 KiB per position, so 1.5 GiB at 32K, plus about 400 MiB
     fixed; `bench-fork` measures the time). That is an aside's semantics without the rewind, with main free to go on.
     **Built on branch `fork-session` (API above); GPU checks pending.** A role forks main, appends its prompt, and
     decodes with main through `step_many`; dropping it frees the copy.

  A scheduler on the core thread, per tick:
  - collect the sessions ready to decode (not waiting on a tool, not being fed);
  - one ready session: `generate` on the single DSpark path, which is the fast path for B=1;
  - two or more at one depth: `generate_many` in slices of 16-64 tokens, routing each token to its session's context
    and plugins through `on_token`;
  - appends, mounts and splices: run one session at a time between slices (`switch`, then feed).

  The kernel then holds one `Context` and the tail and marks per session, instead of one conversation.
- **Memory per session** (5-pass load, EST from the slot counts, not measured): about 48 KiB per position of
  full-attention K/V, 240 MiB of sliding-window rings, 142 MiB of DSpark context and 12 MiB of verify buffers. A 32K
  role is about 1.9 GiB; a 128K main is about 6.4 GiB.
