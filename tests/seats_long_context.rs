//! Long-context seat tests over the real model.
//!
//! These need the GGUF weights, so they are opt-in: `#[ignore = "requires INK_MODEL"]` keeps them out of a normal
//! `cargo test`, and the `INK_MODEL` path guard still skips (instead of failing) when the variable is unset. The
//! skip helper is copied from `tests/seats_real_model.rs`.
//!
//! They are the tests that would have been a panic before `SeatEngine::request_fits`: an over-long prompt used to
//! reach `BatchEngine::prefill_packed`, whose `assert!(toks.len() < self.max_ctx)` fired. Now the seat layer
//! consults `request_fits` BEFORE `admit`, so the assertion is unreachable through it.
//!
//! Every `Engine::load` maps 16 GiB, so run them SERIALLY and never beside another resident model:
//!
//! ```text
//! cargo test --release --test seats_long_context -- --ignored --test-threads=1 --nocapture
//! ```

use inkling::batch::{BatchEngine, KV_BLK, SWA_RING_BLKS};
use inkling::engine::Engine;
use inkling::seat_driver::{SeatDriver, SeatEvent, SeatRequest};
use inkling::seats::{RealSeatEngine, SeatBackend, SeatEngine, SeatId, Sampling, NO_STOP};
use inkling::tokenizer::Tokenizer;

/// Single-candidate sampling is the seat layer's greedy: the argmax wins no matter the temperature.
const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
const SEED: u64 = 0x5EED_5EED;
const MAX_NEW: usize = 12;
const CTX: usize = 4096;
const SEATS: usize = 4;
/// Target prompt length: long enough to cross the engine's 1024-token SWA window, comfortably inside `CTX`.
const LONG_TARGET: usize = 1200;

fn model_path() -> Option<String> {
    match std::env::var("INK_MODEL") {
        Ok(p) if !p.trim().is_empty() => {
            assert!(
                std::path::Path::new(&p).exists(),
                "INK_MODEL points at {p}, which does not exist"
            );
            Some(p)
        }
        _ => None,
    }
}

fn skip_line() -> Option<String> {
    match model_path() {
        Some(p) => Some(p),
        None => {
            // Straight to fd 2: the test harness captures `println!`/`eprintln!` of a passing test, and the skip
            // notice must stay visible in the normal `cargo test` output.
            const MSG: &[u8] = b"skipped: set INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf\n";
            unsafe { libc::write(2, MSG.as_ptr() as *const libc::c_void, MSG.len()) };
            None
        }
    }
}

/// The memory evidence line: written straight to fd 2 so a passing test does not swallow it.
fn evidence(line: &str) {
    let msg = format!("{line}\n");
    unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// Mirrors `main.rs`'s `BatchEngine` construction for the independent (non shared-prefix) path. `need_slice` is
/// true because seats sample from full logits on the CPU.
fn new_engine<'a>(eng: &'a Engine, max_batch: usize, init_swa: usize, init_full: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, init_swa, init_full, true, max_mem)
        .unwrap_or_else(|e| panic!("BatchEngine::try_new: {e}"))
}

/// Builds a prompt of exactly `target` tokens by repeating a filler sentence after `opening`.
///
/// The filler is encoded once and re-used; truncating the token list at `target` is safe because the result is fed
/// straight to the model as tokens, never re-decoded.
fn repeated_prompt(tk: &Tokenizer, opening: &str, target: usize) -> Vec<u32> {
    const FILLER: &str = "The quick brown fox jumps over the lazy dog while the river runs quiet and cold. ";
    let filler = tk.encode(FILLER, false);
    assert!(!filler.is_empty(), "the filler sentence must tokenize to at least one token");
    let mut prompt = tk.encode(opening, false);
    assert!(prompt.len() <= target, "opening {opening:?} is longer than the {target}-token target");
    while prompt.len() < target {
        prompt.extend_from_slice(&filler);
    }
    prompt.truncate(target);
    prompt
}

#[test]
#[ignore = "requires INK_MODEL"]
fn four_long_seats_run_without_panicking_or_exceeding_the_budget() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);

    let openings = [
        "The capital of France in one word is",
        "Roses are red and violets are blue",
        "In a distant galaxy a small probe drifted",
        "Count from one to ten:",
    ];
    let prompts: Vec<Vec<u32>> = openings.iter().map(|o| repeated_prompt(&tk, o, LONG_TARGET)).collect();
    let lengths: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    for (i, len) in lengths.iter().enumerate() {
        assert!(
            (1000..=1400).contains(len),
            "seat {i}'s prompt must encode to 1000..=1400 tokens, got {len}"
        );
    }

    // Size the pool for every seat up front (the CLI's own convention), so no admission has to grow it: the pool's
    // committed bytes then must return EXACTLY to their pre-run value once every seat is closed.
    let max_prompt = lengths.iter().copied().max().expect("four prompts");
    let per_seat_blocks = (max_prompt + MAX_NEW).div_ceil(KV_BLK);
    let init_full = SEATS * per_seat_blocks;
    let init_swa = SEATS * per_seat_blocks.min(SWA_RING_BLKS);
    let batch = new_engine(&eng, SEATS, init_swa, init_full);
    assert_eq!(batch.max_ctx, CTX, "the engine must run at the context these prompts were sized for");

    let engine = RealSeatEngine::new(batch);
    let (free_swa_before, free_full_before, kv_budget) = engine.free_pages();
    let before = engine.kv_bytes();
    let mut driver = SeatDriver::new(SeatBackend::new(engine, SEATS, SEED));

    for (tag, prompt) in prompts.iter().enumerate() {
        driver.submit(SeatRequest {
            prompt: prompt.clone(),
            max_new: MAX_NEW,
            sampling: GREEDY,
            stop: NO_STOP,
            tag: tag as u64,
        });
    }

    let mut peak = before;
    let mut finished: std::collections::BTreeMap<u64, Vec<u32>> = std::collections::BTreeMap::new();
    let mut refused: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    let mut ticks = 0usize;
    // 12 decode steps + one admission tick per seat, with generous slack: a stalled run must fail, not spin.
    const MAX_TICKS: usize = 256;
    while !driver.is_quiet() && ticks < MAX_TICKS {
        driver.tick();
        ticks += 1;
        peak = peak.max(driver.backend().kv_bytes());
        for ev in driver.drain_events() {
            match ev {
                SeatEvent::Admitted { .. } | SeatEvent::Token { .. } => {}
                SeatEvent::Finished { tag, produced, .. } => {
                    finished.insert(tag, produced);
                }
                SeatEvent::Refused { tag, reason } => {
                    refused.insert(tag, format!("{reason:?}"));
                }
            }
        }
    }

    let after = driver.backend().kv_bytes();
    let (free_swa_after, free_full_after) = driver.backend().free_pages();
    let per_seat: Vec<String> = (0..SEATS as u64)
        .map(|tag| match (finished.get(&tag), refused.get(&tag)) {
            (Some(produced), _) => format!("{tag}:{}tok", produced.len()),
            (None, Some(reason)) => format!("{tag}:refused({reason})"),
            (None, None) => format!("{tag}:missing"),
        })
        .collect();
    evidence(&format!(
        "four_long_seats: seats_finished={} seats_refused={} peak_kv_mib={:.1} kv_budget_mib={:.1} \
         prompt_lens={lengths:?} per_seat_tokens={per_seat:?} pool_bytes_before={before} pool_bytes_after={after} \
         free_pages_before=({free_swa_before},{free_full_before}) free_pages_after=({free_swa_after},{free_full_after})",
        finished.len(),
        refused.len(),
        mib(peak),
        mib(kv_budget),
    ));

    // The pool was sized for all four whole requests: an all-refused (or partly refused) run is a FAILURE, not a
    // vacuous pass. Every tag 0..4 must finish with its full budget.
    assert!(refused.is_empty(), "no seat may be refused on a pool sized for all four; per seat: {per_seat:?}");
    assert_eq!(finished.len(), SEATS, "all four seats must finish; per seat: {per_seat:?}");
    for tag in 0..SEATS as u64 {
        let produced = finished.get(&tag).unwrap_or_else(|| panic!("tag {tag} missing; per seat: {per_seat:?}"));
        assert_eq!(
            produced.len(),
            MAX_NEW,
            "seat {tag} finished with {} of {MAX_NEW} tokens; per seat: {per_seat:?}",
            produced.len()
        );
    }
    assert!(
        peak <= kv_budget,
        "peak KV {peak} bytes ({:.1} MiB) exceeded the backend's KV budget {kv_budget} bytes ({:.1} MiB)",
        mib(peak),
        mib(kv_budget)
    );
    // Free-page counts are the allocation evidence: every page taken must come back. `pool.bytes()` reports the
    // pool's committed buffers (no growth may happen on a pre-sized pool), which is checked alongside them.
    assert_eq!(
        (free_swa_after, free_full_after),
        (free_swa_before, free_full_before),
        "free SWA/full pages must return to their pre-run counts once every seat is closed; per seat: {per_seat:?}"
    );
    assert_eq!(
        after, before,
        "the KV pool must return to its pre-run committed size once every seat is closed \
         (pool.bytes() after={after}, before={before}); per seat: {per_seat:?}"
    );
    assert!(ticks < MAX_TICKS, "the run must settle well inside {MAX_TICKS} ticks");
}

#[test]
#[ignore = "requires INK_MODEL"]
fn an_over_long_prompt_is_refused_not_panicked() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);

    // 2x the engine's context: before `request_fits` this reached `prefill_packed` and tripped its assertion.
    let overlong = repeated_prompt(&tk, "The capital of France in one word is", 2 * CTX);
    let normal = repeated_prompt(&tk, "Count from one to ten:", 24);
    assert_eq!(overlong.len(), 2 * CTX, "the over-long prompt must be twice the context");
    assert!(normal.len() < CTX, "the control prompt must fit the context");

    let batch = new_engine(&eng, 2, 8, 8);
    let engine = RealSeatEngine::new(batch);
    let kv_budget = engine.free_pages().2;
    let before = engine.kv_bytes();
    let mut backend = SeatBackend::new(engine, 2, SEED);

    let overlong_id = SeatId(0);
    let normal_id = SeatId(1);
    assert!(
        !backend.open(overlong_id, &overlong, MAX_NEW),
        "a prompt longer than the engine context must be refused, not admitted"
    );
    assert_eq!(backend.seats().count(), 0, "the refused prompt must leave no seat behind");

    // The run must carry on normally: a normal seat is admitted and completes its full budget.
    assert!(
        backend.open(normal_id, &normal, MAX_NEW),
        "a normal seat must still be admitted after the refusal"
    );
    let mut live = vec![normal_id];
    let mut peak = backend.kv_bytes();
    let mut ticks = 0usize;
    while !live.is_empty() {
        backend.run_step(&mut live);
        peak = peak.max(backend.kv_bytes());
        live.retain(|id| !backend.run(*id).finished);
        ticks += 1;
        assert!(ticks < 256, "the normal seat must finish well inside 256 ticks");
    }
    let (normal_finished, normal_tokens) = {
        let run = backend.run(normal_id);
        (run.finished, run.produced.len())
    };
    assert!(normal_finished, "the normal seat must finish");
    assert_eq!(normal_tokens, MAX_NEW, "the normal seat must spend its full token budget");

    assert!(backend.close(normal_id).is_some(), "closing the normal seat must hand back its state");
    let after = backend.kv_bytes();
    evidence(&format!(
        "over_long_prompt: seats_finished=1 seats_refused=1 peak_kv_mib={:.1} kv_budget_mib={:.1} \
         prompt_lens=[{},{}] per_seat_tokens=[{overlong_id:?}:refused(over_context);{normal_id:?}:{normal_tokens}tok] \
         pool_bytes_before={before} pool_bytes_after={after}",
        mib(peak),
        mib(kv_budget),
        overlong.len(),
        normal.len(),
    ));

    assert!(
        peak <= kv_budget,
        "peak KV {peak} bytes ({:.1} MiB) exceeded the backend's KV budget {kv_budget} bytes ({:.1} MiB)",
        mib(peak),
        mib(kv_budget)
    );
    assert_eq!(after, before, "the pool must return to its pre-run committed size after the normal seat closes");
}