//! Is the seat layer FAITHFUL to the batch engine at a given batch size?
//!
//! The seat layer's contract is that a seat's stream equals what the batch engine itself produces for that
//! sequence at the current B — the seat layer adds no perturbation (per-seat seed, per-seat RNG, exact logits).
//! It does NOT claim the engine is B-invariant: the paged decode attention picks its online-softmax reduction
//! `nsplit` from `b_len` (`src/batch.rs`), so the same prompt can legitimately argmax-flip between B=1 and B=4 at
//! a near-tie. Measured on Inkling-2-Mini Q4_K_M (greedy, 6 tokens): "Roses are red and violets are blue" gives
//! `[13, 68014, 40, …]` at B=1 but `[13, 68014, 371, …]` at B=4 — identically through `generate_independent` and
//! through the seat layer. That divergence is a kernel property, not a seat-layer one.
//!
//! So this file asserts seat == engine at the SAME B (each prompt alone, and all four batched), which is the
//! property the seat layer actually controls. Opt-in: `#[ignore = "requires INK_MODEL"]`; every `Engine::load`
//! maps 16 GiB, so run serially (`--ignored --test-threads=1`).

use inkling::batch::BatchEngine;
use inkling::engine::Engine;
use inkling::seats::{RealSeatEngine, SeatBackend, SeatId, Sampling, NO_STOP};
use inkling::tokenizer::Tokenizer;

/// True greedy (temp 0): the seat prefill takes the engine's fused-argmax path, exactly like a `None` oracle.
const TRUE_GREEDY: Sampling = Sampling { temp: 0.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
const SEED: u64 = 0x5EED_5EED;
const MAX_NEW: usize = 6;
const CTX: usize = 4096;

fn model_path() -> Option<String> {
    match std::env::var("INK_MODEL") {
        Ok(p) if !p.trim().is_empty() => Some(p),
        _ => {
            const MSG: &[u8] = b"skipped: set INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf\n";
            unsafe { libc::write(2, MSG.as_ptr() as *const libc::c_void, MSG.len()) };
            None
        }
    }
}

fn new_engine<'a>(eng: &'a Engine, max_batch: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, 8, 8, true, max_mem).expect("BatchEngine::try_new")
}

/// The seat layer's produced streams for `prompts` at capacity `capacity`, in prompt order.
fn seat_streams(path: &str, prompts: &[Vec<u32>], capacity: usize) -> Vec<Vec<u32>> {
    let eng = Engine::load(path, CTX);
    let batch = new_engine(&eng, capacity);
    let mut backend = SeatBackend::new(RealSeatEngine::new(batch), capacity, SEED);
    let mut ids = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let id = SeatId(i as u32);
        assert!(backend.open_with(id, p, MAX_NEW, TRUE_GREEDY, NO_STOP), "seat {i} must be admitted");
        ids.push(id);
    }
    let mut live = ids.clone();
    for _ in 0..MAX_NEW * 2 {
        backend.run_step(&mut live);
        if ids.iter().all(|id| backend.run(*id).finished) {
            break;
        }
    }
    ids.iter()
        .map(|id| {
            let out = backend.close(*id).expect("seat was open").produced;
            assert_eq!(out.len(), MAX_NEW, "every seat must produce its full budget");
            out
        })
        .collect()
}

/// The engine's own `generate_independent` streams for `prompts` at `max_batch = capacity`, in prompt order.
/// Greedy (`None`), no EOS stop, so it spends the whole budget exactly like the seats.
fn engine_streams(path: &str, prompts: &[Vec<u32>], capacity: usize) -> Vec<Vec<u32>> {
    let eng = Engine::load(path, CTX);
    let mut batch = new_engine(&eng, capacity);
    let (results, _) = batch.generate_independent(prompts, MAX_NEW, None, 0, false);
    results
}

#[test]
#[ignore = "requires INK_MODEL"]
fn a_seat_is_faithful_to_the_engine_at_the_same_batch_size() {
    let Some(path) = model_path() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let prompts: Vec<Vec<u32>> = [
        "The capital of France in one word is",
        "Roses are red and violets are blue",
        "In a distant galaxy a small probe drifted",
        "Count from one to ten:",
    ]
    .iter()
    .map(|p| tk.encode(p, true))
    .collect();
    drop(eng);

    // Alone (B=1): each seat must equal the engine's own single-sequence generation.
    for (i, p) in prompts.iter().enumerate() {
        let seat = seat_streams(&path, std::slice::from_ref(p), 1).remove(0);
        let engine = engine_streams(&path, std::slice::from_ref(p), 1).remove(0);
        assert_eq!(seat, engine, "seat {i} alone must match generate_independent at B=1");
    }

    // Batched (B=4): each seat must equal the engine's own 4-sequence generation for that slot. The streams may
    // differ from the B=1 streams above (kernel `nsplit` is B-dependent); that is expected and not a failure.
    let seats = seat_streams(&path, &prompts, 4);
    let engines = engine_streams(&path, &prompts, 4);
    for i in 0..prompts.len() {
        assert_eq!(seats[i], engines[i], "seat {i} batched must match generate_independent at B=4");
    }
}