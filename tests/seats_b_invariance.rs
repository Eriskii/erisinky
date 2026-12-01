//! Does a seat's greedy stream depend on how many seats are live?
//!
//! The seat layer steps with exact logits (`step_logits`) and samples per seat, so a seat *should* see identical
//! numbers whether it runs alone or in a batch of four. That is a property of the batched kernels, not of the seat
//! layer: if the pair path changes nsplit or the accumulator split with B, the logits move and the streams diverge.
//! This test measures which of those is true instead of assuming either.
//!
//! Opt-in, like `seats_real_model`: set `INK_MODEL`.

use inkling::batch::BatchEngine;
use inkling::engine::Engine;
use inkling::seats::{RealSeatEngine, SeatBackend, SeatId, Sampling, NO_STOP};
use inkling::tokenizer::Tokenizer;

const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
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
    BatchEngine::try_new(eng, max_batch, CTX, 8, 8, false, max_mem).expect("BatchEngine::try_new")
}

/// Runs `prompts` as seats at the given capacity and returns every produced stream, in prompt order.
fn run_at(path: &str, prompts: &[Vec<u32>], capacity: usize) -> Vec<Vec<u32>> {
    let eng = Engine::load(path, CTX);
    let batch = new_engine(&eng, capacity);
    let mut backend = SeatBackend::new(RealSeatEngine::new(batch), capacity, SEED);
    let mut ids = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let id = SeatId(i as u32);
        assert!(backend.open_with(id, p, MAX_NEW, GREEDY, NO_STOP), "seat {i} must be admitted");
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

#[test]
fn a_seats_stream_does_not_depend_on_how_many_seats_are_live() {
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

    let alone: Vec<Vec<u32>> = prompts.iter().map(|p| run_at(&path, std::slice::from_ref(p), 1).remove(0)).collect();
    let together = run_at(&path, &prompts, 4);

    let mut mismatched = Vec::new();
    for (i, (a, b)) in alone.iter().zip(together.iter()).enumerate() {
        if a != b {
            mismatched.push(format!("seat {i}: alone {a:?}\n         batched {b:?}"));
        }
    }
    assert!(
        mismatched.is_empty(),
        "greedy streams changed with batch size (the batched kernels are not numerically B-invariant):\n{}",
        mismatched.join("\n")
    );
}
