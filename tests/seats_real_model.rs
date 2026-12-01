//! Real-model integration tests for the seat layer over `BatchEngine`.
//!
//! These tests need the GGUF weights, so they are opt-in: set `INK_MODEL` to the model path. Without it they skip
//! instead of failing, which keeps `cargo test` usable on machines that do not carry a 16 GiB model.
//!
//! Run them with a short, cheap shape (23-token prompts, 8 new tokens) because every `Engine::load` maps 16 GiB:
//!
//! ```text
//! cargo test --release --test seats_real_model -- --nocapture
//! ```

use inkling::batch::{BatchEngine, KV_BLK, SWA_RING_BLKS};
use inkling::engine::Engine;
use inkling::seats::{RealSeatEngine, SeatBackend, SeatId, Sampling, NO_STOP};
use inkling::tokenizer::Tokenizer;

/// Single-candidate sampling is the seat layer's greedy: the argmax wins no matter the temperature.
const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
const SEED: u64 = 0x5EED_5EED;
const MAX_NEW: usize = 8;
const CTX: usize = 4096;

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

/// Mirrors `main.rs`'s `BatchEngine` construction for the independent (non shared-prefix) path.
fn new_engine<'a>(eng: &'a Engine, max_batch: usize, init_swa: usize, init_full: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, init_swa, init_full, false, max_mem)
        .unwrap_or_else(|e| panic!("BatchEngine::try_new: {e}"))
}

/// Runs seat A beside `partner` through `steps` batched decode steps and returns A's produced stream.
///
/// The engine is constructed here and dropped on return, so each call gets a fresh weight mapping and KV pool.
fn run_seat_a(path: &str, prompt_a: &[u32], partner: &[u32], steps: usize) -> Vec<u32> {
    let eng = Engine::load(path, CTX);
    let batch = new_engine(&eng, 2, 8, 8);
    let mut backend = SeatBackend::new(RealSeatEngine::new(batch), 2, SEED);

    let a = SeatId(0);
    let p = SeatId(1);
    assert!(backend.open_with(a, prompt_a, MAX_NEW, GREEDY, NO_STOP), "seat A must be admitted");
    assert!(backend.open_with(p, partner, MAX_NEW, GREEDY, NO_STOP), "the partner seat must be admitted");

    let mut live = vec![a, p];
    for _ in 0..steps {
        backend.run_step(&mut live);
        if backend.run(a).finished {
            break;
        }
    }
    let produced = backend.run(a).produced.clone();
    assert!(backend.close(a).is_some(), "closing seat A must hand back its state");
    assert!(backend.close(p).is_some(), "closing the partner must hand back its state");
    produced
}

#[test]
fn seats_do_not_cross_contaminate() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let prompt_a = tk.encode("The capital of France in one word is", true);
    let p1 = tk.encode("Roses are red and violets are blue", true);
    let p2 = tk.encode("In a distant galaxy a small probe drifted", true);
    drop(eng);

    assert!(!prompt_a.is_empty() && prompt_a.len() <= 24, "prompt A must stay short, got {}", prompt_a.len());
    let n = p1.len().min(p2.len());
    assert!(n > 0, "the partner prompts must tokenize to at least one token");
    let partner1: Vec<u32> = p1[..n].to_vec();
    let partner2: Vec<u32> = p2[..n].to_vec();
    assert_ne!(partner1, partner2, "the partner prompts must differ in content");

    let stream1 = run_seat_a(&path, &prompt_a, &partner1, MAX_NEW);
    let stream2 = run_seat_a(&path, &prompt_a, &partner2, MAX_NEW);
    assert!(
        stream1.len() >= 2,
        "seat A must actually produce tokens for this test to mean anything, got {stream1:?}"
    );

    assert_eq!(
        stream1, stream2,
        "seat A's stream changed when only its neighbour's CONTENT changed:\n  beside P1: {stream1:?}\n  beside P2: {stream2:?}"
    );
}

#[test]
fn a_second_seat_is_refused_when_the_kv_budget_cannot_hold_it() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let prompt = tk.encode("Count from one to ten:", true);

    // Exactly one long seat's page cost, no more: 2048 new tokens = 64 full blocks, of which the first 33 are SWA.
    const LONG_NEW: usize = 2048;
    let long_full = LONG_NEW.div_ceil(KV_BLK);
    assert_eq!(long_full, 64);
    let long_seat = (long_full.min(SWA_RING_BLKS), long_full);

    let batch = new_engine(&eng, 2, long_seat.0, long_seat.1);
    let mut backend = SeatBackend::new(RealSeatEngine::new(batch), 2, SEED);

    let a = SeatId(0);
    let b = SeatId(1);
    assert!(
        backend.open_with(a, &prompt, LONG_NEW, GREEDY, NO_STOP),
        "the pool holds exactly one long-context seat, so the first must be admitted"
    );
    assert!(
        !backend.open_with(b, &prompt, LONG_NEW, GREEDY, NO_STOP),
        "the second long-context seat must be refused once the first has taken its pages"
    );
    assert_eq!(backend.seats().count(), 1, "a refused seat must leave no state behind");

    // The refusal must not have touched the admitted seat: it is still live and still decodes.
    let mut live = vec![a];
    let out = backend.run_step(&mut live);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, a);
    assert!(out[0].1.is_some(), "the admitted seat must still produce a token after the refusal");
    assert_eq!(backend.run(a).produced.len(), 1);
    assert!(!backend.run(a).finished);

    // And it can still be retired exactly once.
    assert!(backend.close(a).is_some());
    assert!(backend.close(a).is_none());
}
