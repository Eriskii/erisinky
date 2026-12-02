//! Windowed prefill must equal a one-shot prefill exactly, and the logits are what proves it.
//!
//! The seat layer fills a long prompt a window at a time, so the prompt reaches the model in several dispatch batches.
//! This test decodes the same prompt two ways — one window that covers it, and 128-token windows — and compares the
//! first decode step's logits element by element. Tokens are too coarse an oracle: a greedy run can collapse onto one
//! token and hide a real difference, which is exactly what a first version of this test did.
//!
//! Both runs are loaded with `INK_CHUNK=128`, the *same* dispatch granularity, so this measures the continuation logic
//! (page mapping, positions, the SWA ring across windows) and not the engine's own chunk-size sensitivity. That
//! sensitivity is real and is reported, not asserted: at `INK_CHUNK=4096` a 963-token dispatch and a 128-token
//! dispatch disagree by ~0.5 logits, which changes sampled tokens while leaving the argmax alone.
//!
//! These tests need the GGUF weights, so they are opt-in: `#[ignore = "requires INK_MODEL"]` keeps them out of a
//! normal `cargo test`, and the `INK_MODEL` path guard still skips (instead of failing) when the variable is unset.
//! Run them SERIALLY (each `Engine::load` maps 16 GiB):
//!
//! ```text
//! INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf cargo test --release --test seats_prefill_window -- --ignored --test-threads=1 --nocapture
//! ```

use inkling::batch::BatchEngine;
use inkling::engine::Engine;
use inkling::seats::{RealSeatEngine, SeatBackend, SeatEngine, SeatId, Sampling, NO_STOP};
use inkling::seat_driver::{SeatDriver, SeatEvent, SeatRequest};
use inkling::tokenizer::Tokenizer;

const CTX: usize = 4096;
const MAX_NEW: usize = 8;
const SEED: u64 = 0x5EED_5EED;
const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };

fn skip_line() -> Option<String> {
    match std::env::var("INK_MODEL") {
        Ok(p) if !p.trim().is_empty() => {
            assert!(std::path::Path::new(&p).exists(), "INK_MODEL points at {p}, which does not exist");
            Some(p)
        }
        _ => {
            const MSG: &[u8] = b"skipped: set INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf\n";
            unsafe { libc::write(2, MSG.as_ptr() as *const libc::c_void, MSG.len()) };
            None
        }
    }
}

fn new_engine<'a>(eng: &'a Engine, max_batch: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, 64, 64, false, max_mem).unwrap_or_else(|e| panic!("BatchEngine::try_new: {e}"))
}

/// Logits of the first decode step, after prefilling the prompt in `window`-sized pieces.
fn first_step_logits(eng: &Engine, prompt: &[u32], window: usize) -> Vec<f32> {
    let mut seat = RealSeatEngine::new(new_engine(eng, 1));
    let id = SeatId(1);
    let mut calls = 0;
    while seat.open_chunk(id, prompt, MAX_NEW, window).is_none() {
        calls += 1;
        assert!(calls < 1000, "the prefill never completed");
    }
    let mut live = [id];
    let mut rows = seat.step_logits(&mut live);
    rows.pop().expect("one row for one live seat")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit vectors must be the same width");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> (usize, f32) {
    v.iter().enumerate().fold((0usize, f32::MIN), |a, b| if *b.1 > a.1 { (b.0, *b.1) } else { a })
}

#[test]
#[ignore = "requires INK_MODEL"]
fn a_windowed_prefill_is_the_same_prefill_as_one_shot() {
    let Some(path) = skip_line() else { return };

    // Same dispatch granularity on both sides: this isolates the continuation logic from chunk-size numerics.
    std::env::set_var("INK_CHUNK", "128");
    let eng = Engine::load(&path, CTX);
    assert_eq!(eng.chunk, 128, "INK_CHUNK must reach the engine for this comparison to mean anything");
    let tk = Tokenizer::load(&eng.g);

    let body = "The survey vessel logged the shoal, the bearing, and the tide on every watch, because the chart \
                disagreed with the sounder and the captain trusted neither without the other. ";
    let mut text = String::new();
    while tk.encode(&text, true).len() < 950 {
        text.push_str(body);
    }
    let prompt = tk.encode(&text, true);
    assert!(
        prompt.len() > 900 && prompt.len() <= inkling::engine::EXT,
        "prompt is {} tokens",
        prompt.len()
    );

    let one_shot = first_step_logits(&eng, &prompt, prompt.len());
    let windowed = first_step_logits(&eng, &prompt, 128);
    let diff = max_abs_diff(&one_shot, &windowed);
    let (ai, av) = argmax(&one_shot);
    let (bi, bv) = argmax(&windowed);
    println!(
        "prefill window: prompt_tokens={} one_shot_argmax={ai} ({av:.4}) windowed_argmax={bi} ({bv:.4}) max|diff|={diff:.6}",
        prompt.len()
    );

    assert_eq!(one_shot, windowed, "a windowed prefill changed the first decode step's logits (max|diff|={diff:.6})");
}

/// The same prompt through the serving driver, both window sizes, so the seat layer's own path is covered (not just
/// `RealSeatEngine::open_chunk`).
#[test]
#[ignore = "requires INK_MODEL"]
fn the_driver_streams_the_same_tokens_for_both_window_sizes() {
    let Some(path) = skip_line() else { return };

    std::env::set_var("INK_CHUNK", "128");
    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let body = "The survey vessel logged the shoal, the bearing, and the tide on every watch, because the chart \
                disagreed with the sounder and the captain trusted neither without the other. ";
    let mut text = String::new();
    while tk.encode(&text, true).len() < 950 {
        text.push_str(body);
    }
    let prompt = tk.encode(&text, true);

    let run = |window: usize| -> Vec<u32> {
        let batch = new_engine(&eng, 1);
        let backend = SeatBackend::new(RealSeatEngine::new(batch), 1, SEED);
        let mut driver = SeatDriver::new(backend).with_prefill_window(window);
        driver.submit(SeatRequest { prompt: prompt.clone(), max_new: MAX_NEW, sampling: GREEDY, stop: NO_STOP, tag: 1 });
        for _ in 0..(MAX_NEW * 8 + 64) {
            driver.tick();
            for ev in driver.drain_events() {
                if let SeatEvent::Finished { produced, .. } = ev {
                    return produced;
                }
            }
        }
        panic!("the seat never finished");
    };

    let one_shot = run(prompt.len());
    let windowed = run(128);
    println!("driver streams: one_shot={one_shot:?} windowed={windowed:?}");
    assert_eq!(one_shot, windowed, "the driver produced different streams for the two window sizes");
}
