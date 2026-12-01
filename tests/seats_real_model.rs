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
use inkling::seat_driver::{SeatDriver, SeatEvent, SeatRequest};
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

// ------------------------------------------------------------------------------- concurrent driver

/// Renders a token stream as the text it decodes to (byte-level pieces are joined before the lossy decode, so a
/// multi-byte character split across two tokens still comes out whole).
fn decoded(tk: &Tokenizer, toks: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &t in toks {
        bytes.extend_from_slice(&tk.decode_bytes(t));
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Prints everything a failing concurrency assertion needs: the live-seat trace per tick and, per tag, the tokens
/// received in tick order plus their decoded text.
fn dump_side_by_side(tk: &Tokenizer, live_trace: &[usize], streams: &std::collections::BTreeMap<u64, Vec<u32>>) {
    println!("live seats after each tick: {live_trace:?}");
    for (tag, toks) in streams {
        println!("tag {tag}: {} tokens {toks:?}\n  text: {:?}", toks.len(), decoded(tk, toks));
    }
}

#[test]
fn the_driver_serves_seats_side_by_side() {
    let Some(path) = skip_line() else { return };

    const NEW: usize = 6;
    const TURNS: usize = 64;
    const SEATS: u64 = 4;

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);

    // Four distinct, short prompts: different content is what makes a cross-talk failure visible.
    let texts = [
        "The capital of France in one word is",
        "Roses are red and violets are blue",
        "In a distant galaxy a small probe drifted",
        "Count from one to ten:",
    ];
    let mut prompts = Vec::new();
    for text in texts {
        let p = tk.encode(text, true);
        assert!(!p.is_empty() && p.len() <= 24, "prompt {text:?} must stay short, got {} tokens", p.len());
        prompts.push(p);
    }

    let batch = new_engine(&eng, SEATS as usize, 8, 8);
    let backend = SeatBackend::new(RealSeatEngine::new(batch), SEATS as usize, SEED);
    let mut driver = SeatDriver::new(backend);
    for (i, prompt) in prompts.into_iter().enumerate() {
        let tag = i as u64;
        let echo = driver.submit(SeatRequest { prompt, max_new: NEW, sampling: GREEDY, stop: NO_STOP, tag });
        assert_eq!(echo, tag, "submit must echo the caller's tag");
    }

    let mut live_trace: Vec<usize> = Vec::new();
    let mut max_live = 0usize;
    // Per tag, the tokens as the driver emitted them (tick order), and the streams handed back by `Finished`.
    let mut streams: std::collections::BTreeMap<u64, Vec<u32>> =
        (0..SEATS).map(|tag| (tag, Vec::new())).collect();
    let mut finished: std::collections::BTreeMap<u64, Vec<u32>> = std::collections::BTreeMap::new();
    // Distinct tags that had emitted a token before the first `Finished` event of the whole run.
    let mut token_tags_before_first_finish: Vec<u64> = Vec::new();
    let mut first_finish_turn: Option<usize> = None;

    for turn in 0..TURNS {
        driver.tick();
        let live = driver.live();
        live_trace.push(live);
        max_live = max_live.max(live);
        for ev in driver.drain_events() {
            match ev {
                SeatEvent::Admitted { .. } => {}
                SeatEvent::Token { tag, tok, .. } => {
                    if first_finish_turn.is_none() && !token_tags_before_first_finish.contains(&tag) {
                        token_tags_before_first_finish.push(tag);
                    }
                    streams.get_mut(&tag).expect("token for an unknown tag").push(tok);
                }
                SeatEvent::Finished { tag, produced, .. } => {
                    first_finish_turn.get_or_insert(turn);
                    finished.insert(tag, produced);
                }
                SeatEvent::Refused { tag, reason } => panic!("tag {tag} was refused: {reason:?}"),
            }
        }
        if finished.len() == SEATS as usize && driver.live() == 0 {
            break;
        }
    }

    // Evidence for the run: every stream as text, and how many seats were held after each tick.
    dump_side_by_side(&tk, &live_trace, &streams);
    println!("max simultaneous live seats: {max_live}");
    println!(
        "tags that emitted a token before any seat finished: {token_tags_before_first_finish:?} (first finish after turn {:?})",
        first_finish_turn
    );

    let mut problems: Vec<String> = Vec::new();

    // 1. Every tag finished with a real stream, and it is the same stream the token events carried.
    for tag in 0..SEATS {
        match finished.get(&tag) {
            None => problems.push(format!("tag {tag} never finished")),
            Some(produced) => {
                if produced.len() < 2 {
                    problems.push(format!("tag {tag} produced fewer than 2 tokens: {produced:?}"));
                }
                if Some(produced) != streams.get(&tag) {
                    problems.push(format!(
                        "tag {tag} token events {:?} disagree with the finished stream {produced:?}",
                        streams.get(&tag)
                    ));
                }
            }
        }
    }

    // 2. All four seats were live at the same moment: the driver really ran the batch full.
    if max_live != SEATS as usize {
        problems.push(format!("max simultaneous live seats was {max_live}, expected {}", SEATS));
    }

    // 3. Streams genuinely interleaved: at least two seats emitted before any seat was retired. A serial server
    //    would let one seat finish (and therefore emit its first token and its last) before the next started.
    if token_tags_before_first_finish.len() < 2 {
        problems.push(format!(
            "only {:?} emitted a token before the first finish: the driver serialises seats",
            token_tags_before_first_finish
        ));
    }

    // 4. No seat echoes another's tokens.
    for a in 0..SEATS {
        for b in (a + 1)..SEATS {
            if finished.get(&a).is_some() && finished.get(&a) == finished.get(&b) {
                problems.push(format!(
                    "tags {a} and {b} produced identical streams: {:?}",
                    finished.get(&a)
                ));
            }
        }
    }

    assert!(problems.is_empty(), "concurrent serving failed:\n  {}", problems.join("\n  "));
}
