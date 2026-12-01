//! Real-model integration tests for the seat layer over `BatchEngine`.
//!
//! These tests need the GGUF weights, so they are opt-in: `#[ignore = "requires INK_MODEL"]` keeps them out of a
//! normal `cargo test`, and the `INK_MODEL` path guard still skips (instead of failing) when the variable is unset.
//! Every `Engine::load` maps 16 GiB, so run them SERIALLY and never beside another resident model:
//!
//! ```text
//! cargo test --release --test seats_real_model -- --ignored --test-threads=1 --nocapture
//! ```

use inkling::batch::{BatchEngine, SampleCfg, KV_BLK, SWA_RING_BLKS};
use inkling::engine::{Engine, E};
use inkling::seat_driver::{SeatDriver, SeatEvent, SeatRequest};
use inkling::seats::{seat_seed, RealSeatEngine, SeatBackend, SeatId, Sampling, NO_STOP};
use inkling::tokenizer::Tokenizer;

/// Single-candidate sampling is the seat layer's greedy: the argmax wins no matter the temperature.
const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
/// True greedy (temp 0): the seat prefill takes the engine's fused-argmax path, exactly like a `None` oracle.
const TRUE_GREEDY: Sampling = Sampling { temp: 0.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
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

/// Mirrors `main.rs`'s `BatchEngine` construction for the independent (non shared-prefix) path. `need_slice` is
/// true because seats sample from full logits on the CPU.
fn new_engine<'a>(eng: &'a Engine, max_batch: usize, init_swa: usize, init_full: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, init_swa, init_full, true, max_mem)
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
#[ignore = "requires INK_MODEL"]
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
#[ignore = "requires INK_MODEL"]
fn a_second_seat_is_refused_when_the_kv_budget_cannot_hold_it() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let prompt = tk.encode("Count from one to ten:", true);
    assert!(prompt.len() <= 32, "the boundary prompt must stay inside one packed chunk, got {}", prompt.len());

    // A 33-token generation boundary sized from prompt PLUS generation: prefill supplies token one, so the whole
    // request processes prompt.len() + 32 positions.
    const LONG_NEW: usize = 33;
    let positions = prompt.len() + LONG_NEW - 1;
    let need_full = positions.div_ceil(KV_BLK);
    let need_swa = need_full.min(SWA_RING_BLKS);

    // The pool holds exactly one seat's whole request. max_batch 32 keeps the packed-prefill arena at the decode
    // arena's capacity, so the only growth headroom the engine needs is one wo_y/ffn_y extension (32 * E words);
    // that headroom is strictly smaller than a second seat's page cost, so the second request cannot grow in.
    let mut batch = new_engine(&eng, 32, need_swa, need_full);
    // Upper bound on the packed-prefill arena growth is one cap*E extension (wo_y/ffn_y alias across branches);
    // 2x gives slack while staying far below a second seat's page cost.
    let headroom = 2 * 32 * E * 4;
    // The pool was sized to exactly one seat's whole request, and the second seat is identical, so its page
    // deficit equals the pool's committed bytes. `bytes()` is public; no need for the crate-private kvb.
    let deficit_bytes = batch.pool.bytes();
    assert!(headroom < deficit_bytes, "test setup: growth headroom must be smaller than one seat's page cost");
    batch.max_mem_bytes = batch.total_bytes() + headroom;

    let mut backend = SeatBackend::new(RealSeatEngine::new(batch), 2, SEED);
    let before = backend.free_pages();

    let a = SeatId(0);
    let b = SeatId(1);
    assert!(
        backend.open_with(a, &prompt, LONG_NEW, GREEDY, NO_STOP),
        "the pool holds exactly one whole request, so the first must be admitted"
    );
    let after_first = backend.free_pages();
    assert!(
        !backend.open_with(b, &prompt, LONG_NEW, GREEDY, NO_STOP),
        "the second request must be refused: its pages are neither free nor growable inside the budget"
    );
    assert_eq!(
        backend.free_pages(),
        after_first,
        "the refusal must not change the first seat's free-page allocation"
    );
    assert_eq!(backend.seats().count(), 1, "a refused seat must leave no state behind");

    // The admitted seat runs its FULL budget undisturbed by the refusal.
    let mut live = vec![a];
    for _ in 0..LONG_NEW * 2 {
        backend.run_step(&mut live);
        if backend.run(a).finished {
            break;
        }
    }
    assert!(backend.run(a).finished, "the admitted seat must finish its whole budget");
    assert_eq!(backend.run(a).produced.len(), LONG_NEW, "the admitted seat must spend all {LONG_NEW} tokens");

    // And it can still be retired exactly once, returning every page.
    assert!(backend.close(a).is_some());
    assert!(backend.close(a).is_none());
    assert_eq!(
        backend.free_pages(),
        before,
        "closing must return the free SWA/full counts to their original values"
    );
}

#[test]
#[ignore = "requires INK_MODEL"]
fn seats_match_greedy_batch_token_for_token() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let prompt = tk.encode("The capital of France in one word is", true);
    drop(eng);

    // n = 1 pins the prefill token itself; n = 12 pins the whole autoregressive handoff.
    for &n in &[1usize, 12] {
        // Oracle: the batch engine's own independent generation, greedy, no EOS stop.
        let eng = Engine::load(&path, CTX);
        let mut batch = new_engine(&eng, 1, 8, 8);
        let (mut oracle, _) = batch.generate_independent(&[prompt.clone()], n, None, tk.eos, false);
        drop(batch);
        drop(eng);

        // Seats: the same prompt through the seat backend, true greedy, no stop token.
        let eng = Engine::load(&path, CTX);
        let batch = new_engine(&eng, 1, 8, 8);
        let mut backend = SeatBackend::new(RealSeatEngine::new(batch), 1, SEED);
        assert!(backend.open_with(SeatId(0), &prompt, n, TRUE_GREEDY, NO_STOP), "the seat must be admitted");
        let mut live = vec![SeatId(0)];
        for _ in 0..n * 2 {
            backend.run_step(&mut live);
            if backend.run(SeatId(0)).finished {
                break;
            }
        }
        let stream = backend.close(SeatId(0)).expect("the seat was open").produced;
        assert_eq!(stream.len(), n, "the seat must spend its whole budget (n={n})");
        assert_eq!(
            stream,
            oracle.remove(0),
            "the seat stream must match generate_independent token for token (n={n})"
        );
    }
}

#[test]
#[ignore = "requires INK_MODEL"]
fn a_non_greedy_prefill_token_matches_the_batch_oracle() {
    let Some(path) = skip_line() else { return };

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let prompt = tk.encode("Count from one to ten:", true);
    let softcap = eng.softcap;
    drop(eng);

    // The seat's own seed, from the public helper — never a re-implementation of the seed algorithm.
    let seed = seat_seed(SEED, SeatId(0));

    // Oracle: one prompt, one token, the seat's seed and identical normalized sampling. A single-prompt prefill
    // draws rng element 0, i.e. the seed unmodified, which is exactly what the seat's init_rng(seed, 1) sets.
    let eng = Engine::load(&path, CTX);
    let mut batch = new_engine(&eng, 1, 8, 8);
    let sc = SampleCfg { temp: 0.8, top_k: 40, top_p: 0.95, softcap, seed };
    let (oracle, _) = batch.generate_independent(&[prompt.clone()], 1, Some(sc), tk.eos, false);
    drop(batch);
    drop(eng);

    let eng = Engine::load(&path, CTX);
    let batch = new_engine(&eng, 1, 8, 8);
    let mut backend = SeatBackend::new(RealSeatEngine::new(batch), 1, SEED);
    let sampling = Sampling { temp: 0.8, top_k: 40, top_p: 0.95, softcap };
    assert!(backend.open_with(SeatId(0), &prompt, 1, sampling, NO_STOP), "the seat must be admitted");
    let produced = backend.close(SeatId(0)).expect("the seat was open").produced;
    assert_eq!(produced.len(), 1, "a 1-token budget is exactly the prefill token");
    assert_eq!(
        produced, oracle[0],
        "the seat's prefill RNG initialization and first-token sampling must match the batch oracle"
    );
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
#[ignore = "requires INK_MODEL"]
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

    // Different prompts may legitimately produce identical completions, so stream equality across tags is not a
    // failure; cross-talk is caught by the per-tag stream equality above and by `seats_do_not_cross_contaminate`.

    assert!(problems.is_empty(), "concurrent serving failed:\n  {}", problems.join("\n  "));
}