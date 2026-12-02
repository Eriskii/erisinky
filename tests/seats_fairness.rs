//! Does a newcomer's prefill stall the seats that are already decoding?
//!
//! The driver runs one `step` per tick, and a tick that admits a seat also advances that seat's prefill before the
//! step. The arrival therefore costs every live seat whatever prefill the tick pays: one whole prompt before windowing,
//! one window after it. This test measures the ticks around an arrival and reports them next to the steady state.
//!
//! It deliberately asserts nothing about the wall clock: timings are printed, and the structural claims are what the
//! test checks — the arrival is admitted, it is spread over several ticks rather than swallowed in one, and every
//! running seat keeps emitting throughout.
//!
//! These tests need the GGUF weights, so they are opt-in: `#[ignore = "requires INK_MODEL"]` keeps them out of a
//! normal `cargo test`, and the `INK_MODEL` path guard still skips (instead of failing) when the variable is unset.
//! Run them SERIALLY (each `Engine::load` maps 16 GiB):
//!
//! ```text
//! INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf cargo test --release --test seats_fairness -- --ignored --test-threads=1 --nocapture
//! ```

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use inkling::batch::BatchEngine;
use inkling::engine::Engine;
use inkling::seat_driver::{SeatDriver, SeatEvent, SeatRequest};
use inkling::seat_driver::DEFAULT_PREFILL_WINDOW;
use inkling::seats::{RealSeatEngine, Sampling, SeatBackend, NO_STOP};
use inkling::tokenizer::Tokenizer;

const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
const SEED: u64 = 0x5EED_5EED;
const CTX: usize = 4096;
/// A 1000-token prompt needs eight 128-token windows; this is generous headroom, not an expectation.
const MAX_ARRIVAL_TICKS: usize = 64;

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
            const MSG: &[u8] = b"skipped: set INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf\n";
            unsafe { libc::write(2, MSG.as_ptr() as *const libc::c_void, MSG.len()) };
            None
        }
    }
}

fn new_engine<'a>(eng: &'a Engine, max_batch: usize, init_swa: usize, init_full: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, init_swa, init_full, false, max_mem)
        .unwrap_or_else(|e| panic!("BatchEngine::try_new: {e}"))
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    if v.is_empty() {
        return Duration::ZERO;
    }
    v[v.len() / 2]
}


/// Ticks once and files any emitted token under its tag.
fn drain<E: inkling::seats::SeatEngine>(
    driver: &mut SeatDriver<E>,
    emitted: &mut BTreeMap<u64, Vec<u32>>,
) -> Vec<SeatEvent> {
    let events = driver.drain_events();
    for ev in &events {
        if let SeatEvent::Token { tag, tok, .. } = ev {
            emitted.entry(*tag).or_default().push(*tok);
        }
    }
    events
}

#[test]
#[ignore = "requires INK_MODEL"]
fn an_arrival_costs_the_live_seats_its_prefill() {
    let Some(path) = skip_line() else { return };

    const CAPACITY: usize = 4;
    const RUNNING: u64 = 3;
    const WARMUP_TICKS: usize = 6;
    const STEADY_TICKS: usize = 6;
    const TICKS_AFTER: usize = 4;
    // High enough that no running seat finishes and hands back its slot before the arrival is admitted.
    const MAX_NEW: usize = 100;

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);

    let short = [
        "The capital of France in one word is",
        "Roses are red and violets are blue",
        "In a distant galaxy a small probe drifted",
    ];
    let body = "The survey vessel logged the shoal, the bearing, and the tide on every watch, because the chart \
                disagreed with the sounder and the captain trusted neither without the other. ";
    let mut long_text = String::new();
    while tk.encode(&long_text, true).len() < 1000 {
        long_text.push_str(body);
    }

    // Initial pools must cover three seeds plus their reserve or `admit` refuses with `CannotHold`.
    let batch = new_engine(&eng, CAPACITY, 64, 64);
    let backend = SeatBackend::new(RealSeatEngine::new(batch), CAPACITY, SEED);
    let mut driver = SeatDriver::new(backend);

    let mut emitted: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for (i, text) in short.iter().enumerate() {
        let tag = i as u64;
        let prompt = tk.encode(text, true);
        driver.submit(SeatRequest { prompt, max_new: MAX_NEW, sampling: GREEDY, stop: NO_STOP, tag });
        emitted.insert(tag, Vec::new());
    }
    let arrival_tag = RUNNING;
    let long_prompt = tk.encode(&long_text, true);
    let long_len = long_prompt.len();
    assert!(long_len > 900, "the arrival should be a realistic long prompt, got {long_len} tokens");

    // Warm up: the first ticks pay for the first admissions and give the pool its pages.
    for _ in 0..WARMUP_TICKS {
        driver.tick();
        drain(&mut driver, &mut emitted);
    }
    assert_eq!(driver.live(), RUNNING as usize, "the seeds must all be live before the arrival is measured");

    let mut steady = Vec::new();
    for _ in 0..STEADY_TICKS {
        let t0 = Instant::now();
        driver.tick();
        steady.push(t0.elapsed());
        drain(&mut driver, &mut emitted);
    }
    let steady_median = median(steady.clone());

    let before: Vec<usize> = (0..RUNNING).map(|t| emitted[&t].len()).collect();

    // The arrival: submit, then tick once. That tick admits the seat and pays its prefill.
    driver.submit(SeatRequest {
        prompt: long_prompt,
        max_new: 8,
        sampling: GREEDY,
        stop: NO_STOP,
        tag: arrival_tag,
    });
    // Windowing means an arrival is no longer free after one tick: the prompt is filled over several, and the seat
    // becomes live on the tick that finishes it. Tick until it is admitted, timing each tick.
    let mut prefill_ticks = Vec::new();
    let mut admitted_on = None;
    for _ in 0..MAX_ARRIVAL_TICKS {
        let t0 = Instant::now();
        driver.tick();
        prefill_ticks.push(t0.elapsed());
        let events = drain(&mut driver, &mut emitted);
        if events
            .iter()
            .any(|ev| matches!(ev, SeatEvent::Admitted { tag, .. } if *tag == arrival_tag))
        {
            admitted_on = Some(prefill_ticks.len());
            break;
        }
    }
    let admitted = admitted_on.is_some();
    let arrival_ticks = prefill_ticks.len();
    let arrival_tick = prefill_ticks.iter().copied().max().unwrap_or_default();
    let prefill_total: Duration = prefill_ticks.iter().sum();

    // Everyone keeps running afterwards.
    let mut after_steady = Vec::new();
    for _ in 0..TICKS_AFTER {
        let t0 = Instant::now();
        driver.tick();
        after_steady.push(t0.elapsed());
        drain(&mut driver, &mut emitted);
    }
    let after_median = median(after_steady.clone());

    // Every running seat must have kept decoding while the arrival was prefilling: windowing bounds the stall, it
    // does not suspend the live seats.
    let advanced = (0..RUNNING).all(|t| emitted[&t].len() > before[t as usize]);
    let ratio = arrival_tick.as_secs_f64() / steady_median.as_secs_f64().max(1e-9);

    println!(
        "fairness: running_seats={RUNNING} arrival_prompt_tokens={long_len} \
         steady_median={:.1}ms arrival_ticks={arrival_ticks} worst_arrival_tick={:.1}ms prefill_total={:.1}ms \
         worst_over_steady={:.1}x after_median={:.1}ms admitted_on={admitted_on:?} \
         live_tokens_before={before:?} live_tokens_after={:?}",
        steady_median.as_secs_f64() * 1e3,
        arrival_tick.as_secs_f64() * 1e3,
        prefill_total.as_secs_f64() * 1e3,
        ratio,
        after_median.as_secs_f64() * 1e3,
        (0..RUNNING).map(|t| emitted[&t].len()).collect::<Vec<_>>(),
    );

    assert!(admitted, "the arrival was never admitted within {MAX_ARRIVAL_TICKS} ticks; the measurement describes nothing");
    // The point of windowing: the prefill is spread over several ticks, so no single tick carries the whole prompt.
    let windows = long_len.div_ceil(DEFAULT_PREFILL_WINDOW);
    assert!(
        arrival_ticks >= 2 && arrival_ticks <= windows + 2,
        "a {long_len}-token prompt should be prefilled over about {windows} ticks at a {DEFAULT_PREFILL_WINDOW}-token window, took {arrival_ticks}"
    );
    assert!(
        advanced,
        "the running seats stopped emitting after the arrival: before={before:?} after={:?}",
        (0..RUNNING).map(|t| emitted[&t].len()).collect::<Vec<_>>()
    );
}

/// Windowing trades one number for another: a smaller window makes each tick cheaper for the live seats but takes more
/// ticks (and wastes more dispatch overhead), a larger one does the reverse. This profiles the trade so the default is
/// a measured choice rather than a guess. Assertions stay structural; the table is the deliverable.
#[test]
#[ignore = "requires INK_MODEL"]
fn the_prefill_window_trades_tick_latency_against_total_cost() {
    let Some(path) = skip_line() else { return };

    const CAPACITY: usize = 4;
    const SEEDS: u64 = 3;
    const MAX_NEW: usize = 100;

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);
    let short = [
        "The capital of France in one word is",
        "Roses are red and violets are blue",
        "In a distant galaxy a small probe drifted",
    ];
    let body = "The survey vessel logged the shoal, the bearing, and the tide on every watch, because the chart \
                disagreed with the sounder and the captain trusted neither without the other. ";
    let mut long_text = String::new();
    while tk.encode(&long_text, true).len() < 1000 {
        long_text.push_str(body);
    }
    let long_prompt = tk.encode(&long_text, true);

    println!("window | ticks | worst_tick | prefill_total | per_token");
    for window in [64usize, 128, 256] {
        let batch = new_engine(&eng, CAPACITY, 64, 64);
        let backend = SeatBackend::new(RealSeatEngine::new(batch), CAPACITY, SEED);
        let mut driver = SeatDriver::new(backend).with_prefill_window(window);
        let mut emitted: BTreeMap<u64, Vec<u32>> = BTreeMap::new();

        for (i, text) in short.iter().enumerate() {
            driver.submit(SeatRequest {
                prompt: tk.encode(text, true),
                max_new: MAX_NEW,
                sampling: GREEDY,
                stop: NO_STOP,
                tag: i as u64,
            });
        }
        for _ in 0..6 {
            driver.tick();
            drain(&mut driver, &mut emitted);
        }

        driver.submit(SeatRequest {
            prompt: long_prompt.clone(),
            max_new: 8,
            sampling: GREEDY,
            stop: NO_STOP,
            tag: SEEDS,
        });
        let mut ticks = Vec::new();
        let mut admitted = false;
        for _ in 0..MAX_ARRIVAL_TICKS {
            let t0 = Instant::now();
            driver.tick();
            ticks.push(t0.elapsed());
            if drain(&mut driver, &mut emitted)
                .iter()
                .any(|ev| matches!(ev, SeatEvent::Admitted { tag, .. } if *tag == SEEDS))
            {
                admitted = true;
                break;
            }
        }

        let worst = ticks.iter().copied().max().unwrap_or_default();
        let total: Duration = ticks.iter().sum();
        let per_token = total.as_secs_f64() * 1e3 / long_prompt.len() as f64;
        println!(
            "{window:>6} | {:>5} | {:>10.1}ms | {:>13.1}ms | {per_token:.2} ms/tok",
            ticks.len(),
            worst.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e3
        );
        assert!(admitted, "a {window}-token window never admitted the arrival");
    }
}
