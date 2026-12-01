//! Single-threaded serving driver over the seat layer.
//!
//! `SeatBackend` knows how to open, step and close seats; `SeatDriver` owns the loop around it: a queue of
//! requests, admission into free capacity, one batched step per turn, and an event stream for the caller.
//!
//! Everything here runs on ONE thread. The engine behind the port is `!Sync` (it holds `Cell`/`RefCell`), so no
//! thread is spawned and no `Send`/`Sync` bound is added: the driver is a loop body, not a runtime.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use crate::seats::{Sampling, SeatBackend, SeatEngine, SeatId};

/// One request waiting for a seat.
#[derive(Debug, Clone, PartialEq)]
pub struct SeatRequest {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampling: Sampling,
    pub stop: u32,
    /// Opaque correlation id: echoed on every event for this request, so a caller can route output without
    /// caring which `SeatId` the driver happened to hand out.
    pub tag: u64,
}

/// Why the driver could not seat a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalReason {
    /// The backend already holds as many seats as it can.
    AtCapacity { live: usize, capacity: usize },
    /// There was a free seat, but the engine could not hold this request (pages, arena, admission).
    CannotHold { live: usize },
}

/// What happened during `tick`.
#[derive(Debug, Clone, PartialEq)]
pub enum SeatEvent {
    Admitted { id: SeatId, tag: u64 },
    Token { id: SeatId, tok: u32, tag: u64 },
    Finished { id: SeatId, tag: u64, produced: Vec<u32> },
    Refused { tag: u64, reason: RefusalReason },
}

/// Queue + serving loop over one `SeatBackend`.
pub struct SeatDriver<E: SeatEngine> {
    backend: SeatBackend<E>,
    capacity: usize,
    queue: VecDeque<SeatRequest>,
    events: Vec<SeatEvent>,
    tags: BTreeMap<u32, u64>,
    next_id: u32,
    /// Wall time spent inside the admit loop of `tick`, counted only when an admission was actually attempted.
    prefill: Duration,
    /// Wall time spent inside the one `run_step` call per non-empty `tick` (decode).
    decode: Duration,
    /// Decode seat-seconds: each step's wall time multiplied by the number of seats that actually decoded in it.
    /// The per-seat throughput denominator, so a sequential wave and a concurrent batch score the same rate.
    seat_decode: Duration,
    /// Tokens emitted by this driver so far, across every seat.
    emitted: u64,
}

impl<E: SeatEngine> SeatDriver<E> {
    pub fn new(backend: SeatBackend<E>) -> Self {
        let capacity = backend.capacity;
        Self {
            backend,
            capacity,
            queue: VecDeque::new(),
            events: Vec::new(),
            tags: BTreeMap::new(),
            next_id: 0,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
            seat_decode: Duration::ZERO,
            emitted: 0,
        }
    }

    /// Queues a request. Admission happens on the next `tick`, in queue order.
    pub fn submit(&mut self, req: SeatRequest) -> u64 {
        let tag = req.tag;
        self.queue.push_back(req);
        tag
    }

    /// True when there is no work left: nothing queued and no seat held.
    pub fn is_quiet(&self) -> bool {
        self.queue.is_empty() && self.backend.seats().count() == 0
    }

    /// One serving turn: admit into free seats, one batched step, then emit tokens and retire finished seats.
    pub fn tick(&mut self) -> usize {
        let mut out: Vec<SeatEvent> = Vec::new();

        // 1. Admission, in queue order, one per free seat. A full arena leaves the queue alone (backpressure,
        //    nothing is lost); a request the engine cannot hold is reported and dropped, never retried.
        let mut admitted_this_tick = 0usize;
        let mut attempted = false;
        let admit_start = Instant::now();
        while !self.queue.is_empty() {
            if self.backend.seats().count() >= self.capacity {
                break;
            }
            let req = self.queue.pop_front().expect("the queue is not empty");
            let id = SeatId(self.next_id);
            self.next_id += 1;
            attempted = true;
            if self.backend.open_with(id, &req.prompt, req.max_new, req.sampling, req.stop) {
                self.tags.insert(id.0, req.tag);
                admitted_this_tick += 1;
                out.push(SeatEvent::Admitted { id, tag: req.tag });
            } else {
                let live = self.backend.seats().count();
                let reason = if live >= self.capacity {
                    RefusalReason::AtCapacity { live, capacity: self.capacity }
                } else {
                    RefusalReason::CannotHold { live }
                };
                out.push(SeatEvent::Refused { tag: req.tag, reason });
            }
        }
        // Idle and capacity-blocked ticks attempt nothing and must not accrue prefill time.
        if attempted {
            self.prefill += admit_start.elapsed();
        }

        // 2. Exactly one batched step per tick, over every live seat. A seat admitted above emits its pending
        //    prefill token here without a decode call; its first decode step is due on the NEXT tick.
        let mut live: Vec<SeatId> = self.backend.seats().map(|run| run.id).collect();
        let mut produced = 0usize;
        if !live.is_empty() {
            let step_start = Instant::now();
            let results = self.backend.run_step(&mut live);
            let elapsed = step_start.elapsed();
            self.decode += elapsed;
            // Seats admitted this tick only emitted their prefill token: they contribute no decode seat-time.
            let decoding = live.len() - admitted_this_tick;
            self.seat_decode += elapsed * decoding as u32;
            for (id, tok) in results {
                if let Some(tok) = tok {
                    out.push(SeatEvent::Token { id, tok, tag: self.tag_of(id) });
                    produced += 1;
                    self.emitted += 1;
                }
            }

            // 3. Retire finished seats and hand back each seat's own stream.
            let done: Vec<SeatId> = live.iter().copied().filter(|id| self.backend.run(*id).finished).collect();
            for id in done {
                if let Some(run) = self.backend.close(id) {
                    let tag = self.tags.remove(&id.0).expect("every live seat was admitted by the driver");
                    out.push(SeatEvent::Finished { id, tag, produced: run.produced });
                }
            }
        }

        self.events.extend(out);
        produced
    }

    /// Ticks until nothing is live and nothing is queued (or `max_turns` is spent), then returns the events.
    pub fn run_until_quiet(&mut self, max_turns: usize) -> Vec<SeatEvent> {
        for _ in 0..max_turns {
            if self.is_quiet() {
                break;
            }
            self.tick();
        }
        self.drain_events()
    }

    /// Takes the events produced so far.
    pub fn drain_events(&mut self) -> Vec<SeatEvent> {
        std::mem::take(&mut self.events)
    }

    /// Seats currently held by the backend.
    pub fn live(&self) -> usize {
        self.backend.seats().count()
    }

    pub fn backend(&self) -> &SeatBackend<E> {
        &self.backend
    }

    /// Wall time this driver has spent admitting seats (prefill happens inside `open_with`).
    pub fn prefill_time(&self) -> Duration {
        self.prefill
    }

    /// Wall time this driver has spent inside batched decode steps.
    pub fn decode_time(&self) -> Duration {
        self.decode
    }

    /// Decode seat-seconds: step wall time weighted by the number of seats decoding in each step.
    pub fn seat_decode_time(&self) -> Duration {
        self.seat_decode
    }

    /// Tokens this driver has emitted across every seat.
    pub fn tokens_emitted(&self) -> u64 {
        self.emitted
    }

    fn tag_of(&self, id: SeatId) -> u64 {
        self.tags.get(&id.0).copied().expect("every live seat was admitted by the driver")
    }
}

/// A finished run's totals, split so prefill can be attributed separately from decode.
///
/// Pure arithmetic over the driver's counters: constructing one needs no model, which is what makes the
/// rate maths testable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeatStats {
    pub seats_admitted: usize,
    pub seats_finished: usize,
    pub seats_refused: usize,
    pub tokens: u64,
    pub prefill: Duration,
    pub decode: Duration,
    /// Decode seat-seconds (see `SeatDriver::seat_decode_time`): the per-seat rate denominator.
    pub seat_decode: Duration,
    pub prompt_tokens: usize,
    pub peak_kv_bytes: usize,
}

impl SeatStats {
    /// Decode tokens per second per seat-second. `0.0` (never `inf`/`NaN`) when there is nothing to divide by.
    ///
    /// Dividing by seat-seconds rather than wall time × finished seats scores a sequential wave and a concurrent
    /// batch identically: both spend the same seat-time per token.
    pub fn per_seat_tokens_per_sec(&self) -> f64 {
        let secs = self.seat_decode.as_secs_f64();
        if secs <= 0.0 {
            return 0.0;
        }
        let rate = self.tokens as f64 / secs;
        if rate.is_finite() { rate } else { 0.0 }
    }

    /// Decode tokens per second across all seats. `0.0` (never `inf`/`NaN`) on a zero-duration run.
    pub fn aggregate_tokens_per_sec(&self) -> f64 {
        let secs = self.decode.as_secs_f64();
        if secs <= 0.0 {
            return 0.0;
        }
        let rate = self.tokens as f64 / secs;
        if rate.is_finite() { rate } else { 0.0 }
    }

    /// Prefill (prompt) tokens per second.
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        let secs = self.prefill.as_secs_f64();
        if secs <= 0.0 {
            return 0.0;
        }
        let rate = self.prompt_tokens as f64 / secs;
        if rate.is_finite() { rate } else { 0.0 }
    }

    /// One greppable summary line: prefill and decode reported separately, with their rates.
    pub fn summary_line(&self) -> String {
        format!(
            "seats={} finished={} refused={} prompt_tokens={} new_tokens={} prefill={:.0}ms ({:.0} tok/s) decode={:.0}ms ({:.1} tok/s, {:.1} tok/s/seat) peak_kv={:.1} MiB",
            self.seats_admitted,
            self.seats_finished,
            self.seats_refused,
            self.prompt_tokens,
            self.tokens,
            self.prefill.as_secs_f64() * 1e3,
            self.prefill_tokens_per_sec(),
            self.decode.as_secs_f64() * 1e3,
            self.aggregate_tokens_per_sec(),
            self.per_seat_tokens_per_sec(),
            self.peak_kv_bytes as f64 / 1048576.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seats::{request_growth_fits, request_page_cost, SeatAdmission, NO_STOP};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// What the tests can see of the fake engine from outside the backend (which owns it by value).
    #[derive(Debug, Default)]
    struct Log {
        admit_allows: bool,
        admits: usize,
        steps: usize,
        retires: Vec<SeatId>,
    }

    /// Scripted `SeatEngine`: the token a seat produces is a pure function of its own id and how many steps IT has
    /// taken, never of the live count or its batch position — the contract the real engine is held to, and the
    /// thing that makes a mid-flight admission non-perturbing.
    #[derive(Debug)]
    struct ScriptedEngine {
        vocab: usize,
        log: Rc<RefCell<Log>>,
        taken: BTreeMap<u32, usize>,
        /// Last token fed to each seat: the decode assert checks it against the seat's own emitted stream.
        fed: BTreeMap<u32, u32>,
    }

    impl ScriptedEngine {
        fn new(vocab: usize, log: Rc<RefCell<Log>>) -> Self {
            Self { vocab, log, taken: BTreeMap::new(), fed: BTreeMap::new() }
        }

        /// What seat `id` produces on its `n`-th own step.
        fn scripted(&self, id: SeatId, n: usize) -> u32 {
            ((id.0 as usize * 7 + n) % self.vocab) as u32
        }
    }

    impl SeatEngine for ScriptedEngine {
        fn free_pages(&self) -> (usize, usize, usize) {
            (usize::MAX, usize::MAX, usize::MAX)
        }

        fn request_fits(&self, prompt_len: usize, max_new: usize) -> bool {
            let Some(need) = request_page_cost(prompt_len, max_new, usize::MAX) else { return false };
            request_growth_fits(need, (usize::MAX, usize::MAX), 0, usize::MAX, (1, 1))
        }

        fn kv_bytes(&self) -> usize {
            0
        }

        fn admit(&mut self, id: SeatId, _prompt: &[u32], _max_new: usize, _sampling: Sampling, _seed: u64) -> Option<SeatAdmission> {
            let mut log = self.log.borrow_mut();
            log.admits += 1;
            let allows = log.admit_allows;
            drop(log);
            if !allows {
                return None;
            }
            let first_token = self.scripted(id, 0);
            self.fed.insert(id.0, first_token);
            self.taken.insert(id.0, 0);
            Some(SeatAdmission { cs_slot: 0, first_token })
        }

        fn set_next_token(&mut self, id: SeatId, tok: u32) {
            self.fed.insert(id.0, tok);
        }

        fn step_logits(&mut self, live: &mut [SeatId]) -> Vec<Vec<f32>> {
            self.log.borrow_mut().steps += 1;
            let mut rows = Vec::with_capacity(live.len());
            for id in live.iter().copied() {
                let n = self.taken.get(&id.0).copied().unwrap_or(0);
                let fed = self.fed.get(&id.0).copied().expect("a decoding seat must have been admitted");
                assert_eq!(fed, self.scripted(id, n), "seat {id:?} must be fed the last token it emitted");
                let tok = self.scripted(id, n + 1) as usize;
                let mut row = vec![0.0f32; self.vocab];
                row[tok] = 1.0;
                rows.push(row);
                *self.taken.entry(id.0).or_insert(0) += 1;
            }
            rows
        }

        fn retire(&mut self, id: SeatId) {
            self.log.borrow_mut().retires.push(id);
            self.fed.remove(&id.0);
            self.taken.remove(&id.0);
        }
    }

    const VOCAB: usize = 97;

    /// The stream a seat produces when nothing perturbs it: `n` tokens of the fake's own script.
    fn script(id: u32, n: usize) -> Vec<u32> {
        (0..n).map(|k| ((id as usize * 7 + k) % VOCAB) as u32).collect()
    }

    /// Greedy: top_k 1 makes the scripted argmax the sampled token, so streams are exact.
    fn greedy() -> Sampling {
        Sampling { temp: 0.8, top_k: 1, top_p: 1.0, softcap: 0.0 }
    }

    fn req(prompt: &[u32], max_new: usize, tag: u64) -> SeatRequest {
        SeatRequest { prompt: prompt.to_vec(), max_new, sampling: greedy(), stop: NO_STOP, tag }
    }

    fn tokens_of(events: &[SeatEvent], id: SeatId) -> Vec<u32> {
        events
            .iter()
            .filter_map(|e| match e {
                SeatEvent::Token { id: sid, tok, .. } if *sid == id => Some(*tok),
                _ => None,
            })
            .collect()
    }

    fn driver(capacity: usize) -> (SeatDriver<ScriptedEngine>, Rc<RefCell<Log>>) {
        let log = Rc::new(RefCell::new(Log { admit_allows: true, ..Log::default() }));
        let engine = ScriptedEngine::new(VOCAB, Rc::clone(&log));
        (SeatDriver::new(SeatBackend::new(engine, capacity, 0x5EED)), log)
    }

    #[test]
    fn a_queued_request_is_admitted_on_the_next_tick() {
        let (mut d, log) = driver(2);
        d.submit(req(&[5], 2, 11));
        assert_eq!(d.live(), 0, "submit must not admit on its own");
        assert_eq!(log.borrow().steps, 0, "submit must not touch the engine");

        d.tick();
        assert_eq!(d.live(), 1, "the queued request must be seated by the first tick");
        let first = d.drain_events();
        assert_eq!(
            first.first(),
            Some(&SeatEvent::Admitted { id: SeatId(0), tag: 11 }),
            "admission is reported before any token from that seat"
        );
        assert_eq!(
            tokens_of(&first, SeatId(0)),
            vec![0],
            "the admission tick emits the pending prefill token (script step 0)"
        );
        assert_eq!(log.borrow().steps, 0, "the prefill token must not cost a decode call");

        let rest = d.run_until_quiet(8);
        assert_eq!(tokens_of(&rest, SeatId(0)).len(), 1, "the second token completes the 2-token budget");
        assert_eq!(
            rest.last(),
            Some(&SeatEvent::Finished { id: SeatId(0), tag: 11, produced: script(0, 2) }),
            "the finished event carries the seat's whole produced stream"
        );
    }

    #[test]
    fn a_seat_admitted_mid_flight_does_not_lose_the_running_seat() {
        let (mut d, _log) = driver(2);
        d.submit(req(&[1], 6, 1));
        d.tick();
        d.tick();
        let before = d.drain_events();
        let a_before = tokens_of(&before, SeatId(0));
        assert_eq!(a_before.len(), 2, "two ticks against a live seat must yield two tokens");

        // B arrives while A is mid-generation; it is seated by the next tick.
        d.submit(req(&[2], 6, 2));
        let after = d.run_until_quiet(16);
        let a_after = tokens_of(&after, SeatId(0));
        let mut a_full = a_before.clone();
        a_full.extend(a_after.iter().copied());

        assert_eq!(a_full.len(), 6, "A must finish its 6-token budget");
        assert!(
            a_full.starts_with(&a_before[..]),
            "A's full stream must start with the tokens recorded before B's admission"
        );

        // Oracle: the same request, alone on its own driver, must produce the same stream.
        let (mut solo, _log) = driver(1);
        solo.submit(req(&[1], 6, 1));
        let solo_stream = tokens_of(&solo.run_until_quiet(16), SeatId(0));
        assert_eq!(a_full, solo_stream, "B joining mid-flight must not perturb A's stream by even one token");
        assert_eq!(tokens_of(&after, SeatId(1)).len(), 6, "B must get its own full budget");
    }

    #[test]
    fn one_tick_calls_the_engine_exactly_once_however_many_seats_are_live() {
        let (mut d, log) = driver(3);
        for tag in 0..3 {
            d.submit(req(&[1], 4, tag));
        }
        let produced = d.tick();
        assert_eq!(d.live(), 3, "three seats and three free slots admits all three");
        assert_eq!(produced, 3, "the admission tick emits three prefill tokens");
        assert_eq!(log.borrow().steps, 0, "prefill tokens must not cost a decode call");

        let produced = d.tick();
        assert_eq!(produced, 3, "each of three live seats emits one decode token");
        assert_eq!(log.borrow().steps, 1, "one tick = one batched step, whatever the live count");
    }

    #[test]
    fn a_finished_seat_is_retired_and_frees_its_capacity() {
        let (mut d, log) = driver(1);
        d.submit(req(&[1], 2, 1));
        d.submit(req(&[2], 2, 2));
        assert_eq!(d.live(), 0);

        let events = d.run_until_quiet(16);

        assert!(
            !events.iter().any(|e| matches!(e, SeatEvent::Refused { .. })),
            "a held request must queue behind a live seat, not be refused: {events:?}"
        );
        assert!(events.contains(&SeatEvent::Admitted { id: SeatId(0), tag: 1 }));
        let finished: Vec<&SeatEvent> =
            events.iter().filter(|e| matches!(e, SeatEvent::Finished { tag: 1, .. })).collect();
        assert_eq!(finished.len(), 1, "seat A finishes after its 2-token budget: {events:?}");
        match finished[0] {
            SeatEvent::Finished { produced, .. } => assert_eq!(produced.len(), 2),
            other => panic!("expected Finished, got {other:?}"),
        }
        assert!(
            events.contains(&SeatEvent::Admitted { id: SeatId(1), tag: 2 }),
            "the capacity A freed must seat the queued B: {events:?}"
        );
        assert!(log.borrow().retires.contains(&SeatId(0)), "a finished seat must be retired on the engine");
        assert_eq!(d.live(), 0, "everything must drain");
    }

    #[test]
    fn a_request_is_refused_with_a_reason_when_the_backend_cannot_hold_it() {
        let (mut d, log) = driver(2);
        // The engine refuses every admission, even though the arena has free seats.
        log.borrow_mut().admit_allows = false;
        d.submit(req(&[1], 2, 7));

        d.tick();
        let events = d.drain_events();
        assert_eq!(
            events,
            vec![SeatEvent::Refused { tag: 7, reason: RefusalReason::CannotHold { live: 0 } }],
            "an engine refusal with a free seat is CannotHold"
        );
        assert_eq!(d.live(), 0, "a refused seat must not be left behind");
        assert_eq!(log.borrow().steps, 0, "no seat, no engine step");

        // No retry: the request was dropped, not re-queued.
        d.tick();
        assert!(d.drain_events().is_empty(), "a refused request must not be retried on the next tick");
        assert_eq!(log.borrow().admits, 1, "the refused request must be attempted exactly once");
        assert_eq!(log.borrow().steps, 0, "an empty queue and no live seats must not reach the engine");
    }

    #[test]
    fn an_idle_tick_does_not_touch_the_engine() {
        let (mut d, log) = driver(2);
        assert_eq!(d.tick(), 0);
        assert_eq!(log.borrow().steps, 0, "an idle tick must not call the engine");
        assert!(d.drain_events().is_empty());
    }

    #[test]
    fn the_first_token_event_equals_the_finished_streams_head() {
        let (mut d, _log) = driver(2);
        d.submit(req(&[1], 3, 1));
        let events = d.run_until_quiet(16);
        let toks = tokens_of(&events, SeatId(0));
        let produced = match events.iter().find(|e| matches!(e, SeatEvent::Finished { id: SeatId(0), .. })) {
            Some(SeatEvent::Finished { produced, .. }) => produced.clone(),
            other => panic!("expected a Finished event for seat 0, got {other:?}"),
        };
        assert_eq!(toks, produced, "token events must carry exactly the finished stream");
        assert_eq!(produced, script(0, 3));
        assert_eq!(toks.first(), produced.first(), "the first token event is the stream's head");
    }

    #[test]
    fn a_zero_budget_request_completes_without_a_decode_call() {
        let (mut d, log) = driver(2);
        d.submit(req(&[1], 0, 5));
        let events = d.run_until_quiet(8);
        assert_eq!(log.borrow().steps, 0, "a zero-budget request must never reach a decode step");
        assert!(events.contains(&SeatEvent::Admitted { id: SeatId(0), tag: 5 }));
        assert!(
            events.contains(&SeatEvent::Finished { id: SeatId(0), tag: 5, produced: vec![] }),
            "a zero-budget request retires with an empty stream: {events:?}"
        );
        assert_eq!(tokens_of(&events, SeatId(0)).len(), 0);
        assert!(d.is_quiet());
    }

    #[test]
    fn a_one_token_request_retires_on_its_admission_tick() {
        let (mut d, log) = driver(2);
        d.submit(req(&[1], 1, 9));
        let produced = d.tick();
        assert_eq!(produced, 1, "the prefill token is the whole 1-token stream");
        assert_eq!(log.borrow().steps, 0, "a 1-token request must not cost a decode call");
        assert!(d.is_quiet(), "the seat retired in the same tick it was admitted");
        let events = d.drain_events();
        assert_eq!(tokens_of(&events, SeatId(0)), vec![0]);
        assert!(events.contains(&SeatEvent::Finished { id: SeatId(0), tag: 9, produced: vec![0] }));
    }

    #[test]
    fn is_quiet_tracks_queue_and_live_seats() {
        let (mut d, _log) = driver(1);
        assert!(d.is_quiet(), "a fresh driver has no work");
        d.submit(req(&[1], 2, 1));
        assert!(!d.is_quiet(), "a queued request is work remaining");
        d.tick();
        assert!(!d.is_quiet(), "a live seat is work remaining");
        d.run_until_quiet(8);
        assert!(d.is_quiet(), "a drained run is quiet");
    }

    #[test]
    fn stats_report_zero_rates_without_dividing_by_zero() {
        let empty = SeatStats::default();
        assert_eq!(empty.aggregate_tokens_per_sec(), 0.0, "no decode time and no tokens must be 0 tok/s");
        assert_eq!(empty.per_seat_tokens_per_sec(), 0.0, "no seat-time must be 0 tok/s/seat");
        let line = empty.summary_line();
        assert!(!line.contains("inf"), "a zero run must not print an infinite rate: {line}");
        assert!(!line.contains("NaN"), "a zero run must not print a NaN rate: {line}");
    }

    #[test]
    fn stats_compute_rates_from_elapsed_and_counts() {
        let s = SeatStats {
            seats_admitted: 4,
            seats_finished: 4,
            tokens: 48,
            decode: Duration::from_millis(600),
            seat_decode: Duration::from_millis(2400),
            ..SeatStats::default()
        };
        assert!((s.aggregate_tokens_per_sec() - 80.0).abs() < 0.01, "48 tok / 0.6 s = 80 tok/s, got {}", s.aggregate_tokens_per_sec());
        assert!((s.per_seat_tokens_per_sec() - 20.0).abs() < 0.01, "48 tok / 2.4 seat-s = 20 tok/s/seat, got {}", s.per_seat_tokens_per_sec());

        // The summary line is the greppable contract: pin its exact shape.
        let full = SeatStats {
            seats_admitted: 4,
            seats_finished: 4,
            seats_refused: 0,
            tokens: 48,
            prefill: Duration::from_millis(1200),
            decode: Duration::from_millis(567),
            seat_decode: Duration::from_millis(4 * 567),
            prompt_tokens: 4800,
            peak_kv_bytes: 812 * 1048576,
        };
        assert_eq!(
            full.summary_line(),
            "seats=4 finished=4 refused=0 prompt_tokens=4800 new_tokens=48 prefill=1200ms (4000 tok/s) decode=567ms (84.7 tok/s, 21.2 tok/s/seat) peak_kv=812.0 MiB"
        );
    }

    #[test]
    fn per_seat_rate_uses_seat_seconds_not_finished_seats() {
        // Concurrent: four seats decode together for 0.5 s wall -> 2 seat-seconds, 20 tokens.
        let concurrent = SeatStats {
            seats_admitted: 4,
            seats_finished: 4,
            tokens: 20,
            decode: Duration::from_millis(500),
            seat_decode: Duration::from_secs(2),
            ..SeatStats::default()
        };
        // Sequential: two seats one after another, 1 s wall each -> the same 2 seat-seconds, 20 tokens.
        let sequential = SeatStats {
            seats_admitted: 2,
            seats_finished: 2,
            tokens: 20,
            decode: Duration::from_secs(2),
            seat_decode: Duration::from_secs(2),
            ..SeatStats::default()
        };
        assert!(
            (concurrent.per_seat_tokens_per_sec() - 10.0).abs() < 1e-9,
            "20 tok / 2 seat-s = 10 tok/s/seat, got {}",
            concurrent.per_seat_tokens_per_sec()
        );
        assert!(
            (sequential.per_seat_tokens_per_sec() - 10.0).abs() < 1e-9,
            "a sequential wave must score the same per-seat rate as a concurrent batch, got {}",
            sequential.per_seat_tokens_per_sec()
        );
    }

    #[test]
    fn a_run_accumulates_prefill_and_decode_time_separately() {
        let max_new = 3;
        let (mut d, _log) = driver(2);
        d.submit(req(&[1], max_new, 1));
        d.submit(req(&[2], max_new, 2));
        d.run_until_quiet(16);

        // The fake's admit path allocates per-seat state and runs real function calls, so both buckets spend
        // time; the assertions that matter are the token count and that the buckets are separate.
        assert_eq!(d.tokens_emitted(), (2 * max_new) as u64, "two seats must emit their whole budgets");
        assert!(d.decode_time() > Duration::ZERO, "decode must accumulate the run_step time");
        assert!(d.prefill_time() > Duration::ZERO, "prefill must accumulate the admit-loop time");
        assert!(d.seat_decode_time() > Duration::ZERO, "seat-time must accumulate the decoding seats' share");
        assert!(
            d.live() == 0,
            "the run must drain so the recorded totals are the whole run: {} live",
            d.live()
        );
    }
}