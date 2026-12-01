//! Seats admission layer (skeleton).
//!
//! A seat is one request that may occupy the batch engine for a step. `Backend` is the step-boundary abstraction and
//! `Seats` owns the admission bookkeeping; `RealSeatEngine` wires the same contract to the batched Metal engine.

use std::collections::BTreeMap;

use crate::batch::{BatchEngine, PagedKvPool, SeqSlot, KV_BLK, SWA_RING_BLKS};

/// Handle for one admitted seat. Plain data: the backing engine decides what it means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeatId(pub u32);

/// Step boundary of the backing engine: hand it the seats that are live, get back their step results.
pub trait Backend {
    /// Reserve whatever the backing engine needs to hold this seat. `false` = it cannot.
    fn reserve(&mut self, id: SeatId) -> bool;
    fn step(&mut self, live: &mut [SeatId]) -> Vec<u32>;
    /// Give back whatever `reserve` took.
    fn release(&mut self, id: SeatId);
}

/// Seats this box serves before per-seat latency stops being worth the aggregate win.
///
/// Measured on an Apple M4 Pro with Inkling-2-Mini Q4_K_M (independent streams, greedy, 23-token prompts):
/// B=1 16.3 tok/s at 62.4 ms/step, B=4 48.6 tok/s at 83.7 ms/step — 4x the work for 1.34x the step time,
/// with KV at 18 MiB per seat. Memory is not the bound; sampling correctness is.
pub const DEFAULT_CAPACITY: usize = 4;

/// Seat arena over a backing engine.
pub struct Seats<B: Backend> {
    backing: B,
    live: Vec<SeatId>,
    capacity: usize,
    next_id: u32,
    pending_cancel: Vec<SeatId>,
}

impl<B: Backend> Seats<B> {
    pub fn new(backing: B, capacity: usize) -> Self {
        Self {
            backing,
            live: Vec::with_capacity(capacity),
            capacity,
            next_id: 0,
            pending_cancel: Vec::new(),
        }
    }

    pub fn with_default_capacity(backing: B) -> Self {
        Self::new(backing, DEFAULT_CAPACITY)
    }

    /// Hands out the next seat, refusing once `live` seats already occupy the arena.
    ///
    /// On refusal the live set is left untouched: no seat is leaked.
    pub fn admit(&mut self) -> Result<SeatId, Refusal> {
        if self.live.len() >= self.capacity {
            return Err(Refusal::AtCapacity { live: self.live.len(), capacity: self.capacity });
        }
        let id = SeatId(self.next_id);
        if !self.backing.reserve(id) {
            return Err(Refusal::BackendExhausted { live: self.live.len() });
        }
        self.next_id += 1;
        self.live.push(id);
        Ok(id)
    }

    pub fn release(&mut self, id: SeatId) {
        if let Some(i) = self.live.iter().position(|s| *s == id) {
            self.live.remove(i);
            self.backing.release(id);
        }
    }

    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// Asks for `id` to stop occupying the arena, even while a step may be in flight.
    ///
    /// The seat is matched against the live set; a seat that is not live is left alone. The seat stays live until the
    /// next step boundary, so the backing engine never sees its pages freed under an in-flight command buffer.
    pub fn cancel(&mut self, id: SeatId) {
        if self.live.contains(&id) && !self.pending_cancel.contains(&id) {
            self.pending_cancel.push(id);
        }
    }

    /// Runs one engine step over the live seats and returns the step results.
    pub fn step(&mut self) -> Vec<u32> {
        let results = self.backing.step(&mut self.live);
        let pending = std::mem::take(&mut self.pending_cancel);
        for id in pending {
            self.release(id);
        }
        results
    }
}

// --------------------------------------------------------------------------------------- seat backend

/// What the seat layer needs from the batched engine.
///
/// Implemented for `BatchEngine` in a later step: the seat logic must never name a Metal type, so everything it
/// can touch is behind this narrow port. The engine is `!Sync`/`!Send`, so the port object is held by value and
/// every call stays on the driver thread.
pub trait SeatEngine {
    /// (free SWA pages, free full pages, KV budget bytes remaining)
    fn free_pages(&self) -> (usize, usize, usize);
    /// Pages one seat will consume for `max_new` new tokens plus its SWA ring, as (SWA, full).
    fn seat_page_cost(&self, max_new: usize) -> (usize, usize);
    /// True only when this prompt can actually be prefilled: strictly shorter than the engine's context, with the
    /// seat's own KV pages for it already free (or growable inside the KV budget).
    ///
    /// `open_with` asks this BEFORE `admit`, so `BatchEngine::prefill_packed`'s context assertion is unreachable
    /// through the seat layer. The prompt's own pages are checked here; the decode tail's pages for `max_new` are
    /// gated separately by `seat_page_cost(max_new)` in `open_with`, which runs against the same page snapshot.
    fn prompt_fits(&self, prompt_len: usize) -> bool;
    /// Bytes the KV pool currently commits (`PagedKvPool::bytes`): a zero-growth pool reports a constant, a pool
    /// that had to page in more storage reports its new size. Lets a test watch growth and prove a release returns
    /// the pages it took.
    fn kv_bytes(&self) -> usize;
    /// Admit one seat as an independent sequence. `None` = the engine cannot hold it.
    fn admit(&mut self, id: SeatId, prompt: &[u32], max_new: usize, seed: u64) -> Option<u32>;
    /// One decode step over the live seats, in `live` order; returns logits per seat in the same order.
    fn step_logits(&mut self, live: &mut [SeatId]) -> Vec<Vec<f32>>;
    /// Return a seat's CS slot and KV pages.
    fn retire(&mut self, id: SeatId);
}

/// Real seat engine over the batched Metal engine.
///
/// `BatchEngine` is stateless with respect to admission: the caller owns the `SeqSlot`s and hands them back for every
/// step. This wrapper keeps them keyed by `SeatId`, moves the live ones into one contiguous slice for
/// `BatchEngine::step_logits`, and moves them back afterwards. The engine is `!Sync`/`!Send`, so the map and every
/// call to the batch engine stay on the driver thread.
pub struct RealSeatEngine<'a> {
    batch: BatchEngine<'a>,
    slots: BTreeMap<u32, SeqSlot>,
    /// Last token each seat fed into a decode step (the prefill prediction for a freshly admitted seat).
    last: BTreeMap<u32, u32>,
}

impl<'a> RealSeatEngine<'a> {
    pub fn new(batch: BatchEngine<'a>) -> Self {
        Self { batch, slots: BTreeMap::new(), last: BTreeMap::new() }
    }

    pub fn batch(&self) -> &BatchEngine<'a> {
        &self.batch
    }

    /// Last token this seat fed into the batch engine, if it is admitted.
    pub fn last_token(&self, id: SeatId) -> Option<u32> {
        self.last.get(&id.0).copied()
    }

    /// Bytes a page of each kind costs in this engine's KV pool.
    fn page_bytes(&self) -> (usize, usize) {
        let kvb = self.batch.eng.kvb;
        (PagedKvPool::swa_page_bytes(kvb), PagedKvPool::full_page_bytes(kvb))
    }
}

impl<'a> SeatEngine for RealSeatEngine<'a> {
    fn free_pages(&self) -> (usize, usize, usize) {
        (
            self.batch.pool.free_swa_pages(),
            self.batch.pool.free_full_pages(),
            self.batch.kv_budget(),
        )
    }

    fn seat_page_cost(&self, max_new: usize) -> (usize, usize) {
        let full = max_new.div_ceil(KV_BLK);
        (full.min(SWA_RING_BLKS), full)
    }

    fn prompt_fits(&self, prompt_len: usize) -> bool {
        // Strictly less than the engine's context: `prefill_packed` asserts exactly this for every prompt.
        if prompt_len == 0 || prompt_len >= self.batch.max_ctx {
            return false;
        }
        let need_full = prompt_len.div_ceil(KV_BLK);
        let need_swa = need_full.min(SWA_RING_BLKS);
        let (free_swa, free_full, budget) = self.free_pages();
        let (swa_page, full_page) = self.page_bytes();
        let grow_bytes = need_swa.saturating_sub(free_swa) * swa_page
            + need_full.saturating_sub(free_full) * full_page;
        grow_bytes <= budget.saturating_sub(self.batch.pool.bytes())
    }

    fn kv_bytes(&self) -> usize {
        self.batch.pool.bytes()
    }

    /// Returns the CS slot handed to this seat.
    ///
    /// `BatchEngine::prefill_packed` asserts the context bound and panics when its pages do not fit, so the seat
    /// layer must have gated it first (`open_with` asks `prompt_fits`). This repeat check is defensive: a seat that
    /// cannot be paged in here is refused instead of panicking.
    fn admit(&mut self, id: SeatId, prompt: &[u32], max_new: usize, _seed: u64) -> Option<u32> {
        if self.slots.contains_key(&id.0) || !self.prompt_fits(prompt.len()) {
            return None;
        }
        // One CS slot per live sequence, and the pool cannot hold more sequences than max_batch.
        if self.slots.len() >= self.batch.max_batch {
            return None;
        }
        let (mut slots, _, _) = self.batch.prefill_packed(&[(id.0 as usize, prompt, max_new)], None);
        let slot = slots.pop()?;
        let cs_slot = slot.cs_slot;
        self.last.insert(id.0, slot.next_tok);
        self.slots.insert(id.0, slot);
        Some(cs_slot)
    }

    fn step_logits(&mut self, live: &mut [SeatId]) -> Vec<Vec<f32>> {
        let mut positions = Vec::with_capacity(live.len());
        let mut seqs = Vec::with_capacity(live.len());
        for (i, id) in live.iter().enumerate() {
            if let Some(slot) = self.slots.remove(&id.0) {
                positions.push(i);
                seqs.push(slot);
            }
        }
        let mut rows = vec![Vec::new(); live.len()];
        if seqs.is_empty() {
            return rows;
        }
        for slot in seqs.iter() {
            self.last.insert(slot.id as u32, slot.next_tok);
        }
        let logits = self.batch.step_logits(&mut seqs);
        for ((&pos, slot), row) in positions.iter().zip(seqs).zip(logits) {
            self.slots.insert(slot.id as u32, slot);
            rows[pos] = row;
        }
        rows
    }

    /// Frees the seat's KV pages and CS slot exactly once; a second retire is a no-op.
    fn retire(&mut self, id: SeatId) {
        if let Some(mut slot) = self.slots.remove(&id.0) {
            slot.free_pages(&mut self.batch.pool);
            self.batch.free_cs(slot.cs_slot);
        }
        self.last.remove(&id.0);
    }
}

/// Sampling parameters owned by the seat layer, one `Sampler` per seat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub softcap: f32,
}

/// No token ends a seat's run early: it samples until its token budget is spent.
pub const NO_STOP: u32 = u32::MAX;

pub const DEFAULT_SAMPLING: Sampling = Sampling { temp: 0.8, top_k: 40, top_p: 0.95, softcap: 0.0 };

/// Per-seat sampling seed: a pure function of the backend seed and the seat's own id.
///
/// It must never take the live count or the seat's batch position as an input: the batch changes from step to step
/// (a co-tenant arrives or retires), and a seed that moved with it would silently change a seat's token stream
/// mid-generation.
fn seat_seed(backend_seed: u64, id: SeatId) -> u64 {
    let mut z = backend_seed.wrapping_add((id.0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One seat's live state: what it has produced, whether it is done, and how it samples.
pub struct SeatRun {
    pub id: SeatId,
    pub max_new: usize,
    pub produced: Vec<u32>,
    pub finished: bool,
    pub stop: u32,
    /// This seat's own sampling stream. Created once, at admission, and advanced only by this seat's draws:
    /// it is never rebuilt from the batch, so co-tenants cannot perturb it.
    sampler: crate::sampler::Sampler,
    cs_slot: u32,
}

impl SeatRun {
    /// The engine's CS slot, as handed back by `SeatEngine::admit`.
    pub fn cs_slot(&self) -> u32 {
        self.cs_slot
    }
}

/// Seat arena with real per-seat state over a `SeatEngine`.
///
/// The engine does the batching; this layer owns admission, per-seat sampling streams, budgets and stop tokens.
/// Sampling happens HERE, from `step_logits`, never in the engine's batched sampler: the engine's `step_tokens`
/// seeds each element from its batch position, so a co-tenant joining would perturb another seat's stream.
pub struct SeatBackend<E: SeatEngine> {
    engine: E,
    seats: std::collections::BTreeMap<usize, SeatRun>,
    /// Read-only to the crate: the driver needs the arena's ceiling to report refusals truthfully.
    pub(crate) capacity: usize,
    seed: u64,
}

impl<E: SeatEngine> SeatBackend<E> {
    pub fn new(engine: E, capacity: usize, seed: u64) -> Self {
        Self { engine, seats: std::collections::BTreeMap::new(), capacity, seed }
    }

    /// Admits a seat with the default sampling and no stop token.
    pub fn open(&mut self, id: SeatId, prompt: &[u32], max_new: usize) -> bool {
        self.open_with(id, prompt, max_new, DEFAULT_SAMPLING, NO_STOP)
    }

    /// Admits a seat, or returns `false` leaving nothing behind and retiring nothing.
    ///
    /// Refusals are checked cheapest first: the arena's own capacity, then the KV pages the seat would need, and
    /// only then the engine, so a seat refused for pages is never handed to `admit`.
    pub fn open_with(&mut self, id: SeatId, prompt: &[u32], max_new: usize, sampling: Sampling, stop: u32) -> bool {
        if self.seats.len() >= self.capacity || self.seats.contains_key(&(id.0 as usize)) {
            return false;
        }
        // A prompt the engine cannot prefill is refused here, never handed to `admit`: an over-long prompt must
        // come back as `false`, not panic inside `prefill_packed`'s context assertion.
        if !self.engine.prompt_fits(prompt.len()) {
            return false;
        }
        let (need_swa, need_full) = self.engine.seat_page_cost(max_new);
        let (free_swa, free_full, _budget_bytes) = self.engine.free_pages();
        if need_swa > free_swa || need_full > free_full {
            return false;
        }
        let seed = seat_seed(self.seed, id);
        let Some(cs_slot) = self.engine.admit(id, prompt, max_new, seed) else {
            return false;
        };
        let sampler = crate::sampler::Sampler::new(sampling.temp, sampling.top_k, sampling.top_p, sampling.softcap, seed);
        self.seats.insert(
            id.0 as usize,
            SeatRun {
                id,
                max_new,
                produced: Vec::with_capacity(max_new.min(64)),
                finished: false,
                stop,
                sampler,
                cs_slot,
            },
        );
        true
    }

    /// Bytes the engine's KV pool currently commits (see `SeatEngine::kv_bytes`): the memory evidence a test reads.
    pub fn kv_bytes(&self) -> usize {
        self.engine.kv_bytes()
    }

    pub fn run(&self, id: SeatId) -> &SeatRun {
        self.seats.get(&(id.0 as usize)).unwrap_or_else(|| panic!("seat {:?} is not open", id))
    }

    pub fn seats(&self) -> impl Iterator<Item = &SeatRun> {
        self.seats.values()
    }

    /// Closes a seat: retires it on the engine exactly once and hands back its final state.
    pub fn close(&mut self, id: SeatId) -> Option<SeatRun> {
        let run = self.seats.remove(&(id.0 as usize))?;
        self.engine.retire(id);
        Some(run)
    }

    /// One batched decode step over `live`, in `live` order.
    ///
    /// Returns `(seat, Some(token))` for every seat that produced a token this step and `(seat, None)` for seats
    /// that are finished, unknown, or were handed an empty logits row.
    pub fn run_step(&mut self, live: &mut [SeatId]) -> Vec<(SeatId, Option<u32>)> {
        let logits = self.engine.step_logits(live);
        let mut out = Vec::with_capacity(live.len());
        for (id, row) in live.iter().copied().zip(logits) {
            let Some(run) = self.seats.get_mut(&(id.0 as usize)) else {
                out.push((id, None));
                continue;
            };
            if run.finished || run.max_new == 0 || row.is_empty() {
                if run.max_new == 0 {
                    run.finished = true;
                }
                out.push((id, None));
                continue;
            }
            // The seat's own stream only: no batch position, no live count, no reseed.
            let tok = run.sampler.sample(&row);
            run.produced.push(tok);
            if run.produced.len() >= run.max_new || tok == run.stop {
                run.finished = true;
            }
            out.push((id, Some(tok)));
        }
        out
    }
}

/// Why an admission was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    AtCapacity { live: usize, capacity: usize },
    BackendExhausted { live: usize },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::AtCapacity { live, capacity } => write!(f, "at capacity: {live} live of {capacity} seats"),
            Refusal::BackendExhausted { live } => {
                write!(f, "backend cannot hold another seat: {live} live")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeBackend {
        reserved: usize,
        limit: usize,
    }

    impl Backend for FakeBackend {
        fn reserve(&mut self, _id: SeatId) -> bool {
            if self.reserved < self.limit {
                self.reserved += 1;
                true
            } else {
                false
            }
        }

        fn step(&mut self, live: &mut [SeatId]) -> Vec<u32> {
            vec![0u32; live.len()]
        }

        fn release(&mut self, _id: SeatId) {
            self.reserved = self.reserved.saturating_sub(1);
        }
    }

    fn unlimited_backend() -> FakeBackend {
        FakeBackend { reserved: 0, limit: usize::MAX }
    }

    impl Default for FakeBackend {
        fn default() -> Self {
            unlimited_backend()
        }
    }

    #[test]
    fn admit_refuses_past_capacity_and_reports_what_happened() {
        let mut seats = Seats::new(unlimited_backend(), 2);
        assert!(seats.admit().is_ok(), "first seat must be admitted");
        assert!(seats.admit().is_ok(), "second seat must be admitted");

        let third = seats.admit();
        let refusal = Refusal::AtCapacity { live: 2, capacity: 2 };
        assert_eq!(third, Err(refusal));

        let msg = refusal.to_string();
        assert!(msg.contains('2'), "refusal message must name how many seats are live, got: {msg}");
        assert!(msg.contains("capacity"), "refusal message must say it is a capacity refusal, got: {msg}");
    }

    #[test]
    fn cancel_waits_for_the_step_boundary() {
        let mut seats = Seats::new(unlimited_backend(), 2);
        let a = seats.admit().expect("first seat must be admitted");
        let b = seats.admit().expect("second seat must be admitted");

        seats.cancel(a);
        assert_eq!(
            seats.live_count(),
            2,
            "a cancelled seat must stay live until the in-flight step completes"
        );

        seats.step();
        assert_eq!(
            seats.live_count(),
            1,
            "the cancelled seat must be gone once the step boundary has passed"
        );

        let after = seats.admit().expect("a freed slot must be reusable after the step boundary");
        assert_ne!(after, b, "the freed slot must not hand back an id that is still live");
    }

    #[test]
    fn a_released_seat_id_is_never_reissued_to_a_live_seat() {
        let mut seats = Seats::new(unlimited_backend(), 3);
        let mut ids = Vec::new();
        for _ in 0..3 {
            ids.push(seats.admit().expect("seat must be admitted"));
        }
        assert_ne!(ids[0], ids[1], "seat ids must be pairwise distinct");
        assert_ne!(ids[0], ids[2], "seat ids must be pairwise distinct");
        assert_ne!(ids[1], ids[2], "seat ids must be pairwise distinct");

        seats.release(ids[0]);
        assert_eq!(seats.live_count(), 2);

        let reissued = seats.admit().expect("a freed slot must be reusable");
        let live_ids = vec![ids[1], ids[2]];
        assert!(
            !live_ids.contains(&reissued),
            "seat id {:?} was reissued while it was still live ({:?})",
            reissued,
            live_ids
        );
    }

    #[test]
    fn admit_refuses_when_the_backend_cannot_reserve_a_seat() {
        let mut seats = Seats::new(FakeBackend { reserved: 0, limit: 1 }, 4);

        assert!(seats.admit().is_ok(), "the backend can hold the first seat");

        let second = seats.admit();
        assert_eq!(second, Err(Refusal::BackendExhausted { live: 1 }));

        assert_eq!(
            seats.live_count(),
            1,
            "a refused admission must not become a live seat"
        );

        let third = seats.admit();
        assert_eq!(
            third,
            Err(Refusal::BackendExhausted { live: 1 }),
            "the refused attempt must not consume the backend's only slot"
        );
    }

    #[test]
    fn the_default_capacity_seats_four_and_refuses_the_fifth() {
        let mut seats = Seats::with_default_capacity(FakeBackend::default());
        for _ in 0..DEFAULT_CAPACITY {
            assert!(seats.admit().is_ok(), "the default capacity must seat DEFAULT_CAPACITY seats");
        }
        assert_eq!(seats.admit(), Err(Refusal::AtCapacity { live: 4, capacity: 4 }));
    }

    // ------------------------------------------------------------------------------------ seat backend

    /// Test double for `SeatEngine`: configurable capacity, a token stream derived from the seat id alone, and
    /// counters so the tests can see exactly what the seat layer asked the engine to do.
    #[derive(Debug)]
    struct FakeSeatEngine {
        free_swa: usize,
        free_full: usize,
        budget: usize,
        page_cost: (usize, usize),
        prompt_fits: bool,
        kv_bytes: usize,
        seat_bytes: usize,
        admitted: std::collections::BTreeSet<u32>,
        admit_allows: bool,
        spread: bool,
        vocab: usize,
        admits: usize,
        steps: usize,
        retires: std::collections::BTreeMap<u32, usize>,
    }

    impl Default for FakeSeatEngine {
        fn default() -> Self {
            Self {
                free_swa: usize::MAX,
                free_full: usize::MAX,
                budget: usize::MAX,
                page_cost: (2, 1),
                prompt_fits: true,
                kv_bytes: 0,
                seat_bytes: 64 * 1024,
                admitted: std::collections::BTreeSet::new(),
                admit_allows: true,
                spread: false,
                vocab: 100,
                admits: 0,
                steps: 0,
                retires: std::collections::BTreeMap::new(),
            }
        }
    }

    impl FakeSeatEngine {
        /// The token this seat must produce at engine step `step`: a pure function of the seat id and the step.
        fn scripted(&self, id: SeatId, step: usize) -> u32 {
            ((id.0 as usize * 7 + step) % self.vocab) as u32
        }

        fn retire_count(&self, id: SeatId) -> usize {
            self.retires.get(&id.0).copied().unwrap_or(0)
        }

        fn total_retires(&self) -> usize {
            self.retires.values().sum()
        }
    }

    impl SeatEngine for FakeSeatEngine {
        fn free_pages(&self) -> (usize, usize, usize) {
            (self.free_swa, self.free_full, self.budget)
        }

        fn seat_page_cost(&self, _max_new: usize) -> (usize, usize) {
            self.page_cost
        }

        fn prompt_fits(&self, _prompt_len: usize) -> bool {
            self.prompt_fits
        }

        fn kv_bytes(&self) -> usize {
            self.kv_bytes
        }

        fn admit(&mut self, id: SeatId, _prompt: &[u32], _max_new: usize, _seed: u64) -> Option<u32> {
            self.admits += 1;
            if self.admit_allows {
                self.admitted.insert(id.0);
                self.kv_bytes += self.seat_bytes;
                Some(0)
            } else {
                None
            }
        }

        fn step_logits(&mut self, live: &mut [SeatId]) -> Vec<Vec<f32>> {
            let step = self.steps;
            self.steps += 1;
            live.iter()
                .map(|id| {
                    let t = self.scripted(*id, step) as usize;
                    let mut row = vec![0.0f32; self.vocab];
                    if self.spread {
                        row[t] = 2.0;
                        row[(t + 1) % self.vocab] = 1.7;
                        row[(t + 2) % self.vocab] = 1.4;
                    } else {
                        row[t] = 30.0;
                    }
                    row
                })
                .collect()
        }

        fn retire(&mut self, id: SeatId) {
            // Only a seat that is actually live gives its pages back: a repeated retire must not subtract twice.
            if self.admitted.remove(&id.0) {
                self.kv_bytes = self.kv_bytes.saturating_sub(self.seat_bytes);
            }
            *self.retires.entry(id.0).or_insert(0) += 1;
        }
    }

    /// Top-k = 1 would hide a co-tenancy seed bug: the argmax wins no matter which seed is drawn from.
    const RNG_SENSITIVE: Sampling = Sampling { temp: 1.0, top_k: 3, top_p: 1.0, softcap: 0.0 };
    /// Single-candidate sampling: the produced stream is exactly the fake's script.
    const SCRIPTED: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };

    #[test]
    fn a_seat_is_refused_when_the_engine_cannot_hold_it() {
        // The fake costs (2, 1) pages per seat but only reports one of each free.
        let fake = FakeSeatEngine { free_swa: 1, free_full: 1, ..Default::default() };
        let mut backend = SeatBackend::new(fake, 4, 0);

        assert!(!backend.open(SeatId(1), &[1, 2, 3], 32), "a seat the engine cannot page in must be refused");
        assert_eq!(backend.seats().count(), 0, "a refused seat must leave no state behind");
        assert_eq!(backend.engine.retire_count(SeatId(1)), 0, "a seat that was never admitted must never be retired");
        assert_eq!(backend.engine.admits, 0, "the seat must be refused before it is handed to the engine");
    }

    #[test]
    fn a_seat_is_refused_when_the_engine_admits_nothing() {
        let fake = FakeSeatEngine { admit_allows: false, ..Default::default() };
        let mut backend = SeatBackend::new(fake, 4, 0);

        assert!(!backend.open(SeatId(1), &[1, 2, 3], 32));
        assert_eq!(backend.seats().count(), 0, "a refused seat must leave no state behind");
        assert_eq!(backend.engine.retire_count(SeatId(1)), 0, "nothing was admitted, so nothing may be retired");
        assert_eq!(backend.engine.admits, 1, "the refusal must be the engine's, not the capacity's");
    }

    #[test]
    fn two_seats_sample_independently_of_how_many_are_live() {
        const STEPS: usize = 24;
        const SEED: u64 = 0x5EED_5EED;
        let a = SeatId(1);
        let b = SeatId(2);
        let c = SeatId(3);
        let prompt = [1u32, 2, 3];

        // Alone: seat A is the only live seat, at batch position 0.
        let mut alone = SeatBackend::new(FakeSeatEngine { spread: true, ..Default::default() }, 4, SEED);
        assert!(alone.open_with(a, &prompt, 64, RNG_SENSITIVE, NO_STOP));
        let mut solo = vec![a];
        for _ in 0..STEPS {
            alone.run_step(&mut solo);
        }
        let alone_tokens = alone.run(a).produced.clone();

        // Co-tenant: A is admitted last (two seats already live) and rides at batch position 2 of 3.
        let mut crowd = SeatBackend::new(FakeSeatEngine { spread: true, ..Default::default() }, 4, SEED);
        for id in [c, b, a] {
            assert!(crowd.open_with(id, &prompt, 64, RNG_SENSITIVE, NO_STOP));
        }
        let mut all = vec![c, b, a];
        for _ in 0..STEPS {
            crowd.run_step(&mut all);
        }
        let crowd_tokens = crowd.run(a).produced.clone();

        assert_eq!(alone_tokens.len(), STEPS, "every step must produce one token for a live seat");
        assert_eq!(
            alone_tokens, crowd_tokens,
            "seat {:?} sampled differently alone ({:?}...) than beside two other seats ({:?}...): \
             the seat's stream must not depend on live count or batch position",
            a,
            &alone_tokens[..alone_tokens.len().min(6)],
            &crowd_tokens[..crowd_tokens.len().min(6)],
        );
    }

    #[test]
    fn a_seat_finishes_at_its_token_budget_or_its_stop_token() {
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 7);
        // Script: (id*7 + step) % 100 -> id 1 produces 7, 8, 9, ...; id 0 produces 0, 1, 2, ...
        let budget = SeatId(1);
        let stopper = SeatId(0);
        assert!(backend.open_with(budget, &[1], 3, SCRIPTED, NO_STOP));
        assert!(backend.open_with(stopper, &[1], 1000, SCRIPTED, 2));

        let mut live = vec![budget, stopper];
        for _ in 0..8 {
            if live.is_empty() {
                break;
            }
            backend.run_step(&mut live);
            let done: Vec<SeatId> = live.iter().copied().filter(|id| backend.run(*id).finished).collect();
            live.retain(|id| !done.contains(id));
        }

        let b = backend.run(budget);
        assert!(b.finished, "a seat past its token budget must be finished");
        assert_eq!(b.produced, vec![7, 8, 9], "a seat must stop at max_new, not overshoot it");
        assert_eq!(b.produced.len(), b.max_new, "produced tokens must not exceed the budget");

        let s = backend.run(stopper);
        assert!(s.finished, "a seat whose script hits its stop token must be finished");
        assert_eq!(*s.produced.last().expect("the stopper produced tokens"), s.stop, "its last token is the stop token");
        assert_eq!(s.produced, vec![0, 1, 2], "the seat must stop at the stop token");
        assert!(s.produced.len() < s.max_new, "it stopped early, so it must be under its budget");
    }

    #[test]
    fn closing_a_seat_retires_it_exactly_once() {
        let a = SeatId(4);
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 1);
        assert!(backend.open(a, &[1, 2], 8));

        assert!(backend.close(a).is_some(), "closing an open seat must hand back its state");
        assert_eq!(backend.engine.retire_count(a), 1, "closing must retire the seat once");
        assert_eq!(backend.seats().count(), 0, "a closed seat must be gone from the arena");

        assert!(backend.close(a).is_none(), "closing a seat twice must be a no-op");
        assert_eq!(backend.engine.retire_count(a), 1, "the second close must not retire again");
        assert_eq!(backend.engine.total_retires(), 1, "exactly one retire for one seat");
    }

    #[test]
    fn closing_a_seat_frees_its_capacity_for_a_new_one() {
        let a = SeatId(1);
        let b = SeatId(2);
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 1, 3);

        assert!(backend.open(a, &[9], 4), "capacity 1 must seat the first seat");
        assert!(!backend.open(b, &[9], 4), "capacity 1 must refuse a second seat");

        assert!(backend.close(a).is_some());
        assert!(backend.open(b, &[9], 4), "the capacity freed by a close must seat a new one");
        assert_eq!(backend.seats().count(), 1);
        assert_eq!(backend.engine.admits, 2, "two successful admissions, one per opened seat");
    }

    #[test]
    fn an_over_long_prompt_is_refused_instead_of_panicking() {
        // The engine says this prompt cannot be prefilled (it is at/over the context bound).
        let fake = FakeSeatEngine { prompt_fits: false, ..Default::default() };
        let mut backend = SeatBackend::new(fake, 4, 0);

        assert!(
            !backend.open(SeatId(1), &[1, 2, 3, 4, 5], 8),
            "a prompt the engine cannot prefill must be refused, not admitted"
        );
        assert_eq!(backend.seats().count(), 0, "a refused prompt must leave no seat behind");
        assert_eq!(backend.engine.retire_count(SeatId(1)), 0, "nothing was opened, so nothing may be retired");
        assert_eq!(
            backend.engine.admits, 0,
            "the prompt must be refused before it is handed to admit: admit is where the prefill panics"
        );
    }

    #[test]
    fn a_prompt_that_fits_is_admitted() {
        // Control for the test above: the guard must not silently refuse every prompt.
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 4, 0);

        assert!(
            backend.open(SeatId(1), &[1, 2, 3, 4, 5], 8),
            "a prompt the engine reports as fitting must be admitted"
        );
        assert_eq!(backend.seats().count(), 1, "an admitted prompt must leave one live seat");
        assert_eq!(backend.engine.admits, 1, "the admitted prompt must reach the engine");
    }

    #[test]
    fn releasing_a_seat_returns_its_pages() {
        const SEAT_BYTES: usize = 96 * 1024;
        let fake = FakeSeatEngine { seat_bytes: SEAT_BYTES, ..Default::default() };
        let mut backend = SeatBackend::new(fake, 2, 1);
        let id = SeatId(2);

        let before = backend.kv_bytes();
        assert!(backend.open(id, &[1, 2, 3], 8), "the seat must be admitted");
        assert_eq!(
            backend.kv_bytes(),
            before + SEAT_BYTES,
            "admission must grow the pool by the seat's own bytes"
        );

        assert!(backend.close(id).is_some(), "closing an open seat must hand back its state");
        assert_eq!(backend.kv_bytes(), before, "closing must hand every page back");

        assert!(backend.close(id).is_none(), "closing a seat twice must be a no-op");
        assert_eq!(
            backend.kv_bytes(),
            before,
            "a second close must not subtract the seat's pages twice"
        );
    }
}
