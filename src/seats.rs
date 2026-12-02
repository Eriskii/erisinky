//! Seats admission layer (skeleton).
//!
//! A seat is one request that may occupy the batch engine for a step. `Backend` is the step-boundary abstraction and
//! `Seats` owns the admission bookkeeping; `RealSeatEngine` wires the same contract to the batched Metal engine.

use std::collections::BTreeMap;

use crate::batch::{BatchEngine, PagedKvPool, SampleCfg, SeqSlot, KV_BLK, SWA_RING_BLKS};
use crate::engine::EXT;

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

/// What admission hands back: the engine's CS slot plus the token prefill already predicted.
///
/// The first token is not a decode result: `prefill_packed` computes it from the prompt's last position, and the
/// seat layer must emit it exactly once before the first decode step feeds it back to the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeatAdmission {
    pub cs_slot: u32,
    pub first_token: u32,
}

/// One admission attempt, resolved against a snapshot of the pool taken before the wave started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// The seat was admitted: its CS slot and the token prefill already predicted.
    Opened(SeatAdmission),
    /// The engine cannot hold this seat right now (pages, arena, or a duplicate id).
    CannotHold,
    /// The prompt is empty or not strictly shorter than the engine's context, so it cannot be pre-filled at all.
    OverContext,
}

/// What the seat layer needs from the batched engine.
///
/// The seat logic must never name a Metal type, so everything it can touch is behind this narrow port. The engine
/// is `!Sync`/`!Send`, so the port object is held by value and every call stays on the driver thread.
pub trait SeatEngine {
    /// (free SWA pages, free full pages, KV budget bytes remaining)
    fn free_pages(&self) -> (usize, usize, usize);
    /// True only when the WHOLE request fits: the prompt is strictly shorter than the engine's context, prompt plus
    /// generation stays inside it, and the pages for both are free or growable inside the KV byte budget.
    ///
    /// `open_with` asks this BEFORE `admit`, so `BatchEngine::prefill_packed`'s context assertion is unreachable
    /// through the seat layer, and a seat is never admitted whose decode tail a later admission could consume.
    fn request_fits(&self, prompt_len: usize, max_new: usize) -> bool;
    /// Bytes the KV pool currently commits (`PagedKvPool::bytes`): committed buffers, which do not shrink when
    /// pages are freed. Lets a test watch growth; page restoration is observed through `free_pages`.
    fn kv_bytes(&self) -> usize;
    /// Admit one seat as an independent sequence, prefilling its prompt and reserving its whole decode tail.
    /// `None` = the engine cannot hold it. `sampling` is already normalized; `seed` is this seat's own seed.
    fn admit(&mut self, id: SeatId, prompt: &[u32], max_new: usize, sampling: Sampling, seed: u64) -> Option<SeatAdmission>;
    /// Record the token this seat will feed into its next decode step. The only writer of the engine's stored
    /// `next_tok` after admission: `step_logits` consumes it but never updates it.
    fn set_next_token(&mut self, id: SeatId, tok: u32);
    /// Admit a whole wave of seats in one pass, resolved against ONE snapshot of the pool. The default keeps every
    /// implementor working as before: it loops `admit` per entry (admission decisions are seed-independent).
    fn admit_wave(&mut self, wave: &[(SeatId, &[u32], usize)]) -> Vec<Admission> {
        wave.iter()
            .map(|&(id, prompt, max_new)| {
                if prompt.is_empty() {
                    return Admission::OverContext;
                }
                match self.admit(id, prompt, max_new, DEFAULT_SAMPLING, seat_seed(0, id)) {
                    Some(adm) => Admission::Opened(adm),
                    None => Admission::CannotHold,
                }
            })
            .collect()
    }
    /// Begin (or continue) a seat's prefill, doing at most `budget` tokens of work. `None` = the prompt is only
    /// partly in KV and the caller should tick again. The default admits atomically (whole prompt in one call).
    fn open_chunk(&mut self, id: SeatId, prompt: &[u32], max_new: usize, budget: usize) -> Option<Admission> {
        let _ = budget;
        if prompt.is_empty() {
            return Some(Admission::OverContext);
        }
        match self.admit(id, prompt, max_new, DEFAULT_SAMPLING, seat_seed(0, id)) {
            Some(adm) => Some(Admission::Opened(adm)),
            None => Some(Admission::CannotHold),
        }
    }
    /// One decode step over the live seats, in `live` order; returns logits per seat in the same order.
    fn step_logits(&mut self, live: &mut [SeatId]) -> Vec<Vec<f32>>;
    /// Return a seat's CS slot and KV pages.
    fn retire(&mut self, id: SeatId);
}

/// Pages one whole request occupies, as (SWA, full), or `None` when the request is invalid.
///
/// Prefill supplies token one, so a request with a budget decodes `max_new - 1` more tokens: the last position
/// that holds KV is `prompt_len + max_new - 2`, i.e. `prompt_len + max_new - 1` processed positions. A zero-budget
/// request processes only its prompt. The SWA kind is a ring of `SWA_RING_BLKS` pages; full pages grow unbounded.
pub fn request_page_cost(prompt_len: usize, max_new: usize, max_ctx: usize) -> Option<(usize, usize)> {
    if prompt_len == 0 || prompt_len >= max_ctx {
        return None;
    }
    let total = prompt_len.checked_add(max_new)?;
    if total > max_ctx {
        return None;
    }
    let positions = if max_new == 0 { prompt_len } else { total - 1 };
    let full = positions.div_ceil(KV_BLK);
    Some((full.min(SWA_RING_BLKS), full))
}

/// Whether the pages a request needs beyond what is already free fit the pool's remaining byte budget.
///
/// Every deficit and byte product is checked: an overflowing request is refused, never wrapped. The room is
/// `budget_bytes - committed_bytes` (saturating: a pool already over budget has zero room, not a huge one).
pub fn request_growth_fits(
    need: (usize, usize),
    free: (usize, usize),
    committed_bytes: usize,
    budget_bytes: usize,
    page_bytes: (usize, usize),
) -> bool {
    let swa_deficit = need.0.saturating_sub(free.0);
    let full_deficit = need.1.saturating_sub(free.1);
    let Some(swa_bytes) = swa_deficit.checked_mul(page_bytes.0) else { return false };
    let Some(full_bytes) = full_deficit.checked_mul(page_bytes.1) else { return false };
    let Some(grow_bytes) = swa_bytes.checked_add(full_bytes) else { return false };
    grow_bytes <= budget_bytes.saturating_sub(committed_bytes)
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
    /// Seats whose prompt is only partly in KV: the slot exists, the prefill is spread over several ticks.
    opening: BTreeMap<u32, Opening>,
}

/// A seat mid-prefill: its slot holds the windows that landed so far, `slot.pos` is where the next one starts.
struct Opening {
    prompt: Vec<u32>,
    slot: SeqSlot,
}

impl<'a> RealSeatEngine<'a> {
    pub fn new(mut batch: BatchEngine<'a>) -> Self {
        // `step_logits` extracts full logits through the slice arena; an external constructor that passed
        // `need_slice = false` must still reach its first decode with the arena present.
        batch.ensure_arena(1, true, false);
        Self { batch, slots: BTreeMap::new(), last: BTreeMap::new(), opening: BTreeMap::new() }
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

    /// Eagerly reserve every page the whole request will hold (prompt + decode tail), so a later admission cannot
    /// consume the pages this seat needs. Idempotent: pages already in the slot are left alone. Iterating EVERY
    /// block (not just the final position) is required for the modulo-`SWA_RING_BLKS` ring.
    fn reserve_tail(&mut self, slot: &mut SeqSlot, prompt_len: usize, max_new: usize) {
        let Some((need_swa, need_full)) = request_page_cost(prompt_len, max_new, self.batch.max_ctx) else { return };
        let add_swa = need_swa.saturating_sub(slot.swa_pages.len());
        let add_full = need_full.saturating_sub(slot.full_pages.len());
        let kv_bud = self.batch.kv_budget();
        self.batch.pool.ensure_free(&self.batch.eng.gpu, add_swa, add_full, kv_bud);
        let positions = if max_new == 0 { prompt_len } else { prompt_len + max_new - 1 };
        for p in (0..positions).step_by(KV_BLK) {
            slot.ensure_pages_for(&mut self.batch.pool, p);
        }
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

    fn request_fits(&self, prompt_len: usize, max_new: usize) -> bool {
        let Some(need) = request_page_cost(prompt_len, max_new, self.batch.max_ctx) else { return false };
        let (free_swa, free_full, budget) = self.free_pages();
        request_growth_fits(need, (free_swa, free_full), self.batch.pool.bytes(), budget, self.page_bytes())
    }

    fn kv_bytes(&self) -> usize {
        self.batch.pool.bytes()
    }

    /// Prefills the prompt and eagerly reserves the seat's whole decode tail, so a later admission cannot consume
    /// the pages this seat will need. The repeat `request_fits` check gates `prefill_packed`'s context assertion
    /// and page panic: a seat that cannot be paged in here is refused instead of panicking.
    fn admit(&mut self, id: SeatId, prompt: &[u32], max_new: usize, sampling: Sampling, seed: u64) -> Option<SeatAdmission> {
        if self.slots.contains_key(&id.0) || !self.request_fits(prompt.len(), max_new) {
            return None;
        }
        // One CS slot per live sequence, and the pool cannot hold more sequences than max_batch.
        if self.slots.len() >= self.batch.max_batch {
            return None;
        }
        let sampling = sampling.normalized();
        let sample = if sampling.temp <= 0.0 {
            None
        } else {
            // `prefill_packed` never seeds the RNG itself: its GPU sampler draws from `rng_buf`, so the seat's
            // own seed must be in element 0 before the prefill runs (a single prompt draws element 0).
            self.batch.init_rng(seed, 1);
            Some(SampleCfg { temp: sampling.temp, top_k: sampling.top_k, top_p: sampling.top_p, softcap: sampling.softcap, seed })
        };
        let (mut slots, _, _) = self.batch.prefill_packed(&[(id.0 as usize, prompt, max_new)], sample);
        let mut slot = slots.pop()?;
        let cs_slot = slot.cs_slot;
        let first_token = slot.next_tok;

        self.reserve_tail(&mut slot, prompt.len(), max_new);

        self.last.insert(id.0, first_token);
        self.slots.insert(id.0, slot);
        Some(SeatAdmission { cs_slot, first_token })
    }

    /// One packed prefill for the whole wave, after resolving every entry's WHOLE request against one pool snapshot.
    fn admit_wave(&mut self, wave: &[(SeatId, &[u32], usize)]) -> Vec<Admission> {
        let mut out = vec![Admission::CannotHold; wave.len()];
        let (free_swa, free_full, budget) = self.free_pages();
        let (swa_page, full_page) = self.page_bytes();
        let budget_bytes = budget.saturating_sub(self.batch.pool.bytes());
        let (mut need_swa, mut need_full) = (0usize, 0usize);
        let mut fitted: Vec<usize> = Vec::with_capacity(wave.len());
        for (i, &(id, prompt, max_new)) in wave.iter().enumerate() {
            if self.slots.contains_key(&id.0) {
                continue; // a duplicate live id is a CannotHold, never a second prefill
            }
            if prompt.is_empty() || prompt.len() >= self.batch.max_ctx {
                out[i] = Admission::OverContext;
                continue;
            }
            if self.slots.len() + fitted.len() >= self.batch.max_batch {
                continue;
            }
            let Some((pf_swa, pf_full)) = request_page_cost(prompt.len(), max_new, self.batch.max_ctx) else {
                continue;
            };
            let next_swa = need_swa + pf_swa;
            let next_full = need_full + pf_full;
            let grow_bytes = next_swa.saturating_sub(free_swa) * swa_page
                + next_full.saturating_sub(free_full) * full_page;
            if grow_bytes > budget_bytes {
                continue;
            }
            need_swa = next_swa;
            need_full = next_full;
            fitted.push(i);
        }
        if fitted.is_empty() {
            return out;
        }
        let prompts: Vec<(usize, &[u32], usize)> =
            fitted.iter().map(|&i| (wave[i].0 .0 as usize, wave[i].1, wave[i].2)).collect();
        let (slots, _, _) = self.batch.prefill_packed(&prompts, None);
        debug_assert_eq!(slots.len(), fitted.len(), "one pre-filled slot per fitted prompt");
        for (&i, mut slot) in fitted.iter().zip(slots) {
            let (id, prompt, max_new) = wave[i];
            let cs_slot = slot.cs_slot;
            let first_token = slot.next_tok;
            self.reserve_tail(&mut slot, prompt.len(), max_new);
            self.last.insert(id.0, first_token);
            self.slots.insert(id.0, slot);
            out[i] = Admission::Opened(SeatAdmission { cs_slot, first_token });
        }
        out
    }

    /// Prefill a seat's prompt a window at a time, so one arrival costs the live seats a window instead of a whole
    /// prompt. The whole request's pages are reserved on the FIRST window (the decode tail is safe from later
    /// admissions); only the prefill COMPUTE is spread across ticks. A prompt longer than the SWA ring (`EXT`)
    /// cannot be windowed without wrapping the ring between windows, so it takes the one-shot `admit` path.
    fn open_chunk(&mut self, id: SeatId, prompt: &[u32], max_new: usize, budget: usize) -> Option<Admission> {
        if self.slots.contains_key(&id.0) {
            return Some(Admission::CannotHold);
        }
        if prompt.is_empty() || prompt.len() >= self.batch.max_ctx {
            return Some(Admission::OverContext);
        }
        if prompt.len() > EXT {
            return match self.admit(id, prompt, max_new, DEFAULT_SAMPLING, seat_seed(0, id)) {
                Some(adm) => Some(Admission::Opened(adm)),
                None => Some(Admission::CannotHold),
            };
        }
        if !self.opening.contains_key(&id.0) {
            if self.slots.len() + self.opening.len() >= self.batch.max_batch || !self.request_fits(prompt.len(), max_new) {
                return Some(Admission::CannotHold);
            }
            let mut slot = self.batch.open_slot(id.0 as usize, max_new);
            self.reserve_tail(&mut slot, prompt.len(), max_new);
            self.opening.insert(id.0, Opening { prompt: prompt.to_vec(), slot });
        }
        let mut opening = self.opening.remove(&id.0).expect("inserted above or carried over from an earlier tick");
        let done = self.batch.prefill_window(&mut opening.slot, &opening.prompt, budget, None);
        if !done {
            self.opening.insert(id.0, opening);
            return None;
        }
        let cs_slot = opening.slot.cs_slot;
        let first_token = opening.slot.next_tok;
        self.last.insert(id.0, first_token);
        self.slots.insert(id.0, opening.slot);
        Some(Admission::Opened(SeatAdmission { cs_slot, first_token }))
    }

    fn set_next_token(&mut self, id: SeatId, tok: u32) {
        if let Some(slot) = self.slots.get_mut(&id.0) {
            slot.next_tok = tok;
            self.last.insert(id.0, tok);
        }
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
        let logits = self.batch.step_logits(&mut seqs);
        for ((&pos, slot), row) in positions.iter().zip(seqs).zip(logits) {
            self.slots.insert(slot.id as u32, slot);
            rows[pos] = row;
        }
        rows
    }

    /// Frees the seat's KV pages and CS slot exactly once; a second retire is a no-op.
    fn retire(&mut self, id: SeatId) {
        self.opening.remove(&id.0);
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

impl Sampling {
    /// Clamp `top_k` to the GPU sampler's `1..=64` range. Idempotent: applied at `open_with` for the CPU sampler
    /// and again at `RealSeatEngine::admit` for the prefill `SampleCfg`.
    pub fn normalized(self) -> Sampling {
        Sampling { top_k: self.top_k.clamp(1, 64), ..self }
    }
}

/// No token ends a seat's run early: it samples until its token budget is spent.
pub const NO_STOP: u32 = u32::MAX;

pub const DEFAULT_SAMPLING: Sampling = Sampling { temp: 0.8, top_k: 40, top_p: 0.95, softcap: 0.0 };

/// Per-seat sampling seed: a pure function of the backend seed and the seat's own id.
///
/// It must never take the live count or the seat's batch position as an input: the batch changes from step to step
/// (a co-tenant arrives or retires), and a seed that moved with it would silently change a seat's token stream
/// mid-generation.
pub fn seat_seed(backend_seed: u64, id: SeatId) -> u64 {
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
    /// The prefill token, waiting to be emitted without an engine step. `Some` only between admission and the
    /// first `run_step` that carries it; a seat that is finished at admission still emits it exactly once.
    pub pending: Option<u32>,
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
    /// Refusals are checked cheapest first: the arena's own capacity, then whether the whole request fits, and
    /// only then the engine, so a seat refused for pages is never handed to `admit`.
    pub fn open_with(&mut self, id: SeatId, prompt: &[u32], max_new: usize, sampling: Sampling, stop: u32) -> bool {
        if self.seats.len() >= self.capacity || self.seats.contains_key(&(id.0 as usize)) {
            return false;
        }
        // A request the engine cannot hold is refused here, never handed to `admit`: an over-long prompt must
        // come back as `false`, not panic inside `prefill_packed`'s context assertion.
        if !self.engine.request_fits(prompt.len(), max_new) {
            return false;
        }
        let sampling = sampling.normalized();
        let seed = seat_seed(self.seed, id);
        let Some(admission) = self.engine.admit(id, prompt, max_new, sampling, seed) else {
            return false;
        };
        self.install(id, max_new, admission, sampling, stop);
        true
    }

    /// Install a seat's live state from an admission: the prefill token waits in `pending` to be emitted without a
    /// decode call, and a seat whose budget is spent (or whose first token is its stop) is finished at admission.
    fn install(&mut self, id: SeatId, max_new: usize, admission: SeatAdmission, sampling: Sampling, stop: u32) {
        let seed = seat_seed(self.seed, id);
        let sampler = crate::sampler::Sampler::new(sampling.temp, sampling.top_k, sampling.top_p, sampling.softcap, seed);
        let mut produced = Vec::with_capacity(max_new.min(64));
        let (pending, finished) = if max_new == 0 {
            (None, true)
        } else {
            produced.push(admission.first_token);
            (Some(admission.first_token), max_new == 1 || admission.first_token == stop)
        };
        self.seats.insert(
            id.0 as usize,
            SeatRun { id, max_new, produced, pending, finished, stop, sampler, cs_slot: admission.cs_slot },
        );
    }

    /// Admit a whole wave in ONE engine call, returning one `Admission` per entry in wave order. Pre-checks mirror
    /// `open_with` (capacity, whole-request fit); `admit_wave` resolves the accepted entries against one pool snapshot.
    pub fn open_wave(&mut self, wave: &[(SeatId, &[u32], usize)]) -> Vec<Admission> {
        let mut out = vec![Admission::CannotHold; wave.len()];
        if wave.is_empty() {
            return out;
        }
        let mut room = self.capacity.saturating_sub(self.seats.len());
        let mut accepted: Vec<usize> = Vec::with_capacity(wave.len());
        for (i, &(id, prompt, max_new)) in wave.iter().enumerate() {
            if room == 0 || self.seats.contains_key(&(id.0 as usize)) {
                continue;
            }
            if !self.engine.request_fits(prompt.len(), max_new) {
                continue;
            }
            room -= 1;
            accepted.push(i);
        }
        if accepted.is_empty() {
            return out;
        }
        let admitted: Vec<(SeatId, &[u32], usize)> = accepted.iter().map(|&i| wave[i]).collect();
        let admissions = self.engine.admit_wave(&admitted);
        for (&i, admission) in accepted.iter().zip(admissions) {
            let Admission::Opened(adm) = admission else {
                out[i] = admission;
                continue;
            };
            let (id, _prompt, max_new) = wave[i];
            self.install(id, max_new, adm, DEFAULT_SAMPLING, NO_STOP);
            out[i] = Admission::Opened(adm);
        }
        out
    }

    /// Begin or continue one seat's prefill, doing at most `budget` tokens of engine work. Registers the `SeatRun`
    /// on the tick that finishes the prefill, so a seat is live exactly when its prompt is fully in KV. `None` =
    /// still prefilling.
    pub fn open_chunk(&mut self, id: SeatId, prompt: &[u32], max_new: usize, budget: usize) -> Option<Admission> {
        let key = id.0 as usize;
        let already = self.seats.contains_key(&key);
        if !already && (self.seats.len() >= self.capacity || !self.engine.request_fits(prompt.len(), max_new)) {
            return Some(Admission::CannotHold);
        }
        let admission = self.engine.open_chunk(id, prompt, max_new, budget)?;
        let Admission::Opened(adm) = admission else {
            return Some(admission);
        };
        if !already {
            self.install(id, max_new, adm, DEFAULT_SAMPLING, NO_STOP);
        }
        Some(Admission::Opened(adm))
    }

    /// Apply a request's own sampling and stop token to a seat admitted by `open_wave`/`open_chunk` (which prefill
    /// payload-free). The sampler is rebuilt from the same per-seat seed `open_with` uses, so the stream is identical.
    pub fn retune(&mut self, id: SeatId, sampling: Sampling, stop: u32) {
        let seed = seat_seed(self.seed, id);
        if let Some(run) = self.seats.get_mut(&(id.0 as usize)) {
            let sampling = sampling.normalized();
            run.sampler = crate::sampler::Sampler::new(sampling.temp, sampling.top_k, sampling.top_p, sampling.softcap, seed);
            run.stop = stop;
            if run.produced.last() == Some(&stop) {
                run.finished = true;
            }
        }
    }

    /// Bytes the engine's KV pool currently commits (see `SeatEngine::kv_bytes`): the memory evidence a test reads.
    pub fn kv_bytes(&self) -> usize {
        self.engine.kv_bytes()
    }

    /// (free SWA pages, free full pages) the engine currently reports: the page evidence a test reads.
    pub fn free_pages(&self) -> (usize, usize) {
        let (swa, full, _) = self.engine.free_pages();
        (swa, full)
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

    /// One batched step over `live`, in `live` order, emitting at most one token per seat.
    ///
    /// A seat's pending prefill token is emitted without an engine step; that seat does not also decode in this
    /// call. Returns `(seat, Some(token))` for every seat that produced a token and `(seat, None)` for seats that
    /// are finished, unknown, zero-budget, or were handed an empty logits row (which finishes them so they cannot
    /// stay live forever).
    pub fn run_step(&mut self, live: &mut [SeatId]) -> Vec<(SeatId, Option<u32>)> {
        let mut out: Vec<(SeatId, Option<u32>)> = live.iter().map(|&id| (id, None)).collect();
        let mut decode: Vec<(usize, SeatId)> = Vec::new();
        for (i, &id) in live.iter().enumerate() {
            let Some(run) = self.seats.get_mut(&(id.0 as usize)) else { continue };
            if let Some(tok) = run.pending.take() {
                out[i].1 = Some(tok);
                continue;
            }
            if run.finished || run.max_new == 0 {
                continue;
            }
            decode.push((i, id));
        }
        if decode.is_empty() {
            return out;
        }
        let mut ids: Vec<SeatId> = decode.iter().map(|&(_, id)| id).collect();
        let logits = self.engine.step_logits(&mut ids);
        for ((i, id), row) in decode.into_iter().zip(logits) {
            let run = self.seats.get_mut(&(id.0 as usize)).expect("a decoding seat is open");
            if row.is_empty() {
                run.finished = true;
                continue;
            }
            // The seat's own stream only: no batch position, no live count, no reseed.
            let tok = run.sampler.sample(&row);
            run.produced.push(tok);
            self.engine.set_next_token(id, tok);
            if run.produced.len() >= run.max_new || tok == run.stop {
                run.finished = true;
            }
            out[i].1 = Some(tok);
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

    /// Bytes a fake SWA / full page costs: arbitrary, but fixed so budget arithmetic is exact.
    const FAKE_PAGE_BYTES: (usize, usize) = (4096, 8192);

    /// Test double for `SeatEngine`: a token stream derived from the seat id alone, real page accounting through
    /// the same pure helpers the real engine uses, and counters so tests see exactly what the seat layer asked.
    #[derive(Debug)]
    struct FakeSeatEngine {
        free_swa: usize,
        free_full: usize,
        budget: usize,
        kv_bytes: usize,
        max_ctx: usize,
        page_bytes: (usize, usize),
        /// Pages reserved per admitted seat, restored exactly on retirement (the real eager tail reservation).
        seat_pages: std::collections::BTreeMap<u32, (usize, usize)>,
        admitted: std::collections::BTreeSet<u32>,
        admit_allows: bool,
        spread: bool,
        vocab: usize,
        admits: usize,
        steps: usize,
        retires: std::collections::BTreeMap<u32, usize>,
        /// Last token fed to each seat; the decode assert checks it against the seat's own emitted stream.
        fed: std::collections::BTreeMap<u32, u32>,
        /// Decode steps each seat has taken (its own script index, never the global step count).
        taken: std::collections::BTreeMap<u32, usize>,
    }

    impl Default for FakeSeatEngine {
        fn default() -> Self {
            // Free pages cover the largest fixture (a 1000-token budget = 32 pages per kind, plus co-tenants);
            // budget == kv_bytes models a pre-sized pool with zero growth room, so shortage tests stay refusals.
            let (free_swa, free_full) = (64, 64);
            let kv_bytes = free_swa * FAKE_PAGE_BYTES.0 + free_full * FAKE_PAGE_BYTES.1;
            Self {
                free_swa,
                free_full,
                budget: kv_bytes,
                kv_bytes,
                max_ctx: 4096,
                page_bytes: FAKE_PAGE_BYTES,
                seat_pages: std::collections::BTreeMap::new(),
                admitted: std::collections::BTreeSet::new(),
                admit_allows: true,
                spread: false,
                vocab: 100,
                admits: 0,
                steps: 0,
                retires: std::collections::BTreeMap::new(),
                fed: std::collections::BTreeMap::new(),
                taken: std::collections::BTreeMap::new(),
            }
        }
    }

    impl FakeSeatEngine {
        /// A pre-sized pool holding exactly these free pages: committed bytes == budget, zero growth room.
        fn sized(free_swa: usize, free_full: usize) -> Self {
            let kv_bytes = free_swa * FAKE_PAGE_BYTES.0 + free_full * FAKE_PAGE_BYTES.1;
            Self { free_swa, free_full, kv_bytes, budget: kv_bytes, ..Default::default() }
        }

        /// The token this seat produces at its own step `n`: a pure function of the seat id and the step.
        fn scripted(&self, id: SeatId, n: usize) -> u32 {
            ((id.0 as usize * 7 + n) % self.vocab) as u32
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

        fn request_fits(&self, prompt_len: usize, max_new: usize) -> bool {
            let Some(need) = request_page_cost(prompt_len, max_new, self.max_ctx) else { return false };
            request_growth_fits(need, (self.free_swa, self.free_full), self.kv_bytes, self.budget, self.page_bytes)
        }

        fn kv_bytes(&self) -> usize {
            self.kv_bytes
        }

        fn admit(&mut self, id: SeatId, prompt: &[u32], max_new: usize, _sampling: Sampling, _seed: u64) -> Option<SeatAdmission> {
            self.admits += 1;
            if !self.admit_allows || !self.request_fits(prompt.len(), max_new) {
                return None;
            }
            let need = request_page_cost(prompt.len(), max_new, self.max_ctx)?;
            // Model `PagedKvPool::ensure_free`: grow the pool to cover any deficit before allocating, so a
            // growable admission never underflows the free counts and committed bytes stay grown.
            let add_swa = need.0.saturating_sub(self.free_swa);
            let add_full = need.1.saturating_sub(self.free_full);
            self.free_swa += add_swa;
            self.free_full += add_full;
            self.kv_bytes += add_swa * self.page_bytes.0 + add_full * self.page_bytes.1;
            // The whole request's pages leave the free set now (the real eager tail reservation).
            self.free_swa -= need.0;
            self.free_full -= need.1;
            self.seat_pages.insert(id.0, need);
            self.admitted.insert(id.0);
            let first_token = self.scripted(id, 0);
            self.fed.insert(id.0, first_token);
            self.taken.insert(id.0, 0);
            Some(SeatAdmission { cs_slot: 0, first_token })
        }

        fn set_next_token(&mut self, id: SeatId, tok: u32) {
            self.fed.insert(id.0, tok);
        }

        fn step_logits(&mut self, live: &mut [SeatId]) -> Vec<Vec<f32>> {
            self.steps += 1;
            live.iter()
                .map(|id| {
                    let taken = self.taken.get(&id.0).copied().unwrap_or(0);
                    let fed = self.fed.get(&id.0).copied().expect("a decoding seat must have been admitted");
                    if self.spread {
                        assert!(
                            (0..3).any(|k| fed == self.scripted(*id, taken + k)),
                            "seat {id:?} was fed {fed}, none of the tokens its last step offered"
                        );
                    } else {
                        assert_eq!(
                            fed,
                            self.scripted(*id, taken),
                            "seat {id:?} must be fed the last token it emitted"
                        );
                    }
                    let t = self.scripted(*id, taken + 1) as usize;
                    let mut row = vec![0.0f32; self.vocab];
                    if self.spread {
                        row[t] = 2.0;
                        row[(t + 1) % self.vocab] = 1.7;
                        row[(t + 2) % self.vocab] = 1.4;
                    } else {
                        row[t] = 30.0;
                    }
                    *self.taken.entry(id.0).or_insert(0) += 1;
                    row
                })
                .collect()
        }

        fn retire(&mut self, id: SeatId) {
            // Only a seat that is actually live gives its pages back: a repeated retire must not add twice.
            if self.admitted.remove(&id.0) {
                if let Some((swa, full)) = self.seat_pages.remove(&id.0) {
                    self.free_swa += swa;
                    self.free_full += full;
                }
            }
            self.fed.remove(&id.0);
            self.taken.remove(&id.0);
            *self.retires.entry(id.0).or_insert(0) += 1;
        }
    }

    /// Top-k = 1 would hide a co-tenancy seed bug: the argmax wins no matter which seed is drawn from.
    const RNG_SENSITIVE: Sampling = Sampling { temp: 1.0, top_k: 3, top_p: 1.0, softcap: 0.0 };
    /// Single-candidate sampling: the produced stream is exactly the fake's script.
    const SCRIPTED: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };

    #[test]
    fn a_seat_is_refused_when_the_engine_cannot_hold_it() {
        // The request needs 2 pages of each kind but the pool holds only one of each, with no growth room.
        let fake = FakeSeatEngine::sized(1, 1);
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
    fn a_one_token_budget_emits_exactly_the_prefill_token() {
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 0);
        let id = SeatId(3); // scripted(3, 0) = 21
        assert!(backend.open_with(id, &[1, 2], 1, SCRIPTED, NO_STOP));
        assert_eq!(backend.run(id).produced, vec![21], "the prefill token is the whole 1-token stream");
        assert!(backend.run(id).finished, "a 1-token budget is spent at admission");

        let mut live = vec![id];
        assert_eq!(backend.run_step(&mut live), vec![(id, Some(21))], "the pending token is emitted once");
        assert_eq!(backend.engine.steps, 0, "a 1-token seat must never reach a decode step");

        // Repeated steps on the finished seat emit nothing and never advance the engine.
        assert_eq!(backend.run_step(&mut live), vec![(id, None)]);
        assert_eq!(backend.run_step(&mut live), vec![(id, None)]);
        assert_eq!(backend.engine.steps, 0);
        assert_eq!(backend.run(id).produced, vec![21]);
    }

    #[test]
    fn a_prefill_stop_token_finishes_the_seat_without_decoding() {
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 0);
        let id = SeatId(0); // scripted(0, 0) = 0 == stop
        assert!(backend.open_with(id, &[1], 100, SCRIPTED, 0));
        assert!(backend.run(id).finished, "a prefill stop token spends the run at admission");

        let mut live = vec![id];
        assert_eq!(backend.run_step(&mut live), vec![(id, Some(0))], "the stop token is emitted exactly once");
        assert_eq!(backend.run_step(&mut live), vec![(id, None)]);
        assert_eq!(backend.engine.steps, 0, "a prefill-stop seat must never reach a decode step");
        assert_eq!(backend.run(id).produced, vec![0]);
    }

    #[test]
    fn a_zero_budget_seat_finishes_at_admission_without_decoding() {
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 0);
        let id = SeatId(1);
        assert!(backend.open_with(id, &[1, 2], 0, SCRIPTED, NO_STOP));
        assert!(backend.run(id).finished);
        assert!(backend.run(id).produced.is_empty(), "a zero-budget seat produces nothing");

        let mut live = vec![id];
        assert_eq!(backend.run_step(&mut live), vec![(id, None)]);
        assert_eq!(backend.run_step(&mut live), vec![(id, None)]);
        assert_eq!(backend.engine.steps, 0, "a zero-budget seat must never reach a decode step");
    }

    #[test]
    fn every_sampled_token_is_fed_back_to_the_engine() {
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 0);
        let id = SeatId(2); // script: 14, 15, 16, ...
        assert!(backend.open_with(id, &[1], 5, SCRIPTED, NO_STOP));
        let mut live = vec![id];
        for _ in 0..5 {
            backend.run_step(&mut live);
        }
        assert_eq!(backend.run(id).produced, vec![14, 15, 16, 17, 18]);
        assert_eq!(backend.engine.steps, 4, "the prefill token cost no decode; the other four did");
        assert_eq!(backend.engine.fed[&id.0], 18, "the last sampled token must have been fed back");
        // The fake's own decode assert (fed == the last emitted script token) would have panicked on any missed
        // feedback; reaching this line means every sampled token was handed back before the next step.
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
        // Prompt plus generation exceeds the engine's context: the whole request cannot fit.
        let fake = FakeSeatEngine { max_ctx: 8, ..Default::default() };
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
        let mut backend = SeatBackend::new(FakeSeatEngine::default(), 2, 1);
        let id = SeatId(2);

        let before = backend.free_pages();
        assert!(backend.open(id, &[1, 2, 3], 8), "the seat must be admitted");
        assert_ne!(backend.free_pages(), before, "admission must consume the seat's reserved pages");

        assert!(backend.close(id).is_some(), "closing an open seat must hand back its state");
        assert_eq!(backend.free_pages(), before, "closing must hand every page back");

        assert!(backend.close(id).is_none(), "closing a seat twice must be a no-op");
        assert_eq!(backend.free_pages(), before, "a second close must not add the seat's pages twice");
    }

    // ------------------------------------------------------------------------------------ admission arithmetic

    #[test]
    fn request_page_cost_boundaries() {
        // Empty prompts and prompts at/over the context are invalid.
        assert_eq!(request_page_cost(0, 8, 4096), None);
        assert_eq!(request_page_cost(4096, 0, 4096), None);
        assert_eq!(request_page_cost(4097, 0, 4096), None);
        // A zero-budget request is allowed and costs only its prompt's pages.
        assert_eq!(request_page_cost(32, 0, 4096), Some((1, 1)));
        assert_eq!(request_page_cost(33, 0, 4096), Some((2, 2)));
        // prompt + max_new == max_ctx is allowed; one over is not.
        assert_eq!(request_page_cost(4000, 96, 4096), Some((33, 128)));
        assert_eq!(request_page_cost(4000, 97, 4096), None);
        // Processed positions at KV_BLK - 1, KV_BLK, KV_BLK + 1 (prefill supplies token one).
        assert_eq!(request_page_cost(31, 1, 4096), Some((1, 1)));
        assert_eq!(request_page_cost(32, 1, 4096), Some((1, 1)));
        assert_eq!(request_page_cost(33, 1, 4096), Some((2, 2)));
        assert_eq!(request_page_cost(1, 32, 4096), Some((1, 1)));
        assert_eq!(request_page_cost(1, 33, 4096), Some((2, 2)));
        // The SWA kind caps at the ring size; full pages keep growing.
        assert_eq!(request_page_cost(2000, 100, 4096), Some((33, 66)));
        // usize addition overflow is refused, never wrapped.
        assert_eq!(request_page_cost(usize::MAX - 1, 2, usize::MAX), None);
    }

    #[test]
    fn request_growth_fits_boundaries() {
        let page_bytes = (100, 200);
        // Deficit (1, 1) costs exactly 300 bytes: 300 bytes of room fits, 299 does not.
        assert!(request_growth_fits((2, 2), (1, 1), 700, 1000, page_bytes));
        assert!(!request_growth_fits((2, 2), (1, 1), 701, 1000, page_bytes));
        // Free pages covering the need cost zero growth, even with no byte room at all.
        assert!(request_growth_fits((2, 2), (2, 2), 1000, 1000, page_bytes));
        // A pool already over budget has zero room: zero growth still fits, any deficit does not.
        assert!(request_growth_fits((1, 1), (4, 4), 2000, 1000, page_bytes));
        assert!(!request_growth_fits((2, 2), (1, 1), 2000, 1000, page_bytes));
        // Overflowing byte products are refused.
        assert!(!request_growth_fits((usize::MAX, 0), (0, 0), 0, usize::MAX, (2, 2)));
        assert!(!request_growth_fits((0, usize::MAX), (0, 0), 0, usize::MAX, (2, 2)));
    }

    #[test]
    fn admission_needs_exact_swa_and_full_pages() {
        // prompt 3 + max_new 32 -> 34 processed positions -> 2 pages of each kind.
        let prompt = [1u32, 2, 3];
        let mut exact = SeatBackend::new(FakeSeatEngine::sized(2, 2), 4, 0);
        assert!(exact.open(SeatId(1), &prompt, 32), "exactly enough pages must admit the seat");

        let mut short_swa = SeatBackend::new(FakeSeatEngine::sized(1, 2), 4, 0);
        assert!(!short_swa.open(SeatId(1), &prompt, 32), "one SWA page short must refuse");
        let mut short_full = SeatBackend::new(FakeSeatEngine::sized(2, 1), 4, 0);
        assert!(!short_full.open(SeatId(1), &prompt, 32), "one full page short must refuse");
    }

    #[test]
    fn a_growable_request_needs_exact_byte_budget() {
        // Pool holds (1, 1); the request needs (2, 2): a deficit of one page of each kind.
        let grow_bytes = FAKE_PAGE_BYTES.0 + FAKE_PAGE_BYTES.1;
        let mut exact = FakeSeatEngine::sized(1, 1);
        exact.budget = exact.kv_bytes + grow_bytes;
        let mut backend = SeatBackend::new(exact, 4, 0);
        assert!(backend.open(SeatId(1), &[1, 2, 3], 32), "exactly enough byte budget must admit the seat");

        let mut short = FakeSeatEngine::sized(1, 1);
        short.budget = short.kv_bytes + grow_bytes - 1;
        let mut backend = SeatBackend::new(short, 4, 0);
        assert!(!backend.open(SeatId(1), &[1, 2, 3], 32), "one byte short must refuse");
    }

    #[test]
    fn a_second_admission_cannot_consume_the_first_seats_reserved_tail() {
        // The pool holds three pages of each kind; one whole request reserves two of each, leaving one of each.
        let mut backend = SeatBackend::new(FakeSeatEngine::sized(3, 3), 4, 0);
        assert!(backend.open(SeatId(1), &[1, 2, 3], 32));
        let after_first = backend.free_pages();

        assert!(
            !backend.open(SeatId(2), &[1, 2, 3], 32),
            "the first seat's reserved tail must not be available to a second seat"
        );
        assert_eq!(backend.free_pages(), after_first, "a refusal must not disturb the admitted seat's pages");

        // With growth budget for the deficit, the same second request is admitted.
        backend.engine.budget += 2 * (FAKE_PAGE_BYTES.0 + FAKE_PAGE_BYTES.1);
        assert!(backend.open(SeatId(2), &[1, 2, 3], 32), "a within-budget growable request must be admitted");
    }
}