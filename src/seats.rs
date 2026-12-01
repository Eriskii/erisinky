//! Seats admission layer (skeleton).
//!
//! A seat is one request that may occupy the batch engine for a step. The engine is not wired in yet: `Backend` is
//! the step-boundary abstraction the real batch engine will implement, and `Seats` owns the admission bookkeeping.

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
}
