//! Embedding API for external harnesses (inkarus).
//!
//! Additive only: everything here is built from public items of the other modules, so it never conflicts with work
//! in them. The setup mirrors the `varloop-bench` subcommand (`main.rs`) and `run_policy_dspark_inner`
//! (`varloop_bench.rs`): the same load, the same engine-level policy flags, prefill-append and
//! `dspark::generate_spec_dense_varloop`.
//!
//! Positions: `fed()` tokens have gone through the model (their K/V and conv state are in the engine and their taps
//! are in DSpark). `generate` takes an anchor token that sits, unfed, at `fed()`; it emits the anchor first through
//! `on_token` and returns the token it stopped on as `pending` (emitted, not yet fed), exactly like `SpecStats`.

pub use crate::bank::{BankIndexMode, BankKeys, BlockRef, PAGE as BANK_PAGE};
use crate::dspark::{self, DSpark, DsSeq, DynThink, L17CtrlCfg, L17CtrlState, L17Event};
use crate::engine::{slot_of, Engine, SeqState, ThinkSteerCfg, VerifyMoeOpt, E, EXT, HD, LOOP_END, LOOP_START, NKV, N_PHYS};
use crate::kv_share::{self, ZeroRopeKvCache};
use crate::loopcd::LoopCdCfg;
use crate::metal::{Buf, CmdBuf, Enc};
use crate::persona::PersonaHook;
use crate::spec::{verify_draft_topk_with_policy_masked, AcceptPolicy, DraftProposal, DualSamDrafter};
use crate::tokenizer::Tokenizer;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder};
use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

/// What to load. `policy` is a `varloop-bench` policy string (`4L+ws5p+dspark+loopcd:0.25+dyn_think+...`).
#[derive(Clone, Debug, Default)]
pub struct LoadCfg {
    pub model: String,
    pub dspark: Option<String>,
    pub ctx: usize,
    pub policy: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
}

/// How a policy string was taken in.
#[derive(Clone, Debug, Default)]
pub struct PolicyInfo {
    pub loops: usize,
    pub dspark: bool,
    /// Flags configured on the engine.
    pub applied: Vec<String>,
    /// Flags that drive the `varloop-bench` harness loop (not the engine) or are unknown; nothing was done for them.
    pub ignored: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct GenOut {
    /// Emitted tokens; `toks[0]` is the anchor.
    pub toks: Vec<u32>,
    /// All positions `< end_pos` are fed.
    pub end_pos: usize,
    /// The last emitted token, not fed yet (`None` when the last emitted token was fed too).
    pub pending: Option<u32>,
    /// When `pending` is `None`: the greedy prediction for `end_pos` the engine already computed (temp 0 only).
    pub next: Option<u32>,
    pub steps: usize,
    /// Wall time of the generation calls (the bench's `gen_ms`); excludes `prefill_ms`.
    pub wall_ms: f64,
    /// Re-prefill of the pending token after an L17 event inside this call (the bench's `prefill_ms` share).
    pub prefill_ms: f64,
    /// Sum over emitted tokens of the depth they ran at (the bench's `sum_loop_toks`).
    pub loop_toks: usize,
}

/// L17 controller counts (`+l17_ctrl`). `drops`, `spikes`, `hb_ret`, `hb_pro` are `L17CtrlState`'s own counters,
/// the bench's `l17_drp`, `l17_spk`, `l17_hb_ret`, `l17_hb_pro`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L17Counts {
    pub drops: usize,
    pub spikes: usize,
    /// Heartbeats started (a `SpikeTo4L` raised with `in_heartbeat` set; not counted in `spikes`).
    pub hb_started: usize,
    pub hb_ret: usize,
    pub hb_pro: usize,
    /// Signalled only: the bench runs a whiteboard wave (non-docker) here; this engine continues.
    pub whiteboard_swaps: usize,
    /// Signalled only: the bench closes thinking (non-docker) here; this engine continues.
    pub graceful_finishes: usize,
}

/// `l17_ctrl:drop_delta:spike_delta:basin_cos:min_wave:max_wave:max_waves:hb_interval:hb_toks`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct L17Params {
    pub drop_delta: f32,
    pub spike_delta: f32,
    pub basin_cos: f32,
    pub min_wave_toks: usize,
    pub max_wave_toks: usize,
    pub max_waves: usize,
    pub hb_interval: usize,
    pub hb_toks: usize,
}

impl L17Params {
    /// The bench's parse (`run_prompts_eval`), including its defaults for missing or bad fields.
    pub fn parse(flag: &str) -> Option<L17Params> {
        let rest = if flag == "l17_ctrl" { "" } else { flag.strip_prefix("l17_ctrl:")? };
        let p: Vec<&str> = if rest.is_empty() { Vec::new() } else { rest.split(':').collect() };
        let f = |i: usize, d: f32| p.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
        let u = |i: usize, d: usize| p.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
        Some(L17Params {
            drop_delta: f(0, 0.0),
            spike_delta: f(1, 0.0),
            basin_cos: f(2, 0.985),
            min_wave_toks: u(3, 4096),
            max_wave_toks: u(4, 0),
            max_waves: u(5, 2),
            hb_interval: u(6, 512),
            hb_toks: u(7, 64),
        })
    }
}

/// `L17CtrlState` has no `Clone`; all its fields are public.
fn copy_l17(s: &L17CtrlState) -> L17CtrlState {
    L17CtrlState {
        ema_delta: s.ema_delta,
        ema_fast: s.ema_fast,
        ema_slow: s.ema_slow,
        ema_inited: s.ema_inited,
        stay_toks: s.stay_toks,
        wave_think_toks: s.wave_think_toks,
        low_cert_streak: s.low_cert_streak,
        gray_stall_toks: s.gray_stall_toks,
        gray_or_stall_3l: s.gray_or_stall_3l,
        basin_lock_toks: s.basin_lock_toks,
        in_heartbeat: s.in_heartbeat,
        in_think: s.in_think,
        dyn_ring: s.dyn_ring,
        dyn_ring_pos: s.dyn_ring_pos,
        dyn_think_seen: s.dyn_think_seen,
        dyn_scale: s.dyn_scale,
        last_basin_cos: s.last_basin_cos,
        last_lm_frac: s.last_lm_frac,
        diag_bucket: s.diag_bucket,
        n_drops: s.n_drops,
        n_spikes: s.n_spikes,
        n_hb_ret: s.n_hb_ret,
        n_hb_pro: s.n_hb_pro,
    }
}

/// A saved engine state at `fed` positions: conv state, sliding-window rings, depth, and the per-call carries.
pub struct Snapshot {
    /// The session it was taken in: `restore` and `splice` refuse it in any other.
    sid: usize,
    fed: usize,
    /// Splices done before it was taken: `restore` refuses it if a later splice edited at or before `fed`.
    gen: usize,
    /// `Engine::snapshot()`: (conv state, sliding-window rings).
    state: (Vec<u8>, Vec<u8>),
    ds_first: usize,
    /// `DSpark::save_ctx`: its draft context rings and `f_rnn` row (empty without DSpark).
    ds_ctx: Vec<Vec<u8>>,
    loops: usize,
    synced: [usize; 6],
    /// The whole L17 / dyn_think state, plus the signal counts outside it.
    think: L17CtrlState,
    hb_started: usize,
    whiteboard_swaps: usize,
    graceful_finishes: usize,
}

impl Snapshot {
    pub fn fed(&self) -> usize {
        self.fed
    }

    pub fn bytes(&self) -> usize {
        self.state.0.len() + self.state.1.len() + self.ds_ctx.iter().map(Vec::len).sum::<usize>()
    }

    pub fn session(&self) -> SessionId {
        SessionId(self.sid)
    }
}

/// One live conversation of an `Inkling` (`new_session`). Session 0 is the one `load` made. Ids are never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionId(pub usize);

/// Everything one conversation owns besides its engine sequence (`SeqState`) and its drafter context (`DsSeq`). The
/// current session's is `Inkling::cur`; a session switch trades all three at once.
struct Sess {
    id: usize,
    /// Most positions this session may hold (its K/V is reserved for them when it is made).
    ctx: usize,
    loops: usize,
    /// `synced[p]`: pass `p` holds K/V for positions `< synced[p]`. Passes below `loops` are always synced to `fed`.
    synced: [usize; 6],
    think: L17CtrlState,
    /// Fed tokens, position by position.
    hist: Vec<u32>,
    sam: DualSamDrafter,
    /// Positions `< sam_upto` have been observed by the SAM drafter.
    sam_upto: usize,
    /// Length of the first prefill, kept as the SAM's static corpus (the bench's prompt).
    static_len: usize,
    rng: u64,
    /// Whiteboard waves done by the harness; `wave_allowed` is `waves + 1 < max_waves`, as in the bench.
    waves: usize,
    hb_started: usize,
    whiteboard_swaps: usize,
    graceful_finishes: usize,
    /// The `at` of every splice, in order (a snapshot's `gen` indexes it).
    splices: Vec<usize>,
}

impl Sess {
    fn new(id: usize, ctx: usize, loops: usize) -> Sess {
        Sess {
            id,
            ctx,
            loops,
            synced: [0; 6],
            think: L17CtrlState::default(),
            hist: Vec::new(),
            sam: DualSamDrafter::new(6, dspark::DS_MAX_SPEC),
            sam_upto: 0,
            static_len: 0,
            rng: 42,
            waves: 0,
            hb_started: 0,
            whiteboard_swaps: 0,
            graceful_finishes: 0,
            splices: Vec::new(),
        }
    }
}

/// A session off the engine: its state, its engine sequence and its drafter context (`None` without DSpark).
struct Parked {
    sess: Sess,
    seq: SeqState,
    ds: Option<DsSeq>,
}

pub struct Inkling {
    pub eng: Engine,
    pub tk: Tokenizer,
    pub ds: Option<DSpark>,
    use_dspark: bool,
    base_lc: LoopCdCfg,
    base_moe: Option<[VerifyMoeOpt; 7]>,
    think_id: u32,
    text_id: u32,
    end_msg_id: u32,
    spec_k: usize,
    /// The policy's base depth (`init_l`): `SpikeTo4L` returns to it.
    base_loops: usize,
    l17: Option<L17Params>,
    /// Content-addressed blocks for `prefill_cached`, shared by every session (a block's K/V has no position in it).
    zrk: ZeroRopeKvCache,
    /// Most tokens after a splice's edit it recomputes (`EXT` unless `set_splice_seam`).
    seam_cap: usize,
    splice_debug: SpliceDebug,
    /// While a query capture is armed (`capture_next`): the engine's tail-trimming switch to put back after it.
    capture_tail: Option<bool>,
    /// The current session; its sequence is `eng.seq` and its drafter context is in `ds`.
    cur: Sess,
    /// The other sessions by id: `None` for the current one and for dropped ones.
    parked: Vec<Option<Parked>>,
}

/// Probe switches for bisecting `splice`; all off in use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpliceDebug {
    /// Run the whole path for a splice that changes nothing (normally returned at once): it must change nothing.
    pub force: bool,
    /// Write DSpark's moved context rows back without rotating K.
    pub no_ds_rotate: bool,
    /// Leave the moved tail's sliding-window rows out (the ring keeps what the base and the feed left).
    pub no_ring_writeback: bool,
    /// Keep the `f_rnn` the feed left instead of the one from before the splice.
    pub no_frnn_restore: bool,
    /// Keep the conv state the feed left instead of the end state from before the splice.
    pub no_cs_restore: bool,
}

/// What `splice` did. `refed + inserted + seam` tokens were prefilled; `moved` kept their K/V, moved.
#[derive(Clone)]
pub struct Spliced {
    /// Tokens after the edit whose K/V was moved, not computed.
    pub moved: usize,
    pub inserted: usize,
    /// Tokens after the edit recomputed.
    pub seam: usize,
    /// Tokens between the base snapshot and the edit fed again (the state at `at` is not kept otherwise).
    pub refed: usize,
    pub ms: f64,
    /// The last token's logits, when the prefill reached the end (`moved == 0`); else the logits from before the
    /// splice still stand (approximate, as the moved K/V is).
    pub fed: Option<Fed>,
}

/// Where a splice puts things. Old positions `[at + remove, fed)` become `[at + ins, fed_new)`. Of them the first
/// `seam` are recomputed and the rest, `moved_from..fed_new` in the new numbering, keep their K/V, moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplicePlan {
    pub at: usize,
    pub remove: usize,
    pub ins: usize,
    pub fed: usize,
    pub fed_new: usize,
    /// Tokens after the edit: `fed - at - remove`.
    pub rest: usize,
    /// Of them, recomputed: `min(seam_cap, rest)`.
    pub seam: usize,
    /// First new position whose K/V is moved: `at + ins + seam`.
    pub moved_from: usize,
}

impl SplicePlan {
    pub fn new(fed: usize, at: usize, remove: usize, ins: usize, seam_cap: usize) -> Result<SplicePlan, String> {
        if at + remove > fed {
            return Err(format!("splice: [{at}, {}) is past the fed {fed}", at + remove));
        }
        let rest = fed - at - remove;
        let fed_new = at + ins + rest;
        if fed_new == 0 {
            return Err("splice: nothing would be left".into());
        }
        let seam = seam_cap.min(rest);
        Ok(SplicePlan { at, remove, ins, fed, fed_new, rest, seam, moved_from: at + ins + seam })
    }

    pub fn moved(&self) -> usize {
        self.fed_new - self.moved_from
    }

    /// New minus old position of every token after the edit.
    pub fn shift(&self) -> i64 {
        self.ins as i64 - self.remove as i64
    }

    /// The old position of new position `p >= at + ins`.
    pub fn old(&self, p: usize) -> usize {
        p - self.ins + self.remove
    }

    /// The moved positions (new numbering) a ring of `cap` positions holds at the end: the moved part of the last
    /// `cap`. Their old positions are in the last `cap` of the old context, so the old ring still has them.
    pub fn ring_keep(&self, cap: usize) -> Range<usize> {
        self.fed_new.saturating_sub(cap).max(self.moved_from)..self.fed_new
    }
}

/// The first splice in `splices[gen..]` that edited before position `fed`, which a snapshot at `fed` taken after
/// `gen` splices cannot survive.
fn stale_by(splices: &[usize], gen: usize, fed: usize) -> Option<usize> {
    splices[gen.min(splices.len())..].iter().copied().find(|&at| fed > at)
}

/// Bytes of the staging buffer `move_full_rows` copies through.
const MOVE_STAGE_BYTES: usize = 64 << 20;

/// Slots written at depth `loops` (the physical ones, then each extra pass's loop block), as (sliding-window, full).
fn depth_slots(eng: &Engine, loops: usize) -> (Vec<usize>, Vec<usize>) {
    let mut s: Vec<usize> = (0..N_PHYS).collect();
    for pass in 1..loops {
        s.extend((LOOP_START..LOOP_END).map(|ip| slot_of(pass, ip)));
    }
    s.into_iter().partition(|&x| eng.slot_kind[x].0)
}

/// Sliding-window K/V of `slots` at positions `[p0, p0 + n)` (all in the ring), as bytes `[slot][K|V][NKV][n][row]`.
fn read_ring(eng: &Engine, slots: &[usize], p0: usize, n: usize) -> Vec<u8> {
    let row = HD * eng.kvb;
    let buf = eng.kv_swa.borrow();
    let base = buf.contents().as_ptr() as *const u8;
    let mut out = vec![0u8; slots.len() * 2 * NKV * n * row];
    let mut o = 0;
    for &slot in slots {
        let (kb, _, cap) = eng.kv_slot(slot);
        let (kb, cap) = (kb as usize, cap as usize);
        for kvg in 0..2 * NKV {
            for i in 0..n {
                let s = (kb + (kvg * cap + (p0 + i) % cap) * HD) * eng.kvb;
                unsafe { std::ptr::copy_nonoverlapping(base.add(s), out.as_mut_ptr().add(o), row) };
                o += row;
            }
        }
    }
    out
}

/// Write `read_ring` rows at positions `[p0, p0 + n)`.
fn write_ring(eng: &Engine, slots: &[usize], p0: usize, n: usize, rows: &[u8]) {
    let row = HD * eng.kvb;
    assert_eq!(rows.len(), slots.len() * 2 * NKV * n * row);
    let buf = eng.kv_swa.borrow();
    let base = buf.contents().as_ptr() as *mut u8;
    let mut o = 0;
    for &slot in slots {
        let (kb, _, cap) = eng.kv_slot(slot);
        let (kb, cap) = (kb as usize, cap as usize);
        for kvg in 0..2 * NKV {
            for i in 0..n {
                let d = (kb + (kvg * cap + (p0 + i) % cap) * HD) * eng.kvb;
                unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr().add(o), base.add(d), row) };
                o += row;
            }
        }
    }
}

/// Move the full-attention K/V of `slots` from positions `[src, src + n)` to `[dst, dst + n)` with GPU blits. The
/// ranges may overlap: chunks go through a staging buffer, in the order that reads every row before it is written.
fn move_full_rows(eng: &Engine, slots: &[usize], src: usize, dst: usize, n: usize) {
    if n == 0 || src == dst || slots.is_empty() {
        return;
    }
    let row = HD * eng.kvb;
    let cap = eng.full_cap.get();
    assert!(src.max(dst) + n <= cap, "move_full_rows: past the reserved cache");
    // Byte offset of position 0 of every (slot, K|V, group) row block.
    let blocks: Vec<usize> = slots
        .iter()
        .flat_map(|&s| {
            let kb = eng.kv_slot(s).0 as usize;
            (0..2 * NKV).map(move |kvg| (kb + kvg * cap * HD) * eng.kvb)
        })
        .collect();
    let chunk = (MOVE_STAGE_BYTES / (blocks.len() * row)).clamp(1, n);
    let stage = eng.gpu.buffer(blocks.len() * chunk * row);
    let buf = eng.kv_full.borrow();
    let mut offs: Vec<usize> = (0..n).step_by(chunk).collect();
    if dst > src {
        offs.reverse();
    }
    let cb = eng.gpu.cmd();
    for off in offs {
        let bytes = chunk.min(n - off) * row;
        // Two encoders: the second reads the stage the first wrote (Metal orders tracked buffers across encoders).
        for to_stage in [true, false] {
            let b = cb.blitCommandEncoder().expect("blit encoder");
            for (r, &blk) in blocks.iter().enumerate() {
                let (kv_off, st_off) = (blk + (if to_stage { src } else { dst } + off) * row, r * chunk * row);
                unsafe {
                    if to_stage {
                        b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&buf, kv_off, &stage, st_off, bytes);
                    } else {
                        b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&stage, st_off, &buf, kv_off, bytes);
                    }
                }
            }
            b.endEncoding();
        }
    }
    cb.commit();
    cb.waitUntilCompleted();
}

/// What `fork_session_timed` did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Forked {
    /// The source's position, which the new session starts at.
    pub pos: usize,
    /// Bytes copied on the GPU.
    pub bytes: usize,
    /// Making the new session's buffers, as `new_session` does.
    pub alloc_ms: f64,
    /// Encoding, running and waiting for the copy.
    pub copy_ms: f64,
    /// Copying the session state on the host: history and SAM (both grow with the tokens), L17 state, counters.
    pub host_ms: f64,
}

/// Encode with `b` the copy of sequence `src`'s state at `pos` positions into `dst` (a `new_seq`, reserved for at
/// least `pos`, with sliding-window rings of `src`'s size): conv state, tokens, sliding-window rings and verify buffers
/// whole, and the full-attention K/V rows `[0, pos)` of every slot, block by block, since each side has its own
/// capacity. Returns the bytes copied.
fn copy_seq(eng: &Engine, src: &SeqState, dst: &SeqState, pos: usize, b: &ProtocolObject<dyn MTLBlitCommandEncoder>) -> usize {
    let mut bytes = 0;
    let mut copy = |from: &Buf, from_off: usize, to: &Buf, to_off: usize, n: usize| {
        if n > 0 {
            unsafe { b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(from, from_off, to, to_off, n) };
            bytes += n;
        }
    };
    copy(&src.cs, 0, &dst.cs, 0, dst.cs.length());
    copy(&src.toks, 0, &dst.toks, 0, dst.toks.length());
    let (from, to) = (src.kv_swa.borrow(), dst.kv_swa.borrow());
    copy(&from, 0, &to, 0, to.length());
    let row = HD * eng.kvb;
    let (from, to) = (src.kv_full.borrow(), dst.kv_full.borrow());
    let (from_cap, to_cap) = (src.full_cap.get(), dst.full_cap.get());
    assert!(pos <= from_cap.min(to_cap), "copy_seq: {pos} positions past a cache");
    // (slot, K|V, group) row blocks, as `Engine::reserve` lays them out
    let n_full = eng.slot_kind.iter().filter(|k| !k.0).count();
    for blk in 0..n_full * 2 * NKV {
        copy(&from, blk * from_cap * row, &to, blk * to_cap * row, pos * row);
    }
    if let (Some(from), Some(to)) = (&*src.verify_buf.borrow(), &*dst.verify_buf.borrow()) {
        copy(&from.cs_ring, 0, &to.cs_ring, 0, to.cs_ring.length());
        copy(&from.swa_ver, 0, &to.swa_ver, 0, to.swa_ver.length());
        copy(&from.taps, 0, &to.taps, 0, to.taps.length());
    }
    bytes
}

/// What `decode_many` did for one sequence: the tokens emitted (the anchor first), the rows committed (`toks[..fed]` are
/// fed), the verify steps it was in.
struct ManyOut {
    toks: Vec<u32>,
    fed: usize,
    steps: usize,
}

/// Where a `decode_many` run from `p0` that emitted `toks` and committed `fed` rows ends: (first unfed position, the
/// emitted token not fed). Every step commits the row of a token emitted before it, so `fed < toks.len()` but for a
/// stop token a step already on the GPU fed.
fn many_tail(toks: &[u32], fed: usize, p0: usize) -> (usize, Option<u32>) {
    assert!(fed <= toks.len() && !toks.is_empty(), "decode_many: {fed} rows fed for {} tokens", toks.len());
    (p0 + fed, (fed < toks.len()).then(|| toks[toks.len() - 1]))
}

/// `step_many`'s loop, as `dspark::generate_multiseq_plain` with a start, an anchor and a limit per sequence, and
/// `keep(b, token)` deciding after each emitted token whether sequence `b` goes on. Each step verifies every active
/// sequence's anchor in one block and commits its row; greedy, it copies each row's top token into the sequence's next
/// position on the GPU, so two steps stay in flight; sampled, one step, and the CPU draws each token from its row's top
/// 64 with the sequence's RNG. `starts[b]`: (first position, anchor, most tokens counting the anchor). Every cache must
/// hold `p0 + max + 1` positions and have its verify buffers.
///
/// `think` (steering on): sequence `b`'s rows take `think[b]`'s scale, and each emitted token updates `think[b]` as
/// `generate_spec_dense_varloop` does (one token per step). A step's scales follow the step before, so one step is on
/// the GPU at a time; the next is encoded meanwhile as if no sequence stops and no scale changes, and encoded again
/// when one does.
///
/// `hooks[b]`: the adapter hook sequence `b` computes under, or none.
#[allow(clippy::too_many_arguments)]
fn decode_many(
    eng: &Engine,
    seqs: &[&SeqState],
    hooks: &[Option<&PersonaHook>],
    starts: &[(usize, u32, usize)],
    s: &Sampling,
    keep: &mut dyn FnMut(usize, u32) -> bool,
    rngs: &mut [u64],
    mut think: Option<(&ThinkSteerCfg, &mut [DynThink])>,
) -> Vec<ManyOut> {
    let n = seqs.len();
    assert!(n == starts.len() && n == rngs.len() && n == hooks.len() && (1..=8).contains(&n), "decode_many: {n} sequences");
    assert!(think.as_ref().is_none_or(|t| t.1.len() == n), "decode_many: a think state per sequence");
    let greedy = s.temp <= 0.0;
    let steered = think.is_some();
    let depth = if greedy && !steered { 2 } else { 1 };
    let softcap = eng.effective_decode_softcap();
    let no_draft = DraftProposal { tokens: Vec::new(), dists: None };
    let mut out: Vec<ManyOut> = starts.iter().map(|&(_, a, _)| ManyOut { toks: vec![a], fed: 0, steps: 0 }).collect();
    // per sequence: the next position to verify, and its tokens emitted or in flight (both advanced at commit time)
    let mut pos: Vec<usize> = starts.iter().map(|s| s.0).collect();
    let mut queued = vec![1usize; n];
    // the anchor is emitted first, as `generate` emits it
    let mut done: Vec<bool> = starts.iter().enumerate().map(|(b, &(_, a, m))| !keep(b, a) || m <= 1).collect();
    for (st, &(p0, a, _)) in seqs.iter().zip(starts) {
        st.set_tokens(p0, &[a]);
    }
    let next_rows = |done: &[bool], queued: &[usize], pos: &[usize]| -> Vec<(usize, usize)> {
        (0..n).filter(|&b| !done[b] && queued[b] < starts[b].2).map(|b| (b, pos[b])).collect()
    };
    let scales = |think: &Option<(&ThinkSteerCfg, &mut [DynThink])>, rows: &[(usize, usize)]| -> [u32; 8] {
        let mut sc = [0u32; 8];
        if let Some((cfg, dts)) = think {
            for (a, &(b, _)) in rows.iter().enumerate() {
                sc[a] = dts[b].steer(cfg, true).to_bits();
            }
        }
        sc
    };
    let encode = |rows: &[(usize, usize)], sc: [u32; 8]| -> CmdBuf {
        if steered {
            eng.think_steer_scales.set(sc.map(f32::from_bits));
        }
        let jobs: Vec<(&SeqState, usize, usize)> = rows.iter().map(|&(b, p)| (seqs[b], p, 1)).collect();
        let row_hooks: Vec<Option<&PersonaHook>> = rows.iter().map(|&(b, _)| hooks[b]).collect();
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        eng.encode_verify_tokens_dense_multi_hooks(&e, &jobs, &row_hooks, false);
        for (a, &(b, p)) in rows.iter().enumerate() {
            eng.encode_commit_verify_dense_seq(&e, seqs[b], p, 1);
            if greedy {
                eng.encode_verify_top1_to_seq(&e, a, seqs[b], p + 1);
            }
        }
        e.end();
        cb
    };
    let mut inflight: VecDeque<(Vec<(usize, usize)>, CmdBuf)> = VecDeque::new();
    // steered: the next step, encoded while one runs (its rows, its scales)
    type Step = (Vec<(usize, usize)>, [u32; 8], CmdBuf);
    let mut ahead: Option<Step> = None;
    loop {
        while inflight.len() < depth {
            let rows = next_rows(&done, &queued, &pos);
            if rows.is_empty() {
                break;
            }
            let sc = scales(&think, &rows);
            let cb = match ahead.take() {
                Some((r, asc, cb)) if r == rows && asc == sc => cb,
                _ => encode(&rows, sc),
            };
            cb.commit();
            for &(b, _) in &rows {
                pos[b] += 1;
                queued[b] += 1;
            }
            inflight.push_back((rows, cb));
        }
        let Some((rows, cb)) = inflight.pop_front() else { break };
        if steered {
            let next = next_rows(&done, &queued, &pos);
            if !next.is_empty() {
                let sc = scales(&think, &next);
                let cb = encode(&next, sc);
                ahead = Some((next, sc, cb));
            }
        }
        cb.waitUntilCompleted();
        // one step in flight (sampled or steered), so the block's top-64 rows are still this step's
        let top = if greedy && !steered { Vec::new() } else { eng.read_verify_topk(rows.len()) };
        for (a, &(b, p)) in rows.iter().enumerate() {
            out[b].fed += 1;
            out[b].steps += 1;
            // a step encoded before this sequence's stop was seen: it fed the stop token, its prediction is discarded
            if done[b] {
                continue;
            }
            let tok = if greedy {
                seqs[b].token_at(p + 1)
            } else {
                let rows1 = &top[a..a + 1];
                let o = verify_draft_topk_with_policy_masked(
                    rows1, &no_draft, s.temp, s.top_p, s.top_k, softcap, AcceptPolicy::exact(), 0, &mut rngs[b],
                );
                seqs[b].set_tokens(p + 1, &[o.next_token]);
                o.next_token
            };
            out[b].toks.push(tok);
            if let Some((cfg, dts)) = think.as_mut() {
                dts[b].observe(cfg, true, tok, dspark::low_margin(&top[a]));
            }
            if !keep(b, tok) || out[b].toks.len() >= starts[b].2 {
                done[b] = true;
            }
            if let Some((cfg, dts)) = think.as_mut() {
                dts[b].retune(cfg);
            }
        }
    }
    if steered {
        eng.think_steer_scales.set([0.0; 8]);
    }
    out
}

/// The result of a prefill: the next position's logits, kept so the first token can be chosen later.
#[derive(Clone)]
pub struct Fed {
    /// GPU argmax of the logits.
    pub greedy: u32,
    pub logits: Vec<f32>,
    pub ms: f64,
}

/// Default size of the in-memory paste cache (the bench's).
pub const ZRK_CACHE_BYTES: usize = 1536 * 1024 * 1024;
/// Shortest block `prefill_cached` pastes or stores (the old path stores no segment under 64 tokens).
pub const MIN_PASTE_TOKS: usize = 64;

/// What `prefill_cached` did with each token: `pasted + packed + prefilled == toks.len()`.
#[derive(Clone)]
pub struct Pasted {
    /// The last token's logits, as `prefill` returns them; `ms` covers the whole call.
    pub fed: Fed,
    /// Tokens whose K/V came from the cache.
    pub pasted: usize,
    /// Tokens computed at the pack depth in the live context (a miss).
    pub packed: usize,
    /// Whether the packed block went into the cache (`false` when it is larger than the cache).
    pub stored: bool,
    /// Tokens prefilled at the current depth: the last one, or all of them when the cache cannot be used.
    pub prefilled: usize,
}

/// What `paste_ranges` fed: the ranges' tokens, in order.
#[derive(Clone, Debug)]
pub struct PastedRanges {
    pub toks: Vec<u32>,
    pub ms: f64,
}

/// Map the slot-0 keys of the `.zrk` blocks at `paths` (a memory bank's slabs, in order) for `Inkling::score_last` and
/// `Inkling::paste_ranges`.
pub fn bank_keys<P: AsRef<std::path::Path>>(paths: &[P]) -> Result<BankKeys, String> {
    BankKeys::open(paths)
}

const L17_ASSET: &str = "varloop_think_effort_l17.f32";

fn l17_path() -> Result<String, String> {
    if let Ok(v) = std::env::var("ERISINKY_VARLOOP_L17") {
        if !v.is_empty() && std::path::Path::new(&v).exists() {
            return Ok(v);
        }
    }
    let here = env!("CARGO_MANIFEST_DIR");
    for c in [format!("{here}/assets/{L17_ASSET}"), format!("{here}/models/{L17_ASSET}")] {
        if std::path::Path::new(&c).exists() {
            return Ok(c);
        }
    }
    Err(format!("{L17_ASSET} not found (set ERISINKY_VARLOOP_L17)"))
}

/// Same values as the private `varloop_bench::preset_ws5p`.
pub fn preset_ws5p(pass0_top2: bool) -> [VerifyMoeOpt; 7] {
    let m = |mass_pct: u8, pin_k: u8| VerifyMoeOpt {
        topk: 0, budget: 0, pin_k, mass_pct, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0,
    };
    let p0 = if pass0_top2 {
        VerifyMoeOpt { topk: 2, budget: 0, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 }
    } else {
        m(75, 4)
    };
    [m(85, 4), p0, m(70, 3), m(70, 3), m(75, 3), m(80, 4), m(85, 4)]
}

fn is_harness_flag(f: &str) -> bool {
    const NAMES: &[&str] = &[
        "tool", "fast_emit", "swe_pi", "swe_oracle", "swe_sheriff", "swe_dyn_cap", "exec_cap", "wave",
        "ramp", "frontload", "sample_check",
    ];
    let name = f.split(':').next().unwrap_or(f);
    NAMES.contains(&name)
}

impl Inkling {
    /// Load model, tokenizer and DSpark as `varloop-bench` does, then apply `cfg.policy`.
    pub fn load(cfg: &LoadCfg) -> Result<(Inkling, PolicyInfo), String> {
        if !std::path::Path::new(&cfg.model).exists() {
            return Err(format!("model not found: {}", cfg.model));
        }
        let ctx = cfg.ctx.max(EXT).div_ceil(64) * 64;
        let eng = Engine::load_with_passes(&cfg.model, ctx, false, Some(5));
        // Pin the K/V buffers at their final size: the sliding-window rings so `snapshot`/`restore` always copy the
        // same layout, the full-attention rows so no feed ever regrows them. A regrow allocates a new buffer and
        // copies every position before it (~48 KB each): 3.3 GB at 68K, on every paste that crosses the capacity.
        eng.reserve(eng.max_ctx, false);
        let tk = Tokenizer::load(&eng.g);
        let ds = match &cfg.dspark {
            Some(p) => Some(DSpark::load(&eng, p, ctx, true)?),
            None => None,
        };
        let one = |lit: &str| tk.encode(lit, true).last().copied().unwrap_or(0);
        let (think_id, text_id, end_msg_id) = (one("<|content_thinking|>"), one("<|content_text|>"), one("<|end_message|>"));
        let mut ink = Inkling {
            cur: Sess::new(0, eng.max_ctx, 1),
            parked: vec![None],
            eng,
            tk,
            ds,
            use_dspark: false,
            base_lc: LoopCdCfg::off(),
            base_moe: None,
            think_id,
            text_id,
            end_msg_id,
            spec_k: 0,
            base_loops: 1,
            l17: None,
            zrk: ZeroRopeKvCache::new(ZRK_CACHE_BYTES),
            seam_cap: EXT,
            splice_debug: SpliceDebug::default(),
            capture_tail: None,
        };
        let info = ink.apply_policy(&cfg.policy)?;
        Ok((ink, info))
    }

    /// Engine-level part of `varloop_bench::configure_turbo` plus the base depth. Call before the first prefill.
    pub fn apply_policy(&mut self, policy: &str) -> Result<PolicyInfo, String> {
        let parts: Vec<&str> = policy.split('+').map(str::trim).filter(|s| !s.is_empty()).collect();
        let base = parts.first().copied().unwrap_or("4L");
        let loops: usize = base
            .trim_end_matches('L')
            .parse()
            .map_err(|_| format!("unsupported policy base `{base}` (only fixed `<n>L`)"))?;
        let flags = &parts[1.min(parts.len())..];
        let eng = &self.eng;
        let mut info = PolicyInfo { loops: loops.clamp(1, eng.max_passes), ..Default::default() };
        let mut applied = |f: &str| info.applied.push(f.to_string());

        if flags.iter().any(|&f| matches!(f, "dnq4" | "full" | "full_safe")) {
            if eng.dn_q4.borrow().is_none() {
                eng.init_moe_down_q4_opts(true, true, None, None);
            } else if let Some(ref mut v) = *eng.dn_q4.borrow_mut() {
                v.active = true;
            }
        } else if let Some(ref mut v) = *eng.dn_q4.borrow_mut() {
            v.active = false;
        }

        if flags.iter().any(|&f| matches!(f, "ws5p" | "full")) {
            eng.per_pass_moe.set(Some(preset_ws5p(true)));
        } else if flags.iter().any(|&f| matches!(f, "ws5p_safe" | "full_safe")) {
            eng.per_pass_moe.set(Some(preset_ws5p(false)));
        } else {
            eng.per_pass_moe.set(None);
        }

        let want_dyn = flags.iter().any(|&f| f == "dyn_think" || f.starts_with("dyn_think:"));
        let want_coda = want_dyn || flags.iter().any(|&f| f == "coda" || f.starts_with("coda:"));
        if want_coda {
            let (scale, extend) = if want_dyn {
                flags
                    .iter()
                    .find_map(|&f| f.strip_prefix("dyn_think:"))
                    .map(|rest| {
                        let p: Vec<&str> = rest.split(':').collect();
                        (
                            p.first().and_then(|v| v.parse().ok()).unwrap_or(2.5),
                            p.get(1).and_then(|v| v.parse().ok()).unwrap_or(-2.0),
                        )
                    })
                    .unwrap_or((2.5, -2.0))
            } else {
                let s = flags.iter().find_map(|&f| f.strip_prefix("coda:").and_then(|v| v.parse().ok())).unwrap_or(5.0);
                (s, 0.0)
            };
            let path = l17_path()?;
            let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
            if bytes.len() != E * 4 {
                return Err(format!("{path}: expected {} bytes, got {}", E * 4, bytes.len()));
            }
            let dir: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            eng.set_think_steer_l17_dir(Some(&dir), false);
            eng.think_steer_cfg.set(ThinkSteerCfg {
                scale,
                think_id: self.think_id,
                end_msg_id: self.end_msg_id,
                text_id: self.text_id,
                dyn_mode: want_dyn,
                extend_scale: extend,
            });
        } else {
            eng.think_steer_cfg.set(ThinkSteerCfg::default());
            eng.think_steer_scales.set([0.0; 8]);
        }

        let mut lc = LoopCdCfg::off();
        for &f in flags {
            let parse2 = |rest: &str, dflt: f32| {
                let p: Vec<&str> = rest.split(':').collect();
                if p.len() >= 2 {
                    (p[0].parse().unwrap_or(99), p[1].parse().unwrap_or(dflt))
                } else {
                    (99, p[0].parse().unwrap_or(dflt))
                }
            };
            if f == "loopcd" {
                lc = LoopCdCfg::hidden(0.25);
                lc.ref_pass = 99;
            } else if let Some(rest) = f.strip_prefix("loopcd:") {
                let (rp, om) = parse2(rest, 0.25);
                lc = LoopCdCfg::hidden(om);
                lc.ref_pass = rp;
            } else if f == "loopcd_adapt" {
                lc = LoopCdCfg::adaptive(0.50, 0.10);
                lc.ref_pass = 99;
                lc.use_coda = false;
            } else if let Some(rest) = f.strip_prefix("loopcd_adapt:") {
                let (rp, om) = parse2(rest, 0.50);
                lc = LoopCdCfg::adaptive(om, 0.10);
                lc.ref_pass = rp;
                lc.use_coda = false;
            }
        }
        eng.set_loopcd(lc);

        let want_ds = flags.contains(&"dspark");
        if want_ds && self.ds.is_none() {
            return Err("policy has +dspark but no DSpark model was loaded".into());
        }
        let mut ignored = Vec::new();
        for &f in flags {
            let engine_flag = matches!(f, "dnq4" | "full" | "full_safe" | "ws5p" | "ws5p_safe" | "dspark" | "loopcd" | "loopcd_adapt" | "dyn_think" | "coda" | "l17_ctrl")
                || ["dyn_think:", "coda:", "loopcd:", "loopcd_adapt:", "l17_ctrl:"].iter().any(|p| f.starts_with(p));
            if engine_flag {
                applied(f);
            } else {
                ignored.push(if is_harness_flag(f) { f.to_string() } else { format!("{f} (unknown)") });
            }
        }
        info.ignored = ignored;
        info.dspark = want_ds;
        self.use_dspark = want_ds;
        // `run_policy_dspark_inner`: l17_ctrl turns the L17 probe on for the whole run.
        self.l17 = flags.iter().find_map(|&f| L17Params::parse(f));
        if self.l17.is_some() && !want_ds {
            return Err("l17_ctrl needs +dspark (its events come from generate_spec_dense_varloop)".into());
        }
        self.eng.enable_l17_probe(self.l17.is_some());
        self.base_loops = info.loops;
        self.base_lc = self.eng.loopcd_cfg();
        self.base_moe = self.eng.per_pass_moe.get();
        self.cur.loops = info.loops;
        self.apply_loops(info.loops);
        Ok(info)
    }

    // ----------------------------------------------------------------------------------------------- tokenizer

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tk.encode(text, parse_special)
    }

    /// The id of one special token literal (`<|end_message|>`), or `None` if it is not exactly one special token.
    pub fn special(&self, literal: &str) -> Option<u32> {
        match self.tk.encode(literal, true).as_slice() {
            [id] if self.tk.is_special(*id) => Some(*id),
            _ => None,
        }
    }

    pub fn decode(&self, toks: &[u32]) -> String {
        let bytes: Vec<u8> = toks.iter().flat_map(|&t| self.tk.decode_bytes(t)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn eos(&self) -> u32 {
        self.tk.eos
    }

    // ----------------------------------------------------------------------------------------------- state

    pub fn fed(&self) -> usize {
        self.cur.hist.len()
    }

    /// The current session's context (the engine's for session 0).
    pub fn max_ctx(&self) -> usize {
        self.cur.ctx
    }

    pub fn loops(&self) -> usize {
        self.cur.loops
    }

    pub fn reseed(&mut self, seed: u64) {
        self.cur.rng = if seed == 0 { 42 } else { seed };
    }

    /// `apply_loops` of `run_policy_dspark_inner`: below 3 loops LoopCD is off and ws5p falls back to its safe preset.
    fn apply_loops(&self, n: usize) {
        self.eng.set_loops(n);
        if n < 3 {
            self.eng.set_loopcd(LoopCdCfg::off());
            if self.base_moe.is_some() {
                self.eng.per_pass_moe.set(Some(preset_ws5p(false)));
            }
        } else {
            self.eng.set_loopcd(self.base_lc);
            self.eng.per_pass_moe.set(self.base_moe);
        }
    }

    /// Change depth. Raising it first mirrors the K/V and conv state the new passes missed (`sync_to_target`) and
    /// restarts the L17 stay counters (`on_depth_switch`), as the bench does on its raises (L17 spike, tool result).
    /// A token emitted at the old depth and not yet fed must then be prefilled at the new depth, as the bench does
    /// after every depth change (varloop_bench.rs:2203-2218): the caller's job (`InklingModel::set_loops`).
    pub fn set_loops(&mut self, n: usize) {
        let n = n.clamp(1, self.eng.max_passes);
        if n > self.cur.loops {
            self.cur.think.on_depth_switch();
        }
        let fed = self.fed();
        let cur = self.cur.loops;
        for p in 0..cur.min(6) {
            self.cur.synced[p] = fed;
        }
        for p in cur..n.min(6) {
            let from = self.cur.synced[p];
            self.eng.mirror_pass_kv_cs_range(from, fed.saturating_sub(from), p - 1, p + 1, true);
            self.cur.synced[p] = fed;
        }
        self.cur.loops = n;
        self.apply_loops(n);
    }

    fn update_think(&mut self, toks: &[u32]) {
        for &t in toks {
            if t == self.think_id {
                self.cur.think.in_think = true;
                self.cur.think.dyn_ring = [false; 64];
                self.cur.think.dyn_ring_pos = 0;
                self.cur.think.dyn_think_seen = 0;
                self.cur.think.dyn_scale = 0.0;
            } else if t == self.text_id || t == self.end_msg_id {
                self.cur.think.in_think = false;
                self.cur.think.dyn_scale = 0.0;
            }
        }
    }

    // ----------------------------------------------------------------------------------------------- sessions

    pub fn current(&self) -> SessionId {
        SessionId(self.cur.id)
    }

    /// The live sessions, by id.
    pub fn sessions(&self) -> Vec<SessionId> {
        (0..self.parked.len()).filter(|&i| i == self.cur.id || self.parked[i].is_some()).map(SessionId).collect()
    }

    /// A new, empty session of up to `ctx` positions (rounded as `load` rounds the engine's, at most the engine's). It
    /// gets its own K/V cache, reserved now (at 5 passes ~48 KiB per position plus the sliding-window rings), its own
    /// conv state and verify buffers and, with DSpark, its own drafter context (~142 MiB). It starts at the policy's
    /// depth with the default seed; the current session stays current.
    pub fn new_session(&mut self, ctx: usize) -> Result<SessionId, String> {
        if self.eng.tier_on() {
            return Err("new_session: not with the K/V disk tier".into());
        }
        let ctx = ctx.max(EXT).div_ceil(64) * 64;
        if ctx > self.eng.max_ctx {
            return Err(format!("new_session: {ctx} positions > the engine's {}", self.eng.max_ctx));
        }
        let seq = self.new_seq(ctx);
        let ds = self.ds.as_ref().map(|d| d.new_seq(&self.eng));
        let id = self.parked.len();
        self.parked.push(Some(Parked { sess: Sess::new(id, ctx, self.base_loops), seq, ds }));
        Ok(SessionId(id))
    }

    /// A new session holding a copy of `from`'s state at its position: as `new_session(ctx)` makes one (`ctx` at least
    /// `from`'s position), then on the GPU its conv state, tokens, sliding-window rings, verify buffers, full-attention
    /// K/V `[0, fed)` and, with DSpark, the drafter's context rings; on the host the `f_rnn` row and `from`'s depth,
    /// synced passes, L17 / dyn_think state, history, SAM, RNG and counters. Its snapshots are not copied: they stay `from`'s, and the new session
    /// starts with no splices. `from` may be current or parked; the current session stays current. The two are
    /// independent from here on.
    pub fn fork_session(&mut self, from: SessionId, ctx: usize) -> Result<SessionId, String> {
        self.fork_session_timed(from, ctx).map(|(id, _)| id)
    }

    /// `fork_session`, with what it cost.
    pub fn fork_session_timed(&mut self, from: SessionId, ctx: usize) -> Result<(SessionId, Forked), String> {
        if self.eng.tier_on() {
            return Err("fork_session: not with the K/V disk tier".into());
        }
        if self.capture_tail.is_some() {
            return Err("fork_session: a query capture is armed (score_last or capture_free first)".into());
        }
        let pos = self.sess(from.0).ok_or_else(|| format!("fork_session: no session {}", from.0))?.hist.len();
        let ctx = ctx.max(EXT).div_ceil(64) * 64;
        if ctx > self.eng.max_ctx {
            return Err(format!("fork_session: {ctx} positions > the engine's {}", self.eng.max_ctx));
        }
        if ctx < pos {
            return Err(format!("fork_session: {ctx} positions < session {}'s {pos}", from.0));
        }
        let t0 = Instant::now();
        let seq = self.new_seq(ctx);
        let mut ds = self.ds.as_ref().map(|d| d.new_seq(&self.eng));
        let alloc_ms = t0.elapsed().as_secs_f64() * 1e3;
        let src = self.seq_of(from.0);
        let (swa, new_swa) = (src.kv_swa.borrow().length(), seq.kv_swa.borrow().length());
        if swa != new_swa {
            return Err(format!("fork_session: sliding-window rings of {swa} and {new_swa} bytes"));
        }
        let t1 = Instant::now();
        let cb = self.eng.gpu.cmd();
        let b = cb.blitCommandEncoder().expect("blit encoder");
        let mut bytes = copy_seq(&self.eng, src, &seq, pos, &b);
        if let (Some(d), Some(to)) = (self.ds.as_ref(), ds.as_mut()) {
            // the current session's drafter context is the drafter's own; a parked one's is in its `DsSeq`
            let from_ds = if from.0 == self.cur.id {
                None
            } else {
                Some(self.parked[from.0].as_ref().and_then(|p| p.ds.as_ref()).expect("a parked session's drafter context"))
            };
            bytes += d.copy_seq(from_ds, to, &b);
        }
        b.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let copy_ms = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        let s = self.sess(from.0).expect("checked above");
        let id = self.parked.len();
        let sess = Sess {
            id,
            ctx,
            loops: s.loops,
            synced: s.synced,
            think: copy_l17(&s.think),
            hist: s.hist.clone(),
            sam: s.sam.clone(),
            sam_upto: s.sam_upto,
            static_len: s.static_len,
            rng: s.rng,
            waves: s.waves,
            hb_started: s.hb_started,
            whiteboard_swaps: s.whiteboard_swaps,
            graceful_finishes: s.graceful_finishes,
            // a snapshot's `gen` indexes its own session's list, and no snapshot of this one exists yet
            splices: Vec::new(),
        };
        let host_ms = t2.elapsed().as_secs_f64() * 1e3;
        self.parked.push(Some(Parked { sess, seq, ds }));
        Ok((SessionId(id), Forked { pos, bytes, alloc_ms, copy_ms, host_ms }))
    }

    /// A new engine sequence with its K/V reserved for `ctx` positions.
    fn new_seq(&mut self, ctx: usize) -> SeqState {
        let mut seq = self.eng.new_seq();
        // `reserve` sizes the engine's sequence: the new one, swapped in for it.
        std::mem::swap(&mut self.eng.seq, &mut seq);
        self.eng.reserve(ctx, false);
        std::mem::swap(&mut self.eng.seq, &mut seq);
        seq
    }

    /// Make `id` the current session: every other call acts on it from now on. The session state, the engine sequence
    /// and the drafter rings are traded by pointer, DSpark's `f_rnn` row (4.5 KiB) by copy; then the session's depth is
    /// set on the engine. Nothing else is per session: policy, spec K, splice settings and the paste cache are shared.
    pub fn switch(&mut self, id: SessionId) -> Result<(), String> {
        if id.0 == self.cur.id {
            return Ok(());
        }
        if self.capture_tail.is_some() {
            return Err("switch: a query capture is armed (score_last or capture_free first)".into());
        }
        if self.eng.tier_on() {
            return Err("switch: not with the K/V disk tier".into());
        }
        let mut p = self.parked.get_mut(id.0).and_then(Option::take).ok_or_else(|| format!("switch: no session {}", id.0))?;
        std::mem::swap(&mut self.cur, &mut p.sess);
        std::mem::swap(&mut self.eng.seq, &mut p.seq);
        self.eng.invalidate_far_kpack();
        if let (Some(ds), Some(d)) = (self.ds.as_mut(), p.ds.as_mut()) {
            ds.swap_seq(d);
        }
        let out = p.sess.id;
        self.parked[out] = Some(p);
        self.apply_loops(self.cur.loops);
        Ok(())
    }

    /// Drop a session that is not current, freeing its K/V cache and drafter context.
    pub fn drop_session(&mut self, id: SessionId) -> Result<(), String> {
        if id.0 == self.cur.id {
            return Err(format!("drop_session: session {} is current", id.0));
        }
        match self.parked.get_mut(id.0).and_then(Option::take) {
            Some(_) => Ok(()),
            None => Err(format!("drop_session: no session {}", id.0)),
        }
    }

    fn sess(&self, id: usize) -> Option<&Sess> {
        if id == self.cur.id {
            Some(&self.cur)
        } else {
            self.parked.get(id)?.as_ref().map(|p| &p.sess)
        }
    }

    fn seq_of(&self, id: usize) -> &SeqState {
        if id == self.cur.id {
            &self.eng.seq
        } else {
            &self.parked[id].as_ref().expect("a live session").seq
        }
    }

    /// Decode `jobs` together: each a session and its anchor, sitting unfed at that session's `fed()` as `generate`
    /// takes it. Up to `max` tokens each (the anchor counted, as in `generate`). `on_token` sees every emitted token
    /// with its session (each session's in order, the anchor first, as `generate`'s); a session stops right after
    /// `eos()` or a token `on_token` returns false for. One `GenOut` per job, in order, with the whole call's `wall_ms`.
    /// The current session stays current.
    ///
    /// - One job: that session alone on the single path, `generate` (DSpark when the policy has it).
    /// - Several (at most 8, all at the same depth): one token per session per step through one multi-sequence dense
    ///   verify block, no drafter; greedy keeps two steps in flight. Refused while the engine runs a feature that
    ///   verify does not (`Engine::multi_verify_blocker`: LoopCD-Logits, an expert budget) or a query capture is
    ///   armed.
    /// - Several sessions run under no adapter: refused while the engine holds a hook (`Engine::persona`), which would
    ///   put every session under it. `step_many_with` takes each session's hook.
    /// - With think steering (coda, dyn_think), each session's rows take its own scale and every token updates its own
    ///   `think` state as `generate` does, one token per step: the same tokens as that session's T = 1 verify chain
    ///   with dyn_think. One step is on the GPU at a time (the next is encoded meanwhile), so a stop is never fed by a
    ///   step in flight.
    /// - Sampled (`temp > 0`), each token is drawn from its row's top 64 with the session's RNG, as the batched path
    ///   does, not from the full logits as `generate` does.
    /// - A session that stops while its next step is already on the GPU (greedy) has its last token fed by that step:
    ///   its `GenOut` has `pending: None` and the prediction after it in `next`, as `generate` reports a fed last token.
    /// - The drafter does not see these tokens: a DSpark session's next `generate` drafts without context until it has
    ///   ingested its own again (same output, fewer accepted drafts for about a window).
    pub fn step_many(
        &mut self,
        jobs: &[(SessionId, u32)],
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(SessionId, u32) -> bool,
    ) -> Result<Vec<GenOut>, String> {
        if jobs.len() > 1 && self.eng.persona.borrow().is_some() {
            return Err("step_many: the engine holds an adapter hook; pass each session's to step_many_with".into());
        }
        self.step_many_in(jobs, &vec![None; jobs.len()], max, s, on_token)
    }

    /// `step_many` with each job's adapter: `(session, anchor, hook)`, the session computing under `hook` (a LoRA
    /// persona hook kept outside the engine, as a harness's adapter pool keeps them) or under none. Each session's
    /// tokens are those of its T = 1 verify chain under its own hook. Sessions under the same hook, placed next to
    /// each other, share its dispatches.
    ///
    /// Refused (`Err`, before anything runs) besides as `step_many`:
    /// - while the engine holds a hook (`Engine::persona`): every hook is passed per job (take the engine's out);
    /// - one job with a hook: one job runs `generate`, which computes under the engine's hook (put it there and call
    ///   `step_many`);
    /// - a hook that merges a router LoRA in a block with another hook or none: the multi verify routes all of a
    ///   block's rows in one dispatch, under one parameter buffer.
    pub fn step_many_with(
        &mut self,
        jobs: &[(SessionId, u32, Option<&PersonaHook>)],
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(SessionId, u32) -> bool,
    ) -> Result<Vec<GenOut>, String> {
        if self.eng.persona.borrow().is_some() {
            return Err("step_many_with: the engine holds an adapter hook; take it out and pass it per job".into());
        }
        if let [(_, _, Some(_))] = jobs {
            return Err("step_many_with: one job runs `generate`, under the engine's hook: put it there and call `step_many`".into());
        }
        let hooks: Vec<Option<&PersonaHook>> = jobs.iter().map(|j| j.2).collect();
        let ptr = |h: &Option<&PersonaHook>| h.map(|h| h as *const PersonaHook);
        if hooks.iter().any(|h| ptr(h) != ptr(&hooks[0])) {
            if let Some(h) = hooks.iter().flatten().find(|h| h.merges_router()) {
                return Err(format!(
                    "step_many_with: adapter `{}` merges a router LoRA, which batches with no other adapter (the multi verify routes a block's rows together)",
                    h.ad0.name
                ));
            }
        }
        let ids: Vec<(SessionId, u32)> = jobs.iter().map(|j| (j.0, j.1)).collect();
        self.step_many_in(&ids, &hooks, max, s, on_token)
    }

    /// `step_many` with job `b` under `hooks[b]` (several jobs; one runs `generate` under the engine's hook).
    fn step_many_in(
        &mut self,
        jobs: &[(SessionId, u32)],
        hooks: &[Option<&PersonaHook>],
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(SessionId, u32) -> bool,
    ) -> Result<Vec<GenOut>, String> {
        let home = self.current();
        let eos = self.eos();
        if max == 0 {
            return Err("step_many: max 0".into());
        }
        match jobs {
            [] => return Ok(Vec::new()),
            [(id, anchor)] => {
                self.switch(*id)?;
                let out = self.generate(*anchor, max, s, &mut |t| on_token(*id, t) && t != eos);
                self.switch(home)?;
                return out.map(|g| vec![g]);
            }
            _ => {}
        }
        if jobs.len() > 8 {
            return Err(format!("step_many: {} sessions; one verify block holds 8", jobs.len()));
        }
        if self.capture_tail.is_some() {
            return Err("step_many: a query capture is armed".into());
        }
        let mut starts = Vec::with_capacity(jobs.len());
        let mut rngs = Vec::with_capacity(jobs.len());
        let mut loops = None;
        for (i, &(id, anchor)) in jobs.iter().enumerate() {
            if jobs[..i].iter().any(|j| j.0 == id) {
                return Err(format!("step_many: session {} twice", id.0));
            }
            let ss = self.sess(id.0).ok_or_else(|| format!("step_many: no session {}", id.0))?;
            if *loops.get_or_insert(ss.loops) != ss.loops {
                return Err("step_many: the sessions run at different depths".into());
            }
            let p0 = ss.hist.len();
            let m = max.min(ss.ctx.saturating_sub(p0 + 16 + 64));
            if m == 0 {
                return Err(format!("step_many: session {} context full at {p0} of {}", id.0, ss.ctx));
            }
            starts.push((p0, anchor, m));
            rngs.push(ss.rng);
        }
        let loops = loops.expect("two jobs or more");
        // The engine's features follow the depth (`apply_loops`): check them at the jobs' depth.
        self.apply_loops(loops);
        if let Some(f) = self.eng.multi_verify_blocker() {
            self.apply_loops(self.cur.loops);
            return Err(format!("step_many: the multi-sequence verify does not run with {f} on"));
        }
        self.eng.ensure_batch(64);
        let ts_cfg = self.eng.think_steer_cfg.get();
        let steered = dspark::think_steer_on(&ts_cfg);
        let mut thinks: Vec<DynThink> = jobs
            .iter()
            .map(|&(id, anchor)| DynThink::start(self.sess(id.0).map(|ss| &ss.think), &ts_cfg, anchor))
            .collect();
        let t0 = Instant::now();
        let outs = {
            let seqs: Vec<&SeqState> = jobs.iter().map(|j| self.seq_of(j.0 .0)).collect();
            for st in &seqs {
                self.eng.ensure_verify_buf_of(st);
            }
            let think = steered.then_some((&ts_cfg, &mut thinks[..]));
            decode_many(&self.eng, &seqs, hooks, &starts, s, &mut |b, t| on_token(jobs[b].0, t) && t != eos, &mut rngs, think)
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut res = Vec::with_capacity(jobs.len());
        for (b, (&(id, _), o)) in jobs.iter().zip(outs).enumerate() {
            self.switch(id)?;
            self.cur.rng = rngs[b];
            res.push(self.commit_many(starts[b].0, o, wall_ms, steered.then_some(&thinks[b])));
        }
        self.switch(home)?;
        Ok(res)
    }

    /// The bookkeeping of a `decode_many` run on the current session from `p0`, as `gen_once` keeps it: history,
    /// synced passes, SAM (each token observed once), `in_think`. `think`: the dyn_think state `decode_many` kept
    /// (steering on), stored as `generate` stores its own (after a step); without it, `in_think` follows the fed tokens.
    fn commit_many(&mut self, p0: usize, o: ManyOut, wall_ms: f64, think: Option<&DynThink>) -> GenOut {
        let (end_pos, pending) = many_tail(&o.toks, o.fed, p0);
        self.cur.hist.extend_from_slice(&o.toks[..o.fed]);
        for p in 0..self.cur.loops.min(6) {
            self.cur.synced[p] = end_pos;
        }
        for (i, &t) in o.toks.iter().enumerate() {
            if p0 + i >= self.cur.sam_upto {
                self.cur.sam.observe_committed(t);
            }
        }
        self.cur.sam_upto = self.cur.sam_upto.max(p0 + o.toks.len());
        match think {
            // as `generate`, which stores nothing for a stop on its anchor
            Some(dt) if o.steps > 0 => dt.store(&mut self.cur.think),
            Some(_) => {}
            None => self.update_think(&o.toks[..o.fed]),
        }
        let next = if pending.is_none() { Some(self.eng.token_at(end_pos)) } else { None };
        let loop_toks = o.toks.len() * self.cur.loops;
        GenOut { toks: o.toks, end_pos, pending, next, steps: o.steps, wall_ms, prefill_ms: 0.0, loop_toks }
    }

    /// Main decodes on its single DSpark path while `riders` ride along, one token each per main step: every verify
    /// block holds main's anchor and drafts and then one row per rider (`dspark::Ride`). `main` and each rider are
    /// (session, anchor) as `step_many` takes them. Main computes under no adapter, each rider under the hook passed
    /// with it (`None`: none), as `step_many_with` takes them. Up to `max` tokens each, the anchor counted. Returns
    /// main's `GenOut`, then one per rider.
    ///
    /// - Main's tokens and steps are `generate`'s: its rows compute as its single verify, its drafter ingests its own
    ///   taps, its SAM observes its tokens. A rider's are its T = 1 verify chain's (as `step_many`'s), its dyn_think per
    ///   row; its drafter does not see them (its next `generate` drafts without context for about a window).
    /// - A rider stops at EOS, at `max` or when `on_token` returns false for it; main goes on. When main stops (the same
    ///   rules), every rider stops with it: each has its last token pending.
    /// - No riders: `step_many` with main alone (`generate`).
    ///
    /// Refused (`Err`, before anything runs): no drafter in the policy, spec K 0 (`AdaptiveK`: its K follows the
    /// verify time, which the riders change) or K + 1 + riders over the block's 8 rows, `+l17_ctrl` (its events change
    /// main's depth inside the call), riders at main's depth not all, a session twice, main's or a rider's context full,
    /// a query capture armed, a feature the multi verify does not run (`Engine::multi_verify_blocker`), the engine
    /// holding an adapter hook (as `step_many` with several jobs: pass each rider's), a rider hook that merges a router
    /// LoRA (main's row is under none, and the multi verify routes a block's rows together).
    pub fn step_ride(
        &mut self,
        main: (SessionId, u32),
        riders: &[(SessionId, u32, Option<&PersonaHook>)],
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(SessionId, u32) -> bool,
    ) -> Result<Vec<GenOut>, String> {
        if riders.is_empty() {
            return self.step_many(&[main], max, s, on_token);
        }
        let (home, eos) = (self.current(), self.eos());
        if max == 0 {
            return Err("step_ride: max 0".into());
        }
        if !self.use_dspark {
            return Err("step_ride: main rides its DSpark verify; the policy has no drafter (step_many batches without one)".into());
        }
        if self.spec_k == 0 {
            return Err("step_ride: spec K 0 (AdaptiveK) follows the verify time, which the riders change; set a fixed K".into());
        }
        if self.spec_k + 1 + riders.len() > 8 {
            return Err(format!("step_ride: K {} + 1 rows for main and {} riders; one verify block holds 8", self.spec_k, riders.len()));
        }
        if self.l17.is_some() {
            return Err("step_ride: +l17_ctrl changes main's depth inside the call".into());
        }
        if self.capture_tail.is_some() {
            return Err("step_ride: a query capture is armed".into());
        }
        if self.eng.persona.borrow().is_some() {
            return Err("step_ride: the engine holds an adapter hook; take it out and pass each rider's".into());
        }
        if let Some(h) = riders.iter().filter_map(|r| r.2).find(|h| h.merges_router()) {
            return Err(format!("step_ride: adapter `{}` merges a router LoRA, which batches with no other adapter (main's row is under none)", h.ad0.name));
        }
        let ms = self.sess(main.0 .0).ok_or_else(|| format!("step_ride: no session {}", main.0 .0))?;
        let (loops, p0) = (ms.loops, ms.hist.len());
        if ms.ctx.saturating_sub(p0 + 16 + 64) == 0 {
            return Err(format!("step_ride: session {} context full at {p0} of {}", main.0 .0, ms.ctx));
        }
        let mut starts = Vec::with_capacity(riders.len());
        let mut rngs = Vec::with_capacity(riders.len());
        for (i, &(id, anchor, _)) in riders.iter().enumerate() {
            if id == main.0 || riders[..i].iter().any(|r| r.0 == id) {
                return Err(format!("step_ride: session {} twice", id.0));
            }
            let ss = self.sess(id.0).ok_or_else(|| format!("step_ride: no session {}", id.0))?;
            if ss.loops != loops {
                return Err("step_ride: a rider runs at another depth than main".into());
            }
            let p0 = ss.hist.len();
            let m = max.min(ss.ctx.saturating_sub(p0 + 16 + 64));
            if m == 0 {
                return Err(format!("step_ride: session {} context full at {p0} of {}", id.0, ss.ctx));
            }
            starts.push((p0, anchor, m));
            rngs.push(ss.rng);
        }
        self.switch(main.0)?;
        // The engine's features follow the depth (`apply_loops`): check them at main's.
        self.apply_loops(self.cur.loops);
        if let Some(f) = self.eng.multi_verify_blocker() {
            self.switch(home)?;
            return Err(format!("step_ride: the multi-sequence verify does not run with {f} on"));
        }
        let ts_cfg = self.eng.think_steer_cfg.get();
        let mut taken: Vec<Parked> = riders.iter().map(|r| self.parked[r.0 .0].take().expect("a parked rider")).collect();
        let on = std::cell::RefCell::new(on_token);
        let t0 = Instant::now();
        let (main_out, ride_out) = {
            for p in &taken {
                self.eng.ensure_verify_buf_of(&p.seq);
            }
            let think = dspark::think_steer_on(&ts_cfg)
                .then(|| (ts_cfg, taken.iter().zip(riders).map(|(p, r)| DynThink::start(Some(&p.sess.think), &ts_cfg, r.1)).collect()));
            let mut keep = |r: usize, t: u32| (*on.borrow_mut())(riders[r].0, t) && t != eos;
            let mut ride = dspark::Ride::new(
                taken.iter().map(|p| &p.seq).collect(),
                riders.iter().map(|r| r.2).collect(),
                &starts,
                rngs,
                think,
                s.temp,
                s.top_p,
                s.top_k,
                &mut keep,
            );
            let g = self.gen_once(main.1, max, s, &mut |t| (*on.borrow_mut())(main.0, t) && t != eos, Some(&mut ride));
            (g, (ride.out, ride.fed, ride.rngs, ride.think))
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        for (r, p) in riders.iter().zip(taken.drain(..)) {
            self.parked[r.0 .0] = Some(p);
        }
        let (mut g, _) = match main_out {
            Ok(x) => x,
            Err(e) => {
                self.switch(home)?;
                return Err(e);
            }
        };
        g.loop_toks = g.toks.len() * loops;
        let mut res = vec![g];
        let (outs, fed, rngs, think) = ride_out;
        for (r, (toks, fed)) in outs.into_iter().zip(fed).enumerate() {
            self.switch(riders[r].0)?;
            self.cur.rng = rngs[r];
            res.push(self.commit_many(starts[r].0, ManyOut { toks, fed, steps: fed }, wall_ms, think.as_ref().map(|t| &t.1[r])));
        }
        self.switch(home)?;
        Ok(res)
    }

    // ----------------------------------------------------------------------------------------------- prefill

    /// Feed all of `toks` at `fed()` with logits at the end, as `varloop-bench` prefills a prompt or a tool result
    /// (`prefill_dense_append_with_dspark`, or `varloop_bench::prefill_append` without DSpark). The first new token
    /// is not chosen here: pass the returned `Fed` to `first_token` with the sampling of the `generate` call.
    pub fn prefill(&mut self, toks: &[u32]) -> Result<Fed, String> {
        let t0 = Instant::now();
        let mut laps = kv_share::Laps::new("prefill");
        let p0 = self.begin_feed(toks.len())?;
        laps.note(|| format!("pos={p0} n={}", toks.len()));
        let fed = self.run_prefill(p0, toks, t0);
        laps.lap("run");
        self.commit_feed(p0, toks);
        laps.lap("commit");
        laps.print();
        Ok(fed)
    }

    /// Feed `toks` at `fed()` like `prefill`, taking the K/V of all but the last token from the content-addressed
    /// cache (`set_kv_cache`) when it holds them, as `kv_share::prefill_or_paste_segmented_with_pack_depth` does for
    /// a `KV_MOUNT` file segment:
    /// - The block is `toks[..n-1]`, keyed by its token hash, `eng.n_slot` and the pack depth
    ///   (`pack_loops` clamped to `1..=loops()`).
    /// - Hit: paste its K/V, sliding-window tail, end conv state and DSpark taps, mirrored up to `loops()`.
    /// - Miss: compute it here, in the live context, at the pack depth, mirror it up, and store it.
    /// - The last token is then prefilled at `loops()` with logits, as `prefill` does. A cached block has no logits
    ///   and leaves DSpark's `f_rnn` alone, so this live token is what `first_token` and `generate` start from.
    ///   It is also why the old path never caches its last segment.
    ///
    /// Without the cache (a `kv8` engine, no DSpark, or a block under `MIN_PASTE_TOKS`), every token is prefilled
    /// as `prefill` would, and `Pasted::prefilled` says so. Bookkeeping (history, synced passes, SAM, dyn_think)
    /// is `prefill`'s, so `generate`, `snapshot`/`restore` and later feeds behave as after a prefill.
    pub fn prefill_cached(&mut self, toks: &[u32], pack_loops: usize) -> Result<Pasted, String> {
        let t0 = Instant::now();
        let mut laps = kv_share::Laps::new("prefill_cached");
        let p0 = self.begin_feed(toks.len())?;
        laps.note(|| format!("pos={p0} n={} loops={}", toks.len(), self.cur.loops));
        laps.lap("begin");
        let body = &toks[..toks.len() - 1];
        let pack = pack_loops.clamp(1, self.cur.loops);
        let (mut pasted, mut packed, mut stored) = (0, 0, false);
        let live = if self.eng.kv8 || !self.use_dspark || body.len() < MIN_PASTE_TOKS {
            toks
        } else {
            let key = (ZeroRopeKvCache::hash_toks(body), self.eng.n_slot, pack);
            laps.lap("hash");
            let in_mem = self.zrk.get(key).is_some();
            let ds = self.ds.as_mut().expect("use_dspark implies a loaded DSpark");
            // The stored tokens are compared, so a hash collision is a miss, never a wrong paste.
            let hit = self.zrk.get_or_load(key).is_some_and(|b| b.toks == body);
            laps.lap("lookup");
            laps.note(|| format!("from={}", if !hit { "miss" } else if in_mem { "mem" } else { "disk" }));
            if hit {
                let blk = self.zrk.get(key).expect("loaded above");
                kv_share::paste_zero_rope_block(&self.eng, ds, blk, p0, self.cur.loops, pack);
                pasted = body.len();
                laps.lap("paste");
            } else {
                let mut rng = 0u64;
                let (_, blk) =
                    kv_share::pack_zero_rope_block(&self.eng, ds, p0, body, self.cur.loops, pack, false, 0.0, 1.0, 1, &mut rng);
                self.zrk.insert(key, blk);
                packed = body.len();
                // `insert` drops a block larger than the cache.
                stored = self.zrk.get(key).is_some();
                laps.lap("pack");
            }
            self.apply_loops(self.cur.loops);
            laps.lap("loops");
            &toks[body.len()..]
        };
        let fed = self.run_prefill(p0 + toks.len() - live.len(), live, t0);
        laps.lap("tail_prefill");
        self.commit_feed(p0, toks);
        laps.lap("commit");
        laps.print();
        Ok(Pasted { fed, pasted, packed, stored, prefilled: live.len() })
    }

    /// Feed `toks` at `fed()` as `prefill_cached` packs a block on a miss, and store nothing: at `pack_loops`
    /// (clamped to `1..=loops()`), mirrored up to `loops()`, DSpark's context K/V ingested (`kv_share::prefill_packed`).
    /// Returns the depth they were fed at.
    ///
    /// No logits and no DSpark `f_rnn`: feed at least one token with `prefill` after it before generating. Without
    /// DSpark nothing packs (as in `prefill_cached`): the tokens are fed at `loops()`. Bookkeeping is `prefill`'s.
    pub fn prefill_packed(&mut self, toks: &[u32], pack_loops: usize) -> Result<usize, String> {
        let t0 = Instant::now();
        let mut laps = kv_share::Laps::new("prefill_packed");
        let p0 = self.begin_feed(toks.len())?;
        let pack = if self.use_dspark { pack_loops.clamp(1, self.cur.loops) } else { self.cur.loops };
        laps.note(|| format!("pos={p0} n={} loops={pack}", toks.len()));
        if self.use_dspark {
            let ds = self.ds.as_mut().expect("use_dspark implies a loaded DSpark");
            let mut rng = 0u64;
            kv_share::prefill_packed(&self.eng, ds, p0, toks, self.cur.loops, pack, false, 0.0, 1.0, 1, &mut rng, None);
            self.apply_loops(self.cur.loops);
        } else {
            self.run_prefill(p0, toks, t0);
        }
        laps.lap("pack");
        self.commit_feed(p0, toks);
        laps.lap("commit");
        laps.print();
        Ok(pack)
    }

    /// Replace the paste cache (default: in memory, `ZRK_CACHE_BYTES`), e.g. with one backed by a `.zrk` directory.
    pub fn set_kv_cache(&mut self, cache: ZeroRopeKvCache) {
        self.zrk = cache;
    }

    pub fn gpu_buf(&self, bytes: usize) -> crate::metal::Buf {
        self.eng.gpu.buffer(bytes)
    }

    // ----------------------------------------------------------------------------------------------- memory banks

    /// Capture the queries of the next `n` positions fed (every full-attention slot), for `score_last`. Tail trimming
    /// is off until then (a trimmed layer computes no queries for most rows). Needs the fp16 K/V and attention path.
    pub fn capture_next(&mut self, n: usize) -> Result<(), String> {
        if self.eng.kv8 || !self.eng.hgemm {
            return Err("query capture needs the fp16 K/V cache and the fp16 attention path".into());
        }
        if n == 0 {
            return Err("capture_next: no positions".into());
        }
        self.capture_tail.get_or_insert(self.eng.tail.get());
        self.eng.tail.set(false);
        self.eng.qcap_alloc_at(self.fed(), n);
        Ok(())
    }

    /// Drop the query capture and put tail trimming back. Every later prefill past the captured positions would
    /// trip the capture's bounds, so `score_last` always ends here.
    pub fn capture_free(&mut self) {
        self.eng.qcap_free();
        if let Some(t) = self.capture_tail.take() {
            self.eng.tail.set(t);
        }
    }

    /// The captured rows of the last `n_last` fed tokens: (capture buffer, its rows, the first row).
    fn captured(&self, n_last: usize) -> Result<(crate::metal::Buf, usize, usize), String> {
        let (buf, ncap) = self.eng.qcap_buf().ok_or("score_last: no query capture (capture_next first)")?;
        let (base, fed) = (self.eng.qcap_base.get(), self.fed());
        if n_last == 0 || fed < base + n_last || fed > base + ncap {
            return Err(format!("score_last: the last {n_last} of {fed} fed are not all in the capture of [{base}, {})", base + ncap));
        }
        Ok((buf, ncap, fed - n_last - base))
    }

    /// Per-page scores (`bank::PAGE` tokens, bank order) of the last `n_last` fed tokens' slot-0 queries (layer 5, pass
    /// 0) over every key of `keys`: each query's exact attention share of each page (softmax over the bank and its
    /// sink), summed over the queries. On the GPU (the CPU when `INK_BANK_CPU` is set). Frees the capture.
    pub fn score_last(&mut self, n_last: usize, keys: &BankKeys) -> Result<Vec<f32>, String> {
        let res = self.captured(n_last).and_then(|(buf, ncap, row0)| {
            if std::env::var_os("INK_BANK_CPU").is_some() {
                Ok(keys.score_cpu(&Self::queries(&buf, ncap, row0, n_last)))
            } else {
                keys.score_gpu(&self.eng, &buf, ncap, row0, n_last)
            }
        });
        self.capture_free();
        res
    }

    /// `score_last` with an explicit `BankIndexMode` (exact fp16 or MSA2 compressed exp-free index), without freeing
    /// the capture if `keep_capture` is true so callers can A/B multiple modes on the identical query capture!
    pub fn score_last_mode(&mut self, n_last: usize, keys: &BankKeys, mode: BankIndexMode, keep_capture: bool) -> Result<Vec<f32>, String> {
        let res = self.captured(n_last).and_then(|(buf, ncap, row0)| {
            keys.score_gpu_mode(&self.eng, &buf, ncap, row0, n_last, mode)
        });
        if !keep_capture {
            self.capture_free();
        }
        res
    }

    /// `score_last` on the GPU and on the CPU, with the milliseconds of each: (gpu, gpu ms, cpu, cpu ms). For checks.
    pub fn score_last_both(&mut self, n_last: usize, keys: &BankKeys) -> Result<(Vec<f32>, f64, Vec<f32>, f64), String> {
        let res = self.captured(n_last).and_then(|(buf, ncap, row0)| {
            let t = Instant::now();
            let gpu = keys.score_gpu(&self.eng, &buf, ncap, row0, n_last)?;
            let gpu_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let cpu = keys.score_cpu(&Self::queries(&buf, ncap, row0, n_last));
            Ok((gpu, gpu_ms, cpu, t.elapsed().as_secs_f64() * 1e3))
        });
        self.capture_free();
        res
    }

    fn queries(buf: &crate::metal::Buf, ncap: usize, row0: usize, n: usize) -> crate::bank::Queries {
        let cap = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const u8, buf.length()) };
        crate::bank::Queries::from_capture(cap, ncap, row0..row0 + n)
    }

    /// Feed token ranges of bank blocks at `fed()`, in order, their K/V pasted from the files, as `prefill_cached`
    /// pastes a whole block:
    /// - full-attention K/V of every row; sliding-window rows from the block's stored tail where it covers them, zero
    ///   elsewhere; the block's end conv state only when the last range ends at its block's end;
    /// - the loop slots of passes above the block's pack depth mirrored up to `loops()`;
    /// - DSpark's context K/V ingested from the block's taps for those rows.
    ///
    /// No logits and no DSpark `f_rnn`: feed at least one live token after it before generating (the caller feeds the
    /// seam live). A whole block pasted this way writes exactly what `prefill_cached`'s paste of it writes.
    ///
    /// By the mount's plan of copies (`mount`); `ERISINKY_PASTE_HOST=1` pastes row by row as before.
    pub fn paste_ranges(&mut self, keys: &BankKeys, ranges: &[(BlockRef, Range<usize>)]) -> Result<PastedRanges, String> {
        let host = std::env::var("ERISINKY_PASTE_HOST").is_ok_and(|v| !v.is_empty() && v != "0");
        self.paste_ranges_by(keys, ranges, host)
    }

    /// A hash per position of DSpark's context K/V over `pos` (`DSpark::ctx_kv_row_hashes`; empty without DSpark). For
    /// checks.
    pub fn dspark_ctx_hashes(&self, pos: Range<usize>) -> Vec<u64> {
        self.ds.as_ref().map_or(Vec::new(), |ds| ds.ctx_kv_row_hashes(pos))
    }

    /// `paste_ranges` by the mount's plan (`mount`), or when `host` per range, row by row (`paste_rows_host`, then the
    /// mirror). Both leave the same bytes. For A/B checks.
    pub fn paste_ranges_by(&mut self, keys: &BankKeys, ranges: &[(BlockRef, Range<usize>)], host: bool) -> Result<PastedRanges, String> {
        let t0 = Instant::now();
        if self.eng.kv8 {
            return Err("paste_ranges: the K/V cache is 8-bit; bank blocks are fp16".into());
        }
        let mut n = 0;
        for (b, r) in ranges {
            let (blk, _) = keys.block(*b)?;
            if r.start > r.end || r.end > blk.toks.len() {
                return Err(format!("paste_ranges: rows {r:?} of block {} ({} rows)", b.0, blk.toks.len()));
            }
            n += r.len();
        }
        let p0 = self.begin_feed(n)?;
        if !host {
            let toks = self.mount(keys, ranges, p0, n)?;
            self.apply_loops(self.cur.loops);
            self.commit_feed(p0, &toks);
            return Ok(PastedRanges { toks, ms: t0.elapsed().as_secs_f64() * 1e3 });
        }
        let loops = self.cur.loops;
        let mut toks = Vec::with_capacity(n);
        let mut pos = p0;
        for (i, (b, r)) in ranges.iter().enumerate() {
            if r.is_empty() {
                continue;
            }
            let (blk, pack) = keys.block(*b)?;
            let pack = pack.clamp(1, loops);
            let mirrored = kv_share::mirrored_slots(&self.eng, loops, pack);
            let keep = |s: usize| !mirrored[s];
            let end_cs = i + 1 == ranges.len() && r.end == blk.toks.len();
            let rows = blk.toks.len();
            for fi in 0..blk.full_kv.len() / (2 * NKV * rows * HD) {
                for kv in 0..2 * NKV {
                    let o = ((fi * 2 * NKV + kv) * rows + r.start) * HD;
                    kv_share::willneed(&blk.full_kv[o..o + r.len() * HD]);
                }
            }
            self.eng.reserve(pos + r.len() + 64, true);
            self.eng.set_tokens(pos, &blk.toks[r.clone()]);
            kv_share::paste_rows_host(&kv_share::KvHost::of(&self.eng), blk, r.start, r.end, pos, &keep, end_cs);
            if pack < loops {
                self.eng.mirror_pass_kv_cs_range(pos, r.len(), pack - 1, loops, end_cs);
            }
            if let Some(ds) = self.ds.as_mut().filter(|_| self.use_dspark && !blk.dspark_taps.is_empty()) {
                ds.ingest_context_kv_host_rows(&self.eng, blk.dspark_taps, rows, r.clone(), pos);
            }
            toks.extend_from_slice(&blk.toks[r.clone()]);
            pos += r.len();
        }
        self.apply_loops(self.cur.loops);
        self.commit_feed(p0, &toks);
        Ok(PastedRanges { toks, ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// The K/V, tokens, conv state and DSpark context of `paste_ranges` at `p0` (`n` rows in all), from one plan of
    /// copies (`kv_share::plan_mount`) out of the blocks' mapped files into `kv_full` and the ring, run on the host on
    /// every core (`run_mount_ops_par`). Against the row-by-row paste it writes the ring only for the mount's last
    /// `swa_cap` positions (every earlier ring row is overwritten by a later range anyway), copies the mirrored slots
    /// from the files as whole runs, and copies in parallel.
    ///
    /// DSpark's taps, tokens and the end conv state (and its mirror) as the row-by-row paste does them. The pages read
    /// are asked for first, one `MADV_WILLNEED` per merged page span. `ERISINKY_PASTE_TIMING=1` prints one
    /// `[paste-timing] mount` line, with page-ins for every step.
    fn mount(&mut self, keys: &BankKeys, ranges: &[(BlockRef, Range<usize>)], p0: usize, n: usize) -> Result<Vec<u32>, String> {
        let mut laps = kv_share::Laps::with_pgin("mount");
        let loops = self.cur.loops;
        let end_cs = ranges.last().is_some_and(|(b, r)| !r.is_empty() && keys.tokens(*b).is_ok_and(|t| r.end == t.len()));
        let ranges: Vec<(BlockRef, Range<usize>)> = ranges.iter().filter(|(_, r)| !r.is_empty()).cloned().collect();
        // Once, before planning: the plan's offsets are in the buffers as they are now.
        self.eng.reserve(p0 + n + 64, true);
        laps.lap("reserve");
        let kv = kv_share::KvHost::of(&self.eng);
        // The block slot each engine slot takes, per pack depth 1..=loops.
        let sources: Vec<Vec<usize>> = (1..=loops).map(|p| kv_share::paste_sources(self.eng.n_slot, loops, p)).collect();
        let packs: Vec<usize> = ranges.iter().map(|(b, _)| keys.block(*b).map(|x| x.1.clamp(1, loops))).collect::<Result<_, _>>()?;
        let parts: Vec<(kv_share::ZrkLayout, Range<usize>, &[usize])> =
            ranges.iter().zip(&packs).map(|((b, r), &pack)| (keys.file(*b).1, r.clone(), &sources[pack - 1][..])).collect();
        let plan = kv_share::plan_mount(&kv, &parts, p0)?;
        laps.lap("plan");
        let ds_on = self.use_dspark && self.ds.is_some();
        // What each block's file gives this mount: the copies' sources and, with DSpark, the taps rows, as page spans.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let row_taps = E * 2;
        let mut reads: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for ((b, r), ops) in ranges.iter().zip(&plan) {
            let rd = reads.entry(b.0).or_default();
            for op in ops {
                if let Some(s) = op.src {
                    if let Some(sc_off) = op.q8_scale_off {
                        let q_bytes = op.len / 2;
                        let rows = q_bytes / HD;
                        rd.push((s, s + q_bytes));
                        rd.push((sc_off, sc_off + rows * 2));
                    } else {
                        rd.push((s, s + op.len));
                    }
                }
            }
            let (blk, _) = keys.block(*b)?;
            if ds_on && !blk.dspark_taps.is_empty() {
                assert_eq!(blk.dspark_taps.len(), 4 * blk.toks.len() * E, "paste_ranges: taps are [4][n_toks][E]");
                let t0 = keys.file(*b).1.taps_off;
                rd.extend((0..4).map(|t| t0 + (t * blk.toks.len() + r.start) * row_taps).map(|s| (s, s + r.len() * row_taps)));
            }
        }
        let spans: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
            reads.into_iter().map(|(b, rd)| (b, kv_share::page_spans(rd, page))).collect();
        let (nspans, span_bytes) = (spans.values().map(Vec::len).sum::<usize>(), spans.values().flatten().map(|s| s.1 - s.0).sum::<usize>());
        laps.lap("spans");
        for (&b, sp) in &spans {
            let file = keys.file(BlockRef(b)).0;
            for &(lo, hi) in sp {
                unsafe { libc::madvise(file.add(lo) as *mut libc::c_void, hi - lo, libc::MADV_WILLNEED) };
            }
        }
        laps.lap("willneed");
        let mut toks = Vec::with_capacity(n);
        let mut pos = p0;
        for (b, r) in &ranges {
            let btoks = &keys.tokens(*b)?[r.clone()];
            self.eng.set_tokens(pos, btoks);
            toks.extend_from_slice(btoks);
            pos += r.len();
        }
        let (copied, zeroed, nops) = plan.iter().flatten().fold((0, 0, 0), |(c, z, k), op| {
            if op.src.is_some() {
                (c + op.len, z, k + 1)
            } else {
                (c, z + op.len, k + 1)
            }
        });
        let jobs: Vec<(*const u8, &[kv_share::MountOp])> =
            ranges.iter().zip(&plan).map(|((b, _), ops)| (keys.file(*b).0, &ops[..])).collect();
        let threads = std::thread::available_parallelism().map_or(8, |t| t.get()).min(16);
        kv_share::run_mount_ops_par(&kv, &jobs, threads);
        laps.lap("copy");
        if let Some(ds) = self.ds.as_mut().filter(|_| ds_on) {
            let mut pos = p0;
            for (b, r) in &ranges {
                let (blk, _) = keys.block(*b)?;
                if !blk.dspark_taps.is_empty() {
                    ds.ingest_context_kv_host_rows(&self.eng, blk.dspark_taps, blk.toks.len(), r.clone(), pos);
                }
                pos += r.len();
            }
        }
        laps.lap("taps");
        let note = format!(
            "ranges={} rows={n} ops={nops} copy_mb={:.1} zero_mb={:.1} spans={nspans} span_mb={:.1} threads={threads}",
            ranges.len(),
            copied as f64 / 1e6,
            zeroed as f64 / 1e6,
            span_bytes as f64 / 1e6
        );
        // The end conv state (no copy above touches `cs`).
        if end_cs {
            let (b, r) = ranges.last().expect("end_cs implies a range");
            let (blk, _) = keys.block(*b)?;
            let cs = self.eng.cs.contents().as_ptr() as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(blk.end_cs.as_ptr(), cs, blk.end_cs.len().min(self.eng.cs.length())) };
            let pack = *packs.last().expect("a range");
            if pack < loops {
                self.eng.mirror_pass_kv_cs_range(p0 + n - r.len(), 0, pack - 1, loops, true);
            }
        }
        laps.lap("cs");
        laps.note(|| note);
        laps.print();
        Ok(toks)
    }

    /// Checks a feed of `n` tokens at `fed()`, resets engine and DSpark at position 0, sets the depth. Returns `fed()`.
    fn begin_feed(&mut self, n: usize) -> Result<usize, String> {
        let p0 = self.fed();
        if n == 0 {
            return Err("prefill: no tokens".into());
        }
        let end = p0 + n;
        if end + 64 > self.cur.ctx {
            return Err(format!("context full: {end} + 64 > {}", self.cur.ctx));
        }
        if p0 == 0 {
            self.eng.reset();
            if let Some(ds) = self.ds.as_mut() {
                ds.reset();
            }
        }
        self.apply_loops(self.cur.loops);
        Ok(p0)
    }

    /// The GPU part of `prefill`: `toks` at `p0` with logits at the end.
    fn run_prefill(&mut self, p0: usize, toks: &[u32], t0: Instant) -> Fed {
        let end = p0 + toks.len();
        // temp 0 here only selects the GPU argmax (written to `token_at(end)`); no sampling and no RNG use.
        let greedy = if self.use_dspark {
            let ds = self.ds.as_mut().expect("use_dspark implies a loaded DSpark");
            let mut rng = 0u64;
            dspark::prefill_dense_append_with_dspark(&self.eng, ds, p0, toks, true, 0.0, 1.0, 1, &mut rng)
                .expect("logits_end prefill returns a token")
        } else {
            let eng = &self.eng;
            let n = toks.len();
            eng.reserve(end + 64, p0 > 0);
            eng.ensure_batch(n.max(64).min(eng.chunk));
            eng.set_tokens(p0, toks);
            let mut off = 0usize;
            while off < n {
                let take = (n - off).min(eng.chunk);
                let last = off + take == n;
                let cb = eng.gpu.cmd();
                eng.encode_prefill(&cb, p0 + off, take, last, last);
                cb.commit();
                cb.waitUntilCompleted();
                off += take;
            }
            eng.token_at(end)
        };
        let logits = self.eng.logits().to_vec();
        if !self.use_dspark {
            self.eng.release_batch();
        }
        Fed { greedy, logits, ms: t0.elapsed().as_secs_f64() * 1e3 }
    }

    /// The bookkeeping of a feed of `toks` at `p0`: history, synced passes, SAM, dyn_think.
    fn commit_feed(&mut self, p0: usize, toks: &[u32]) {
        let end = p0 + toks.len();
        self.cur.hist.extend_from_slice(toks);
        for p in 0..self.cur.loops.min(6) {
            self.cur.synced[p] = end;
        }
        // SAM: the first prefill is the static corpus (the bench's prompt); later feeds are observed in order.
        if p0 == 0 {
            self.cur.sam.clear();
            self.cur.sam.add_static_tokens(toks);
            self.cur.sam.prime_cursors(toks);
            self.cur.static_len = toks.len();
        } else {
            for (i, &t) in toks.iter().enumerate() {
                if p0 + i >= self.cur.sam_upto {
                    self.cur.sam.observe_committed(t);
                }
            }
        }
        self.cur.sam_upto = self.cur.sam_upto.max(end);
        self.update_think(toks);
    }

    /// The first token after a prefill, chosen as `prefill_dense_append_with_dspark` does: the GPU argmax at
    /// temp 0, else `sample_full_logits` on the prefill logits with this session's RNG.
    pub fn first_token(&mut self, fed: &Fed, s: &Sampling) -> u32 {
        if s.temp <= 0.0 {
            fed.greedy
        } else {
            dspark::sample_full_logits(&fed.logits, self.eng.softcap, s.temp, s.top_p, s.top_k, &mut self.cur.rng)
        }
    }

    /// Draft length per verify step: 0 = `AdaptiveK` (what `varloop-bench` uses), `1..=7` = fixed.
    /// `AdaptiveK` scales its cost model by measured GPU verify time (`dspark.rs` `AdaptiveK::observe`), so with 0
    /// the step boundaries, and through dyn_think the output, can vary between identical runs.
    pub fn set_spec_k(&mut self, k: usize) {
        self.spec_k = k.min(dspark::DS_MAX_SPEC);
    }

    // ----------------------------------------------------------------------------------------------- generate

    /// Generate from `anchor` sitting unfed at `fed()`. The anchor is emitted first (`toks[0]`, counted in `max`).
    /// `on_token` returning false stops right after that token; the state is then consistent at `end_pos`.
    ///
    /// With `+l17_ctrl`, `generate_spec_dense_varloop` stops itself on an L17 event; this handles it the way
    /// `run_policy_dspark_inner` does and goes on, so the caller sees one uninterrupted generation:
    /// - `DropTo3L` (also a heartbeat's return): depth 3, `on_depth_switch`.
    /// - `SpikeTo4L` (also a heartbeat's start): back to the policy depth with pass mirroring, `on_depth_switch`.
    /// - `WhiteboardSwap`, `GracefulFinish`: counted only (`l17_counts`); `reset_wave` keeping `in_think`, as the
    ///   bench's docker path does when it declines the wave. The wave itself is harness work.
    ///
    /// After each, the pending token is prefilled at the (new) depth and the next token taken from its logits.
    pub fn generate(
        &mut self,
        anchor: u32,
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenOut, String> {
        let mut acc = GenOut::default();
        let mut anchor = anchor;
        loop {
            let loops = self.cur.loops;
            let (part, ev) = self.gen_once(anchor, max - acc.toks.len(), s, on_token, None)?;
            acc.loop_toks += part.toks.len() * loops;
            acc.toks.extend_from_slice(&part.toks);
            acc.end_pos = part.end_pos;
            acc.pending = part.pending;
            acc.next = part.next;
            acc.steps += part.steps;
            acc.wall_ms += part.wall_ms;
            // An event only fires when neither `on_token` nor `max` stopped the step (dspark.rs:2437, 2472).
            let Some(pt) = part.pending else { break };
            match ev {
                L17Event::None => break,
                L17Event::DropTo3L => {
                    if self.cur.loops > 3 {
                        self.set_loops(3);
                    }
                    self.cur.think.on_depth_switch();
                }
                L17Event::SpikeTo4L => {
                    if self.cur.think.in_heartbeat {
                        self.cur.hb_started += 1;
                    }
                    self.set_loops(self.base_loops);
                    self.cur.think.on_depth_switch();
                }
                L17Event::WhiteboardSwap | L17Event::GracefulFinish => {
                    if ev == L17Event::WhiteboardSwap {
                        self.cur.whiteboard_swaps += 1;
                    } else {
                        self.cur.graceful_finishes += 1;
                    }
                    let in_think = self.cur.think.in_think;
                    self.cur.think.reset_wave();
                    self.cur.think.in_think = in_think;
                }
            }
            if acc.toks.len() >= max {
                break;
            }
            let fed = self.prefill(&[pt])?;
            acc.prefill_ms += fed.ms;
            anchor = self.first_token(&fed, s);
        }
        Ok(acc)
    }

    /// The current session's L17 / dyn_think state (what `generate` starts from).
    pub fn l17_state(&self) -> &L17CtrlState {
        &self.cur.think
    }

    /// Counts of the L17 controller since the session start (restored with snapshots).
    pub fn l17_counts(&self) -> L17Counts {
        L17Counts {
            drops: self.cur.think.n_drops,
            spikes: self.cur.think.n_spikes,
            hb_started: self.cur.hb_started,
            hb_ret: self.cur.think.n_hb_ret,
            hb_pro: self.cur.think.n_hb_pro,
            whiteboard_swaps: self.cur.whiteboard_swaps,
            graceful_finishes: self.cur.graceful_finishes,
        }
    }

    /// The harness ran a whiteboard wave: `wave_allowed` becomes `waves + 1 < max_waves`.
    pub fn set_waves(&mut self, waves: usize) {
        self.cur.waves = waves;
    }

    /// The harness saw a new, non-error tool result (`on_fresh_tool` in the bench).
    pub fn l17_fresh_tool(&mut self) {
        self.cur.think.on_fresh_tool();
    }

    fn gen_once(
        &mut self,
        anchor: u32,
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(u32) -> bool,
        ride: Option<&mut dspark::Ride>,
    ) -> Result<(GenOut, L17Event), String> {
        let p0 = self.fed();
        let room = self.cur.ctx.saturating_sub(p0 + 16 + 64);
        let max = max.min(room);
        if max == 0 {
            return Err(format!("context full at {p0} of {}", self.cur.ctx));
        }
        self.apply_loops(self.cur.loops);
        // The anchor was already observed (it is a pending token being continued): re-prime the cursors to just
        // before it, since `generate_spec_dense_varloop` observes its anchor again.
        if self.cur.sam_upto > p0 {
            let tail = &self.cur.hist[p0.saturating_sub(64)..p0];
            self.cur.sam.prime_cursors(tail);
        }
        let t0 = Instant::now();
        let (out, end_pos, pending, steps, ev) = if self.use_dspark {
            let ds = self.ds.as_mut().expect("use_dspark implies a loaded DSpark");
            // Always pass the state so dyn_think carries across calls. Without `+l17_ctrl` the probe is off, so
            // `read_l17_metrics` is `None` and no L17 event can fire.
            let cfg = match self.l17 {
                Some(p) => L17CtrlCfg {
                    drop_delta: p.drop_delta,
                    spike_delta: p.spike_delta,
                    basin_cos: p.basin_cos,
                    min_wave_toks: p.min_wave_toks,
                    max_wave_toks: p.max_wave_toks,
                    wave_allowed: self.cur.waves + 1 < p.max_waves,
                    hb_interval: p.hb_interval,
                    hb_toks: p.hb_toks,
                },
                None => L17CtrlCfg {
                    drop_delta: 0.0,
                    spike_delta: 0.0,
                    basin_cos: 2.0,
                    min_wave_toks: usize::MAX,
                    max_wave_toks: 0,
                    wave_allowed: false,
                    hb_interval: 0,
                    hb_toks: 0,
                },
            };
            self.eng.enable_l17_probe(self.l17.is_some());
            let (out, st) = dspark::generate_spec_dense_varloop(
                &self.eng,
                ds,
                Some(&mut self.cur.sam),
                p0,
                anchor,
                max,
                self.spec_k,
                s.temp,
                s.top_p,
                s.top_k,
                &mut self.cur.rng,
                None,
                None,
                Some((cfg, &mut self.cur.think)),
                ride,
                |t| on_token(t),
            );
            (out, st.end_pos, st.pending_tok, st.steps, st.l17_event)
        } else {
            assert!(ride.is_none(), "ride: main rides its DSpark verify");
            let (o, e, p, n) = self.generate_plain(p0, anchor, max, s, on_token);
            (o, e, p, n, L17Event::None)
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_fed = end_pos - p0;
        self.cur.hist.extend_from_slice(&out[..n_fed]);
        self.cur.sam_upto = p0 + out.len();
        for p in 0..self.cur.loops.min(6) {
            self.cur.synced[p] = end_pos;
        }
        let next = if pending.is_none() { Some(self.eng.token_at(end_pos)) } else { None };
        Ok((GenOut { toks: out, end_pos, pending, next, steps, wall_ms, ..Default::default() }, ev))
    }

    /// Plain decode without DSpark (one token per step).
    fn generate_plain(
        &mut self,
        p0: usize,
        anchor: u32,
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> (Vec<u32>, usize, Option<u32>, usize) {
        let eng = &self.eng;
        eng.reserve(p0 + max + 16, true);
        let greedy = s.temp <= 0.0;
        let mut out = vec![anchor];
        let mut pos = p0;
        let mut cur = anchor;
        let mut steps = 0usize;
        if on_token(anchor) && out.len() < max {
            loop {
                eng.set_tokens(pos, &[cur]);
                let cb = eng.step(pos, true, greedy);
                cb.waitUntilCompleted();
                steps += 1;
                pos += 1;
                cur = if greedy {
                    eng.token_at(pos)
                } else {
                    dspark::sample_full_logits(eng.logits(), eng.softcap, s.temp, s.top_p, s.top_k, &mut self.cur.rng)
                };
                out.push(cur);
                if !on_token(cur) || out.len() >= max {
                    break;
                }
            }
        }
        (out, pos, Some(cur), steps)
    }

    // ----------------------------------------------------------------------------------------------- marks

    /// Save the state at `fed()`: `Engine::snapshot` (conv state + sliding-window rings) plus depth and carries.
    /// Full-attention K/V is positional and only ever written at `>= fed()`, so it needs no copy.
    pub fn snapshot(&self) -> Snapshot {
        let ds_first = self.ds.as_ref().map_or(usize::MAX, |d| d.first_ingested_pos);
        let mut laps = kv_share::Laps::new("snapshot");
        laps.note(|| format!("pos={}", self.fed()));
        let state = self.eng.snapshot();
        laps.lap("engine");
        let ds_ctx = self.ds.as_ref().map_or_else(Vec::new, |d| d.save_ctx(self.cur.ctx));
        laps.lap("dspark");
        laps.note(|| {
            let mb = state.0.len() + state.1.len() + ds_ctx.iter().map(Vec::len).sum::<usize>();
            format!("mb={}", mb >> 20)
        });
        laps.print();
        Snapshot {
            sid: self.cur.id,
            fed: self.fed(),
            gen: self.cur.splices.len(),
            state,
            ds_first,
            ds_ctx,
            loops: self.cur.loops,
            synced: self.cur.synced,
            think: copy_l17(&self.cur.think),
            hb_started: self.cur.hb_started,
            whiteboard_swaps: self.cur.whiteboard_swaps,
            graceful_finishes: self.cur.graceful_finishes,
        }
    }

    /// Return to a snapshot taken on the current history (its `fed` must be `<= fed()`).
    ///
    /// DSpark's draft context K/V rings (those generation can wrap) and its `f_rnn` row come back too, so drafts after
    /// the restore are the drafts of the first time. That matters under dyn_think, which re-evaluates its steering
    /// scale once per verify step (`dspark.rs` ~2441, applied by `set_ts`): different step boundaries would give
    /// different text. `ingested_pos` must equal the next draft position or the draft runs with no context,
    /// so it is reset here.
    pub fn restore(&mut self, s: &Snapshot) -> Result<(), String> {
        if s.fed > self.fed() {
            return Err(format!("snapshot at {} is ahead of the current position {}", s.fed, self.fed()));
        }
        self.check_snapshot(s)?;
        let swa_len = self.eng.kv_swa.borrow().length();
        if swa_len != s.state.1.len() {
            return Err(format!("sliding-window ring resized since the snapshot ({} -> {swa_len})", s.state.1.len()));
        }
        self.eng.restore(&s.state);
        if let Some(ds) = self.ds.as_mut() {
            if !s.ds_ctx.is_empty() {
                ds.restore_ctx(&s.ds_ctx);
            }
            ds.ingested_pos = s.fed;
            ds.first_ingested_pos = if s.fed == 0 { usize::MAX } else { s.ds_first };
        }
        self.cur.loops = s.loops;
        self.cur.synced = s.synced;
        self.apply_loops(s.loops);
        self.cur.think = copy_l17(&s.think);
        self.cur.hb_started = s.hb_started;
        self.cur.whiteboard_swaps = s.whiteboard_swaps;
        self.cur.graceful_finishes = s.graceful_finishes;
        self.cur.hist.truncate(s.fed);
        self.rebuild_sam();
        Ok(())
    }

    fn rebuild_sam(&mut self) {
        let n = self.cur.hist.len();
        let st = self.cur.static_len.min(n);
        self.cur.sam.clear();
        self.cur.sam.add_static_tokens(&self.cur.hist[..st]);
        self.cur.sam.prime_cursors(&self.cur.hist[..st]);
        for &t in &self.cur.hist[st..] {
            self.cur.sam.observe_committed(t);
        }
        self.cur.sam_upto = n;
    }

    /// Whether `restore` would take `s` as far as sessions and splices go: it fails in another session than the one it
    /// was taken in, and when a splice after it edited before its end.
    pub fn check_snapshot(&self, s: &Snapshot) -> Result<(), String> {
        if s.sid != self.cur.id {
            return Err(format!("snapshot of session {} used in session {}", s.sid, self.cur.id));
        }
        match stale_by(&self.cur.splices, s.gen, s.fed) {
            Some(at) => Err(format!("snapshot at {} was taken before a splice at {at}: its state is gone", s.fed)),
            None => Ok(()),
        }
    }

    // ----------------------------------------------------------------------------------------------- splice

    /// Most tokens after a splice's edit to recompute (default `EXT`, the window that saw the edit).
    pub fn set_splice_seam(&mut self, n: usize) {
        self.seam_cap = n;
    }

    /// Probe switches (`SpliceDebug`); default all off.
    pub fn set_splice_debug(&mut self, d: SpliceDebug) {
        self.splice_debug = d;
    }

    /// Replace the `remove` fed tokens at `at` with `insert`, keeping the K/V of what follows instead of recomputing
    /// it. Needs `at + remove <= fed()`.
    ///
    /// - The state at `at` is rebuilt from `base`, a snapshot at or before `at` (`None`: position 0): the engine
    ///   keeps one sliding window and one conv state, at the end, so nothing at `at` survives otherwise. The tokens
    ///   from `base` to `at` are fed again (`Spliced::refed`); with a mark at `at` that is none.
    /// - Then `insert` and the seam, the first `min(seam, rest)` tokens after the edit (`set_splice_seam`), are
    ///   prefilled at the current depth, in one feed.
    /// - The full-attention K/V of the rest is moved on the GPU (Zero-RoPE: no position in it). Its sliding-window
    ///   K/V in the last window and DSpark's context (K rotated by the shift) are moved too, and the end conv state
    ///   and `f_rnn` are kept. That K/V was computed with the old tokens visible: approximate.
    /// - History, synced passes (those above the depth fall back to the base's), SAM (rebuilt), `in_think`, the
    ///   token buffer and DSpark's `ingested_pos` end as after a prefill of the new history.
    ///
    /// Snapshots taken before this at a position after `at` are refused by `restore` from now on.
    pub fn splice(
        &mut self,
        base: Option<&Snapshot>,
        at: usize,
        remove: usize,
        insert: &[u32],
    ) -> Result<Spliced, String> {
        let t0 = Instant::now();
        let plan = SplicePlan::new(self.fed(), at, remove, insert.len(), self.seam_cap)?;
        let dbg = self.splice_debug;
        if remove == 0 && insert.is_empty() && !dbg.force {
            return Ok(Spliced { moved: 0, inserted: 0, seam: 0, refed: 0, ms: 0.0, fed: None });
        }
        if self.eng.tier_on() {
            return Err("splice: not with the K/V disk tier".into());
        }
        let room = plan.fed_new.max(plan.fed) + 64;
        if room > self.cur.ctx {
            return Err(format!("context full: {room} > {}", self.cur.ctx));
        }
        let b_fed = match base {
            Some(s) => {
                self.check_snapshot(s)?;
                if s.fed > at {
                    return Err(format!("splice: base snapshot at {} is after the edit at {at}", s.fed));
                }
                let swa_len = self.eng.kv_swa.borrow().length();
                if swa_len != s.state.1.len() {
                    return Err(format!("sliding-window ring resized since the snapshot ({} -> {swa_len})", s.state.1.len()));
                }
                s.fed
            }
            None => 0,
        };
        let seam_end = at + remove + plan.seam;
        let feed: Vec<u32> =
            self.cur.hist[b_fed..at].iter().chain(insert).chain(&self.cur.hist[at + remove..seam_end]).copied().collect();
        let reaches_end = plan.moved() == 0;
        if feed.is_empty() && reaches_end {
            return Err("splice: cuts the end and computes nothing to take the last logits from; rewind instead".into());
        }
        let shift = plan.shift();
        self.eng.reserve(room, true);
        let (swa_slots, full_slots) = depth_slots(&self.eng, self.cur.loops);

        // 1. Save what the base and the feed overwrite: the moved tail's ring rows and draft context, end states.
        let ring = plan.ring_keep(self.eng.swa_cap.get());
        let ring_rows = read_ring(&self.eng, &swa_slots, plan.old(ring.start), ring.len());
        let cs_end = self.eng.snapshot_cs();
        let ds_saved = match self.ds.as_ref().filter(|_| self.use_dspark) {
            Some(ds) => {
                let rows: Vec<(Range<usize>, Vec<u16>)> = (ds.ctx_caps().iter().enumerate())
                    .map(|(l, &cap)| {
                        let r = plan.ring_keep(cap);
                        let rows = ds.read_ctx_rows(l, plan.old(r.start), r.len());
                        (r, rows)
                    })
                    .collect();
                Some((rows, ds.frnn()))
            }
            None => None,
        };

        // 2. Move the tail's full-attention K/V before the feed can overwrite its old rows.
        move_full_rows(&self.eng, &full_slots, plan.old(plan.moved_from), plan.moved_from, plan.moved());

        // 3. The state at the base. Passes it had not synced are mirrored up, as `set_loops` does on a raise.
        let synced_b = match base {
            Some(s) => {
                self.eng.restore(&s.state);
                if let Some(ds) = self.ds.as_mut().filter(|_| self.use_dspark) {
                    if !s.ds_ctx.is_empty() {
                        ds.restore_ctx(&s.ds_ctx);
                    }
                    ds.ingested_pos = s.fed;
                    ds.first_ingested_pos = if s.fed == 0 { usize::MAX } else { s.ds_first };
                }
                s.synced
            }
            None => {
                self.eng.reset();
                if let Some(ds) = self.ds.as_mut().filter(|_| self.use_dspark) {
                    ds.reset();
                }
                [0; 6]
            }
        };
        for p in 1..self.cur.loops.min(6) {
            if synced_b[p] < b_fed {
                self.eng.mirror_pass_kv_cs_range(synced_b[p], b_fed - synced_b[p], p - 1, p + 1, true);
            }
        }

        // 4. Feed the refed part, the insert and the seam at the current depth.
        self.apply_loops(self.cur.loops);
        let fed = if feed.is_empty() { None } else { Some(self.run_prefill(b_fed, &feed, t0)) };

        // 5. The moved tail's ring rows and draft context at their new positions; the end states back.
        if !dbg.no_ring_writeback {
            write_ring(&self.eng, &swa_slots, ring.start, ring.len(), &ring_rows);
        }
        if !reaches_end && !dbg.no_cs_restore {
            self.eng.restore_cs(&cs_end);
        }
        if let Some((rows, frnn)) = ds_saved {
            let ds = self.ds.as_mut().expect("saved above");
            let rot = if dbg.no_ds_rotate { 0 } else { shift };
            for (l, (r, rows)) in rows.iter().enumerate() {
                ds.write_ctx_rows_shifted(l, r.start, r.len(), rows, rot);
            }
            if !reaches_end && !dbg.no_frnn_restore {
                ds.set_frnn(&frnn);
            }
            ds.ingested_pos = plan.fed_new;
            if ds.first_ingested_pos == usize::MAX {
                ds.first_ingested_pos = 0;
            }
        }

        // 6. Bookkeeping, as after a prefill of the new history.
        let removed: Vec<u32> = self.cur.hist.splice(at..at + remove, insert.iter().copied()).collect();
        self.eng.set_tokens(plan.moved_from, &self.cur.hist[plan.moved_from..]);
        for p in 0..6 {
            self.cur.synced[p] = if p < self.cur.loops { plan.fed_new } else { synced_b[p] };
        }
        if self.cur.static_len > at {
            self.cur.static_len = if self.cur.static_len >= at + remove { self.cur.static_len - remove + insert.len() } else { at + insert.len() };
        }
        self.rebuild_sam();
        self.fix_think(at, insert, &removed);
        self.cur.splices.push(at);
        Ok(Spliced {
            moved: plan.moved(),
            inserted: insert.len(),
            seam: plan.seam,
            refed: at - b_fed,
            ms: t0.elapsed().as_secs_f64() * 1e3,
            fed: if reaches_end { fed } else { None },
        })
    }

    /// `Some(true)` for a thinking opener, `Some(false)` for a text opener or a message end: the tokens
    /// `update_think` acts on.
    fn think_marker(&self, t: u32) -> Option<bool> {
        if t == self.think_id {
            Some(true)
        } else if t == self.text_id || t == self.end_msg_id {
            Some(false)
        } else {
            None
        }
    }

    /// `in_think` follows the last marker in the history. A marker after the edit still decides it; otherwise it now
    /// comes from the inserted tokens, or from before the edit when a removed marker decided it.
    fn fix_think(&mut self, at: usize, insert: &[u32], removed: &[u32]) {
        let after = &self.cur.hist[at + insert.len()..];
        if after.iter().any(|&t| self.think_marker(t).is_some()) {
            return;
        }
        if insert.iter().any(|&t| self.think_marker(t).is_some()) {
            self.update_think(insert);
        } else if removed.iter().any(|&t| self.think_marker(t).is_some()) {
            let last = self.cur.hist[..at].iter().rev().find_map(|&t| self.think_marker(t));
            self.cur.think.in_think = last == Some(true);
            self.cur.think.dyn_scale = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splice_plan_positions() {
        // Remove 1,500 tokens at 200 of 12,000, seam 1,024.
        let p = SplicePlan::new(12_000, 200, 1_500, 0, EXT).unwrap();
        assert_eq!((p.fed_new, p.rest, p.seam, p.moved_from, p.moved()), (10_500, 10_300, 1_024, 1_224, 9_276));
        assert_eq!(p.old(p.moved_from), 200 + 1_500 + 1_024);
        assert_eq!(p.old(p.fed_new - 1), 11_999);
        assert_eq!(p.ring_keep(EXT), 9_476..10_500);
        // Insert 300 at 6,000: the tail moves right.
        let p = SplicePlan::new(12_000, 6_000, 0, 300, EXT).unwrap();
        assert_eq!((p.fed_new, p.shift(), p.moved_from, p.old(p.moved_from)), (12_300, 300, 7_324, 7_024));
        // An edit in the last window: everything after it is recomputed, nothing moves.
        let p = SplicePlan::new(12_000, 11_300, 200, 0, EXT).unwrap();
        assert_eq!((p.seam, p.moved(), p.ring_keep(EXT).len()), (500, 0, 0));
        // Seam 0: the moved part starts right after the insert.
        let p = SplicePlan::new(1_000, 100, 10, 5, 0).unwrap();
        assert_eq!((p.moved_from, p.moved(), p.ring_keep(64)), (105, 890, 931..995));
        assert!(SplicePlan::new(100, 90, 11, 0, EXT).is_err());
        assert!(SplicePlan::new(100, 0, 100, 0, EXT).is_err());
    }

    /// Every moved position a ring keeps had its old position in the old ring, and in the moved range.
    #[test]
    fn splice_ring_rows_come_from_the_old_ring() {
        for (fed, at, remove, ins, seam) in
            [(12_000, 200, 1_500, 0, 1_024), (12_000, 6_000, 0, 300, 64), (3_000, 2_500, 400, 900, 0), (900, 10, 5, 0, 256)]
        {
            let p = SplicePlan::new(fed, at, remove, ins, seam).unwrap();
            for cap in [64, EXT, 32_768] {
                let r = p.ring_keep(cap);
                assert!(r.len() <= cap);
                for q in r {
                    let o = p.old(q);
                    assert!(o >= fed.saturating_sub(cap) && o < fed, "{p:?} cap {cap}: {q} <- {o}");
                    assert!(o >= at + remove + p.seam);
                    assert_eq!(q as i64 - o as i64, p.shift());
                }
            }
        }
    }

    #[test]
    fn snapshots_after_a_splice_point_are_stale() {
        let splices = [5_000, 200];
        // Taken before both splices: valid only at or before the lowest edit.
        assert_eq!(stale_by(&splices, 0, 200), None);
        assert_eq!(stale_by(&splices, 0, 201), Some(200));
        assert_eq!(stale_by(&splices, 0, 6_000), Some(5_000));
        // Taken between them: only the second counts.
        assert_eq!(stale_by(&splices, 1, 4_000), Some(200));
        assert_eq!(stale_by(&splices, 1, 150), None);
        // Taken after both.
        assert_eq!(stale_by(&splices, 2, 9_000), None);
    }

    /// A step commits the row of a token emitted before it: the last token is pending, unless an in-flight step fed
    /// the stop token too.
    #[test]
    fn many_tail_pending_or_fed() {
        assert_eq!(many_tail(&[7, 8, 9], 2, 100), (102, Some(9)));
        assert_eq!(many_tail(&[7, 8, 9], 3, 100), (103, None));
        assert_eq!(many_tail(&[7], 0, 5), (5, Some(7)));
        assert!(std::panic::catch_unwind(|| many_tail(&[7, 8], 3, 0)).is_err());
    }
}
