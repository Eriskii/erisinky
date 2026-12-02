//! Stacked Turbo + VarLoop (1..5) + Adaptive Early-Exit + Native Tool-Call + Mixed-KV LoRA Evaluator.
//!
//! Combines:
//! - Eris v0.2.0 QuaRot Block-32 Hadamard + 12-step MSE `dnQ4` (`-2.37 GiB` VRAM, ~1.5x moe_down)
//! - Eris v0.2.0 Variance-Preserving Stage-Mass MoE Pruning (`renorm_damp = 50%`) extended to 1..5 passes
//! - Our Variable-Loop `emargin:4:5:2.0` (`4L -> 5L`) and zero-replay `adapt5:<m1>:<m4>` (`1L <-> 4L -> 5L`)
//! - Native Inkling-2-Mini / VarLoop built-in `python_exec` tool calling (`+tool`, incremental KV continuation)
//! - Optional `.ilora` Mixed-Depth KV Tolerance adapter (`--eris <path.ilora>`)

use crate::dspark::{self, DSpark};
use crate::engine::{Engine, ThinkSteerCfg, VerifyMoeOpt, E};
use crate::spec::DualSamDrafter;
use crate::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::{HashSet, VecDeque};
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Ported from `inkling-ikv/src/agent.rs` (`dream_12_budget_rust_routing`, ep_071 -> ep_072):
/// Zero-overhead token-quality & novelty drop-off guard for decoupled sliding think/answer budgets.
struct RepetitionGuard {
    window: VecDeque<u32>,
    cap: usize,
    since_check: usize,
    last_loop: bool,
    phase_toks: usize,
    prev_tok: Option<u32>,
    seen_bigrams: HashSet<(u32, u32)>,
    chunk_toks: usize,
    chunk_novel_bigrams: usize,
    low_novelty_streak: usize,
    med_low_novelty_streak: usize,
    quality_dropped: bool,
}

impl RepetitionGuard {
    fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(192),
            cap: 192,
            since_check: 0,
            last_loop: false,
            phase_toks: 0,
            prev_tok: None,
            seen_bigrams: HashSet::with_capacity(512),
            chunk_toks: 0,
            chunk_novel_bigrams: 0,
            low_novelty_streak: 0,
            med_low_novelty_streak: 0,
            quality_dropped: false,
        }
    }

    fn reset(&mut self) {
        self.window.clear();
        self.since_check = 0;
        self.last_loop = false;
        self.phase_toks = 0;
        self.prev_tok = None;
        self.seen_bigrams.clear();
        self.chunk_toks = 0;
        self.chunk_novel_bigrams = 0;
        self.low_novelty_streak = 0;
        self.med_low_novelty_streak = 0;
        self.quality_dropped = false;
    }

    fn push(&mut self, tok: u32) {
        if self.window.len() == self.cap { self.window.pop_front(); }
        self.window.push_back(tok);
        self.since_check += 1;
        self.phase_toks += 1;
        if let Some(prev) = self.prev_tok {
            if self.seen_bigrams.insert((prev, tok)) {
                self.chunk_novel_bigrams += 1;
            }
            self.chunk_toks += 1;
            if self.chunk_toks >= 64 {
                let nov = self.chunk_novel_bigrams as f32 / self.chunk_toks as f32;
                if self.phase_toks >= 192 {
                    if nov < 0.25 { self.low_novelty_streak += 1; } else { self.low_novelty_streak = 0; }
                    if nov < 0.33 { self.med_low_novelty_streak += 1; } else { self.med_low_novelty_streak = 0; }
                    if self.low_novelty_streak >= 2 || self.med_low_novelty_streak >= 3 {
                        self.quality_dropped = true;
                    }
                }
                self.chunk_toks = 0;
                self.chunk_novel_bigrams = 0;
            }
        }
        self.prev_tok = Some(tok);
    }

    fn distinct_4gram_ratio(toks: &[u32]) -> f32 {
        if toks.len() < 8 { return 1.0; }
        let total = toks.len() - 3;
        let mut uniq: HashSet<[u32; 4]> = HashSet::with_capacity(total);
        for w in toks.windows(4) { uniq.insert([w[0], w[1], w[2], w[3]]); }
        uniq.len() as f32 / total as f32
    }

    fn is_looping(&mut self) -> bool {
        if self.window.len() < 48 { return false; }
        if self.since_check < 8 { return self.last_loop; }
        self.since_check = 0;
        let slice: Vec<u32> = self.window.iter().copied().collect();
        let n = slice.len();
        let max_p = (n / 3).min(48);
        for p in 4..=max_p {
            let a = &slice[n - 3 * p..n - 2 * p];
            let b = &slice[n - 2 * p..n - p];
            let c = &slice[n - p..n];
            if a == b && b == c {
                self.last_loop = true;
                return true;
            }
        }
        if n >= 128 && Self::distinct_4gram_ratio(&slice[n - 128..]) < 0.25 {
            self.last_loop = true;
            return true;
        }
        self.last_loop = false;
        false
    }

    /// True ONLY on genuine degenerate repetition loops (never false-positives on healthy symbolic math).
    fn is_usefulness_dropped(&mut self) -> bool {
        self.is_looping()
    }
}

const TOOL_DECLARE_PYTHON: &str = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Execute Python 3 code (math, fractions, itertools, numpy, sympy available) and return stdout/stderr. Use this to compute, brute-force small cases, check algebra, or test edge cases.\",\"name\":\"python_exec\",\"parameters\":{\"properties\":{\"code\":{\"description\":\"Python 3 source code to execute\",\"type\":\"string\"}},\"required\":[\"code\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>";

fn is_stop(tk: &Tokenizer, id: u32) -> bool { id == tk.eos }

fn decode_str(tk: &Tokenizer, toks: &[u32]) -> String {
    let bytes: Vec<u8> = toks.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn read_tok(eng: &Engine, idx: usize) -> u32 {
    unsafe { *(eng.toks.contents().as_ptr() as *const u32).add(idx) }
}

fn prefill_prompt(eng: &Engine, prompt_toks: &[u32], loops: usize, extra_headroom: usize) -> (u32, f64) {
    let n = prompt_toks.len();
    eng.reset();
    eng.set_loops(loops);
    eng.reserve(n + extra_headroom + 64, false);
    eng.ensure_batch(n.max(64).min(eng.chunk));
    eng.set_tokens(0, prompt_toks);

    let t0 = Instant::now();
    let mut off = 0usize;
    while off < n {
        let take = (n - off).min(eng.chunk);
        let last = off + take == n;
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, off, take, last, last);
        cb.commit();
        cb.waitUntilCompleted();
        off += take;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    eng.release_batch();
    (read_tok(eng, n), ms)
}

fn prefill_append(eng: &Engine, pos: usize, toks: &[u32], loops: usize) -> (u32, f64) {
    let n = toks.len();
    eng.set_loops(loops);
    eng.reserve(pos + n + 64, false);
    eng.ensure_batch(n.max(64).min(eng.chunk));
    eng.set_tokens(pos, toks);

    let t0 = Instant::now();
    let mut off = 0usize;
    while off < n {
        let take = (n - off).min(eng.chunk);
        let last = off + take == n;
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, pos + off, take, last, last);
        cb.commit();
        cb.waitUntilCompleted();
        off += take;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    eng.release_batch();
    (read_tok(eng, pos + n), ms)
}

/// Eris WS3P variance-preserving stage-mass (`damp = 50%`) extended to 5 loop passes:
/// `[Prelude, Pass0, Pass1, Pass2, Pass3, Pass4, Coda]`.
fn preset_ws5p(pass0_top2: bool) -> [VerifyMoeOpt; 7] {
    let m = |mass_pct: u8, pin_k: u8| VerifyMoeOpt {
        topk: 0, budget: 0, pin_k, mass_pct, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0,
    };
    let p0 = if pass0_top2 {
        VerifyMoeOpt { topk: 2, budget: 0, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 }
    } else {
        m(75, 4)
    };
    [
        m(85, 4), // 0: Prelude (L0..5)
        p0,       // 1: Pass 0  (L6..17)
        m(70, 3), // 2: Pass 1  (L6..17)
        m(70, 3), // 3: Pass 2  (L6..17)
        m(75, 3), // 4: Pass 3  (L6..17)
        m(80, 4), // 5: Pass 4  (L6..17)
        m(85, 4), // 6: Coda    (L18..23)
    ]
}

fn resolve_varloop_asset(env_key: &str, rel_candidates: &[&str]) -> String {
    if let Ok(v) = std::env::var(env_key) {
        if !v.is_empty() && std::path::Path::new(&v).exists() {
            return v;
        }
    }
    let mut bases: Vec<std::path::PathBuf> = vec![std::path::PathBuf::from(".")];
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(p) = cur {
                bases.push(p.to_path_buf());
                cur = p.parent();
            }
        }
    }
    for base in &bases {
        for rel in rel_candidates {
            let cand = base.join(rel);
            if cand.exists() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    rel_candidates[0].to_string()
}

fn harvest_varloop_l17(eng: &Engine, tk: &Tokenizer, out_path: &str) {
    let harvest_probs: [(&str, &str); 4] = [
        ("Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.",
         "Run BFS from A:\nDist 0: {A}\nDist 1: {B, C}\nDist 2: {D, E, H}\nDist 3: {F, I}\nDist 4: {G}\nNo outgoing edges from G. Max distance is 4, node G."),
        ("Write Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance.",
         "Standard 1D rolling DP over lengths m, n. Initialize prev = list(range(n+1)). For i in 1..=m, curr = [i] + [0]*n; for j in 1..=n, if a[i-1]==b[j-1]: curr[j]=prev[j-1] else 1+min(prev[j], curr[j-1], prev[j-1]). Return prev[n]."),
        ("Write Python function `largest_rectangle(heights: list[int]) -> int` returning largest rectangle area in histogram.",
         "Use monotonic increasing stack of indices with sentinel 0 appended. While stack and heights[stack[-1]] > h: h_pop = heights[stack.pop()], left = stack[-1] if stack else -1, width = i - left - 1, best = max(best, h_pop * width). Return best."),
        ("How many integers from 1 to 120 are divisible by 2 or 3 but not 5?",
         "Multiples of 2: 60. Multiples of 3: 40. Multiples of 6: 20. Divisible by 2 or 3: 60+40-20 = 80. Among those, divisible by 5: mult of 10 (12) + mult of 15 (8) - mult of 30 (4) = 16. Answer: 80 - 16 = 64."),
    ];
    let harvest_one = |toks: &[u32], s0: usize, s1: usize| -> Vec<f32> {
        eng.reset();
        eng.set_loops(3);
        eng.reserve(s1 + 64, false);
        eng.ensure_batch(64);
        eng.ensure_verify_buf();
        eng.enable_ws_harvest(true);
        eng.clear_ws_harvest_stats();
        let mut l17_sum = vec![0.0f32; E];
        let mut cnt = 0usize;
        let mut pos = 0usize;
        while pos < s1 {
            let stop = if pos < s0 { s0 } else { s1 };
            if pos == s0 { eng.clear_ws_harvest_stats(); }
            let ch = (stop - pos).min(4);
            let _ = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            if pos >= s0 {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let ptr = h.b1[2].contents().as_ptr() as *const f32;
                let b1 = unsafe { std::slice::from_raw_parts(ptr, ch * E) };
                for j in 0..ch {
                    for c in 0..E { l17_sum[c] += b1[j * E + c]; }
                    cnt += 1;
                }
            }
            pos += ch;
        }
        eng.disable_ws_harvest();
        let inv = 1.0 / cnt.max(1) as f32;
        for c in 0..E { l17_sum[c] *= inv; }
        l17_sum
    };
    let mut v_eff = vec![0.0f32; E];
    for &(q, th) in &harvest_probs {
        let mk = |eff: &str| {
            let pre = format!("<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_thinking|>");
            let mut full = tk.encode(&pre, true);
            let s0 = full.len();
            full.extend(tk.encode(th, false));
            let s1 = full.len();
            (full, s0, s1)
        };
        let (tlo, s0l, s1l) = mk("0.02");
        let (thi, s0h, s1h) = mk("0.50");
        let h_lo = harvest_one(&tlo, s0l, s1l);
        let h_hi = harvest_one(&thi, s0h, s1h);
        for c in 0..E { v_eff[c] += 0.25 * (h_lo[c] - h_hi[c]); }
    }
    let norm: f32 = v_eff.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let bytes = unsafe { std::slice::from_raw_parts(v_eff.as_ptr() as *const u8, v_eff.len() * 4) };
    if let Some(parent) = std::path::Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(out_path, bytes).expect("write varloop_think_effort_l17.f32");
    eprintln!("[varloop-bench] harvested L17-Coda direction (norm={norm:.3}) -> {out_path}");
}

fn configure_turbo(eng: &Engine, tk: &Tokenizer, flags: &[&str]) {
    let want_dnq4 = flags.iter().any(|&f| matches!(f, "dnq4" | "full" | "full_safe"));
    if want_dnq4 {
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

    let want_dyn_think = flags.iter().any(|&f| f == "dyn_think" || f.starts_with("dyn_think:"));
    let want_coda = want_dyn_think || flags.iter().any(|&f| f == "coda" || f.starts_with("coda"));
    if want_coda {
        let (sc, ext_sc) = if want_dyn_think {
            let parsed = flags.iter().find_map(|&f| f.strip_prefix("dyn_think:")).map(|rest| {
                let p: Vec<&str> = rest.split(':').collect();
                (
                    p.first().and_then(|v| v.parse().ok()).unwrap_or(2.5),
                    p.get(1).and_then(|v| v.parse().ok()).unwrap_or(-2.0),
                )
            });
            parsed.unwrap_or((2.5, -2.0))
        } else {
            let s = flags.iter()
                .find_map(|&f| f.strip_prefix("coda:").and_then(|v| v.parse().ok()))
                .unwrap_or(5.0);
            (s, 0.0)
        };
        let l17_path = resolve_varloop_asset(
            "ERISINKY_VARLOOP_L17",
            &["assets/varloop_think_effort_l17.f32", "models/varloop_think_effort_l17.f32"],
        );
        if !std::path::Path::new(&l17_path).exists() {
            harvest_varloop_l17(eng, tk, &l17_path);
        }
        if let Ok(bytes) = std::fs::read(&l17_path) {
            if bytes.len() == E * 4 {
                let dir: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
                let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
                let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);
                eng.set_think_steer_l17_dir(Some(&dir), false);
                eng.think_steer_cfg.set(ThinkSteerCfg {
                    scale: sc,
                    think_id,
                    end_msg_id,
                    text_id,
                    dyn_mode: want_dyn_think,
                    extend_scale: ext_sc,
                });
            }
        }
    } else {
        eng.think_steer_cfg.set(ThinkSteerCfg::default());
        eng.think_steer_scales.set([0.0; 8]);
    }

    // Opt-in LoopCD (Loop-wise Contrastive Decoding) — works inside DSpark verify with 0 extra KV!
    // Formats:
    //   +loopcd              -> Hidden, penultimate ref pass (n_pass-2), omega=0.25
    //   +loopcd:0.30         -> Hidden, penultimate ref pass, omega=0.30
    //   +loopcd:1:0.25       -> Hidden, explicit ref_pass=1, omega=0.25
    //   +loopcd_adapt        -> Adaptive Logits (APC alpha=0.1, fast nocoda), penultimate ref, omega=0.50
    //   +loopcd_adapt:0.30   -> Adaptive Logits, omega=0.30
    let mut lc_cfg = crate::loopcd::LoopCdCfg::off();
    for &f in flags {
        if f == "loopcd" {
            let mut c = crate::loopcd::LoopCdCfg::hidden(0.25);
            c.ref_pass = 99; // clamps to n_pass - 2 (penultimate pass)
            lc_cfg = c;
        } else if let Some(rest) = f.strip_prefix("loopcd:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let (rp, om) = if parts.len() >= 2 {
                (parts[0].parse().unwrap_or(99), parts[1].parse().unwrap_or(0.25))
            } else {
                (99, parts[0].parse().unwrap_or(0.25))
            };
            let mut c = crate::loopcd::LoopCdCfg::hidden(om);
            c.ref_pass = rp;
            lc_cfg = c;
        } else if f == "loopcd_adapt" {
            let mut c = crate::loopcd::LoopCdCfg::adaptive(0.50, 0.10);
            c.ref_pass = 99;
            c.use_coda = false;
            lc_cfg = c;
        } else if let Some(rest) = f.strip_prefix("loopcd_adapt:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let (rp, om) = if parts.len() >= 2 {
                (parts[0].parse().unwrap_or(99), parts[1].parse().unwrap_or(0.50))
            } else {
                (99, parts[0].parse().unwrap_or(0.50))
            };
            let mut c = crate::loopcd::LoopCdCfg::adaptive(om, 0.10);
            c.ref_pass = rp;
            c.use_coda = false;
            lc_cfg = c;
        }
    }
    eng.set_loopcd(lc_cfg);
}

#[derive(Clone, Copy)]
enum PolicyKind {
    Fixed(usize),
    Emargin(usize, usize, f32),
    Cascade(usize, bool, usize, f32), // (fast_l, deep_is_emargin, max_probe_toks, max_low_margin_frac)
    Adapt(usize, f32),
    Adapt5(f32, f32),
}

impl PolicyKind {
    fn parse(base_cfg: &str, max_passes: usize) -> Self {
        if let Some(rest) = base_cfg.strip_prefix("cascade:") {
            // Formats: cascade:2:4 | cascade:2:4e | cascade:2:4e:768:0.12
            let parts: Vec<&str> = rest.split(':').collect();
            let fast_l = parts.first().and_then(|s| s.parse().ok()).unwrap_or(2).clamp(1, max_passes);
            let deep_tok = parts.get(1).copied().unwrap_or("4e");
            let deep_emargin = deep_tok.ends_with('e') || deep_tok == "5";
            let max_probe = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(768);
            let m_frac = parts.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.12);
            PolicyKind::Cascade(fast_l, deep_emargin, max_probe, m_frac)
        } else if let Some(rest) = base_cfg.strip_prefix("emargin:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let min_l = parts.first().and_then(|s| s.parse().ok()).unwrap_or(4).min(max_passes);
            let max_l = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(5).min(max_passes).max(min_l);
            let mthr = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(2.0);
            PolicyKind::Emargin(min_l, max_l, mthr)
        } else if let Some(rest) = base_cfg.strip_prefix("adapt5:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let m1 = parts.first().and_then(|s| s.parse().ok()).unwrap_or(3.5);
            let m4 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(2.0);
            PolicyKind::Adapt5(m1, m4)
        } else if let Some(rest) = base_cfg.strip_prefix("adapt:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let target = parts.first().and_then(|s| s.parse().ok()).unwrap_or(4).min(max_passes);
            let m1 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(3.5);
            PolicyKind::Adapt(target, m1)
        } else {
            let lp = base_cfg.trim_end_matches('L').parse().unwrap_or(4).min(max_passes);
            PolicyKind::Fixed(lp)
        }
    }

    fn init_loops(&self, max_passes: usize) -> usize {
        match *self {
            PolicyKind::Fixed(lp) => lp,
            PolicyKind::Emargin(_, max_l, _) => max_l,
            PolicyKind::Cascade(_, deep_em, _, _) => if deep_em { 5usize.min(max_passes) } else { 4usize.min(max_passes) },
            PolicyKind::Adapt(target, _) => target,
            PolicyKind::Adapt5(_, _) => 5usize.min(max_passes),
        }
    }

    /// Execute one decode step at `pos`, returning `(next_tok, used_loops, is_early_exit)`.
    fn step_one(&self, eng: &Engine, pos: usize) -> (u32, usize, bool) {
        match *self {
            PolicyKind::Fixed(lp) | PolicyKind::Cascade(lp, _, _, _) => {
                let cb = eng.step(pos, true, true);
                cb.waitUntilCompleted();
                (read_tok(eng, pos + 1), lp, false)
            }
            PolicyKind::Emargin(min_l, max_l, mthr) => {
                let (tok, used_lp, _) = eng.step_deep_escalate(pos, min_l, max_l, mthr);
                (tok, used_lp, used_lp == min_l)
            }
            PolicyKind::Adapt(target, m1) => {
                let (tok1, margin1, _, st0) = eng.step_pass0_probe(pos);
                if margin1 >= m1 {
                    eng.propagate_kv_cs_from_pass0(pos, target);
                    eng.set_tokens(pos + 1, &[tok1]);
                    (tok1, 1, true)
                } else {
                    (eng.step_resume_loops(pos, target, &st0), target, false)
                }
            }
            PolicyKind::Adapt5(m1, m4) => {
                let max_l = 5usize.min(eng.max_passes);
                let mid_l = 4usize.min(max_l);
                let (tok1, margin1, _, st0) = eng.step_pass0_probe(pos);
                if margin1 >= m1 {
                    eng.propagate_kv_cs_from_pass0(pos, max_l);
                    eng.set_tokens(pos + 1, &[tok1]);
                    (tok1, 1, true)
                } else {
                    let (dt, ul) = eng.step_resume_escalate(pos, mid_l, max_l, m4, &st0);
                    (dt, ul, false)
                }
            }
        }
    }
}

/// Extract the `"code"` JSON string value from a `<|content_invoke_tool_json|>...<|end_message|>` turn.
fn extract_python_tool_code(turn_text: &str) -> Option<String> {
    let marker = "<|content_invoke_tool_json|>";
    let start = turn_text.rfind(marker)? + marker.len();
    let rest = &turn_text[start..];
    let payload = rest.split("<|end_message|>").next().unwrap_or(rest);
    if !payload.contains("python_exec") {
        return None;
    }
    let key_idx = payload.find("\"code\"")?;
    let after_key = &payload[key_idx + 6..];
    let colon_idx = after_key.find(':')?;
    let after_colon = after_key[colon_idx + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let mut chars = after_colon[1..].chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        if let Some(h) = chars.next() { hex.push(h); }
                    }
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) { out.push(ch); }
                    }
                }
                other => { out.push('\\'); out.push(other); }
            }
        } else {
            out.push(c);
        }
    }
    // Recover gracefully if the model dropped the closing `"` right before `}}` (e.g. `'''}}`).
    if out.trim_end().ends_with("}}") {
        let trimmed = out.trim_end().trim_end_matches('}').trim_end();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

/// Extract the last ```python ... ``` code block from the `<|content_text|>` section.
fn extract_final_python_code(turn_text: &str) -> Option<String> {
    let body = turn_text.rsplit("<|content_text|>").next().unwrap_or(turn_text);
    let start_tag = body.rfind("```python")?;
    let after_tag = &body[start_tag + 9..];
    let after_nl = after_tag.find('\n').map(|i| &after_tag[i + 1..]).unwrap_or(after_tag);
    let code = after_nl.split("```").next().unwrap_or(after_nl).trim();
    if code.is_empty() { None } else { Some(code.to_string()) }
}

/// Pure AST syntax check (zero code execution, <15ms) on the final ```python ... ``` block.
/// Returns `Some(reason)` if the code block is missing, empty, or has a SyntaxError/IndentationError.
fn check_final_python_syntax(turn_text: &str) -> Option<String> {
    if turn_text.contains("<|content_invoke_tool_json|>") && !turn_text.contains("<|content_text|>") {
        return Some("Previous turn ended on an unexecuted tool call instead of a final answer".to_string());
    }
    let Some(code) = extract_final_python_code(turn_text) else {
        return Some("No non-empty ```python ... ``` code block found in final response".to_string());
    };
    let py = std::env::var("ERISINKY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let Ok(mut child) = Command::new(&py)
        .args(["-c", "import ast, sys; ast.parse(sys.stdin.read())"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return None;
    };
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(code.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else { return None; };
    if out.status.success() {
        None
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let last_ln = err.lines().last().unwrap_or("SyntaxError").chars().take(160).collect::<String>();
        Some(format!("Python AST syntax check failed: {last_ln}"))
    }
}

/// Blind public-sample execution guard: extracts ONLY public examples already present in the prompt
/// text and runs the candidate ```python ... ``` block against them (strict 2.5s timeout, fail-open).
fn check_public_samples(prompt_text: &str, turn_text: &str) -> Option<String> {
    let code = extract_final_python_code(turn_text)?;
    let script = resolve_varloop_asset(
        "ERISINKY_SAMPLE_CHECK",
        &["tools/public_sample_check.py", "public_sample_check.py"],
    );
    if !std::path::Path::new(&script).exists() {
        return None;
    }
    // Always use system `python3` (stdlib only, no numpy/scipy) so non-stdlib imports are caught immediately!
    let py = "python3";
    let json_esc = |x: &str| -> String {
        let mut o = String::with_capacity(x.len() + 16);
        for ch in x.chars() {
            match ch {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    };
    let payload = format!("{{\"prompt\":\"{}\",\"code\":\"{}\"}}", json_esc(prompt_text), json_esc(&code));
    let Ok(mut child) = Command::new(py)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return None;
    };
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(payload.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else { return None; };
    if out.status.success() {
        None
    } else {
        let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if msg.is_empty() { None } else { Some(msg) }
    }
}

#[derive(Clone, Copy, Default)]
struct CodingTurboCfg {
    wave: Option<(usize, usize)>,
    ramp: Option<(usize, usize, usize)>, // (lo_loops, hi_loops, think_tok_threshold)
    fast_emit: bool,                     // drop to 3L when emitting <|content_text|>
    sample_check: bool,                  // run blind public-sample check on final python block
}

fn run_python_tool(code: &str) -> String {
    let py = std::env::var("ERISINKY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut child = match Command::new(&py)
        .arg("-c")
        .arg(code)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("Tool execution error: {e}"),
    };
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return "TimeoutError: execution exceeded 12 seconds.".to_string();
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return format!("Tool wait error: {e}"),
        }
    }
    let mut stdout = String::new();
    let mut stderr = String::new();
    if let Some(mut s) = child.stdout.take() { let _ = s.read_to_string(&mut stdout); }
    if let Some(mut s) = child.stderr.take() { let _ = s.read_to_string(&mut stderr); }
    let mut combined = String::new();
    if !stdout.trim().is_empty() { combined.push_str(stdout.trim_end()); }
    if !stderr.trim().is_empty() {
        if !combined.is_empty() { combined.push('\n'); }
        combined.push_str("STDERR:\n");
        combined.push_str(stderr.trim_end());
    }
    if combined.is_empty() { combined = "(no output)".to_string(); }
    if combined.len() > 2000 {
        combined.truncate(2000);
        combined.push_str("\n...(truncated)");
    }
    combined
}

struct EvalRun {
    text: String,
    gen_toks: usize,
    prefill_ms: f64,
    gen_ms: f64,
    avg_loops: f64,
    early_pct: f64,
    tool_calls: usize,
    mean_acc: f64,
    think_closed: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_policy_dspark(
    eng: &Engine,
    tk: &Tokenizer,
    ds: &mut DSpark,
    ptoks: &[u32],
    policy: PolicyKind,
    effort: &str,
    max_new: usize,
    enable_tool: bool,
    turbo: CodingTurboCfg,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> EvalRun {
    if let PolicyKind::Cascade(fast_l, deep_emargin, max_probe_toks, m_frac) = policy {
        // Stage 1: Fast shallow probe (e.g. 2L @ ~180 t/s, LoopCD off during probe).
        // If problem finishes cleanly within `max_probe_toks` with sharp margins, return immediately!
        // Otherwise abort early & run cleanly from scratch on deep tier (zero KV poisoning!).
        let saved_lc = eng.loopcd_cfg();
        eng.set_loopcd(crate::loopcd::LoopCdCfg::off());
        let (fast_run, escalated) = run_policy_dspark_inner(
            eng, tk, ds, ptoks, PolicyKind::Fixed(fast_l), effort, max_new,
            enable_tool, CodingTurboCfg::default(), temp, top_p, top_k, rng, Some((160, max_probe_toks, m_frac)),
        );
        eng.set_loopcd(saved_lc);
        if !escalated {
            return fast_run;
        }
        let deep_pol = if deep_emargin {
            PolicyKind::Emargin(4usize.min(eng.max_passes), 5usize.min(eng.max_passes), 1.2)
        } else {
            PolicyKind::Fixed(4usize.min(eng.max_passes))
        };
        let (mut deep_run, _) = run_policy_dspark_inner(
            eng, tk, ds, ptoks, deep_pol, effort, max_new,
            enable_tool, turbo, temp, top_p, top_k, rng, None,
        );
        // Honest end-to-end accounting: charge fast probe time to total wall & weight avg_loops.
        let tot_toks = (fast_run.gen_toks + deep_run.gen_toks).max(1) as f64;
        deep_run.avg_loops = (fast_run.gen_toks as f64 * fast_run.avg_loops
            + deep_run.gen_toks as f64 * deep_run.avg_loops) / tot_toks;
        deep_run.prefill_ms += fast_run.prefill_ms;
        deep_run.gen_ms += fast_run.gen_ms;
        return deep_run;
    }
    run_policy_dspark_inner(
        eng, tk, ds, ptoks, policy, effort, max_new,
        enable_tool, turbo, temp, top_p, top_k, rng, None,
    ).0
}

#[allow(clippy::too_many_arguments)]
fn run_policy_dspark_inner(
    eng: &Engine,
    tk: &Tokenizer,
    ds: &mut DSpark,
    ptoks: &[u32],
    policy: PolicyKind,
    effort: &str,
    max_new: usize,
    enable_tool: bool,
    turbo: CodingTurboCfg,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    probe_cfg: Option<(usize, usize, f32)>,
) -> (EvalRun, bool) {
    let emargin_cfg = match policy {
        PolicyKind::Emargin(min_l, max_l, mthr) if max_l > min_l => Some((min_l, max_l, mthr)),
        _ => None,
    };
    let ramp_cfg = if emargin_cfg.is_none() {
        turbo.ramp.map(|(lo, hi, thr)| {
            let hi_c = hi.clamp(2, eng.max_passes);
            let lo_c = lo.clamp(2, hi_c);
            (lo_c, hi_c, thr)
        })
    } else {
        None
    };
    let init_l = if let Some((_, hi, _)) = ramp_cfg {
        hi
    } else {
        policy.init_loops(eng.max_passes)
    };
    let base_l = match policy {
        PolicyKind::Emargin(min_l, _, _) => min_l,
        _ => ramp_cfg.map_or(init_l, |(lo, _, _)| lo),
    };
    // Always prefill prompt at full `init_l` (`hi` when ramping) so all loop passes hold exact prompt KV.
    eng.set_loops(init_l);

    let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
    let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);
    let tool_call_id = tk.encode("<|content_invoke_tool_json|>", true).last().copied().unwrap_or(0);
    let prompt_decoded = decode_str(tk, ptoks);
    let prompt_wants_python = prompt_decoded.contains("```python");
    let eff_val: f32 = effort.parse().unwrap_or(0.0);
    // True usefulness- and headroom-driven sliding budgets (`agent.rs` / `dream_12`):
    // NEVER hard-cut healthy proofs or answers at arbitrary small ceilings; slide freely up to
    // context headroom (`max_ctx`) while `RepetitionGuard::is_looping()` closes genuine degenerate loops
    // and novelty tracking (`stale_tool_turns`) nudges synthesis only when tools stop making progress.
    let max_ctx = eng.max_ctx;
    let allow_think = eff_val > 0.0;
    let answer_reserve: usize = if max_ctx <= 6144 { 1280 } else { 2048 };
    let wave_cfg = turbo.wave;

    let t_pf = Instant::now();
    if wave_cfg.is_some() {
        // Pin `swa_cap == EXT` before prompt prefill so Zero-RoPE SWA snapshot/restore is a single <1ms memcpy.
        eng.reserve(crate::engine::EXT.min(max_ctx), false);
    }
    let mut cur_tok = dspark::prefill_dense_with_dspark(eng, ds, ptoks, temp, top_p, top_k, rng);
    let mut prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    if max_new == 0 {
        return (EvalRun { text: String::new(), gen_toks: 0, prefill_ms, gen_ms: 0.0, avg_loops: base_l as f64, early_pct: 0.0, tool_calls: 0, mean_acc: 0.0, think_closed: false }, false);
    }
    let wave_snap: Option<(Vec<u8>, Vec<u8>)> = if wave_cfg.is_some() {
        let cs_bytes = unsafe {
            std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const u8, eng.cs.length()).to_vec()
        };
        let swa_bytes = {
            let b = eng.kv_swa.borrow();
            unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length()).to_vec() }
        };
        Some((cs_bytes, swa_bytes))
    } else {
        None
    };
    let prompt_end_pos = ptoks.len();
    let mut cur_loops = base_l;
    let mut synced_hi_pos = prompt_end_pos;
    if cur_loops != init_l {
        eng.set_loops(cur_loops);
    }
    let mut wave_idx = 0usize;
    let mut wave_think_toks = 0usize;
    let mut total_think_toks = 0usize;
    let mut prev_wb_notes = String::new();

    let mut sam = DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
    sam.add_static_tokens(ptoks);
    sam.prime_cursors(ptoks);

    let mut pos = ptoks.len();
    let mut total_gen = 0usize;
    let mut sum_loop_toks = 0usize;
    let mut gen_ms = 0.0f64;
    let mut full_text = String::new();
    let mut cur_msg_text = String::new();
    let mut tool_calls = 0usize;
    let hard_tool_safety_cap = if enable_tool { 24usize } else { 0usize };
    let mut seen_tool_codes: HashSet<String> = HashSet::new();
    let mut seen_tool_outs: HashSet<String> = HashSet::new();
    let mut stale_tool_turns = 0usize;
    let mut tool_exhausted_warned = false;
    let mut sum_acc_toks = 0usize;
    let mut sum_steps = 0usize;
    let mut sum_esc = 0usize;
    let mut think_closed = false;
    let mut in_thinking = false;
    let mut probe_escalated = false;
    let mut repair_turns = 0usize;
    let mut sample_repair_turns = 0usize;
    let mut turn_think_cap_override: Option<usize> = None;
    let mut rep = RepetitionGuard::new();

    // Sync passes `[cur_loops .. init_l)` for all positions `[synced_hi_pos .. end_pos)` + conv state.
    let sync_to_hi = |eng: &Engine, cur_l: &mut usize, synced: &mut usize, end_pos: usize| {
        if *cur_l < init_l {
            let count = end_pos.saturating_sub(*synced);
            eng.mirror_pass_kv_cs_range(*synced, count, *cur_l - 1, init_l, true);
            *cur_l = init_l;
            eng.set_loops(init_l);
        }
        *synced = end_pos;
    };

    loop {
        let ctx_rem = max_ctx.saturating_sub(pos + 64);
        if ctx_rem < 32 { break; }
        let base_think_headroom = max_ctx.saturating_sub(pos + answer_reserve);
        let think_headroom = turn_think_cap_override.map_or(base_think_headroom, |c| c.min(base_think_headroom));
        let phase_budget = ctx_rem;

        let mut need_close_think = false;
        let mut need_wave_compact = false;
        let mut need_ramp_up = false;
        let mut need_fast_emit = false;
        let mut hit_ans_stop = false;
        let mut turn_think_toks = 0usize;
        let wave_trigger_lim = wave_cfg.and_then(|(stall_toks, max_waves)| {
            if wave_idx + 1 < max_waves { Some(stall_toks) } else { None }
        });
        let ramp_trigger_lim = ramp_cfg.and_then(|(_, hi, thr)| {
            if cur_loops < hi { Some(thr) } else { None }
        });
        let can_fast_emit = turbo.fast_emit && emargin_cfg.is_none() && cur_loops > 3;
        let active_loops = cur_loops;
        let (turn_toks, stats) = dspark::generate_spec_dense_varloop(
            eng, ds, Some(&mut sam), pos, cur_tok, phase_budget, 0,
            temp, top_p, top_k, rng, emargin_cfg, probe_cfg,
            |t| {
                if is_stop(tk, t) {
                    return false;
                }
                if t == think_id && allow_think && !think_closed {
                    in_thinking = true;
                    rep.reset();
                    return true;
                }
                if t == text_id {
                    in_thinking = false;
                    rep.reset();
                    if can_fast_emit {
                        need_fast_emit = true;
                        return false;
                    }
                    return true;
                }
                if tool_call_id != 0 && t == tool_call_id {
                    in_thinking = false;
                    rep.reset();
                    return true;
                }
                rep.push(t);
                if in_thinking {
                    turn_think_toks += 1;
                    wave_think_toks += 1;
                    total_think_toks += 1;
                    if let Some(rlim) = ramp_trigger_lim {
                        if total_think_toks >= rlim {
                            need_ramp_up = true;
                            return false;
                        }
                    }
                    if let Some(wlim) = wave_trigger_lim {
                        if wave_think_toks >= wlim {
                            need_wave_compact = true;
                            return false;
                        }
                    }
                    if rep.is_usefulness_dropped() || turn_think_toks >= think_headroom {
                        need_close_think = true;
                        return false;
                    }
                } else {
                    if rep.is_looping() {
                        hit_ans_stop = true;
                        return false;
                    }
                }
                true
            },
        );
        gen_ms += stats.total_wall_ms;
        total_gen += turn_toks.len();
        sum_loop_toks += turn_toks.len() * active_loops;
        sum_acc_toks += stats.tokens_emitted;
        sum_steps += stats.steps;
        sum_esc += stats.escalated_steps;
        if cur_loops == init_l {
            synced_hi_pos = stats.end_pos;
        }
        let turn_str = decode_str(tk, &turn_toks);
        full_text.push_str(&turn_str);
        cur_msg_text.push_str(&turn_str);
        if stats.probe_escalated {
            probe_escalated = true;
            break;
        }

        // Seamless in-place 3L -> 4L step-up (zero KV discard, <0.2ms pass mirror!)
        if need_ramp_up {
            sync_to_hi(eng, &mut cur_loops, &mut synced_hi_pos, stats.end_pos);
            if let Some(pt) = stats.pending_tok {
                let t_ru = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_ru.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + 1;
                    synced_hi_pos = pos;
                    cur_tok = next_tok;
                    continue;
                }
            }
        }

        // Seamless 4L -> 3L fast code/answer emission on `<|content_text|>`
        if need_fast_emit {
            if let Some(pt) = stats.pending_tok {
                synced_hi_pos = stats.end_pos;
                cur_loops = 3usize.min(init_l);
                eng.set_loops(cur_loops);
                let t_fe = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_fe.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + 1;
                    cur_tok = next_tok;
                    continue;
                }
            }
        }

        if need_wave_compact {
            if let Some((ref cs_snap, ref swa_snap)) = wave_snap {
                // Wave compaction Step A: distill a compact ~200-tok Whiteboard State Card from stalled wave
                let wb_ask = "<|end_message|><|message_system|><|content_text|>[WHITEBOARD CHECKPOINT — Current reasoning wave stalled. Stop this path and write a concise 5-line Whiteboard Plan Card:\n1. Constraints & target complexity\n2. Verified facts or small-N patterns discovered\n3. Why the current approach stalled (or counterexample)\n4. A fundamentally DIFFERENT strategy to try next\n5. Exact small-N python_exec test to verify it first]<|end_message|><|message_model|><|content_text|>";
                let mut wb_ask_toks = Vec::with_capacity(96);
                if let Some(pt) = stats.pending_tok { wb_ask_toks.push(pt); }
                wb_ask_toks.extend(tk.encode(wb_ask, true));
                if let Some((min_l, max_l, _)) = emargin_cfg {
                    eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                } else {
                    sync_to_hi(eng, &mut cur_loops, &mut synced_hi_pos, stats.end_pos);
                }
                eng.set_loops(init_l);
                cur_loops = init_l;
                let t_wbp = Instant::now();
                if let Some(wb_tok0) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &wb_ask_toks, true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_wbp.elapsed().as_secs_f64() * 1e3;
                    let wb_pos0 = stats.end_pos + wb_ask_toks.len();
                    let (wb_toks, wb_stats) = dspark::generate_spec_dense_varloop(
                        eng, ds, None, wb_pos0, wb_tok0, 320, 0,
                        temp, top_p, top_k, rng, emargin_cfg, None,
                        |t| !is_stop(tk, t),
                    );
                    gen_ms += wb_stats.total_wall_ms;
                    total_gen += wb_toks.len();
                    sum_loop_toks += wb_toks.len() * cur_loops;
                    sum_acc_toks += wb_stats.tokens_emitted;
                    sum_steps += wb_stats.steps;
                    let wb_card = decode_str(tk, &wb_toks)
                        .replace("<|end_message|>", "")
                        .trim()
                        .to_string();
                    wave_idx += 1;
                    if !prev_wb_notes.is_empty() { prev_wb_notes.push_str("\n---\n"); }
                    prev_wb_notes.push_str(&format!("[Wave {wave_idx} Whiteboard]\n{wb_card}"));
                    full_text.push_str(&format!("\n<|whiteboard_wave_{wave_idx}|>\n{wb_card}\n"));
                    cur_msg_text.clear();

                    // Wave compaction Step B: Zero-RoPE <1ms KV rewind to exact prompt snapshot!
                    // Full-attention KV rows [0..prompt_end_pos] remain bit-exact untouched (no RoPE!).
                    unsafe {
                        std::ptr::copy_nonoverlapping(cs_snap.as_ptr(), eng.cs.contents().as_ptr() as *mut u8, cs_snap.len());
                        let b = eng.kv_swa.borrow();
                        std::ptr::copy_nonoverlapping(swa_snap.as_ptr(), b.contents().as_ptr() as *mut u8, swa_snap.len());
                    }
                    let wb_resume = format!(
                        "<|message_system|><|content_text|>[WHITEBOARD STATE — Earlier stalled attempt was compacted to free context. Do NOT repeat the ruled-out approach. Execute the new strategy below and verify with python_exec on small cases before emitting your final answer:]\n{prev_wb_notes}<|end_message|>"
                    );
                    let wb_resume_toks = tk.encode(&wb_resume, true);
                    sam = DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                    sam.add_static_tokens(ptoks);
                    sam.add_static_tokens(&wb_resume_toks);
                    sam.prime_cursors(ptoks);
                    for &t in &wb_resume_toks { sam.observe_committed(t); }
                    cur_loops = init_l;
                    eng.set_loops(init_l);
                    let t_rw = Instant::now();
                    if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                        eng, ds, prompt_end_pos, &wb_resume_toks, true, temp, top_p, top_k, rng,
                    ) {
                        prefill_ms += t_rw.elapsed().as_secs_f64() * 1e3;
                        pos = prompt_end_pos + wb_resume_toks.len();
                        synced_hi_pos = pos;
                        cur_tok = next_tok;
                        wave_think_toks = 0;
                        think_closed = false;
                        in_thinking = false;
                        stale_tool_turns = 0;
                        turn_think_cap_override = None;
                        rep.reset();
                        continue;
                    }
                }
            }
        }

        if need_close_think && !think_closed {
            think_closed = true;
            in_thinking = false;
            rep.reset();
            let close_msg = "<|end_message|><|message_model|><|content_text|>";
            full_text.push_str(close_msg);
            cur_msg_text.push_str(close_msg);
            let mut append_toks = Vec::with_capacity(16);
            if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
            append_toks.extend(tk.encode(close_msg, true));
            for &t in &append_toks { sam.observe_committed(t); }
            if let Some((min_l, max_l, _)) = emargin_cfg {
                eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                eng.set_loops(init_l);
            } else if turbo.fast_emit && cur_loops > 3 {
                synced_hi_pos = stats.end_pos;
                cur_loops = 3;
                eng.set_loops(cur_loops);
            }
            let t_ap = Instant::now();
            if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
            ) {
                prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                pos = stats.end_pos + append_toks.len();
                if cur_loops == init_l { synced_hi_pos = pos; }
                cur_tok = next_tok;
                continue;
            }
        }

        let hit_stop = turn_toks.last().copied().is_some_and(|t| is_stop(tk, t));
        let tool_ctx_ok = stats.end_pos + 1536 < max_ctx;
        if !hit_ans_stop
            && enable_tool
            && hit_stop
        {
            if let Some(code) = extract_python_tool_code(&cur_msg_text) {
                let norm_code = code.trim().to_string();
                let new_code = seen_tool_codes.insert(norm_code);
                let tool_out = if tool_calls < hard_tool_safety_cap && tool_ctx_ok {
                    tool_calls += 1;
                    let mut out = run_python_tool(&code);
                    let is_err = out.contains("Traceback") || out.contains("SyntaxError") || out.contains("TimeoutError") || out.contains("Tool execution error");
                    let new_out = seen_tool_outs.insert(out.clone());
                    if new_code && new_out && !is_err {
                        stale_tool_turns = 0;
                    } else {
                        stale_tool_turns += 1;
                    }
                    if stale_tool_turns >= 2 {
                        out.push_str("\n[BUDGET NOTE: Repeated or errored tool calls yielded no new progress. Stop calling redundant tools and synthesize your final answer now.]");
                    } else if stats.end_pos + 5120 >= max_ctx || tool_calls + 1 == hard_tool_safety_cap {
                        out.push_str("\n[BUDGET NOTE: Approaching context limit — wrap up and present your final answer now.]");
                    }
                    Some(out)
                } else if !tool_exhausted_warned {
                    tool_exhausted_warned = true;
                    Some("[BUDGET NOTE: Context/tool limit reached. Do not call python_exec again. Provide your final answer now.]".to_string())
                } else {
                    None
                };
                if let Some(tool_out) = tool_out {
                    in_thinking = false;
                    think_closed = false;
                    rep.reset();
                    cur_msg_text.clear();
                    let tool_msg = format!("<|message_tool|>python_exec<|content_text|>{tool_out}<|end_message|>");
                    full_text.push_str(&tool_msg);
                    let mut append_toks = Vec::with_capacity(64);
                    if let Some(pt) = stats.pending_tok {
                        append_toks.push(pt);
                    }
                    append_toks.extend(tk.encode(&tool_msg, true));
                    for &t in &append_toks { sam.observe_committed(t); }
                    if let Some((min_l, max_l, _)) = emargin_cfg {
                        eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                        eng.set_loops(init_l);
                    } else {
                        // First python_exec call escalates immediately to full depth (`init_l`)!
                        sync_to_hi(eng, &mut cur_loops, &mut synced_hi_pos, stats.end_pos);
                    }
                    let t_ap = Instant::now();
                    if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                        eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                    ) {
                        prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                        pos = stats.end_pos + append_toks.len();
                        synced_hi_pos = pos;
                        cur_tok = next_tok;
                        continue;
                    }
                }
            }
        }
        // 1-turn AST syntax / unexecuted-tool completion guard (pure local syntax check, 0ms when valid!)
        if enable_tool && prompt_wants_python && repair_turns < 1 && stats.end_pos + 384 < max_ctx {
            if let Some(reason) = check_final_python_syntax(&cur_msg_text) {
                repair_turns += 1;
                think_closed = true;
                in_thinking = false;
                rep.reset();
                cur_msg_text.clear();
                let fix_msg = format!(
                    "<|end_message|><|message_system|><|content_text|>[SYNTAX CHECK: {reason}. Do NOT call python_exec. Output ONLY your complete, syntactically valid final ```python ... ``` solution now.]<|end_message|><|message_model|><|content_text|>"
                );
                full_text.push_str(&fix_msg);
                let mut append_toks = Vec::with_capacity(64);
                if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
                append_toks.extend(tk.encode(&fix_msg, true));
                for &t in &append_toks { sam.observe_committed(t); }
                if let Some((min_l, max_l, _)) = emargin_cfg {
                    eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                    eng.set_loops(init_l);
                } else {
                    sync_to_hi(eng, &mut cur_loops, &mut synced_hi_pos, stats.end_pos);
                }
                let t_ap = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + append_toks.len();
                    synced_hi_pos = pos;
                    cur_tok = next_tok;
                    continue;
                }
            }
        }
        // Blind public-sample execution guard (runs ONLY examples already inside the prompt!)
        if turbo.sample_check && prompt_wants_python && sample_repair_turns < 2 && stats.end_pos + 1024 < max_ctx {
            if let Some(reason) = check_public_samples(&prompt_decoded, &cur_msg_text) {
                sample_repair_turns += 1;
                let allow_brief_think = sample_repair_turns == 1 && stats.end_pos + 3072 < max_ctx;
                think_closed = !allow_brief_think;
                turn_think_cap_override = if allow_brief_think { Some(2560) } else { None };
                in_thinking = false;
                rep.reset();
                cur_msg_text.clear();
                let fix_msg = if allow_brief_think {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[PUBLIC SAMPLE CHECK FAILED: {reason}. Diagnose the bug concisely (use python_exec at most once if needed) and output the corrected complete ```python ... ``` solution.]<|end_message|>"
                    )
                } else {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[PUBLIC SAMPLE CHECK FAILED: {reason}. Do NOT call python_exec. Output ONLY your fixed complete ```python ... ``` solution now.]<|end_message|><|message_model|><|content_text|>"
                    )
                };
                full_text.push_str(&fix_msg);
                let mut append_toks = Vec::with_capacity(64);
                if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
                append_toks.extend(tk.encode(&fix_msg, true));
                for &t in &append_toks { sam.observe_committed(t); }
                if let Some((min_l, max_l, _)) = emargin_cfg {
                    eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                    eng.set_loops(init_l);
                } else {
                    sync_to_hi(eng, &mut cur_loops, &mut synced_hi_pos, stats.end_pos);
                }
                let t_ap = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + append_toks.len();
                    synced_hi_pos = pos;
                    cur_tok = next_tok;
                    continue;
                }
            }
        }
        break;
    }
    let mean_acc = if sum_steps > 0 { sum_acc_toks as f64 / sum_steps as f64 } else { 1.0 };
    let avg_loops = if let Some((min_l, max_l, _)) = emargin_cfg {
        let tot = total_gen.max(1) as f64;
        min_l as f64 + (sum_esc as f64 * (max_l - min_l) as f64) / tot
    } else if total_gen > 0 {
        sum_loop_toks as f64 / total_gen as f64
    } else {
        base_l as f64
    };
    (EvalRun { text: full_text, gen_toks: total_gen, prefill_ms, gen_ms, avg_loops, early_pct: 0.0, tool_calls, mean_acc, think_closed }, probe_escalated)
}

fn run_policy(
    eng: &Engine,
    tk: &Tokenizer,
    ptoks: &[u32],
    policy: PolicyKind,
    max_new: usize,
    enable_tool: bool,
) -> EvalRun {
    let init_l = policy.init_loops(eng.max_passes);
    let headroom = if enable_tool { max_new + 2048 } else { max_new };
    let (mut cur_tok, mut prefill_ms) = prefill_prompt(eng, ptoks, init_l, headroom);
    if max_new == 0 {
        return EvalRun { text: String::new(), gen_toks: 0, prefill_ms, gen_ms: 0.0, avg_loops: init_l as f64, early_pct: 0.0, tool_calls: 0, mean_acc: 1.0, think_closed: false };
    }

    let mut pos = ptoks.len();
    let mut total_gen = 0usize;
    let mut sum_lp = 0usize;
    let mut n_early = 0usize;
    let mut n_steps = 0usize;
    let mut gen_ms = 0.0f64;
    let mut full_text = String::new();
    let mut tool_calls = 0usize;
    let max_tool_turns = if enable_tool { 4usize } else { 0usize };

    loop {
        let mut turn_toks = Vec::with_capacity(512);
        turn_toks.push(cur_tok);
        total_gen += 1;

        let t0 = Instant::now();
        while total_gen < max_new {
            if is_stop(tk, *turn_toks.last().unwrap()) {
                break;
            }
            let (tok, used_lp, early) = policy.step_one(eng, pos);
            sum_lp += used_lp;
            if early { n_early += 1; }
            n_steps += 1;
            pos += 1;
            turn_toks.push(tok);
            total_gen += 1;
        }
        gen_ms += t0.elapsed().as_secs_f64() * 1e3;

        let turn_str = decode_str(tk, &turn_toks);
        full_text.push_str(&turn_str);

        if enable_tool
            && tool_calls < max_tool_turns
            && total_gen + 32 < max_new
            && is_stop(tk, *turn_toks.last().unwrap())
        {
            if let Some(code) = extract_python_tool_code(&turn_str) {
                tool_calls += 1;
                let tool_out = run_python_tool(&code);
                let tool_msg = format!("<|message_tool|>python_exec<|content_text|>{tool_out}<|end_message|>");
                full_text.push_str(&tool_msg);
                let mut append_toks = Vec::with_capacity(64);
                // The stop token at `pos` was not fed through the model yet; include it first for exact KV continuity.
                append_toks.push(*turn_toks.last().unwrap());
                append_toks.extend(tk.encode(&tool_msg, true));
                let (next_tok, p_ms) = prefill_append(eng, pos, &append_toks, init_l);
                prefill_ms += p_ms;
                pos += append_toks.len();
                cur_tok = next_tok;
                continue;
            }
        }
        break;
    }

    let avg_loops = if n_steps > 0 { sum_lp as f64 / n_steps as f64 } else { init_l as f64 };
    let early_pct = if n_steps > 0 { 100.0 * n_early as f64 / n_steps as f64 } else { 0.0 };
    EvalRun { text: full_text, gen_toks: total_gen, prefill_ms, gen_ms, avg_loops, early_pct, tool_calls, mean_acc: 1.0, think_closed: false }
}

#[allow(clippy::too_many_arguments)]
pub fn run_prompts_eval(
    eng: &Engine,
    tk: &Tokenizer,
    mut dspark: Option<&mut DSpark>,
    prompts_file: &str,
    configs_csv: &str,
    effort: &str,
    max_new: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
) {
    let raw = std::fs::read_to_string(prompts_file).expect("read prompts file");
    let mut items: Vec<(String, String)> = Vec::new();
    for ln in raw.lines() {
        let s = ln.trim();
        if s.is_empty() { continue; }
        if let Some((id, prompt)) = s.split_once('\t') {
            items.push((id.to_string(), prompt.replace("\\n", "\n")));
        }
    }
    let esc = |x: &str| {
        let mut o = String::with_capacity(x.len() + 16);
        for ch in x.chars() {
            match ch {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    };

    let mut rng = if seed == 0 { 42 } else { seed };
    for cfg in configs_csv.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = cfg.split('+').collect();
        let base_cfg = parts[0];
        let flags = &parts[1..];
        let enable_tool = flags.iter().any(|&f| f == "tool");
        let use_dspark = flags.iter().any(|&f| f == "dspark");
        let wave_cfg: Option<(usize, usize)> = flags.iter().find_map(|&f| {
            if f == "wave" {
                Some((4608, 2))
            } else if let Some(rest) = f.strip_prefix("wave:") {
                let p: Vec<&str> = rest.split(':').collect();
                let stall = p.first().and_then(|v| v.parse().ok()).unwrap_or(4608);
                let max_w = p.get(1).and_then(|v| v.parse().ok()).unwrap_or(2);
                Some((stall, max_w))
            } else {
                None
            }
        });
        let ramp_cfg: Option<(usize, usize, usize)> = flags.iter().find_map(|&f| {
            if f == "ramp" {
                Some((3, 4, 1536))
            } else if let Some(rest) = f.strip_prefix("ramp:") {
                let p: Vec<&str> = rest.split(':').collect();
                let lo = p.first().and_then(|v| v.parse().ok()).unwrap_or(3);
                let hi = p.get(1).and_then(|v| v.parse().ok()).unwrap_or(4);
                let thr = p.get(2).and_then(|v| v.parse().ok()).unwrap_or(1536);
                Some((lo, hi, thr))
            } else {
                None
            }
        });
        let turbo_cfg = CodingTurboCfg {
            wave: wave_cfg,
            ramp: ramp_cfg,
            fast_emit: flags.iter().any(|&f| f == "fast_emit"),
            sample_check: flags.iter().any(|&f| f == "sample_check"),
        };
        configure_turbo(eng, tk, flags);
        let policy = PolicyKind::parse(base_cfg, eng.max_passes);

        for (id, prompt) in &items {
            let tool_hdr = if enable_tool { TOOL_DECLARE_PYTHON } else { "" };
            let suffix = if effort == "0" && !enable_tool { "<|message_model|><|content_text|>" } else { "" };
            let full = format!(
                "{tool_hdr}<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>{suffix}"
            );
            let ptoks = tk.encode(&full, true);
            let res = if use_dspark {
                let ds = dspark.as_deref_mut().expect("+dspark requested but --dspark PATH not provided");
                run_policy_dspark(eng, tk, ds, &ptoks, policy, effort, max_new, enable_tool, turbo_cfg, temp, top_p, top_k, &mut rng)
            } else {
                run_policy(eng, tk, &ptoks, policy, max_new, enable_tool)
            };
            println!(
                "{{\"cfg\":\"{}\",\"id\":\"{}\",\"gen_toks\":{},\"gen_ms\":{:.2},\"prefill_ms\":{:.2},\"avg_loops\":{:.2},\"early_1l_pct\":{:.1},\"tool_calls\":{},\"mean_acc\":{:.2},\"think_closed\":{},\"text\":\"{}\"}}",
                esc(cfg), esc(id), res.gen_toks, res.gen_ms, res.prefill_ms, res.avg_loops, res.early_pct, res.tool_calls, res.mean_acc, res.think_closed, esc(&res.text)
            );
        }
    }
}
