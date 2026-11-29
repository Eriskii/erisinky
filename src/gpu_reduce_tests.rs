//! GPU-vs-CPU checks for the reductions that `fused_reductions_ok` gates. Needs a Metal device.

use crate::engine::*;
use crate::metal::*;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};

/// splitmix64: deterministic inputs without a dev-dependency
pub(crate) struct Rng(pub u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub(crate) fn f(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32) }
}

fn bf16(x: f32) -> u16 { (x.to_bits() >> 16) as u16 }
fn unbf16(u: u16) -> f32 { f32::from_bits((u as u32) << 16) }

pub(crate) fn gpu() -> Gpu { Gpu::new(include_str!("kernels.metal"), &[]) }

/// One controller job's inputs, laid out the way `k_ctrl_apply` reads them.
pub(crate) struct CtrlCase { pub u: Vec<f32>, pub m: Vec<f32>, pub g: Vec<f32>, pub gain: Vec<u16>, pub forget: Vec<u16>, pub w: Option<Vec<f32>> }

impl CtrlCase {
    pub(crate) fn random(r: &mut Rng, norm: bool) -> CtrlCase {
        CtrlCase {
            u: (0..E).map(|_| r.f(-2.0, 2.0)).collect(),
            m: (0..E).map(|_| r.f(-2.0, 2.0)).collect(),
            g: (0..64).map(|_| r.f(-1.0, 1.0)).collect(),
            gain: (0..E * 64).map(|_| bf16(r.f(-0.2, 0.2))).collect(),
            forget: (0..E * 64).map(|_| bf16(r.f(-0.2, 0.2))).collect(),
            w: norm.then(|| (0..E).map(|_| r.f(0.5, 1.5)).collect()),
        }
    }

    /// out = u*(1 - tanh(F.g)) + tanh(G.g)*m, then RMSNorm(eps 1e-6) * w when a norm weight is present
    pub(crate) fn reference(&self) -> Vec<f32> {
        let dot = |rows: &[u16], ch: usize| (0..64).map(|k| unbf16(rows[ch * 64 + k]) * self.g[k]).sum::<f32>();
        let o: Vec<f32> = (0..E).map(|ch| {
            let (u, m) = (self.u[ch], self.m[ch]);
            u - dot(&self.forget, ch).tanh() * u + dot(&self.gain, ch).tanh() * m
        }).collect();
        match &self.w {
            None => o,
            Some(w) => {
                let r = 1.0 / ((o.iter().map(|x| x * x).sum::<f32>() / E as f32) + 1e-6).sqrt();
                o.iter().zip(w).map(|(x, w)| x * r * w).collect()
            }
        }
    }
}

/// Runs `k_ctrl_apply` over `cases` (one job each, decode: one token) `reps` times in one command buffer, either
/// with the fused RMSNorm tail or with the norm split out into `k_norm`. Returns each rep's outputs.
pub(crate) fn run_ctrl(gpu: &Gpu, cases: &[CtrlCase], reps: usize, fused: bool) -> Vec<Vec<Vec<f32>>> {
    assert!(cases.len() <= 4);
    let mut pb: Vec<u8> = Vec::new();
    let mut put = |pb: &mut Vec<u8>, bytes: &[u8]| -> u32 { while pb.len() % 256 != 0 { pb.push(0) } let o = pb.len(); pb.extend_from_slice(bytes); o as u32 };
    let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let le32 = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // per rep and job, in floats: u, m, g, res, ss - each rep gets its own copy so reps can't read each other's output
    let per_job = 3 * E + 64 + 128;
    let mut a_init = vec![0f32; reps * cases.len() * per_job];
    let mut jobs = vec![];
    for (j, c) in cases.iter().enumerate() {
        let gain_off = put(&mut pb, &le16(&c.gain));
        let forget_off = put(&mut pb, &le16(&c.forget));
        let norm_w = c.w.as_ref().map(|w| put(&mut pb, &le32(w)) as i32).unwrap_or(-1);
        jobs.push((j, gain_off, forget_off, norm_w));
    }
    let base = |rep: usize, j: usize| (rep * cases.len() + j) * per_job;
    for rep in 0..reps {
        for (j, c) in cases.iter().enumerate() {
            let b = base(rep, j);
            a_init[b..b + E].copy_from_slice(&c.u);
            a_init[b + E..b + 2 * E].copy_from_slice(&c.m);
            a_init[b + 2 * E..b + 2 * E + 64].copy_from_slice(&c.g);
        }
    }
    let pbuf = gpu.buffer_with(&pb);
    let abuf = gpu.buffer_with(&le32(&a_init));
    let ctr = gpu.buffer(64 * 4);
    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.buf(&pbuf, 0, 1);
    e.buf(&abuf, 0, 2);
    e.buf(&ctr, 0, 7);
    for rep in 0..reps {
        let mut a = CtrlArgs { n_c: cases.len() as u32, ..Default::default() };
        for &(j, gain_off, forget_off, norm_w) in &jobs {
            let b = base(rep, j) as u32;
            a.job[j] = CtrlJob { u_off: b, m_off: b + E as u32, d_off: 0, out_off: b + 2 * E as u32, gain_off, forget_off,
                                 res_out: b + 2 * E as u32 + 64, ss_off: b + 3 * E as u32 + 64, norm_w, ctr: 8 + j as u32 };
        }
        let na = if fused { NormArgs::default() } else { split_ctrl_norm(&mut a) };
        e.pso(&gpu.pso("k_ctrl_apply"));
        e.bytes(&a, 5);
        e.dispatch((E / 32, cases.len(), 1), 256);
        e.barrier();
        if na.n > 0 {
            e.pso(&gpu.pso("k_norm"));
            e.bytes(&na, 5);
            e.dispatch((na.n as usize, 1, 1), 256);
            e.barrier();
        }
    }
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    let out = unsafe { std::slice::from_raw_parts(abuf.contents().as_ptr() as *const f32, a_init.len()) };
    (0..reps).map(|rep| (0..cases.len()).map(|j| {
        let b = base(rep, j) + 2 * E + 64;
        out[b..b + E].to_vec()
    }).collect()).collect()
}

/// First (index, got, want) where `got` is non-finite or differs from `want` beyond fast-math tolerance.
pub(crate) fn mismatch(got: &[f32], want: &[f32]) -> Option<(usize, f32, f32)> {
    got.iter().zip(want).enumerate()
        .find(|(_, (g, w))| !g.is_finite() || (*g - *w).abs() > 2e-3 + 2e-3 * w.abs())
        .map(|(i, (g, w))| (i, *g, *w))
}

fn check_ctrl(fused: bool, reps: usize) {
    let gpu = gpu();
    let mut r = Rng(0x1234);
    // the engine's shapes: up to three normed controllers in one dispatch, plus an un-normed one
    let cases = vec![CtrlCase::random(&mut r, true), CtrlCase::random(&mut r, true), CtrlCase::random(&mut r, true), CtrlCase::random(&mut r, false)];
    let want: Vec<Vec<f32>> = cases.iter().map(|c| c.reference()).collect();
    let got = run_ctrl(&gpu, &cases, reps, fused);
    let want = &want;
    let bad: Vec<String> = got.iter().enumerate().flat_map(|(rep, jobs)| jobs.iter().enumerate().filter_map(move |(j, o)| {
        mismatch(o, &want[j]).map(|(i, g, w)| format!("rep {rep} job {j} ch {i}: got {g}, want {w}"))
    })).collect();
    assert!(bad.is_empty(), "{} of {} job outputs wrong; first: {}", bad.len(), reps * cases.len(), bad[0]);
}

#[test]
fn ctrl_apply_split_norm_matches_reference() { check_ctrl(false, 256); }

/// The path the engine picks on this device. On Apple7 the fused tail reads stale partial sums from other
/// threadgroups, so this fails there unless `fused_reductions_ok` routes it through `k_norm`.
#[test]
fn ctrl_apply_selected_path_matches_reference() {
    let fused = fused_reductions_ok(&gpu());
    check_ctrl(fused, 256);
}

/// Always the fused tail; fails on Apple7 (see `fused_reductions_ok`). Run with `--ignored` to probe a device.
#[test]
#[ignore]
fn ctrl_apply_fused_norm_matches_reference() { check_ctrl(true, 256); }


/// Router logits = W.x (bf16 W, 128 x E), then top-k either fused into k_mv (post == 1) or as a separate k_topk.
/// Returns (logits as written, picked ids).
pub(crate) fn run_router(gpu: &Gpu, w: &[u16], x: &[f32], bias: &[f32], fused: bool, reps: usize) -> Vec<(Vec<f32>, Vec<usize>)> {
    let mut pb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias_off = pb.len() as u32;
    pb.extend(bias.iter().flat_map(|v| v.to_le_bytes()));
    let pbuf = gpu.buffer_with(&pb);
    // per rep, in floats: x (E), logits (NEXP), sel (2*TOPK), padded to 64
    let per = (E + NEXP + 2 * TOPK).div_ceil(64) * 64;
    let mut a = vec![0f32; reps * per];
    for r in 0..reps { a[r * per..r * per + E].copy_from_slice(x); }
    let ab = gpu.buffer_with(&a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let ctr = gpu.buffer(64 * 4);
    let cs = gpu.buffer(64);
    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.buf(&pbuf, 0, 0); e.buf(&pbuf, 0, 1); e.buf(&ab, 0, 2); e.buf(&cs, 0, 4); e.buf(&ctr, 0, 7);
    for r in 0..reps {
        let b = (r * per) as u32;
        let (lo, so) = (b + E as u32, b + (E + NEXP) as u32);
        let mut seg = Engine::seg_pb(0, NEXP as u32, E as u32, b, lo);
        seg.tg_start = 0;
        let mut mv = MvArgs { nseg: 1, post: fused as u32, ctr: 12, bias_off, sel_off: so, wscale: 1.0, ..Default::default() };
        mv.seg[0] = seg;
        e.pso(&gpu.pso("k_mv")); e.bytes(&mv, 5); e.dispatch((NEXP.div_ceil(8), 1, 1), 128); e.barrier();
        if !fused {
            let t = MoeArgs { logits_off: lo, bias_off, sel_off: so, wscale: 1.0, ..Default::default() };
            e.pso(&gpu.pso("k_topk")); e.bytes(&t, 5); e.dispatch((1, 1, 1), 32); e.barrier();
        }
    }
    e.end(); cb.commit(); cb.waitUntilCompleted();
    let out = unsafe { std::slice::from_raw_parts(ab.contents().as_ptr() as *const f32, a.len()) };
    (0..reps).map(|r| {
        let b = r * per;
        (out[b + E..b + E + NEXP].to_vec(), (0..TOPK).map(|k| out[b + E + NEXP + k] as usize).collect())
    }).collect()
}

/// CPU top-k with the kernel's rule: score = sigmoid(logit) + bias, ties to the lower index. Exact on the GPU's own logits
/// up to sigmoid rounding, so only cases whose k-th/(k+1)-th score gap exceeds that rounding are compared.
pub(crate) fn cpu_topk(lg: &[f32], bias: &[f32]) -> Option<Vec<usize>> {
    let s: Vec<f32> = (0..NEXP).map(|e| 1.0 / (1.0 + (-lg[e]).exp()) + bias[e]).collect();
    let mut idx: Vec<usize> = (0..NEXP).collect();
    idx.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap().then(a.cmp(&b)));
    (s[idx[TOPK - 1]] - s[idx[TOPK]] > 1e-5).then(|| { let mut v = idx[..TOPK].to_vec(); v.sort(); v })
}

pub(crate) fn router_case(seed: u64) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    let mut r = Rng(seed);
    let w = (0..NEXP * E).map(|_| (r.f(-0.05, 0.05).to_bits() >> 16) as u16).collect();
    let x = (0..E).map(|_| r.f(-1.0, 1.0)).collect();
    let bias = (0..NEXP).map(|_| r.f(-0.1, 0.1)).collect();
    (w, x, bias)
}

/// (reps whose picks differ from the CPU top-k of the written logits, reps compared)
pub(crate) fn router_bad(gpu: &Gpu, fused: bool, seed: u64, reps: usize) -> (usize, usize) {
    let (w, x, bias) = router_case(seed);
    let res = run_router(gpu, &w, &x, &bias, fused, reps);
    let (mut bad, mut checked) = (0, 0);
    for (lg, ids) in &res {
        if let Some(want) = cpu_topk(lg, &bias) {
            checked += 1;
            let mut got = ids.clone(); got.sort();
            if got != want { bad += 1; }
        }
    }
    (bad, checked)
}

fn check_router(fused: bool) {
    let gpu = gpu();
    let (mut bad, mut checked) = (0, 0);
    for seed in 0..8 { let (b, c) = router_bad(&gpu, fused, seed, 16); bad += b; checked += c; }
    assert!(checked > 0 && bad == 0, "{bad}/{checked} reps picked the wrong experts");
}

#[test]
fn router_topk_split_matches_logits() { check_router(false); }

/// The path the engine picks on this device. On Apple7 the fused top-k in k_mv sees only part of the logits the
/// other threadgroups wrote, so this fails there unless `fused_reductions_ok` routes it through `k_topk`.
#[test]
fn router_topk_selected_path_matches_logits() { check_router(fused_reductions_ok(&gpu())); }

/// Always the fused top-k; fails on Apple7. Run with `--ignored` to probe a device.
#[test]
#[ignore]
fn router_topk_fused_matches_logits() { check_router(true); }
