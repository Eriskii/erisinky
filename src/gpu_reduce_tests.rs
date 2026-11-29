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
fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 { s } else if e >= 31 { s | 0x7c00 } else { s | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16 }
}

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
    let put = |pb: &mut Vec<u8>, bytes: &[u8]| -> u32 { while pb.len() % 256 != 0 { pb.push(0) } let o = pb.len(); pb.extend_from_slice(bytes); o as u32 };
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


const ROUTER_WSCALE: f32 = 2.5;

/// Router logits = W.x (bf16 W, 128 x E), then top-k either fused into k_mv (post == 1) or as a separate k_topk.
/// Returns (logits as written, picked ids, picked weights).
pub(crate) fn run_router(gpu: &Gpu, w: &[u16], x: &[f32], bias: &[f32], fused: bool, reps: usize) -> Vec<(Vec<f32>, Vec<usize>, Vec<f32>)> {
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
        let mut mv = MvArgs { nseg: 1, post: fused as u32, ctr: 12, bias_off, sel_off: so, wscale: ROUTER_WSCALE, ..Default::default() };
        mv.seg[0] = seg;
        e.pso(&gpu.pso("k_mv")); e.bytes(&mv, 5); e.dispatch((NEXP.div_ceil(8), 1, 1), 128); e.barrier();
        if !fused {
            let t = MoeArgs { logits_off: lo, bias_off, sel_off: so, wscale: ROUTER_WSCALE, ..Default::default() };
            e.pso(&gpu.pso("k_topk")); e.bytes(&t, 5); e.dispatch((1, 1, 1), 32); e.barrier();
        }
    }
    e.end(); cb.commit(); cb.waitUntilCompleted();
    let out = unsafe { std::slice::from_raw_parts(ab.contents().as_ptr() as *const f32, a.len()) };
    (0..reps).map(|r| {
        let b = r * per;
        let so = b + E + NEXP;
        (out[b + E..so].to_vec(), (0..TOPK).map(|k| out[so + k] as usize).collect(), out[so + TOPK..so + 2 * TOPK].to_vec())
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

/// (reps whose picks or normalized weights differ from the CPU top-k of the written logits, reps compared)
pub(crate) fn router_bad(gpu: &Gpu, fused: bool, seed: u64, reps: usize) -> (usize, usize) {
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (w, x, bias) = router_case(seed);
    let res = run_router(gpu, &w, &x, &bias, fused, reps);
    let (mut bad, mut checked) = (0, 0);
    for (lg, ids, ws) in &res {
        if let Some(want) = cpu_topk(lg, &bias) {
            checked += 1;
            let mut got = ids.clone(); got.sort();
            if got != want { bad += 1; continue; }
            let tot: f32 = ids.iter().map(|&i| sig(lg[i])).sum();
            let w_bad = ids.iter().zip(ws).any(|(&i, &w)| !w.is_finite() || (w - sig(lg[i]) / tot * ROUTER_WSCALE).abs() > 1e-4 * ROUTER_WSCALE);
            if w_bad { bad += 1; }
        }
    }
    (bad, checked)
}

fn check_router(fused: bool) {
    let gpu = gpu();
    let (mut bad, mut checked) = (0, 0);
    for seed in 0..8 { let (b, c) = router_bad(&gpu, fused, seed, 16); bad += b; checked += c; }
    assert!(checked > 0 && bad == 0, "{bad}/{checked} reps picked wrong experts or weights");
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


/// CPU combine of `k_attn` split partials (`M, L, O[0..HD]` per `(head, split)`), matching `k_attn_combine`:
/// zero-logit sink (`M >= 0`, `exp(-M)` in denominator) and sigmoid output gate.
pub(crate) fn cpu_attn_combine(part: &[f32], nsplit: usize, gate: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; NH * HD];
    for h in 0..NH {
        let p = &part[h * nsplit * (HD + 2)..(h + 1) * nsplit * (HD + 2)];
        let m = (0..nsplit).map(|s| p[s * (HD + 2)]).fold(0.0f32, f32::max);
        let l = (-m).exp() + (0..nsplit).map(|s| (p[s * (HD + 2)] - m).exp() * p[s * (HD + 2) + 1]).sum::<f32>();
        for d in 0..HD {
            let o: f32 = (0..nsplit).map(|s| (p[s * (HD + 2)] - m).exp() * p[s * (HD + 2) + 2 + d]).sum();
            let g = gate[h * HD + d];
            out[h * HD + d] = o / l / (1.0 + (-g).exp());
        }
    }
    out
}

/// Runs split-K `k_attn` (`nsplit` splits per KV head, `noown = 1` so `KV`/`CS` are read-only) `reps` times in one
/// command buffer, combining either via the fused `last_tg` tail (`pad == 0`) or a separate `k_attn_combine` (`pad == 1`).
/// Returns `(partials as written, gate, combined output)` per rep.
pub(crate) fn run_attn(gpu: &Gpu, seed: u64, nkeys: usize, kps: usize, fused: bool, reps: usize) -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let nsplit = nkeys.div_ceil(kps);
    let mut r = Rng(seed);
    let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let le32 = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let put = |pb: &mut Vec<u8>, bytes: &[u8]| -> u32 { while pb.len() % 256 != 0 { pb.push(0) } let o = pb.len(); pb.extend_from_slice(bytes); o as u32 };
    let mut pb = Vec::new();
    let qclip: Vec<f32> = (0..NH * HD).map(|_| r.f(0.5, 1.5)).collect();
    let relclip: Vec<f32> = (0..NH * NREL).map(|_| r.f(0.5, 1.5)).collect();
    let relbias: Vec<f32> = (0..(nkeys + 1) * NREL).map(|_| r.f(-0.2, 0.2)).collect();
    let qclip_w = put(&mut pb, &le32(&qclip));
    let relclip_w = put(&mut pb, &le32(&relclip));
    let relbias_w = put(&mut pb, &le32(&relbias));
    let kv: Vec<u16> = (0..2 * NKV * nkeys * HD).map(|_| f16(r.f(-1.0, 1.0))).collect();
    let q: Vec<f32> = (0..NH * HD).map(|_| r.f(-1.0, 1.0)).collect();
    let rel: Vec<f32> = (0..NH * NREL).map(|_| r.f(-1.0, 1.0)).collect();
    let sink: Vec<f32> = (0..NH).map(|_| r.f(-1.0, 1.0)).collect();
    let gate: Vec<f32> = (0..NH * HD).map(|_| r.f(-2.0, 2.0)).collect();

    let n_part = NH * nsplit * (HD + 2);
    let per = (NH * HD + NH * NREL + NH + NH * HD + n_part + NH * HD).div_ceil(64) * 64;
    let mut a_init = vec![0f32; reps * per];
    for rep in 0..reps {
        let b = rep * per;
        let r_off = b + NH * HD;
        let sink_off = r_off + NH * NREL;
        let gate_off = sink_off + NH;
        let out_off = gate_off + NH * HD + n_part;
        a_init[b..r_off].copy_from_slice(&q);
        a_init[r_off..sink_off].copy_from_slice(&rel);
        a_init[sink_off..gate_off].copy_from_slice(&sink);
        a_init[gate_off..gate_off + NH * HD].copy_from_slice(&gate);
        a_init[out_off..out_off + NH * HD].fill(-1.0);
    }
    let pbuf = gpu.buffer_with(&pb);
    let abuf = gpu.buffer_with(&le32(&a_init));
    let kvbuf = gpu.buffer_with(&le16(&kv));
    let cs = gpu.buffer(64);
    let ctr = gpu.buffer(64 * 4);
    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.buf(&pbuf, 0, 1); e.buf(&abuf, 0, 2); e.buf(&kvbuf, 0, 3); e.buf(&cs, 0, 4); e.buf(&ctr, 0, 7);
    for rep in 0..reps {
        let b = (rep * per) as u32;
        let r_off = b + (NH * HD) as u32;
        let sink_off = r_off + (NH * NREL) as u32;
        let gate_off = sink_off + NH as u32;
        let part_off = gate_off + (NH * HD) as u32;
        let out_off = part_off + n_part as u32;
        let aa = AttnArgs {
            pos: nkeys as u32, nkeys: nkeys as u32, first_pos: 0, ring: 0, cap: nkeys as u32,
            k_base: 0, v_base: (NKV * nkeys * HD) as u32, cs_off: 0,
            q_off: b, k_off: 0, v_off: 0, r_off, sink_off, kdyn_off: -1, vdyn_off: -1, part_off,
            kconv_w: 0, vconv_w: 0, qclip_w, relclip_w, relbias_w, tau: 1.0,
            kps: kps as u32, nsplit: nsplit as u32,
            ctr: 0, gate_off, out_off, pad: (!fused) as u32,
            sp0: 0, noown: 1, gstr: (nkeys * HD) as u32, istr: HD as u32, idx0: 0, lastbias: 0.0,
        };
        e.pso(&gpu.pso("k_attn")); e.bytes(&aa, 5); e.dispatch((nsplit, NKV, 1), 128); e.barrier();
        if !fused {
            let ca = CombineArgs { part_off, nsplit: nsplit as u32, gate_off, out_off };
            e.pso(&gpu.pso("k_attn_combine")); e.bytes(&ca, 5); e.dispatch((NH, 1, 1), 128); e.barrier();
        }
    }
    e.end(); cb.commit(); cb.waitUntilCompleted();
    let out = unsafe { std::slice::from_raw_parts(abuf.contents().as_ptr() as *const f32, a_init.len()) };
    (0..reps).map(|rep| {
        let b = rep * per;
        let gate_off = b + NH * HD + NH * NREL + NH;
        let part_off = gate_off + NH * HD;
        let out_off = part_off + n_part;
        (out[part_off..out_off].to_vec(), out[gate_off..part_off].to_vec(), out[out_off..out_off + NH * HD].to_vec())
    }).collect()
}

fn check_attn(fused: bool, reps: usize) {
    let gpu = gpu();
    let (nkeys, kps) = (1024, 32);
    let nsplit = nkeys / kps;
    let res = run_attn(&gpu, 0x5678, nkeys, kps, fused, reps);
    let bad: Vec<String> = res.iter().enumerate().filter_map(|(rep, (part, gate, got))| {
        let want = cpu_attn_combine(part, nsplit, gate);
        mismatch(got, &want).map(|(i, g, w)| format!("rep {rep} idx {i}: got {g}, want {w}"))
    }).collect();
    assert!(bad.is_empty(), "{} of {} reps wrong; first: {}", bad.len(), reps, bad[0]);
}

#[test]
fn attn_combine_split_matches_partials() { check_attn(false, 64); }

/// The path the engine picks when `INK_FUSE_COMB` is set on this device (`sep_comb` forces `k_attn_combine` outside Apple10).
#[test]
fn attn_combine_selected_path_matches_partials() { check_attn(fused_reductions_ok(&gpu()), 64); }

/// Always the fused `last_tg` combine in `k_attn`; fails on Apple7. Run with `--ignored` to probe a device.
#[test]
#[ignore]
fn attn_combine_fused_matches_partials() { check_attn(true, 64); }
