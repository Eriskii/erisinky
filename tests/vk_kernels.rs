//! Kernel-level tests and microbenchmarks for the hand-written Vulkan kernels (shaders/xe_*.slang):
//! `cargo test --release --test vk_kernels -- --nocapture` (benchmarks: add `--ignored`).
#![cfg(not(target_os = "macos"))]

use inkling::gpu::prelude::*;
use inkling::gpu::{Buf, Enc, Gpu};

fn run(g: &Gpu, f: impl FnOnce(&Enc)) -> f64 {
    let cb = g.cmd();
    let e = Enc::new(&cb);
    f(&e);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    cb.GPUEndTime() - cb.GPUStartTime()
}

fn f16(x: f32) -> u16 {
    // round-to-nearest f32 -> f16 (normal range only; enough for test data)
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let a = x.abs();
    if a < 6.1e-5 { return s; }
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    if m & 0x1000 != 0 && (m & 0x2fff) != 0 { h += 1; }
    s | h as u16
}
fn h2f(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((h >> 10) & 31) as i32, (h & 1023) as f32);
    if e == 0 { s * m * 2f32.powi(-24) } else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0 }
}

/// random Q4_K rows (144-byte blocks of 256): d, dmin small, random scales / nibbles
fn q4k_rows(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let nb = k / 256;
    let mut w = vec![0u8; rows * nb * 144];
    for blk in w.chunks_exact_mut(144) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        blk[0..2].copy_from_slice(&f16(0.002 + 0.002 * rng.f().abs()).to_le_bytes());
        blk[2..4].copy_from_slice(&f16(0.001 + 0.001 * rng.f().abs()).to_le_bytes());
    }
    w
}

/// ggml's Q4_K dequantization of one row
fn q4k_deq(row: &[u8], k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(k);
    for blk in row.chunks_exact(144).take(k / 256) {
        let d = h2f(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = h2f(u16::from_le_bytes([blk[2], blk[3]]));
        let sc = &blk[4..16];
        let qs = &blk[16..144];
        let scale_min = |j: usize| -> (f32, f32) {
            if j < 4 { ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32) }
            else { (((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)) as f32, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32) }
        };
        for pair in 0..4 {
            let (s0, m0) = scale_min(2 * pair);
            let (s1, m1) = scale_min(2 * pair + 1);
            for l in 0..32 { out.push(d * s0 * (qs[pair * 32 + l] & 0xF) as f32 - dmin * m0); }
            for l in 0..32 { out.push(d * s1 * (qs[pair * 32 + l] >> 4) as f32 - dmin * m1); }
        }
    }
    out
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct HSeg { w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, tile_start: u32, xh_off: u32, out_off: u32, ldo: u32, wsrc: u32, hout: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GemmHArgs { nseg: u32, t: u32, pad: [u32; 2], seg: [HSeg; 10] }

struct GemmCase { w: Buf, a: Buf, wq: Vec<u8>, x: Vec<u16>, rows: usize, k: usize, t: usize, out_off: usize }

fn gemm_case(g: &Gpu, rows: usize, k: usize, t: usize, seed: u64) -> GemmCase {
    let mut rng = Rng(seed);
    let wq = q4k_rows(rows, k, &mut rng);
    // INK_X_OUTLIERS=s: every 37th channel scaled by s (heavy-tailed activations, like the model's)
    let os: f32 = std::env::var("INK_X_OUTLIERS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let x: Vec<u16> = (0..t * k).map(|i| f16(rng.f() * if (i % k) % 37 == 0 { os } else { 1.0 })).collect();
    let w = g.buffer_with(&wq);
    let xh_floats = (t * k).div_ceil(2).next_multiple_of(64);
    let a = g.buffer((xh_floats + t * rows + t * k / 32 + 8192) * 4);   // X | Y | Q4_K token sums
    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), a.contents().as_ptr() as *mut u16, x.len()) };
    GemmCase { w, a, wq, x, rows, k, t, out_off: xh_floats }
}

fn gemm_args(c: &GemmCase) -> GemmHArgs {
    let mut a = GemmHArgs { nseg: 1, t: c.t as u32, ..Default::default() };
    a.seg[0] = HSeg { row_bytes: (c.k / 256 * 144) as u32, wtype: 12, nrows: c.rows as u32, k: c.k as u32, xh_off: 0,
                      out_off: c.out_off as u32, ldo: c.rows as u32, ..Default::default() };
    a
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct XsumArgs { xh_off: u32, ldx: u32, k: u32, rows: u32, out_off: u32 }
#[repr(C)] #[derive(Clone, Copy)]
struct GemmQ4Args { nseg: u32, t: u32, pad: [u32; 2], seg: [HSeg; 10], xs_off: [u32; 10] }

/// token sums of `rows` X rows (k halves each, at `xh_off`) to `out_off` (k_xsum), then a barrier
fn dispatch_xsum(g: &Gpu, e: &Enc, a: &Buf, xh_off: u32, k: usize, rows: usize, out_off: u32) {
    let xa = XsumArgs { xh_off, ldx: k as u32, k: k as u32, rows: rows as u32, out_off };
    e.pso(&g.pso("k_xsum")); e.buf(a, 0, 2); e.bytes(&xa, 5);
    e.dispatch(((rows * k / 8).div_ceil(256), 1, 1), 256);
    e.barrier();
}

fn dispatch_gemm(g: &Gpu, e: &Enc, c: &GemmCase, name: &str) {
    let a = gemm_args(c);
    if name == "k_gemm_q4k_2x8" {   // token sums, then 32 NTG tokens x 32 NRG rows per threadgroup of 16 NTG NRG
        let (ntg, nrg) = (2, 8);
        let xs_off = (c.out_off + c.t * c.rows) as u32;
        if std::env::var_os("INK_BENCH_NO_XSUM").is_none() { dispatch_xsum(g, e, &c.a, 0, c.k, c.t, xs_off); }
        let q = GemmQ4Args { nseg: 1, t: c.t as u32, pad: [0; 2], seg: a.seg, xs_off: [xs_off; 10] };
        e.pso(&g.pso(name));
        e.buf(&c.w, 0, 0); e.buf(&c.w, 0, 1); e.buf(&c.a, 0, 2); e.bytes(&q, 5);
        e.dispatch((c.t.div_ceil(32 * ntg), c.rows.div_ceil(32 * nrg), 1), 16 * ntg * nrg);
        return;
    }
    e.pso(&g.pso(name));
    e.buf(&c.w, 0, 0); e.buf(&c.w, 0, 1); e.buf(&c.a, 0, 2); e.bytes(&a, 5);
    // k_gemm_rd_<NTB>_<NRB>: 256 threads, 64 rows x (16 / (4 / NRB)) * NTB * 8 tokens per threadgroup
    let (tok, tg) = if let Some(s) = name.strip_prefix("k_gemm_rd_") {
        let v: Vec<usize> = s.split('_').map(|x| x.parse().unwrap()).collect();
        (16 / (4 / v[1]) * v[0] * 8, 256)
    } else if name.ends_with('8') { (128, 256) } else { (64, 128) };
    e.dispatch((c.t.div_ceil(tok), c.rows.div_ceil(64), 1), tg);
}

#[test]
fn gemm_sg_matches_cpu() {
    let g = Gpu::new("", &[]);
    for (name, rows, k, t) in [("k_gemm_sg8", 136, 512, 141), ("k_gemm_sg4", 64, 256, 37), ("k_gemm_q4k_2x8", 300, 768, 141), ("k_gemm_q4k_2x8", 64, 256, 37), ("k_gemm_q4k_2x8", 520, 2304, 77)] {
        let c = gemm_case(&g, rows, k, t, 7);
        run(&g, |e| dispatch_gemm(&g, e, &c, name));
        let y = unsafe { std::slice::from_raw_parts((c.a.contents().as_ptr() as *const f32).add(c.out_off), t * rows) };
        let rb = k / 256 * 144;
        // error relative to the output RMS (weights are rounded to half once, like the Metal kernels)
        let (mut worst, mut ss) = (0f32, 0f64);
        for r in 0..rows {
            let wr = q4k_deq(&c.wq[r * rb..(r + 1) * rb], k);
            for tt in 0..t {
                let want: f32 = (0..k).map(|i| wr[i] * h2f(c.x[tt * k + i])).sum();
                worst = worst.max((y[tt * rows + r] - want).abs());
                ss += (want * want) as f64;
            }
        }
        let rms = (ss / (rows * t) as f64).sqrt() as f32;
        println!("{name} {rows}x{k} T={t}: max abs err {worst:.3e} (output rms {rms:.3})");
        assert!(worst < 2e-3 * rms.max(1.0) * (k as f32).sqrt(), "{name}: max abs error {worst} vs rms {rms}");
    }
}

/// real Q4_K weights (INK_GGUF; default the Inkling-2-Mini Q4_K_M): integer-B vs fp16-dequantizing GEMM against an fp32 CPU
/// reference, with heavy-tailed activations. (Ignored: needs the model file.)
#[test]
#[ignore]
fn q4k_real_weights() {
    let path = std::env::var("INK_GGUF").unwrap_or("/data/models/Inkling-2-Mini/Inkling-2-Mini-Q4_K_M.gguf".into());
    let gg = inkling::gguf::Gguf::open(&path).unwrap();
    let name = std::env::var("INK_TENSOR").unwrap_or("blk.0.attn_q.weight".into());
    let tn = gg.tensor(&name);
    let (k, rows_all) = (tn.ne[0] as usize, tn.ne[1] as usize);
    let rows = rows_all.min(512);
    let rb = tn.row_bytes() as usize;
    let mut wq = gg.bytes(tn)[..rows * rb].to_vec();
    if std::env::var_os("INK_ZERO_DMIN").is_some() { for blk in wq.chunks_exact_mut(144) { blk[2] = 0; blk[3] = 0; } }
    let g = Gpu::new("", &[]);
    for os in [1.0f32, 30.0] {
        let t = 141usize;
        let mut rng = Rng(3);
        let x: Vec<u16> = (0..t * k).map(|i| f16(rng.f() * if (i % k) % 37 == 0 { os } else { 1.0 })).collect();
        let w = g.buffer_with(&wq);
        let xh_floats = (t * k).div_ceil(2).next_multiple_of(64);
        let a = g.buffer((xh_floats + t * rows + t * k / 32 + 8192) * 4);
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), a.contents().as_ptr() as *mut u16, x.len()) };
        let c = GemmCase { w, a, wq: wq.clone(), x: x.clone(), rows, k, t, out_off: xh_floats };
        let mut want = vec![0f64; t * rows];
        for r in 0..rows {
            let wr = q4k_deq(&wq[r * rb..(r + 1) * rb], k);
            for tt in 0..t { want[tt * rows + r] = (0..k).map(|i| wr[i] as f64 * h2f(x[tt * k + i]) as f64).sum(); }
        }
        for name in ["k_gemm_sg8", "k_gemm_q4k_2x8"] {
            run(&g, |e| dispatch_gemm(&g, e, &c, name));
            let y = unsafe { std::slice::from_raw_parts((c.a.contents().as_ptr() as *const f32).add(c.out_off), t * rows) };
            let (mut se, mut ss, mut worst) = (0f64, 0f64, 0f64);
            for i in 0..t * rows { let d = y[i] as f64 - want[i]; se += d * d; ss += want[i] * want[i]; worst = worst.max(d.abs()); }
            println!("{name} {rows}x{k} outliers x{os}: rms err {:.3e} max {:.3e} (output rms {:.3})", (se / (t * rows) as f64).sqrt(), worst, (ss / (t * rows) as f64).sqrt());
        }
    }
}

/// the engine's QKV shape: several Q4_K segments (blk.0 q, gate, rel, sink, k; q and gate written as half) of one input in
/// one k_gemm_q4k_2x8 dispatch, against an fp32 CPU reference. (Ignored: needs the model file.)
#[test]
#[ignore]
fn q4k_multiseg_real() {
    let path = std::env::var("INK_GGUF").unwrap_or("/data/models/Inkling-2-Mini/Inkling-2-Mini-Q4_K_M.gguf".into());
    let gg = inkling::gguf::Gguf::open(&path).unwrap();
    let names = ["blk.0.attn_q.weight", "blk.0.attn_gate.weight", "blk.0.attn_rel.weight", "blk.0.attn_sink_proj.weight", "blk.0.attn_k.weight"];
    let hout = [1u32, 1, 0, 0, 0];
    let g = Gpu::new("", &[]);
    let t = 197usize;
    let k = gg.tensor(names[0]).ne[0] as usize;
    let mut rng = Rng(5);
    let x: Vec<u16> = (0..t * k).map(|i| f16(rng.f() * if (i % k) % 37 == 0 { 20.0 } else { 1.0 })).collect();
    // one weight buffer with all segments; arena: X | outputs | sums
    let mut wall = Vec::new();
    let mut woff = Vec::new();
    for n in names { woff.push(wall.len()); wall.extend_from_slice(gg.bytes(gg.tensor(n))); while wall.len() % 256 != 0 { wall.push(0); } }
    let w = g.buffer_with(&wall);
    let xh_floats = (t * k).div_ceil(2).next_multiple_of(64);
    let mut outs = Vec::new();
    let mut o = xh_floats;
    for n in names { let r = gg.tensor(n).ne[1] as usize; outs.push(o); o += (t * r).next_multiple_of(64); }
    let xs_off = o;
    let a = g.buffer((o + t * k / 32 + 8192) * 4);
    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), a.contents().as_ptr() as *mut u16, x.len()) };
    let mut q = GemmQ4Args { nseg: names.len() as u32, t: t as u32, pad: [0; 2], seg: [HSeg::default(); 10], xs_off: [xs_off as u32; 10] };
    let mut tiles = 0;
    for (i, n) in names.iter().enumerate() {
        let tn = gg.tensor(n);
        q.seg[i] = HSeg { w_lo: woff[i] as u32, w_hi: 0, row_bytes: tn.row_bytes() as u32, wtype: 12, nrows: tn.ne[1] as u32, k: k as u32,
                          tile_start: tiles, xh_off: 0, out_off: outs[i] as u32, ldo: tn.ne[1] as u32, wsrc: 0, hout: hout[i] };
        tiles += (tn.ne[1] as u32).div_ceil(256);
    }
    run(&g, |e| {
        dispatch_xsum(&g, e, &a, 0, k, t, xs_off as u32);
        e.pso(&g.pso("k_gemm_q4k_2x8")); e.buf(&w, 0, 0); e.buf(&w, 0, 1); e.buf(&a, 0, 2); e.bytes(&q, 5);
        e.dispatch((t.div_ceil(64), tiles as usize, 1), 256);
    });
    for (i, n) in names.iter().enumerate() {
        let tn = gg.tensor(n);
        let (rows, rb) = (tn.ne[1] as usize, tn.row_bytes() as usize);
        let wb = gg.bytes(tn);
        let (mut se, mut ss) = (0f64, 0f64);
        for r in 0..rows {
            let wr = q4k_deq(&wb[r * rb..(r + 1) * rb], k);
            for tt in 0..t {
                let want: f64 = (0..k).map(|j| wr[j] as f64 * h2f(x[tt * k + j]) as f64).sum();
                let got = unsafe {
                    if hout[i] != 0 { h2f(*(a.contents().as_ptr() as *const u16).add(2 * outs[i] + tt * rows + r)) as f64 }
                    else { *(a.contents().as_ptr() as *const f32).add(outs[i] + tt * rows + r) as f64 }
                };
                se += (got - want) * (got - want); ss += want * want;
            }
        }
        println!("{n}: {rows} rows, rel rms err {:.3e}", (se / ss).sqrt());
    }
}

/// prefill-shaped GEMM throughput: 2304 rows x K 2304 x T tokens (INK_BENCH_T, default 2048)
#[test]
#[ignore]
fn bench_gemm_sg8() {
    let g = Gpu::new("", &[]);
    let t: usize = std::env::var("INK_BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let c = gemm_case(&g, 2304, 2304, t, 9);
    for name in ["k_gemm_sg8", "k_gemm_q4k_2x8"] {
        let mut best = f64::MAX;
        for _ in 0..8 { best = best.min(run(&g, |e| { for _ in 0..4 { dispatch_gemm(&g, e, &c, name); e.barrier(); } }) / 4.0); }
        let flops = 2.0 * 2304.0 * 2304.0 * t as f64;
        println!("{name} 2304x2304 T={t}: {:.3} ms, {:.1} TFLOP/s", best * 1e3, flops / best / 1e12);
    }
    let xs_off = (c.out_off + c.t * c.rows) as u32;
    let mut best = f64::MAX;
    for _ in 0..8 { best = best.min(run(&g, |e| { for _ in 0..4 { dispatch_xsum(&g, e, &c.a, 0, c.k, c.t, xs_off); } }) / 4.0); }
    println!("k_xsum {}x{}: {:.1} us, {:.0} GB/s", c.t, c.k, best * 1e6, (c.t * c.k * 2) as f64 / best / 1e9);
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeGemmHArgs { w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, xh_off: u32,
                      tiles_off: u32, ntiles_off: u32, out_off: u32, ldo: u32, situ: u32, aw_off: u32, beta: f32, lbeta: f32 }

/// MoE gate/up GEMM (SiTU epilogue) on full 128-token tiles: 128 experts x 2304 rows x K 2304
#[test]
#[ignore]
fn bench_moe_sg8() {
    let g = Gpu::new("", &[]);
    let (ne, ntok, k, rows) = (128usize, 128usize, 2304usize, 2304usize);
    let mut rng = Rng(5);
    let w = g.buffer_with(&q4k_rows(ne * rows, k, &mut rng));
    // arena (floats): X half [ne * ntok][k] | out half [ne * ntok][1152] | tiles | ntiles | aw
    let x_f = ne * ntok * k / 2;
    let out_f = ne * ntok * 1152 / 2;
    let xs_f = ne * ntok * k / 32;
    let a = g.buffer((x_f + out_f + ne * 4 + 64 + ne * ntok + xs_f) * 4);
    let base = a.contents().as_ptr() as *mut u32;
    unsafe {
        let xh = base as *mut u16;
        for i in 0..ne * ntok * k { *xh.add(i) = f16(rng.f()); }
        let tiles = base.add(x_f + out_f);
        for e in 0..ne { *tiles.add(e * 4) = e as u32; *tiles.add(e * 4 + 1) = (e * ntok) as u32; *tiles.add(e * 4 + 2) = ntok as u32; }
        *base.add(x_f + out_f + ne * 4) = ne as u32;
        let aw = base.add(x_f + out_f + ne * 4 + 64) as *mut f32;
        for i in 0..ne * ntok { *aw.add(i) = 0.1; }
    }
    let args = MoeGemmHArgs { row_bytes: (k / 256 * 144) as u32, expert_bytes: (rows * k / 256 * 144) as u32, wtype: 12, nrows: rows as u32,
        k: k as u32, xh_off: 0, tiles_off: (x_f + out_f) as u32, ntiles_off: (x_f + out_f + ne * 4) as u32, out_off: x_f as u32, ldo: 1152,
        situ: 1, aw_off: (x_f + out_f + ne * 4 + 64) as u32, beta: 1.0, lbeta: 0.0, ..Default::default() };
    let xs_off = (x_f + out_f + ne * 4 + 64 + ne * ntok) as u32;
    #[repr(C)] #[derive(Clone, Copy)]
    struct MoeQ4Args { g: MoeGemmHArgs, xs_off: u32, perm_off: u32, pad: [u32; 2] }
    let q4 = MoeQ4Args { g: args, xs_off, perm_off: u32::MAX, pad: [0; 2] };
    run(&g, |e| dispatch_xsum(&g, e, &a, 0, k, ne * ntok, xs_off));
    for (name, ny, tg) in [("k_moe_sg8", 1152 / 32, 256), ("k_moe_q4k", 1152 / 64, 256)] {
        let mut best = f64::MAX;
        for _ in 0..6 {
            best = best.min(run(&g, |e| {
                e.pso(&g.pso(name)); e.buf(&w, 0, 0); e.buf(&a, 0, 2);
                if name == "k_moe_q4k" { e.bytes(&q4, 5) } else { e.bytes(&args, 5) }
                e.dispatch((ne, ny, 1), tg);
            }));
        }
        let flops = 2.0 * (ne * ntok) as f64 * rows as f64 * k as f64;
        println!("{name} {ne} experts x {ntok} tokens, {rows}x{k}: {:.3} ms, {:.1} TFLOP/s", best * 1e3, flops / best / 1e12);
    }
}

/// random Q8_0 rows (34-byte blocks of 32: small d, random int8)
fn q80_rows(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let mut w = vec![0u8; rows * k / 32 * 34];
    for blk in w.chunks_exact_mut(34) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        blk[0..2].copy_from_slice(&f16(0.0005 + 0.0005 * rng.f().abs()).to_le_bytes());
    }
    w
}

/// random Q5_0 rows (22-byte blocks of 32: d, 32 high bits, 16 bytes of nibble pairs)
fn q50_rows(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let mut w = vec![0u8; rows * k / 32 * 22];
    for blk in w.chunks_exact_mut(22) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        blk[0..2].copy_from_slice(&f16(0.003 + 0.003 * rng.f().abs()).to_le_bytes());
    }
    w
}

/// MoE down GEMM shape (Q8_0, K = 1152 -> 2304 rows, half output) on full 128-token tiles: 128 experts
#[test]
#[ignore]
fn bench_moe_down() {
    let g = Gpu::new("", &[]);
    let (ne, ntok, k, rows) = (128usize, 128usize, 1152usize, 2304usize);
    let mut rng = Rng(6);
    // INK_DOWN_Q5=1: Q5_0 weights (the other half of the model's down projections)
    let q5 = std::env::var_os("INK_DOWN_Q5").is_some();
    let (wtype, rb) = if q5 { (6u32, k / 32 * 22) } else { (8u32, k / 32 * 34) };
    let w = g.buffer_with(&if q5 { q50_rows(ne * rows, k, &mut rng) } else { q80_rows(ne * rows, k, &mut rng) });
    let x_f = ne * ntok * k / 2;
    let out_f = ne * ntok * rows / 2;
    let a = g.buffer((x_f + out_f + ne * 4 + 64 + ne * ntok + ne * ntok * k / 32) * 4);
    let base = a.contents().as_ptr() as *mut u32;
    unsafe {
        let xh = base as *mut u16;
        for i in 0..ne * ntok * k { *xh.add(i) = f16(rng.f()); }
        let tiles = base.add(x_f + out_f);
        for e in 0..ne { *tiles.add(e * 4) = e as u32; *tiles.add(e * 4 + 1) = (e * ntok) as u32; *tiles.add(e * 4 + 2) = ntok as u32; }
        *base.add(x_f + out_f + ne * 4) = ne as u32;
    }
    let args = MoeGemmHArgs { row_bytes: rb as u32, expert_bytes: (rows * rb) as u32, wtype, nrows: rows as u32,
        k: k as u32, xh_off: 0, tiles_off: (x_f + out_f) as u32, ntiles_off: (x_f + out_f + ne * 4) as u32, out_off: x_f as u32, ldo: rows as u32,
        situ: 0, ..Default::default() };
    for (name, ny, tg) in [("k_moe_sg8", rows / 64, 256)] {
        let mut best = f64::MAX;
        for _ in 0..6 {
            best = best.min(run(&g, |e| {
                e.pso(&g.pso(name)); e.buf(&w, 0, 0); e.buf(&a, 0, 2); e.bytes(&args, 5);
                e.dispatch((ne, ny, 1), tg);
            }));
        }
        let flops = 2.0 * (ne * ntok) as f64 * rows as f64 * k as f64;
        println!("{name} down {ne} experts x {ntok} tokens, {rows}x{k} {}: {:.3} ms, {:.1} TFLOP/s", if q5 { "Q5_0" } else { "Q8_0" }, best * 1e3, flops / best / 1e12);
    }
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct LmHeadArgs { w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32, n_vocab: u32, k: u32, xh_off: u32, part_off: u32, b: u32, nvch: u32, vstart: u32, vcount: u32 }

/// fused lm_head + argmax over the real vocabulary for B tokens (INK_BENCH_B, default 1)
#[test]
#[ignore]
fn bench_lmhead_argmax() {
    let g = Gpu::new("", &[]);
    let b: usize = std::env::var("INK_BENCH_B").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let (nv, k) = (200064usize, 2304usize);
    let rb = k / 256 * 210;     // Q6_K
    let mut rng = Rng(11);
    let mut wq = vec![0u8; nv * rb];
    for blk in wq.chunks_exact_mut(210) { for x in blk.iter_mut() { *x = rng.next() as u8; } blk[208..210].copy_from_slice(&f16(0.001).to_le_bytes()); }
    let w = g.buffer_with(&wq);
    let nvch = nv.div_ceil(1024);
    let a = g.buffer((b * k / 2 + 64 + b * nvch * 2 + 64) * 4);
    let args = LmHeadArgs { row_bytes: rb as u32, wtype: 14, n_vocab: nv as u32, k: k as u32, xh_off: 0, part_off: (b * k / 2 + 64) as u32, b: b as u32, nvch: nvch as u32, ..Default::default() };
    let (name, tg, tok) = if b > 64 { ("k_lmhead_argmax_sg8", 256, 128) } else { ("k_lmhead_argmax_sg4", 128, 64) };
    let mut best = f64::MAX;
    for _ in 0..5 {
        best = best.min(run(&g, |e| { e.pso(&g.pso(name)); e.buf(&w, 0, 0); e.buf(&a, 0, 2); e.bytes(&args, 5); e.dispatch((b.div_ceil(tok), nvch, 1), tg); }));
    }
    println!("{name} B={b}: {:.3} ms ({:.0} GB/s of weights)", best * 1e3, (nv * rb) as f64 / best / 1e9);
    // the same weights through the slice kernel (one 64-row tile per threadgroup, no vocab loop)
    let sl = g.buffer((b * k / 2 + 64 + b * nv + 64) * 4);
    let sa = LmHeadArgs { part_off: (b * k / 2 + 64) as u32, vstart: 0, vcount: nv as u32, ..args };
    let sname = if b > 64 { "k_lmhead_slice_sg8" } else { "k_lmhead_slice_sg4" };
    let mut best = f64::MAX;
    for _ in 0..5 {
        best = best.min(run(&g, |e| { e.pso(&g.pso(sname)); e.buf(&w, 0, 0); e.buf(&sl, 0, 2); e.bytes(&sa, 5); e.dispatch((b.div_ceil(tok), nv / 64, 1), tg); }));
    }
    println!("{sname} B={b}: {:.3} ms ({:.0} GB/s of weights)", best * 1e3, (nv * rb) as f64 / best / 1e9);
}

/// small-T (decode / verify / small-batch) dense Q4_K GEMM: 2304 x 2304 for T = 1, 4, 8 through the XMX tile kernels and the
/// ALU GEMV (k_mv_t_q4k)
#[test]
#[ignore]
fn bench_small_t() {
    let g = Gpu::new("", &[]);
    for t in [1usize, 4, 8] {
        let c = gemm_case(&g, 2304, 2304, t, 3);
        let wbytes = (2304 * 2304 / 256 * 144) as f64;
        let mut line = format!("T={t}:");
        for name in ["k_gemm_sg4", "k_gemm_tc16_bk64_4l", if t <= 4 { "k_mv_t_q4k_4" } else { "k_mv_t_q4k_8" }] {
            let mut a = gemm_args(&c);
            let (grid, tg) = match name {
                "k_gemm_sg4" => ((1, 2304 / 64, 1), 128),
                "k_gemm_tc16_bk64_4l" => { a.pad = [1, 0]; ((1, 2304 / 16, 1), 32) }
                _ => ((2304 / 4, 1, 1), 128),
            };
            let mut best = f64::MAX;
            for _ in 0..8 {
                best = best.min(run(&g, |e| { for _ in 0..8 {
                    e.pso(&g.pso(name)); e.buf(&c.w, 0, 0); e.buf(&c.w, 0, 1); e.buf(&c.a, 0, 2); e.bytes(&a, 5); e.dispatch(grid, tg); e.barrier();
                } }) / 8.0);
            }
            line += &format!("  {name} {:.1} us ({:.0} GB/s)", best * 1e6, wbytes / best / 1e9);
        }
        println!("{line}");
    }
}

/// dev: build the pipelines named in INK_COMPILE (comma-separated) and nothing else, e.g. to read Mesa's per-shader
/// statistics with INTEL_DEBUG=cs MESA_SHADER_CACHE_DISABLE=true
#[test]
#[ignore]
fn compile_only() {
    let g = Gpu::new("", &[]);
    for name in std::env::var("INK_COMPILE").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let p = g.pso(name);
        let cb = g.cmd();
        let e = Enc::new(&cb);
        e.pso(&p);
        let a = g.buffer(64 << 20);   // zeroed: all-zero arguments keep every kernel in bounds
        e.buf(&a, 0, 0); e.buf(&a, 0, 1); e.buf(&a, 0, 2); e.buf(&a, 0, 3); e.buf(&a, 0, 4); e.bytes(&[0u32; 64], 5);
        e.buf(&a, 0, 6); e.buf(&a, 0, 7);
        e.dispatch((1, 1, 1), std::env::var("INK_COMPILE_TG").ok().and_then(|v| v.parse().ok()).unwrap_or(256));
        e.end(); cb.commit(); cb.waitUntilCompleted();
        println!("built {name}");
    }
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct PostTokArgs { y_off: u32, ldy: u32, res_off: u32, out_off: u32, cs_off: u32, convw_off: u32, has_res: u32, n: u32, comb: u32, yd_off: u32, inv_off: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ConvBArgs { y_off: u32, ldy: u32, res_off: u32, out_off: u32, cs_off: u32, convw_off: u32, has_res: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeCombArgs { yd_off: u32, inv_off: u32, sel_off: u32, out_off: u32 }

/// the post-conv (+ MoE combine) kernels on T = 2048 rows of E = 2304: originals vs k_post_tok, with GB/s of their traffic
#[test]
#[ignore]
fn bench_post_tok() {
    let g = Gpu::new("", &[]);
    let (t, e_) = (2048usize, 2304usize);
    // arena (floats): y [t][E] | res [t][E] | out [t][E] | yd half [8t][E] | inv [8t] ; PB: conv weights [E][4]; CS [E][3]
    let (y, res, out, yd) = (0, t * e_, 2 * t * e_, 3 * t * e_);
    let inv = yd + 8 * t * e_ / 2;
    let a = g.buffer((inv + 8 * t + 4096) * 4);
    unsafe {
        let p = a.contents().as_ptr() as *mut u32;
        let mut rng = Rng(4);
        for i in 0..8 * t { *p.add(inv + i) = ((rng.next() as usize) % (8 * t)) as u32; }
    }
    let pb = g.buffer(e_ * 4 * 4 + 4096);
    let cs = g.buffer(e_ * 3 * 4 + 4096);
    let time = |name: &str, args: &[u8], grid: (usize, usize, usize), tg: usize| -> f64 {
        let mut best = f64::MAX;
        for _ in 0..6 {
            best = best.min(run(&g, |e| {
                e.pso(&g.pso(name)); e.buf(&pb, 0, 1); e.buf(&a, 0, 2); e.buf(&cs, 0, 4); e.bytes_slice(args, 5);
                e.dispatch(grid, tg);
            }));
        }
        best
    };
    let as_bytes = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) }.to_vec();
    let cv = ConvBArgs { y_off: y as u32, ldy: e_ as u32, res_off: res as u32, out_off: out as u32, cs_off: 0, convw_off: 0, has_res: 1, pad: 0 };
    let tpc = time("k_postconv_b", &as_bytes(&cv as *const _ as *const u8, 32), (e_ / 256, t, 1), 256);
    let pt = PostTokArgs { y_off: y as u32, ldy: e_ as u32, res_off: res as u32, out_off: out as u32, has_res: 1, n: t as u32, ..Default::default() };
    let tpt = time("k_post_tok", &as_bytes(&pt as *const _ as *const u8, 48), (e_ / 256, t.div_ceil(32), 1), 64);
    let ca = MoeCombArgs { yd_off: yd as u32, inv_off: inv as u32, sel_off: 0, out_off: y as u32 };
    let tcb = time("k_moe_comb_h", &as_bytes(&ca as *const _ as *const u8, 16), (t, e_.div_ceil(1024), 1), 256);
    let ptc = PostTokArgs { comb: 1, yd_off: yd as u32, inv_off: inv as u32, ..pt };
    let tptc = time("k_post_tok", &as_bytes(&ptc as *const _ as *const u8, 48), (e_ / 256, t.div_ceil(32), 1), 64);
    let row = (e_ * 4) as f64;
    let gbs = |bytes: f64, s: f64| bytes / s / 1e9;
    println!("postconv: k_postconv_b {:.0} us ({:.0} GB/s) | k_post_tok {:.0} us ({:.0} GB/s)", tpc * 1e6, gbs(3.0 * row * t as f64, tpc), tpt * 1e6, gbs(3.0 * row * t as f64, tpt));
    println!("comb+postconv: {:.0} + {:.0} us | fused k_post_tok {:.0} us ({:.0} GB/s of yd + res + out)", tcb * 1e6, tpc * 1e6, tptc * 1e6,
             gbs((4.0 + 2.0) * row * t as f64, tptc));
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnBArgs { t: u32, p0: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, window: u32, qp_off: u32,
                   rp_off: u32, sink_off: u32, gate_off: u32, out_off: u32, relbias_w: u32, ghalf: u32, kpos0: i32, pad: u32 }

/// prefill attention: k_attn_h (relative bias from the per-step MMA table) vs k_attn_h_dot (f32 dot per score) on random
/// inputs, a sliding-window and a global configuration; and their speed
#[test]
fn attn_h_bias_table() {
    let g = Gpu::new("", &[]);
    const NH: usize = 24; const HD: usize = 128; const NREL: usize = 16; const EXT: usize = 1024; const NKV: usize = 8;
    for (t, p0, window) in [(256usize, 700usize, 1024u32), (192, 1500, 0)] {
        let cap = p0 + t;
        let mut rng = Rng(21);
        // arena (floats): q half [t][NH*HD] | r [t][NH*NREL] | sinks [t][NH] | gate [t][NH*HD] | out half x2
        let qp = 0usize; let rp = qp + t * NH * HD / 2; let sink = rp + t * NH * NREL; let gate = sink + t * NH;
        let out0 = gate + t * NH * HD; let out1 = out0 + t * NH * HD / 2; let end = out1 + t * NH * HD / 2;
        let a = g.buffer((end + 4096) * 4);
        let kv = g.buffer(2 * NKV * cap * HD * 2 + 4096);
        let pb = g.buffer(EXT * NREL * 4 + 4096);
        unsafe {
            let f = a.contents().as_ptr() as *mut f32;
            let h = f as *mut u16;
            for i in 0..t * NH * HD { *h.add(2 * qp + i) = f16(rng.f() * 0.3); }
            for i in 0..t * NH * NREL { *f.add(rp + i) = rng.f(); }
            for i in 0..t * NH { *f.add(sink + i) = rng.f(); }
            for i in 0..t * NH * HD { *f.add(gate + i) = rng.f(); }
            let kh = kv.contents().as_ptr() as *mut u16;
            for i in 0..2 * NKV * cap * HD { *kh.add(i) = f16(rng.f()); }
            let b = pb.contents().as_ptr() as *mut f32;
            let bs: f32 = std::env::var("INK_RELB_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
            for i in 0..EXT * NREL { *b.add(i) = rng.f() * bs; }
        }
        let mk = |out: usize| AttnBArgs { t: t as u32, p0: p0 as u32, ring: 0, cap: cap as u32, k_base: 0, v_base: (NKV * cap * HD) as u32, window,
            qp_off: qp as u32, rp_off: rp as u32, sink_off: sink as u32, gate_off: gate as u32, out_off: out as u32, relbias_w: 0, ghalf: 0, kpos0: 0, pad: 0 };
        let mut secs = [0f64; 2];
        for (i, (name, out)) in [("k_attn_h", out0), ("k_attn_h_dot", out1)].iter().enumerate() {
            let args = mk(*out);
            secs[i] = (0..3).map(|_| run(&g, |e| {
                e.pso(&g.pso(name)); e.buf(&pb, 0, 1); e.buf(&a, 0, 2); e.buf(&kv, 0, 3); e.bytes(&args, 5);
                e.dispatch((t.div_ceil(32), NH, 1), 256);
            })).fold(f64::MAX, f64::min);
        }
        let (mut worst, mut ss) = (0f32, 0f64);
        unsafe {
            let h = a.contents().as_ptr() as *const u16;
            for i in 0..t * NH * HD {
                let (x, y) = (h2f(*h.add(2 * out0 + i)), h2f(*h.add(2 * out1 + i)));
                worst = worst.max((x - y).abs()); ss += (y * y) as f64;
            }
        }
        let rms = (ss / (t * NH * HD) as f64).sqrt();
        // CPU reference for a few (row, head): softmax over the sink and the visible keys of q.k + bias(d), times sigmoid(gate)
        let (mut e_tab, mut e_dot) = (0f64, 0f64);
        unsafe {
            let f = a.contents().as_ptr() as *const f32;
            let h = f as *const u16;
            let kh = kv.contents().as_ptr() as *const u16;
            let b = pb.contents().as_ptr() as *const f32;
            for &(j, hd) in &[(0usize, 0usize), (31, 5), (100, 13), (t - 1, 23), (t / 2, 7)] {
                let pj = p0 + j; let grp = hd / 3;
                let lo = if window > 0 && pj + 1 > window as usize { pj + 1 - window as usize } else { 0 };
                let mut sc = Vec::new();
                for pos in lo..=pj {
                    let mut s = 0f64;
                    for d in 0..HD { s += h2f(*h.add(2 * qp + j * NH * HD + hd * HD + d)) as f64 * h2f(*kh.add(grp * cap * HD + pos * HD + d)) as f64; }
                    let dist = pj - pos;
                    if dist < EXT { for i in 0..NREL { s += *f.add(rp + j * NH * NREL + hd * NREL + i) as f64 * *b.add(dist * NREL + i) as f64; } }
                    sc.push((pos, s));
                }
                let sink = *f.add(sink + j * NH + hd) as f64;
                let m = sc.iter().map(|x| x.1).fold(sink, f64::max);
                let den: f64 = (sink - m).exp() + sc.iter().map(|x| (x.1 - m).exp()).sum::<f64>();
                for d in 0..HD {
                    let mut o = 0f64;
                    for &(pos, s) in &sc { o += (s - m).exp() * h2f(*kh.add(NKV * cap * HD + grp * cap * HD + pos * HD + d)) as f64; }
                    let gt = *f.add(gate + j * NH * HD + hd * HD + d) as f64;
                    let want = o / den / (1.0 + (-gt).exp());
                    let i = j * NH * HD + hd * HD + d;
                    e_tab = e_tab.max((h2f(*h.add(2 * out0 + i)) as f64 - want).abs());
                    e_dot = e_dot.max((h2f(*h.add(2 * out1 + i)) as f64 - want).abs());
                }
            }
        }
        println!("attn T={t} p0={p0} window={window}: max |table - dot| {worst:.3e} (output rms {rms:.3e}) | vs CPU: table {e_tab:.3e}, dot {e_dot:.3e} | {:.0} us vs {:.0} us", secs[0] * 1e6, secs[1] * 1e6);
        assert!((worst as f64) < 4e-3 * rms.max(1e-3) + 2e-3, "bias table vs dot: {worst} (rms {rms})");
    }
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedAttnArgs { pool_cap: u32, slot_idx: u32, is_swa: u32, pt_stride: u32, pt_mod: u32,
                        pt_off: u32, qtiles_off: u32, qp_off: u32, rp_off: u32, sink_off: u32, gate_off: u32, out_off: u32, relbias_w: u32, pad: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SpecAttnGqaArgs { pool_cap: u32, slot_idx: u32, is_swa: u32, pt_stride: u32, pt_mod: u32,
                         pt_off: u32, seq_p0_off: u32, qp_off: u32, rp_off: u32, sink_off: u32, gate_off: u32, out_off: u32, relbias_w: u32, w: u32, pad: [u32; 2] }

/// the paged attentions (batched prefill k_packed_attn_h, batched speculative verify k_spec_attn_gqa_h): relative bias from
/// the per-step MMA table vs the f32 dot per score, on a shuffled page table, global and sliding-window, positions past EXT
#[test]
fn paged_attn_bias_table() {
    let g = Gpu::new("", &[]);
    const NH: usize = 24; const HD: usize = 128; const NREL: usize = 16; const EXT: usize = 1024; const NKV: usize = 8; const KV_BLK: usize = 32;
    let npages = 48usize;                       // positions 0 .. 1536
    let page_elems = 2 * NKV * KV_BLK * HD;
    let kv = g.buffer(npages * page_elems * 2 + 4096);
    let pb = g.buffer(EXT * NREL * 4 + 4096);
    let mut rng = Rng(31);
    unsafe {
        let kh = kv.contents().as_ptr() as *mut u16;
        for i in 0..npages * page_elems { *kh.add(i) = f16(rng.f()); }
        let b = pb.contents().as_ptr() as *mut f32;
        for i in 0..EXT * NREL { *b.add(i) = rng.f(); }
    }
    // page table: a fixed shuffle of the pages
    let mut pt: Vec<u32> = (0..npages as u32).collect();
    for i in (1..npages).rev() { let j = (rng.next() as usize) % (i + 1); pt.swap(i, j); }
    for &is_swa in &[0u32, 1] {
        let pt_mod = if is_swa != 0 { 33u32 } else { npages as u32 };
        // ---- packed: 3 query tiles of one sequence at positions 1200 .. 1295 (and a partial tile)
        // (INK_BENCH_ATTN=1: 512 rows / 16 sequences, timed)
        let big = std::env::var_os("INK_BENCH_ATTN").is_some();
        let (t, p0) = (if big { 512usize } else { 90 }, 1200usize);
        let ntile = t.div_ceil(32);
        let meta_n = 64 * 4 + npages + 16;
        let (qp, rp, sink, gate) = (0usize, t * NH * HD / 2, t * NH * HD / 2 + t * NH * NREL, t * NH * HD / 2 + t * NH * NREL + t * NH);
        let out0 = gate + t * NH * HD / 2; let out1 = out0 + t * NH * HD / 2; let end = out1 + t * NH * HD / 2;
        let a = g.buffer((end + 4096) * 4);
        let meta = g.buffer(meta_n * 4 + 4096);
        unsafe {
            let f = a.contents().as_ptr() as *mut f32; let h = f as *mut u16;
            for i in 0..t * NH * HD { *h.add(2 * qp + i) = f16(rng.f() * 0.3); *h.add(2 * gate + i) = f16(rng.f()); }
            for i in 0..t * NH * NREL { *f.add(rp + i) = rng.f(); }
            for i in 0..t * NH { *f.add(sink + i) = rng.f(); }
            let m = meta.contents().as_ptr() as *mut u32;
            for (i, &v) in pt.iter().enumerate() { *m.add(256 + i) = v; }
            for q in 0..ntile { let t0 = q * 32; *m.add(q * 4) = 0; *m.add(q * 4 + 1) = t0 as u32; *m.add(q * 4 + 2) = (p0 + t0) as u32; *m.add(q * 4 + 3) = (t - t0).min(32) as u32; }
        }
        let mut diffs = [0f32; 2];
        let mut rmss = [0f64; 2];
        let mk = |out: usize| PackedAttnArgs { pool_cap: npages as u32, slot_idx: 0, is_swa, pt_stride: npages as u32, pt_mod, pt_off: 256, qtiles_off: 0,
            qp_off: qp as u32, rp_off: rp as u32, sink_off: sink as u32, gate_off: gate as u32, out_off: out as u32, relbias_w: 0, pad: [0; 3] };
        let mut us = [0f64; 4];
        for (i, (name, out)) in [("k_packed_attn_h", out0), ("k_packed_attn_h_dot", out1)].iter().enumerate() {
            let args = mk(*out);
            us[i] = (0..3).map(|_| run(&g, |e| { e.pso(&g.pso(name)); e.buf(&pb, 0, 1); e.buf(&a, 0, 2); e.buf(&kv, 0, 3); e.bytes(&args, 5); e.buf(&meta, 0, 7); e.dispatch((ntile, NH, 1), 256); }))
                .fold(f64::MAX, f64::min) * 1e6;
        }
        unsafe {
            let h = a.contents().as_ptr() as *const u16;
            let (mut w, mut ss) = (0f32, 0f64);
            for i in 0..t * NH * HD { let (x, y) = (h2f(*h.add(2 * out0 + i)), h2f(*h.add(2 * out1 + i))); w = w.max((x - y).abs()); ss += (y * y) as f64; }
            diffs[0] = w; rmss[0] = (ss / (t * NH * HD) as f64).sqrt();
        }
        // ---- spec: 3 sequences x W = 8 draft tokens (rows packed per KV group), each at its own position
        let (nseq, w_) = (if big { 16usize } else { 3 }, 8usize);
        let rows = nseq * NKV * 3 * w_;
        let (qp, rp, sink, gate) = (0usize, rows * HD / 2, rows * HD / 2 + rows * NREL, rows * HD / 2 + rows * NREL + nseq * w_ * NH);
        let out0 = gate + nseq * w_ * NH * HD / 2; let out1 = out0 + nseq * w_ * NH * HD / 2; let end = out1 + nseq * w_ * NH * HD / 2;
        let a = g.buffer((end + 4096) * 4);
        unsafe {
            let f = a.contents().as_ptr() as *mut f32; let h = f as *mut u16;
            for i in 0..rows * HD { *h.add(2 * qp + i) = f16(rng.f() * 0.3); }
            for i in 0..nseq * w_ * NH * HD { *h.add(2 * gate + i) = f16(rng.f()); }
            for i in 0..rows * NREL { *f.add(rp + i) = rng.f(); }
            for i in 0..nseq * w_ * NH { *f.add(sink + i) = rng.f(); }
        }
        let meta2 = g.buffer((64 + nseq * npages + 16) * 4 + 4096);
        unsafe {
            let m = meta2.contents().as_ptr() as *mut u32;
            for s in 0..nseq { *m.add(32 + s) = 950 + ((s * 137) % 400) as u32; }
            for s in 0..nseq { for (i, &v) in pt.iter().enumerate() { *m.add(64 + s * npages + i) = v; } }
        }
        let mk = |out: usize| SpecAttnGqaArgs { pool_cap: npages as u32, slot_idx: 0, is_swa, pt_stride: npages as u32, pt_mod, pt_off: 64, seq_p0_off: 32,
            qp_off: qp as u32, rp_off: rp as u32, sink_off: sink as u32, gate_off: gate as u32, out_off: out as u32, relbias_w: 0, w: w_ as u32, pad: [0; 2] };
        for (i, (name, out)) in [("k_spec_attn_gqa_h", out0), ("k_spec_attn_gqa_h_dot", out1)].iter().enumerate() {
            let args = mk(*out);
            us[2 + i] = (0..3).map(|_| run(&g, |e| { e.pso(&g.pso(name)); e.buf(&pb, 0, 1); e.buf(&a, 0, 2); e.buf(&kv, 0, 3); e.bytes(&args, 5); e.buf(&meta2, 0, 7); e.dispatch((nseq, NKV, 1), 256); }))
                .fold(f64::MAX, f64::min) * 1e6;
        }
        unsafe {
            let h = a.contents().as_ptr() as *const u16;
            let (mut w, mut ss) = (0f32, 0f64);
            for i in 0..nseq * w_ * NH * HD { let (x, y) = (h2f(*h.add(2 * out0 + i)), h2f(*h.add(2 * out1 + i))); w = w.max((x - y).abs()); ss += (y * y) as f64; }
            diffs[1] = w; rmss[1] = (ss / (nseq * w_ * NH * HD) as f64).sqrt();
        }
        println!("is_swa {is_swa}: packed max |table - dot| {:.3e} (rms {:.3e}) {:.0} vs {:.0} us | spec {:.3e} (rms {:.3e}) {:.0} vs {:.0} us",
                 diffs[0], rmss[0], us[0], us[1], diffs[1], rmss[1], us[2], us[3]);
        for i in 0..2 { assert!(rmss[i] > 1e-3 && (diffs[i] as f64) < 1e-2 * rmss[i] + 1e-3, "table vs dot {i}: {} (rms {})", diffs[i], rmss[i]); }
    }
}
