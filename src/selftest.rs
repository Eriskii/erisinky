//! `inkling gpu-selftest`: small kernels that check one backend feature each against values the
//! host computes (thread coordinates, simdgroup reductions and shuffles, threadgroup memory,
//! atomics, fp16, simdgroup matrices, tensor matmul, indirect dispatch, the expert-pool fault
//! protocol). It needs no model file. Run it first on new hardware.

use crate::metal::{Enc, Gpu, MTLBuffer, MTLCommandBuffer};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StArgs { n: u32, a: u32, b: u32, c: u32 }

pub fn src() -> &'static str { crate::klibs::ksrc("selftest.metal", include_str!("selftest.metal")) }

/// f32 -> f16 -> f32 (round to nearest even), the reference for the device conversion
pub fn f16_round(x: f32) -> f32 {
    let u = x.to_bits();
    let (s, a) = ((u >> 16) & 0x8000, u & 0x7fff_ffff);
    let h: u32 = if a >= 0x7f80_0000 { s | 0x7c00 | if a > 0x7f80_0000 { 0x200 } else { 0 } }
        else if a >= 0x477f_f000 { s | 0x7c00 }
        else if a < 0x3300_0001 { s }
        else {
            let e = (a >> 23) as i32 - 127;
            let m = (a & 0x7f_ffff) | 0x80_0000;
            let sh = if e < -14 { (-14 - e) + 13 } else { 13 };
            let (mut r, rem, half) = (m >> sh, m & ((1u32 << sh) - 1), 1u32 << (sh - 1));
            if rem > half || (rem == half && (r & 1) != 0) { r += 1; }
            if e < -14 { s | r } else { s + (((e + 15) as u32) << 10) + (r - 0x400) }
        };
    let (hs, he, hm) = ((h & 0x8000) << 16, (h >> 10) & 31, h & 0x3ff);
    let f = if he == 0 {
        if hm == 0 { hs } else { let mut k = 0; let mut mm = hm; while mm & 0x400 == 0 { mm <<= 1; k += 1; } hs | ((113 - k) << 23) | ((mm & 0x3ff) << 13) }
    } else if he == 31 { hs | 0x7f80_0000 | (hm << 13) } else { hs | ((he + 112) << 23) | (hm << 13) };
    f32::from_bits(f)
}
/// f16 bits -> f32
pub fn f16_to_f32(h: u16) -> f32 {
    let h = h as u32;
    let (hs, he, hm) = ((h & 0x8000) << 16, (h >> 10) & 31, h & 0x3ff);
    f32::from_bits(if he == 0 {
        if hm == 0 { hs } else { let mut k = 0; let mut mm = hm; while mm & 0x400 == 0 { mm <<= 1; k += 1; } hs | ((113 - k) << 23) | ((mm & 0x3ff) << 13) }
    } else if he == 31 { hs | 0x7f80_0000 | (hm << 13) } else { hs | ((he + 112) << 23) | (hm << 13) })
}
fn f16_bits(x: f32) -> u16 {
    // exact for the small integers and eighths the tests use
    let y = f16_round(x);
    let u = y.to_bits();
    let (s, e, m) = ((u >> 16) & 0x8000, ((u >> 23) & 0xff) as i32, u & 0x7f_ffff);
    if u & 0x7fff_ffff == 0 { return s as u16; }
    let he = e - 127 + 15;
    assert!(he > 0 && he < 31, "f16_bits: {x} is outside the normal half range");
    (s | ((he as u32) << 10) | (m >> 13)) as u16
}

struct T<'a> { gpu: &'a Gpu }

impl<'a> T<'a> {
    fn f32s(&self, v: &[f32]) -> crate::metal::Buf { self.gpu.buffer_with(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }) }
    fn u16s(&self, v: &[u16]) -> crate::metal::Buf { self.gpu.buffer_with(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }) }
    fn zeros(&self, bytes: usize) -> crate::metal::Buf { self.gpu.buffer(bytes) }
    fn rd<V: Copy>(&self, b: &crate::metal::Buf, n: usize) -> Vec<V> { unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const V, n) }.to_vec() }
    /// run one kernel and wait
    fn run(&self, name: &str, bufs: &[(&crate::metal::Buf, usize)], args: Option<&StArgs>, grid: (usize, usize, usize), tg: usize) {
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&self.gpu.pso(name));
        for (b, i) in bufs { e.buf(b, 0, *i); }
        if let Some(a) = args { e.bytes(a, 5); }
        e.dispatch(grid, tg);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }
}

fn close(a: f32, b: f32) -> bool { (a - b).abs() <= 1e-4 * (1.0 + b.abs()) }

fn t_ids(t: &T) -> Result<String, String> {
    let (gx, gy, n) = (3usize, 2usize, 64usize);
    let o = t.zeros(gx * gy * n * 16);
    t.run("st_ids", &[(&o, 0)], Some(&StArgs { n: n as u32, ..Default::default() }), (gx, gy, 1), n);
    let v: Vec<u32> = t.rd(&o, gx * gy * n * 4);
    for y in 0..gy { for x in 0..gx { for i in 0..n {
        let g = ((y * gx + x) * n + i) * 4;
        let want = [x as u32, y as u32, i as u32, ((i as u32 / 32) << 8) | (i as u32 % 32)];
        if v[g..g + 4] != want { return Err(format!("threadgroup ({x},{y}) thread {i}: got {:?}, want {:?}", &v[g..g + 4], want)); }
    } } }
    Ok(format!("{} threads", gx * gy * n))
}

fn t_bigy(t: &T) -> Result<String, String> {
    let ny = 70_000usize;
    let o = t.zeros(ny * 4);
    t.run("st_bigy", &[(&o, 0)], None, (2, ny, 1), 32);
    let v: Vec<u32> = t.rd(&o, ny);
    for y in 0..ny {
        let want = y as u32 + 1 + ((ny as u32) << 20);
        if v[y] != want { return Err(format!("row {y}: got {:#x}, want {want:#x}", v[y])); }
    }
    Ok(format!("{ny} threadgroups in y"))
}

fn t_simd(t: &T) -> Result<String, String> {
    let n = 96usize;
    let inp: Vec<f32> = (0..n).map(|i| ((i * 37) % 64) as f32 * 0.25 - 4.0).collect();
    let (i, o) = (t.f32s(&inp), t.zeros(n * 8 * 4));
    t.run("st_simd", &[(&i, 0), (&o, 1)], None, (1, 1, 1), n);
    let v: Vec<f32> = t.rd(&o, n * 8);
    for sg in 0..n / 32 {
        let g = &inp[sg * 32..sg * 32 + 32];
        let sum: f32 = g.iter().sum();
        let (mx, mn) = (g.iter().cloned().fold(f32::MIN, f32::max), g.iter().cloned().fold(f32::MAX, f32::min));
        let isum: i32 = g.iter().map(|x| (x * 4.0) as i32).sum();
        let umin = g.iter().map(|x| ((x * 4.0) as i32 as u32).wrapping_add(100)).min().unwrap();
        let mut pre = 0f32;
        for l in 0..32 {
            pre += g[l];
            let r = &v[(sg * 32 + l) * 8..(sg * 32 + l) * 8 + 8];
            let want = [sum, mx, mn, g[l ^ 5], g[(l * 7 + 3) % 32], pre, isum as f32, umin as f32];
            for k in 0..8 { if r[k] != want[k] { return Err(format!("simdgroup {sg} lane {l} result {k}: got {}, want {}", r[k], want[k])); } }
        }
    }
    Ok("sum, max, min, shuffle, shuffle_xor, prefix sum".into())
}

fn t_tg(t: &T) -> Result<String, String> {
    let (g, n) = (4usize, 192usize);
    let o = t.zeros(g * n * 4);
    t.run("st_tg", &[(&o, 0)], Some(&StArgs { n: n as u32, ..Default::default() }), (g, 1, 1), n);
    let v: Vec<f32> = t.rd(&o, g * n);
    for tg in 0..g { for i in 0..n {
        let j = (i + n - 1) % n;
        let want = (tg * 1000 + ((j + 17) % n) * 3) as f32 + 1.0;
        if v[tg * n + i] != want { return Err(format!("threadgroup {tg} thread {i}: got {}, want {want}", v[tg * n + i])); }
    } }
    Ok("3 barriers".into())
}

fn t_sgsync(t: &T) -> Result<String, String> {
    let n = 64usize;
    let o = t.zeros(n * 4);
    t.run("st_sgsync", &[(&o, 0)], None, (1, 1, 1), n);
    let v: Vec<f32> = t.rd(&o, n);
    for i in 0..n {
        let (sg, lane) = (i / 32, i % 32);
        let want: f32 = (0..3).map(|r| (((lane + 5 + r) % 32) * 2 + sg + r * 100) as f32).sum();
        if v[i] != want { return Err(format!("simdgroup {sg} lane {lane}: got {}, want {want}", v[i])); }
    }
    Ok("stage and read inside one simdgroup".into())
}

fn t_atomic(t: &T) -> Result<String, String> {
    let (g, n) = (37usize, 128usize);
    let (c, o) = (t.zeros(64), t.zeros(64));
    t.run("st_atomic", &[(&c, 0), (&o, 1)], Some(&StArgs::default()), (g, 1, 1), n);
    let cv: Vec<u32> = t.rd(&c, 3);
    let ov: Vec<u32> = t.rd(&o, 1);
    let total = (g * n * (n + 1) / 2) as u32;
    if cv[0] != total { return Err(format!("sum of adds: got {}, want {total}", cv[0])); }
    if cv[1] != u32::MAX { return Err(format!("or of bits: got {:08x}", cv[1])); }
    if cv[2] != g as u32 { return Err(format!("threadgroup count: got {}, want {g}", cv[2])); }
    if ov[0] != total { return Err(format!("the last threadgroup saw {} instead of {total}", ov[0])); }
    Ok(format!("{} adds, last-threadgroup detection", g * n))
}

fn t_half(t: &T) -> Result<String, String> {
    let n = 64usize;
    let inp: Vec<f32> = (0..n * 4).map(|i| match i % 7 {
        0 => i as f32 * 0.37 - 20.0, 1 => 1.0 / (i as f32 + 1.5), 2 => -(i as f32) * 123.456, 3 => 65000.0 + i as f32, 4 => 1e-6 * i as f32,
        5 => 0.1 + i as f32 * 0.001, _ => (i as f32).sqrt() }).collect();
    let (i, h, o) = (t.f32s(&inp), t.zeros(n * 8), t.zeros(n * 32));
    t.run("st_half", &[(&i, 0), (&h, 1), (&o, 2)], Some(&StArgs { n: n as u32, ..Default::default() }), (1, 1, 1), n);
    let v: Vec<f32> = t.rd(&o, n * 8);
    for g in 0..n {
        for k in 0..4 {
            let want = f16_round(inp[g * 4 + k]) * 2.0 + 1.0;
            let got = v[g * 8 + k];
            if !(got == want || (got.is_infinite() && want.is_infinite())) { return Err(format!("half({}) * 2 + 1: got {got}, want {want}", inp[g * 4 + k])); }
        }
        let u = (g as u32).wrapping_mul(0x0102_0408) & 0x0F0F_0F0F;
        for k in 0..4 {
            let want = ((u >> (8 * k)) & 0xff) as f32;
            if v[g * 8 + 4 + k] != want { return Err(format!("nibble {k} of {u:08x}: got {}, want {want}", v[g * 8 + 4 + k])); }
        }
    }
    Ok("round to nearest even, vectors, bit casts".into())
}

fn t_sgm(t: &T) -> Result<String, String> {
    let a: Vec<f32> = (0..64).map(|i| ((i * 5) % 9) as f32 - 4.0).collect();
    let b: Vec<f32> = (0..64).map(|i| ((i * 7) % 11) as f32 * 0.5 - 2.0).collect();
    let mut inp = a.clone();
    inp.extend_from_slice(&b);
    let (i, o) = (t.f32s(&inp), t.zeros(64 * 4));
    t.run("st_sgm", &[(&i, 0), (&o, 1)], None, (1, 1, 1), 32);
    let v: Vec<f32> = t.rd(&o, 64);
    for r in 0..8 { for c in 0..8 {
        let want = 0.5 + (0..8).map(|k| a[r * 8 + k] * b[c * 8 + k]).sum::<f32>();
        if v[r * 8 + c] != want { return Err(format!("C[{r}][{c}]: got {}, want {want} (A * B^T + 0.5)", v[r * 8 + c])); }
    } }
    Ok("load, transposed load, multiply_accumulate, store".into())
}

fn t_mm_sg(t: &T) -> Result<String, String> {
    let (nt, m, k) = (13usize, 64usize, 64usize);
    let x: Vec<f32> = (0..16 * k).map(|i| ((i * 13) % 7) as f32 - 3.0).collect();
    let w: Vec<f32> = (0..m * k).map(|i| ((i * 11) % 5) as f32 - 2.0).collect();
    let xh: Vec<u16> = x.iter().map(|&v| f16_bits(v)).collect();
    let wh: Vec<u16> = w.iter().map(|&v| f16_bits(v)).collect();
    let (xb, wb) = (t.u16s(&xh), t.u16s(&wh));
    let o = t.f32s(&vec![-777.0f32; 16 * m]);
    let l = t.zeros(32 * 64 * 4);
    t.run("st_mm_sg", &[(&xb, 0), (&wb, 1), (&o, 2), (&l, 3)], Some(&StArgs { n: nt as u32, ..Default::default() }), (1, 1, 1), 32);
    let v: Vec<f32> = t.rd(&o, 16 * m);
    for tok in 0..16 { for r in 0..m {
        let want = if tok < nt { (0..k).map(|q| x[tok * k + q] * w[r * k + q]).sum::<f32>() } else { -777.0 };
        if v[tok * m + r] != want { return Err(format!("Y[token {tok}][row {r}]: got {}, want {want}", v[tok * m + r])); }
    } }
    // the accumulator layout the register epilogues of the engine rely on (Engine::layout_ok)
    let lv: Vec<i32> = t.rd(&l, 32 * 64);
    for th in 0..32 {
        if lv[th * 64 + 63] != 32 { return Err(format!("thread {th}: capacity {} instead of 32", lv[th * 64 + 63])); }
        let rt = |i: usize| (lv[th * 64 + i] >> 16, lv[th * 64 + i] & 0xffff);
        // runs of `w` consecutive rows of one token (4: Apple M5 and the scalar loop; 2: Apple M1-M4 and NVIDIA tensor
        // cores), and each row of the lower 32 has its partner row + 32 in the same thread, `part` elements further on
        let (w, part) = (t.gpu.accumulator_width, 4 * t.gpu.accumulator_width);
        for i in (0..32).step_by(w) {
            let (r0, t0) = rt(i);
            if lv[th * 64 + i] < 0 || r0 % w as i32 != 0 || t0 >= 16 { return Err(format!("thread {th} element {i}: bad element ({r0}, {t0})")); }
            for e in 1..w { if rt(i + e) != (r0 + e as i32, t0) { return Err(format!("thread {th} element {i}: rows are not consecutive")); } }
            if i % (2 * part) < part && (r0 >= 32 || rt(i + part) != (r0 + 32, t0)) { return Err(format!("thread {th} element {i}: no row r + 32 partner")); }
        }
    }
    Ok(format!("strided + inline tensors, slice, partial tokens, accumulator layout (runs of {})", t.gpu.accumulator_width))
}

/// the small-batch product of the speculative verify step: 8 tokens x 16 rows, k-steps of 64
fn t_mm_v8(t: &T) -> Result<String, String> {
    let (m, k) = (16usize, 128usize);
    for &(nt, off) in &[(8usize, 0usize), (5, 1), (1, 3)] {
        let x: Vec<f32> = (0..8 * k).map(|i| ((i * 13) % 7) as f32 - 3.0).collect();
        let w: Vec<f32> = (0..m * k).map(|i| ((i * 11) % 5) as f32 - 2.0).collect();
        let mut xh: Vec<u16> = vec![f16_bits(9.0); off];                    // what lies before the tensor must not be read
        xh.extend(x.iter().map(|&v| f16_bits(v)));
        let wh: Vec<u16> = w.iter().map(|&v| f16_bits(v)).collect();
        let (xb, wb) = (t.u16s(&xh), t.u16s(&wh));
        let o = t.f32s(&vec![-777.0f32; 8 * m]);
        t.run("st_mm_v8", &[(&xb, 0), (&wb, 1), (&o, 2)], Some(&StArgs { n: nt as u32, a: k as u32, b: off as u32, c: 0 }), (1, 1, 1), 32);
        let v: Vec<f32> = t.rd(&o, 8 * m);
        for tok in 0..8 { for r in 0..m {
            let want = if tok < nt { (0..k).map(|q| x[tok * k + q] * w[r * k + q]).sum::<f32>() } else { -777.0 };
            if v[tok * m + r] != want { return Err(format!("{nt} tokens, offset {off}: Y[token {tok}][row {r}]: got {}, want {want}", v[tok * m + r])); }
        } }
    }
    Ok("8 tokens x 16 rows, partial tokens, token rows at odd offsets".to_string())
}

fn t_mm_tg(t: &T) -> Result<String, String> {
    let q: Vec<f32> = (0..32 * 128).map(|i| ((i * 7) % 3) as f32 - 1.0).collect();
    let k: Vec<f32> = (0..64 * 128).map(|i| ((i * 5 + 1) % 3) as f32 - 1.0).collect();
    let v: Vec<f32> = (0..64 * 128).map(|i| ((i * 3) % 5) as f32 - 2.0).collect();
    let h = |x: &[f32]| -> Vec<u16> { x.iter().map(|&y| f16_bits(y)).collect() };
    let (qb, kb, vb) = (t.u16s(&h(&q)), t.u16s(&h(&k)), t.u16s(&h(&v)));
    let o = t.zeros(32 * 128 * 4);
    t.run("st_mm_tg", &[(&qb, 0), (&kb, 1), (&vb, 2), (&o, 3)], None, (1, 1, 1), 128);
    let out: Vec<f32> = t.rd(&o, 32 * 128);
    for qi in 0..32 {
        let p: Vec<f32> = (0..64).map(|ki| (0..128).map(|d| q[qi * 128 + d] * k[ki * 128 + d]).sum::<f32>() * 0.125).collect();
        for d in 0..128 {
            let want: f32 = (0..64).map(|ki| p[ki] * v[ki * 128 + d]).sum();
            if !close(out[qi * 128 + d], want) { return Err(format!("O[query {qi}][dim {d}]: got {}, want {want}", out[qi * 128 + d])); }
        }
    }
    Ok("Q.K^T (multiply) into threadgroup memory, P.V (accumulate)".into())
}

fn t_mm_tg8(t: &T) -> Result<String, String> {
    let nq = 27usize;
    let q: Vec<f32> = (0..32 * 128).map(|i| ((i * 7) % 3) as f32 - 1.0).collect();
    let k: Vec<f32> = (0..64 * 128).map(|i| ((i * 5 + 1) % 3) as f32 - 1.0).collect();
    let v: Vec<f32> = (0..64 * 128).map(|i| ((i * 3) % 5) as f32 - 2.0).collect();
    let rb: Vec<f32> = (0..(32 + 96) * 16).map(|i| ((i * 11) % 7) as f32 - 3.0).collect();     // R[32][16], then B[96][16]
    let h = |x: &[f32]| -> Vec<u16> { x.iter().map(|&y| f16_bits(y)).collect() };
    let (qb, kb, vb, rbb) = (t.u16s(&h(&q)), t.u16s(&h(&k)), t.u16s(&h(&v)), t.f32s(&rb));
    let (o, og) = (t.zeros(32 * 128 * 4), t.zeros(32 * 96 * 4));
    t.run("st_mm_tg8", &[(&qb, 0), (&kb, 1), (&vb, 2), (&o, 3), (&rbb, 4), (&og, 6)], Some(&StArgs { n: nq as u32, ..Default::default() }), (1, 1, 1), 256);
    let (out, g): (Vec<f32>, Vec<f32>) = (t.rd(&o, 32 * 128), t.rd(&og, 32 * 96));
    for qi in 0..32 {
        let live = qi < nq;
        let p: Vec<f32> = (0..64).map(|ki| if live { (0..128).map(|d| q[qi * 128 + d] * k[ki * 128 + d]).sum::<f32>() * 0.125 } else { 0.0 }).collect();
        for d in 0..128 {
            let want: f32 = 2.0 * (0..64).map(|ki| p[ki] * v[ki * 128 + d]).sum::<f32>();
            if !close(out[qi * 128 + d], want) { return Err(format!("O[query {qi}][dim {d}]: got {}, want {want}", out[qi * 128 + d])); }
        }
        for c in 0..96 {
            let want: f32 = if live { (0..16).map(|x| rb[qi * 16 + x] * rb[(32 + c) * 16 + x]).sum() } else { 0.0 };
            if g[qi * 96 + c] != want { return Err(format!("G[query {qi}][column {c}]: got {}, want {want}", g[qi * 96 + c])); }
        }
    }
    Ok(format!("8 simdgroups, {nq} of 32 queries: Q.K^T, R.B^T, P.V twice"))
}

fn t_indirect(t: &T) -> Result<String, String> {
    let (g, c) = (t.zeros(64), t.zeros(64));
    let cb = t.gpu.cmd();
    let e = Enc::new(&cb);
    e.pso(&t.gpu.pso("st_grid")); e.buf(&g, 0, 0); e.bytes(&StArgs { a: 5, b: 3, ..Default::default() }, 5);
    e.dispatch((1, 1, 1), 32);
    e.barrier();
    e.pso(&t.gpu.pso("st_count")); e.buf(&c, 0, 0);
    e.dispatch_indirect(&g, 0, 32);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    let cv: Vec<u32> = t.rd(&c, 1);
    let want: u32 = (0..3).flat_map(|y| (0..5).map(move |x| 1 + x + 100 * y)).sum();
    if cv[0] != want { return Err(format!("grid from the device: counted {}, want {want}", cv[0])); }
    Ok("5 x 3 threadgroups from a buffer".into())
}

/// The expert-pool protocol with a hand-made weight image: a kernel faults on experts that are not in the table, the
/// handler loads them, the launches run again, and an in-place update later in the command buffer happens once.
#[cfg(not(target_os = "macos"))]
fn t_xpool(t: &T) -> Result<String, String> {
    use crate::metal::xpool::XTAG;
    use std::cell::Cell;
    use std::rc::Rc;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StXArgs { w_lo: u32, w_hi: u32, ebytes: u32, n: u32 }
    const ROW: usize = 3;
    const EBYTES: usize = 256;
    const DATA: usize = 0x40000;
    let gpu = t.gpu;
    let w = gpu.buffer_dev(DATA + 16 * EBYTES + 4096);
    let mut hdr = vec![0u8; 32];
    hdr[8..16].copy_from_slice(&gpu.ctx_addr().to_le_bytes());            // where kernels report a fault
    hdr[16..20].copy_from_slice(&((DATA >> 8) as u32).to_le_bytes());     // the always-valid region
    gpu.write(&w, 0, &hdr);
    let wdev = w.dev_addr();
    let faults = Rc::new(Cell::new(0u32));
    let f2 = faults.clone();
    gpu.set_fault_handler(Some(Box::new(move |mem, recs| {
        f2.set(f2.get() + 1);
        for &i in recs {
            let (row, e) = (i as usize / 128, i as usize % 128);
            if row != ROW { return false; }
            let off = DATA + (1 + e) * EBYTES;
            let mut data = vec![0u8; EBYTES];
            data[7] = 10 + e as u8;
            mem.write(wdev + off as u64, &data);
            mem.write(wdev + (4096 + (row * 128 + e) * 4) as u64, &((off >> 8) as u32).to_le_bytes());
        }
        true
    })));
    let sel = [5.0f32, 2.0, 7.0, 2.0];
    let mut a0 = vec![0f32; 64];
    a0[..4].copy_from_slice(&sel);
    let a = t.f32s(&a0);
    let args = StXArgs { w_lo: 0, w_hi: ((XTAG >> 32) as u32) | ROW as u32, ebytes: EBYTES as u32, n: 4 };
    let mut res = Ok(String::new());
    for round in 0..2 {
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.buf(&w, 0, 0); e.buf(&a, 0, 2);
        e.pso(&gpu.pso("st_xw")); e.bytes(&args, 5); e.dispatch((4, 1, 1), 32);
        e.barrier();
        e.pso(&gpu.pso("st_bump")); e.dispatch((1, 1, 1), 32);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let v: Vec<f32> = t.rd(&a, 64);
        for g in 0..4 { if v[16 + g] != 10.0 + sel[g] { res = Err(format!("round {round}: expert {} read {} instead of {}", sel[g], v[16 + g], 10.0 + sel[g])); } }
        if v[40] != (round + 1) as f32 { res = Err(format!("round {round}: the in-place update ran {} times instead of {}", v[40], round + 1)); }
    }
    gpu.set_fault_handler(None);
    res?;
    if faults.get() != 1 { return Err(format!("{} fault rounds instead of 1", faults.get())); }
    Ok("1 fault, 3 experts loaded, launches run again, state exact".into())
}

/// Run every test. Returns (name, result).
pub fn run_all(gpu: &Gpu) -> Vec<(&'static str, Result<String, String>)> {
    let t = T { gpu };
    #[allow(unused_mut)]
    let mut tests: Vec<(&'static str, fn(&T) -> Result<String, String>)> = vec![
        ("thread coordinates", t_ids), ("grid larger than 65535", t_bigy), ("simdgroup reductions", t_simd), ("threadgroup memory", t_tg), ("simdgroup barrier", t_sgsync), ("atomics", t_atomic),
        ("fp16", t_half), ("simdgroup matrices", t_sgm), ("tensor matmul (simdgroup)", t_mm_sg), ("tensor matmul (threadgroup)", t_mm_tg),
        ("tensor matmul (attention)", t_mm_tg8), ("tensor matmul (verify batch)", t_mm_v8),
        ("indirect dispatch", t_indirect),
    ];
    #[cfg(not(target_os = "macos"))]
    tests.push(("expert pool faults", t_xpool));
    tests.into_iter().map(|(n, f)| {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&t))).unwrap_or_else(|_| Err("panicked".into()));
        (n, r)
    }).collect()
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StBenchArgs { k: u32, t: u32, r: u32, pad: u32 }

/// `inkling bench-mm`: time the fp16 GEMM loop of prefill on its own (kernel `st_mm_bench`). No model file.
/// Prints the rate in multiply-adds per second and a hash over the bits of the result: two builds of the tensor
/// multiply that print the same hash compute the same bits. `INK_BENCH_T`, `INK_BENCH_R`, `INK_BENCH_K`: tokens,
/// rows, inputs (defaults 1024, 2048, 2304: the size of one expert projection for a prefill batch).
pub fn bench_mm() -> bool {
    let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (nt, nr, nk) = (env("INK_BENCH_T", 1024), env("INK_BENCH_R", 2048) / 64 * 64, env("INK_BENCH_K", 2304) / 32 * 32);
    let reps = env("INK_BENCH_REPS", 10);
    let gpu = Gpu::new(src(), &[]);
    let t = T { gpu: &gpu };
    // values on a grid of 1/64 in [-2, 2): exact in fp16, and sums of products of them are exact in fp32 for this size
    let mut seed = 0x2545_f491u32;
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; ((seed >> 8) % 256) as f32 / 64.0 - 2.0 };
    let x: Vec<f32> = (0..nt * nk).map(|_| rnd()).collect();
    let w: Vec<f32> = (0..nr * nk).map(|_| rnd()).collect();
    let (xb, wb) = (t.u16s(&x.iter().map(|&v| f16_bits(v)).collect::<Vec<_>>()), t.u16s(&w.iter().map(|&v| f16_bits(v)).collect::<Vec<_>>()));
    let o = t.zeros(nt * nr * 4);
    let args = StBenchArgs { k: nk as u32, t: nt as u32, r: nr as u32, pad: 0 };
    let run = || {
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&gpu.pso("st_mm_bench"));
        e.buf(&xb, 0, 0); e.buf(&wb, 0, 1); e.buf(&o, 0, 2);
        e.bytes(&args, 5);
        e.dispatch((nt.div_ceil(128), nr / 64, 1), 256);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    };
    run();      // first launch: the pages of the buffers move to the GPU
    let t0 = std::time::Instant::now();
    for _ in 0..reps { run(); }
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    let v: Vec<f32> = t.rd(&o, nt * nr);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for f in &v { hash = (hash ^ f.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3); }
    // spot check against the CPU: 64 elements spread over the result
    let mut bad = 0;
    for i in 0..64 {
        let (tok, row) = ((i * 131) % nt, (i * 977) % nr);
        let want: f32 = (0..nk).map(|q| x[tok * nk + q] * w[row * nk + q]).sum();
        if !close(v[tok * nr + row], want) { bad += 1; if bad == 1 { println!("mismatch: Y[{tok}][{row}] = {}, CPU {want}", v[tok * nr + row]); } }
    }
    let fma = (nt * nr * nk) as f64;
    println!("bench-mm on {}: {nt} tokens x {nr} rows x {nk} inputs: {:.2} ms per launch, {:.1} G multiply-adds/s ({:.2} TFLOPS), result hash {hash:016x}, CPU check {}",
             gpu.device_name(), dt * 1e3, fma / dt / 1e9, 2.0 * fma / dt / 1e12, if bad == 0 { "ok".to_string() } else { format!("{bad}/64 WRONG") });
    bad == 0
}

/// `inkling bench-launch`: what one kernel launch costs when many are queued and waited for once: empty kernels of
/// several grid shapes (the same number of threads in few large or many small threadgroups), kernels with a known
/// amount of register work, and kernels that read a known amount of memory that is not in the cache of the device.
pub fn bench_launch() -> bool {
    let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let n = env("INK_BENCH_N", 2000);
    let gpu = Gpu::new(src(), &[]);
    let t = T { gpu: &gpu };
    let o = t.zeros(4096);
    const NI: usize = 1 << 28;                                    // 1 GiB of input (the kernel wraps at this size)
    let inp = t.zeros(NI * 4);
    println!("bench-launch on {}: {n} launches in one command buffer, then one wait", gpu.device_name());
    println!("  {:>12} {:>8} {:>9} {:>14} {:>12} | {:>14} {:>14}", "threadgroups", "threads", "total", "multiply-adds", "MB read", "us per launch", "ns per group");
    let cases: &[(usize, usize, u32, u32)] = &[
        (1, 32, 0, 0), (64, 128, 0, 0), (512, 128, 0, 0), (16384, 128, 0, 0),
        (8192, 32, 0, 0), (2048, 128, 0, 0), (1024, 256, 0, 0), (512, 512, 0, 0), (256, 1024, 0, 0),      // 262,144 threads each
        (2048, 128, 1000, 0), (256, 1024, 1000, 0),
        (2048, 128, 0, 12), (512, 512, 0, 12), (256, 1024, 0, 12), (512, 128, 0, 48), (128, 1024, 0, 24), (128, 128, 0, 192),      // 12.6 MB each
        (256, 1024, 0, 96), (256, 1024, 0, 384),                                                        // 100 MB and 403 MB
    ];
    // INK_BENCH_CASES="threadgroups:threads:multiply-adds:reads,...": other cases than the built-in ones
    let own: Vec<(usize, usize, u32, u32)> = std::env::var("INK_BENCH_CASES").map(|v| v.split(',').filter(|c| !c.trim().is_empty()).map(|c| {
        let f: Vec<usize> = c.trim().split(':').map(|x| x.parse().expect("INK_BENCH_CASES: numbers")).collect();
        assert!(f.len() == 4, "INK_BENCH_CASES: threadgroups:threads:multiply-adds:reads");
        (f[0], f[1], f[2] as u32, f[3] as u32)
    }).collect()).unwrap_or_default();
    let cases: &[(usize, usize, u32, u32)] = if own.is_empty() { cases } else { &own };
    for &(tgs, tg, work, reads) in cases {
        let per_launch = (tgs * tg * reads as usize) as u32;
        let run = |count: usize| {
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&gpu.pso("st_launch"));
            e.buf(&o, 0, 0); e.buf(&inp, 0, 1);
            for i in 0..count {
                let args = StArgs { n: tg as u32, a: work, b: reads, c: (i as u32).wrapping_mul(per_launch) & (NI as u32 - 1) };
                e.bytes(&args, 5); e.dispatch((tgs, 1, 1), tg); e.barrier();
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
        };
        run(20);
        let count = if (tgs * tg) as u64 * (work as u64 + 40 * reads as u64 + 10) > 400_000_000 { n / 10 } else { n }.max(10);
        let t0 = std::time::Instant::now();
        run(count);
        let dt = t0.elapsed().as_secs_f64() / count as f64;
        println!("  {tgs:>12} {tg:>8} {:>9} {work:>14} {:>12.1} | {:>14.2} {:>14.2}", tgs * tg, per_launch as f64 * 4.0 / 1e6, dt * 1e6, dt * 1e9 / tgs as f64);
    }
    true
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BdArgs { e0: u32, x_off: u32, act_off: u32, nsg: u32 }

/// `inkling bench-dot`: the Q2_K gate/up product of decode in several forms (src/bench_dot.metal) on synthetic weights.
/// A launch does the work of one decode layer (8 experts, 12.4 MB of weights) on experts that move through a buffer
/// larger than the cache of the device. Every form is checked against the first one.
pub fn bench_dot() -> bool {
    let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, nexp) = (env("INK_BENCH_N", 400), env("INK_BENCH_EXPERTS", 256).max(16));
    const E: usize = 2304; const FF: usize = 1024; const ROW: usize = 756; const EXPERT: usize = 2 * FF * ROW;
    let gpu = Gpu::new(crate::klibs::ksrc("bench_dot.metal", include_str!("bench_dot.metal")), &[]);
    let t = T { gpu: &gpu };
    // random blocks: any bytes are valid scales and 2-bit fields; d and dmin are small halves
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let mut w = vec![0u8; nexp * EXPERT];
    for c in w.chunks_exact_mut(8) { c.copy_from_slice(&rnd().to_le_bytes()); }
    for b in w.chunks_exact_mut(84) { b[80..82].copy_from_slice(&0x2400u16.to_le_bytes()); b[82..84].copy_from_slice(&0x2800u16.to_le_bytes()); }   // 2^-6, 2^-5
    // device memory (a shared buffer would move to the device page by page during the first launches)
    let wb = gpu.buffer_dev(w.len());
    gpu.write(&wb, 0, &w);
    drop(w);
    const ACT: usize = 4096;
    let mut a0 = vec![0.0f32; ACT + 8 * FF];
    for v in a0[..E].iter_mut() { *v = (rnd() % 2001) as f32 / 1000.0 - 1.0; }
    let ab = t.f32s(&a0);
    println!("bench-dot on {}: {n} launches per form, 8 experts of {nexp} per launch ({:.1} MB of weights), one wait", gpu.device_name(), 8.0 * EXPERT as f64 / 1e6);
    println!("  {:<10} {:>14} {:>10} | {:>14} {:>8} | {}", "kernel", "threadgroups", "threads", "us per launch", "GB/s", "against bd_base");
    // (kernel, row pairs per simdgroup, simdgroups per threadgroup)
    let forms: &[(&str, usize, usize)] = &[
        ("bd_base", 1, 4), ("bd_nox", 1, 4), ("bd_nomath", 1, 4), ("bd_base", 1, 8), ("bd_base", 1, 16), ("bd_base", 1, 32),
        ("bd_nox", 1, 16), ("bd_nomath", 1, 16),
        ("bd_basep", 1, 4), ("bd_basep", 1, 16),
        // (four pairs per simdgroup need more registers per thread than a threadgroup of 1,024 threads can have)
        ("bd_r4", 4, 4), ("bd_r4", 4, 16), ("bd_r4w", 4, 4), ("bd_r4w", 4, 16), ("bd_r4s", 4, 4), ("bd_r4s", 4, 16), ("bd_r4p", 4, 4), ("bd_r4p", 4, 16),
        // (CUDA / ROCm only) the input vector in 16-byte loads
        ("bd_basev", 1, 4), ("bd_r4v", 4, 4), ("bd_r4v", 4, 16),
    ];
    let mut reference: Vec<f32> = Vec::new();
    let mut ok = true;
    for &(name, pairs, nsg) in forms {
        if !gpu.has_kernel(name) { continue; }
        let grid = (FF / pairs / nsg, 8, 1);
        let run = |count: usize, fixed: bool| {
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&gpu.pso(name));
            e.buf(&wb, 0, 0); e.buf(&ab, 0, 2);
            for i in 0..count {
                let args = BdArgs { e0: if fixed { 0 } else { ((i * 8) % (nexp - 7)) as u32 }, x_off: 0, act_off: ACT as u32, nsg: nsg as u32 };
                e.bytes(&args, 5); e.dispatch(grid, 32 * nsg); e.barrier();
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
        };
        run(1, true);
        let out: Vec<f32> = t.rd::<f32>(&ab, ACT + 8 * FF)[ACT..].to_vec();
        let note = if name == "bd_nox" || name == "bd_nomath" { "(measurement only)".to_string() }
            else if reference.is_empty() { reference = out; "reference".to_string() }
            else {
                let worst = out.iter().zip(&reference).map(|(a, b)| ((a - b).abs() / (b.abs() + 1e-3)) as f64).fold(0.0, f64::max);
                if worst > 1e-3 { ok = false; }
                format!("largest relative difference {worst:.1e}{}", if worst > 1e-3 { "  WRONG" } else { "" })
            };
        run(20, false);
        let t0 = std::time::Instant::now();
        run(n, false);
        let dt = t0.elapsed().as_secs_f64() / n as f64;
        println!("  {name:<10} {:>14} {:>10} | {:>14.2} {:>8.0} | {note}", grid.0 * grid.1, grid.0 * grid.1 * 32 * nsg, dt * 1e6, 8.0 * EXPERT as f64 / dt / 1e9);
    }
    ok
}

/// `inkling gpu-selftest`: print the results, return true if all passed.
pub fn main() -> bool {
    let gpu = Gpu::new(src(), &[]);
    println!("GPU self-test on {}", gpu.device_name());
    let mut ok = true;
    for (name, r) in run_all(&gpu) {
        match r {
            Ok(note) => println!("  PASS  {name:30} {note}"),
            Err(e) => { ok = false; println!("  FAIL  {name:30} {e}"); }
        }
    }
    println!("{}", if ok { "all tests passed" } else { "SOME TESTS FAILED" });
    ok
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_reference() {
        for (x, want) in [(1.0f32, 1.0f32), (0.1, 0.099975586), (65504.0, 65504.0), (65520.0, f32::INFINITY), (-2.5, -2.5), (1e-8, 0.0), (5.9604645e-8, 5.9604645e-8)] {
            assert_eq!(super::f16_round(x), want, "{x}");
        }
    }

    /// the whole self-test on the CPU emulator
    #[cfg(all(feature = "emu", not(target_os = "macos")))]
    #[test]
    fn emulator_selftest() {
        std::env::set_var("INK_BACKEND", "emu");
        let gpu = crate::metal::Gpu::new(super::src(), &[]);
        for (name, r) in super::run_all(&gpu) { r.unwrap_or_else(|e| panic!("{name}: {e}")); }
    }
}
