//! Vulkan backend self-test (needs a Vulkan 1.3 GPU): `cargo test --release --test vk_backend -- --nocapture`.
//! Bandwidth probes are `#[ignore]`d: add `--ignored`.
#![cfg(not(target_os = "macos"))]

use inkling::gpu::prelude::*;
use inkling::gpu::{Buf, Enc, Gpu};

fn gpu() -> Gpu { Gpu::new("", &[]) }

fn as_slice<T: Copy>(b: &Buf, n: usize) -> &[T] {
    assert!(n * std::mem::size_of::<T>() <= b.length());
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const T, n) }
}

fn as_mut<T: Copy>(b: &Buf, n: usize) -> &mut [T] {
    assert!(n * std::mem::size_of::<T>() <= b.length());
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr() as *mut T, n) }
}

fn run(g: &Gpu, f: impl FnOnce(&Enc)) -> f64 {
    let cb = g.cmd();
    let e = Enc::new(&cb);
    f(&e);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    cb.GPUEndTime() - cb.GPUStartTime()
}

#[test]
fn fill_bytes_and_offsets() {
    let g = gpu();
    let n = 4096;
    let y = g.buffer(4 * n + 4096);
    run(&g, |e| {
        e.pso(&g.pso("k_st_fill"));
        e.buf(&y, 0, 0);
        e.bytes(&[7u32, 3], 1);
        e.dispatch((n / 256, 1, 1), 256);
        // same kernel, other args and a buffer offset, after a barrier (different threadgroup size too)
        e.barrier();
        e.buf(&y, 4096, 0);
        e.bytes(&[1000u32, 1], 1);
        e.dispatch((16, 1, 1), 64);
    });
    let v: &[u32] = as_slice(&y, n + 1024);
    for i in 0..1024 { assert_eq!(v[i], 7 + 3 * i as u32, "i={i}"); }
    for i in 0..1024 { assert_eq!(v[1024 + i], 1000 + i as u32, "offset i={i}"); }
    for i in 2048..n { assert_eq!(v[i], 7 + 3 * i as u32, "i={i}"); }
}

#[test]
fn reduce_atomics_subgroups() {
    let g = gpu();
    for tg in [64usize, 256, 1024] {
        let ngr = 37;
        let n = tg * ngr;
        let x = g.buffer(4 * n);
        for (i, v) in as_mut::<f32>(&x, n).iter_mut().enumerate() { *v = (i % 7) as f32 - 2.5; }
        let out = g.buffer(4 * ngr);
        let cnt = g.buffer(4);
        let info = g.buffer(16);
        run(&g, |e| {
            e.pso(&g.pso("k_st_reduce"));
            e.buf(&x, 0, 0); e.buf(&out, 0, 1); e.buf(&cnt, 0, 2); e.buf(&info, 0, 3);
            e.dispatch((ngr, 1, 1), tg);
        });
        let xs: &[f32] = as_slice(&x, n);
        for (t, &s) in as_slice::<f32>(&out, ngr).iter().enumerate() {
            let want: f32 = xs[t * tg..(t + 1) * tg].iter().sum();
            assert!((s - want).abs() < 1e-3, "tg={tg} group {t}: {s} vs {want}");
        }
        assert_eq!(as_slice::<u32>(&cnt, 1)[0], n as u32, "atomic counter (tg={tg})");
        assert_eq!(&as_slice::<u32>(&info, 4)[..], &[32, tg as u32, tg as u32 / 32, 0], "subgroup info / SIMD-group layout (tg={tg})");
    }
}

#[test]
fn wave16() {
    let g = gpu();
    let info = g.buffer(4 * 128);
    run(&g, |e| { e.pso(&g.pso("k_st_wave16")); e.buf(&info, 0, 0); e.dispatch((1, 1, 1), 128); });
    assert!(as_slice::<u32>(&info, 128).iter().all(|&v| v == 16));
}

#[test]
fn indirect_dispatch() {
    let g = gpu();
    let args = g.buffer(16);
    let y = g.buffer(4 * 64 * 5);
    run(&g, |e| {
        e.pso(&g.pso("k_st_indirect_args"));
        e.buf(&args, 0, 0); e.bytes(&5u32, 1);
        e.dispatch((1, 1, 1), 1);
        e.barrier();
        e.pso(&g.pso("k_st_fill"));
        e.buf(&y, 0, 0); e.bytes(&[0u32, 2], 1);
        e.dispatch_indirect(&args, 0, 64);
    });
    assert!(as_slice::<u32>(&y, 320).iter().enumerate().all(|(i, &v)| v == 2 * i as u32));
}

#[test]
fn far_addressing_beyond_4gib() {
    let g = gpu();
    let len = 5usize << 30;
    let b = g.buffer(len);
    let offs: Vec<u64> = vec![0, (2 << 30) - 4, 2 << 30, (4 << 30) - 4, 4 << 30, (4 << 30) + 4, len as u64 - 4];
    for (i, &o) in offs.iter().enumerate() { unsafe { *(b.contents().as_ptr().add(o as usize) as *mut u32) = 0xA000 + i as u32 } }
    let ob = g.buffer_with(unsafe { std::slice::from_raw_parts(offs.as_ptr() as *const u8, offs.len() * 8) });
    let out = g.buffer(4 * offs.len());
    run(&g, |e| {
        e.pso(&g.pso("k_st_far"));
        e.buf(&b, 0, 0); e.buf(&ob, 0, 1); e.buf(&out, 0, 2);
        e.dispatch((1, 1, 1), offs.len());
    });
    let got: Vec<u32> = as_slice::<u32>(&out, offs.len()).to_vec();
    assert_eq!(got, (0..offs.len() as u32).map(|i| 0xA000 + i).collect::<Vec<_>>());
}

#[test]
fn coop_matrix() {
    let g = gpu();
    let f16 = |x: f32| -> u16 { // f32 -> f16 for small exact values
        let b = x.to_bits(); let s = ((b >> 16) & 0x8000) as u16;
        if x == 0.0 { return s; }
        let e = ((b >> 23) & 0xff) as i32 - 127 + 15; let m = ((b >> 13) & 0x3ff) as u16;
        s | ((e as u16) << 10) | m
    };
    let a: Vec<f32> = (0..128).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
    let bm: Vec<f32> = (0..256).map(|i| ((i * 5) % 9) as f32 - 4.0).collect();
    let ab = g.buffer_with(&a.iter().flat_map(|&x| f16(x).to_le_bytes()).collect::<Vec<u8>>());
    let bb = g.buffer_with(&bm.iter().flat_map(|&x| f16(x).to_le_bytes()).collect::<Vec<u8>>());
    let cb = g.buffer(4 * 128);
    run(&g, |e| { e.pso(&g.pso("k_st_coop")); e.buf(&ab, 0, 0); e.buf(&bb, 0, 1); e.buf(&cb, 0, 2); e.dispatch((1, 1, 1), 16); });
    let c: &[f32] = as_slice(&cb, 128);
    for r in 0..8 { for col in 0..16 {
        let want: f32 = (0..16).map(|k| a[r * 16 + k] * bm[k * 16 + col]).sum();
        assert_eq!(c[r * 16 + col], want, "C[{r}][{col}]");
    } }
}

#[test]
fn timestamps_and_zeroed_buffers() {
    let g = gpu();
    let b = g.buffer(64 << 20);
    assert!(as_slice::<u64>(&b, (64 << 20) / 8).iter().step_by(4099).all(|&v| v == 0), "new buffers must be zeroed (Metal semantics)");
    let n = 1 << 22;
    let y = g.buffer(4 * n);
    let dt = run(&g, |e| { e.pso(&g.pso("k_st_fill")); e.buf(&y, 0, 0); e.bytes(&[0u32, 1], 1); e.dispatch((n / 256, 1, 1), 256); });
    assert!(dt > 0.0 && dt < 1.0, "GPU time {dt}");
    println!("fill 16 MiB: {:.3} ms GPU", dt * 1e3);
}

#[test]
fn host_import() {
    let g = gpu();
    let len = 256usize << 20;
    // anonymous memory
    let anon = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0) } as *mut u8;
    unsafe { *(anon.add(len - 4) as *mut u32) = 0xBEEF };
    match g.import_host(anon, len) {
        Ok(b) => {
            let offs = g.buffer_with(&((len - 4) as u64).to_le_bytes());
            let out = g.buffer(4);
            run(&g, |e| { e.pso(&g.pso("k_st_far")); e.buf(&b, 0, 0); e.buf(&offs, 0, 1); e.buf(&out, 0, 2); e.dispatch((1, 1, 1), 1); });
            assert_eq!(as_slice::<u32>(&out, 1)[0], 0xBEEF);
            println!("anonymous mmap import: ok");
        }
        Err(e) => println!("anonymous mmap import: FAILED ({e})"),
    }
    // read-only shared file mapping (how the GGUF is mapped)
    let path = std::env::temp_dir().join(format!("inkling-vk-import-{}", std::process::id()));
    std::fs::write(&path, vec![0x5au8; len]).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let map = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, std::os::fd::AsRawFd::as_raw_fd(&f), 0) } as *mut u8;
    match g.import_host(map, len) {
        Ok(_) => println!("PROT_READ MAP_SHARED file import: ok"),
        Err(e) => println!("PROT_READ MAP_SHARED file import: FAILED ({e})"),
    }
    let b = g.buffer_nocopy(map, len);
    assert_eq!(unsafe { *(b.contents().as_ptr() as *const u8).add(len / 2) }, 0x5a);
    drop(b);
    std::fs::remove_file(&path).ok();
}

/// read bandwidth over a 2 GiB random buffer (and over the GGUF, if INKLING_BW_FILE points at one)
#[test]
#[ignore]
fn read_bandwidth() {
    let g = gpu();
    let probe = |b: &Buf, len: usize, what: &str| {
        let n = len / 16;
        let threads = 96 * 1024;
        let a = g.buffer_with(&[(n as u64).to_le_bytes(), (threads as u64).to_le_bytes()].concat());
        let out = g.buffer(4 * threads);
        let mut best = f64::MAX;
        for _ in 0..5 {
            best = best.min(run(&g, |e| { e.pso(&g.pso("k_st_read")); e.buf(b, 0, 0); e.buf(&a, 0, 1); e.buf(&out, 0, 2); e.dispatch((threads / 256, 1, 1), 256); }));
        }
        println!("{what}: {:.1} GB/s ({:.2} GiB in {:.1} ms)", len as f64 / best / 1e9, len as f64 / (1u64 << 30) as f64, best * 1e3);
    };
    let len = 2usize << 30;
    let b = g.buffer(len);
    let mut x = 0x9E3779B97F4A7C15u64;
    for v in as_mut::<u64>(&b, len / 8) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; *v = x; }
    probe(&b, len, &format!("random 2 GiB buffer (INKLING_VK_MEM={})", std::env::var("INKLING_VK_MEM").unwrap_or("cached".into())));
    if let Ok(path) = std::env::var("INKLING_BW_FILE") {
        let f = std::fs::File::open(&path).unwrap();
        let flen = f.metadata().unwrap().len() as usize & !4095;
        let map = unsafe { libc::mmap(std::ptr::null_mut(), flen, libc::PROT_READ, libc::MAP_SHARED, std::os::fd::AsRawFd::as_raw_fd(&f), 0) } as *mut u8;
        let t = std::time::Instant::now();
        let b = g.buffer_nocopy(map, flen);
        println!("buffer_nocopy({:.2} GiB): {:.2?}", flen as f64 / (1u64 << 30) as f64, t.elapsed());
        probe(&b, flen, &path);
    }
}

#[test]
fn coop_layout_and_simd16() {
    let g = gpu();
    let out = g.buffer(4 * (256 + 64));
    run(&g, |e| { e.pso(&g.pso("k_st_coop_layout")); e.buf(&out, 0, 0); e.dispatch((1, 1, 1), 64); });
    let o: &[f32] = as_slice(&out, 256 + 64);
    let n = o[15] as usize;
    let mut seen = vec![false; 128];
    for lane in 0..16 {
        let els: Vec<(u32, u32)> = (0..n).map(|i| { let v = o[lane * 16 + i] as u32; (v >> 8, v & 255) }).collect();
        if lane < 2 { println!("lane {lane}: {els:?}"); }
        for (r, c) in els { seen[(r * 16 + c) as usize] = true; }
    }
    assert!(seen.iter().all(|&s| s), "every element of the 8x16 accumulator is held by some lane");
    assert!(o[256..].iter().all(|&v| v == 0.0), "SIMD16: lane == local index % 16");
}

#[test]
fn oversized_grid_is_split() {
    // 70000 threadgroups in y (beyond the usual 65535 limit): k_st_fill writes y[gid.x] with gid.x = tgid.x * TG + lane,
    // so use a (1, 70000) grid through a kernel that indexes by the threadgroup y position
    let g = gpu();
    let n = 70000usize;
    let y = g.buffer(4 * n);
    run(&g, |e| { e.pso(&g.pso("k_st_grid_y")); e.buf(&y, 0, 0); e.dispatch((1, n, 1), 32); });
    assert!(as_slice::<u32>(&y, n).iter().enumerate().all(|(i, &v)| v == i as u32 + 1));
}

#[test]
fn operand_layouts() {
    let g = gpu();
    let out = g.buffer(4 * 512);
    run(&g, |e| { e.pso(&g.pso("k_st_operand_layout")); e.buf(&out, 0, 0); e.dispatch((1, 1, 1), 16); });
    let o: &[f32] = as_slice(&out, 512);
    for (m, name) in [(0, "A 8x16"), (1, "B 16x16")] {
        let n = o[(m * 16) * 16 + 15] as usize;
        for lane in [0usize, 1, 15] {
            let els: Vec<(u32, u32)> = (0..n.min(15)).map(|i| { let v = o[(m * 16 + lane) * 16 + i] as u32; (v >> 4, v & 15) }).collect();
            println!("{name} lane {lane} ({n} el): {els:?}");
        }
    }
}

/// XMX throughput through cooperative matrices (8x16x16 f16 -> f32): registers only / + B from threadgroup memory /
/// + A from device memory
#[test]
#[ignore]
fn mma_throughput() {
    let g = gpu();
    let x = g.buffer(256 * 8 * 2304 * 2 + 4096);
    let out = g.buffer(4 * 65536);
    let iters = 4096u32;
    for (mode, what) in [(0u32, "registers"), (1, "+ B from SLM"), (2, "+ A from memory"), (3, "+ A from SLM"), (4, "+ A, B from SLM")] {
        let args = g.buffer_with(&[iters, mode].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let groups = 96 * 8;
        let mut best = f64::MAX;
        for _ in 0..5 {
            best = best.min(run(&g, |e| { e.pso(&g.pso("k_st_mma")); e.buf(&x, 0, 0); e.buf(&out, 0, 1); e.buf(&args, 0, 2); e.dispatch((groups, 1, 1), 256); }));
        }
        let flops = groups as f64 * 16.0 * iters as f64 * 4.0 * 8.0 * 16.0 * 16.0 * 2.0;
        println!("mma {what:>16}: {:.1} TFLOP/s", flops / best / 1e12);
    }
    // SLM loads per 4 multiply-adds (NA A loads + NB B loads)
    for name in ["k_st_mma_10", "k_st_mma_11", "k_st_mma_20", "k_st_mma_22"] {
        let args = g.buffer_with(&[iters, 0u32].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let groups = 96 * 8;
        let mut best = f64::MAX;
        for _ in 0..5 {
            best = best.min(run(&g, |e| { e.pso(&g.pso(name)); e.buf(&x, 0, 0); e.buf(&out, 0, 1); e.buf(&args, 0, 2); e.dispatch((groups, 1, 1), 256); }));
        }
        let flops = groups as f64 * 16.0 * iters as f64 * 4.0 * 8.0 * 16.0 * 16.0 * 2.0;
        println!("mma {name:>16}: {:.1} TFLOP/s", flops / best / 1e12);
    }
}

/// how exact the fp16 MMA is: random fp16 A (8x16), B (16x16) of mixed magnitudes, C vs the exact f64 product
#[test]
fn mma_precision() {
    let g = gpu();
    let mut seed = 0x1234_5678u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0 };
    let f16b = |x: f32| -> u16 { half_bits(x) };
    let mut a = vec![0u16; 128]; let mut b = vec![0u16; 256];
    for v in a.iter_mut() { *v = f16b(rnd()); }
    for (i, v) in b.iter_mut().enumerate() { *v = f16b(rnd() * if i % 3 == 0 { 0.01 } else { 1.0 }); }
    let x = g.buffer_with(&a.iter().chain(b.iter()).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let out = g.buffer(128 * 4 + 4096);
    let args = g.buffer(64);
    let cb = g.cmd(); let e = Enc::new(&cb);
    e.pso(&g.pso("k_st_mma_prec")); e.buf(&x, 0, 0); e.buf(&out, 0, 1); e.buf(&args, 0, 2); e.dispatch((1, 1, 1), 256);
    e.end(); cb.commit(); cb.waitUntilCompleted();
    let c = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, 128) };
    let (mut worst_rel, mut worst_abs) = (0f64, 0f64);
    for i in 0..8 { for n in 0..16 {
        let mut exact = 0f64; let mut mag = 0f64;
        for k in 0..16 { let p = h2f_bits(a[i * 16 + k]) as f64 * h2f_bits(b[n * 16 + k]) as f64; exact += p; mag += p.abs(); }
        let err = (c[i * 16 + n] as f64 - exact).abs();
        worst_abs = worst_abs.max(err); worst_rel = worst_rel.max(err / mag);
    } }
    println!("mma precision: worst |err| {worst_abs:.3e}, worst |err| / sum|products| {worst_rel:.3e} (f32 accumulation ~1e-7)");
}

fn half_bits(x: f32) -> u16 {
    // round-to-nearest f32 -> f16 (normal range only)
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    if x.abs() < 6.1e-5 { return s; }
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    if m & 0x1000 != 0 && (m & 0x2fff) != 0 { h += 1; }
    s | h as u16
}
fn h2f_bits(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((h >> 10) & 31) as i32, (h & 1023) as f32);
    if e == 0 { s * m * 2f32.powi(-24) } else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}
