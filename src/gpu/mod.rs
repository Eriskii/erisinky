//! Portable compute backend for every platform that has no Metal: NVIDIA CUDA, AMD ROCm (HIP),
//! and a CPU emulator for tests. It has the same API as `metal.rs` (the macOS backend), so the
//! engine code is the same on all platforms.
//!
//! How the Metal model maps:
//!   * kernel library: the MSL source is translated by `msl2c` and compiled at run time by NVRTC
//!     or hiprtc (`cudalike.rs`); the emulator uses kernels that `build.rs` compiled (`emu.rs`).
//!   * `Buf`: one address that the kernels use. `buffer()` gives memory that the CPU can also read
//!     and write through `contents()` (CUDA / HIP managed memory). `buffer_dev()` gives memory
//!     that only the GPU can touch; use `read()` / `write()` for it.
//!   * `Enc` / `CmdBuf`: a dispatch is recorded; `commit()` sends the recorded dispatches to the
//!     device queue in order. Every kernel gets one pointer to a bind block that holds the Metal
//!     buffer table (`ink_bind_t` in `rt/ink_rt.h`), so no per-kernel argument layout exists.
//!   * `barrier()`: dispatches on one queue already run in order, so this does nothing.
#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

pub mod cudalike;
#[cfg(feature = "emu")]
pub mod emu;
pub mod xpool;

/// Raw access to device memory by address, for code that runs while the device queue is stopped (the fault handler).
pub trait RawMem {
    fn write(&self, dev: u64, src: &[u8]);
    fn read(&self, dev: u64, dst: &mut [u8]);
}
/// Repairs a fault that a kernel reported (see `xpool.rs`). Gets the fault records; returns false if it cannot.
pub type FaultHandler = Box<dyn FnMut(&dyn RawMem, &[u32]) -> bool>;

/// The Metal protocol names that engine modules import. The methods have the Metal names and meaning.
pub trait MTLBuffer {
    /// CPU address of the buffer. Only `Shared` and `Wrapped` buffers have one.
    fn contents(&self) -> NonNull<c_void>;
    fn length(&self) -> usize;
}
pub trait MTLCommandBuffer {
    /// Send the recorded dispatches to the device queue.
    fn commit(&self);
    fn waitUntilCompleted(&self);
    /// seconds; `GPUEndTime() - GPUStartTime()` is the time from commit to completion
    fn GPUStartTime(&self) -> f64;
    fn GPUEndTime(&self) -> f64;
}
pub trait MTLDevice {}

pub const NBUF: usize = 28;
/// largest grid size in y and z that one launch can have (the CUDA limit)
pub const GRID_YZ_MAX: u32 = 65535;

/// `ink_bind_t`: the buffer table one kernel launch sees.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bind { pub buf: [u64; NBUF], pub goy: u32, pub goz: u32, pub gy: u32, pub gz: u32, pub seq: u64, pub ctx: u64, pub pk_t: u32, pub pk_gx: u32 }

/// Kernels whose threadgroups the CUDA driver can pack into larger device blocks, with the threads of one of their
/// threadgroups. OFF unless `INK_PACK=1`: measured on an RTX 4090 it makes decode slower (86 tokens/s against 91).
/// The idea came from `inkling bench-dot`, where a copy of the expert gate/up kernel takes 32 us as 2,048 threadgroups
/// of 128 threads and 26 us as 512 blocks of 512, because starting a block costs time. In the engine the same kernel
/// went from about 48 us to 63 us per launch. Not explained yet; the register count of the real kernel (which limits
/// how many blocks of 512 threads a processor of the GPU holds at once) is the first thing to look at.
/// A packed kernel must have no threadgroup memory and no barriers: its threadgroups then do not notice that they
/// share a block. `k_mv` has both, but only in its top-k epilogue; a dispatch that uses the epilogue says so with
/// `Enc::unpacked`. The packed form is a second compilation of the kernel (INK_PK_T in the runtime header).
const PACKED: &[(&str, u32)] = &[("k_mv", 128), ("k_moe_gu", 128), ("k_moe_gu_q2k", 128), ("k_moe_gu_q3k", 128),
                                 ("k_moe_down", 64), ("k_moe_down_q2k", 64), ("k_moe_down_q3k", 64), ("k_moe_down_hcs", 64)];
/// threads of a packed block
const PACK_THREADS: u32 = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufKind {
    /// CPU and GPU can both address it
    Shared,
    /// GPU only (`contents()` panics)
    Device,
    /// memory that the caller owns (`buffer_nocopy`)
    Wrapped,
}

pub(crate) enum Drv {
    #[cfg(feature = "emu")]
    Emu(emu::EmuDrv),
    Cuda(cudalike::CudaDrv),
}

impl Drv {
    fn alloc(&self, len: usize, kind: BufKind) -> (u64, *mut u8) {
        match self {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => d.alloc(len),
            Drv::Cuda(d) => d.alloc(len, kind),
        }
    }
    fn free(&self, dev: u64, host: *mut u8, len: usize, kind: BufKind) {
        match self {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => d.free(host, len),
            Drv::Cuda(d) => d.free(dev, host, len, kind),
        }
    }
    pub(crate) fn is_emu(&self) -> bool {
        match self {
            #[cfg(feature = "emu")]
            Drv::Emu(_) => true,
            _ => false,
        }
    }
}

pub struct BufInner {
    host: *mut u8,
    dev: u64,
    len: usize,
    kind: BufKind,
    sh: Arc<Shared>,
}
unsafe impl Send for BufInner {}
unsafe impl Sync for BufInner {}
pub type Buf = Arc<BufInner>;

impl MTLBuffer for BufInner {
    fn contents(&self) -> NonNull<c_void> {
        if self.kind == BufKind::Device { panic!("contents() on a device-only buffer ({} bytes): use Gpu::read / Gpu::write", self.len); }
        // (INK_GPU_HOST=1 reports how often the host took a pointer into a shared buffer: on a GPU with memory of its
        //  own every such use can move pages between host and device, so a count per token points at code to change)
        CONTENTS_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // the CPU is about to look at memory that queued kernels may still write
        self.sh.sync();
        if !self.host.is_null() {
            return NonNull::new(self.host as *mut c_void).unwrap();
        }
        match &self.sh.drv {
            Drv::Cuda(d) => NonNull::new(d.shadow_contents(self.dev, self.len) as *mut c_void).unwrap(),
            #[cfg(feature = "emu")]
            _ => unreachable!(),
        }
    }
    fn length(&self) -> usize { self.len }
}
impl BufInner {
    /// address the kernels use
    pub fn dev_addr(&self) -> u64 { self.dev }
    pub fn kind(&self) -> BufKind { self.kind }
}
impl Drop for BufInner {
    fn drop(&mut self) {
        if self.kind == BufKind::Wrapped { return; }
        self.sh.sync();
        self.sh.drv.free(self.dev, self.host, self.len, self.kind);
    }
}

/// A kernel of a library. Its device function is looked up at the first use: a driver that compiles one kernel at a
/// time (CUDA) compiles it then, so a run compiles the kernels it launches and no others.
pub struct PsoInner { pub name: String, lib: u64, sh: Arc<Shared>, f: std::sync::OnceLock<Option<u64>>,
                      /// threads per threadgroup if the driver packs this kernel (see PACKED), else 0; the packed form
                      pack_t: u32, fp: std::sync::OnceLock<Option<u64>> }
impl PsoInner {
    /// None: this backend does not have the kernel (Apple-only or not built)
    fn func(&self) -> Option<u64> {
        *self.f.get_or_init(|| match &self.sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => d.find(self.lib, &self.name),
            Drv::Cuda(d) => d.find(self.lib, &self.name),
        })
    }
    /// the packed form of the kernel (only on a driver that compiles one kernel at a time)
    fn func_packed(&self) -> Option<u64> {
        *self.fp.get_or_init(|| match &self.sh.drv {
            Drv::Cuda(d) if d.is_lazy() && self.pack_t > 0 => d.find_one(self.lib, &self.name, true, self.pack_t).flatten(),
            _ => None,
        })
    }
    /// Look the kernel up now if that needs no compiler run (it is in the cache on disk, or the library is compiled).
    fn preload(&self) {
        match &self.sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(_) => { self.func(); }
            Drv::Cuda(d) => {
                if !d.is_lazy() { self.func(); return; }
                if self.f.get().is_none() { if let Some(f) = d.find_one(self.lib, &self.name, false, 0) { let _ = self.f.set(f); } }
                if self.pack_t > 0 && self.fp.get().is_none() { if let Some(f) = d.find_one(self.lib, &self.name, false, self.pack_t) { let _ = self.fp.set(f); } }
            }
        }
    }
}
pub type Pso = Arc<PsoInner>;

/// uses of `contents()` since the process started (see there)
pub static CONTENTS_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `Gpu::read` for code that has the buffer and no `Gpu` at hand: a copy to host memory after all committed work,
/// through the driver on a GPU with memory of its own (never through `contents()`, which moves pages).
pub fn buf_read(b: &Buf, off: usize, dst: &mut [u8]) {
    assert!(off + dst.len() <= b.len);
    b.sh.sync();
    match &b.sh.drv {
        Drv::Cuda(d) => d.d2h(b.dev + off as u64, dst),
        #[cfg(feature = "emu")]
        _ => unsafe { std::ptr::copy_nonoverlapping(b.host.add(off), dst.as_mut_ptr(), dst.len()) },
    }
}

/// State that buffers, command buffers and the `Gpu` share.
pub(crate) struct Shared {
    pub(crate) drv: Drv,
    /// launches sent to the device that are not yet known to be complete (see `sync`)
    pending: Mutex<Pending>,
    epoch: std::time::Instant,
}

struct Pending {
    /// true: launches were submitted since the last sync
    dirty: bool,
    fault: Option<FaultHandler>,
}
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Wait until every committed dispatch has run.
    pub(crate) fn sync(&self) {
        #[allow(irrefutable_let_patterns)]
        if let Drv::Cuda(d) = &self.drv {
            let mut p = self.pending.lock().unwrap();
            if !p.dirty { return; }
            d.sync(&mut p.fault);
            p.dirty = false;
        }
    }
    fn now(&self) -> f64 { self.epoch.elapsed().as_secs_f64() }
}

/// Grid of a dispatch. `Indirect`: (device address, host address or null) of 3 uint32 that a kernel writes.
#[derive(Clone)]
#[allow(dead_code)]
enum Grid { Fixed(u32, u32, u32), Indirect(u64, *const u32) }
/// (see `Enc::dispatch_indirect_held`)
#[derive(Clone, Copy, Default)]
struct IndInfo { held: bool, end: u64 }

pub(crate) struct Launch {
    f: Pso,
    bind: [u64; NBUF],
    /// bit i set: bind[i] is an offset into the command buffer's byte blob (setBytes data)
    rel: u32,
    grid: Grid,
    tg: u32,
    /// threadgroups of the kernel per device block (1: not packed)
    pack: u32,
    ind: IndInfo,
}

#[derive(Default)]
struct CmdState {
    launches: Vec<Launch>,
    /// setBytes data, 8-byte aligned storage
    blob: Vec<u64>,
    committed: bool,
    /// what `CudaDrv::submit` returned: the mark behind this command buffer's launches (0: none)
    mark: u64,
    t0: f64,
    t1: f64,
}

pub struct CmdInner { sh: Arc<Shared>, st: Mutex<CmdState> }
unsafe impl Send for CmdInner {}
unsafe impl Sync for CmdInner {}
pub type CmdBuf = Arc<CmdInner>;

impl MTLCommandBuffer for CmdInner {
    /// On the emulator the dispatches run here.
    fn commit(&self) {
        let mut st = self.st.lock().unwrap();
        if st.committed { return; }
        st.committed = true;
        st.t0 = self.sh.now();
        let launches = std::mem::take(&mut st.launches);
        let blob = std::mem::take(&mut st.blob);
        match &self.sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => {
                let base = blob.as_ptr() as u64;
                for l in &launches {
                    let mut b = Bind { buf: l.bind, goy: 0, goz: 0, gy: 0, gz: 0, seq: 0, ctx: d.ctx_addr(), pk_t: 0, pk_gx: 0 };
                    for i in 0..NBUF { if l.rel & (1 << i) != 0 { b.buf[i] = base + l.bind[i]; } }
                    let (gx, gy, gz) = match l.grid {
                        Grid::Fixed(x, y, z) => (x, y, z),
                        Grid::Indirect(_, p) => unsafe { (*p, *p.add(1), *p.add(2)) },
                    };
                    b.gy = gy;
                    b.gz = gz;
                    let f = l.f.func().unwrap_or_else(|| panic!("kernel `{}` is not available on this backend (Apple-only or not built)", l.f.name));
                    loop {
                        d.launch(f, &b, (gx, gy, gz), l.tg);
                        // a kernel reported a missing weight: repair and run this launch again (the same protocol as on a GPU)
                        let Some(recs) = d.take_fault() else { break };
                        let mut p = self.sh.pending.lock().unwrap();
                        let ok = match p.fault.as_mut() { Some(h) => h(d, &recs), None => false };
                        if !ok { panic!("kernel `{}` needs weights that cannot be made resident (GPU memory budget too small)", l.f.name); }
                    }
                }
                st.t1 = self.sh.now();
            }
            Drv::Cuda(d) => {
                let mut p = self.sh.pending.lock().unwrap();
                st.mark = d.submit(&launches, &blob, &mut p.fault);
                p.dirty = true;
            }
        }
    }
    /// On a GPU with events, and when no kernel can report a fault, this waits for the launches of this command buffer
    /// only: command buffers committed after it may still run (as on Metal). Otherwise it waits for the whole queue.
    fn waitUntilCompleted(&self) {
        let mark = self.st.lock().unwrap().mark;
        #[allow(irrefutable_let_patterns)]
        let done = if let Drv::Cuda(d) = &self.sh.drv {
            let p = self.sh.pending.lock().unwrap();
            let done = mark != 0 && p.dirty && d.wait_mark(mark);
            // (not dirty: a wait for the whole queue came after the commit)
            done || !p.dirty
        } else { false };
        if !done { self.sh.sync(); }
        let mut st = self.st.lock().unwrap();
        if st.t1 == 0.0 { st.t1 = self.sh.now(); }
    }
    fn GPUStartTime(&self) -> f64 { self.st.lock().unwrap().t0 }
    fn GPUEndTime(&self) -> f64 {
        let st = self.st.lock().unwrap();
        if st.t1 == 0.0 { self.sh.now() } else { st.t1 }
    }
}

/// true if the command buffer ran to completion without an error (call after `waitUntilCompleted`).
/// This backend stops the process with a message when a kernel fails, so a command buffer that returns is complete.
pub fn cmd_completed(_cb: &CmdBuf) -> bool { true }

#[allow(dead_code)]
pub(crate) struct LaunchView<'a> { pub f: u64, pub name: &'a str, pub bind: &'a [u64; NBUF], pub rel: u32, pub grid: Option<(u32, u32, u32)>, pub ind: u64, pub tg: u32,
                                   /// indirect dispatch: the grid may come from the window the indirect dispatch before it read; end of the buffer the grid is in
                                   pub ind_held: bool, pub ind_end: u64,
                                   /// threadgroups of the kernel per device block (1: not packed)
                                   pub pack: u32 }
impl Launch {
    pub(crate) fn view(&self) -> LaunchView<'_> {
        let packed = if self.pack > 1 { self.f.func_packed() } else { None };
        let f = packed.or_else(|| self.f.func()).unwrap_or_else(|| panic!("kernel `{}` is not available on this backend (Apple-only or not built)", self.f.name));
        let (grid, ind) = match self.grid { Grid::Fixed(x, y, z) => (Some((x, y, z)), 0), Grid::Indirect(a, _) => (None, a) };
        LaunchView { f, name: &self.f.name, bind: &self.bind, rel: self.rel, grid, ind, tg: self.tg, ind_held: self.ind.held, ind_end: self.ind.end, pack: if packed.is_some() { self.pack } else { 1 } }
    }
}

pub struct Gpu {
    pub(crate) sh: Arc<Shared>,
    /// rows per thread in a run of a tensor accumulator (the kernels get it as INK_ACC_WIDTH): 4, as on Apple M5;
    /// 2 on NVIDIA tensor cores, as on Apple M1-M4
    pub accumulator_width: usize,
    /// the Metal 4 code paths of the kernels (tensor operations) are available: always, the runtime layer implements them
    pub metal4: bool,
    lib: u64,
    psos: std::cell::RefCell<HashMap<String, Pso>>,
}

impl Gpu {
    fn open() -> Arc<Shared> {
        thread_local! { static SHARED: std::cell::RefCell<Option<Arc<Shared>>> = const { std::cell::RefCell::new(None) }; }
        // one device context per process thread: every Gpu (engine, tools) shares it
        SHARED.with(|s| {
            let mut s = s.borrow_mut();
            if let Some(x) = s.as_ref() { return x.clone(); }
            let want = std::env::var("INK_BACKEND").unwrap_or_default().to_ascii_lowercase();
            let drv = Self::pick(&want);
            let sh = Arc::new(Shared { drv, pending: Mutex::new(Pending { dirty: false, fault: None }), epoch: std::time::Instant::now() });
            *s = Some(sh.clone());
            sh
        })
    }

    fn pick(want: &str) -> Drv {
        #[cfg(feature = "emu")]
        if want == "emu" || want == "cpu" { return Drv::Emu(emu::EmuDrv::new()); }
        if want == "emu" || want == "cpu" { panic!("INK_BACKEND={want}: this binary was built without the `emu` feature"); }
        match cudalike::CudaDrv::open(want) {
            Ok(d) => Drv::Cuda(d),
            Err(e) => {
                #[cfg(feature = "emu")]
                if want.is_empty() {
                    eprintln!("[inkling] no GPU backend ({e}); using the CPU emulator (slow, for tests)");
                    return Drv::Emu(emu::EmuDrv::new());
                }
                panic!("no usable GPU backend: {e}\n\
                        Need an NVIDIA GPU with the CUDA driver + NVRTC, or an AMD GPU with ROCm (HIP + hiprtc).\n\
                        Select one with INK_BACKEND=cuda|hip (or INK_BACKEND=emu in a build with `--features emu`).");
            }
        }
    }

    pub fn new(src: &str, kernels: &[&str]) -> Gpu {
        let sh = Self::open();
        let prefix = Self::prefix(&sh);
        let lib = Self::load(&sh, &format!("{prefix}{src}"));
        // (the prefix says how many consecutive rows a thread holds in a tensor accumulator: 4, or 2 on tensor cores)
        let g = Gpu { sh, accumulator_width: if prefix.contains("INK_ACC_WIDTH 2") { 2 } else { 4 }, metal4: true, lib, psos: Default::default() };
        // (nothing is compiled or loaded here: see `preload_kernels`)
        for k in kernels { g.pso(k); }
        g
    }

    /// what the device puts in front of every kernel library
    fn prefix(sh: &Arc<Shared>) -> &'static str {
        match &sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(_) => crate::klibs::BACKEND_PREFIX,
            Drv::Cuda(d) => d.prefix(),
        }
    }

    fn load(sh: &Arc<Shared>, src: &str) -> u64 {
        match &sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => d.load(src),
            Drv::Cuda(d) => d.load(src),
        }
    }

    fn resolve(&self, lib: u64, name: &str) -> Pso {
        let lazy = match &self.sh.drv { Drv::Cuda(d) => d.is_lazy(), #[cfg(feature = "emu")] _ => false };
        let pack_t = if lazy && std::env::var("INK_PACK").is_ok_and(|v| v == "1") { PACKED.iter().find(|p| p.0 == name).map_or(0, |p| p.1) } else { 0 };
        Arc::new(PsoInner { name: name.to_string(), lib, sh: self.sh.clone(), f: std::sync::OnceLock::new(), pack_t, fp: std::sync::OnceLock::new() })
    }

    /// Compile an auxiliary library on this device and return its kernels.
    pub fn compile_lib(&self, src: &str, kernels: &[&str]) -> HashMap<String, Pso> {
        let lib = Self::load(&self.sh, &format!("{}{src}", Self::prefix(&self.sh)));
        kernels.iter().map(|&k| (k.to_string(), self.resolve(lib, k))).collect()
    }

    /// Kernel by name. A kernel that this backend does not have (Apple-only) fails when it is dispatched.
    pub fn pso(&self, name: &str) -> Pso {
        if let Some(p) = self.psos.borrow().get(name) { return p.clone(); }
        let p = self.resolve(self.lib, name);
        self.psos.borrow_mut().insert(name.to_string(), p.clone());
        p
    }

    /// true if the main library has kernel `name`
    pub fn has_kernel(&self, name: &str) -> bool { self.pso(name).func().is_some() }

    fn make(&self, len: usize, kind: BufKind) -> Buf {
        let len = len.max(16);
        let (dev, host) = self.sh.drv.alloc(len, kind);
        Arc::new(BufInner { host, dev, len, kind, sh: self.sh.clone() })
    }

    /// Zero-filled buffer that the CPU and the GPU can both address.
    pub fn buffer(&self, len: usize) -> Buf { self.make(len, BufKind::Shared) }

    /// Zero-filled buffer in GPU memory. The CPU reaches it with `read` / `write` only.
    pub fn buffer_dev(&self, len: usize) -> Buf { self.make(len, BufKind::Device) }

    pub fn buffer_with(&self, data: &[u8]) -> Buf {
        let b = self.buffer(data.len());
        self.write(&b, 0, data);
        b
    }

    /// Metal wraps page-aligned host memory without a copy. The emulator does the same. A GPU with its own memory
    /// cannot: there this copies `len` bytes to the device.
    pub fn buffer_nocopy(&self, ptr: *mut u8, len: usize) -> Buf {
        if self.sh.drv.is_emu() {
            return Arc::new(BufInner { host: ptr, dev: ptr as u64, len, kind: BufKind::Wrapped, sh: self.sh.clone() });
        }
        let b = self.buffer_dev(len);
        self.write(&b, 0, unsafe { std::slice::from_raw_parts(ptr, len) });
        b
    }

    /// Copy from a buffer to host memory (after all committed work that may write it).
    /// On a GPU with memory of its own this is a copy through the driver for every kind of buffer: a CPU that reads a
    /// shared (managed) buffer through `contents()` makes the driver move the pages it touches to the host, and the next
    /// kernel that uses them moves them back, at a few hundred microseconds per round. Code that reads or writes a
    /// shared buffer once per token uses `read` / `write`.
    pub fn read(&self, b: &Buf, off: usize, dst: &mut [u8]) {
        assert!(off + dst.len() <= b.len);
        self.sh.sync();
        match &self.sh.drv {
            Drv::Cuda(d) => { d.flush_shadows(); d.d2h(b.dev + off as u64, dst); }
            #[cfg(feature = "emu")]
            _ => unsafe { std::ptr::copy_nonoverlapping(b.host.add(off), dst.as_mut_ptr(), dst.len()) },
        }
    }

    /// Copy `len` bytes from one buffer to another on the device (after all committed work).
    /// `write` for many ranges of one buffer: (offset in the buffer, host address, bytes) each. On a GPU with memory
    /// of its own several threads stage the ranges in page-locked memory (see `CudaDrv::h2d_many`).
    pub fn write_many(&self, b: &Buf, segs: &[(usize, *const u8, usize)]) {
        for s in segs { assert!(s.0 + s.2 <= b.len); }
        self.sh.sync();
        match &self.sh.drv {
            Drv::Cuda(d) => { d.flush_shadows(); let v: Vec<(u64, *const u8, usize)> = segs.iter().map(|s| (b.dev + s.0 as u64, s.1, s.2)).collect(); d.h2d_many(&v); }
            #[cfg(feature = "emu")]
            _ => for s in segs { unsafe { std::ptr::copy_nonoverlapping(s.1, b.host.add(s.0), s.2) } },
        }
    }

    /// `read` without the wait for the queue: for bytes written by a command buffer that the caller has waited for,
    /// while command buffers committed after it (which do not write these bytes) may still run.
    pub fn read_done(&self, b: &Buf, off: usize, dst: &mut [u8]) {
        assert!(off + dst.len() <= b.len);
        match &self.sh.drv {
            Drv::Cuda(d) => { d.flush_shadows(); d.d2h(b.dev + off as u64, dst); }
            #[cfg(feature = "emu")]
            _ => unsafe { std::ptr::copy_nonoverlapping(b.host.add(off), dst.as_mut_ptr(), dst.len()) },
        }
    }

    pub fn copy(&self, src: &Buf, soff: usize, dst: &Buf, doff: usize, len: usize) {
        assert!(soff + len <= src.len && doff + len <= dst.len);
        self.sh.sync();
        match &self.sh.drv {
            Drv::Cuda(d) => { d.flush_shadows(); d.d2d(dst.dev + doff as u64, src.dev + soff as u64, len); }
            #[cfg(feature = "emu")]
            _ => unsafe { std::ptr::copy_nonoverlapping(src.host.add(soff), dst.host.add(doff), len) },
        }
    }

    /// Copy host memory into a buffer.
    pub fn write(&self, b: &Buf, off: usize, src: &[u8]) {
        assert!(off + src.len() <= b.len);
        self.sh.sync();
        match &self.sh.drv {
            Drv::Cuda(d) => { d.flush_shadows(); d.h2d(b.dev + off as u64, src); }
            #[cfg(feature = "emu")]
            _ => unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), b.host.add(off), src.len()) },
        }
    }

    pub fn cmd(&self) -> CmdBuf { Arc::new(CmdInner { sh: self.sh.clone(), st: Mutex::new(CmdState::default()) }) }

    pub fn device_name(&self) -> String {
        match &self.sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(_) => "CPU emulator".to_string(),
            Drv::Cuda(d) => d.name(),
        }
    }
    /// (total, free) bytes of GPU memory
    pub fn device_mem(&self) -> (usize, usize) {
        match &self.sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => d.mem(),
            Drv::Cuda(d) => d.mem(),
        }
    }
    pub fn max_buffer_len(&self) -> usize { self.device_mem().0 }
    pub fn working_set(&self) -> usize { self.device_mem().0 }
    /// CPU and GPU share one memory (Metal on Apple Silicon, and the emulator)
    pub fn unified(&self) -> bool { self.sh.drv.is_emu() }
    /// The same question before any kernel library exists (opens the device).
    pub fn device_unified() -> bool { Self::open().drv.is_emu() }
    /// wait for all committed work
    pub fn sync(&self) { self.sh.sync(); }
    /// Device address of the context words (fault flag and records) that every launch gets.
    pub fn ctx_addr(&self) -> u64 {
        match &self.sh.drv {
            #[cfg(feature = "emu")]
            Drv::Emu(d) => d.ctx_addr(),
            Drv::Cuda(d) => d.ctx_addr(),
        }
    }
    /// Install (or remove) the handler that repairs kernel faults. One handler per device.
    pub fn set_fault_handler(&self, h: Option<FaultHandler>) {
        self.sh.sync();
        self.sh.pending.lock().unwrap().fault = h;
    }
    /// Load the kernels of the main library that an earlier run compiled (from the cache on disk); the others are
    /// compiled when they are first launched. Call it when the device set-up is complete: what the kernels are
    /// compiled with can depend on it (`set_all_resident`).
    pub fn preload_kernels(&self) { for p in self.psos.borrow().values() { p.preload(); } }

    /// The expert pool holds every expert for the whole run (see the driver).
    pub fn set_all_resident(&self) {
        match &self.sh.drv {
            Drv::Cuda(d) => d.set_all_resident(),
            #[cfg(feature = "emu")]
            _ => {}
        }
    }

    /// false on a GPU with memory of its own (CUDA / ROCm): a buffer that the CPU and the GPU both address is managed
    /// memory there, which moves between the two page by page. Large amounts of data go to such a GPU with `write`
    /// (one copy), not through `contents()`.
    pub fn unified_memory(&self) -> bool { !matches!(&self.sh.drv, Drv::Cuda(_)) }

    /// true on a device that runs a threadgroup on one of many processors (NVIDIA, AMD): a kernel that does its work in
    /// a few large threadgroups uses a small part of such a GPU, and the engine spreads that work where it can.
    pub fn spreads_threadgroups(&self) -> bool { matches!(&self.sh.drv, Drv::Cuda(_)) }

    /// Kernels this process has compiled so far (CUDA compiles a kernel at its first launch; a later run reads it from
    /// the cache). A timed section during which this number grows includes compiler time.
    pub fn kernels_compiled(&self) -> u32 {
        match &self.sh.drv {
            Drv::Cuda(d) => d.lazy_counts()[0],
            #[cfg(feature = "emu")]
            _ => 0,
        }
    }

    /// `INK_GPU_PROF=1` (CUDA / ROCm): print the time per kernel since the last mark; an empty label only starts a
    /// new interval. Does nothing without the switch.
    pub fn prof_mark(&self, label: &str) {
        self.sh.sync();
        match &self.sh.drv {
            Drv::Cuda(d) => d.prof_mark(label),
            #[cfg(feature = "emu")]
            _ => {}
        }
    }
    /// (launches, syncs, faults, launches run again after a fault) since the device was opened; zeros on the emulator
    pub fn driver_stats(&self) -> (u64, u64, u64, u64) {
        match &self.sh.drv {
            Drv::Cuda(d) => { let s = d.stats.get(); (s.launches, s.syncs, s.faults, s.replayed) }
            #[cfg(feature = "emu")]
            _ => (0, 0, 0, 0),
        }
    }
}

struct EncState { pso: Option<Pso>, bind: [u64; NBUF], rel: u32, nopack: bool }

pub struct Enc { cb: CmdBuf, st: std::cell::RefCell<EncState> }

impl Enc {
    pub fn new(cb: &CmdBuf) -> Enc { Enc { cb: cb.clone(), st: std::cell::RefCell::new(EncState { pso: None, bind: [0; NBUF], rel: 0, nopack: false }) } }
    #[inline] pub fn pso(&self, p: &Pso) { self.st.borrow_mut().pso = Some(p.clone()); }
    #[inline] pub fn buf(&self, b: &Buf, off: usize, idx: usize) {
        let mut s = self.st.borrow_mut();
        s.bind[idx] = b.dev + off as u64;
        s.rel &= !(1u32 << idx);
    }
    fn push_bytes(&self, p: *const u8, n: usize, idx: usize) {
        let mut cs = self.cb.st.lock().unwrap();
        let off = cs.blob.len() * 8;
        let words = n.div_ceil(8).max(1);
        // 16-byte aligned start (keeps any 16-byte vector member of an argument struct aligned)
        let pad = (cs.blob.len() & 1) as usize;
        let start = cs.blob.len() + pad;
        cs.blob.resize(start + words + ((start + words) & 1), 0);
        unsafe { std::ptr::copy_nonoverlapping(p, (cs.blob.as_mut_ptr() as *mut u8).add(start * 8), n); }
        let _ = off;
        let mut s = self.st.borrow_mut();
        s.bind[idx] = (start * 8) as u64;
        s.rel |= 1u32 << idx;
    }
    #[inline] pub fn bytes<T>(&self, v: &T, idx: usize) { self.push_bytes(v as *const T as *const u8, std::mem::size_of::<T>(), idx); }
    #[inline] pub fn bytes_slice<T>(&self, v: &[T], idx: usize) { self.push_bytes(v.as_ptr() as *const u8, std::mem::size_of_val(v), idx); }
    fn push(&self, grid: Grid, tg: usize) { self.push_ind(grid, tg, IndInfo::default()) }
    fn push_ind(&self, grid: Grid, tg: usize, ind: IndInfo) {
        let mut s = self.st.borrow_mut();
        let f = s.pso.clone().expect("dispatch without a pipeline state");
        assert!(tg >= 1 && tg <= 1024, "threadgroup size {tg}");
        let pack = if f.pack_t == tg as u32 && !s.nopack && matches!(grid, Grid::Fixed(..)) { PACK_THREADS / f.pack_t } else { 1 };
        s.nopack = false;
        self.cb.st.lock().unwrap().launches.push(Launch { f, bind: s.bind, rel: s.rel, grid, tg: tg as u32, pack, ind });
    }
    #[inline] pub fn dispatch(&self, grid: (usize, usize, usize), tg: usize) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 { return; }
        self.push(Grid::Fixed(grid.0 as u32, grid.1 as u32, grid.2 as u32), tg);
    }
    /// grid size read from 3 uint32 at `off` bytes into `b` when the dispatch runs (an earlier kernel wrote them)
    #[inline] pub fn dispatch_indirect(&self, b: &Buf, off: usize, tg: usize) {
        let host = if b.host.is_null() { std::ptr::null() } else { unsafe { b.host.add(off) as *const u32 } };
        self.push_ind(Grid::Indirect(b.dev + off as u64, host), tg, IndInfo { held: false, end: b.dev + b.len as u64 });
    }
    /// An indirect dispatch whose grid was written by the kernel that wrote the grid of the indirect dispatch before
    /// it in this command buffer, and not since (one kernel writes the grids of several dispatches that follow it).
    /// A driver that has to stop and read a grid back (CUDA / ROCm) then reads both at the first dispatch, and this
    /// one costs no wait. The grids must lie within 256 bytes of the first one.
    #[inline] pub fn dispatch_indirect_held(&self, b: &Buf, off: usize, tg: usize) {
        let host = if b.host.is_null() { std::ptr::null() } else { unsafe { b.host.add(off) as *const u32 } };
        self.push_ind(Grid::Indirect(b.dev + off as u64, host), tg, IndInfo { held: true, end: b.dev + b.len as u64 });
    }
    /// The next dispatch uses threadgroup memory or barriers of a kernel that is otherwise packed (see PACKED).
    #[inline] pub fn unpacked(&self) { self.st.borrow_mut().nopack = true; }
    #[inline] pub fn barrier(&self) {}
    pub fn end(self) {}
}
