//! CPU emulator backend (`--features emu`): runs the translated kernels on the host with the GPU
//! execution model (see `rt/ink_emu.cpp`). `build.rs` compiles the kernel libraries listed in
//! `klibs::emu_libs()`; a library is found by the hash of its MSL source.

use super::Bind;
use std::ffi::CString;

extern "C" {
    fn ink_emu_find(lib: u64, name: *const libc::c_char) -> u64;
    fn ink_emu_has_lib(lib: u64) -> libc::c_int;
    fn ink_emu_launch(f: u64, bind: *const Bind, gx: u32, gy: u32, gz: u32, tg: u32);
    fn ink_emu_stat(which: libc::c_int) -> u64;
}

pub struct EmuDrv { ctx: Box<[u32; 4096]> }

impl EmuDrv {
    pub fn new() -> EmuDrv { EmuDrv { ctx: Box::new([0u32; 4096]) } }
    pub fn ctx_addr(&self) -> u64 { self.ctx.as_ptr() as u64 }
    pub fn ctx(&self) -> &[u32; 4096] { &self.ctx }
    /// `INK_EMU_GUARD=1`: every buffer ends at an inaccessible page (within 64 bytes), so a kernel that reads or writes
    /// past the end of a buffer stops the process here. A GPU with managed memory rejects such an access too; plain
    /// host memory hides it.
    fn guard() -> bool {
        static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *G.get_or_init(|| std::env::var("INK_EMU_GUARD").is_ok())
    }
    pub fn alloc(&self, len: usize) -> (u64, *mut u8) {
        const PG: usize = 4096;
        if Self::guard() {
            let body = len.div_ceil(PG) * PG;
            let p = unsafe { libc::mmap(std::ptr::null_mut(), body + PG, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
            assert!(p != libc::MAP_FAILED, "emulator: cannot allocate {len} bytes");
            unsafe { libc::mprotect((p as *mut u8).add(body) as *mut libc::c_void, PG, libc::PROT_NONE); }
            // the buffer ends at the guard page, with its start on a 64-byte boundary
            let start = unsafe { (p as *mut u8).add((body - len) & !63) };
            return (start as u64, start);
        }
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        assert!(p != libc::MAP_FAILED, "emulator: cannot allocate {len} bytes");
        (p as u64, p as *mut u8)
    }
    pub fn free(&self, host: *mut u8, len: usize) {
        const PG: usize = 4096;
        if Self::guard() {
            let body = len.div_ceil(PG) * PG;
            let base = (host as usize) & !(PG - 1);
            // the mapping starts at the page of `host` (the start offset is below one page)
            unsafe { libc::munmap(base as *mut libc::c_void, body - ((host as usize) - base) / PG * PG + PG); }
            return;
        }
        unsafe { libc::munmap(host as *mut libc::c_void, len); }
    }
    pub fn load(&self, msl: &str) -> u64 {
        let lib = crate::msl2c::fnv1a(msl);
        if unsafe { ink_emu_has_lib(lib) } == 0 {
            panic!("kernel library {lib:016x} was not built for the CPU emulator. \
                    The emulator runs only the libraries in klibs::emu_libs() (compiled by build.rs).");
        }
        lib
    }
    pub fn find(&self, lib: u64, name: &str) -> Option<u64> {
        let c = CString::new(name).unwrap();
        let f = unsafe { ink_emu_find(lib, c.as_ptr()) };
        if f == 0 { None } else { Some(f) }
    }
    pub fn launch(&self, f: u64, b: &Bind, grid: (u32, u32, u32), tg: u32) {
        unsafe { ink_emu_launch(f, b as *const Bind, grid.0, grid.1, grid.2, tg); }
    }
    /// Fault records, if the last kernel reported a fault; clears the fault state.
    pub fn take_fault(&self) -> Option<Vec<u32>> {
        let p = self.ctx.as_ptr() as *mut u32;
        unsafe {
            if std::ptr::read_volatile(p) == 0 { return None; }
            let n = (std::ptr::read_volatile(p.add(1)) as usize).min(4000);
            let recs = (0..n).map(|i| std::ptr::read_volatile(p.add(4 + i))).collect();
            std::ptr::write_volatile(p, 0);
            std::ptr::write_volatile(p.add(1), 0);
            Some(recs)
        }
    }
    pub fn mem(&self) -> (usize, usize) {
        let mut si: libc::sysinfo = unsafe { std::mem::zeroed() };
        unsafe { libc::sysinfo(&mut si); }
        ((si.totalram as usize) * si.mem_unit as usize, (si.freeram as usize + si.bufferram as usize) * si.mem_unit as usize)
    }
}

/// (blocks run, fiber switches, shuffles with lanes that did not take part, reads from such a lane)
pub fn stats() -> (u64, u64, u64, u64) { unsafe { (ink_emu_stat(0), ink_emu_stat(1), ink_emu_stat(2), ink_emu_stat(3)) } }

impl super::RawMem for EmuDrv {
    fn write(&self, dev: u64, src: &[u8]) { unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dev as *mut u8, src.len()); } }
    fn read(&self, dev: u64, dst: &mut [u8]) { unsafe { std::ptr::copy_nonoverlapping(dev as *const u8, dst.as_mut_ptr(), dst.len()); } }
}
