//! Thin, zero-overhead-ish wrapper around objc2-metal for compute work.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
pub use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

pub struct Gpu {
    pub dev: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub accumulator_width: usize,
    pub metal4: bool,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    psos: std::cell::RefCell<HashMap<String, Pso>>,
}

impl Gpu {
    pub fn new(src: &str, kernels: &[&str]) -> Gpu {
        let dev = MTLCreateSystemDefaultDevice().expect("no Metal device");
        let queue = dev.newCommandQueue().expect("queue");
        // Apple10 (M5) lays out 4 contiguous rows/lane in cooperative tensors; Apple7/8/9 (M1-M4) lay out 2.
        let accumulator_width = if dev.supportsFamily(MTLGPUFamily::Apple10) { 4 } else { 2 };
        let src = format!("#define INK_ACC_WIDTH {accumulator_width}\n{src}");
        let force_m3 = std::env::var("INK_METAL3").is_ok();
        let try_m4 = !force_m3 && dev.supportsFamily(MTLGPUFamily::Metal4);
        let compile = |ver: MTLLanguageVersion| {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(MTLMathMode::Fast);
            opts.setLanguageVersion(ver);
            dev.newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
        };
        // Prefer Metal 4.0 (macOS 26+); fall back cleanly to race-free Metal 3.2 (macOS 15 Sequoia)
        // which retains both MTLMathMode::Fast and device-scope atomic fences in last_tg().
        let (metal4, lib) = if try_m4 {
            match compile(MTLLanguageVersion::Version4_0) {
                Ok(l) => (true, l),
                Err(_) => (
                    false,
                    compile(MTLLanguageVersion::Version3_2)
                        .unwrap_or_else(|e| panic!("Metal 3.2 fallback compile failed:\n{}", e.localizedDescription())),
                ),
            }
        } else {
            (
                false,
                compile(MTLLanguageVersion::Version3_2)
                    .unwrap_or_else(|e| panic!("Metal 3.2 compile failed:\n{}", e.localizedDescription())),
            )
        };
        let g = Gpu { dev, queue, accumulator_width, metal4, lib, psos: Default::default() };
        for k in kernels {
            if metal4 || g.lib.newFunctionWithName(&NSString::from_str(k)).is_some() {
                g.pso(k);
            }
        }
        g
    }

    /// Compile an auxiliary Metal library on this device and return pre-built pipeline states.
    pub fn compile_lib(&self, src: &str, kernels: &[&str]) -> HashMap<String, Pso> {
        let src = format!("#define INK_ACC_WIDTH {}\n{src}", self.accumulator_width);
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Fast);
        opts.setLanguageVersion(if self.metal4 { MTLLanguageVersion::Version4_0 } else { MTLLanguageVersion::Version3_2 });
        let lib = self.dev
            .newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
            .unwrap_or_else(|e| panic!("Metal aux compile failed:\n{}", e.localizedDescription()));
        let mut out = HashMap::new();
        for &name in kernels {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).unwrap_or_else(|| panic!("aux kernel {name} missing"));
            let p = self.dev.newComputePipelineStateWithFunction_error(&f).unwrap_or_else(|e| panic!("aux pso {name}: {}", e.localizedDescription()));
            out.insert(name.to_string(), p);
        }
        out
    }

    /// pipeline state by kernel name (compiled on first use; production kernels are pre-built at load)
    pub fn pso(&self, name: &str) -> Pso {
        if let Some(p) = self.psos.borrow().get(name) { return p.clone(); }
        let f = self.lib.newFunctionWithName(&NSString::from_str(name)).unwrap_or_else(|| panic!("kernel {name} missing"));
        let p = self.dev.newComputePipelineStateWithFunction_error(&f).unwrap_or_else(|e| panic!("pso {name}: {}", e.localizedDescription()));
        self.psos.borrow_mut().insert(name.to_string(), p.clone());
        p
    }

    pub fn buffer(&self, len: usize) -> Buf {
        self.dev.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared).expect("alloc buffer")
    }

    pub fn buffer_with(&self, data: &[u8]) -> Buf {
        let b = self.buffer(data.len());
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.contents().as_ptr() as *mut u8, data.len()); }
        b
    }

    /// Wrap existing page-aligned memory (e.g. an mmapped model file) without copying.
    pub fn buffer_nocopy(&self, ptr: *mut u8, len: usize) -> Buf {
        unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new(ptr as *mut c_void).unwrap(), len, MTLResourceOptions::StorageModeShared, None)
                .expect("no-copy buffer (needs page-aligned ptr/len)")
        }
    }

    pub fn cmd(&self) -> CmdBuf { self.queue.commandBufferWithUnretainedReferences().expect("cmdbuf") }

    // ---- portable device API (the same methods exist on the CUDA / ROCm backend, see gpu/mod.rs)

    /// Buffer in GPU memory. Apple Silicon has one memory, so this is `buffer`.
    pub fn buffer_dev(&self, len: usize) -> Buf { self.buffer(len) }
    /// Copy from a buffer to host memory.
    pub fn read(&self, b: &Buf, off: usize, dst: &mut [u8]) {
        assert!(off + dst.len() <= b.length());
        unsafe { std::ptr::copy_nonoverlapping((b.contents().as_ptr() as *const u8).add(off), dst.as_mut_ptr(), dst.len()); }
    }
    /// (the CUDA / ROCm backend has a form of `read` that does not wait for command buffers committed later)
    pub fn read_done(&self, b: &Buf, off: usize, dst: &mut [u8]) { self.read(b, off, dst) }
    /// Copy host memory into a buffer.
    pub fn write(&self, b: &Buf, off: usize, src: &[u8]) {
        assert!(off + src.len() <= b.length());
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (b.contents().as_ptr() as *mut u8).add(off), src.len()); }
    }
    pub fn device_name(&self) -> String { self.dev.name().to_string() }
    /// (total, free) bytes the GPU can use
    pub fn device_mem(&self) -> (usize, usize) {
        let t = self.dev.recommendedMaxWorkingSetSize() as usize;
        (t, t.saturating_sub(self.dev.currentAllocatedSize() as usize))
    }
    pub fn max_buffer_len(&self) -> usize { self.dev.maxBufferLength() as usize }
    pub fn working_set(&self) -> usize { self.dev.recommendedMaxWorkingSetSize() as usize }
    /// CPU and GPU share one memory
    pub fn unified(&self) -> bool { true }
    /// The same question before any kernel library exists.
    pub fn device_unified() -> bool { true }
    pub fn has_kernel(&self, name: &str) -> bool { self.lib.newFunctionWithName(&NSString::from_str(name)).is_some() }
    /// wait for all committed work (Metal: callers wait on their command buffers)
    pub fn sync(&self) {}
    /// (the CUDA driver compiles kernels at their first launch and can load the ones it has from a cache)
    pub fn preload_kernels(&self) {}
    /// (the CUDA driver's expert pool; Apple GPUs address the whole model file)
    pub fn set_all_resident(&self) {}
    /// copy between buffers (the CUDA / ROCm backend copies on the device)
    pub fn copy(&self, src: &Buf, soff: usize, dst: &Buf, doff: usize, len: usize) {
        assert!(soff + len <= src.length() && doff + len <= dst.length());
        unsafe { std::ptr::copy_nonoverlapping((src.contents().as_ptr() as *const u8).add(soff), (dst.contents().as_ptr() as *mut u8).add(doff), len); }
    }
    /// Apple GPUs share memory with the CPU
    pub fn unified_memory(&self) -> bool { true }
    /// (see the CUDA / ROCm driver: there a threadgroup runs on one of many processors)
    pub fn spreads_threadgroups(&self) -> bool { false }
    /// kernels compiled at their first launch (the CUDA driver does that); none on Metal
    pub fn kernels_compiled(&self) -> u32 { 0 }
    /// per-kernel timing of the CUDA / ROCm driver; nothing to do on Metal (use Instruments)
    pub fn prof_mark(&self, _label: &str) {}
}

/// true if the command buffer ran to completion without an error (call after `waitUntilCompleted`)
pub fn cmd_completed(cb: &CmdBuf) -> bool { cb.status() == MTLCommandBufferStatus::Completed }

/// A copy from a buffer to host memory (Apple GPUs share memory with the CPU; the CUDA / ROCm backend copies through
/// the driver)
pub fn buf_read(b: &Buf, off: usize, dst: &mut [u8]) {
    assert!(off + dst.len() <= b.length());
    unsafe { std::ptr::copy_nonoverlapping((b.contents().as_ptr() as *const u8).add(off), dst.as_mut_ptr(), dst.len()); }
}

pub struct Enc {
    pub e: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl Enc {
    pub fn new(cb: &CmdBuf) -> Enc {
        Enc { e: cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).expect("encoder") }
    }
    #[inline] pub fn pso(&self, p: &Pso) { self.e.setComputePipelineState(p); }
    #[inline] pub fn buf(&self, b: &Buf, off: usize, idx: usize) { unsafe { self.e.setBuffer_offset_atIndex(Some(b), off, idx); } }
    #[inline] pub fn bytes<T>(&self, v: &T, idx: usize) {
        unsafe { self.e.setBytes_length_atIndex(NonNull::new(v as *const T as *mut c_void).unwrap(), std::mem::size_of::<T>(), idx); }
    }
    #[inline] pub fn bytes_slice<T>(&self, v: &[T], idx: usize) {
        unsafe { self.e.setBytes_length_atIndex(NonNull::new(v.as_ptr() as *mut c_void).unwrap(), std::mem::size_of_val(v), idx); }
    }
    #[inline] pub fn dispatch(&self, grid: (usize, usize, usize), tg: usize) {
        self.e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid.0, height: grid.1, depth: grid.2 }, MTLSize { width: tg, height: 1, depth: 1 });
    }
    /// grid size read on the GPU from 3 uint32 at `off` bytes into `b` (written by an earlier kernel of the same encoder)
    #[inline] pub fn dispatch_indirect(&self, b: &Buf, off: usize, tg: usize) {
        unsafe { self.e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(b, off, MTLSize { width: tg, height: 1, depth: 1 }); }
    }
    /// (the CUDA / ROCm driver reads the grids of consecutive indirect dispatches in one go; plain indirect dispatch on Metal)
    #[inline] pub fn dispatch_indirect_held(&self, b: &Buf, off: usize, tg: usize) { self.dispatch_indirect(b, off, tg) }
    /// (the CUDA / ROCm driver packs the threadgroups of some kernels into larger blocks; nothing to do on Metal)
    #[inline] pub fn unpacked(&self) {}
    #[inline] pub fn barrier(&self) { self.e.memoryBarrierWithScope(MTLBarrierScope::Buffers); }
    pub fn end(self) { self.e.endEncoding(); }
}
