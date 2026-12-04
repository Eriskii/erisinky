//! NVIDIA CUDA and AMD ROCm (HIP) driver. Both vendors expose the same model with the same call
//! shapes (the HIP API is a port of the CUDA driver API), so one driver serves both. The vendor
//! libraries are loaded at run time with `dlopen`: one binary runs on either GPU, and the build
//! needs no SDK.
//!
//!   CUDA: libcuda.so.1 (driver) + libnvrtc.so (run-time compiler, part of the CUDA toolkit and
//!         of the `nvidia-cuda-nvrtc-cu12` wheel)
//!   HIP:  libamdhip64.so (runtime; hiprtc is inside it, or in libhiprtc.so on ROCm 6)
//!
//! Kernel libraries are compiled once and cached on disk (`~/.cache/inkling/kernels/`).

use super::{BufKind, FaultHandler, Launch, RawMem, NBUF};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Vendor { Cuda, Hip }

struct Lib { h: *mut c_void, name: String }

impl Lib {
    fn open(names: &[String]) -> Result<Lib, String> {
        let mut errs = Vec::new();
        for n in names {
            let c = CString::new(n.as_str()).unwrap();
            let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if !h.is_null() { return Ok(Lib { h, name: n.clone() }); }
            let e = unsafe { libc::dlerror() };
            if !e.is_null() { errs.push(unsafe { CStr::from_ptr(e) }.to_string_lossy().to_string()); }
        }
        Err(format!("cannot load any of {:?} ({})", names, errs.first().cloned().unwrap_or_default()))
    }
    fn sym(&self, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).unwrap();
        let p = unsafe { libc::dlsym(self.h, c.as_ptr()) };
        if p.is_null() { Err(format!("{}: symbol {name} not found", self.name)) } else { Ok(p) }
    }
    fn sym_any(&self, names: &[&str]) -> Result<*mut c_void, String> {
        let mut last = String::new();
        for n in names { match self.sym(n) { Ok(p) => return Ok(p), Err(e) => last = e } }
        Err(last)
    }
}

type FnInit = unsafe extern "C" fn(c_uint) -> c_int;
type FnDevGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type FnDevName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type FnCtxCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int;
type FnSetDevice = unsafe extern "C" fn(c_int) -> c_int;
type FnMemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type FnModLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
type FnModGetFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
type FnAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type FnAllocManaged = unsafe extern "C" fn(*mut u64, usize, c_uint) -> c_int;
type FnFree = unsafe extern "C" fn(u64) -> c_int;
type FnMemset8 = unsafe extern "C" fn(u64, u8, usize) -> c_int;
type FnHipMemset = unsafe extern "C" fn(u64, c_int, usize) -> c_int;
type FnD2H = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type FnD2D = unsafe extern "C" fn(u64, u64, usize) -> c_int;
type FnH2DAsync = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int;
type FnHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type FnHostFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCtxSync = unsafe extern "C" fn() -> c_int;
type FnStreamCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type FnStreamSync = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnEventCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type FnEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnEventSync = unsafe extern "C" fn(*mut c_void) -> c_int;
/// CUDA graphs: the launches of a command buffer recorded once and sent again with one call (see `submit_graph`)
struct GraphApi {
    begin: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,                    // cuStreamBeginCapture_v2(stream, mode)
    end: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,          // cuStreamEndCapture(stream, &graph)
    inst: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> c_int,    // cuGraphInstantiateWithFlags(&exec, graph, flags)
    launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,            // cuGraphLaunch(exec, stream)
    destroy: unsafe extern "C" fn(*mut c_void) -> c_int,                        // cuGraphDestroy(graph)
    exec_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,                   // cuGraphExecDestroy(exec)
    roots: unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> c_int,      // cuGraphGetRootNodes(graph, nodes, &n)
    dependents: unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> c_int, // cuGraphNodeGetDependentNodes(node, nodes, &n)
    node_type: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int,                    // cuGraphNodeGetType(node, &type); 0 = kernel
    set_params: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void) -> c_int, // cuGraphExecKernelNodeSetParams / hipGraphExecKernelNodeSetParams
}
/// CUDA_KERNEL_NODE_PARAMS (the first version of the struct, which the symbol without a version suffix takes)
#[repr(C)]
struct KernelNodeParams { func: *mut c_void, grid: [c_uint; 3], block: [c_uint; 3], shared: c_uint, params: *mut *mut c_void, extra: *mut *mut c_void }
/// hipKernelNodeParams (HIP has a different field order from CUDA_KERNEL_NODE_PARAMS)
#[repr(C)]
struct HipKernelNodeParams { block: [c_uint; 3], extra: *mut *mut c_void, func: *mut c_void, grid: [c_uint; 3], params: *mut *mut c_void, shared: c_uint }
/// What a kernel node of a recorded graph was last given: its bind block, then (blocks in x, y) and (z, threads per block)
type NodeParams = [u64; NBUF + 7];
/// A recorded command buffer: its launches as a graph, its kernel nodes in launch order with their parameters, and
/// the place of its setBytes data (device address, host copy)
struct GraphEnt { sig: u64, graph: *mut c_void, exec: *mut c_void, nodes: Vec<*mut c_void>, cache: Vec<NodeParams>, dev: u64, host: *mut u8, pinned: bool, bytes: usize, last_mark: u64, tick: u64 }
type FnLaunch = unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> c_int;
type FnRtcCreate = unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
type FnRtcCompile = unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type FnRtcSize = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type FnRtcGet = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type FnRtcDestroy = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnHipMemAdvise = unsafe extern "C" fn(u64, usize, c_int, c_int) -> c_int;
type FnHipMemPrefetch = unsafe extern "C" fn(u64, usize, c_int, *mut c_void) -> c_int;

struct Api {
    mem_info: FnMemInfo,
    mod_load: FnModLoad,
    mod_get_fn: FnModGetFn,
    alloc: FnAlloc,
    alloc_managed: FnAllocManaged,
    free: FnFree,
    memset8: Option<FnMemset8>,
    hip_memset: Option<FnHipMemset>,
    hip_mem_advise: Option<FnHipMemAdvise>,
    hip_mem_prefetch: Option<FnHipMemPrefetch>,
    /// copy in the order of the stream (a plain host-to-device copy is not ordered with a non-blocking stream)
    h2d_async: FnH2DAsync,
    host_alloc: FnHostAlloc,
    host_free: FnHostFree,
    ctx_sync: FnCtxSync,
    d2h: FnD2H,
    d2d: FnD2D,
    stream_sync: FnStreamSync,
    /// events (create, record in a stream, wait): the end of one command buffer's launches can be waited for
    /// without waiting for what was queued after it. None: every wait is for the whole stream.
    events: Option<(FnEventCreate, FnEventRecord, FnEventSync)>,
    graph: Option<GraphApi>,
    launch: FnLaunch,
    rtc_create: FnRtcCreate,
    rtc_compile: FnRtcCompile,
    rtc_log_size: FnRtcSize,
    rtc_log: FnRtcGet,
    rtc_code_size: FnRtcSize,
    rtc_code: FnRtcGet,
    rtc_destroy: FnRtcDestroy,
}

struct LogEntry { f: u64, bind: u64, grid: (u32, u32, u32), tg: u32 }

pub struct CudaDrv {
    pub vendor: Vendor,
    api: Api,
    ordinal: c_int,
    name: String,
    stream: *mut c_void,
    /// compiled libraries: id -> module handle
    mods: RefCell<HashMap<u64, *mut c_void>>,
    /// Kernels are compiled one at a time, when they are first used (CUDA; INK_KERNEL_WHOLE=1 compiles a library as one
    /// unit, as HIP does). id -> the source of a library up to the entry of a kernel, and the cache key of that source.
    lazy: bool,
    lazy_libs: RefCell<HashMap<u64, (String, u64)>>,
    /// (library, kernel name, threads per threadgroup of the packed form or 0) -> handle (None: the library has no such kernel)
    lazy_fns: RefCell<HashMap<(u64, String, u32), Option<u64>>>,
    /// [kernels compiled in this process, kernels read from the cache]
    lazy_stat: Cell<[u32; 2]>,
    probe_fn: Cell<Option<u64>>,
    /// every expert is on the device and stays there (set by the expert pool after its preload): kernels compiled from
    /// now on have no residency checks (INK_XALL in the runtime header)
    xall: Cell<bool>,
    /// kernel handle -> name (for error messages)
    names: RefCell<HashMap<u64, String>>,
    /// INK_GPU_DEBUG=1: wait after every launch and name a kernel that fails
    debug: bool,
    /// INK_GPU_PROF=1: wait after every launch and add up the time per kernel: handle -> (launches, seconds, threads)
    /// compute capability of the device (CUDA; (0, 0) if unknown)
    pub cc: (u32, u32),
    prof: bool,
    /// (kernel, threads of the launch when INK_GPU_PROF=2, else 0) -> (launches, seconds, threads)
    prof_tab: RefCell<HashMap<(u64, u64), (u64, f64, u64)>>,
    prof_split: bool,
    prof_t0: Cell<Option<std::time::Instant>>,
    /// INK_GPU_HOST=1: where the host thread spends its time. [launch calls, waits for the queue, staging copies, read-backs] in ns,
    /// then the launch count and the wait count at the last mark
    host: bool,
    host_ns: Cell<[u64; 6]>,
    host_cc: Cell<u64>,
    host_mw: Cell<u64>,
    /// INK_KSKIP / INK_KNOP (see `kswitch`): (kernel name, threads of the launch or 0 for any, 1 skip / 2 empty kernel)
    ksw: Vec<(String, u64, u8)>,
    nop_fn: Cell<u64>,
    /// debug mode: live allocations (address -> (bytes, CPU-visible)), allocations the probe kernel has read, the
    /// description of the launch that runs now
    allocs: RefCell<std::collections::BTreeMap<u64, (usize, bool)>>,
    probed: RefCell<std::collections::HashSet<u64>>,
    dbg_note: RefCell<String>,
    probe_out: Cell<u64>,
    /// staging ring in device memory: (address, size, used since the last sync)
    ring: Cell<(u64, usize, usize)>,
    /// host copy of the ring: (address, page-locked). The stream copies a staged region from here to the device.
    ring_host: Cell<(*mut u8, bool)>,
    /// context words (fault flag and fault records), device memory
    ctx: u64,
    /// launches since the last sync, in order (for a replay after a fault)
    log: RefCell<Vec<LogEntry>>,
    /// Marks: an event is recorded in the stream after the launches of each command buffer, in a ring of `marks.len()`
    /// events. `mark_seq`: number of the last mark recorded (the mark of a command buffer is its number, from 1).
    marks: Vec<*mut c_void>,
    mark_seq: Cell<u64>,
    /// the largest mark known to be complete
    done_mark: Cell<u64>,
    /// command buffers that repeat are sent as CUDA graphs (see `submit_graph`; INK_GRAPH=0: never)
    graph_on: bool,
    graphs: RefCell<Vec<GraphEnt>>,
    /// signature -> times seen while no graph existed for it
    graph_seen: RefCell<HashMap<u64, u32>>,
    graph_tick: Cell<u64>,
    /// one CPU+GPU addressable allocation style: true = managed (unified) memory works on this device
    managed: bool,
    shadows: std::sync::Mutex<HashMap<u64, (*mut u8, usize, bool)>>,
    pub(crate) stats: Cell<DrvStats>,
    _libs: Vec<Lib>,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct DrvStats { pub launches: u64, pub syncs: u64, pub faults: u64, pub replayed: u64, pub staged_bytes: u64, pub mark_waits: u64,
                      /// CUDA graphs: graphs sent, kernels in them, graphs recorded
                      pub graph_launches: u64, pub graph_nodes: u64, pub graph_captures: u64,
                      /// nodes of recorded graphs that got new parameters
                      pub graph_updates: u64 }

pub const CTX_WORDS: usize = 4096;
const RING_BYTES: usize = 64 << 20;
/// events in the ring of marks (see `CudaDrv::marks`)
const MARKS: usize = 8;
/// CUDA graphs: the shortest command buffer worth a graph, and the number of graphs kept
const GRAPH_MIN: usize = 32;
const GRAPH_MAX: usize = 24;

fn check(vendor: Vendor, what: &str, rc: c_int) {
    if rc != 0 { panic!("{} {what} failed with error {rc}{}", if vendor == Vendor::Cuda { "CUDA" } else { "HIP" }, hint(vendor, rc)); }
}
fn hint(vendor: Vendor, rc: c_int) -> &'static str {
    match (vendor, rc) {
        (_, 2) => " (out of GPU memory: lower --vram or -c)",
        (Vendor::Cuda, 700) | (Vendor::Hip, 700) => " (a kernel read or wrote an illegal address)",
        _ => "",
    }
}

fn nvrtc_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("INK_NVRTC") { v.push(p); }
    for n in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so.11.1", "libnvrtc.so.11.0", "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"] { v.push(n.to_string()); }
    let mut dirs: Vec<String> = Vec::new();
    for k in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] { if let Ok(p) = std::env::var(k) { dirs.push(format!("{p}/lib64")); dirs.push(format!("{p}/lib")); } }
    dirs.push("/usr/local/cuda/lib64".into());
    dirs.push("/opt/cuda/lib64".into());
    dirs.push("/usr/lib/x86_64-linux-gnu".into());
    // pip wheels: <site-packages>/nvidia/cuda_nvrtc/lib
    for root in ["/usr/local/lib", "/usr/lib", &format!("{}/.local/lib", std::env::var("HOME").unwrap_or_default())] {
        if let Ok(rd) = std::fs::read_dir(root) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with("python3") {
                    for sp in ["site-packages", "dist-packages"] { dirs.push(format!("{root}/{n}/{sp}/nvidia/cuda_nvrtc/lib")); }
                }
            }
        }
    }
    for d in dirs {
        if let Ok(rd) = std::fs::read_dir(&d) {
            let mut names: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().to_string())
                .filter(|n| n.starts_with("libnvrtc.so") && !n.contains("builtins")).collect();
            names.sort();
            for n in names.into_iter().rev() { v.push(format!("{d}/{n}")); }
        }
    }
    v
}

fn hip_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("INK_HIP") { v.push(p); }
    for n in ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5", "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] { v.push(n.to_string()); }
    let mut dirs: Vec<String> = Vec::new();
    for k in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] { if let Ok(p) = std::env::var(k) { dirs.push(format!("{p}/lib")); } }
    dirs.push("/opt/rocm/lib".into());
    if let Ok(rd) = std::fs::read_dir("/opt") {
        for e in rd.flatten() { let n = e.file_name().to_string_lossy().to_string(); if n.starts_with("rocm-") { dirs.push(format!("/opt/{n}/lib")); } }
    }
    for d in dirs { for n in ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5"] { v.push(format!("{d}/{n}")); } }
    v
}

macro_rules! sym {
    ($lib:expr, $ty:ty, $($name:expr),+) => { unsafe { std::mem::transmute::<*mut c_void, $ty>($lib.sym_any(&[$($name),+])?) } };
}

impl CudaDrv {
    /// `want`: "cuda", "hip" / "rocm", or "" (try CUDA, then HIP)
    pub fn open(want: &str) -> Result<CudaDrv, String> {
        match want {
            "cuda" | "nvidia" => Self::open_cuda(),
            "hip" | "rocm" | "amd" => Self::open_hip(),
            "" => Self::open_cuda().or_else(|e1| Self::open_hip().map_err(|e2| format!("CUDA: {e1}; HIP: {e2}"))),
            other => Err(format!("unknown INK_BACKEND `{other}` (cuda, hip, emu)")),
        }
    }

    fn open_cuda() -> Result<CudaDrv, String> {
        let mut names = vec!["libcuda.so.1".to_string(), "libcuda.so".to_string(), "nvcuda.dll".to_string()];
        if let Ok(p) = std::env::var("INK_CUDA") { names.insert(0, p); }
        let cu = Lib::open(&names)?;
        let rtc = Lib::open(&nvrtc_candidates()).map_err(|e| format!("{e}. NVRTC comes with the CUDA toolkit; `pip install nvidia-cuda-nvrtc-cu12` also provides it (or set INK_NVRTC=/path/to/libnvrtc.so)"))?;
        let init: FnInit = sym!(cu, FnInit, "cuInit");
        let dev_get: FnDevGet = sym!(cu, FnDevGet, "cuDeviceGet");
        let dev_name: FnDevName = sym!(cu, FnDevName, "cuDeviceGetName");
        let ctx_create: FnCtxCreate = sym!(cu, FnCtxCreate, "cuCtxCreate_v2");
        let stream_create: FnStreamCreate = sym!(cu, FnStreamCreate, "cuStreamCreate");
        let api = Api {
            mem_info: sym!(cu, FnMemInfo, "cuMemGetInfo_v2"),
            mod_load: sym!(cu, FnModLoad, "cuModuleLoadData"),
            mod_get_fn: sym!(cu, FnModGetFn, "cuModuleGetFunction"),
            alloc: sym!(cu, FnAlloc, "cuMemAlloc_v2"),
            alloc_managed: sym!(cu, FnAllocManaged, "cuMemAllocManaged"),
            free: sym!(cu, FnFree, "cuMemFree_v2"),
            memset8: Some(sym!(cu, FnMemset8, "cuMemsetD8_v2")),
            hip_memset: None,
            hip_mem_advise: None,
            hip_mem_prefetch: None,
            h2d_async: sym!(cu, FnH2DAsync, "cuMemcpyHtoDAsync_v2"),
            host_alloc: sym!(cu, FnHostAlloc, "cuMemHostAlloc"),
            host_free: sym!(cu, FnHostFree, "cuMemFreeHost"),
            ctx_sync: sym!(cu, FnCtxSync, "cuCtxSynchronize"),
            d2h: sym!(cu, FnD2H, "cuMemcpyDtoH_v2"),
            d2d: sym!(cu, FnD2D, "cuMemcpyDtoD_v2"),
            stream_sync: sym!(cu, FnStreamSync, "cuStreamSynchronize"),
            events: match (cu.sym("cuEventCreate"), cu.sym("cuEventRecord"), cu.sym("cuEventSynchronize")) {
                (Ok(c), Ok(r), Ok(w)) if std::env::var("INK_NO_MARKS").is_err() => unsafe { Some((std::mem::transmute(c), std::mem::transmute(r), std::mem::transmute(w))) },
                _ => None,
            },
            graph: (|| -> Result<GraphApi, String> { unsafe { Ok(GraphApi {
                begin: std::mem::transmute(cu.sym("cuStreamBeginCapture_v2")?), end: std::mem::transmute(cu.sym("cuStreamEndCapture")?),
                inst: std::mem::transmute(cu.sym("cuGraphInstantiateWithFlags")?), launch: std::mem::transmute(cu.sym("cuGraphLaunch")?),
                destroy: std::mem::transmute(cu.sym("cuGraphDestroy")?), exec_destroy: std::mem::transmute(cu.sym("cuGraphExecDestroy")?),
                roots: std::mem::transmute(cu.sym("cuGraphGetRootNodes")?), dependents: std::mem::transmute(cu.sym("cuGraphNodeGetDependentNodes")?),
                node_type: std::mem::transmute(cu.sym("cuGraphNodeGetType")?), set_params: std::mem::transmute(cu.sym("cuGraphExecKernelNodeSetParams")?),
            }) } })().ok(),
            launch: sym!(cu, FnLaunch, "cuLaunchKernel"),
            rtc_create: sym!(rtc, FnRtcCreate, "nvrtcCreateProgram"),
            rtc_compile: sym!(rtc, FnRtcCompile, "nvrtcCompileProgram"),
            rtc_log_size: sym!(rtc, FnRtcSize, "nvrtcGetProgramLogSize"),
            rtc_log: sym!(rtc, FnRtcGet, "nvrtcGetProgramLog"),
            rtc_code_size: sym!(rtc, FnRtcSize, "nvrtcGetPTXSize"),
            rtc_code: sym!(rtc, FnRtcGet, "nvrtcGetPTX"),
            rtc_destroy: sym!(rtc, FnRtcDestroy, "nvrtcDestroyProgram"),
        };
        let v = Vendor::Cuda;
        let ordinal: c_int = std::env::var("INK_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let rc = unsafe { init(0) };
        if rc != 0 { return Err(format!("cuInit failed with error {rc} (no NVIDIA GPU or driver)")); }
        let mut dev: c_int = 0;
        let rc = unsafe { dev_get(&mut dev, ordinal) };
        if rc != 0 { return Err(format!("cuDeviceGet({ordinal}) failed with error {rc}")); }
        let mut nb = [0 as c_char; 256];
        unsafe { dev_name(nb.as_mut_ptr(), 255, dev); }
        let name = unsafe { CStr::from_ptr(nb.as_ptr()) }.to_string_lossy().to_string();
        let mut ctx: *mut c_void = std::ptr::null_mut();
        check(v, "cuCtxCreate", unsafe { ctx_create(&mut ctx, 0, dev) });
        let mut stream: *mut c_void = std::ptr::null_mut();
        check(v, "cuStreamCreate", unsafe { stream_create(&mut stream, 1) });      // 1 = non-blocking
        // compute capability (8.0 = Ampere and newer: the tensor-core instruction the runtime header uses needs it)
        let mut cc = (0 as c_int, 0 as c_int);
        if let Ok(p) = cu.sym("cuDeviceComputeCapability") {
            let f: unsafe extern "C" fn(*mut c_int, *mut c_int, c_int) -> c_int = unsafe { std::mem::transmute(p) };
            unsafe { f(&mut cc.0, &mut cc.1, dev); }
        }
        let mut d = Self::finish(v, api, ordinal, true, name, stream, vec![cu, rtc])?;
        d.cc = (cc.0 as u32, cc.1 as u32);
        Ok(d)
    }

    fn open_hip() -> Result<CudaDrv, String> {
        let hip = Lib::open(&hip_candidates())?;
        // hiprtc: inside libamdhip64 (ROCm 5), or its own library (ROCm 6+)
        let rtc = if hip.sym("hiprtcCreateProgram").is_ok() { None } else {
            let mut names = vec!["libhiprtc.so".to_string(), "libhiprtc.so.7".to_string(), "libhiprtc.so.6".to_string(), "hiprtc.dll".to_string()];
            if let Some(dir) = std::path::Path::new(&hip.name).parent().filter(|d| !d.as_os_str().is_empty()) {
                for n in ["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"] { names.push(format!("{}/{n}", dir.display())); }
            }
            Some(Lib::open(&names)?)
        };
        let r = rtc.as_ref().unwrap_or(&hip);
        let init: FnInit = sym!(hip, FnInit, "hipInit");
        let set_device: FnSetDevice = sym!(hip, FnSetDevice, "hipSetDevice");
        let dev_get: FnDevGet = sym!(hip, FnDevGet, "hipDeviceGet");
        let dev_name: FnDevName = sym!(hip, FnDevName, "hipDeviceGetName");
        let stream_create: FnStreamCreate = sym!(hip, FnStreamCreate, "hipStreamCreateWithFlags");
        let api = Api {
            mem_info: sym!(hip, FnMemInfo, "hipMemGetInfo"),
            mod_load: sym!(hip, FnModLoad, "hipModuleLoadData"),
            mod_get_fn: sym!(hip, FnModGetFn, "hipModuleGetFunction"),
            alloc: sym!(hip, FnAlloc, "hipMalloc"),
            alloc_managed: sym!(hip, FnAllocManaged, "hipMallocManaged"),
            free: sym!(hip, FnFree, "hipFree"),
            memset8: None,
            hip_memset: Some(sym!(hip, FnHipMemset, "hipMemset")),
            hip_mem_advise: hip.sym("hipMemAdvise").ok().map(|f| unsafe { std::mem::transmute(f) }),
            hip_mem_prefetch: hip.sym("hipMemPrefetchAsync").ok().map(|f| unsafe { std::mem::transmute(f) }),
            h2d_async: sym!(hip, FnH2DAsync, "hipMemcpyHtoDAsync"),
            host_alloc: sym!(hip, FnHostAlloc, "hipHostMalloc"),
            host_free: sym!(hip, FnHostFree, "hipHostFree"),
            ctx_sync: sym!(hip, FnCtxSync, "hipDeviceSynchronize"),
            d2h: sym!(hip, FnD2H, "hipMemcpyDtoH"),
            d2d: sym!(hip, FnD2D, "hipMemcpyDtoD"),
            stream_sync: sym!(hip, FnStreamSync, "hipStreamSynchronize"),
            events: match (hip.sym("hipEventCreateWithFlags"), hip.sym("hipEventRecord"), hip.sym("hipEventSynchronize")) {
                (Ok(c), Ok(r), Ok(w)) if std::env::var("INK_NO_MARKS").is_err() => unsafe { Some((std::mem::transmute(c), std::mem::transmute(r), std::mem::transmute(w))) },
                _ => None,
            },
            graph: (|| -> Result<GraphApi, String> { unsafe { Ok(GraphApi {
                begin: std::mem::transmute(hip.sym("hipStreamBeginCapture")?), end: std::mem::transmute(hip.sym("hipStreamEndCapture")?),
                inst: std::mem::transmute(hip.sym("hipGraphInstantiateWithFlags")?), launch: std::mem::transmute(hip.sym("hipGraphLaunch")?),
                destroy: std::mem::transmute(hip.sym("hipGraphDestroy")?), exec_destroy: std::mem::transmute(hip.sym("hipGraphExecDestroy")?),
                roots: std::mem::transmute(hip.sym("hipGraphGetRootNodes")?), dependents: std::mem::transmute(hip.sym("hipGraphNodeGetDependentNodes")?),
                node_type: std::mem::transmute(hip.sym("hipGraphNodeGetType")?), set_params: std::mem::transmute(hip.sym("hipGraphExecKernelNodeSetParams")?),
            }) } })().ok(),
            launch: sym!(hip, FnLaunch, "hipModuleLaunchKernel"),
            rtc_create: sym!(r, FnRtcCreate, "hiprtcCreateProgram"),
            rtc_compile: sym!(r, FnRtcCompile, "hiprtcCompileProgram"),
            rtc_log_size: sym!(r, FnRtcSize, "hiprtcGetProgramLogSize"),
            rtc_log: sym!(r, FnRtcGet, "hiprtcGetProgramLog"),
            rtc_code_size: sym!(r, FnRtcSize, "hiprtcGetCodeSize"),
            rtc_code: sym!(r, FnRtcGet, "hiprtcGetCode"),
            rtc_destroy: sym!(r, FnRtcDestroy, "hiprtcDestroyProgram"),
        };
        let v = Vendor::Hip;
        let ordinal: c_int = std::env::var("INK_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let rc = unsafe { init(0) };
        if rc != 0 { return Err(format!("hipInit failed with error {rc} (no AMD GPU or ROCm runtime)")); }
        let rc = unsafe { set_device(ordinal) };
        if rc != 0 { return Err(format!("hipSetDevice({ordinal}) failed with error {rc}")); }
        let mut dev: c_int = 0;
        unsafe { dev_get(&mut dev, ordinal); }
        let mut nb = [0 as c_char; 256];
        unsafe { dev_name(nb.as_mut_ptr(), 255, dev); }
        let name = unsafe { CStr::from_ptr(nb.as_ptr()) }.to_string_lossy().to_string();
        let mut stream: *mut c_void = std::ptr::null_mut();
        check(v, "hipStreamCreateWithFlags", unsafe { stream_create(&mut stream, 1) });
        let mut concurrent: c_int = 0;
        if let Ok(p) = hip.sym("hipDeviceGetAttribute") {
            let f: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int = unsafe { std::mem::transmute(p) };
            unsafe { let _ = f(&mut concurrent, 13, dev); } // hipDeviceAttributeConcurrentManagedAccess
        }
        let mut libs = vec![hip];
        if let Some(r) = rtc { libs.push(r); }
        Self::finish(v, api, ordinal, concurrent != 0, name, stream, libs)
    }

    fn finish(vendor: Vendor, api: Api, ordinal: c_int, has_managed: bool, name: String, stream: *mut c_void, libs: Vec<Lib>) -> Result<CudaDrv, String> {
        let mut d = CudaDrv {
            vendor, api, ordinal, name, stream, mods: Default::default(), names: Default::default(), debug: std::env::var("INK_GPU_DEBUG").is_ok(),
            lazy: std::env::var("INK_KERNEL_WHOLE").is_err(), lazy_libs: Default::default(), lazy_fns: Default::default(),
            lazy_stat: Default::default(), probe_fn: Cell::new(None), xall: Cell::new(false),
            prof: std::env::var("INK_GPU_PROF").is_ok(), prof_tab: Default::default(), prof_t0: Cell::new(None),
            prof_split: std::env::var("INK_GPU_PROF").is_ok_and(|v| v == "2"),
            host: std::env::var("INK_GPU_HOST").is_ok(), host_ns: Default::default(), host_cc: Cell::new(0), host_mw: Cell::new(0), ksw: kswitch_env(), nop_fn: Cell::new(0),
            allocs: Default::default(), probed: Default::default(), dbg_note: Default::default(), probe_out: Cell::new(0),
            ring: Cell::new((0, 0, 0)), ring_host: Cell::new((std::ptr::null_mut(), false)), ctx: 0, log: Default::default(),
            marks: Vec::new(), mark_seq: Cell::new(0), done_mark: Cell::new(0),
            graph_on: std::env::var("INK_GRAPH").map_or(vendor != Vendor::Hip, |v| v != "0"), graphs: Default::default(), graph_seen: Default::default(), graph_tick: Cell::new(0),
            managed: true, shadows: std::sync::Mutex::new(HashMap::new()), stats: Default::default(), _libs: libs, cc: (0, 0),
        };
        d.managed = has_managed && std::env::var("INK_NO_MANAGED").is_err();
        if !d.managed {
            eprintln!("[inkling] managed memory not VRAM-resident on this device: using VRAM + lazy host shadow for shared buffers");
        }
        let (ctx, _) = d.alloc(CTX_WORDS * 4, BufKind::Device);
        d.ctx = ctx;
        let (ring, _) = d.alloc(RING_BYTES, BufKind::Device);
        d.ring.set((ring, RING_BYTES, 0));
        d.ring_host.set(d.host_ring(RING_BYTES));
        if let Some((create, _, _)) = d.api.events {
            for _ in 0..MARKS {
                let mut e: *mut c_void = std::ptr::null_mut();
                // 2 = no timing data: the event is only waited for
                if unsafe { create(&mut e, 2) } != 0 { d.marks.clear(); break; }
                d.marks.push(e);
            }
        }
        let (total, free) = d.mem();
        eprintln!("[inkling] {} backend: {} ({:.1} GiB total, {:.1} GiB free)", if vendor == Vendor::Cuda { "CUDA" } else { "ROCm/HIP" },
                  d.name, total as f64 / (1u64 << 30) as f64, free as f64 / (1u64 << 30) as f64);
        Ok(d)
    }

    pub fn name(&self) -> String { self.name.clone() }
    pub fn ctx_addr(&self) -> u64 { self.ctx }

    /// (total, free) bytes of device memory
    pub fn mem(&self) -> (usize, usize) {
        let (mut free, mut total) = (0usize, 0usize);
        check(self.vendor, "MemGetInfo", unsafe { (self.api.mem_info)(&mut free, &mut total) });
        (total, free)
    }

    fn zero(&self, dev: u64, len: usize) {
        if let Some(f) = self.api.memset8 { check(self.vendor, "memset", unsafe { f(dev, 0, len) }); }
        else if let Some(f) = self.api.hip_memset { check(self.vendor, "memset", unsafe { f(dev, 0, len) }); }
        // The driver may return before the fill has run, and the fill is not ordered with our stream: wait for it,
        // so that it cannot overwrite what the CPU or a kernel writes next.
        check(self.vendor, "synchronize", unsafe { (self.api.ctx_sync)() });
    }

    /// Host memory for the copy of the staging ring: page-locked if the driver gives it (the stream then copies from
    /// it without a wait), else ordinary memory.
    fn host_ring(&self, len: usize) -> (*mut u8, bool) {
        let mut p: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.host_alloc)(&mut p, len, 0) };
        if rc == 0 && !p.is_null() { return (p as *mut u8, true); }
        (Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr(), false)
    }

    /// Returns (device address, host address or null). All buffers start zero-filled, as Metal buffers do.
    pub fn alloc(&self, len: usize, kind: BufKind) -> (u64, *mut u8) {
        let mut p: u64 = 0;
        match kind {
            BufKind::Shared if self.managed => {
                // managed (unified) memory: one address for the CPU and the GPU; pages move to the side that uses them
                let rc = unsafe { (self.api.alloc_managed)(&mut p, len, 1) };
                if rc != 0 { panic!("cannot allocate {} MiB of CPU+GPU shared memory (error {rc}){}", len >> 20, hint(self.vendor, rc)); }
                if self.vendor == Vendor::Hip {
                    if let Some(adv) = self.api.hip_mem_advise {
                        unsafe {
                            adv(p, len, 3, self.ordinal);   // hipMemAdviseSetPreferredLocation
                            adv(p, len, 100, self.ordinal); // hipMemAdviseSetCoarseGrain
                        }
                    }
                    if let Some(pf) = self.api.hip_mem_prefetch {
                        unsafe { pf(p, len, self.ordinal, self.stream); }
                    }
                }
                self.zero(p, len);
                if self.debug { self.allocs.borrow_mut().insert(p, (len, true)); }
                (p, p as *mut u8)
            }
            _ => {
                let rc = unsafe { (self.api.alloc)(&mut p, len) };
                if rc != 0 {
                    let (total, free) = self.mem();
                    panic!("cannot allocate {} MiB of GPU memory (error {rc}; {} MiB free of {} MiB). Lower --vram, -c or INK_CHUNK.", len >> 20, free >> 20, total >> 20);
                }
                self.zero(p, len);
                if self.debug { self.allocs.borrow_mut().insert(p, (len, false)); }
                (p, std::ptr::null_mut())
            }
        }
    }

    pub fn shadow_contents(&self, dev: u64, len: usize) -> *mut u8 {
        let mut map = self.shadows.lock().unwrap();
        if let Some((host, s_len, dirty)) = map.get_mut(&dev) {
            if !*dirty {
                self.d2h(dev, unsafe { std::slice::from_raw_parts_mut(*host, *s_len) });
                *dirty = true;
            }
            return *host;
        }
        let b = vec![0u8; len].into_boxed_slice();
        let host = Box::into_raw(b) as *mut u8;
        self.d2h(dev, unsafe { std::slice::from_raw_parts_mut(host, len) });
        map.insert(dev, (host, len, true));
        host
    }

    pub fn flush_shadows(&self) {
        let dirty_list: Vec<(u64, *mut u8, usize)> = {
            let mut map = self.shadows.lock().unwrap();
            if map.is_empty() { return; }
            let mut out = Vec::new();
            for (&dev, (host, len, dirty)) in map.iter_mut() {
                if *dirty {
                    *dirty = false;
                    out.push((dev, *host, *len));
                }
            }
            out
        };
        for (dev, host, len) in dirty_list {
            self.h2d(dev, unsafe { std::slice::from_raw_parts(host, len) });
        }
    }

    pub fn free(&self, dev: u64, _host: *mut u8, _len: usize, _kind: BufKind) {
        if let Some((host, len, _)) = self.shadows.lock().unwrap().remove(&dev) {
            unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(host, len))); }
        }
        self.forget(dev);
        unsafe { (self.api.free)(dev); }
    }

    /// Copy to the device and wait until the data is there. The copy runs in the stream: with a plain
    /// host-to-device copy the driver may return before the data has arrived, and a kernel of a non-blocking stream
    /// can then start first and read the old contents.
    pub fn h2d(&self, dev: u64, src: &[u8]) {
        if src.is_empty() { return; }
        check(self.vendor, "copy to the device", unsafe { (self.api.h2d_async)(dev, src.as_ptr() as *const c_void, src.len(), self.stream) });
        check(self.vendor, "copy to the device (wait)", unsafe { (self.api.stream_sync)(self.stream) });
    }
    /// Copy many host ranges to the device: (device address, host address, bytes) each. Several threads copy the
    /// ranges into one of two page-locked buffers while the stream copies the other buffer to the device (the scheme
    /// of antstanley/inky-lambda's weight loader). A copy from ordinary memory goes through the driver's own staging
    /// with one thread: 5.6 GiB/s for the experts of the Q2_K model on an RTX 4070 Ti host. INK_UPLOAD_THREADS=N
    /// (default 8; 0: the plain copies).
    pub fn h2d_many(&self, segs: &[(u64, *const u8, usize)]) {
        const CH: usize = 64 << 20;
        let threads = std::env::var("INK_UPLOAD_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8);
        let total: usize = segs.iter().map(|s| s.2).sum();
        let plain = |segs: &[(u64, *const u8, usize)]| for &(dev, p, n) in segs { self.h2d(dev, unsafe { std::slice::from_raw_parts(p, n) }); };
        if threads == 0 || total < (16 << 20) { return plain(segs); }
        let bufs = [self.host_ring(CH), self.host_ring(CH)];
        let free = |b: &[(*mut u8, bool); 2]| for &(p, pinned) in b { if pinned { unsafe { (self.api.host_free)(p as *mut c_void); } } };
        if !bufs[0].1 || !bufs[1].1 { free(&bufs); return plain(segs); }       // (no page-locked memory: nothing to gain)
        // pieces of at most CH bytes
        let mut pieces: Vec<(u64, usize, usize)> = Vec::with_capacity(segs.len());
        for &(dev, p, n) in segs {
            let mut o = 0;
            while o < n { let k = (n - o).min(CH); pieces.push((dev + o as u64, p as usize + o, k)); o += k; }
        }
        // an event per buffer: its copies to the device are complete
        let mut ev: [*mut c_void; 2] = [std::ptr::null_mut(); 2];
        let evs = self.api.events.filter(|(create, _, _)| unsafe { create(&mut ev[0], 2) == 0 && create(&mut ev[1], 2) == 0 });
        let mut busy = [false; 2];
        let (mut i, mut b) = (0usize, 0usize);
        while i < pieces.len() {
            let mut j = i;
            let mut bytes = 0usize;
            while j < pieces.len() && bytes + pieces[j].2 <= CH { bytes += pieces[j].2; j += 1; }
            // this buffer's last copies must have left it
            if busy[b] {
                match evs { Some((_, _, wait)) => check(self.vendor, "event synchronize", unsafe { wait(ev[b]) }), None => self.stream_sync() }
                busy[b] = false;
            }
            let base = bufs[b].0 as usize;
            // host: pieces i..j into the buffer, back to back, by `threads` threads (each a run of pieces of about equal bytes)
            let mut offs: Vec<usize> = Vec::with_capacity(j - i);
            let mut o = 0usize;
            for p in &pieces[i..j] { offs.push(o); o += p.2; }
            let per = bytes.div_ceil(threads.max(1)).max(1);
            std::thread::scope(|sc| {
                let (mut k0, mut acc) = (0usize, 0usize);
                for k in 0..(j - i) {
                    acc += pieces[i + k].2;
                    if acc >= per || k + 1 == j - i {
                        let (run, run_offs) = (&pieces[i + k0..i + k + 1], &offs[k0..k + 1]);
                        sc.spawn(move || for (p, &o) in run.iter().zip(run_offs) {
                            unsafe { std::ptr::copy_nonoverlapping(p.1 as *const u8, (base + o) as *mut u8, p.2); }
                        });
                        k0 = k + 1;
                        acc = 0;
                    }
                }
            });
            for (p, &o) in pieces[i..j].iter().zip(&offs) {
                check(self.vendor, "copy to the device", unsafe { (self.api.h2d_async)(p.0, (base + o) as *const c_void, p.2, self.stream) });
            }
            match evs {
                Some((_, record, _)) => { check(self.vendor, "event record", unsafe { record(ev[b], self.stream) }); busy[b] = true; }
                None => self.stream_sync(),
            }
            i = j;
            b ^= 1;
        }
        self.stream_sync();
        free(&bufs);
    }
    /// copy inside device memory (both ranges on the device; after the queue has been waited for)
    pub fn d2d(&self, dst: u64, src: u64, len: usize) {
        if len == 0 { return; }
        let t0 = self.host_now();
        check(self.vendor, "copy on the device", unsafe { (self.api.d2d)(dst, src, len) });
        self.host_add(3, t0);
    }
    pub fn d2h(&self, dev: u64, dst: &mut [u8]) {
        if dst.is_empty() { return; }
        let t0 = self.host_now();
        check(self.vendor, "copy from the device", unsafe { (self.api.d2h)(dst.as_mut_ptr() as *mut c_void, dev, dst.len()) });
        self.host_add(3, t0);
    }

    // ---------------------------------------------------------------------------------------
    // kernel libraries
    // ---------------------------------------------------------------------------------------
    fn cache_path(&self, key: u64) -> Option<std::path::PathBuf> {
        if std::env::var("INK_NO_KERNEL_CACHE").is_ok() { return None; }
        let base = std::env::var("XDG_CACHE_HOME").ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from)
            .or_else(|| std::env::var("HOME").ok().map(|h| std::path::PathBuf::from(h).join(".cache")))?;
        let dir = base.join("inkling").join("kernels");
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir.join(format!("{}-{key:016x}.bin", if self.vendor == Vendor::Cuda { "cuda" } else { "hip" })))
    }

    /// Full source handed to the run-time compiler for an MSL library.
    pub fn full_source(vendor: Vendor, msl: &str) -> Result<String, String> {
        let body = crate::msl2c::translate(msl)?;
        let mut s = String::with_capacity(body.len() + 65536);
        s += if vendor == Vendor::Cuda { "#define INK_CUDA 1\n" } else { "#define INK_HIP 1\n" };
        s += crate::klibs::ksrc("ink_rt.h", include_str!("rt/ink_rt.h"));
        s += "\n";
        s += &body;
        // an empty kernel whose name carries the library id (identifies a compiled module, e.g. in the kernel cache)
        s += &format!("\nINK_KERNEL(ink_lib_{:016x})(const ink_bind_t * __b) {{}}\n", crate::msl2c::fnv1a(msl));
        // debug mode (INK_GPU_DEBUG=1) reads the first and the last byte of a buffer with this kernel
        s += "INK_KERNEL(ink_probe)(const unsigned char * p, unsigned long long n, unsigned int * out) { out[0] = (unsigned int) p[0] + (unsigned int) p[n - 1]; }\n";
        s += "INK_RT_END\n";
        Ok(s)
    }

    /// The source of a library up to the entry of one kernel: `INK_ENTRY(name)` and `INK_RT_END` follow (see INK_ONE in the
    /// runtime header).
    fn lazy_head(vendor: Vendor, msl: &str) -> Result<String, String> {
        let body = crate::msl2c::translate(msl)?;
        let mut s = String::with_capacity(body.len() + 65536);
        s += if vendor == Vendor::Cuda { "#define INK_CUDA 1\n" } else { "#define INK_HIP 1\n" };
        s += "#define INK_ONE 1\n";
        s += crate::klibs::ksrc("ink_rt.h", include_str!("rt/ink_rt.h"));
        s += "\n";
        s += &body;
        s += "\n";
        Ok(s)
    }

    /// The prefill GEMMs run on tensor cores: an NVIDIA device of compute capability 8.0 or newer, unless `INK_TC=0`.
    pub fn tensor_cores(&self) -> bool {
        self.vendor == Vendor::Cuda && self.cc.0 >= 8 && std::env::var("INK_TC").map_or(true, |v| v != "0")
    }

    /// What this device puts in front of every kernel library: the width of the accumulator runs.
    pub fn prefix(&self) -> &'static str {
        if self.tensor_cores() { "#define INK_ACC_WIDTH 2\n" } else { crate::klibs::BACKEND_PREFIX }
    }

    /// Compiler options for this device: `compile_options`, and the target architecture when the kernels use
    /// instructions that the default target (sm_52) does not have.
    fn options(&self) -> Vec<String> {
        let mut o = Self::compile_options(self.vendor);
        if self.tensor_cores() {
            // INK_TC must be known when the runtime header is read, which is before the library text: a compiler option
            o.push("-DINK_TC=1".into());
            if !o.iter().any(|x| x.starts_with("-arch") || x.starts_with("--gpu-architecture")) { o.insert(0, "--gpu-architecture=sm_80".into()); }
        }
        if self.xall.get() { o.push("-DINK_XALL=1".into()); }
        o
    }

    /// The expert pool holds every expert and never evicts: kernels need no residency checks. Only a driver that
    /// compiles kernels when they are first launched can use this (the libraries are loaded before the pool exists);
    /// `INK_XALL=0` keeps the checks.
    pub fn set_all_resident(&self) {
        if self.lazy && std::env::var("INK_XALL").map_or(true, |v| v != "0") { self.xall.set(true); }
    }

    pub fn compile_options(vendor: Vendor) -> Vec<String> {
        let mut o: Vec<String> = match vendor {
            Vendor::Cuda => vec!["--std=c++17".into(), "--device-as-default-execution-space".into(), "--disable-warnings".into()],
            Vendor::Hip => vec!["-std=c++17".into(), "-O3".into(), "-w".into()],
        };
        if let Ok(x) = std::env::var("INK_KERNEL_FLAGS") { o.extend(x.split_whitespace().map(|s| s.to_string())); }
        o
    }

    fn compile(&self, src: &str) -> Vec<u8> {
        self.try_compile(src).unwrap_or_else(|log| {
            let shown: String = log.lines().filter(|l| l.contains("error")).take(40).collect::<Vec<_>>().join("\n");
            panic!("kernel compilation failed:\n{}", if shown.is_empty() { log } else { shown })
        })
    }

    /// Ok: the compiled code. Err: the log of the compiler.
    fn try_compile(&self, src: &str) -> Result<Vec<u8>, String> {
        let v = self.vendor;
        let csrc = CString::new(src).expect("kernel source contains a NUL byte");
        let cname = CString::new("inkling_kernels").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        check(v, "rtcCreateProgram", unsafe { (self.api.rtc_create)(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, std::ptr::null(), std::ptr::null()) });
        let opts: Vec<CString> = self.options().into_iter().map(|s| CString::new(s).unwrap()).collect();
        let optp: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();
        let rc = unsafe { (self.api.rtc_compile)(prog, optp.len() as c_int, optp.as_ptr()) };
        if rc != 0 {
            let mut n = 0usize;
            unsafe { (self.api.rtc_log_size)(prog, &mut n); }
            let mut log = vec![0u8; n.max(1)];
            unsafe { (self.api.rtc_log)(prog, log.as_mut_ptr() as *mut c_char); }
            unsafe { (self.api.rtc_destroy)(&mut prog); }
            return Err(format!("(error {rc})\n{}", String::from_utf8_lossy(&log).trim_end_matches('\0')));
        }
        let mut n = 0usize;
        check(v, "rtcGetCodeSize", unsafe { (self.api.rtc_code_size)(prog, &mut n) });
        let mut code = vec![0u8; n];
        check(v, "rtcGetCode", unsafe { (self.api.rtc_code)(prog, code.as_mut_ptr() as *mut c_char) });
        unsafe { (self.api.rtc_destroy)(&mut prog); }
        Ok(code)
    }

    /// Compile (or load from the cache) the library for `msl`; returns its id.
    pub fn load(&self, msl: &str) -> u64 {
        let lib = crate::msl2c::fnv1a(msl);
        if self.lazy {
            if !self.lazy_libs.borrow().contains_key(&lib) {
                let head = Self::lazy_head(self.vendor, msl).unwrap_or_else(|e| panic!("kernel translation failed: {e}"));
                // the cache key covers the translated source (translator + runtime header changes), the options and the device
                let key = crate::msl2c::fnv1a(&format!("{head}\u{0}{:?}\u{0}{}", self.options(), self.name));
                self.lazy_libs.borrow_mut().insert(lib, (head, key));
            }
            return lib;
        }
        if self.mods.borrow().contains_key(&lib) { return lib; }
        let src = Self::full_source(self.vendor, msl).unwrap_or_else(|e| panic!("kernel translation failed: {e}"));
        // the cache key covers the translated source (translator + runtime header changes), the options and the device
        let key = crate::msl2c::fnv1a(&format!("{src}\u{0}{:?}\u{0}{}", self.options(), self.name));
        let path = self.cache_path(key);
        let mut code = path.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        if code.is_empty() {
            let t0 = std::time::Instant::now();
            eprintln!("[inkling] compiling {} kernel library {lib:016x} ({} KiB of source); this happens once per device ...",
                      if self.vendor == Vendor::Cuda { "CUDA" } else { "HIP" }, src.len() >> 10);
            code = self.compile(&src);
            eprintln!("[inkling] compiled in {:.1?}", t0.elapsed());
            if let Some(p) = &path {
                let tmp = p.with_extension(format!("tmp{}", std::process::id()));
                if std::fs::write(&tmp, &code).is_ok() { let _ = std::fs::rename(&tmp, p); }
            }
        }
        if self.vendor == Vendor::Cuda && code.last() != Some(&0) { code.push(0); }      // PTX is a C string
        let mut m: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.mod_load)(&mut m, code.as_ptr() as *const c_void) };
        if rc != 0 {
            if let Some(p) = &path { let _ = std::fs::remove_file(p); }
            panic!("loading the compiled kernel library failed (error {rc})");
        }
        self.mods.borrow_mut().insert(lib, m);
        lib
    }

    /// A kernel of a library that is compiled one kernel at a time: from memory, from the cache on disk or, with
    /// `compile`, from the compiler. Outer None: it is in neither and `compile` is false. Inner None: no such kernel.
    /// `pk_t` > 0: the packed form of the kernel, for threadgroups of `pk_t` threads (see INK_PK_T in the runtime header).
    pub fn find_one(&self, lib: u64, name: &str, compile: bool, pk_t: u32) -> Option<Option<u64>> {
        if let Some(f) = self.lazy_fns.borrow().get(&(lib, name.to_string(), pk_t)) { return Some(*f); }
        let libs = self.lazy_libs.borrow();
        let (head, lkey) = libs.get(&lib)?;
        let path = self.cache_path(crate::msl2c::fnv1a(&format!("{lkey:016x}\u{0}{name}\u{0}{pk_t}\u{0}{}", self.xall.get() as u8)));
        let mut code = path.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        let mut st = self.lazy_stat.get();
        if code.is_empty() {
            if !compile { return None; }
            if st[0] == 0 { eprintln!("[inkling] compiling {} kernels as they are first used (about a second each, once per device) ...", if self.vendor == Vendor::Cuda { "CUDA" } else { "HIP" }); }
            let pk = if pk_t > 0 { format!("#define INK_PK_T {pk_t}u\n") } else { String::new() };
            match self.try_compile(&format!("{pk}{head}INK_ENTRY({name})\nINK_RT_END\n")) {
                Ok(c) => code = c,
                Err(log) => {
                    // A kernel that this backend does not have (Apple-only: the translator leaves those out) shows as an
                    // unknown `ink_k_NAME`. Any other error is an error in the kernel.
                    let errs: Vec<&str> = log.lines().filter(|l| l.contains("error")).collect();
                    let known = head.contains(&format!("INK_KERNEL({name})"));
                    if !known && !errs.is_empty() && errs.iter().all(|l| l.contains(&format!("ink_k_{name}"))) {
                        self.lazy_fns.borrow_mut().insert((lib, name.to_string(), pk_t), None);
                        return Some(None);
                    }
                    panic!("compilation of kernel `{name}` failed {}", if errs.is_empty() { log } else { errs.iter().take(40).cloned().collect::<Vec<_>>().join("\n") });
                }
            }
            st[0] += 1;
            if let Some(p) = &path {
                let tmp = p.with_extension(format!("tmp{}", std::process::id()));
                if std::fs::write(&tmp, &code).is_ok() { let _ = std::fs::rename(&tmp, p); }
            }
        } else { st[1] += 1; }
        self.lazy_stat.set(st);
        if self.vendor == Vendor::Cuda && code.last() != Some(&0) { code.push(0); }      // PTX is a C string
        let mut m: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.mod_load)(&mut m, code.as_ptr() as *const c_void) };
        if rc != 0 {
            if let Some(p) = &path { let _ = std::fs::remove_file(p); }
            panic!("loading the compiled kernel `{name}` failed (error {rc})");
        }
        let c = CString::new(name).unwrap();
        let mut f: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.mod_get_fn)(&mut f, m, c.as_ptr()) };
        if rc != 0 || f.is_null() { panic!("the compiled module of kernel `{name}` does not have it (error {rc})"); }
        self.names.borrow_mut().insert(f as u64, name.to_string());
        self.lazy_fns.borrow_mut().insert((lib, name.to_string(), pk_t), Some(f as u64));
        Some(Some(f as u64))
    }

    pub fn is_lazy(&self) -> bool { self.lazy }
    /// [kernels compiled by this process, kernels read from the cache on disk] (libraries compiled one kernel at a time)
    pub fn lazy_counts(&self) -> [u32; 2] { self.lazy_stat.get() }

    pub fn find(&self, lib: u64, name: &str) -> Option<u64> {
        if self.lazy { return self.find_one(lib, name, true, 0).flatten(); }
        let m = *self.mods.borrow().get(&lib)?;
        let c = CString::new(name).unwrap();
        let mut f: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.mod_get_fn)(&mut f, m, c.as_ptr()) };
        if rc != 0 || f.is_null() { return None; }
        self.names.borrow_mut().insert(f as u64, name.to_string());
        Some(f as u64)
    }

    // ---------------------------------------------------------------------------------------
    // launches
    // ---------------------------------------------------------------------------------------
    #[inline] fn host_add(&self, k: usize, t0: Option<std::time::Instant>) {
        if let Some(t) = t0 { let mut h = self.host_ns.get(); h[k] += t.elapsed().as_nanos() as u64; self.host_ns.set(h); }
    }
    #[inline] fn host_now(&self) -> Option<std::time::Instant> { if self.host { Some(std::time::Instant::now()) } else { None } }

    fn stream_sync(&self) {
        let t0 = self.host_now();
        let rc = unsafe { (self.api.stream_sync)(self.stream) };
        self.host_add(1, t0);
        check(self.vendor, "stream synchronize (a kernel failed)", rc);
    }

    /// INK_GPU_PROF=1: print the time per kernel since the last mark (an empty label only starts a new interval).
    /// INK_GPU_PROF=2: one row per kernel and grid size (a kernel that serves small and large matrices shows both).
    /// Each launch is timed from the call to the end of the kernel, so a kernel with many short launches shows the
    /// cost of a launch (see the `avg` column), not only GPU work.
    pub fn prof_mark(&self, label: &str) {
        if self.host {
            self.stream_sync();
            let wall = self.prof_t0.replace(Some(std::time::Instant::now())).map_or(0.0, |t| t.elapsed().as_secs_f64());
            let (h, st) = (self.host_ns.get(), self.stats.get());
            let cc = super::CONTENTS_CALLS.load(std::sync::atomic::Ordering::Relaxed);
            let cc0 = self.host_cc.replace(cc);
            self.host_ns.set([0, 0, 0, 0, st.launches + st.replayed, st.syncs]);
            let mw0 = self.host_mw.replace(st.mark_waits);
            if !label.is_empty() {
                let ms = |k: usize| h[k] as f64 / 1e6;
                let n = st.launches + st.replayed - h[4];
                eprintln!("[host] {label}: {:.1} ms wall | {n} launches: {:.1} ms in the launch calls ({:.2} us each) | {} waits for the queue, {} for one command buffer: {:.1} ms | staging copies {:.1} ms | read-backs {:.1} ms | rest of the host {:.1} ms | {} host pointers into shared buffers{}",
                          wall * 1e3, ms(0), h[0] as f64 / 1e3 / n.max(1) as f64, st.syncs - h[5], st.mark_waits - mw0, ms(1), ms(2), ms(3), wall * 1e3 - ms(0) - ms(1) - ms(2) - ms(3), cc - cc0,
                          if st.graph_launches > 0 { format!(" | graphs so far: {} sent ({} kernels), {} recorded, {} nodes updated", st.graph_launches, st.graph_nodes, st.graph_captures, st.graph_updates) } else { String::new() });
            }
            return;
        }
        if !self.prof { return; }
        self.stream_sync();
        let wall = self.prof_t0.replace(Some(std::time::Instant::now())).map_or(0.0, |t| t.elapsed().as_secs_f64());
        let tab = std::mem::take(&mut *self.prof_tab.borrow_mut());
        if label.is_empty() { return; }
        let names = self.names.borrow();
        let mut rows: Vec<(&str, u64, f64, u64)> = tab.iter().map(|((f, _), &(n, t, th))| (names.get(f).map_or("?", |s| s.as_str()), n, t, th)).collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        let total: f64 = rows.iter().map(|r| r.2).sum();
        let launches: u64 = rows.iter().map(|r| r.1).sum();
        eprintln!("[prof] {label}: {:.1} ms in {launches} kernel launches, {:.1} ms wall ({:.1} ms outside kernels)", total * 1e3, wall * 1e3, (wall - total).max(0.0) * 1e3);
        eprintln!("[prof] {:<34} {:>9} {:>11} {:>6} {:>10} {:>14}", "kernel", "launches", "total ms", "%", "avg us", "threads/launch");
        let mut rest = (0u64, 0.0f64);
        for (i, r) in rows.iter().enumerate() {
            if i < 40 { eprintln!("[prof] {:<34} {:>9} {:>11.2} {:>6.1} {:>10.1} {:>14}", r.0, r.1, r.2 * 1e3, 100.0 * r.2 / total.max(1e-12), r.2 * 1e6 / r.1 as f64, r.3 / r.1.max(1)); }
            else { rest.0 += r.1; rest.1 += r.2; }
        }
        if rest.0 > 0 { eprintln!("[prof] {:<34} {:>9} {:>11.2} {:>6.1}", format!("({} more kernels)", rows.len() - 40), rest.0, rest.1 * 1e3, 100.0 * rest.1 / total.max(1e-12)); }
    }

    fn forget(&self, dev: u64) {
        if self.debug { self.allocs.borrow_mut().remove(&dev); self.probed.borrow_mut().remove(&dev); }
    }

    /// Debug mode, before a launch: check that every bound address is in a live allocation, let the device read the
    /// the probe kernel of debug mode as a module of its own (libraries compiled one kernel at a time)
    fn lazy_probe(&self) -> Option<*mut c_void> {
        if let Some(f) = self.probe_fn.get() { return Some(f as *mut c_void); }
        let mut code = self.try_compile("extern \"C\" __global__ void ink_probe(const unsigned char * p, unsigned long long n, unsigned int * out) { out[0] = (unsigned int) p[0] + (unsigned int) p[n - 1]; }\n").ok()?;
        if self.vendor == Vendor::Cuda && code.last() != Some(&0) { code.push(0); }
        let (mut m, mut pf): (*mut c_void, *mut c_void) = (std::ptr::null_mut(), std::ptr::null_mut());
        if unsafe { (self.api.mod_load)(&mut m, code.as_ptr() as *const c_void) } != 0 { return None; }
        if unsafe { (self.api.mod_get_fn)(&mut pf, m, c"ink_probe".as_ptr()) } != 0 || pf.is_null() { return None; }
        self.probe_fn.set(Some(pf as u64));
        Some(pf)
    }

    /// first and the last byte of each allocation (once), and keep a description of the launch for the error message.
    fn debug_check(&self, f: u64, bind: u64, grid: (u32, u32, u32), tg: u32) {
        let name = self.names.borrow().get(&f).cloned().unwrap_or_else(|| "?".into());
        let mut b = vec![0u8; (NBUF + 4) * 8];
        self.stream_sync();
        self.d2h(bind, &mut b);
        let w: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let mut note = format!("kernel `{name}` grid {grid:?}, {tg} threads per group, launch {} | ctx {:#x}", w[NBUF + 2], w[NBUF + 3]);
        let probe = if self.lazy { self.lazy_probe() } else {
            self.mods.borrow().values().find_map(|&m| {
                let mut pf: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { (self.api.mod_get_fn)(&mut pf, m, c"ink_probe".as_ptr()) };
                (rc == 0 && !pf.is_null()).then_some(pf)
            })
        };
        if self.probe_out.get() == 0 {
            let mut p: u64 = 0;
            check(self.vendor, "allocate", unsafe { (self.api.alloc)(&mut p, 64) });
            self.probe_out.set(p);
        }
        for k in 0..NBUF {
            let a = w[k];
            if a == 0 { continue; }
            let hit = self.allocs.borrow().range(..=a).next_back().map(|(&base, &(len, shared))| (base, len, shared)).filter(|&(base, len, _)| a < base + len as u64);
            let Some((base, len, shared)) = hit else {
                panic!("{note}\nbuffer {k}: address {a:#x} is not in a live allocation (freed buffer or wrong address)");
            };
            let mut head = [0u8; 32];
            let nh = head.len().min(len - (a - base) as usize);
            self.d2h(a, &mut head[..nh]);
            let words: Vec<u32> = head.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            note += &format!("\n  buffer {k}: {a:#x} = {} allocation {base:#x} + {} of {} bytes, starts {:x?}", if shared { "shared" } else { "device" }, a - base, len, words);
            if let Some(pf) = probe {
                if self.probed.borrow_mut().insert(base) {
                    let (mut p0, mut p1, mut p2) = (base, len as u64, self.probe_out.get());
                    let mut params: [*mut c_void; 3] = [&mut p0 as *mut u64 as *mut c_void, &mut p1 as *mut u64 as *mut c_void, &mut p2 as *mut u64 as *mut c_void];
                    let rc = unsafe { (self.api.launch)(pf, 1, 1, 1, 1, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut()) };
                    let rc = if rc != 0 { rc } else { unsafe { (self.api.stream_sync)(self.stream) } };
                    if rc != 0 { panic!("{note}\nthe device cannot read buffer {k} (error {rc}{})", hint(self.vendor, rc)); }
                }
            }
        }
        *self.dbg_note.borrow_mut() = note;
    }

    /// What a kernel gets as its parameter. A kernel compiled on its own takes the bind block by value: the host copy
    /// of the block in the staging ring (the driver copies it into the launch). A library compiled as one unit takes
    /// the device address of the block.
    fn bind_param(&self, bind: &mut u64) -> *mut c_void {
        if !self.lazy { return bind as *mut u64 as *mut c_void; }
        let (ring, size, _) = self.ring.get();
        debug_assert!(*bind >= ring && *bind < ring + size as u64, "bind block outside the staging ring");
        unsafe { self.ring_host.get().0.add((*bind - ring) as usize) as *mut c_void }
    }

    /// A measurement, not a mode to use: `INK_KSKIP=k_mix,k_mv@2048` does not launch those kernels (`@N`: only the
    /// launches with N threads in all), `INK_KNOP=...` launches a kernel that does nothing with the same grid in their
    /// place. The output is garbage; the time per token against a complete run is what the kernel costs in the
    /// pipeline (skip) and how much of that is the launch and its grid (empty kernel).
    fn kswitch(&self, f: u64, grid: (u32, u32, u32), tg: u32) -> Option<u64> {
        let threads = grid.0 as u64 * grid.1 as u64 * grid.2 as u64 * tg as u64;
        // (the empty kernel is compiled at the first launch of any kernel, so that no timed part compiles it)
        if self.nop_fn.get() == 0 && self.ksw.iter().any(|x| x.2 == 2) {
            let src = if self.lazy { format!("struct ink_nop_b {{ unsigned long long w[{}]; }};\nextern \"C\" __global__ void ink_nop(const ink_nop_b b) {{}}\n", NBUF + 5) }
                      else { "extern \"C\" __global__ void ink_nop(const void* b) {}\n".to_string() };
            let mut code = self.try_compile(&src).unwrap_or_else(|log| panic!("the empty kernel does not compile: {log}"));
            if code.last() != Some(&0) { code.push(0); }
            let mut m: *mut c_void = std::ptr::null_mut();
            check(self.vendor, "load of the empty kernel", unsafe { (self.api.mod_load)(&mut m, code.as_ptr() as *const c_void) });
            let c = CString::new("ink_nop").unwrap();
            let mut nf: *mut c_void = std::ptr::null_mut();
            check(self.vendor, "the empty kernel", unsafe { (self.api.mod_get_fn)(&mut nf, m, c.as_ptr()) });
            self.nop_fn.set(nf as u64);
        }
        let how = {
            let names = self.names.borrow();
            let name = names.get(&f).map(|s| s.as_str()).unwrap_or("");
            self.ksw.iter().find(|(n, t, _)| n == name && (*t == 0 || *t == threads)).map(|x| x.2).unwrap_or(0)
        };
        match how {
            0 => Some(f),
            1 => None,
            _ => Some(self.nop_fn.get()),
        }
    }

    fn launch_raw(&self, f: u64, bind: u64, grid: (u32, u32, u32), tg: u32) {
        let f = if self.ksw.is_empty() { f } else { match self.kswitch(f, grid, tg) { Some(f) => f, None => return } };
        if self.debug { self.debug_check(f, bind, grid, tg); }
        if self.prof {
            // the stream is idle here (the launch before this one was waited for)
            let mut arg: u64 = bind;
            let mut params: [*mut c_void; 1] = [self.bind_param(&mut arg)];
            let t0 = std::time::Instant::now();
            let rc = unsafe { (self.api.launch)(f as *mut c_void, grid.0, grid.1, grid.2, tg, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut()) };
            check(self.vendor, "kernel launch", rc);
            self.stream_sync();
            let dt = t0.elapsed().as_secs_f64();
            let threads = grid.0 as u64 * grid.1 as u64 * grid.2 as u64 * tg as u64;
            let mut tab = self.prof_tab.borrow_mut();
            let e = tab.entry((f, if self.prof_split { threads } else { 0 })).or_insert((0, 0.0, 0));
            e.0 += 1;
            e.1 += dt;
            e.2 += threads;
            return;
        }
        let mut arg: u64 = bind;
        let mut params: [*mut c_void; 1] = [self.bind_param(&mut arg)];
        let t0 = self.host_now();
        let rc = unsafe { (self.api.launch)(f as *mut c_void, grid.0, grid.1, grid.2, tg, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut()) };
        self.host_add(0, t0);
        if rc != 0 || self.debug {
            // INK_GPU_DEBUG=1: wait after every launch, so a kernel that fails is named (slow)
            let rc2 = if rc == 0 { unsafe { (self.api.stream_sync)(self.stream) } } else { 0 };
            if rc != 0 || rc2 != 0 {
                let name = self.names.borrow().get(&f).cloned().unwrap_or_else(|| "?".into());
                panic!("kernel `{name}` failed: {} error {}{} | grid {:?}, {tg} threads per group\n{}",
                       if rc != 0 { "launch" } else { "run" }, if rc != 0 { rc } else { rc2 }, hint(self.vendor, if rc != 0 { rc } else { rc2 }), grid, self.dbg_note.borrow());
            }
        }
    }

    /// Send the launches of one command buffer to the device queue. `blob`: their setBytes data.
    /// Returns the mark of these launches for `wait_mark` (0: none).
    pub(crate) fn submit(&self, launches: &[Launch], blob: &[u64], fault: &mut Option<FaultHandler>) -> u64 {
        self.flush_shadows();
        if launches.is_empty() { return 0; }
        if self.graph_on { if let Some(mark) = self.submit_graph(launches, blob) { return mark; } }
        const MAX: u32 = super::GRID_YZ_MAX;
        const BIND_BYTES: usize = (NBUF + 5) * 8;
        // CUDA limits a grid to 65535 in y and z: a larger dispatch becomes several launches, each with the offset of its
        // part in its bind block (the kernels add it to their threadgroup position)
        let parts = |g: Option<(u32, u32, u32)>| -> (u32, u32) { match g { Some((_, gy, gz)) => (gy.div_ceil(MAX).max(1), gz.div_ceil(MAX).max(1)), None => (1, 1) } };
        let n_binds: usize = launches.iter().map(|l| { let (py, pz) = parts(l.view().grid); (py * pz) as usize }).sum();
        let blob_bytes = blob.len() * 8;
        let need = (blob_bytes + n_binds * BIND_BYTES + 255) & !255;
        let (mut ring, mut size, mut used) = self.ring.get();
        if used + need > size {
            // the ring is in use by launches that may not have run yet: wait for them, then start again at 0
            self.finish_pending(fault);
            used = 0;
            if need > size {
                self.forget(ring);
                unsafe { (self.api.free)(ring); }
                size = need.next_power_of_two();
                ring = self.alloc(size, BufKind::Device).0;
                let (old, pinned) = self.ring_host.get();
                if pinned { unsafe { (self.api.host_free)(old as *mut c_void); } }
                self.ring_host.set(self.host_ring(size));
            }
        }
        let base = ring + used as u64;
        let mut stage: Vec<u64> = Vec::with_capacity(need / 8);
        stage.extend_from_slice(blob);
        let mut log = self.log.borrow_mut();
        let seq0 = log.len() as u64;
        let mut nb = 0u64;
        for l in launches {
            let v = l.view();
            let (py, pz) = parts(v.grid);
            let (gy, gz) = v.grid.map_or((0, 0), |g| (g.1, g.2));
            for cz in 0..pz { for cy in 0..py {
                for k in 0..NBUF { stage.push(if v.rel & (1 << k) != 0 { base + v.bind[k] } else { v.bind[k] }); }
                stage.push((cy * MAX) as u64 | ((cz * MAX) as u64) << 32);     // goy, goz
                stage.push(gy as u64 | (gz as u64) << 32);                     // gy, gz of the whole dispatch
                stage.push(seq0 + nb);
                stage.push(self.ctx);
                // several threadgroups of the kernel per block: (threads of a threadgroup, threadgroups in x), else 0
                stage.push(match v.grid { Some(g) if v.pack > 1 => v.tg as u64 | (g.0 as u64) << 32, _ => 0 });
                nb += 1;
            } }
        }
        // Stage through the host copy of the ring, with a copy that runs in the stream: the launches below then see their
        // bind blocks, and nothing waits for kernels that still run. The region stays unchanged until the next sync.
        let host = unsafe { self.ring_host.get().0.add(used) };
        unsafe { std::ptr::copy_nonoverlapping(stage.as_ptr() as *const u8, host, stage.len() * 8); }
        let t0 = self.host_now();
        check(self.vendor, "copy to the device", unsafe { (self.api.h2d_async)(base, host as *const c_void, stage.len() * 8, self.stream) });
        self.host_add(2, t0);
        self.ring.set((ring, size, used + need));
        let mut st = self.stats.get();
        st.staged_bytes += need as u64;
        let mut bind = base + blob_bytes as u64;
        // the last window of grid words an indirect dispatch of this command buffer read: (device address, 64 words)
        let mut ind_win: Option<(u64, [u32; 64])> = None;
        for l in launches {
            let v = l.view();
            let grid = match v.grid {
                Some(g) => g,
                None => {
                    // indirect: an earlier kernel wrote the grid size. Wait for it (and repair faults first).
                    // `held`: the caller says that the kernel that wrote this grid ran before the indirect dispatch
                    // before this one (Enc::dispatch_indirect_held), and that dispatch read a window of 256 bytes
                    // that covers this grid: no wait and no read
                    let cached = if v.ind_held { ind_win.and_then(|(a, b)| (v.ind >= a && v.ind + 12 <= a + 256).then(|| { let o = (v.ind - a) as usize; [b[o / 4], b[o / 4 + 1], b[o / 4 + 2]] })) } else { None };
                    let g = match cached {
                        Some(g) => (g[0], g[1], g[2]),
                        None => {
                            drop(log);
                            self.stats.set(st);
                            self.drain(fault);
                            st = self.stats.get();
                            log = self.log.borrow_mut();
                            let mut g = [0u8; 256];
                            let have = (v.ind_end.saturating_sub(v.ind) as usize).clamp(12, 256) & !3;
                            self.d2h(v.ind, &mut g[..have]);
                            let mut win = [0u32; 64];
                            for (i, c) in g[..have].chunks_exact(4).enumerate() { win[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]); }
                            ind_win = (have == 256).then_some((v.ind, win));
                            (win[0], win[1], win[2])
                        }
                    };
                    assert!(g.1 <= MAX && g.2 <= MAX, "kernel `{}`: indirect grid {:?} is larger than one launch can be", v.name, g);
                    // the bind block was staged before the grid was known
                    let dims = [0u32, 0, g.1, g.2];
                    // (a kernel compiled on its own gets the host copy of the block; the device copy is for debug mode)
                    if !self.lazy || self.debug { self.h2d(bind + (NBUF * 8) as u64, unsafe { std::slice::from_raw_parts(dims.as_ptr() as *const u8, 16) }); }
                    // (and in the host copy, which is what a kernel that takes the block by value gets)
                    unsafe { std::ptr::copy_nonoverlapping(dims.as_ptr() as *const u8, self.ring_host.get().0.add((bind - self.ring.get().0) as usize + NBUF * 8), 16); }
                    g
                }
            };
            if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
                // keep the log index = seq relation: record a launch that does nothing
                log.push(LogEntry { f: 0, bind, grid: (0, 0, 0), tg: v.tg });
                bind += BIND_BYTES as u64;
                continue;
            }
            let (py, pz) = parts(Some(grid));
            // what the device runs: with packing, blocks of `pack` threadgroups
            let (bx, bt) = if v.pack > 1 { (grid.0.div_ceil(v.pack), v.tg * v.pack) } else { (grid.0, v.tg) };
            for cz in 0..pz { for cy in 0..py {
                let part = (bx, (grid.1 - cy * MAX).min(MAX), (grid.2 - cz * MAX).min(MAX));
                log.push(LogEntry { f: v.f, bind, grid: part, tg: bt });
                self.launch_raw(v.f, bind, part, bt);
                st.launches += 1;
                bind += BIND_BYTES as u64;
            } }
        }
        self.stats.set(st);
        drop(log);
        self.record_mark()
    }

    /// The mark of a command buffer: an event behind its last launch (0: no events here).
    fn record_mark(&self) -> u64 {
        match self.api.events {
            Some((_, record, _)) if !self.marks.is_empty() && !self.prof => {
                let seq = self.mark_seq.get() + 1;
                check(self.vendor, "event record", unsafe { record(self.marks[seq as usize % MARKS], self.stream) });
                self.mark_seq.set(seq);
                seq
            }
            _ => 0,
        }
    }

    /// Send a command buffer as a CUDA graph (INK_GRAPH=0 switches it off). A decode step sends the same kernels in
    /// the same order for every token; what changes is the setBytes data (positions, offsets) and, every few tokens,
    /// a grid or a buffer offset. The second time a list of kernels is seen, it is recorded as a graph: one copy of
    /// the setBytes data from a fixed host region to a fixed device region, then the kernels, whose bind blocks (by
    /// value) name that region. A later command buffer with the same list of kernels copies its setBytes data into
    /// the host region, gives the nodes whose grid or bind block differs their new parameters, and sends the graph
    /// with one call. The GPU runs the kernels of a graph with less time between them than kernels launched one by
    /// one (measured: about 1.3 us per kernel on an RTX 4070 Ti).
    /// A graph is in use until its last launch is known to be complete (the host region must not change before the
    /// copy ran), so two steps in the queue use two graphs of the same list.
    /// None: not sent here (the caller launches the kernels one by one).
    fn submit_graph(&self, launches: &[Launch], blob: &[u64]) -> Option<u64> {
        const MAX: u32 = super::GRID_YZ_MAX;
        let api = self.api.graph.as_ref()?;
        if !self.lazy || !self.xall.get() || self.prof || self.debug || self.host_only_direct() || self.marks.is_empty() || launches.len() < GRAPH_MIN { return None; }
        let mix = |h: u64, w: u64| (h.rotate_left(5) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut sig = mix(0x1234_5678_9abc_def1, blob.len() as u64);
        for l in launches {
            let v = l.view();
            let g = v.grid?;                                    // (an indirect dispatch needs a wait: not for a graph)
            if g.0 == 0 || g.1 == 0 || g.2 == 0 || g.1 > MAX || g.2 > MAX { return None; }
            sig = mix(sig, v.f);
        }
        // what node i gets, for a graph whose setBytes region is at `dev`
        let node_params = |l: &Launch, dev: u64| -> (u64, NodeParams) {
            let v = l.view();
            let g = v.grid.unwrap();
            let mut p: NodeParams = [0u64; NBUF + 7];
            for k in 0..NBUF { p[k] = if v.rel & (1 << k) != 0 { dev + v.bind[k] } else { v.bind[k] }; }
            p[NBUF + 1] = g.1 as u64 | (g.2 as u64) << 32;
            p[NBUF + 3] = self.ctx;
            p[NBUF + 4] = if v.pack > 1 { v.tg as u64 | (g.0 as u64) << 32 } else { 0 };
            let (bx, bt) = if v.pack > 1 { (g.0.div_ceil(v.pack), v.tg * v.pack) } else { (g.0, v.tg) };
            p[NBUF + 5] = bx as u64 | (g.1 as u64) << 32;
            p[NBUF + 6] = g.2 as u64 | (bt as u64) << 32;
            (v.f, p)
        };
        let done = self.done_mark.get();
        let tick = self.graph_tick.get() + 1;
        self.graph_tick.set(tick);
        let mut ents = self.graphs.borrow_mut();
        let mut st = self.stats.get();
        let bytes = blob.len() * 8;
        let idx = match ents.iter().position(|e| e.sig == sig && e.last_mark <= done) {
            Some(i) => {
                let e = &mut ents[i];
                unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr() as *const u8, e.host, bytes); }
                for (k, l) in launches.iter().enumerate() {
                    let (f, mut p) = node_params(l, e.dev);
                    if p != e.cache[k] {
                        e.cache[k] = p;
                        let mut params: [*mut c_void; 1] = [p.as_mut_ptr() as *mut c_void];
                        let grid = [p[NBUF + 5] as u32, (p[NBUF + 5] >> 32) as u32, p[NBUF + 6] as u32];
                        let block = [(p[NBUF + 6] >> 32) as u32, 1, 1];
                        let rc = if self.vendor == Vendor::Hip {
                            let kp = HipKernelNodeParams { block, extra: std::ptr::null_mut(), func: f as *mut c_void, grid, params: params.as_mut_ptr(), shared: 0 };
                            unsafe { (api.set_params)(e.exec, e.nodes[k], &kp as *const _ as *const c_void) }
                        } else {
                            let kp = KernelNodeParams { func: f as *mut c_void, grid, block, shared: 0, params: params.as_mut_ptr(), extra: std::ptr::null_mut() };
                            unsafe { (api.set_params)(e.exec, e.nodes[k], &kp as *const _ as *const c_void) }
                        };
                        check(self.vendor, "graph node update", rc);
                        st.graph_updates += 1;
                    }
                }
                i
            }
            None => {
                let n_same = ents.iter().filter(|e| e.sig == sig).count();
                if n_same >= 2 { return None; }
                {
                    let mut seen = self.graph_seen.borrow_mut();
                    if seen.len() > 8192 { seen.clear(); }
                    let c = seen.entry(sig).or_insert(0);
                    // (u32::MAX: a list of kernels whose graph could not be read back)
                    if *c == u32::MAX { return None; }
                    if n_same == 0 { *c += 1; if *c < 2 { return None; } }
                }
                if ents.len() >= GRAPH_MAX {
                    // drop the graph that was used longest ago (and is not in the queue)
                    let old = ents.iter().enumerate().filter(|(_, e)| e.last_mark <= done).min_by_key(|(_, e)| e.tick).map(|(i, _)| i)?;
                    let e = ents.swap_remove(old);
                    unsafe { (api.exec_destroy)(e.exec); (api.destroy)(e.graph); (self.api.free)(e.dev); if e.pinned { (self.api.host_free)(e.host as *mut c_void); } }
                    self.forget(e.dev);
                }
                let size = ((bytes + 255) & !255).max(256);
                let dev = self.alloc(size, BufKind::Device).0;
                let (host, pinned) = self.host_ring(size);
                unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr() as *const u8, host, bytes); }
                check(self.vendor, "graph capture (begin)", unsafe { (api.begin)(self.stream, 1) });      // 1 = this thread only
                check(self.vendor, "copy to the device", unsafe { (self.api.h2d_async)(dev, host as *const c_void, bytes.max(8), self.stream) });
                let mut cache: Vec<NodeParams> = Vec::with_capacity(launches.len());
                for l in launches {
                    let (f, mut p) = node_params(l, dev);
                    let mut params: [*mut c_void; 1] = [p.as_mut_ptr() as *mut c_void];
                    let rc = unsafe { (self.api.launch)(f as *mut c_void, p[NBUF + 5] as u32, (p[NBUF + 5] >> 32) as u32, p[NBUF + 6] as u32, (p[NBUF + 6] >> 32) as u32, 1, 1, 0,
                                                        self.stream, params.as_mut_ptr(), std::ptr::null_mut()) };
                    check(self.vendor, "kernel launch (graph capture)", rc);
                    cache.push(p);
                }
                let mut graph: *mut c_void = std::ptr::null_mut();
                check(self.vendor, "graph capture (end)", unsafe { (api.end)(self.stream, &mut graph) });
                // the kernel nodes in launch order: the recorded operations are a chain (each depends on the one before)
                let mut nodes: Vec<*mut c_void> = Vec::with_capacity(launches.len());
                let mut cur = [std::ptr::null_mut::<c_void>(); 2];
                let mut n = 2usize;
                let mut ok = unsafe { (api.roots)(graph, cur.as_mut_ptr(), &mut n) } == 0 && n == 1;
                while ok {
                    let mut ty: c_int = -1;
                    if unsafe { (api.node_type)(cur[0], &mut ty) } != 0 { ok = false; break; }
                    if ty == 0 { nodes.push(cur[0]); }
                    let mut next = [std::ptr::null_mut::<c_void>(); 2];
                    let mut m = 2usize;
                    if unsafe { (api.dependents)(cur[0], next.as_mut_ptr(), &mut m) } != 0 || m > 1 { ok = false; break; }
                    if m == 0 { break; }
                    cur = next;
                }
                if !ok || nodes.len() != launches.len() {
                    // not the chain expected: run it as it was recorded this once, and launch this list one by one from now on
                    let mut exec: *mut c_void = std::ptr::null_mut();
                    check(self.vendor, "graph instantiate", unsafe { (api.inst)(&mut exec, graph, 0) });
                    check(self.vendor, "graph launch", unsafe { (api.launch)(exec, self.stream) });
                    self.graph_seen.borrow_mut().insert(sig, u32::MAX);
                    self.stats.set(st);
                    drop(ents);
                    // (the region and the graph are in use by that launch: they are left alone)
                    return Some(self.record_mark());
                }
                let mut exec: *mut c_void = std::ptr::null_mut();
                check(self.vendor, "graph instantiate", unsafe { (api.inst)(&mut exec, graph, 0) });
                st.graph_captures += 1;
                ents.push(GraphEnt { sig, graph, exec, nodes, cache, dev, host, pinned, bytes, last_mark: 0, tick });
                ents.len() - 1
            }
        };
        debug_assert!(ents[idx].bytes == bytes);
        let t0 = self.host_now();
        check(self.vendor, "graph launch", unsafe { (api.launch)(ents[idx].exec, self.stream) });
        self.host_add(0, t0);
        st.graph_launches += 1;
        st.graph_nodes += launches.len() as u64;
        self.stats.set(st);
        let mark = self.record_mark();
        ents[idx].last_mark = mark;
        ents[idx].tick = tick;
        Some(mark)
    }
    /// measurement switches that need every kernel launched by itself
    fn host_only_direct(&self) -> bool { !self.ksw.is_empty() }

    /// Wait until the launches of the command buffer with this mark have run; launches queued after it may still run.
    /// false: not possible here (no events, or kernels can report faults, which only a wait for the whole queue
    /// repairs): the caller waits for the whole queue.
    pub(crate) fn wait_mark(&self, mark: u64) -> bool {
        let Some((_, _, wait)) = self.api.events else { return false };
        if mark == 0 || self.marks.is_empty() || !self.xall.get() || self.debug { return false; }
        // (an event that a later command buffer recorded again ends later than the one asked for: still correct)
        let t0 = self.host_now();
        let rc = unsafe { wait(self.marks[mark as usize % MARKS]) };
        self.host_add(1, t0);
        check(self.vendor, "event synchronize (a kernel failed)", rc);
        self.done_mark.set(self.done_mark.get().max(mark));
        let mut st = self.stats.get();
        st.mark_waits += 1;
        self.stats.set(st);
        true
    }

    /// Wait for the queue. If a kernel reported a fault (a weight that is not on the device), repair it and run the
    /// launches again from the first one that saw the fault: every later kernel returned at once, so device state is
    /// what it was before that launch.
    fn drain(&self, fault: &mut Option<FaultHandler>) {
        loop {
            self.stream_sync();
            let mut st = self.stats.get();
            st.syncs += 1;
            self.stats.set(st);
            let Some(handler) = fault.as_mut() else { break };
            if self.xall.get() { break; }       // every expert is resident: no kernel reports a fault
            // ctx[0] = fault flag, ctx[1] = record count, ctx[2] = number + 1 of the last launch that started with the
            // flag clear (the one that faulted), ctx[4..] = records
            let mut head = [0u8; 12];
            self.d2h(self.ctx, &mut head);
            let w = |i: usize| u32::from_le_bytes([head[i * 4], head[i * 4 + 1], head[i * 4 + 2], head[i * 4 + 3]]);
            if w(0) == 0 { break; }
            let flag = w(2).max(1);
            let n = (w(1) as usize).min(CTX_WORDS - 4);
            let mut rec = vec![0u8; n * 4];
            self.d2h(self.ctx + 16, &mut rec);
            let recs: Vec<u32> = rec.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let ok = handler(self, &recs);
            if !ok { panic!("a kernel needs weights that cannot be made resident (GPU memory budget too small)"); }
            self.h2d(self.ctx, &[0u8; 8]);
            let from = (flag - 1) as usize;
            let log = self.log.borrow();
            let mut st = self.stats.get();
            st.faults += 1;
            for e in &log[from.min(log.len())..] {
                if e.f == 0 { continue; }
                self.launch_raw(e.f, e.bind, e.grid, e.tg);
                st.replayed += 1;
            }
            self.stats.set(st);
        }
    }

    fn finish_pending(&self, fault: &mut Option<FaultHandler>) {
        self.drain(fault);
        self.done_mark.set(self.mark_seq.get());
        self.log.borrow_mut().clear();
        let (r, s, _) = self.ring.get();
        self.ring.set((r, s, 0));
    }

    /// Wait until every submitted launch has run (after fault repair).
    pub(crate) fn sync(&self, fault: &mut Option<FaultHandler>) { self.finish_pending(fault); }
}

impl RawMem for CudaDrv {
    fn write(&self, dev: u64, src: &[u8]) { self.h2d(dev, src); }
    fn read(&self, dev: u64, dst: &mut [u8]) { self.d2h(dev, dst); }
}

/// `INK_KSKIP` and `INK_KNOP`: lists of `kernel` or `kernel@threads` (see `CudaDrv::kswitch`)
fn kswitch_env() -> Vec<(String, u64, u8)> {
    let mut v = Vec::new();
    for (var, how) in [("INK_KSKIP", 1u8), ("INK_KNOP", 2u8)] {
        if let Ok(list) = std::env::var(var) {
            for item in list.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
                let (name, t) = match item.split_once('@') { Some((n, t)) => (n, t.parse().expect("INK_KSKIP / INK_KNOP: kernel@threads")), None => (item, 0) };
                v.push((name.to_string(), t, how));
            }
        }
    }
    if !v.is_empty() { eprintln!("[inkling] INK_KSKIP / INK_KNOP: {} kernel(s) are not run; the output is not valid, only the timing is", v.len()); }
    v
}
