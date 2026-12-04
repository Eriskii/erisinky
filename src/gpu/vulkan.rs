//! Vulkan backend of `crate::gpu` (Linux and other non-Apple targets), with the same surface as `metal.rs`.
//!
//! ## Kernel ABI (how Metal's binding model maps onto Vulkan)
//! - Kernels are Slang compute entry points (`shaders/*.slang`) compiled to SPIR-V by `build.rs`, looked up by the
//!   Metal kernel name. Missing kernels still produce a `Pso`; dispatching one panics with "not ported".
//! - Metal `[[buffer(i)]]` is push-constant slot `i`: 8 bytes holding a device address (buffer-device-address), so
//!   kernels declare `struct PC { float* x; Args* a; ... }` with members in index order. 256 bytes = 32 slots.
//!   `Enc::buf(b, off, i)` puts `addr(b) + off` in slot `i`; `Enc::bytes(v, i)` copies `v` into the command buffer's
//!   upload arena and puts that address in slot `i` (Metal's `setBytes` semantics: captured at encode time).
//! - `Enc::dispatch(grid, tg)`: `grid` = threadgroup counts, `tg` = threads per threadgroup (1-D), passed to the shader
//!   as specialization constant 0 (`[vk::constant_id(0)] const uint TG; [numthreads(TG, 1, 1)]`). Pipelines are
//!   created lazily per `(kernel, tg)`.
//! - Subgroup size is fixed per kernel: 32 (Metal's SIMD-group width) unless the entry point has `[WaveSize(N)]`.
//! - Ordering: like Metal's concurrent dispatch, dispatches inside an encoder may overlap unless `Enc::barrier()`
//!   separates them. Each command buffer and each encoder starts with a full memory barrier (Metal orders encoders
//!   and command buffers on a queue).
//!
//! ## Memory
//! All buffers are host-visible (Metal `StorageModeShared`). A `Buf` is one allocation covered by overlapping
//! `VkBuffer` windows (ANV caps a `VkBuffer` at 4 GiB) whose device addresses are verified to be contiguous, so a
//! single base address works for buffers larger than 4 GiB. `buffer_nocopy` imports host memory
//! (`VK_EXT_external_memory_host`) and falls back to copying when the driver refuses the import.

use ash::vk::{self, Handle};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// One compiled kernel (generated table entry, see `build.rs`).
pub struct KernelDesc {
    pub variant: &'static str,
    pub name: &'static str,
    pub module: usize,
    /// fixed `[numthreads]`, or `[0, 0, 0]` when the workgroup size is the `TG` specialization constant
    pub local_size: [u32; 3],
    pub subgroup: u32,
}

mod table {
    use super::KernelDesc;
    include!(concat!(env!("OUT_DIR"), "/vk_kernels.rs"));
}

const MAX_SLOTS: usize = 32;
const PUSH_BYTES: u32 = (MAX_SLOTS * 8) as u32;
/// Window stride for buffers > 4 GiB (every window spans 2 strides, so any access of < 2 GiB lies inside one window).
const WIN_STEP: u64 = 1 << 31;
const ARENA_CHUNK: usize = 256 << 10;

/// Traits that give `Buf` and `CmdBuf` the Metal method names the engine uses (only reachable through the prelude,
/// like the objc2 traits on macOS).
pub mod prelude {
    use std::ffi::c_void;
    use std::ptr::NonNull;

    pub trait BufferApi {
        /// CPU pointer to the start of the buffer (always mapped).
        fn contents(&self) -> NonNull<c_void>;
        fn length(&self) -> usize;
    }

    #[allow(non_snake_case)]
    pub trait CommandBufferApi {
        fn commit(&self);
        fn waitUntilCompleted(&self);
        /// seconds (GPU clock) when the command buffer started / finished executing; valid after completion
        fn GPUStartTime(&self) -> f64;
        fn GPUEndTime(&self) -> f64;
    }
}
use prelude::{BufferApi, CommandBufferApi};

// ------------------------------------------------------------------------------------------------ device

struct RawChunk { mem: vk::DeviceMemory, buf: vk::Buffer, ptr: *mut u8, addr: u64, size: usize }
unsafe impl Send for RawChunk {}

/// Per-command-buffer resources, recycled once the GPU is done with them.
struct Frame {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    queries: vk::QueryPool,
    arena: Vec<(RawChunk, usize)>,
    prof_q: vk::QueryPool,          // INK_VK_PROF: a timestamp after every dispatch (null when off)
    prof_names: Vec<String>,        // kernel of each of those timestamps
}

/// INK_VK_PROF=1: time every dispatch (a timestamp after each one, which also serializes them) and accumulate per-kernel
/// GPU time; `prof_dump` prints and resets the table
fn prof() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var_os("INK_VK_PROF").is_some())
}
const PROF_CAP: u32 = 4096;
static PROF: Mutex<Vec<(String, f64, u64)>> = Mutex::new(Vec::new());

/// print the per-kernel GPU time gathered since the last call (INK_VK_PROF) under `label`, then reset it; `per` divides
/// the times (e.g. by the tokens processed)
pub fn prof_dump(label: &str, per: usize) {
    if !prof() { return; }
    Dev::get().reclaim();
    let mut t = std::mem::take(&mut *lock(&PROF));
    t.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = t.iter().map(|e| e.1).sum();
    let per = per.max(1) as f64;
    eprintln!("[prof] {label}: {:.3} ms GPU per unit (/{per}), {} kernels", total * 1e3 / per, t.len());
    for (name, sec, n) in &t {
        eprintln!("[prof] {:6.2}% {:9.3} ms/unit {:7.1} calls/unit {:8.1} us/call  {name}",
                  100.0 * sec / total, sec * 1e3 / per, *n as f64 / per, sec * 1e6 / *n as f64);
    }
}

/// INK_VK_TRACE=1: log every dispatch (kernel, threadgroup size, slot addresses, grid) to stderr
fn trace() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| std::env::var("INK_VK_TRACE").is_ok())
}

/// INK_VK_NOOP=k_a,k_b: drop the dispatches of these kernels (bisecting hangs / device losses)
fn noop(name: &str) -> bool {
    static N: OnceLock<Vec<String>> = OnceLock::new();
    N.get_or_init(|| std::env::var("INK_VK_NOOP").map(|v| v.split(',').map(str::to_string).collect()).unwrap_or_default())
        .iter().any(|n| n == name)
}

struct Dev {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    ext_host: Option<ash::ext::external_memory_host::Device>,
    queue: Mutex<vk::Queue>,
    qfam: u32,
    name: String,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pdev: vk::PhysicalDevice,
    has_budget: bool,
    max_buffer: u64,
    max_alloc: u64,
    max_groups: [u32; 3],
    import_align: usize,
    timestamp_ns: f64,
    timestamps: bool,
    cached_mem: bool,
    layout: vk::PipelineLayout,
    modules: Vec<OnceLock<vk::ShaderModule>>,
    frames: Mutex<Vec<Frame>>,
    pending: Mutex<Vec<Frame>>,
    chunks: Mutex<Vec<RawChunk>>,
}

unsafe impl Send for Dev {}
unsafe impl Sync for Dev {}

fn verbose() -> bool { std::env::var_os("INKLING_VK_VERBOSE").is_some() }

/// lock that ignores poisoning (a panic elsewhere must not turn every later lock, e.g. in a destructor, into another)
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

impl Dev {
    fn get() -> Arc<Dev> {
        static DEV: OnceLock<Arc<Dev>> = OnceLock::new();
        DEV.get_or_init(|| Arc::new(unsafe { Dev::create() })).clone()
    }

    unsafe fn create() -> Dev {
        let entry = ash::Entry::linked();
        let app = vk::ApplicationInfo::default().application_name(c"inkling").api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .expect("vkCreateInstance");

        // device: INKLING_VK_DEVICE=<index or name substring>, else the first discrete, else integrated GPU
        let pdevs = instance.enumerate_physical_devices().expect("enumerate physical devices");
        let named: Vec<(vk::PhysicalDevice, vk::PhysicalDeviceProperties)> =
            pdevs.iter().map(|&p| (p, instance.get_physical_device_properties(p))).collect();
        let dname = |p: &vk::PhysicalDeviceProperties| p.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
        let pick = match std::env::var("INKLING_VK_DEVICE") {
            Ok(sel) => named.iter().enumerate()
                .find(|(i, (_, p))| sel.parse::<usize>().ok() == Some(*i) || dname(p).to_lowercase().contains(&sel.to_lowercase()))
                .map(|(_, d)| *d),
            Err(_) => {
                let rank = |t: vk::PhysicalDeviceType| match t {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    _ => 9,
                };
                named.iter().filter(|(_, p)| p.api_version >= vk::API_VERSION_1_3 && rank(p.device_type) < 9)
                    .min_by_key(|(_, p)| rank(p.device_type)).copied()
            }
        };
        let (pdev, props) = pick.unwrap_or_else(|| panic!("no usable Vulkan 1.3 GPU (found: {:?})",
            named.iter().map(|(_, p)| dname(p)).collect::<Vec<_>>()));
        let name = dname(&props);

        // queue: prefer a compute-only family
        let qprops = instance.get_physical_device_queue_family_properties(pdev);
        let qfam = qprops.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| qprops.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .expect("no compute queue") as u32;
        let timestamps = qprops[qfam as usize].timestamp_valid_bits > 0;

        let exts: Vec<CString> = instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter()
            .filter_map(|e| e.extension_name_as_c_str().ok().map(|c| c.to_owned())).collect();
        let has = |n: &std::ffi::CStr| exts.iter().any(|e| e.as_c_str() == n);
        let mut want_exts: Vec<*const i8> = Vec::new();
        let has_host = has(ash::ext::external_memory_host::NAME);
        let has_coop = has(ash::khr::cooperative_matrix::NAME);
        let has_budget = has(ash::ext::memory_budget::NAME);
        let has_fatomic = has(ash::ext::shader_atomic_float::NAME);
        for (on, n) in [(has_host, ash::ext::external_memory_host::NAME), (has_coop, ash::khr::cooperative_matrix::NAME),
                        (has_budget, ash::ext::memory_budget::NAME), (has_fatomic, ash::ext::shader_atomic_float::NAME)] {
            if on { want_exts.push(n.as_ptr()); }
        }

        // features: query what's there, require the core set, enable the optional ones that exist
        let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut scoop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut sfat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        {
            let mut q = vk::PhysicalDeviceFeatures2::default().push_next(&mut s11).push_next(&mut s12).push_next(&mut s13);
            if has_coop { q = q.push_next(&mut scoop); }
            if has_fatomic { q = q.push_next(&mut sfat); }
            instance.get_physical_device_features2(pdev, &mut q);
        }
        let sup = instance.get_physical_device_features(pdev);
        let req = |ok: u32, what: &str| assert!(ok != 0, "Vulkan device {name} lacks required feature {what}");
        req(sup.shader_int64, "shaderInt64");
        req(sup.shader_int16, "shaderInt16");
        req(s11.storage_buffer16_bit_access, "storageBuffer16BitAccess");
        req(s11.variable_pointers, "variablePointers");   // threadgroup pointers in the translated Metal kernels
        req(s12.buffer_device_address, "bufferDeviceAddress");
        req(s12.shader_int8, "shaderInt8");
        req(s12.shader_float16, "shaderFloat16");
        req(s12.storage_buffer8_bit_access, "storageBuffer8BitAccess");
        req(s13.synchronization2, "synchronization2");
        req(s13.subgroup_size_control, "subgroupSizeControl");
        req(s13.compute_full_subgroups, "computeFullSubgroups");

        let feats = vk::PhysicalDeviceFeatures::default().shader_int64(true).shader_int16(true);
        let mut e11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true)
            .variable_pointers(true)
            .variable_pointers_storage_buffer(s11.variable_pointers_storage_buffer != 0)
            .uniform_and_storage_buffer16_bit_access(s11.uniform_and_storage_buffer16_bit_access != 0);
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .shader_int8(true)
            .shader_float16(true)
            .storage_buffer8_bit_access(true)
            .uniform_and_storage_buffer8_bit_access(s12.uniform_and_storage_buffer8_bit_access != 0)
            .scalar_block_layout(s12.scalar_block_layout != 0)
            .vulkan_memory_model(s12.vulkan_memory_model != 0)
            .vulkan_memory_model_device_scope(s12.vulkan_memory_model_device_scope != 0)
            .shader_buffer_int64_atomics(s12.shader_buffer_int64_atomics != 0)
            .shader_shared_int64_atomics(s12.shader_shared_int64_atomics != 0)
            .host_query_reset(s12.host_query_reset != 0);
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .maintenance4(s13.maintenance4 != 0)
            .shader_integer_dot_product(s13.shader_integer_dot_product != 0);
        let mut ecoop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(scoop.cooperative_matrix != 0);
        let mut efat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
            .shader_buffer_float32_atomics(sfat.shader_buffer_float32_atomics != 0)
            .shader_buffer_float32_atomic_add(sfat.shader_buffer_float32_atomic_add != 0)
            .shader_shared_float32_atomics(sfat.shader_shared_float32_atomics != 0)
            .shader_shared_float32_atomic_add(sfat.shader_shared_float32_atomic_add != 0);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(feats)
            .push_next(&mut e11).push_next(&mut e12).push_next(&mut e13);
        if has_coop { f2 = f2.push_next(&mut ecoop); }
        if has_fatomic { f2 = f2.push_next(&mut efat); }
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&want_exts).push_next(&mut f2);
        let device = instance.create_device(pdev, &dci, None).expect("vkCreateDevice");
        let queue = device.get_device_queue(qfam, 0);
        let ext_host = has_host.then(|| ash::ext::external_memory_host::Device::new(&instance, &device));

        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m4);
            if has_host { p2 = p2.push_next(&mut host_props); }
            instance.get_physical_device_properties2(pdev, &mut p2);
        }
        let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m3);
            instance.get_physical_device_properties2(pdev, &mut p2);
        }
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let range = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PUSH_BYTES);
        assert!(props.limits.max_push_constants_size >= PUSH_BYTES, "need {PUSH_BYTES} bytes of push constants");
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(std::slice::from_ref(&range)), None)
            .expect("pipeline layout");
        let cached_mem = std::env::var("INKLING_VK_MEM").map_or(true, |v| v != "wc");

        let dev = Dev {
            _entry: entry, instance, device, ext_host,
            queue: Mutex::new(queue), qfam, name, mem_props, pdev, has_budget,
            max_buffer: m4.max_buffer_size.max(1 << 30),
            max_alloc: m3.max_memory_allocation_size,
            max_groups: props.limits.max_compute_work_group_count,
            import_align: (host_props.min_imported_host_pointer_alignment as usize).max(4096),
            timestamp_ns: props.limits.timestamp_period as f64, timestamps,
            cached_mem, layout,
            modules: (0..table::MODULES.len()).map(|_| OnceLock::new()).collect(),
            frames: Mutex::new(Vec::new()), pending: Mutex::new(Vec::new()), chunks: Mutex::new(Vec::new()),
        };
        if verbose() {
            eprintln!("[vulkan] {} | queue family {qfam} | max buffer {:.2} GiB, max allocation {:.2} GiB | host import: {} | coopmat: {} | {} kernels in {} modules",
                dev.name, dev.max_buffer as f64 / (1u64 << 30) as f64, dev.max_alloc as f64 / (1u64 << 30) as f64,
                has_host, scoop.cooperative_matrix != 0, table::KERNELS.len(), table::MODULES.len());
            if has_coop {
                let ci = ash::khr::cooperative_matrix::Instance::new(&dev._entry, &dev.instance);
                if let Ok(cms) = ci.get_physical_device_cooperative_matrix_properties(pdev) {
                    for c in cms {
                        eprintln!("[vulkan]   coopmat M{} N{} K{} A={:?} B={:?} C={:?} R={:?} scope={:?}",
                            c.m_size, c.n_size, c.k_size, c.a_type, c.b_type, c.c_type, c.result_type, c.scope);
                    }
                }
            }
        }
        dev
    }

    /// memory type index: must have `need`, prefer as many of `want` as possible
    fn mem_type(&self, bits: u32, need: vk::MemoryPropertyFlags, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count)
            .filter(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(need))
            .max_by_key(|&i| (self.mem_props.memory_types[i as usize].property_flags & want).as_raw().count_ones())
    }

    fn host_flags(&self) -> (vk::MemoryPropertyFlags, vk::MemoryPropertyFlags) {
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut want = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        if self.cached_mem { want |= vk::MemoryPropertyFlags::HOST_CACHED; }
        (need, want)
    }

    fn module(&self, i: usize) -> vk::ShaderModule {
        *self.modules[i].get_or_init(|| unsafe {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(table::MODULES[i])).expect("bad SPIR-V");
            self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("shader module")
        })
    }

    /// Buffer windows over `[0, len)` of `mem` (bound at `k * WIN_STEP`) plus the base device address; panics if
    /// the driver didn't give the windows contiguous addresses.
    unsafe fn windows(&self, len: u64, external: bool) -> (Vec<vk::Buffer>, Vec<vk::MemoryRequirements>) {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let win_max = self.max_buffer.min(2 * WIN_STEP) & !4095;
        let n = if len <= win_max { 1 } else { (len - win_max).div_ceil(WIN_STEP) as usize + 1 };
        let mut bufs = Vec::with_capacity(n);
        let mut reqs = Vec::with_capacity(n);
        for k in 0..n {
            let off = k as u64 * WIN_STEP;
            let size = (len - off).min(win_max);
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut ci = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
            if external { ci = ci.push_next(&mut ext); }
            let b = self.device.create_buffer(&ci, None).expect("vkCreateBuffer");
            reqs.push(self.device.get_buffer_memory_requirements(b));
            bufs.push(b);
        }
        (bufs, reqs)
    }

    unsafe fn bind_windows(&self, bufs: &[vk::Buffer], mem: vk::DeviceMemory) -> u64 {
        let mut base = 0;
        for (k, &b) in bufs.iter().enumerate() {
            self.device.bind_buffer_memory(b, mem, k as u64 * WIN_STEP).expect("vkBindBufferMemory");
            let a = self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b));
            if k == 0 { base = a; } else {
                assert_eq!(a, base + k as u64 * WIN_STEP, "Vulkan driver gave non-contiguous device addresses within one allocation");
            }
        }
        base
    }

    unsafe fn alloc(&self, size: u64, type_index: u32, import: Option<*mut c_void>) -> Result<vk::DeviceMemory, vk::Result> {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(type_index).push_next(&mut flags);
        if let Some(p) = import { imp = imp.host_pointer(p); ai = ai.push_next(&mut imp); }
        self.device.allocate_memory(&ai, None)
    }

    fn raw_chunk(&self, size: usize) -> RawChunk {
        unsafe {
            let (bufs, reqs) = self.windows(size as u64, false);
            assert_eq!(bufs.len(), 1);
            let (need, want) = self.host_flags();
            let t = self.mem_type(reqs[0].memory_type_bits, need, want).expect("no host-visible memory type");
            let mem = self.alloc(reqs[0].size, t, None).expect("arena allocation");
            let addr = self.bind_windows(&bufs, mem);
            let ptr = self.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("map") as *mut u8;
            RawChunk { mem, buf: bufs[0], ptr, addr, size }
        }
    }

    fn new_frame(&self) -> Frame {
        unsafe {
            let pool = self.device.create_command_pool(&vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.qfam).flags(vk::CommandPoolCreateFlags::TRANSIENT), None).expect("command pool");
            let cb = self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
                .command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).expect("command buffer")[0];
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            let queries = self.device.create_query_pool(&vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP).query_count(2), None).expect("query pool");
            let prof_q = if prof() {
                self.device.create_query_pool(&vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP).query_count(PROF_CAP), None).expect("query pool")
            } else { vk::QueryPool::null() };
            Frame { pool, cb, fence, queries, arena: Vec::new(), prof_q, prof_names: Vec::new() }
        }
    }

    /// a frame (pooled or new) whose command buffer is recording: full barrier (orders it after all earlier submissions to
    /// the queue) and the start timestamp written
    fn begin_frame(&self) -> Frame {
        let mut f = lock(&self.frames).pop().unwrap_or_else(|| self.new_frame());
        unsafe {
            self.device.begin_command_buffer(f.cb, &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin command buffer");
            self.device.cmd_reset_query_pool(f.cb, f.queries, 0, 2);
            self.full_barrier(f.cb);
            self.device.cmd_write_timestamp2(f.cb, vk::PipelineStageFlags2::TOP_OF_PIPE, f.queries, 0);
            if prof() {
                self.device.cmd_reset_query_pool(f.cb, f.prof_q, 0, PROF_CAP);
                self.device.cmd_write_timestamp2(f.cb, vk::PipelineStageFlags2::ALL_COMMANDS, f.prof_q, 0);
                f.prof_names.clear();
            }
        }
        f
    }

    /// end a frame's command buffer (end timestamp) and submit it, signaling its fence
    fn submit_frame(&self, f: &Frame, last: bool) {
        unsafe {
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            if last { self.barrier(f.cb, S::ALL_COMMANDS, A::MEMORY_WRITE, S::HOST, A::HOST_READ | A::HOST_WRITE); }
            self.device.cmd_write_timestamp2(f.cb, S::ALL_COMMANDS, f.queries, 1);
            self.device.end_command_buffer(f.cb).expect("end command buffer");
            let cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(f.cb)];
            let si = [vk::SubmitInfo2::default().command_buffer_infos(&cbi)];
            let q = lock(&self.queue);
            self.device.queue_submit2(*q, &si, f.fence).expect("vkQueueSubmit2");
        }
    }

    /// INK_VK_PROF: add a finished frame's dispatch times to the table (an unsubmitted frame's queries are not ready)
    fn prof_take(&self, f: &mut Frame) {
        let n = f.prof_names.len();
        if n == 0 || !self.timestamps { return; }
        let mut ts = vec![0u64; n + 1];
        let ok = unsafe { self.device.get_query_pool_results(f.prof_q, 0, &mut ts, vk::QueryResultFlags::TYPE_64) }.is_ok();
        let names = std::mem::take(&mut f.prof_names);
        if !ok { return; }
        let s = self.timestamp_ns * 1e-9;
        let mut tab = lock(&PROF);
        for (i, name) in names.into_iter().enumerate() {
            let dt = ts[i + 1].saturating_sub(ts[i]) as f64 * s;
            match tab.iter_mut().find(|e| e.0 == name) {
                Some(e) => { e.1 += dt; e.2 += 1; }
                None => tab.push((name, dt, 1)),
            }
        }
    }

    fn recycle(&self, mut f: Frame) {
        if prof() { self.prof_take(&mut f); }
        let ok = unsafe {
            self.device.reset_command_pool(f.pool, vk::CommandPoolResetFlags::empty()).is_ok()
                && self.device.reset_fences(&[f.fence]).is_ok()
        };
        if !ok { return; } // device lost: leak the frame rather than reuse it
        let mut chunks = lock(&self.chunks);
        for (c, _) in f.arena.drain(..) {
            if c.size == ARENA_CHUNK { chunks.push(c) } else { unsafe { self.free_chunk(c) } }
        }
        drop(chunks);
        lock(&self.frames).push(f);
    }

    unsafe fn free_chunk(&self, c: RawChunk) {
        self.device.destroy_buffer(c.buf, None);
        self.device.free_memory(c.mem, None);
    }

    /// recycle frames of dropped-but-still-running command buffers whose fences have signaled
    fn reclaim(&self) {
        let done: Vec<Frame> = {
            let mut p = lock(&self.pending);
            let (done, busy): (Vec<Frame>, Vec<Frame>) =
                p.drain(..).partition(|f| unsafe { self.device.get_fence_status(f.fence) }.unwrap_or(true));
            *p = busy;
            done
        };
        for f in done { self.recycle(f); }
    }

    unsafe fn barrier(&self, cb: vk::CommandBuffer, src: vk::PipelineStageFlags2, src_a: vk::AccessFlags2,
                      dst: vk::PipelineStageFlags2, dst_a: vk::AccessFlags2) {
        let mb = [vk::MemoryBarrier2::default().src_stage_mask(src).src_access_mask(src_a).dst_stage_mask(dst).dst_access_mask(dst_a)];
        self.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
    }

    /// everything before (earlier submissions, earlier encoders) -> compute/indirect reads and writes
    /// (host writes are made visible by the queue submission itself)
    unsafe fn full_barrier(&self, cb: vk::CommandBuffer) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        self.barrier(cb, S::ALL_COMMANDS, A::MEMORY_WRITE,
                     S::COMPUTE_SHADER | S::DRAW_INDIRECT, A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ);
    }
}

// ------------------------------------------------------------------------------------------------ buffers

struct BufInner {
    dev: Arc<Dev>,
    mem: vk::DeviceMemory,
    windows: Vec<vk::Buffer>,
    addr: u64,
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for BufInner {}
unsafe impl Sync for BufInner {}

impl Drop for BufInner {
    fn drop(&mut self) {
        unsafe {
            for &b in &self.windows { self.dev.device.destroy_buffer(b, None); }
            self.dev.device.free_memory(self.mem, None);
        }
    }
}

/// A GPU buffer, always CPU-mapped (Metal `StorageModeShared`).
#[derive(Clone)]
pub struct Buf(Arc<BufInner>);

impl Buf {
    /// device address of byte 0
    pub fn gpu_address(&self) -> u64 { self.0.addr }
    /// the window holding `[off, off + 1)` and the offset into it (for APIs that take a `VkBuffer`)
    fn window(&self, off: usize) -> (vk::Buffer, u64) {
        let k = (off as u64 / WIN_STEP).min(self.0.windows.len() as u64 - 1);
        (self.0.windows[k as usize], off as u64 - k * WIN_STEP)
    }
}

impl BufferApi for Buf {
    fn contents(&self) -> NonNull<c_void> { NonNull::new(self.0.ptr as *mut c_void).unwrap() }
    fn length(&self) -> usize { self.0.len }
}

impl std::fmt::Debug for Buf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buf({:#x}, {} bytes)", self.0.addr, self.0.len)
    }
}

// ------------------------------------------------------------------------------------------------ kernels

pub struct Kernel {
    dev: Arc<Dev>,
    name: String,
    desc: Option<&'static KernelDesc>,
    entry: CString,
    pipes: Mutex<Vec<(u32, vk::Pipeline)>>,
}

impl Drop for Kernel {
    fn drop(&mut self) {
        for (_, p) in lock(&self.pipes).drain(..) { unsafe { self.dev.device.destroy_pipeline(p, None) } }
    }
}

impl Kernel {
    fn pipeline(&self, tg: u32) -> vk::Pipeline {
        let desc = self.desc.unwrap_or_else(|| panic!("kernel `{}` is not ported to the Vulkan backend yet", self.name));
        if desc.local_size[0] != 0 {
            assert!(desc.local_size == [tg, 1, 1], "kernel `{}` is compiled with [numthreads{:?}] but was dispatched with {tg} threads per threadgroup",
                self.name, desc.local_size);
        }
        let mut pipes = self.pipes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, p)) = pipes.iter().find(|(t, _)| *t == tg) { return p; }
        let dev = &self.dev;
        let p = unsafe {
            let map = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4)];
            let data = tg.to_ne_bytes();
            let spec = vk::SpecializationInfo::default().map_entries(&map).data(&data);
            let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(desc.subgroup);
            let flags = if tg % desc.subgroup == 0 { vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS } else { vk::PipelineShaderStageCreateFlags::empty() };
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE)
                .module(dev.module(desc.module)).name(&self.entry).specialization_info(&spec).flags(flags).push_next(&mut sg);
            // DISPATCH_BASE: grids beyond the device's per-dimension workgroup-count limits are split (Enc::dispatch)
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(dev.layout)
                .flags(vk::PipelineCreateFlags::DISPATCH_BASE);
            dev.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
                .unwrap_or_else(|(_, e)| panic!("pipeline for `{}` (tg {tg}): {e}", self.name))[0]
        };
        pipes.push((tg, p));
        p
    }
}

/// A kernel by name (Metal's pipeline state); `(kernel, tg)` pipelines are created on first dispatch.
#[derive(Clone)]
pub struct Pso(Arc<Kernel>);

impl Pso {
    pub fn name(&self) -> &str { &self.0.name }
    pub fn is_ported(&self) -> bool { self.0.desc.is_some() }
}

// ------------------------------------------------------------------------------------------------ GPU

pub struct Gpu {
    dev: Arc<Dev>,
    variant: &'static str,
    psos: Mutex<HashMap<String, Pso>>,
}

impl Gpu {
    /// `src` is the Metal source the macOS backend compiles; here it only selects the SPIR-V variant
    /// (a leading `#define KV8 1` picks the `kv8` build of the shaders).
    pub fn new(src: &str, kernels: &[&str]) -> Gpu {
        let variant = if src.starts_with("#define KV8") { "kv8" } else { "" };
        let g = Gpu { dev: Dev::get(), variant, psos: Default::default() };
        let missing: Vec<&str> = kernels.iter().copied().filter(|k| !g.pso(k).is_ported()).collect();
        if verbose() && !missing.is_empty() {
            eprintln!("[vulkan] {} of {} kernels not ported yet: {}", missing.len(), kernels.len(), missing.join(" "));
        }
        g
    }

    /// Kernels of an auxiliary library (all kernel names are unique across `shaders/*.slang`).
    pub fn compile_lib(&self, _src: &str, kernels: &[&str]) -> HashMap<String, Pso> {
        kernels.iter().map(|&k| (k.to_string(), self.lookup("", k))).collect()
    }

    fn lookup(&self, variant: &str, name: &str) -> Pso {
        let desc = table::KERNELS.iter().find(|k| k.variant == variant && k.name == name)
            .or_else(|| table::KERNELS.iter().find(|k| k.variant.is_empty() && k.name == name));
        Pso(Arc::new(Kernel { dev: self.dev.clone(), name: name.to_string(), desc,
            entry: CString::new(name).unwrap(), pipes: Mutex::new(Vec::new()) }))
    }

    /// pipeline state by kernel name
    pub fn pso(&self, name: &str) -> Pso {
        if let Some(p) = self.psos.lock().unwrap_or_else(|e| e.into_inner()).get(name) { return p.clone(); }
        let p = self.lookup(self.variant, name);
        self.psos.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), p.clone());
        p
    }

    pub fn buffer(&self, len: usize) -> Buf {
        let len = len.max(16);
        let dev = &self.dev;
        unsafe {
            let (bufs, reqs) = dev.windows(len as u64, false);
            let (need, want) = dev.host_flags();
            let bits = reqs.iter().fold(!0u32, |b, r| b & r.memory_type_bits);
            let t = dev.mem_type(bits, need, want).expect("no host-visible device memory type");
            let size = reqs.iter().enumerate().map(|(k, r)| k as u64 * WIN_STEP + r.size).max().unwrap();
            let mem = dev.alloc(size, t, None)
                .unwrap_or_else(|e| panic!("allocating a {:.1} MiB GPU buffer failed: {e}", len as f64 / 1048576.0));
            let addr = dev.bind_windows(&bufs, mem);
            let ptr = dev.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("vkMapMemory") as *mut u8;
            Buf(Arc::new(BufInner { dev: dev.clone(), mem, windows: bufs, addr, ptr, len }))
        }
    }

    pub fn buffer_with(&self, data: &[u8]) -> Buf {
        let b = self.buffer(data.len());
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.0.ptr, data.len()); }
        b
    }

    /// Wrap existing page-aligned memory (e.g. an mmapped model file) without copying when the driver can import
    /// it (`VK_EXT_external_memory_host`); otherwise copy it into a new buffer.
    pub fn buffer_nocopy(&self, ptr: *mut u8, len: usize) -> Buf {
        match unsafe { self.try_import(ptr, len) } {
            Ok(b) => b,
            Err(why) => {
                if verbose() { eprintln!("[vulkan] host-pointer import of {:.2} GiB failed ({why}); copying", len as f64 / (1u64 << 30) as f64); }
                let b = self.buffer(len);
                let t = std::time::Instant::now();
                // file-backed (e.g. the mmapped GGUF): parallel pread, ~4-6x faster than faulting through the mapping
                let how = match mapped_file(ptr, len) {
                    Some((path, off)) if parallel_pread(&path, off, b.0.ptr, len).is_ok() => "pread",
                    _ => { parallel_copy(b.0.ptr, ptr, len); "memcpy" }
                };
                if verbose() { eprintln!("[vulkan] loaded {:.2} GiB by {how} in {:.2?}", len as f64 / (1u64 << 30) as f64, t.elapsed()); }
                b
            }
        }
    }

    /// Import host memory without copying (diagnostics; `buffer_nocopy` falls back to a copy when this fails).
    pub fn import_host(&self, ptr: *mut u8, len: usize) -> Result<Buf, String> { unsafe { self.try_import(ptr, len) } }

    unsafe fn try_import(&self, ptr: *mut u8, len: usize) -> Result<Buf, String> {
        let dev = &self.dev;
        let ext = dev.ext_host.as_ref().ok_or("VK_EXT_external_memory_host unavailable")?;
        if ptr as usize % dev.import_align != 0 || len % dev.import_align != 0 {
            return Err(format!("pointer/length not {}-aligned", dev.import_align));
        }
        if len as u64 > dev.max_alloc { return Err("larger than maxMemoryAllocationSize".into()); }
        if !host_range_writable(ptr, len) {
            // importing read-only pages (e.g. a PROT_READ file mapping) makes ANV/xe report VK_ERROR_DEVICE_LOST
            return Err("memory is not mapped writable".into());
        }
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        (ext.fp().get_memory_host_pointer_properties_ext)(dev.device.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            ptr as *const c_void, &mut hp)
            .result().map_err(|e| format!("vkGetMemoryHostPointerPropertiesEXT: {e}"))?;
        let (bufs, reqs) = dev.windows(len as u64, true);
        let cleanup = |bufs: &[vk::Buffer]| for &b in bufs { dev.device.destroy_buffer(b, None) };
        let bits = reqs.iter().fold(hp.memory_type_bits, |b, r| b & r.memory_type_bits);
        let Some(t) = dev.mem_type(bits, vk::MemoryPropertyFlags::HOST_VISIBLE, vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
            cleanup(&bufs);
            return Err(format!("no compatible memory type (host pointer bits {:#x})", hp.memory_type_bits));
        };
        let mem = match dev.alloc(len as u64, t, Some(ptr as *mut c_void)) {
            Ok(m) => m,
            Err(e) => { cleanup(&bufs); return Err(format!("vkAllocateMemory(import): {e}")); }
        };
        let addr = dev.bind_windows(&bufs, mem);
        Ok(Buf(Arc::new(BufInner { dev: dev.clone(), mem, windows: bufs, addr, ptr, len })))
    }

    pub fn cmd(&self) -> CmdBuf {
        let dev = &self.dev;
        dev.reclaim();
        let f = dev.begin_frame();
        CmdBuf(Arc::new(CmdInner { dev: dev.clone(), cb: AtomicU64::new(f.cb.as_raw()), frame: Mutex::new(Some(f)),
                                   done: Mutex::new(Vec::new()), ndisp: AtomicUsize::new(0), st: Mutex::new(CmdState::default()) }))
    }

    /// Bytes the GPU can use before performance suffers (Metal's `recommendedMaxWorkingSetSize`): the device-local
    /// heap's budget (`VK_EXT_memory_budget`), else 3/4 of the heap.
    pub fn recommended_max_working_set(&self) -> u64 {
        let dev = &self.dev;
        let heap = (0..dev.mem_props.memory_heap_count as usize)
            .filter(|&i| dev.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|&i| dev.mem_props.memory_heaps[i].size).unwrap_or(0);
        if dev.has_budget {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            unsafe { dev.instance.get_physical_device_memory_properties2(dev.pdev, &mut p) };
            if b.heap_budget[heap] > 0 { return b.heap_budget[heap]; }
        }
        dev.mem_props.memory_heaps[heap].size / 4 * 3
    }

    /// Largest single `Buf` (one allocation; windows hide the per-`VkBuffer` limit).
    pub fn max_buffer_length(&self) -> u64 { self.dev.max_alloc }

    pub fn device_name(&self) -> String { self.dev.name.clone() }
}

/// Is every page of `[ptr, ptr + len)` mapped read-write (per `/proc/self/maps`)?
fn host_range_writable(ptr: *const u8, len: usize) -> bool {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else { return false };
    let (mut cur, end) = (ptr as usize, ptr as usize + len);
    for line in maps.lines() {
        let mut it = line.split_whitespace();
        let (Some(range), Some(perms)) = (it.next(), it.next()) else { continue };
        let Some((a, b)) = range.split_once('-') else { continue };
        let (Ok(a), Ok(b)) = (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16)) else { continue };
        if b <= cur { continue; }
        if a > cur || !perms.starts_with("rw") { return false; }
        cur = b;
        if cur >= end { return true; }
    }
    false
}

/// The file behind the single mapping that covers `[ptr, ptr + len)`: (path, file offset of `ptr`).
fn mapped_file(ptr: *const u8, len: usize) -> Option<(String, u64)> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let (lo, hi) = (ptr as usize, ptr as usize + len);
    maps.lines().find_map(|line| {
        let mut it = line.split_whitespace();
        let (a, b) = it.next()?.split_once('-')?;
        let (a, b) = (usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?);
        if !(a <= lo && hi <= b) { return None; }
        let off = u64::from_str_radix(it.nth(1)?, 16).ok()?;
        let path = &line[line.find('/')?..];
        (!path.ends_with(" (deleted)")).then(|| (path.to_string(), off + (lo - a) as u64))
    })
}

/// read `len` bytes of `path` at `off` into `dst` with a few threads; bytes past EOF stay as they are (zero)
fn parallel_pread(path: &str, off: u64, dst: *mut u8, len: usize) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::File::open(path)?;
    let len = len.min(f.metadata()?.len().saturating_sub(off) as usize);
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = len.div_ceil(n).next_multiple_of(1 << 20);
    let d = dst as usize;
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..n).filter(|i| i * per < len).map(|i| {
            let f = &f;
            sc.spawn(move || -> std::io::Result<()> {
                let (mut pos, end) = (i * per, ((i + 1) * per).min(len));
                while pos < end {
                    let m = (end - pos).min(64 << 20);
                    let buf = unsafe { std::slice::from_raw_parts_mut((d + pos) as *mut u8, m) };
                    let got = f.read_at(buf, off + pos as u64)?;
                    if got == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
                    pos += got;
                }
                Ok(())
            })
        }).collect();
        hs.into_iter().try_for_each(|h| h.join().unwrap())
    })
}

/// memcpy with a few threads (page faults on a cold mmap dominate a single-threaded copy)
fn parallel_copy(dst: *mut u8, src: *const u8, len: usize) {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = len.div_ceil(n).next_multiple_of(1 << 20);
    let (d, s) = (dst as usize, src as usize);
    std::thread::scope(|sc| {
        for i in 0..n {
            let off = i * per;
            if off >= len { break; }
            let m = per.min(len - off);
            sc.spawn(move || unsafe { std::ptr::copy_nonoverlapping((s + off) as *const u8, (d + off) as *mut u8, m) });
        }
    });
}

// ------------------------------------------------------------------------------------------------ command buffers

#[derive(Default)]
struct CmdState { committed: bool, completed: bool, times: Option<(f64, f64)> }

/// A command buffer is a sequence of segments (frames): long encoders are cut at barriers into several submissions
/// (`split_after`), because GPU drivers kill a single submission that runs for more than a few seconds (xe: 5 s) - a long
/// prefill chunk is one Metal command buffer. Each segment starts with a full barrier, which orders it after everything
/// submitted to the queue before it, so the split is invisible to the kernels.
struct CmdInner {
    dev: Arc<Dev>,
    cb: AtomicU64,                  // the recording segment's VkCommandBuffer
    frame: Mutex<Option<Frame>>,    // the recording (after commit: the last) segment
    done: Mutex<Vec<Frame>>,        // earlier segments, already submitted
    ndisp: AtomicUsize,             // dispatches recorded in the current segment
    st: Mutex<CmdState>,
}

/// dispatches after which an encoder barrier ends the segment (INK_VK_SPLIT; 0 = never)
fn split_after() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("INK_VK_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}

impl CmdInner {
    #[inline] fn cb(&self) -> vk::CommandBuffer { vk::CommandBuffer::from_raw(self.cb.load(Ordering::Relaxed)) }

    /// submit the recording segment and continue in a new one; returns true if it did
    fn maybe_split(&self) -> bool {
        let n = split_after();
        if n == 0 || self.ndisp.load(Ordering::Relaxed) < n { return false; }
        let mut cur = lock(&self.frame);
        let f = cur.take().unwrap();
        self.dev.submit_frame(&f, false);
        lock(&self.done).push(f);
        let nf = self.dev.begin_frame();
        self.cb.store(nf.cb.as_raw(), Ordering::Relaxed);
        *cur = Some(nf);
        self.ndisp.store(0, Ordering::Relaxed);
        true
    }

    /// `n` bytes of upload space (16-byte aligned) for `Enc::bytes`: (CPU pointer, device address)
    fn arena(&self, n: usize) -> (*mut u8, u64) {
        let mut fr = self.frame.lock().unwrap_or_else(|e| e.into_inner());
        let f = fr.as_mut().unwrap();
        let n16 = n.next_multiple_of(16);
        if let Some((c, used)) = f.arena.last_mut() {
            if *used + n16 <= c.size {
                let r = unsafe { (c.ptr.add(*used), c.addr + *used as u64) };
                *used += n16;
                return r;
            }
        }
        let c = if n16 <= ARENA_CHUNK {
            self.dev.chunks.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_else(|| self.dev.raw_chunk(ARENA_CHUNK))
        } else {
            self.dev.raw_chunk(n16.next_multiple_of(4096))
        };
        let r = (c.ptr, c.addr);
        f.arena.push((c, n16));
        r
    }
}

impl Drop for CmdInner {
    fn drop(&mut self) {
        let running = |f: &Frame| !unsafe { self.dev.device.get_fence_status(f.fence) }.unwrap_or(true);
        // earlier segments were submitted when they were cut; the last one only if the buffer was committed
        let in_flight = { let st = lock(&self.st); st.committed && !st.completed };
        for f in lock(&self.done).drain(..) {
            if running(&f) { lock(&self.dev.pending).push(f) } else { self.dev.recycle(f) }
        }
        if let Some(f) = lock(&self.frame).take() {
            if in_flight && running(&f) { lock(&self.dev.pending).push(f) } else { self.dev.recycle(f) }
        }
    }
}

/// A command buffer (Metal's `MTLCommandBuffer` with unretained references: keep buffers alive until it completes).
#[derive(Clone)]
pub struct CmdBuf(Arc<CmdInner>);

impl CommandBufferApi for CmdBuf {
    fn commit(&self) {
        let c = &self.0;
        let mut st = lock(&c.st);
        assert!(!st.committed, "command buffer committed twice");
        c.dev.submit_frame(lock(&c.frame).as_ref().unwrap(), true);
        st.committed = true;
    }

    fn waitUntilCompleted(&self) {
        let c = &self.0;
        let mut st = lock(&c.st);
        assert!(st.committed, "waitUntilCompleted on a command buffer that was never committed");
        if st.completed { return; }
        let done = lock(&c.done);
        let fr = lock(&c.frame);
        let last = fr.as_ref().unwrap();
        let fences: Vec<vk::Fence> = done.iter().chain(std::iter::once(last)).map(|f| f.fence).collect();
        unsafe { c.dev.device.wait_for_fences(&fences, true, u64::MAX) }.expect("vkWaitForFences (device lost?)");
        st.completed = true;
        if c.dev.timestamps {
            let first = done.first().unwrap_or(last);
            let (mut t0, mut t1) = ([0u64; 2], [0u64; 2]);
            let ok = unsafe {
                c.dev.device.get_query_pool_results(first.queries, 0, &mut t0, vk::QueryResultFlags::TYPE_64).is_ok()
                    && c.dev.device.get_query_pool_results(last.queries, 0, &mut t1, vk::QueryResultFlags::TYPE_64).is_ok()
            };
            if ok {
                let s = c.dev.timestamp_ns * 1e-9;
                st.times = Some((t0[0] as f64 * s, t1[1] as f64 * s));
            }
        }
    }

    fn GPUStartTime(&self) -> f64 { self.0.st.lock().unwrap_or_else(|e| e.into_inner()).times.map_or(0.0, |t| t.0) }
    fn GPUEndTime(&self) -> f64 { self.0.st.lock().unwrap_or_else(|e| e.into_inner()).times.map_or(0.0, |t| t.1) }
}

// ------------------------------------------------------------------------------------------------ encoder

struct EncState { pso: Option<Pso>, bound: vk::Pipeline, slots: [u64; MAX_SLOTS], nslots: usize }

/// A compute encoder over a command buffer (Metal's concurrent `MTLComputeCommandEncoder`).
pub struct Enc {
    cmd: Arc<CmdInner>,
    st: RefCell<EncState>,
}

impl Enc {
    pub fn new(cb: &CmdBuf) -> Enc {
        assert!(!cb.0.st.lock().unwrap_or_else(|e| e.into_inner()).committed, "encoding into a committed command buffer");
        unsafe { cb.0.dev.full_barrier(cb.0.cb()) };
        Enc { cmd: cb.0.clone(), st: RefCell::new(EncState { pso: None, bound: vk::Pipeline::null(), slots: [0; MAX_SLOTS], nslots: 0 }) }
    }

    #[inline] pub fn pso(&self, p: &Pso) { self.st.borrow_mut().pso = Some(p.clone()); }

    #[inline] pub fn buf(&self, b: &Buf, off: usize, idx: usize) { self.slot(idx, b.0.addr + off as u64); }

    #[inline] pub fn bytes<T>(&self, v: &T, idx: usize) {
        self.raw_bytes(v as *const T as *const u8, std::mem::size_of::<T>(), idx);
    }

    #[inline] pub fn bytes_slice<T>(&self, v: &[T], idx: usize) {
        self.raw_bytes(v.as_ptr() as *const u8, std::mem::size_of_val(v), idx);
    }

    fn raw_bytes(&self, p: *const u8, n: usize, idx: usize) {
        let (dst, addr) = self.cmd.arena(n.max(4));
        unsafe { std::ptr::copy_nonoverlapping(p, dst, n) };
        self.slot(idx, addr);
    }

    #[inline] fn slot(&self, idx: usize, addr: u64) {
        assert!(idx < MAX_SLOTS, "buffer index {idx} exceeds the {MAX_SLOTS} push-constant slots");
        let mut st = self.st.borrow_mut();
        st.slots[idx] = addr;
        st.nslots = st.nslots.max(idx + 1);
    }

    /// bind the pipeline for `tg` threads per threadgroup and push the bound addresses
    fn prepare(&self, tg: usize) {
        self.cmd.ndisp.fetch_add(1, Ordering::Relaxed);
        let mut st = self.st.borrow_mut();
        let pso = st.pso.as_ref().expect("dispatch without a pipeline state");
        if trace() { eprintln!("[vk] {} tg {tg} slots {:x?}", pso.name(), &st.slots[..st.nslots]); }
        let pipe = pso.0.pipeline(tg as u32);
        let d = &self.cmd.dev.device;
        unsafe {
            if pipe != st.bound {
                d.cmd_bind_pipeline(self.cmd.cb(), vk::PipelineBindPoint::COMPUTE, pipe);
                st.bound = pipe;
            }
            let n = st.nslots.max(1);
            let bytes = std::slice::from_raw_parts(st.slots.as_ptr() as *const u8, n * 8);
            d.cmd_push_constants(self.cmd.cb(), self.cmd.dev.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
        }
    }

    /// Metal-sized grids: a dimension beyond the device's workgroup-count limit (65535 in y/z on many GPUs; Metal allows
    /// 2^32-1) is split into several dispatches with a base workgroup, so threadgroup positions stay global. (Only
    /// `threadgroups_per_grid` - WorkgroupCount() - then sees a part of the grid.)
    fn dropped(&self) -> bool {
        self.st.borrow().pso.as_ref().is_some_and(|p| noop(p.name()))
    }

    /// INK_VK_PROF: timestamp after the dispatch just recorded
    fn prof_mark(&self) {
        let mut fr = lock(&self.cmd.frame);
        let f = fr.as_mut().unwrap();
        if f.prof_names.len() + 1 >= PROF_CAP as usize { return; }
        f.prof_names.push(self.st.borrow().pso.as_ref().unwrap().name().to_string());
        unsafe { self.cmd.dev.device.cmd_write_timestamp2(f.cb, vk::PipelineStageFlags2::COMPUTE_SHADER, f.prof_q, f.prof_names.len() as u32) };
    }

    #[inline] pub fn dispatch(&self, grid: (usize, usize, usize), tg: usize) {
        if trace() { eprintln!("[vk]   grid {grid:?}"); }
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 || self.dropped() { return; }
        self.prepare(tg);
        let m = self.cmd.dev.max_groups.map(|v| v as usize);
        let d = &self.cmd.dev.device;
        if grid.0 <= m[0] && grid.1 <= m[1] && grid.2 <= m[2] {
            unsafe { d.cmd_dispatch(self.cmd.cb(), grid.0 as u32, grid.1 as u32, grid.2 as u32) };
            if prof() { self.prof_mark(); }
            return;
        }
        for z in (0..grid.2).step_by(m[2]) {
            for y in (0..grid.1).step_by(m[1]) {
                for x in (0..grid.0).step_by(m[0]) {
                    let (nx, ny, nz) = ((grid.0 - x).min(m[0]), (grid.1 - y).min(m[1]), (grid.2 - z).min(m[2]));
                    unsafe { d.cmd_dispatch_base(self.cmd.cb(), x as u32, y as u32, z as u32, nx as u32, ny as u32, nz as u32) };
                }
            }
        }
        if prof() { self.prof_mark(); }
    }

    /// grid size read on the GPU from 3 uint32 at `off` bytes into `b` (written by an earlier kernel of the same encoder)
    #[inline] pub fn dispatch_indirect(&self, b: &Buf, off: usize, tg: usize) {
        if self.dropped() { return; }
        self.prepare(tg);
        let (wb, woff) = b.window(off);
        unsafe { self.cmd.dev.device.cmd_dispatch_indirect(self.cmd.cb(), wb, woff) };
        if prof() { self.prof_mark(); }
    }

    #[inline] pub fn barrier(&self) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        unsafe {
            self.cmd.dev.barrier(self.cmd.cb(), S::COMPUTE_SHADER, A::SHADER_WRITE | A::SHADER_READ,
                S::COMPUTE_SHADER | S::DRAW_INDIRECT, A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ);
        }
        // long encoders: continue in a new segment (pipeline bindings do not carry over)
        if self.cmd.maybe_split() { self.st.borrow_mut().bound = vk::Pipeline::null(); }
    }

    pub fn end(self) {}
}
