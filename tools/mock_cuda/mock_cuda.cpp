// A stand-in for the NVIDIA driver library (libcuda.so.1) and for the AMD HIP runtime (libamdhip64.so)
// that runs kernels in the CPU emulator.
//
// Purpose: test the CUDA driver code of this project (src/gpu/cudalike.rs: library loading, memory,
// staging of bind blocks, launch log, indirect dispatch, fault repair and replay, the weight image)
// on a machine without a GPU. The real NVRTC still compiles the real CUDA kernel source; this
// library reads the kernel names from the PTX and runs the same kernels through the emulator that
// is linked into the `inkling` binary (cargo feature `emu`, exported with -rdynamic).
//
//   tools/mock_cuda/build.sh
//   RUSTFLAGS="-C link-arg=-rdynamic" cargo build --release --features emu
//   INK_BACKEND=cuda INK_CUDA=tools/mock_cuda/out/libmockcuda.so ./target/release/inkling gpu-selftest
//
// "Device memory" is host memory. Launches run when they are submitted, in order, like a stream.
// MOCK_CUDA_VRAM_GB sets the reported memory (default 16).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <dlfcn.h>
#include <sys/mman.h>

struct ink_bind_t;
typedef void (*ink_kfn)(const ink_bind_t *);
typedef ink_kfn (*find_fn)(unsigned long long, const char *);
typedef void (*launch_fn)(ink_kfn, const ink_bind_t *, unsigned, unsigned, unsigned, unsigned);

namespace {
find_fn emu_find = nullptr;
launch_fn emu_launch = nullptr;
std::map<uint64_t, size_t> allocs;
size_t used = 0;
unsigned long long launches = 0;
struct Module { unsigned long long lib; std::map<std::string, ink_kfn> fns; };

size_t total_bytes() {
    const char * e = getenv("MOCK_CUDA_VRAM_GB");
    return (size_t) ((e ? atof(e) : 16.0) * 1024.0 * 1024.0 * 1024.0);
}
int alloc(uint64_t * p, size_t n) {
    if (used + n > total_bytes()) return 2;      // CUDA_ERROR_OUT_OF_MEMORY
    void * m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return 2;
    *p = (uint64_t) m;
    allocs[*p] = n;
    used += n;
    return 0;
}
}

extern "C" {
int cuInit(unsigned) {
    emu_find = (find_fn) dlsym(RTLD_DEFAULT, "ink_emu_find");
    emu_launch = (launch_fn) dlsym(RTLD_DEFAULT, "ink_emu_launch");
    if (!emu_find || !emu_launch) {
        fprintf(stderr, "mock libcuda: the emulator is not in this binary (build with --features emu and RUSTFLAGS='-C link-arg=-rdynamic')\n");
        return 100;     // CUDA_ERROR_NO_DEVICE
    }
    return 0;
}
int cuDeviceGet(int * dev, int ordinal) { *dev = ordinal; return ordinal == 0 ? 0 : 101; }
int cuDeviceGetName(char * name, int len, int) { snprintf(name, len, "Mock CUDA device (CPU emulator)"); return 0; }
int cuCtxCreate_v2(void ** ctx, unsigned, int) { *ctx = (void *) 1; return 0; }
int cuStreamCreate(void ** s, unsigned) { *s = (void *) 2; return 0; }
int cuStreamSynchronize(void *) { return 0; }
int cuMemGetInfo_v2(size_t * free_, size_t * total) { *total = total_bytes(); *free_ = *total - used; return 0; }
int cuMemAlloc_v2(uint64_t * p, size_t n) { return alloc(p, n); }
int cuMemAllocManaged(uint64_t * p, size_t n, unsigned) { return alloc(p, n); }
int cuMemFree_v2(uint64_t p) {
    auto it = allocs.find(p);
    if (it == allocs.end()) return 1;
    munmap((void *) p, it->second);
    used -= it->second;
    allocs.erase(it);
    return 0;
}
int cuMemsetD8_v2(uint64_t p, unsigned char v, size_t n) { if (v != 0) memset((void *) p, v, n); return 0; }   // fresh mappings are zero
int cuMemcpyHtoD_v2(uint64_t d, const void * s, size_t n) { memcpy((void *) d, s, n); return 0; }
int cuMemcpyDtoH_v2(void * d, uint64_t s, size_t n) { memcpy(d, (const void *) s, n); return 0; }
int cuMemcpyHtoDAsync_v2(uint64_t d, const void * s, size_t n, void *) { memcpy((void *) d, s, n); return 0; }
int cuMemHostAlloc(void ** p, size_t n, unsigned) { *p = calloc(1, n); return *p ? 0 : 2; }
int cuMemFreeHost(void * p) { free(p); return 0; }
int cuCtxSynchronize() { return 0; }

// The image is PTX text. Kernel names are its `.visible .entry` lines; the entry `ink_lib_<hex>` names the library.
int cuModuleLoadData(void ** mod, const void * image) {
    const char * ptx = (const char *) image;
    if (!strstr(ptx, ".version")) { fprintf(stderr, "mock libcuda: the module image is not PTX\n"); return 200; }
    Module * m = new Module();
    m->lib = 0;
    const char * key = ".visible .entry ";
    std::map<std::string, int> names;
    for (const char * p = strstr(ptx, key); p; p = strstr(p + 1, key)) {
        const char * s = p + strlen(key), * e = s;
        while (*e && (isalnum((unsigned char) *e) || *e == '_')) e++;
        std::string n(s, e - s);
        if (n.rfind("ink_lib_", 0) == 0) m->lib = strtoull(n.c_str() + 8, nullptr, 16);
        names[n] = 1;
    }
    if (!m->lib) { fprintf(stderr, "mock libcuda: no ink_lib_ entry in the PTX\n"); return 200; }
    for (auto & kv : names) {
        ink_kfn f = emu_find(m->lib, kv.first.c_str());
        if (f) m->fns[kv.first] = f;
        else if (kv.first.rfind("ink_lib_", 0) != 0) fprintf(stderr, "mock libcuda: kernel %s is in the PTX but not in the emulator library %016llx\n", kv.first.c_str(), m->lib);
    }
    *mod = m;
    return 0;
}
int cuModuleGetFunction(void ** fn, void * mod, const char * name) {
    Module * m = (Module *) mod;
    auto it = m->fns.find(name);
    if (it == m->fns.end()) { *fn = nullptr; return 500; }     // CUDA_ERROR_NOT_FOUND
    *fn = (void *) it->second;
    return 0;
}
int cuLaunchKernel(void * f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned, void *, void ** params, void **) {
    if (by != 1 || bz != 1) return 1;
    const uint64_t bind = *(const uint64_t *) params[0];
    if (gy > 65535 || gz > 65535) return 1;      // CUDA_ERROR_INVALID_VALUE, as the real driver
    emu_launch((ink_kfn) f, (const ink_bind_t *) bind, gx, gy, gz, bx);
    launches++;
    return 0;
}

// ---- the same for the AMD HIP runtime (libamdhip64.so). The run-time compiler is the real libhiprtc.so:
//   INK_BACKEND=hip INK_HIP=tools/mock_cuda/out/libmockcuda.so LD_LIBRARY_PATH=$ROCM/lib:$ROCM/lib/llvm/lib \
//   INK_KERNEL_FLAGS=--offload-arch=gfx1100 ./target/release/inkling gpu-selftest
// (hiprtc takes the GPU type from the device; without one the flag names it.)
int hipInit(unsigned f) { return cuInit(f); }
int hipSetDevice(int ordinal) { return ordinal == 0 ? 0 : 101; }
int hipDeviceGet(int * dev, int ordinal) { return cuDeviceGet(dev, ordinal); }
int hipDeviceGetName(char * name, int len, int) { snprintf(name, len, "Mock HIP device (CPU emulator)"); return 0; }
int hipStreamCreateWithFlags(void ** s, unsigned) { *s = (void *) 2; return 0; }
int hipStreamSynchronize(void *) { return 0; }
int hipMemGetInfo(size_t * free_, size_t * total) { return cuMemGetInfo_v2(free_, total); }
int hipMalloc(void ** p, size_t n) { return alloc((uint64_t *) p, n); }
int hipMallocManaged(void ** p, size_t n, unsigned) { return alloc((uint64_t *) p, n); }
int hipFree(void * p) { return cuMemFree_v2((uint64_t) p); }
int hipMemset(void * p, int v, size_t n) { if (v != 0) memset(p, v, n); return 0; }
int hipMemcpyHtoD(void * d, const void * s, size_t n) { memcpy(d, s, n); return 0; }
int hipMemcpyDtoH(void * d, void * s, size_t n) { memcpy(d, s, n); return 0; }
int hipMemcpyHtoDAsync(void * d, const void * s, size_t n, void *) { memcpy(d, s, n); return 0; }
int hipHostMalloc(void ** p, size_t n, unsigned) { return cuMemHostAlloc(p, n, 0); }
int hipHostFree(void * p) { free(p); return 0; }
int hipDeviceSynchronize() { return 0; }
// The image is an ELF code object for the GPU. Its symbol names hold the entry `ink_lib_<hex>`.
int hipModuleLoadData(void ** mod, const void * image) {
    const unsigned char * e = (const unsigned char *) image;
    if (memcmp(e, "\177ELF", 4) != 0 || e[4] != 2) { fprintf(stderr, "mock HIP: the module image is not a 64-bit ELF code object\n"); return 200; }
    uint64_t shoff; uint16_t shentsize, shnum;
    memcpy(&shoff, e + 0x28, 8); memcpy(&shentsize, e + 0x3a, 2); memcpy(&shnum, e + 0x3c, 2);
    const size_t len = (size_t) shoff + (size_t) shentsize * shnum;
    Module * m = new Module();
    m->lib = 0;
    const char * key = "ink_lib_";
    for (size_t i = 0; i + 24 < len; i++) {
        if (memcmp(e + i, key, 8) == 0 && isxdigit(e[i + 8])) { m->lib = strtoull((const char *) e + i + 8, nullptr, 16); break; }
    }
    if (!m->lib) { fprintf(stderr, "mock HIP: no ink_lib_ symbol in the code object\n"); return 200; }
    *mod = m;
    return 0;
}
int hipModuleGetFunction(void ** fn, void * mod, const char * name) {
    Module * m = (Module *) mod;
    ink_kfn f = emu_find(m->lib, name);
    if (!f) { *fn = nullptr; return 500; }
    *fn = (void *) f;
    return 0;
}
int hipModuleLaunchKernel(void * f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void * st, void ** params, void ** extra) {
    return cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, st, params, extra);
}
}
