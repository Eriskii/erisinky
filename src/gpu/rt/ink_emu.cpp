// ink_emu.cpp - CPU executor for kernels translated by msl2c and compiled with -DINK_EMU.
//
// It runs the same kernel source as the CUDA and HIP backends, with the GPU execution model:
// a grid of blocks, `blockDim` threads per block, 32-thread simdgroups, shared memory per block,
// barriers and lane shuffles. Each GPU thread is a fiber. Blocks run in parallel on a pool of OS
// threads; the fibers of one block always run on one OS thread, so `__shared__` variables are
// `static thread_local`.
//
// Purpose: tests on machines without a GPU (CI, development). It is slow, and it is exact about
// what a kernel may assume: a shuffle that reads a lane that is not at the same shuffle is counted
// and reported (on a GPU that read is undefined).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>

struct ink_bind_t { void * buf[28]; unsigned int goy, goz, gy, gz; unsigned long long seq; unsigned int * ctx; };
struct ink_emu_dim3 { unsigned x, y, z; };
struct ink_emu_tctx { ink_emu_dim3 threadIdx, blockIdx, blockDim, gridDim; unsigned skip; };
typedef void (*ink_kfn)(const ink_bind_t *);

extern "C" {
thread_local ink_emu_tctx * ink_emu_cur = nullptr;
void ink_emu_sync(void);
unsigned long long ink_emu_shfl(unsigned long long v, int src);
void ink_emu_register(unsigned long long lib, const char * name, ink_kfn fn);
ink_kfn ink_emu_find(unsigned long long lib, const char * name);
int ink_emu_has_lib(unsigned long long lib);
void ink_emu_launch(ink_kfn fn, const ink_bind_t * bind, unsigned gx, unsigned gy, unsigned gz, unsigned tg);
unsigned long long ink_emu_stat(int which);
void ink_emu_set_threads(int n);
}

// ------------------------------------------------------------------------------------------
// registry
// ------------------------------------------------------------------------------------------
namespace {
typedef std::map<std::pair<unsigned long long, std::string>, ink_kfn> Registry;
Registry & registry() { static Registry * r = new Registry(); return *r; }
}
void ink_emu_register(unsigned long long lib, const char * name, ink_kfn fn) { registry()[std::make_pair(lib, std::string(name))] = fn; }
ink_kfn ink_emu_find(unsigned long long lib, const char * name) {
    auto it = registry().find(std::make_pair(lib, std::string(name)));
    return it == registry().end() ? nullptr : it->second;
}
int ink_emu_has_lib(unsigned long long lib) {
    auto it = registry().lower_bound(std::make_pair(lib, std::string()));
    return it != registry().end() && it->first.first == lib;
}

// ------------------------------------------------------------------------------------------
// fibers
// ------------------------------------------------------------------------------------------
#if defined(__x86_64__)
extern "C" void ink_emu_switch(void ** save_sp, void * load_sp);
__asm__(
    ".text\n"
    ".globl ink_emu_switch\n"
    ".type ink_emu_switch,@function\n"
    "ink_emu_switch:\n"
    "    pushq %rbp\n    pushq %rbx\n    pushq %r12\n    pushq %r13\n    pushq %r14\n    pushq %r15\n"
    "    movq %rsp, (%rdi)\n"
    "    movq %rsi, %rsp\n"
    "    popq %r15\n    popq %r14\n    popq %r13\n    popq %r12\n    popq %rbx\n    popq %rbp\n"
    "    ret\n"
    ".size ink_emu_switch,.-ink_emu_switch\n");
#elif defined(__aarch64__)
extern "C" void ink_emu_switch(void ** save_sp, void * load_sp);
__asm__(
    ".text\n"
    ".globl ink_emu_switch\n"
    ".type ink_emu_switch,%function\n"
    "ink_emu_switch:\n"
    "    sub sp, sp, #176\n"
    "    stp x19, x20, [sp, #0]\n    stp x21, x22, [sp, #16]\n    stp x23, x24, [sp, #32]\n    stp x25, x26, [sp, #48]\n"
    "    stp x27, x28, [sp, #64]\n    stp x29, x30, [sp, #80]\n"
    "    stp d8, d9, [sp, #96]\n    stp d10, d11, [sp, #112]\n    stp d12, d13, [sp, #128]\n    stp d14, d15, [sp, #144]\n"
    "    mov x9, sp\n    str x9, [x0]\n"
    "    mov sp, x1\n"
    "    ldp x19, x20, [sp, #0]\n    ldp x21, x22, [sp, #16]\n    ldp x23, x24, [sp, #32]\n    ldp x25, x26, [sp, #48]\n"
    "    ldp x27, x28, [sp, #64]\n    ldp x29, x30, [sp, #80]\n"
    "    ldp d8, d9, [sp, #96]\n    ldp d10, d11, [sp, #112]\n    ldp d12, d13, [sp, #128]\n    ldp d14, d15, [sp, #144]\n"
    "    add sp, sp, #176\n"
    "    ret\n"
    ".size ink_emu_switch,.-ink_emu_switch\n");
#else
#error "ink_emu: fibers are implemented for x86_64 and aarch64"
#endif

namespace {

enum { ST_RUN = 0, ST_SYNC = 1, ST_SHFL = 2, ST_DONE = 3 };
const size_t STACK_BYTES = 256 * 1024;
const unsigned MAX_TG = 1024;

struct Fiber {
    void * sp;
    char * stack;
    int state;
    int shfl_src;
    unsigned long long shfl_val, shfl_res;
    ink_emu_tctx ctx;
};

struct Worker {
    Fiber * fib = nullptr;
    void * sched_sp = nullptr;
    Fiber * cur = nullptr;
    ink_kfn fn = nullptr;
    const ink_bind_t * bind = nullptr;
};
thread_local Worker tw;

std::atomic<unsigned long long> g_stat_inactive_src{0}, g_stat_divergent{0}, g_stat_blocks{0}, g_stat_switches{0};

void fiber_main() {
    Worker & w = tw;
    w.fn(w.bind);
    Fiber * f = tw.cur;
    f->state = ST_DONE;
    ink_emu_switch(&f->sp, tw.sched_sp);
    abort();
}
extern "C" void ink_emu_fiber_entry(void);
#if defined(__x86_64__)
__asm__(".text\n.globl ink_emu_fiber_entry\n.type ink_emu_fiber_entry,@function\nink_emu_fiber_entry:\n    call ink_emu_fiber_main_c\n    ud2\n");
#else
__asm__(".text\n.globl ink_emu_fiber_entry\n.type ink_emu_fiber_entry,%function\nink_emu_fiber_entry:\n    bl ink_emu_fiber_main_c\n    brk #1\n");
#endif
}
extern "C" void ink_emu_fiber_main_c(void) { fiber_main(); }

namespace {

void fiber_reset(Fiber & f) {
    char * top = f.stack + STACK_BYTES;
#if defined(__x86_64__)
    // layout popped by ink_emu_switch: r15 r14 r13 r12 rbx rbp, then the return address
    // after `ret` pops the entry address rsp is top - 16 (16-byte aligned), as the ABI wants before a call
    void ** s = (void **) (top - 24);
    s[0] = (void *) &ink_emu_fiber_entry;
    s -= 6;
    for (int i = 0; i < 6; i++) s[i] = nullptr;
    f.sp = (void *) s;
#else
    void ** s = (void **) (top - 176);
    memset(s, 0, 176);
    s[11] = (void *) &ink_emu_fiber_entry;      // x30
    f.sp = (void *) s;
#endif
    f.state = ST_RUN;
}

void worker_init() {
    if (tw.fib) return;
    tw.fib = new Fiber[MAX_TG];
    char * mem = (char *) mmap(nullptr, STACK_BYTES * MAX_TG, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (mem == MAP_FAILED) { perror("ink_emu: mmap fiber stacks"); abort(); }
    for (unsigned i = 0; i < MAX_TG; i++) tw.fib[i].stack = mem + (size_t) i * STACK_BYTES;
}

inline void run_fiber(Fiber * f) {
    tw.cur = f;
    ink_emu_cur = &f->ctx;
    ink_emu_switch(&tw.sched_sp, f->sp);
}

void run_block(ink_kfn fn, const ink_bind_t * bind, unsigned bx, unsigned by, unsigned bz, const ink_emu_dim3 & grid, unsigned tg) {
    worker_init();
    tw.fn = fn; tw.bind = bind;
    Fiber * fib = tw.fib;
    // The threads of a block start together on a GPU: they all see the same fault flag when the kernel starts
    // (INK_ENTER). Fibers start one after the other, so sample the flag once for the block.
    const unsigned skip = bind->ctx ? *(const volatile unsigned *) bind->ctx : 0u;
    for (unsigned t = 0; t < tg; t++) {
        Fiber & f = fib[t];
        fiber_reset(f);
        f.ctx.skip = skip;
        f.ctx.threadIdx = { t, 0, 0 };
        f.ctx.blockIdx = { bx, by, bz };
        f.ctx.blockDim = { tg, 1, 1 };
        f.ctx.gridDim = grid;
    }
    const unsigned nwarp = (tg + 31) / 32;
    unsigned long long switches = 0;
    for (;;) {
        for (unsigned w = 0; w < nwarp; w++) {
            const unsigned l0 = w * 32, l1 = l0 + 32 < tg ? l0 + 32 : tg;
            for (;;) {
                for (unsigned t = l0; t < l1; t++) if (fib[t].state == ST_RUN) { run_fiber(&fib[t]); switches++; }
                unsigned n_shfl = 0, n_sync = 0;
                for (unsigned t = l0; t < l1; t++) { n_shfl += fib[t].state == ST_SHFL; n_sync += fib[t].state == ST_SYNC; }
                if (n_shfl == 0) break;
                // lanes that are not at the shuffle (at a barrier, or finished) do not take part: Metal defines the
                // result over the active lanes, CUDA / HIP leave a read from them undefined. Count it.
                if (n_sync != 0 || n_shfl != l1 - l0) g_stat_divergent.fetch_add(1, std::memory_order_relaxed);
                for (unsigned t = l0; t < l1; t++) {
                    Fiber & f = fib[t];
                    if (f.state != ST_SHFL) continue;
                    const unsigned s = l0 + (unsigned) f.shfl_src;
                    if (s < l1 && fib[s].state == ST_SHFL) f.shfl_res = fib[s].shfl_val;
                    else { f.shfl_res = f.shfl_val; g_stat_inactive_src.fetch_add(1, std::memory_order_relaxed); }
                }
                for (unsigned t = l0; t < l1; t++) if (fib[t].state == ST_SHFL) fib[t].state = ST_RUN;
            }
        }
        unsigned n_sync = 0;
        for (unsigned t = 0; t < tg; t++) n_sync += fib[t].state == ST_SYNC;
        if (n_sync == 0) break;
        for (unsigned t = 0; t < tg; t++) if (fib[t].state == ST_SYNC) fib[t].state = ST_RUN;
    }
    g_stat_blocks.fetch_add(1, std::memory_order_relaxed);
    g_stat_switches.fetch_add(switches, std::memory_order_relaxed);
    ink_emu_cur = nullptr;
}

// ------------------------------------------------------------------------------------------
// worker pool
// ------------------------------------------------------------------------------------------
struct Job {
    ink_kfn fn; const ink_bind_t * bind; ink_emu_dim3 grid; unsigned tg;
    unsigned long long total;
    std::atomic<unsigned long long> next{0};
    std::atomic<unsigned long long> done{0};
};

struct Pool {
    std::vector<std::thread> threads;
    std::mutex m;
    std::condition_variable cv, cv_done;
    Job * job = nullptr;
    unsigned long long gen = 0;
    int active = 0;         // pool threads that hold a pointer to `job`
    int n = 0;
    bool stop = false;
};
Pool * g_pool = nullptr;
int g_threads = 0;

void work(Job * j) {
    const unsigned long long chunk = j->total >= 4096 ? 16 : (j->total >= 256 ? 4 : 1);
    for (;;) {
        const unsigned long long b0 = j->next.fetch_add(chunk, std::memory_order_relaxed);
        if (b0 >= j->total) break;
        const unsigned long long b1 = b0 + chunk < j->total ? b0 + chunk : j->total;
        for (unsigned long long b = b0; b < b1; b++) {
            const unsigned bx = (unsigned) (b % j->grid.x), by = (unsigned) ((b / j->grid.x) % j->grid.y), bz = (unsigned) (b / ((unsigned long long) j->grid.x * j->grid.y));
            run_block(j->fn, j->bind, bx, by, bz, j->grid, j->tg);
        }
        j->done.fetch_add(b1 - b0, std::memory_order_release);
    }
}

void pool_thread() {
    unsigned long long seen = 0;
    for (;;) {
        Job * j;
        {
            std::unique_lock<std::mutex> lk(g_pool->m);
            g_pool->cv.wait(lk, [&] { return g_pool->stop || (g_pool->job && g_pool->gen != seen); });
            if (g_pool->stop) return;
            seen = g_pool->gen;
            j = g_pool->job;
            g_pool->active++;
        }
        work(j);
        { std::lock_guard<std::mutex> lk(g_pool->m); g_pool->active--; }
        g_pool->cv_done.notify_all();
    }
}

void pool_init() {
    if (g_pool) return;
    g_pool = new Pool();
    int n = g_threads;
    if (n <= 0) { const char * e = getenv("INK_EMU_THREADS"); n = e ? atoi(e) : (int) std::thread::hardware_concurrency(); }
    if (n < 1) n = 1;
    g_pool->n = n;
    for (int i = 1; i < n; i++) g_pool->threads.emplace_back(pool_thread);
}

}

void ink_emu_set_threads(int n) { g_threads = n; }

void ink_emu_launch(ink_kfn fn, const ink_bind_t * bind, unsigned gx, unsigned gy, unsigned gz, unsigned tg) {
    if (tg == 0 || tg > MAX_TG) { fprintf(stderr, "ink_emu: block size %u out of range\n", tg); abort(); }
    const unsigned long long total = (unsigned long long) gx * gy * gz;
    if (total == 0) return;
    pool_init();
    Job j;
    j.fn = fn; j.bind = bind; j.grid = { gx, gy, gz }; j.tg = tg; j.total = total;
    if (g_pool->n == 1 || total == 1) { work(&j); return; }
    {
        std::lock_guard<std::mutex> lk(g_pool->m);
        g_pool->job = &j;
        g_pool->gen++;
    }
    g_pool->cv.notify_all();
    work(&j);
    {
        // `j` lives on this stack: wait until all blocks are done and no pool thread still holds the job
        std::unique_lock<std::mutex> lk(g_pool->m);
        g_pool->job = nullptr;
        g_pool->cv_done.wait(lk, [&] { return g_pool->active == 0 && j.done.load(std::memory_order_acquire) >= total; });
    }
}

void ink_emu_sync(void) {
    Fiber * f = tw.cur;
    f->state = ST_SYNC;
    ink_emu_switch(&f->sp, tw.sched_sp);
}

unsigned long long ink_emu_shfl(unsigned long long v, int src) {
    Fiber * f = tw.cur;
    f->shfl_val = v;
    f->shfl_src = src;
    f->state = ST_SHFL;
    ink_emu_switch(&f->sp, tw.sched_sp);
    return f->shfl_res;
}

unsigned long long ink_emu_stat(int which) {
    switch (which) {
        case 0: return g_stat_blocks.load();
        case 1: return g_stat_switches.load();
        case 2: return g_stat_divergent.load();
        case 3: return g_stat_inactive_src.load();
    }
    return 0;
}
