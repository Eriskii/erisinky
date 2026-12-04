// Self-test kernels for a GPU backend (`inkling gpu-selftest`, src/selftest.rs).
// They use the same Metal features as the engine kernels, one feature per kernel, with results
// the host can compute exactly. Run them first on new hardware: no model file is needed.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#ifndef INK_XW
#define INK_XW(W, tbase, e, ebytes) ((tbase) + (ulong) (e) * (ebytes))
#define INK_XGUARD(W, tbase, sel, n)
#endif

struct StArgs { uint n, a, b, c; };

// 1. thread coordinates: out[4 * global thread] = (threadgroup x, threadgroup y, thread in threadgroup, simdgroup << 8 | lane)
kernel void st_ids(device uint * O [[buffer(0)]], constant StArgs & a [[buffer(5)]], uint2 tgp [[threadgroup_position_in_grid]],
                   uint2 ntg [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = ((tgp.y * ntg.x + tgp.x) * a.n + tid) * 4;
    O[g] = tgp.x; O[g + 1] = tgp.y; O[g + 2] = tid; O[g + 3] = (uint(sg) << 8) | lane;
}

// 1b. a grid larger than 65535 in y (CUDA splits it into several launches): out[y] = y + 1 from every threadgroup,
//     and the kernel sees the size of the whole dispatch
kernel void st_bigy(device uint * O [[buffer(0)]], uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                    ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0 && tgp.x == 0) O[tgp.y] = tgp.y + 1u + (ntg.y << 20);
}

// 2. simdgroup reductions and shuffles over values v = in[tid] (float). 8 results per thread.
kernel void st_simd(device const float * I [[buffer(0)]], device float * O [[buffer(1)]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const float v = I[tid];
    const int iv = (int) (v * 4.0f);
    device float * o = O + tid * 8;
    o[0] = simd_sum(v);
    o[1] = simd_max(v);
    o[2] = simd_min(v);
    o[3] = simd_shuffle_xor(v, 5);
    o[4] = simd_shuffle(v, (ushort) ((lane * 7 + 3) % 32));
    o[5] = simd_prefix_inclusive_sum(v);
    o[6] = (float) simd_sum(iv);
    o[7] = (float) simd_min((uint) iv + 100u);
}

// 3. threadgroup memory and barriers: every thread stores, all meet, every thread reads another thread's value
kernel void st_tg(device float * O [[buffer(0)]], constant StArgs & a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[1024];
    threadgroup uint cnt;
    sh[tid] = (float) (tg * 1000 + tid * 3);
    if (tid == 0) cnt = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float other = sh[(tid + 17) % a.n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = other + 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    O[tg * a.n + tid] = sh[(tid + a.n - 1) % a.n];
}

// 3b. simdgroup barrier: the 32 threads of one simdgroup stage values and read each other's after the barrier, with
//     no threadgroup barrier (the small-batch verify kernels stage their weight tiles this way)
kernel void st_sgsync(device float * O [[buffer(0)]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[64];
    float acc = 0.0f;
    for (uint r = 0; r < 3; r++) {
        sh[sg * 32 + lane] = (float) (lane * 2 + sg + r * 100);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        acc += sh[sg * 32 + (lane + 5 + r) % 32];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    O[tid] = acc;
}

// 4. device atomics: all threads of the grid add, and the last threadgroup to finish writes the total
kernel void st_atomic(device atomic_uint * C [[buffer(0)]], device uint * O [[buffer(1)]], constant StArgs & a [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint flag;
    atomic_fetch_add_explicit(C, tid + 1u, memory_order_relaxed);
    atomic_fetch_or_explicit(C + 1, 1u << (tg % 32u), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(C + 2, 1u, memory_order_relaxed);
        flag = (prev == ntg - 1) ? 1u : 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flag != 0 && tid == 0) O[0] = atomic_load_explicit(C, memory_order_relaxed);
}

// 5. fp16: device halves <-> floats, half vectors, the 0x6400 nibble trick of the dequantizers
kernel void st_half(device const float * I [[buffer(0)]], device half * H [[buffer(1)]], device float * O [[buffer(2)]],
                    constant StArgs & a [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    const float4 x = *(device const float4 *) (I + gid * 4);
    *(device half4 *) (H + gid * 4) = half4(x);
    const half4 h = *(device const half4 *) (H + gid * 4);
    const float4 y = float4(h) * 2.0f + 1.0f;
    const uint u = (gid * 0x01020408u) & 0x0F0F0F0Fu;
    const uint lo = (u & 0xFFu) | ((u & 0xFF00u) << 8), hi = ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u);
    const half4 nb = half4(as_type<half2>(lo | 0x64006400u), as_type<half2>(hi | 0x64006400u)) - half4(1024.0h);
    O[gid * 8 + 0] = y.x; O[gid * 8 + 1] = y.y; O[gid * 8 + 2] = y.z; O[gid * 8 + 3] = y.w;
    O[gid * 8 + 4] = float(nb.x); O[gid * 8 + 5] = float(nb.y); O[gid * 8 + 6] = float(nb.z); O[gid * 8 + 7] = float(nb.w);
}

// 6. 8x8 simdgroup matrices: C[8 x 8] = A[8 x 8] * B^T (B stored row-major, loaded transposed), as the prefill GEMM does
kernel void st_sgm(device const float * I [[buffer(0)]], device float * O [[buffer(1)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[64], sb[64];
    threadgroup float sc[64];
    sa[tid] = half(I[tid]); sa[tid + 32] = half(I[tid + 32]);
    sb[tid] = half(I[64 + tid]); sb[tid + 32] = half(I[64 + tid + 32]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.5f);
    simdgroup_load(ma, sa, 8);
    simdgroup_load(mb, sb, 8, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, sc, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    O[tid] = sc[tid]; O[tid + 32] = sc[tid + 32];
}

// 7. tensor matmul, simdgroup scope, register results: Y[16 tok][64 rows] = X[16][32] * W[64][32]^T, two k-steps accumulate.
//    X half in device memory (strided tensor), W half in threadgroup memory. Uses the accumulator layout the engine relies on.
#define ST_M 64
#define ST_K 32
kernel void st_mm_sg(device const half * X [[buffer(0)]], device const half * Wd [[buffer(1)]], device float * O [[buffer(2)]],
                     device int * L [[buffer(3)]], constant StArgs & a [[buffer(5)]],
                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sa[ST_M * ST_K];
    const int nt = (int) a.n;       // tokens that exist (<= 16)
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(ST_K, ST_M));
    auto tX = tensor(X, dextents<int32_t, 2>(2 * ST_K, nt), array<int, 2>({1, 2 * ST_K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, ST_M, ST_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (uint k0 = 0; k0 < 2 * ST_K; k0 += ST_K) {
        for (uint i = tid; i < ST_M * ST_K; i += 32) sa[i] = Wd[(i / ST_K) * (2 * ST_K) + k0 + (i % ST_K)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // layout report (what Engine::layout_ok checks) and the values through the element index
    for (short i = 0; i < cT.get_capacity() && i < 63; ++i) {
        if (cT.is_valid_element(i)) { const auto ix = cT.get_multidimensional_index(i); L[lane * 64 + i] = (ix[0] << 16) | ix[1]; } else L[lane * 64 + i] = -1;
    }
    L[lane * 64 + 63] = cT.get_capacity();
    #pragma unroll
    for (short i = 0; i < 32; ++i) {
        const auto ix = cT.get_multidimensional_index(i);
        const uint r = ix[0], t = ix[1];
        if (t < a.n) O[t * ST_M + r] = cT[i];
    }
}

// 7a. tensor matmul, simdgroup scope, the small-batch shape of the speculative verify step:
//     Y[8 tok][16 rows] = X[8][K] * W[16][K]^T in k-steps of 64. a.n tokens exist, a.a = K, a.b = offset of X in halves
//     (an odd offset: token rows that are only 2-byte aligned).
#define ST_VM 16
#define ST_VK 64
kernel void st_mm_v8(device const half * X [[buffer(0)]], device const half * Wd [[buffer(1)]], device float * O [[buffer(2)]],
                     constant StArgs & a [[buffer(5)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[ST_VM * ST_VK];
    const int nt = (int) a.n;
    const uint K = a.a;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(ST_VK, ST_VM));
    auto tX = tensor(X + a.b, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, ST_VM, ST_VK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += ST_VK) {
        for (uint i = tid; i < ST_VM * ST_VK; i += 32) sa[i] = Wd[(i / ST_VK) * K + k0 + (i % ST_VK)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto sx = tX.slice(k0, 0); mm.run(sx, tA, cT); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto ix = cT.get_multidimensional_index(i);
            const uint r = ix[0], t = ix[1];
            if (t < a.n) O[t * ST_VM + r] = cT[i];
        }
    }
}

// 7b. timing kernel (`inkling bench-mm`): the fp16 GEMM loop of prefill (k_gemm_sg8 in prefill.metal) without the weight
//     unpacking. A threadgroup of 8 simdgroups stages a 64-row x 32-k tile of half weights per k-step (double-buffered) and
//     every simdgroup runs the tensor multiply on its own 16 tokens. Y[T][R] = X[T][K] * W[R][K]^T, grid (T / 128, R / 64).
struct StBenchArgs { uint K, T, R, pad; };
kernel void st_mm_bench(device const half * X [[buffer(0)]], device const half * Wd [[buffer(1)]], device float * O [[buffer(2)]],
                        constant StBenchArgs & a [[buffer(5)]], uint2 tgq [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sa[2][ST_M * ST_K];
    const uint K = a.K, T = a.T, t0 = (tgq.x * 8 + sg) * 16, r0 = tgq.y * ST_M;
    const bool on = t0 < T;
    const int nt = on ? min(16, (int) (T - t0)) : 0;
    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[0], dextents<int32_t, 2>(ST_K, ST_M));
    auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[1], dextents<int32_t, 2>(ST_K, ST_M));
    auto tX = tensor(X + (ulong) (on ? t0 : 0) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, ST_M, ST_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA0), float>();
    const bool wact = tid < 128;                 // 128 threads stage 16 weights each: row widx / 32, k offset widx % 32
    const uint widx = tid * 16;
    device const half * wr = Wd + (ulong) (r0 + widx / ST_K) * K + (widx % ST_K);
    half wv[16];
    if (wact) for (int i = 0; i < 16; i++) sa[0][widx + i] = wr[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0;
    for (uint k0 = 0; k0 < K; k0 += ST_K) {
        const bool more = k0 + ST_K < K;
        if (more && wact) for (int i = 0; i < 16; i++) wv[i] = wr[k0 + ST_K + i];
        if (on) { auto sx = tX.slice(k0, 0); if (buf == 0) mm.run(sx, tA0, cT); else mm.run(sx, tA1, cT); }
        if (more && wact) for (int i = 0; i < 16; i++) sa[buf ^ 1][widx + i] = wv[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }
    if (!on) return;
    #pragma unroll
    for (short i = 0; i < 32; ++i) {
        const auto ix = cT.get_multidimensional_index(i);
        const uint r = r0 + ix[0], t = t0 + ix[1];
        if (t < T) O[(ulong) t * a.R + r] = cT[i];
    }
}

// 8. tensor matmul, 4 simdgroups, result stored to threadgroup memory: P[32 q][64 keys] = Q[32][128] * K[64][128]^T (mode multiply),
//    then O[32 q][128 d] += P[32][64] * V[64 keys][128] (no transpose), as prefill attention does
kernel void st_mm_tg(device const half * Q [[buffer(0)]], device const half * Kd [[buffer(1)]], device const half * V [[buffer(2)]],
                     device float * O [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float ss[64 * 32];
    threadgroup half sp[64 * 32];
    auto tq = tensor(Q, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    auto tk = tensor(Kd, dextents<int32_t, 2>(128, 64), array<int, 2>({1, 128}));
    auto tv = tensor(V, dextents<int32_t, 2>(128, 64), array<int, 2>({1, 128}));
    auto ts = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(64, 32));
    auto tp = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sp, dextents<int32_t, 2>(64, 32));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
                              execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 128, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
                              execution_simdgroups<4>> mm_pv;
    { auto cs = mm_qk.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>(); mm_qk.run(tq, tk, cs); cs.store(ts); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * 32; i += 128) sp[i] = half(ss[i] * 0.125f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    mm_pv.run(tp, tv, co);
    auto to = tensor(O, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    co.store(to);
}

// 8b. the same with 8 simdgroups and a.n of the 32 queries, as k_attn_h runs it, plus the fp32 product of the relative bias:
//     G[32 q][96] = R[32][16] * B[96][16]^T. O[32][128] as above; OG[32][96] = G.
kernel void st_mm_tg8(device const half * Q [[buffer(0)]], device const half * Kd [[buffer(1)]], device const half * V [[buffer(2)]],
                      device float * O [[buffer(3)]], device const float * RB [[buffer(4)]], constant StArgs & a [[buffer(5)]],
                      device float * OG [[buffer(6)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float ss[64 * 32];
    threadgroup float gg[96 * 32];
    threadgroup half sp[64 * 32];
    const int nq = (int) a.n;
    auto tq = tensor(Q, dextents<int32_t, 2>(128, nq), array<int, 2>({1, 128}));
    auto tk = tensor(Kd, dextents<int32_t, 2>(128, 64), array<int, 2>({1, 128}));
    auto tv = tensor(V, dextents<int32_t, 2>(128, 64), array<int, 2>({1, 128}));
    auto tr = tensor(RB, dextents<int32_t, 2>(16, nq), array<int, 2>({1, 16}));
    auto tb = tensor(RB + 32 * 16, dextents<int32_t, 2>(16, 96), array<int, 2>({1, 16}));
    auto ts = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(64, 32));
    auto tg = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(gg, dextents<int32_t, 2>(96, 32));
    auto tp = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sp, dextents<int32_t, 2>(64, 32));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
                              execution_simdgroups<8>> mm_qk;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 96, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
                              execution_simdgroups<8>> mm_g;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 128, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
                              execution_simdgroups<8>> mm_pv;
    { auto cs = mm_qk.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>(); mm_qk.run(tq, tk, cs); cs.store(ts); }
    { auto cg = mm_g.template get_destination_cooperative_tensor<decltype(tr), decltype(tb), float>(); mm_g.run(tr, tb, cg); cg.store(tg); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * 32; i += 256) sp[i] = half(ss[i] * 0.125f);
    for (uint i = tid; i < 96 * 32; i += 256) OG[i] = gg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    mm_pv.run(tp, tv, co);
    mm_pv.run(tp, tv, co);          // twice: the accumulators persist between chunks in the kernel
    auto to = tensor(O, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    co.store(to);
}

// 9. indirect dispatch: the first kernel writes a grid size, the second runs with it and counts its threadgroups
kernel void st_grid(device uint * G [[buffer(0)]], constant StArgs & a [[buffer(5)]]) { G[0] = a.a; G[1] = a.b; G[2] = 1; }
kernel void st_count(device atomic_uint * C [[buffer(0)]], uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) atomic_fetch_add_explicit(C, 1u + tgp.x + 100u * tgp.y, memory_order_relaxed);
}

// 10. expert pool protocol: read one byte of "expert" e of a pooled tensor; a state update follows in the same command buffer
struct StXArgs { uint w_lo, w_hi, ebytes, n; };
kernel void st_xw(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant StXArgs & a [[buffer(5)]],
                  uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    INK_XGUARD(W, (ulong(a.w_hi) << 32 | a.w_lo), A, a.n);
    const uint e = (uint) A[tg];
    const ulong off = INK_XW(W, (ulong(a.w_hi) << 32 | a.w_lo), e, a.ebytes);
    if (tid == 0) A[16 + tg] = (float) W[off + 7];
}
// launch-cost benchmark (`inkling bench-launch`): every thread runs a.a multiply-adds on registers and reads a.b floats;
// one thread per threadgroup stores a result. a.n = threads per threadgroup, a.c = where this launch starts to read
// (the host moves it from launch to launch, so that the reads do not come from the cache of the device).
kernel void st_launch(device float * O [[buffer(0)]], device const float * I [[buffer(1)]], constant StArgs & a [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    float s = (float) tid;
    for (uint i = 0; i < a.a; i++) s = fma(s, 1.0001f, 0.5f);
    // the 32 threads of a simdgroup read 32 neighbouring floats in each step (as the weight loads of the real kernels do)
    const uint sgi = tg * (a.n / 32u) + (tid >> 5);
    const uint base = a.c + sgi * 32u * a.b + (tid & 31u);
    for (uint i = 0; i < a.b; i++) s += I[(base + i * 32u) & ((1u << 28) - 1u)];
    if (tid == 0) O[tg & 1023u] = s;
}
// in-place update: it must run exactly once per commit, also when the kernel before it faulted
kernel void st_bump(device float * A [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) A[40] += 1.0f;
}
