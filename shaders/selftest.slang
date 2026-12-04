// Backend self-test kernels (tests/vk_backend.rs): binding ABI, spec-constant threadgroup size, subgroup sizes,
// threadgroup reductions, atomics, indirect dispatch, >4 GiB addressing, cooperative matrices, read bandwidth.
#include "_common.slang"

// threadgroup-wide sum through module-global scratch (kernels.metal's tg_sum, without a threadgroup pointer)
groupshared float st_red[32];
float st_tg_sum(float v, uint sg, uint lane, uint nsg) {
    v = WaveActiveSum(v);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) st_red[sg] = v;
    GroupMemoryBarrierWithGroupSync();
    float r = lane < nsg ? st_red[lane] : 0.0f;
    return WaveActiveSum(r);
}

struct FillArgs { uint base; uint stride; };

// y[gid] = base + gid * stride  (bytes ABI, TG spec constant, thread_position_in_grid)
struct PCFill { uint* y; FillArgs* a; };
[shader("compute")]
[numthreads(TG, 1, 1)]
void k_st_fill(uniform PCFill pc, uint3 gid : SV_DispatchThreadID) {
    pc.y[gid.x] = pc.a->base + gid.x * pc.a->stride;
}

// out[tg] = sum of the threadgroup's x; counter += 1 per thread; info = {subgroup size, TG, #subgroups}
struct PCReduce { float* x; float* out; uint* counter; uint* info; };
[shader("compute")]
[numthreads(TG, 1, 1)]
void k_st_reduce(uniform PCReduce pc, uint3 tgid : SV_GroupID, uint tid : SV_GroupIndex, uint3 gid : SV_DispatchThreadID) {
    uint lane = WaveGetLaneIndex(), sg = tid / WaveGetLaneCount(), nsg = TG / WaveGetLaneCount();
    float s = st_tg_sum(pc.x[gid.x], sg, lane, nsg);
    if (tid == 0) pc.out[tgid.x] = s;
    InterlockedAdd(*pc.counter, 1u);
    if (gid.x == 0) { pc.info[0] = WaveGetLaneCount(); pc.info[1] = TG; pc.info[2] = nsg; }
    // SIMD-group layout: lane == tid % 32 and subgroup == tid / 32, as the translated Metal kernels assume
    if (lane != tid % WaveGetLaneCount() || WaveReadLaneAt(tid, 0) != sg * WaveGetLaneCount()) InterlockedAdd(pc.info[3], 1u);
}

// info[tid] = subgroup size, with [WaveSize(16)]
struct PCWave { uint* info; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_st_wave16(uniform PCWave pc, uint tid : SV_GroupIndex) {
    pc.info[tid] = WaveGetLaneCount();
}

// write an indirect dispatch's threadgroup counts
struct PCIndirect { uint* args; uint* n; };
[shader("compute")]
[numthreads(1, 1, 1)]
void k_st_indirect_args(uniform PCIndirect pc) {
    pc.args[0] = *pc.n; pc.args[1] = 1; pc.args[2] = 1;
}

// out[i] = the uint at byte offset offs[i] of base (offsets beyond 4 GiB exercise the window/address scheme)
struct PCFar { uint8_t* base; uint64_t* offs; uint* out; };
[shader("compute")]
[numthreads(TG, 1, 1)]
void k_st_far(uniform PCFar pc, uint3 gid : SV_DispatchThreadID) {
    pc.out[gid.x] = *(uint*)(pc.base + pc.offs[gid.x]);
}

// C (8x16, f32) = A (8x16, f16, row-major) * B (16x16, f16, row-major) through cooperative matrices
typealias StMA = linalg.CoopMat<half, MemoryScope.Subgroup, 8, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias StMB = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
typealias StMC = linalg.CoopMat<float, MemoryScope.Subgroup, 8, 16, linalg.CoopMatMatrixUse.MatrixAccumulator>;
groupshared half st_a[8 * 16];
groupshared half st_b[16 * 16];
groupshared float st_c[8 * 16];
struct PCCoop { half* a; half* b; float* c; };
[shader("compute")]
[WaveSize(16)]
[numthreads(16, 1, 1)]
void k_st_coop(uniform PCCoop pc, uint tid : SV_GroupIndex) {
    for (uint i = tid; i < 8 * 16; i += 16) st_a[i] = pc.a[i];
    for (uint i = tid; i < 16 * 16; i += 16) st_b[i] = pc.b[i];
    GroupMemoryBarrierWithGroupSync();
    let a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_a[0]), 16u);
    let b = StMB.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_b[0]), 16u);
    var c = StMC(0.0);
    c = linalg.coopMatMulAdd<float, false>(a, b, c);
    c.Store<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_c[0]), 16u);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < 8 * 16; i += 16) pc.c[i] = st_c[i];
}

// streaming read: xor of a[0] uint4s, grid-stride over a[1] threads (bandwidth probe)
struct PCRead { uint4* p; uint64_t* a; uint* out; };
[shader("compute")]
[numthreads(TG, 1, 1)]
void k_st_read(uniform PCRead pc, uint3 gid : SV_DispatchThreadID) {
    uint64_t n = pc.a[0], total = pc.a[1];
    uint4 acc = uint4(0);
    for (uint64_t i = gid.x; i < n; i += total) acc ^= pc.p[i];
    pc.out[gid.x] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

// accumulator layout of an 8x16 f32 coop matrix: out[lane * 16 + i] = (row << 8 | col) of element i, out[lane * 16 + 15] = length;
// out[256 + tid] = 1 if lane != tid % 16 (SIMD16 layout check)
groupshared float st_idx[8 * 16];
struct PCLayout { float* out; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_st_coop_layout(uniform PCLayout pc, uint tid : SV_GroupIndex) {
    for (uint i = tid; i < 128; i += TG) st_idx[i] = float(((i / 16) << 8) | (i % 16));
    GroupMemoryBarrierWithGroupSync();
    StMC c = StMC.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_idx[0]), 16u);
    if (tid < 16) {
        for (uint i = 0; i < c.GetLength(); i++) pc.out[tid * 16 + i] = c[i];
        pc.out[tid * 16 + 15] = float(c.GetLength());
    }
    pc.out[256 + tid] = WaveGetLaneIndex() != tid % 16 ? 1.0f : 0.0f;
}

// y[threadgroup y position] = position + 1 (grids beyond the workgroup-count limits)
struct PCGridY { uint* y; };
[shader("compute")]
[numthreads(TG, 1, 1)]
void k_st_grid_y(uniform PCGridY pc, uint3 tgid : SV_GroupID, uint tid : SV_GroupIndex) {
    if (tid == 0) pc.y[tgid.y] = tgid.y + 1;
}

// operand layouts: out[(m * 16 + lane) * 16 + i] = (row << 8 | col) of element i of lane `lane`, m = 0 for A (8x16),
// 1 for B (16x16); out[(m * 16 + lane) * 16 + 15] = elements per lane
typealias StMBl = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
groupshared half st_ab[16 * 16];
[shader("compute")]
[WaveSize(16)]
[numthreads(16, 1, 1)]
void k_st_operand_layout(uniform PCLayout pc, uint tid : SV_GroupIndex) {
    for (uint i = tid; i < 256; i += 16) st_ab[i] = half(float(((i / 16) << 4) | (i % 16)));
    GroupMemoryBarrierWithGroupSync();
    const StMA a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_ab[0]), 16u);
    const StMBl b = StMBl.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_ab[0]), 16u);
    for (uint i = 0; i < min(a.GetLength(), 15u); i++) pc.out[tid * 16 + i] = float(a[i]);
    pc.out[tid * 16 + 15] = float(a.GetLength());
    for (uint i = 0; i < min(b.GetLength(), 15u); i++) pc.out[(16 + tid) * 16 + i] = float(b[i]);
    pc.out[(16 + tid) * 16 + 15] = float(b.GetLength());
}

// XMX microbenchmarks: every subgroup runs `iters` steps of 4 multiply-adds (8x16x16) into 4 accumulators.
// mode 0: A/B in registers; 1: + a 16x16 B load from threadgroup memory per step; 2: + an 8x16 A load from device memory per step
groupshared half st_mb[64 * 16 * 2];
struct PCMma { half* x; float* out; uint* args; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_st_mma(uniform PCMma pc, uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint iters = pc.args[0], mode = pc.args[1];
    for (uint i = tid; i < 64 * 32; i += TG) st_mb[i] = half(float(i % 7) * 0.01);
    GroupMemoryBarrierWithGroupSync();
    StMA a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[0]), 16u);
    StMBl b = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[256]), 16u);
    StMC c0 = StMC(0.0), c1 = StMC(0.0), c2 = StMC(0.0), c3 = StMC(0.0);
    const uint sg = tid / 16;
    for (uint it = 0; it < iters; it++) {
        if (mode == 1) b = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[((it + sg) & 7) * 256]), 32u);
        if (mode == 3 || mode == 4) a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[((it + sg) & 7) * 256]), 32u);
        if (mode == 4) b = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[((it + sg + 3) & 7) * 256]), 32u);
        if (mode == 2) {
            half* p = pc.x + ((gid.x * 16 + sg) & 255) * 8 * 2304 + (it % 144) * 16;
            let l = 0; uint stride = 2304;
            a = spirv_asm { result:$$StMA = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; };
        }
        c0 = linalg.coopMatMulAdd<float, false>(a, b, c0);
        c1 = linalg.coopMatMulAdd<float, false>(a, b, c1);
        c2 = linalg.coopMatMulAdd<float, false>(a, b, c2);
        c3 = linalg.coopMatMulAdd<float, false>(a, b, c3);
    }
    if (tid % 16 == 0 && c0[0] + c1[0] + c2[0] + c3[0] == 12345.0f) pc.out[gid.x] = 1.0f;
}

// load-ratio microbenchmarks (one kernel per mode: branches around coop matrices change the code): per step, 4
// multiply-adds into 4 accumulators (2x2 A x B) after NA A loads and NB B loads from threadgroup memory
[ForceInline]
void st_mma_ratio<let NA : int, let NB : int>(uniform PCMma pc, uint tid, uint3 gid) {
    const uint iters = pc.args[0];
    for (uint i = tid; i < 64 * 32; i += TG) st_mb[i] = half(float(i % 7) * 0.01);
    GroupMemoryBarrierWithGroupSync();
    StMA a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[0]), 16u);
    StMA a1 = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[128 + tid % 7]), 16u);
    StMBl b = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[256]), 16u);
    StMBl b1 = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[384 + tid % 5]), 16u);
    StMC c0 = StMC(0.0), c1 = StMC(1.0), c2 = StMC(2.0), c3 = StMC(3.0);
    const uint sg = tid / 16;
    for (uint it = 0; it < iters; it++) {
        const uint o = ((it + sg) & 3) * 512;
        if (NA == 1) a1 = a;   // the operands a load does not replace rotate, so every product changes each step
        if (NB == 1) b1 = b;
        if (NB == 0) { StMBl t = b; b = b1; b1 = t; }
        if (NA >= 1) a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[o]), 32u);
        if (NA >= 2) a1 = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[o + 128]), 32u);
        if (NB >= 1) b = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[o + 256]), 32u);
        if (NB >= 2) b1 = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[o + 384]), 32u);
        c0 = linalg.coopMatMulAdd<float, false>(a, b, c0);
        c1 = linalg.coopMatMulAdd<float, false>(a, b1, c1);
        c2 = linalg.coopMatMulAdd<float, false>(a1, b, c2);
        c3 = linalg.coopMatMulAdd<float, false>(a1, b1, c3);
    }
    if (tid % 16 == 0 && c0[0] * c1[1] + c2[2] * c3[3] == 12345.0f) pc.out[gid.x] = 1.0f;
}
[shader("compute")] [WaveSize(16)] [numthreads(TG, 1, 1)]
void k_st_mma_22(uniform PCMma pc, uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) { st_mma_ratio<2, 2>(pc, tid, gid); }
[shader("compute")] [WaveSize(16)] [numthreads(TG, 1, 1)]
void k_st_mma_20(uniform PCMma pc, uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) { st_mma_ratio<2, 0>(pc, tid, gid); }
[shader("compute")] [WaveSize(16)] [numthreads(TG, 1, 1)]
void k_st_mma_11(uniform PCMma pc, uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) { st_mma_ratio<1, 1>(pc, tid, gid); }
[shader("compute")] [WaveSize(16)] [numthreads(TG, 1, 1)]
void k_st_mma_10(uniform PCMma pc, uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) { st_mma_ratio<1, 0>(pc, tid, gid); }

// MMA precision: C = A (8x16) . B (16x16) of fp16 inputs (pc.x: A row-major then B column-major), fp32 C (row-major) to pc.out
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_st_mma_prec(uniform PCMma pc, uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    for (uint i = tid; i < 128 + 256; i += TG) st_mb[i] = pc.x[i];
    GroupMemoryBarrierWithGroupSync();
    if (tid >= 16) return;
    StMA a = StMA.Load<linalg.CoopMatMatrixLayout.RowMajor>(__getAddress(st_mb[0]), 16u);
    StMBl b = StMBl.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(__getAddress(st_mb[128]), 16u);
    StMC c = linalg.coopMatMulAdd<float, false>(a, b, StMC(0.0));
    for (uint i = 0; i < 8; i++) pc.out[i * 16 + tid] = c[i];     // accumulator: lane = column, element i = row i
}
