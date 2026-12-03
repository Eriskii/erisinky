// Shared preamble for the Vulkan ports of src/*.metal (include-only).
//
// ABI (see src/gpu/vulkan.rs):
//  - Metal `[[buffer(i)]]` is member i of the push-constant struct, always a pointer (8 bytes); `setBytes` args arrive
//    as a pointer too. Declare `struct PC { ... }; [[vk::push_constant]] PC pc;` with members in Metal index order
//    (pad unused indices with `uint64_t _unusedN;`).
//  - Structs behind pointers use natural (C/scalar) layout: a float2 is 4-aligned, unlike Metal's 8. Arg structs
//    mirror the Rust #[repr(C)] structs, so stick to scalars/arrays or add explicit padding.
//  - Threads per threadgroup is the specialization constant TG: `[numthreads(TG, 1, 1)]`.
//  - Subgroups are 32 wide (Metal SIMD-groups) unless the entry point says `[WaveSize(16)]`.

[vk::constant_id(0)] const uint TG = 256;

// ---- model shape (kernels.metal)
#define E      2304
#define NH     24
#define NKV    8
#define HD     128
#define NREL   16
#define EXT    1024
#define NEXP   128
#define TOPK   8
#define FF     1152
#define QK_CLIP 22.627416610717773f
#define REL_CLIP 8.0f

// ---- GGUF quant blocks (byte-identical to ggml)
struct block_q4_K { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uint8_t qh[4]; uint8_t qs[16]; };

// ---- MSL vocabulary
#define SIMD_W 32
float bf16f(uint16_t u) { return asfloat(uint(u) << 16); }
float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

uint simd_lane() { return WaveGetLaneIndex(); }
T simd_sum<T : __BuiltinArithmeticType>(T v) { return WaveActiveSum(v); }
T simd_max<T : __BuiltinArithmeticType>(T v) { return WaveActiveMax(v); }
T simd_min<T : __BuiltinArithmeticType>(T v) { return WaveActiveMin(v); }
T simd_shuffle<T : __BuiltinType>(T v, uint lane) { return WaveReadLaneAt(v, lane); }
T simd_broadcast<T : __BuiltinType>(T v, uint lane) { return WaveReadLaneAt(v, lane); }
T simd_shuffle_xor<T : __BuiltinType>(T v, uint mask) { return WaveReadLaneAt(v, WaveGetLaneIndex() ^ mask); }
void tg_barrier() { GroupMemoryBarrierWithGroupSync(); }          // threadgroup_barrier(mem_flags::mem_threadgroup)
void tg_barrier_device() { AllMemoryBarrierWithGroupSync(); }     // threadgroup_barrier(mem_flags::mem_device)

// Threadgroup-wide reductions (kernels.metal tg_sum / tg_max). The scratch is module-global groupshared memory
// (Slang has no pointers to groupshared), shared by every reduction in a kernel; calls must not overlap.
groupshared float tg_red[32];
float tg_sum(float v, uint sg, uint lane, uint nsg) {
    v = WaveActiveSum(v);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) tg_red[sg] = v;
    GroupMemoryBarrierWithGroupSync();
    float r = lane < nsg ? tg_red[lane] : 0.0f;
    return WaveActiveSum(r);
}
float tg_max(float v, uint sg, uint lane, uint nsg) {
    v = WaveActiveMax(v);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) tg_red[sg] = v;
    GroupMemoryBarrierWithGroupSync();
    float r = lane < nsg ? tg_red[lane] : asfloat(0xff800000u);  // -inf
    return WaveActiveMax(r);
}
