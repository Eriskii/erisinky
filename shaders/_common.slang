// Shared preamble for the Vulkan ports of src/*.metal (include-only): binding ABI notes + the MSL compatibility layer that
// tools/msl2slang.py's output (shaders/gen/*.slang) and the hand-written kernels build on.
//
// ABI (see src/gpu/vulkan.rs):
//  - Metal `[[buffer(i)]]` is member i of the entry point's `uniform` push-constant struct, always a pointer (8 bytes);
//    `setBytes` args arrive as a pointer too. Pad unused indices with `uint64_t _pN;`.
//  - Structs behind pointers use natural (C/scalar) layout: a float2 is 4-aligned, unlike Metal's 8. Arg structs mirror
//    the Rust #[repr(C)] structs, so stick to scalars/arrays or add explicit padding.
//  - Threads per threadgroup is the specialization constant TG: `[numthreads(TG, 1, 1)]`. Threadgroups are 1-D.
//  - Subgroups are 32 wide (Metal SIMD-groups) unless the entry point says `[WaveSize(16)]`; a SIMD-group is 32
//    consecutive local invocation indices (tests/vk_backend.rs checks this on the device).
#pragma once

[vk::constant_id(0)] const uint TG = 256;

#define SIMD_W 32

// ---- threadgroup (workgroup-shared) memory pointers
typealias TGPtr<T> = Ptr<T, Access.ReadWrite, AddressSpace.GroupShared>;

// ---- constants
#define INFINITY (asfloat(0x7f800000u))
#define NAN (asfloat(0x7fc00000u))
#define FLT_MAX 3.402823466e+38f
#define FLT_MIN 1.175494351e-38f
#define HUGE_VALF INFINITY
#define M_PI_F 3.14159265358979323846f
#define M_SQRT2_F 1.41421356237309504880f
#define M_LN2_F 0.69314718055994530942f
#define M_LOG2E_F 1.44269504088896340736f

// ---- math with MSL semantics
float rint(float x) { return spirv_asm { result:$$float = OpExtInst glsl450 RoundEven $x; }; }
vector<float, N> rint<let N : int>(vector<float, N> x) { return spirv_asm { result:$$vector<float, N> = OpExtInst glsl450 RoundEven $x; }; }
half rint(half x) { return spirv_asm { result:$$half = OpExtInst glsl450 RoundEven $x; }; }
float divide(float a, float b) { return a / b; }

// ---- SIMD-group (subgroup) functions
T simd_sum<T : __BuiltinArithmeticType>(T v) { return WaveActiveSum(v); }
vector<T, N> simd_sum<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v) { return WaveActiveSum(v); }
T simd_max<T : __BuiltinArithmeticType>(T v) { return WaveActiveMax(v); }
vector<T, N> simd_max<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v) { return WaveActiveMax(v); }
T simd_min<T : __BuiltinArithmeticType>(T v) { return WaveActiveMin(v); }
vector<T, N> simd_min<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v) { return WaveActiveMin(v); }
T simd_prefix_inclusive_sum<T : __BuiltinArithmeticType>(T v) { return WavePrefixSum(v) + v; }
T simd_prefix_exclusive_sum<T : __BuiltinArithmeticType>(T v) { return WavePrefixSum(v); }
T simd_shuffle<T : __BuiltinType>(T v, uint lane) { return WaveReadLaneAt(v, lane); }
vector<T, N> simd_shuffle<T : __BuiltinType, let N : int>(vector<T, N> v, uint lane) { return WaveReadLaneAt(v, lane); }
T simd_broadcast<T : __BuiltinType>(T v, uint lane) { return WaveReadLaneAt(v, lane); }
vector<T, N> simd_broadcast<T : __BuiltinType, let N : int>(vector<T, N> v, uint lane) { return WaveReadLaneAt(v, lane); }
T simd_shuffle_xor<T : __BuiltinType>(T v, uint mask) { return WaveReadLaneAt(v, WaveGetLaneIndex() ^ mask); }
vector<T, N> simd_shuffle_xor<T : __BuiltinType, let N : int>(vector<T, N> v, uint mask) { return WaveReadLaneAt(v, WaveGetLaneIndex() ^ mask); }
bool simd_any(bool b) { return WaveActiveAnyTrue(b); }
bool simd_all(bool b) { return WaveActiveAllTrue(b); }

// ---- atomics (Metal's explicit API over pointers; orderings are relaxed, fences go through barriers)
static const int memory_order_relaxed = 0;
static const int memory_order_acquire = 2;
static const int memory_order_release = 3;
static const int memory_order_acq_rel = 4;
static const int memory_order_seq_cst = 5;

uint atomic_fetch_add_explicit(uint* p, uint v, int o) { uint r; InterlockedAdd(*p, v, r); return r; }
int atomic_fetch_add_explicit(int* p, int v, int o) { int r; InterlockedAdd(*p, v, r); return r; }
float atomic_fetch_add_explicit(float* p, float v, int o) { float r; InterlockedAdd(*p, v, r); return r; }
uint atomic_fetch_add_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedAdd(*p, v, r); return r; }
int atomic_fetch_add_explicit(TGPtr<int> p, int v, int o) { int r; InterlockedAdd(*p, v, r); return r; }
float atomic_fetch_add_explicit(TGPtr<float> p, float v, int o) { float r; InterlockedAdd(*p, v, r); return r; }
uint atomic_fetch_sub_explicit(uint* p, uint v, int o) { uint r; InterlockedAdd(*p, 0u - v, r); return r; }
uint atomic_fetch_sub_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedAdd(*p, 0u - v, r); return r; }
uint atomic_fetch_or_explicit(uint* p, uint v, int o) { uint r; InterlockedOr(*p, v, r); return r; }
uint atomic_fetch_or_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedOr(*p, v, r); return r; }
uint atomic_fetch_and_explicit(uint* p, uint v, int o) { uint r; InterlockedAnd(*p, v, r); return r; }
uint atomic_fetch_and_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedAnd(*p, v, r); return r; }
uint atomic_fetch_max_explicit(uint* p, uint v, int o) { uint r; InterlockedMax(*p, v, r); return r; }
uint atomic_fetch_max_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedMax(*p, v, r); return r; }
int atomic_fetch_max_explicit(int* p, int v, int o) { int r; InterlockedMax(*p, v, r); return r; }
int atomic_fetch_max_explicit(TGPtr<int> p, int v, int o) { int r; InterlockedMax(*p, v, r); return r; }
uint atomic_fetch_min_explicit(uint* p, uint v, int o) { uint r; InterlockedMin(*p, v, r); return r; }
uint atomic_fetch_min_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedMin(*p, v, r); return r; }
int atomic_fetch_min_explicit(int* p, int v, int o) { int r; InterlockedMin(*p, v, r); return r; }
int atomic_fetch_min_explicit(TGPtr<int> p, int v, int o) { int r; InterlockedMin(*p, v, r); return r; }
uint atomic_exchange_explicit(uint* p, uint v, int o) { uint r; InterlockedExchange(*p, v, r); return r; }
uint atomic_exchange_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedExchange(*p, v, r); return r; }
uint atomic_load_explicit(uint* p, int o) { uint r; InterlockedOr(*p, 0u, r); return r; }
uint atomic_load_explicit(TGPtr<uint> p, int o) { uint r; InterlockedOr(*p, 0u, r); return r; }
int atomic_load_explicit(int* p, int o) { int r; InterlockedOr(*p, 0, r); return r; }
int atomic_load_explicit(TGPtr<int> p, int o) { int r; InterlockedOr(*p, 0, r); return r; }
float atomic_load_explicit(float* p, int o) { return asfloat(atomic_load_explicit((uint*) p, o)); }
void atomic_store_explicit(uint* p, uint v, int o) { uint r; InterlockedExchange(*p, v, r); }
void atomic_store_explicit(TGPtr<uint> p, uint v, int o) { uint r; InterlockedExchange(*p, v, r); }
void atomic_store_explicit(int* p, int v, int o) { int r; InterlockedExchange(*p, v, r); }
void atomic_store_explicit(TGPtr<int> p, int v, int o) { int r; InterlockedExchange(*p, v, r); }
void atomic_store_explicit(float* p, float v, int o) { atomic_store_explicit((uint*) p, asuint(v), o); }
bool atomic_compare_exchange_weak_explicit(uint* p, inout uint expected, uint desired, int o1, int o2) {
    uint r; InterlockedCompareExchange(*p, expected, desired, r);
    bool ok = r == expected; expected = r; return ok;
}
bool atomic_compare_exchange_weak_explicit(TGPtr<uint> p, inout uint expected, uint desired, int o1, int o2) {
    uint r; InterlockedCompareExchange(*p, expected, desired, r);
    bool ok = r == expected; expected = r; return ok;
}

// ---- threadgroup memory viewed as another element type (MSL `((threadgroup half4 *) p)[i]`): vector loads/stores split
// into scalars, scalar access into a vector array picks the component
vector<T, 4> tgv_ld4<T : __BuiltinType>(TGPtr<T> p, int i) { return vector<T, 4>(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]); }
vector<T, 2> tgv_ld2<T : __BuiltinType>(TGPtr<T> p, int i) { return vector<T, 2>(p[2 * i], p[2 * i + 1]); }
void tgv_st4<T : __BuiltinType>(TGPtr<T> p, int i, vector<T, 4> v) { p[4 * i] = v.x; p[4 * i + 1] = v.y; p[4 * i + 2] = v.z; p[4 * i + 3] = v.w; }
void tgv_st2<T : __BuiltinType>(TGPtr<T> p, int i, vector<T, 2> v) { p[2 * i] = v.x; p[2 * i + 1] = v.y; }
T tgv_ld1<T : __BuiltinType>(TGPtr<vector<T, 4>> p, int i) { return p[i >> 2][i & 3]; }
void tgv_st1<T : __BuiltinType>(TGPtr<vector<T, 4>> p, int i, T v) { p[i >> 2][i & 3] = v; }

// ---- Q4_K scales: byte i of four packed ushorts (MSL reads `ushort sc16[4]` through a byte pointer)
#define SC8(i) float((sc16[(i) >> 1] >> (8 * ((i) & 1))) & 0xff)
