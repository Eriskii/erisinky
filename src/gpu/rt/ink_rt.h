// ink_rt.h - runtime layer for kernels translated from Metal Shading Language by src/msl2c.rs.
//
// One header, three targets:
//   INK_CUDA  NVIDIA CUDA, compiled at run time by NVRTC
//   INK_HIP   AMD ROCm HIP, compiled at run time by hiprtc (or ahead of time by hipcc)
//   INK_EMU   host C++, executed by the CPU emulator in ink_emu.cpp (tests, no GPU needed)
//
// It supplies what the MSL standard library gives the kernels: scalar and vector types, fp16,
// math, simdgroup (32-lane) reductions and shuffles, threadgroup barriers, atomics and the
// 8x8 simdgroup matrix helpers. A "simdgroup" is always 32 consecutive threads of a block:
// sg = threadIdx.x / 32, lane = threadIdx.x % 32. This holds on NVIDIA (warp = 32) and on AMD
// (wavefront = 64, shuffles restricted to 32-lane halves with the `width` argument).
#ifndef INK_RT_H
#define INK_RT_H

#if !defined(INK_CUDA) && !defined(INK_HIP) && !defined(INK_EMU)
#error "define one of INK_CUDA, INK_HIP, INK_EMU"
#endif

// ------------------------------------------------------------------------------------------
// target glue
// ------------------------------------------------------------------------------------------
// What one launch gets (256 bytes): the buffer table (Metal buffer indices 0..27); the position of this launch in
// the dispatch (CUDA limits the grid to 65535 in y and z, so the host splits a larger dispatch into several launches:
// goy / goz are the offsets of this launch, gy / gz the size of the whole dispatch); the number of the launch in the
// host log; and the context words: ctx[0] = fault flag, ctx[1] = count of fault records, ctx[2] = number + 1 of the
// last launch that started with the flag clear, ctx[4..] = the records.
struct ink_bind_t { void * buf[28]; unsigned int goy, goz, gy, gz; unsigned long long seq; unsigned int * ctx; unsigned int pk_t, pk_gx; };

#if defined(INK_EMU)
  #include <cmath>
  #include <cstring>
  #include <cstdint>
  #define INK_FN inline
  #define INK_DEVFN inline
  #define __shared__ static thread_local
  struct ink_emu_dim3 { unsigned x, y, z; };
  struct ink_emu_tctx { ink_emu_dim3 threadIdx, blockIdx, blockDim, gridDim; unsigned skip; };
  extern "C" {
    extern thread_local ink_emu_tctx * ink_emu_cur;
    void ink_emu_sync(void);
    // publish `v` for this lane, wait for the simdgroup, return the value published by lane `src`
    unsigned long long ink_emu_shfl(unsigned long long v, int src);
    void ink_emu_register(unsigned long long lib, const char * name, void (*fn)(const ink_bind_t *));
  }
  #define threadIdx (ink_emu_cur->threadIdx)
  #define blockIdx  (ink_emu_cur->blockIdx)
  #define blockDim  (ink_emu_cur->blockDim)
  #define gridDim   (ink_emu_cur->gridDim)
#elif defined(INK_HIP)
  #if !defined(__HIP__) || defined(INK_HIP_INCLUDE)
    #include <hip/hip_runtime.h>
  #endif
  #define INK_FN __device__ inline
  #define INK_DEVFN __device__ inline
  #pragma clang force_cuda_host_device begin
#else
  #define INK_FN __device__ __forceinline__
  #define INK_DEVFN __device__ inline
#endif

#if defined(INK_EMU)
  #define INK_KERNEL(name) static void name
  #define INK_REG2(lib, name) static const int ink_reg_##name = (ink_emu_register(lib, #name, &name), 0);
  #define INK_REGISTER(name) INK_REG2(INK_LIB_ID, name)
  #ifndef INK_NS
  #define INK_NS ink_emu_lib
  #endif
#elif defined(INK_ONE)
  // One kernel per translation unit (gpu/cudalike.rs, the default on CUDA): every kernel of the library is a template
  // that nothing instantiates, and the unit ends with INK_ENTRY of the one kernel it is for. The compiler then parses
  // the library (a fraction of a second) and generates code for one kernel, instead of for all of them.
  #define INK_KERNEL(name) template <int INK_U> __device__ __forceinline__ void ink_k_ ## name
  // The entry gets the bind block by value: its fields are then kernel parameters (the compiler takes the struct
  // apart), not words that every thread reads from device memory, and the buffer addresses are known to be
  // device addresses. The driver passes the host copy of the block (gpu/cudalike.rs, launch_raw).
  #define INK_ENTRY(name) extern "C" __global__ void name(const ink_bind_t __B) { ink_k_ ## name<0>(&__B); }
  #define INK_REGISTER(name)
  #define INK_NS ink
#else
  #define INK_KERNEL(name) extern "C" __global__ void name
  #define INK_REGISTER(name)
  #define INK_NS ink
#endif
// everything up to INK_RT_END (appended after the translated kernels) lives in this namespace
namespace INK_NS {
#if defined(INK_HIP)
  #define INK_RT_END _Pragma("clang force_cuda_host_device end") }
#else
  #define INK_RT_END }
#endif

// A kernel that starts while the fault word is set returns at once (see gpu/cudalike.rs: the
// host repairs the fault and replays the launches from the first one that saw it).
// A device block can hold several threadgroups of a kernel: starting a block costs time on NVIDIA and AMD GPUs, and a
// kernel made of many small threadgroups pays that often (docs/cuda_tuning.md). The driver packs the threadgroups of
// kernels that have no threadgroup memory and no barriers (gpu/mod.rs, PACKED). Such a kernel is compiled a second
// time with INK_PK_T = the threads of one of its threadgroups (a power of two): a block then has a multiple of
// INK_PK_T threads, and the bind block has the number of threadgroups in x (pk_gx; the last block may have fewer).
// Everything is a constant shift or mask; a unit without INK_PK_T has the plain coordinates.
#ifdef INK_PK_T
  #define INK_TID() (threadIdx.x & (INK_PK_T - 1u))
  #define INK_TGX(b) (blockIdx.x * (blockDim.x / INK_PK_T) + threadIdx.x / INK_PK_T)
  #define INK_GX(b) ((b)->pk_gx)
  #define INK_TGN() ((unsigned int) INK_PK_T)
  #define INK_PK_ENTER(b) if (INK_TGX(b) >= (b)->pk_gx) return;
#else
  #define INK_TID() (threadIdx.x)
  #define INK_TGX(b) (blockIdx.x)
  #define INK_GX(b) (gridDim.x)
  #define INK_TGN() (blockDim.x)
  #define INK_PK_ENTER(b)
#endif
#if defined(INK_EMU)
// (the emulator samples the flag once per block, as the threads of a block start together on a GPU)
#define INK_ENTER(b) do { if (ink_emu_cur->skip) return; if (threadIdx.x == 0 && (b)->ctx) (b)->ctx[2] = (unsigned int) (b)->seq + 1u; } while (0)
#else
#if defined(INK_XALL)
// (no faults in this run: nothing to check and nothing to record at the start of a kernel)
#define INK_ENTER(b) do { INK_PK_ENTER(b) } while (0)
#else
// (The note of the launch number is written only where it is not there yet. Every threadgroup wrote it before, and
//  thousands of writes of one word from all processors of the GPU took longer than the work of a small kernel: an
//  empty kernel with 2,048 threadgroups took 20 us on an RTX 4090, 13 us in this form and 3 us without the check.)
#define INK_ENTER(b) do { if ((b)->ctx) { if (*(const volatile unsigned int *) (b)->ctx) return; \
                                         if (threadIdx.x == 0 && *(const volatile unsigned int *) ((b)->ctx + 2) != (unsigned int) (b)->seq + 1u) \
                                             *(volatile unsigned int *) ((b)->ctx + 2) = (unsigned int) (b)->seq + 1u; } \
                         INK_PK_ENTER(b) } while (0)
#endif
#endif

typedef unsigned char uchar;
typedef signed char schar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
#if !defined(INK_EMU)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

#ifdef INFINITY
#undef INFINITY
#endif
#define INFINITY ((float) (1e300 * 1e300))
// the kernels choose their Metal 4 code paths (tensor operations) with this; the runtime layer implements them
#ifndef __METAL_VERSION__
#define __METAL_VERSION__ 400
#endif
#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif

template <class T> struct ink_id { typedef T type; };

template <class T, class U> INK_FN T as_type(const U & u) { T t; memcpy(&t, &u, sizeof(T)); return t; }

// ------------------------------------------------------------------------------------------
// fp16
// ------------------------------------------------------------------------------------------
#if defined(INK_CUDA)
INK_FN float ink_h2f(ushort h) { float f; asm("{ cvt.f32.f16 %0, %1;}\n" : "=f"(f) : "h"(h)); return f; }
INK_FN ushort ink_f2h(float f) { ushort h; asm("{ cvt.rn.f16.f32 %0, %1;}\n" : "=h"(h) : "f"(f)); return h; }
#elif defined(INK_HIP)
INK_FN float ink_h2f(ushort h) { _Float16 x; __builtin_memcpy(&x, &h, 2); return (float) x; }
INK_FN ushort ink_f2h(float f) { _Float16 x = (_Float16) f; ushort h; __builtin_memcpy(&h, &x, 2); return h; }
#elif defined(__FLT16_MAX__)
INK_FN float ink_h2f(ushort h) { _Float16 x; memcpy(&x, &h, 2); return (float) x; }
INK_FN ushort ink_f2h(float f) { _Float16 x = (_Float16) f; ushort h; memcpy(&h, &x, 2); return h; }
#else
INK_FN float ink_h2f(ushort h) {
    const uint s = (uint) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    uint u;
    if (e == 0) {
        if (m == 0) u = s;
        else { int k = 0; uint mm = m; while (!(mm & 0x400u)) { mm <<= 1; k++; } u = s | ((uint) (113 - k) << 23) | ((mm & 0x3ffu) << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    return as_type<float>(u);
}
INK_FN ushort ink_f2h(float f) {
    const uint u = as_type<uint>(f), s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (ushort) (s | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u));
    if (a >= 0x477ff000u) return (ushort) (s | 0x7c00u);
    if (a < 0x33000001u) return (ushort) s;
    int e = (int) (a >> 23) - 127;
    uint m = (a & 0x7fffffu) | 0x800000u;
    int sh = e < -14 ? (-14 - e) + 13 : 13;
    uint r = m >> sh, rem = m & ((1u << sh) - 1u), halfway = 1u << (sh - 1);
    if (rem > halfway || (rem == halfway && (r & 1u))) r++;
    if (e < -14) return (ushort) (s | r);
    return (ushort) (s + (((uint) (e + 15) << 10) + (r - 0x400u)));
}
#endif

struct half {
    ushort b;
    half() = default;
    INK_FN half(float f) : b(ink_f2h(f)) {}
    INK_FN operator float() const { return ink_h2f(b); }
    INK_FN half & operator+=(float o) { *this = half(float(*this) + o); return *this; }
    INK_FN half & operator-=(float o) { *this = half(float(*this) - o); return *this; }
    INK_FN half & operator*=(float o) { *this = half(float(*this) * o); return *this; }
    INK_FN half & operator/=(float o) { *this = half(float(*this) / o); return *this; }
};

// ------------------------------------------------------------------------------------------
// vectors (natural alignment; `packed_*` are the same types. 3-vectors: 4 lanes of storage)
// ------------------------------------------------------------------------------------------
template <class T> struct ink_v2 {
    T x, y;
    ink_v2() = default;
    INK_FN ink_v2(T s) : x(s), y(s) {}
    INK_FN ink_v2(T a, T b) : x(a), y(b) {}
    template <class U> INK_FN explicit ink_v2(const ink_v2<U> & o) : x(T(o.x)), y(T(o.y)) {}
    INK_FN T & operator[](int i) { return (&x)[i]; }
    INK_FN const T & operator[](int i) const { return (&x)[i]; }
};
template <class T> struct ink_v3 {
    T x, y, z, _pad;
    ink_v3() = default;
    INK_FN ink_v3(T s) : x(s), y(s), z(s), _pad(s) {}
    INK_FN ink_v3(T a, T b, T c) : x(a), y(b), z(c), _pad(c) {}
    template <class U> INK_FN explicit ink_v3(const ink_v3<U> & o) : x(T(o.x)), y(T(o.y)), z(T(o.z)), _pad(T(o.z)) {}
    INK_FN T & operator[](int i) { return (&x)[i]; }
    INK_FN const T & operator[](int i) const { return (&x)[i]; }
};
template <class T> struct ink_p3 {
    T x, y, z;
    ink_p3() = default;
    INK_FN ink_p3(T s) : x(s), y(s), z(s) {}
    INK_FN ink_p3(T a, T b, T c) : x(a), y(b), z(c) {}
    INK_FN ink_p3(const ink_v3<T> & o) : x(o.x), y(o.y), z(o.z) {}
    INK_FN operator ink_v3<T>() const { return ink_v3<T>(x, y, z); }
    INK_FN T & operator[](int i) { return (&x)[i]; }
    INK_FN const T & operator[](int i) const { return (&x)[i]; }
};
template <class T> struct ink_v4 {
    T x, y, z, w;
    ink_v4() = default;
    INK_FN ink_v4(T s) : x(s), y(s), z(s), w(s) {}
    INK_FN ink_v4(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
    INK_FN ink_v4(const ink_v2<T> & a, const ink_v2<T> & b) : x(a.x), y(a.y), z(b.x), w(b.y) {}
    template <class U> INK_FN explicit ink_v4(const ink_v4<U> & o) : x(T(o.x)), y(T(o.y)), z(T(o.z)), w(T(o.w)) {}
    INK_FN T & operator[](int i) { return (&x)[i]; }
    INK_FN const T & operator[](int i) const { return (&x)[i]; }
};

#define INK_VBIN(OP) \
    template <class T> INK_FN ink_v2<T> operator OP(const ink_v2<T> & a, const ink_v2<T> & b) { return ink_v2<T>(T(a.x OP b.x), T(a.y OP b.y)); } \
    template <class T> INK_FN ink_v2<T> operator OP(const ink_v2<T> & a, typename ink_id<T>::type b) { return ink_v2<T>(T(a.x OP b), T(a.y OP b)); } \
    template <class T> INK_FN ink_v2<T> operator OP(typename ink_id<T>::type a, const ink_v2<T> & b) { return ink_v2<T>(T(a OP b.x), T(a OP b.y)); } \
    template <class T> INK_FN ink_v3<T> operator OP(const ink_v3<T> & a, const ink_v3<T> & b) { return ink_v3<T>(T(a.x OP b.x), T(a.y OP b.y), T(a.z OP b.z)); } \
    template <class T> INK_FN ink_v3<T> operator OP(const ink_v3<T> & a, typename ink_id<T>::type b) { return ink_v3<T>(T(a.x OP b), T(a.y OP b), T(a.z OP b)); } \
    template <class T> INK_FN ink_v3<T> operator OP(typename ink_id<T>::type a, const ink_v3<T> & b) { return ink_v3<T>(T(a OP b.x), T(a OP b.y), T(a OP b.z)); } \
    template <class T> INK_FN ink_v4<T> operator OP(const ink_v4<T> & a, const ink_v4<T> & b) { return ink_v4<T>(T(a.x OP b.x), T(a.y OP b.y), T(a.z OP b.z), T(a.w OP b.w)); } \
    template <class T> INK_FN ink_v4<T> operator OP(const ink_v4<T> & a, typename ink_id<T>::type b) { return ink_v4<T>(T(a.x OP b), T(a.y OP b), T(a.z OP b), T(a.w OP b)); } \
    template <class T> INK_FN ink_v4<T> operator OP(typename ink_id<T>::type a, const ink_v4<T> & b) { return ink_v4<T>(T(a OP b.x), T(a OP b.y), T(a OP b.z), T(a OP b.w)); } \
    template <class T> INK_FN ink_v2<T> & operator OP##=(ink_v2<T> & a, const ink_v2<T> & b) { a = a OP b; return a; } \
    template <class T> INK_FN ink_v2<T> & operator OP##=(ink_v2<T> & a, typename ink_id<T>::type b) { a = a OP b; return a; } \
    template <class T> INK_FN ink_v3<T> & operator OP##=(ink_v3<T> & a, const ink_v3<T> & b) { a = a OP b; return a; } \
    template <class T> INK_FN ink_v3<T> & operator OP##=(ink_v3<T> & a, typename ink_id<T>::type b) { a = a OP b; return a; } \
    template <class T> INK_FN ink_v4<T> & operator OP##=(ink_v4<T> & a, const ink_v4<T> & b) { a = a OP b; return a; } \
    template <class T> INK_FN ink_v4<T> & operator OP##=(ink_v4<T> & a, typename ink_id<T>::type b) { a = a OP b; return a; }
INK_VBIN(+) INK_VBIN(-) INK_VBIN(*) INK_VBIN(/) INK_VBIN(&) INK_VBIN(|) INK_VBIN(^) INK_VBIN(<<) INK_VBIN(>>)
#undef INK_VBIN
template <class T> INK_FN ink_v2<T> operator-(const ink_v2<T> & a) { return ink_v2<T>(T(-a.x), T(-a.y)); }
template <class T> INK_FN ink_v3<T> operator-(const ink_v3<T> & a) { return ink_v3<T>(T(-a.x), T(-a.y), T(-a.z)); }
template <class T> INK_FN ink_v4<T> operator-(const ink_v4<T> & a) { return ink_v4<T>(T(-a.x), T(-a.y), T(-a.z), T(-a.w)); }
template <class T> INK_FN ink_v4<T> operator~(const ink_v4<T> & a) { return ink_v4<T>(T(~a.x), T(~a.y), T(~a.z), T(~a.w)); }

#define INK_VTYPES(T) \
    typedef ink_v2<T> T##2; typedef ink_v3<T> T##3; typedef ink_v4<T> T##4; \
    typedef ink_v2<T> packed_##T##2; typedef ink_p3<T> packed_##T##3; typedef ink_v4<T> packed_##T##4;
INK_VTYPES(float) INK_VTYPES(half) INK_VTYPES(int) INK_VTYPES(uint) INK_VTYPES(short) INK_VTYPES(ushort)
INK_VTYPES(schar) INK_VTYPES(uchar) INK_VTYPES(ulong) INK_VTYPES(bool)
#undef INK_VTYPES
// MSL `vec<T, N>`
template <class T, int N> struct ink_vec_sel;
template <class T> struct ink_vec_sel<T, 2> { typedef ink_v2<T> type; };
template <class T> struct ink_vec_sel<T, 3> { typedef ink_v3<T> type; };
template <class T> struct ink_vec_sel<T, 4> { typedef ink_v4<T> type; };
template <class T, int N> using vec = typename ink_vec_sel<T, N>::type;
// the translator renames MSL `char` to `schar`; these keep the vector names in step
typedef schar4 char4; typedef schar2 char2; typedef schar3 char3;
typedef packed_schar4 packed_char4; typedef packed_schar2 packed_char2; typedef packed_schar3 packed_char3;

template <class T> struct ink_mk_t;
template <> struct ink_mk_t<uint>    { static INK_FN uint    mk(uint x, uint, uint) { return x; } };
template <> struct ink_mk_t<ushort>  { static INK_FN ushort  mk(uint x, uint, uint) { return (ushort) x; } };
template <> struct ink_mk_t<int>     { static INK_FN int     mk(uint x, uint, uint) { return (int) x; } };
template <> struct ink_mk_t<uint2>   { static INK_FN uint2   mk(uint x, uint y, uint) { return uint2(x, y); } };
template <> struct ink_mk_t<uint3>   { static INK_FN uint3   mk(uint x, uint y, uint z) { return uint3(x, y, z); } };
template <> struct ink_mk_t<ushort2> { static INK_FN ushort2 mk(uint x, uint y, uint) { return ushort2((ushort) x, (ushort) y); } };
template <> struct ink_mk_t<ushort3> { static INK_FN ushort3 mk(uint x, uint y, uint z) { return ushort3((ushort) x, (ushort) y, (ushort) z); } };
template <class T> INK_FN T ink_mk(uint x, uint y, uint z) { return ink_mk_t<T>::mk(x, y, z); }

// ------------------------------------------------------------------------------------------
// math
// ------------------------------------------------------------------------------------------
INK_FN float exp(float x) { return ::expf(x); }
INK_FN float exp2(float x) { return ::exp2f(x); }
INK_FN float log(float x) { return ::logf(x); }
INK_FN float log2(float x) { return ::log2f(x); }
INK_FN float sqrt(float x) { return ::sqrtf(x); }
INK_FN float rsqrt(float x) { return 1.0f / ::sqrtf(x); }
INK_FN float tanh(float x) { return ::tanhf(x); }
INK_FN float fabs(float x) { return ::fabsf(x); }
INK_FN float floor(float x) { return ::floorf(x); }
INK_FN float ceil(float x) { return ::ceilf(x); }
INK_FN float rint(float x) { return ::rintf(x); }
INK_FN float round(float x) { return ::roundf(x); }
INK_FN float trunc(float x) { return ::truncf(x); }
INK_FN float pow(float x, float y) { return ::powf(x, y); }
INK_FN float sin(float x) { return ::sinf(x); }
INK_FN float cos(float x) { return ::cosf(x); }
INK_FN float fma(float a, float b, float c) { return ::fmaf(a, b, c); }
INK_FN float fmin(float a, float b) { return ::fminf(a, b); }
INK_FN float fmax(float a, float b) { return ::fmaxf(a, b); }
INK_FN float abs(float x) { return ::fabsf(x); }
INK_FN int abs(int x) { return x < 0 ? -x : x; }
INK_FN float sign(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }
INK_FN bool isnan(float x) { return x != x; }
INK_FN bool isinf(float x) { return ::fabsf(x) == INFINITY; }
INK_FN bool isfinite(float x) { return ::fabsf(x) < INFINITY; }
INK_FN float saturate(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
INK_FN float mix(float a, float b, float t) { return a + (b - a) * t; }
INK_FN float step(float e, float x) { return x < e ? 0.0f : 1.0f; }
template <class T> INK_FN T select(T a, T b, bool c) { return c ? b : a; }
#if defined(INK_CUDA)
INK_FN uint popcount(uint x) { return (uint) __popc(x); }
INK_FN uint clz(uint x) { return (uint) __clz((int) x); }
INK_FN uint ctz(uint x) { return x ? (uint) (__ffs((int) x) - 1) : 32u; }
INK_FN uint popcount(ulong x) { return (uint) __popcll(x); }
#else
INK_FN uint popcount(uint x) { return (uint) __builtin_popcount(x); }
INK_FN uint clz(uint x) { return x ? (uint) __builtin_clz(x) : 32u; }
INK_FN uint ctz(uint x) { return x ? (uint) __builtin_ctz(x) : 32u; }
INK_FN uint popcount(ulong x) { return (uint) __builtin_popcountll(x); }
#endif

template <class A, class B> INK_FN auto min(A a, B b) -> decltype(a + b) { typedef decltype(a + b) R; return (R) b < (R) a ? (R) b : (R) a; }
template <class A, class B> INK_FN auto max(A a, B b) -> decltype(a + b) { typedef decltype(a + b) R; return (R) a < (R) b ? (R) b : (R) a; }
template <class A, class B, class C> INK_FN auto clamp(A x, B lo, C hi) -> decltype(x + lo + hi) {
    typedef decltype(x + lo + hi) R; return (R) x < (R) lo ? (R) lo : ((R) hi < (R) x ? (R) hi : (R) x);
}
namespace precise { using ink_rt_ns_dummy = int; }
namespace fast { using ink_rt_ns_dummy = int; }

#define INK_VMAP1(NAME) \
    template <class T> INK_FN ink_v4<T> NAME(const ink_v4<T> & a) { return ink_v4<T>(T(NAME(a.x)), T(NAME(a.y)), T(NAME(a.z)), T(NAME(a.w))); } \
    template <class T> INK_FN ink_v2<T> NAME(const ink_v2<T> & a) { return ink_v2<T>(T(NAME(a.x)), T(NAME(a.y))); }
INK_VMAP1(exp) INK_VMAP1(fabs) INK_VMAP1(abs) INK_VMAP1(sqrt) INK_VMAP1(rsqrt) INK_VMAP1(tanh) INK_VMAP1(floor) INK_VMAP1(rint)
#undef INK_VMAP1
template <class T> INK_FN ink_v4<T> min(const ink_v4<T> & a, const ink_v4<T> & b) { return ink_v4<T>(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z), min(a.w, b.w)); }
template <class T> INK_FN ink_v4<T> max(const ink_v4<T> & a, const ink_v4<T> & b) { return ink_v4<T>(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)); }
template <class T> INK_FN ink_v4<T> min(const ink_v4<T> & a, typename ink_id<T>::type b) { return min(a, ink_v4<T>(b)); }
template <class T> INK_FN ink_v4<T> max(const ink_v4<T> & a, typename ink_id<T>::type b) { return max(a, ink_v4<T>(b)); }
template <class T> INK_FN ink_v4<T> clamp(const ink_v4<T> & x, typename ink_id<T>::type lo, typename ink_id<T>::type hi) { return min(max(x, lo), hi); }
template <class T> INK_FN ink_v4<T> clamp(const ink_v4<T> & x, const ink_v4<T> & lo, const ink_v4<T> & hi) { return min(max(x, lo), hi); }
INK_FN float dot(const float4 & a, const float4 & b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
INK_FN float dot(const float2 & a, const float2 & b) { return a.x * b.x + a.y * b.y; }
INK_FN float dot(const float3 & a, const float3 & b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
INK_FN half4 fma(const half4 & a, const half4 & b, const half4 & c) { return half4(half(fma((float) a.x, (float) b.x, (float) c.x)), half(fma((float) a.y, (float) b.y, (float) c.y)), half(fma((float) a.z, (float) b.z, (float) c.z)), half(fma((float) a.w, (float) b.w, (float) c.w))); }
INK_FN float4 fma(const float4 & a, const float4 & b, const float4 & c) { return float4(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w)); }
INK_FN float4 fma(const float4 & a, float b, float c) { return float4(fma(a.x, b, c), fma(a.y, b, c), fma(a.z, b, c), fma(a.w, b, c)); }
INK_FN float4 fma(const float4 & a, const float4 & b, float c) { return fma(a, b, float4(c)); }
INK_FN float4 fma(const float4 & a, float b, const float4 & c) { return fma(a, float4(b), c); }
namespace precise { INK_FN float fma(float a, float b, float c) { return ::fmaf(a, b, c); }
                    INK_FN float4 fma(const float4 & a, const float4 & b, const float4 & c) { return INK_NS::fma(a, b, c); } }

// ------------------------------------------------------------------------------------------
// simdgroup shuffles (target specific) and the reductions built on them (shared, so that the
// emulator and the GPUs add in the same order)
// ------------------------------------------------------------------------------------------
#if defined(INK_EMU)
template <class T> INK_FN T ink_shfl_any(T v, int src) {
    unsigned long long u = 0; memcpy(&u, &v, sizeof(T)); u = ink_emu_shfl(u, src); T r; memcpy(&r, &u, sizeof(T)); return r;
}
#define INK_LANE ((int) (threadIdx.x & 31u))
INK_FN float ink_shfl(float v, int src) { return ink_shfl_any(v, src & 31); }
INK_FN int   ink_shfl(int v, int src)   { return ink_shfl_any(v, src & 31); }
INK_FN uint  ink_shfl(uint v, int src)  { return ink_shfl_any(v, src & 31); }
INK_FN float ink_shfl_xor(float v, int m) { return ink_shfl_any(v, INK_LANE ^ m); }
INK_FN int   ink_shfl_xor(int v, int m)   { return ink_shfl_any(v, INK_LANE ^ m); }
INK_FN uint  ink_shfl_xor(uint v, int m)  { return ink_shfl_any(v, INK_LANE ^ m); }
INK_FN float ink_shfl_up(float v, int d) { const int l = INK_LANE; return ink_shfl_any(v, l >= d ? l - d : l); }
INK_FN int   ink_shfl_up(int v, int d)   { const int l = INK_LANE; return ink_shfl_any(v, l >= d ? l - d : l); }
INK_FN uint  ink_shfl_up(uint v, int d)  { const int l = INK_LANE; return ink_shfl_any(v, l >= d ? l - d : l); }
INK_FN void __syncthreads() { ink_emu_sync(); }
INK_FN void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
// all lanes of the simdgroup meet here (a rendezvous without data)
INK_FN void ink_sg_sync() { (void) ink_emu_shfl(0ull, INK_LANE); }
INK_FN uint atomicAdd(uint * p, uint v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
INK_FN uint atomicOr(uint * p, uint v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
INK_FN uint atomicAnd(uint * p, uint v) { return __atomic_fetch_and(p, v, __ATOMIC_SEQ_CST); }
INK_FN uint atomicMax(uint * p, uint v) { uint o = __atomic_load_n(p, __ATOMIC_SEQ_CST); while (o < v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {} return o; }
INK_FN uint atomicMin(uint * p, uint v) { uint o = __atomic_load_n(p, __ATOMIC_SEQ_CST); while (o > v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {} return o; }
INK_FN uint atomicExch(uint * p, uint v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
INK_FN uint atomicCAS(uint * p, uint cmp, uint v) { __atomic_compare_exchange_n(p, &cmp, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); return cmp; }
INK_FN uint ink_aload(const uint * p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
INK_FN void ink_astore(uint * p, uint v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
#elif defined(INK_HIP)
INK_FN float ink_shfl(float v, int src) { return __shfl(v, src & 31, 32); }
INK_FN int   ink_shfl(int v, int src)   { return __shfl(v, src & 31, 32); }
INK_FN uint  ink_shfl(uint v, int src)  { return (uint) __shfl((int) v, src & 31, 32); }
INK_FN float ink_shfl_xor(float v, int m) { return __shfl_xor(v, m, 32); }
INK_FN int   ink_shfl_xor(int v, int m)   { return __shfl_xor(v, m, 32); }
INK_FN uint  ink_shfl_xor(uint v, int m)  { return (uint) __shfl_xor((int) v, m, 32); }
INK_FN float ink_shfl_up(float v, int d) { return __shfl_up(v, (unsigned) d, 32); }
INK_FN int   ink_shfl_up(int v, int d)   { return __shfl_up(v, (unsigned) d, 32); }
INK_FN uint  ink_shfl_up(uint v, int d)  { return (uint) __shfl_up((int) v, (unsigned) d, 32); }
INK_FN uint ink_aload(const uint * p) { return *(const volatile uint *) p; }
INK_FN void ink_astore(uint * p, uint v) { *(volatile uint *) p = v; }
// wave-level barrier: the lanes of a wavefront run in step; this keeps the compiler from moving memory accesses across it
INK_FN void ink_sg_sync() { __builtin_amdgcn_wave_barrier(); }
#else
#define INK_FULL 0xffffffffu
INK_FN float ink_shfl(float v, int src) { return __shfl_sync(INK_FULL, v, src & 31, 32); }
INK_FN int   ink_shfl(int v, int src)   { return __shfl_sync(INK_FULL, v, src & 31, 32); }
INK_FN uint  ink_shfl(uint v, int src)  { return __shfl_sync(INK_FULL, v, src & 31, 32); }
INK_FN float ink_shfl_xor(float v, int m) { return __shfl_xor_sync(INK_FULL, v, m, 32); }
INK_FN int   ink_shfl_xor(int v, int m)   { return __shfl_xor_sync(INK_FULL, v, m, 32); }
INK_FN uint  ink_shfl_xor(uint v, int m)  { return __shfl_xor_sync(INK_FULL, v, m, 32); }
INK_FN float ink_shfl_up(float v, int d) { return __shfl_up_sync(INK_FULL, v, (unsigned) d, 32); }
INK_FN int   ink_shfl_up(int v, int d)   { return __shfl_up_sync(INK_FULL, v, (unsigned) d, 32); }
INK_FN uint  ink_shfl_up(uint v, int d)  { return __shfl_up_sync(INK_FULL, v, (unsigned) d, 32); }
INK_FN uint ink_aload(const uint * p) { return *(const volatile uint *) p; }
INK_FN void ink_astore(uint * p, uint v) { *(volatile uint *) p = v; }
INK_FN void ink_sg_sync() { __syncwarp(); }
#endif

#define INK_SIMD(T) \
    INK_FN T simd_shuffle(T v, ushort lane) { return ink_shfl(v, (int) lane); } \
    INK_FN T simd_shuffle_xor(T v, ushort m) { return ink_shfl_xor(v, (int) m); } \
    INK_FN T simd_broadcast(T v, ushort lane) { return ink_shfl(v, (int) lane); } \
    INK_FN T simd_sum(T v) { v += ink_shfl_xor(v, 16); v += ink_shfl_xor(v, 8); v += ink_shfl_xor(v, 4); v += ink_shfl_xor(v, 2); v += ink_shfl_xor(v, 1); return v; } \
    INK_FN T simd_max(T v) { for (int m = 16; m > 0; m >>= 1) { const T o = ink_shfl_xor(v, m); v = o > v ? o : v; } return v; } \
    INK_FN T simd_min(T v) { for (int m = 16; m > 0; m >>= 1) { const T o = ink_shfl_xor(v, m); v = o < v ? o : v; } return v; } \
    INK_FN T simd_prefix_inclusive_sum(T v) { const int l = (int) (threadIdx.x & 31u); for (int d = 1; d < 32; d <<= 1) { const T o = ink_shfl_up(v, d); if (l >= d) v += o; } return v; } \
    INK_FN T simd_prefix_exclusive_sum(T v) { return simd_prefix_inclusive_sum(v) - v; }
INK_SIMD(float) INK_SIMD(int) INK_SIMD(uint)
#undef INK_SIMD
INK_FN float4 simd_shuffle(const float4 & v, ushort lane) { return float4(ink_shfl(v.x, lane), ink_shfl(v.y, lane), ink_shfl(v.z, lane), ink_shfl(v.w, lane)); }
INK_FN float4 simd_shuffle_xor(const float4 & v, ushort m) { return float4(ink_shfl_xor(v.x, m), ink_shfl_xor(v.y, m), ink_shfl_xor(v.z, m), ink_shfl_xor(v.w, m)); }
INK_FN float4 simd_sum(const float4 & v) { return float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w)); }
INK_FN bool simd_any(bool b) { return simd_max((int) b) != 0; }
INK_FN bool simd_all(bool b) { return simd_min((int) b) != 0; }

namespace mem_flags { enum ink_mem_flags { mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_texture = 4 }; }
INK_FN void threadgroup_barrier(int flags) { if (flags & mem_flags::mem_device) __threadfence(); __syncthreads(); }
// Metal: the threads of one simdgroup meet, and memory they wrote before is visible after. Kernels use it between
// staging data in threadgroup memory and reading it when the threadgroup is one simdgroup.
INK_FN void simdgroup_barrier(int flags) { if (flags & mem_flags::mem_device) __threadfence(); ink_sg_sync(); }

// ------------------------------------------------------------------------------------------
// atomics
// ------------------------------------------------------------------------------------------
struct atomic_uint { uint v; };
struct atomic_int { int v; };
enum memory_order { memory_order_relaxed, memory_order_acquire, memory_order_release, memory_order_acq_rel, memory_order_seq_cst };
enum ink_thread_scope { thread_scope_thread, thread_scope_simdgroup, thread_scope_threadgroup, thread_scope_device };
INK_FN uint atomic_fetch_add_explicit(atomic_uint * p, uint v, memory_order) { return atomicAdd(&p->v, v); }
INK_FN uint atomic_fetch_sub_explicit(atomic_uint * p, uint v, memory_order) { return atomicAdd(&p->v, 0u - v); }
INK_FN uint atomic_fetch_or_explicit(atomic_uint * p, uint v, memory_order) { return atomicOr(&p->v, v); }
INK_FN uint atomic_fetch_and_explicit(atomic_uint * p, uint v, memory_order) { return atomicAnd(&p->v, v); }
INK_FN uint atomic_fetch_max_explicit(atomic_uint * p, uint v, memory_order) { return atomicMax(&p->v, v); }
INK_FN uint atomic_fetch_min_explicit(atomic_uint * p, uint v, memory_order) { return atomicMin(&p->v, v); }
INK_FN uint atomic_exchange_explicit(atomic_uint * p, uint v, memory_order) { return atomicExch(&p->v, v); }
INK_FN uint atomic_load_explicit(const atomic_uint * p, memory_order) { return ink_aload(&p->v); }
INK_FN void atomic_store_explicit(atomic_uint * p, uint v, memory_order) { ink_astore(&p->v, v); }
INK_FN int atomic_fetch_add_explicit(atomic_int * p, int v, memory_order) { return (int) atomicAdd((uint *) &p->v, (uint) v); }
INK_FN int atomic_load_explicit(const atomic_int * p, memory_order) { return (int) ink_aload((const uint *) &p->v); }
INK_FN void atomic_store_explicit(atomic_int * p, int v, memory_order) { ink_astore((uint *) &p->v, (uint) v); }
INK_FN void atomic_thread_fence(int, memory_order, ink_thread_scope) { __threadfence(); }

// ------------------------------------------------------------------------------------------
// Expert pool (see gpu/xpool.rs). A GPU with its own memory holds the dense weights and a pool of
// MoE experts in one "weight image" W. An expert tensor has a tagged base: bit 63 set, table row
// in bits 32..37. The image header has two tables of u32 per (row, expert):
//   XTAB at byte 4096:              0 = not in the pool, 1 = requested, else (offset from W) >> 8
//   XUSE at byte 4096 + 64*128*4:   set to 1 when a kernel uses the expert (for eviction)
// and at byte 16 the (offset >> 8) of a region that is always valid to read.
// and at byte 8 the address of the context words. A kernel that needs an expert that is not in the
// pool records the table index in the context words and sets the fault flag. Every kernel notes
// its launch number when it starts with the flag clear, so the host knows which launch faulted:
// it loads the expert and runs the launches again from that one (gpu/cudalike.rs).
// ------------------------------------------------------------------------------------------
#define INK_XTAG 0x8000000000000000ull
#define INK_XROWS 64u
#define INK_CTX_RECORDS 4000u
INK_FN void ink_xfault(const uchar * W, uint * tab, uint i) {
    uint * ctx = *(uint * const *) (W + 8);          // the image header has the address of the context words
    if (atomicCAS(tab + i, 0u, 1u) == 0u) {
        const uint n = atomicAdd(ctx + 1, 1u);
        if (n < INK_CTX_RECORDS) ctx[4 + n] = i; else ink_astore(tab + i, 0u);
    }
    ink_astore(ctx, 1u);
}
INK_FN ulong ink_xw(const uchar * W, ulong tbase, uint e, ulong ebytes) {
    if (!(tbase & INK_XTAG)) return tbase + (ulong) e * ebytes;
    uint * tab = (uint *) (W + 4096);
    const uint i = ((uint) (tbase >> 32) & (INK_XROWS - 1u)) * 128u + e;
    const uint v = ink_aload(tab + i);
    if (v >= 2u) {
        uint * use = tab + INK_XROWS * 128u + i;
        if (*use == 0u) *use = 1u;
        return (ulong) v << 8;
    }
    ink_xfault(W, tab, i);
    return (ulong) ((const uint *) W)[4] << 8;
}
INK_FN bool ink_xguard(const uchar * W, ulong tbase, const float * sel, uint n) {
    if (!(tbase & INK_XTAG)) return true;
    uint * tab = (uint *) (W + 4096);
    const uint r = ((uint) (tbase >> 32) & (INK_XROWS - 1u)) * 128u;
    bool ok = true;
    for (uint k = 0; k < n; k++) {
        const uint i = r + (uint) (int) sel[k];
        if (ink_aload(tab + i) < 2u) { ink_xfault(W, tab, i); ok = false; }
    }
    return ok;
}
#if defined(INK_XALL)
// Every expert is on the device for the whole run (the pool holds all of them; the driver sets INK_XALL after the
// preload): there are no faults, so a thread does not check the residency of the experts of its token (16 table
// reads per thread in the MoE kernels) and does not mark the expert it reads as used.
INK_FN ulong ink_xw_all(const uchar * W, ulong tbase, uint e, ulong ebytes) {
    if (!(tbase & INK_XTAG)) return tbase + (ulong) e * ebytes;
    const uint * tab = (const uint *) (W + 4096);
    return (ulong) tab[((uint) (tbase >> 32) & (INK_XROWS - 1u)) * 128u + e] << 8;
}
#define INK_XW(W, tbase, e, ebytes) ink_xw_all((const uchar *) (W), (tbase), (uint) (e), (ulong) (ebytes))
#define INK_XGUARD(W, tbase, sel, n)
#else
#define INK_XW(W, tbase, e, ebytes) ink_xw((const uchar *) (W), (tbase), (uint) (e), (ulong) (ebytes))
#define INK_XGUARD(W, tbase, sel, n) do { if (!ink_xguard((const uchar *) (W), (tbase), (sel), (uint) (n))) return; } while (0)
#endif

// ------------------------------------------------------------------------------------------
// Wide loads. A vector here has the alignment of its element (the kernels cast pointers of any alignment to vector
// pointers), so `*(const float4 *) p` is four loads. Where a kernel knows that an address is 16-byte aligned it can
// ask for one load of 16 bytes (NVIDIA: `ld.global.v4`); elsewhere these are the four loads.
// ------------------------------------------------------------------------------------------
INK_FN float4 ink_ld4f(const float * p) {
#if defined(INK_CUDA)
    float4 r;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
#elif defined(INK_HIP)
    typedef float ink_f4_16 __attribute__((ext_vector_type(4), aligned(16)));
    ink_f4_16 v = *(const ink_f4_16 *) p;
    return float4(v[0], v[1], v[2], v[3]);
#else
    return float4(p[0], p[1], p[2], p[3]);
#endif
}
INK_FN uint4 ink_ld4u(const uint * p) {
#if defined(INK_CUDA)
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#elif defined(INK_HIP)
    typedef uint ink_u4_16 __attribute__((ext_vector_type(4), aligned(16)));
    ink_u4_16 v = *(const ink_u4_16 *) p;
    return uint4(v[0], v[1], v[2], v[3]);
#else
    return uint4(p[0], p[1], p[2], p[3]);
#endif
}

// a * b + c that must give the bits of the CPU's separate multiply and add (the cartridge kernels: their result is
// compared with the CPU decoder bit for bit). hiprtc (clang) contracts the two into one fused instruction unless
// told not to. NVRTC and the emulator get the plain expression, as the kernels had it before this helper existed:
// the mount on NVIDIA is bit-identical to the CPU decoder with it.
#if defined(INK_HIP)
INK_FN float ink_mul_add_nofma(float a, float b, float c) {
    #pragma clang fp contract(off)
    return a * b + c;
}
#else
#define ink_mul_add_nofma(a, b, c) ((a) * (b) + (c))
#endif

// ------------------------------------------------------------------------------------------
// 8x8 simdgroup matrices. A loaded matrix is a view of memory that stays unchanged until the
// next barrier (this is how every kernel uses it); the accumulator keeps 2 of the 64 result
// elements in each of the 32 lanes. m(i, j) = p[i * stride + j], or p[j * stride + i] transposed.
// ------------------------------------------------------------------------------------------
template <class T> struct ink_sgm {
    const T * p; uint stride; uint tr;
    float acc[2];
    INK_FN float at(uint i, uint j) const { return (float) (tr ? p[j * stride + i] : p[i * stride + j]); }
};
typedef ink_sgm<float> simdgroup_float8x8;
typedef ink_sgm<half> simdgroup_half8x8;
template <class T, int C, int R> INK_FN ink_sgm<T> make_filled_simdgroup_matrix(float v) {
    ink_sgm<T> m; m.p = 0; m.stride = 0; m.tr = 0; m.acc[0] = v; m.acc[1] = v; return m;
}
template <class T> INK_FN void simdgroup_load(ink_sgm<T> & m, const T * p, ulong stride = 8, ulong2 origin = ulong2(0, 0), bool transpose = false) {
    m.p = p + origin.y * stride + origin.x; m.stride = (uint) stride; m.tr = transpose ? 1u : 0u;
}
template <class TA, class TB> INK_FN void simdgroup_multiply_accumulate(ink_sgm<float> & d, const ink_sgm<TA> & a, const ink_sgm<TB> & b, const ink_sgm<float> & c) {
    const uint lane = threadIdx.x & 31u;
    float r[2];
    for (uint e = 0; e < 2; e++) {
        const uint idx = lane * 2 + e, i = idx >> 3, j = idx & 7u;
        float s = c.acc[e];
        for (uint k = 0; k < 8; k++) s += a.at(i, k) * b.at(k, j);
        r[e] = s;
    }
    d.acc[0] = r[0]; d.acc[1] = r[1];
}
template <class TA, class TB> INK_FN void simdgroup_multiply(ink_sgm<float> & d, const ink_sgm<TA> & a, const ink_sgm<TB> & b) {
    ink_sgm<float> z; z.acc[0] = 0.0f; z.acc[1] = 0.0f; simdgroup_multiply_accumulate(d, a, b, z);
}
template <class T> INK_FN void simdgroup_store(const ink_sgm<float> & m, T * p, ulong stride = 8, ulong2 origin = ulong2(0, 0), bool transpose = false) {
    const uint lane = threadIdx.x & 31u;
    T * q = p + origin.y * stride + origin.x;
    for (uint e = 0; e < 2; e++) {
        const uint idx = lane * 2 + e, i = idx >> 3, j = idx & 7u;
        if (transpose) q[j * stride + i] = T(m.acc[e]); else q[i * stride + j] = T(m.acc[e]);
    }
}

// ------------------------------------------------------------------------------------------
// Metal 4 tensors (MetalPerformancePrimitives matmul2d). On Apple GPUs these run on the neural
// accelerators; here each thread computes its own elements of the result with plain dot products.
//
// A 2-D tensor is a view of memory: element (i0, i1) is p[i0 * s0 + i1 * s1]. `dextents(n0, n1)`:
// n0 is the inner (contiguous) extent. An inline tensor has s0 = 1, s1 = n0.
//
// matmul2d<M, N, K, transposeLeft, transposeRight, reducedPrecision, mode, execution>:
//   C(m, n) (+)= sum_k L(m, k) * R(k, n)
//   left  tensor: extents (K, M); with transposeLeft  (M, K)
//   right tensor: extents (N, K); with transposeRight (K, N)
//   result:       extents (N, M)  -> index [0] = n, index [1] = m
// (The translator turns `matmul2d<matmul2d_descriptor(M, N, K, ...), E>` into this argument list.)
//
// The result is a "cooperative tensor": its N * M elements are spread over the P threads of the
// execution scope (a simdgroup: 32; `execution_simdgroups<S>`: 32 * S). Element i of thread p:
//   g = p * capacity + i,  m = g / N,  n = g % N                    (capacity = N * M / P)
// so a thread holds runs of consecutive n of one m ("quads" in the kernels). One shape has the
// layout the engine verifies at load (Engine::layout_ok): N = 64 with capacity 32 keeps rows r and
// r + 32 of one token in the same thread (elements i and i + 16).
// ------------------------------------------------------------------------------------------
// tensor cores: NVIDIA only, set by the driver for sm_80 and newer (`INK_TC=0` in the environment switches it off)
#if defined(INK_CUDA) && defined(INK_TC) && INK_TC
#define INK_TC_ON 1
#else
#define INK_TC_ON 0
#endif

template <class I, int R> struct dextents {
    I e[R];
    INK_FN dextents(I a, I b) { e[0] = a; e[1] = b; }
};
template <class T, int N> struct array {
    T v[N];
    INK_FN T & operator[](int i) { return v[i]; }
    INK_FN const T & operator[](int i) const { return v[i]; }
};
struct tensor_inline {};
struct tensor_handle {};
template <class T, class E = dextents<int32_t, 2>, class Kind = tensor_inline> struct tensor {
    T * p; int n0, n1, s0, s1;
    INK_FN tensor(T * ptr, const dextents<int32_t, 2> & ex) : p(ptr), n0(ex.e[0]), n1(ex.e[1]), s0(1), s1(ex.e[0]) {}
    INK_FN tensor(T * ptr, const dextents<int32_t, 2> & ex, const array<int, 2> & st) : p(ptr), n0(ex.e[0]), n1(ex.e[1]), s0(st.v[0]), s1(st.v[1]) {}
    INK_FN tensor(T * ptr, int a, int b, int c, int d) : p(ptr), n0(a), n1(b), s0(c), s1(d) {}
    /// the tensor that starts at element (o0, o1)
    INK_FN tensor slice(int o0, int o1) const { return tensor(p + (long long) o0 * s0 + (long long) o1 * s1, n0 - o0, n1 - o1, s0, s1); }
    INK_FN T & at(int i0, int i1) const { return p[(long long) i0 * s0 + (long long) i1 * s1]; }
};
template <class T> tensor(T *, dextents<int32_t, 2>) -> tensor<T, dextents<int32_t, 2>, tensor_inline>;
template <class T> tensor(T *, dextents<int32_t, 2>, array<int, 2>) -> tensor<T, dextents<int32_t, 2>, tensor_inline>;

struct execution_thread { enum { threads = 1 }; };
struct execution_simdgroup { enum { threads = 32 }; };
template <int S> struct execution_simdgroups { enum { threads = 32 * S }; };

/// result of a matmul2d over P threads: N (inner) x M (outer) elements of type V
template <class V, int M, int N, int P> struct ink_coop {
    enum { CAP = (N * M + P - 1) / P };
    V v[CAP];
    INK_FN uint me() const { return P == 32 ? (threadIdx.x & 31u) : threadIdx.x; }
    INK_FN int get_capacity() const { return CAP; }
    /// (n, m) of element i of this thread
    INK_FN array<int, 2> get_multidimensional_index(int i) const {
        const uint p = me();
        array<int, 2> r;
#if INK_TC_ON
        // tensor cores, prefill attention (8 warps; see ink_mm_tc_qk and ink_mm_tc_pv): warp w has the queries
        // 16 (w / 4) .. + 15; its accumulators are blocks of 8 columns, and in each block a thread (g, t) holds the
        // queries g and g + 8 with the columns 2t and 2t + 1
        if (P == 256 && M == 32 && (N == 64 || N == 128)) {
            const int w = (int) (p >> 5), g = (int) ((p >> 2) & 7u), t = (int) (p & 3u), per = N / 32;      // blocks per warp: 2 or 4
            r.v[1] = 16 * (w >> 2) + g + 8 * ((i >> 1) & 1);
            r.v[0] = 8 * (per * (w & 3) + (i >> 2)) + 2 * t + (i & 1);
            return r;
        }
        // tensor cores, the small-batch products of the verify step and of the drafter (see ink_mm_tc_r16xt8): a thread
        // (g, t) holds the rows g and g + 8 for the tokens 2t and 2t + 1
        if (P == 32 && M == 8 && N == 16) { r.v[0] = (int) (p >> 2) + 8 * (i >> 1); r.v[1] = 2 * (int) (p & 3u) + (i & 1); return r; }
        // tensor cores: the layout of the m16n8k16 accumulators (see ink_mm_tc_16x64x32)
        if (N == 64 && CAP == 32) { r.v[1] = (int) (p >> 2) + 8 * (i >> 4); r.v[0] = 8 * ((i & 15) >> 1) + 2 * (int) (p & 3u) + (i & 1); }
#else
        if (N == 64 && CAP == 32) { r.v[1] = (int) (p / 2u); r.v[0] = (i / 16) * 32 + (int) (p % 2u) * 16 + (i % 16); }
#endif
        else { const uint g = p * (uint) CAP + (uint) i; r.v[1] = (int) (g / (uint) N); r.v[0] = (int) (g % (uint) N); }
        return r;
    }
    INK_FN bool is_valid_element(int i) const { const uint p = me(); return p < (uint) P && (p * (uint) CAP + (uint) i) < (uint) (N * M); }
    INK_FN V & operator[](int i) { return v[i]; }
    INK_FN const V & operator[](int i) const { return v[i]; }
    /// write this thread's elements that lie inside the destination
    template <class T, class E, class Kd> INK_FN void store(const tensor<T, E, Kd> & d) const {
        #pragma unroll
        for (int i = 0; i < CAP; i++) {
            if (!is_valid_element(i)) continue;
            const array<int, 2> ix = get_multidimensional_index(i);
            if (ix.v[0] < d.n0 && ix.v[1] < d.n1) d.at(ix.v[0], ix.v[1]) = T(v[i]);
        }
    }
    template <class T, class E, class Kd> INK_FN void load(const tensor<T, E, Kd> & d) {
        #pragma unroll
        for (int i = 0; i < CAP; i++) {
            if (!is_valid_element(i)) continue;
            const array<int, 2> ix = get_multidimensional_index(i);
            v[i] = (ix.v[0] < d.n0 && ix.v[1] < d.n1) ? V(d.at(ix.v[0], ix.v[1])) : V(0);
        }
    }
};

// ---- the hot shape of the fp16 GEMMs (prefill.metal, SGOP): 16 tokens x 64 rows x 32 k per simdgroup, accumulate.
// Thread p holds token p / 2 and the rows nb .. nb + 15 and 32 + nb .. 32 + nb + 15 (nb = 16 * (p & 1)); element i
// is row (i / 16) * 32 + nb + i % 16. The arithmetic per element is that of the generic loop in matmul2d::run (a sum
// of 32 products that starts at zero and runs in k order, then one add to the accumulator), so the results are the
// same bits. What differs is the order of the work: the 32 inputs of the token are converted once and stay in
// registers, the row addresses are constants of the loop, and INK_MM_R rows advance together, so that the sum of
// one row does not wait for the sum of another.
//   INK_MM_VARIANT 0: the generic loop for every shape.  1 (default): this function for the hot shape.
//   INK_MM_R: rows that advance together (1, 2, 4, 8 or 16).
#ifndef INK_MM_VARIANT
#if defined(INK_HIP)
#define INK_MM_VARIANT 2
#else
#define INK_MM_VARIANT 1
#endif
#endif
#ifndef INK_MM_R
#define INK_MM_R 4
#endif
template <class TA, class TB, class V>
INK_FN void ink_mm_sg_16x64x32(const TA * xp, int lk, const TB * wp, V * acc, uint p) {
#if defined(INK_HIP)
    if constexpr (sizeof(TA) == 2 && sizeof(TB) == 2 && sizeof(V) == 4) {
        typedef _Float16 ink_h2 __attribute__((ext_vector_type(2)));
        ink_h2 x2[16];
        if (lk >= 32) {
            const ink_h2 * xp2 = (const ink_h2 *) (const void *) xp;
            #pragma unroll
            for (int k = 0; k < 16; k++) x2[k] = xp2[k];
        } else {
            const _Float16 * xh = (const _Float16 *) (const void *) xp;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                const int i0 = k * 2;
                x2[k] = ink_h2{ i0 < lk ? xh[i0] : (_Float16) 0.0f, i0 + 1 < lk ? xh[i0 + 1] : (_Float16) 0.0f };
            }
        }
        const ink_h2 * w0 = (const ink_h2 *) (const void *) (wp + (p & 1u) * (16u * 32u));
        #pragma unroll 1
        for (int hf = 0; hf < 2; hf++) {
            const ink_h2 * wb2 = w0 + hf * (32 * 16);
            V * a = acc + hf * 16;
            #pragma unroll 1
            for (int g = 0; g < 16; g += INK_MM_R) {
                float s[INK_MM_R];
                #pragma unroll
                for (int j = 0; j < INK_MM_R; j++) s[j] = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; k++) {
                    const ink_h2 xk = x2[k];
                    #pragma unroll
                    for (int j = 0; j < INK_MM_R; j++) {
                        const ink_h2 wv = wb2[(g + j) * 16 + k];
#if defined(__AMDGCN_FEATURE_DOT2_INSTS__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__)
                        s[j] = __builtin_amdgcn_fdot2(xk, wv, s[j], false);
#else
                        s[j] = fmaf((float) xk[0], (float) wv[0], s[j]);
                        s[j] = fmaf((float) xk[1], (float) wv[1], s[j]);
#endif
                    }
                }
                #pragma unroll
                for (int j = 0; j < INK_MM_R; j++) a[g + j] = V((float) a[g + j] + s[j]);
            }
        }
        return;
    }
#endif
    float x[32];        // (inputs past the end of a short last k-step are zeros and are not read)
    #pragma unroll
    for (int k = 0; k < 32; k++) x[k] = k < lk ? (float) xp[k] : 0.0f;
    const TB * w0 = wp + (p & 1u) * (16u * 32u);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
        const TB * wb = w0 + hf * (32 * 32);
        V * a = acc + hf * 16;
        #pragma unroll
        for (int g = 0; g < 16; g += INK_MM_R) {
            float s[INK_MM_R];
            #pragma unroll
            for (int j = 0; j < INK_MM_R; j++) s[j] = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; k++)
#if INK_MM_VARIANT == 2      // (measurement: a fused multiply-add written out, to see what the compiler does with the line below)
                for (int j = 0; j < INK_MM_R; j++) s[j] = fmaf(x[k], (float) wb[(g + j) * 32 + k], s[j]);
#else
                for (int j = 0; j < INK_MM_R; j++) s[j] += x[k] * (float) wb[(g + j) * 32 + k];
#endif
            for (int j = 0; j < INK_MM_R; j++) a[g + j] = V((float) a[g + j] + s[j]);
        }
    }
}

#if INK_TC_ON
// ---- the same shape on NVIDIA tensor cores (sm_80 and newer; the driver sets INK_TC and INK_ACC_WIDTH 2).
// One PTX instruction, mma.sync.aligned.m16n8k16 with f16 inputs and f32 accumulators, multiplies a 16 x 16 block of A
// with a 16 x 8 block of B for the whole warp. Here A is the token block (16 tokens x 16 k) and B the weight block
// (16 k x 8 rows), so a k-step of 32 with 64 rows is 2 x 8 instructions.
// The registers of a thread are fixed by the PTX ISA ("Matrix fragments for mma.m16n8k16 with floating point type").
// With g = lane / 4 and t = lane % 4:
//   A, four registers of two halves:  (token g, k 2t..2t+1), (token g+8, k 2t..2t+1), (token g, k 2t+8..), (token g+8, k 2t+8..)
//   B, two registers of two halves:   (k 2t..2t+1, row g), (k 2t+8..2t+9, row g)
//   C / D, four floats:               (token g, row 2t), (token g, row 2t+1), (token g+8, row 2t), (token g+8, row 2t+1)
// So a thread accumulates, for the tokens g and g + 8, the rows 2t and 2t + 1 of each block of 8 rows: pairs of
// consecutive rows, and row r together with row r + 32. That is the "pair" layout the kernels have for Apple M1-M4
// (INK_ACC_WIDTH 2). Element i of the thread: token g + 8 * (i / 16), row 8 * ((i % 16) / 2) + 2t + i % 2.
// The ISA leaves the order of the accumulation and the rounding open (with f32 accumulators: at least single
// precision), so the low bits differ from the scalar loop.
INK_FN uint ink_ld2h(const ushort * p) { return *(const uint *) p; }
// (written out without loops: with constant indices the compiler keeps the 32 accumulators in registers over
//  the whole k loop of the kernel; with a loop around the instruction they went to stack memory)
#define INK_MMA(nb, kb) { \
    const uint b0 = ink_ld2h(wg + (nb) * 256 + (kb)), b1 = ink_ld2h(wg + (nb) * 256 + (kb) + 8); \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                 : "=f"(acc[2 * (nb)]), "=f"(acc[2 * (nb) + 1]), "=f"(acc[16 + 2 * (nb)]), "=f"(acc[17 + 2 * (nb)]) \
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), \
                   "f"(acc[2 * (nb)]), "f"(acc[2 * (nb) + 1]), "f"(acc[16 + 2 * (nb)]), "f"(acc[17 + 2 * (nb)])); }
#define INK_MMA_OP(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3));

// ---- prefill attention on tensor cores (k_attn_h: 32 queries, chunks of 64 keys, 8 warps).
// Scores S[32 q][64 keys] = Q[32][128] . K[64][128]^T. Warp w: queries 16 (w / 4) + .., keys 16 (w % 4) + .. (two blocks
// of 8). A is a block of Q (16 queries x 16 dims), B a block of K^T (16 dims x 8 keys): both are pairs of consecutive
// dims in memory. q, k: halves, 4-byte aligned, even row strides; nq queries exist; all 64 keys are read.
#define INK_QK_STEP(kb) { \
    const uint a0 = h0 ? ink_ld2h(x0 + (kb)) : 0u, a1 = h1 ? ink_ld2h(x1 + (kb)) : 0u; \
    const uint a2 = h0 ? ink_ld2h(x0 + (kb) + 8) : 0u, a3 = h1 ? ink_ld2h(x1 + (kb) + 8) : 0u; \
    { const uint b0 = ink_ld2h(k0 + (kb)), b1 = ink_ld2h(k0 + (kb) + 8); INK_MMA_OP(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1) } \
    { const uint b0 = ink_ld2h(k1 + (kb)), b1 = ink_ld2h(k1 + (kb) + 8); INK_MMA_OP(acc[4], acc[5], acc[6], acc[7], a0, a1, a2, a3, b0, b1) } }
template <int CAP>
INK_FN void ink_mm_tc_qk(const ushort * q, long long qs1, int nq, const ushort * k, long long ks1, float (& acc)[CAP], uint p) {
    const int w = (int) (p >> 5), g = (int) ((p >> 2) & 7u), t2 = 2 * (int) (p & 3u), q0 = 16 * (w >> 2) + g;
    const bool h0 = q0 < nq, h1 = q0 + 8 < nq;
    const ushort * x0 = q + (long long) q0 * qs1 + t2;
    const ushort * x1 = q + (long long) (q0 + 8) * qs1 + t2;
    const ushort * k0 = k + (long long) (16 * (w & 3) + g) * ks1 + t2;
    const ushort * k1 = k0 + 8 * ks1;
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f; acc[4] = 0.0f; acc[5] = 0.0f; acc[6] = 0.0f; acc[7] = 0.0f;
    INK_QK_STEP(0) INK_QK_STEP(16) INK_QK_STEP(32) INK_QK_STEP(48) INK_QK_STEP(64) INK_QK_STEP(80) INK_QK_STEP(96) INK_QK_STEP(112)
}
// Values O[32 q][128 dims] += P[32][64 keys] . V[64 keys][128]. Warp w: queries 16 (w / 4) + .., dims 32 (w % 4) + ..
// (four blocks of 8). A is a block of P (16 queries x 16 keys, pairs of consecutive keys in the threadgroup tile).
// B is a block of V (16 keys x 8 dims): a register holds two consecutive KEYS of one dim, which are HD apart in
// memory, so it is put together from two loads. pr: 32 x 64 halves (16-byte aligned); v: halves, row stride vs1.
#define INK_PV_B(b, kb) { \
    const ushort * vc = v + (8 * (4 * (w & 3) + (b)) + g) + ((kb) + t2) * vs1; \
    const uint b0 = (uint) vc[0] | ((uint) vc[vs1] << 16), b1 = (uint) vc[8 * vs1] | ((uint) vc[9 * vs1] << 16); \
    INK_MMA_OP(acc[4 * (b)], acc[4 * (b) + 1], acc[4 * (b) + 2], acc[4 * (b) + 3], a0, a1, a2, a3, b0, b1) }
#define INK_PV_STEP(kb) { \
    const uint a0 = ink_ld2h(p0 + (kb)), a1 = ink_ld2h(p1 + (kb)), a2 = ink_ld2h(p0 + (kb) + 8), a3 = ink_ld2h(p1 + (kb) + 8); \
    INK_PV_B(0, kb) INK_PV_B(1, kb) INK_PV_B(2, kb) INK_PV_B(3, kb) }
template <int CAP>
INK_FN void ink_mm_tc_pv(const ushort * pr, const ushort * v, long long vs1, float (& acc)[CAP], uint p) {
    const int w = (int) (p >> 5), g = (int) ((p >> 2) & 7u), t2 = 2 * (int) (p & 3u), q0 = 16 * (w >> 2) + g;
    const ushort * p0 = pr + q0 * 64 + t2;
    const ushort * p1 = p0 + 8 * 64;
    INK_PV_STEP(0) INK_PV_STEP(16) INK_PV_STEP(32) INK_PV_STEP(48)
}

// ---- the small-batch products of the speculative verify step and of the drafter (verify.metal k_gemm_tc16_* and
// k_moe_tc16_*, dspark.metal k_ds_base_logits_q6k_tc): up to 8 tokens x 16 rows per simdgroup, k-steps of 32, 64 or 128.
// Here A is the weight tile (16 rows x 16 k) and B the token block (16 k x 8 tokens), so the result block is
// 16 rows x 8 tokens: a thread (g, t) holds the rows g and g + 8 for the tokens 2t and 2t + 1 (element i: row
// g + 8 * (i / 2), token 2t + i % 2), and its B registers belong to token g.
// x: the token rows (halves, row stride xs1); a register is put together from two 16-bit loads, so 2-byte alignment is
// enough. nt tokens exist. w: the tile, 16 rows x K halves in threadgroup memory (16-byte aligned). The k-step is
// complete: the kernels step through K in multiples of the tile width.
#define INK_V8_STEP(kb) { \
    const uint a0 = ink_ld2h(w0 + (kb)), a1 = ink_ld2h(w1 + (kb)), a2 = ink_ld2h(w0 + (kb) + 8), a3 = ink_ld2h(w1 + (kb) + 8); \
    const uint b0 = h ? ((uint) xg[(kb)] | ((uint) xg[(kb) + 1] << 16)) : 0u; \
    const uint b1 = h ? ((uint) xg[(kb) + 8] | ((uint) xg[(kb) + 9] << 16)) : 0u; \
    INK_MMA_OP(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1) }
template <int K, int CAP>
INK_FN void ink_mm_tc_r16xt8(const ushort * x, long long xs1, int nt, const ushort * w, float (& acc)[CAP], uint p) {
    const int g = (int) (p >> 2), t2 = 2 * (int) (p & 3u);
    const bool h = g < nt;                         // a token that does not exist is zeros and is not read
    const ushort * xg = x + (long long) g * xs1 + t2;
    const ushort * w0 = w + g * K + t2;
    const ushort * w1 = w0 + 8 * K;
    INK_V8_STEP(0) INK_V8_STEP(16)
    if constexpr (K >= 64) { INK_V8_STEP(32) INK_V8_STEP(48) }
    if constexpr (K >= 128) { INK_V8_STEP(64) INK_V8_STEP(80) INK_V8_STEP(96) INK_V8_STEP(112) }
}

// two consecutive halves of a token row; a k-step that is shorter than 32 gets zeros past its end
#define INK_LDX(ptr, k) ((k) + 1 < lk ? ink_ld2h((ptr) + (k)) : ((k) < lk ? (uint) (ptr)[k] : 0u))
#define INK_MMA_K(kb) { \
    const uint a0 = h0 ? INK_LDX(x0, (kb) + t2) : 0u, a1 = h1 ? INK_LDX(x1, (kb) + t2) : 0u; \
    const uint a2 = h0 ? INK_LDX(x0, (kb) + t2 + 8) : 0u, a3 = h1 ? INK_LDX(x1, (kb) + t2 + 8) : 0u; \
    INK_MMA(0, kb) INK_MMA(1, kb) INK_MMA(2, kb) INK_MMA(3, kb) INK_MMA(4, kb) INK_MMA(5, kb) INK_MMA(6, kb) INK_MMA(7, kb) }
// x: the token rows (halves, row stride xs1, 4-byte aligned, xs1 even); nt tokens and lk inputs exist.
// w: the weight tile, 64 rows x 32 halves, 4-byte aligned.
template <int CAP>
INK_FN void ink_mm_tc_16x64x32(const ushort * x, long long xs1, int nt, int lk, const ushort * w, float (& acc)[CAP], uint p) {
    const int g = (int) (p >> 2), t2 = 2 * (int) (p & 3u);
    const bool h0 = g < nt, h1 = g + 8 < nt;       // tokens that do not exist are zeros and are not read
    const ushort * x0 = x + (long long) g * xs1;
    const ushort * x1 = x + (long long) (g + 8) * xs1;
    const ushort * wg = w + g * 32 + t2;
    INK_MMA_K(0)
    INK_MMA_K(16)
}
#endif

// ---- the relative-bias product of prefill attention (k_attn_h): G[32 q][96] = R[32][16] . B[96][16]^T with fp32
// operands. Thread p holds the 12 columns (p % 8) * 12 .. of query p / 8 (the layout of the generic loop, and its
// arithmetic); the row of R stays in registers.
template <class TA, class TB, class V, int CAP>
INK_FN void ink_mm_g_32x96x16(const TA * rrow, bool have, const TB * b, long long bs1, V (& acc)[CAP], uint p) {
    float r[16];
    #pragma unroll
    for (int k = 0; k < 16; k++) r[k] = have ? (float) rrow[k] : 0.0f;
    const TB * b0 = b + (long long) ((p & 7u) * 12u) * bs1;
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; k++) {
#if defined(INK_HIP)
            s = fmaf(r[k], (float) b0[i * bs1 + k], s);
#else
            s += r[k] * (float) b0[i * bs1 + k];
#endif
        }
        acc[i] = V(have ? s : 0.0f);
    }
}

namespace mpp { namespace tensor_ops {
struct matmul2d_descriptor { enum mode { multiply = 0, multiply_accumulate = 1 }; };
template <int M, int N, int K, bool TL, bool TR, bool RP, int MODE, class EX> struct matmul2d {
    template <class L, class R, class V> INK_FN ink_coop<V, M, N, EX::threads> get_destination_cooperative_tensor() const {
        ink_coop<V, M, N, EX::threads> c;
        #pragma unroll
        for (int i = 0; i < (int) ink_coop<V, M, N, EX::threads>::CAP; i++) c.v[i] = V(0);
        return c;
    }
    template <class TA, class EA, class KA, class TB, class EB, class KB, class V>
    INK_FN void run(const tensor<TA, EA, KA> & l, const tensor<TB, EB, KB> & r, ink_coop<V, M, N, EX::threads> & c) const {
#ifdef INK_MATMUL_NOP
        // timing experiment only (wrong results): INK_KERNEL_FLAGS=-DINK_MATMUL_NOP shows what a kernel costs
        // without its multiply (weight staging, barriers, epilogue)
        return;
#endif
        // The hot shape (prefill.metal, SGOP) has its own code, chosen at compile time. There is no fallback at run time:
        // a loop with a variable index into the accumulators anywhere in the kernel makes the compiler keep all of them
        // in stack memory, and that costs more than the multiply. Requirements, which the kernels meet: the left tensor
        // has contiguous rows of halves (stride 1 in k, even row stride, 4-byte aligned), the right tensor is an inline
        // tile of 64 rows x 32 (threadgroup memory, 16-byte aligned by the translator).
#if INK_MM_VARIANT
        if constexpr (M == 32 && N == 96 && K == 16 && !TL && TR && MODE == 0 && (int) EX::threads == 256) {
            const uint p = c.me();
            const int m = (int) (p >> 3);
            ink_mm_g_32x96x16(l.p + (long long) m * l.s1, m < l.n1, r.p, r.s1, c.v, p);
            return;
        }
#endif
#if INK_TC_ON
        // prefill attention, fp16 K/V (with the 8-bit K/V cache the operands are not halves: the generic loop)
        if constexpr (M == 32 && N == 64 && K == 128 && !TL && TR && MODE == 0 && (int) EX::threads == 256
                      && sizeof(TA) == 2 && sizeof(TB) == 2 && sizeof(V) == 4) {
            ink_mm_tc_qk((const ushort *) (const void *) l.p, l.s1, l.n1, (const ushort *) (const void *) r.p, r.s1, c.v, c.me());
            return;
        }
        if constexpr (M == 32 && N == 128 && K == 64 && !TL && !TR && MODE == 1 && (int) EX::threads == 256
                      && sizeof(TA) == 2 && sizeof(TB) == 2 && sizeof(V) == 4) {
            ink_mm_tc_pv((const ushort *) (const void *) l.p, (const ushort *) (const void *) r.p, r.s1, c.v, c.me());
            return;
        }
        if constexpr (M == 16 && N == 64 && K == 32 && !TL && TR && MODE == 1 && (int) EX::threads == 32
                      && sizeof(TA) == 2 && sizeof(TB) == 2 && sizeof(V) == 4) {
            ink_mm_tc_16x64x32((const ushort *) (const void *) l.p, l.s1, l.n1, l.n0, (const ushort *) (const void *) r.p, c.v, c.me());
            return;
        }
        // verify step and drafter: up to 8 tokens x 16 rows, fp16 operands (a tile of 16 rows x K with row stride K)
        if constexpr (M == 8 && N == 16 && (K == 32 || K == 64 || K == 128) && !TL && TR && MODE == 1 && (int) EX::threads == 32
                      && sizeof(TA) == 2 && sizeof(TB) == 2 && sizeof(V) == 4) {
            ink_mm_tc_r16xt8<K>((const ushort *) (const void *) l.p, l.s1, l.n1, (const ushort *) (const void *) r.p, c.v, c.me());
            return;
        }
#elif INK_MM_VARIANT
        if constexpr (M == 16 && N == 64 && K == 32 && !TL && TR && MODE == 1 && (int) EX::threads == 32) {
            const uint p = c.me();
            if ((int) (p >> 1) < l.n1) ink_mm_sg_16x64x32(l.p + (long long) (p >> 1) * l.s1, l.n0, r.p, c.v, p);
            return;
        }
#endif
        // extents that exist: tokens / rows past the end of a tensor are not read
        const int lm = TL ? l.n0 : l.n1, lk = TL ? l.n1 : l.n0;
        const int rn = TR ? r.n1 : r.n0, rk = TR ? r.n0 : r.n1;
        int kk = K;
        if (lk < kk) kk = lk;
        if (rk < kk) kk = rk;
        float row[K];
        int have = -1;
        for (int i = 0; i < (int) ink_coop<V, M, N, EX::threads>::CAP; i++) {
            if (!c.is_valid_element(i)) continue;
            const array<int, 2> ix = c.get_multidimensional_index(i);
            const int n = ix.v[0], m = ix.v[1];
            if (m >= lm || n >= rn) { if (MODE == 0) c.v[i] = V(0); continue; }
            if (m != have) {
                // one row of the left operand serves every element this thread has for it
                if (TL) for (int k = 0; k < kk; k++) row[k] = (float) l.at(m, k);
                else    for (int k = 0; k < kk; k++) row[k] = (float) l.at(k, m);
                have = m;
            }
            float s = 0.0f;
#if defined(INK_HIP)
            if (TR) for (int k = 0; k < kk; k++) s = fmaf(row[k], (float) r.at(k, n), s);
            else    for (int k = 0; k < kk; k++) s = fmaf(row[k], (float) r.at(n, k), s);
#else
            if (TR) for (int k = 0; k < kk; k++) s += row[k] * (float) r.at(k, n);
            else    for (int k = 0; k < kk; k++) s += row[k] * (float) r.at(n, k);
#endif
            c.v[i] = MODE == 0 ? V(s) : V((float) c.v[i] + s);
        }
    }
    /// destination in memory: every thread of the execution scope writes its share
    template <class TA, class EA, class KA, class TB, class EB, class KB, class TC, class EC, class KC>
    INK_FN void run(const tensor<TA, EA, KA> & l, const tensor<TB, EB, KB> & r, const tensor<TC, EC, KC> & d) const {
        ink_coop<float, M, N, EX::threads> c;
        if (MODE == 0) { for (int i = 0; i < (int) ink_coop<float, M, N, EX::threads>::CAP; i++) c.v[i] = 0.0f; } else c.load(d);
        run(l, r, c);
        c.store(d);
    }
};
} }
namespace metal {
template <bool C, class A, class B> struct conditional { typedef A type; };
template <class A, class B> struct conditional<false, A, B> { typedef B type; };
}

#endif // INK_RT_H
