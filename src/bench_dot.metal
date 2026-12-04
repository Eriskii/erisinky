// Kernels of `inkling bench-dot` (src/selftest.rs): the Q2_K gate/up product of decode (k_moe_gu_q2k in kernels.metal)
// on synthetic weights, in several forms, to see what its time is made of and which form is fastest on a device.
// One launch does what one decode layer does: 8 experts x 1,024 (gate, up) row pairs x 2,304 inputs = 12.4 MB of weights.
//
//   bd_base          the engine's kernel: one row pair per simdgroup, a thread works on 3 or 2 of the 9 blocks of a row
//   bd_nox           bd_base without the loads of the input vector (constants instead)
//   bd_nomath        bd_base with every load but almost no arithmetic (the words are only added up)
//   bd_r4            four row pairs per simdgroup: a thread works on one pair and on all 9 blocks, so no thread is idle
//                    and the threads are a quarter of bd_base
//   bd_r4s           bd_r4 with the input vector copied to threadgroup memory first
//   bd_r4w           bd_r4 with the block header read as five 32-bit words instead of eight bytes and two halves
//   bd_r4p, bd_basep bd_r4 / bd_base with word loads, and the loads of the next block issued before the arithmetic of this one
#include <metal_stdlib>
using namespace metal;

struct block_q2_K { uchar scales[16]; uchar qs[64]; half d; half dmin; };
#define BD_E 2304
#define BD_FF 1024
#define BD_ROW 756ul                              // bytes of a row: 9 blocks of 84
#define BD_EXPERT (2ul * BD_FF * BD_ROW)

struct BdArgs { uint e0, x_off, act_off, nsg; };

inline float bd_act(float gt, float up) { return 8.0f * tanh(gt * 0.125f) * (1.0f / (1.0f + exp(-gt))) * up; }

// ---- the engine's dot product (dot_q2k in kernels.metal), with switches for the measurements
template <int NR, int NOX, int NOMATH>
inline void bd_dot(device const uchar * const * w, int nb, device const float * x, ushort lane, thread float * sumf) {
    const int ix = lane >> 3, sl = lane & 7, j0 = sl * 4, hp = sl >> 2;
    for (int ib = ix; ib < nb; ib += 4) {
        device const float * xb = x + ib * 256 + j0;
        float4 xv[8]; float sx[8];
        #pragma unroll
        for (int b = 0; b < 8; b++) {
            xv[b] = NOX ? float4(0.5f, -0.25f, 0.125f, 1.0f) : *(device const float4 *)(xb + b * 32);
            sx[b] = (xv[b].x + xv[b].y) + (xv[b].z + xv[b].w);
        }
        for (int r = 0; r < NR; r++) {
            device const block_q2_K * bk = (device const block_q2_K *)(w[r] + (ulong)ib * 84ul);
            const uint u0 = *(device const uint *)(bk->qs + j0), u1 = *(device const uint *)(bk->qs + 32 + j0);
            if (NOMATH) {
                uint s = u0 + u1;
                #pragma unroll
                for (int b = 0; b < 4; b++) s += (uint) bk->scales[2 * b + hp] + (uint) bk->scales[2 * (b + 4) + hp];
                sumf[r] += float(s & 0xFFFFu) * float(bk->d) + float(bk->dmin) + sx[r & 7];
                continue;
            }
            const uchar4 q0 = as_type<uchar4>(u0), q1 = as_type<uchar4>(u1);
            float acc_d = 0.0f, acc_m = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                const uchar sc0 = bk->scales[2 * b + hp];
                const uchar sc1 = bk->scales[2 * (b + 4) + hp];
                acc_d += float(sc0 & 0xFu) * dot(float4((q0 >> (2 * b)) & uchar4(3)), xv[b]);
                acc_m += float(sc0 >> 4)   * sx[b];
                acc_d += float(sc1 & 0xFu) * dot(float4((q1 >> (2 * b)) & uchar4(3)), xv[b + 4]);
                acc_m += float(sc1 >> 4)   * sx[b + 4];
            }
            sumf[r] += float(bk->d) * acc_d - float(bk->dmin) * acc_m;
        }
    }
}

template <int NOX, int NOMATH>
inline void bd_base_impl(device const uchar * W, device float * A, constant BdArgs & a, uint2 tgp, ushort sg, ushort lane) {
    const uint k = tgp.y, i = tgp.x * a.nsg + sg;
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    device const uchar * wp[2] = { W + base + (ulong) i * BD_ROW, W + base + (ulong) (BD_FF + i) * BD_ROW };
    float sumf[2] = {0, 0};
    bd_dot<2, NOX, NOMATH>(wp, BD_E / 256, A + a.x_off, lane, sumf);
    const float gt = simd_sum(sumf[0]), up = simd_sum(sumf[1]);
    if (lane == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, up);
}
kernel void bd_base(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                    uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    bd_base_impl<0, 0>(W, A, a, tgp, sg, lane);
}
kernel void bd_nox(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                   uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    bd_base_impl<1, 0>(W, A, a, tgp, sg, lane);
}
kernel void bd_nomath(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    bd_base_impl<0, 1>(W, A, a, tgp, sg, lane);
}

// ---- four row pairs per simdgroup. Thread (grp = lane / 8, sl = lane % 8) has the pair i0 + grp and, of each of the
// 9 blocks, the 32 weights whose 2-bit fields are in the bytes 4 sl .. 4 sl + 3 of both halves of qs.
// XS: the input vector is in threadgroup memory. WW: the block header is read as words.
template <int WW, class XP>
inline float2 bd_pair(device const uchar * gate, device const uchar * up, XP x, ushort sl) {
    const int j0 = sl * 4, hp = sl >> 2;
    float s[2] = {0.0f, 0.0f};
    for (int ib = 0; ib < BD_E / 256; ib++) {
        float4 xv[8]; float sx[8];
        #pragma unroll
        for (int b = 0; b < 8; b++) {
            const int o = ib * 256 + j0 + b * 32;
            xv[b] = float4(x[o], x[o + 1], x[o + 2], x[o + 3]);
            sx[b] = (xv[b].x + xv[b].y) + (xv[b].z + xv[b].w);
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            device const block_q2_K * bk = (device const block_q2_K *)((r ? up : gate) + (ulong) ib * 84ul);
            const uchar4 q0 = as_type<uchar4>(*(device const uint *)(bk->qs + j0));
            const uchar4 q1 = as_type<uchar4>(*(device const uint *)(bk->qs + 32 + j0));
            float acc_d = 0.0f, acc_m = 0.0f, d, dmin;
            if (WW) {
                // scales 2b + hp (b = 0..3) are bytes hp and 2 + hp of the words 0 and 1; scales 8 + 2b + hp those of the words 2 and 3
                device const uint * sw = (device const uint *) bk->scales;
                const uint w0 = sw[0] >> (8 * hp), w1 = sw[1] >> (8 * hp), w2 = sw[2] >> (8 * hp), w3 = sw[3] >> (8 * hp);
                const uint lo = (w0 & 0xFFu) | ((w0 >> 8) & 0xFF00u) | ((w1 & 0xFFu) << 16) | ((w1 << 8) & 0xFF000000u);
                const uint hi = (w2 & 0xFFu) | ((w2 >> 8) & 0xFF00u) | ((w3 & 0xFFu) << 16) | ((w3 << 8) & 0xFF000000u);
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uint sc0 = (lo >> (8 * b)) & 0xFFu, sc1 = (hi >> (8 * b)) & 0xFFu;
                    acc_d += float(sc0 & 0xFu) * dot(float4((q0 >> (2 * b)) & uchar4(3)), xv[b]);
                    acc_m += float(sc0 >> 4)   * sx[b];
                    acc_d += float(sc1 & 0xFu) * dot(float4((q1 >> (2 * b)) & uchar4(3)), xv[b + 4]);
                    acc_m += float(sc1 >> 4)   * sx[b + 4];
                }
                const uint dw = *(device const uint *) &bk->d;
                d = float(as_type<half>((ushort) (dw & 0xFFFFu))); dmin = float(as_type<half>((ushort) (dw >> 16)));
            } else {
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uchar sc0 = bk->scales[2 * b + hp];
                    const uchar sc1 = bk->scales[2 * (b + 4) + hp];
                    acc_d += float(sc0 & 0xFu) * dot(float4((q0 >> (2 * b)) & uchar4(3)), xv[b]);
                    acc_m += float(sc0 >> 4)   * sx[b];
                    acc_d += float(sc1 & 0xFu) * dot(float4((q1 >> (2 * b)) & uchar4(3)), xv[b + 4]);
                    acc_m += float(sc1 >> 4)   * sx[b + 4];
                }
                d = float(bk->d); dmin = float(bk->dmin);
            }
            s[r] += d * acc_d - dmin * acc_m;
        }
    }
    return float2(s[0], s[1]);
}
inline float bd_sum8(float v) { v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); return v; }

// ---- the same work with the loads of a block issued before the arithmetic of the block before it: a thread then has
// the words of its next block on the way while it computes (a thread waits for a load only when it uses the value).
struct BdBlk { uint q0, q1, s0, s1, s2, s3, dd; };
inline BdBlk bd_load(device const uchar * row, int ib, int j0) {
    device const block_q2_K * bk = (device const block_q2_K *)(row + (ulong) ib * 84ul);
    device const uint * sw = (device const uint *) bk->scales;
    BdBlk b;
    b.q0 = *(device const uint *)(bk->qs + j0); b.q1 = *(device const uint *)(bk->qs + 32 + j0);
    b.s0 = sw[0]; b.s1 = sw[1]; b.s2 = sw[2]; b.s3 = sw[3];
    b.dd = *(device const uint *) &bk->d;
    return b;
}
inline float bd_calc(BdBlk k, int hp, thread const float4 * xv, thread const float * sx) {
    const uchar4 q0 = as_type<uchar4>(k.q0), q1 = as_type<uchar4>(k.q1);
    const uint w0 = k.s0 >> (8 * hp), w1 = k.s1 >> (8 * hp), w2 = k.s2 >> (8 * hp), w3 = k.s3 >> (8 * hp);
    const uint lo = (w0 & 0xFFu) | ((w0 >> 8) & 0xFF00u) | ((w1 & 0xFFu) << 16) | ((w1 << 8) & 0xFF000000u);
    const uint hi = (w2 & 0xFFu) | ((w2 >> 8) & 0xFF00u) | ((w3 & 0xFFu) << 16) | ((w3 << 8) & 0xFF000000u);
    float acc_d = 0.0f, acc_m = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        const uint sc0 = (lo >> (8 * b)) & 0xFFu, sc1 = (hi >> (8 * b)) & 0xFFu;
        acc_d += float(sc0 & 0xFu) * dot(float4((q0 >> (2 * b)) & uchar4(3)), xv[b]);
        acc_m += float(sc0 >> 4)   * sx[b];
        acc_d += float(sc1 & 0xFu) * dot(float4((q1 >> (2 * b)) & uchar4(3)), xv[b + 4]);
        acc_m += float(sc1 >> 4)   * sx[b + 4];
    }
    return float(as_type<half>((ushort) (k.dd & 0xFFFFu))) * acc_d - float(as_type<half>((ushort) (k.dd >> 16))) * acc_m;
}
// four row pairs per simdgroup (as bd_r4), pipelined
kernel void bd_r4p(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                   uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint k = tgp.y, i = (tgp.x * a.nsg + sg) * 4 + (lane >> 3);
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    device const uchar * gate = W + base + (ulong) i * BD_ROW;
    device const uchar * up = W + base + (ulong) (BD_FF + i) * BD_ROW;
    device const float * x = A + a.x_off;
    const int sl = lane & 7, j0 = sl * 4, hp = sl >> 2;
    float sgt = 0.0f, sup = 0.0f;
    BdBlk g = bd_load(gate, 0, j0), u = bd_load(up, 0, j0);
    #pragma unroll
    for (int ib = 0; ib < BD_E / 256; ib++) {
        BdBlk gn = g, un = u;
        if (ib + 1 < BD_E / 256) { gn = bd_load(gate, ib + 1, j0); un = bd_load(up, ib + 1, j0); }
        float4 xv[8]; float sx[8];
        #pragma unroll
        for (int b = 0; b < 8; b++) {
            xv[b] = *(device const float4 *)(x + ib * 256 + j0 + b * 32);
            sx[b] = (xv[b].x + xv[b].y) + (xv[b].z + xv[b].w);
        }
        sgt += bd_calc(g, hp, xv, sx);
        sup += bd_calc(u, hp, xv, sx);
        g = gn; u = un;
    }
    const float gt = bd_sum8(sgt), upv = bd_sum8(sup);
    if (sl == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, upv);
}
// bd_r4p with the input vector read in 16-byte loads (CUDA / ROCm only: the helper is in the runtime header)
#ifdef INK_RT_H
kernel void bd_r4v(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                   uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint k = tgp.y, i = (tgp.x * a.nsg + sg) * 4 + (lane >> 3);
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    device const uchar * gate = W + base + (ulong) i * BD_ROW;
    device const uchar * up = W + base + (ulong) (BD_FF + i) * BD_ROW;
    device const float * x = A + a.x_off;
    const int sl = lane & 7, j0 = sl * 4, hp = sl >> 2;
    float sgt = 0.0f, sup = 0.0f;
    BdBlk g = bd_load(gate, 0, j0), u = bd_load(up, 0, j0);
    #pragma unroll
    for (int ib = 0; ib < BD_E / 256; ib++) {
        BdBlk gn = g, un = u;
        if (ib + 1 < BD_E / 256) { gn = bd_load(gate, ib + 1, j0); un = bd_load(up, ib + 1, j0); }
        float4 xv[8]; float sx[8];
        #pragma unroll
        for (int b = 0; b < 8; b++) {
            xv[b] = ink_ld4f(x + ib * 256 + j0 + b * 32);
            sx[b] = (xv[b].x + xv[b].y) + (xv[b].z + xv[b].w);
        }
        sgt += bd_calc(g, hp, xv, sx);
        sup += bd_calc(u, hp, xv, sx);
        g = gn; u = un;
    }
    const float gt = bd_sum8(sgt), upv = bd_sum8(sup);
    if (sl == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, upv);
}
// bd_base with the input vector read in 16-byte loads
template <int NR>
inline void bd_dot_v(device const uchar * const * w, int nb, device const float * x, ushort lane, thread float * sumf) {
    const int ix = lane >> 3, sl = lane & 7, j0 = sl * 4, hp = sl >> 2;
    for (int ib = ix; ib < nb; ib += 4) {
        device const float * xb = x + ib * 256 + j0;
        float4 xv[8]; float sx[8];
        #pragma unroll
        for (int b = 0; b < 8; b++) { xv[b] = ink_ld4f(xb + b * 32); sx[b] = (xv[b].x + xv[b].y) + (xv[b].z + xv[b].w); }
        for (int r = 0; r < NR; r++) {
            device const block_q2_K * bk = (device const block_q2_K *)(w[r] + (ulong)ib * 84ul);
            const uchar4 q0 = as_type<uchar4>(*(device const uint *)(bk->qs + j0));
            const uchar4 q1 = as_type<uchar4>(*(device const uint *)(bk->qs + 32 + j0));
            float acc_d = 0.0f, acc_m = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                const uchar sc0 = bk->scales[2 * b + hp];
                const uchar sc1 = bk->scales[2 * (b + 4) + hp];
                acc_d += float(sc0 & 0xFu) * dot(float4((q0 >> (2 * b)) & uchar4(3)), xv[b]);
                acc_m += float(sc0 >> 4)   * sx[b];
                acc_d += float(sc1 & 0xFu) * dot(float4((q1 >> (2 * b)) & uchar4(3)), xv[b + 4]);
                acc_m += float(sc1 >> 4)   * sx[b + 4];
            }
            sumf[r] += float(bk->d) * acc_d - float(bk->dmin) * acc_m;
        }
    }
}
kernel void bd_basev(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                     uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint k = tgp.y, i = tgp.x * a.nsg + sg;
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    device const uchar * wp[2] = { W + base + (ulong) i * BD_ROW, W + base + (ulong) (BD_FF + i) * BD_ROW };
    float sumf[2] = {0, 0};
    bd_dot_v<2>(wp, BD_E / 256, A + a.x_off, lane, sumf);
    const float gt = simd_sum(sumf[0]), up = simd_sum(sumf[1]);
    if (lane == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, up);
}
#endif

// one row pair per simdgroup (as bd_base: 3 or 2 of the 9 blocks per thread), words instead of bytes, pipelined
kernel void bd_basep(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                     uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint k = tgp.y, i = tgp.x * a.nsg + sg;
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    device const uchar * gate = W + base + (ulong) i * BD_ROW;
    device const uchar * up = W + base + (ulong) (BD_FF + i) * BD_ROW;
    device const float * x = A + a.x_off;
    const int ix = lane >> 3, sl = lane & 7, j0 = sl * 4, hp = sl >> 2;
    float sgt = 0.0f, sup = 0.0f;
    BdBlk g = bd_load(gate, ix, j0), u = bd_load(up, ix, j0);
    #pragma unroll
    for (int it = 0; it < 3; it++) {
        const int ib = ix + 4 * it;
        if (ib < BD_E / 256) {
            BdBlk gn = g, un = u;
            if (ib + 4 < BD_E / 256) { gn = bd_load(gate, ib + 4, j0); un = bd_load(up, ib + 4, j0); }
            float4 xv[8]; float sx[8];
            #pragma unroll
            for (int b = 0; b < 8; b++) {
                xv[b] = *(device const float4 *)(x + ib * 256 + j0 + b * 32);
                sx[b] = (xv[b].x + xv[b].y) + (xv[b].z + xv[b].w);
            }
            sgt += bd_calc(g, hp, xv, sx);
            sup += bd_calc(u, hp, xv, sx);
            g = gn; u = un;
        }
    }
    const float gt = simd_sum(sgt), upv = simd_sum(sup);
    if (lane == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, upv);
}


template <int WW>
inline void bd_r4_impl(device const uchar * W, device float * A, constant BdArgs & a, uint2 tgp, ushort sg, ushort lane) {
    const uint k = tgp.y, i = (tgp.x * a.nsg + sg) * 4 + (lane >> 3);
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    device const float * x = A + a.x_off;
    const float2 s = bd_pair<WW>(W + base + (ulong) i * BD_ROW, W + base + (ulong) (BD_FF + i) * BD_ROW, x, lane & 7);
    const float gt = bd_sum8(s.x), up = bd_sum8(s.y);
    if ((lane & 7) == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, up);
}
kernel void bd_r4(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                  uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    bd_r4_impl<0>(W, A, a, tgp, sg, lane);
}
kernel void bd_r4w(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                   uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    bd_r4_impl<1>(W, A, a, tgp, sg, lane);
}
kernel void bd_r4s(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant BdArgs & a [[buffer(5)]],
                   uint2 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tx[BD_E];
    for (uint j = tid; j < BD_E; j += 32u * a.nsg) tx[j] = A[a.x_off + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = tgp.y, i = (tgp.x * a.nsg + sg) * 4 + (lane >> 3);
    const ulong base = (ulong) (a.e0 + k) * BD_EXPERT;
    const float2 s = bd_pair<1>(W + base + (ulong) i * BD_ROW, W + base + (ulong) (BD_FF + i) * BD_ROW, tx, lane & 7);
    const float gt = bd_sum8(s.x), up = bd_sum8(s.y);
    if ((lane & 7) == 0) A[a.act_off + k * BD_FF + i] = bd_act(gt, up);
}
