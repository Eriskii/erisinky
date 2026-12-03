// Intel Xe2/Xe3 matrix-engine (XMX) building blocks for the hand-ported tensor-op kernels (include-only).
//
// KHR cooperative matrices at subgroup size 16 (entry points say [WaveSize(16)]): A 8x16 half, B 16x16 half, C 8x16 f32.
// The accumulator layout is lane l = column l, element i = row i; Engine::layout_ok checks it with k_layout_sg before
// enabling the paths that depend on it (register epilogues).
// Needs the declarations of gen/prefill.slang (block types, WHead, nib4, scale_min_k4): include it first.
#pragma once
#include "_common.slang"

typealias XA = linalg.CoopMat<half, MemoryScope.Subgroup, 8, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias XB = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
typealias XC = linalg.CoopMat<float, MemoryScope.Subgroup, 8, 16, linalg.CoopMatMatrixUse.MatrixAccumulator>;
#define XRM linalg.CoopMatMatrixLayout.RowMajor
#define XCM linalg.CoopMatMatrixLayout.ColumnMajor

// device-memory (physical storage buffer) loads/stores: 16-byte aligned base, stride in elements
XA xa_load(half* p, uint stride) { let l = 0; return spirv_asm { result:$$XA = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; }; }
XB xb_load_cm(half* p, uint stride) { let l = 1; return spirv_asm { result:$$XB = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; }; }
XB xb_load_rm(half* p, uint stride) { let l = 0; return spirv_asm { result:$$XB = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; }; }
void xc_store(XC c, float* p, uint stride) { let l = 0; spirv_asm { OpCooperativeMatrixStoreKHR $p $c $l $stride Aligned !16; }; }
XC xmma(XA a, XB b, XC c) { return linalg.coopMatMulAdd<float, false>(a, b, c); }

// ---- 16-weight dequantization to half (prefill.metal deq16 / wstage), MSL numerics: fp32 scale/offset, one rounding
void xe_deq16(uint8_t* row, uint wtype, uint k0, out half4 o[4]) {
    if (wtype == 12) {          // Q4_K
        block_q4_K* b = (block_q4_K*) row + k0 / 256;
        const uint w = k0 % 256, j = w / 32, hp = (w % 32) / 16;
        float sc, m;
        scale_min_k4(j, &b.scales[0], sc, m);
        const float df = float(b.d) * sc, mf = float(b.dmin) * m;
        const uint4 v = *((uint4*) (&b.qs[(j / 2) * 32 + hp * 16]));
        const uint sh = (j & 1) * 4;
        o[0] = half4(fma(float4(nib4((v.x >> sh) & 0x0F0F0F0Fu)), float4(df), float4(-mf)));
        o[1] = half4(fma(float4(nib4((v.y >> sh) & 0x0F0F0F0Fu)), float4(df), float4(-mf)));
        o[2] = half4(fma(float4(nib4((v.z >> sh) & 0x0F0F0F0Fu)), float4(df), float4(-mf)));
        o[3] = half4(fma(float4(nib4((v.w >> sh) & 0x0F0F0F0Fu)), float4(df), float4(-mf)));
    } else if (wtype == 2) {    // Q4_0: (nibble - 8) * d; qs is 2-byte aligned (18 B / 32 weights)
        uint8_t* bp = row + (k0 / 32) * 18u;
        const half d = *((half*) bp);
        const bool hi = (k0 % 32) != 0;
        const uint16_t4 qa = *((uint16_t4*) (bp + 2)), qb = *((uint16_t4*) (bp + 10));
        const uint4 v = uint4(uint(qa.x) | (uint(qa.y) << 16), uint(qa.z) | (uint(qa.w) << 16),
                              uint(qb.x) | (uint(qb.y) << 16), uint(qb.z) | (uint(qb.w) << 16));
        const uint sh = hi ? 4 : 0;
        [unroll] for (int i = 0; i < 4; i++) {
            const uint u = (v[i] >> sh) & 0x0F0F0F0Fu;
            const uint lo = (u & 0xFFu) | ((u & 0xFF00u) << 8);
            const uint hiw = ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u);
            o[i] = (half4(bit_cast<half2>(lo | 0x64006400u), bit_cast<half2>(hiw | 0x64006400u)) - half4(half(1032.0))) * d;
        }
    } else if (wtype == 8) {    // Q8_0: |q| <= 127 is exact in half, so the half product is the correctly rounded w
        block_q8_0* b = (block_q8_0*) row + k0 / 32;
        const half d = b.d;
        int8_t4* q = (int8_t4*) (&b.qs[k0 % 32]);
        [unroll] for (int i = 0; i < 4; i++) o[i] = half4(q[i]) * d;
    } else if (wtype == 30) {   // BF16: the upper half of a float
        uint16_t4* p = (uint16_t4*) ((uint16_t*) row + k0);
        [unroll] for (int i = 0; i < 4; i++) o[i] = half4(bit_cast<float4>(uint4(p[i]) << 16));
    } else if (wtype == 6) {    // Q5_0: (nibble | high bit << 4) - 16, * d
        block_q5_0* b = (block_q5_0*) row + k0 / 32;
        const half d = b.d;
        const bool hi = (k0 % 32) != 0;
        const uint16_t4 qa = *((uint16_t4*) (&b.qs[0])), qb = *((uint16_t4*) (&b.qs[8]));
        const uint4 v = uint4(uint(qa.x) | uint(qa.y) << 16, uint(qa.z) | uint(qa.w) << 16, uint(qb.x) | uint(qb.y) << 16, uint(qb.z) | uint(qb.w) << 16);
        const uint hb = ((uint16_t*) (&b.qh[0]))[hi ? 1 : 0];
        const uint sh = hi ? 4 : 0;
        [unroll] for (int i = 0; i < 4; i++) {
            const uint n = (v[i] >> sh) & 0x0F0F0F0Fu;
            const uint h = (((hb >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint q = n | ((0x01010101u - h) * 0xF0u);
            o[i] = half4(bit_cast<int8_t4>(q)) * d;
        }
    } else if (wtype == 1) {    // F16 rows
        half4* p = (half4*) ((half*) row + k0);
        [unroll] for (int i = 0; i < 4; i++) o[i] = p[i];
    } else {                    // 14: Q6_K
        block_q6_K* b = (block_q6_K*) row + k0 / 256;
        const uint w = k0 % 256, n = w / 128, g = (w % 128) / 32, l0 = w % 32;
        const float df = float(b.d) * float(b.scales[8 * n + l0 / 16 + 2 * g]);
        uint8_t4* ql = (uint8_t4*) (&b.ql[64 * n + (g & 1) * 32 + l0]);
        uint8_t4* qh = (uint8_t4*) (&b.qh[32 * n + l0]);
        const uint s4 = (g >> 1) * 4, s2 = 2 * g;
        [unroll] for (int i = 0; i < 4; i++) {
            const uint4 l4 = uint4(ql[i]), h4 = uint4(qh[i]);
            const int4 q = int4(((l4 >> s4) & 0xFu) | (((h4 >> s2) & 3u) << 4)) - 32;
            o[i] = half4(float4(q) * df);
        }
    }
}

// weight tile staging (64 rows x 32 k per step): a Q4_K block header is loaded once per super-block and kept in registers
void xe_wstage(uint8_t* wr, uint wtype, uint k0, uint hp, inout WHead h, out half4 w[4]) {
    if (wtype != 12) { xe_deq16(wr, wtype, k0 + hp * 16, w); return; }
    block_q4_K* b = (block_q4_K*) wr + k0 / 256;
    const uint j = (k0 % 256) / 32;
    if (j == 0) { h.d = float(b.d); h.m = float(b.dmin); const uint3 sc3 = *((uint3*) (&b.scales[0])); h.s0 = sc3.x; h.s1 = sc3.y; h.s2 = sc3.z; }
    uint sc, mn;
    if (j < 4) { sc = (h.s0 >> (8 * j)) & 63; mn = (h.s1 >> (8 * j)) & 63; }
    else {
        const uint hi = (h.s2 >> (8 * (j - 4))) & 0xFF;
        sc = (hi & 0xF) | (((h.s0 >> (8 * (j - 4) + 6)) & 3) << 4);
        mn = (hi >> 4) | (((h.s1 >> (8 * (j - 4) + 6)) & 3) << 4);
    }
    const float df = h.d * float(sc), mf = h.m * float(mn);
    const uint4 v = (*((uint4*) (&b.qs[(j / 2) * 32 + hp * 16])) >> ((j & 1) * 4)) & 0x0F0F0F0Fu;
    w[0] = half4(fma(float4(bit_cast<uint8_t4>(v.x)), float4(df), float4(-mf)));
    w[1] = half4(fma(float4(bit_cast<uint8_t4>(v.y)), float4(df), float4(-mf)));
    w[2] = half4(fma(float4(bit_cast<uint8_t4>(v.z)), float4(df), float4(-mf)));
    w[3] = half4(fma(float4(bit_cast<uint8_t4>(v.w)), float4(df), float4(-mf)));
}

// DSpark drafter formats (dspark.metal): Q4_32 (wtype 32: K/2 bytes of nibble pairs per row + one half scale per 32 in sr)
// and Q8_32 (wtype 33: K int8 per row + one half scale per 32 in sr); anything else as xe_wstage
void xe_wstage2(uint8_t* wr, uint8_t* sr, uint wtype, uint k0, uint hp, inout WHead h, out half4 w[4]) {
    if (wtype == 32) {
        const half sc = ((half*) sr)[k0 >> 5];
        const uint2 p = *((uint2*) (wr + (k0 >> 1) + hp * 8u));
        w[0] = (half4(bit_cast<uint8_t4>(p.x & 0x0F0F0F0Fu)) - half4(half(8.0))) * sc;
        w[1] = (half4(bit_cast<uint8_t4>((p.x >> 4) & 0x0F0F0F0Fu)) - half4(half(8.0))) * sc;
        w[2] = (half4(bit_cast<uint8_t4>(p.y & 0x0F0F0F0Fu)) - half4(half(8.0))) * sc;
        w[3] = (half4(bit_cast<uint8_t4>((p.y >> 4) & 0x0F0F0F0Fu)) - half4(half(8.0))) * sc;
    } else if (wtype == 33) {
        const half sc = ((half*) sr)[k0 >> 5];
        int8_t4* q = (int8_t4*) (wr + k0 + hp * 16u);
        [unroll] for (int i = 0; i < 4; i++) w[i] = half4(q[i]) * sc;
    } else {
        xe_wstage(wr, wtype, k0, hp, h, w);
    }
}

// ---- the shared fp16 GEMM tile: 64 weight rows (staged in threadgroup memory, double-buffered) x 16 tokens per pair of
// subgroups. Subgroup s works on token group s / 2 and on rows (s % 2) * 16 + {0, 32} + 0..15 of the tile, so the gate/up
// (gain/forget) rows that fused epilogues pair up land in the same lane and element.
groupshared half xg_w[2][64 * 32];       // [row][k]
groupshared half xg_x[16][8 * 16];       // per subgroup: a zero-padded block of a ragged token tail

struct Acc4 { XC c00, c01, c10, c11; };  // c<token block><row block>

// 8 tokens x 16 k of X (row stride K halves) from row 0 at p; rows >= nt read as zero
XA xe_x_block(half* p, uint K, uint nt, uint sgi, uint lane) {
    if (nt >= 8) return xa_load(p, K);
    [unroll] for (uint i = lane; i < 128; i += 16) { const uint r = i >> 4; xg_x[sgi][i] = r < nt ? p[r * K + (i & 15)] : half(0.0); }
    GroupMemoryBarrierWithWaveSync();
    XA a = XA.Load<XRM>(__getAddress(xg_x[sgi][0]), 16u);
    GroupMemoryBarrierWithWaveSync();
    return a;
}

// acc += X[16 tokens at X][K] . W[64-row tile][K]^T (this subgroup's part). Every thread of the threadgroup must call it
// (barriers). The 128 staging chunks of a k-step (16 weights each: row q / 2, k half q % 2) go to threads q % NTHR, NCH
// per thread (NCH * NTHR >= 128); wr[c] is the weight row of the thread's chunk c, resolved by the caller.
// nt: valid tokens of this subgroup's 16.
void xe_hgemm_tile<let NCH : int>(half* X, uint K, uint nt, uint8_t* wr[NCH], uint wtype, uint tid, uint nthr, uint sgi, uint lane,
                                 inout Acc4 acc) {
    xe_hgemm_tile2<NCH>(X, K, K, nt, wr, wr, wtype, tid, nthr, sgi, lane, acc);
}
// the general form: X rows ldx halves apart; sr[c]: the scale rows of the DSpark formats (xe_wstage2)
void xe_hgemm_tile2<let NCH : int>(half* X, uint K, uint ldx, uint nt, uint8_t* wr[NCH], uint8_t* sr[NCH], uint wtype, uint tid,
                                  uint nthr, uint sgi, uint lane, inout Acc4 acc) {
    const bool on = nt > 0;
    const uint rh = sgi & 1;
    WHead wh[NCH];
    half4 wv[NCH][4];
    [unroll] for (int c = 0; c < NCH; c++) {
        wh[c].d = 0.0f; wh[c].m = 0.0f; wh[c].s0 = 0u; wh[c].s1 = 0u; wh[c].s2 = 0u;
        const uint q = tid + c * nthr;
        if (q < 128) { xe_wstage2(wr[c], sr[c], wtype, 0, q % 2, wh[c], wv[c]); [unroll] for (int i = 0; i < 4; i++) tgv_st4(__getAddress(xg_w[0][q * 16]), i, wv[c][i]); }
    }
    GroupMemoryBarrierWithGroupSync();
    uint buf = 0;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        const bool more = k0 + 32 < K;
        if (more) [unroll] for (int c = 0; c < NCH; c++) { const uint q = tid + c * nthr; if (q < 128) xe_wstage2(wr[c], sr[c], wtype, k0 + 32, q % 2, wh[c], wv[c]); }
        if (on) {
            [unroll] for (uint kb = 0; kb < 2; kb++) {
                const XA a0 = xe_x_block(X + k0 + kb * 16, ldx, nt, sgi, lane);
                const XB b0 = XB.Load<XCM>(__getAddress(xg_w[buf][(rh * 16) * 32 + kb * 16]), 32u);
                const XB b1 = XB.Load<XCM>(__getAddress(xg_w[buf][(32 + rh * 16) * 32 + kb * 16]), 32u);
                acc.c00 = xmma(a0, b0, acc.c00);
                acc.c01 = xmma(a0, b1, acc.c01);
                if (nt > 8) {
                    const XA a1 = xe_x_block(X + 8 * ldx + k0 + kb * 16, ldx, nt - 8, sgi, lane);
                    acc.c10 = xmma(a1, b0, acc.c10);
                    acc.c11 = xmma(a1, b1, acc.c11);
                }
            }
        }
        if (more) [unroll] for (int c = 0; c < NCH; c++) {
            const uint q = tid + c * nthr;
            if (q < 128) [unroll] for (int i = 0; i < 4; i++) tgv_st4(__getAddress(xg_w[buf ^ 1][q * 16]), i, wv[c][i]);
        }
        GroupMemoryBarrierWithGroupSync();
        buf ^= 1;
    }
}

Acc4 xe_acc4_zero() { Acc4 a; a.c00 = XC(0.0); a.c01 = XC(0.0); a.c10 = XC(0.0); a.c11 = XC(0.0); return a; }
