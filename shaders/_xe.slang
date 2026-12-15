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
[ForceInline]
XA xa_load(half* p, uint stride) { let l = 0; return spirv_asm { result:$$XA = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; }; }
[ForceInline]
XB xb_load_cm(half* p, uint stride) { let l = 1; return spirv_asm { result:$$XB = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; }; }
[ForceInline]
XB xb_load_rm(half* p, uint stride) { let l = 0; return spirv_asm { result:$$XB = OpCooperativeMatrixLoadKHR $p $l $stride Aligned !16; }; }
[ForceInline]
void xc_store(XC c, float* p, uint stride) { let l = 0; spirv_asm { OpCooperativeMatrixStoreKHR $p $c $l $stride Aligned !16; }; }
[ForceInline]
// threadgroup-memory loads from uint4 tiles (8 halves per element; stride in uint4s): the staging threads then store whole
// 16-byte vectors (Vulkan has no workgroup pointer casts, and half-sized stores are 8 messages per vector)
[ForceInline]
XA xa_load_tg(TGPtr<uint4> p, uint stride) { let l = 0; return spirv_asm { result:$$XA = OpCooperativeMatrixLoadKHR $p $l $stride; }; }
[ForceInline]
XB xb_load_tg_cm(TGPtr<uint4> p, uint stride) { let l = 1; return spirv_asm { result:$$XB = OpCooperativeMatrixLoadKHR $p $l $stride; }; }
[ForceInline]
XB xb_load_tg_rm(TGPtr<uint4> p, uint stride) { let l = 0; return spirv_asm { result:$$XB = OpCooperativeMatrixLoadKHR $p $l $stride; }; }
[ForceInline]
XC xmma(XA a, XB b, XC c) { return linalg.coopMatMulAdd<float, false>(a, b, c); }

// ---- 16-weight dequantization to half (prefill.metal deq16 / wstage), MSL numerics: fp32 scale/offset, one rounding
[ForceInline]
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
        // (34-byte blocks are only 2-byte aligned: 16-bit loads, not bytes)
        block_q8_0* b = (block_q8_0*) row + k0 / 32;
        const half d = b.d;
        uint16_t4* q = (uint16_t4*) (&b.qs[k0 % 32]);
        [unroll] for (int i = 0; i < 2; i++) {
            const uint4 u = uint4(q[i]);
            const uint w0 = u.x | (u.y << 16), w1 = u.z | (u.w << 16);
            o[2 * i] = half4(bit_cast<int8_t4>(w0)) * d;
            o[2 * i + 1] = half4(bit_cast<int8_t4>(w1)) * d;
        }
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
    } else {                    // 14: Q6_K (210-byte blocks are only 2-byte aligned: 16-bit loads, not bytes)
        block_q6_K* b = (block_q6_K*) row + k0 / 256;
        const uint w = k0 % 256, n = w / 128, g = (w % 128) / 32, l0 = w % 32;
        const float df = float(b.d) * float(b.scales[8 * n + l0 / 16 + 2 * g]);
        uint16_t4* ql = (uint16_t4*) (&b.ql[64 * n + (g & 1) * 32 + l0]);
        uint16_t4* qh = (uint16_t4*) (&b.qh[32 * n + l0]);
        const uint s4 = (g >> 1) * 4, s2 = 2 * g;
        [unroll] for (int i = 0; i < 2; i++) {
            const uint4 lu = uint4(ql[i]), hu = uint4(qh[i]);
            [unroll] for (int j = 0; j < 2; j++) {
                const uint lw = lu[2 * j] | (lu[2 * j + 1] << 16), hw = hu[2 * j] | (hu[2 * j + 1] << 16);
                const uint4 l4 = uint4(lw & 0xFF, (lw >> 8) & 0xFF, (lw >> 16) & 0xFF, lw >> 24);
                const uint4 h4 = uint4(hw & 0xFF, (hw >> 8) & 0xFF, (hw >> 16) & 0xFF, hw >> 24);
                const int4 q = int4(((l4 >> s4) & 0xFu) | (((h4 >> s2) & 3u) << 4)) - 32;
                o[2 * i + j] = half4(float4(q) * df);
            }
        }
    }
}

// weight tile staging (64 rows x 32 k per step): a Q4_K block header is loaded once per super-block and kept in registers
[ForceInline]
void xe_wstage(uint8_t* wr, uint wtype, uint k0, uint hp, inout WHead h, out half4 w[4]) { xe_wstage_f(wr, wtype, k0, hp, (k0 % 256) == 0, h, w); }
// first: (re)load the Q4_K block header (the first visit of this super-block by the staging thread)
[ForceInline]
void xe_wstage_f(uint8_t* wr, uint wtype, uint k0, uint hp, bool first, inout WHead h, out half4 w[4]) {
    if (wtype != 12) { xe_deq16(wr, wtype, k0 + hp * 16, w); return; }
    block_q4_K* b = (block_q4_K*) wr + k0 / 256;
    const uint j = (k0 % 256) / 32;
    if (first) { h.d = float(b.d); h.m = float(b.dmin); const uint3 sc3 = *((uint3*) (&b.scales[0])); h.s0 = sc3.x; h.s1 = sc3.y; h.s2 = sc3.z; }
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
[ForceInline]
void xe_wstage2(uint8_t* wr, uint8_t* sr, uint wtype, uint k0, uint hp, inout WHead h, out half4 w[4]) { xe_wstage2f(wr, sr, wtype, k0, hp, (k0 % 256) == 0, h, w); }
[ForceInline]
void xe_wstage2f(uint8_t* wr, uint8_t* sr, uint wtype, uint k0, uint hp, bool first, inout WHead h, out half4 w[4]) {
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
        xe_wstage_f(wr, wtype, k0, hp, first, h, w);
    }
}

// ---- the shared fp16 GEMM tile: 64 weight rows (staged in threadgroup memory, double-buffered) x 16 tokens per pair of
// subgroups. Subgroup s works on token group s / 2 and on rows (s % 2) * 16 + {0, 32} + 0..15 of the tile, so the gate/up
// (gain/forget) rows that fused epilogues pair up land in the same lane and element.
groupshared half xg_w[2][64 * 32];       // [row][k]
groupshared half xg_x[16][8 * 16];       // per subgroup: a zero-padded block of a ragged token tail

struct Acc4 { XC c00, c01, c10, c11; };  // c<token block><row block>

// Metal launches threadgroups with y varying fastest, and the GEMM grids (token tiles, row tiles) rely on it: the row tiles
// of one token tile run together, so its activations stay in cache. Vulkan/Intel walks x fastest: remap the linear
// threadgroup index so y varies fastest again.
uint2 xe_ysweep(uint3 gid) {
    const uint3 n = WorkgroupCount();
    const uint lin = gid.x + gid.y * n.x;
    return uint2(lin / n.y, lin % n.y);
}

// weight chunks per thread of a threadgroup of NSG 32-thread groups; valid tokens of a threadgroup tile at token base t0 of T
#define XE_NCH(NSG) ((128 + (NSG) * 32 - 1) / ((NSG) * 32))
#define XE_NTG(T, t0, NSG) ((T) > (t0) ? min((uint) ((NSG) * 16), (uint) ((T) - (t0))) : 0u)

// 8 halves (packed in a uint4) to threadgroup memory
[ForceInline]
void xe_put8(TGPtr<half> p, uint4 v) {
    [unroll] for (int i = 0; i < 4; i++) { const half2 h = bit_cast<half2>(v[i]); p[2 * i] = h.x; p[2 * i + 1] = h.y; }
}

// 8 tokens x 16 k of X (row stride K halves) from row 0 at p; rows >= nt read as zero
[ForceInline]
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

// the general form. Per k-step of 32 (one barrier each) the threadgroup stages both operands in threadgroup memory: the 64-row
// weight tile (256 chunks of 8 weights... see below) and the X tile of the threadgroup's tokens (coop loads from device
// memory are ~4x slower than from threadgroup memory on Xe). Subgroup s works on tokens (s / 2) * 16.. of the tile.
//  X: the threadgroup's first token (rows ldx halves apart), ntg valid tokens (<= 8 * nthr / 16... = tokens of the tile);
//  weights: 128 chunks of 16 (row q / 2, k half q % 2) to threads q % nthr, NCH = max(1, 128 / nthr) per thread;
//  wr[c] / sr[c]: the rows of the thread's chunk c.
groupshared uint4 xg_xs[2][128 * 4];     // [token][k / 8]: 128 tokens x 32 k halves
groupshared uint4 xg_wv[2][64 * 4];      // [row][k / 8]: 64 rows x 32 k halves
uint4 xe_pack8(half4 a, half4 b) { return uint4(bit_cast<uint2>(a), bit_cast<uint2>(b)); }
[ForceInline]
void xe_hgemm_tile2<let NCH : int>(half* X, uint K, uint ldx, uint ntg, uint8_t* wr[NCH], uint8_t* sr[NCH], uint wtype, uint tid,
                                  uint nthr, uint sgi, uint lane, inout Acc4 acc) {
    const uint rh = sgi & 1, tok0 = (sgi / 2) * 16;
    const uint nt = ntg > tok0 ? min(16u, ntg - tok0) : 0u;
    // X staging: thread -> token tid / 2, 16 halves at k (tid % 2) * 16 (tokens = nthr / 2 = 16 * NSG)
    const uint xt = tid / 2, xk = (tid % 2) * 2;
    const bool xon = xt < ntg;
    half* xrow = X + (uint64_t) (xon ? xt : 0) * ldx + xk * 8;
    uint4 xv0 = xon ? *((uint4*) xrow) : uint4(0), xv1 = xon ? *((uint4*) (xrow + 8)) : uint4(0);
    WHead wh[NCH];
    half4 wv[NCH][4];
    [unroll] for (int c = 0; c < NCH; c++) {
        wh[c].d = 0.0f; wh[c].m = 0.0f; wh[c].s0 = 0u; wh[c].s1 = 0u; wh[c].s2 = 0u;
        const uint q = tid + c * nthr;
        if (q < 128) {
            xe_wstage2(wr[c], sr[c], wtype, 0, q % 2, wh[c], wv[c]);
            xg_wv[0][q * 2] = xe_pack8(wv[c][0], wv[c][1]); xg_wv[0][q * 2 + 1] = xe_pack8(wv[c][2], wv[c][3]);
        }
    }
    xg_xs[0][xt * 4 + xk] = xv0; xg_xs[0][xt * 4 + xk + 1] = xv1;
    GroupMemoryBarrierWithGroupSync();
    XC c00 = acc.c00, c01 = acc.c01, c10 = acc.c10, c11 = acc.c11;
    uint buf = 0;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        const bool more = k0 + 32 < K;
        if (more) {
            if (xon) { xv0 = *((uint4*) (xrow + k0 + 32)); xv1 = *((uint4*) (xrow + k0 + 40)); }
            [unroll] for (int c = 0; c < NCH; c++) { const uint q = tid + c * nthr; if (q < 128) xe_wstage2(wr[c], sr[c], wtype, k0 + 32, q % 2, wh[c], wv[c]); }
        }
        // branch-free (missing tokens are zero rows of the X tile): control flow around coop matrices makes the
        // compiler copy every live accumulator through the merges
        [unroll] for (uint kb = 0; kb < 2; kb++) {
            const XB b0 = xb_load_tg_cm(__getAddress(xg_wv[buf][(rh * 16) * 4 + kb * 2]), 4u);
            const XB b1 = xb_load_tg_cm(__getAddress(xg_wv[buf][(32 + rh * 16) * 4 + kb * 2]), 4u);
            const XA a0 = xa_load_tg(__getAddress(xg_xs[buf][tok0 * 4 + kb * 2]), 4u);
            const XA a1 = xa_load_tg(__getAddress(xg_xs[buf][(tok0 + 8) * 4 + kb * 2]), 4u);
            c00 = xmma(a0, b0, c00);
            c01 = xmma(a0, b1, c01);
            c10 = xmma(a1, b0, c10);
            c11 = xmma(a1, b1, c11);
        }
        if (more) {
            [unroll] for (int c = 0; c < NCH; c++) {
                const uint q = tid + c * nthr;
                if (q < 128) { xg_wv[buf ^ 1][q * 2] = xe_pack8(wv[c][0], wv[c][1]); xg_wv[buf ^ 1][q * 2 + 1] = xe_pack8(wv[c][2], wv[c][3]); }
            }
            xg_xs[buf ^ 1][xt * 4 + xk] = xv0; xg_xs[buf ^ 1][xt * 4 + xk + 1] = xv1;
        }
        GroupMemoryBarrierWithGroupSync();
        buf ^= 1;
    }
    acc.c00 = c00; acc.c01 = c01; acc.c10 = c10; acc.c11 = c11;
}

Acc4 xe_acc4_zero() { Acc4 a; a.c00 = XC(0.0); a.c01 = XC(0.0); a.c10 = XC(0.0); a.c11 = XC(0.0); return a; }

// ---- register-direct GEMM tile (no threadgroup memory, no barriers): B fragments (16 k x 16 weight rows) are built in
// registers - lane l of a 16x16 B fragment holds column l = weight row l, element i = k i, exactly the 16 consecutive
// weights xe_wstage dequantizes. A subgroup computes NTB token blocks (8 tokens) x NRB row blocks (16 rows).
// X: token block 0 at X (row stride ldx), nt valid tokens; wr[rb] / sr[rb]: this lane's weight row of row block rb.
struct AccRD<let NTB : int, let NRB : int> { XC c[NTB * NRB]; };

[ForceInline]
void xe_rd_tile<let NTB : int, let NRB : int>(half* X, uint K, uint ldx, uint nt, uint8_t* wr[NRB], uint8_t* sr[NRB], uint wtype,
                                             uint sgi, uint lane, inout AccRD<NTB, NRB> acc) {
    WHead wh[NRB];
    [unroll] for (uint rb = 0; rb < NRB; rb++) { wh[rb].d = 0.0f; wh[rb].m = 0.0f; wh[rb].s0 = 0u; wh[rb].s1 = 0u; wh[rb].s2 = 0u; }
    for (uint k0 = 0; k0 < K; k0 += 32) {
        [unroll] for (uint hp = 0; hp < 2; hp++) {
            XB b[NRB];
            [unroll] for (uint rb = 0; rb < NRB; rb++) {
                half4 w[4];
                xe_wstage2f(wr[rb], sr[rb], wtype, k0, hp, hp == 0 && (k0 % 256) == 0, wh[rb], w);
                [unroll] for (uint i = 0; i < 4; i++) { b[rb][4 * i] = w[i].x; b[rb][4 * i + 1] = w[i].y; b[rb][4 * i + 2] = w[i].z; b[rb][4 * i + 3] = w[i].w; }
            }
            [unroll] for (uint tb = 0; tb < NTB; tb++) {
                if (nt > tb * 8) {
                    const XA a = xe_x_block(X + (tb * 8) * ldx + k0 + hp * 16, ldx, nt - tb * 8, sgi, lane);
                    [unroll] for (uint rb = 0; rb < NRB; rb++) acc.c[tb * NRB + rb] = xmma(a, b[rb], acc.c[tb * NRB + rb]);
                }
            }
        }
    }
}

// ---- shared pieces of the Q4_K integer-B tile
// k order inside each group of 4 in the integer-B tile's fragments: [0, 2, 1, 3]. Masking a 32-bit word of 4 quants gives
// (w0, w2) and (w1, w3) pairs for free; X is permuted the same way when staged.
[ForceInline]
uint4 xe_perm4(uint4 v) {
    return uint4((v.x & 0xFFFFu) | (v.y << 16), (v.x >> 16) | (v.y & 0xFFFF0000u),
                 (v.z & 0xFFFFu) | (v.w << 16), (v.z >> 16) | (v.w & 0xFFFF0000u));
}

[ForceInline]
XB xe_bfrag_u(uint d8[8]) {
    XB b;
    [unroll] for (uint i = 0; i < 8; i++) { const half2 h = bit_cast<half2>(d8[i]); b[2 * i] = h.x; b[2 * i + 1] = h.y; }
    return b;
}

// 8 accumulators: 32 tokens x 32 rows (c<token block><row block>)
struct Acc8 { XC c00, c01, c10, c11, c20, c21, c30, c31; };   // c<token block><row block>
[ForceInline]
XC xe_acc8_get(Acc8 a, uint i) {
    switch (i) {
    case 0: return a.c00; case 1: return a.c01; case 2: return a.c10; case 3: return a.c11;
    case 4: return a.c20; case 5: return a.c21; case 6: return a.c30; default: return a.c31;
    }
}
[ForceInline]
Acc8 xe_acc8_zero() {
    Acc8 a;
    a.c00 = XC(0.0); a.c01 = XC(0.0); a.c10 = XC(0.0); a.c11 = XC(0.0); a.c20 = XC(0.0); a.c21 = XC(0.0); a.c30 = XC(0.0); a.c31 = XC(0.0);
    return a;
}

// ---- Q4_K integer-B tile. Each lane builds its B fragments with integer ops only: B = 1 + n * sc / 1024 as fp16 bits
// 0x3C00 | (n * sc) (exact: n * sc <= 945 < 1024 = fp16's mantissa on [1, 2)): per pair of weights one and + one
// multiply, no conversions. (The XMX flushes fp16 subnormals, so an offset stays; 1 rather than e.g. 1024 keeps it the
// size of the signal: no cancellation to amplify the accumulation's rounding with outlier activations.) A super-block
// (256 k: one d, dmin per row) accumulates into a temp tile t; at its end, all as multiply-adds or whole-tile ops:
//   o = A' . (-1)              A' = per-token sub-block sums of x as hi + lo fp16 pairs (8 sub-blocks x 2 = 16 k): the
//                              offset sum x to ~fp32 precision (the same for every row: one product per token block)
//   t += (A' . B'h) / 2^10 + (A' . B'l) / 2^21
//                              the min term in units of t: r = -dmin * mn / d of the sub-block (both halves of its pair)
//                              split into fp16 hi + lo (lo scaled by 2^11), so it is as exact as the rest: in one fp16 it
//                              would be the dominant error with real weights (and dmin * mn itself is often below fp16's
//                              normal range: the XMX flushes subnormals)
//   acc += 1024 d * (t + o)    fp32 (per-lane scalar d: lane = row)
// The token sums come precomputed (k_xsum: XS rows of K / 16 halves, hi/lo per sub-block); they are staged into threadgroup
// memory once per super-block, a super-block ahead. Weights are never rounded to fp16 (~10x more accurate than the
// dequantizing tiles). ~21 TF/s on a B390 vs ~13.5 for xe_hgemm_tile2.
// Threadgroup = NTG token groups x NRG row groups of subgroups (16 NTG NRG threads) = 32 NTG tokens x 32 NRG rows: subgroup
// s works on tokens (s / NRG) * 32 .. and two blocks of 16 rows chosen by the caller (w0: row block 0, w1: row block 1 of
// this lane). Big threadgroups in both directions keep the L2 -> SLM traffic down (each X tile is read once per 32 NRG
// rows, each weight once per 32 NTG tokens). K % 256 == 0 (Q4_K rows). Every thread calls it.
groupshared uint4 xq_x[2][512];          // [buf][(k half) * 64 NTG + token * 2 + i]: 32 NTG tokens x 32 k, contiguous A blocks
#define XQ_NT (16 * NTG * NRG)              // threads
groupshared uint4 xq_m[2][256];          // [super-block % 2][token * 2 + i]: the super-block's 8 (hi, lo) sum pairs per token
[ForceInline]
float xe_sum8h(uint4 v) {
    const half2 a = bit_cast<half2>(v.x), b = bit_cast<half2>(v.y), c = bit_cast<half2>(v.z), d = bit_cast<half2>(v.w);
    return ((float(a.x) + float(a.y)) + (float(b.x) + float(b.y))) + ((float(c.x) + float(c.y)) + (float(d.x) + float(d.y)));
}
[ForceInline]
uint xe_q4k_sc(uint4 h, uint j) {        // 6-bit scale of sub-block j (j constant after unrolling)
    const uint jl = 8 * (j & 3);
    return j < 4 ? (h.y >> jl) & 63 : ((h.w >> jl) & 0xF) | (((h.y >> (jl + 6)) & 3) << 4);
}
[ForceInline]
uint xe_q4k_mn(uint4 h, uint j) {        // 6-bit min of sub-block j
    const uint jl = 8 * (j & 3);
    return j < 4 ? (h.z >> jl) & 63 : ((h.w >> (jl + 4)) & 0xF) | (((h.z >> (jl + 6)) & 3) << 4);
}
// B'h / B'l of the min term: r_j = -dmin * mn_j / d (0 if d == 0) = hi + lo / 2^11; elements 2j, 2j + 1 = hi_j (lo_j)
[ForceInline]
void xe_q4k_minb(uint4 h, out XB bh, out XB bl) {
    const half2 dd = bit_cast<half2>(h.x);
    const float r = float(dd.x) != 0.0f ? -float(dd.y) / float(dd.x) : 0.0f;
    [unroll] for (uint j = 0; j < 8; j++) {
        const float v = r * float(xe_q4k_mn(h, j));
        const float vh = asfloat(asuint(v) & 0xFFFFE000u);       // exact in fp16 (not v - float(half(v)): folded to 0)
        const half hi = half(vh), lo = half((v - vh) * 2048.0f);
        bh[2 * j] = hi; bh[2 * j + 1] = hi; bl[2 * j] = lo; bl[2 * j + 1] = lo;
    }
}
// stage 32 k of X: 128 NTG uint4, 8 / NRG per thread (token q / 4, chunk q % 4 for q = tid + XQ_NT i)
[ForceInline]
void xe_q4k_stage<let NTG : int, let NRG : int>(uint4 v[4], uint buf, uint tid) {
    [unroll] for (uint i = 0; i < 8 / NRG; i++) {
        const uint q = tid + XQ_NT * i, xt = q / 4, xc = q % 4;
        xq_x[buf][(xc / 2) * 64 * NTG + xt * 2 + xc % 2] = xe_perm4(v[i]);
    }
}
[ForceInline]
// X / XS: the rows and sums of the tile's first token (rows ldx / K / 16 halves apart), or with perm: of row perm[t] for
// token t (a gathered GEMM straight from the source rows: no gather pass)
void xe_q4k_tile<let NTG : int, let NRG : int>(half* X, uint K, uint ldx, half* XS, uint* perm, bool use_perm, uint ntg, uint8_t* w0, uint8_t* w1,
                                              uint tid, inout Acc8 acc) {
    const uint sgi = tid / 16, tok0 = (sgi / NRG) * 32;
    half* xp[4];   // (arrays sized by expressions of generic parameters miscompile: fixed size, generic bounds)
    uint4 xv[4];
    [unroll] for (uint i = 0; i < 8 / NRG; i++) {
        const uint q = tid + XQ_NT * i, xt = q / 4 < ntg ? q / 4 : 0;   // tokens >= ntg read token 0 (never written)
        xp[i] = X + (uint64_t) (use_perm ? perm[xt] : xt) * ldx + (q % 4) * 8;
        xv[i] = *((uint4*) xp[i]);
    }
    xe_q4k_stage<NTG, NRG>(xv, 0, tid);
    // sums: 64 NTG uint4 per super-block (token q / 2, half q % 2), XQ_NS per thread; with more threads than that the extra
    // ones duplicate (same value to the same place: no branch)
#define XQ_NS ((4 + NRG - 1) / NRG)
    uint sq[2];
    half* sp[2];
    uint4 sv[2];
    [unroll] for (uint i = 0; i < XQ_NS; i++) {
        sq[i] = (tid + XQ_NT * i) % (64 * NTG);
        const uint st = sq[i] / 2 < ntg ? sq[i] / 2 : 0;
        sp[i] = XS + (uint64_t) (use_perm ? perm[st] : st) * (K / 16) + (sq[i] % 2) * 8;
        sv[i] = *((uint4*) sp[i]);
    }
    GroupMemoryBarrierWithGroupSync();
    const XB boff = XB(half(-1.0));
    const uint nsb = K / 256;
    uint buf = 0;
    for (uint S = 0; S < nsb; S++) {
        block_q4_K* b0p = (block_q4_K*) w0 + S;
        block_q4_K* b1p = (block_q4_K*) w1 + S;
        const uint4 h0 = *((uint4*) b0p), h1 = *((uint4*) b1p);
        // this super-block's sums to threadgroup memory (read in its epilogue, after 8 barriers); fetch the next one's
        [unroll] for (uint i = 0; i < XQ_NS; i++) xq_m[S & 1][sq[i]] = sv[i];
        [unroll] for (uint i = 0; i < XQ_NS; i++) sv[i] = *((uint4*) (sp[i] + min(S + 1, nsb - 1) * 16));
        Acc8 t = xe_acc8_zero();
        [unroll] for (uint j = 0; j < 8; j++) {
            const uint k0 = S * 256 + j * 32;
            const uint kn = min(k0 + 32, K - 32);
            [unroll] for (uint i = 0; i < 8 / NRG; i++) xv[i] = *((uint4*) (xp[i] + kn));
            const uint sc0 = xe_q4k_sc(h0, j), sc1 = xe_q4k_sc(h1, j), sh = (j & 1) * 4;
            [unroll] for (uint kb = 0; kb < 2; kb++) {
                const uint4 q0 = *((uint4*) (&b0p.qs[(j / 2) * 32 + kb * 16])), q1 = *((uint4*) (&b1p.qs[(j / 2) * 32 + kb * 16]));
                uint d0[8], d1[8];
                [unroll] for (int i = 0; i < 4; i++) {
                    const uint u0 = q0[i] >> sh, u1 = q1[i] >> sh;
                    d0[2 * i] = (u0 & 0x000F000Fu) * sc0 | 0x3C003C00u; d0[2 * i + 1] = ((u0 >> 8) & 0x000F000Fu) * sc0 | 0x3C003C00u;
                    d1[2 * i] = (u1 & 0x000F000Fu) * sc1 | 0x3C003C00u; d1[2 * i + 1] = ((u1 >> 8) & 0x000F000Fu) * sc1 | 0x3C003C00u;
                }
                const XB b0 = xe_bfrag_u(d0), b1 = xe_bfrag_u(d1);
#define XQ_LD(TB) const XA a##TB = xa_load_tg(__getAddress(xq_x[buf][kb * 64 * NTG + (tok0 + TB * 8) * 2]), 2u);
#define XQ_MMA(TB) t.c##TB##0 = xmma(a##TB, b0, t.c##TB##0); t.c##TB##1 = xmma(a##TB, b1, t.c##TB##1);
                XQ_LD(0) XQ_LD(1) XQ_LD(2) XQ_LD(3)
                XQ_MMA(0) XQ_MMA(1) XQ_MMA(2) XQ_MMA(3)
#undef XQ_LD
#undef XQ_MMA
            }
            xe_q4k_stage<NTG, NRG>(xv, buf ^ 1, tid);
            GroupMemoryBarrierWithGroupSync();
            buf ^= 1;
        }
        // super-block epilogue: offset, scale, min term (A' = this super-block's sums, complete after the last barrier)
        const float d0f = 1024.0f * float(bit_cast<half2>(h0.x).x), d1f = 1024.0f * float(bit_cast<half2>(h1.x).x);
        XB m0h, m0l, m1h, m1l;
        xe_q4k_minb(h0, m0h, m0l); xe_q4k_minb(h1, m1h, m1l);
        const uint mb = S & 1;
#define XQ_END(TB) { const XA am = xa_load_tg(__getAddress(xq_m[mb][(tok0 + TB * 8) * 2]), 2u); \
            const XC o = xmma(am, boff, XC(0.0)); \
            const XC n0 = xmma(am, m0h, XC(0.0)) + xmma(am, m0l, XC(0.0)) * (1.0f / 2048.0f); \
            const XC n1 = xmma(am, m1h, XC(0.0)) + xmma(am, m1l, XC(0.0)) * (1.0f / 2048.0f); \
            acc.c##TB##0 = acc.c##TB##0 + (t.c##TB##0 + o + n0 * (1.0f / 1024.0f)) * d0f; \
            acc.c##TB##1 = acc.c##TB##1 + (t.c##TB##1 + o + n1 * (1.0f / 1024.0f)) * d1f; }
        XQ_END(0) XQ_END(1) XQ_END(2) XQ_END(3)
#undef XQ_END
    }
}

#undef XQ_NT
#undef XQ_NS
