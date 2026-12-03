// Hand ports of the DSpark drafter's tensor-op kernels (dspark.metal: k_ds_lin_q4_sg, k_ds_gate_up_silu_q4_sg,
// k_ds_markov_ctx_sg, k_ds_markov_argmax_q8_sg4, k_ds_markov_slice_q8_sg4, k_ds_base_logits_q6k_tc) on the Xe matrix
// engines, with the shared tile of shaders/_xe.slang (Q4_32 / Q8_32 staged by xe_wstage2).
#define INK_DECLS_ONLY
#include "gen/prefill.slang"
#include "gen/dspark.slang"
#undef INK_DECLS_ONLY
#include "_xe.slang"

// ---- Y_h[T][N] = X_h[T][K] . W_q4_32[N][K]^T (out_off, ldo). grid (T / (16 NSG), N / 64)
[ForceInline]
void k_ds_lin_q4_impl<let NSG : int>(uint8_t* W_QS, half* W_SC, half* X, half* OUT, DsLinArgs* a, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint r0 = tgq.y * 64, t0 = (tgq.x * NSG + tgi) * 16, K = a.K, T = a.T;
    const uint nt = t0 < T ? min(16u, T - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)]; uint8_t* sr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) {
        const uint wrow = min(r0 + (tid + c * NSG * 32) / 2, a.N - 1u);
        wr[c] = W_QS + (uint64_t) wrow * (K >> 1);
        sr[c] = (uint8_t*) (W_SC + (uint64_t) wrow * (K >> 5));
    }
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>(X + a.x_off + (uint64_t) (tgq.x * NSG * 16) * a.ldx, K, a.ldx, XE_NTG(T, tgq.x * NSG * 16, NSG), wr, sr, 32, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    half* yo = OUT + a.out_off;
    [unroll] for (uint nb = 0; nb < 2; nb++) {
        const uint r = r0 + nb * 32 + rh * 16 + lane;
        if (r >= a.N) continue;
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            [unroll] for (uint i = 0; i < 8; i++) {
                const uint t = t0 + mb * 8 + i;
                if (t < T) yo[(uint64_t) t * a.ldo + r] = half(nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]));
            }
        }
    }
}
struct PC_ds_lin { uint8_t* W_QS; half* W_SC; half* X; half* OUT; uint64_t _p4; DsLinArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_lin_q4_sg8(uniform PC_ds_lin pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ds_lin_q4_impl<8>(pc.W_QS, pc.W_SC, pc.X, pc.OUT, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_lin_q4_sg4(uniform PC_ds_lin pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ds_lin_q4_impl<4>(pc.W_QS, pc.W_SC, pc.X, pc.OUT, pc.a, xe_ysweep(gid), tid); }

// ---- fused gate + up + SiLU (Q4_32): out[t][cb*32 + r] = silu(G.x) * (U.x). grid (T / (16 NSG), DS_FF / 32)
[ForceInline]
void k_ds_gate_up_silu_impl<let NSG : int>(uint8_t* G_QS, half* G_SC, uint8_t* U_QS, half* U_SC, half* X, DsLinArgs* a, half* OUT,
                                          uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint cb = tgq.y, t0 = (tgq.x * NSG + tgi) * 16, K = a.K, T = a.T;
    const uint nt = t0 < T ? min(16u, T - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)]; uint8_t* sr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) {
        const uint rr = (tid + c * NSG * 32) / 2;
        const bool is_up = rr >= 32u;
        const uint wrow = cb * 32u + (is_up ? rr - 32u : rr);
        wr[c] = (is_up ? U_QS : G_QS) + (uint64_t) wrow * (K >> 1);
        sr[c] = (uint8_t*) ((is_up ? U_SC : G_SC) + (uint64_t) wrow * (K >> 5));
    }
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>(X + a.x_off + (uint64_t) (tgq.x * NSG * 16) * a.ldx, K, a.ldx, XE_NTG(T, tgq.x * NSG * 16, NSG), wr, sr, 32, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    half* yo = OUT + a.out_off;
    const uint col = cb * 32u + rh * 16 + lane;
    [unroll] for (uint mb = 0; mb < 2; mb++) {
        [unroll] for (uint i = 0; i < 8; i++) {
            const uint t = t0 + mb * 8 + i;
            if (t >= T) continue;
            const float gt = mb == 0 ? acc.c00[i] : acc.c10[i], up = mb == 0 ? acc.c01[i] : acc.c11[i];
            yo[(uint64_t) t * a.ldo + col] = half((gt / (1.0f + exp(-gt))) * up);
        }
    }
}
struct PC_ds_gu { uint8_t* G_QS; half* G_SC; uint8_t* U_QS; half* U_SC; half* X; DsLinArgs* a; half* OUT; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_gate_up_silu_q4_sg8(uniform PC_ds_gu pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ds_gate_up_silu_impl<8>(pc.G_QS, pc.G_SC, pc.U_QS, pc.U_SC, pc.X, pc.a, pc.OUT, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_gate_up_silu_q4_sg4(uniform PC_ds_gu pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ds_gate_up_silu_impl<4>(pc.G_QS, pc.G_SC, pc.U_QS, pc.U_SC, pc.X, pc.a, pc.OUT, xe_ysweep(gid), tid); }

// ---- batched Markov context (BF16 RNN_W columns col_off..col_off + DS_E): OUT[t][3 RANK] = ACT[t] . W^T + (bias | FRNN_CTX)
// grid (T / (16 NSG), 3 RANK / 64)
[ForceInline]
void k_ds_markov_ctx_impl<let NSG : int>(uint16_t* RNN_W, uint16_t* RNN_B, half* ACT, float* FRNN_CTX, float* OUT, DsMarkovCtxSgArgs* a,
                                        uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint r0 = tgq.y * 64, t0 = (tgq.x * NSG + tgi) * 16, T = a.T;
    const uint nt = t0 < T ? min(16u, T - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++)
        wr[c] = (uint8_t*) (RNN_W + (uint64_t) min(r0 + (tid + c * NSG * 32) / 2, 3u * DS_RANK - 1u) * (2u * DS_RANK + 2u * DS_E) + a.col_off);
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>(ACT + a.x_off + (uint64_t) (tgq.x * NSG * 16) * DS_E, DS_E, DS_E, XE_NTG(T, tgq.x * NSG * 16, NSG), wr, wr, 30, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    [unroll] for (uint nb = 0; nb < 2; nb++) {
        const uint r = r0 + nb * 32 + rh * 16 + lane;
        if (r >= 3u * DS_RANK) continue;
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            [unroll] for (uint i = 0; i < 8; i++) {
                const uint t = t0 + mb * 8 + i;
                if (t >= T) continue;
                float v = nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]);
                if (a.add_frnn == 0u) v += ds_bf16f(RNN_B[r]);
                else v += FRNN_CTX[(uint64_t) (t / a.n_spec) * (3u * DS_RANK) + r];
                OUT[(uint64_t) t * (3u * DS_RANK) + r] = v;
            }
        }
    }
}
struct PC_ds_ctx { uint16_t* RNN_W; uint16_t* RNN_B; half* ACT; float* FRNN_CTX; float* OUT; DsMarkovCtxSgArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_markov_ctx_sg8(uniform PC_ds_ctx pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ds_markov_ctx_impl<8>(pc.RNN_W, pc.RNN_B, pc.ACT, pc.FRNN_CTX, pc.OUT, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_markov_ctx_sg4(uniform PC_ds_ctx pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ds_markov_ctx_impl<4>(pc.RNN_W, pc.RNN_B, pc.ACT, pc.FRNN_CTX, pc.OUT, pc.a, xe_ysweep(gid), tid); }

// ---- Q8_32 fused Markov projection + base logits + fold bias: register argmax over 1024 vocab rows per threadgroup
// (16 tiles of 64) for 64 streams. grid (B / 64, n_vocab / 1024), 128 threads
struct PC_ds_markov { int8_t* FOLD_QS; half* FOLD_SC; float* FOLD_BIAS; half* BASE_LOGITS; half* LATENT_H; DsMarkovSgArgs* a; float* PART; };
groupshared float xd_bv[8][16];
groupshared uint xd_bi[8][16];
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_markov_argmax_q8_sg4(uniform PC_ds_markov pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    DsMarkovSgArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint t0 = (gid.x * 4u + tgi) * 16u, B = a.B;
    const uint nt = t0 < B ? min(16u, B - t0) : 0u;
    const uint c0 = gid.y * 1024u, c1 = min(a.n_vocab, c0 + 1024u);
    float bv[16];
    uint bi[16];
    [unroll] for (uint i = 0; i < 16; i++) { bv[i] = -INFINITY; bi[i] = 0x7fffffffu; }
    for (uint r0 = c0; r0 < c1; r0 += 64) {
        uint8_t* wr[1]; uint8_t* sr[1];
        [unroll] for (uint c = 0; c < 1; c++) {
            const uint wrow = min(r0 + (tid + c * 128) / 2, a.n_vocab - 1u);
            wr[c] = (uint8_t*) (pc.FOLD_QS + (uint64_t) wrow * DS_RANK);
            sr[c] = (uint8_t*) (pc.FOLD_SC + (uint64_t) wrow * (DS_RANK / 32u));
        }
        Acc4 acc = xe_acc4_zero();
        xe_hgemm_tile2<1>(pc.LATENT_H + (uint64_t) (gid.x * 64u) * DS_RANK, DS_RANK, DS_RANK, XE_NTG(B, gid.x * 64u, 4), wr, sr, 33, tid, 128, sgi, lane, acc);
        if (nt > 0) {
            [unroll] for (uint nb = 0; nb < 2; nb++) {
                const uint idx = r0 + nb * 32 + rh * 16 + lane;
                if (idx >= a.n_vocab) continue;
                const float fb = pc.FOLD_BIAS[idx];
                [unroll] for (uint mb = 0; mb < 2; mb++) {
                    [unroll] for (uint i = 0; i < 8; i++) {
                        const uint tt = mb * 8 + i, t = t0 + tt;
                        if (t >= B) continue;
                        const uint64_t base_row = ((uint64_t) t * a.n_spec + a.step) * a.n_vocab;
                        const float v = (nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]))
                                        + float(pc.BASE_LOGITS[base_row + idx]) + fb;
                        if (v > bv[tt] || (v == bv[tt] && idx < bi[tt])) { bv[tt] = v; bi[tt] = idx; }
                    }
                }
            }
        }
    }
    [unroll] for (uint tt = 0; tt < 16; tt++) {
        const float mv = WaveActiveMax(bv[tt]);
        const uint mi = WaveActiveMin(bv[tt] == mv ? bi[tt] : 0x7fffffffu);
        if (lane == 0) { xd_bv[sgi][tt] = mv; xd_bi[sgi][tt] = mi; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (rh != 0 || lane >= nt) return;
    float v = xd_bv[sgi][lane];
    uint ix = xd_bi[sgi][lane];
    const float v2 = xd_bv[sgi + 1][lane];
    const uint i2 = xd_bi[sgi + 1][lane];
    if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
    const uint64_t po = ((uint64_t) (t0 + lane) * a.nvch + gid.y) * 2ul;
    pc.PART[po] = v;
    pc.PART[po + 1] = asfloat(ix);
}

// ---- Q8_32 fused Markov vocab slice -> f32 SLICE[B][vcount] (+ base logits + fold bias). grid (B / 64, vcount / 64)
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_markov_slice_q8_sg4(uniform PC_ds_markov pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    DsMarkovSgArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint r_loc = gid.y * 64, r0 = a.vstart + r_loc;
    const uint t0 = (gid.x * 4u + tgi) * 16u, B = a.B;
    const uint nt = t0 < B ? min(16u, B - t0) : 0u;
    uint8_t* wr[1]; uint8_t* sr[1];
    [unroll] for (uint c = 0; c < 1; c++) {
        const uint wrow = min(r0 + (tid + c * 128) / 2, a.n_vocab - 1u);
        wr[c] = (uint8_t*) (pc.FOLD_QS + (uint64_t) wrow * DS_RANK);
        sr[c] = (uint8_t*) (pc.FOLD_SC + (uint64_t) wrow * (DS_RANK / 32u));
    }
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<1>(pc.LATENT_H + (uint64_t) (gid.x * 64u) * DS_RANK, DS_RANK, DS_RANK, XE_NTG(B, gid.x * 64u, 4), wr, sr, 33, tid, 128, sgi, lane, acc);
    if (nt == 0) return;
    [unroll] for (uint nb = 0; nb < 2; nb++) {
        const uint rl = r_loc + nb * 32 + rh * 16 + lane, r = a.vstart + rl;
        if (rl >= a.vcount || r >= a.n_vocab) continue;
        const float fb = pc.FOLD_BIAS[r];
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            [unroll] for (uint i = 0; i < 8; i++) {
                const uint t = t0 + mb * 8 + i;
                if (t >= B) continue;
                const uint64_t base_row = ((uint64_t) t * a.n_spec + a.step) * a.n_vocab;
                pc.PART[(uint64_t) t * a.vcount + rl] = (nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]))
                                                        + float(pc.BASE_LOGITS[base_row + r]) + fb;
            }
        }
    }
}

// ---- DSpark base logits over the target's Q6_K lm_head for T <= 8 drafted rows: OUT[t][n_vocab] (f32 or half).
// TG = 32 threads (two subgroups, each half of every 64-k chunk) per 16 vocab rows. grid (n_vocab / 16)
groupshared half xdb_w[16 * 64];
groupshared float xdb_c[8 * 16];
struct PC_ds_base { uint8_t* W; half* X; uint8_t* OUT; uint64_t _p3, _p4; DsBaseLogitsArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ds_base_logits_q6k_tc(uniform PC_ds_base pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    DsBaseLogitsArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16;
    const uint r0 = gid.x * 16;
    if (r0 >= a.n_vocab) return;
    const uint K = a.K, T = min(a.T, 8u);
    if (T == 0u) return;
    uint8_t* base = pc.W + ((uint64_t(a.w_hi) << 32) | uint64_t(a.w_lo));
    half* X = pc.X + a.x_off;
    XC c = XC(0.0);
    for (uint k0 = 0; k0 < K; k0 += 64) {
        [unroll] for (uint cc = 0; cc < 2; cc++) {
            const uint q = tid + cc * 32, rr = q / 4, kq = (q % 4) * 16;
            half4 w[4];
            xe_deq16(base + (uint64_t) min(r0 + rr, a.n_vocab - 1u) * a.row_bytes, 14, k0 + kq, w);
            [unroll] for (int i = 0; i < 4; i++) tgv_st4(__getAddress(xdb_w[rr * 64 + kq]), i, w[i]);
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint kb = 0; kb < 2; kb++) {
            const uint kk = sgi * 32 + kb * 16;
            const XA xa = xe_x_block(X + k0 + kk, K, T, sgi, lane);
            const XB wb = XB.Load<XCM>(__getAddress(xdb_w[kk]), 64u);
            c = xmma(xa, wb, c);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (sgi == 1) c.Store<XRM>(__getAddress(xdb_c[0]), 16u);
    GroupMemoryBarrierWithGroupSync();
    if (sgi != 0) return;
    const uint r = r0 + lane;
    if (r >= a.n_vocab) return;
    [unroll] for (uint i = 0; i < 8; i++) {
        if (i >= T) continue;
        const float y = c[i] + xdb_c[i * 16 + lane];
        if (a.out_f32 != 0u) ((float*) pc.OUT)[(uint64_t) i * a.n_vocab + r] = y;
        else ((half*) pc.OUT)[(uint64_t) i * a.n_vocab + r] = half(y);
    }
}
