// Hand ports of the batch / persona / offload fp16 tensor GEMMs with fused epilogues (batch.metal k_wo_post_sg,
// k_lmhead_argmax_sg, k_lmhead_slice_sg, k_p0_bridge_sg; batch_opt.metal k_wo_post_sg_hcs; persona.metal k_moe_sg_lora)
// on the Xe matrix engines: the shared tile of shaders/_xe.slang, epilogues per (row = lane, token = element).
#define INK_DECLS_ONLY
#include "gen/persona.slang"
#undef INK_DECLS_ONLY
#include "_xe.slang"

// ---- fused wo GEMM + ring-indexed recurrent post-conv (+ residual). CS: f32 (k_wo_post_sg) or half (_hcs) state.
// grid (B / (16 NSG), E / 64)
[ForceInline]
void k_wo_post_impl<let NSG : int, let HCS : bool>(uint8_t* W, uint8_t* PB, float* A, float* CSF, half* CSH, WoPostArgs* a, uint* META,
                                                  uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint r0 = tgq.y * 64, t0 = (tgq.x * NSG + tgi) * 16, K = a.K, B = a.B;
    const uint nt = t0 < B ? min(16u, B - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++)
        wr[c] = W + (uint64_t(a.w_hi) << 32 | a.w_lo) + (uint64_t) min(r0 + (tid + c * NSG * 32) / 2, a.nrows - 1u) * a.row_bytes;
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + a.xh_off) + (uint64_t) (tgq.x * NSG * 16) * K, K, K, XE_NTG(B, tgq.x * NSG * 16, NSG), wr, wr, a.wtype, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    const uint64_t branch_base = cs_branch_base(a.layer_slot, 2u, a.max_batch);
    uint* seq_cs = META + a.seq_cs_off;
    uint* seq_pos = META + a.seq_pos_off;
    float* cw = (float*) (PB + a.convw_t_off);
    [unroll] for (uint nb = 0; nb < 2; nb++) {
        const uint r = r0 + nb * 32 + rh * 16 + lane;
        if (r >= a.nrows) continue;
        const float w0 = cw[0 * E + r], w1 = cw[1 * E + r], w2 = cw[2 * E + r], w3 = cw[3 * E + r];
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            [unroll] for (uint i = 0; i < 8; i++) {
                const uint t = t0 + mb * 8 + i;
                if (t >= B) continue;
                const float y = nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]);
                const uint tap0 = seq_pos[t] % 3u;
                const uint tap1 = (tap0 == 2u) ? 0u : (tap0 + 1u);
                const uint tap2 = (tap1 == 2u) ? 0u : (tap1 + 1u);
                const uint64_t hb = branch_base + (uint64_t) seq_cs[t] * (3ul * E);
                float h0, h1, h2;
                if (HCS) {
                    h0 = float(CSH[hb + tap0 * E + r]); h1 = float(CSH[hb + tap1 * E + r]); h2 = float(CSH[hb + tap2 * E + r]);
                    CSH[hb + tap0 * E + r] = half(y);
                } else {
                    h0 = CSF[hb + tap0 * E + r]; h1 = CSF[hb + tap1 * E + r]; h2 = CSF[hb + tap2 * E + r];
                    CSF[hb + tap0 * E + r] = y;
                }
                float o = (y + w0 * h0 + w1 * h1 + w2 * h2 + w3 * y) * 0.4472135954999579f;
                if (a.has_res != 0) o += A[a.res_off + (uint64_t) t * E + r];
                A[a.out_off + (uint64_t) t * E + r] = o;
            }
        }
    }
}
struct PC_wo_post { uint8_t* W; uint8_t* PB; float* A; uint64_t _p3; float* CS; WoPostArgs* a; uint64_t _p6; uint* META; };
struct PC_wo_post_hcs { uint8_t* W; uint8_t* PB; float* A; uint64_t _p3; half* CS; WoPostArgs* a; uint64_t _p6; uint* META; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_wo_post_sg8(uniform PC_wo_post pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_wo_post_impl<8, false>(pc.W, pc.PB, pc.A, pc.CS, (half*) pc.CS, pc.a, pc.META, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_wo_post_sg4(uniform PC_wo_post pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_wo_post_impl<4, false>(pc.W, pc.PB, pc.A, pc.CS, (half*) pc.CS, pc.a, pc.META, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_wo_post_sg8_hcs(uniform PC_wo_post_hcs pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_wo_post_impl<8, true>(pc.W, pc.PB, pc.A, (float*) pc.CS, pc.CS, pc.a, pc.META, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_wo_post_sg4_hcs(uniform PC_wo_post_hcs pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_wo_post_impl<4, true>(pc.W, pc.PB, pc.A, (float*) pc.CS, pc.CS, pc.a, pc.META, xe_ysweep(gid), tid); }

// ---- fused lm_head + per-chunk argmax: TG = (16 NSG tokens, LM_VSTEP x 64-row vocab chunk); part[(t, chunk)] = (max, idx)
// (ties: the smaller index). grid (B / (16 NSG), nvch)
groupshared float xl_bv[16][16];
groupshared uint xl_bi[16][16];
[ForceInline]
void k_lmhead_argmax_impl<let NSG : int>(uint8_t* W, float* A, LmHeadArgs* a, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint t0 = (tgq.x * NSG + tgi) * 16, K = a.K, B = a.B;
    const uint nt = t0 < B ? min(16u, B - t0) : 0u;
    const uint64_t wbase = uint64_t(a.w_hi) << 32 | a.w_lo;
    const uint v0 = tgq.y * LM_VCHUNK;
    float bv[16];
    uint bi[16];
    [unroll] for (uint i = 0; i < 16; i++) { bv[i] = -INFINITY; bi[i] = 0x7fffffffu; }
    for (uint vb = 0; vb < LM_VSTEP; vb++) {
        const uint r0 = v0 + vb * 64;
        if (r0 >= a.n_vocab) break;
        uint8_t* wr[XE_NCH(NSG)];
        [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) wr[c] = W + wbase + (uint64_t) min(r0 + (tid + c * NSG * 32) / 2, a.n_vocab - 1u) * a.row_bytes;
        Acc4 acc = xe_acc4_zero();
        xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + a.xh_off) + (uint64_t) (tgq.x * NSG * 16) * K, K, K, XE_NTG(B, tgq.x * NSG * 16, NSG), wr, wr, a.wtype, tid, NSG * 32, sgi, lane, acc);
        if (nt > 0) {
            [unroll] for (uint nb = 0; nb < 2; nb++) {
                const uint idx = r0 + nb * 32 + rh * 16 + lane;
                if (idx >= a.n_vocab) continue;
                [unroll] for (uint i = 0; i < 8; i++) {
                    const float va = nb == 0 ? acc.c00[i] : acc.c01[i], vc = nb == 0 ? acc.c10[i] : acc.c11[i];
                    if (va > bv[i] || (va == bv[i] && idx < bi[i])) { bv[i] = va; bi[i] = idx; }
                    if (vc > bv[8 + i] || (vc == bv[8 + i] && idx < bi[8 + i])) { bv[8 + i] = vc; bi[8 + i] = idx; }
                }
            }
        }
    }
    // reduce over the lanes, then over the two row halves (subgroups 2 tgi and 2 tgi + 1)
    [unroll] for (uint tt = 0; tt < 16; tt++) {
        const float mv = WaveActiveMax(bv[tt]);
        const uint mi = WaveActiveMin(bv[tt] == mv ? bi[tt] : 0x7fffffffu);
        if (lane == 0) { xl_bv[sgi][tt] = mv; xl_bi[sgi][tt] = mi; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (rh != 0 || lane >= nt) return;
    const uint tt = lane;
    float v = xl_bv[sgi][tt];
    uint ix = xl_bi[sgi][tt];
    const float v2 = xl_bv[sgi + 1][tt];
    const uint i2 = xl_bi[sgi + 1][tt];
    if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
    const uint64_t oi = ((uint64_t) (t0 + tt) * a.nvch + tgq.y) * 2;
    A[a.part_off + oi] = v;
    A[a.part_off + oi + 1] = asfloat(ix);
}
struct PC_lmhead { uint8_t* W; uint64_t _p1; float* A; uint64_t _p3, _p4; LmHeadArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_lmhead_argmax_sg8(uniform PC_lmhead pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_lmhead_argmax_impl<8>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_lmhead_argmax_sg4(uniform PC_lmhead pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_lmhead_argmax_impl<4>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }

// ---- lm_head over a vocab slice: part[t][rloc + r] (f32), rows vstart + rloc + r. grid (B / (16 NSG), vcount / 64)
[ForceInline]
void k_lmhead_slice_impl<let NSG : int>(uint8_t* W, float* A, LmHeadArgs* a, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint rloc = tgq.y * 64, r0 = a.vstart + rloc, t0 = (tgq.x * NSG + tgi) * 16, K = a.K, B = a.B;
    const uint nt = t0 < B ? min(16u, B - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) wr[c] = W + (uint64_t(a.w_hi) << 32 | a.w_lo) + (uint64_t) min(r0 + (tid + c * NSG * 32) / 2, a.n_vocab - 1u) * a.row_bytes;
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + a.xh_off) + (uint64_t) (tgq.x * NSG * 16) * K, K, K, XE_NTG(B, tgq.x * NSG * 16, NSG), wr, wr, a.wtype, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    const uint nr = min(64u, a.vcount - rloc);
    [unroll] for (uint nb = 0; nb < 2; nb++) {
        const uint r = nb * 32 + rh * 16 + lane;
        if (r >= nr) continue;
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            [unroll] for (uint i = 0; i < 8; i++) {
                const uint t = t0 + mb * 8 + i;
                if (t >= B) continue;
                A[a.part_off + (uint64_t) t * a.vcount + rloc + r] = nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]);
            }
        }
    }
}
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_lmhead_slice_sg8(uniform PC_lmhead pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_lmhead_slice_impl<8>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_lmhead_slice_sg4(uniform PC_lmhead pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_lmhead_slice_impl<4>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }

// ---- WS2P pass-0 bridge: out[t, r] = pre[t, r] + W_f16[r, :] . xh[t, :] + bias[r]. grid (B / (16 NSG), E / 64)
[ForceInline]
void k_p0_bridge_impl<let NSG : int>(half* W, float* BIAS, float* A, P0BridgeSgArgs* a, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint r0 = tgq.y * 64, t0 = (tgq.x * NSG + tgi) * 16, B = a.B;
    const uint nt = t0 < B ? min(16u, B - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) wr[c] = (uint8_t*) (W + (uint64_t) (r0 + (tid + c * NSG * 32) / 2) * E);
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + a.xh_off) + (uint64_t) (tgq.x * NSG * 16) * E, E, E, XE_NTG(B, tgq.x * NSG * 16, NSG), wr, wr, 1, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    [unroll] for (uint nb = 0; nb < 2; nb++) {
        const uint r = r0 + nb * 32 + rh * 16 + lane;
        if (r >= E) continue;
        const float bb = BIAS[r];
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            [unroll] for (uint i = 0; i < 8; i++) {
                const uint t = t0 + mb * 8 + i;
                if (t >= B) continue;
                const float y = nb == 0 ? (mb == 0 ? acc.c00[i] : acc.c10[i]) : (mb == 0 ? acc.c01[i] : acc.c11[i]);
                A[a.out_off + (uint64_t) t * E + r] = A[a.pre_off + (uint64_t) t * E + r] + y + bb;
            }
        }
    }
}
struct PC_p0_bridge { half* W; float* BIAS; float* A; uint64_t _p3, _p4; P0BridgeSgArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_p0_bridge_sg8(uniform PC_p0_bridge pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_p0_bridge_impl<8>(pc.W, pc.BIAS, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_p0_bridge_sg4(uniform PC_p0_bridge pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_p0_bridge_impl<4>(pc.W, pc.BIAS, pc.A, pc.a, xe_ysweep(gid), tid); }

// ---- persona: grouped MoE gate/up + both per-expert LoRA B terms in registers before SiTU * routing weight
[ForceInline]
void k_moe_sg_lora_impl<let NSG : int>(uint8_t* W, float* A, MoeGemmHArgs* a, PLoraMoeBArgs* la, uint8_t* AD0, uint8_t* AD1, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint cb = tgq.y;
    if (tgq.x >= ((uint*) (A + a.ntiles_off))[0]) return;
    uint* tl = (uint*) (A + a.tiles_off) + tgq.x * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2], ts0 = tgi * 16;
    const uint nt = ts0 < cnt ? min(16u, cnt - ts0) : 0u;
    const uint K = a.K;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) {
        const uint rr = (tid + c * NSG * 32) / 2;
        wr[c] = W + (uint64_t(a.w_hi) << 32 | a.w_lo) + (uint64_t) e * a.expert_bytes + (uint64_t) ((rr < 32) ? cb * 32 + rr : FF + cb * 32 + (rr - 32)) * a.row_bytes;
    }
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + a.xh_off) + (uint64_t) as0 * K, K, K, min(cnt, NSG * 16u), wr, wr, a.wtype, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    half* act = (half*) (A + a.out_off);
    const bool l0 = (la.flags & 1u) != 0u, l1 = (la.flags & 2u) != 0u;
    half* b0e = (half*) (AD0 + la.b0_off + (uint64_t) e * la.b0_exp_bytes);
    half* b1e = (half*) (AD1 + la.b1_off + (uint64_t) e * la.b1_exp_bytes);
    const uint rg = cb * 32u + rh * 16 + lane, ru = FF + rg;
    [unroll] for (uint mb = 0; mb < 2; mb++) {
        [unroll] for (uint i = 0; i < 8; i++) {
            const uint t = ts0 + mb * 8 + i;
            if (t >= cnt) continue;
            float gt = mb == 0 ? acc.c00[i] : acc.c10[i], up = mb == 0 ? acc.c01[i] : acc.c11[i];
            if (l0) {
                float* tv0 = A + la.tmp_off + (uint64_t) (as0 + t) * 16u;
                for (uint j = 0; j < la.r0; j++) { gt += float(b0e[(uint64_t) rg * la.r0 + j]) * tv0[j]; up += float(b0e[(uint64_t) ru * la.r0 + j]) * tv0[j]; }
            }
            if (l1) {
                float* tv1 = A + la.tmp_off + (uint64_t) (as0 + t) * 16u + 8u;
                for (uint j = 0; j < la.r1; j++) { gt += float(b1e[(uint64_t) rg * la.r1 + j]) * tv1[j]; up += float(b1e[(uint64_t) ru * la.r1 + j]) * tv1[j]; }
            }
            const float su = a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(uint64_t) (as0 + t) * FF + rg] = half(o);
        }
    }
}
struct PC_moe_lora { uint8_t* W; uint64_t _p1; float* A; uint64_t _p3, _p4; MoeGemmHArgs* a; uint64_t _p6, _p7; PLoraMoeBArgs* la; uint64_t _p9; uint8_t* AD0; uint8_t* AD1; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_moe_sg8_lora(uniform PC_moe_lora pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_moe_sg_lora_impl<8>(pc.W, pc.A, pc.a, pc.la, pc.AD0, pc.AD1, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_moe_sg4_lora(uniform PC_moe_lora pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_moe_sg_lora_impl<4>(pc.W, pc.A, pc.a, pc.la, pc.AD0, pc.AD1, xe_ysweep(gid), tid); }
