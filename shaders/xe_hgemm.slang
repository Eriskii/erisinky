// Hand ports of the fp16-activation tensor GEMMs (prefill.metal k_gemm_sg / k_moe_sg / k_ctrl_gf_t, batch_opt.metal
// k_moe_sg2 / k_moe_sg1) on the Xe matrix engines (shaders/_xe.slang). Same threadgroup sizes and grids as the Metal kernels:
// NSG 32-wide simdgroups there = 2 * NSG 16-wide subgroups here, 16 * NSG tokens per threadgroup.
#define INK_DECLS_ONLY
#include "gen/batch_opt.slang"
#undef INK_DECLS_ONLY
#include "_xe.slang"

// ---- segmented dense GEMM: Y[t][r] = sum_k Xh[t][k] W[r][k]. grid (token tiles of 16 * NSG, row tiles of 64)
[ForceInline] // (slang 2026.21 ICE: array members of structs behind pointer parameters of non-inlined functions)
void k_gemm_sg_impl<let NSG : int>(uint8_t* W, uint8_t* PB, float* A, GemmHArgs* args, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    uint si = 0;
    while (si + 1 < args.nseg && tgq.y >= args.seg[si + 1].tile_start) si++;
    HSeg* S = &args->seg[si];
    const uint r0 = (tgq.y - S.tile_start) * 64, t0 = (tgq.x * NSG + tgi) * 16, K = S.K, T = args.T;
    const uint nt = t0 < T ? min(16u, T - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++)
        wr[c] = (S.wsrc != 0 ? PB : W) + (uint64_t(S.w_hi) << 32 | S.w_lo) + (uint64_t) min(r0 + (tid + c * NSG * 32) / 2, S.nrows - 1) * S.row_bytes;
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + S.xh_off) + (uint64_t) (tgq.x * NSG * 16) * K, K, K, XE_NTG(T, tgq.x * NSG * 16, NSG), wr, wr, S.wtype, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    const uint ra = r0 + rh * 16 + lane, rb = ra + 32;
    [unroll] for (uint i = 0; i < 8; i++) {
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            const uint t = t0 + mb * 8 + i;
            if (t >= T) continue;
            const float ya = mb == 0 ? acc.c00[i] : acc.c10[i], yb = mb == 0 ? acc.c01[i] : acc.c11[i];
            if (S.hout != 0) {
                half* yo = (half*) (A + S.out_off) + (uint64_t) t * S.ldo;
                if (ra < S.nrows) yo[ra] = half(ya);
                if (rb < S.nrows) yo[rb] = half(yb);
            } else {
                float* yo = A + S.out_off + (uint64_t) t * S.ldo;
                if (ra < S.nrows) yo[ra] = ya;
                if (rb < S.nrows) yo[rb] = yb;
            }
        }
    }
}
struct PC_gemm_sg { uint8_t* W; uint8_t* PB; float* A; uint64_t _p3, _p4; GemmHArgs* args; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_gemm_sg8(uniform PC_gemm_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_gemm_sg_impl<8>(pc.W, pc.PB, pc.A, pc.args, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_gemm_sg4(uniform PC_gemm_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_gemm_sg_impl<4>(pc.W, pc.PB, pc.A, pc.args, xe_ysweep(gid), tid); }

// ---- grouped MoE GEMM over contiguous half rows per tile (gathered gate_up inputs / act rows). grid (tiles, column blocks).
// situ=1: rows = 32 gate + 32 up of column block y, SiTU * routing weight -> half act [A][FF]; situ=0: half out [A][ldo].
[ForceInline]
void k_moe_sg_impl<let NSG : int, let NCH : int>(uint8_t* W, float* A, MoeGemmHArgs* a, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    const uint cb = tgq.y;
    if (tgq.x >= ((uint*) (A + a.ntiles_off))[0]) return;
    uint* tl = (uint*) (A + a.tiles_off) + tgq.x * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2], ts0 = tgi * 16;
    const uint nt = ts0 < cnt ? min(16u, cnt - ts0) : 0u;
    const uint K = a.K;
    uint8_t* wr[NCH];
    [unroll] for (int c = 0; c < NCH; c++) {
        const uint rr = (tid + c * NSG * 32) / 2;
        const uint wrow = a.situ != 0 ? ((rr < 32) ? cb * 32 + rr : FF + cb * 32 + (rr - 32)) : cb * 64 + rr;
        wr[c] = W + (uint64_t(a.w_hi) << 32 | a.w_lo) + (uint64_t) e * a.expert_bytes + (uint64_t) min(wrow, a.nrows - 1) * a.row_bytes;
    }
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<NCH>((half*) (A + a.xh_off) + (uint64_t) as0 * K, K, K, min(cnt, NSG * 16u), wr, wr, a.wtype, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    if (a.situ == 0) {
        half* yd = (half*) (A + a.out_off);
        const uint ra = cb * 64 + rh * 16 + lane;
        [unroll] for (uint i = 0; i < 8; i++) {
            [unroll] for (uint mb = 0; mb < 2; mb++) {
                const uint t = ts0 + mb * 8 + i;
                if (t >= cnt) continue;
                half* yo = yd + (uint64_t) (as0 + t) * a.ldo;
                yo[ra] = half(mb == 0 ? acc.c00[i] : acc.c10[i]);
                yo[ra + 32] = half(mb == 0 ? acc.c01[i] : acc.c11[i]);
            }
        }
        return;
    }
    half* act = (half*) (A + a.out_off);
    const uint col = cb * 32 + rh * 16 + lane;
    [unroll] for (uint i = 0; i < 8; i++) {
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            const uint t = ts0 + mb * 8 + i;
            if (t >= cnt) continue;
            const float gt = mb == 0 ? acc.c00[i] : acc.c10[i], up = mb == 0 ? acc.c01[i] : acc.c11[i];
            const float su = a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(uint64_t) (as0 + t) * FF + col] = half(o);
        }
    }
}
struct PC_moe_sg { uint8_t* W; uint64_t _p1; float* A; uint64_t _p3, _p4; MoeGemmHArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_moe_sg8(uniform PC_moe_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_moe_sg_impl<8, 1>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_moe_sg4(uniform PC_moe_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_moe_sg_impl<4, 1>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_moe_sg2(uniform PC_moe_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_moe_sg_impl<2, 2>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_moe_sg1(uniform PC_moe_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_moe_sg_impl<1, 4>(pc.W, pc.A, pc.a, xe_ysweep(gid), tid); }

// ---- loop controllers: gain/forget GEMM (K = 64) with the apply fused into the epilogue (fp16 path).
// TG = (16 * NSG-token tile, job * E/32 + 32-channel block): rows = 32 gain + 32 forget rows of the block.
// raw = u - tanh(F.g) * u + tanh(G.g) * m, written once. grid (T / (16 NSG), njobs * E/32).
[ForceInline]
void k_ctrl_gf_impl<let NSG : int>(uint8_t* PB, float* A, CtrlGfArgs* a, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16, tgi = sgi / 2, rh = sgi & 1;
    CtrlGfJob* J = &a->job[tgq.y / (E / 32)];
    const uint cb = tgq.y % (E / 32), t0 = (tgq.x * NSG + tgi) * 16;
    const uint nt = t0 < a.T ? min(16u, a.T - t0) : 0u;
    uint8_t* wr[XE_NCH(NSG)];
    [unroll] for (uint c = 0; c < XE_NCH(NSG); c++) {
        const uint rr = (tid + c * NSG * 32) / 2;
        wr[c] = PB + (rr < 32 ? J.gain_w : J.forget_w) + (cb * 32 + (rr & 31)) * 128;
    }
    Acc4 acc = xe_acc4_zero();
    xe_hgemm_tile2<XE_NCH(NSG)>((half*) (A + J.gh_off) + (uint64_t) (tgq.x * NSG * 16) * 64, 64, 64, XE_NTG(a.T, tgq.x * NSG * 16, NSG), wr, wr, 30, tid, NSG * 32, sgi, lane, acc);
    if (nt == 0) return;
    const uint col = cb * 32 + rh * 16 + lane;
    [unroll] for (uint i = 0; i < 8; i++) {
        [unroll] for (uint mb = 0; mb < 2; mb++) {
            const uint t = t0 + mb * 8 + i;
            if (t >= a.T) continue;
            const uint o = t * E + col;
            const float gn = mb == 0 ? acc.c00[i] : acc.c10[i], fg = mb == 0 ? acc.c01[i] : acc.c11[i];
            const float u = A[J.u_off + o], m = A[J.m_off + o];
            A[J.raw_off + o] = u - tanh(fg) * u + tanh(gn) * m;
        }
    }
}
struct PC_ctrl_gf { uint64_t _p0; uint8_t* PB; float* A; uint64_t _p3, _p4; CtrlGfArgs* a; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ctrl_gf(uniform PC_ctrl_gf pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ctrl_gf_impl<8>(pc.PB, pc.A, pc.a, xe_ysweep(gid), tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_ctrl_gf4(uniform PC_ctrl_gf pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_ctrl_gf_impl<4>(pc.PB, pc.A, pc.a, xe_ysweep(gid), tid); }

// ---- accumulator layout probe (Engine::layout_ok): out[lane * 16 + i] = row << 8 | col of element i (i < 8),
// out[lane * 16 + 15] = elements per lane. The register epilogues above assume element i = row i, lane = column.
groupshared float xl_idx[8 * 16];
struct PC_layout { uint64_t _p0, _p1; float* A; uint64_t _p3, _p4; uint* out_off; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_layout_sg(uniform PC_layout pc, uint tid : SV_GroupIndex) {
    for (uint i = tid; i < 128; i += TG) xl_idx[i] = float(((i / 16) << 8) | (i % 16));
    GroupMemoryBarrierWithGroupSync();
    const XC c = XC.Load<XRM>(__getAddress(xl_idx[0]), 16u);
    float* o = pc.A + *pc.out_off;
    if (tid < 16) {
        for (uint i = 0; i < min(c.GetLength(), 15u); i++) o[tid * 16 + i] = c[i];
        o[tid * 16 + 15] = float(c.GetLength());
    }
}

// ---- small-T GEMM (verify.metal k_gemm_tc16_bk64_4l): T <= 8 tokens x 16-row tile per threadgroup of 32 threads (two
// subgroups: each takes 32 of every 64-k chunk, partial sums reduced at the end), optional K split over grid x
// (split sp writes its partial sums at out_off + sp * T * ldo). grid (nsplit, row tiles).
groupshared half xt_w[16 * 64];
groupshared float xt_c[8 * 16];
[ForceInline]
void k_gemm_tc16_impl(uint8_t* W, uint8_t* PB, float* A, GemmHArgs* args, uint2 tgq, uint tid) {
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16;
    uint si = 0;
    while (si + 1 < args.nseg && tgq.y >= args.seg[si + 1].tile_start) si++;
    HSeg* S = &args.seg[si];
    const uint r0 = (tgq.y - S.tile_start) * 16;
    if (r0 >= S.nrows) return;
    const uint K = S.K, T = args.T, nt = min(8u, T);
    const uint nsplit = max(args.pad0, 1u), sp = tgq.x;
    const uint k_per = ((K / nsplit) / 64) * 64;
    const uint k_beg = sp * k_per, k_end = (sp + 1 == nsplit) ? K : k_beg + k_per;
    uint8_t* base = (S.wsrc != 0 ? PB : W) + (uint64_t(S.w_hi) << 32 | S.w_lo);
    half* X = (half*) (A + S.xh_off);
    XC c = XC(0.0);
    for (uint k0 = k_beg; k0 < k_end; k0 += 64) {
        [unroll] for (uint cc = 0; cc < 2; cc++) {        // 64 chunks of 16 weights: row q / 4, k (q % 4) * 16
            const uint q = tid + cc * 32, rr = q / 4, kq = (q % 4) * 16;
            half4 w[4];
            xe_deq16(base + (uint64_t) min(r0 + rr, S.nrows - 1) * S.row_bytes, S.wtype, k0 + kq, w);
            [unroll] for (int i = 0; i < 4; i++) tgv_st4(__getAddress(xt_w[rr * 64 + kq]), i, w[i]);
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint kb = 0; kb < 2; kb++) {
            const uint kk = sgi * 32 + kb * 16;
            const XA xa = xe_x_block(X + k0 + kk, K, nt, sgi, lane);
            const XB wb = XB.Load<XCM>(__getAddress(xt_w[kk]), 64u);
            c = xmma(xa, wb, c);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (sgi == 1) c.Store<XRM>(__getAddress(xt_c[0]), 16u);
    GroupMemoryBarrierWithGroupSync();
    if (sgi != 0) return;
    const uint64_t out_base = (uint64_t) S.out_off + (uint64_t) sp * T * S.ldo;
    const uint r = r0 + lane;
    if (r >= S.nrows) return;
    [unroll] for (uint i = 0; i < 8; i++) {
        if (i >= T) continue;
        const float y = c[i] + xt_c[i * 16 + lane];
        if (S.hout != 0) ((half*) (A + out_base))[(uint64_t) i * S.ldo + r] = half(y);
        else A[out_base + (uint64_t) i * S.ldo + r] = y;
    }
}
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_gemm_tc16_bk64_4l(uniform PC_gemm_sg pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_gemm_tc16_impl(pc.W, pc.PB, pc.A, pc.args, gid.xy, tid); }
