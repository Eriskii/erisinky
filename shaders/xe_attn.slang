// Hand ports of the tensor-core flash attentions (prefill.metal k_attn_h; batch.metal k_attn_prefix_h, k_packed_attn_h,
// k_spec_attn_gqa_h) on the Xe matrix engines. All share one skeleton, TG = 256 threads = 16 subgroups of 16, a tile of
// AQ = 32 query rows and AKC (64 or 32) keys per step:
//   S = Q.K^T (XMX, xa_qk), G = R.B[dlo..dlo+AGC)^T (ALU, xa_g: the relative bias of every distance the tile can see),
//   online softmax (ALU; subgroup s owns rows s and s+16, a lane AKC/16 keys; P in half, pre-scaled by e^8),
//   O = O*ms + P.V (XMX, xa_pv; subgroup s owns query block s/4 x dims (s%4)*32 + {0,16}; rows are rescaled through the
//   accumulator layout, element i = row i).
// KV8: K/V chunks are staged through threadgroup memory as half (the stored integers; scales go into scores / probabilities).
#define INK_DECLS_ONLY
#include "gen/batch.slang"
#undef INK_DECLS_ONLY
#include "_xe.slang"

groupshared float xa_ss[AQ * 64];
groupshared half xa_sp[3 * 1024];        // P (AQ x 64); k_attn_h also stages its bias rows here (before P is written)
groupshared float xa_sr[AQ];
// Q tile (AQ rows x HD halves, loaded once) and the K or V chunk (up to 64 rows x HD) as uint4 (8 halves): coop loads from
// device memory are ~4x slower than from threadgroup memory on Xe (tests/vk_backend.rs mma_throughput)
groupshared uint4 xa_q[AQ * (HD / 8)];
groupshared uint4 xa_kv[64 * (HD / 8)];
// a chunk of nk keys/values (rows of HD) at p into xa_kv (KV8: the stored integers as half)
void xa_stage_kv(kv_t* p, uint nk, uint tid) {
#ifdef KV8
    for (uint i = tid; i < nk * HD / 8; i += TG) {
        const int8_t4 a = *((int8_t4*) (p + i * 8)), b = *((int8_t4*) (p + i * 8 + 4));
        xa_kv[i] = uint4(bit_cast<uint2>(half4(a)), bit_cast<uint2>(half4(b)));
    }
#else
    for (uint i = tid; i < nk * HD / 8; i += TG) xa_kv[i] = *((uint4*) (p + i * 8));
#endif
}
// the AQ query rows q0 + j * qstride (rows >= nq zero) into xa_q
void xa_stage_q(half* q0, uint qstride, uint nq, uint tid) {
    for (uint i = tid; i < AQ * (HD / 8); i += TG) {
        const uint j = i / (HD / 8), c = i % (HD / 8);
        xa_q[i] = j < nq ? *((uint4*) (q0 + (uint64_t) j * qstride + c * 8)) : uint4(0);
    }
}
// ---- relative bias of a whole step on the matrix engines (k_attn_h): R[j] . B[d] for the AQ rows and the 96 distances
// dlo .. dlo + 95 a 32 x 64 tile can see (NREL = 16 = the multiply-add's K: 4 x 6 output tiles), written skewed into
// xa_g[j][col] (d = D0 + j - col) so the softmax reads it like the scores. R and B are f32: both are split into fp16 hi + lo
// (lo scaled by 2^11: below fp16's normal range the XMX flushes it) and G = Rh.Bh + (Rh.Bl + Rl.Bh) / 2^11 (~2^-21
// relative, vs the per-score f32 dot it replaces, which was half of the attention's time). SLM is kept under a third of
// the 128 KiB (three threadgroups per Xe core): the bias rows share xa_sp, the Q tile lives in registers.
#define XA_GD 96
groupshared float xa_g[AQ * AK];
groupshared uint xa_qpos[AQ];            // k_attn_prefix_h: the rows' positions
groupshared float xa_qsink[AQ];
groupshared half xa_rh[2][AQ * NREL];    // [hi, lo][row * NREL + i]
// the tile's relative-position projections (AQ rows at rr0, row stride rstride; rows >= nq zero) as hi / lo halves
void xa_stage_r(float* rr0, uint rstride, uint nq, uint tid) {
    for (uint i = tid; i < AQ * NREL; i += TG) {
        const uint j = i / NREL;
        const float v = j < nq ? rr0[j * rstride + i % NREL] : 0.0f;
        const float hv = asfloat(asuint(v) & 0xFFFFE000u);
        xa_rh[0][i] = half(hv); xa_rh[1][i] = half((v - hv) * 2048.0f);
    }
}
// The kernels with 32-key steps (packed / spec) see 64 distances (4 blocks) and keep the table in the unused upper half of
// xa_ss; the 64-key ones see 96 (6 blocks: k_attn_prefix_h only when its rows' positions spread <= 32) and use xa_g.
// Row r sits at relative position rp(r): r (MODE 0), r / 3 (MODE 1: GQA-packed draft rows), xa_qpos[r] (MODE 2), and the
// table entry of (r, col) is the bias at distance d = D0 + rp(r) - col.
#define XA_ND(AKC) ((AKC) == 64 ? 6 : 4)
// the bias rows of distances dlo .. dlo + 16 ND - 1 (0 at or past EXT) as hi / lo halves into xa_sp (staged with the K
// chunk: no extra barrier; P is written after the table is built and read before the next step stages)
void xa_stage_b<let AKC : int>(float* relb, int dlo, uint tid) {
    const uint n = XA_ND(AKC) * 16 * NREL;
    for (uint i = tid; i < n; i += TG) {
        const int d = dlo + int(i / NREL);
        const float v = d < EXT ? relb[d * NREL + i % NREL] : 0.0f;
        const float hv = asfloat(asuint(v) & 0xFFFFE000u);
        xa_sp[i] = half(hv); xa_sp[n + i] = half((v - hv) * 2048.0f);
    }
}
// subgroup sgi's tiles of the table (tiles sgi, sgi + 16 of 4 ND: row block t / ND, distance block t % ND)
[ForceInline]
void xa_gtable<let AKC : int, let MODE : int>(uint sgi, uint lane, int D0, int dlo) {
    const uint nd = XA_ND(AKC), n = nd * 16 * NREL;
    [unroll] for (uint u = 0; u < 2; u++) {
        const uint tile = sgi + 16 * u;
        if (tile >= 4 * nd) continue;
        const uint rb = tile / nd, db = tile % nd;
        const XB bh = XB.Load<XCM>(__getAddress(xa_sp[db * 16 * NREL]), NREL);
        const XB bl = XB.Load<XCM>(__getAddress(xa_sp[n + db * 16 * NREL]), NREL);
        const XA rh = XA.Load<XRM>(__getAddress(xa_rh[0][rb * 8 * NREL]), NREL);
        const XA rl = XA.Load<XRM>(__getAddress(xa_rh[1][rb * 8 * NREL]), NREL);
        const XC g = xmma(rh, bh, XC(0.0)) + xmma(rl, bh, xmma(rh, bl, XC(0.0))) * (1.0f / 2048.0f);
        // accumulator: lane = distance dlo + db * 16 + lane, element i = row rb * 8 + i
        const int d = dlo + int(db * 16 + lane);
        [unroll] for (uint i = 0; i < 8; i++) {
            const uint r = rb * 8 + i;
            const int rp = MODE == 0 ? int(r) : MODE == 1 ? int(r / 3) : int(xa_qpos[r]);
            const int col = D0 + rp - d;
            if (col >= 0 && col < AKC) {
                if (AKC == 64) xa_g[r * 64 + col] = g[i];
                else xa_ss[AQ * 32 + r * 32 + col] = g[i];
            }
        }
    }
}
// the table entry of (r, col) (after the barrier that follows xa_gtable)
[ForceInline]
float xa_gbias<let AKC : int>(uint r, int col) { return AKC == 64 ? xa_g[r * 64 + col] : xa_ss[AQ * 32 + r * 32 + col]; }
// S = Q.K^T into xa_ss (row stride AK) with this subgroup's Q block (query block sgi / 4, all HD) in registers
#define XA_QREG(N) XA qr##N
[ForceInline]
void xa_qk_r(uint sgi, XA q0, XA q1, XA q2, XA q3, XA q4, XA q5, XA q6, XA q7) {
    const uint mq = sgi / 4, nk = sgi % 4;
    XC s = XC(0.0);
#define XA_QKD(N) s = xmma(q##N, xb_load_tg_cm(__getAddress(xa_kv[(nk * 16) * (HD / 8) + (N * 16) / 8]), HD / 8), s);
    XA_QKD(0) XA_QKD(1) XA_QKD(2) XA_QKD(3) XA_QKD(4) XA_QKD(5) XA_QKD(6) XA_QKD(7)
#undef XA_QKD
    s.Store<XRM>(__getAddress(xa_ss[(mq * 8) * AK + nk * 16]), AK);
}

// relative bias of row r (relative-position projections at rr, NREL floats) at distance d
float xa_relbias(float* rr, float* relb, int d) {
    float* bp = relb + d * NREL;
    float acc = 0.0f;
    [unroll] for (uint i = 0; i < NREL; i += 4) acc += dot(*((float4*) (rr + i)), *((float4*) (bp + i)));
    return acc;
}

// S[j][c] = Q[j] . K[c] for j < AQ, c < AKC into xa_ss (row stride AKC), Q from xa_q, K from xa_kv. AKC 64: subgroup s ->
// query block s/4 x key block s%4; AKC 32: subgroups 0..7 -> (s/2, s%2).
[ForceInline]
void xa_qk<let AKC : int>(uint sgi) {
    const uint nkb = AKC / 16;
    if (sgi >= 4 * nkb) return;
    const uint mq = sgi / nkb, nk = sgi % nkb;
    XC s = XC(0.0);
    [unroll] for (uint d = 0; d < HD; d += 16) {
        const XA qa = xa_load_tg(__getAddress(xa_q[(mq * 8) * (HD / 8) + d / 8]), HD / 8);
        const XB kb = xb_load_tg_cm(__getAddress(xa_kv[(nk * 16) * (HD / 8) + d / 8]), HD / 8);
        s = xmma(qa, kb, s);
    }
    s.Store<XRM>(__getAddress(xa_ss[(mq * 8) * AKC + nk * 16]), AKC);
}

// o0/o1 = o0/o1 * xa_sr[row] + P.V with P = xa_sp (AQ x AKC, row stride AKC) and V = xa_kv
[ForceInline]
void xa_pv<let AKC : int>(uint sgi, inout XC o0, inout XC o1) {
    const uint mq = sgi / 4, nd0 = (sgi % 4) * 2;
    [unroll] for (uint i = 0; i < 8; i++) { const float r = xa_sr[mq * 8 + i]; o0[i] = o0[i] * r; o1[i] = o1[i] * r; }
    [unroll] for (uint kk = 0; kk < AKC; kk += 16) {
        const XA p = XA.Load<XRM>(__getAddress(xa_sp[(mq * 8) * AKC + kk]), AKC);
        const XB vb0 = xb_load_tg_rm(__getAddress(xa_kv[kk * (HD / 8) + nd0 * 2]), HD / 8);
        const XB vb1 = xb_load_tg_rm(__getAddress(xa_kv[kk * (HD / 8) + nd0 * 2 + 2]), HD / 8);
        o0 = xmma(p, vb0, o0);
        o1 = xmma(p, vb1, o1);
    }
}

// online-softmax update of row j from its AKC/16 masked + biased scores s[] (this lane's keys lane + 16 q):
// probabilities -> xa_sp (scaled by vs[] under KV8), rescale factor -> xa_sr[j]
[ForceInline]
void xa_softmax_row<let AKC : int>(uint j, float s[AKC / 16], float vs[AKC / 16], uint lane, inout float M, inout float S) {
    float mx = M;
    [unroll] for (uint q = 0; q < AKC / 16; q++) mx = max(mx, s[q]);
    const float m = WaveActiveMax(mx);
    const float ms = exp(M - m);
    M = m;
    float psum = 0.0f;
    [unroll] for (uint q = 0; q < AKC / 16; q++) {
        const half p = half(exp(s[q] - m + 8.0f));
        psum += float(p);
#ifdef KV8
        xa_sp[j * AKC + lane + 16 * q] = half(float(p) * vs[q]);
#else
        xa_sp[j * AKC + lane + 16 * q] = p;
#endif
    }
    S = S * ms + WaveActiveSum(psum);
    if (lane == 0) xa_sr[j] = ms;
}

// ================================================================================================ k_attn_h (prefill)
// TG = (32-query tile, head), grid (T/32, NH). Q (half), R, sinks straight from device memory.
struct PC_attn_h { uint64_t _p0; uint8_t* PB; float* A; kv_t* KV; uint64_t _p4; AttnBArgs* a; };
// GT: the relative bias from the per-step table (xa_gtable); else a f32 dot per score (k_attn_h_dot, the reference)
[ForceInline]
void k_attn_h_impl<let GT : bool>(uniform PC_attn_h pc, uint3 gid, uint tid) {
    float* A = pc.A;
    AttnBArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16;
    const uint h = gid.y, g = h / 3, t0 = gid.x * AQ;
    const uint nq = min((uint) AQ, a.T - t0);
    kv_t* kbase = pc.KV + a.k_base + g * a.cap * HD;
    kv_t* vbase = pc.KV + a.v_base + g * a.cap * HD;
    half* qbase = (half*) (A + a.qp_off) + (uint64_t) t0 * (NH * HD) + h * HD;
    float* rbase = A + a.rp_off + t0 * (NH * NREL) + h * NREL;
    XC o0 = XC(0.0), o1 = XC(0.0);
    float M[2], S[2];
    [unroll] for (uint jj = 0; jj < 2; jj++) {
        const uint j = sgi + 16 * jj;
        M[jj] = j < nq ? A[a.sink_off + (t0 + j) * NH + h] : 0.0f;
        S[jj] = 2980.9579870417283f;
    }
    float* relb = (float*) (pc.PB + a.relbias_w);
    // GT: the Q tile goes to registers (staged once through xa_kv), else it stays in xa_q
    XA q0, q1, q2, q3, q4, q5, q6, q7;
    if (GT) {
        for (uint i = tid; i < AQ * (HD / 8); i += TG) {
            const uint j = i / (HD / 8), c = i % (HD / 8);
            xa_kv[i] = j < nq ? *((uint4*) (qbase + (uint64_t) j * (NH * HD) + c * 8)) : uint4(0);
        }
        xa_stage_r(rbase, NH * NREL, nq, tid);
        GroupMemoryBarrierWithGroupSync();
        const uint mq = sgi / 4;
#define XA_QLD(N) q##N = xa_load_tg(__getAddress(xa_kv[(mq * 8) * (HD / 8) + (N * 16) / 8]), HD / 8);
        XA_QLD(0) XA_QLD(1) XA_QLD(2) XA_QLD(3) XA_QLD(4) XA_QLD(5) XA_QLD(6) XA_QLD(7)
#undef XA_QLD
        GroupMemoryBarrierWithGroupSync();
    } else {
        xa_stage_q(qbase, NH * HD, nq, tid);
    }
    const uint pfirst = a.p0 + t0, plast = a.p0 + t0 + nq - 1;
    uint kstart = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;
    kstart = kstart / AK * AK;
    for (uint kc = kstart; kc <= plast; kc += AK) {
        const uint idx = (uint) ((int) kc - a.kpos0);
        kv_t* kc0 = kbase + idx * HD;
        kv_t* vc0 = vbase + idx * HD;
        const int D0 = int(pfirst) - int(kc);            // dist(j, col) = D0 + j - col
        const int dlo = max(D0 - (AK - 1), 0);
        const bool bias = dlo < EXT;
        xa_stage_kv(kc0, AK, tid);
        if (GT && bias) xa_stage_b<AK>(relb, dlo, tid);
        GroupMemoryBarrierWithGroupSync();
        if (GT) xa_qk_r(sgi, q0, q1, q2, q3, q4, q5, q6, q7);
        else xa_qk<AK>(sgi);
        if (GT && bias) xa_gtable<AK, 0>(sgi, lane, D0, dlo);
        GroupMemoryBarrierWithGroupSync();
        const bool fast = nq == AQ && D0 >= AK - 1 && (a.window == 0 || D0 + AQ - 1 < (int) a.window) && (!bias || D0 + AQ - 1 < EXT);
        float ks[4], vs[4];
        [unroll] for (uint q = 0; q < 4; q++) {
#ifdef KV8
            ks[q] = kv_vscale(kc0 + (lane + 16 * q) * HD); vs[q] = kv_vscale(vc0 + (lane + 16 * q) * HD);
#else
            ks[q] = 1.0f; vs[q] = 1.0f;
#endif
        }
        [unroll] for (uint jj = 0; jj < 2; jj++) {
            const uint j = sgi + 16 * jj;
            float* rr = rbase + min(j, nq - 1) * (NH * NREL);
            float s[4];
            [unroll] for (uint q = 0; q < 4; q++) {
                const int col = int(lane + 16 * q);
                s[q] = xa_ss[j * AK + col] * ks[q];
                const int d = D0 + int(j) - col;
                if (bias && d >= 0 && d < EXT) s[q] += GT ? xa_gbias<AK>(j, col) : xa_relbias(rr, relb, d);
                if (!fast && !(j < nq && d >= 0 && (a.window == 0 || d < (int) a.window))) s[q] = -INFINITY;
            }
            xa_softmax_row<AK>(j, s, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
        xa_stage_kv(vc0, AK, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_pv<AK>(sgi, o0, o1);
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint jj = 0; jj < 2; jj++) { if (lane == 0) xa_sr[sgi + 16 * jj] = 1.0f / S[jj]; }
    GroupMemoryBarrierWithGroupSync();
    half* out = (half*) (A + a.out_off);
    const uint mq = sgi / 4, nd0 = (sgi % 4) * 2;
    [unroll] for (uint i = 0; i < 8; i++) {
        const uint row = mq * 8 + i;
        if (row >= nq) continue;
        [unroll] for (uint b = 0; b < 2; b++) {
            const uint o = (t0 + row) * (NH * HD) + h * HD + (nd0 + b) * 16 + lane;
            const float gt = a.ghalf != 0 ? float(((half*) (A + a.gate_off))[o]) : A[a.gate_off + o];
            out[o] = half((b == 0 ? o0[i] : o1[i]) * xa_sr[row] / (1.0f + exp(-gt)));
        }
    }
}

[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_attn_h(uniform PC_attn_h pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_attn_h_impl<true>(pc, gid, tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_attn_h_dot(uniform PC_attn_h pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_attn_h_impl<false>(pc, gid, tid); }

// ====================================================================== k_packed_attn_h (batched prefill, paged K/V)
// TG = (query tile from META qtiles: seq, t0, first position, rows; head), 32-key steps = one K/V page each.
struct PC_packed_attn { uint64_t _p0; uint8_t* PB; float* A; kv_t* KV; uint64_t _p4; PackedAttnArgs* a; uint64_t _p6; uint* META; };
// GT: the relative bias from the per-step table; else a f32 dot per score (k_packed_attn_h_dot, the reference)
[ForceInline]
void k_packed_attn_h_impl<let GT : bool>(uniform PC_packed_attn pc, uint3 gid, uint tid) {
    float* A = pc.A;
    PackedAttnArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16;
    const uint h = gid.y, g = h / 3;
    uint* qt = pc.META + a.qtiles_off + gid.x * 4;
    const uint s = qt[0], t0 = qt[1], pfirst = qt[2], nq = qt[3];
    const uint plast = pfirst + nq - 1u;
    const uint window = a.is_swa != 0 ? (uint) EXT : 0u;
    half* qbase = (half*) (A + a.qp_off) + (uint64_t) t0 * (NH * HD) + h * HD;
    float* rbase = A + a.rp_off + (uint64_t) t0 * (NH * NREL) + h * NREL;
    uint* pt = pc.META + a.pt_off + (uint64_t) s * a.pt_stride;
    XC o0 = XC(0.0), o1 = XC(0.0);
    float M[2], S[2];
    [unroll] for (uint jj = 0; jj < 2; jj++) {
        const uint j = sgi + 16 * jj;
        M[jj] = j < nq ? A[a.sink_off + (uint64_t) (t0 + j) * NH + h] : 0.0f;
        S[jj] = 2980.9579870417283f;
    }
    float* relb = (float*) (pc.PB + a.relbias_w);
    xa_stage_q(qbase, NH * HD, nq, tid);
    if (GT) xa_stage_r(rbase, NH * NREL, nq, tid);
    uint kstart = (window > 0 && pfirst + 1u > window) ? (pfirst + 1u - window) : 0u;
    kstart = kstart / AKP * AKP;
    for (uint kc = kstart; kc <= plast; kc += AKP) {
        const uint bidx = a.is_swa != 0 ? ((kc / KV_BLK) % a.pt_mod) : (kc / KV_BLK);
        const uint pid = pt[bidx];
        kv_t* kblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 0);
        kv_t* vblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 1);
        const int D0 = int(pfirst) - int(kc);
        const int dlo = max(D0 - (AKP - 1), 0);
        const bool bias = dlo < EXT;
        xa_stage_kv(kblk, AKP, tid);
        if (GT && bias) xa_stage_b<AKP>(relb, dlo, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_qk<AKP>(sgi);
        if (GT && bias) xa_gtable<AKP, 0>(sgi, lane, D0, dlo);
        GroupMemoryBarrierWithGroupSync();
        float ks[2], vs[2];
        [unroll] for (uint q = 0; q < 2; q++) {
#ifdef KV8
            ks[q] = kv_vscale(kblk + (lane + 16 * q) * HD); vs[q] = kv_vscale(vblk + (lane + 16 * q) * HD);
#else
            ks[q] = 1.0f; vs[q] = 1.0f;
#endif
        }
        [unroll] for (uint jj = 0; jj < 2; jj++) {
            const uint j = sgi + 16 * jj;
            float* rr = rbase + min(j, nq - 1u) * (NH * NREL);
            float sc[2];
            [unroll] for (uint q = 0; q < 2; q++) {
                const int col = int(lane + 16 * q);
                sc[q] = xa_ss[j * AKP + col] * ks[q];
                const int d0 = D0 + int(j) - col;
                if (bias && d0 >= 0 && d0 < EXT) sc[q] += GT ? xa_gbias<AKP>(j, col) : xa_relbias(rr, relb, d0);
                if (!(j < nq && d0 >= 0 && (window == 0 || d0 < (int) window))) sc[q] = -INFINITY;
            }
            xa_softmax_row<AKP>(j, sc, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
        xa_stage_kv(vblk, AKP, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_pv<AKP>(sgi, o0, o1);
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint jj = 0; jj < 2; jj++) { if (lane == 0) xa_sr[sgi + 16 * jj] = 1.0f / S[jj]; }
    GroupMemoryBarrierWithGroupSync();
    half* out = (half*) (A + a.out_off);
    const uint mq = sgi / 4, nd0 = (sgi % 4) * 2;
    [unroll] for (uint i = 0; i < 8; i++) {
        const uint row = mq * 8 + i;
        if (row >= nq) continue;
        [unroll] for (uint b = 0; b < 2; b++) {
            const uint64_t o = (uint64_t) (t0 + row) * (NH * HD) + h * HD + (nd0 + b) * 16 + lane;
            const float gt = float(((half*) (A + a.gate_off))[o]);
            out[o] = half((b == 0 ? o0[i] : o1[i]) * xa_sr[row] / (1.0f + exp(-gt)));
        }
    }
}

[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_packed_attn_h(uniform PC_packed_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_packed_attn_h_impl<true>(pc, gid, tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_packed_attn_h_dot(uniform PC_packed_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_packed_attn_h_impl<false>(pc, gid, tid); }

// ================================================================ k_spec_attn_gqa_h (batched speculative verify)
// TG = (sequence, KV group): the 3 heads of the group x W draft tokens packed into one tile of 3W <= 32 rows
// (row r = token r / 3, head g * 3 + r % 3), 32-key paged steps. grid (B, NKV).
struct PC_spec_attn { uint64_t _p0; uint8_t* PB; float* A; kv_t* KV; uint64_t _p4; SpecAttnGqaArgs* a; uint64_t _p6; uint* META; };
// GT: the relative bias from the per-step table; else a f32 dot per score (k_spec_attn_gqa_h_dot, the reference)
[ForceInline]
void k_spec_attn_gqa_h_impl<let GT : bool>(uniform PC_spec_attn pc, uint3 gid, uint tid) {
    float* A = pc.A;
    SpecAttnGqaArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16;
    const uint s = gid.x, g = gid.y;
    const uint nq = a.W, nrows = 3u * nq;
    const uint t0 = s * nq;
    const uint pfirst = pc.META[a.seq_p0_off + s];
    const uint plast = pfirst + nq - 1u;
    const uint window = a.is_swa != 0 ? (uint) EXT : 0u;
    const uint64_t sg_base = ((uint64_t) s * NKV + g) * nrows;
    half* qbase = (half*) (A + a.qp_off) + sg_base * HD;
    float* rbase = A + a.rp_off + sg_base * NREL;
    uint* pt = pc.META + a.pt_off + (uint64_t) s * a.pt_stride;
    XC o0 = XC(0.0), o1 = XC(0.0);
    float M[2], S[2];
    [unroll] for (uint jj = 0; jj < 2; jj++) {
        const uint r = sgi + 16 * jj;
        if (r < nrows) { const uint j = r / 3u; M[jj] = A[a.sink_off + (uint64_t) (t0 + j) * NH + g * 3u + (r - j * 3u)]; }
        else M[jj] = 0.0f;
        S[jj] = 2980.9579870417283f;
    }
    float* relb = (float*) (pc.PB + a.relbias_w);
    xa_stage_q(qbase, HD, nrows, tid);
    if (GT) xa_stage_r(rbase, NREL, nrows, tid);
    uint kstart = (window > 0 && pfirst + 1u > window) ? (pfirst + 1u - window) : 0u;
    kstart = kstart / AKP * AKP;
    for (uint kc = kstart; kc <= plast; kc += AKP) {
        const uint bidx = a.is_swa != 0 ? ((kc / KV_BLK) % a.pt_mod) : (kc / KV_BLK);
        const uint pid = pt[bidx];
        kv_t* kblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 0);
        kv_t* vblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 1);
        const int D0 = int(pfirst) - int(kc);
        const int dlo = max(D0 - (AKP - 1), 0);
        const bool bias = dlo < EXT;
        xa_stage_kv(kblk, AKP, tid);
        if (GT && bias) xa_stage_b<AKP>(relb, dlo, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_qk<AKP>(sgi);
        if (GT && bias) xa_gtable<AKP, 1>(sgi, lane, D0, dlo);
        GroupMemoryBarrierWithGroupSync();
        float ks[2], vs[2];
        [unroll] for (uint q = 0; q < 2; q++) {
#ifdef KV8
            ks[q] = kv_vscale(kblk + (lane + 16 * q) * HD); vs[q] = kv_vscale(vblk + (lane + 16 * q) * HD);
#else
            ks[q] = 1.0f; vs[q] = 1.0f;
#endif
        }
        [unroll] for (uint jj = 0; jj < 2; jj++) {
            const uint r = sgi + 16 * jj;
            const uint j = r / 3u;
            float* rr = rbase + min(r, nrows - 1u) * NREL;
            float sc[2];
            [unroll] for (uint q = 0; q < 2; q++) {
                const int col = int(lane + 16 * q);
                sc[q] = xa_ss[r * AKP + col] * ks[q];
                const int d0 = D0 + int(j) - col;
                if (bias && d0 >= 0 && d0 < EXT) sc[q] += GT ? xa_gbias<AKP>(r, col) : xa_relbias(rr, relb, d0);
                if (!(r < nrows && d0 >= 0 && (window == 0 || d0 < (int) window))) sc[q] = -INFINITY;
            }
            xa_softmax_row<AKP>(r, sc, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
        xa_stage_kv(vblk, AKP, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_pv<AKP>(sgi, o0, o1);
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint jj = 0; jj < 2; jj++) { if (lane == 0) xa_sr[sgi + 16 * jj] = 1.0f / S[jj]; }
    GroupMemoryBarrierWithGroupSync();
    half* out = (half*) (A + a.out_off);
    const uint mq = sgi / 4, nd0 = (sgi % 4) * 2;
    [unroll] for (uint i = 0; i < 8; i++) {
        const uint row = mq * 8 + i;
        if (row >= nrows) continue;
        const uint j = row / 3u, h = g * 3u + (row - j * 3u);
        [unroll] for (uint b = 0; b < 2; b++) {
            const uint64_t o = (uint64_t) (t0 + j) * (NH * HD) + h * HD + (nd0 + b) * 16 + lane;
            const float gt = float(((half*) (A + a.gate_off))[o]);
            out[o] = half((b == 0 ? o0[i] : o1[i]) * xa_sr[row] / (1.0f + exp(-gt)));
        }
    }
}

[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_spec_attn_gqa_h(uniform PC_spec_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_spec_attn_gqa_h_impl<true>(pc, gid, tid); }
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_spec_attn_gqa_h_dot(uniform PC_spec_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) { k_spec_attn_gqa_h_impl<false>(pc, gid, tid); }

// ============================================================ k_attn_prefix_h (shared-prefix FlashDecoding partials)
// TG = (32-row tile over B * 3 GQA rows, KV group): row gr = sequence gr / 3, head g * 3 + gr % 3, each at its own position.
// Writes per (sequence, head) the partial (M - sink, S / e^8, O / e^8) over the prefix keys [0, pre_n) for the suffix pass.
struct PC_prefix_attn { uint64_t _p0; uint8_t* PB; float* A; uint64_t _p3, _p4; PrefixAttnArgs* a; uint64_t _p6; uint* META; kv_t* PRE_KV; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_attn_prefix_h(uniform PC_prefix_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    float* A = pc.A;
    PrefixAttnArgs* a = pc.a;
    const uint lane = WaveGetLaneIndex(), sgi = tid / 16;
    const uint g = gid.y, row0 = gid.x * AQ, ntot = a.B * 3;
    const uint nq = min((uint) AQ, ntot - row0);
    if (tid < AQ) {
        if (tid < nq) {
            const uint gr = row0 + tid, b_idx = gr / 3, hh = gr % 3;
            xa_qpos[tid] = pc.META[a.seq_pos_off + b_idx];
            xa_qsink[tid] = A[a.sink_off + (uint64_t) b_idx * NH + g * 3 + hh];
        } else {
            xa_qpos[tid] = pc.META[a.seq_pos_off + (row0 / 3)];
            xa_qsink[tid] = 0.0f;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint min_qp = xa_qpos[0], max_qp = xa_qpos[0];
    for (uint j = 1; j < nq; j++) { min_qp = min(min_qp, xa_qpos[j]); max_qp = max(max_qp, xa_qpos[j]); }
    const bool same_pos = min_qp == max_qp;
    const bool small_spread = max_qp - min_qp <= 32u;
    half* qbase = (half*) (A + a.qp_off) + ((uint64_t) g * ntot + row0) * HD;
    float* rbase = A + a.rp_off + ((uint64_t) g * ntot + row0) * NREL;
    kv_t* kbase = pc.PRE_KV + (uint64_t) a.k_base + (uint64_t) g * a.pre_cap * HD;
    kv_t* vbase = pc.PRE_KV + (uint64_t) a.v_base + (uint64_t) g * a.pre_cap * HD;
    XC o0 = XC(0.0), o1 = XC(0.0);
    float M[2], S[2];
    [unroll] for (uint jj = 0; jj < 2; jj++) { M[jj] = xa_qsink[sgi + 16 * jj]; S[jj] = 2980.9579870417283f; }
    float* relb = (float*) (pc.PB + a.relbias_w);
    // the Q tile to registers (staged once through xa_kv; SLM stays under a third of the Xe core's) and R for the table
    XA q0, q1, q2, q3, q4, q5, q6, q7;
    for (uint i = tid; i < AQ * (HD / 8); i += TG) {
        const uint j = i / (HD / 8), c = i % (HD / 8);
        xa_kv[i] = j < nq ? *((uint4*) (qbase + (uint64_t) j * HD + c * 8)) : uint4(0);
    }
    xa_stage_r(rbase, NREL, nq, tid);
    GroupMemoryBarrierWithGroupSync();
    {
        const uint mq = sgi / 4;
#define XA_QLD(N) q##N = xa_load_tg(__getAddress(xa_kv[(mq * 8) * (HD / 8) + (N * 16) / 8]), HD / 8);
        XA_QLD(0) XA_QLD(1) XA_QLD(2) XA_QLD(3) XA_QLD(4) XA_QLD(5) XA_QLD(6) XA_QLD(7)
#undef XA_QLD
    }
    GroupMemoryBarrierWithGroupSync();
    uint kstart = 0;
    if (a.window > 0 && min_qp + 1u > a.window) {
        const uint vis_p0 = min_qp + 1u - a.window;
        kstart = (vis_p0 > a.pre_p0) ? ((vis_p0 - a.pre_p0) / AK * AK) : 0u;
    }
    for (uint kc = kstart; kc < a.pre_n; kc += AK) {
        kv_t* kc0 = kbase + (uint64_t) kc * HD;
        kv_t* vc0 = vbase + (uint64_t) kc * HD;
        const int kp0 = int(a.pre_p0 + kc);
        const int dlo = max(int(min_qp) - (kp0 + AK - 1), 0);
        const bool bias = dlo < EXT;
        const bool gt = bias && small_spread;      // the table covers every row's distances (else a dot per score)
        xa_stage_kv(kc0, AK, tid);
        if (gt) xa_stage_b<AK>(relb, dlo, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_qk_r(sgi, q0, q1, q2, q3, q4, q5, q6, q7);
        if (gt) xa_gtable<AK, 2>(sgi, lane, -kp0, dlo);
        GroupMemoryBarrierWithGroupSync();
        const bool full_chunk = kc + AK <= a.pre_n;
        const bool fast = same_pos && full_chunk && (a.window == 0 || int(min_qp) - kp0 < (int) a.window) && (!bias || int(min_qp) - kp0 < EXT);
        float ks[4], vs[4];
        [unroll] for (uint q = 0; q < 4; q++) {
#ifdef KV8
            ks[q] = kv_vscale(kc0 + (lane + 16 * q) * HD); vs[q] = kv_vscale(vc0 + (lane + 16 * q) * HD);
#else
            ks[q] = 1.0f; vs[q] = 1.0f;
#endif
        }
        [unroll] for (uint jj = 0; jj < 2; jj++) {
            const uint j = sgi + 16 * jj;
            float sc[4];
            [unroll] for (uint q = 0; q < 4; q++) {
                const int col = int(lane + 16 * q);
                sc[q] = xa_ss[j * AK + col] * ks[q];
                const int d = int(xa_qpos[j]) - (kp0 + col);
                const bool v = fast || (j < nq && kc + uint(col) < a.pre_n && d >= 0 && (a.window == 0 || d < (int) a.window));
                if (bias && v && d >= 0 && d < EXT) sc[q] += gt ? xa_gbias<AK>(j, col) : xa_relbias(rbase + min(j, nq - 1u) * NREL, relb, d);
                if (!v) sc[q] = -INFINITY;
            }
            xa_softmax_row<AK>(j, sc, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
        xa_stage_kv(vc0, AK, tid);
        GroupMemoryBarrierWithGroupSync();
        xa_pv<AK>(sgi, o0, o1);
        GroupMemoryBarrierWithGroupSync();
    }
    const float inv_e8 = 0.00033546262790251185f;
    [unroll] for (uint jj = 0; jj < 2; jj++) {
        const uint j = sgi + 16 * jj;
        if (lane == 0 && j < nq) {
            const uint gr = row0 + j, b_idx = gr / 3, H = g * 3 + gr % 3;
            float* dst = A + a.mlo_off + (uint64_t) (b_idx * NH + H) * (HD + 2);
            dst[0] = M[jj] - xa_qsink[j];
            dst[1] = S[jj] * inv_e8;
        }
    }
    const uint mq = sgi / 4, nd0 = (sgi % 4) * 2;
    [unroll] for (uint i = 0; i < 8; i++) {
        const uint row = mq * 8 + i;
        if (row >= nq) continue;
        const uint gr = row0 + row, b_idx = gr / 3, H = g * 3 + gr % 3;
        float* dst = A + a.mlo_off + (uint64_t) (b_idx * NH + H) * (HD + 2) + 2;
        dst[nd0 * 16 + lane] = o0[i] * inv_e8;
        dst[nd0 * 16 + 16 + lane] = o1[i] * inv_e8;
    }
}
