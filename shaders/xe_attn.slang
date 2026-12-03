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
groupshared float xa_G[AQ * 96];
groupshared half xa_sp[AQ * 64];
groupshared float xa_sr[AQ];
#ifdef KV8
groupshared half xa_kv[64 * HD];
// a chunk of nk keys/values (rows of HD) at p as half (the stored integers)
void xa_stage_kv(kv_t* p, uint nk, uint tid) {
    for (uint i = tid; i < nk * HD / 4; i += TG) tgv_st4(__getAddress(xa_kv[0]), int(i), half4(*((int8_t4*) (p + i * 4))));
}
#endif

// S[j][c] = Q[j] . K[c] for j < AQ, c < AKC into xa_ss (row stride AKC). Q row j at q0 + j * qstride (rows >= nq: zero),
// K row c at k0 + c * HD (KV8: already staged in xa_kv). AKC 64: subgroup s -> query block s/4 x key block s%4;
// AKC 32: subgroups 0..7 -> (s/2, s%2).
[ForceInline]
void xa_qk<let AKC : int>(half* q0, uint qstride, uint nq, kv_t* k0, uint sgi, uint lane) {
    const uint nkb = AKC / 16;
    if (sgi >= 4 * nkb) return;
    const uint mq = sgi / nkb, nk = sgi % nkb;
    const uint qn = nq > mq * 8 ? nq - mq * 8 : 0u;
    XC s = XC(0.0);
    if (qn > 0) {
        [unroll] for (uint d = 0; d < HD; d += 16) {
            const XA qa = xe_x_block(q0 + (mq * 8) * qstride + d, qstride, qn, sgi, lane);
#ifdef KV8
            const XB kb = XB.Load<XCM>(__getAddress(xa_kv[(nk * 16) * HD + d]), HD);
#else
            const XB kb = xb_load_cm((half*) (k0 + (nk * 16) * HD + d), HD);
#endif
            s = xmma(qa, kb, s);
        }
    }
    s.Store<XRM>(__getAddress(xa_ss[(mq * 8) * AKC + nk * 16]), AKC);
}

// G[j][c] = R[j] . relb[dlo + c] for j < AQ, c < AGC (R row j at r0 + j * rstride; rows >= nq repeat row nq - 1)
[ForceInline]
void xa_g<let AGC : int>(float* r0, uint rstride, uint nq, float* relb, int dlo, uint tid) {
    const uint j = tid / 8;
    float r[NREL];
    float* rp = r0 + min(j, nq - 1) * rstride;
    [unroll] for (uint i = 0; i < NREL; i++) r[i] = rp[i];
    for (uint c = tid % 8; c < AGC; c += 8) {
        float* bp = relb + (uint) (dlo + int(c)) * NREL;
        float acc = 0.0f;
        [unroll] for (uint i = 0; i < NREL; i++) acc += r[i] * bp[i];
        xa_G[j * AGC + c] = acc;
    }
}

// o0/o1 = o0/o1 * xa_sr[row] + P.V with P = xa_sp (AQ x AKC, row stride AKC), V row c at v0 + c * HD (KV8: staged)
[ForceInline]
void xa_pv<let AKC : int>(kv_t* v0, uint sgi, inout XC o0, inout XC o1) {
    const uint mq = sgi / 4, nd0 = (sgi % 4) * 2;
    [unroll] for (uint i = 0; i < 8; i++) { const float r = xa_sr[mq * 8 + i]; o0[i] = o0[i] * r; o1[i] = o1[i] * r; }
    [unroll] for (uint kk = 0; kk < AKC; kk += 16) {
        const XA p = XA.Load<XRM>(__getAddress(xa_sp[(mq * 8) * AKC + kk]), AKC);
#ifdef KV8
        const XB vb0 = XB.Load<XRM>(__getAddress(xa_kv[kk * HD + nd0 * 16]), HD);
        const XB vb1 = XB.Load<XRM>(__getAddress(xa_kv[kk * HD + nd0 * 16 + 16]), HD);
#else
        const XB vb0 = xb_load_rm((half*) (v0 + kk * HD + nd0 * 16), HD);
        const XB vb1 = xb_load_rm((half*) (v0 + kk * HD + nd0 * 16 + 16), HD);
#endif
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
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_attn_h(uniform PC_attn_h pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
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
    const uint pfirst = a.p0 + t0, plast = a.p0 + t0 + nq - 1;
    uint kstart = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;
    kstart = kstart / AK * AK;
    for (uint kc = kstart; kc <= plast; kc += AK) {
        const uint idx = (uint) ((int) kc - a.kpos0);
        kv_t* kc0 = kbase + idx * HD;
        kv_t* vc0 = vbase + idx * HD;
#ifdef KV8
        xa_stage_kv(kc0, AK, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_qk<AK>(qbase, NH * HD, nq, kc0, sgi, lane);
        const int D0 = int(pfirst) - int(kc);            // dist(j, col) = D0 + j - col
        const int dlo = max(D0 - (AK - 1), 0);
        const bool bias = dlo < EXT;
        if (bias) xa_g<AG>(rbase, NH * NREL, nq, relb, dlo, tid);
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
            float s[4];
            [unroll] for (uint q = 0; q < 4; q++) {
                const int col = int(lane + 16 * q);
                s[q] = xa_ss[j * AK + col] * ks[q];
                const int d = D0 + int(j) - col;
                if (fast) {
                    if (bias) s[q] += xa_G[j * AG + (d - dlo)];
                } else {
                    if (bias && d < EXT) s[q] += xa_G[j * AG + clamp(d - dlo, 0, AG - 1)];
                    if (!(j < nq && d >= 0 && (a.window == 0 || d < (int) a.window))) s[q] = -INFINITY;
                }
            }
            xa_softmax_row<AK>(j, s, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef KV8
        xa_stage_kv(vc0, AK, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_pv<AK>(vc0, sgi, o0, o1);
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

// ====================================================================== k_packed_attn_h (batched prefill, paged K/V)
// TG = (query tile from META qtiles: seq, t0, first position, rows; head), 32-key steps = one K/V page each.
struct PC_packed_attn { uint64_t _p0; uint8_t* PB; float* A; kv_t* KV; uint64_t _p4; PackedAttnArgs* a; uint64_t _p6; uint* META; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_packed_attn_h(uniform PC_packed_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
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
    uint kstart = (window > 0 && pfirst + 1u > window) ? (pfirst + 1u - window) : 0u;
    kstart = kstart / AKP * AKP;
    for (uint kc = kstart; kc <= plast; kc += AKP) {
        const uint bidx = a.is_swa != 0 ? ((kc / KV_BLK) % a.pt_mod) : (kc / KV_BLK);
        const uint pid = pt[bidx];
        kv_t* kblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 0);
        kv_t* vblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 1);
#ifdef KV8
        xa_stage_kv(kblk, AKP, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_qk<AKP>(qbase, NH * HD, nq, kblk, sgi, lane);
        const int D0 = int(pfirst) - int(kc);
        const int dlo = max(D0 - (AKP - 1), 0);
        const bool bias = dlo < EXT;
        if (bias) xa_g<AGP>(rbase, NH * NREL, nq, relb, dlo, tid);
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
            float sc[2];
            [unroll] for (uint q = 0; q < 2; q++) {
                const int col = int(lane + 16 * q);
                sc[q] = xa_ss[j * AKP + col] * ks[q];
                const int d0 = D0 + int(j) - col;
                if (bias && d0 >= 0 && d0 < EXT) sc[q] += xa_G[j * AGP + clamp(d0 - dlo, 0, AGP - 1)];
                if (!(j < nq && d0 >= 0 && (window == 0 || d0 < (int) window))) sc[q] = -INFINITY;
            }
            xa_softmax_row<AKP>(j, sc, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef KV8
        xa_stage_kv(vblk, AKP, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_pv<AKP>(vblk, sgi, o0, o1);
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

// ================================================================ k_spec_attn_gqa_h (batched speculative verify)
// TG = (sequence, KV group): the 3 heads of the group x W draft tokens packed into one tile of 3W <= 32 rows
// (row r = token r / 3, head g * 3 + r % 3), 32-key paged steps. grid (B, NKV).
struct PC_spec_attn { uint64_t _p0; uint8_t* PB; float* A; kv_t* KV; uint64_t _p4; SpecAttnGqaArgs* a; uint64_t _p6; uint* META; };
[shader("compute")]
[WaveSize(16)]
[numthreads(TG, 1, 1)]
void k_spec_attn_gqa_h(uniform PC_spec_attn pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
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
    uint kstart = (window > 0 && pfirst + 1u > window) ? (pfirst + 1u - window) : 0u;
    kstart = kstart / AKP * AKP;
    for (uint kc = kstart; kc <= plast; kc += AKP) {
        const uint bidx = a.is_swa != 0 ? ((kc / KV_BLK) % a.pt_mod) : (kc / KV_BLK);
        const uint pid = pt[bidx];
        kv_t* kblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 0);
        kv_t* vblk = pc.KV + paged_kv_base(pid, a.pool_cap, a.slot_idx, g, 1);
#ifdef KV8
        xa_stage_kv(kblk, AKP, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_qk<AKP>(qbase, HD, nrows, kblk, sgi, lane);
        const int D0 = int(pfirst) - int(kc);
        const int dlo = max(D0 - (AKP - 1), 0);
        const bool bias = dlo < EXT;
        if (bias) xa_g<AGP>(rbase, NREL, nrows, relb, dlo, tid);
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
            float sc[2];
            [unroll] for (uint q = 0; q < 2; q++) {
                const int col = int(lane + 16 * q);
                sc[q] = xa_ss[r * AKP + col] * ks[q];
                const int d0 = D0 + int(j) - col;
                if (bias && d0 >= 0 && d0 < EXT) sc[q] += xa_G[r * AGP + clamp(d0 - dlo, 0, AGP - 1)];
                if (!(r < nrows && d0 >= 0 && (window == 0 || d0 < (int) window))) sc[q] = -INFINITY;
            }
            xa_softmax_row<AKP>(r, sc, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef KV8
        xa_stage_kv(vblk, AKP, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_pv<AKP>(vblk, sgi, o0, o1);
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

// ============================================================ k_attn_prefix_h (shared-prefix FlashDecoding partials)
// TG = (32-row tile over B * 3 GQA rows, KV group): row gr = sequence gr / 3, head g * 3 + gr % 3, each at its own position.
// Writes per (sequence, head) the partial (M - sink, S / e^8, O / e^8) over the prefix keys [0, pre_n) for the suffix pass.
struct PC_prefix_attn { uint64_t _p0; uint8_t* PB; float* A; uint64_t _p3, _p4; PrefixAttnArgs* a; uint64_t _p6; uint* META; kv_t* PRE_KV; };
groupshared uint xa_qpos[AQ];
groupshared float xa_qsink[AQ];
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
    uint kstart = 0;
    if (a.window > 0 && min_qp + 1u > a.window) {
        const uint vis_p0 = min_qp + 1u - a.window;
        kstart = (vis_p0 > a.pre_p0) ? ((vis_p0 - a.pre_p0) / AK * AK) : 0u;
    }
    for (uint kc = kstart; kc < a.pre_n; kc += AK) {
        kv_t* kc0 = kbase + (uint64_t) kc * HD;
        kv_t* vc0 = vbase + (uint64_t) kc * HD;
#ifdef KV8
        xa_stage_kv(kc0, AK, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_qk<AK>(qbase, HD, nq, kc0, sgi, lane);
        const int kp0 = int(a.pre_p0 + kc);
        const int dlo = max(int(min_qp) - (kp0 + AK - 1), 0);
        const bool bias = dlo < EXT;
        if (bias && small_spread) xa_g<AG>(rbase, NREL, nq, relb, dlo, tid);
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
                if (fast) {
                    if (bias) sc[q] += xa_G[j * AG + (int(min_qp) - kp0 - dlo - col)];
                } else {
                    const bool v = j < nq && kc + uint(col) < a.pre_n && d >= 0 && (a.window == 0 || d < (int) a.window);
                    if (bias && v && d < EXT) {
                        if (small_spread) sc[q] += xa_G[j * AG + clamp(d - dlo, 0, AG - 1)];
                        else {
                            float* rp = rbase + min(j, nq - 1u) * NREL;
                            float* bp = relb + d * NREL;
                            float acc = 0.0f;
                            [unroll] for (uint i = 0; i < NREL; i++) acc += rp[i] * bp[i];
                            sc[q] += acc;
                        }
                    }
                    if (!v) sc[q] = -INFINITY;
                }
            }
            xa_softmax_row<AK>(j, sc, vs, lane, M[jj], S[jj]);
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef KV8
        xa_stage_kv(vc0, AK, tid);
        GroupMemoryBarrierWithGroupSync();
#endif
        xa_pv<AK>(vc0, sgi, o0, o1);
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
