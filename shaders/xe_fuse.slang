// Vulkan-only fused / restructured versions of small memory-bound prefill kernels (prefill.metal k_moe_comb_h +
// k_postconv_b). On Xe the one-element-per-thread originals reach ~55 GB/s; these give each thread 4 channels and a run
// of tokens, keeping the causal conv window in registers (every input row read once).
#define INK_DECLS_ONLY
#include "gen/prefill.slang"
#undef INK_DECLS_ONLY

// ---- token-loop post-conv (+ residual), optionally fused with the MoE expert combine:
//   y[r] = comb ? sum_k yd[inv[r * TOPK + k]] (half rows of E, slots 0xFFFFFFFF skipped) : Y[r] (f32, row stride ldy)
//   out[r] = (has_res ? res[r] : 0) + (y[r] + w0 y[r-3] + w1 y[r-2] + w2 y[r-1] + w3 y[r]) / sqrt(5)
// (y[r < 0] from the conv state CS[cs_off + c * 3 + 3 + r]), the same arithmetic in the same order as k_moe_comb_h +
// k_postconv_b (bit-identical). comb: the combined rows r >= n - 3 also go to y_off (the conv-state update reads them).
// grid (E / 256, ceil(n / PT_TOK)), 64 threads x 4 channels.
#define PT_TOK 32
struct PostTokArgs { uint y_off, ldy, res_off, out_off, cs_off, convw_off, has_res, n, comb, yd_off, inv_off, pad; };
struct PC_post_tok { uint64_t _p0; uint8_t* PB; float* A; uint64_t _p3; float* CS; PostTokArgs* a; };
[shader("compute")]
[numthreads(TG, 1, 1)]
void k_post_tok(uniform PC_post_tok pc, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    PostTokArgs* a = pc.a;
    float* A = pc.A;
    const uint c = (gid.x * 64 + tid) * 4;
    const int r0 = int(gid.y * PT_TOK), r1 = min(r0 + PT_TOK, int(a.n));
    const float4 w0 = *((float4*) ((float*) (pc.PB + a.convw_off) + c * 4));   // w[c][0..3]
    const float4 w1 = *((float4*) ((float*) (pc.PB + a.convw_off) + c * 4 + 4));
    const float4 w2 = *((float4*) ((float*) (pc.PB + a.convw_off) + c * 4 + 8));
    const float4 w3 = *((float4*) ((float*) (pc.PB + a.convw_off) + c * 4 + 12));
    float* h = pc.CS + a.cs_off + c * 3;
    float4 x0 = 0, x1 = 0, x2 = 0;      // y[r-3], y[r-2], y[r-1]
    // 4 rows per step: their loads are independent, issue them together (one row at a time waits out the memory latency
    // on every row)
    for (int rb = r0 - 4; rb < r1; rb += 4) {
        float4 yv[4];
        [unroll] for (int u = 0; u < 4; u++) {
            const int r = rb + u;
            if (r < r0 - 3 || r >= r1) { yv[u] = 0; continue; }
            if (r < 0) {
                const int j = 3 + r;
                yv[u] = float4(h[j], h[3 + j], h[6 + j], h[9 + j]);
            } else if (a.comb != 0) {
                uint* inv = (uint*) (A + a.inv_off) + r * TOPK;
                half* yd = (half*) (A + a.yd_off);
                float4 y = 0;
                [unroll] for (int k = 0; k < TOPK; k++) {
                    const uint slot = inv[k];
                    if (slot != 0xFFFFFFFFu) y += float4(*((half4*) (yd + (uint64_t) slot * E + c)));
                }
                yv[u] = y;
                if (r >= r0 && r >= int(a.n) - 3) *((float4*) (A + a.y_off + r * a.ldy + c)) = y;
            } else {
                yv[u] = *((float4*) (A + a.y_off + r * a.ldy + c));
            }
        }
        [unroll] for (int u = 0; u < 4; u++) {
            const int r = rb + u;
            if (r < r0 - 3 || r >= r1) continue;
            const float4 y = yv[u];
            if (r >= r0) {
                // per channel: (x[3] + w[0] x[0] + w[1] x[1] + w[2] x[2] + w[3] x[3]) * 1/sqrt(5), as k_postconv_b
                float4 o;
                o.x = (y.x + w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * y.x) * 0.4472135954999579f;
                o.y = (y.y + w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * y.y) * 0.4472135954999579f;
                o.z = (y.z + w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * y.z) * 0.4472135954999579f;
                o.w = (y.w + w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * y.w) * 0.4472135954999579f;
                float4* out = (float4*) (A + a.out_off + r * E + c);
                *out = (a.has_res != 0 ? *((float4*) (A + a.res_off + r * E + c)) : float4(0)) + o;
            }
            x0 = x1; x1 = x2; x2 = y;
        }
    }
}
