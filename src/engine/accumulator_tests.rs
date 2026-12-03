//! Exercise a paired gate/forget epilogue on the actual device without model weights.
use super::{CtrlGfArgs, CtrlGfJob, E};
use crate::metal::{cmd_completed, Enc, Gpu, MTLBuffer, MTLCommandBuffer};

#[test]
#[cfg_attr(target_os = "macos", ignore = "requires a Metal 4 GPU")]
#[cfg_attr(not(target_os = "macos"), ignore = "requires a GPU or INK_BACKEND=emu")]
fn paired_controller_matches_cpu_on_ragged_tile() {
    // 19 tokens exercise both token rows in M4 registers, plus a partial second SIMD tile.
    const TOKENS: usize = 19;
    const CHANNELS: usize = 32;
    const RANK: usize = 64;
    // The stock geometry: the same source that the engine and the emulator build.
    let gpu = Gpu::new(&crate::klibs::main_src(128, 1152, false), &["k_ctrl_gf4"]);
    let params = gpu.buffer(2 * CHANNELS * RANK * 2);
    let act = gpu.buffer(TOKENS * (RANK / 2 + 3 * E) * 4);
    let u = TOKENS * RANK / 2;
    let m = u + TOKENS * E;
    let out = m + TOKENS * E;
    let gain = |row: usize, tok: usize| (row + tok + 1) as f32 / 64.0;
    let forget = |row: usize, tok: usize| (2 * row + tok + 1) as f32 / 128.0;
    unsafe {
        let weights = params.contents().as_ptr().cast::<u16>();
        let floats = act.contents().as_ptr().cast::<f32>();
        std::ptr::write_bytes(floats, 0, act.length() / 4);
        for row in 0..CHANNELS {
            for k in 0..RANK {
                *weights.add(row * RANK + k) = (gain(row, k).to_bits() >> 16) as u16;
                *weights.add((CHANNELS + row) * RANK + k) = (forget(row, k).to_bits() >> 16) as u16;
            }
        }
        for tok in 0..TOKENS {
            // One-hot FP16 input selects a different weight column at each token.
            *floats.cast::<u16>().add(tok * RANK + tok) = 0x3c00;
            for row in 0..CHANNELS {
                *floats.add(u + tok * E + row) = 0.25;
                *floats.add(m + tok * E + row) = 0.75;
            }
        }
    }
    let job = CtrlGfJob {
        forget_w: (CHANNELS * RANK * 2) as u32,
        u_off: u as u32,
        m_off: m as u32,
        raw_off: out as u32,
        ..Default::default()
    };
    let mut args = CtrlGfArgs {
        t: TOKENS as u32,
        njobs: 1,
        ..Default::default()
    };
    args.job[0] = job;
    let cb = gpu.cmd();
    let enc = Enc::new(&cb);
    enc.pso(&gpu.pso("k_ctrl_gf4"));
    enc.buf(&params, 0, 1);
    enc.buf(&act, 0, 2);
    enc.bytes(&args, 5);
    enc.dispatch((1, 1, 1), 128);
    enc.end();
    cb.commit();
    cb.waitUntilCompleted();
    assert!(cmd_completed(&cb));
    for tok in 0..TOKENS {
        for row in 0..CHANNELS {
            let expected = 0.25 * (1.0 - forget(row, tok).tanh()) + 0.75 * gain(row, tok).tanh();
            let got = unsafe {
                *act.contents()
                    .as_ptr()
                    .cast::<f32>()
                    .add(out + tok * E + row)
            };
            assert!(
                (got - expected).abs() < 1e-4,
                "token {tok} row {row}: {got} vs {expected}"
            );
        }
    }
}

#[test]
#[cfg_attr(target_os = "macos", ignore = "requires a Metal 4 GPU")]
#[cfg_attr(not(target_os = "macos"), ignore = "requires a GPU or INK_BACKEND=emu")]
fn attention_matches_cpu_across_two_key_tiles() {
    use super::{AttnBArgs, HD, NH, NREL};
    use crate::kv_share::f32_to_f16;

    // One head, 19 different queries starting at position 64. The higher logits
    // of the second tile force the kernel to rescale the first tile per row.
    const QUERIES: usize = 19;
    const CAP: usize = 128;
    // The stock geometry: the same source that the engine and the emulator build.
    let gpu = Gpu::new(&crate::klibs::main_src(128, 1152, false), &["k_attn_h"]);
    let params = gpu.buffer_with(&vec![0; 128 * NREL * 4]);
    let rp = QUERIES * NH * HD / 2;
    let sink = rp + QUERIES * NH * NREL;
    let gate = sink + QUERIES * NH;
    let out = gate + QUERIES * NH * HD;
    let act = gpu.buffer_with(&vec![0; (out + QUERIES * NH * HD / 2) * 4]);
    let kv = gpu.buffer_with(&vec![0; 2 * CAP * HD * 2]);
    let query = |row: usize| (row + 1) as f32 / 8.0;
    let value = |pos: usize, dim: usize| (1 + dim) as f32 / 128.0 + (pos / 64) as f32;
    unsafe {
        let keys = kv.contents().as_ptr().cast::<u16>();
        for pos in 0..CAP {
            *keys.add(pos * HD) = f32_to_f16((pos / 64) as f32);
            for dim in 0..HD {
                *keys.add((CAP + pos) * HD + dim) = f32_to_f16(value(pos, dim));
            }
        }
        for row in 0..QUERIES {
            *act.contents().as_ptr().cast::<u16>().add(row * NH * HD) = f32_to_f16(query(row));
        }
    }
    let args = AttnBArgs {
        t: QUERIES as u32,
        p0: 64,
        cap: CAP as u32,
        v_base: (CAP * HD) as u32,
        rp_off: rp as u32,
        sink_off: sink as u32,
        gate_off: gate as u32,
        out_off: out as u32,
        ..Default::default()
    };
    let cb = gpu.cmd();
    let enc = Enc::new(&cb);
    enc.pso(&gpu.pso("k_attn_h"));
    enc.buf(&params, 0, 1);
    enc.buf(&act, 0, 2);
    enc.buf(&kv, 0, 3);
    enc.bytes(&args, 5);
    enc.dispatch((1, 1, 1), 256);
    enc.end();
    cb.commit();
    cb.waitUntilCompleted();
    assert!(cmd_completed(&cb));
    for row in 0..QUERIES {
        let mass = (row + 1) as f32 * query(row).exp();
        for dim in 0..HD {
            // 64 old keys, row+1 new keys, one sink, and sigmoid(0) output gate.
            let expected =
                f32_to_f16(0.5 * (64.0 * value(0, dim) + mass * value(64, dim)) / (65.0 + mass));
            let got = unsafe {
                *act.contents()
                    .as_ptr()
                    .cast::<u16>()
                    .add(out * 2 + row * NH * HD + dim)
            };
            assert!(
                got.abs_diff(expected) <= 2,
                "query {row} dim {dim}: FP16 {got:#x} vs {expected:#x}"
            );
        }
    }
}
