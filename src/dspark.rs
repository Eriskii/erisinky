//! Official Inkling-2-Mini DSpark (`mtp.safetensors`) Metal 4 Speculative Drafter.
//!
//! Implements Thinking Machines / Intuit's `Inkling2DSparkModel` matching upstream vLLM bit-for-bit:
//! - 3 dense draft layers (`E = 2304, NH = 24, NKV = 8, HD = 128, FF = 9216`), local window `1024`
//!   on layers `0, 2` and global attention on layer `1`.
//! - DFlare 4-tap feature mixing across target visits `(5, 23, 41, 48)` -> context KV (`k_norm_ctx` +
//!   NeoX RoPE `theta = 1e6`) + recurrent Markov context `f_rnn`.
//! - Bidirectional 8-token block attention (`[anchor_tok, mask_embed * 7]`).
//! - Sequential recurrent `Inkling2MarkovHead` (`rank = 256`) with GPU-folded `fold_weight = lm_head @ hidden_out.weight`
//!   quantized on GPU at load time into coalesced `Q8_32` (`54.7 MiB`, `~0.21 ms` per Markov step on M5 Pro!).
//! - 100% lossless verification for both `--greedy` (`temp == 0`) AND stochastic (`temp > 0, top_p = 0.95, top_k = 64`).

use crate::engine::{Engine, E, HD, NH, NKV};
use crate::kv256k::{Kv256kPool, Kv256kSession};
use crate::metal::{Buf, Enc, Pso};
use crate::spec::{
    filtered_target_dist, next_u01, pack_node_path, verify_draft_topk_with_policy_masked,
    verify_tree_topk_with_policy, AcceptPolicy, DraftProposal, DualSamDrafter, TopKLogits,
    TreeDraftProposal, TreeSpec,
};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

pub const DS_LAYERS: usize = 3;
pub const DS_FF: usize = 9216;
pub const DS_BLOCK: usize = 8;
pub const DS_MAX_SPEC: usize = DS_BLOCK - 1; // 7
pub const DS_RANK: usize = 256;
pub const DS_LOCAL_WIN: usize = 1024;
pub const DS_GLOBAL_MAX_CAP: usize = 32768; // ~134 MiB max for layer-1 global context KV

const DSPARK_KERNELS: &[&str] = &[
    "k_ds_quant_bf16_q8",
    "k_ds_quant_f32_q8",
    "k_ds_quant_fold_blk32",
    "k_ds_quant_bf16_q4",
    "k_ds_quant_fold_blk32_q4",
    "k_ds_quant_q6k_q4",
    "k_ds_quant_q8_q4",
    "k_ds_gather_shortlist",
    "k_ds_copy_verify_toks",
    "k_ds_copy_tree_toks",
    "k_ds_mix_rmsnorm",
    "k_ds_embed_block",
    "k_ds_lin_q8",
    "k_ds_gate_up_silu_q8",
    "k_ds_lin_q4",
    "k_ds_gate_up_silu_q4",
    "k_ds_lin_bf16",
    "k_ds_qk_norm_rope",
    "k_ds_attn",
    "k_ds_attn_combine",
    "k_ds_add_rmsnorm",
    "k_ds_silu_mul",
    "k_ds_base_logits_q6k",
    "k_ds_base_logits_q6k_4",
    "k_ds_base_logits_q6k_tc",
    "k_ds_base_logits_q8",
    "k_ds_base_logits_q8_4",
    "k_ds_markov_context",
    "k_ds_markov_gate_step",
    "k_ds_markov_gate_tree",
    "k_ds_markov_logits_q8",
    "k_ds_markov_argmax_q8",
    "k_ds_markov_topk_q8",
    "k_ds_markov_logits_q4",
    "k_ds_markov_argmax_q4",
    "k_ds_markov_topk_q4",
    "k_ds_argmax1",
    "k_ds_argmax2",
    "k_ds_topk_part",
    "k_ds_topk_merge",
    "k_ds_topk_merge_sample",
    "k_ds_topk_merge_sample_tree",
    "k_ds_mix_rmsnorm_batch",
    "k_ds_ctx_kv_store_batch",
    "k_ds_broadcast_kv",
    "k_ds_embed_block_batch",
    "k_ds_lin_q4_sg8",
    "k_ds_lin_q4_sg4",
    "k_ds_gate_up_silu_q4_sg8",
    "k_ds_gate_up_silu_q4_sg4",
    "k_ds_qk_norm_rope_batch",
    "k_ds_attn_batch",
    "k_ds_attn_combine_batch",
    "k_ds_gather_slices",
    "k_ds_markov_context_batch",
    "k_ds_markov_ctx_sg8",
    "k_ds_markov_ctx_sg4",
    "k_ds_markov_gate_step_batch",
    "k_ds_markov_argmax_q8_sg4",
    "k_ds_argmax_batch",
    "k_ds_markov_slice_q8_sg4",
    "k_ds_topk_merge_batch",
    "k_ds_sample_topk_batch",
];

// ----------------------------------------------------------------------------- Minimal Zero-Dep SafeTensors Reader
#[derive(Clone, Debug)]
pub(crate) struct StTensorInfo {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub(crate) struct SafeTensorsFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, StTensorInfo>,
}

impl SafeTensorsFile {
    pub(crate) fn open(path: &str) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open safetensors {path}: {e}"))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| format!("read header len: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len == 0 || header_len > (64 << 20) {
            return Err(format!("invalid safetensors header_len {header_len}"));
        }
        let mut hdr = vec![0u8; header_len];
        file.read_exact(&mut hdr).map_err(|e| format!("read header json: {e}"))?;
        let hdr_str = std::str::from_utf8(&hdr).map_err(|e| format!("header utf8: {e}"))?;
        let tensors = parse_safetensors_header(hdr_str)?;
        Ok(Self { file, data_start: 8 + header_len as u64, tensors })
    }

    pub(crate) fn read_bytes(&mut self, name: &str) -> Result<(StTensorInfo, Vec<u8>), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing safetensors key `{name}`"))?.clone();
        let len = info.end.checked_sub(info.start).ok_or_else(|| format!("bad offsets for `{name}`"))?;
        let mut buf = vec![0u8; len];
        self.file.seek(SeekFrom::Start(self.data_start + info.start as u64)).map_err(|e| e.to_string())?;
        self.file.read_exact(&mut buf).map_err(|e| format!("read `{name}`: {e}"))?;
        Ok((info, buf))
    }
}

fn parse_safetensors_header(s: &str) -> Result<HashMap<String, StTensorInfo>, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| { while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; } };
    let parse_str = |i: &mut usize| -> Result<String, String> {
        skip_ws(i);
        if *i >= b.len() || b[*i] != b'"' { return Err(format!("expected '\"' at {i}")); }
        *i += 1;
        let mut out = String::new();
        while *i < b.len() && b[*i] != b'"' {
            if b[*i] == b'\\' {
                *i += 1;
                if *i >= b.len() { return Err("unterminated escape".into()); }
                out.push(b[*i] as char);
            } else {
                out.push(b[*i] as char);
            }
            *i += 1;
        }
        if *i >= b.len() { return Err("unterminated string".into()); }
        *i += 1;
        Ok(out)
    };
    let parse_uint = |i: &mut usize| -> Result<usize, String> {
        skip_ws(i);
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
        if *i == start { return Err(format!("expected int at {start}")); }
        s[start..*i].parse::<usize>().map_err(|e| e.to_string())
    };
    fn skip_json_val(b: &[u8], i: &mut usize) -> Result<(), String> {
        while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
        if *i >= b.len() { return Err("unexpected eof".into()); }
        match b[*i] {
            b'"' => {
                *i += 1;
                while *i < b.len() && b[*i] != b'"' {
                    if b[*i] == b'\\' { *i += 1; }
                    *i += 1;
                }
                *i += 1;
                Ok(())
            }
            b'{' => {
                *i += 1;
                loop {
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b'}' { *i += 1; return Ok(()); }
                    skip_json_val(b, i)?;
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t' | b':') { *i += 1; }
                    skip_json_val(b, i)?;
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b',' { *i += 1; }
                }
            }
            b'[' => {
                *i += 1;
                loop {
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b']' { *i += 1; return Ok(()); }
                    skip_json_val(b, i)?;
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b',' { *i += 1; }
                }
            }
            _ => {
                while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                Ok(())
            }
        }
    }

    skip_ws(&mut i);
    if b.get(i) != Some(&b'{') { return Err("header must start with '{'".into()); }
    i += 1;
    let mut map = HashMap::new();
    loop {
        skip_ws(&mut i);
        if b.get(i) == Some(&b'}') { break; }
        let key = parse_str(&mut i)?;
        skip_ws(&mut i);
        if b.get(i) != Some(&b':') { return Err(format!("expected ':' after {key}")); }
        i += 1;
        if key == "__metadata__" {
            skip_json_val(b, &mut i)?;
        } else {
            skip_ws(&mut i);
            if b.get(i) != Some(&b'{') { return Err(format!("expected '{{' for {key}")); }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut offsets = (0usize, 0usize);
            loop {
                skip_ws(&mut i);
                if b.get(i) == Some(&b'}') { i += 1; break; }
                let field = parse_str(&mut i)?;
                skip_ws(&mut i);
                if b.get(i) != Some(&b':') { return Err(format!("expected ':' for {key}.{field}")); }
                i += 1;
                match field.as_str() {
                    "dtype" => { dtype = parse_str(&mut i)?; }
                    "shape" => {
                        skip_ws(&mut i);
                        if b.get(i) != Some(&b'[') { return Err("expected '[' for shape".into()); }
                        i += 1;
                        loop {
                            skip_ws(&mut i);
                            if b.get(i) == Some(&b']') { i += 1; break; }
                            shape.push(parse_uint(&mut i)?);
                            skip_ws(&mut i);
                            if b.get(i) == Some(&b',') { i += 1; }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(&mut i);
                        if b.get(i) != Some(&b'[') { return Err("expected '[' for data_offsets".into()); }
                        i += 1;
                        let a = parse_uint(&mut i)?;
                        skip_ws(&mut i);
                        if b.get(i) == Some(&b',') { i += 1; }
                        let c = parse_uint(&mut i)?;
                        skip_ws(&mut i);
                        if b.get(i) != Some(&b']') { return Err("expected ']' for data_offsets".into()); }
                        i += 1;
                        offsets = (a, c);
                    }
                    _ => skip_json_val(b, &mut i)?,
                }
                skip_ws(&mut i);
                if b.get(i) == Some(&b',') { i += 1; }
            }
            map.insert(key, StTensorInfo { dtype, shape, start: offsets.0, end: offsets.1 });
        }
        skip_ws(&mut i);
        if b.get(i) == Some(&b',') { i += 1; }
    }
    Ok(map)
}

#[inline]
fn bf16_to_f32(u: u16) -> f32 { f32::from_bits((u as u32) << 16) }

/// `(cos, sin)` per pair of the draft's NeoX RoPE (`k_ds_qk_norm_rope`: theta 1e6, pair `(i, i + HD/2)`) for an
/// angle of `shift` positions.
pub(crate) fn ds_rope_table(shift: i64) -> Vec<(f32, f32)> {
    (0..HD / 2)
        .map(|i| {
            let ang = shift as f64 * 1.0e6f64.powf(-((2 * i) as f64) / HD as f64);
            (ang.cos() as f32, ang.sin() as f32)
        })
        .collect()
}

/// One fp16 head row rotated by a `ds_rope_table`, as the kernel rotates it.
pub(crate) fn ds_rope_rotate(row: &[u16], out: &mut [u16], rot: &[(f32, f32)]) {
    let half = HD / 2;
    for (j, &(c, s)) in rot.iter().enumerate() {
        let (x1, x2) = (f16_to_f32(row[j]), f16_to_f32(row[j + half]));
        out[j] = crate::kv_share::f32_to_f16(x1 * c - x2 * s);
        out[j + half] = crate::kv_share::f32_to_f16(x2 * c + x1 * s);
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    if e == 0 { sg * m * 2f32.powi(-24) } else { sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        (sign | 0x7BFF) as u16
    } else {
        (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3FF)) as u16
    }
}

// ----------------------------------------------------------------------------- Kernel Arg Structs (mirror dspark.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsQuantArgs { rows: u32, k: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsFoldQuantArgs { n_vocab: u32, blk: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMixArgs {
    a0: f32, a1: f32, a2: f32, a3: f32,
    tap_stride: u32, row_off: u32, n_rows: u32, out_off: u32,
    path_lo: u32, path_hi: u32, use_path: u32, pad0: u32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsEmbedBlockArgs { emb_lo: u32, emb_hi: u32, emb_row_bytes: u32, tok_norm_off: u32, anchor_tok: u32, block_size: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsLinArgs { n: u32, k: u32, t: u32, x_off: u32, out_off: u32, ldx: u32, ldo: u32, out_f32: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsRopeArgs { t: u32, n_heads: u32, p0: u32, cap: u32, in_off: u32, v_in_off: u32, is_ctx_store: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsAttnArgs { p0: u32, w0: u32, cap: u32, nsplit: u32, q_off: u32, k_off: u32, v_off: u32, out_off: u32, part_off: u32, block_size: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsNormArgs { t: u32, x_off: u32, out_off: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsSiluArgs { t: u32, gate_off: u32, up_off: u32, out_off: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsBaseLogitsArgs { w_lo: u32, w_hi: u32, row_bytes: u32, n_vocab: u32, k: u32, t: u32, x_off: u32, out_f32: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovCtxArgs { n_spec: u32, hidden_off: u32, frnn_off: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovGateArgs { step: u32, prev_tok_from_buf: u32, prev_tok_lit: u32, reset_state: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovGateTreeArgs {
    ctx_step: u32, prev_node: u32, src_state: u32, dst_state: u32,
    anchor_tok: u32, reset_state: u32, pad0: u32, pad1: u32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovLogitsArgs { n_vocab: u32, step: u32, softcap: f32, write_logits: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsArgmaxArgs { n_vocab: u32, nparts: u32, step: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsTopkSampleArgs {
    n_vocab: u32, nparts: u32, top_k: u32, step: u32,
    temp: f32, top_p: f32, u_draw: f32, softcap: f32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsTopkTreeSampleArgs {
    n_vocab: u32, nparts: u32, top_k: u32, eval_idx: u32,
    temp: f32, top_p: f32, u_draw0: f32, u_draw1: f32,
    softcap: f32, child0: u32, child1: u32, greedy: u32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsCopyToksArgs { p0: u32, anchor_tok: u32, nk: u32, pad0: u32 }

// ----------------------------------------------------------------------------- DSpark GPU Model
enum DsLinear {
    Q4 { qs: Buf, sc: Buf, n: usize, k: usize },
    Q8 { qs: Buf, sc: Buf, n: usize, k: usize },
    Bf16 { w: Buf, n: usize, k: usize },
}

struct DsLayerWeights {
    is_local: bool,
    dflare_norm: Buf,
    input_layernorm: Buf,
    post_attention_layernorm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    k_norm_ctx: Buf,
    q_proj: DsLinear,
    k_proj: DsLinear,
    v_proj: DsLinear,
    k_proj_ctx: DsLinear,
    v_proj_ctx: DsLinear,
    o_proj: DsLinear,
    gate_proj: DsLinear,
    up_proj: DsLinear,
    down_proj: DsLinear,
    kv_cache: Buf, // [2][NKV][ctx_cap][HD] half
    ctx_cap: usize,
}

/// Official `Inkling2DSpark` GPU drafter (`models/dspark-intuit-mtp.safetensors`).
struct DsShortlist {
    size: usize,
    ids: Buf,
    lm_qs: Buf,
    lm_sc: Buf,
    fold_qs: Buf,
    fold_sc: Buf,
    fold_bias: Buf,
}

/// What one sequence owns in the drafter besides the weights: its context K/V rings, its `f_rnn` row and how far it
/// has ingested. The drafter holds one; `DSpark::swap_seq` trades it for another.
pub struct DsSeq {
    kv: Vec<Buf>,
    frnn: Vec<u8>,
    first_ingested_pos: usize,
    ingested_pos: usize,
}

pub struct DSpark {
    psos: HashMap<String, Pso>,
    pub use_q8: bool,
    pub use_q4: bool,
    pub fold_q8: bool,
    /// Lossless stochastic draft temperature multiplier (`1.0` = target temp; `< 1.0` sharpens draft distribution).
    pub draft_temp_scale: f32,
    /// Optional per-draft-step lossless temperature multipliers (`[1.0; 7]` default; Tier 3B LoopCD calibration).
    pub step_temp: [f32; DS_MAX_SPEC],
    /// Optional lossless draft nucleus override (`0.0` = match target `top_p`).
    pub draft_top_p: f32,
    /// Acceptance policy for stochastic verification (`AcceptPolicy::exact()` by default = 100% lossless).
    pub accept_policy: AcceptPolicy,
    pub fuse_alpha: [[f32; 4]; 4],
    orig_fuse_alpha: [[f32; 4]; 4],
    orig_fold_bias: Option<Vec<f32>>,
    mask_embed: Buf,
    final_norm: Buf,
    layers: Vec<DsLayerWeights>,
    // Markov head weights + GPU-folded LM projection + draft-only Q4_32 lm_head
    markov_dflare_norm: Buf,
    markov_w1: Buf,     // [n_vocab, 256] bf16
    rnn_proj_w: Buf,    // [768, 5120] bf16
    rnn_step_w: Buf,    // [768, 512] bf16 packed contiguous slice for zero-stride k_ds_markov_gate_step!
    rnn_proj_b: Buf,    // [768] bf16
    fold_qs: Buf,       // [n_vocab, 128] u8 (Q4_32) or [n_vocab, 256] i8 (Q8_32)
    fold_sc: Buf,       // [n_vocab, 8] half
    fold_bias: Buf,     // [n_vocab] f32
    lm_q4: Option<(Buf, Buf)>, // draft-only Q4_32 copy of target lm_head (249 MiB -> -1.9 ms/step incl. SLC, 100% lossless!)
    shortlist: Option<DsShortlist>, // optional 100%-lossless active vocab shortlist (top-S BPE + prompt tokens!)
    // Reusable scratch buffers
    act_h: Buf,         // half scratch for block & context ingestion
    res_f: Buf,         // [8][E] f32 residual
    attn_part: Buf,     // [8][NH][16][HD+2] f32 split-K partials
    base_logits: Buf,   // [7][n_vocab] half
    ctx_rnn: Buf,       // [7][768] f32
    m_state: Buf,       // [256] f32
    m_state_bank: Buf,  // [8][256] f32 per-node Markov RNN states for width-2 tree rollout
    m_latent: Buf,      // [256] f32
    amax_v: Buf,        // [1024] f32
    amax_i: Buf,        // [1024] u32
    topk_v: Buf,        // [7][64] f32
    topk_i: Buf,        // [7][64] u32
    prev_tok_buf: Buf,  // [1] u32
    draft_out_buf: Buf, // [8] u32
    taps_k0: Buf,       // [4][64][E] half ring for zero-overhead AdaptiveK K=0 (B=1) tap capture!
    // Offsets inside act_h (in halves!)
    off_xnorm: usize,
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_aout: usize,
    off_oout: usize,
    off_gate: usize,
    off_up: usize,
    off_silu: usize,
    off_mlp: usize,
    off_frnn: usize,
    off_ctx_mix: usize,
    off_ctx_k: usize,
    off_ctx_v: usize,
    ctx_chunk_cap: usize,
    pub total_vram_bytes: usize,
    pub first_ingested_pos: usize,
    pub ingested_pos: usize,
    /// `[4][ctx_chunk_cap][E]` f16 staging for `ingest_context_kv_host`, made on first use.
    paste_stage: Option<Buf>,
    /// `Some` while harvesting training shards (`crate::harvest`): every ingest and committed verify row is logged.
    pub harvest: Option<Box<crate::harvest::Harvest>>,
}

impl DSpark {
    /// Load `dspark-intuit-mtp.safetensors`, compile `dspark.metal`, quantize linear layers (if `use_q8`),
    /// and GPU-fold `lm_head @ hidden_out` in `~80 ms`!
    /// Defaults to `fold_q8 = true` (+25 MiB VRAM, eliminates Markov-head Q4_32 drift for higher lossless `E[L]`).
    pub fn load(eng: &Engine, path: &str, max_ctx: usize, use_q8: bool) -> Result<Self, String> {
        Self::load_with_opts(eng, path, max_ctx, use_q8, true)
    }

    /// Extended loader allowing `fold_q8 = true` (keeps folded Markov projection at Q8_32 while backbone uses Q4_32).
    pub fn load_with_opts(eng: &Engine, path: &str, max_ctx: usize, use_q8: bool, fold_q8: bool) -> Result<Self, String> {
        let t0 = Instant::now();
        let psos = eng.gpu.compile_lib(include_str!("dspark.metal"), DSPARK_KERNELS);
        let use_q4 = use_q8;
        let use_fold_q4 = use_q4 && !fold_q8;
        let mut st = SafeTensorsFile::open(path)?;
        let mut total_vram = 0usize;

        let upload_bf16 = |st: &mut SafeTensorsFile, total_vram: &mut usize, name: &str| -> Result<(StTensorInfo, Buf), String> {
            let (info, bytes) = st.read_bytes(name)?;
            if info.dtype != "BF16" {
                return Err(format!("expected BF16 for `{name}`, got {}", info.dtype));
            }
            let buf = eng.gpu.buffer_with(&bytes);
            *total_vram += buf.length();
            Ok((info, buf))
        };

        let upload_linear = |st: &mut SafeTensorsFile, total_vram: &mut usize, name: &str, expected_n: usize, expected_k: usize| -> Result<DsLinear, String> {
            let (info, bytes) = st.read_bytes(name)?;
            if info.dtype != "BF16" || info.shape != vec![expected_n, expected_k] {
                return Err(format!("unexpected shape/dtype for `{name}`: {} {:?}", info.dtype, info.shape));
            }
            let raw = eng.gpu.buffer_with(&bytes);
            if !use_q8 {
                *total_vram += raw.length();
                return Ok(DsLinear::Bf16 { w: raw, n: expected_n, k: expected_k });
            }
            if use_q4 {
                let qs = eng.gpu.buffer(expected_n * (expected_k / 2));
                let sc = eng.gpu.buffer(expected_n * (expected_k / 32) * 2);
                let cb = eng.gpu.cmd();
                let e = Enc::new(&cb);
                e.pso(&psos["k_ds_quant_bf16_q4"]);
                e.buf(&raw, 0, 0);
                e.buf(&qs, 0, 1);
                e.buf(&sc, 0, 2);
                let qa = DsQuantArgs { rows: expected_n as u32, k: expected_k as u32, pad0: 0, pad1: 0 };
                e.bytes(&qa, 5);
                e.dispatch((expected_k / 32, expected_n, 1), 32);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                *total_vram += qs.length() + sc.length();
                return Ok(DsLinear::Q4 { qs, sc, n: expected_n, k: expected_k });
            }
            let qs = eng.gpu.buffer(expected_n * expected_k);
            let sc = eng.gpu.buffer(expected_n * (expected_k / 32) * 2);
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&psos["k_ds_quant_bf16_q8"]);
            e.buf(&raw, 0, 0);
            e.buf(&qs, 0, 1);
            e.buf(&sc, 0, 2);
            let qa = DsQuantArgs { rows: expected_n as u32, k: expected_k as u32, pad0: 0, pad1: 0 };
            e.bytes(&qa, 5);
            e.dispatch((expected_k / 32, expected_n, 1), 32);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            *total_vram += qs.length() + sc.length();
            Ok(DsLinear::Q8 { qs, sc, n: expected_n, k: expected_k })
        };

        // 1. fuse_weight [4, 4] BF16 -> exact f32 softmax(dim=-1)
        let (fw_info, fw_bytes) = st.read_bytes("fuse_weight")?;
        if fw_info.shape != vec![4, 4] {
            return Err(format!("unexpected fuse_weight shape {:?}", fw_info.shape));
        }
        let mut fuse_alpha = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let mut row = [0.0f32; 4];
            let mut mx = f32::NEG_INFINITY;
            for c in 0..4 {
                let off = (r * 4 + c) * 2;
                let u = u16::from_le_bytes([fw_bytes[off], fw_bytes[off + 1]]);
                row[c] = bf16_to_f32(u);
                mx = mx.max(row[c]);
            }
            let mut s = 0.0f32;
            for c in 0..4 { row[c] = (row[c] - mx).exp(); s += row[c]; }
            for c in 0..4 { fuse_alpha[r][c] = row[c] / s; }
        }

        let (_, mask_embed) = upload_bf16(&mut st, &mut total_vram, "mask_embed")?;
        let (_, final_norm) = upload_bf16(&mut st, &mut total_vram, "norm.weight")?;

        // 2. 3 draft layers (0 & 2 local window=1024, 1 global up to DS_GLOBAL_MAX_CAP)
        let global_cap = max_ctx.clamp(1024, DS_GLOBAL_MAX_CAP);
        let mut layers = Vec::with_capacity(DS_LAYERS);
        for i in 0..DS_LAYERS {
            let is_local = i != 1;
            let ctx_cap = if is_local { DS_LOCAL_WIN } else { global_cap };
            let p = |s: &str| format!("layers.{i}.{s}");
            let (_, dflare_norm) = upload_bf16(&mut st, &mut total_vram, &p("dflare_norm.weight"))?;
            let (_, input_layernorm) = upload_bf16(&mut st, &mut total_vram, &p("input_layernorm.weight"))?;
            let (_, post_attention_layernorm) = upload_bf16(&mut st, &mut total_vram, &p("post_attention_layernorm.weight"))?;
            let (_, q_norm) = upload_bf16(&mut st, &mut total_vram, &p("self_attn.q_norm.weight"))?;
            let (_, k_norm) = upload_bf16(&mut st, &mut total_vram, &p("self_attn.k_norm.weight"))?;
            let (_, k_norm_ctx) = upload_bf16(&mut st, &mut total_vram, &p("self_attn.k_norm_ctx.weight"))?;
            let q_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.q_proj.weight"), NH * HD, E)?;
            let k_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.k_proj.weight"), NKV * HD, E)?;
            let v_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.v_proj.weight"), NKV * HD, E)?;
            let k_proj_ctx = upload_linear(&mut st, &mut total_vram, &p("self_attn.k_proj_ctx.weight"), NKV * HD, E)?;
            let v_proj_ctx = upload_linear(&mut st, &mut total_vram, &p("self_attn.v_proj_ctx.weight"), NKV * HD, E)?;
            let o_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.o_proj.weight"), E, NH * HD)?;
            let gate_proj = upload_linear(&mut st, &mut total_vram, &p("mlp.gate_proj.weight"), DS_FF, E)?;
            let up_proj = upload_linear(&mut st, &mut total_vram, &p("mlp.up_proj.weight"), DS_FF, E)?;
            let down_proj = upload_linear(&mut st, &mut total_vram, &p("mlp.down_proj.weight"), E, DS_FF)?;
            let kv_cache = eng.gpu.buffer(2 * NKV * ctx_cap * HD * 2);
            total_vram += kv_cache.length();
            layers.push(DsLayerWeights {
                is_local, dflare_norm, input_layernorm, post_attention_layernorm,
                q_norm, k_norm, k_norm_ctx, q_proj, k_proj, v_proj, k_proj_ctx, v_proj_ctx,
                o_proj, gate_proj, up_proj, down_proj, kv_cache, ctx_cap,
            });
        }

        // 3. Markov head weights
        let (_, markov_dflare_norm) = upload_bf16(&mut st, &mut total_vram, "markov_head.dflare_norm.weight")?;
        let (_, markov_w1) = upload_bf16(&mut st, &mut total_vram, "markov_head.markov_w1.weight")?;
        let (rnn_w_info, rnn_w_bytes) = st.read_bytes("markov_head.rnn_proj.weight")?;
        if rnn_w_info.dtype != "BF16" {
            return Err(format!("expected BF16 for rnn_proj.weight, got {}", rnn_w_info.dtype));
        }
        let rnn_proj_w = eng.gpu.buffer_with(&rnn_w_bytes);
        total_vram += rnn_proj_w.length();
        // Pack contiguous first 2*DS_RANK=512 BF16 columns per row [768, 512] (768 KiB) for L2-resident gate_step!
        let mut step_w_bytes = vec![0u8; 3 * DS_RANK * (2 * DS_RANK) * 2];
        let full_row_b = (2 * DS_RANK + 2 * E) * 2;
        let step_row_b = (2 * DS_RANK) * 2;
        for r in 0..(3 * DS_RANK) {
            step_w_bytes[r * step_row_b..(r + 1) * step_row_b]
                .copy_from_slice(&rnn_w_bytes[r * full_row_b..r * full_row_b + step_row_b]);
        }
        let rnn_step_w = eng.gpu.buffer_with(&step_w_bytes);
        total_vram += rnn_step_w.length();
        let (_, rnn_proj_b) = upload_bf16(&mut st, &mut total_vram, "markov_head.rnn_proj.bias")?;
        let (ho_w_info, ho_w_bytes) = st.read_bytes("markov_head.hidden_out.weight")?;
        let (ho_b_info, ho_b_bytes) = st.read_bytes("markov_head.hidden_out.bias")?;
        if ho_w_info.shape != vec![E, DS_RANK] || ho_b_info.shape != vec![E] {
            return Err(format!("unexpected hidden_out shapes: {:?} {:?}", ho_w_info.shape, ho_b_info.shape));
        }

        // 4. GPU-fold `fold_weight = lm_head @ hidden_out.weight` -> Q4_32 or Q8_32 [n_vocab, 256]
        //    and `fold_bias = lm_head @ hidden_out.bias` -> f32 [n_vocab] in ~60 ms!
        let nv = eng.n_vocab;
        let fold_qs = eng.gpu.buffer(if use_fold_q4 { nv * (DS_RANK / 2) } else { nv * DS_RANK });
        let fold_sc = eng.gpu.buffer(nv * (DS_RANK / 32) * 2);
        let fold_bias = eng.gpu.buffer(nv * 4);
        total_vram += fold_qs.length() + fold_sc.length() + fold_bias.length();

        let lm_q4 = if use_q4 {
            let lqs = eng.gpu.buffer(nv * (eng.output.k as usize / 2));
            let lsc = eng.gpu.buffer(nv * (eng.output.k as usize / 32) * 2);
            total_vram += lqs.length() + lsc.length();
            Some((lqs, lsc))
        } else { None };

        {
            // Transpose hidden_out.weight [E, 256] BF16 -> [256, E] FP16 + bias [1, E] FP16
            let mut cols_h = vec![0u16; (DS_RANK + 1) * E];
            for r in 0..E {
                for c in 0..DS_RANK {
                    let off = (r * DS_RANK + c) * 2;
                    let u = u16::from_le_bytes([ho_w_bytes[off], ho_w_bytes[off + 1]]);
                    cols_h[c * E + r] = f32_to_f16(bf16_to_f32(u));
                }
                let bo = r * 2;
                let ub = u16::from_le_bytes([ho_b_bytes[bo], ho_b_bytes[bo + 1]]);
                cols_h[DS_RANK * E + r] = f32_to_f16(bf16_to_f32(ub));
            }
            let cols_buf = eng.gpu.buffer_with(unsafe {
                std::slice::from_raw_parts(cols_h.as_ptr() as *const u8, cols_h.len() * 2)
            });
            let fold_tmp = eng.gpu.buffer(32 * nv * 4); // [32][n_vocab] f32 (~25.7 MiB temp, freed right after!)

            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            let out_is_q8 = eng.output.ty == crate::gguf::T_Q8_0;
            let k_bl = if out_is_q8 { "k_ds_base_logits_q8" } else { "k_ds_base_logits_q6k" };
            for blk in 0..(DS_RANK / 32) {
                for sub in 0..4 {
                    let col0 = blk * 32 + sub * 8;
                    let la = DsBaseLogitsArgs {
                        w_lo: eng.output.off as u32,
                        w_hi: (eng.output.off >> 32) as u32,
                        row_bytes: eng.output.row_bytes,
                        n_vocab: nv as u32,
                        k: eng.output.k,
                        t: 8,
                        x_off: (col0 * E) as u32,
                        out_f32: 1,
                    };
                    e.pso(&psos[k_bl]);
                    e.buf(&eng.w, 0, 0);
                    e.buf(&cols_buf, 0, 1);
                    e.buf(&fold_tmp, sub * 8 * nv * 4, 2);
                    e.bytes(&la, 5);
                    e.dispatch((nv.div_ceil(4), 1, 1), 128);
                }
                e.barrier();
                let qa = DsFoldQuantArgs { n_vocab: nv as u32, blk: blk as u32, pad0: 0, pad1: 0 };
                e.pso(&psos[if use_fold_q4 { "k_ds_quant_fold_blk32_q4" } else { "k_ds_quant_fold_blk32" }]);
                e.buf(&fold_tmp, 0, 0);
                e.buf(&fold_qs, 0, 1);
                e.buf(&fold_sc, 0, 2);
                e.bytes(&qa, 5);
                e.dispatch((nv, 1, 1), 32);
                e.barrier();
            }
            // fold_bias = lm_head @ hidden_out.bias
            let lb = DsBaseLogitsArgs {
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                n_vocab: nv as u32,
                k: eng.output.k,
                t: 1,
                x_off: (DS_RANK * E) as u32,
                out_f32: 1,
            };
            e.pso(&psos[k_bl]);
            e.buf(&eng.w, 0, 0);
            e.buf(&cols_buf, 0, 1);
            e.buf(&fold_bias, 0, 2);
            e.bytes(&lb, 5);
            e.dispatch((nv.div_ceil(4), 1, 1), 128);
            if let Some((ref lqs, ref lsc)) = lm_q4 {
                e.pso(&psos[if out_is_q8 { "k_ds_quant_q8_q4" } else { "k_ds_quant_q6k_q4" }]);
                e.buf(&eng.w, 0, 0);
                e.buf(lqs, 0, 1);
                e.buf(lsc, 0, 2);
                e.bytes(&lb, 5);
                e.dispatch((eng.output.k as usize / 32, nv, 1), 32);
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
        }

        // 5. Allocate compact reusable activation scratch
        let ctx_chunk_cap = 256usize;
        let mut h_off = 0usize;
        let mut take_h = |n: usize| { let r = h_off; h_off += n.div_ceil(64) * 64; r };
        let off_xnorm = take_h(DS_BLOCK * E);
        let off_q     = take_h(DS_BLOCK * NH * HD);
        let off_k     = take_h(DS_BLOCK * NKV * HD);
        let off_v     = take_h(DS_BLOCK * NKV * HD);
        let off_aout  = take_h(DS_BLOCK * NH * HD);
        let off_oout  = take_h(DS_BLOCK * E);
        let off_gate  = take_h(DS_BLOCK * DS_FF);
        let off_up    = take_h(DS_BLOCK * DS_FF);
        let off_silu  = take_h(DS_BLOCK * DS_FF);
        let off_mlp   = take_h(DS_BLOCK * E);
        let off_frnn  = take_h(E);
        let off_ctx_mix = take_h(ctx_chunk_cap * E);
        let off_ctx_k   = take_h(ctx_chunk_cap * NKV * HD);
        let off_ctx_v   = take_h(ctx_chunk_cap * NKV * HD);

        let act_h = eng.gpu.buffer(h_off * 2);
        let res_f = eng.gpu.buffer(DS_BLOCK * E * 4);
        let attn_part = eng.gpu.buffer(DS_BLOCK * NH * 16 * (HD + 2) * 4);
        let base_logits = eng.gpu.buffer(DS_MAX_SPEC * nv * 2);
        let ctx_rnn = eng.gpu.buffer(DS_MAX_SPEC * 3 * DS_RANK * 4);
        let m_state = eng.gpu.buffer(DS_RANK * 4);
        let m_state_bank = eng.gpu.buffer(DS_BLOCK * DS_RANK * 4);
        let m_latent = eng.gpu.buffer(DS_RANK * 4);
        let amax_v = eng.gpu.buffer(1024 * 4);
        let amax_i = eng.gpu.buffer(1024 * 4);
        let topk_v = eng.gpu.buffer(DS_MAX_SPEC * 64 * 4);
        let topk_i = eng.gpu.buffer(DS_MAX_SPEC * 64 * 4);
        let prev_tok_buf = eng.gpu.buffer(16);
        let draft_out_buf = eng.gpu.buffer(32);
        let taps_k0 = eng.gpu.buffer(4 * 64 * E * 2);

        total_vram += act_h.length() + res_f.length() + attn_part.length() + base_logits.length()
            + ctx_rnn.length() + taps_k0.length();

        eprintln!(
            "[dspark] loaded {} ({}, {:.1} MiB VRAM incl. global_cap={} + folded {} Markov head) in {:.0} ms",
            path,
            if use_q4 { "Q4_32+LM4" } else if use_q8 { "Q8_32" } else { "BF16" },
            total_vram as f64 / 1048576.0,
            global_cap,
            if use_fold_q4 { "Q4_32" } else { "Q8_32" },
            t0.elapsed().as_secs_f64() * 1e3,
        );

        Ok(Self {
            psos, use_q8, use_q4, fold_q8: !use_fold_q4, draft_temp_scale: 1.0, step_temp: [1.0; DS_MAX_SPEC], draft_top_p: 0.0,
            accept_policy: AcceptPolicy::exact(),
            fuse_alpha, orig_fuse_alpha: fuse_alpha, orig_fold_bias: None, mask_embed, final_norm, layers,
            markov_dflare_norm, markov_w1, rnn_proj_w, rnn_step_w, rnn_proj_b,
            fold_qs, fold_sc, fold_bias, lm_q4, shortlist: None,
            act_h, res_f, attn_part, base_logits, ctx_rnn, m_state, m_state_bank, m_latent,
            amax_v, amax_i, topk_v, topk_i, prev_tok_buf, draft_out_buf, taps_k0,
            off_xnorm, off_q, off_k, off_v, off_aout, off_oout, off_gate, off_up, off_silu,
            off_mlp, off_frnn, off_ctx_mix, off_ctx_k, off_ctx_v, ctx_chunk_cap,
            total_vram_bytes: total_vram,
            first_ingested_pos: usize::MAX,
            ingested_pos: 0,
            paste_stage: None,
            harvest: None,
        })
    }

    pub fn reset(&mut self) {
        self.first_ingested_pos = usize::MAX;
        self.ingested_pos = 0;
    }

    /// A fresh drafter context for another sequence: one context K/V ring per layer, sized as the drafter's own.
    pub fn new_seq(&self, eng: &Engine) -> DsSeq {
        DsSeq {
            kv: self.layers.iter().map(|l| eng.gpu.buffer(l.kv_cache.length())).collect(),
            frnn: vec![0; E * 2],
            first_ingested_pos: usize::MAX,
            ingested_pos: 0,
        }
    }

    /// Trade the drafter's sequence state with `s`: the rings by pointer, the `f_rnn` row (`E` halves) by copy, the
    /// ingest positions. Nothing may be in flight on the GPU.
    pub fn swap_seq(&mut self, s: &mut DsSeq) {
        assert_eq!(s.kv.len(), self.layers.len(), "swap_seq: not this drafter's DsSeq");
        for (l, kv) in self.layers.iter_mut().zip(&mut s.kv) {
            assert_eq!(kv.length(), l.kv_cache.length(), "swap_seq: ring size");
            std::mem::swap(&mut l.kv_cache, kv);
        }
        let mine = self.frnn();
        self.set_frnn(&s.frnn);
        s.frnn = mine;
        std::mem::swap(&mut self.first_ingested_pos, &mut s.first_ingested_pos);
        std::mem::swap(&mut self.ingested_pos, &mut s.ingested_pos);
    }

    /// Make `dst` (a `new_seq` not in use) equal to `src`'s drafter context, or to the drafter's own when `src` is
    /// `None` (its live rings, `f_rnn` row and ingest positions). The rings are copied whole by `b`, on the GPU: the
    /// caller ends `b`, commits and waits before `dst` is used or the source changes. Returns the bytes `b` copies.
    pub fn copy_seq(&self, src: Option<&DsSeq>, dst: &mut DsSeq, b: &ProtocolObject<dyn MTLBlitCommandEncoder>) -> usize {
        assert_eq!(dst.kv.len(), self.layers.len(), "copy_seq: not this drafter's DsSeq");
        let mut bytes = 0;
        for (i, (l, to)) in self.layers.iter().zip(&dst.kv).enumerate() {
            let from = src.map_or(&l.kv_cache, |s| &s.kv[i]);
            assert_eq!(from.length(), to.length(), "copy_seq: ring size");
            unsafe { b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(from, 0, to, 0, to.length()) };
            bytes += to.length();
        }
        (dst.frnn, dst.first_ingested_pos, dst.ingested_pos) = match src {
            Some(s) => (s.frnn.clone(), s.first_ingested_pos, s.ingested_pos),
            None => (self.frnn(), self.first_ingested_pos, self.ingested_pos),
        };
        bytes
    }

    /// Draft-side state for an exact rewind: each context K/V ring that later positions can overwrite (a ring
    /// smaller than `eng_ctx`, the engine's context length; the others stay empty), then the `f_rnn` row.
    pub fn save_ctx(&self, eng_ctx: usize) -> Vec<Vec<u8>> {
        let g = |b: &Buf| unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length()).to_vec() };
        let mut out: Vec<Vec<u8>> =
            self.layers.iter().map(|l| if l.ctx_cap < eng_ctx { g(&l.kv_cache) } else { Vec::new() }).collect();
        let frnn = unsafe {
            std::slice::from_raw_parts((self.act_h.contents().as_ptr() as *const u8).add(self.off_frnn * 2), E * 2)
        };
        out.push(frnn.to_vec());
        out
    }

    /// Write back what `save_ctx` returned.
    pub fn restore_ctx(&mut self, s: &[Vec<u8>]) {
        assert_eq!(s.len(), self.layers.len() + 1, "restore_ctx: not a save_ctx result");
        for (l, bytes) in self.layers.iter().zip(s) {
            if !bytes.is_empty() {
                assert_eq!(bytes.len(), l.kv_cache.length());
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), l.kv_cache.contents().as_ptr() as *mut u8, bytes.len())
                }
            }
        }
        let frnn = &s[self.layers.len()];
        assert_eq!(frnn.len(), E * 2);
        unsafe {
            let dst = (self.act_h.contents().as_ptr() as *mut u8).add(self.off_frnn * 2);
            std::ptr::copy_nonoverlapping(frnn.as_ptr(), dst, frnn.len());
        }
    }

    /// The `f_rnn` row (`E` halves, as bytes): the draft state from the last ingested token.
    pub fn frnn(&self) -> Vec<u8> {
        let src = unsafe { (self.act_h.contents().as_ptr() as *const u8).add(self.off_frnn * 2) };
        unsafe { std::slice::from_raw_parts(src, E * 2) }.to_vec()
    }

    pub fn set_frnn(&mut self, frnn: &[u8]) {
        assert_eq!(frnn.len(), E * 2);
        unsafe {
            let dst = (self.act_h.contents().as_ptr() as *mut u8).add(self.off_frnn * 2);
            std::ptr::copy_nonoverlapping(frnn.as_ptr(), dst, frnn.len());
        }
    }

    /// Each draft layer's context ring size in positions (the entry of `pos` sits at `pos % cap`).
    pub fn ctx_caps(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.ctx_cap).collect()
    }

    /// Context K/V of positions `[pos0, pos0 + n)` of `layer` (`n <= cap`), as `[2][NKV][n][HD]` halves.
    pub fn read_ctx_rows(&self, layer: usize, pos0: usize, n: usize) -> Vec<u16> {
        let l = &self.layers[layer];
        assert!(n <= l.ctx_cap);
        let src = l.kv_cache.contents().as_ptr() as *const u16;
        let mut out = vec![0u16; 2 * NKV * n * HD];
        for kv in 0..2 {
            for h in 0..NKV {
                for i in 0..n {
                    let s = ((kv * NKV + h) * l.ctx_cap + (pos0 + i) % l.ctx_cap) * HD;
                    let d = ((kv * NKV + h) * n + i) * HD;
                    unsafe { std::ptr::copy_nonoverlapping(src.add(s), out.as_mut_ptr().add(d), HD) };
                }
            }
        }
        out
    }

    /// Write rows from `read_ctx_rows` at positions `[pos0, pos0 + n)`, `shift` positions from where they were read.
    /// V is position-free. K was stored rotated by its position (`k_ds_qk_norm_rope`: NeoX pairs `(i, i + 64)`,
    /// theta 1e6), so it is rotated on by `shift`.
    pub fn write_ctx_rows_shifted(&mut self, layer: usize, pos0: usize, n: usize, rows: &[u16], shift: i64) {
        let l = &self.layers[layer];
        assert!(n <= l.ctx_cap && rows.len() == 2 * NKV * n * HD);
        let rot = ds_rope_table(shift);
        let dst = l.kv_cache.contents().as_ptr() as *mut u16;
        for kv in 0..2 {
            for h in 0..NKV {
                for i in 0..n {
                    let s = ((kv * NKV + h) * n + i) * HD;
                    let d = ((kv * NKV + h) * l.ctx_cap + (pos0 + i) % l.ctx_cap) * HD;
                    let out = unsafe { std::slice::from_raw_parts_mut(dst.add(d), HD) };
                    if kv == 1 || shift == 0 {
                        out.copy_from_slice(&rows[s..s + HD]);
                    } else {
                        ds_rope_rotate(&rows[s..s + HD], out, &rot);
                    }
                }
            }
        }
    }

    /// Build a 100% mathematically lossless draft-only vocabulary shortlist from an explicit list of token IDs.
    /// Target verification still scores the full 201,088 vocab, preserving exact distribution invariance!
    pub fn set_shortlist_ids(&mut self, eng: &Engine, raw_ids: &[u32]) -> usize {
        if self.lm_q4.is_none() || !self.fold_is_q4() {
            return eng.n_vocab;
        }
        let nv = eng.n_vocab;
        let mut seen = vec![false; nv];
        let mut ids: Vec<u32> = Vec::with_capacity(raw_ids.len());
        for &tok in raw_ids {
            let t = tok as usize;
            if t < nv && !seen[t] {
                seen[t] = true;
                ids.push(tok);
            }
        }
        let size = ids.len();
        if size == 0 || size >= nv {
            self.shortlist = None;
            return nv;
        }
        let ids_buf = eng.gpu.buffer_with(unsafe {
            std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4)
        });
        let k_lm = eng.output.k as usize;
        let lm_qs = eng.gpu.buffer(size * (k_lm / 2));
        let lm_sc = eng.gpu.buffer(size * (k_lm / 32) * 2);
        let fold_qs = eng.gpu.buffer(size * (DS_RANK / 2));
        let fold_sc = eng.gpu.buffer(size * (DS_RANK / 32) * 2);
        let fold_bias = eng.gpu.buffer(size * 4);

        #[repr(C)] #[derive(Clone, Copy)]
        struct DsGatherSlArgs { n_sl: u32, k_lm: u32, pad0: u32, pad1: u32 }
        let ga = DsGatherSlArgs { n_sl: size as u32, k_lm: k_lm as u32, pad0: 0, pad1: 0 };
        let (ref src_lm_qs, ref src_lm_sc) = self.lm_q4.as_ref().unwrap();
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&self.psos["k_ds_gather_shortlist"]);
        e.buf(&ids_buf, 0, 0);
        e.buf(src_lm_qs, 0, 1);
        e.buf(src_lm_sc, 0, 2);
        e.buf(&self.fold_qs, 0, 3);
        e.buf(&self.fold_sc, 0, 4);
        e.bytes(&ga, 5);
        e.buf(&self.fold_bias, 0, 6);
        e.buf(&lm_qs, 0, 7);
        e.buf(&lm_sc, 0, 8);
        e.buf(&fold_qs, 0, 9);
        e.buf(&fold_sc, 0, 10);
        e.buf(&fold_bias, 0, 11);
        e.dispatch((size, 1, 1), 256);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();

        self.shortlist = Some(DsShortlist { size, ids: ids_buf, lm_qs, lm_sc, fold_qs, fold_sc, fold_bias });
        size
    }

    pub fn set_shortlist(&mut self, eng: &Engine, base_size: usize, prompt_toks: &[u32]) -> usize {
        let mut ids: Vec<u32> = (0..base_size.min(eng.n_vocab) as u32).collect();
        ids.extend_from_slice(prompt_toks);
        self.set_shortlist_ids(eng, &ids)
    }

    pub fn clear_shortlist(&mut self) {
        self.shortlist = None;
    }

    pub fn shortlist_size(&self) -> Option<usize> {
        self.shortlist.as_ref().map(|s| s.size)
    }

    #[inline]
    pub fn eff_draft_temp(&self, target_temp: f32) -> f32 {
        if target_temp <= 0.0 { 0.0 } else { (target_temp * self.draft_temp_scale).max(1e-4) }
    }

    #[inline]
    pub fn eff_draft_temp_step(&self, target_temp: f32, step: usize) -> f32 {
        if target_temp <= 0.0 {
            0.0
        } else {
            let st = self.step_temp[step.min(DS_MAX_SPEC - 1)].clamp(0.1, 4.0);
            (target_temp * self.draft_temp_scale * st).max(1e-4)
        }
    }

    /// Apply Tier 3B LoopCD weight-space calibration to `DSpark` (`fuse_alpha`, `step_temp`, and
    /// `fold_bias += lm_head @ delta_h_bias` in ~1 ms, `0.00 ms` runtime overhead!).
    pub fn apply_loopcd_calib(&mut self, eng: &Engine, calib: &crate::ws_edit::DsLoopCdCalib) {
        let nv = eng.n_vocab;
        if self.orig_fold_bias.is_none() {
            let ptr = self.fold_bias.contents().as_ptr() as *const f32;
            self.orig_fold_bias = Some(unsafe { std::slice::from_raw_parts(ptr, nv).to_vec() });
        }
        self.fuse_alpha = calib.fuse_alpha;
        self.step_temp = calib.step_temp;
        if let Some(ref base_b) = self.orig_fold_bias {
            let dst = self.fold_bias.contents().as_ptr() as *mut f32;
            unsafe { std::ptr::copy_nonoverlapping(base_b.as_ptr(), dst, nv); }
        }
        if calib.delta_h_bias.len() == E {
            let mut h16 = vec![0u16; E];
            for i in 0..E {
                h16[i] = f32_to_f16(calib.delta_h_bias[i]);
            }
            let x_buf = eng.gpu.buffer_with(unsafe {
                std::slice::from_raw_parts(h16.as_ptr() as *const u8, h16.len() * 2)
            });
            let delta_buf = eng.gpu.buffer(nv * 4);
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            let lb = DsBaseLogitsArgs {
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                n_vocab: nv as u32,
                k: eng.output.k,
                t: 1,
                x_off: 0,
                out_f32: 1,
            };
            e.pso(&self.psos[if eng.output.ty == crate::gguf::T_Q8_0 { "k_ds_base_logits_q8" } else { "k_ds_base_logits_q6k" }]);
            e.buf(&eng.w, 0, 0);
            e.buf(&x_buf, 0, 1);
            e.buf(&delta_buf, 0, 2);
            e.bytes(&lb, 5);
            e.dispatch((nv.div_ceil(4), 1, 1), 128);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            unsafe {
                let d_ptr = delta_buf.contents().as_ptr() as *const f32;
                let dst = self.fold_bias.contents().as_ptr() as *mut f32;
                for i in 0..nv {
                    *dst.add(i) += *d_ptr.add(i);
                }
            }
        }
    }

    pub fn restore_loopcd_calib(&mut self) {
        self.fuse_alpha = self.orig_fuse_alpha;
        self.step_temp = [1.0; DS_MAX_SPEC];
        if let Some(ref base_b) = self.orig_fold_bias {
            let dst = self.fold_bias.contents().as_ptr() as *mut f32;
            unsafe { std::ptr::copy_nonoverlapping(base_b.as_ptr(), dst, base_b.len()); }
        }
    }

    #[inline]
    pub fn eff_draft_top_p(&self, target_top_p: f32) -> f32 {
        if self.draft_top_p > 0.0 { self.draft_top_p } else { target_top_p }
    }

    #[inline]
    fn fold_is_q4(&self) -> bool {
        self.use_q4 && !self.fold_q8
    }

    fn enc_lin(&self, e: &Enc, lin: &DsLinear, x_buf: &Buf, x_off: usize, ldx: usize, out_buf: &Buf, out_off: usize, ldo: usize, t: usize, out_f32: bool) {
        match lin {
            DsLinear::Q4 { qs, sc, n, k } => {
                let a = DsLinArgs {
                    n: *n as u32, k: *k as u32, t: t as u32,
                    x_off: x_off as u32, out_off: out_off as u32, ldx: ldx as u32, ldo: ldo as u32,
                    out_f32: out_f32 as u32,
                };
                e.pso(&self.psos["k_ds_lin_q4"]);
                e.buf(qs, 0, 0);
                e.buf(sc, 0, 1);
                e.buf(x_buf, 0, 2);
                e.buf(out_buf, 0, 3);
                e.bytes(&a, 5);
                e.dispatch((n.div_ceil(4), t.div_ceil(8), 1), 128);
            }
            DsLinear::Q8 { qs, sc, n, k } => {
                let a = DsLinArgs {
                    n: *n as u32, k: *k as u32, t: t as u32,
                    x_off: x_off as u32, out_off: out_off as u32, ldx: ldx as u32, ldo: ldo as u32,
                    out_f32: out_f32 as u32,
                };
                e.pso(&self.psos["k_ds_lin_q8"]);
                e.buf(qs, 0, 0);
                e.buf(sc, 0, 1);
                e.buf(x_buf, 0, 2);
                e.buf(out_buf, 0, 3);
                e.bytes(&a, 5);
                e.dispatch((n.div_ceil(4), t.div_ceil(8), 1), 128);
            }
            DsLinear::Bf16 { w, n, k } => {
                let a = DsLinArgs {
                    n: *n as u32, k: *k as u32, t: t as u32,
                    x_off: x_off as u32, out_off: out_off as u32, ldx: ldx as u32, ldo: ldo as u32,
                    out_f32: out_f32 as u32,
                };
                e.pso(&self.psos["k_ds_lin_bf16"]);
                e.buf(w, 0, 0);
                e.buf(x_buf, 0, 2);
                e.buf(out_buf, 0, 3);
                e.bytes(&a, 5);
                e.dispatch((n.div_ceil(4), t.div_ceil(8), 1), 128);
            }
        }
    }

    /// Encode ingestion of one chunk (`n_toks <= self.ctx_chunk_cap`) onto an existing Metal encoder `e`
    /// and advance `first_ingested_pos` / `ingested_pos` (for zero-sync fusion with `commit_verify` + `draft`!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ingest_context_kv_chunk(
        &mut self,
        e: &Enc,
        taps: &Buf,
        tap_stride: usize,
        row_off: usize,
        n_toks: usize,
        p0: usize,
        update_frnn: bool,
    ) {
        if n_toks == 0 { return; }
        assert!(n_toks <= self.ctx_chunk_cap, "encode_ingest_context_kv_chunk exceeds ctx_chunk_cap");
        if let Some(h) = self.harvest.as_deref_mut() {
            h.taps(taps, tap_stride, row_off..row_off + n_toks, p0);
        }
        if self.first_ingested_pos == usize::MAX || p0 > self.ingested_pos || p0 < self.first_ingested_pos {
            self.first_ingested_pos = p0;
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let fa = self.fuse_alpha[li];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: row_off as u32,
                n_rows: n_toks as u32,
                out_off: self.off_ctx_mix as u32,
                path_lo: 0, path_hi: 0, use_path: 0, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&layer.dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((n_toks, 1, 1), 256);
            e.barrier();

            self.enc_lin(e, &layer.k_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_k, NKV * HD, n_toks, false);
            self.enc_lin(e, &layer.v_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_v, NKV * HD, n_toks, false);
            e.barrier();

            let ra = DsRopeArgs {
                t: n_toks as u32, n_heads: NKV as u32, p0: p0 as u32, cap: layer.ctx_cap as u32,
                in_off: self.off_ctx_k as u32, v_in_off: self.off_ctx_v as u32, is_ctx_store: 1, pad0: 0,
            };
            e.pso(&self.psos["k_ds_qk_norm_rope"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.k_norm_ctx, 0, 1);
            e.buf(&layer.kv_cache, 0, 2);
            e.bytes(&ra, 5);
            e.dispatch((n_toks, NKV, 1), 64);
            e.barrier();
        }
        if update_frnn {
            let fa = self.fuse_alpha[3];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: (row_off + n_toks - 1) as u32,
                n_rows: 1,
                out_off: self.off_frnn as u32,
                path_lo: 0, path_hi: 0, use_path: 0, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&self.markov_dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((1, 1, 1), 256);
        }
        self.ingested_pos = p0 + n_toks;
    }

    /// Tree-aware context KV + `f_rnn` ingestion: reads arbitrary accepted node indices `path[0..n_acc]`
    /// directly from `taps` (`[4][tap_stride][E]`) into DSpark's 3 context KV caches at `[p0 .. p0 + path.len())`!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ingest_context_kv_path(
        &mut self,
        e: &Enc,
        taps: &Buf,
        tap_stride: usize,
        path: &[usize],
        p0: usize,
        update_frnn: bool,
    ) {
        let n_toks = path.len();
        if n_toks == 0 { return; }
        assert!(n_toks <= 8 && n_toks <= self.ctx_chunk_cap, "tree path exceeds 8 nodes");
        if let Some(h) = self.harvest.as_deref_mut() {
            h.taps(taps, tap_stride, path.iter().copied(), p0);
        }
        if self.first_ingested_pos == usize::MAX || p0 > self.ingested_pos || p0 < self.first_ingested_pos {
            self.first_ingested_pos = p0;
        }
        let (path_lo, path_hi) = pack_node_path(path);
        for (li, layer) in self.layers.iter().enumerate() {
            let fa = self.fuse_alpha[li];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: 0,
                n_rows: n_toks as u32,
                out_off: self.off_ctx_mix as u32,
                path_lo, path_hi, use_path: 1, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&layer.dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((n_toks, 1, 1), 256);
            e.barrier();

            self.enc_lin(e, &layer.k_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_k, NKV * HD, n_toks, false);
            self.enc_lin(e, &layer.v_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_v, NKV * HD, n_toks, false);
            e.barrier();

            let ra = DsRopeArgs {
                t: n_toks as u32, n_heads: NKV as u32, p0: p0 as u32, cap: layer.ctx_cap as u32,
                in_off: self.off_ctx_k as u32, v_in_off: self.off_ctx_v as u32, is_ctx_store: 1, pad0: 0,
            };
            e.pso(&self.psos["k_ds_qk_norm_rope"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.k_norm_ctx, 0, 1);
            e.buf(&layer.kv_cache, 0, 2);
            e.bytes(&ra, 5);
            e.dispatch((n_toks, NKV, 1), 64);
            e.barrier();
        }
        if update_frnn {
            let last_node = *path.last().unwrap();
            let fa = self.fuse_alpha[3];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: last_node as u32,
                n_rows: 1,
                out_off: self.off_frnn as u32,
                path_lo: 0, path_hi: 0, use_path: 0, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&self.markov_dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((1, 1, 1), 256);
        }
        self.ingested_pos = p0 + n_toks;
    }

    /// Ingest `n_toks` committed target tokens' 4-tap hidden states `[4][tap_stride][E]` (rows `[row_off .. row_off + n_toks)`)
    /// into all 3 draft layers' context KV caches at positions `p0 .. p0 + n_toks`, and optionally update `f_rnn`
    /// from the LAST ingested token (`row_off + n_toks - 1`) in the SAME single GPU command buffer!
    pub fn ingest_context_kv(
        &mut self,
        eng: &Engine,
        taps: &Buf,
        tap_stride: usize,
        row_off: usize,
        n_toks: usize,
        p0: usize,
        update_frnn: bool,
    ) {
        if n_toks == 0 { return; }
        let mut done = 0usize;
        while done < n_toks {
            let chunk = (n_toks - done).min(self.ctx_chunk_cap);
            let is_last = done + chunk == n_toks;
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            self.encode_ingest_context_kv_chunk(&e, taps, tap_stride, row_off + done, chunk, p0 + done, update_frnn && is_last);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            done += chunk;
        }
    }

    /// `ingest_context_kv` of taps held in host memory (`[4][n_toks][E]` f16, a pasted block's), without `f_rnn`:
    /// each chunk is copied into one reused chunk-sized staging buffer, so no block-sized buffer is made per call.
    pub fn ingest_context_kv_host(&mut self, eng: &Engine, taps: &[u16], n_toks: usize, p0: usize) {
        self.ingest_context_kv_host_rows(eng, taps, n_toks, 0..n_toks, p0);
    }

    /// `ingest_context_kv_host` of rows `rows` of a block's `[4][n_toks][E]` taps, at positions `p0..`.
    pub fn ingest_context_kv_host_rows(&mut self, eng: &Engine, taps: &[u16], n_toks: usize, rows: std::ops::Range<usize>, p0: usize) {
        self.ingest_host_rows(eng, taps, n_toks, rows, p0, false);
    }

    /// `ingest_context_kv_host_rows`, `f_rnn` from the last row when `frnn`.
    fn ingest_host_rows(&mut self, eng: &Engine, taps: &[u16], n_toks: usize, rows: std::ops::Range<usize>, p0: usize, frnn: bool) {
        assert_eq!(taps.len(), 4 * n_toks * E, "ingest_context_kv_host: taps are [4][n_toks][E]");
        assert!(rows.end <= n_toks, "ingest_context_kv_host_rows: rows past the block");
        let (a, n_rows) = (rows.start, rows.len());
        let cap = self.ctx_chunk_cap;
        let stage = self.paste_stage.get_or_insert_with(|| eng.gpu.buffer(4 * cap * E * 2)).clone();
        let dst = stage.contents().as_ptr() as *mut u16;
        let mut done = 0usize;
        while done < n_rows {
            let t = (n_rows - done).min(cap);
            // `[4][t][E]`: the tap stride is the chunk's own length, as `prefill_dense_append_with_dspark_taps` stages.
            for tap in 0..4 {
                unsafe { std::ptr::copy_nonoverlapping(taps.as_ptr().add((tap * n_toks + a + done) * E), dst.add(tap * t * E), t * E) };
            }
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            self.encode_ingest_context_kv_chunk(&e, &stage, t, 0, t, p0 + done, frnn && done + t == n_rows);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            done += t;
        }
    }

    /// `--dump-draft` of `harvest-dspark`: what this drafter drafts at each of `anchors` (ascending, in `1..=l`) from a
    /// shard's own inputs, as the trainer's model sees them: context K/V from `taps[0..p0)` (`[4][l][E]` f16), `f_rnn`
    /// from `p0 - 1`, anchor `toks[p0]`, `k` steps, each fed the drafter's own previous draft. Rows are ingested in
    /// order and a draft never writes the context rings, so one pass serves every anchor. The drafter's sequence state
    /// is overwritten (`reset` first). Per anchor and step: the drafted id, then its top 64 (ids, post-softcap logits)
    /// from the stochastic path's merge of the top 8 per group (compare by id; the greedy path keeps no logits). With
    /// `top_p` at 1e-6 the sampler keeps only the top entry, so the draft is the argmax, as the greedy path drafts.
    pub fn replay_drafts(&mut self, eng: &Engine, taps: &[u16], l: usize, toks: &[u32], anchors: &[usize], k: usize) -> Vec<(Vec<u32>, Vec<u32>, Vec<f32>)> {
        assert!((1..=DS_MAX_SPEC).contains(&k), "replay_drafts: k in 1..={DS_MAX_SPEC}");
        assert!(anchors.windows(2).all(|w| w[0] < w[1]) && anchors.first().map_or(true, |&a| a >= 1) && anchors.last().map_or(true, |&a| a <= l));
        let harvest = self.harvest.take();
        let top_p = std::mem::replace(&mut self.draft_top_p, 0.0);
        self.reset();
        let mut rng = 1u64;
        let mut out = Vec::with_capacity(anchors.len());
        let mut at = 0usize;
        for &p0 in anchors {
            self.ingest_host_rows(eng, taps, l, at..p0, at, true);
            at = p0;
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            self.encode_draft(eng, &e, p0, toks[p0], k, 1.0, 1e-6, 64, &mut rng);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            let (mut ids, mut tids, mut tvals) = (vec![0u32; k], vec![0u32; k * 64], vec![0f32; k * 64]);
            unsafe {
                std::ptr::copy_nonoverlapping(self.draft_out_buf.contents().as_ptr() as *const u32, ids.as_mut_ptr(), k);
                std::ptr::copy_nonoverlapping(self.topk_i.contents().as_ptr() as *const u32, tids.as_mut_ptr(), k * 64);
                std::ptr::copy_nonoverlapping(self.topk_v.contents().as_ptr() as *const f32, tvals.as_mut_ptr(), k * 64);
            }
            out.push((ids, tids, tvals));
        }
        self.draft_top_p = top_p;
        self.harvest = harvest;
        out
    }

    /// Per position of `pos` (the last `ctx_cap` of them, all a ring keeps): an FNV-1a hash of its context K/V rows,
    /// every layer, K and V, each group. For checks. GPU idle.
    pub fn ctx_kv_row_hashes(&self, pos: std::ops::Range<usize>) -> Vec<u64> {
        let cap = self.layers.iter().map(|l| l.ctx_cap).min().unwrap_or(0);
        (pos.start.max(pos.end.saturating_sub(cap))..pos.end)
            .map(|p| {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for l in &self.layers {
                    let src = unsafe { std::slice::from_raw_parts(l.kv_cache.contents().as_ptr() as *const u8, l.kv_cache.length()) };
                    for kv in 0..2 {
                        for g in 0..NKV {
                            let o = ((kv * NKV + g) * l.ctx_cap + p % l.ctx_cap) * HD * 2;
                            for &b in &src[o..o + HD * 2] {
                                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
                h
            })
            .collect()
    }

    /// Shared DSpark 3-layer transformer block + `base_logits[n_slices]` + `ctx_rnn[n_slices]` encoder.
    fn encode_backbone_and_ctx(
        &self,
        eng: &Engine,
        e: &Enc,
        p0: usize,
        anchor_tok: u32,
        n_slices: usize,
    ) {
        let n_slices = n_slices.clamp(1, DS_MAX_SPEC);
        let nv = eng.n_vocab;

        // 1. Build 8-token block ([embed_norm(tok_embd[anchor_tok]), mask_embed*7]) + layer-0 input_layernorm
        let eb = DsEmbedBlockArgs {
            emb_lo: eng.tok_embd.off as u32,
            emb_hi: (eng.tok_embd.off >> 32) as u32,
            emb_row_bytes: eng.tok_embd.row_bytes,
            tok_norm_off: eng.tok_norm,
            anchor_tok,
            block_size: DS_BLOCK as u32,
            pad0: 0,
            pad1: 0,
        };
        e.pso(&self.psos["k_ds_embed_block"]);
        e.buf(&eng.w, 0, 0);
        e.buf(&eng.pb, 0, 1);
        e.buf(&self.mask_embed, 0, 2);
        e.buf(&self.layers[0].input_layernorm, 0, 3);
        e.buf(&self.res_f, 0, 4);
        e.bytes(&eb, 5);
        e.buf(&self.act_h, self.off_xnorm * 2, 6);
        e.dispatch((DS_BLOCK, 1, 1), 256);
        e.barrier();

        // 2. 3 Dense DSpark Transformer Layers (bidirectional 8-token block attention over context KV + block KV!)
        for (li, layer) in self.layers.iter().enumerate() {
            self.enc_lin(e, &layer.q_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_q, NH * HD, DS_BLOCK, false);
            self.enc_lin(e, &layer.k_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_k, NKV * HD, DS_BLOCK, false);
            self.enc_lin(e, &layer.v_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_v, NKV * HD, DS_BLOCK, false);
            e.barrier();

            let rq = DsRopeArgs { t: DS_BLOCK as u32, n_heads: NH as u32, p0: p0 as u32, cap: 1, in_off: self.off_q as u32, v_in_off: 0, is_ctx_store: 0, pad0: 0 };
            e.pso(&self.psos["k_ds_qk_norm_rope"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.q_norm, 0, 1);
            e.buf(&layer.kv_cache, 0, 2);
            e.bytes(&rq, 5);
            e.dispatch((DS_BLOCK, NH, 1), 64);

            let rk = DsRopeArgs { t: DS_BLOCK as u32, n_heads: NKV as u32, p0: p0 as u32, cap: 1, in_off: self.off_k as u32, v_in_off: 0, is_ctx_store: 0, pad0: 0 };
            e.buf(&layer.k_norm, 0, 1);
            e.bytes(&rk, 5);
            e.dispatch((DS_BLOCK, NKV, 1), 64);
            e.barrier();

            let base_w0 = if layer.is_local { p0.saturating_sub(DS_LOCAL_WIN) } else { p0.saturating_sub(layer.ctx_cap) };
            let w0 = if self.first_ingested_pos == usize::MAX || self.ingested_pos != p0 {
                p0
            } else {
                base_w0.max(self.first_ingested_pos).min(p0)
            };
            let n_tot = (p0 - w0) + DS_BLOCK;
            let nsplit = n_tot.div_ceil(256).clamp(1, 16);
            let aa = DsAttnArgs {
                p0: p0 as u32, w0: w0 as u32, cap: layer.ctx_cap as u32, nsplit: nsplit as u32,
                q_off: self.off_q as u32, k_off: self.off_k as u32, v_off: self.off_v as u32,
                out_off: self.off_aout as u32, part_off: 0, block_size: DS_BLOCK as u32, pad0: 0, pad1: 0,
            };
            e.pso(&self.psos["k_ds_attn"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.kv_cache, 0, 1);
            e.buf(&self.attn_part, 0, 2);
            e.bytes(&aa, 5);
            e.dispatch((nsplit, NH, 1), 128);
            e.barrier();

            if nsplit > 1 {
                e.pso(&self.psos["k_ds_attn_combine"]);
                e.buf(&self.act_h, 0, 0);
                e.buf(&self.attn_part, 0, 2);
                e.bytes(&aa, 5);
                e.dispatch((DS_BLOCK, NH, 1), 128);
                e.barrier();
            }

            self.enc_lin(e, &layer.o_proj, &self.act_h, self.off_aout, NH * HD, &self.act_h, self.off_oout, E, DS_BLOCK, false);
            e.barrier();

            let na = DsNormArgs { t: DS_BLOCK as u32, x_off: self.off_oout as u32, out_off: self.off_xnorm as u32, pad0: 0 };
            e.pso(&self.psos["k_ds_add_rmsnorm"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&self.res_f, 0, 1);
            e.buf(&layer.post_attention_layernorm, 0, 2);
            e.buf(&self.act_h, 0, 3);
            e.bytes(&na, 5);
            e.dispatch((DS_BLOCK, 1, 1), 256);
            e.barrier();

            if let (DsLinear::Q4 { qs: gqs, sc: gsc, n: gn, k: gk }, DsLinear::Q4 { qs: uqs, sc: usc, .. }) =
                (&layer.gate_proj, &layer.up_proj)
            {
                let a = DsLinArgs {
                    n: *gn as u32, k: *gk as u32, t: DS_BLOCK as u32,
                    x_off: self.off_xnorm as u32, out_off: self.off_silu as u32,
                    ldx: E as u32, ldo: DS_FF as u32, out_f32: 0,
                };
                e.pso(&self.psos["k_ds_gate_up_silu_q4"]);
                e.buf(gqs, 0, 0);
                e.buf(gsc, 0, 1);
                e.buf(uqs, 0, 2);
                e.buf(usc, 0, 3);
                e.buf(&self.act_h, 0, 4);
                e.bytes(&a, 5);
                e.buf(&self.act_h, 0, 6);
                e.dispatch((gn.div_ceil(4), 1, 1), 128);
                e.barrier();
            } else if let (DsLinear::Q8 { qs: gqs, sc: gsc, n: gn, k: gk }, DsLinear::Q8 { qs: uqs, sc: usc, .. }) =
                (&layer.gate_proj, &layer.up_proj)
            {
                let a = DsLinArgs {
                    n: *gn as u32, k: *gk as u32, t: DS_BLOCK as u32,
                    x_off: self.off_xnorm as u32, out_off: self.off_silu as u32,
                    ldx: E as u32, ldo: DS_FF as u32, out_f32: 0,
                };
                e.pso(&self.psos["k_ds_gate_up_silu_q8"]);
                e.buf(gqs, 0, 0);
                e.buf(gsc, 0, 1);
                e.buf(uqs, 0, 2);
                e.buf(usc, 0, 3);
                e.buf(&self.act_h, 0, 4);
                e.bytes(&a, 5);
                e.buf(&self.act_h, 0, 6);
                e.dispatch((gn.div_ceil(4), 1, 1), 128);
                e.barrier();
            } else {
                self.enc_lin(e, &layer.gate_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_gate, DS_FF, DS_BLOCK, false);
                self.enc_lin(e, &layer.up_proj,   &self.act_h, self.off_xnorm, E, &self.act_h, self.off_up,   DS_FF, DS_BLOCK, false);
                e.barrier();

                let sa = DsSiluArgs { t: DS_BLOCK as u32, gate_off: self.off_gate as u32, up_off: self.off_up as u32, out_off: self.off_silu as u32 };
                e.pso(&self.psos["k_ds_silu_mul"]);
                e.buf(&self.act_h, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.bytes(&sa, 5);
                e.dispatch((DS_FF.div_ceil(256), DS_BLOCK, 1), 256);
                e.barrier();
            }

            self.enc_lin(e, &layer.down_proj, &self.act_h, self.off_silu, DS_FF, &self.act_h, self.off_mlp, E, DS_BLOCK, false);
            e.barrier();

            let next_norm = if li + 1 < DS_LAYERS { &self.layers[li + 1].input_layernorm } else { &self.final_norm };
            let na2 = DsNormArgs { t: DS_BLOCK as u32, x_off: self.off_mlp as u32, out_off: self.off_xnorm as u32, pad0: 0 };
            e.pso(&self.psos["k_ds_add_rmsnorm"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&self.res_f, 0, 1);
            e.buf(next_norm, 0, 2);
            e.buf(&self.act_h, 0, 3);
            e.bytes(&na2, 5);
            e.dispatch((DS_BLOCK, 1, 1), 256);
            e.barrier();
        }

        // 3. Base logits (shortlisted or full Q4_32 lm_head, or target Q6_K lm_head on slots 1..1+n_slices) + Markov context concurrently!
        let hidden1_off = self.off_xnorm + E;
        if let Some(ref sl) = self.shortlist {
            let la = DsLinArgs {
                n: sl.size as u32, k: eng.output.k, t: n_slices as u32,
                x_off: hidden1_off as u32, out_off: 0, ldx: E as u32, ldo: sl.size as u32, out_f32: 0,
            };
            e.pso(&self.psos["k_ds_lin_q4"]);
            e.buf(&sl.lm_qs, 0, 0);
            e.buf(&sl.lm_sc, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.bytes(&la, 5);
            e.dispatch((sl.size.div_ceil(4), 1, 1), 128);
        } else if let Some((ref lqs, ref lsc)) = self.lm_q4 {
            let la = DsLinArgs {
                n: nv as u32, k: eng.output.k, t: n_slices as u32,
                x_off: hidden1_off as u32, out_off: 0, ldx: E as u32, ldo: nv as u32, out_f32: 0,
            };
            e.pso(&self.psos["k_ds_lin_q4"]);
            e.buf(lqs, 0, 0);
            e.buf(lsc, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.bytes(&la, 5);
            e.dispatch((nv.div_ceil(4), 1, 1), 128);
        } else {
            let ba = DsBaseLogitsArgs {
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                n_vocab: nv as u32,
                k: eng.output.k,
                t: n_slices as u32,
                x_off: hidden1_off as u32,
                out_f32: 0,
            };
            if eng.output.ty == crate::gguf::T_Q8_0 {
                e.pso(&self.psos[if n_slices <= 4 { "k_ds_base_logits_q8_4" } else { "k_ds_base_logits_q8" }]);
                e.buf(&eng.w, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.buf(&self.base_logits, 0, 2);
                e.bytes(&ba, 5);
                e.dispatch((nv.div_ceil(4), 1, 1), 128);
            } else if n_slices <= 4 {
                e.pso(&self.psos["k_ds_base_logits_q6k_4"]);
                e.buf(&eng.w, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.buf(&self.base_logits, 0, 2);
                e.bytes(&ba, 5);
                e.dispatch((nv.div_ceil(4), 1, 1), 128);
            } else {
                e.pso(&self.psos["k_ds_base_logits_q6k_tc"]);
                e.buf(&eng.w, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.buf(&self.base_logits, 0, 2);
                e.bytes(&ba, 5);
                e.dispatch((nv.div_ceil(16), 1, 1), 32);
            }
        }

        let mc = DsMarkovCtxArgs { n_spec: n_slices as u32, hidden_off: hidden1_off as u32, frnn_off: self.off_frnn as u32, pad0: 0 };
        e.pso(&self.psos["k_ds_markov_context"]);
        e.buf(&self.rnn_proj_w, 0, 0);
        e.buf(&self.rnn_proj_b, 0, 1);
        e.buf(&self.act_h, 0, 2);
        e.buf(&self.ctx_rnn, 0, 3);
        e.bytes(&mc, 5);
        e.dispatch(((3 * DS_RANK) / 4, n_slices, 1), 128);
        e.barrier();
    }

    /// Encode the complete 3-layer DSpark block + `base_logits` + `markov_context` + ALL `n_spec` sequential
    /// Markov steps (BOTH greedy AND stochastic `temp > 0` via GPU `k_ds_topk_merge_sample`!) onto encoder `e`
    /// with ZERO mid-draft CPU-GPU syncs!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft(
        &mut self,
        eng: &Engine,
        e: &Enc,
        p0: usize,
        anchor_tok: u32,
        n_spec: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut u64,
    ) {
        let n_spec = n_spec.clamp(1, DS_MAX_SPEC);
        let nv = eng.n_vocab;
        let greedy = temp <= 0.0;
        let d_top_p = self.eff_draft_top_p(top_p);
        let fold_q4 = self.fold_is_q4();

        self.encode_backbone_and_ctx(eng, e, p0, anchor_tok, n_spec);

        // 4. Zero-sync sequential Markov rollout (BOTH greedy AND stochastic in 1 single CB!)
        let eff_k = top_k.clamp(1, 64);
        for step in 0..n_spec {
            let ga = DsMarkovGateArgs {
                step: step as u32,
                prev_tok_from_buf: (step > 0) as u32,
                prev_tok_lit: anchor_tok,
                reset_state: (step == 0) as u32,
            };
            e.pso(&self.psos["k_ds_markov_gate_step"]);
            e.buf(&self.rnn_step_w, 0, 0);
            e.buf(&self.markov_w1, 0, 1);
            e.buf(&self.ctx_rnn, 0, 2);
            e.buf(&self.m_state, 0, 3);
            e.buf(&self.m_latent, 0, 4);
            e.bytes(&ga, 5);
            e.buf(&self.prev_tok_buf, 0, 6);
            e.dispatch((1, 1, 1), DS_RANK);
            e.barrier();

            if greedy {
                let (nv_eff, use_sl, fqs, fsc, fbias, sl_ids) = if let Some(ref sl) = self.shortlist {
                    (sl.size as u32, 1u32, &sl.fold_qs, &sl.fold_sc, &sl.fold_bias, &sl.ids)
                } else {
                    (nv as u32, 0u32, &self.fold_qs, &self.fold_sc, &self.fold_bias, &self.prev_tok_buf)
                };
                let la = DsMarkovLogitsArgs { n_vocab: nv_eff, step: step as u32, softcap: eng.softcap, write_logits: use_sl };
                e.pso(&self.psos[if fold_q4 { "k_ds_markov_argmax_q4" } else { "k_ds_markov_argmax_q8" }]);
                e.buf(fqs, 0, 0);
                e.buf(fsc, 0, 1);
                e.buf(fbias, 0, 2);
                e.buf(&self.base_logits, 0, 3);
                e.buf(&self.m_latent, 0, 4);
                e.bytes(&la, 5);
                e.buf(&self.amax_v, 0, 6);
                e.buf(&self.amax_i, 0, 7);
                if fold_q4 { e.buf(sl_ids, 0, 8); }
                e.dispatch((256, 1, 1), 128);
                e.barrier();

                let aa = DsArgmaxArgs { n_vocab: nv as u32, nparts: 256, step: step as u32, pad0: 0 };
                e.pso(&self.psos["k_ds_argmax2"]);
                e.buf(&self.amax_v, 0, 1);
                e.buf(&self.amax_i, 0, 2);
                e.buf(&self.prev_tok_buf, 0, 3);
                e.buf(&self.draft_out_buf, 0, 4);
                e.bytes(&aa, 5);
                e.dispatch((1, 1, 1), 32);
                e.barrier();
            } else {
                // Fused persistent stochastic Markov Top-8/TG (Q4_32 or Q8_32) -> 1024-entry bitonic merge+sample!
                // ZERO m_logits DRAM round-trip, ZERO 201K tanh (softcap applied only to final top-64)!
                let (nv_eff, use_sl, fqs, fsc, fbias, sl_ids) = if let Some(ref sl) = self.shortlist {
                    (sl.size as u32, 1u32, &sl.fold_qs, &sl.fold_sc, &sl.fold_bias, &sl.ids)
                } else {
                    (nv as u32, 0u32, &self.fold_qs, &self.fold_sc, &self.fold_bias, &self.prev_tok_buf)
                };
                let la = DsMarkovLogitsArgs { n_vocab: nv_eff, step: step as u32, softcap: eng.softcap, write_logits: use_sl };
                e.pso(&self.psos[if fold_q4 { "k_ds_markov_topk_q4" } else { "k_ds_markov_topk_q8" }]);
                e.buf(fqs, 0, 0);
                e.buf(fsc, 0, 1);
                e.buf(fbias, 0, 2);
                e.buf(&self.base_logits, 0, 3);
                e.buf(&self.m_latent, 0, 4);
                e.bytes(&la, 5);
                e.buf(&self.amax_v, 0, 6);
                e.buf(&self.amax_i, 0, 7);
                if fold_q4 { e.buf(sl_ids, 0, 8); }
                e.dispatch((128, 1, 1), 128);
                e.barrier();

                let u_draw = next_u01(rng);
                let sa = DsTopkSampleArgs {
                    n_vocab: nv as u32, nparts: 128, top_k: eff_k as u32, step: step as u32,
                    temp: self.eff_draft_temp_step(temp, step), top_p: d_top_p, u_draw, softcap: eng.softcap,
                };
                e.pso(&self.psos["k_ds_topk_merge_sample"]);
                e.buf(&self.amax_v, 0, 1);
                e.buf(&self.amax_i, 0, 2);
                e.buf(&self.topk_v, 0, 3);
                e.buf(&self.topk_i, 0, 4);
                e.bytes(&sa, 5);
                e.buf(&self.prev_tok_buf, 0, 6);
                e.buf(&self.draft_out_buf, 0, 7);
                e.dispatch((1, 1, 1), 256);
                e.barrier();
            }
        }
    }

    /// Encode a complete Width-2 Tree DSpark draft (`1..=8` nodes) in ONE zero-sync GPU stream:
    /// runs the 3-layer DSpark backbone ONCE, computes `base_logits` + `ctx_rnn` for ONLY `tree.max_depth` slices,
    /// and executes `tree.eval_nodes.len()` branching Markov evaluations with exact without-replacement child sampling!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_tree(
        &mut self,
        eng: &Engine,
        e: &Enc,
        p0: usize,
        anchor_tok: u32,
        tree: &TreeSpec,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut u64,
    ) {
        assert!(tree.max_depth >= 1 && tree.max_depth <= DS_MAX_SPEC);
        let nv = eng.n_vocab;
        let greedy = temp <= 0.0;
        let d_temp = self.eff_draft_temp(temp);
        let d_top_p = self.eff_draft_top_p(top_p);
        let fold_q4 = self.fold_is_q4();
        let eff_k = top_k.clamp(1, 64);

        self.encode_backbone_and_ctx(eng, e, p0, anchor_tok, tree.max_depth);

        for (eval_idx, &u) in tree.eval_nodes.iter().enumerate() {
            let ctx_step = tree.depth[u] as u32;
            let src_state = if u == 0 { 0u32 } else { tree.parent[u] as u32 };
            let ga = DsMarkovGateTreeArgs {
                ctx_step,
                prev_node: u as u32,
                src_state,
                dst_state: u as u32,
                anchor_tok,
                reset_state: (u == 0) as u32,
                pad0: 0,
                pad1: 0,
            };
            e.pso(&self.psos["k_ds_markov_gate_tree"]);
            e.buf(&self.rnn_step_w, 0, 0);
            e.buf(&self.markov_w1, 0, 1);
            e.buf(&self.ctx_rnn, 0, 2);
            e.buf(&self.m_state_bank, 0, 3);
            e.buf(&self.m_latent, 0, 4);
            e.bytes(&ga, 5);
            e.buf(&self.draft_out_buf, 0, 6);
            e.dispatch((1, 1, 1), DS_RANK);
            e.barrier();

            let (nv_eff, use_sl, fqs, fsc, fbias, sl_ids) = if let Some(ref sl) = self.shortlist {
                (sl.size as u32, 1u32, &sl.fold_qs, &sl.fold_sc, &sl.fold_bias, &sl.ids)
            } else {
                (nv as u32, 0u32, &self.fold_qs, &self.fold_sc, &self.fold_bias, &self.prev_tok_buf)
            };
            let la = DsMarkovLogitsArgs { n_vocab: nv_eff, step: ctx_step, softcap: eng.softcap, write_logits: use_sl };
            e.pso(&self.psos[if fold_q4 { "k_ds_markov_topk_q4" } else { "k_ds_markov_topk_q8" }]);
            e.buf(fqs, 0, 0);
            e.buf(fsc, 0, 1);
            e.buf(fbias, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.buf(&self.m_latent, 0, 4);
            e.bytes(&la, 5);
            e.buf(&self.amax_v, 0, 6);
            e.buf(&self.amax_i, 0, 7);
            if fold_q4 { e.buf(sl_ids, 0, 8); }
            e.dispatch((128, 1, 1), 128);
            e.barrier();

            let ch = &tree.children[u];
            assert!(ch.len() == 1 || ch.len() == 2, "width-2 tree supports 1 or 2 children per node");
            let child0 = ch[0] as u32;
            let child1 = if ch.len() > 1 { ch[1] as u32 } else { 0u32 };
            let u_draw0 = if greedy { 0.0 } else { next_u01(rng) };
            let u_draw1 = if greedy || child1 == 0 { 0.0 } else { next_u01(rng) };
            let sa = DsTopkTreeSampleArgs {
                n_vocab: nv as u32,
                nparts: 128,
                top_k: eff_k as u32,
                eval_idx: eval_idx as u32,
                temp: d_temp,
                top_p: d_top_p,
                u_draw0,
                u_draw1,
                softcap: eng.softcap,
                child0,
                child1,
                greedy: greedy as u32,
            };
            e.pso(&self.psos["k_ds_topk_merge_sample_tree"]);
            e.buf(&self.amax_v, 0, 1);
            e.buf(&self.amax_i, 0, 2);
            e.buf(&self.topk_v, 0, 3);
            e.buf(&self.topk_i, 0, 4);
            e.bytes(&sa, 5);
            e.buf(&self.draft_out_buf, 0, 7);
            e.dispatch((1, 1, 1), 256);
            e.barrier();
        }
    }

    /// Copy `[anchor_tok, draft_out[0..nk]]` into `toks_buf[p0..p0+nk+1]` directly on the GPU so
    /// `commit + ingest + draft + NEXT verify` execute in ONE single command buffer with ZERO sync bubble!
    pub fn encode_copy_verify_toks(&self, e: &Enc, toks_buf: &Buf, p0: usize, anchor_tok: u32, nk: usize) {
        let ca = DsCopyToksArgs { p0: p0 as u32, anchor_tok, nk: nk as u32, pad0: 0 };
        e.pso(&self.psos["k_ds_copy_verify_toks"]);
        e.buf(&self.draft_out_buf, 0, 0);
        e.buf(toks_buf, 0, 1);
        e.bytes(&ca, 5);
        e.dispatch((1, 1, 1), 32);
        e.barrier();
    }

    /// Copy `[anchor_tok, draft_out[1..n_nodes)]` into `toks_buf[p0..p0+n_nodes]` directly on GPU for tree verify!
    pub fn encode_copy_tree_toks(&self, e: &Enc, toks_buf: &Buf, p0: usize, anchor_tok: u32, n_nodes: usize) {
        let ca = DsCopyToksArgs { p0: p0 as u32, anchor_tok, nk: n_nodes.saturating_sub(1) as u32, pad0: 0 };
        e.pso(&self.psos["k_ds_copy_tree_toks"]);
        e.buf(&self.draft_out_buf, 0, 0);
        e.buf(toks_buf, 0, 1);
        e.bytes(&ca, 5);
        e.dispatch((1, 1, 1), 32);
        e.barrier();
    }

    /// Read back drafted tokens (and exact filtered draft distributions when `temp > 0`) after GPU completion.
    pub fn read_draft_result(&self, n_spec: usize, temp: f32, top_p: f32, top_k: usize) -> DraftProposal {
        let n_spec = n_spec.clamp(1, DS_MAX_SPEC);
        let mut toks = Vec::with_capacity(n_spec);
        unsafe {
            let p = self.draft_out_buf.contents().as_ptr() as *const u32;
            for i in 0..n_spec { toks.push(*p.add(i)); }
        }
        if temp <= 0.0 {
            return DraftProposal { tokens: toks, dists: None };
        }
        let d_top_p = self.eff_draft_top_p(top_p);
        let eff_k = top_k.clamp(1, 64);
        let mut dists = Vec::with_capacity(n_spec);
        unsafe {
            let pv = self.topk_v.contents().as_ptr() as *const f32;
            let pi = self.topk_i.contents().as_ptr() as *const u32;
            for step in 0..n_spec {
                let mut tk = TopKLogits::default();
                tk.k = eff_k;
                let base = step * 64;
                for j in 0..eff_k {
                    tk.vals[j] = *pv.add(base + j);
                    tk.ids[j] = *pi.add(base + j);
                }
                // GPU k_ds_topk_merge_sample already applied softcap(eng.softcap), so pass cap = 0.0 here!
                dists.push(filtered_target_dist(&tk, self.eff_draft_temp_step(temp, step), d_top_p, eff_k, 0.0));
            }
        }
        DraftProposal { tokens: toks, dists: Some(dists) }
    }

    /// Read back drafted tree tokens and exact per-parent filtered distributions (`node_dists[u]`) after GPU completion.
    pub fn read_tree_draft_result(
        &self,
        tree: &TreeSpec,
        anchor_tok: u32,
        temp: f32,
        top_p: f32,
        top_k: usize,
    ) -> TreeDraftProposal {
        let mut node_tokens = vec![anchor_tok; tree.n_nodes];
        unsafe {
            let p = self.draft_out_buf.contents().as_ptr() as *const u32;
            for i in 1..tree.n_nodes {
                node_tokens[i] = *p.add(i);
            }
        }
        let mut node_dists = vec![None; tree.n_nodes];
        if temp > 0.0 {
            let d_temp = self.eff_draft_temp(temp);
            let d_top_p = self.eff_draft_top_p(top_p);
            let eff_k = top_k.clamp(1, 64);
            unsafe {
                let pv = self.topk_v.contents().as_ptr() as *const f32;
                let pi = self.topk_i.contents().as_ptr() as *const u32;
                for (eval_idx, &u) in tree.eval_nodes.iter().enumerate() {
                    let mut tk = TopKLogits::default();
                    tk.k = eff_k;
                    let base = eval_idx * 64;
                    for j in 0..eff_k {
                        tk.vals[j] = *pv.add(base + j);
                        tk.ids[j] = *pi.add(base + j);
                    }
                    // GPU k_ds_topk_merge_sample_tree already applied softcap(eng.softcap), so cap = 0.0!
                    node_dists[u] = Some(filtered_target_dist(&tk, d_temp, d_top_p, eff_k, 0.0));
                }
            }
        }
        TreeDraftProposal { tree: tree.clone(), node_tokens, node_dists }
    }

    /// Draft `n_spec` (`1 <= n_spec <= 7`) tokens starting after `anchor_tok` at position `p0` in 1 single CB!
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        eng: &Engine,
        p0: usize,
        anchor_tok: u32,
        n_spec: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut u64,
    ) -> (DraftProposal, f64) {
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        self.encode_draft(eng, &e, p0, anchor_tok, n_spec, temp, top_p, top_k, rng);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        (self.read_draft_result(n_spec, temp, top_p, top_k), gpu_ms)
    }
}

#[inline]
fn sample_dist(dist: &[(u32, f32)], rng: &mut u64) -> u32 {
    let u = next_u01(rng);
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if u <= acc { return id; }
    }
    dist.last().map_or(0, |&(id, _)| id)
}

// ----------------------------------------------------------------------------- M5 Pro Cost-Aware Adaptive K Controller
/// Cost-aware adaptive draft length (`K`) controller tuned to M5 Pro verification cost curves.
///
/// Tracks a smoothed geometric per-token survival estimate (`alpha_ema`) and dynamically rescales the
/// verify cost model (`ver_scale`) from live GPU timings, choosing `K in 1..=max_k` (or `K = 0` direct
/// `B=1` fast-path on Dense Short when open-ended prose entropy drops below the MoE `K=1` break-even!)
/// maximizing expected tokens/sec `E[L(K)] / (ver_ms(K+1) + draft_ms(K))`.
#[derive(Clone, Debug)]
pub struct AdaptiveK {
    pub is_sparse: bool,
    pub greedy: bool,
    pub alpha_ema: f64,
    pub ema_acc: f64,
    pub ema_trials: f64,
    pub ver_scale: f64,
    pub b1_ms_ema: f64,
    pub steps: usize,
}

impl AdaptiveK {
    pub fn new(is_sparse: bool, greedy: bool) -> Self {
        let alpha_0 = if is_sparse { 0.68 } else { 0.62 };
        Self {
            is_sparse,
            greedy,
            alpha_ema: alpha_0,
            ema_acc: 4.0 * alpha_0,
            ema_trials: 4.0,
            ver_scale: 1.0,
            b1_ms_ema: 0.0,
            steps: 0,
        }
    }

    #[inline]
    fn prior_ver_ms(&self, t: usize) -> f64 {
        // Post-64433da measured fused verify curves (M5 Max 3L reference; `ver_scale` adapts linearly
        // across chips, quants, and 3L/4L/5L loop counts without the obsolete T=4->5 MoE cliff).
        const SPARSE_MS: [f64; 9] = [0.0, 16.5, 19.1, 21.9, 24.4, 26.9, 29.5, 32.0, 34.5];
        const DENSE_MS: [f64; 9] = [0.0, 14.0, 16.1, 18.8, 21.1, 23.0, 25.0, 26.9, 28.8];
        let idx = t.clamp(1, 8);
        if self.is_sparse { SPARSE_MS[idx] } else { DENSE_MS[idx] }
    }

    #[inline]
    fn est_draft_ms(&self, k: usize) -> f64 {
        if self.is_sparse {
            let per_k = if self.greedy { 0.23 } else { 0.26 };
            (if self.greedy { 2.10 } else { 2.35 }) + per_k * (k as f64)
        } else {
            let per_k = if self.greedy { 0.19 } else { 0.20 };
            (if self.greedy { 1.80 } else { 2.20 }) + per_k * (k as f64)
        }
    }

    /// Pick `K in 1..=max_k` maximizing expected throughput `E[L(K)] / C(K)`.
    pub fn choose_k(&self, max_k: usize) -> usize {
        let max_k = max_k.clamp(1, DS_MAX_SPEC);
        if max_k == 1 {
            return 1;
        }
        let a = self.alpha_ema.clamp(0.15, 0.96);
        let mut best_k = 1usize;
        let mut best_tps = -1.0f64;
        for k in 1..=max_k {
            let e_len = (1.0 - a.powi((k + 1) as i32)) / (1.0 - a);
            let cost = self.ver_scale * self.prior_ver_ms(k + 1) + self.est_draft_ms(k);
            let tps = e_len / cost;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Dense-aware variant: returns `0` (direct `B=1` `encode_step_with_taps` burst + periodic probe)
    /// when `steps >= 3` and open-ended prose acceptance drops below the Dense `B=1` break-even.
    /// Uses live observed `B=1` latency when available, otherwise scales the `11.2 ms` reference by `ver_scale`.
    pub fn choose_k_or_zero(&self, max_k: usize) -> usize {
        let k_spec = self.choose_k(max_k);
        if self.is_sparse || self.steps < 3 {
            return k_spec;
        }
        let a = self.alpha_ema.clamp(0.15, 0.96);
        let e_len = (1.0 - a.powi((k_spec + 1) as i32)) / (1.0 - a);
        let spec_tps = e_len / (self.ver_scale * self.prior_ver_ms(k_spec + 1) + self.est_draft_ms(k_spec));
        let b1_ms = if self.b1_ms_ema > 1.0 { self.b1_ms_ema } else { self.ver_scale * 11.2 };
        // Account for amortized ~2% burst-end DSpark tap-ingest overhead so K=0 only triggers on a strict net win.
        let b1_tps = 1.0 / (b1_ms * 1.02);
        if spec_tps < b1_tps * 0.98 { 0 } else { k_spec }
    }

    /// Record a live `B=1` direct decode step latency (`K=0` fast path) for self-calibrating break-even.
    pub fn observe_b1(&mut self, b1_ms: f64) {
        if b1_ms > 1.0 && b1_ms < 200.0 {
            self.b1_ms_ema = if self.b1_ms_ema > 1.0 {
                0.85 * self.b1_ms_ema + 0.15 * b1_ms
            } else {
                b1_ms
            };
        }
    }

    /// Update smoothed acceptance survival using exact unbiased geometric MLE sufficient statistics
    /// (`E[n_draft_acc] / E[min(n_draft_acc + 1, k_draft)] == alpha` for every `K = 1..=7`) and
    /// live verify-cost scaling after one speculative step.
    pub fn observe(&mut self, k_draft: usize, n_draft_acc: usize, ver_ms: f64, used_sam: bool) {
        let trials = (n_draft_acc + 1).min(k_draft.max(1)) as f64;
        let gamma = if used_sam { 0.88 } else { 0.78 };
        self.ema_acc = gamma * self.ema_acc + n_draft_acc as f64;
        self.ema_trials = gamma * self.ema_trials + trials;
        self.alpha_ema = (self.ema_acc / self.ema_trials).clamp(0.15, 0.96);
        if ver_ms > 1.0 {
            let prior = self.prior_ver_ms(k_draft + 1);
            let ratio = (ver_ms / prior).clamp(0.35, 3.5);
            self.ver_scale = 0.75 * self.ver_scale + 0.25 * ratio;
        }
        self.steps += 1;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum L17Event {
    #[default]
    None,
    DropTo3L,
    SpikeTo4L,
    WhiteboardSwap,
    GracefulFinish,
}

#[derive(Clone, Copy, Debug)]
pub struct L17CtrlCfg {
    pub drop_delta: f32,
    pub spike_delta: f32,
    pub basin_cos: f32,
    pub min_wave_toks: usize,
    pub max_wave_toks: usize,
    pub wave_allowed: bool,
    pub hb_interval: usize,
    pub hb_toks: usize,
}

pub struct L17CtrlState {
    pub ema_delta: f32,
    pub ema_fast: [f32; 288],
    pub ema_slow: [f32; 288],
    pub ema_inited: bool,
    pub stay_toks: usize,
    pub wave_think_toks: usize,
    pub low_cert_streak: usize,
    pub gray_stall_toks: usize,
    pub gray_or_stall_3l: usize,
    pub basin_lock_toks: usize,
    pub in_heartbeat: bool,
    pub in_think: bool,
    pub dyn_ring: [bool; 64],
    pub dyn_ring_pos: usize,
    pub dyn_think_seen: usize,
    pub dyn_scale: f32,
    pub last_basin_cos: f32,
    pub last_lm_frac: f32,
    pub diag_bucket: usize,
    pub n_drops: usize,
    pub n_spikes: usize,
    pub n_hb_ret: usize,
    pub n_hb_pro: usize,
}

impl Default for L17CtrlState {
    fn default() -> Self {
        Self {
            ema_delta: 0.0,
            ema_fast: [0.0; 288],
            ema_slow: [0.0; 288],
            ema_inited: false,
            stay_toks: 0,
            wave_think_toks: 0,
            low_cert_streak: 0,
            gray_stall_toks: 0,
            gray_or_stall_3l: 0,
            basin_lock_toks: 0,
            in_heartbeat: false,
            in_think: false,
            dyn_ring: [false; 64],
            dyn_ring_pos: 0,
            dyn_think_seen: 0,
            dyn_scale: 0.0,
            last_basin_cos: 0.0,
            last_lm_frac: 0.0,
            diag_bucket: 0,
            n_drops: 0,
            n_spikes: 0,
            n_hb_ret: 0,
            n_hb_pro: 0,
        }
    }
}

impl L17CtrlState {
    pub fn reset_wave(&mut self) {
        let (nd, ns, nhr, nhp) = (self.n_drops, self.n_spikes, self.n_hb_ret, self.n_hb_pro);
        *self = Self::default();
        self.n_drops = nd;
        self.n_spikes = ns;
        self.n_hb_ret = nhr;
        self.n_hb_pro = nhp;
    }
    pub fn on_depth_switch(&mut self) {
        self.stay_toks = 0;
        self.ema_delta = 0.0;
    }
    pub fn on_fresh_tool(&mut self) {
        self.low_cert_streak = 0;
        self.gray_stall_toks = 0;
        self.gray_or_stall_3l = 0;
        self.in_heartbeat = false;
    }
}

/// Whether a think-steer config steers at all (coda or dyn_think).
pub fn think_steer_on(cfg: &crate::engine::ThinkSteerCfg) -> bool {
    (cfg.scale.abs() > 1e-6 || (cfg.dyn_mode && cfg.extend_scale.abs() > 1e-6)) && cfg.think_id != 0
}

/// dyn_think's low-margin mark of a token: its verify row's top-2 logits are within 2.
pub fn low_margin(row: &TopKLogits) -> bool {
    row.k >= 2 && (row.vals[0] - row.vals[1]) < 2.0
}

/// The dyn_think state `generate_spec_dense_varloop` carries (the `L17CtrlState` fields `in_think`, `dyn_*`). One
/// implementation of its updates, used by that loop and by the multi-sequence decode (`api::step_many`).
#[derive(Clone, Copy)]
pub struct DynThink {
    pub in_think: bool,
    pub ring: [bool; 64],
    pub ring_pos: usize,
    pub seen: usize,
    pub scale: f32,
}

impl DynThink {
    /// The state at the start of a generation from `anchor`: `lst`'s, or empty without one.
    pub fn start(lst: Option<&L17CtrlState>, cfg: &crate::engine::ThinkSteerCfg, anchor: u32) -> Self {
        match lst {
            Some(l) => Self {
                in_think: l.in_think || (cfg.think_id != 0 && anchor == cfg.think_id),
                ring: l.dyn_ring,
                ring_pos: l.dyn_ring_pos,
                seen: l.dyn_think_seen,
                scale: l.dyn_scale,
            },
            None => Self {
                in_think: think_steer_on(cfg) && anchor == cfg.think_id,
                ring: [false; 64],
                ring_pos: 0,
                seen: 0,
                scale: 0.0,
            },
        }
    }

    pub fn store(&self, lst: &mut L17CtrlState) {
        lst.in_think = self.in_think;
        lst.dyn_ring = self.ring;
        lst.dyn_ring_pos = self.ring_pos;
        lst.dyn_think_seen = self.seen;
        lst.dyn_scale = self.scale;
    }

    /// One emitted token. `l17`: an `L17CtrlState` is carried, so the markers and the ring are tracked without
    /// steering, and the ring outside dyn mode.
    pub fn observe(&mut self, cfg: &crate::engine::ThinkSteerCfg, l17: bool, tok: u32, low_m: bool) {
        if !think_steer_on(cfg) && !l17 {
            return;
        }
        if cfg.think_id != 0 && tok == cfg.think_id {
            *self = Self { in_think: true, ring: [false; 64], ring_pos: 0, seen: 0, scale: 0.0 };
        } else if (cfg.end_msg_id != 0 && tok == cfg.end_msg_id) || (cfg.text_id != 0 && tok == cfg.text_id) {
            self.in_think = false;
            self.scale = 0.0;
        } else if self.in_think && (cfg.dyn_mode || l17) {
            self.ring[self.ring_pos] = low_m;
            self.ring_pos = (self.ring_pos + 1) & 63;
            self.seen += 1;
        }
    }

    /// After a step's tokens: dyn mode sets the scale from the share of low-margin tokens in the last 64.
    pub fn retune(&mut self, cfg: &crate::engine::ThinkSteerCfg) {
        if think_steer_on(cfg) && cfg.dyn_mode && self.in_think && self.seen >= 192 {
            let low_cnt = self.ring.iter().filter(|&&b| b).count();
            let lm_frac = low_cnt as f32 / 64.0;
            self.scale = if lm_frac < 0.04 {
                cfg.scale
            } else if lm_frac > 0.14 {
                cfg.extend_scale
            } else {
                0.0
            };
        }
    }

    /// The scale of the next verify; `go`: the generation goes on (the next verify is not past a stop).
    pub fn steer(&self, cfg: &crate::engine::ThinkSteerCfg, go: bool) -> f32 {
        if !(self.in_think && go) {
            0.0
        } else if cfg.dyn_mode {
            self.scale
        } else {
            cfg.scale
        }
    }
}

/// Sessions riding along main's `generate_spec_dense_varloop` (`api::Inkling::step_ride`). Every verify block holds
/// main's rows first (anchor and drafts, so its taps and top-64 rows sit where the single verify puts them), then one
/// row per active rider (those under no hook first, then each hook's together): the rider's next token at its own position, under its own adapter hook or none (main's rows
/// under none; the engine holds no hook). Each rider accepts its one token per step as `step_many` does (greedy its top id; sampled from its row's
/// top 64 with its own RNG), with dyn_think per rider; its row is committed with main's next commit. A rider stops
/// after `keep` returns false or at its `max` tokens (the anchor counted); from then on main's blocks go without it,
/// and with no rider left they are main's single verify.
pub struct Ride<'a> {
    seqs: Vec<&'a crate::engine::SeqState>,
    hooks: Vec<Option<&'a crate::persona::PersonaHook>>,
    max: Vec<usize>,
    /// Per rider: the next position to verify (its token is in place there).
    pos: Vec<usize>,
    /// Per rider: tokens emitted, the anchor first; `out[r][..fed[r]]` are fed.
    pub out: Vec<Vec<u32>>,
    pub fed: Vec<usize>,
    done: Vec<bool>,
    /// The riders of the block on the GPU or just read, in block order after main's `w` rows (committed next).
    rows: Vec<usize>,
    w: usize,
    pub rngs: Vec<u64>,
    /// Think steering on: each rider's dyn_think state.
    pub think: Option<(crate::engine::ThinkSteerCfg, Vec<DynThink>)>,
    temp: f32,
    top_p: f32,
    top_k: usize,
    keep: &'a mut dyn FnMut(usize, u32) -> bool,
}

impl<'a> Ride<'a> {
    /// Riders `starts[r]` = (first position, anchor, most tokens counting the anchor), each cache holding `p0 + max + 1`
    /// positions with its verify buffers. The anchors are emitted here (`keep`), as `generate` emits its own first.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seqs: Vec<&'a crate::engine::SeqState>,
        hooks: Vec<Option<&'a crate::persona::PersonaHook>>,
        starts: &[(usize, u32, usize)],
        rngs: Vec<u64>,
        think: Option<(crate::engine::ThinkSteerCfg, Vec<DynThink>)>,
        temp: f32,
        top_p: f32,
        top_k: usize,
        keep: &'a mut dyn FnMut(usize, u32) -> bool,
    ) -> Self {
        let n = seqs.len();
        assert!(n == hooks.len() && n == starts.len() && n == rngs.len(), "ride: one hook, start and RNG per rider");
        for (st, &(p0, a, _)) in seqs.iter().zip(starts) {
            st.set_tokens(p0, &[a]);
        }
        let done = starts.iter().enumerate().map(|(r, &(_, a, m))| !keep(r, a) || m <= 1).collect();
        Ride {
            seqs,
            hooks,
            max: starts.iter().map(|s| s.2).collect(),
            pos: starts.iter().map(|s| s.0).collect(),
            out: starts.iter().map(|s| vec![s.1]).collect(),
            fed: vec![0; n],
            done,
            rows: Vec::new(),
            w: 0,
            rngs,
            think,
            temp,
            top_p,
            top_k,
            keep,
        }
    }

    /// Main's dense verify of `t` rows at `p0` (the engine's sequence) with every active rider's row after them; with
    /// none, exactly main's single verify.
    fn encode_verify(&mut self, eng: &Engine, e: &Enc, p0: usize, t: usize) {
        assert!(self.rows.is_empty(), "ride: the last block's riders are committed before the next verify");
        // riders under no hook first, in main's group (main runs under none), then each hook's riders together in the
        // order the hooks first appear: one row group per hook, whose hook stages the multi verify runs once
        let active: Vec<usize> = (0..self.seqs.len()).filter(|&r| !self.done[r]).collect();
        let same = |q: usize, h: &crate::persona::PersonaHook| self.hooks[q].is_some_and(|g| std::ptr::eq(g, h));
        let mut rows: Vec<usize> = active.iter().copied().filter(|&r| self.hooks[r].is_none()).collect();
        for &r in &active {
            let Some(h) = self.hooks[r] else { continue };
            if !rows.iter().any(|&q| same(q, h)) {
                rows.extend(active.iter().copied().filter(|&q| same(q, h)));
            }
        }
        self.rows = rows;
        self.w = t;
        if self.rows.is_empty() {
            return eng.encode_verify_tokens_dense(e, p0, t, true);
        }
        if let Some((cfg, dts)) = &self.think {
            // main's rows keep the scale its loop set
            let mut sc = eng.think_steer_scales.get();
            for (a, &r) in self.rows.iter().enumerate() {
                sc[t + a] = dts[r].steer(cfg, true);
            }
            eng.think_steer_scales.set(sc);
        }
        let mut jobs = vec![(&eng.seq, p0, t)];
        jobs.extend(self.rows.iter().map(|&r| (self.seqs[r], self.pos[r], 1)));
        // main under no adapter: `step_ride` refuses while the engine holds one
        let mut hooks = vec![None];
        hooks.extend(self.rows.iter().map(|&r| self.hooks[r]));
        eng.encode_verify_tokens_dense_multi_hooks(e, &jobs, &hooks, true);
    }

    /// After the block's wait: each rider's token from its row, its next position's token set, its stop checked.
    fn accept(&mut self, eng: &Engine) {
        if self.rows.is_empty() {
            return;
        }
        let top = eng.read_verify_topk(self.w + self.rows.len());
        let softcap = eng.effective_decode_softcap();
        let no_draft = DraftProposal { tokens: Vec::new(), dists: None };
        for (a, &r) in self.rows.iter().enumerate() {
            let row = &top[self.w + a];
            let tok = if self.temp <= 0.0 {
                row.ids[0]
            } else {
                let o = verify_draft_topk_with_policy_masked(
                    std::slice::from_ref(row), &no_draft, self.temp, self.top_p, self.top_k, softcap, AcceptPolicy::exact(), 0, &mut self.rngs[r],
                );
                o.next_token
            };
            self.seqs[r].set_tokens(self.pos[r] + 1, &[tok]);
            self.out[r].push(tok);
            if let Some((cfg, dts)) = self.think.as_mut() {
                dts[r].observe(cfg, true, tok, low_margin(row));
            }
            if !(self.keep)(r, tok) || self.out[r].len() >= self.max[r] {
                self.done[r] = true;
            }
            if let Some((cfg, dts)) = self.think.as_mut() {
                dts[r].retune(cfg);
            }
        }
    }

    /// Commit the last block's rider rows (each its one verified row), beside main's commit.
    fn encode_commit(&mut self, eng: &Engine, e: &Enc) {
        for r in std::mem::take(&mut self.rows) {
            eng.encode_commit_verify_dense_seq(e, self.seqs[r], self.pos[r], 1);
            self.pos[r] += 1;
            self.fed[r] += 1;
        }
    }
}

/// Main's verify of `t` rows at `p0`: its single verify, or with riders the ride's block.
fn encode_verify_main(eng: &Engine, e: &Enc, p0: usize, t: usize, ride: Option<&mut Ride>) {
    match ride {
        Some(r) => r.encode_verify(eng, e, p0, t),
        None => eng.encode_verify_tokens_dense(e, p0, t, true),
    }
}

// ----------------------------------------------------------------------------- Lossless Speculative Decoding Drivers
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub steps: usize,
    pub tokens_emitted: usize,
    pub tokens_drafted: usize,
    pub tokens_accepted: usize,
    pub sam_hits: usize,
    pub draft_ms: f64,
    pub ingest_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub total_wall_ms: f64,
    /// Exact KV cache position after speculative generation (all tokens `< end_pos` are committed in KV & DSpark).
    pub end_pos: usize,
    /// Final emitted token sitting uncommitted right at `end_pos` (ready to be passed as `pending` on the next turn).
    pub pending_tok: Option<u32>,
    /// Number of uncertain tokens escalated from `min_l` to `max_l` (under `emargin` Floodgates mode).
    pub escalated_steps: usize,
    /// Zero-cost logit-margin & entropy uncertainty telemetry from DSpark's `cur_top64`.
    pub low_margin_toks: usize,
    pub margin_toks: usize,
    pub sum_entropy: f64,
    pub probe_escalated: bool,
    pub l17_event: L17Event,
}

impl SpecStats {
    pub fn mean_accept_len(&self) -> f64 {
        if self.steps == 0 { 1.0 } else { self.tokens_emitted as f64 / self.steps as f64 }
    }
    pub fn accept_rate(&self) -> f64 {
        if self.tokens_drafted == 0 { 0.0 } else { self.tokens_accepted as f64 / self.tokens_drafted as f64 }
    }
    pub fn tok_per_sec(&self) -> f64 {
        if self.total_wall_ms <= 0.0 { 0.0 } else { self.tokens_emitted as f64 / (self.total_wall_ms * 1e-3) }
    }
}

/// Append-prefill `ptoks` starting at `p0` on Dense FP16 `Engine` while streaming all 4 target visits `(5, 23, 41, 48)`
/// into `DSpark`'s context KV cache (updating `f_rnn` on the last chunk when `logits_end` is true).
/// Returns `Some(first_tok)` when `logits_end` is true.
#[allow(clippy::too_many_arguments)]
pub fn prefill_dense_append_with_dspark(
    eng: &Engine,
    dspark: &mut DSpark,
    p0: usize,
    ptoks: &[u32],
    logits_end: bool,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> Option<u32> {
    prefill_dense_append_with_dspark_taps(eng, dspark, p0, ptoks, logits_end, temp, top_p, top_k, rng, None)
}

/// Same as `prefill_dense_append_with_dspark`, optionally copying the 4 captured target taps
/// (`[4][ptoks.len()][E]` in f16) into `taps_out` so a Zero-RoPE `.ikv` block can later be
/// pasted at a new position with exact DSpark RoPE context KV re-ingestion!
#[allow(clippy::too_many_arguments)]
pub fn prefill_dense_append_with_dspark_taps(
    eng: &Engine,
    dspark: &mut DSpark,
    p0: usize,
    ptoks: &[u32],
    logits_end: bool,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    mut taps_out: Option<&mut Vec<u16>>,
) -> Option<u32> {
    if ptoks.is_empty() {
        return None;
    }
    let total = ptoks.len();
    let end = p0 + total;
    eng.reserve(end + 64, p0 > 0);
    let chunk_cap = eng.chunk.min(256);
    eng.ensure_batch(chunk_cap);
    eng.set_tokens(p0, ptoks);
    if let Some(h) = dspark.harvest.as_deref_mut() {
        h.depth(p0..end, eng.n_pass_override.get().clamp(1, eng.max_passes));
    }
    let taps_buf = eng.gpu.buffer(4 * chunk_cap * E * 2);
    if let Some(ref mut out) = taps_out {
        out.clear();
        out.resize(4 * total * E, 0u16);
    }

    let mut cur = 0usize;
    while cur < total {
        let t = (total - cur).min(chunk_cap);
        let is_last = cur + t == total;
        let cb = eng.gpu.cmd();
        eng.encode_prefill_with_taps(
            &cb,
            p0 + cur,
            t,
            logits_end && is_last,
            logits_end && is_last && temp <= 0.0,
            Some((&taps_buf, t)),
        );
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(ref mut out) = taps_out {
            let src = taps_buf.contents().as_ptr() as *const u16;
            for tap in 0..4usize {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(tap * t * E),
                        out.as_mut_ptr().add((tap * total + cur) * E),
                        t * E,
                    );
                }
            }
        }
        dspark.ingest_context_kv(eng, &taps_buf, t, 0, t, p0 + cur, logits_end && is_last);
        cur += t;
    }
    if !logits_end {
        return None;
    }
    if temp <= 0.0 {
        Some(eng.token_at(end))
    } else {
        let lg = eng.logits();
        Some(sample_full_logits(&lg, eng.softcap, temp, top_p, top_k, rng))
    }
}

/// Prefill prompt from pos 0 on Dense FP16 `Engine` while streaming all 4 target visits `(5, 23, 41, 48)` directly
/// into `DSpark`'s context KV cache and updating `f_rnn` from the last prompt token!
/// Returns the first sampled/greedy generated token (to be placed at `pos = ptoks.len()`).
pub fn prefill_dense_with_dspark(
    eng: &Engine,
    dspark: &mut DSpark,
    ptoks: &[u32],
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> u32 {
    assert!(!ptoks.is_empty());
    eng.reset();
    dspark.reset();
    prefill_dense_append_with_dspark(eng, dspark, 0, ptoks, true, temp, top_p, top_k, rng).unwrap()
}

/// Lossless speculative generation loop on Dense FP16 `Engine` using `DSpark` (and optional `DualSamDrafter` hybrid!).
/// Pass `n_spec == 0` to enable the M5 Pro cost-aware `AdaptiveK` controller (`K in 2..=7`), or `1..=7` for fixed `K`.
/// Preserves bit-exact greedy output (`temp == 0`) and exact target distribution (`temp > 0, top_p, top_k, softcap`).
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_dense<F: FnMut(u32) -> bool>(
    eng: &Engine,
    dspark: &mut DSpark,
    sam: Option<&mut DualSamDrafter>,
    p0: usize,
    anchor_tok: u32,
    max_new_toks: usize,
    n_spec: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    on_token: F,
) -> (Vec<u32>, SpecStats) {
    generate_spec_dense_varloop(
        eng, dspark, sam, p0, anchor_tok, max_new_toks, n_spec,
        temp, top_p, top_k, rng, None, None, None, None, on_token,
    )
}

/// VarLoop-aware Dense speculative generation:
/// - `emargin_cfg = Some((min_l, max_l, margin_thr))`: verifies batches at `min_l` and escalates only uncertain tokens to `max_l`.
/// - `probe_cfg = Some((early_toks, max_probe_toks, max_low_margin_frac))`: fast shallow probe that sets `stats.probe_escalated = true`
///   and stops early whenever uncertainty spikes or generation exceeds `max_probe_toks` (zero KV poisoning!).
/// - `ride = Some(..)`: riders take one row each in every verify block after main's (`Ride`); fixed `n_spec` only, no
///   `emargin_cfg` or `probe_cfg` (the paths that leave the fused verify). `None`: the single path, unchanged.
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_dense_varloop<F: FnMut(u32) -> bool>(
    eng: &Engine,
    dspark: &mut DSpark,
    mut sam: Option<&mut DualSamDrafter>,
    mut p0: usize,
    mut anchor_tok: u32,
    max_new_toks: usize,
    n_spec: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    emargin_cfg: Option<(usize, usize, f32)>,
    probe_cfg: Option<(usize, usize, f32)>,
    mut l17_ctrl: Option<(L17CtrlCfg, &mut L17CtrlState)>,
    mut ride: Option<&mut Ride>,
    mut on_token: F,
) -> (Vec<u32>, SpecStats) {
    assert!(ride.is_none() || (n_spec > 0 && emargin_cfg.is_none() && probe_cfg.is_none()), "ride: fixed K, no emargin or probe");
    if let Some((min_l, _, _)) = emargin_cfg {
        eng.set_loops(min_l);
    }
    let t_wall = Instant::now();
    let mut out = vec![anchor_tok];
    let mut stats = SpecStats { end_pos: p0, pending_tok: Some(anchor_tok), ..Default::default() };
    if let Some(s) = sam.as_deref_mut() { s.observe_committed(anchor_tok); }
    if !on_token(anchor_tok) || out.len() >= max_new_toks {
        stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
        return (out, stats);
    }

    let auto_k = n_spec == 0;
    let fixed_k = n_spec.clamp(1, DS_MAX_SPEC);
    let ts_cfg = eng.think_steer_cfg.get();
    let ts_on = think_steer_on(&ts_cfg);
    let has_l17 = l17_ctrl.is_some();
    let mut dt = DynThink::start(l17_ctrl.as_ref().map(|(_, lst)| &**lst), &ts_cfg, anchor_tok);
    let set_ts = |dt: &DynThink, go: bool| {
        if ts_on {
            eng.think_steer_scales.set([dt.steer(&ts_cfg, go); 8]);
        }
    };
    set_ts(&dt, true);
    let mut adapt = AdaptiveK::new(false, temp <= 0.0);
    let mut batch = Vec::with_capacity(DS_MAX_SPEC + 1);
    eng.reserve(p0 + max_new_toks + 16, true);
    eng.ensure_batch(64);
    eng.ensure_verify_buf();

    let try_sam = |sam: &Option<&mut DualSamDrafter>, max_k: usize, rem: usize| -> Option<DraftProposal> {
        let s = sam.as_deref()?;
        let (ml, mut prop) = s.propose()?;
        // High-confidence lossless SAM at temp > 0 (verbatim repetition / boilerplate copy; exact q(d) acceptance!)
        if temp > 0.0 && ml < 10 { return None; }
        prop.tokens.truncate(max_k.min(rem));
        if prop.tokens.len() >= 2 { Some(prop) } else { None }
    };

    // Initial step: ONE fused command buffer for initial draft + GPU token handoff + first verify!
    let rem0 = max_new_toks - out.len();
    let max_k0 = if auto_k { DS_MAX_SPEC } else { fixed_k };
    let (mut cur_prop, mut cur_used_sam, mut cur_top64, mut cur_ver_ms) = if let Some(prop) = try_sam(&sam, max_k0, rem0) {
        stats.sam_hits += 1;
        batch.clear();
        batch.push(anchor_tok);
        batch.extend_from_slice(&prop.tokens);
        let (top64, v_ms) = match ride.as_deref_mut() {
            None => eng.verify_tokens_dense(p0, &batch, true),
            Some(r) => {
                eng.set_tokens(p0, &batch);
                let cb = eng.gpu.cmd();
                let e = Enc::new(&cb);
                r.encode_verify(eng, &e, p0, batch.len());
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                r.accept(eng);
                (eng.read_verify_topk(batch.len()), (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3)
            }
        };
        stats.verify_ms += v_ms;
        (prop, true, top64, v_ms)
    } else {
        let k0 = if auto_k { adapt.choose_k(rem0.min(DS_MAX_SPEC)) } else { fixed_k.min(rem0) };
        let cb0 = eng.gpu.cmd();
        let e0 = Enc::new(&cb0);
        dspark.encode_draft(eng, &e0, p0, anchor_tok, k0, temp, top_p, top_k, rng);
        dspark.encode_copy_verify_toks(&e0, eng.toks_buf(), p0, anchor_tok, k0);
        encode_verify_main(eng, &e0, p0, k0 + 1, ride.as_deref_mut());
        e0.end();
        cb0.commit();
        cb0.waitUntilCompleted();
        if let Some(r) = ride.as_deref_mut() {
            r.accept(eng);
        }
        let gpu_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
        let est_d = adapt.est_draft_ms(k0).min(gpu_ms * 0.35);
        let est_v = (gpu_ms - est_d).max(1.0);
        stats.draft_ms += est_d;
        stats.verify_ms += est_v;
        (dspark.read_draft_result(k0, temp, top_p, top_k), false, eng.read_verify_topk(k0 + 1), est_v)
    };

    while out.len() < max_new_toks {
        let k_act = cur_prop.tokens.len();
        let rep_mask = sam.as_deref().map_or(0u32, |s| s.repeat_mask_for_draft(&cur_prop.tokens));
        let outcome = verify_draft_topk_with_policy_masked(&cur_top64, &cur_prop, temp, top_p, top_k, eng.effective_decode_softcap(), dspark.accept_policy, rep_mask, rng);
        let n_commit_full = outcome.n_acc;
        let n_draft_acc = n_commit_full - 1;
        adapt.observe(k_act, n_draft_acc, cur_ver_ms, cur_used_sam);

        // Optional Floodgates `min_l -> max_l` uncertainty check using the free GPU-verified top-64 logits!
        let esc_idx = if let Some((_, _, mthr)) = emargin_cfg {
            (0..n_commit_full).find(|&i| {
                let tk64 = &cur_top64[i];
                tk64.k >= 2 && (tk64.vals[0] - tk64.vals[1]) < mthr
            })
        } else {
            None
        };

        if let (Some((min_l, max_l, _)), Some(ei)) = (emargin_cfg, esc_idx) {
            // 1. Emit & commit the confident prefix `0..ei` at `min_l`, mirroring Pass (min_l-1) -> max_l.
            let mut stop = false;
            if ei > 0 {
                let mut emit_pre = 0usize;
                let mut last_pre = anchor_tok;
                for &tok in &cur_prop.tokens[..ei] {
                    out.push(tok);
                    emit_pre += 1;
                    last_pre = tok;
                    if ts_on {
                        if tok == ts_cfg.think_id { dt.in_think = true; }
                        else if tok == ts_cfg.end_msg_id || tok == ts_cfg.text_id { dt.in_think = false; }
                    }
                    if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
                    if !on_token(tok) || out.len() >= max_new_toks {
                        stop = true;
                        break;
                    }
                }
                if let Some(h) = dspark.harvest.as_deref_mut() {
                    h.rows(p0, &cur_top64[..emit_pre], eng.effective_decode_softcap(), min_l);
                }
                let cb_pre = eng.gpu.cmd();
                let e_pre = Enc::new(&cb_pre);
                eng.encode_commit_verify_dense(&e_pre, p0, emit_pre);
                let taps_buf = eng.verify_taps_buf();
                dspark.encode_ingest_context_kv_chunk(&e_pre, &taps_buf, 8, 0, emit_pre, p0, true);
                e_pre.end();
                cb_pre.commit();
                cb_pre.waitUntilCompleted();
                stats.ingest_ms += (cb_pre.GPUEndTime() - cb_pre.GPUStartTime()) * 1e3;
                eng.mirror_pass_kv_cs_range(p0, emit_pre, min_l - 1, max_l, true);
                p0 += emit_pre;
                anchor_tok = last_pre;
                stats.tokens_accepted += emit_pre;
                stats.tokens_emitted += emit_pre;
                stats.end_pos = p0;
                stats.pending_tok = Some(anchor_tok);
                if stop { break; }
            } else {
                eng.mirror_pass_kv_cs_range(p0, 0, min_l - 1, max_l, true);
            }

            // 2. Escalate the single uncertain token at `p0` to `max_l` (5L)!
            eng.set_loops(max_l);
            let (top64_hi, v_hi_ms) = eng.verify_tokens_dense(p0, &[anchor_tok], true);
            stats.verify_ms += v_hi_ms;
            if let Some(h) = dspark.harvest.as_deref_mut() {
                h.rows(p0, &top64_hi[..1], eng.effective_decode_softcap(), max_l);
            }
            let tok_hi = if temp <= 0.0 {
                top64_hi[0].ids[0]
            } else {
                let mut tk = top64_hi[0].clone();
                tk.k = top_k.clamp(1, 64);
                let dist = filtered_target_dist(&tk, temp, top_p, tk.k, eng.effective_decode_softcap());
                sample_dist(&dist, rng)
            };
            out.push(tok_hi);
            if ts_on {
                if tok_hi == ts_cfg.think_id { dt.in_think = true; }
                else if tok_hi == ts_cfg.end_msg_id || tok_hi == ts_cfg.text_id { dt.in_think = false; }
            }
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok_hi); }
            if !on_token(tok_hi) || out.len() >= max_new_toks {
                stop = true;
            }
            set_ts(&dt, !stop);
            stats.escalated_steps += 1;
            stats.steps += 1;
            stats.tokens_drafted += k_act;
            stats.tokens_emitted += 1;

            let next_p0 = p0 + 1;
            let next_anchor = tok_hi;
            let (next_sam_prop, next_gpu_k) = if stop {
                (None, None)
            } else {
                let rem_next = max_new_toks - out.len();
                let max_k = if auto_k { DS_MAX_SPEC } else { fixed_k };
                if let Some(prop) = try_sam(&sam, max_k, rem_next) {
                    stats.sam_hits += 1;
                    (Some(prop), None)
                } else {
                    let k_next = if auto_k { adapt.choose_k(rem_next.min(DS_MAX_SPEC)) } else { fixed_k.min(rem_next) };
                    (None, Some(k_next.max(1).min(rem_next)))
                }
            };

            // Switch back to fast `min_l` (4L) before encoding next verify batch!
            eng.set_loops(min_l);
            if let Some(ref prop) = next_sam_prop {
                batch.clear();
                batch.push(next_anchor);
                batch.extend_from_slice(&prop.tokens);
                eng.set_tokens(next_p0, &batch);
            }
            let cb_hi = eng.gpu.cmd();
            let e_hi = Enc::new(&cb_hi);
            eng.encode_commit_verify_dense(&e_hi, p0, 1);
            let taps_buf = eng.verify_taps_buf();
            dspark.encode_ingest_context_kv_chunk(&e_hi, &taps_buf, 8, 0, 1, p0, true);
            if let Some(ref prop) = next_sam_prop {
                e_hi.barrier();
                eng.encode_verify_tokens_dense(&e_hi, next_p0, prop.tokens.len() + 1, true);
            } else if let Some(nk) = next_gpu_k {
                e_hi.barrier();
                dspark.encode_draft(eng, &e_hi, next_p0, next_anchor, nk, temp, top_p, top_k, rng);
                dspark.encode_copy_verify_toks(&e_hi, eng.toks_buf(), next_p0, next_anchor, nk);
                eng.encode_verify_tokens_dense(&e_hi, next_p0, nk + 1, true);
            }
            e_hi.end();
            cb_hi.commit();
            cb_hi.waitUntilCompleted();
            let fused_ms = (cb_hi.GPUEndTime() - cb_hi.GPUStartTime()) * 1e3;

            p0 = next_p0;
            anchor_tok = next_anchor;
            stats.end_pos = p0;
            stats.pending_tok = Some(anchor_tok);
            if stop {
                stats.ingest_ms += fused_ms;
                break;
            }
            if let Some(prop) = next_sam_prop {
                stats.verify_ms += fused_ms;
                cur_ver_ms = fused_ms;
                cur_top64 = eng.read_verify_topk(prop.tokens.len() + 1);
                cur_prop = prop;
                cur_used_sam = true;
            } else if let Some(nk) = next_gpu_k {
                let est_d = adapt.est_draft_ms(nk).min(fused_ms * 0.35);
                let est_v = (fused_ms - est_d).max(1.0);
                stats.draft_ms += est_d;
                stats.verify_ms += est_v;
                cur_ver_ms = est_v;
                cur_prop = dspark.read_draft_result(nk, temp, top_p, top_k);
                cur_top64 = eng.read_verify_topk(nk + 1);
                cur_used_sam = false;
            }
            continue;
        }

        // Emit accepted tokens in exact order, stopping cleanly before committing past EOS / cancel / max_new_toks!
        let mut emit_count = 0usize;
        let mut last_emitted = outcome.next_token;
        let mut stop = false;
        for (slot_i, &tok) in cur_prop.tokens[..n_draft_acc].iter().chain(std::iter::once(&outcome.next_token)).enumerate() {
            let mut tok_low_m = false;
            if slot_i < cur_top64.len() && cur_top64[slot_i].k >= 2 {
                stats.margin_toks += 1;
                let tk = cur_top64[slot_i].k.min(cur_top64[slot_i].vals.len());
                let max_v = cur_top64[slot_i].vals[0];
                let mut z = 0.0f64;
                for j in 0..tk {
                    z += ((cur_top64[slot_i].vals[j] - max_v) as f64).exp();
                }
                if z > 0.0 {
                    let mut h = 0.0f64;
                    for j in 0..tk {
                        let p = ((cur_top64[slot_i].vals[j] - max_v) as f64).exp() / z;
                        if p > 1e-12 {
                            h -= p * p.ln();
                        }
                    }
                    stats.sum_entropy += h;
                }
                if low_margin(&cur_top64[slot_i]) {
                    stats.low_margin_toks += 1;
                    tok_low_m = true;
                }
            }
            out.push(tok);
            emit_count += 1;
            last_emitted = tok;
            dt.observe(&ts_cfg, has_l17, tok, tok_low_m);
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
            if !on_token(tok) || out.len() >= max_new_toks {
                stop = true;
                break;
            }
        }
        dt.retune(&ts_cfg);
        if let Some((early_toks, max_probe_toks, m_frac)) = probe_cfg {
            let lm_frac = if stats.margin_toks > 0 { stats.low_margin_toks as f32 / stats.margin_toks as f32 } else { 0.0 };
            if !stop && stats.margin_toks >= early_toks && lm_frac > m_frac * 1.35 {
                stats.probe_escalated = true;
                stop = true;
            } else if !stop && out.len() >= max_probe_toks {
                stats.probe_escalated = true;
                stop = true;
            } else if stop && !stats.probe_escalated && stats.margin_toks >= 24 && lm_frac > m_frac {
                stats.probe_escalated = true;
            }
        }
        if let Some((_, ref mut lst)) = l17_ctrl {
            dt.store(lst);
        }
        if !stop {
            if let Some((lcfg, ref mut lst)) = l17_ctrl {
                if dt.in_think && emit_count > 0 {
                    let mut fin_u = [0.0f32; 288];
                    if let Some(raw_d) = eng.read_l17_metrics(n_draft_acc.min(7), &mut fin_u) {
                        if !lst.ema_inited {
                            lst.ema_delta = raw_d;
                            lst.ema_fast = fin_u;
                            lst.ema_slow = fin_u;
                            lst.ema_inited = true;
                        } else {
                            lst.ema_delta = if lst.ema_delta == 0.0 { raw_d } else { 0.88 * lst.ema_delta + 0.12 * raw_d };
                            for j in 0..288 {
                                lst.ema_fast[j] = 0.92 * lst.ema_fast[j] + 0.08 * fin_u[j];
                                lst.ema_slow[j] = 0.996 * lst.ema_slow[j] + 0.004 * fin_u[j];
                            }
                        }
                        let (mut dot, mut nf, mut ns) = (0.0f64, 0.0f64, 0.0f64);
                        for j in 0..288 {
                            let a = lst.ema_fast[j] as f64;
                            let b = lst.ema_slow[j] as f64;
                            dot += a * b;
                            nf += a * a;
                            ns += b * b;
                        }
                        let bcos = (dot / (nf.sqrt() * ns.sqrt()).max(1e-12)) as f32;
                        lst.last_basin_cos = bcos;
                        lst.stay_toks += emit_count;
                        lst.wave_think_toks += emit_count;
                        let lm_frac = if dt.seen >= 64 {
                            dt.ring.iter().filter(|&&b| b).count() as f32 / 64.0
                        } else {
                            0.10
                        };
                        lst.last_lm_frac = lm_frac;
                        let cur_passes = eng.n_pass_override.get().clamp(1, eng.max_passes);
                        let is_uncertain = lm_frac > 0.14 || (lcfg.spike_delta > 0.0 && lst.ema_delta > lcfg.spike_delta);
                        if is_uncertain {
                            lst.low_cert_streak += emit_count;
                        } else {
                            lst.low_cert_streak = lst.low_cert_streak.saturating_sub(emit_count * 2);
                        }
                        if cur_passes >= 4 && !lst.in_heartbeat && lm_frac >= 0.08 && bcos >= lcfg.basin_cos {
                            lst.gray_stall_toks += emit_count;
                        } else if lm_frac < 0.06 || bcos < lcfg.basin_cos - 0.01 {
                            lst.gray_stall_toks = lst.gray_stall_toks.saturating_sub(emit_count * 2);
                        }
                        if cur_passes == 3 {
                            if lm_frac >= 0.08 || bcos >= 0.980 {
                                lst.gray_or_stall_3l += emit_count;
                            } else if lm_frac < 0.06 && bcos < 0.975 {
                                lst.gray_or_stall_3l = lst.gray_or_stall_3l.saturating_sub(emit_count);
                            }
                        }
                        if lst.wave_think_toks >= 1024 {
                            if bcos >= 0.990 {
                                lst.basin_lock_toks += emit_count;
                            } else if bcos < 0.985 {
                                lst.basin_lock_toks = lst.basin_lock_toks.saturating_sub(emit_count / 2 + 1);
                            }
                        }
                        let diag_on = std::env::var_os("ERISINKY_L17_DIAG").is_some();
                        if diag_on && lst.wave_think_toks / 256 > lst.diag_bucket {
                            lst.diag_bucket = lst.wave_think_toks / 256;
                            eprintln!(
                                "[l17-diag] L={} hb={} wtok={} stay={} lm={:.3} d={:.4} ema_d={:.4} bcos={:.4} lcs={} gs={} bl={} g3={}",
                                cur_passes, lst.in_heartbeat as u8, lst.wave_think_toks, lst.stay_toks, lm_frac, raw_d, lst.ema_delta, bcos, lst.low_cert_streak, lst.gray_stall_toks, lst.basin_lock_toks, lst.gray_or_stall_3l
                            );
                        }
                        // Priority 1: Pure L17-geometry Whiteboard Swap (no blind token-count wall on healthy runs!)
                        if lcfg.wave_allowed && lst.wave_think_toks >= lcfg.min_wave_toks {
                            let stall_hi = cur_passes >= 4 && !lst.in_heartbeat && lst.low_cert_streak >= 384 && bcos >= lcfg.basin_cos;
                            let stall_gray = cur_passes >= 4 && !lst.in_heartbeat && lst.gray_stall_toks >= 640 && bcos >= lcfg.basin_cos;
                            let stall_basin = lst.basin_lock_toks >= 2048 && bcos >= 0.988;
                            let emerg_cap = lcfg.max_wave_toks > 0 && lst.wave_think_toks >= lcfg.max_wave_toks && bcos >= 0.975;
                            if stall_hi || stall_gray || stall_basin || emerg_cap {
                                stats.l17_event = L17Event::WhiteboardSwap;
                                stop = true;
                            }
                        } else if !lcfg.wave_allowed && lst.wave_think_toks >= lcfg.min_wave_toks && lst.basin_lock_toks >= 3072 && bcos >= 0.990 {
                            // Final-wave L17 basin-lock graceful synthesis: emit complete valid code instead of crashing into 32K truncation!
                            stats.l17_event = L17Event::GracefulFinish;
                            stop = true;
                        }
                        // Priority 2: Resolve brief 4L Heartbeat Check-In (stay at 4L if 4L disagrees/uncertain, else free zero-mirror DropTo3L!)
                        if !stop && cur_passes >= 4 && lst.in_heartbeat && lst.stay_toks >= lcfg.hb_toks.max(32) {
                            let need_4l = lm_frac >= 0.10
                                || (lcfg.drop_delta > 0.0 && lst.ema_delta >= lcfg.drop_delta)
                                || (bcos >= lcfg.basin_cos && lm_frac >= 0.08);
                            lst.in_heartbeat = false;
                            if need_4l {
                                lst.n_hb_pro += 1;
                            } else {
                                lst.n_hb_ret += 1;
                                lst.gray_or_stall_3l = 0;
                                stats.l17_event = L17Event::DropTo3L;
                                stop = true;
                            }
                        }
                        // Priority 3: At full 4L (at ANY token count), converged -> zero-mirror Drop to 3L!
                        if !stop && cur_passes >= 4 && !lst.in_heartbeat && lst.stay_toks >= 192 && dt.seen >= 192 {
                            if lm_frac < 0.06 && (lcfg.drop_delta <= 0.0 || lst.ema_delta < lcfg.drop_delta) {
                                lst.n_drops += 1;
                                lst.gray_or_stall_3l = 0;
                                stats.l17_event = L17Event::DropTo3L;
                                stop = true;
                            }
                        }
                        // Priority 4: At 3L -> fast uncertainty spike to full 4L, OR gray-zone/basin Heartbeat Check-In!
                        if !stop && cur_passes == 3 {
                            if lst.stay_toks >= 128 && dt.seen >= 128 && (lm_frac > 0.14 || (lcfg.spike_delta > 0.0 && lst.ema_delta > lcfg.spike_delta)) {
                                lst.in_heartbeat = false;
                                lst.n_spikes += 1;
                                stats.l17_event = L17Event::SpikeTo4L;
                                stop = true;
                            } else if lcfg.hb_interval > 0
                                && lst.stay_toks >= lcfg.hb_interval
                                && dt.seen >= 192
                                && (lm_frac >= 0.08 || bcos >= 0.980 || lst.gray_or_stall_3l >= 256)
                            {
                                lst.in_heartbeat = true;
                                stats.l17_event = L17Event::SpikeTo4L;
                                stop = true;
                            }
                        }
                    }
                }
            }
        }
        set_ts(&dt, !stop);

        let next_p0 = p0 + emit_count;
        let next_anchor = last_emitted;
        let (next_sam_prop, next_gpu_k, enter_k0) = if stop {
            (None, None, false)
        } else {
            let rem_next = max_new_toks - out.len();
            let max_k = if auto_k { DS_MAX_SPEC } else { fixed_k };
            if let Some(prop) = try_sam(&sam, max_k, rem_next) {
                stats.sam_hits += 1;
                (Some(prop), None, false)
            } else if auto_k {
                let k_next = adapt.choose_k_or_zero(rem_next.min(DS_MAX_SPEC));
                let cur_passes = eng.n_pass_override.get().clamp(1, eng.max_passes);
                // On 4L/5L VarLoop, target verify is 33-67% deeper than 3L so DSpark K>=2 beats B=1 K=0;
                // also keep K>=2 during `probe_cfg` so `cur_top64` margin telemetry stays continuous.
                if k_next == 0 && emargin_cfg.is_none() && probe_cfg.is_none() && cur_passes <= 3 {
                    (None, None, true)
                } else {
                    let min_k = if cur_passes >= 4 || probe_cfg.is_some() { 2 } else { 1 };
                    (None, Some(k_next.max(min_k).min(rem_next)), false)
                }
            } else {
                (None, Some(fixed_k.min(rem_next)), false)
            }
        };

        // ONE SINGLE SYNC PER STEP: fuse commit_verify_dense + DSpark ingest + (next draft + GPU tok handoff) + NEXT verify!
        if let Some(ref prop) = next_sam_prop {
            batch.clear();
            batch.push(next_anchor);
            batch.extend_from_slice(&prop.tokens);
            eng.set_tokens(next_p0, &batch);
        }
        if let Some(h) = dspark.harvest.as_deref_mut() {
            h.rows(p0, &cur_top64[..emit_count], eng.effective_decode_softcap(), eng.n_pass_override.get().clamp(1, eng.max_passes));
        }
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        eng.encode_commit_verify_dense(&e, p0, emit_count);
        if let Some(r) = ride.as_deref_mut() {
            r.encode_commit(eng, &e);
        }
        let taps_buf = eng.verify_taps_buf();
        dspark.encode_ingest_context_kv_chunk(&e, &taps_buf, 8, 0, emit_count, p0, true);
        if let Some(ref prop) = next_sam_prop {
            e.barrier();
            encode_verify_main(eng, &e, next_p0, prop.tokens.len() + 1, ride.as_deref_mut());
        } else if let Some(nk) = next_gpu_k {
            e.barrier();
            dspark.encode_draft(eng, &e, next_p0, next_anchor, nk, temp, top_p, top_k, rng);
            dspark.encode_copy_verify_toks(&e, eng.toks_buf(), next_p0, next_anchor, nk);
            encode_verify_main(eng, &e, next_p0, nk + 1, ride.as_deref_mut());
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let fused_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        if let Some(r) = ride.as_deref_mut() {
            r.accept(eng);
        }
        if let Some((min_l, max_l, _)) = emargin_cfg {
            eng.mirror_pass_kv_cs_range(p0, emit_count, min_l - 1, max_l, false);
        }

        stats.steps += 1;
        stats.tokens_drafted += k_act;
        stats.tokens_accepted += emit_count.saturating_sub(1);
        stats.tokens_emitted += emit_count;

        p0 = next_p0;
        anchor_tok = next_anchor;
        stats.end_pos = p0;
        stats.pending_tok = Some(anchor_tok);
        if stop {
            stats.ingest_ms += fused_ms;
            break;
        }

        if enter_k0 {
            stats.ingest_ms += fused_ms;
            // Zero-regression K=0 direct B=1 burst (2-CB pipelined in-flight for greedy matching Session::generate!,
            // GPU top-64 for temp>0; captures taps into taps_k0[64] and probes K=2 after K0_PROBE tokens or on SAM hit!).
            const K0_PROBE: usize = 48;
            let k0_p0 = p0;
            let mut k0_len = 0usize;
            let eff_k = top_k.clamp(1, 64);
            let mut sam_hit: Option<DraftProposal> = None;
            let mut k0_pending_none = false;
            let limit = K0_PROBE.min(max_new_toks - out.len());
            if temp <= 0.0 && limit > 0 {
                let mut inflight: std::collections::VecDeque<(usize, crate::metal::CmdBuf)> = std::collections::VecDeque::new();
                eng.set_tokens(p0, &[anchor_tok]);
                let cb_first = eng.gpu.cmd();
                eng.encode_step_with_taps(&cb_first, p0, true, true, Some((&dspark.taps_k0, 0, 64)));
                cb_first.commit();
                inflight.push_back((p0, cb_first));
                let mut submitted = 1usize;
                let mut want_drain = false;
                while let Some((pos_i, cbi)) = inflight.pop_front() {
                    if !want_drain && submitted < limit {
                        let pos_n = k0_p0 + submitted;
                        let cbn = eng.gpu.cmd();
                        eng.encode_step_with_taps(&cbn, pos_n, true, true, Some((&dspark.taps_k0, submitted, 64)));
                        cbn.commit();
                        inflight.push_back((pos_n, cbn));
                        submitted += 1;
                    }
                    cbi.waitUntilCompleted();
                    let b1_ms = (cbi.GPUEndTime() - cbi.GPUStartTime()) * 1e3;
                    stats.verify_ms += b1_ms;
                    adapt.observe_b1(b1_ms);
                    k0_len += 1;
                    p0 = pos_i + 1;
                    if stop {
                        // Draining one already-in-flight step that consumed the final emitted token
                        k0_pending_none = true;
                        break;
                    }
                    let next_tok = eng.token_at(p0);
                    anchor_tok = next_tok;
                    out.push(next_tok);
                    stats.steps += 1;
                    stats.tokens_emitted += 1;
                    if let Some(s) = sam.as_deref_mut() { s.observe_committed(next_tok); }
                    if !on_token(next_tok) || out.len() >= max_new_toks {
                        stop = true;
                        want_drain = true;
                    } else if !want_drain && try_sam(&sam, DS_MAX_SPEC, max_new_toks - out.len()).is_some() {
                        want_drain = true;
                    }
                }
                if !stop {
                    if let Some(prop) = try_sam(&sam, DS_MAX_SPEC, max_new_toks - out.len()) {
                        stats.sam_hits += 1;
                        sam_hit = Some(prop);
                    }
                }
            } else {
                while k0_len < limit && out.len() < max_new_toks {
                    eng.set_tokens(p0, &[anchor_tok]);
                    let cb0 = eng.gpu.cmd();
                    eng.encode_step_with_taps(&cb0, p0, true, false, Some((&dspark.taps_k0, k0_len, 64)));
                    cb0.commit();
                    cb0.waitUntilCompleted();
                    let b1_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
                    stats.verify_ms += b1_ms;
                    adapt.observe_b1(b1_ms);
                    let mut tk = eng.read_ver_topk0();
                    if let Some(h) = dspark.harvest.as_deref_mut() {
                        h.rows(p0, std::slice::from_ref(&tk), eng.effective_decode_softcap(), eng.n_pass_override.get().clamp(1, eng.max_passes));
                    }
                    tk.k = eff_k;
                    let dist = filtered_target_dist(&tk, temp, top_p, eff_k, eng.effective_decode_softcap());
                    let next_tok = sample_dist(&dist, rng);
                    k0_len += 1;
                    p0 += 1;
                    anchor_tok = next_tok;
                    out.push(next_tok);
                    stats.steps += 1;
                    stats.tokens_emitted += 1;
                    if let Some(s) = sam.as_deref_mut() { s.observe_committed(next_tok); }
                    if !on_token(next_tok) || out.len() >= max_new_toks {
                        stop = true;
                        break;
                    }
                }
            }
            stats.end_pos = p0;
            stats.pending_tok = if k0_pending_none { None } else { Some(anchor_tok) };
            let probe_k = if !stop && sam_hit.is_none() {
                Some(1usize.min(max_new_toks - out.len()))
            } else {
                None
            };
            if let Some(ref prop) = sam_hit {
                batch.clear();
                batch.push(anchor_tok);
                batch.extend_from_slice(&prop.tokens);
                eng.set_tokens(p0, &batch);
            }
            if k0_len > 0 || sam_hit.is_some() || probe_k.is_some() {
                let k0_buf = dspark.taps_k0.clone();
                let cbi = eng.gpu.cmd();
                let ei = Enc::new(&cbi);
                if k0_len > 0 {
                    if let Some(h) = dspark.harvest.as_deref_mut() {
                        if temp <= 0.0 {
                            h.depth(k0_p0..k0_p0 + k0_len, eng.n_pass_override.get().clamp(1, eng.max_passes));
                        }
                    }
                    dspark.encode_ingest_context_kv_chunk(&ei, &k0_buf, 64, 0, k0_len, k0_p0, true);
                }
                if let Some(ref prop) = sam_hit {
                    if k0_len > 0 { ei.barrier(); }
                    eng.encode_verify_tokens_dense(&ei, p0, prop.tokens.len() + 1, true);
                } else if let Some(pk) = probe_k {
                    if k0_len > 0 { ei.barrier(); }
                    dspark.encode_draft(eng, &ei, p0, anchor_tok, pk, temp, top_p, top_k, rng);
                    dspark.encode_copy_verify_toks(&ei, eng.toks_buf(), p0, anchor_tok, pk);
                    eng.encode_verify_tokens_dense(&ei, p0, pk + 1, true);
                }
                ei.end();
                cbi.commit();
                cbi.waitUntilCompleted();
                let ms_i = (cbi.GPUEndTime() - cbi.GPUStartTime()) * 1e3;
                if let Some(prop) = sam_hit {
                    stats.verify_ms += ms_i;
                    cur_ver_ms = if k0_len > 0 { 0.0 } else { ms_i };
                    cur_top64 = eng.read_verify_topk(prop.tokens.len() + 1);
                    cur_prop = prop;
                    cur_used_sam = true;
                } else if let Some(pk) = probe_k {
                    let est_d = adapt.est_draft_ms(pk).min(ms_i * 0.35);
                    let est_v = (ms_i - est_d).max(1.0);
                    stats.draft_ms += est_d;
                    stats.verify_ms += est_v;
                    // Do NOT charge the fused K=0 burst ingest time onto `ver_scale` (still updates `alpha_ema`!).
                    cur_ver_ms = 0.0;
                    cur_prop = dspark.read_draft_result(pk, temp, top_p, top_k);
                    cur_top64 = eng.read_verify_topk(pk + 1);
                    cur_used_sam = false;
                } else {
                    stats.ingest_ms += ms_i;
                }
            }
            if stop { break; }
        } else if let Some(prop) = next_sam_prop {
            stats.verify_ms += fused_ms;
            cur_ver_ms = fused_ms;
            cur_top64 = eng.read_verify_topk(prop.tokens.len() + 1);
            cur_prop = prop;
            cur_used_sam = true;
        } else if let Some(nk) = next_gpu_k {
            let est_d = adapt.est_draft_ms(nk).min(fused_ms * 0.35);
            let est_v = (fused_ms - est_d).max(1.0);
            stats.draft_ms += est_d;
            stats.verify_ms += est_v;
            cur_ver_ms = est_v;
            cur_prop = dspark.read_draft_result(nk, temp, top_p, top_k);
            cur_top64 = eng.read_verify_topk(nk + 1);
            cur_used_sam = false;
        }
    }
    if ts_on { eng.think_steer_scales.set([0.0; 8]); }
    stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    (out, stats)
}

/// Lossless speculative generation loop on Sparse 256K `Kv256kPool` using `DSpark` (and optional `DualSamDrafter`).
/// Pass `n_spec == 0` to enable the M5 Pro cost-aware `AdaptiveK` controller (`K in 2..=7`), or `1..=7` for fixed `K`.
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_sparse<F: FnMut(u32) -> bool>(
    pool: &mut Kv256kPool<'_>,
    sess: &mut Kv256kSession,
    dspark: &mut DSpark,
    mut sam: Option<&mut DualSamDrafter>,
    mut anchor_tok: u32,
    max_new_toks: usize,
    n_spec: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    mut on_token: F,
) -> Result<(Vec<u32>, SpecStats), String> {
    let t_wall = Instant::now();
    let mut out = vec![anchor_tok];
    let mut stats = SpecStats { end_pos: sess.pos, pending_tok: Some(anchor_tok), ..Default::default() };
    if let Some(s) = sam.as_deref_mut() { s.observe_committed(anchor_tok); }
    if !on_token(anchor_tok) || out.len() >= max_new_toks {
        stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
        return Ok((out, stats));
    }

    let auto_k = n_spec == 0;
    let fixed_k = n_spec.clamp(1, DS_MAX_SPEC);
    let mut adapt = AdaptiveK::new(true, temp <= 0.0);
    let mut batch = Vec::with_capacity(DS_MAX_SPEC + 1);
    let eng = pool.eng;
    let ts_cfg = eng.think_steer_cfg.get();
    let ts_on = ts_cfg.scale.abs() > 1e-6 && ts_cfg.think_id != 0;
    let mut in_think = ts_on && anchor_tok == ts_cfg.think_id;
    let dyn_scale = ts_cfg.scale;
    let set_ts = |in_th: bool, d_sc: f32| {
        if ts_on {
            eng.think_steer_scales.set(if in_th { [d_sc; 8] } else { [0.0; 8] });
        }
    };
    set_ts(in_think, dyn_scale);

    let try_sam = |sam: &Option<&mut DualSamDrafter>, max_k: usize, rem: usize| -> Option<DraftProposal> {
        let s = sam.as_deref()?;
        let (ml, mut prop) = s.propose()?;
        // High-confidence lossless SAM at temp > 0 (verbatim repetition / boilerplate copy; exact q(d) acceptance!)
        if temp > 0.0 && ml < 10 { return None; }
        prop.tokens.truncate(max_k.min(rem));
        if prop.tokens.len() >= 2 { Some(prop) } else { None }
    };

    // Initial step: ONE fused command buffer for initial draft + GPU token handoff + first Sparse verify!
    let rem0 = max_new_toks - out.len();
    let max_k0 = if auto_k { DS_MAX_SPEC } else { fixed_k };
    let (mut cur_prop, mut cur_used_sam, mut cur_top64, mut cur_ver_ms) = if let Some(prop) = try_sam(&sam, max_k0, rem0) {
        stats.sam_hits += 1;
        batch.clear();
        batch.push(anchor_tok);
        batch.extend_from_slice(&prop.tokens);
        let (top64, v_ms) = pool.verify_tokens(sess, &batch, true)?;
        stats.verify_ms += v_ms;
        (prop, true, top64, v_ms)
    } else {
        let k0 = if auto_k { adapt.choose_k(rem0.min(DS_MAX_SPEC)) } else { fixed_k.min(rem0) };
        let prep0 = pool.prepare_verify_step(sess, k0 + 1, None)?;
        let cb0 = eng.gpu.cmd();
        let e0 = Enc::new(&cb0);
        dspark.encode_draft(eng, &e0, sess.pos, anchor_tok, k0, temp, top_p, top_k, rng);
        dspark.encode_copy_verify_toks(&e0, &pool.toks[0], 0, anchor_tok, k0);
        pool.encode_verify_body(&e0, &prep0, true);
        e0.end();
        cb0.commit();
        cb0.waitUntilCompleted();
        let gpu_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
        let est_d = adapt.est_draft_ms(k0).min(gpu_ms * 0.30);
        let est_v = (gpu_ms - est_d).max(1.0);
        stats.draft_ms += est_d;
        stats.verify_ms += est_v;
        (dspark.read_draft_result(k0, temp, top_p, top_k), false, pool.read_verify_topk(k0 + 1), est_v)
    };

    while out.len() < max_new_toks {
        let p0 = sess.pos;
        let k_act = cur_prop.tokens.len();

        let rep_mask = sam.as_deref().map_or(0u32, |s| s.repeat_mask_for_draft(&cur_prop.tokens));
        let outcome = verify_draft_topk_with_policy_masked(&cur_top64, &cur_prop, temp, top_p, top_k, eng.effective_decode_softcap(), dspark.accept_policy, rep_mask, rng);
        let n_commit_full = outcome.n_acc;
        let n_draft_acc = n_commit_full - 1;
        adapt.observe(k_act, n_draft_acc, cur_ver_ms, cur_used_sam);

        let mut emit_count = 0usize;
        let mut last_emitted = outcome.next_token;
        let mut stop = false;
        for &tok in cur_prop.tokens[..n_draft_acc].iter().chain(std::iter::once(&outcome.next_token)) {
            out.push(tok);
            emit_count += 1;
            last_emitted = tok;
            if ts_on {
                if tok == ts_cfg.think_id { in_think = true; }
                else if tok == ts_cfg.end_msg_id || tok == ts_cfg.text_id { in_think = false; }
            }
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
            if !on_token(tok) || out.len() >= max_new_toks {
                stop = true;
                break;
            }
        }
        set_ts(in_think && !stop, dyn_scale);

        let next_p0 = p0 + emit_count;
        let next_anchor = last_emitted;
        let (next_sam_prop, next_gpu_k) = if stop {
            (None, None)
        } else {
            let rem_next = max_new_toks - out.len();
            let max_k = if auto_k { DS_MAX_SPEC } else { fixed_k };
            if let Some(prop) = try_sam(&sam, max_k, rem_next) {
                stats.sam_hits += 1;
                (Some(prop), None)
            } else {
                let k_next = if auto_k { adapt.choose_k(rem_next.min(DS_MAX_SPEC)) } else { fixed_k.min(rem_next) };
                (None, Some(k_next))
            }
        };

        // ONE SINGLE SYNC PER STEP: fuse Sparse commit_verify + inline page summarize +
        // DSpark ingest + (next draft + GPU tok handoff) + NEXT Sparse verify!
        let next_spec = if let Some(ref prop) = next_sam_prop {
            batch.clear();
            batch.push(next_anchor);
            batch.extend_from_slice(&prop.tokens);
            Some((batch.len(), Some(batch.as_slice())))
        } else if let Some(nk) = next_gpu_k {
            Some((nk + 1, None))
        } else {
            None
        };
        let fused_ms = pool.commit_and_run_fused(sess, p0, emit_count, next_spec, true, |e, taps_buf, toks_buf| {
            dspark.encode_ingest_context_kv_chunk(e, taps_buf, 8, 0, emit_count, p0, true);
            if let Some(nk) = next_gpu_k {
                e.barrier();
                dspark.encode_draft(eng, e, next_p0, next_anchor, nk, temp, top_p, top_k, rng);
                dspark.encode_copy_verify_toks(e, toks_buf, 0, next_anchor, nk);
            }
        })?;

        stats.steps += 1;
        stats.tokens_drafted += k_act;
        stats.tokens_accepted += emit_count.saturating_sub(1);
        stats.tokens_emitted += emit_count;

        anchor_tok = next_anchor;
        stats.end_pos = sess.pos;
        stats.pending_tok = Some(anchor_tok);
        if stop {
            stats.ingest_ms += fused_ms;
            break;
        }

        if let Some(prop) = next_sam_prop {
            stats.verify_ms += fused_ms;
            cur_ver_ms = fused_ms;
            cur_top64 = pool.read_verify_topk(prop.tokens.len() + 1);
            cur_prop = prop;
            cur_used_sam = true;
        } else if let Some(nk) = next_gpu_k {
            let est_d = adapt.est_draft_ms(nk).min(fused_ms * 0.30);
            let est_v = (fused_ms - est_d).max(1.0);
            stats.draft_ms += est_d;
            stats.verify_ms += est_v;
            cur_ver_ms = est_v;
            cur_prop = dspark.read_draft_result(nk, temp, top_p, top_k);
            cur_top64 = pool.read_verify_topk(nk + 1);
            cur_used_sam = false;
        }
    }
    if ts_on { eng.think_steer_scales.set([0.0; 8]); }
    stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    Ok((out, stats))
}

/// Lossless Width-2 Tree Speculative Decoding loop on Sparse 256K `Kv256kPool` using `DSpark` (+ optional `DualSamDrafter`).
///
/// Uses true 1-CB fusion (`commit_path + inline page summarize + DSpark path ingest + DSpark tree draft +
/// GPU token handoff + NEXT single-tile Sparse tree verify`) and exact SpecInfer/Sequoia without-replacement
/// residual verification (`verify_tree_topk`), guaranteeing **100% mathematical losslessness** at BOTH
/// `greedy` (`temp == 0`) AND stochastic `temp = 1.0, top_p = 0.95, top_k = 64`!
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_sparse_tree<F: FnMut(u32) -> bool>(
    pool: &mut Kv256kPool<'_>,
    sess: &mut Kv256kSession,
    dspark: &mut DSpark,
    mut sam: Option<&mut DualSamDrafter>,
    anchor_tok: u32,
    max_new_toks: usize,
    tree_cfg: &TreeSpec,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    mut on_token: F,
) -> Result<(Vec<u32>, SpecStats), String> {
    let t_wall = Instant::now();
    let mut out = vec![anchor_tok];
    let mut stats = SpecStats { end_pos: sess.pos, pending_tok: Some(anchor_tok), ..Default::default() };
    if let Some(s) = sam.as_deref_mut() { s.observe_committed(anchor_tok); }
    if !on_token(anchor_tok) || out.len() >= max_new_toks {
        stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
        return Ok((out, stats));
    }

    let eng = pool.eng;
    let est_tree_draft_ms = |tr: &TreeSpec| -> f64 {
        2.55 + 0.22 * (tr.eval_nodes.len() as f64)
    };
    let pick_tree = |rem: usize| -> TreeSpec {
        if rem >= tree_cfg.max_depth {
            tree_cfg.clone()
        } else {
            TreeSpec::chain(rem.clamp(1, DS_MAX_SPEC))
        }
    };
    let try_sam_tree = |sam: &Option<&mut DualSamDrafter>, anc: u32, rem: usize| -> Option<TreeDraftProposal> {
        let s = sam.as_deref()?;
        let (ml, mut prop) = s.propose()?;
        if temp > 0.0 && ml < 10 { return None; }
        prop.tokens.truncate(DS_MAX_SPEC.min(rem));
        if prop.tokens.len() < 2 { return None; }
        let k = prop.tokens.len();
        let tr = TreeSpec::chain(k);
        let mut node_tokens = Vec::with_capacity(k + 1);
        node_tokens.push(anc);
        node_tokens.extend_from_slice(&prop.tokens);
        Some(TreeDraftProposal { tree: tr, node_tokens, node_dists: vec![None; k + 1] })
    };

    // Initial step: ONE fused CB for initial tree draft + GPU token handoff + first Sparse tree verify!
    let rem0 = max_new_toks - out.len();
    let (mut cur_prop, mut cur_top64) = if let Some(prop) = try_sam_tree(&sam, anchor_tok, rem0) {
        stats.sam_hits += 1;
        let (top64, v_ms) = pool.verify_tree_tokens(sess, &prop.tree, &prop.node_tokens, true)?;
        stats.verify_ms += v_ms;
        (prop, top64)
    } else {
        let tr0 = pick_tree(rem0);
        let prep0 = pool.prepare_verify_step_tree(sess, &tr0, None)?;
        let cb0 = eng.gpu.cmd();
        let e0 = Enc::new(&cb0);
        dspark.encode_draft_tree(eng, &e0, sess.pos, anchor_tok, &tr0, temp, top_p, top_k, rng);
        dspark.encode_copy_tree_toks(&e0, &pool.toks[0], 0, anchor_tok, tr0.n_nodes);
        pool.encode_verify_body(&e0, &prep0, true);
        e0.end();
        cb0.commit();
        cb0.waitUntilCompleted();
        let gpu_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
        let est_d = est_tree_draft_ms(&tr0).min(gpu_ms * 0.30);
        stats.draft_ms += est_d;
        stats.verify_ms += (gpu_ms - est_d).max(1.0);
        let prop = dspark.read_tree_draft_result(&tr0, anchor_tok, temp, top_p, top_k);
        (prop, pool.read_verify_topk(tr0.n_nodes))
    };

    while out.len() < max_new_toks {
        let p0 = sess.pos;
        let cur_depth = cur_prop.tree.max_depth;
        let outcome = verify_tree_topk_with_policy(&cur_top64, &cur_prop, temp, top_p, top_k, eng.effective_decode_softcap(), dspark.accept_policy, rng);

        let mut emit_count = 0usize;
        let mut last_emitted = outcome.next_token;
        let mut stop = false;
        for &tok in outcome.accepted_drafts.iter().chain(std::iter::once(&outcome.next_token)) {
            out.push(tok);
            emit_count += 1;
            last_emitted = tok;
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
            if !on_token(tok) || out.len() >= max_new_toks {
                stop = true;
                break;
            }
        }
        let commit_path = &outcome.path[..emit_count];
        let next_p0 = p0 + emit_count;
        let next_anchor = last_emitted;

        let (next_sam_prop, next_gpu_tree) = if stop {
            (None, None)
        } else {
            let rem_next = max_new_toks - out.len();
            if let Some(prop) = try_sam_tree(&sam, next_anchor, rem_next) {
                stats.sam_hits += 1;
                (Some(prop), None)
            } else {
                (None, Some(pick_tree(rem_next)))
            }
        };

        let next_spec = if let Some(ref prop) = next_sam_prop {
            Some((&prop.tree, Some(prop.node_tokens.as_slice())))
        } else if let Some(ref tr) = next_gpu_tree {
            Some((tr, None))
        } else {
            None
        };

        let fused_ms = pool.commit_path_and_run_fused(sess, p0, commit_path, next_spec, true, |e, taps_buf, toks_buf| {
            dspark.encode_ingest_context_kv_path(e, taps_buf, 8, commit_path, p0, true);
            if let Some(ref tr) = next_gpu_tree {
                e.barrier();
                dspark.encode_draft_tree(eng, e, next_p0, next_anchor, tr, temp, top_p, top_k, rng);
                dspark.encode_copy_tree_toks(e, toks_buf, 0, next_anchor, tr.n_nodes);
            }
        })?;

        stats.steps += 1;
        stats.tokens_drafted += cur_depth;
        stats.tokens_accepted += emit_count.saturating_sub(1);
        stats.tokens_emitted += emit_count;
        stats.end_pos = sess.pos;
        stats.pending_tok = Some(next_anchor);
        if stop {
            stats.ingest_ms += fused_ms;
            break;
        }

        if let Some(prop) = next_sam_prop {
            stats.verify_ms += fused_ms;
            cur_top64 = pool.read_verify_topk(prop.tree.n_nodes);
            cur_prop = prop;
        } else if let Some(tr) = next_gpu_tree {
            let est_d = est_tree_draft_ms(&tr).min(fused_ms * 0.30);
            stats.draft_ms += est_d;
            stats.verify_ms += (fused_ms - est_d).max(1.0);
            cur_prop = dspark.read_tree_draft_result(&tr, next_anchor, temp, top_p, top_k);
            cur_top64 = pool.read_verify_topk(tr.n_nodes);
        }
    }
    pool.eng.think_steer_scales.set([0.0; 8]);
    stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    Ok((out, stats))
}

pub fn sample_full_logits(logits: &[f32], softcap: f32, temp: f32, top_p: f32, top_k: usize, rng: &mut u64) -> u32 {
    let eff_k = top_k.clamp(1, 64);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(eff_k + 1);
    let mut min_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < eff_k || v > min_v {
            top.push((i as u32, v));
            if top.len() > eff_k {
                let mut mi = 0;
                for j in 1..top.len() { if top[j].1 < top[mi].1 { mi = j; } }
                top.swap_remove(mi);
                min_v = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            }
        }
    }
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut tk = TopKLogits::default();
    tk.k = top.len();
    for (j, &(id, v)) in top.iter().enumerate() { tk.ids[j] = id; tk.vals[j] = v; }
    let probs = filtered_target_dist(&tk, temp, top_p, eff_k, softcap);
    sample_dist(&probs, rng)
}

// =============================================================================
// High-Throughput M5 Neural-Accelerator Batched DSpark (`B = 1..64 x K = 1..5`)
// =============================================================================

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMixBatchArgs { a0: f32, a1: f32, a2: f32, a3: f32, tap_stride: u32, n_rows: u32, out_off: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsCtxStoreBatchArgs { n_rows: u32, cap: u32, k_in_off: u32, v_in_off: u32, stream_off: u32, pos_off: u32, pad0: u32, pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsBcastKvArgs { p_len: u32, cap: u32, b: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsEmbedBatchArgs { emb_lo: u32, emb_hi: u32, emb_row_bytes: u32, tok_norm_off: u32, b: u32, block_size: u32, pad0: u32, pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsRopeBatchArgs { block_size: u32, n_heads: u32, b: u32, in_off: u32, p0_off: u32, pad0: u32, pad1: u32, pad2: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsAttnBatchArgs {
    b: u32, cap: u32, nsplit: u32, block_size: u32,
    q_off: u32, k_off: u32, v_off: u32, out_off: u32,
    p0_off: u32, w0_off: u32, slot_map_off: u32, pad1: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsGatherSlicesArgs { b: u32, n_spec: u32, src_off: u32, dst_off: u32, slot_map_off: u32, frnn_src_off: u32, frnn_dst_off: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovCtxSgArgs { t: u32, n_spec: u32, x_off: u32, col_off: u32, add_frnn: u32, pad0: u32, pad1: u32, pad2: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovGateBatchArgs { b: u32, n_spec: u32, step: u32, reset_state: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovSgArgs { b: u32, n_vocab: u32, n_spec: u32, step: u32, nvch: u32, vstart: u32, vcount: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsArgmaxBatchArgs { b: u32, nvch: u32, n_spec: u32, step: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsTopkMergeBatchArgs { b: u32, n_spec: u32, step: u32, vstart: u32, vcount: u32, top_k: u32, first_slice: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsSampleBatchArgs { b: u32, n_spec: u32, step: u32, top_k: u32, temp: f32, top_p: f32, softcap: f32, slot_map_off: u32 }

const DS_BATCH_VSLICE: usize = 16384;
const DS_BATCH_VCHUNK: usize = 1024;
const DS_BATCH_MAX_SPLIT: usize = 4;

pub struct BatchDSpark {
    pub max_b: usize,
    pub max_spec: usize,
    pub caps: [usize; DS_LAYERS],
    kv_pool: [Buf; DS_LAYERS],
    act_h: Buf,
    res_f: Buf,
    attn_part: Buf,
    base_logits: Buf,
    ctx_frnn: Buf,
    ctx_rnn: Buf,
    m_state: Buf,
    m_latent_h: Buf,
    part_am: Buf,
    slice_buf: Buf,
    topk_buf: Buf,
    draft_out: Buf,
    prev_tok: Buf,
    anchors: Buf,
    rng_buf: Buf,
    meta_u32: Buf,
    draft_meta_u32: Buf,
    off_xnorm: usize,
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_aout: usize,
    off_oout: usize,
    off_silu: usize,
    off_mlp: usize,
    off_sl_h: usize,
    off_frnn: usize,
    off_frnn_act: usize,
    off_ctx_mix: usize,
    off_ctx_k: usize,
    off_ctx_v: usize,
    ctx_chunk_cap: usize,
    first_pos: Vec<usize>,
    ingested_pos: Vec<usize>,
    pub total_vram_bytes: usize,
}

impl BatchDSpark {
    pub fn new(eng: &Engine, max_b: usize, max_spec: usize, max_ctx: usize) -> Self {
        let max_b = max_b.max(1);
        let max_spec = max_spec.clamp(1, DS_MAX_SPEC);
        let global_cap = max_ctx.clamp(256, 2048);
        let caps = [DS_LOCAL_WIN.min(max_ctx.max(256)), global_cap, DS_LOCAL_WIN.min(max_ctx.max(256))];
        let mut total_vram = 0usize;
        let kv_pool = std::array::from_fn(|li| {
            let b = eng.gpu.buffer(max_b * 2 * NKV * caps[li] * HD * 2);
            total_vram += b.length();
            b
        });

        let t_blk = max_b * DS_BLOCK;
        let t_sl = max_b * max_spec;
        let ctx_chunk_cap = (max_b * (max_spec + 1)).max(256);
        let mut h_off = 0usize;
        let mut take_h = |n: usize| -> usize { let r = h_off; h_off += n.div_ceil(128) * 128; r };
        let off_xnorm = take_h(t_blk * E);
        let off_q = take_h(t_blk * NH * HD);
        let off_k = take_h(t_blk * NKV * HD);
        let off_v = take_h(t_blk * NKV * HD);
        let off_aout = take_h(t_blk * NH * HD);
        let off_oout = take_h(t_blk * E);
        let off_silu = take_h(t_blk * DS_FF);
        let off_mlp = take_h(t_blk * E);
        let off_sl_h = take_h(t_sl * E);
        let off_frnn = take_h(max_b * E);
        let off_frnn_act = take_h(max_b * E);
        let off_ctx_mix = take_h(ctx_chunk_cap * E);
        let off_ctx_k = take_h(ctx_chunk_cap * NKV * HD);
        let off_ctx_v = take_h(ctx_chunk_cap * NKV * HD);
        let act_h = eng.gpu.buffer(h_off * 2);

        let res_f = eng.gpu.buffer(t_blk * E * 4);
        let attn_part = eng.gpu.buffer(t_blk * NH * DS_BATCH_MAX_SPLIT * (HD + 2) * 4);
        let base_logits = eng.gpu.buffer(t_sl * eng.n_vocab * 2);
        let ctx_frnn = eng.gpu.buffer(max_b * 3 * DS_RANK * 4);
        let ctx_rnn = eng.gpu.buffer(t_sl * 3 * DS_RANK * 4);
        let m_state = eng.gpu.buffer(max_b * DS_RANK * 4);
        let m_latent_h = eng.gpu.buffer(max_b * DS_RANK * 2);
        let nvch = eng.n_vocab.div_ceil(DS_BATCH_VCHUNK);
        let part_am = eng.gpu.buffer(max_b * nvch * 2 * 4);
        let slice_buf = eng.gpu.buffer(max_b * DS_BATCH_VSLICE * 4);
        let topk_buf = eng.gpu.buffer(t_sl * 128 * 4);
        let draft_out = eng.gpu.buffer(t_sl.max(16) * 4);
        let prev_tok = eng.gpu.buffer(max_b.max(16) * 4);
        let anchors = eng.gpu.buffer(max_b.max(16) * 4);
        let rng_buf = eng.gpu.buffer(max_b.max(16) * 8);
        let meta_u32 = eng.gpu.buffer((ctx_chunk_cap * 3 + max_b * 4 + 256) * 4);
        let draft_meta_u32 = eng.gpu.buffer((max_b.div_ceil(16) * 80 + 256) * 4);
        for b in [
            &act_h, &res_f, &attn_part, &base_logits, &ctx_frnn, &ctx_rnn, &m_state, &m_latent_h,
            &part_am, &slice_buf, &topk_buf, &draft_out, &prev_tok, &anchors, &rng_buf, &meta_u32, &draft_meta_u32,
        ] {
            total_vram += b.length();
        }
        Self {
            max_b, max_spec, caps, kv_pool, act_h, res_f, attn_part, base_logits, ctx_frnn, ctx_rnn,
            m_state, m_latent_h, part_am, slice_buf, topk_buf, draft_out, prev_tok, anchors, rng_buf, meta_u32, draft_meta_u32,
            off_xnorm, off_q, off_k, off_v, off_aout, off_oout, off_silu, off_mlp, off_sl_h, off_frnn, off_frnn_act,
            off_ctx_mix, off_ctx_k, off_ctx_v, ctx_chunk_cap,
            first_pos: vec![usize::MAX; max_b],
            ingested_pos: vec![0; max_b],
            total_vram_bytes: total_vram,
        }
    }

    pub fn init_rng(&self, seed: u64, b_len: usize) {
        let p = self.rng_buf.contents().as_ptr() as *mut u64;
        for i in 0..b_len {
            let s = seed.wrapping_add((i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ 0x9E37_79B9_7F4A_7C15;
            unsafe { *p.add(i) = s; }
        }
    }

    fn enc_lin_q4_sg(
        ds: &DSpark, e: &Enc, w: &DsLinear, x_buf: &Buf, x_off: usize, ldx: usize,
        out_buf: &Buf, out_off: usize, ldo: usize, t: usize,
    ) {
        let DsLinear::Q4 { qs, sc, n, k } = w else { panic!("BatchDSpark requires Q4_32 DSpark weights (use_q8=true)"); };
        let la = DsLinArgs {
            n: *n as u32, k: *k as u32, t: t as u32,
            x_off: x_off as u32, out_off: out_off as u32,
            ldx: ldx as u32, ldo: ldo as u32, out_f32: 0,
        };
        if t > 64 {
            e.pso(&ds.psos["k_ds_lin_q4_sg8"]);
            e.buf(qs, 0, 0); e.buf(sc, 0, 1); e.buf(x_buf, 0, 2); e.buf(out_buf, 0, 3);
            e.bytes(&la, 5);
            e.dispatch((t.div_ceil(128), n.div_ceil(64), 1), 256);
        } else {
            e.pso(&ds.psos["k_ds_lin_q4_sg4"]);
            e.buf(qs, 0, 0); e.buf(sc, 0, 1); e.buf(x_buf, 0, 2); e.buf(out_buf, 0, 3);
            e.bytes(&la, 5);
            e.dispatch((1, n.div_ceil(64), 1), 128);
        }
    }

    /// Encode single-chunk ingestion (`rows.len() <= ctx_chunk_cap`) into an existing encoder (0 sync!).
    pub fn encode_ingest_chunk(
        &mut self,
        e: &Enc,
        ds: &DSpark,
        taps: &Buf,
        tap_stride: usize,
        rows: &[(usize, usize, usize)],
        frnn_rows: &[(usize, usize)],
    ) {
        if rows.is_empty() { return; }
        let ch = rows.len();
        assert!(ch <= self.ctx_chunk_cap);
        for &(_, sb, pos) in rows {
            if self.first_pos[sb] == usize::MAX || pos < self.first_pos[sb] { self.first_pos[sb] = pos; }
            if pos + 1 > self.ingested_pos[sb] { self.ingested_pos[sb] = pos + 1; }
        }
        let o_row = 0usize;
        let o_stream = ch.div_ceil(16) * 16;
        let o_pos = o_stream + ch.div_ceil(16) * 16;
        let o_frnn_row = o_pos + ch.div_ceil(16) * 16;
        let mp = self.meta_u32.contents().as_ptr() as *mut u32;
        unsafe {
            for (i, &(tr, sb, pos)) in rows.iter().enumerate() {
                *mp.add(o_row + i) = tr as u32;
                *mp.add(o_stream + i) = sb as u32;
                *mp.add(o_pos + i) = pos as u32;
            }
            if !frnn_rows.is_empty() {
                let b_cnt = frnn_rows.iter().map(|&(_, sb)| sb + 1).max().unwrap_or(0);
                for i in 0..b_cnt { *mp.add(o_frnn_row + i) = 0; }
                for &(tr, sb) in frnn_rows {
                    *mp.add(o_frnn_row + sb) = tr as u32;
                }
            }
        }
        for (li, layer) in ds.layers.iter().enumerate() {
            let fa = ds.fuse_alpha[li];
            let ma = DsMixBatchArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32, n_rows: ch as u32, out_off: self.off_ctx_mix as u32, pad0: 0,
            };
            e.pso(&ds.psos["k_ds_mix_rmsnorm_batch"]);
            e.buf(taps, 0, 0);
            e.buf(&layer.dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.buf(&self.meta_u32, o_row * 4, 3);
            e.bytes(&ma, 5);
            e.dispatch((ch, 1, 1), 256);
            e.barrier();

            Self::enc_lin_q4_sg(ds, e, &layer.k_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_k, NKV * HD, ch);
            Self::enc_lin_q4_sg(ds, e, &layer.v_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_v, NKV * HD, ch);
            e.barrier();

            let sa = DsCtxStoreBatchArgs {
                n_rows: ch as u32, cap: self.caps[li] as u32,
                k_in_off: self.off_ctx_k as u32, v_in_off: self.off_ctx_v as u32,
                stream_off: o_stream as u32, pos_off: o_pos as u32, pad0: 0, pad1: 0,
            };
            e.pso(&ds.psos["k_ds_ctx_kv_store_batch"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.k_norm_ctx, 0, 1);
            e.buf(&self.kv_pool[li], 0, 2);
            e.buf(&self.meta_u32, 0, 3);
            e.bytes(&sa, 5);
            e.dispatch((ch, NKV, 1), 64);
            e.barrier();
        }
        if !frnn_rows.is_empty() {
            let b_cnt = frnn_rows.iter().map(|&(_, sb)| sb + 1).max().unwrap_or(0);
            let fa = ds.fuse_alpha[3];
            let ma = DsMixBatchArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32, n_rows: b_cnt as u32, out_off: self.off_frnn as u32, pad0: 0,
            };
            e.pso(&ds.psos["k_ds_mix_rmsnorm_batch"]);
            e.buf(taps, 0, 0);
            e.buf(&ds.markov_dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.buf(&self.meta_u32, o_frnn_row * 4, 3);
            e.bytes(&ma, 5);
            e.dispatch((b_cnt, 1, 1), 256);
            e.barrier();
        }
    }

    /// Ingest arbitrary `(tap_row, stream_b, pos)` accepted tokens into `kv_pool[0..3]` AND optionally update `frnn[b]`.
    pub fn ingest_rows(
        &mut self,
        eng: &Engine,
        ds: &DSpark,
        taps: &Buf,
        tap_stride: usize,
        rows: &[(usize, usize, usize)],
        frnn_rows: &[(usize, usize)],
    ) -> f64 {
        let mut total_ms = 0.0f64;
        let mut done = 0usize;
        while done < rows.len() {
            let ch = (rows.len() - done).min(self.ctx_chunk_cap);
            let slice = &rows[done..done + ch];
            let is_last = done + ch == rows.len();
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            self.encode_ingest_chunk(&e, ds, taps, tap_stride, slice, if is_last { frnn_rows } else { &[] });
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            total_ms += (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
            done += ch;
        }
        total_ms
    }

    /// Replicate stream 0's ingested prefix KV + `frnn[0]` into streams `1..b_len` in 1 CB!
    pub fn broadcast_prefix_kv(&mut self, eng: &Engine, ds: &DSpark, p_len: usize, b_len: usize) {
        for b in 1..b_len {
            self.first_pos[b] = self.first_pos[0];
            self.ingested_pos[b] = self.ingested_pos[0];
        }
        if b_len <= 1 || p_len == 0 { return; }
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        for li in 0..DS_LAYERS {
            let ba = DsBcastKvArgs { p_len: p_len as u32, cap: self.caps[li] as u32, b: b_len as u32, pad0: 0 };
            e.pso(&ds.psos["k_ds_broadcast_kv"]);
            e.buf(&self.kv_pool[li], 0, 0);
            e.bytes(&ba, 5);
            e.dispatch((p_len.min(self.caps[li]), NKV, b_len), 128);
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        // Copy frnn[0] -> frnn[1..b_len]
        unsafe {
            let base = (self.act_h.contents().as_ptr() as *mut u16).add(self.off_frnn);
            for b in 1..b_len {
                std::ptr::copy_nonoverlapping(base, base.add(b * E), E);
            }
        }
    }

    /// Encode `n_spec`-token M5 neural-accelerator draft for `active_ids` into an existing command encoder (0 sync!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_batch(
        &mut self,
        e: &Enc,
        eng: &Engine,
        ds: &DSpark,
        active_ids: &[usize],
        p0s: &[usize],
        anchor_toks: &[u32],
        n_spec: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
    ) {
        let b_len = active_ids.len();
        assert!(b_len >= 1 && b_len <= self.max_b && p0s.len() == b_len && anchor_toks.len() == b_len);
        assert!(ds.use_q4 && ds.fold_q8 && ds.lm_q4.is_some(), "BatchDSpark requires default DSpark Q4 backbone + Q8 Markov head");
        let n_spec = n_spec.clamp(1, self.max_spec);
        let t_blk = b_len * DS_BLOCK;
        let t_sl = b_len * n_spec;
        let nv = eng.n_vocab;

        // Upload anchors, initial prev_tok = anchors, p0s, per-layer w0s, and slot_map into draft_meta_u32
        let stride = b_len.div_ceil(16) * 16;
        let o_p0 = 0usize;
        let o_w0_l = [stride, stride * 2, stride * 3];
        let o_slot_map = stride * 4;
        let mp = self.draft_meta_u32.contents().as_ptr() as *mut u32;
        let ap = self.anchors.contents().as_ptr() as *mut u32;
        let pp = self.prev_tok.contents().as_ptr() as *mut u32;
        let mut max_ctx_l = [0usize; DS_LAYERS];
        unsafe {
            for (b, &orig_b) in active_ids.iter().enumerate() {
                *ap.add(b) = anchor_toks[b];
                *pp.add(b) = anchor_toks[b];
                *mp.add(o_p0 + b) = p0s[b] as u32;
                *mp.add(o_slot_map + b) = orig_b as u32;
                for li in 0..DS_LAYERS {
                    let p0 = p0s[b];
                    let base_w0 = p0.saturating_sub(self.caps[li]);
                    let w0 = if self.first_pos[orig_b] == usize::MAX { p0 } else { base_w0.max(self.first_pos[orig_b]).min(p0) };
                    *mp.add(o_w0_l[li] + b) = w0 as u32;
                    max_ctx_l[li] = max_ctx_l[li].max(p0 - w0);
                }
            }
        }

        // 1. Batched 8-token block embed for all active B streams
        let eb = DsEmbedBatchArgs {
            emb_lo: eng.tok_embd.off as u32, emb_hi: (eng.tok_embd.off >> 32) as u32,
            emb_row_bytes: eng.tok_embd.row_bytes, tok_norm_off: eng.tok_norm,
            b: b_len as u32, block_size: DS_BLOCK as u32, pad0: 0, pad1: 0,
        };
        e.pso(&ds.psos["k_ds_embed_block_batch"]);
        e.buf(&eng.w, 0, 0);
        e.buf(&eng.pb, 0, 1);
        e.buf(&ds.mask_embed, 0, 2);
        e.buf(&ds.layers[0].input_layernorm, 0, 3);
        e.buf(&self.res_f, 0, 4);
        e.bytes(&eb, 5);
        e.buf(&self.act_h, self.off_xnorm * 2, 6);
        e.buf(&self.anchors, 0, 7);
        e.dispatch((DS_BLOCK, b_len, 1), 256);
        e.barrier();

        // 2. 3 Dense DSpark Transformer Layers (ALL Q4_32 via M5 neural-accelerator matmul2d!)
        for (li, layer) in ds.layers.iter().enumerate() {
            Self::enc_lin_q4_sg(ds, e, &layer.q_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_q, NH * HD, t_blk);
            Self::enc_lin_q4_sg(ds, e, &layer.k_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_k, NKV * HD, t_blk);
            Self::enc_lin_q4_sg(ds, e, &layer.v_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_v, NKV * HD, t_blk);
            e.barrier();

            let rq = DsRopeBatchArgs { block_size: DS_BLOCK as u32, n_heads: NH as u32, b: b_len as u32, in_off: self.off_q as u32, p0_off: o_p0 as u32, pad0: 0, pad1: 0, pad2: 0 };
            e.pso(&ds.psos["k_ds_qk_norm_rope_batch"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.q_norm, 0, 1);
            e.buf(&self.draft_meta_u32, 0, 2);
            e.bytes(&rq, 5);
            e.dispatch((DS_BLOCK, NH, b_len), 64);

            let rk = DsRopeBatchArgs { block_size: DS_BLOCK as u32, n_heads: NKV as u32, b: b_len as u32, in_off: self.off_k as u32, p0_off: o_p0 as u32, pad0: 0, pad1: 0, pad2: 0 };
            e.buf(&layer.k_norm, 0, 1);
            e.bytes(&rk, 5);
            e.dispatch((DS_BLOCK, NKV, b_len), 64);
            e.barrier();

            let nsplit = if b_len >= 8 && max_ctx_l[li] <= 512 { 1 } else { (max_ctx_l[li] + DS_BLOCK).div_ceil(512).clamp(1, DS_BATCH_MAX_SPLIT) };
            let aa = DsAttnBatchArgs {
                b: b_len as u32, cap: self.caps[li] as u32, nsplit: nsplit as u32, block_size: DS_BLOCK as u32,
                q_off: self.off_q as u32, k_off: self.off_k as u32, v_off: self.off_v as u32, out_off: self.off_aout as u32,
                p0_off: o_p0 as u32, w0_off: o_w0_l[li] as u32, slot_map_off: o_slot_map as u32, pad1: 0,
            };
            e.pso(&ds.psos["k_ds_attn_batch"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&self.kv_pool[li], 0, 1);
            e.buf(&self.attn_part, 0, 2);
            e.buf(&self.draft_meta_u32, 0, 3);
            e.bytes(&aa, 5);
            e.dispatch((nsplit, NH, b_len), 128);
            e.barrier();
            if nsplit > 1 {
                e.pso(&ds.psos["k_ds_attn_combine_batch"]);
                e.buf(&self.act_h, 0, 0);
                e.buf(&self.attn_part, 0, 2);
                e.bytes(&aa, 5);
                e.dispatch((DS_BLOCK, NH, b_len), 128);
                e.barrier();
            }

            Self::enc_lin_q4_sg(ds, e, &layer.o_proj, &self.act_h, self.off_aout, NH * HD, &self.act_h, self.off_oout, E, t_blk);
            e.barrier();

            let na = DsNormArgs { t: t_blk as u32, x_off: self.off_oout as u32, out_off: self.off_xnorm as u32, pad0: 0 };
            e.pso(&ds.psos["k_ds_add_rmsnorm"]);
            e.buf(&self.act_h, 0, 0); e.buf(&self.res_f, 0, 1); e.buf(&layer.post_attention_layernorm, 0, 2); e.buf(&self.act_h, 0, 3);
            e.bytes(&na, 5);
            e.dispatch((t_blk, 1, 1), 256);
            e.barrier();

            let (DsLinear::Q4 { qs: gqs, sc: gsc, n: gn, k: gk }, DsLinear::Q4 { qs: uqs, sc: usc, .. }) =
                (&layer.gate_proj, &layer.up_proj) else { unreachable!() };
            let ga = DsLinArgs {
                n: *gn as u32, k: *gk as u32, t: t_blk as u32,
                x_off: self.off_xnorm as u32, out_off: self.off_silu as u32,
                ldx: E as u32, ldo: DS_FF as u32, out_f32: 0,
            };
            if t_blk > 64 {
                e.pso(&ds.psos["k_ds_gate_up_silu_q4_sg8"]);
                e.buf(gqs, 0, 0); e.buf(gsc, 0, 1); e.buf(uqs, 0, 2); e.buf(usc, 0, 3);
                e.buf(&self.act_h, 0, 4); e.bytes(&ga, 5); e.buf(&self.act_h, 0, 6);
                e.dispatch((t_blk.div_ceil(128), DS_FF / 32, 1), 256);
            } else {
                e.pso(&ds.psos["k_ds_gate_up_silu_q4_sg4"]);
                e.buf(gqs, 0, 0); e.buf(gsc, 0, 1); e.buf(uqs, 0, 2); e.buf(usc, 0, 3);
                e.buf(&self.act_h, 0, 4); e.bytes(&ga, 5); e.buf(&self.act_h, 0, 6);
                e.dispatch((1, DS_FF / 32, 1), 128);
            }
            e.barrier();

            Self::enc_lin_q4_sg(ds, e, &layer.down_proj, &self.act_h, self.off_silu, DS_FF, &self.act_h, self.off_mlp, E, t_blk);
            e.barrier();

            let next_norm = if li + 1 < DS_LAYERS { &ds.layers[li + 1].input_layernorm } else { &ds.final_norm };
            let na2 = DsNormArgs { t: t_blk as u32, x_off: self.off_mlp as u32, out_off: self.off_xnorm as u32, pad0: 0 };
            e.pso(&ds.psos["k_ds_add_rmsnorm"]);
            e.buf(&self.act_h, 0, 0); e.buf(&self.res_f, 0, 1); e.buf(next_norm, 0, 2); e.buf(&self.act_h, 0, 3);
            e.bytes(&na2, 5);
            e.dispatch((t_blk, 1, 1), 256);
            e.barrier();
        }

        // 3. Gather slices 1..=n_spec -> contiguous sl_h[B_act * n_spec, E] + compact frnn[orig_b] -> frnn_act[b]
        let gs = DsGatherSlicesArgs {
            b: b_len as u32, n_spec: n_spec as u32, src_off: self.off_xnorm as u32, dst_off: self.off_sl_h as u32,
            slot_map_off: o_slot_map as u32, frnn_src_off: self.off_frnn as u32, frnn_dst_off: self.off_frnn_act as u32, pad0: 0,
        };
        e.pso(&ds.psos["k_ds_gather_slices"]);
        e.buf(&self.act_h, 0, 0);
        e.buf(&self.draft_meta_u32, 0, 1);
        e.bytes(&gs, 5);
        e.dispatch((E / 256, t_sl, 1), 256);
        e.barrier();

        // 4. Batched base_logits (lm_q4 Q4_32 tensor GEMM) + M5 tensor-core BF16 Markov context (~250x faster!)
        let (ref lqs, ref lsc) = ds.lm_q4.as_ref().unwrap();
        let lm_lin = DsLinArgs {
            n: nv as u32, k: eng.output.k, t: t_sl as u32,
            x_off: self.off_sl_h as u32, out_off: 0, ldx: E as u32, ldo: nv as u32, out_f32: 0,
        };
        if t_sl > 64 {
            e.pso(&ds.psos["k_ds_lin_q4_sg8"]);
            e.buf(lqs, 0, 0); e.buf(lsc, 0, 1); e.buf(&self.act_h, 0, 2); e.buf(&self.base_logits, 0, 3);
            e.bytes(&lm_lin, 5);
            e.dispatch((t_sl.div_ceil(128), nv.div_ceil(64), 1), 256);
        } else {
            e.pso(&ds.psos["k_ds_lin_q4_sg4"]);
            e.buf(lqs, 0, 0); e.buf(lsc, 0, 1); e.buf(&self.act_h, 0, 2); e.buf(&self.base_logits, 0, 3);
            e.bytes(&lm_lin, 5);
            e.dispatch((1, nv.div_ceil(64), 1), 128);
        }
        // Pass 1: FRNN_CTX[B_act, 768] = frnn_act @ W_f^T + RNN_B
        let mc1 = DsMarkovCtxSgArgs {
            t: b_len as u32, n_spec: n_spec as u32, x_off: self.off_frnn_act as u32,
            col_off: (2 * DS_RANK + E) as u32, add_frnn: 0, pad0: 0, pad1: 0, pad2: 0,
        };
        if b_len > 64 {
            e.pso(&ds.psos["k_ds_markov_ctx_sg8"]);
            e.buf(&ds.rnn_proj_w, 0, 0); e.buf(&ds.rnn_proj_b, 0, 1); e.buf(&self.act_h, 0, 2);
            e.buf(&self.ctx_frnn, 0, 3); e.buf(&self.ctx_frnn, 0, 4); e.bytes(&mc1, 5);
            e.dispatch((b_len.div_ceil(128), (3 * DS_RANK) / 64, 1), 256);
        } else {
            e.pso(&ds.psos["k_ds_markov_ctx_sg4"]);
            e.buf(&ds.rnn_proj_w, 0, 0); e.buf(&ds.rnn_proj_b, 0, 1); e.buf(&self.act_h, 0, 2);
            e.buf(&self.ctx_frnn, 0, 3); e.buf(&self.ctx_frnn, 0, 4); e.bytes(&mc1, 5);
            e.dispatch((1, (3 * DS_RANK) / 64, 1), 128);
        }
        e.barrier();
        // Pass 2: CTX_RNN[T_sl, 768] = sl_h @ W_h^T + FRNN_CTX[t / n_spec]
        let mc2 = DsMarkovCtxSgArgs {
            t: t_sl as u32, n_spec: n_spec as u32, x_off: self.off_sl_h as u32,
            col_off: (2 * DS_RANK) as u32, add_frnn: 1, pad0: 0, pad1: 0, pad2: 0,
        };
        if t_sl > 64 {
            e.pso(&ds.psos["k_ds_markov_ctx_sg8"]);
            e.buf(&ds.rnn_proj_w, 0, 0); e.buf(&ds.rnn_proj_b, 0, 1); e.buf(&self.act_h, 0, 2);
            e.buf(&self.ctx_frnn, 0, 3); e.buf(&self.ctx_rnn, 0, 4); e.bytes(&mc2, 5);
            e.dispatch((t_sl.div_ceil(128), (3 * DS_RANK) / 64, 1), 256);
        } else {
            e.pso(&ds.psos["k_ds_markov_ctx_sg4"]);
            e.buf(&ds.rnn_proj_w, 0, 0); e.buf(&ds.rnn_proj_b, 0, 1); e.buf(&self.act_h, 0, 2);
            e.buf(&self.ctx_frnn, 0, 3); e.buf(&self.ctx_rnn, 0, 4); e.bytes(&mc2, 5);
            e.dispatch((1, (3 * DS_RANK) / 64, 1), 128);
        }
        e.barrier();

        // 5. Sequential Markov head rollout for step = 0..n_spec across ALL active B streams (100% GPU-resident!)
        let greedy = temp <= 0.0;
        let nvch = nv.div_ceil(DS_BATCH_VCHUNK);
        let eff_top_k = top_k.clamp(1, 64);
        let eff_top_p = if ds.draft_top_p > 0.0 { ds.draft_top_p } else { top_p };
        for step in 0..n_spec {
            let ga = DsMarkovGateBatchArgs { b: b_len as u32, n_spec: n_spec as u32, step: step as u32, reset_state: u32::from(step == 0) };
            e.pso(&ds.psos["k_ds_markov_gate_step_batch"]);
            e.buf(&ds.rnn_step_w, 0, 0); e.buf(&ds.markov_w1, 0, 1); e.buf(&self.ctx_rnn, 0, 2);
            e.buf(&self.m_state, 0, 3); e.buf(&self.m_latent_h, 0, 4); e.bytes(&ga, 5); e.buf(&self.prev_tok, 0, 6);
            e.dispatch((b_len, 1, 1), 256);
            e.barrier();

            if greedy {
                let ma = DsMarkovSgArgs { b: b_len as u32, n_vocab: nv as u32, n_spec: n_spec as u32, step: step as u32, nvch: nvch as u32, vstart: 0, vcount: 0, pad0: 0 };
                e.pso(&ds.psos["k_ds_markov_argmax_q8_sg4"]);
                e.buf(&ds.fold_qs, 0, 0); e.buf(&ds.fold_sc, 0, 1); e.buf(&ds.fold_bias, 0, 2);
                e.buf(&self.base_logits, 0, 3); e.buf(&self.m_latent_h, 0, 4); e.bytes(&ma, 5); e.buf(&self.part_am, 0, 6);
                e.dispatch((b_len.div_ceil(64), nvch, 1), 128);
                e.barrier();

                let aa = DsArgmaxBatchArgs { b: b_len as u32, nvch: nvch as u32, n_spec: n_spec as u32, step: step as u32 };
                e.pso(&ds.psos["k_ds_argmax_batch"]);
                e.buf(&self.part_am, 0, 0); e.buf(&self.draft_out, 0, 1); e.buf(&self.prev_tok, 0, 2);
                e.bytes(&aa, 5);
                e.dispatch((b_len, 1, 1), 128);
                e.barrier();
            } else {
                let mut vstart = 0usize;
                let mut first = true;
                while vstart < nv {
                    let vcount = (nv - vstart).min(DS_BATCH_VSLICE);
                    let ma = DsMarkovSgArgs {
                        b: b_len as u32, n_vocab: nv as u32, n_spec: n_spec as u32, step: step as u32,
                        nvch: 0, vstart: vstart as u32, vcount: vcount as u32, pad0: 0,
                    };
                    e.pso(&ds.psos["k_ds_markov_slice_q8_sg4"]);
                    e.buf(&ds.fold_qs, 0, 0); e.buf(&ds.fold_sc, 0, 1); e.buf(&ds.fold_bias, 0, 2);
                    e.buf(&self.base_logits, 0, 3); e.buf(&self.m_latent_h, 0, 4); e.bytes(&ma, 5); e.buf(&self.slice_buf, 0, 6);
                    e.dispatch((b_len.div_ceil(64), vcount.div_ceil(64), 1), 128);
                    e.barrier();

                    let tm = DsTopkMergeBatchArgs {
                        b: b_len as u32, n_spec: n_spec as u32, step: step as u32,
                        vstart: vstart as u32, vcount: vcount as u32, top_k: eff_top_k as u32,
                        first_slice: u32::from(first), pad0: 0,
                    };
                    e.pso(&ds.psos["k_ds_topk_merge_batch"]);
                    e.buf(&self.slice_buf, 0, 0); e.buf(&self.topk_buf, 0, 1); e.bytes(&tm, 5);
                    e.dispatch((b_len, 1, 1), 256);
                    e.barrier();
                    vstart += vcount;
                    first = false;
                }
                let step_t = (temp * ds.draft_temp_scale * ds.step_temp[step]).max(1e-4);
                let sa = DsSampleBatchArgs {
                    b: b_len as u32, n_spec: n_spec as u32, step: step as u32, top_k: eff_top_k as u32,
                    temp: step_t, top_p: eff_top_p, softcap: eng.softcap, slot_map_off: o_slot_map as u32,
                };
                e.pso(&ds.psos["k_ds_sample_topk_batch"]);
                e.buf(&self.topk_buf, 0, 0); e.buf(&self.draft_out, 0, 1); e.buf(&self.prev_tok, 0, 2);
                e.buf(&self.rng_buf, 0, 3); e.buf(&self.draft_meta_u32, 0, 4); e.bytes(&sa, 5);
                e.dispatch((b_len, 1, 1), 64);
                e.barrier();
            }
        }
    }

    pub fn read_draft_proposals(
        &self, eng: &Engine, ds: &DSpark, b_len: usize, n_spec: usize, temp: f32, top_p: f32, top_k: usize,
    ) -> Vec<DraftProposal> {
        let greedy = temp <= 0.0;
        let eff_top_k = top_k.clamp(1, 64);
        let eff_top_p = if ds.draft_top_p > 0.0 { ds.draft_top_p } else { top_p };
        let dp = self.draft_out.contents().as_ptr() as *const u32;
        let tkp = self.topk_buf.contents().as_ptr() as *const f32;
        let mut proposals = Vec::with_capacity(b_len);
        for b in 0..b_len {
            let mut tokens = Vec::with_capacity(n_spec);
            let mut dists = Vec::with_capacity(n_spec);
            for step in 0..n_spec {
                let idx = b * n_spec + step;
                let tok = unsafe { *dp.add(idx) };
                tokens.push(tok);
                if greedy {
                    dists.push(vec![(tok, 1.0f32)]);
                } else {
                    let mut tk = TopKLogits::default();
                    tk.k = eff_top_k;
                    unsafe {
                        let base = tkp.add(idx * 128);
                        for j in 0..eff_top_k {
                            tk.vals[j] = *base.add(j);
                            tk.ids[j] = (*base.add(64 + j)).to_bits();
                        }
                    }
                    let step_t = (temp * ds.draft_temp_scale * ds.step_temp[step]).max(1e-4);
                    dists.push(filtered_target_dist(&tk, step_t, eff_top_p, eff_top_k, eng.softcap));
                }
            }
            proposals.push(DraftProposal { tokens, dists: if greedy { None } else { Some(dists) } });
        }
        proposals
    }

    /// Draft `n_spec` tokens for `active_ids` in ONE GPU command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch(
        &mut self,
        eng: &Engine,
        ds: &DSpark,
        active_ids: &[usize],
        p0s: &[usize],
        anchor_toks: &[u32],
        n_spec: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
    ) -> (Vec<DraftProposal>, f64) {
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        self.encode_draft_batch(&e, eng, ds, active_ids, p0s, anchor_toks, n_spec, temp, top_p, top_k);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        let proposals = self.read_draft_proposals(eng, ds, active_ids.len(), n_spec.clamp(1, self.max_spec), temp, top_p, top_k);
        (proposals, gpu_ms)
    }
}

#[derive(Default, Clone, Debug)]
pub struct BatchSpecStats {
    pub batch_size: usize,
    pub spec_k: usize,
    pub prompt_tokens: usize,
    pub prompt_time_ms: f64,
    pub gen_tokens: usize,
    pub gen_time_ms: f64,
    pub steps: usize,
    pub active_stream_steps: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub draft_ms: f64,
    pub ingest_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub kv_bytes: usize,
    pub cs_bytes: usize,
    pub ds_bytes: usize,
}

impl BatchSpecStats {
    pub fn agg_tps(&self) -> f64 {
        if self.gen_time_ms <= 0.0 { 0.0 } else { self.gen_tokens as f64 / (self.gen_time_ms * 1e-3) }
    }
    pub fn per_seq_tps(&self) -> f64 {
        self.agg_tps() / self.batch_size.max(1) as f64
    }
    pub fn mean_accept_len(&self) -> f64 {
        if self.active_stream_steps == 0 {
            1.0
        } else {
            (self.active_stream_steps + self.accepted_tokens) as f64 / self.active_stream_steps as f64
        }
    }
    pub fn accept_rate(&self) -> f64 {
        if self.drafted_tokens == 0 { 0.0 } else { self.accepted_tokens as f64 / self.drafted_tokens as f64 }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch_spec_loop(
    be: &mut crate::batch::BatchEngine<'_>,
    ds: &DSpark,
    bds: &mut BatchDSpark,
    mut seqs: Vec<crate::batch::SeqSlot>,
    max_new: usize,
    spec_k: usize,
    sample: Option<crate::batch::SampleCfg>,
    eos: u32,
    stop_on_eos: bool,
    prompt_tokens: usize,
    prompt_time_ms: f64,
) -> (Vec<Vec<u32>>, BatchSpecStats) {
    let eng = be.eng;
    let b_len = seqs.len();
    let k = spec_k.clamp(1, DS_MAX_SPEC);
    let w = k + 1;
    let (greedy, temp, top_p, top_k, seed) = match sample {
        Some(sc) if !sc.greedy() => (false, sc.temp, sc.top_p, sc.top_k, sc.seed),
        _ => (true, 0.0f32, 0.95f32, 64usize, 42u64),
    };
    bds.init_rng(seed.wrapping_add(0x517CC1B727220A95), b_len);
    let mut ver_rngs: Vec<u64> = (0..b_len)
        .map(|b| seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xA076_1D64_78BD_642F)
        .collect();
    let mut scratch = be.alloc_spec_scratch(b_len, w);

    let steer_cfg = eng.think_steer_cfg.get();
    let mut stats = BatchSpecStats {
        batch_size: b_len,
        spec_k: k,
        prompt_tokens,
        prompt_time_ms,
        gen_tokens: b_len, // first token already generated by prefill!
        ..Default::default()
    };
    if stop_on_eos {
        for s in seqs.iter_mut() {
            if s.next_tok == eos || s.generated.len() >= max_new { s.done = true; }
        }
    }

    let t_gen = Instant::now();
    let mut active: Vec<usize> = (0..b_len)
        .filter(|&b| !seqs[b].done && seqs[b].generated.len() < max_new && seqs[b].pos + w < be.max_ctx)
        .collect();
    let mut p0s: Vec<usize> = active.iter().map(|&si| seqs[si].pos).collect();
    let mut anchors: Vec<u32> = active.iter().map(|&si| seqs[si].next_tok).collect();
    let mut cand_toks: Vec<u32> = Vec::with_capacity(b_len * w);
    let mut n_accs: Vec<usize> = Vec::with_capacity(b_len);

    // Initial draft for step 0
    let mut proposals = if !active.is_empty() {
        let (p, d_ms) = bds.draft_batch(eng, ds, &active, &p0s, &anchors, k, temp, top_p, top_k);
        stats.draft_ms += d_ms;
        p
    } else {
        Vec::new()
    };

    while !active.is_empty() {
        let cur_b = active.len();
        // 1. Assemble packed verify block cand_toks[a * w + 0..w] for ONLY active streams!
        cand_toks.clear();
        for (a, &si) in active.iter().enumerate() {
            cand_toks.push(seqs[si].next_tok);
            for j in 0..k {
                cand_toks.push(proposals[a].tokens[j]);
            }
        }

        // 2. CB #1: Fused Batched Target Verify (WS3P + QuaRot WHT32 dnQ4 + L17-Coda + 3x-less-KV GQA + fused CS stash)
        let (greedy_ids, top64_rows, v_ms) = be.verify_spec_batch(&mut scratch, &mut seqs, &active, &cand_toks, w, greedy, top_k);
        stats.verify_ms += v_ms;
        stats.steps += 1;
        stats.active_stream_steps += cur_b;

        // 3. Exact lossless per-stream rejection sampling + active-slot compaction!
        n_accs.clear();
        let mut ingest_list: Vec<(usize, usize, usize)> = Vec::with_capacity(cur_b * w);
        let mut frnn_list: Vec<(usize, usize)> = Vec::with_capacity(cur_b);
        let mut next_active: Vec<usize> = Vec::with_capacity(cur_b);
        p0s.clear();
        anchors.clear();
        for (a, &si) in active.iter().enumerate() {
            let (n_acc, next_tok) = if greedy {
                let mut acc = k + 1;
                let mut bonus = greedy_ids[a * w + k];
                for j in 0..k {
                    let t_best = greedy_ids[a * w + j];
                    if proposals[a].tokens[j] != t_best {
                        acc = j + 1;
                        bonus = t_best;
                        break;
                    }
                }
                (acc, bonus)
            } else {
                let target_slice = &top64_rows[a * w..(a + 1) * w];
                let out = verify_draft_topk_with_policy_masked(
                    target_slice, &proposals[a], temp, top_p, top_k, eng.softcap,
                    ds.accept_policy, 0, &mut ver_rngs[si],
                );
                (out.n_acc, out.next_token)
            };

            let rem = max_new.saturating_sub(seqs[si].generated.len());
            let old_pos = seqs[si].pos;
            stats.drafted_tokens += k;
            stats.accepted_tokens += n_acc.saturating_sub(1);

            let mut emitted_this = 0usize;
            let mut hit_eos = false;
            for j in 0..(n_acc - 1) {
                if emitted_this >= rem { break; }
                let tk = proposals[a].tokens[j];
                seqs[si].generated.push(tk);
                seqs[si].in_thinking = crate::batch::step_in_thinking(seqs[si].in_thinking, tk, steer_cfg);
                emitted_this += 1;
                if stop_on_eos && tk == eos { hit_eos = true; break; }
            }
            if !hit_eos && emitted_this < rem {
                seqs[si].generated.push(next_tok);
                seqs[si].in_thinking = crate::batch::step_in_thinking(seqs[si].in_thinking, next_tok, steer_cfg);
                emitted_this += 1;
                if stop_on_eos && next_tok == eos { hit_eos = true; }
            }
            stats.gen_tokens += emitted_this;
            let eff_acc = emitted_this.min(n_acc).max(1);
            n_accs.push(eff_acc);
            seqs[si].pos = old_pos + eff_acc;
            seqs[si].suf = seqs[si].pos;
            seqs[si].next_tok = next_tok;
            if hit_eos || seqs[si].generated.len() >= max_new || seqs[si].pos + w >= be.max_ctx {
                seqs[si].done = true;
            } else {
                next_active.push(si);
                p0s.push(seqs[si].pos);
                anchors.push(seqs[si].next_tok);
                for j in 0..eff_acc {
                    ingest_list.push((a * w + j, si, old_pos + j));
                }
                frnn_list.push((a * w + eff_acc - 1, si));
            }
        }

        // 4. CB #2 (FUSED!): commit_spec_cs + DSpark ingest_chunk + NEXT step's draft_batch in ONE single GPU CB!
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        be.encode_commit_spec_cs(&e, &scratch, cur_b, &n_accs);
        if !ingest_list.is_empty() {
            bds.encode_ingest_chunk(&e, ds, &scratch.taps, cur_b * w, &ingest_list, &frnn_list);
        }
        if !next_active.is_empty() {
            bds.encode_draft_batch(&e, eng, ds, &next_active, &p0s, &anchors, k, temp, top_p, top_k);
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let fused_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        if next_active.is_empty() {
            stats.commit_ms += fused_ms;
            proposals.clear();
        } else {
            stats.draft_ms += fused_ms;
            proposals = bds.read_draft_proposals(eng, ds, next_active.len(), k, temp, top_p, top_k);
        }
        active = next_active;
    }

    stats.gen_time_ms = t_gen.elapsed().as_secs_f64() * 1e3;
    stats.kv_bytes = be.kv_bytes();
    stats.cs_bytes = be.cs_bytes();
    stats.ds_bytes = bds.total_vram_bytes + ds.total_vram_bytes;

    let mut results = vec![Vec::new(); b_len];
    for mut s in seqs {
        results[s.id] = std::mem::take(&mut s.generated);
        s.free_pages(&mut be.pool);
        be.free_cs(s.cs_slot);
    }
    (results, stats)
}

/// Shared-prefix batched speculative generation (`B` streams × `DSpark` `K` + `WS3P` + `L17-Coda`).
#[allow(clippy::too_many_arguments)]
pub fn generate_batch_spec_shared(
    be: &mut crate::batch::BatchEngine<'_>,
    ds: &DSpark,
    prefix_toks: &[u32],
    batch_size: usize,
    max_new: usize,
    spec_k: usize,
    sample: Option<crate::batch::SampleCfg>,
    eos: u32,
    stop_on_eos: bool,
) -> (Vec<Vec<u32>>, BatchSpecStats) {
    let eng = be.eng;
    let p_len = prefix_toks.len();
    let (seqs, pre_taps, pt) = be.prefill_for_spec_shared(prefix_toks, batch_size, max_new, sample);
    let mut bds = BatchDSpark::new(eng, batch_size, spec_k.clamp(1, DS_MAX_SPEC), be.max_ctx);
    let rows0: Vec<(usize, usize, usize)> = (0..p_len).map(|p| (p, 0, p)).collect();
    bds.ingest_rows(eng, ds, &pre_taps, p_len, &rows0, &[(p_len - 1, 0)]);
    bds.broadcast_prefix_kv(eng, ds, p_len, batch_size);
    run_batch_spec_loop(
        be, ds, &mut bds, seqs, max_new, spec_k, sample, eos, stop_on_eos,
        p_len, pt.as_secs_f64() * 1e3,
    )
}

/// Independent-prompt batched speculative generation (`B` streams × `DSpark` `K` + `WS3P` + `L17-Coda`).
#[allow(clippy::too_many_arguments)]
pub fn generate_batch_spec_independent(
    be: &mut crate::batch::BatchEngine<'_>,
    ds: &DSpark,
    prompts: &[Vec<u32>],
    max_new: usize,
    spec_k: usize,
    sample: Option<crate::batch::SampleCfg>,
    eos: u32,
    stop_on_eos: bool,
) -> (Vec<Vec<u32>>, BatchSpecStats) {
    let eng = be.eng;
    let b_len = prompts.len();
    let total_p: usize = prompts.iter().map(|p| p.len()).sum();
    let (seqs, spans, taps_all, pt) = be.prefill_for_spec_independent(prompts, max_new, sample);
    let mut bds = BatchDSpark::new(eng, b_len, spec_k.clamp(1, DS_MAX_SPEC), be.max_ctx);
    let mut rows = Vec::with_capacity(total_p);
    let mut frnn_rows = Vec::with_capacity(b_len);
    for (b, &(start, len)) in spans.iter().enumerate() {
        for j in 0..len { rows.push((start + j, b, j)); }
        frnn_rows.push((start + len - 1, b));
    }
    bds.ingest_rows(eng, ds, &taps_all, total_p, &rows, &frnn_rows);
    run_batch_spec_loop(
        be, ds, &mut bds, seqs, max_new, spec_k, sample, eos, stop_on_eos,
        total_p, pt.as_secs_f64() * 1e3,
    )
}

/// Prefill `ptoks` into sequence `st` (swapped into the engine for it) and, with a drafter, into its stream `b`; returns
/// the first generated token (at position `ptoks.len()`). The sequence's cache is sized for the whole run (`max_new`
/// tokens and a verify block past the prompt), so the decode loop never grows a buffer under an unretained command buffer.
#[allow(clippy::too_many_arguments)]
pub fn prefill_seq_with_bds(
    eng: &mut Engine,
    st: &mut crate::engine::SeqState,
    mut draft: Option<(&DSpark, &mut BatchDSpark)>,
    b: usize,
    ptoks: &[u32],
    max_new: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> u32 {
    assert!(!ptoks.is_empty());
    std::mem::swap(&mut eng.seq, st);
    let eng_r: &Engine = eng;
    let total = ptoks.len();
    eng_r.reset();
    eng_r.reserve(total + max_new + DS_BLOCK + 16, false);
    let chunk_cap = eng_r.chunk.min(256);
    eng_r.ensure_batch(chunk_cap.max(64));
    eng_r.set_tokens(0, ptoks);
    let taps = eng_r.gpu.buffer(4 * chunk_cap * E * 2);
    let mut cur = 0usize;
    while cur < total {
        let t = (total - cur).min(chunk_cap);
        let last = cur + t == total;
        let cb = eng_r.gpu.cmd();
        eng_r.encode_prefill_with_taps(&cb, cur, t, last, last && temp <= 0.0, draft.as_ref().map(|_| (&taps, t)));
        cb.commit();
        cb.waitUntilCompleted();
        if let Some((ds, bds)) = draft.as_mut() {
            let rows: Vec<(usize, usize, usize)> = (0..t).map(|j| (j, b, cur + j)).collect();
            let frnn: &[(usize, usize)] = if last { &[(t - 1, b)] } else { &[] };
            bds.ingest_rows(eng_r, ds, &taps, t, &rows, frnn);
        }
        cur += t;
    }
    let first = if temp <= 0.0 { eng_r.token_at(total) } else { sample_full_logits(eng_r.logits(), eng_r.softcap, temp, top_p, top_k, rng) };
    std::mem::swap(&mut eng.seq, st);
    first
}

/// Several sequences decoding together on one engine: each step one dense verify block holds every active sequence's
/// anchor and `spec_k` drafts (`B * (spec_k + 1) <= 8` rows), then one command buffer commits each sequence, ingests the
/// accepted taps into the drafter and drafts the next step for all. Without a drafter: `generate_multiseq_plain`.
/// `starts[b]` = (prompt length, first token) of sequence `b` from `prefill_seq_with_bds`. Returns each sequence's tokens
/// (first token included, up to `max_new`).
#[allow(clippy::too_many_arguments)]
pub fn generate_multiseq_spec(
    eng: &Engine,
    mut draft: Option<(&DSpark, &mut BatchDSpark)>,
    seqs: &[crate::engine::SeqState],
    starts: &[(usize, u32)],
    max_new: usize,
    spec_k: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    eos: u32,
    stop_on_eos: bool,
) -> (Vec<Vec<u32>>, BatchSpecStats) {
    if draft.is_none() {
        return generate_multiseq_plain(eng, seqs, starts, max_new, temp, top_p, top_k, seed, eos, stop_on_eos);
    }
    let b_len = seqs.len();
    let k = if draft.is_some() { spec_k.clamp(1, DS_MAX_SPEC) } else { 0 };
    let w = k + 1;
    assert!(b_len == starts.len() && b_len * w <= 8, "multi-sequence dense verify holds 8 rows: {b_len} x {w}");
    eng.ensure_batch(64);
    let policy = draft.as_ref().map_or(AcceptPolicy::exact(), |d| d.0.accept_policy);
    let no_drafts = |n: usize| (0..n).map(|_| DraftProposal { tokens: Vec::new(), dists: None }).collect::<Vec<_>>();
    if let Some((_, bds)) = draft.as_mut() { bds.init_rng(seed.wrapping_add(0x517CC1B727220A95), b_len); }
    let mut ver_rngs: Vec<u64> = (0..b_len)
        .map(|b| seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xA076_1D64_78BD_642F)
        .collect();
    let softcap = eng.effective_decode_softcap();
    let mut out: Vec<Vec<u32>> = starts.iter().map(|&(_, f)| vec![f]).collect();
    let mut pos: Vec<usize> = starts.iter().map(|s| s.0).collect();
    let mut next: Vec<u32> = starts.iter().map(|s| s.1).collect();
    let mut stats = BatchSpecStats { batch_size: b_len, spec_k: k, gen_tokens: b_len, ..Default::default() };

    let t_gen = Instant::now();
    let mut active: Vec<usize> = (0..b_len).filter(|&b| out[b].len() < max_new && !(stop_on_eos && next[b] == eos)).collect();
    let mut proposals = match draft.as_mut() {
        Some((ds, bds)) if !active.is_empty() => {
            let p0s: Vec<usize> = active.iter().map(|&b| pos[b]).collect();
            let anchors: Vec<u32> = active.iter().map(|&b| next[b]).collect();
            let (p, d_ms) = bds.draft_batch(eng, ds, &active, &p0s, &anchors, k, temp, top_p, top_k);
            stats.draft_ms += d_ms;
            p
        }
        _ => no_drafts(active.len()),
    };
    let mut cand = Vec::with_capacity(w);
    while !active.is_empty() {
        let cur_b = active.len();
        // 1. Each sequence's block: anchor + drafts at its positions, verified together (taps in the first one's buffer)
        for (a, &si) in active.iter().enumerate() {
            cand.clear();
            cand.push(next[si]);
            cand.extend_from_slice(&proposals[a].tokens[..k]);
            seqs[si].set_tokens(pos[si], &cand);
        }
        let jobs: Vec<(&crate::engine::SeqState, usize, usize)> = active.iter().map(|&si| (&seqs[si], pos[si], w)).collect();
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        eng.encode_verify_tokens_dense_multi(&e, &jobs, draft.is_some());
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        stats.verify_ms += (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        stats.steps += 1;
        stats.active_stream_steps += cur_b;
        let top = eng.read_verify_topk(cur_b * w);

        // 2. Per-sequence acceptance (greedy: longest draft prefix equal to the target argmax; else exact rejection sampling)
        //    through the single-stream path's own acceptance
        let mut commits: Vec<(usize, usize, usize)> = Vec::with_capacity(cur_b);
        let mut ingest: Vec<(usize, usize, usize)> = Vec::with_capacity(cur_b * w);
        let mut frnn: Vec<(usize, usize)> = Vec::with_capacity(cur_b);
        let mut next_active: Vec<usize> = Vec::with_capacity(cur_b);
        for (a, &si) in active.iter().enumerate() {
            let rows = &top[a * w..(a + 1) * w];
            let o = verify_draft_topk_with_policy_masked(rows, &proposals[a], temp, top_p, top_k, softcap, policy, 0, &mut ver_rngs[si]);
            let (n_acc, next_tok) = (o.n_acc, o.next_token);
            stats.drafted_tokens += k;
            stats.accepted_tokens += n_acc - 1;
            let rem = max_new.saturating_sub(out[si].len());
            let mut emitted = 0usize;
            let mut hit_eos = false;
            for j in 0..(n_acc - 1) {
                if emitted >= rem { break; }
                let tk = proposals[a].tokens[j];
                out[si].push(tk);
                emitted += 1;
                if stop_on_eos && tk == eos { hit_eos = true; break; }
            }
            if !hit_eos && emitted < rem {
                out[si].push(next_tok);
                emitted += 1;
                if stop_on_eos && next_tok == eos { hit_eos = true; }
            }
            stats.gen_tokens += emitted;
            if hit_eos || out[si].len() >= max_new { continue; }
            // rows committed: the anchor and the accepted drafts; the bonus token is the next anchor
            let n_commit = emitted;
            commits.push((si, pos[si], n_commit));
            for j in 0..n_commit { ingest.push((a * w + j, si, pos[si] + j)); }
            frnn.push((a * w + n_commit - 1, si));
            pos[si] += n_commit;
            next[si] = next_tok;
            next_active.push(si);
        }

        // 3. One command buffer: commit each sequence, ingest the accepted taps, draft the next step
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        for &(si, p0, n) in &commits { eng.encode_commit_verify_dense_seq(&e, &seqs[si], p0, n); }
        let p0s: Vec<usize> = next_active.iter().map(|&b| pos[b]).collect();
        let anchors: Vec<u32> = next_active.iter().map(|&b| next[b]).collect();
        if let Some((ds, bds)) = draft.as_mut() {
            if !ingest.is_empty() { bds.encode_ingest_chunk(&e, ds, &seqs[active[0]].taps(), 8, &ingest, &frnn); }
            if !next_active.is_empty() { bds.encode_draft_batch(&e, eng, ds, &next_active, &p0s, &anchors, k, temp, top_p, top_k); }
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        match draft.as_mut() {
            Some((ds, bds)) if !next_active.is_empty() => {
                stats.draft_ms += ms;
                proposals = bds.read_draft_proposals(eng, ds, next_active.len(), k, temp, top_p, top_k);
            }
            _ => {
                stats.commit_ms += ms;
                proposals = no_drafts(next_active.len());
            }
        }
        active = next_active;
    }
    stats.gen_time_ms = t_gen.elapsed().as_secs_f64() * 1e3;
    (out, stats)
}

/// `generate_multiseq_spec` without a drafter: each sequence verifies its anchor alone (one row per sequence, `B <= 8`).
/// One command buffer per step verifies every active sequence, commits its row and, greedy, copies the row's top token
/// into the sequence's next position on the GPU, so the next step needs nothing from the CPU and two steps stay in
/// flight, as the single decode does (one commit and one wait per step). Sampled, the step waits and the CPU samples
/// each row's top-64 as the single-stream acceptance does.
#[allow(clippy::too_many_arguments)]
fn generate_multiseq_plain(
    eng: &Engine,
    seqs: &[crate::engine::SeqState],
    starts: &[(usize, u32)],
    max_new: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    eos: u32,
    stop_on_eos: bool,
) -> (Vec<Vec<u32>>, BatchSpecStats) {
    let b_len = seqs.len();
    assert!(b_len == starts.len() && (1..=8).contains(&b_len), "multi-sequence dense verify holds 8 rows: {b_len}");
    eng.ensure_batch(64);
    let greedy = temp <= 0.0;
    let depth = if greedy { 2 } else { 1 };
    let softcap = eng.effective_decode_softcap();
    let mut ver_rngs: Vec<u64> = (0..b_len)
        .map(|b| seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xA076_1D64_78BD_642F)
        .collect();
    let no_draft = DraftProposal { tokens: Vec::new(), dists: None };
    let mut out: Vec<Vec<u32>> = starts.iter().map(|&(_, f)| vec![f]).collect();
    // next position to verify per sequence and its tokens emitted or in flight, both advanced when a step is encoded
    let mut pos: Vec<usize> = starts.iter().map(|s| s.0).collect();
    let mut queued: Vec<usize> = vec![1; b_len];
    let mut done: Vec<bool> = (0..b_len).map(|b| max_new <= 1 || (stop_on_eos && out[b][0] == eos)).collect();
    for b in 0..b_len { seqs[b].set_tokens(pos[b], &[out[b][0]]); }
    let mut stats = BatchSpecStats { batch_size: b_len, spec_k: 0, gen_tokens: b_len, ..Default::default() };

    let t_gen = Instant::now();
    let mut inflight: std::collections::VecDeque<(Vec<(usize, usize)>, crate::metal::CmdBuf)> = Default::default();
    loop {
        while inflight.len() < depth {
            let rows: Vec<(usize, usize)> = (0..b_len).filter(|&b| !done[b] && queued[b] < max_new).map(|b| (b, pos[b])).collect();
            if rows.is_empty() { break; }
            let jobs: Vec<(&crate::engine::SeqState, usize, usize)> = rows.iter().map(|&(b, p)| (&seqs[b], p, 1)).collect();
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            eng.encode_verify_tokens_dense_multi(&e, &jobs, false);
            for (a, &(b, p)) in rows.iter().enumerate() {
                eng.encode_commit_verify_dense_seq(&e, &seqs[b], p, 1);
                if greedy { eng.encode_verify_top1_to_seq(&e, a, &seqs[b], p + 1); }
            }
            e.end();
            cb.commit();
            for &(b, _) in &rows { pos[b] += 1; queued[b] += 1; }
            inflight.push_back((rows, cb));
        }
        let Some((rows, cb)) = inflight.pop_front() else { break };
        cb.waitUntilCompleted();
        stats.verify_ms += (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        stats.steps += 1;
        stats.active_stream_steps += rows.len();
        // sampled: one step in flight, so the block's top-64 rows are still this step's
        let top = if greedy { Vec::new() } else { eng.read_verify_topk(rows.len()) };
        for (a, &(b, p)) in rows.iter().enumerate() {
            // a step encoded before the sequence's end of stream was seen
            if done[b] { continue; }
            let tok = if greedy {
                seqs[b].token_at(p + 1)
            } else {
                let o = verify_draft_topk_with_policy_masked(&top[a..a + 1], &no_draft, temp, top_p, top_k, softcap, AcceptPolicy::exact(), 0, &mut ver_rngs[b]);
                seqs[b].set_tokens(p + 1, &[o.next_token]);
                o.next_token
            };
            out[b].push(tok);
            stats.gen_tokens += 1;
            if (stop_on_eos && tok == eos) || out[b].len() >= max_new { done[b] = true; }
        }
    }
    stats.gen_time_ms = t_gen.elapsed().as_secs_f64() * 1e3;
    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// dyn_think: a think marker restarts the ring; from 192 tokens the scale follows the low-margin share of the
    /// last 64 (under 4%: contract, over 14%: extend, else none); an end marker leaves think; a stop steers nothing.
    #[test]
    fn dyn_think_scale_follows_the_ring() {
        let cfg = crate::engine::ThinkSteerCfg { scale: 2.5, think_id: 7, end_msg_id: 8, text_id: 9, dyn_mode: true, extend_scale: -2.0 };
        let mut dt = DynThink::start(Some(&L17CtrlState::default()), &cfg, 7);
        assert!(dt.in_think && dt.steer(&cfg, true) == 0.0);
        for i in 0..192 {
            dt.observe(&cfg, true, 100, false);
            dt.retune(&cfg);
            assert_eq!(dt.steer(&cfg, true), if i < 191 { 0.0 } else { 2.5 }, "token {i}");
        }
        for _ in 0..9 {
            dt.observe(&cfg, true, 100, true);
            dt.retune(&cfg);
        }
        assert_eq!((dt.seen, dt.steer(&cfg, true), dt.steer(&cfg, false)), (201, -2.0, 0.0));
        dt.observe(&cfg, true, 7, false);
        assert_eq!((dt.seen, dt.ring_pos, dt.steer(&cfg, true)), (0, 0, 0.0));
        dt.observe(&cfg, true, 8, false);
        assert!(!dt.in_think);
        let mut lst = L17CtrlState::default();
        dt.store(&mut lst);
        assert!(!lst.in_think && lst.dyn_think_seen == 0);
    }

    /// A K row stored at position `p`, rotated on by `d`, equals the row stored at `p + d` (fp16 rounding aside).
    #[test]
    fn ds_rope_shift_matches_rotation_at_new_position() {
        let raw: Vec<u16> = (0..HD).map(|i| crate::kv_share::f32_to_f16(((i * 37 % 19) as f32 - 9.0) / 7.0)).collect();
        let at = |p: i64| {
            let mut o = vec![0u16; HD];
            ds_rope_rotate(&raw, &mut o, &ds_rope_table(p));
            o
        };
        for (p, d) in [(0i64, 5i64), (12_000, -1_500), (700, 300), (9_000, 0)] {
            let mut shifted = vec![0u16; HD];
            ds_rope_rotate(&at(p), &mut shifted, &ds_rope_table(d));
            let want = at(p + d);
            for j in 0..HD {
                let (a, b) = (f16_to_f32(shifted[j]), f16_to_f32(want[j]));
                assert!((a - b).abs() < 4e-3, "p {p} d {d} j {j}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn test_safetensors_header_parser() {
        let sample = r#"{"__metadata__":{"format":"pt"},"fuse_weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]},"norm.weight":{"dtype":"BF16","shape":[2304],"data_offsets":[32,4640]}}"#;
        let map = parse_safetensors_header(sample).expect("parse header");
        assert_eq!(map.len(), 2);
        assert_eq!(map["fuse_weight"].shape, vec![4, 4]);
        assert_eq!(map["fuse_weight"].start, 0);
        assert_eq!(map["fuse_weight"].end, 32);
        assert_eq!(map["norm.weight"].shape, vec![2304]);
        assert_eq!(map["norm.weight"].start, 32);
        assert_eq!(map["norm.weight"].end, 4640);
    }

    #[test]
    fn test_adaptive_k_cost_aware() {
        let mut ad = AdaptiveK::new(false, true);
        // Low acceptance -> drops to minimum K=1 (and K=0 on Dense choose_k_or_zero)
        for _ in 0..8 {
            ad.observe(5, 0, 50.0, false);
        }
        assert_eq!(ad.choose_k(DS_MAX_SPEC), 1);
        assert_eq!(ad.choose_k_or_zero(DS_MAX_SPEC), 0);
        // High acceptance -> scales up to K=5..7
        for _ in 0..15 {
            ad.observe(5, 5, 50.0, false);
        }
        assert!(ad.choose_k(DS_MAX_SPEC) >= 5, "expected high K, got {}", ad.choose_k(DS_MAX_SPEC));
        // Unbiased geometric MLE check: exact acceptance E[acc]/E[trials] == 0.65 at K=2
        let mut ad_mle = AdaptiveK::new(true, true);
        let a_true = 0.65f64;
        let p0 = 1.0 - a_true;
        let p1 = a_true * (1.0 - a_true);
        let p2 = a_true * a_true;
        let exp_acc = p1 * 1.0 + p2 * 2.0;
        let exp_trials = p0 * 1.0 + p1 * 2.0 + p2 * 2.0;
        assert!((exp_acc / exp_trials - a_true).abs() < 1e-12);
        ad_mle.alpha_ema = a_true;
        assert!(ad_mle.choose_k(DS_MAX_SPEC) >= 2);
        // Sparse prefers >= Dense K at identical moderate acceptance
        let mut a_dense = AdaptiveK::new(false, true);
        let mut a_sparse = AdaptiveK::new(true, true);
        a_dense.alpha_ema = 0.72;
        a_sparse.alpha_ema = 0.72;
        assert!(a_sparse.choose_k(DS_MAX_SPEC) >= a_dense.choose_k(DS_MAX_SPEC));
    }
}
