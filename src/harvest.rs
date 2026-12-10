//! DSpark training shards (`inkling harvest-dspark`).
//!
//! While `DSpark::harvest` holds a `Harvest`, the drafter logs, per absolute position of its sequence:
//! - the 4 taps it ingests there (`encode_ingest_context_kv_chunk` / `_path`, host copy at encode time), the depth
//!   they were computed at;
//! - the target's top 64 for the next token (`generate_spec_dense_varloop`: the verify row the position was committed
//!   from), post-softcap, as the policy sampled from it.
//!
//! `Harvest::shard` joins them with the sequence's tokens into the trainer's layout (`[4, L, E]` taps, `tok_ids`
//! `[L + K + 1]`, anchors, `[N, K, 64]` top 64); `write_safetensors` writes it.

use crate::engine::E;
use crate::metal::Buf;
use crate::spec::{TopKLogits, SPEC_TOP_K};
use objc2_metal::MTLBuffer;
use std::ops::Range;

/// The target's top 64 at one position, for the token after it: ids by falling logit, logits post-softcap.
#[derive(Clone)]
pub struct Row {
    pub ids: [u32; SPEC_TOP_K],
    pub vals: [f32; SPEC_TOP_K],
}

/// The per-position log. Positions are the sequence's own (0 = its first token); a later write replaces an earlier one.
#[derive(Default)]
pub struct Harvest {
    /// `[pos][4][E]` f16.
    taps: Vec<u16>,
    have_taps: Vec<bool>,
    /// The depth (passes) of each position's taps and row; 0 = not known.
    depth: Vec<u8>,
    rows: Vec<Option<Box<Row>>>,
}

/// One sequence in the trainer's layout.
pub struct Shard {
    /// Positions with taps (`taps` is `[4][l][E]`); anchors are `1..=l`.
    pub l: usize,
    pub k: usize,
    pub taps: Vec<u16>,
    /// `[l + k + 1]`.
    pub tok_ids: Vec<i64>,
    pub anchors: Vec<i64>,
    /// `[n][k][64]`: row `anchors[n] + j` at `[n][j]`, the target for `tok_ids[anchors[n] + j + 1]`.
    pub topk_ids: Vec<i32>,
    pub topk_logits: Vec<f32>,
    /// `[l]`.
    pub depth: Vec<u8>,
    /// Anchor steps whose top-1 is not the next token (0 at temp 0 unless an L17 re-prefill chose it).
    pub argmax_miss: usize,
    /// Positions `< l + k` with no row (prompt, re-prefilled tokens): no anchor reaches over them.
    pub no_row: usize,
}

impl Harvest {
    fn grow(&mut self, end: usize) {
        if self.have_taps.len() < end {
            self.taps.resize(end * 4 * E, 0);
            self.have_taps.resize(end, false);
            self.depth.resize(end, 0);
            self.rows.resize(end, None);
        }
    }

    /// The taps the drafter ingests at positions `p0..`: `rows` of `taps` (`[4][tap_stride][E]` f16), in order. Read
    /// on the host at encode time, so only for rows a finished command buffer wrote (every ingest call site: the
    /// verify, prefill and K = 0 taps are written by a command buffer waited on before the ingest is encoded).
    pub fn taps(&mut self, taps: &Buf, tap_stride: usize, rows: impl ExactSizeIterator<Item = usize>, p0: usize) {
        self.grow(p0 + rows.len());
        let src = taps.contents().as_ptr() as *const u16;
        for (i, r) in rows.enumerate() {
            let pos = p0 + i;
            for tap in 0..4 {
                let dst = &mut self.taps[(pos * 4 + tap) * E..(pos * 4 + tap + 1) * E];
                unsafe { std::ptr::copy_nonoverlapping(src.add((tap * tap_stride + r) * E), dst.as_mut_ptr(), E) };
            }
            self.have_taps[pos] = true;
        }
    }

    /// The verify rows `tks` were committed from, at positions `p0..`, at depth `depth`; `cap` is the softcap the
    /// sampler applies to them (`Engine::effective_decode_softcap`).
    pub fn rows(&mut self, p0: usize, tks: &[TopKLogits], cap: f32, depth: usize) {
        self.grow(p0 + tks.len());
        for (i, tk) in tks.iter().enumerate() {
            let mut r = Row { ids: tk.ids, vals: tk.vals };
            if cap > 0.0 {
                for v in &mut r.vals {
                    *v = cap * (*v / cap).tanh();
                }
            }
            self.rows[p0 + i] = Some(Box::new(r));
            self.depth[p0 + i] = depth as u8;
        }
    }

    /// Positions `pos` were fed at depth `depth` (prefill, K = 0 steps).
    pub fn depth(&mut self, pos: Range<usize>, depth: usize) {
        self.grow(pos.end);
        for p in pos {
            self.depth[p] = depth as u8;
        }
    }

    /// The shard of the sequence `toks` (every token known, from position 0: fed ones, then the pending one or the
    /// prediction after the last fed one): `l = toks.len() - k - 1`, anchors every `stride`-th of the positions
    /// `p0` in `1..=l` whose rows `p0..p0 + k` are all logged.
    pub fn shard(&self, toks: &[u32], k: usize, stride: usize) -> Result<Shard, String> {
        if k == 0 || stride == 0 {
            return Err("shard: k and stride must be at least 1".into());
        }
        if toks.len() < k + 2 {
            return Err(format!("shard: {} tokens, need at least k + 2 = {}", toks.len(), k + 2));
        }
        let l = toks.len() - k - 1;
        if let Some(p) = (0..l).find(|&p| !self.have_taps.get(p).copied().unwrap_or(false)) {
            return Err(format!("shard: no taps at position {p} (of {l})"));
        }
        let row = |p: usize| self.rows.get(p).and_then(|r| r.as_deref());
        let no_row = (0..l + k).filter(|&p| row(p).is_none()).count();
        let anchors: Vec<usize> = (1..=l).filter(|&p0| (p0..p0 + k).all(|p| row(p).is_some())).step_by(stride).collect();
        let mut taps = vec![0u16; 4 * l * E];
        for tap in 0..4 {
            for p in 0..l {
                taps[(tap * l + p) * E..(tap * l + p + 1) * E].copy_from_slice(&self.taps[(p * 4 + tap) * E..(p * 4 + tap + 1) * E]);
            }
        }
        let (mut topk_ids, mut topk_logits) = (Vec::with_capacity(anchors.len() * k * 64), Vec::with_capacity(anchors.len() * k * 64));
        let mut argmax_miss = 0;
        for &p0 in &anchors {
            for j in 0..k {
                let r = row(p0 + j).expect("anchors have rows");
                topk_ids.extend(r.ids.iter().map(|&i| i as i32));
                topk_logits.extend_from_slice(&r.vals);
                argmax_miss += (r.ids[0] != toks[p0 + j + 1]) as usize;
            }
        }
        Ok(Shard {
            l,
            k,
            taps,
            tok_ids: toks.iter().map(|&t| t as i64).collect(),
            anchors: anchors.iter().map(|&a| a as i64).collect(),
            topk_ids,
            topk_logits,
            depth: self.depth[..l].to_vec(),
            argmax_miss,
            no_row,
        })
    }
}

/// One tensor for `write_safetensors`: name, dtype (`F16`, `F32`, `I32`, `I64`, `U8`), shape, little-endian bytes.
pub struct StTensor<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn le_bytes<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A safetensors file: header (`__metadata__` string pairs, then the tensors in order), padded to 8 bytes, then data.
pub fn safetensors_bytes(tensors: &[StTensor], meta: &[(&str, String)]) -> Vec<u8> {
    let mut hdr = String::from("{");
    if !meta.is_empty() {
        let m: Vec<String> = meta.iter().map(|(k, v)| format!("{}:{}", json_str(k), json_str(v))).collect();
        hdr += &format!("\"__metadata__\":{{{}}}", m.join(","));
    }
    let mut off = 0usize;
    for t in tensors {
        if hdr.len() > 1 {
            hdr.push(',');
        }
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        hdr += &format!("{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", json_str(t.name), t.dtype, shape.join(","), off, off + t.data.len());
        off += t.data.len();
    }
    hdr.push('}');
    while hdr.len() % 8 != 0 {
        hdr.push(' ');
    }
    let mut out = Vec::with_capacity(8 + hdr.len() + off);
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    for t in tensors {
        out.extend_from_slice(&t.data);
    }
    out
}

impl Shard {
    /// The trainer's keys (`taps`, `tok_ids`, `anchors`, `topk_ids`, `topk_logits`) plus `depth`.
    pub fn tensors(&self) -> Vec<StTensor<'static>> {
        let n = self.anchors.len();
        vec![
            StTensor { name: "taps", dtype: "F16", shape: vec![4, self.l, E], data: le_bytes(&self.taps, u16::to_le_bytes) },
            StTensor { name: "tok_ids", dtype: "I64", shape: vec![self.tok_ids.len()], data: le_bytes(&self.tok_ids, i64::to_le_bytes) },
            StTensor { name: "anchors", dtype: "I64", shape: vec![n], data: le_bytes(&self.anchors, i64::to_le_bytes) },
            StTensor { name: "topk_ids", dtype: "I32", shape: vec![n, self.k, SPEC_TOP_K], data: le_bytes(&self.topk_ids, i32::to_le_bytes) },
            StTensor { name: "topk_logits", dtype: "F32", shape: vec![n, self.k, SPEC_TOP_K], data: le_bytes(&self.topk_logits, f32::to_le_bytes) },
            StTensor { name: "depth", dtype: "U8", shape: vec![self.l], data: self.depth.clone() },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tk(top: u32, v: f32) -> TopKLogits {
        let mut t = TopKLogits { k: SPEC_TOP_K, ..Default::default() };
        for j in 0..SPEC_TOP_K {
            t.ids[j] = top + j as u32 * 1000;
            t.vals[j] = v - j as f32;
        }
        t
    }

    /// A 6-token prompt then 8 generated; rows logged for positions 6.. (each predicting the token after it), taps
    /// for all fed ones. Anchors start at the prompt length, every row at `[n][j]` is the one at `anchors[n] + j`,
    /// its top-1 is the token after it, and taps land transposed to `[4][l][E]`.
    #[test]
    fn shard_rows_line_up_with_tokens() {
        let toks: Vec<u32> = (0..14).map(|i| 100 + i).collect();
        let mut h = Harvest::default();
        let fed = 13; // the last token is pending
        h.taps.resize(fed * 4 * E, 0);
        h.have_taps = vec![true; fed];
        h.depth = vec![0; fed];
        h.rows = vec![None; fed];
        for p in 0..fed {
            for tap in 0..4 {
                h.taps[(p * 4 + tap) * E] = (p * 10 + tap) as u16;
            }
        }
        h.depth(0..6, 4);
        let rows: Vec<TopKLogits> = (6..fed).map(|p| tk(toks[p + 1], 50.0)).collect();
        h.rows(6, &rows, 30.0, 4);
        let s = h.shard(&toks, 4, 1).unwrap();
        assert_eq!(s.l, 14 - 4 - 1);
        assert_eq!(s.tok_ids.len(), s.l + s.k + 1);
        // rows exist for 6..13: anchors p0 with p0 + 3 <= 12 and p0 <= l = 9.
        assert_eq!(s.anchors, vec![6, 7, 8, 9]);
        assert_eq!(s.argmax_miss, 0);
        assert_eq!(s.no_row, 6);
        for (n, &a) in s.anchors.iter().enumerate() {
            for j in 0..4 {
                let o = (n * 4 + j) * SPEC_TOP_K;
                assert_eq!(s.topk_ids[o] as i64, s.tok_ids[a as usize + j + 1]);
                assert!((s.topk_logits[o] - 30.0 * (50.0f32 / 30.0).tanh()).abs() < 1e-5);
            }
        }
        for tap in 0..4 {
            for p in 0..s.l {
                assert_eq!(s.taps[(tap * s.l + p) * E], (p * 10 + tap) as u16);
            }
        }
        assert_eq!(&s.depth[..6], &[4; 6]);
        assert_eq!(h.shard(&toks, 4, 2).unwrap().anchors, vec![6, 8]);
        // A missing row (a re-prefilled token) drops every anchor that reaches over it.
        h.rows[8] = None;
        assert_eq!(h.shard(&toks, 4, 1).unwrap().anchors, vec![9]);
        h.have_taps[3] = false;
        assert!(h.shard(&toks, 4, 1).is_err());
    }

    /// The writer's output reads back through the drafter's own safetensors reader.
    #[test]
    fn safetensors_round_trip() {
        let a: Vec<i64> = vec![3, -1, 7];
        let b: Vec<u16> = vec![1, 2, 3, 4, 5, 6];
        let t = [
            StTensor { name: "anchors", dtype: "I64", shape: vec![3], data: le_bytes(&a, i64::to_le_bytes) },
            StTensor { name: "taps", dtype: "F16", shape: vec![2, 3], data: le_bytes(&b, u16::to_le_bytes) },
        ];
        let bytes = safetensors_bytes(&t, &[("policy", "4L+ws5p \"x\"".into()), ("k", "4".into())]);
        let hdr_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        assert_eq!(hdr_len % 8, 0);
        let path = std::env::temp_dir().join(format!("harvest_rt_{}.safetensors", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let mut f = crate::dspark::SafeTensorsFile::open(path.to_str().unwrap()).unwrap();
        let (info, data) = f.read_bytes("anchors").unwrap();
        assert_eq!((info.dtype.as_str(), info.shape.clone()), ("I64", vec![3]));
        assert_eq!(data, t[0].data);
        let (info, data) = f.read_bytes("taps").unwrap();
        assert_eq!((info.dtype.as_str(), info.shape.clone()), ("F16", vec![2, 3]));
        assert_eq!(data, t[1].data);
        std::fs::remove_file(&path).ok();
    }
}
