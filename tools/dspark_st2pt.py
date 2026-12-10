#!/usr/bin/env python3
"""Turn `inkling harvest-dspark` safetensors shards into the `torch.save` dicts `train_dspark.py` reads.

    python dspark_st2pt.py SHARD.safetensors|DIR [--out DIR] [--keep-depth] [--logits-fp16]

A directory converts every `shard_*.safetensors` in it (the `.draft.safetensors` dumps are skipped). Each output is
`<name>.pt` with `taps [4, L, 2304]` f16, `tok_ids [L+K+1]` i64, `anchors [N]` i64, `topk_ids [N, K, 64]` i64,
`topk_logits [N, K, 64]` f32 (f16 with --logits-fp16), plus `depth [L]` u8 with --keep-depth.

Checks every shard before writing it: shapes agree, anchors are in 1..L and their K labels inside tok_ids, and for a
greedy harvest (metadata temp 0) that topk_ids[:, :, 0] is the next committed token at every anchor step.
"""
import argparse
import glob
import os
import sys

import torch
from safetensors import safe_open

KEYS = ("taps", "tok_ids", "anchors", "topk_ids", "topk_logits")


def load(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        t = {k: f.get_tensor(k) for k in f.keys()}
    return t, meta


def check(t, meta, path):
    taps, tok, anc, tid, tlg = (t[k] for k in KEYS)
    assert taps.dim() == 3 and taps.shape[0] == 4 and taps.shape[2] == 2304, f"{path}: taps {tuple(taps.shape)}"
    L = taps.shape[1]
    N, K, top = tid.shape
    assert top == 64 and tlg.shape == tid.shape, f"{path}: topk {tuple(tid.shape)} / {tuple(tlg.shape)}"
    assert tok.shape == (L + K + 1,), f"{path}: tok_ids {tuple(tok.shape)}, want L + K + 1 = {L + K + 1}"
    assert anc.shape == (N,), f"{path}: anchors {tuple(anc.shape)}"
    if N:
        assert int(anc.min()) >= 1 and int(anc.max()) <= L, f"{path}: anchors outside 1..{L}"
        assert bool((anc[1:] > anc[:-1]).all()), f"{path}: anchors not ascending"
    if "k" in meta:
        assert int(meta["k"]) == K, f"{path}: metadata k {meta['k']} vs topk K {K}"
    miss = 0
    if N:
        labels = tok[anc.long()[:, None] + 1 + torch.arange(K)[None, :]]  # [N, K]: tok_ids[p0 + 1 + j]
        miss = int((tid[:, :, 0].long() != labels.long()).sum())
    greedy = float(meta.get("temp", "nan")) == 0.0
    if greedy and miss:
        # A token chosen after an L17 re-prefill is the prefill's argmax, not a verify row's: rows there are absent,
        # so no anchor reaches it. Any miss at temp 0 is an indexing error.
        raise AssertionError(f"{path}: greedy harvest but top-1 != next token at {miss} of {N * K} anchor steps")
    return L, N, K, miss, greedy


def convert(path, out_dir, keep_depth, logits_fp16):
    t, meta = load(path)
    L, N, K, miss, greedy = check(t, meta, path)
    d = {
        "taps": t["taps"].to(torch.float16),
        "tok_ids": t["tok_ids"].to(torch.int64),
        "anchors": t["anchors"].to(torch.int64),
        "topk_ids": t["topk_ids"].to(torch.int64),
        "topk_logits": t["topk_logits"].to(torch.float16 if logits_fp16 else torch.float32),
    }
    if keep_depth and "depth" in t:
        d["depth"] = t["depth"]
    name = os.path.basename(path)[: -len(".safetensors")] + ".pt"
    dst = os.path.join(out_dir or os.path.dirname(path) or ".", name)
    torch.save(d, dst)
    print(f"{path} -> {dst}: L {L} anchors {N} K {K}, top-1 != next token at {miss} of {N * K}{' (greedy)' if greedy else ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--out", default="")
    ap.add_argument("--keep-depth", action="store_true")
    ap.add_argument("--logits-fp16", action="store_true")
    a = ap.parse_args()
    if os.path.isdir(a.src):
        paths = sorted(p for p in glob.glob(os.path.join(a.src, "shard_*.safetensors")) if not p.endswith(".draft.safetensors"))
    else:
        paths = [a.src]
    if not paths:
        sys.exit(f"no shards in {a.src}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for p in paths:
        convert(p, a.out, a.keep_depth, a.logits_fp16)


if __name__ == "__main__":
    main()
