#!/usr/bin/env python3
"""Build a Hybrid Q8_0-Attention+Emb+LM+Down / Q4_K-MoE-GateUp GGUF directly from
the Q4_K_M and Q8_0 GGUFs on disk (zero requantization, exact lossless tensor copy).

Usage:
  python3 tools/varloop/make_hybrid_q8_gguf.py \
    --q4 models/TML-d24-varloop-research-Q4_K_M.gguf \
    --q8 models/TML-d24-varloop-research-Q8_0.gguf \
    --out models/TML-d24-varloop-research-Q8_HYBRID.gguf
"""
import argparse
import os
import struct
import time

TYPE_BLOCK = {
    0: (4, 1),    # F32
    1: (2, 1),    # F16
    2: (18, 32),  # Q4_0
    6: (22, 32),  # Q5_0
    8: (34, 32),  # Q8_0
    12: (144, 256),  # Q4_K
    13: (176, 256),  # Q5_K
    14: (210, 256),  # Q6_K
    30: (2, 1),   # BF16
}


def skip_val(f, t):
    if t in (0, 1, 7):
        f.read(1)
    elif t in (2, 3):
        f.read(2)
    elif t in (4, 5, 6):
        f.read(4)
    elif t in (10, 11, 12):
        f.read(8)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(n)
    elif t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        for _ in range(n):
            skip_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF value type {t}")


def parse_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"{path} not GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(nkv):
            klen = struct.unpack("<Q", f.read(8))[0]
            k = f.read(klen).decode("utf-8", errors="replace")
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and t == 4:
                align = struct.unpack("<I", f.read(4))[0]
            elif k == "general.alignment" and t == 10:
                align = struct.unpack("<Q", f.read(8))[0]
            else:
                skip_val(f, t)
        kv_end = f.tell()
        tensors = {}
        order = []
        for _ in range(nt):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            bs, be = TYPE_BLOCK[ty]
            nel = 1
            for d in ne:
                nel *= d
            nbytes = (nel // be) * bs
            tensors[name] = (ne, ty, off, nbytes)
            order.append(name)
        data_off = ((f.tell() + align - 1) // align) * align
        f.seek(0)
        kv_raw = f.read(kv_end)
    return {
        "path": path,
        "ver": ver,
        "nt": nt,
        "nkv": nkv,
        "align": align,
        "kv_raw": kv_raw,
        "data_off": data_off,
        "tensors": tensors,
        "order": order,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", required=True)
    ap.add_argument("--q8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-q4-down", action="store_true",
                    help="Also keep Q4_K_M's mixed Q8_0/Q5_0 ffn_down_exps (~16.9 GiB instead of ~18.3 GiB)")
    args = ap.parse_args()

    t0 = time.time()
    g4 = parse_gguf(args.q4)
    g8 = parse_gguf(args.q8)
    assert set(g4["order"]) == set(g8["order"]), "Tensor name mismatch between Q4 and Q8 GGUFs"
    align = g4["align"]

    plan = []
    cur_off = 0
    q4_bytes = 0
    q8_bytes = 0
    for name in g4["order"]:
        use_q4 = name.endswith("ffn_gate_up_exps.weight") or (
            args.keep_q4_down and name.endswith("ffn_down_exps.weight")
        )
        src = g4 if use_q4 else g8
        ne, ty, rel_off, nbytes = src["tensors"][name]
        cur_off = ((cur_off + align - 1) // align) * align
        plan.append((name, src["path"], src["data_off"] + rel_off, ne, ty, cur_off, nbytes))
        cur_off += nbytes
        if use_q4:
            q4_bytes += nbytes
        else:
            q8_bytes += nbytes

    tmp_out = args.out + ".tmp"
    with open(g4["path"], "rb") as f4, open(g8["path"], "rb") as f8, open(tmp_out, "wb") as fout:
        fout.write(g4["kv_raw"])
        for name, _, _, ne, ty, dst_off, _ in plan:
            nb = name.encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)))
            fout.write(nb)
            fout.write(struct.pack("<I", len(ne)))
            fout.write(struct.pack(f"<{len(ne)}Q", *ne))
            fout.write(struct.pack("<IQ", ty, dst_off))
        pos = fout.tell()
        data_off = ((pos + align - 1) // align) * align
        if data_off > pos:
            fout.write(b"\x00" * (data_off - pos))
        BUF = 16 * 1024 * 1024
        for name, spath, src_abs, _, _, dst_off, nbytes in plan:
            target_pos = data_off + dst_off
            cur = fout.tell()
            if target_pos > cur:
                fout.write(b"\x00" * (target_pos - cur))
            sf = f4 if spath == g4["path"] else f8
            sf.seek(src_abs)
            rem = nbytes
            while rem > 0:
                chunk = sf.read(min(BUF, rem))
                if not chunk:
                    raise EOFError(f"Short read on {name}")
                fout.write(chunk)
                rem -= len(chunk)

    os.replace(tmp_out, args.out)
    tot_gib = os.path.getsize(args.out) / (1024 ** 3)
    print(
        f"[DONE] Wrote {args.out} ({tot_gib:.2f} GiB | Q4_K={q4_bytes/1024**3:.2f} GiB, "
        f"Q8_0/F32={q8_bytes/1024**3:.2f} GiB) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
