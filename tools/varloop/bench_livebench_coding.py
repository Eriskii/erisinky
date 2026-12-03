#!/usr/bin/env python3
"""Official LiveBench Coding (`livebench/coding`, N=128) Benchmark Runner & Grader.

Evaluates BOTH official LiveBench Coding subtasks against ALL public + private test cases:
  - LCB_generation    (78 problems: 28 Easy / 34 Med / 16 Hard; 40 functional + 38 stdin)
  - coding_completion (50 problems: 12 Easy / 29 Med / 9 Hard; 50 functional)

Computes both:
  - LiveBench Coding Official Category Score = 0.5 * LCB_generation + 0.5 * coding_completion
  - Micro accuracy across all 128 problems
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path

BENCH_DIR = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks")
CACHE_JSON = BENCH_DIR / "livebench_coding_128.json"
BIN = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop/target/release/inkling")
VL_Q4 = Path("/Users/tima/erisinky/models/TML-d24-varloop-research-Q4_K_M.gguf")


def _decode_tests(raw_priv: str) -> list[dict]:
    if not raw_priv:
        return []
    try:
        dec = pickle.loads(zlib.decompress(base64.b64decode(raw_priv.encode("utf-8"))))
        if isinstance(dec, str):
            dec = json.loads(dec)
        return dec if isinstance(dec, list) else []
    except Exception:
        try:
            dec = json.loads(raw_priv)
            return dec if isinstance(dec, list) else []
        except Exception:
            return []


def ensure_dataset() -> list[dict]:
    if CACHE_JSON.exists():
        return json.loads(CACHE_JSON.read_text())
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset
    ds = load_dataset("livebench/coding", split="test")
    rows = []
    for i, r in enumerate(ds):
        pub = json.loads(r["public_test_cases"]) if r["public_test_cases"] else []
        priv = _decode_tests(r["private_test_cases"])
        all_tests = pub + priv
        oj = r["original_json"] if isinstance(r["original_json"], dict) else {}
        meta = oj.get("metadata", {})
        if isinstance(meta, str):
            meta = json.loads(meta) if meta else {}
        ttype = all_tests[0]["testtype"] if all_tests else "stdin"
        rows.append({
            "id": f"lb_{i:03d}_{r['question_title'][:42]}",
            "question_id": r["question_id"],
            "question_title": r["question_title"],
            "task": r["task"],
            "difficulty": oj.get("difficulty", "unknown"),
            "testtype": ttype,
            "func_name": meta.get("func_name", ""),
            "prompt": r["turns"][0],
            "partial_solution": r.get("partial_solution", "") or "",
            "remainder": r.get("remainder", "") or "",
            "tests": all_tests,
            "n_public": len(pub),
            "n_private": len(priv),
        })
    CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
    CACHE_JSON.write_text(json.dumps(rows))
    print(f"Cached {len(rows)} LiveBench Coding rows -> {CACHE_JSON}", flush=True)
    return rows


def _final_model_text(text: str) -> str:
    if "<|message_model|><|content_text|>" in text:
        body = text.rsplit("<|message_model|><|content_text|>", 1)[-1]
    else:
        body = text.rsplit("<|content_text|>", 1)[-1]
    return body.split("<|end_message|>", 1)[0]


def extract_code_block(text: str, preserve_indent: bool = False) -> str:
    body = _final_model_text(text)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", body, re.S | re.I)
    if blocks:
        blk = blocks[-1]
        return blk.strip("\r\n") if preserve_indent else blk.strip()
    return body.strip("\r\n") if preserve_indent else body.strip()


def _norm_stdout_lines(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip()]


def _stdin_match(got_raw: str, exp_raw: str) -> bool:
    got = _norm_stdout_lines(got_raw)
    exp = _norm_stdout_lines(exp_raw)
    if got == exp:
        return True
    if len(got) == len(exp):
        # Allow token-by-token float tolerance (1e-5) matching LiveCodeBench evaluator
        for g_ln, e_ln in zip(got, exp):
            gt, et = g_ln.split(), e_ln.split()
            if len(gt) != len(et):
                return False
            for a, b in zip(gt, et):
                if a == b:
                    continue
                try:
                    if abs(float(a) - float(b)) > 1e-5 * max(1.0, abs(float(b))):
                        return False
                except ValueError:
                    return False
        return True
    return False


def grade_livebench_row(row: dict, raw_code: str, strict_completion: bool = True) -> tuple[bool, str]:
    if not raw_code or not raw_code.strip():
        return False, "empty"
    if row["task"] == "coding_completion":
        partial = row["partial_solution"]
        if strict_completion:
            code = partial + "\n" + raw_code
        else:
            code = raw_code if re.search(r"^\s*class\s+Solution\b", raw_code, re.M) else (partial + "\n" + raw_code)
    else:
        code = raw_code

    tests = row["tests"]
    ttype = row["testtype"]
    if ttype == "stdin":
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code)
            tf = Path(f.name)
        try:
            for ti, tc in enumerate(tests):
                try:
                    p = subprocess.run(
                        [sys.executable, str(tf)],
                        input=tc["input"],
                        capture_output=True,
                        text=True,
                        timeout=6,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"t{ti}:timeout"
                if p.returncode != 0:
                    e = (p.stderr or "").strip().splitlines()
                    return False, f"t{ti}:rc={p.returncode}:{(e[-1] if e else '')[:50]}"
                if not _stdin_match(p.stdout, tc["output"]):
                    g_s = " ".join(_norm_stdout_lines(p.stdout))[:25]
                    e_s = " ".join(_norm_stdout_lines(tc["output"]))[:25]
                    return False, f"t{ti}:got={g_s} exp={e_s}"
            return True, ""
        finally:
            tf.unlink(missing_ok=True)
    else:
        fn = row["func_name"]
        header = (
            "from typing import *\n"
            "import math, collections, heapq, bisect, itertools, functools, string, operator, re, copy, random\n"
            "from collections import defaultdict, Counter, deque, OrderedDict\n"
            "from functools import lru_cache, cache, cmp_to_key, reduce\n"
            "from itertools import accumulate, combinations, permutations, product, groupby, pairwise\n"
            "from bisect import bisect_left, bisect_right, insort\n"
            "from heapq import heappush, heappop, heapify, nlargest, nsmallest\n"
            "from math import gcd, lcm, comb, perm, ceil, floor, isqrt, inf, sqrt, log, log2\n"
            "import json, sys\n"
            "sys.setrecursionlimit(200000)\n\n"
        )
        runner = f"""
_TESTS = {json.dumps(tests)}
_fn_name = {json.dumps(fn)}
_sol = Solution() if 'Solution' in globals() else None
_callable = getattr(_sol, _fn_name, None) if _sol is not None else globals().get(_fn_name)
if _callable is None:
    raise RuntimeError(f"missing callable {{_fn_name}}")
def _eq(a, b):
    if isinstance(a, tuple) and isinstance(b, list):
        a = list(a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - float(b)) <= 1e-5 * max(1.0, abs(float(b)))
    return a == b
for _i, _tc in enumerate(_TESTS):
    _args = [json.loads(line) for line in _tc["input"].splitlines() if line.strip() != ""]
    _exp = json.loads(_tc["output"])
    _got = _callable(*_args)
    if not _eq(_got, _exp):
        raise AssertionError(f"t{{_i}}:got={{str(_got)[:25]}} exp={{str(_exp)[:25]}}")
print("LB_PASS_OK")
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(header + code + "\n" + runner)
            tf = Path(f.name)
        try:
            p = subprocess.run([sys.executable, str(tf)], capture_output=True, text=True, timeout=12)
            ok = p.returncode == 0 and "LB_PASS_OK" in p.stdout
            err = (p.stderr or p.stdout).strip().splitlines()[-1] if not ok and (p.stderr or p.stdout).strip() else ""
            return ok, err[:70]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            tf.unlink(missing_ok=True)


def self_test(rows: list[dict]) -> None:
    cc = [r for r in rows if r["task"] == "coding_completion"]
    passed = 0
    fails = []
    for r in cc:
        ok, err = grade_livebench_row(r, r["remainder"], strict_completion=True)
        if ok:
            passed += 1
        else:
            fails.append((r["id"], err))
    print(f"Self-test coding_completion ground-truth: {passed}/{len(cc)}", flush=True)
    for fid, ferr in fails[:10]:
        print(f"  FAIL {fid}: {ferr}", flush=True)
    # Also verify known-bad code fails cleanly on both stdin and functional LCB_generation
    lg_s = next(r for r in rows if r["task"] == "LCB_generation" and r["testtype"] == "stdin")
    lg_f = next(r for r in rows if r["task"] == "LCB_generation" and r["testtype"] == "functional")
    ok_s, err_s = grade_livebench_row(lg_s, "print('WRONG_LB')")
    ok_f, err_f = grade_livebench_row(lg_f, f"class Solution:\n    def {lg_f['func_name']}(self, *a): return 'WRONG'")
    assert not ok_s and not ok_f, "Stub unexpectedly passed"
    print(f"Self-test LCB_generation stub check OK (stdin='{err_s}', func='{err_f}')", flush=True)


def summarize(cfg: str, evs: list[dict], rmap: dict[str, dict]) -> dict:
    by_task: dict[str, list[dict]] = defaultdict(list)
    by_diff: dict[str, list[dict]] = defaultdict(list)
    for e in evs:
        by_task[e["task"]].append(e)
        by_diff[e["difficulty"]].append(e)
    t_scores = {}
    for tname, xs in sorted(by_task.items()):
        ok = sum(1 for x in xs if x["ok"])
        t_scores[tname] = {"pass": ok, "total": len(xs), "pct": 100.0 * ok / max(1, len(xs))}
    macro = (
        sum(v["pct"] for v in t_scores.values()) / len(t_scores)
        if t_scores else 0.0
    )
    micro_ok = sum(1 for x in evs if x["ok"])
    toks = sum(x["gen_toks"] for x in evs)
    sec = sum(x["gen_ms"] for x in evs) / 1e3
    ts = toks / sec if sec > 0 else 0.0
    al = sum(x["avg_loops"] for x in evs) / max(1, len(evs))
    print(f"\n=== LIVEBENCH CODING SUMMARY ({cfg}) ===", flush=True)
    for tname, v in t_scores.items():
        print(f"  {tname:20s}: {v['pass']:3d}/{v['total']:3d} ({v['pct']:5.1f}%)", flush=True)
    print(f"  {'OFFICIAL MACRO AVG':20s}: {macro:5.2f}%  (micro {micro_ok}/{len(evs)} = {100.0*micro_ok/max(1,len(evs)):5.1f}%)", flush=True)
    dparts = []
    for d in ["easy", "medium", "hard"]:
        if d in by_diff:
            xs = by_diff[d]
            dok = sum(1 for x in xs if x["ok"])
            dparts.append(f"{d}:{dok}/{len(xs)}({100.0*dok/len(xs):.1f}%)")
    print(f"  DIFFICULTY          : {'  '.join(dparts)}", flush=True)
    print(f"  SPEED               : {sec:.1f}s ({sec/60:.1f}m) | {ts:.1f} t/s | avgL={al:.2f}", flush=True)
    return {
        "tasks": t_scores,
        "official_macro_pct": macro,
        "micro_pass": micro_ok,
        "micro_total": len(evs),
        "micro_pct": 100.0 * micro_ok / max(1, len(evs)),
        "wall_sec": sec,
        "tok_s": ts,
        "avg_loops": al,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--task", choices=["all", "LCB_generation", "coding_completion"], default="all")
    ap.add_argument("--subset-json", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", type=Path, default=VL_Q4)
    ap.add_argument("--bin", type=Path, default=BIN)
    ap.add_argument("--dspark", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--effort", default="0.50")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--configs", default="4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+ramp:2:3:4:512:1536+fast_emit:2+sample_check")
    ap.add_argument("--save-json", type=Path, required=False, default=None)
    args = ap.parse_args()

    rows = json.loads(args.subset_json.read_text()) if args.subset_json else ensure_dataset()
    if args.self_test:
        self_test(rows)
        return

    if args.task != "all":
        rows = [r for r in rows if r["task"] == args.task]
    if args.limit > 0:
        rows = rows[: args.limit]
    rmap = {r["id"]: r for r in rows}

    prior_events: list[dict] = []
    if args.resume and args.save_json and args.save_json.exists():
        prev = json.loads(args.save_json.read_text())
        if args.configs in prev and "events" in prev[args.configs]:
            prior_events = prev[args.configs]["events"]
            done_ids = {e["id"] for e in prior_events}
            rows = [r for r in rows if r["id"] not in done_ids]
            print(f"[RESUME] Loaded {len(prior_events)} completed items; {len(rows)} remaining.", flush=True)
            if not rows:
                summarize(args.configs, prior_events, rmap)
                return

    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
        for r in rows:
            safe_p = r["prompt"].replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
            tf.write(f"{r['id']}\t{safe_p}\n")
        tsv = Path(tf.name)

    print(
        f"=== LIVEBENCH CODING ({len(rows)} probs, task={args.task}) | model={args.model.name} effort={args.effort} ctx={args.ctx} ===",
        flush=True,
    )
    cmd = [
        str(args.bin), "varloop-bench",
        "-m", str(args.model), "-c", str(args.ctx), "-n", str(args.max_new),
        "--effort", args.effort, "--prompts", str(tsv), "--policy", args.configs,
    ]
    if args.dspark:
        cmd.extend(["--dspark", str(args.dspark)])
    if args.temp is not None:
        cmd.extend(["--temp", str(args.temp)])
    if args.lora:
        cmd.extend(["--eris", str(args.lora)])

    out_payload: dict = {}
    total_target = len(prior_events) + len(rows)
    import os
    diag_log = os.environ.get("ERISINKY_L17_DIAG_LOG")
    stderr_fh = open(diag_log, "w") if diag_log else None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_fh if stderr_fh else subprocess.PIPE,
            text=True,
        )
        by_cfg: dict[str, list[dict]] = {}
        if prior_events:
            by_cfg[args.configs] = list(prior_events)
        assert proc.stdout is not None
        for ln in proc.stdout:
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            rec = json.loads(ln)
            cfg = rec["cfg"]
            r = rmap[rec["id"]]
            is_cc = r["task"] == "coding_completion"
            raw_code = extract_code_block(rec["text"], preserve_indent=is_cc)
            ok, err = grade_livebench_row(r, raw_code, strict_completion=True)
            ev = {
                "id": rec["id"],
                "question_id": r["question_id"],
                "task": r["task"],
                "difficulty": r["difficulty"],
                "testtype": r["testtype"],
                "ok": ok,
                "err": err,
                "gen_toks": int(rec["gen_toks"]),
                "gen_ms": float(rec["gen_ms"]),
                "avg_loops": float(rec.get("avg_loops", 0.0)),
                "tool_calls": int(rec.get("tool_calls", 0)),
                "mean_acc": float(rec.get("mean_acc", 1.0)),
                "think_closed": bool(rec.get("think_closed", False)),
                "trunc": "<|content_model_end_sampling|>" not in rec["text"],
                "l17_drp": int(rec.get("l17_drp", 0)),
                "l17_spk": int(rec.get("l17_spk", 0)),
                "l17_hb_ret": int(rec.get("l17_hb_ret", 0)),
                "l17_hb_pro": int(rec.get("l17_hb_pro", 0)),
                "wb_waves": int(rec.get("wb_waves", 0)),
                "wb_notes": str(rec.get("wb_notes", ""))[:3500],
                "code": raw_code[:2500],
            }
            by_cfg.setdefault(cfg, []).append(ev)
            done = len(by_cfg[cfg])
            if total_target <= 16:
                print(
                    f"  [{done:2d}/{total_target:2d}] {ev['id'][:36]:36s} ({ev['difficulty'][:4]:4s}) "
                    f"{'PASS' if ok else 'FAIL'} | {ev['gen_toks']:5d}t {ev['gen_ms']/1e3:5.1f}s "
                    f"L={ev['avg_loops']:.2f} tc={ev['tool_calls']:2d} "
                    f"drp={ev['l17_drp']} spk={ev['l17_spk']} hb={ev['l17_hb_ret']}/{ev['l17_hb_pro']} wb={ev['wb_waves']}"
                    + (f" err={err[:32]}" if not ok else ""),
                    flush=True,
                )
            if done % 5 == 0 or done == total_target:
                oks = sum(1 for x in by_cfg[cfg] if x["ok"])
                toks = sum(x["gen_toks"] for x in by_cfg[cfg])
                sec = sum(x["gen_ms"] for x in by_cfg[cfg]) / 1e3
                ts = toks / sec if sec > 0 else 0.0
                al = sum(x["avg_loops"] for x in by_cfg[cfg]) / done
                tc = sum(x["tool_calls"] for x in by_cfg[cfg])
                ma = sum(x["mean_acc"] for x in by_cfg[cfg]) / done
                tag = "FINAL" if done == total_target else f"{done:3d}/{total_target}"
                print(
                    f"[{tag}] PASS {oks:3d}/{done:3d} ({100.0*oks/done:5.1f}%) | "
                    f"{sec:6.1f}s | {ts:5.1f} t/s | avgL={al:.2f} | acc={ma:.2f} | tools={tc}",
                    flush=True,
                )
                if args.save_json:
                    out_payload[cfg] = {"events": by_cfg[cfg]}
                    args.save_json.write_text(json.dumps(out_payload, indent=2))
            if done == total_target:
                summ = summarize(cfg, by_cfg[cfg], rmap)
                out_payload[cfg] = {"summary": summ, "events": by_cfg[cfg]}
                if args.save_json:
                    args.save_json.write_text(json.dumps(out_payload, indent=2))
        proc.wait()
        if proc.returncode != 0 and proc.stderr is not None:
            print(f"[ERROR rc={proc.returncode}] {proc.stderr.read()}", file=sys.stderr)
    finally:
        if stderr_fh is not None:
            stderr_fh.close()
        tsv.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
