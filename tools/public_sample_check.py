#!/usr/bin/env python3
"""Blind public-sample checker for Python coding solutions.

Reads JSON `{"prompt": "...", "code": "..."}` from stdin.
Extracts ONLY public examples already present in `prompt` text:
  1. Stdin/stdout style: `Sample Input K` / `Sample Output K` (AtCoder/CF) or
     `Example K` with `Input:` / `Output:` blocks when code does not define `class Solution`.
  2. Functional `class Solution` style: `Example K: Input: a = ..., b = ... Output: ...`.

Exits 0 (prints nothing) if:
  - Code parses cleanly AND all parsed public samples pass, OR
  - No unambiguous public samples could be parsed (fail-open, never false-positive).
Exits 1 (prints concise 1-line failure reason) if:
  - SyntaxError / runtime crash / timeout on a public sample, OR
  - Unambiguous output mismatch on a public sample (unless prompt allows multiple valid outputs).
"""
import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import os


MULTI_ANSWER_RE = re.compile(
    r"any\s+(valid|correct|such|order|possible|permutation|one\s+of)|"
    r"multiple\s+(valid|possible|correct|answers|solutions)|"
    r"if\s+there\s+(are|is)\s+multiple|"
    r"in\s+any\s+order|"
    r"print\s+any\b|return\s+any\b",
    re.IGNORECASE,
)


def parse_stdin_samples(prompt: str):
    """Extract (input_str, output_str) pairs from AtCoder/Codeforces-style prompts."""
    text = prompt.replace("\r\n", "\n").replace("\r", "\n")
    samples = []

    # Pattern 1: AtCoder "Sample Input K ... Sample Output K ..."
    pat_atcoder = re.compile(
        r"Sample Input\s*\d*\s*\n+(.*?)\n+\s*Sample Output\s*\d*\s*\n+(.*?)(?=\n+\s*(?:Sample Input|Sample Output|Constraints|Note|Explanation|---|Example\s+\d|$))",
        re.DOTALL,
    )
    for m in pat_atcoder.finditer(text):
        inp = m.group(1).strip()
        raw_out = m.group(2).strip()
        # AtCoder often puts prose explanation right after a blank line following Sample Output.
        out_block = re.split(r"\n\s*\n", raw_out, maxsplit=1)[0].strip()
        if inp and out_block and len(out_block) < 4000:
            # Skip if out_block looks like English prose rather than output
            if not re.match(r"^(For example|Note|Explanation|The |Since |In |We |Here |There )", out_block):
                samples.append((inp + "\n", out_block))

    if samples:
        return samples[:3]

    # Pattern 2: Codeforces-style "Input\n...\nOutput\n..." blocks
    pat_cf = re.compile(
        r"(?:^|\n)Input\s*\n+(.*?)\n+Output\s*\n+(.*?)(?=\n+(?:Input\b|Note\b|Explanation\b|Example\b|$))",
        re.DOTALL,
    )
    for m in pat_cf.finditer(text):
        inp = m.group(1).strip()
        raw_out = m.group(2).strip()
        out_block = re.split(r"\n\s*\n", raw_out, maxsplit=1)[0].strip()
        if inp and out_block and len(inp) < 4000 and len(out_block) < 4000:
            if not re.match(r"^(The first line|Each test|Input consists|For each|Output |Print )", inp):
                samples.append((inp + "\n", out_block))

    return samples[:3]


def _py_literal_norm(s: str) -> str:
    s = s.strip()
    # Replace bare JSON literals outside quotes carefully
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = re.sub(r"\bnull\b", "None", s)
    return s


def _split_top_level_commas(s: str):
    parts = []
    cur = []
    depth = 0
    in_str = None
    esc = False
    for ch in s:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if in_str is not None:
            cur.append(ch)
            if ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def parse_functional_samples(prompt: str):
    """Extract (kwargs_dict_or_args_list, expected_val) from LeetCode-style Example blocks."""
    text = prompt.replace("\r\n", "\n").replace("\r", "\n")
    samples = []
    pat = re.compile(
        r"Input:\s*(.+?)\n+\s*Output:\s*(.+?)(?=\n|$)",
        re.MULTILINE,
    )
    for m in pat.finditer(text):
        inp_line = m.group(1).strip()
        out_line = m.group(2).strip()
        try:
            exp_val = ast.literal_eval(_py_literal_norm(out_line))
        except Exception:
            continue
        parts = _split_top_level_commas(inp_line)
        if not parts:
            continue
        kwargs = {}
        args = []
        ok = True
        for p in parts:
            if "=" in p and re.match(r"^[A-Za-z_]\w*\s*=", p):
                k, v = p.split("=", 1)
                try:
                    kwargs[k.strip()] = ast.literal_eval(_py_literal_norm(v))
                except Exception:
                    ok = False
                    break
            else:
                try:
                    args.append(ast.literal_eval(_py_literal_norm(p)))
                except Exception:
                    ok = False
                    break
        if ok and (kwargs or args):
            samples.append((kwargs if kwargs and not args else None, args if not kwargs else None, exp_val))
    return samples[:3]


def _normalize_stdout(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def _outputs_match(got: str, exp: str) -> bool:
    gn = _normalize_stdout(got)
    en = _normalize_stdout(exp)
    if gn == en:
        return True
    # Token-wise comparison (handles float tolerance and minor whitespace diffs)
    gt = gn.split()
    et = en.split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a == b:
            continue
        try:
            fa, fb = float(a), float(b)
            if math.isclose(fa, fb, rel_tol=1e-5, abs_tol=1e-5):
                continue
        except Exception:
            pass
        return False
    return True


def _values_match(got, exp) -> bool:
    if type(got) is bool or type(exp) is bool:
        return got is exp
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)):
        return math.isclose(float(got), float(exp), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)):
        return len(got) == len(exp) and all(_values_match(a, b) for a, b in zip(got, exp))
    return got == exp


def check_stdin(code: str, samples, multi_ok: bool):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        for idx, (inp, exp_out) in enumerate(samples, start=1):
            try:
                proc = subprocess.run(
                    [sys.executable, tmp_path],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=2.5,
                )
            except subprocess.TimeoutExpired:
                return f"Sample {idx} timed out (>2.5s) — likely infinite loop or O(N^2) blowup"
            if proc.returncode != 0:
                err_ln = (proc.stderr.strip().splitlines() or ["RuntimeError"])[-1][:180]
                return f"Sample {idx} crashed with {err_ln}"
            if not multi_ok and not _outputs_match(proc.stdout, exp_out):
                got_s = _normalize_stdout(proc.stdout)[:120].replace("\n", "\\n")
                exp_s = _normalize_stdout(exp_out)[:120].replace("\n", "\\n")
                return f"Sample {idx} wrong output: got `{got_s}` expected `{exp_s}`"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return None


def check_functional(code: str, samples, multi_ok: bool):
    # Extract method name from `class Solution`
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    method_name = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    method_name = item.name
                    break
    if not method_name:
        return None  # Fail-open (e.g. design class with multiple methods like LRUCache)

    # Run inside isolated subprocess for safety + strict timeout
    prelude = (
        "from typing import *\n"
        "from collections import *\n"
        "from bisect import *\n"
        "from heapq import *\n"
        "from math import *\n"
        "from itertools import *\n"
        "from functools import *\n"
        "import math, collections, heapq, bisect, itertools, functools, sys\n"
    )
    runner = f"""
import json, math, copy, sys
{prelude}
{code}

def _match(got, exp):
    if type(got) is bool or type(exp) is bool:
        return got is exp
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)):
        return math.isclose(float(got), float(exp), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)):
        return len(got) == len(exp) and all(_match(a, b) for a, b in zip(got, exp))
    return got == exp

samples = json.loads(sys.stdin.read())
multi_ok = {repr(multi_ok)}
for idx, item in enumerate(samples, start=1):
    sol = Solution()
    fn = getattr(sol, {repr(method_name)})
    kwargs, args, exp = item["kwargs"], item["args"], item["exp"]
    try:
        if kwargs is not None:
            got = fn(**copy.deepcopy(kwargs))
        else:
            got = fn(*copy.deepcopy(args))
    except TypeError as e:
        # Parameter name mismatch vs Example prose -> fail-open if it's purely signature mismatch
        if "unexpected keyword argument" in str(e):
            try:
                got = fn(*copy.deepcopy(list(kwargs.values())))
            except Exception as e2:
                print(f"Sample {{idx}} raised {{type(e2).__name__}}: {{str(e2)[:160]}}")
                sys.exit(1)
        else:
            print(f"Sample {{idx}} raised {{type(e).__name__}}: {{str(e)[:160]}}")
            sys.exit(1)
    except Exception as e:
        print(f"Sample {{idx}} raised {{type(e).__name__}}: {{str(e)[:160]}}")
        sys.exit(1)
    if not multi_ok and not _match(got, exp):
        print(f"Sample {{idx}} wrong output: got `{{repr(got)[:120]}}` expected `{{repr(exp)[:120]}}`")
        sys.exit(1)
"""
    payload = []
    for kw, ar, ex in samples:
        try:
            json.dumps({"kwargs": kw, "args": ar, "exp": ex})
            payload.append({"kwargs": kw, "args": ar, "exp": ex})
        except TypeError:
            continue
    if not payload:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(runner)
        tmp_path = tf.name
    try:
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=3.0,
            )
        except subprocess.TimeoutExpired:
            return "Public sample check timed out (>3s) — likely infinite loop or slow complexity"
        if proc.returncode != 0:
            msg = proc.stdout.strip() or (proc.stderr.strip().splitlines() or ["RuntimeError"])[-1]
            return msg[:220]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return None


def check_doctests(code: str, prompt: str):
    """Run any explicit `>>> call` / expected-output doctests already present in `prompt`."""
    lines = prompt.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    tests = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith(">>> "):
            expr = s[4:].strip()
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not nxt.startswith((">>>", '"""', "'''", "```", "#")):
                    try:
                        exp = ast.literal_eval(_py_literal_norm(nxt))
                        tests.append((expr, exp))
                    except Exception:
                        pass
        i += 1
    if not tests:
        return None
    runner = (
        "import json, math, sys\n"
        + code + "\n\n"
        "_TESTS = json.loads(sys.stdin.read())\n"
        "for _i, _t in enumerate(_TESTS):\n"
        "    _got = eval(_t['expr'], globals())\n"
        "    _exp = _t['exp']\n"
        "    if isinstance(_got, float) and isinstance(_exp, (int, float)):\n"
        "        ok = abs(_got - float(_exp)) <= 1e-4 * max(1.0, abs(float(_exp)))\n"
        "    elif isinstance(_got, tuple) and isinstance(_exp, list):\n"
        "        ok = list(_got) == _exp\n"
        "    else:\n"
        "        ok = (_got == _exp)\n"
        "    if not ok:\n"
        "        print(f'Doctest {_i+1} (`{_t[\"expr\"]}`) wrong output: got `{repr(_got)[:80]}` expected `{repr(_exp)[:80]}`')\n"
        "        sys.exit(1)\n"
    )
    payload = []
    for expr, exp in tests[:6]:
        try:
            json.dumps({"expr": expr, "exp": exp})
            payload.append({"expr": expr, "exp": exp})
        except TypeError:
            continue
    if not payload:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(runner)
        tmp_path = tf.name
    try:
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=3.0,
            )
        except subprocess.TimeoutExpired:
            return "Public doctest timed out (>3s)"
        if proc.returncode != 0:
            msg = proc.stdout.strip() or (proc.stderr.strip().splitlines() or ["RuntimeError"])[-1]
            return msg[:220]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return None


def main():
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except Exception:
        sys.exit(0)
    prompt = data.get("prompt", "")
    code = data.get("code", "")
    if not code.strip():
        print("Empty Python code block")
        sys.exit(1)
    # Handle LiveBench coding_completion prompts where the model only emits the missing suffix
    if "Only write the missing portion" in prompt:
        if re.search(r"^\s*class\s+Solution\b", code, re.M):
            print("Repeated `class Solution` header; emit ONLY the missing continuation lines to append after the partial code")
            sys.exit(1)
        m_pre = re.findall(r"```python[ \t]*\r?\n(.*?)```", prompt, re.S)
        if m_pre:
            code = m_pre[-1].rstrip("\r\n") + "\n" + code
    try:
        ast.parse(code)
    except SyntaxError as e:
        print(f"SyntaxError: {e.msg} (line {e.lineno})")
        sys.exit(1)

    multi_ok = bool(MULTI_ANSWER_RE.search(prompt))
    has_solution_cls = bool(re.search(r"\bclass\s+Solution\b", code))

    if has_solution_cls:
        samples = parse_functional_samples(prompt)
        if not samples:
            sys.exit(0)
        err = check_functional(code, samples, multi_ok)
    elif ">>> " in prompt and re.search(r"^\s*def\s+\w+\s*\(", code, re.M):
        err = check_doctests(code, prompt)
    else:
        samples = parse_stdin_samples(prompt)
        if not samples:
            sys.exit(0)
        err = check_stdin(code, samples, multi_ok)

    if err:
        print(err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
