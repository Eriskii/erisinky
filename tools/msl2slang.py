#!/usr/bin/env python3
"""msl2slang: translate the engine's Metal compute kernels (src/*.metal) into Slang for the Vulkan backend.

    python3 tools/msl2slang.py            # regenerate shaders/gen/*.slang
    python3 tools/msl2slang.py --check    # exit 1 if shaders/gen/ is stale

The generated files are checked in; build.rs compiles them like any other shader. Mapping (the ABI and the MSL
compatibility layer live in shaders/_common.slang):

  - kernel `[[buffer(i)]]` params -> member i of a per-kernel push-constant struct of 8-byte pointers. `constant T & a` of a
    struct type stays a pointer (Slang auto-dereferences member access); scalar/vector references are loaded once.
  - thread/threadgroup built-ins -> SV_* inputs (threadgroups are 1-D; SIMD-groups are 32-wide subgroups).
  - template kernels -> generic functions + one entry point per [[host_name]] instantiation (macros included).
  - `threadgroup` arrays -> function-local `static groupshared`; threadgroup pointers -> TGPtr<T>; a threadgroup array
    that decays to a pointer becomes __getAddress(a[0]).
  - device/constant pointers -> physical-storage-buffer pointers (`T*`); `thread T &` params -> inout; references to
    device/constant structs -> pointers.
  - scalar 8/16-bit locals widen to 32 bits (C++ integer promotion); memory, struct, vector and array types keep widths.

The concatenation order of the engine's Metal library (Engine::load) is kept: every generated file includes the files
before it in CHAIN with INK_DECLS_ONLY defined, so it sees their declarations but not their entry points.

Kernels that need a hand port (tensor ops, simdgroup matrices) are listed in SKIP and live in hand-written shaders/*.slang.
Source-specific fixes are PATCHES: exact-text substitutions on the Metal input that fail loudly when it changes.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "shaders" / "gen"

# Engine::load concatenates these into one library, in this order; dspark.metal is a library of its own.
CHAIN = ["kernels", "prefill", "batch", "batch_opt", "verify", "kv_share", "bench_kernels", "multistream", "persona"]
STANDALONE = ["dspark"]
# Metal sources embedded in Rust (output name, file, how to find the string literal): translated like the .metal files
INLINE = [
    ("offload_pack", "offload.rs", r'const MACRO_PACK_METAL_SRC: &str = r#"(.*?)"#;'),
    ("dev_probe", "main.rs", r'let src = "(#include <metal_stdlib>\\nusing namespace metal;\\nkernel void k_w\(.*?)";'),
]

# ---------------------------------------------------------------------------------------------- per-source fixes
# (file, old, new[, count]): exact substitutions applied to the Metal text before translation. `old` must occur `count`
# times (default 1), so a patch that no longer applies is an error instead of a silent no-op.
PATCHES = [
    # MoE down rows: the 8 activation float4s and the NR per-row sums are arrays, not thread pointers
    ("kernels", "int b, thread const float4 * xv, float wk, thread float * acc)", "int b, const float4 xv[8], float wk, INOUT_PARAM float acc[NR])"),
    ("bench_kernels", "int b, thread const float4 * xv, float wk, thread float * acc)", "int b, const float4 xv[8], float wk, INOUT_PARAM float acc[NR])"),
]
# source-level macros the patched code relies on (emitted right after the includes of the named file)
EXTRA_DECLS = {}


def sc8_idiom(text):
    """Q4_K scales: `ushort sc16[4]; thread const uchar * sc8 = (thread const uchar *) sc16;` then `sc8[i]` (the bytes of
    four ushorts) -> SC8(i) (shaders/_common.slang)"""
    text = re.sub(r"thread\s+const\s+uchar\s*\*\s*sc8\s*=\s*\(\s*thread\s+const\s+uchar\s*\*\s*\)\s*sc16\s*;", "", text)
    return re.sub(r"\bsc8\s*\[", "SC8(", re.sub(r"\bsc8\s*\[([^\]]*)\]", r"SC8(\1)", text))
# kernels that need a hand port (Metal tensor ops / simdgroup matrices / threadgroup layout probes): not emitted
SKIP = set()
SKIP_PATTERNS = [r"\btensor\s*<", r"\bmpp::", r"simdgroup_matrix", r"simdgroup_multiply", r"get_destination_cooperative_tensor",
                 r"\btensor\s*\(", r"make_filled_simdgroup_matrix", r"\bsimdgroup_(?:float|half|bfloat)\d+x\d+",
                 r"\bsimdgroup_(?:load|store)\s*\(", r"\bdextents\b", r"\btensor_inline\b", r"\bexecution_simdgroups?\b"]

# ---------------------------------------------------------------------------------------------- lexical helpers
SLANG_RESERVED = {"out", "in", "inout", "ref", "sample", "line", "point", "vector", "matrix", "shared", "var", "let", "func",
                  "register", "uniform", "export", "import", "module", "where", "some", "none", "this", "property", "extension",
                  "interface", "typealias", "associatedtype", "internal", "public", "private", "throws", "try", "defer",
                  "override", "dyn", "is", "as", "centroid", "string", "globallycoherent", "nointerpolation", "linear", "snorm",
                  "unorm", "triangle", "lineadj", "triangleadj", "packoffset", "cbuffer", "tbuffer", "sampler", "discard",
                  "groupshared", "precise", "row_major", "column_major", "__subscript", "init", "This", "lambda", "expand",
                  "each", "functype", "cast", "new", "delete", "spirv_asm", "__target_switch", "__intrinsic_asm", "dynamic",
                  "TG", "Ptr", "Access", "AddressSpace"}


class Masked:
    """Code with comments and string/char literals replaced by placeholders, so regexes only see code."""

    def __init__(self, text):
        self.store = []
        out, i, n = [], 0, len(text)
        while i < n:
            if text.startswith("//", i):
                j = text.find("\n", i)
                j = n if j < 0 else j
                out.append(self._put(text[i:j], "C"))
                i = j
            elif text.startswith("/*", i):
                j = text.find("*/", i + 2)
                j = n if j < 0 else j + 2
                out.append(self._put(text[i:j], "C"))
                i = j
            elif text[i] in "\"'":
                q, j = text[i], i + 1
                while text[j] != q:
                    j += 2 if text[j] == "\\" else 1
                out.append(self._put(text[i:j + 1], "S"))
                i = j + 1
            else:
                out.append(text[i])
                i += 1
        self.code = "".join(out)

    def _put(self, s, kind):
        self.store.append(s)
        return f"\x01{kind}{len(self.store) - 1}\x02"

    def unmask(self, code):
        return re.sub(r"\x01[CS](\d+)\x02", lambda m: self.store[int(m.group(1))], code)

    def strings_only(self, code):
        return re.sub(r"\x01S(\d+)\x02", lambda m: self.store[int(m.group(1))], code)


def strip_comments(code):
    return re.sub(r"\x01C\d+\x02", " ", code)


def match_close(s, i, o="(", c=")"):
    assert s[i] == o, (s[i:i + 40], o)
    d = 0
    for j in range(i, len(s)):
        if s[j] == o:
            d += 1
        elif s[j] == c:
            d -= 1
            if d == 0:
                return j
    raise ValueError(f"unbalanced {o}{c} at {s[i:i + 80]!r}")


def split_top(s, sep=","):
    parts, d, cur = [], 0, []
    for ch in s:
        if ch in "([{<":
            d += 1
        elif ch in ")]}>":
            d -= 1
        if ch == sep and d == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


# ---------------------------------------------------------------------------------------------- type mapping
FIXED = {"uchar": "uint8_t", "char": "int8_t", "ushort": "uint16_t", "short": "int16_t", "ulong": "uint64_t", "long": "int64_t"}
WIDE = {"uchar": "uint", "char": "int", "ushort": "uint", "short": "int", "ulong": "uint64_t", "long": "int64_t"}
SCALARS = {"bool", "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "half", "float", "int8_t", "uint8_t",
           "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t", "size_t", "atomic_uint", "atomic_int",
           "atomic_float", "kv_t", "kvw_t"}


def is_builtin_value_type(t):
    t = t.strip()
    m = re.fullmatch(r"(?:packed_)?([a-z]+?)(?:[234])?", t)
    return t in SCALARS or (m is not None and m.group(1) in SCALARS)


def map_types_memory(s):
    """types as they are laid out in memory: every width kept."""
    s = re.sub(r"\bpacked_(\w+)", r"\1", s)
    s = re.sub(r"\b(uchar|char|ushort|short|ulong|long)([234])\b", lambda m: FIXED[m.group(1)] + m.group(2), s)
    s = re.sub(r"\b(uchar|char|ushort|short|ulong|long)\b", lambda m: FIXED[m.group(1)], s)
    s = re.sub(r"\bsize_t\b", "uint64_t", s)
    s = re.sub(r"\batomic_uint\b", "uint", s)
    s = re.sub(r"\batomic_int\b", "int", s)
    s = re.sub(r"\batomic_float\b", "float", s)
    return s


def map_types_code(s):
    """types in code: vectors, pointer targets, arrays, casts and template arguments keep their width; scalar 8/16-bit
    variables widen to 32 bits like C++ integer promotion would."""
    s = re.sub(r"\bpacked_(\w+)", r"\1", s)
    s = re.sub(r"\b(uchar|char|ushort|short|ulong|long)([234])\b", lambda m: FIXED[m.group(1)] + m.group(2), s)
    k = r"(uchar|char|ushort|short)"
    s = re.sub(rf"\b{k}(?=\s*(?:const\s*)?\*)", lambda m: FIXED[m.group(1)], s)              # pointer targets
    s = re.sub(rf"\(\s*{k}\s*\)", lambda m: f"({FIXED[m.group(1)]})", s)                     # C casts (truncate)
    s = re.sub(rf"\b{k}(?=\s*\()", lambda m: FIXED[m.group(1)], s)                            # functional casts
    s = re.sub(rf"<\s*{k}\s*>", lambda m: f"<{FIXED[m.group(1)]}>", s)                       # template args
    s = re.sub(rf"\b{k}(\s+\w+\s*\[)", lambda m: FIXED[m.group(1)] + m.group(2), s)           # arrays
    s = re.sub(r"\b(uchar|char|ushort|short|ulong|long)\b", lambda m: WIDE[m.group(1)], s)
    s = re.sub(r"\bsize_t\b", "uint64_t", s)
    s = re.sub(r"\batomic_uint\b", "uint", s)
    s = re.sub(r"\batomic_int\b", "int", s)
    s = re.sub(r"\batomic_float\b", "float", s)
    return s


def base_type(t):
    """`device const block_q4_K` -> `block_q4_K` (address spaces and cv-qualifiers dropped)."""
    t = re.sub(r"\b(device|constant|thread|threadgroup|const|volatile|restrict|__restrict)\b", " ", t)
    return " ".join(t.split())


# ---------------------------------------------------------------------------------------------- kernels
BUILTIN = {
    "threadgroup_position_in_grid": "_sv_gid",
    "thread_position_in_grid": "_sv_dtid",
    "thread_position_in_threadgroup": "_sv_ltid",
    "threadgroups_per_grid": "WorkgroupCount()",
    "threads_per_threadgroup": "uint3(TG, 1, 1)",
    "threads_per_grid": "(WorkgroupCount() * uint3(TG, 1, 1))",
}
BUILTIN_SCALAR = {
    "thread_index_in_threadgroup": "_sv_tid",
    "simdgroup_index_in_threadgroup": "(_sv_tid / 32u)",
    "thread_index_in_simdgroup": "WaveGetLaneIndex()",
    "simdgroups_per_threadgroup": "(TG / 32u)",
    "threads_per_simdgroup": "32u",
    "dispatch_simdgroups_per_threadgroup": "(TG / 32u)",
}
ENTRY_PARAMS = "uint3 _sv_gid : SV_GroupID, uint _sv_tid : SV_GroupIndex, uint3 _sv_ltid : SV_GroupThreadID, uint3 _sv_dtid : SV_DispatchThreadID"
ENTRY_ARGS = "_sv_gid, _sv_tid, _sv_ltid, _sv_dtid"
IMPL_PARAMS = "uint3 _sv_gid, uint _sv_tid, uint3 _sv_ltid, uint3 _sv_dtid"


def parse_param(p):
    p = " ".join(strip_comments(p).split())
    attr = None
    m = re.search(r"\[\[\s*(.*?)\s*\]\]", p)
    if m:
        attr = m.group(1)
        p = (p[:m.start()] + p[m.end():]).strip()
    m = re.fullmatch(r"(.*?)\s*(\b\w+)", p)
    assert m, p
    return m.group(1).strip(), m.group(2), attr


def generic_params(tparams):
    out = []
    for tp in split_top(tparams):
        tp = " ".join(tp.split())
        m = re.fullmatch(r"(int|uint|short|ushort|bool|typename|class)\s+(\w+)(\s*=\s*.*)?", tp)
        assert m, f"template parameter {tp!r}"
        kind, name = m.group(1), m.group(2)
        assert kind not in ("typename", "class"), f"type template parameter {tp!r} needs a hand port"
        out.append(f"let {name} : {WIDE.get(kind, kind)}")
    return ", ".join(out)


class Kernel:
    def __init__(self, name, tparams, params_src, body):
        self.name, self.tparams, self.body = name, tparams, body
        self.members = {}        # slot -> (type, name)
        self.prologue = []
        for p in split_top(params_src):
            if not strip_comments(p).strip():
                continue
            ty, nm, attr = parse_param(p)
            if attr and attr.startswith("buffer("):
                slot = int(re.fullmatch(r"buffer\(\s*(\d+)\s*\)", attr).group(1))
                bt = map_types_memory(base_type(ty.replace("*", "").replace("&", "")))
                assert slot not in self.members, f"{name}: duplicate buffer({slot})"
                self.members[slot] = (bt, nm)
                if "&" in ty and is_builtin_value_type(bt):
                    self.prologue.append(f"{bt} {nm} = *pc.{nm};")
                else:
                    self.prologue.append(f"{bt}* {nm} = pc.{nm};")
            elif attr in BUILTIN:
                t = base_type(ty)
                n = {"uint3": 3, "uint2": 2}.get(t, 1)
                v = BUILTIN[attr]
                expr = v if n == 3 else (f"{v}.xy" if n == 2 else f"{v}.x")
                self.prologue.append(f"{'uint' if n == 1 else f'uint{n}'} {nm} = {expr};")
            elif attr in BUILTIN_SCALAR:
                self.prologue.append(f"uint {nm} = {BUILTIN_SCALAR[attr]};")
            else:
                raise ValueError(f"{name}: unsupported kernel parameter {p.strip()!r}")
        assert not self.members or max(self.members) < 32, name

    def pc_struct(self):
        if not self.members:
            return f"struct PC_{self.name} {{ uint64_t _p0; }};\n"
        ms = []
        for i in range(max(self.members) + 1):
            if i in self.members:
                t, n = self.members[i]
                ms.append(f"{t}* {n};")
            else:
                ms.append(f"uint64_t _p{i};")
        return f"struct PC_{self.name} {{ {' '.join(ms)} }};\n"

    def entry(self, ename):
        pro = "".join(f"    {l}\n" for l in self.prologue)
        body = self.body.strip()
        assert body.startswith("{") and body.endswith("}")
        body = "{\n" + pro + body[1:]
        return f'[shader("compute")]\n[numthreads(TG, 1, 1)]\nvoid {ename}(uniform PC_{self.name} pc, {ENTRY_PARAMS}) ' + body + "\n"

    def emit(self):
        if self.tparams is None:
            return "#ifndef INK_DECLS_ONLY\n" + self.pc_struct() + self.entry(self.name) + "#endif\n"
        # template kernels: one concrete entry point per instantiation (instance()), not a generic function - slang
        # 2026.21 merges same-typed `static groupshared` variables of generic functions into one
        # (emitted here, where the macros the body uses are defined: they are often #undef'd before the instantiations)
        TEMPLATES[self.name] = self
        inst = "".join(self.instance(h, a) for h, a in PENDING.get(self.name, []))
        for h, a in PENDING.get(self.name, []):
            EMITTED.add(h)
        return (f"#ifndef INK_DECLS_ONLY\n{self.pc_struct()}#endif\n"
                f"// template kernel {self.name}<{', '.join(self.tnames())}>: one entry point per instantiation\n" + inst)

    def tnames(self):
        return [" ".join(tp.split()).split()[1] for tp in split_top(self.tparams)]

    def instance(self, host, targs):
        vals = [v.strip() for v in split_top(targs)]
        names = self.tnames()
        assert len(vals) == len(names), (self.name, targs)
        defs = "".join(f"#define {n} ({v})\n" for n, v in zip(names, vals))
        undefs = "".join(f"#undef {n}\n" for n in names)
        return "#ifndef INK_DECLS_ONLY\n" + defs + self.entry(host) + undefs + "#endif\n"


TEMPLATES = {}       # template kernel name -> Kernel (all files: an instantiation may live in a later file)
PENDING = {}         # template kernel -> [(host name, template args)] of the file being translated (pre-scanned)
EMITTED = set()      # host names already emitted at their template's definition


def instance_entry(host, base, targs):
    if host in EMITTED:
        return f"// {host}: emitted with template kernel {base}\n"
    return TEMPLATES[base].instance(host, targs)


def prescan_instances(code, msk):
    """all instantiations in a (masked) file: explicit ones and invocations of instantiation macros"""
    PENDING.clear()
    for m in INST.finditer(code):
        if "#" in code[max(0, code.rfind("\n", 0, m.start())):m.start()]:
            continue                                   # inside a #define
        host = msk.strings_only(m.group("host")).strip().strip('"')
        PENDING.setdefault(m.group("base"), []).append((host, m.group("targs")))
    for mm in re.finditer(r"#\s*define\s+(\w+)\(([^)]*)\)\s*(template\s*\[\[\s*host_name.*)", code):
        params = [a.strip() for a in mm.group(2).split(",")]
        mi = INST.search(mm.group(3))
        host_expr, base, targs = msk.strings_only(mi.group("host")), mi.group("base"), mi.group("targs")
        for inv in re.finditer(r"(?<![#\w])" + mm.group(1) + r"\s*\(([^()]*)\)", code[mm.end():]):
            env = dict(zip(params, [a.strip() for a in split_top(inv.group(1))]))
            host = "".join(s if q else env[a] for q, s, a in ((x[0] != "", x[0], x[1]) for x in re.findall(r'"([^"]*)"|#\s*(\w+)', host_expr)))
            ta = re.sub(r"\b(" + "|".join(params) + r")\b", lambda n: env[n.group(1)], targs)
            PENDING.setdefault(base, []).append((host, ta))


def host_name_tokens(expr):
    """`"k_mix_b_" #NS "_" #NQ` -> `k_mix_b_##NS##_##NQ` (inside a macro)"""
    parts = re.findall(r'"([^"]*)"|#\s*(\w+)', expr)
    toks = [s if s else f"{a}" for s, a in parts]
    return "##".join(t for t in toks if t)


# ---------------------------------------------------------------------------------------------- bodies / functions
def convert_param_decl(p, generic_names):
    """a non-kernel function parameter"""
    raw = strip_comments(p)
    if not raw.strip():
        return p
    s = " ".join(raw.split())
    if "INOUT_PARAM" in s:          # patched
        return s
    m = re.fullmatch(r"(.*?)\s*(\b\w+)\s*((?:\[[^\]]*\]\s*)*)", s)
    assert m, s
    ty, nm, arr = m.group(1), m.group(2), "".join(m.group(3).split())
    bt = base_type(ty.replace("*", " ").replace("&", " "))
    if "NR" in generic_names and "*" in ty and not arr:
        # row-blocked helpers (template <int NR>): `const * const * w` = NR row pointers, `thread T * acc` = NR sums
        if ty.count("*") == 2:
            return f"{bt}* {nm}[NR]"
        if re.search(r"\bthread\b", ty):
            return f"{'' if re.search(chr(92) + 'bconst' + chr(92) + 'b', ty) else 'inout '}{bt} {nm}[NR]"
    if arr:      # array parameters decay to pointers in MSL
        dims = re.findall(r"\[[^\]]*\]", arr)
        if "*" in ty:            # an array of pointers (in thread memory), read-only in the callee
            return f"{bt}{'*' * ty.count('*')} {nm}{arr}"
        if "threadgroup" in ty:
            inner = "".join(dims[1:])
            return f"TGPtr<{bt}{inner}> {nm}"
        if re.search(r"\b(device|constant)\b", ty):
            return f"{bt}* {nm} /*FIXME device array parameter*/"
        return f"{'' if re.search(chr(92) + 'bconst' + chr(92) + 'b', ty) else 'inout '}{bt} {nm}{arr}"
    if "threadgroup" in ty and "*" in ty:
        return f"TGPtr<{bt}> {nm}{arr}"
    if "threadgroup" in ty and "&" in ty:
        return f"TGPtr<{bt}> {nm}{arr} /*FIXME threadgroup reference*/"
    if "thread" in ty and "*" in ty:
        return f"{s} /*FIXME thread pointer*/"
    if "&" in ty:
        if "thread" in ty or not re.search(r"\b(device|constant)\b", ty):
            if re.search(r"\bconst\b", ty):
                return f"{bt} {nm}{arr}"
            return f"inout {bt} {nm}{arr}"
        if is_builtin_value_type(bt) and re.search(r"\bconst\b", ty) or "constant" in ty and is_builtin_value_type(bt):
            return f"{bt} {nm}{arr}"
        return f"{bt}* {nm}{arr}"
    if "*" in ty:
        stars = ty.count("*")
        return f"{bt}{'*' * stars} {nm}{arr}"
    return f"{bt} {nm}{arr}"


TG_DECL = re.compile(r"\bthreadgroup\s+((?:const\s+)?[\w:<>]+(?:\s*<[^;=]*?>)?)\s+(\w+)\s*((?:\[[^\]]*\]\s*)*)(;|=)")


def split_tg_declarators(code):
    """`threadgroup T a[N], b[M];` -> `threadgroup T a[N]; threadgroup T b[M];`"""
    def one(m):
        decls = split_top(m.group(2))
        if len(decls) == 1:
            return m.group(0)
        return " ".join(f"threadgroup {m.group(1)} {d.strip()};" for d in decls)
    return re.sub(r"\bthreadgroup\s+((?:const\s+)?\w+)\s+([^;*&()]*);", one, code)


def convert_body(code, fname):
    """function/kernel body (or a whole top-level region): declarations that depend on address spaces."""
    tg_arrays, tg_scalars = [], []
    tg_info = {}          # threadgroup array -> (element type, number of dimensions)
    code = split_tg_declarators(code)

    def tgdecl(m):
        t, n, dims, end = m.group(1), m.group(2), m.group(3), m.group(4)
        t = map_types_memory(base_type(t))
        (tg_arrays if dims.strip() else tg_scalars).append(n)
        tg_info[n] = (t, dims.count("["))
        return f"static groupshared {t} {n}{dims}{end}"
    code = TG_DECL.sub(tgdecl, code)
    code = tg_reinterpret(code, tg_info)
    # threadgroup pointers (declarations and casts)
    code = re.sub(r"\bthreadgroup\s+((?:const\s+)?[\w]+)\s*\*\s*(?:const\b)?",
                  lambda m: f"TGPtr<{map_types_memory(base_type(m.group(1)))}> ", code)
    # references to device/constant memory -> pointers
    code = re.sub(r"\b(?:constant|device)\s+((?:const\s+)?\w+)\s*&\s*(\w+)\s*=\s*([^;]+);",
                  lambda m: f"{base_type(m.group(1))}* {m.group(2)} = &({m.group(3)});", code)
    # const thread references -> copies
    code = re.sub(r"\bthread\s+const\s+(\w+)\s*&\s*(\w+)\s*=", r"let \2 =", code)
    code = re.sub(r"\bconst\s+(\w+)\s*&\s*(\w+)\s*=", lambda m: f"let {m.group(2)} =" if not m.group(1) in ("auto",) else m.group(0), code)
    # threadgroup array decay / address-of
    for n in tg_arrays:
        code = sub_address_of(code, n)
        code = tg_decay(code, n, tg_info[n][1])
    for n in tg_scalars:
        code = re.sub(rf"&\s*{n}\b(?!\s*\[)", f"__getAddress({n})", code)
    return code


def subscripts_at(code, j):
    """the `[..][..]` chain starting at code[j] (after optional spaces): (list of subscript texts, end index)"""
    subs = []
    while True:
        k = j
        while k < len(code) and code[k] in " \t":
            k += 1
        if k < len(code) and code[k] == "[":
            e = match_close(code, k, "[", "]")
            subs.append(code[k + 1:e])
            j = e + 1
        else:
            return subs, j


def tg_decay(code, n, ndims):
    """a threadgroup array (or a sub-array of it) used as a value decays to a pointer to its first element"""
    out, i = [], 0
    pat = re.compile(rf"(?<![\w.>])\b{n}\b")
    while True:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            return "".join(out)
        before = code[max(0, m.start() - 40):m.start()]
        subs, end = subscripts_at(code, m.end())
        if re.search(r"(groupshared\s+[\w<>]+\s*|__getAddress\(\s*)$", before) or len(subs) >= ndims:
            out.append(code[i:end])
        else:
            idx = "".join(f"[{s}]" for s in subs) + "[0]"
            out.append(code[i:m.start()] + f"__getAddress({n}{idx})")
        i = end


# reinterpreting threadgroup memory as another element type (Vulkan has no workgroup pointer casts): element loads and
# stores through `((threadgroup V *) p)[i]` go through helpers that split/merge vectors (shaders/_common.slang)
CAST_TG = re.compile(r"\(\s*\(\s*threadgroup\s+(?:const\s+)?(\w+)\s*\*\s*\)\s*")


DEREF_TG = re.compile(r"\*\s*\(\s*threadgroup\s+(?:const\s+)?(\w+)\s*\*\s*\)\s*")


def statement_end(code, j):
    d = 0
    while True:
        ch = code[j]
        if ch in "([{":
            d += 1
        elif ch in ")]}":
            d -= 1
        if (ch == ";" and d == 0) or d < 0:
            return j
        j += 1


def tg_deref(code):
    """`*(threadgroup V *) (p)` (as a value or as an assignment target)"""
    out, i = [], 0
    while True:
        m = DEREF_TG.search(code, i)
        if not m:
            out.append(code[i:])
            return "".join(out)
        vt = map_types_memory(m.group(1))
        j = m.end()
        e = unary_operand_end(code, j) - 1
        operand = code[j:e + 1]
        n = (re.fullmatch(r"([a-z]+?(?:\d+_t)?)([234])?", vt).group(2)) or "1"
        rest = code[e + 1:]
        ma = re.match(r"\s*(=|\+=|-=|\*=)(?!=)", rest)
        if ma:
            semi = statement_end(code, e + 1 + ma.end())
            rhs = code[e + 1 + ma.end():semi].strip()
            if ma.group(1) != "=":
                rhs = f"tgv_ld{n}({operand}, 0) {ma.group(1)[0]} ({rhs})"
            out.append(code[i:m.start()] + f"tgv_st{n}({operand}, 0, {rhs})")
            i = semi
        else:
            out.append(code[i:m.start()] + f"tgv_ld{n}({operand}, 0)")
            i = e + 1


def tg_reinterpret(code, tg_info):
    code = tg_deref(code)
    out, i = [], 0
    while True:
        m = CAST_TG.search(code, i)
        if not m:
            out.append(code[i:])
            return "".join(out)
        vt = map_types_memory(m.group(1))
        # operand: up to the `)` that closes the outer paren
        close = match_close(code, m.start(), "(", ")")
        operand = code[m.end():close]
        subs, end = subscripts_at(code, close + 1)
        if len(subs) != 1:
            out.append(code[i:m.end()])
            i = m.end()
            continue
        vm = re.fullmatch(r"([a-z]+?(?:\d+_t)?)([234])?", vt)
        n = vm.group(2) or "1"
        rest = code[end:]
        ma = re.match(r"\s*(=|\+=|-=|\*=)(?!=)", rest)
        if ma:
            # store: up to the end of the statement
            semi = end + ma.end()
            d = 0
            while True:
                ch = code[semi]
                if ch in "([{":
                    d += 1
                elif ch in ")]}":
                    d -= 1
                if ch == ";" and d == 0:
                    break
                semi += 1
            rhs = code[end + ma.end():semi].strip()
            if ma.group(1) != "=":
                rhs = f"tgv_ld{n}({operand}, {subs[0]}) {ma.group(1)[0]} ({rhs})"
            out.append(code[i:m.start()] + f"tgv_st{n}({operand}, {subs[0]}, {rhs})")
            i = semi
        else:
            out.append(code[i:m.start()] + f"tgv_ld{n}({operand}, {subs[0]})")
            i = end


def sub_address_of(code, n):
    out, i = [], 0
    pat = re.compile(rf"&\s*\(?\s*{n}\s*\[")
    while True:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            return "".join(out)
        paren = "(" in code[m.start():m.end()]
        j = match_close(code, m.end() - 1, "[", "]")
        # multi-dimensional: a[i][j]
        while True:
            k = j + 1
            while k < len(code) and code[k] in " \t":
                k += 1
            if k < len(code) and code[k] == "[":
                j = match_close(code, k, "[", "]")
            else:
                break
        inner = code[m.end() - 1:j + 1]
        if paren:
            k = j + 1
            while code[k] in " \t":
                k += 1
            assert code[k] == ")", code[m.start():k + 5]
            j = k
        out.append(code[i:m.start()])
        out.append(f"__getAddress({n}{inner})")
        i = j + 1


ARRAY_FIELDS = {}         # array members of structs (any file) -> number of dimensions: `p->f` decays to a pointer in MSL
SCALAR_FIELDS = set()


def register_struct_fields(body):
    for decl in strip_comments(body).strip("{}").split(";"):
        decl = " ".join(decl.split())
        m = re.match(r"^(?:const\s+)?[\w:<>]+\s+(.*)$", decl)
        if not m:
            continue
        for d in split_top(m.group(1)):
            d = d.strip()
            ma = re.match(r"^(\w+)\s*((?:\[[^\]]*\]\s*)+)$", d)
            if ma:
                nd = ma.group(2).count("[")
                ARRAY_FIELDS[ma.group(1)] = max(nd, ARRAY_FIELDS.get(ma.group(1), 0))
            elif re.match(r"^\w+$", d):
                SCALAR_FIELDS.add(d)


def decay_array_members(code):
    names = sorted(set(ARRAY_FIELDS) - SCALAR_FIELDS)
    if not names:
        return code
    pat = re.compile(r"(?<![\w.>])(\b\w+(?:\s*\[[^\[\]]*\])?|\(\s*\w+\s*\))\s*(->|\.)\s*(" + "|".join(names) + r")\b")
    out, i = [], 0
    while True:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            return "".join(out)
        subs, end = subscripts_at(code, m.end())
        if len(subs) >= ARRAY_FIELDS[m.group(3)]:
            out.append(code[i:end])
        else:
            idx = "".join(f"[{s}]" for s in subs)
            out.append(code[i:m.start()] + f"(&{m.group(1)}{m.group(2)}{m.group(3)}{idx}[0])")
        i = end


VEC_T = r"(?:float|half|int|uint|int16_t|uint16_t|bool)[234]"


def vector_scalar_inits(code):
    """`float4 a = 0.0f, b = 0.0f;` -> `float4 a = float4(0.0f), b = float4(0.0f);` (Slang only splats single declarators)"""
    lit = r"-?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)[fhuU]?"
    def stmt(m):
        ty, rest = m.group(1), m.group(2)
        rest = re.sub(rf"(=\s*)({lit})(\s*(?:,|$))", lambda n: f"{n.group(1)}{ty}({n.group(2)}){n.group(3)}", rest)
        return f"{ty} {rest};"
    return re.sub(rf"\b({VEC_T})\s+(\w+\s*=[^;{{}}]*);", stmt, code)


def global_rules(code):
    code = code.replace("INOUT_PARAM", "inout")
    code = decay_array_members(code)
    code = re.sub(r"\bas_type\s*<", "bit_cast<", code)
    code = re.sub(r"\b(?:metal|precise|fast)::", "", code)
    code = re.sub(r"threadgroup_barrier\s*\(\s*mem_flags::mem_threadgroup\s*\)", "GroupMemoryBarrierWithGroupSync()", code)
    code = re.sub(r"threadgroup_barrier\s*\(\s*mem_flags::mem_none\s*\)", "GroupMemoryBarrierWithGroupSync()", code)
    code = re.sub(r"threadgroup_barrier\s*\([^;]*mem_device[^;]*\)", "AllMemoryBarrierWithGroupSync()", code)
    code = re.sub(r"simdgroup_barrier\s*\(\s*mem_flags::mem_(?:threadgroup|none)\s*\)", "GroupMemoryBarrierWithWaveSync()", code)
    code = re.sub(r"simdgroup_barrier\s*\([^;]*mem_device[^;]*\)", "AllMemoryBarrierWithWaveSync()", code)
    code = re.sub(r"atomic_thread_fence\s*\([^;]*\)", "DeviceMemoryBarrier()", code)
    code = re.sub(r"\bfabs\s*\(", "abs(", code)
    code = re.sub(r"\bfmin\s*\(", "min(", code)
    code = re.sub(r"\bfmax\s*\(", "max(", code)
    code = re.sub(r"\bfract\s*\(", "frac(", code)
    code = re.sub(r"\bmix\s*\(", "lerp(", code)
    code = re.sub(r"\bpowr\s*\(", "pow(", code)
    code = re.sub(r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)h\b", r"half(\1)", code)
    code = re.sub(r"#\s*pragma\s+unroll(?:\s*\(\s*\d+\s*\))?", "[unroll]", code)
    code = re.sub(r"#\s*pragma\s+clang\s+loop\s+unroll\s*\(\s*disable\s*\)", "[loop]", code)
    code = re.sub(r"\bconst\s+auto\b", "let", code)
    code = re.sub(r"\bauto\b", "var", code)
    code = re.sub(r"\bconstexpr\s+", "static const ", code)
    code = re.sub(r"\bstatic\s+static\b", "static", code)
    # pointers: no address spaces, no const pointees / const pointers
    code = re.sub(r"\b(?:device|constant)\s+(?=(?:const\s+)?[\w]+\s*[*&])", "", code)
    code = re.sub(r"\bthread\s+(?=(?:const\s+)?[\w]+\s*[*&])", "", code)
    code = re.sub(r"\bconst\s+([\w]+)\s*\*", r"\1*", code)
    code = re.sub(r"\*\s*const\b", "*", code)
    code = re.sub(r"\b(?:restrict|__restrict)\b", "", code)
    code = re.sub(r"\binline\s+", "", code)
    code = re.sub(r"\bMETAL_FUNC\s+", "", code)
    code = re.sub(r"\bstatic\s+(?=(?:void|float|half|int|uint|bool|ushort|short|uchar|char|ulong|long|float[234]|half[234]|uint[234]|int[234]|\w+)\s+\w+\s*[<(])",
                  "", code)
    code = map_types_code(code)
    code = vector_scalar_inits(code)
    code = paren_deref_casts(code)
    code = re.sub(r"=\s*\{\s*0(?:\.0*)?f?\s*\}", "= {}", code)                  # `= {0}`: zero-fill (Slang: `{}`)
    code = re.sub(r"\b(\w+)\*(\s+\w+\s*=[^;]*?)\bnullptr\b", r"\1*\2(\1*) nullptr", code)
    return code


def paren_deref_casts(code):
    """`*(T*) e` -> `(*((T*) e))` (Slang misparses a C cast right after a unary `*`)"""
    out, i = [], 0
    pat = re.compile(r"\*\s*\(\s*([\w]+)\s*\*\s*\)\s*")
    while True:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            return "".join(out)
        j = m.end()
        e = unary_operand_end(code, j)
        if e is None:
            out.append(code[i:m.end()])
            i = m.end()
            continue
        out.append(code[i:m.start()] + f"(*(({m.group(1)}*) {code[j:e]}))")
        i = e


def unary_operand_end(code, j):
    """end of the operand of a cast/unary operator starting at code[j]: a primary (identifier or parenthesized expression)
    followed by postfix operators ([..], .x, ->x, calls); None if there is none"""
    if j < len(code) and code[j] == "(":
        e = match_close(code, j, "(", ")") + 1
    else:
        mm = re.match(r"\w+", code[j:])
        if not mm:
            return None
        e = j + mm.end()
    while True:
        k = e
        while k < len(code) and code[k] in " \t":
            k += 1
        if k < len(code) and code[k] == "[":
            e = match_close(code, k, "[", "]") + 1
        elif code.startswith("->", k) or (k < len(code) and code[k] == "." and not code[k + 1:k + 2].isdigit()):
            mm = re.match(r"(?:->|\.)\s*\w+", code[k:])
            e = k + mm.end()
        else:
            return e


def rename_reserved(code):
    return re.sub(r"\b(" + "|".join(sorted(SLANG_RESERVED, key=len, reverse=True)) + r")\b(?!\s*::)",
                  lambda m: m.group(1) + "_", code)


# ---------------------------------------------------------------------------------------------- top level
def items(code, macros=()):
    """split masked code into top-level items: ('pp', text) preprocessor lines, ('decl', text) `...;`,
    ('block', head, body, tail) `head { body } tail;` and ('raw', text) invocations of the given macros"""
    i, n = 0, len(code)
    res = []
    mre = re.compile(r"(?:(?:" + "|".join(macros) + r")\s*\([^()]*\)[ \t]*)+") if macros else None
    while i < n:
        if mre:
            m = mre.match(code, i)
            if m:
                res.append(("raw", m.group(0)))
                i = m.end()
                continue
        # whitespace / comments
        m = re.match(r"(?:\s|\x01C\d+\x02)+", code[i:])
        if m:
            res.append(("ws", m.group(0)))
            i += m.end()
            continue
        if code[i] == "#":
            j = i
            while True:
                k = code.find("\n", j)
                if k < 0:
                    k = n
                    break
                if code[k - 1] == "\\":
                    j = k + 1
                    continue
                break
            res.append(("pp", code[i:k]))
            i = k
            continue
        # statement or block at depth 0
        j, d = i, 0
        while j < n:
            ch = code[j]
            if ch in "([":
                d += 1
            elif ch in ")]":
                d -= 1
            elif ch == ";" and d == 0:
                res.append(("decl", code[i:j + 1]))
                i = j + 1
                break
            elif ch == "{" and d == 0:
                k = match_close(code, j, "{", "}")
                t = k + 1
                m2 = re.match(r"\s*;", code[t:])
                tail = m2.group(0) if m2 else ""
                res.append(("block", code[i:j], code[j:k + 1], tail))
                i = t + len(tail)
                break
            j += 1
        else:
            res.append(("decl", code[i:]))
            i = n
    return res


KERNEL_HEAD = re.compile(r"^(?:template\s*<(?P<tp>[^>]*)>\s*)?(?:\[\[[^\]]*\]\]\s*)*kernel\s+void\s+(?P<name>\w+)\s*\((?P<params>.*)\)\s*$", re.S)
INST = re.compile(r'template\s*\[\[\s*host_name\s*\((?P<host>.*?)\)\s*\]\]\s*kernel\s+void\s+(?P<base>\w+)\s*<(?P<targs>[^>]*)>\s*\([^;]*\)\s*;', re.S)
FUNC_HEAD = re.compile(r"^(?:template\s*<(?P<tp>[^>]*)>\s*)?(?P<ret>(?:(?:static|inline|METAL_FUNC)\s+)*[\w:<>]+(?:\s*[*&])?\s+)(?P<name>\w+)\s*\((?P<params>.*)\)\s*(?:const\s*)?$", re.S)


# pointers into thread memory (MSL punning a local array as another type): no Slang equivalent, needs a hand port/patch
THREAD_PTR = re.compile(r"\bthread\s+(?:const\s+)?\w+\s*\*")


class Ctx:
    def __init__(self, fname, msk):
        self.fname, self.msk = fname, msk
        self.kernels, self.skipped, self.warnings = [], [], []
        self.hand_macros = []

    def needs_hand_port(self, text):
        if any(re.search(p, text) for p in SKIP_PATTERNS):
            return True
        names = SKIPPED_GLOBAL + self.skipped + self.hand_macros
        return bool(names) and re.search(r"\b(" + "|".join(names) + r")\b", text) is not None


SKIPPED_GLOBAL = []     # functions/kernels skipped in earlier files of the chain


def translate_block(ctx, head, body, tail):
    h = strip_comments(head).strip()
    m = KERNEL_HEAD.match(h)
    if m:
        name = m.group("name")
        if name in SKIP or ctx.needs_hand_port(body) or THREAD_PTR.search(strip_comments(body)):
            ctx.skipped.append(name)
            return f"// {name}: hand port (shaders/*.slang)\n"
        k = Kernel(name, m.group("tp"), m.group("params"), convert_body(body, ctx.fname))
        ctx.kernels.append(name if m.group("tp") is None else None)
        return k.emit()
    if re.match(r"^(?:template\s*<[^>]*>\s*)?struct\b", h):
        if ctx.needs_hand_port(body):
            sn = re.search(r"struct\s+(\w+)", h).group(1)
            ctx.skipped.append(sn)
            return f"// struct {sn}: hand port (shaders/*.slang)\n"
        mt = re.match(r"^template\s*<([^>]*)>\s*struct\s+(\w+)", h)
        if mt:
            h2 = f"struct {mt.group(2)}<{generic_params(mt.group(1))}>"
        else:
            h2 = h
        register_struct_fields(body)
        return h2 + " " + map_types_memory(body) + tail
    mf = FUNC_HEAD.match(h)
    if mf and "=" not in h:
        tnames = [" ".join(x.split()).split()[-1] for x in split_top(mf.group("tp"))] if mf.group("tp") else []
        params = ", ".join(convert_param_decl(p, tnames) for p in split_top(mf.group("params")) if strip_comments(p).strip())
        if ctx.needs_hand_port(body) or "FIXME" in params or THREAD_PTR.search(strip_comments(body)):
            ctx.skipped.append(mf.group("name"))
            return f"// {mf.group('name')}: hand port (shaders/*.slang)\n"
        ret = re.sub(r"\b(static|inline|METAL_FUNC)\b", "", mf.group("ret")).strip()
        ret = re.sub(r"\b(device|constant|thread)\s+", "", ret)
        gen = f"<{generic_params(mf.group('tp'))}>" if mf.group("tp") is not None else ""
        return f"{ret} {mf.group('name')}{gen}({params}) " + convert_body(body, ctx.fname) + tail
    if re.match(r"^constant\b", h):          # constant arrays with brace initializers
        return "static const " + re.sub(r"^constant\s+", "", h) + " " + body + tail
    if re.match(r"^(enum|union)\b", h):
        return head + body + tail
    ctx.warnings.append(f"unrecognized top-level block: {h[:80]!r}")
    return head + body + tail


def translate_pp(ctx, line):
    md = re.match(r"#\s*define\s+(\w+)", line)
    if md and ctx.needs_hand_port(line[md.end():]):
        ctx.hand_macros.append(md.group(1))
    # host_name instantiations inside macros: expanded at the invocations (see expand_inst_macros)
    mi = INST.search(line)
    if mi:
        mname = re.match(r"#\s*define\s+(\w+)\(([^)]*)\)", line)
        INST_MACROS[mname.group(1)] = ([a.strip() for a in mname.group(2).split(",")], ctx.msk.strings_only(mi.group("host")),
                                       mi.group("base"), mi.group("targs"))
        return f"// instantiation macro {mname.group(1)}: expanded at its uses"
    return convert_body(line, ctx.fname)


INST_MACROS = {}     # macro -> (params, host_name expression, template kernel, template arguments)


def expand_inst_macros(ctx, text):
    """`MIXB(1, 3)` -> the instantiation the macro stands for, with `"k_mix_b_" #NS "_" #NQ` evaluated"""
    def one(m):
        params, host_expr, base, targs = INST_MACROS[m.group(1)]
        args = [a.strip() for a in split_top(m.group(2))]
        env = dict(zip(params, args))
        if base in ctx.skipped or base in SKIPPED_GLOBAL or base not in TEMPLATES:
            return f"// {m.group(0)}: hand port\n"
        host = "".join(s if s is not None and s != "" and q else env[a]
                       for q, s, a in ((x[0] != "", x[0], x[1]) for x in re.findall(r'"([^"]*)"|#\s*(\w+)', host_expr)))
        ta = re.sub(r"\b(" + "|".join(params) + r")\b", lambda n: env[n.group(1)], targs)
        return "\n" + instance_entry(host, base, ta)
    return re.sub(r"\b(" + "|".join(INST_MACROS) + r")\s*\(([^()]*)\)", one, text)


def translate_decl(ctx, text):
    t = text
    if INST.search(t):
        def inst(m):
            if m.group("base") in ctx.skipped:
                return f"// {m.group('base')}<{m.group('targs')}>: hand port\n"
            host = ctx.msk.strings_only(m.group("host")).strip()
            assert re.fullmatch(r'"\w+"', host), host
            return instance_entry(host.strip('"'), m.group("base"), m.group("targs"))
        return INST.sub(inst, t)
    s = strip_comments(t).strip()
    if ctx.needs_hand_port(s):
        m = re.search(r"(\w+)\s*(?:;|=|\[)", s)
        if m and re.match(r"^(typedef|using)\b", s):
            ctx.hand_macros.append(re.findall(r"(\w+)\s*;", s)[-1])
        return "// (hand port) " + " ".join(s.split())[:100] + "\n"
    if re.match(r"^constant\b", s):
        return re.sub(r"\bconstant\s+(?:constexpr\s+)?", "static const ", t, count=1)
    if re.match(r"^threadgroup\b", s):
        return "groupshared " + re.sub(r"^\s*threadgroup\s+", "", t)
    if re.match(r"^(typedef|using)\b", s):
        return t
    if re.search(r"\bkernel\s+void\b", s):      # declarations of kernels (prototypes): drop
        return "// " + " ".join(s.split())[:100] + "\n"
    return convert_body(t, ctx.fname)


def translate(fname, text):
    for p in PATCHES:
        if p[0] != fname:
            continue
        old, new = p[1], p[2]
        cnt = p[3] if len(p) > 3 else 1
        got = text.count(old)
        if got != cnt:
            sys.exit(f"msl2slang: patch for {fname}.metal expects {cnt} occurrence(s), found {got}:\n{old}")
        text = text.replace(old, new)
    text = sc8_idiom(text)
    msk = Masked(text)
    code = msk.code
    code = re.sub(r"^\s*#\s*include\s*<[^>]*>[ \t]*$", "", code, flags=re.M)
    code = re.sub(r"^\s*using\s+namespace\s+metal\s*;[ \t]*$", "", code, flags=re.M)
    code = rename_reserved(code)
    ctx = Ctx(fname, msk)
    prescan_instances(code, msk)
    out = []
    macros = re.findall(r"#\s*define\s+(\w+)\([^)]*\)\s*template\s*\[\[\s*host_name", code)
    for it in items(code, macros):
        kind = it[0]
        if kind == "ws":
            out.append(it[1])
        elif kind == "raw":
            out.append(expand_inst_macros(ctx, it[1]))
        elif kind == "pp":
            out.append(translate_pp(ctx, it[1]))
        elif kind == "decl":
            out.append(translate_decl(ctx, it[1]))
        else:
            out.append(translate_block(ctx, it[1], it[2], it[3]))
    code = "".join(out)
    code = global_rules(code)
    left = sorted(set(re.findall(r"\b(device|constant|thread|threadgroup)\b", strip_comments(code))))
    if left:
        ctx.warnings.append(f"address-space qualifiers left: {left}")
    return msk.unmask(code), ctx


def header(fname, deps):
    inc = "".join(f'#include "gen/{d}.slang"\n' for d in deps)
    guard = ""
    if deps:
        guard = ("#ifdef INK_DECLS_ONLY\n" + inc + "#else\n#define INK_DECLS_ONLY\n" + inc + "#undef INK_DECLS_ONLY\n#endif\n")
    return (f"// GENERATED by tools/msl2slang.py from src/{fname}.metal - edit the Metal source or the translator, not this file.\n"
            f"#pragma once\n#include \"_common.slang\"\n{guard}" + EXTRA_DECLS.get(fname, ""))


def main():
    check = "--check" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    stale, report = [], []
    for group in (CHAIN, STANDALONE):
        for i, f in enumerate(group):
            text = (SRC / f"{f}.metal").read_text()
            body, ctx = translate(f, text)
            out = header(f, group[:i] if group is CHAIN else []) + body
            path = OUT / f"{f}.slang"
            if check:
                if not path.exists() or path.read_text() != out:
                    stale.append(str(path.relative_to(ROOT)))
            else:
                path.write_text(out)
            if group is CHAIN:
                SKIPPED_GLOBAL.extend(ctx.skipped)
            report.append(f"{f}: {len([k for k in ctx.kernels if k])} kernels" +
                          (f", {len(ctx.skipped)} hand-ported: {' '.join(ctx.skipped)}" if ctx.skipped else ""))
            for w in ctx.warnings:
                report.append(f"  warning: {w}")
    for name, rs, pat in INLINE:
        m = re.search(pat, (SRC / rs).read_text(), re.S)
        assert m, f"inline Metal source {name} not found in src/{rs}"
        text = m.group(1).replace("\\n", "\n") if "\\n" in m.group(1) else m.group(1)
        body, ctx = translate(name, text)
        out = (f"// GENERATED by tools/msl2slang.py from the Metal source embedded in src/{rs} - edit that, not this file.\n"
               f"#pragma once\n#include \"_common.slang\"\n" + body)
        path = OUT / f"{name}.slang"
        if check:
            if not path.exists() or path.read_text() != out:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(out)
        report.append(f"{name} (src/{rs}): {len([k for k in ctx.kernels if k])} kernels")
    if check:
        if stale:
            sys.exit("msl2slang: stale (rerun tools/msl2slang.py): " + " ".join(stale))
        return
    print("\n".join(report))


if __name__ == "__main__":
    main()
