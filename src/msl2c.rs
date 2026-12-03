//! Metal Shading Language -> portable "ink C++" source translator.
//!
//! The kernels of this engine are written in MSL (`src/*.metal`). MSL is C++14 with a few extra
//! keywords and attributes, so one structural pass is enough to make the same source compile as
//! CUDA C++ (NVRTC), HIP C++ (hiprtc / ROCm) and plain host C++ (the CPU emulator used by tests).
//! All type and intrinsic mapping lives in `gpu/rt/ink_rt.h`; this pass only rewrites structure:
//!
//!   * `kernel void k(T* p [[buffer(N)]], uint tg [[threadgroup_position_in_grid]], ...) { body }`
//!     becomes `INK_KERNEL(k)(const ink_bind_t* __b) { T* p = (T*) __b->buf[N]; ...; body }`.
//!     Every kernel takes one pointer to a bind block (the Metal buffer table), so the host side
//!     needs no per-kernel argument layout.
//!   * template kernels plus `template [[host_name("x")]] kernel void k<...>(...);` instantiations
//!     become a device function template plus one `INK_KERNEL(x)` wrapper per instantiation.
//!   * address-space qualifiers (`device`, `thread`, `constant`, `threadgroup`) are removed;
//!     `threadgroup T x[N];` declarations become `alignas(16) __shared__ T x[N];`.
//!   * half literals (`8.0h`) become `half(8.0f)`; `char` becomes `schar` (MSL `char` is signed).
//!   * items that need Apple-only APIs (Metal 4 tensors / MetalPerformancePrimitives) are dropped,
//!     together with everything that refers to them.
//!
//! This file has no dependencies: `build.rs` includes it with `#[path]` and the runtime backends
//! call it for sources that are composed at run time.

use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K { Ws, Comment, Ident, Num, Str, Punct }

#[derive(Clone, Debug)]
struct Tok { k: K, s: String, pp: bool }

fn is_ident_start(c: u8) -> bool { c.is_ascii_alphabetic() || c == b'_' }
fn is_ident(c: u8) -> bool { c.is_ascii_alphanumeric() || c == b'_' }

fn tokenize(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut pp = false;          // inside a preprocessor directive
    let mut line_start = true;   // only whitespace since the last newline
    while i < b.len() {
        let c = b[i];
        let st = i;
        if c == b'\\' && i + 1 < b.len() && (b[i + 1] == b'\n' || (b[i + 1] == b'\r' && i + 2 < b.len() && b[i + 2] == b'\n')) {
            i += if b[i + 1] == b'\n' { 2 } else { 3 };
            out.push(Tok { k: K::Ws, s: src[st..i].to_string(), pp });
            continue;
        }
        if c == b'\n' {
            i += 1;
            out.push(Tok { k: K::Ws, s: "\n".to_string(), pp });
            pp = false;
            line_start = true;
            continue;
        }
        if c == b' ' || c == b'\t' || c == b'\r' {
            while i < b.len() && (b[i] == b' ' || b[i] == b'\t' || b[i] == b'\r') { i += 1; }
            out.push(Tok { k: K::Ws, s: src[st..i].to_string(), pp });
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                // a line comment that ends with a backslash continues (same as the C preprocessor)
                if b[i] == b'\\' && i + 1 < b.len() && b[i + 1] == b'\n' { i += 2; continue; }
                i += 1;
            }
            out.push(Tok { k: K::Comment, s: src[st..i].to_string(), pp });
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') { i += 1; }
            i = (i + 2).min(b.len());
            out.push(Tok { k: K::Comment, s: src[st..i].to_string(), pp });
            continue;
        }
        if c == b'#' && line_start { pp = true; }
        line_start = false;
        if is_ident_start(c) {
            while i < b.len() && is_ident(b[i]) { i += 1; }
            out.push(Tok { k: K::Ident, s: src[st..i].to_string(), pp });
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let hex = c == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X');
            i += 1;
            while i < b.len() {
                let d = b[i];
                if is_ident(d) || d == b'.' { i += 1; continue; }
                if (d == b'+' || d == b'-') && !hex && (b[i - 1] == b'e' || b[i - 1] == b'E') { i += 1; continue; }
                break;
            }
            out.push(Tok { k: K::Num, s: src[st..i].to_string(), pp });
            continue;
        }
        if c == b'"' || c == b'\'' {
            i += 1;
            while i < b.len() && b[i] != c { if b[i] == b'\\' { i += 1; } i += 1; }
            i = (i + 1).min(b.len());
            out.push(Tok { k: K::Str, s: src[st..i].to_string(), pp });
            continue;
        }
        i += 1;
        out.push(Tok { k: K::Punct, s: src[st..i].to_string(), pp });
    }
    out
}

fn sig(t: &Tok) -> bool { t.k != K::Ws && t.k != K::Comment }
fn is(t: &Tok, s: &str) -> bool { t.s == s && (t.k == K::Punct || t.k == K::Ident) }

/// index of the next significant token at or after `i`
fn next_sig(t: &[Tok], mut i: usize) -> Option<usize> {
    while i < t.len() { if sig(&t[i]) { return Some(i); } i += 1; }
    None
}
fn prev_sig(t: &[Tok], i: usize) -> Option<usize> {
    let mut j = i;
    while j > 0 { j -= 1; if sig(&t[j]) { return Some(j); } }
    None
}

/// index of the token that closes the bracket opened at `i`
fn match_close(t: &[Tok], i: usize) -> Option<usize> {
    let (o, c) = match t[i].s.as_str() { "(" => ("(", ")"), "{" => ("{", "}"), "[" => ("[", "]"), "<" => ("<", ">"), _ => return None };
    let mut d = 0i32;
    for j in i..t.len() {
        if t[j].k != K::Punct { continue; }
        if t[j].s == o { d += 1; } else if t[j].s == c { d -= 1; if d == 0 { return Some(j); } }
    }
    None
}

fn text(t: &[Tok]) -> String { t.iter().map(|x| x.s.as_str()).collect() }

/// Split a token stream into top-level items: preprocessor directives, function definitions,
/// and declarations that end with `;`.
fn split_items(t: &[Tok]) -> Vec<(usize, usize)> {
    let mut items = Vec::new();
    let mut i = 0;
    while i < t.len() {
        let st = i;
        if !sig(&t[i]) {
            while i < t.len() && !sig(&t[i]) { i += 1; }
            items.push((st, i));
            continue;
        }
        if t[i].pp {
            // one directive per item: it ends with its newline (a continuation line is a different token)
            while i < t.len() && t[i].pp { i += 1; if t[i - 1].s == "\n" { break; } }
            items.push((st, i));
            continue;
        }
        let mut depth = 0i32;
        let mut end = t.len();
        let mut j = i;
        while j < t.len() {
            let x = &t[j];
            if x.pp { j += 1; continue; }       // directives inside an item (e.g. #ifdef in a body) stay with it
            if x.k == K::Punct {
                match x.s.as_str() {
                    "(" | "[" => depth += 1,
                    ")" | "]" => depth -= 1,
                    "{" => {
                        if depth == 0 {
                            let is_fn = prev_sig(t, j).map_or(false, |p| is(&t[p], ")"));
                            let close = match_close(t, j).unwrap_or(t.len() - 1);
                            if is_fn { end = close + 1; break; }
                            j = close;      // struct / initializer: continue to the `;`
                        } else { depth += 1; }
                    }
                    "}" => depth -= 1,
                    ";" => if depth == 0 { end = j + 1; break; },
                    _ => {}
                }
            }
            j += 1;
        }
        items.push((st, end));
        i = end;
    }
    items
}

/// Identifiers of APIs that have no counterpart in the runtime layer: an item that uses one is dropped, with every
/// item that depends on it. (Metal 4 tensors are NOT here: `ink_rt.h` implements them.)
const APPLE_ONLY: &[&str] = &["texture2d", "texture3d", "sampler", "raytracing", "intersector", "visible_function_table"];

/// the name an item defines (function, kernel, struct, typedef or macro), if any
fn item_name(t: &[Tok]) -> Option<String> {
    let first = next_sig(t, 0)?;
    // an explicit instantiation names the template it instantiates, not itself
    if !t[first].pp && t.iter().any(|x| x.k == K::Ident && x.s == "host_name") { return None; }
    if t[first].pp {
        // #define NAME
        let d = next_sig(t, first + 1)?;
        if t[d].s != "define" { return None; }
        let n = next_sig(t, d + 1)?;
        return Some(t[n].s.clone());
    }
    if is(&t[first], "struct") || is(&t[first], "union") || is(&t[first], "class") || is(&t[first], "enum") {
        let n = next_sig(t, first + 1)?;
        if t[n].k == K::Ident { return Some(t[n].s.clone()); }
        return None;
    }
    if is(&t[first], "typedef") || is(&t[first], "using") {
        // typedef ... NAME;   using NAME = ...;
        if is(&t[first], "using") {
            let n = next_sig(t, first + 1)?;
            if t[n].s == "namespace" { return None; }
            return Some(t[n].s.clone());
        }
        let mut last = None;
        for x in t.iter() { if x.k == K::Ident { last = Some(x.s.clone()); } }
        return last;
    }
    // kernel definition: the identifier after `kernel void` (macro invocations may precede it in the item)
    if let Some(k) = t.iter().position(|x| x.k == K::Ident && x.s == "kernel" && !x.pp) {
        let v = next_sig(t, k + 1)?;
        let n = next_sig(t, v + 1)?;
        return Some(t[n].s.clone());
    }
    // function: the identifier before the first top-level `(` (skipping `<...>` of an instantiation)
    let mut depth = 0i32;
    let mut i = first;
    // skip a leading `template <...>`
    if is(&t[i], "template") {
        let n = next_sig(t, i + 1)?;
        if is(&t[n], "<") { i = match_close(t, n)? + 1; }
    }
    let mut last_ident: Option<String> = None;
    while i < t.len() {
        let x = &t[i];
        if x.k == K::Punct {
            match x.s.as_str() {
                "[" => { depth += 1; }
                "]" => { depth -= 1; }
                "(" if depth == 0 => return last_ident,
                "=" | ";" | "{" if depth == 0 => return last_ident,
                _ => {}
            }
        } else if x.k == K::Ident && depth == 0 { last_ident = Some(x.s.clone()); }
        i += 1;
    }
    None
}

fn strip_ws(mut t: &[Tok]) -> &[Tok] {
    while let Some(f) = t.first() { if sig(f) { break; } t = &t[1..]; }
    while let Some(l) = t.last() { if sig(l) { break; } t = &t[..t.len() - 1]; }
    t
}

/// General token rewrites that apply everywhere (bodies, helper functions, macro bodies).
fn rewrite_common(t: &[Tok]) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::with_capacity(t.len());
    let mut i = 0;
    let mut paren = 0i32;
    while i < t.len() {
        let x = &t[i];
        if x.k == K::Punct { if x.s == "(" { paren += 1; } else if x.s == ")" { paren -= 1; } }
        if x.k == K::Ident {
            match x.s.as_str() {
                "device" | "thread" => {
                    // drop the qualifier and the whitespace after it
                    i += 1;
                    if i < t.len() && t[i].k == K::Ws && !t[i].s.contains('\n') { i += 1; }
                    continue;
                }
                "constant" => { out.push(Tok { k: K::Ident, s: "const".into(), pp: x.pp }); i += 1; continue; }
                "matmul2d_descriptor" => {
                    // `matmul2d<mpp::tensor_ops::matmul2d_descriptor(M, N, K, tl, tr, rp, mode), exec>` -> `matmul2d<M, N, K, tl, tr, rp, mode, exec>`
                    // (a class-type template argument needs C++20; the runtime layer takes the fields as arguments)
                    if let Some(po) = next_sig(t, i + 1).filter(|&j| is(&t[j], "(")) {
                        if let Some(pc) = match_close(t, po) {
                            // drop the `mpp::tensor_ops::` qualifier already emitted
                            while let Some(last) = out.last() {
                                if last.k == K::Ws || is(last, ":") || (last.k == K::Ident && (last.s == "mpp" || last.s == "tensor_ops")) { out.pop(); } else { break; }
                            }
                            let inner = rewrite_common(&t[po + 1..pc]);
                            out.extend(inner);
                            i = pc + 1;
                            continue;
                        }
                    }
                }
                "char" => { out.push(Tok { k: K::Ident, s: "schar".into(), pp: x.pp }); i += 1; continue; }
                "threadgroup" => {
                    // declaration (`threadgroup float x[4];`) or pointer qualifier (`threadgroup float * p`)
                    // a declaration starts a statement; after `<`, `,` or `(` the word qualifies a type
                    let stmt_start = match out.iter().rev().find(|y| sig(y)) { None => true, Some(y) => y.pp || is(y, ";") || is(y, "{") || is(y, "}") };
                    let mut decl = paren <= 0 && stmt_start;      // inside parentheses: a parameter or a cast
                    let mut j = if decl { i + 1 } else { t.len() };
                    let mut ang = 0i32;
                    while j < t.len() {
                        let y = &t[j];
                        if y.k == K::Punct {
                            match y.s.as_str() {
                                "<" => ang += 1,
                                ">" => ang -= 1,
                                "*" | "&" | ")" if ang == 0 => { decl = false; break; }
                                "[" | ";" | "=" | "," if ang == 0 => { decl = true; break; }
                                _ => {}
                            }
                        }
                        j += 1;
                    }
                    i += 1;
                    // (16-byte alignment: the runtime header reads pairs of halves of a weight tile with 4-byte loads)
                    if decl { out.push(Tok { k: K::Ident, s: "alignas(16) __shared__".into(), pp: x.pp }); }
                    else if i < t.len() && t[i].k == K::Ws && !t[i].s.contains('\n') { i += 1; }
                    continue;
                }
                _ => {}
            }
        }
        if x.k == K::Num {
            let s = &x.s;
            let hex = s.starts_with("0x") || s.starts_with("0X");
            if !hex && (s.ends_with('h') || s.ends_with('H')) {
                let body = &s[..s.len() - 1];
                let f = if body.contains('.') || body.contains('e') || body.contains('E') { format!("{body}f") } else { format!("{body}.0f") };
                out.push(Tok { k: K::Ident, s: format!("half({f})"), pp: x.pp });
                i += 1;
                continue;
            }
            // MSL has no double: an unsuffixed floating literal is a float
            let last = s.as_bytes()[s.len() - 1];
            if !hex && (s.contains('.') || s.contains('e') || s.contains('E')) && (last.is_ascii_digit() || last == b'.') {
                out.push(Tok { k: K::Num, s: format!("{s}f"), pp: x.pp });
                i += 1;
                continue;
            }
        }
        out.push(x.clone());
        i += 1;
    }
    out
}

/// `[[attr]]` or `[[attr(arg)]]` starting at t[i] (which is the first `[`): (attr, arg, index after `]]`)
fn parse_attr(t: &[Tok], i: usize) -> Option<(String, String, usize)> {
    if !(is(&t[i], "[") && i + 1 < t.len() && is(&t[i + 1], "[")) { return None; }
    let close = match_close(t, i)?;                     // the outer `]`
    let inner = strip_ws(&t[i + 2..close - 1]);
    let name = inner.first()?.s.clone();
    let arg = if inner.len() > 1 {
        let o = inner.iter().position(|x| is(x, "("))?;
        let c = inner.iter().rposition(|x| is(x, ")"))?;
        text(&inner[o + 1..c])
    } else { String::new() };
    Some((name, arg, close + 1))
}

struct Param { ty: String, name: String, attr: String, arg: String }

/// parameters of a kernel definition (tokens between the parentheses, qualifiers already rewritten)
fn parse_params(t: &[Tok]) -> Result<Vec<Param>, String> {
    let mut params = Vec::new();
    let mut depth = 0i32;
    let mut st = 0;
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if t[i].k == K::Punct {
            match t[i].s.as_str() {
                "(" | "[" | "<" => depth += 1,
                ")" | "]" | ">" => depth -= 1,
                "," if depth == 0 => { pieces.push((st, i)); st = i + 1; }
                _ => {}
            }
        }
        i += 1;
    }
    if next_sig(t, st).is_some() { pieces.push((st, t.len())); }
    for (a, b) in pieces {
        let p = &t[a..b];
        let mut decl: Vec<Tok> = Vec::new();
        let (mut attr, mut arg) = (String::new(), String::new());
        let mut j = 0;
        while j < p.len() {
            if is(&p[j], "[") && j + 1 < p.len() && is(&p[j + 1], "[") {
                let (n, a2, nx) = parse_attr(p, j).ok_or("bad attribute")?;
                attr = n; arg = a2; j = nx;
                continue;
            }
            decl.push(p[j].clone());
            j += 1;
        }
        let d = strip_ws(&decl);
        let ni = d.iter().rposition(|x| x.k == K::Ident).ok_or_else(|| format!("parameter without a name: `{}`", text(d)))?;
        let name = d[ni].s.clone();
        let ty = text(strip_ws(&d[..ni]));
        if attr.is_empty() { return Err(format!("kernel parameter `{}` has no attribute", text(d))); }
        params.push(Param { ty, name, attr, arg });
    }
    Ok(params)
}

fn prologue(params: &[Param]) -> Result<String, String> {
    let mut s = String::new();
    for p in params {
        let ty = p.ty.trim();
        match p.attr.as_str() {
            "buffer" => {
                let n: usize = p.arg.trim().parse().map_err(|_| format!("buffer index `{}`", p.arg))?;
                if n >= 28 { return Err(format!("buffer index {n} too large")); }
                if let Some(base) = ty.strip_suffix('&') {
                    s += &format!(" {ty} {} = *({} *) __b->buf[{n}];", p.name, base.trim());
                } else {
                    s += &format!(" {ty} {} = ({ty}) __b->buf[{n}];", p.name);
                }
            }
            "threadgroup_position_in_grid" => s += &format!(" const {ty} {} = ink_mk<{ty}>(INK_TGX(__b), blockIdx.y + __b->goy, blockIdx.z + __b->goz);", p.name),
            "threadgroups_per_grid" => s += &format!(" const {ty} {} = ink_mk<{ty}>(INK_GX(__b), __b->gy, __b->gz);", p.name),
            "thread_position_in_grid" => s += &format!(" const {ty} {} = ink_mk<{ty}>(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y + __b->goy, blockIdx.z + __b->goz);", p.name),
            "threads_per_grid" => s += &format!(" const {ty} {} = ink_mk<{ty}>(INK_GX(__b) * INK_TGN(), __b->gy, __b->gz);", p.name),
            "thread_index_in_threadgroup" => s += &format!(" const {ty} {} = ({ty}) INK_TID();", p.name),
            "simdgroup_index_in_threadgroup" => s += &format!(" const {ty} {} = ({ty}) (INK_TID() >> 5);", p.name),
            "thread_index_in_simdgroup" => s += &format!(" const {ty} {} = ({ty}) (threadIdx.x & 31u);", p.name),
            "simdgroups_per_threadgroup" => s += &format!(" const {ty} {} = ({ty}) ((INK_TGN() + 31u) >> 5);", p.name),
            "threads_per_simdgroup" => s += &format!(" const {ty} {} = ({ty}) 32;", p.name),
            other => return Err(format!("unsupported kernel attribute [[{other}]]")),
        }
    }
    Ok(s)
}

/// host name expression of `[[host_name("a" #X "b")]]` -> token-pasted identifier text
fn host_name(arg: &str, in_macro: bool) -> String {
    let t = tokenize(arg);
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if t[i].k == K::Str { parts.push(t[i].s.trim_matches('"').to_string()); }
        else if is(&t[i], "#") { if let Some(n) = next_sig(&t, i + 1) { parts.push(t[n].s.clone()); i = n; } }
        i += 1;
    }
    if in_macro { parts.join(" ## ") } else { parts.concat() }
}

/// Rewrite every `template [[host_name(..)]] kernel void NAME<ARGS>(types);` in `t` into a wrapper kernel.
fn rewrite_instantiations(t: &[Tok], in_macro: bool) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if is(&t[i], "template") {
            if let Some(a) = next_sig(t, i + 1) {
                if is(&t[a], "[") {
                    if let Some((an, arg, nx)) = parse_attr(t, a) {
                        if an == "host_name" {
                            // kernel void NAME < ARGS > ( ... ) ;
                            let k = next_sig(t, nx);
                            let v = k.and_then(|k| next_sig(t, k + 1));
                            let n = v.and_then(|v| next_sig(t, v + 1));
                            let lt = n.and_then(|n| next_sig(t, n + 1));
                            if let (Some(k), Some(n), Some(lt)) = (k, n, lt) {
                                if is(&t[k], "kernel") && is(&t[lt], "<") {
                                    if let Some(gt) = match_close(t, lt) {
                                        if let Some(po) = next_sig(t, gt + 1) {
                                            if let Some(pc) = match_close(t, po) {
                                                let semi = next_sig(t, pc + 1).filter(|&s| is(&t[s], ";"));
                                                let hn = host_name(&arg, in_macro);
                                                let targs = text(&t[lt..=gt]);
                                                let w = format!("INK_KERNEL({hn})(const ink_bind_t * __b) {{ {}{}(__b); }} INK_REGISTER({hn})", t[n].s, targs);
                                                out.push(Tok { k: K::Ident, s: w, pp: t[i].pp });
                                                i = semi.map_or(pc + 1, |s| s + 1);
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out.push(t[i].clone());
        i += 1;
    }
    out
}

/// Translate one kernel definition item. Returns None if the item is not a kernel definition.
fn rewrite_kernel(t: &[Tok]) -> Result<Option<String>, String> {
    // find `kernel` at bracket depth 0 before the parameter list
    let mut depth = 0i32;
    let mut ki = None;
    for (i, x) in t.iter().enumerate() {
        if x.k == K::Punct {
            match x.s.as_str() { "(" | "{" => depth += 1, ")" | "}" => depth -= 1, _ => {} }
        } else if x.k == K::Ident && x.s == "kernel" && depth == 0 { ki = Some(i); break; }
    }
    let Some(ki) = ki else { return Ok(None) };
    let v = next_sig(t, ki + 1).ok_or("kernel: missing return type")?;
    let n = next_sig(t, v + 1).ok_or("kernel: missing name")?;
    let po = next_sig(t, n + 1).ok_or("kernel: missing (")?;
    if !is(&t[po], "(") { return Err(format!("kernel {}: expected `(` after the name", t[n].s)); }
    let pc = match_close(t, po).ok_or("kernel: unbalanced (")?;
    let bo = next_sig(t, pc + 1).ok_or("kernel: missing body")?;
    if !is(&t[bo], "{") { return Err(format!("kernel {}: declaration without a body", t[n].s)); }
    let bc = match_close(t, bo).ok_or_else(|| format!("kernel {}: unbalanced body", t[n].s))?;
    let name = t[n].s.clone();
    let params = parse_params(&t[po + 1..pc]).map_err(|e| format!("kernel {name}: {e}"))?;
    let pro = prologue(&params).map_err(|e| format!("kernel {name}: {e}"))?;
    // `template <...>` directly before `kernel` belongs to the kernel; anything earlier (e.g. macro
    // invocations without a `;`) is passed through.
    let mut hs = ki;
    if let Some(gt) = prev_sig(t, ki) {
        if is(&t[gt], ">") {
            let mut d = 0i32;
            let mut j = gt + 1;
            while j > 0 {
                j -= 1;
                if is(&t[j], ">") { d += 1; } else if is(&t[j], "<") { d -= 1; if d == 0 { break; } }
            }
            if let Some(tp) = prev_sig(t, j) { if is(&t[tp], "template") { hs = tp; } }
        }
    }
    let head = text(strip_ws(&t[hs..ki]));           // empty, or `template <...>`
    let body = text(&t[bo + 1..bc]);
    let mut s = text(&t[..hs]);
    if head.is_empty() {
        s += &format!("INK_KERNEL({name})(const ink_bind_t * __b) {{ INK_ENTER(__b);{pro}\n{body}}}\nINK_REGISTER({name})");
    } else {
        s += &format!("{head} INK_DEVFN void {name}(const ink_bind_t * __b) {{ INK_ENTER(__b);{pro}\n{body}}}");
    }
    s += &text(&t[bc + 1..]);
    Ok(Some(s))
}

/// Translate MSL source to ink C++ (see the module documentation). `Err` carries a message that
/// names the kernel or construct that the translator does not support.
pub fn translate(msl: &str) -> Result<String, String> {
    let toks = tokenize(msl);
    let items = split_items(&toks);
    // ---- pass 1: find Apple-only items and everything that depends on them
    let mut dropped_names: HashSet<String> = APPLE_ONLY.iter().map(|s| s.to_string()).collect();
    let mut dropped = vec![false; items.len()];
    loop {
        let mut changed = false;
        for (ix, &(a, b)) in items.iter().enumerate() {
            if dropped[ix] { continue; }
            let it = &toks[a..b];
            if next_sig(it, 0).is_none() { continue; }
            let first = next_sig(it, 0).unwrap();
            // conditional-compilation directives are never dropped
            if it[first].pp {
                let d = next_sig(it, first + 1).map(|d| it[d].s.clone()).unwrap_or_default();
                if d != "define" && d != "include" { continue; }
            }
            let own = item_name(it);
            let hit = it.iter().any(|x| x.k == K::Ident && dropped_names.contains(&x.s) && Some(&x.s) != own.as_ref());
            if hit {
                dropped[ix] = true;
                changed = true;
                if let Some(n) = own { dropped_names.insert(n); }
            }
        }
        if !changed { break; }
    }
    // ---- pass 2: emit
    let mut out = String::with_capacity(msl.len() + msl.len() / 8);
    for (ix, &(a, b)) in items.iter().enumerate() {
        let it = &toks[a..b];
        let Some(first) = next_sig(it, 0) else { out += &text(it); continue; };
        if dropped[ix] {
            let nl = it.iter().filter(|x| x.s.contains('\n')).map(|x| x.s.matches('\n').count()).sum::<usize>();
            out += &format!("/* [msl2c] dropped Apple-only item `{}` */", item_name(it).unwrap_or_default());
            for _ in 0..nl { out.push('\n'); }
            continue;
        }
        if it[first].pp {
            let d = next_sig(it, first + 1).map(|d| it[d].s.clone()).unwrap_or_default();
            if d == "include" { out += "/* [msl2c] include removed */\n"; continue; }
            if d == "define" {
                let r = rewrite_instantiations(&rewrite_common(it), true);
                out += &text(&r);
                continue;
            }
            out += &text(it);
            continue;
        }
        if is(&it[first], "using") {
            // `using namespace metal;`
            if let Some(n) = next_sig(it, first + 1) { if it[n].s == "namespace" { out += "/* [msl2c] using namespace removed */"; continue; } }
        }
        let r = rewrite_instantiations(&rewrite_common(it), false);
        match rewrite_kernel(&r)? {
            Some(s) => out += &s,
            None => out += &text(&r),
        }
    }
    Ok(out)
}

/// 64-bit FNV-1a: identifies a kernel library by its source text.
pub fn fnv1a(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in s.as_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}

/// names of the kernels a translated source defines without macros (`INK_KERNEL(name)`); used for diagnostics
pub fn kernel_names(translated: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut rest = translated;
    while let Some(p) = rest.find("INK_KERNEL(") {
        let r = &rest[p + 11..];
        if let Some(e) = r.find(')') { let n = r[..e].trim(); if !n.contains('#') && !n.is_empty() { v.push(n.to_string()); } }
        rest = r;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_signature_and_qualifiers() {
        let src = "kernel void k_x(device const uchar * W [[buffer(0)]], constant Args & a [[buffer(5)]], uint2 tgp [[threadgroup_position_in_grid]],\n ushort lane [[thread_index_in_simdgroup]]) {\n threadgroup float sh[32]; device const float * p = (device const float *) W; threadgroup float * q = sh; half h = 8.0h; }\n";
        let o = translate(src).unwrap();
        assert!(o.contains("INK_KERNEL(k_x)(const ink_bind_t * __b)"), "{o}");
        assert!(o.contains("const uchar * W = (const uchar *) __b->buf[0];"), "{o}");
        assert!(o.contains("const Args & a = *(const Args *) __b->buf[5];"), "{o}");
        assert!(o.contains("ink_mk<uint2>(INK_TGX(__b), blockIdx.y + __b->goy, blockIdx.z + __b->goz)"), "{o}");
        assert!(o.contains("__shared__ float sh[32];"), "{o}");
        assert!(o.contains("float * q = sh;"), "{o}");
        assert!(o.contains("half(8.0f)"), "{o}");
        assert!(!o.contains("device"), "{o}");
    }

    #[test]
    fn template_instantiation_in_macro() {
        let src = "template <int NS, int NQ> kernel void k_m(device float * A [[buffer(2)]], uint t [[threadgroup_position_in_grid]]) { A[t] = NS + NQ; }\n#define MIXB(NS, NQ) template [[host_name(\"k_m_\" #NS \"_\" #NQ)]] kernel void k_m<NS, NQ>(device float *, uint);\nMIXB(1, 2)\ntemplate [[host_name(\"k_id\")]] kernel void k_m<1, 1>(device float *, uint);\n";
        let o = translate(src).unwrap();
        assert!(o.contains("template <int NS, int NQ> INK_DEVFN void k_m(const ink_bind_t * __b)"), "{o}");
        assert!(o.contains("INK_KERNEL(k_m_ ## NS ## _ ## NQ)(const ink_bind_t * __b) { k_m<NS, NQ>(__b); } INK_REGISTER(k_m_ ## NS ## _ ## NQ)"), "{o}");
        assert!(o.contains("INK_KERNEL(k_id)(const ink_bind_t * __b) { k_m<1, 1>(__b); } INK_REGISTER(k_id)"), "{o}");
    }

    #[test]
    fn matmul_descriptor_becomes_template_arguments() {
        let src = "inline void f() { mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm; }\n";
        let o = translate(src).unwrap();
        assert!(o.contains("mpp::tensor_ops::matmul2d<16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate, execution_simdgroup> mm;"), "{o}");
    }

    #[test]
    fn define_after_another_directive_is_rewritten() {
        let src = "#if __METAL_VERSION__ >= 400\n#define OP(mm) mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false, \\\n    mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroup> mm\n#endif\n";
        let o = translate(src).unwrap();
        assert!(o.contains("matmul2d<16, 64, 32, false, true, false,"), "{o}");
        assert!(o.contains("#if __METAL_VERSION__ >= 400\n#define OP(mm)"), "{o}");
    }

    #[test]
    fn apple_only_items_are_dropped_with_dependents() {
        let src = "typedef texture2d<float> Op;\ninline float keep(float x) { return x; }\nkernel void k_t(device float * A [[buffer(2)]]) { Op o; }\nkernel void k_ok(device float * A [[buffer(2)]]) { A[0] = keep(1); }\n";
        let o = translate(src).unwrap();
        assert!(!o.contains("INK_KERNEL(k_t)"), "{o}");
        assert!(o.contains("INK_KERNEL(k_ok)"), "{o}");
        assert!(o.contains("inline float keep"), "{o}");
    }
}
