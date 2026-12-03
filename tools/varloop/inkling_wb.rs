//! `inkling-wb` v2 — Persistent, zero-dependency Rust Whiteboard State Engine.
//!
//! Keeps planning complexity (complexity budgets, banned dead ends, testable claims/invariants,
//! verified lemmas, and executable differential + N_max benchmark oracles) OUTSIDE the LLM's
//! context window, projecting only a tiny collapsed state card into `<thinking>` on demand.

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const HELP_TEXT: &str = r#"inkling-wb v2 — Persistent Rust Whiteboard State Engine

USAGE:
  inkling-wb [-b|--board PATH] <SUBCOMMAND> [ARGS...]

SUBCOMMANDS:
  budget "<N_max -> Big-O; scale guard>"   Pin complexity & value-magnitude budget
  ban "<approach>" "<reason/counterex>"    Record a permanently ruled-out approach
  claim <id> "<invariant>"                 Register a testable invariant [UNVERIFIED]
  supersede <old_id> <new_id>              Mark old claim [SUPERSEDED] to keep board clean
  lemma <id> "<verified fact/contract>"    Store verified intermediate lemma for recall
  oracle <id> --stdin|--file P|--rust P    Run differential oracle + auto-update claim status
  oracle --template                        Print ready-to-edit wb_check + wb_bench template
  board                                    Print compact collapsed state for <thinking>
  recall <query> [--full]                  Recall matching bans/claims/lemmas/oracle code
  reset                                    Clear board file
  help | --help                            Show this help

PYTHON ORACLE PRELUDE (auto-imported in `oracle --stdin` / `--file`):
  wb_check(brute, fast, examples=[((arg1, ...), exp), ...],
           gen=lambda sz: (arg1, ...), max_sz=5, per_sz=12)
  wb_bench(fast, big_args, max_ms=500.0)   # N_max worst-case latency / TLE gate
"#;

const ORACLE_TEMPLATE: &str = r#"def brute(a):
    # Tiny exact reference for small N <= 5
    ...

def fast(a):
    # Candidate optimal algorithm
    ...

examples = [
    (([5, 2, 2],), 1),
]
if wb_check(brute, fast, examples=examples, gen=lambda sz: ([random.randint(1, 5) for _ in range(sz)],), max_sz=5, per_sz=12):
    wb_bench(fast, ([random.randint(1, 1000) for _ in range(100000)],), max_ms=500.0)
"#;

const PY_PRELUDE: &str = r#"
import math, random, time, heapq, bisect, itertools, functools, collections, sys, signal
from collections import defaultdict, Counter, deque
from functools import lru_cache, cache
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop
random.seed(42)

_WB_CTX = {"phase": "init", "case": "", "args": ""}

def _wb_alarm(signum, frame):
    print(f"TIMEOUT_CTX: phase={_WB_CTX['phase']} case={_WB_CTX['case']} args={_WB_CTX['args'][:180]}", flush=True)
    sys.exit(124)

try:
    signal.signal(signal.SIGALRM, _wb_alarm)
    signal.alarm(9)
except Exception:
    pass

def wb_check(brute, fast, examples=(), gen=None, max_sz=5, per_sz=12):
    t0 = time.perf_counter()
    n_ok = 0
    _WB_CTX["phase"] = "examples"
    for idx, item in enumerate(examples):
        args, exp = item
        if not isinstance(args, tuple):
            args = (args,)
        _WB_CTX["case"] = f"example#{idx}"
        _WB_CTX["args"] = repr(args)[:200]
        b = brute(*args)
        f = fast(*args)
        if exp is not None and b != exp:
            print(f"ORACLE_BUG: example#{idx} args={repr(args)[:180]} brute={b!r} exp={exp!r}", flush=True)
            return False
        if b != f:
            print(f"COUNTEREXAMPLE: example#{idx} args={repr(args)[:180]} brute={b!r} fast={f!r}", flush=True)
            return False
        n_ok += 1
    if gen is not None:
        _WB_CTX["phase"] = "random"
        for sz in range(1, max_sz + 1):
            for k in range(per_sz):
                args = gen(sz)
                if not isinstance(args, tuple):
                    args = (args,)
                _WB_CTX["case"] = f"sz={sz}#{k}"
                _WB_CTX["args"] = repr(args)[:200]
                b = brute(*args)
                f = fast(*args)
                if b != f:
                    print(f"COUNTEREXAMPLE: sz={sz} args={repr(args)[:180]} brute={b!r} fast={f!r}", flush=True)
                    return False
                n_ok += 1
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"ALL_OK ({n_ok} cases in {ms:.1f}ms)", flush=True)
    return True

def wb_bench(fast, big_args, max_ms=500.0):
    if not isinstance(big_args, tuple):
        big_args = (big_args,)
    _WB_CTX["phase"] = "bench"
    _WB_CTX["case"] = "N_max"
    _WB_CTX["args"] = "(N_max bench)"
    t0 = time.perf_counter()
    _ = fast(*big_args)
    ms = (time.perf_counter() - t0) * 1000.0
    if ms > max_ms:
        print(f"TLE_RISK: fast took {ms:.1f}ms > limit {max_ms:.1f}ms at N_max", flush=True)
        return False
    print(f"BENCH_OK ({ms:.1f}ms <= {max_ms:.1f}ms)", flush=True)
    return True
"#;

#[derive(Default)]
struct Board {
    budget: String,
    bans: Vec<(String, String)>,
    claims: Vec<(String, String, String, String)>,
    lemmas: Vec<(String, String)>,
    oracles: Vec<(String, String, String)>,
}

fn esc_field(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "")
}

fn unesc_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(o) => {
                    out.push('\\');
                    out.push(o);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

impl Board {
    fn load(path: &Path) -> Self {
        let mut b = Self::default();
        let Ok(raw) = fs::read_to_string(path) else {
            return b;
        };
        for ln in raw.lines() {
            let parts: Vec<&str> = ln.split('\t').collect();
            match parts.first().copied() {
                Some("BUDGET") if parts.len() >= 2 => b.budget = unesc_field(parts[1]),
                Some("BAN") if parts.len() >= 3 => b.bans.push((unesc_field(parts[1]), unesc_field(parts[2]))),
                Some("CLAIM") if parts.len() >= 5 => b.claims.push((
                    unesc_field(parts[1]),
                    unesc_field(parts[2]),
                    unesc_field(parts[3]),
                    unesc_field(parts[4]),
                )),
                Some("LEMMA") if parts.len() >= 3 => b.lemmas.push((unesc_field(parts[1]), unesc_field(parts[2]))),
                Some("ORACLE") if parts.len() >= 4 => b.oracles.push((
                    unesc_field(parts[1]),
                    unesc_field(parts[2]),
                    unesc_field(parts[3]),
                )),
                _ => {}
            }
        }
        b
    }

    fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mut out = String::new();
        if !self.budget.is_empty() {
            out.push_str(&format!("BUDGET\t{}\n", esc_field(&self.budget)));
        }
        for (a, r) in &self.bans {
            out.push_str(&format!("BAN\t{}\t{}\n", esc_field(a), esc_field(r)));
        }
        for (id, st, txt, ev) in &self.claims {
            out.push_str(&format!(
                "CLAIM\t{}\t{}\t{}\t{}\n",
                esc_field(id),
                esc_field(st),
                esc_field(txt),
                esc_field(ev)
            ));
        }
        for (id, txt) in &self.lemmas {
            out.push_str(&format!("LEMMA\t{}\t{}\n", esc_field(id), esc_field(txt)));
        }
        for (cid, res, code) in &self.oracles {
            out.push_str(&format!(
                "ORACLE\t{}\t{}\t{}\n",
                esc_field(cid),
                esc_field(res),
                esc_field(code)
            ));
        }
        fs::write(path, out)
    }

    fn render_collapsed(&self) -> String {
        let mut s = String::from("=== WHITEBOARD STATE (COLLAPSED) ===\n");
        if !self.budget.is_empty() {
            s.push_str(&format!("BUDGET: {}\n", self.budget));
        }
        if !self.bans.is_empty() {
            s.push_str("BANNED:\n");
            for (a, r) in &self.bans {
                s.push_str(&format!("  - {} => {}\n", a, r));
            }
        }
        let active_claims: Vec<_> = self.claims.iter().filter(|c| c.1 != "SUPERSEDED").collect();
        if !active_claims.is_empty() {
            s.push_str("CLAIMS:\n");
            for (id, st, txt, ev) in active_claims {
                if ev.is_empty() {
                    s.push_str(&format!("  - [{}] {}: {}\n", st, id, txt));
                } else {
                    s.push_str(&format!("  - [{}] {}: {} | {}\n", st, id, txt, ev));
                }
            }
        }
        if !self.lemmas.is_empty() {
            s.push_str("LEMMAS:\n");
            for (id, txt) in &self.lemmas {
                s.push_str(&format!("  - {}: {}\n", id, txt));
            }
        }
        if self.budget.is_empty() && self.bans.is_empty() && self.claims.is_empty() && self.lemmas.is_empty() {
            s.push_str("(empty)\n");
        }
        s
    }
}

fn run_with_timeout(cmd: &mut Command, timeout_secs: u64) -> Result<(i32, String, String), String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn failed: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("TIMEOUT ({timeout_secs}s)"));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("wait failed: {e}")),
        }
    };
    let mut stdout = String::new();
    let mut stderr = String::new();
    if let Some(mut o) = child.stdout.take() {
        let _ = o.read_to_string(&mut stdout);
    }
    if let Some(mut e) = child.stderr.take() {
        let _ = e.read_to_string(&mut stderr);
    }
    Ok((status.code().unwrap_or(-1), stdout, stderr))
}

fn run_py_oracle(script: &str) -> (String, String) {
    let full = format!("{PY_PRELUDE}\n# --- USER ORACLE ---\n{script}\n");
    let pid = std::process::id();
    let tmp = PathBuf::from(format!("/tmp/inkling_wb_oracle_{pid}.py"));
    if let Err(e) = fs::write(&tmp, &full) {
        return ("ERROR".into(), format!("write tmp failed: {e}"));
    }
    let py = env::var("ERISINKY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut cmd = Command::new(&py);
    cmd.arg(&tmp);
    let res = run_with_timeout(&mut cmd, 11);
    let _ = fs::remove_file(&tmp);
    match res {
        Err(e) => ("ERROR".into(), e),
        Ok((rc, out, err)) => {
            let out_t = out.trim();
            let err_t = err.trim();
            if out_t.contains("TIMEOUT_CTX:") {
                let line = out_t.lines().find(|l| l.contains("TIMEOUT_CTX:")).unwrap_or(out_t).to_string();
                ("ERROR".into(), line)
            } else if out_t.contains("TLE_RISK:") {
                let line = out_t.lines().find(|l| l.contains("TLE_RISK:")).unwrap_or(out_t).to_string();
                ("TLE_RISK".into(), line)
            } else if out_t.contains("COUNTEREXAMPLE:") {
                let line = out_t.lines().find(|l| l.contains("COUNTEREXAMPLE:")).unwrap_or(out_t).to_string();
                ("FALSIFIED".into(), line)
            } else if out_t.contains("ORACLE_BUG:") {
                let line = out_t.lines().find(|l| l.contains("ORACLE_BUG:")).unwrap_or(out_t).to_string();
                ("ORACLE_BUG".into(), line)
            } else if rc == 0 && (out_t.contains("ALL_OK") || out_t.contains("BENCH_OK")) {
                let summary = out_t
                    .lines()
                    .filter(|l| l.contains("ALL_OK") || l.contains("BENCH_OK"))
                    .collect::<Vec<_>>()
                    .join(" + ");
                ("VERIFIED".into(), summary)
            } else {
                let msg = if !err_t.is_empty() {
                    err_t.lines().last().unwrap_or(err_t).to_string()
                } else if !out_t.is_empty() {
                    out_t.lines().last().unwrap_or(out_t).to_string()
                } else {
                    format!("exit={rc} (no output — did you call wb_check(...) or wb_bench(...)?)")
                };
                ("ERROR".into(), msg)
            }
        }
    }
}

fn run_rust_oracle(script: &str) -> (String, String) {
    let pid = std::process::id();
    let src = PathBuf::from(format!("/tmp/inkling_wb_oracle_{pid}.rs"));
    let bin = PathBuf::from(format!("/tmp/inkling_wb_oracle_{pid}_bin"));
    if let Err(e) = fs::write(&src, script) {
        return ("ERROR".into(), format!("write tmp failed: {e}"));
    }
    let mut cc = Command::new("rustc");
    cc.args(["-O", "-o"]).arg(&bin).arg(&src);
    let comp = run_with_timeout(&mut cc, 15);
    let _ = fs::remove_file(&src);
    match comp {
        Err(e) => return ("ERROR".into(), format!("rustc: {e}")),
        Ok((rc, _, err)) if rc != 0 => {
            let line = err.lines().find(|l| l.contains("error")).unwrap_or(err.trim());
            return ("ERROR".into(), format!("compile error: {line}"));
        }
        Ok(_) => {}
    }
    let mut run = Command::new(&bin);
    let res = run_with_timeout(&mut run, 10);
    let _ = fs::remove_file(&bin);
    match res {
        Err(e) => ("ERROR".into(), e),
        Ok((rc, out, err)) => {
            let out_t = out.trim();
            if rc == 0 && out_t.contains("ALL_OK") {
                ("VERIFIED".into(), out_t.lines().last().unwrap_or("ALL_OK").to_string())
            } else if out_t.contains("COUNTEREXAMPLE:") {
                ("FALSIFIED".into(), out_t.lines().find(|l| l.contains("COUNTEREXAMPLE:")).unwrap_or(out_t).to_string())
            } else {
                let msg = if !err.trim().is_empty() {
                    err.trim().lines().last().unwrap_or("").to_string()
                } else {
                    out_t.lines().last().unwrap_or(&format!("exit={rc}")).to_string()
                };
                ("ERROR".into(), msg)
            }
        }
    }
}

fn main() {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") && !args.iter().any(|a| a == "--stdin") {
        print!("{HELP_TEXT}");
        return;
    }
    let mut board_path = PathBuf::from(env::var("WB_FILE").unwrap_or_else(|_| "/tmp/inkling_wb.wb".to_string()));
    if args.len() >= 2 && (args[0] == "--board" || args[0] == "-b") {
        board_path = PathBuf::from(&args[1]);
        args.drain(0..2);
    }
    let Some(cmd) = args.first().map(|s| s.as_str()) else {
        print!("{HELP_TEXT}");
        return;
    };

    if cmd == "help" {
        print!("{HELP_TEXT}");
        return;
    }
    if cmd == "reset" {
        let _ = fs::remove_file(&board_path);
        println!("WB_RESET {}", board_path.display());
        return;
    }
    if cmd == "oracle" && args.iter().any(|a| a == "--template") {
        print!("{ORACLE_TEMPLATE}");
        return;
    }

    let mut b = Board::load(&board_path);
    match cmd {
        "budget" => {
            b.budget = args[1..].join(" ");
            b.save(&board_path).expect("save board");
            println!("OK budget set");
        }
        "ban" => {
            if args.len() < 3 {
                eprintln!("Usage: inkling-wb ban <approach> <reason>");
                std::process::exit(2);
            }
            let app = args[1].clone();
            let reason = args[2..].join(" ");
            if !b.bans.iter().any(|(a, _)| a == &app) {
                b.bans.push((app, reason));
            }
            b.save(&board_path).expect("save board");
            println!("OK banned");
        }
        "claim" => {
            if args.len() < 3 {
                eprintln!("Usage: inkling-wb claim <id> <invariant>");
                std::process::exit(2);
            }
            let id = args[1].clone();
            let txt = args[2..].join(" ");
            if let Some(c) = b.claims.iter_mut().find(|x| x.0 == id) {
                c.1 = "UNVERIFIED".into();
                c.2 = txt;
                c.3.clear();
            } else {
                b.claims.push((id, "UNVERIFIED".into(), txt, String::new()));
            }
            b.save(&board_path).expect("save board");
            println!("OK claim registered");
        }
        "supersede" => {
            if args.len() < 2 {
                eprintln!("Usage: inkling-wb supersede <old_id> [new_id]");
                std::process::exit(2);
            }
            let old_id = &args[1];
            let note = args.get(2).map(|n| format!("superseded by {n}")).unwrap_or_else(|| "superseded".into());
            if let Some(c) = b.claims.iter_mut().find(|x| &x.0 == old_id) {
                c.1 = "SUPERSEDED".into();
                c.3 = note;
                b.save(&board_path).expect("save board");
                println!("OK claim {old_id} superseded");
            } else {
                println!("WARN claim {old_id} not found");
            }
        }
        "lemma" => {
            if args.len() < 3 {
                eprintln!("Usage: inkling-wb lemma <id> <text>");
                std::process::exit(2);
            }
            let id = args[1].clone();
            let txt = args[2..].join(" ");
            if let Some(l) = b.lemmas.iter_mut().find(|x| x.0 == id) {
                l.1 = txt;
            } else {
                b.lemmas.push((id, txt));
            }
            b.save(&board_path).expect("save board");
            println!("OK lemma stored");
        }
        "oracle" => {
            if args.len() < 3 {
                eprintln!("Usage: inkling-wb oracle <claim_id> (--file PATH | --stdin | --rust PATH | --template)");
                std::process::exit(2);
            }
            let cid = args[1].clone();
            let (is_rust, script) = match args[2].as_str() {
                "--file" => {
                    let p = args.get(3).expect("missing --file path");
                    (false, fs::read_to_string(p).expect("read oracle script"))
                }
                "--rust" => {
                    let p = args.get(3).expect("missing --rust path");
                    (true, fs::read_to_string(p).expect("read rust oracle script"))
                }
                "--stdin" => {
                    let mut buf = String::new();
                    io::stdin().read_to_string(&mut buf).expect("read stdin");
                    (false, buf)
                }
                _ => {
                    eprintln!("Expected --file PATH, --rust PATH, --stdin, or --template");
                    std::process::exit(2);
                }
            };
            let (status, line) = if is_rust {
                run_rust_oracle(&script)
            } else {
                run_py_oracle(&script)
            };
            if let Some(c) = b.claims.iter_mut().find(|x| x.0 == cid) {
                c.1 = status.clone();
                c.3 = line.clone();
            } else {
                b.claims.push((cid.clone(), status.clone(), "(oracle claim)".into(), line.clone()));
            }
            let stored = if script.len() > 32768 { script[..32768].to_string() } else { script };
            b.oracles.retain(|x| x.0 != cid);
            b.oracles.push((cid.clone(), format!("[{status}] {line}"), stored));
            b.save(&board_path).expect("save board");
            println!("[{status}] {cid}: {line}");
        }
        "board" => {
            print!("{}", b.render_collapsed());
        }
        "recall" => {
            let full = args.iter().any(|a| a == "--full");
            let q = args[1..]
                .iter()
                .filter(|a| *a != "--full")
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            let mut hits = 0usize;
            for (a, r) in &b.bans {
                if q.is_empty() || a.to_lowercase().contains(&q) || r.to_lowercase().contains(&q) {
                    println!("BAN: {} => {}", a, r);
                    hits += 1;
                }
            }
            for (id, st, txt, ev) in &b.claims {
                if q.is_empty() || id.to_lowercase().contains(&q) || txt.to_lowercase().contains(&q) || ev.to_lowercase().contains(&q) {
                    println!("CLAIM [{}] {}: {} | {}", st, id, txt, ev);
                    hits += 1;
                }
            }
            for (id, txt) in &b.lemmas {
                if q.is_empty() || id.to_lowercase().contains(&q) || txt.to_lowercase().contains(&q) {
                    println!("LEMMA {}: {}", id, txt);
                    hits += 1;
                }
            }
            for (cid, res, code) in &b.oracles {
                if !q.is_empty() && (cid.to_lowercase() == q || q == "code" || q == "oracle") {
                    if full || code.len() <= 2400 {
                        println!("ORACLE {}: {}\n--- SCRIPT ---\n{}", cid, res, code);
                    } else {
                        println!(
                            "ORACLE {}: {}\n--- SCRIPT ---\n{}\n... [TRUNCATED: {} chars omitted — pass --full to view complete script]",
                            cid,
                            res,
                            &code[..2400],
                            code.len() - 2400
                        );
                    }
                    hits += 1;
                }
            }
            if hits == 0 {
                println!("(no recall matches for '{}')", q);
            }
        }
        other => {
            eprintln!("Unknown subcommand: {other}\nRun `inkling-wb --help` for usage.");
            std::process::exit(2);
        }
    }
}
