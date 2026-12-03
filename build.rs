//! Compiles the Vulkan backend's Slang compute shaders (`shaders/*.slang`) to SPIR-V and generates the kernel table
//! that `src/gpu/vulkan.rs` loads (`$OUT_DIR/vk_kernels.rs`). On macOS the Metal backend compiles MSL at runtime,
//! so nothing happens here.
//!
//! - Every `[shader("compute")]` entry point is a kernel, named by its function name (the Metal kernel / `host_name`).
//! - `[WaveSize(N)]` on an entry point requests subgroup size N (default 32, Metal's SIMD-group width).
//! - Files starting with `_` are include-only (`#include "_common.slang"`).
//! - A file that mentions `KV8` is also compiled with `-DKV8=1` as the `kv8` variant (the engine's `--kv8` cache).
//! - `SLANGC` overrides the compiler path.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Entry { name: String, local_size: [u32; 3], spec_local_size: bool }

/// Entry points and their workgroup sizes, straight from the SPIR-V (so build.rs never disagrees with the compiler).
fn parse_spirv(words: &[u32]) -> Vec<Entry> {
    assert!(words.len() > 5 && words[0] == 0x0723_0203, "not SPIR-V");
    let mut ids: Vec<(u32, String)> = Vec::new();
    let mut sizes: Vec<(u32, [u32; 3], bool)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        let w = &words[i..i + len.max(1)];
        match op {
            // OpEntryPoint ExecutionModel %fn "name" interface...
            15 => {
                let bytes: Vec<u8> = w[3..].iter().flat_map(|x| x.to_le_bytes()).collect();
                let name = bytes.split(|&b| b == 0).next().unwrap();
                ids.push((w[2], String::from_utf8(name.to_vec()).unwrap()));
            }
            // OpExecutionMode %fn LocalSize x y z
            16 if w[2] == 17 => sizes.push((w[1], [w[3], w[4], w[5]], false)),
            // OpExecutionModeId %fn LocalSizeId %x %y %z (specialization constants)
            331 if w[2] == 38 => sizes.push((w[1], [0, 0, 0], true)),
            _ => {}
        }
        i += len.max(1);
    }
    ids.into_iter()
        .map(|(id, name)| {
            let (_, ls, spec) = sizes.iter().find(|s| s.0 == id).copied().unwrap_or((id, [0, 0, 0], true));
            Entry { name, local_size: ls, spec_local_size: spec }
        })
        .collect()
}

/// `[WaveSize(N)]` attributes from the source: entry name -> subgroup size.
fn wave_sizes(src: &str) -> Vec<(String, u32)> {
    let mut out = Vec::new();
    let mut pending: Option<u32> = None;
    let mut in_attrs = false;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("[shader(\"compute\")]") { in_attrs = true; pending = None; continue; }
        if !in_attrs { continue; }
        if let Some(rest) = t.strip_prefix("[WaveSize(") {
            pending = rest.split(')').next().and_then(|n| n.trim().parse().ok());
            continue;
        }
        if t.starts_with('[') || t.is_empty() || t.starts_with("//") { continue; }
        // first non-attribute line: `void name(`
        if let Some(name) = t.strip_prefix("void ").and_then(|r| r.split('(').next()) {
            if let Some(n) = pending { out.push((name.trim().to_string(), n)); }
        }
        in_attrs = false;
    }
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" { return; }
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=SLANGC");

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slangc = env::var("SLANGC").unwrap_or_else(|_| "slangc".into());
    let mut files: Vec<PathBuf> = fs::read_dir("shaders")
        .map(|d| d.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|e| e == "slang"));
    files.sort();
    for f in &files { println!("cargo:rerun-if-changed={}", f.display()); }
    files.retain(|p| !p.file_name().unwrap().to_string_lossy().starts_with('_'));

    let mut modules = String::new();
    let mut kernels = String::new();
    let mut seen: Vec<(String, String, String)> = Vec::new(); // (variant, kernel, file)
    let mut nmod = 0usize;
    for f in &files {
        let src = fs::read_to_string(f).unwrap();
        let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
        let waves = wave_sizes(&src);
        let mut variants = vec![("", None)];
        if src.contains("KV8") { variants.push(("kv8", Some("-DKV8=1"))); }
        for (variant, define) in variants {
            let spv = out.join(if variant.is_empty() { format!("{stem}.spv") } else { format!("{stem}.{variant}.spv") });
            let mut cmd = Command::new(&slangc);
            cmd.arg(f).args(["-target", "spirv", "-profile", "spirv_1_6", "-fvk-use-entrypoint-name", "-O2"])
                .args(["-warnings-disable", "41012"]) // "profile implicitly upgraded" (capabilities are enabled at device creation)
                .arg("-I").arg("shaders").arg("-o").arg(&spv);
            if let Some(d) = define { cmd.arg(d); }
            let res = cmd.output().unwrap_or_else(|e| {
                panic!("failed to run `{slangc}` ({e}); the Vulkan backend needs the Slang compiler (it's in `nix develop`)")
            });
            if !res.status.success() {
                panic!("slangc failed on {} [{variant}]:\n{}{}", f.display(),
                    String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
            }
            let bytes = fs::read(&spv).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            writeln!(modules, "    include_bytes!({:?}),", spv.display().to_string()).unwrap();
            for e in parse_spirv(&words) {
                if let Some(prev) = seen.iter().find(|s| s.0 == variant && s.1 == e.name) {
                    panic!("kernel `{}` defined in both {} and {}", e.name, prev.2, f.display());
                }
                seen.push((variant.to_string(), e.name.clone(), f.display().to_string()));
                let sg = waves.iter().find(|w| w.0 == e.name).map_or(32, |w| w.1);
                let ls = if e.spec_local_size { [0, 0, 0] } else { e.local_size };
                writeln!(kernels, "    KernelDesc {{ variant: {variant:?}, name: {:?}, module: {nmod}, local_size: {ls:?}, subgroup: {sg} }},",
                    e.name).unwrap();
            }
            nmod += 1;
        }
    }
    let gen = format!(
        "// generated by build.rs from shaders/*.slang\npub static MODULES: &[&[u8]] = &[\n{modules}];\npub static KERNELS: &[KernelDesc] = &[\n{kernels}];\n"
    );
    let dst = Path::new(&out).join("vk_kernels.rs");
    if fs::read_to_string(&dst).ok().as_deref() != Some(gen.as_str()) { fs::write(dst, gen).unwrap(); }
}
