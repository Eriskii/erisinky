//! Kernel library manifest: which MSL files make up each library. The engine uses it to build the
//! source it hands to the GPU backend, and `build.rs` uses it to compile the same libraries for
//! the CPU emulator (the emulator finds a library by the hash of its MSL source).

/// `prefix` + the parts joined by one newline
pub fn compose(prefix: &str, parts: &[&str]) -> String {
    let mut s = String::from(prefix);
    for (i, p) in parts.iter().enumerate() {
        if i > 0 { s.push('\n'); }
        s.push_str(p);
    }
    s
}

/// A kernel source file: the text built into the binary or, for work on the kernels, the file of that name in the directory
/// `INK_KSRC` when it exists there. A changed kernel can then be tried on a GPU without building the binary again (the
/// run-time compilers take any source; the emulator has its libraries compiled at build time and does not).
pub fn ksrc(name: &str, built_in: &'static str) -> &'static str {
    if let Ok(dir) = std::env::var("INK_KSRC") {
        if let Ok(s) = std::fs::read_to_string(std::path::Path::new(&dir).join(name)) {
            eprintln!("[inkling] INK_KSRC: {name} is read from {dir}");
            return Box::leak(s.into_boxed_str());
        }
    }
    built_in
}

/// What the CUDA / ROCm / emulator backend puts in front of every library (the Metal backend does the same with the
/// width its GPU has): the tensor accumulators hold runs of 4 consecutive rows per thread, as on Apple M5.
pub const BACKEND_PREFIX: &str = "#define INK_ACC_WIDTH 4\n";

/// The engine's main library for a model geometry (`nexp` experts per layer, expert width `ff`).
/// `kv8`: K/V cache elements are int8 instead of fp16.
pub fn main_src(nexp: usize, ff: usize, kv8: bool) -> String {
    compose(&format!("#define NEXP {nexp}\n#define FF {ff}\n{}", if kv8 { "#define KV8 1\n" } else { "" }), &[
        ksrc("kernels.metal", include_str!("kernels.metal")), ksrc("prefill.metal", include_str!("prefill.metal")), ksrc("batch.metal", include_str!("batch.metal")), ksrc("batch_opt.metal", include_str!("batch_opt.metal")),
        ksrc("verify.metal", include_str!("verify.metal")), ksrc("kv_share.metal", include_str!("kv_share.metal")), ksrc("bench_kernels.metal", include_str!("bench_kernels.metal")), ksrc("multistream.metal", include_str!("multistream.metal")),
        ksrc("persona.metal", include_str!("persona.metal")),
    ])
}

/// The DSpark drafter library.
pub fn dspark_src() -> &'static str { ksrc("dspark.metal", include_str!("dspark.metal")) }

/// Libraries that `build.rs` compiles for the emulator: (name, source as the backend sees it).
/// Geometries: the stock model (128 experts, FF 1152), the compressed models (FF 1024; 128 or 96 experts).
pub fn emu_libs() -> Vec<(&'static str, String)> {
    let p = |s: String| format!("{BACKEND_PREFIX}{s}");
    vec![("main", p(main_src(128, 1152, false))), ("main_kv8", p(main_src(128, 1152, true))),
         ("main_ff1024", p(main_src(128, 1024, false))), ("main_e96_ff1024", p(main_src(96, 1024, false))),
         ("dspark", p(dspark_src().to_string())), ("selftest", p(include_str!("selftest.metal").to_string()))]
}
