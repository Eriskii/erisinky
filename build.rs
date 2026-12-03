// Build script. It does work only for `--features emu`: it translates the MSL kernel libraries
// (src/msl2c.rs) and compiles them, with the emulator runtime, as host C++.
#[allow(dead_code)]
#[path = "src/msl2c.rs"]
mod msl2c;
#[allow(dead_code)]
#[path = "src/klibs.rs"]
mod klibs;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/msl2c.rs");
    println!("cargo:rerun-if-changed=src/klibs.rs");
    println!("cargo:rerun-if-changed=src/gpu/rt/ink_rt.h");
    println!("cargo:rerun-if-changed=src/gpu/rt/ink_emu.cpp");
    for e in std::fs::read_dir("src").unwrap().flatten() {
        if e.path().extension().is_some_and(|x| x == "metal") { println!("cargo:rerun-if-changed={}", e.path().display()); }
    }
    println!("cargo:rerun-if-env-changed=INK_EMU_OPT");
    #[cfg(feature = "emu")]
    emu::build();
}

#[cfg(feature = "emu")]
mod emu {
    use super::{klibs, msl2c};
    use std::path::PathBuf;

    pub fn build() {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") { return; }
        let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let opt = std::env::var("INK_EMU_OPT").unwrap_or_else(|_| "2".to_string());
        let mut b = cc::Build::new();
        b.cpp(true).std("c++17").warnings(false).flag("-ftls-model=initial-exec").flag("-fno-math-errno")
            .flag(&format!("-O{opt}")).include("src/gpu/rt").define("INK_EMU", None);
        if arch == "x86_64" { b.flag("-mf16c").flag("-mfma").flag("-mavx2"); }
        // each library is one translation unit in its own namespace; kernels register themselves at start-up
        for (name, src) in klibs::emu_libs() {
            let body = msl2c::translate(&src).unwrap_or_else(|e| panic!("msl2c: library `{name}`: {e}"));
            let id = msl2c::fnv1a(&src);
            let text = format!("#define INK_LIB_ID 0x{id:016x}ull\n#define INK_NS ink_emu_{name}\n#include \"ink_rt.h\"\n{body}\nINK_RT_END\n");
            let path = out.join(format!("ink_emu_{name}.cpp"));
            std::fs::write(&path, text).unwrap();
            b.file(&path);
        }
        b.file("src/gpu/rt/ink_emu.cpp");
        b.link_lib_modifier("+whole-archive");
        b.compile("ink_emu");
    }
}
