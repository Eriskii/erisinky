{
  description = "inkling (erisinky): hand-fused inference engine for Thinking Machines' Inkling 2 Mini";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # llama.cpp master: logit-parity reference (tools/ref_logits.cpp) + baseline benchmarks.
    # nixpkgs' release predates `inkling2_loop` support, so track upstream.
    llama-cpp = {
      url = "github:ggml-org/llama.cpp";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # toolchain with the aarch64-apple-darwin std, so the Metal backend can be `cargo check`ed from Linux
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      llama-cpp,
      rust-overlay,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          inherit (pkgs.stdenv.hostPlatform) isDarwin;

          # llama.cpp with the GPU backend that matches this machine (Metal on Apple Silicon, Vulkan elsewhere)
          llama-cpp-ref = llama-cpp.packages.${pkgs.system}.default.override {
            useVulkan = !isDarwin;
            useWebUi = false;
          };

          inkling = pkgs.rustPlatform.buildRustPackage {
            pname = "inkling";
            version = (lib.importTOML ./Cargo.toml).package.version;
            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./build.rs
                ./src
                ./assets
                ./shaders
                ./tests
              ];
            };
            cargoLock.lockFile = ./Cargo.lock;
            # Vulkan backend (non-Apple): build.rs compiles shaders/ with slangc; ws_edit links LP64 CBLAS + LAPACK
            nativeBuildInputs = lib.optionals (!isDarwin) [ pkgs.shader-slang ];
            buildInputs = lib.optionals (!isDarwin) [
              pkgs.blas
              pkgs.lapack
              pkgs.vulkan-loader
            ];
            # the tests need a GPU
            doCheck = false;
            meta = {
              description = "Hand-fused inference engine for Inkling 2 Mini (Metal on Apple Silicon, Vulkan on Intel Xe2/Xe3)";
              license = lib.licenses.gpl3Plus;
              mainProgram = "inkling";
            };
          };
        in
        {
          inherit llama-cpp-ref;

          # `ref_logits model.gguf "prompt" n_gen out_prefix [batch]` -> `inkling check --ref out_prefix`
          ref-logits = pkgs.stdenv.mkDerivation {
            pname = "ref-logits";
            version = llama-cpp.shortRev or "dirty";
            src = lib.fileset.toSource {
              root = ./tools;
              fileset = ./tools/ref_logits.cpp;
            };
            buildInputs = [ llama-cpp-ref ];
            buildPhase = ''
              runHook preBuild
              $CXX -O2 -std=c++17 ref_logits.cpp -I${llama-cpp-ref}/include \
                -L${llama-cpp-ref}/lib -lllama -Wl,-rpath,${llama-cpp-ref}/lib -o ref_logits
              runHook postBuild
            '';
            installPhase = ''
              runHook preInstall
              install -Dm755 ref_logits $out/bin/ref_logits
              runHook postInstall
            '';
            meta.mainProgram = "ref_logits";
          };
        }
        // {
          default = inkling;
        }
      );

      devShells = forAllSystems (
        pkgs:
        let
          inherit (pkgs.stdenv.hostPlatform) isLinux;
          rust = rust-overlay.lib.mkRustBin { } pkgs;
          toolchain = rust.stable.latest.default.override {
            extensions = [
              "rust-src"
              "rust-analyzer"
            ];
            # `cargo check --target aarch64-apple-darwin` type-checks the Metal backend off-Mac
            targets = lib.optionals isLinux [ "aarch64-apple-darwin" ];
          };
        in
        {
          default = pkgs.mkShell {
            # LP64 CBLAS + LAPACK for ws_edit.rs off-Mac (plain `openblas` is ILP64 on 64-bit!)
            # (the Vulkan loader is linked, so binaries find it via RUNPATH outside the shell too)
            buildInputs = lib.optionals isLinux [
              pkgs.blas
              pkgs.lapack
              pkgs.vulkan-loader
            ];
            packages =
              with pkgs;
              [
                toolchain # cargo, rustc, clippy, rustfmt, rust-analyzer, rust-src
                python3 # tools/*.py (stdlib only)

                # shader toolchain: Slang compute -> SPIR-V (Vulkan backend), plus inspection tools
                shader-slang # slangc
                spirv-tools
                shaderc # glslc, for quick GLSL experiments
                glslang
              ]
              ++ lib.optionals isLinux [
                vulkan-headers
                vulkan-tools # vulkaninfo
                vulkan-validation-layers
              ]
              ++ lib.optionals pkgs.stdenv.hostPlatform.isx86_64 [
                intel-gpu-tools # intel_gpu_top
              ];

            # opt in to validation with VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
            VK_ADD_LAYER_PATH = lib.optionalString isLinux "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
          };
        }
      );

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
