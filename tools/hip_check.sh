#!/usr/bin/env bash
# Compile translated kernel sources for AMD GPUs with the ROCm compiler. No GPU is needed.
#
#   cargo run --release -- dump-kernels -p kernels-out
#   ROCM_PATH=/opt/rocm tools/hip_check.sh kernels-out/*.hip.cpp
#
# INK_HIP_ARCHS: GPU targets to build for (default: RX 6000, RX 7000 and RX 9000 series).
set -u
ROCM="${ROCM_PATH:-/opt/rocm}"
CLANG="$ROCM/lib/llvm/bin/clang++"
[ -x "$CLANG" ] || CLANG="$ROCM/llvm/bin/clang++"
[ -x "$CLANG" ] || { echo "no ROCm clang++ under $ROCM (set ROCM_PATH)"; exit 2; }
ARCHS="${INK_HIP_ARCHS:-gfx1030 gfx1100 gfx1201}"
rc=0
for f in "$@"; do
  for a in $ARCHS; do
    t0=$(date +%s)
    out=$(mktemp)
    if "$CLANG" -x hip --offload-arch="$a" --cuda-device-only -std=c++17 -O3 -w \
        --rocm-path="$ROCM" --hip-path="$ROCM" --hip-device-lib-path="$ROCM/amdgcn/bitcode" \
        -I"$ROCM/include" -DINK_HIP_INCLUDE=1 ${INK_KERNEL_FLAGS:-} -S "$f" -o "$out" 2> "$out.log"; then
      n=$(grep -c '^[[:space:]]*\.amdhsa_kernel' "$out")
      echo "$f [$a]: OK, $n kernels, $(( $(stat -c %s "$out") >> 10 )) KiB of assembly, $(( $(date +%s) - t0 )) s"
    else
      echo "$f [$a]: FAILED"; grep -E "error" "$out.log" | head -30 | cut -c1-300; rc=1
    fi
    rm -f "$out" "$out.log"
  done
done
exit $rc
