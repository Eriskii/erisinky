#!/usr/bin/env bash
# Test the CUDA / ROCm port on a real GPU. Run from the repository root.
#
#   tools/gpu_test.sh                 # device default budget
#   VRAM="15 12" tools/gpu_test.sh    # also with these --vram budgets (GiB), e.g. to act as a 12 GB card
#
#   MODEL=~/.inkling/models/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf REF=ref/haiku.ff1024-healed-q2k tools/gpu_test.sh
#                                     # a compressed model, with its own reference tokens
#   SKIP_BUILD=1 tools/gpu_test.sh    # use the binary that is already in target/release (a prebuilt one)
#
# Steps: build, backend self-test (no model), parity with llama.cpp on the token files in ref/
# (decode and prefill), short benchmark. The stock model downloads on first use (16.3 GiB) to
# ~/.inkling/models or $INKLING_MODELS_DIR. The references in ref/ are for the stock model; a compressed
# model needs its own (REF=...), and the long prompt check runs only with LONG_REF=... then.
set -u
BIN=./target/release/inkling
fail=0
M=""; [ -n "${MODEL:-}" ] && M="-m $MODEL"
REF=${REF:-ref/haiku}
LONG_REF=${LONG_REF:-}; [ -z "${MODEL:-}" ] && LONG_REF=${LONG_REF:-ref/long}
step() { echo; echo "=== $* ==="; }

step "build"
if [ -n "${SKIP_BUILD:-}" ]; then echo "skipped (SKIP_BUILD is set): using $BIN"; else cargo build --release 2>&1 | tail -3 || exit 1; fi

step "gpu-selftest"
$BIN gpu-selftest || fail=1

for v in ${VRAM:-0}; do
  opt=""; [ "$v" != "0" ] && opt="--vram $v"
  step "decode parity ($REF, 61 tokens) $opt"
  $BIN check-tokens --ref $REF $M $opt -q || fail=1
  step "prefill parity (40 tokens prefilled) $opt"
  INK_PF=40 $BIN check-tokens --ref $REF $M $opt -q || fail=1
  if [ -n "$LONG_REF" ]; then
    step "long prompt parity ($LONG_REF: 2,379 tokens prefilled, 24 decoded) $opt"
    INK_PF=2379 $BIN check-tokens --ref $LONG_REF -c 4096 $M $opt -q || fail=1
  fi
  step "speculative verify path against decode (batches of 8) $opt"
  INK_VT=8 $BIN check-verify-tokens --ref $REF -n 32 $M $opt -q || fail=1
  step "benchmark, exact path $opt"
  $BIN bench -f ref/long_prompt.txt -n 64 --slow $M $opt || fail=1
done

step "run, exact path"
$BIN run --slow --greedy $M -p "Write a haiku about the sea." -n 48 || fail=1
step "run, default (fast) path"
$BIN run --greedy $M -p "Write a haiku about the sea." -n 48 || fail=1

echo
[ $fail = 0 ] && echo "ALL STEPS PASSED" || echo "SOME STEPS FAILED"
exit $fail
