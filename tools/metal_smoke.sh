#!/bin/bash
# Smoke test on an Apple GPU (Metal): a few minutes, to see that a change did not alter what the engine computes.
#
#   STOCK=/path/Inkling-2-Mini-Q4_K_M.gguf Q2K=/path/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf \
#   MTP=/path/mtp.safetensors IKV=../inkling-ikv tools/metal_smoke.sh
#
# Every part is optional: a model that is not given is skipped, and so are the cartridge tool's checks without IKV
# (the checkout of inkling-ikv, built). Run it from the engine's checkout after `cargo build --release`.
#
# The logit hashes are compared with those of an Apple M4 Max (EXPECT=m4max, the default). Another chip can give
# other bits: run the script with EXPECT=none on a build of the commit you start from and on your build, and
# compare the two outputs. What it runs:
#   1. check-tokens: argmax against the llama.cpp reference tokens and a hash of all logits, decode and prefill
#   2. check-spec:   speculative decoding, dense and sparse, bit-exact
#   3. check-fork:   a forked sparse session continues as its source does
#   4. bench:        prefill and decode speed (for the eye; a busy machine varies by 20%)
#   5. inkling-ikv check, and one request with a follow-up through `inkling-ikv serve`
B=./target/release/inkling
[ -x $B ] || { echo "run this from the engine's checkout after cargo build --release"; exit 2; }
EXPECT=${EXPECT:-m4max}
export INKLING_NO_AUTO_DOWNLOAD=1
fail=0
h() { # name, model, ref, prefill tokens, hash on an M4 Max
  local got
  got=$(INK_PF=$4 $B check-tokens --ref "$3" -q -m "$2" 2>&1 | grep -h "argmax\|hash" | sed 's/ in [0-9.]*m*s//' | tr '\n' ' ')
  if [ "$EXPECT" != m4max ]; then echo "     $1 prefill=$4: $got"
  elif [[ "$got" == *"$5"* ]]; then echo "ok   $1 prefill=$4: $got"
  else echo "FAIL $1 prefill=$4: $got (an M4 Max gives $5)"; fail=1; fi
}
pass() { # name, pattern, output
  if echo "$3" | grep -q "$2"; then echo "ok   $1"; else echo "FAIL $1: $(echo "$3" | tail -2 | cut -c1-160)"; fail=1; fi
}
if [ -n "$STOCK" ]; then
  h stock "$STOCK" ref/haiku 0 546384f34e0a1858
  h stock "$STOCK" ref/haiku 40 ddfecce66e84d269
fi
if [ -n "$Q2K" ]; then
  h q2k "$Q2K" ref/haiku.ff1024-healed-q2k 0 1a8f6ce5a0e33cc8
  h q2k "$Q2K" ref/haiku.ff1024-healed-q2k 40 844b2b244b99f339
fi
M=${Q2K:-$STOCK}
[ -n "$M" ] || { echo "give STOCK and / or Q2K"; exit 2; }
if [ -n "$MTP" ]; then pass "check-spec" "CHECK-SPEC PASSED" "$($B check-spec --dspark "$MTP" -m "$M" 2>&1)"; fi
pass "check-fork" "CHECK-FORK PASSED" "$($B check-fork -m "$M" 2>&1)"
echo "     $($B bench -f ref/long_prompt.txt -n 128 --slow -m "$M" 2>&1 | grep '^prompt' | cut -c1-110)"
if [ -n "$IKV" ] && [ -x "$IKV/target/release/inkling-ikv" ]; then
  I=$IKV/target/release/inkling-ikv
  out=$($I check -n 32 -c 8192 -m "$M" 2>&1)
  if echo "$out" | grep -q "bit-exact 16/16 \[PASS\]" && ! echo "$out" | grep -q "FAIL\|panicked"; then echo "ok   inkling-ikv check"; else echo "FAIL inkling-ikv check"; fail=1; fi
  port=${PORT:-18099}; log=$(mktemp); ws=$(mktemp -d)
  ( $I serve --slow --no-ikv --port $port --dir "$ws" -c 32768 -m "$M" > "$log" 2>&1 & )
  for _ in $(seq 1 90); do grep -q "API ready\|rror" "$log" && break; sleep 1; done
  sys=$(python3 -c 'import json,sys; print(json.dumps("Reference text:\n" + open("ref/long_prompt.txt").read()))')
  req() { curl -s http://127.0.0.1:$port/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"m\",\"temperature\":0,\"max_tokens\":400,\"reasoning_effort\":\"none\",\"messages\":[{\"role\":\"system\",\"content\":$sys},$1]}"; }
  a=$(req '{"role":"user","content":"In one sentence: what is the reference text about?"}')
  b=$(req '{"role":"user","content":"In one sentence: what is the reference text about?"},{"role":"assistant","content":"It is a README."},{"role":"user","content":"Which project? Name only."}')
  pkill -f "inkling-ikv serve --slow --no-ikv --port $port" 2>/dev/null
  if echo "$a" | grep -q '"finish_reason":"stop"' && echo "$b" | grep -q '"cached_tokens":[1-9]'; then echo "ok   serve: an answer, and a second request that found the first one's context"; else echo "FAIL serve: $(echo "$b" | cut -c1-200)"; fail=1; fi
  grep '^\[serve\] #' "$log" | cut -c1-170 | sed 's/^/     /'
  rm -rf "$log" "$ws"
fi
[ $fail = 0 ] && echo "=== METAL SMOKE TEST PASSED ===" || { echo "=== METAL SMOKE TEST FAILED ==="; exit 1; }
