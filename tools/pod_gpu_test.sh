#!/bin/bash
# Runs inside a rented GPU container (image nvidia/cuda:*-devel-ubuntu22.04), started by tools/runpod_gpu_test.py.
# Runs the GPU checks, writes everything to /logs/run.log and serves /logs over HTTP on port 8000.
# It does not exit: the host restarts a container whose command ends. A watchdog terminates the pod after
# MAX_MIN minutes whatever happens.
#
#   BIN_TOKEN    set: wait for a prebuilt archive (target/release/inkling + ref/ + tools/, made by
#                     tools/modal_build.py), sent with
#                     curl -T inkling-linux.tar.gz https://HOST/put/$BIN_TOKEN/inkling-linux.tar.gz
#                unset: install Rust, clone INK_REF of INK_REPO and build here
#   TEST_B64     base64 of a shell script to run in the source directory instead of the default checks
#                (the Q2_K model is at $M/q2k.gguf, the binary at $B)
#   DEV          set: after the set-up, stay up and run jobs. A job is a shell script sent as job-N.sh (N = 0, 1, ..)
#                through the same PUT address; its output is /logs/job-N.log and /logs/job-N.done holds the exit code.
#                Other files a job needs (a new archive) are sent first, under any name, and are in /in.
#                The pod terminates itself after IDLE_MIN minutes without a job (default 40) or after MAX_MIN.
#   MAX_MIN      minutes until the watchdog terminates  (default 80)
#   RUN_STOCK    1: also the stock model (16.3 GiB)     (default 1)
#   VRAM_Q2K, VRAM_STOCK   budgets for tools/gpu_test.sh (defaults '0' and '0 12')
set -u
mkdir -p /logs /in
if [ -e /logs/STARTED ]; then cd /logs && exec python3 -m http.server 8000; fi   # the container was restarted
date -u > /logs/STARTED
exec > /logs/run.log 2>&1
export DEBIAN_FRONTEND=noninteractive HOME=${HOME:-/root}
INK_REPO=${INK_REPO:-https://github.com/Eriskii/erisinky}; INK_REF=${INK_REF:-main}; MAX_MIN=${MAX_MIN:-80}
HF=https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF/resolve/main

terminate() {   # RunPod puts a key for this pod and the pod id into the environment
  echo "terminate: pod ${RUNPOD_POD_ID:-?}, key in env: $([ -n "${RUNPOD_API_KEY:-}" ] && echo yes || echo no)"
  curl -s -m 30 -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" -H 'Content-Type: application/json' \
    --data "{\"query\":\"mutation { podTerminate(input: {podId: \\\"${RUNPOD_POD_ID:-}\\\"}) }\"}" https://api.runpod.io/graphql
}
step() { echo; echo "##### $* [$(date -u +%H:%M:%S)]"; }
finish() { step "done"; echo "$1"; date -u > /logs/DONE; sleep infinity; }

step "packages"
PK="curl ca-certificates python3"; [ -z "${BIN_TOKEN:-}" ] && PK="$PK git build-essential"
apt-get update -qq >/dev/null && apt-get install -y -qq $PK >/dev/null 2>&1

# HTTP on port 8000: GET serves /logs; PUT /put/$BIN_TOKEN/NAME stores /in/NAME
cat > /srv.py <<'EOF'
import http.server, os
TOKEN = os.environ.get("BIN_TOKEN", "")
class H(http.server.SimpleHTTPRequestHandler):
    def do_PUT(self):
        p = self.path.strip("/").split("/")
        if not TOKEN or len(p) != 3 or p[0] != "put" or p[1] != TOKEN or p[2].startswith("."):
            self.send_error(403); return
        left = int(self.headers.get("Content-Length", 0)); tmp = "/in/." + p[2]
        with open(tmp, "wb") as f:
            while left > 0:
                b = self.rfile.read(min(left, 1 << 20))
                if not b: break
                f.write(b); left -= len(b)
        if left: self.send_error(400); return
        os.rename(tmp, "/in/" + p[2]); self.send_response(201); self.end_headers(); self.wfile.write(b"stored\n")
    def log_message(self, *a): pass
os.chdir("/logs"); http.server.ThreadingHTTPServer(("", 8000), H).serve_forever()
EOF
nohup python3 /srv.py >/dev/null 2>&1 &
( sleep $((MAX_MIN * 60)); echo "watchdog: $MAX_MIN minutes"; terminate ) &
# what is running, every 20 s: readable over HTTP when the log stands still
( while true; do { date -u; ps -eo pid,etime,pcpu,rss,args --sort=-pcpu | head -14 | cut -c1-150; df -h / | tail -1; ls -la /in "$HOME/.inkling/models" 2>/dev/null; } > /logs/ps.txt 2>&1; sleep 20; done ) &

step "machine"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
echo "cpus $(nproc) | $(free -g | awk '/Mem:/{print "ram " $2 " GiB, free " $7 " GiB"}') | disk $(df -h / | awk 'NR==2{print $4 " free"}')"
ls /usr/local/cuda/lib64/libnvrtc.so* 2>/dev/null | tr '\n' ' '; echo

step "network"
for u in https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init "$HF/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf"; do
  curl -sL -m 40 -r 0-52428799 -o /dev/null -w "%{http_code} %{size_download} bytes at %{speed_download} B/s in %{time_total}s  $u\n" "$u" | cut -c1-170
done

export M=$HOME/.inkling/models B=./target/release/inkling; mkdir -p "$M"
step "download the Q2_K model (in the background)"
( curl -sS --fail -L --retry 5 --speed-limit 200000 --speed-time 60 -o "$M/q2k.gguf.part" "$HF/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf" && mv "$M/q2k.gguf.part" "$M/q2k.gguf" ) &
DL=$!

if [ -n "${BIN_TOKEN:-}" ]; then
  step "prebuilt archive"
  for i in $(seq 1 180); do [ -e /in/inkling-linux.tar.gz ] && break; sleep 5; done
  [ -e /in/inkling-linux.tar.gz ] || finish "NO_ARCHIVE after 15 minutes"
  mkdir -p /work && tar xzf /in/inkling-linux.tar.gz -C /work && cd /work || finish "UNPACK_FAILED"
  cat COMMIT; ls -la target/release/inkling
  export SKIP_BUILD=1
else
  step "toolchain and source"
  for try in 1 2 3; do
    curl -sSf --retry 3 -m 120 https://sh.rustup.rs -o /tmp/rustup.sh && timeout 420 sh /tmp/rustup.sh -y --profile minimal 2>&1 | tail -3
    [ -x "$HOME/.cargo/bin/cargo" ] && break; echo "rustup: try $try failed"
  done
  . "$HOME/.cargo/env"; cargo --version
  timeout 300 git clone -q --depth 1 -b "$INK_REF" "$INK_REPO" /work && cd /work || finish "CLONE_FAILED"
  git log --oneline | head -1
  export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
  cargo build --release 2>&1 | tail -2
fi

step "gpu-selftest (no model)"
$B gpu-selftest
wait $DL; ls -la "$M"

if [ -n "${DEV:-}" ]; then
  step "dev mode: waiting for jobs (job-N.sh)"
  n=0; idle=0
  while true; do
    if [ -e /in/job-$n.sh ]; then
      idle=0; echo "job $n: start [$(date -u +%H:%M:%S)]"
      ( cd /work && bash /in/job-$n.sh ) > /logs/job-$n.log 2>&1; echo $? > /logs/job-$n.done
      echo "job $n: exit $(cat /logs/job-$n.done) [$(date -u +%H:%M:%S)]"; n=$((n + 1))
    else
      sleep 2; idle=$((idle + 2))
      if [ $idle -ge $(( ${IDLE_MIN:-40} * 60 )) ]; then echo "idle for ${IDLE_MIN:-40} minutes"; terminate; sleep 120; fi
    fi
  done
fi

if [ -n "${TEST_B64:-}" ]; then
  step "custom checks"
  echo "$TEST_B64" | base64 -d > /tmp/custom_test.sh && bash /tmp/custom_test.sh
  finish ALL_DONE
fi

step "Q2_K: tools/gpu_test.sh"
MODEL=$M/q2k.gguf REF=ref/haiku.ff1024-healed-q2k VRAM="${VRAM_Q2K:-0}" tools/gpu_test.sh 2>&1 | grep --line-buffered -v '^\[inkling\] loaded'

step "Q2_K: time per kernel, exact path"
INK_GPU_PROF=1 $B bench -f ref/long_prompt.txt -n 64 --slow -m "$M/q2k.gguf" 2>&1 | grep --line-buffered -v '^\[inkling\] \(CUDA backend\|loaded\)'

step "Q2_K: verify path per position"
INK_VT=8 $B check-verify-tokens --ref ref/haiku -n 32 -m "$M/q2k.gguf" 2>&1 | grep '^pos\|^verify'

step "Q2_K: bench --fast -n 128"
$B bench -f ref/long_prompt.txt -n 128 --fast -m "$M/q2k.gguf" 2>&1 | grep '^prompt'

if [ "${RUN_STOCK:-1}" = 1 ]; then
  step "stock model: tools/gpu_test.sh"
  VRAM="${VRAM_STOCK:-0 12}" tools/gpu_test.sh 2>&1 | stdbuf -oL tr '\r' '\n' | grep --line-buffered -v '^\[inkling\] loaded\|^#* *[0-9.]*%$\|^$'
  step "stock model: time per kernel, exact path"
  INK_GPU_PROF=1 $B bench -f ref/long_prompt.txt -n 64 --slow 2>&1 | grep --line-buffered -v '^\[inkling\] \(CUDA backend\|loaded\)'
fi

finish ALL_DONE
