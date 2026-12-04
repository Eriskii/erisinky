#!/usr/bin/env python3
"""Run the GPU checks on a rented RunPod GPU: start a pod, send it a prebuilt binary, save its log, terminate it.

    export RUNPOD_API_KEY=...                                    # needs read / write access to the GraphQL API
    tools/runpod_gpu_test.py stock                               # cards up to 32 GB: stock status and prices
    modal run tools/modal_build.py --ref BRANCH --repo URL --out inkling-linux.tar.gz
    tools/runpod_gpu_test.py run --gpu "NVIDIA GeForce RTX 5080" --archive inkling-linux.tar.gz --log rtx5080.log
    tools/runpod_gpu_test.py run --gpu ... --archive ... --script my_checks.sh    # other checks than the default ones
    tools/runpod_gpu_test.py run --gpu ... --env INK_REPO=URL --env INK_REF=BRANCH # no archive: build on the pod
    tools/runpod_gpu_test.py pods | terminate POD_ID

A pod that stays up for kernel work (it keeps the model and the compiled kernels between jobs):

    tools/runpod_gpu_test.py dev-start --gpu "NVIDIA GeForce RTX 4090" --archive inkling-linux.tar.gz --state dev.json
    tools/runpod_gpu_test.py dev-job --state dev.json --script job.sh [--send new.tar.gz] [--log job.log]
    tools/runpod_gpu_test.py dev-stop --state dev.json

`dev-job` sends the files of `--send` (they arrive in /in on the pod), then the script, waits for it and prints
its output. The pod terminates itself after 40 minutes without a job.

`run` always terminates the pod at the end, also after Ctrl-C; tools/pod_gpu_test.sh (what the pod runs) has a
watchdog of its own. This costs money on the RunPod account: a run of the default checks takes 20 to 25
minutes (USD 0.10 to 0.20 on a 16 GB card).

The pod serves its log over HTTP (port 8000 through the RunPod proxy), and takes the archive on the same port
under a one-time token. Standard library only.
"""
import argparse
import base64
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request

URL = "https://api.runpod.io/graphql"
HERE = os.path.dirname(os.path.abspath(__file__))


def gql(query, variables=None, auth=True):
    req = urllib.request.Request(URL, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "inkling-gpu-test"})
    if auth:
        key = os.environ.get("RUNPOD_API_KEY") or sys.exit("set RUNPOD_API_KEY")
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"RunPod API: HTTP {e.code} {e.read().decode()[:300]}")
    if d.get("errors"):
        sys.exit("RunPod API: " + json.dumps(d["errors"])[:600])
    return d["data"]


def http(url, data=None, method="GET", timeout=30):
    """(status, body) of a request to the pod; (0, b'') when it cannot be reached"""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers={"User-Agent": "inkling-gpu-test"}), timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception:
        return 0, b""


def stock():
    rows = gql("query { gpuTypes { id memoryInGb securePrice communityPrice lowestPrice(input: {gpuCount: 1}) { stockStatus } } }", auth=False)["gpuTypes"]
    for r in sorted(rows, key=lambda r: (r["memoryInGb"], r["id"])):
        if r["memoryInGb"] <= 32 and "NVIDIA" in r["id"]:
            st = (r.get("lowestPrice") or {}).get("stockStatus") or "none"
            print(f"{r['memoryInGb']:>3} GB  {st:7} community {str(r['communityPrice'] or '-'):>5}  secure {str(r['securePrice'] or '-'):>5}  {r['id']}")


def terminate(pod):
    gql("mutation($id: String!) { podTerminate(input: {podId: $id}) }", {"id": pod})
    print(f"pod {pod} terminated")


def run(a):
    env = dict(e.split("=", 1) for e in a.env)
    env["MAX_MIN"] = str(a.max_min)
    token = ""
    if a.archive:
        token = env["BIN_TOKEN"] = secrets.token_hex(16)
    if a.script:
        env["TEST_B64"] = base64.b64encode(open(a.script, "rb").read()).decode()
    pod_script = base64.b64encode(open(os.path.join(HERE, "pod_gpu_test.sh"), "rb").read()).decode()
    inp = {"cloudType": a.cloud, "gpuCount": 1, "gpuTypeId": a.gpu, "name": "inkling-gpu-test", "imageName": a.image,
           "containerDiskInGb": a.disk, "volumeInGb": 0, "minVcpuCount": 6, "minMemoryInGb": a.ram, "ports": "8000/http", "startSsh": False,
           "dockerArgs": f"bash -c 'echo {pod_script} | base64 -d > /run.sh && bash /run.sh'",
           "env": [{"key": k, "value": v} for k, v in env.items()]}
    d = gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) "
            "{ id costPerHr machine { gpuDisplayName location } } }", {"input": inp})["podFindAndDeployOnDemand"]
    if not d:
        sys.exit("no pod: the card is not available with these requirements")
    pod, base = d["id"], f"https://{d['id']}-8000.proxy.runpod.net"
    print(f"pod {pod}: {d['machine']['gpuDisplayName']} in {d['machine']['location']}, USD {d['costPerHr']}/h, log {base}/run.log", flush=True)
    start, last_ok, sent, why, shown = time.time(), time.time(), not a.archive, "deadline", 0
    try:
        while time.time() - start < (a.max_min + 5) * 60:
            if not sent and http(base + "/STARTED", timeout=15)[0] == 200:
                st, _ = http(f"{base}/put/{token}/inkling-linux.tar.gz", data=open(a.archive, "rb").read(), method="PUT", timeout=90)
                sent = st == 201
                print(f"archive sent after {time.time() - start:.0f} s: HTTP {st}", flush=True)
            st, body = http(base + "/run.log")
            if st == 200 and body:
                open(a.log, "wb").write(body)
                last_ok = time.time()
                lines = [l for l in body.decode(errors="replace").split("\n") if l.startswith("#####")]
                for l in lines[shown:]:
                    print(l, flush=True)
                shown = len(lines)
            if http(base + "/DONE", timeout=15)[0] == 200:
                why = "done"
                break
            if time.time() - last_ok > 9 * 60:
                why = "pod not reachable for 9 minutes"
                break
            time.sleep(6 if not sent else 30)
        st, body = http(base + "/run.log")
        if st == 200 and body:
            open(a.log, "wb").write(body)
    finally:
        terminate(pod)
    print(f"{why} after {(time.time() - start) / 60:.0f} min; log in {a.log}")


def deploy(a, env, wait_archive=True):
    """create a pod that runs tools/pod_gpu_test.sh; returns (pod id, base URL, token)"""
    token = env["BIN_TOKEN"] = secrets.token_hex(16)
    pod_script = base64.b64encode(open(os.path.join(HERE, "pod_gpu_test.sh"), "rb").read()).decode()
    inp = {"cloudType": a.cloud, "gpuCount": 1, "gpuTypeId": a.gpu, "name": "inkling-gpu-dev", "imageName": a.image,
           "containerDiskInGb": a.disk, "volumeInGb": 0, "minVcpuCount": 6, "minMemoryInGb": a.ram, "ports": "8000/http", "startSsh": False,
           "dockerArgs": f"bash -c 'echo {pod_script} | base64 -d > /run.sh && bash /run.sh'",
           "env": [{"key": k, "value": v} for k, v in env.items()]}
    d = gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) "
            "{ id costPerHr machine { gpuDisplayName location } } }", {"input": inp})["podFindAndDeployOnDemand"]
    if not d:
        sys.exit("no pod: the card is not available with these requirements")
    base = f"https://{d['id']}-8000.proxy.runpod.net"
    print(f"pod {d['id']}: {d['machine']['gpuDisplayName']} in {d['machine']['location']}, USD {d['costPerHr']}/h, log {base}/run.log", flush=True)
    return d["id"], base, token


def put(base, token, path, name=None, tries=40):
    """send a file to /in on the pod; the server starts a few seconds after the pod"""
    for _ in range(tries):
        st, _ = http(f"{base}/put/{token}/{name or os.path.basename(path)}", data=open(path, "rb").read(), method="PUT", timeout=120)
        if st == 201:
            return
        time.sleep(5)
    sys.exit(f"could not send {path}: HTTP {st}")


def dev_start(a):
    env = dict(e.split("=", 1) for e in a.env)
    env.update({"MAX_MIN": str(a.max_min), "DEV": "1"})
    pod, base, token = deploy(a, env)
    json.dump({"pod": pod, "base": base, "token": token, "jobs": 0}, open(a.state, "w"))
    try:
        put(base, token, a.archive, "inkling-linux.tar.gz")
        while True:
            st, body = http(base + "/run.log")
            if st == 200 and b"dev mode: waiting for jobs" in body:
                break
            if st == 200 and b"##### done" in body:
                sys.exit("the pod stopped during the set-up:\n" + body.decode(errors="replace")[-1500:])
            time.sleep(5)
    except BaseException:
        terminate(pod)
        raise
    print(f"ready; state in {a.state}")


def dev_job(a):
    st = json.load(open(a.state))
    n = st["jobs"]
    for f in a.send:
        put(st["base"], st["token"], f)
    put(st["base"], st["token"], a.script, f"job-{n}.sh")
    st["jobs"] = n + 1
    json.dump(st, open(a.state, "w"))
    t0, shown = time.time(), 0
    while time.time() - t0 < a.timeout_min * 60:
        code, body = http(f"{st['base']}/job-{n}.log")
        if code == 200 and len(body) > shown:
            sys.stdout.write(body[shown:].decode(errors="replace")); sys.stdout.flush()
            shown = len(body)
        dc, done = http(f"{st['base']}/job-{n}.done", timeout=15)
        if dc == 200:
            code, body = http(f"{st['base']}/job-{n}.log")
            if code == 200 and len(body) > shown:
                sys.stdout.write(body[shown:].decode(errors="replace"))
            if a.log and code == 200:
                open(a.log, "wb").write(body)
            print(f"[job {n}: exit {done.decode().strip()}, {time.time() - t0:.0f} s]")
            return
        time.sleep(3)
    sys.exit(f"job {n} did not finish in {a.timeout_min} minutes (the pod keeps running it)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("stock")
    sp.add_parser("pods")
    sp.add_parser("terminate").add_argument("pod")
    r = sp.add_parser("run")
    r.add_argument("--gpu", required=True, help="GPU type id as `stock` prints it")
    r.add_argument("--cloud", default="ALL", choices=["ALL", "COMMUNITY", "SECURE"])
    r.add_argument("--archive", help="prebuilt archive from tools/modal_build.py (without it the pod builds from source)")
    r.add_argument("--script", help="shell script to run on the pod instead of the default checks")
    r.add_argument("--log", default="pod_run.log")
    r.add_argument("--max-min", type=int, default=60, help="the pod terminates itself after this many minutes")
    r.add_argument("--env", action="append", default=[], metavar="K=V", help="environment of tools/pod_gpu_test.sh (repeatable)")
    r.add_argument("--image", default="nvidia/cuda:12.4.1-devel-ubuntu22.04")
    r.add_argument("--disk", type=int, default=70, help="container disk in GB")
    r.add_argument("--ram", type=int, default=28, help="minimum host memory in GB (the stock model wants 16 GiB of page cache)")
    ds = sp.add_parser("dev-start")
    ds.add_argument("--gpu", required=True)
    ds.add_argument("--cloud", default="ALL", choices=["ALL", "COMMUNITY", "SECURE"])
    ds.add_argument("--archive", required=True)
    ds.add_argument("--state", default="devpod.json")
    ds.add_argument("--max-min", type=int, default=240, help="longest life of the pod in minutes")
    ds.add_argument("--env", action="append", default=[], metavar="K=V")
    ds.add_argument("--image", default="nvidia/cuda:12.4.1-devel-ubuntu22.04")
    ds.add_argument("--disk", type=int, default=70)
    ds.add_argument("--ram", type=int, default=24)
    dj = sp.add_parser("dev-job")
    dj.add_argument("--state", default="devpod.json")
    dj.add_argument("--script", required=True)
    dj.add_argument("--send", action="append", default=[], help="file to put into /in on the pod before the job (repeatable)")
    dj.add_argument("--log")
    dj.add_argument("--timeout-min", type=int, default=30)
    sp.add_parser("dev-stop").add_argument("--state", default="devpod.json")
    a = ap.parse_args()
    if a.cmd == "dev-start":
        return dev_start(a)
    if a.cmd == "dev-job":
        return dev_job(a)
    if a.cmd == "dev-stop":
        return terminate(json.load(open(a.state))["pod"])
    if a.cmd == "stock":
        stock()
    elif a.cmd == "pods":
        print(json.dumps(gql("query { myself { currentSpendPerHr pods { id name desiredStatus costPerHr } } }")["myself"]))
    elif a.cmd == "terminate":
        terminate(a.pod)
    else:
        run(a)


main()
