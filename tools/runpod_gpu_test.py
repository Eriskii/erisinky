#!/usr/bin/env python3
"""Run the GPU checks on a rented RunPod GPU: start a pod, send it a prebuilt binary, save its log, terminate it.

    export RUNPOD_API_KEY=...                                    # needs read / write access to the GraphQL API
    tools/runpod_gpu_test.py stock                               # cards up to 32 GB: stock status and prices
    modal run tools/modal_build.py --ref BRANCH --repo URL --out inkling-linux.tar.gz
    tools/runpod_gpu_test.py run --gpu "NVIDIA GeForce RTX 5080" --archive inkling-linux.tar.gz --log rtx5080.log
    tools/runpod_gpu_test.py run --gpu ... --archive ... --script my_checks.sh    # other checks than the default ones
    tools/runpod_gpu_test.py run --gpu ... --env INK_REPO=URL --env INK_REF=BRANCH # no archive: build on the pod
    tools/runpod_gpu_test.py pods | terminate POD_ID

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
    a = ap.parse_args()
    if a.cmd == "stock":
        stock()
    elif a.cmd == "pods":
        print(json.dumps(gql("query { myself { currentSpendPerHr pods { id name desiredStatus costPerHr } } }")["myself"]))
    elif a.cmd == "terminate":
        terminate(a.pod)
    else:
        run(a)


main()
