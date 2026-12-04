#!/usr/bin/env bash
# Build the mock libcuda.so.1 (see mock_cuda.cpp) into tools/mock_cuda/out.
set -e
d="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$d/out"
# (not named libcuda.so.1: NVRTC looks for the real driver under that name and must not find this one)
${CXX:-g++} -std=c++17 -O1 -fPIC -shared "$d/mock_cuda.cpp" -o "$d/out/libmockcuda.so" -ldl
echo "built $d/out/libmockcuda.so"
