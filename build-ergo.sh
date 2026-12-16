#!/bin/bash
# maya-ergo build for gfx906 (docker maya-build, ROCm 7.2.1; BUILD_CPUS=<cpuset> limits it). Targets as arguments (default maya-mm3).
set -o pipefail
T="${*:-maya-mm3}"
docker run --rm --name maya-build-ergo ${BUILD_CPUS:+--cpuset-cpus=$BUILD_CPUS} -v "$(cd "$(dirname "$0")" && pwd)":/src -v /root/maya-build/llama.cpp:/llama.cpp:ro -w /src --entrypoint bash maya-build:latest -c "
[ -f build-gfx906/build.ninja ] || cmake -S . -B build-gfx906 -G Ninja -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_PLATFORM=amd -DBUILD_SHARED_LIBS=OFF -DMAYA_BUILD_TESTS=OFF -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON -DMAYA_GGML_DIR=/llama.cpp -DMAYA_NATIVE_EXPERTS=ON -DMAYA_PORTABLE=OFF -DMAYA_WERROR=OFF -Wno-dev 2>&1 | tail -5
cmake --build build-gfx906 --parallel 24 --target $T > build-full.log 2>&1
echo BUILD_EXIT \${PIPESTATUS[0]}
ls -la build-gfx906/maya-mm3 build-gfx906/maya-ergo 2>/dev/null
"
