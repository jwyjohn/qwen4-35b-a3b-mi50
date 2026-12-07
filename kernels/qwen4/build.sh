#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/src" -w /src \
    --entrypoint /bin/bash "${HIP_IMAGE:-rocm/dev-ubuntu-24.04:7.2.4}" -eu -c '
    llvm=/opt/rocm/lib/llvm/bin
    "$llvm/clang" -target amdgcn-amd-amdhsa -mcpu=gfx906 -mcode-object-version=4 -c gdn_projection.s -o /tmp/projection.o
    "$llvm/ld.lld" -shared /tmp/projection.o -o gdn_projection.co
    compiler=/opt/rocm/bin/hipcc
    flags=(-O3 -w --offload-arch=gfx906 --genco --no-gpu-bundle-output)
    "$compiler" "${flags[@]}" -o target.co target.hip
    "$compiler" "${flags[@]}" -DQWEN4_GWS -o target_gws.co target.hip
    for rows in 1 2 3 4 5 6 7 8; do
        "$compiler" "${flags[@]}" "-DQWEN4_VERIFY_ROWS=$rows" -o "verify$rows.co" target.hip
        "$compiler" "${flags[@]}" "-DQWEN4_VERIFY_ROWS=$rows" -DQWEN4_GWS -o "verify${rows}_gws.co" target.hip
    done
'
