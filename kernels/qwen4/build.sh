#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/src" -w /src \
    --entrypoint /opt/rocm/bin/hipcc "${HIP_IMAGE:-rocm/dev-ubuntu-24.04:7.2.4}" \
    -O3 -w --offload-arch=gfx906 --genco --no-gpu-bundle-output -o target.co target.hip
