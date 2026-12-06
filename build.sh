#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-inkling-2-mini}
if [[ $# -gt 1 || ( $target != inkling-2-mini && $target != qwen4-mi50 ) ]]; then
  echo "usage: $0 [inkling-2-mini|qwen4-mi50]" >&2
  exit 2
fi
mkdir -p dist
CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o "dist/$target" "./cmd/$target"
