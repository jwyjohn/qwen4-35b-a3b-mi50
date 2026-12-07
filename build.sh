#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-qwen4-mi50}
if [[ $# -gt 1 || $target != qwen4-mi50 ]]; then
  echo "usage: $0 [qwen4-mi50]" >&2
  exit 2
fi
mkdir -p dist
CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o "dist/$target" "./cmd/$target"
