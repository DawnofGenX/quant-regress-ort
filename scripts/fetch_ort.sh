#!/usr/bin/env bash
set -euo pipefail

VERSION="${ORT_VERSION:-1.32.0}"
MODE="gpu_cuda12"
if [[ "${1:-}" == "--cpu" ]]; then
  MODE="cpu"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST="$ROOT_DIR/third_party/onnxruntime"

if [[ "$MODE" == "cpu" ]]; then
  ASSET="onnxruntime-linux-x64-${VERSION}"
else
  ASSET="onnxruntime-linux-x64-gpu_cuda12-${VERSION}"
fi

if [[ -f "$DEST/include/onnxruntime_cxx_api.h" && -f "$DEST/lib/libonnxruntime.so" ]]; then
  echo "ONNX Runtime SDK already present at $DEST"
  exit 0
fi

URL="https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/${ASSET}.tgz"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading $URL ..."
curl -fsSL -o "$TMP_DIR/ort.tgz" "$URL"
mkdir -p "$ROOT_DIR/third_party"
rm -rf "$DEST"
tar -xzf "$TMP_DIR/ort.tgz" -C "$TMP_DIR"
mv "$TMP_DIR/${ASSET}" "$DEST"
echo "Installed ONNX Runtime ${VERSION} (${MODE}) to $DEST"
