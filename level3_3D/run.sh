#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CODE_FILE="code/level3_3D.c"
OUT_DIR="output"
EXECUTABLE="$OUT_DIR/level3_3D"

mkdir -p "$OUT_DIR"

if [ ! -f "$CODE_FILE" ]; then
  echo "No Level 3 3D solver is present at $ROOT_DIR/$CODE_FILE."
  exit 1
fi

if ! command -v qcc >/dev/null 2>&1; then
  echo "qcc was not found on your PATH. Install Basilisk and make sure qcc is visible."
  exit 1
fi

qcc -O2 -Wall -disable-dimensions "$CODE_FILE" -o "$EXECUTABLE" -lm
exec "./$EXECUTABLE" "${@:-9 50.0 4.0 1.0 0.60 collapse_total}"
