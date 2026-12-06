#!/usr/bin/env bash
# Compile and run one Level 4 case.
# Usage: ./run.sh [LEVEL] [Ga] [Bo] [Pr] [Ja] [Cl] [EcL] [casename] [recoil] [L0] [y_init] [snap_dt]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if ! command -v qcc >/dev/null 2>&1; then
  echo "qcc was not found on your PATH. Install Basilisk and make sure qcc is visible."
  exit 1
fi

mkdir -p bin output/logs
qcc -O2 -Wall -disable-dimensions code/level4_phase_change.c -o bin/level4 -lm
if [ "$#" -eq 0 ]; then
  set -- 11 50 4 1 0.6 0.02 1e-4 ref 1 32 6 0.1
fi
exec ./bin/level4 "$@" 2> >(tee "output/logs/${8:-ref}.txt" >&2)
