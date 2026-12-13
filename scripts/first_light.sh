#!/bin/sh
# A bounded first pass. Run only after all local assets exist.
set -eu
cd "$(dirname "$0")/.."
.venv/bin/python scripts/fetch.py --verify
export INK_METAL_TEST=1
scripts/test.sh
prefix="runs/pilot-$(date +%Y%m%d-%H%M%S)"
./inkling pilot --chunk 32 --context 128 --tokens 32 --out "$prefix"
