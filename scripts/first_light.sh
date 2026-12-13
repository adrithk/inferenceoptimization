#!/bin/sh
# A bounded first pass. Run only after all local assets exist.
set -eu
cd "$(dirname "$0")/.."
.venv/bin/python scripts/fetch.py --verify
export INK_METAL_TEST=1
scripts/test.sh
prefix="runs/pilot-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$prefix"
echo "$prefix"
./inkling feasibility --modes serial upstream --context 128 --tokens 32 --out "$prefix/fit.jsonl"
./inkling verify > "$prefix/synthetic.json"
./inkling benchmark --suite smoke --context 128 --tokens 64 --modes serial upstream --out "$prefix/smoke.jsonl"
./inkling compare --input "$prefix/smoke.jsonl" > "$prefix/check.json"
./inkling profile --mode upstream --routes --tokens 48 --context 128 --out "$prefix/trace.jsonl"
./inkling generate --tokens 64 --out "$prefix/base.jsonl"
./inkling generate --mode upstream --tokens 64 --out "$prefix/live.jsonl"
echo "View with ./inkling demo --input $prefix/base.jsonl $prefix/live.jsonl"
