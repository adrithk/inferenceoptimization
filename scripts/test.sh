#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD/.local/upstream" HF_HUB_OFFLINE=1
.venv/bin/python -m unittest discover -s tests -v
