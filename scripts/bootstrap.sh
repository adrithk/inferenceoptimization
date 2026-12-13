#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.local/uv" UV_HTTP_TIMEOUT=7200 UV_CONCURRENT_DOWNLOADS=3
mkdir -p .local runs
if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
revision=$(.venv/bin/python -c 'import json;print(json.load(open("artifacts.json"))["upstream"])')
if [ ! -d .local/upstream/.git ]; then
  git clone --no-checkout --filter=blob:none https://github.com/ShinMegamiBoson/lookatmyquant.git .local/upstream
  git -C .local/upstream checkout --detach "$revision"
fi
test "$(git -C .local/upstream rev-parse HEAD)" = "$revision" || { echo "Check upstream revision";exit 1; }
uv pip install --python .venv/bin/python --require-hashes -r requirements.lock
.venv/bin/python scripts/fetch.py
./inkling status
