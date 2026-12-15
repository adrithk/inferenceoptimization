#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .local
xcrun clang++ -dynamiclib -std=c++17 -fobjc-arc -O2 -framework Foundation -framework Metal \
  native/timeline.mm -o .local/timeline.dylib
