#!/bin/bash
set -eu
cd "$(dirname "$0")"
packages="$HOME/Library/Caches/cli-hearsay/packages"
if [[ ! -d "$packages/numpy" || ! -d "$packages/yaml" || ! -d "$packages/nlohmann_json" || ! -d "$packages/sentencepiece" ]]; then
  python3 -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --target "$packages" numpy==2.0.2 PyYAML==6.0.3 nlohmann_json==3.12.0 sentencepiece==0.2.1
fi
PYTHONPATH="$packages" exec python3 -B src/tools/build.py
